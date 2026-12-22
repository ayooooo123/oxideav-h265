//! Registry decoder — the [`oxideav_core::Decoder`] contract over the
//! whole-bitstream [`crate::sequence`] driver.
//!
//! [`make_decoder`] is the direct factory endpoint (the crate's
//! historical direct-API convention); [`crate::register`] wires the
//! same factory into the [`oxideav_core`] codec registry under the
//! `"h265"` / `"hevc"` ids and the common container tags.
//!
//! Packets carry either Annex B byte-stream chunks (start-code
//! delimited NAL units) or, when `CodecParameters::extradata` is an
//! `hvcC` / `HEVCDecoderConfigurationRecord` (ISO/IEC 14496-15
//! §8.3.3.1), length-prefixed NAL runs as ISO-BMFF samples carry them.
//! Extradata in either form is fed ahead of the first packet so
//! out-of-band parameter sets activate. Output frames come in output
//! (PicOrderCntVal) order, carrying the PTS of the packet that began
//! their access unit (or None if untimed or consumed by an earlier AU);
//! an empty packet flushes the reorder queue.

use std::collections::VecDeque;
use std::sync::Arc;

use oxideav_core::{
    CodecId, CodecOptions, CodecOptionsStruct, CodecParameters, DecodedFrame as CoreFrame, Decoder,
    Error, Frame, LayerIdentity, LayerInfo, OptionField, OptionKind, OptionValue, Packet,
    PixelFormat, Result, VideoFrame, VideoPicture, VideoPlane, parse_options,
};

use crate::hvcc::{
    extradata_is_hvcc, extradata_is_lhvc, parse_hvcc_with_len, parse_lhvc, split_length_prefixed,
};
use crate::out_shape::{OutShape, pixel_format};
use crate::picture::{Picture, Plane, sub_wh_c};
use crate::sequence::{CropWindow, DecodedFrame, LayerTarget, SequenceDecoder};

/// The default reorder depth when no SPS has been activated yet (the
/// §7.4.3.2.1 `sps_max_num_reorder_pics` bound once one has).
const DEFAULT_REORDER: usize = 8;

/// H.265 / HEVC Annex B streaming decoder.
pub struct H265Decoder {
    codec_id: CodecId,
    seq: SequenceDecoder,
    /// Decoded pictures not yet emitted, sorted on demand by
    /// `(cvs_index, poc)`.
    reorder: Vec<DecodedFrame>,
    /// Frames ready to hand out, in output order.
    ready: VecDeque<Ready>,
    /// The [`Layout`] of the frame `receive_frame` last returned.
    last_output: Option<Layout>,
    /// `Some(n)` when the extradata was an `hvcC` record: packets are
    /// length-prefixed NAL runs with `n`-byte big-endian sizes
    /// (ISO/IEC 14496-15 §8.3.3.1.3 `lengthSizeMinusOne + 1`).
    /// `None` for Annex B packets.
    nal_length_size: Option<usize>,
    flushed: bool,
    /// The description `output_params` answers: that of the last
    /// shape-bearing frame `receive_frame` returned (or announced with
    /// a `Frame::StreamParams` event).
    emitted: Option<OutDesc>,
    /// `Decoder::output_params_generation` — bumped, together with a
    /// `Frame::StreamParams` event, when the next shape-bearing frame's
    /// description differs from `emitted`.
    params_generation: u64,
}

/// What `output_params` states about the frames: the picture shape
/// plus, for a multi-layer stream, the layer structure.
#[derive(Clone, Debug, PartialEq, Eq)]
struct OutDesc {
    shape: OutShape,
    layers: Vec<LayerInfo>,
}

/// Keep native wide samples until the caller chooses an output API.
enum Output {
    Owned(Frame),
    Native(Planar),
}

/// One frame waiting in output order.
struct Ready {
    frame: Output,
    /// `Some` for a *shape-bearing* frame — every frame of a
    /// single-layer stream; of a multi-layer stream, the frames of the
    /// highest output layer (the layer `output_params` describes).
    desc: Option<OutDesc>,
    /// Its visible size and pixel layout.
    layout: Layout,
}

impl std::fmt::Debug for H265Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H265Decoder")
            .field("codec_id", &self.codec_id)
            .field("reorder", &self.reorder.len())
            .field("ready", &self.ready.len())
            .finish()
    }
}

/// The decoder's options: the typed form of the `CodecParameters::
/// options` keys [`make_decoder`] reads, and the argument of
/// [`make_decoder_with_options`]. All of them concern multi-layer
/// (Annex F / G / H) streams; a single-layer stream ignores them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct H265DecoderOptions {
    /// `layer`: decode the layer with this `nuh_layer_id` (0..=63) plus
    /// its reference layers, and output it alone.
    pub layer: Option<u32>,
    /// `view`: as `layer`, selecting the layer that carries this
    /// Annex G `ViewId` (0..=65535). Ignored when `layer` is set.
    pub view: Option<u32>,
    /// `ols`: decode and output this output layer set. Ignored when
    /// `layer` or `view` is set.
    pub ols: Option<u32>,
    /// `layerset`: decode and output every layer of this layer set —
    /// a primary picture together with its auxiliary (alpha / depth)
    /// layers, whatever the output layer sets select. Ignored when
    /// `layer`, `view` or `ols` is set.
    pub layer_set: Option<u32>,
    /// `output_uninitialized_layers`: also output the pictures of an
    /// enhancement layer whose `LayerInitializedFlag` is still 0 — a
    /// layer entered at a non-IRAP picture, which F.8.1.6 decodes
    /// without output until the layer's next IRAP picture. Off by
    /// default. See
    /// [`SequenceDecoder::set_output_uninitialized_layers`].
    pub output_uninitialized_layers: bool,
}

impl H265DecoderOptions {
    /// The defaults: the highest output layer set, conforming output.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set [`Self::layer`].
    #[must_use]
    pub fn with_layer(mut self, nuh_layer_id: u32) -> Self {
        self.layer = Some(nuh_layer_id);
        self
    }

    /// Set [`Self::view`].
    #[must_use]
    pub fn with_view(mut self, view_id: u32) -> Self {
        self.view = Some(view_id);
        self
    }

    /// Set [`Self::ols`].
    #[must_use]
    pub fn with_ols(mut self, ols_idx: u32) -> Self {
        self.ols = Some(ols_idx);
        self
    }

    /// Set [`Self::layer_set`].
    #[must_use]
    pub fn with_layer_set(mut self, ls_idx: u32) -> Self {
        self.layer_set = Some(ls_idx);
        self
    }

    /// Set [`Self::output_uninitialized_layers`].
    #[must_use]
    pub fn with_output_uninitialized_layers(mut self, enabled: bool) -> Self {
        self.output_uninitialized_layers = enabled;
        self
    }

    /// The options a `CodecParameters::options` bag states; keys this
    /// decoder does not know are left alone.
    ///
    /// # Errors
    /// [`Error::InvalidData`] when a known key holds a malformed value.
    pub fn from_codec_options(options: &CodecOptions) -> Result<Self> {
        let mut known = CodecOptions::new();
        for (k, v) in options.iter() {
            if Self::SCHEMA.iter().any(|f| f.name == k) {
                known.insert(k, v);
            }
        }
        parse_options::<Self>(&known).map_err(|e| Error::InvalidData(format!("h265 decode: {e}")))
    }

    fn layer_target(&self) -> Result<LayerTarget> {
        Ok(match (self.layer, self.view, self.ols) {
            (Some(l), _, _) if l < 64 => LayerTarget::Layer(l as u8),
            (Some(l), _, _) => {
                return Err(Error::InvalidData(format!(
                    "h265 decode: layer must be 0..=63, got {l}"
                )));
            }
            (None, Some(v), _) if v <= u32::from(u16::MAX) => LayerTarget::View(v as u16),
            (None, Some(v), _) => {
                return Err(Error::InvalidData(format!(
                    "h265 decode: view must be 0..=65535, got {v}"
                )));
            }
            (None, None, Some(o)) => LayerTarget::Ols(o as usize),
            (None, None, None) => match self.layer_set {
                Some(ls) => LayerTarget::LayerSet(ls as usize),
                None => LayerTarget::HighestOls,
            },
        })
    }
}

impl CodecOptionsStruct for H265DecoderOptions {
    const SCHEMA: &'static [OptionField] = &[
        OptionField {
            name: "layer",
            kind: OptionKind::U32,
            default: OptionValue::U32(0),
            help: "multi-layer: decode this nuh_layer_id (0..=63) and its reference layers, output it alone (unset: the highest output layer set)",
        },
        OptionField {
            name: "view",
            kind: OptionKind::U32,
            default: OptionValue::U32(0),
            help: "multi-layer: as layer, for the layer carrying this ViewId (unset: the highest output layer set)",
        },
        OptionField {
            name: "ols",
            kind: OptionKind::U32,
            default: OptionValue::U32(0),
            help: "multi-layer: decode and output this output layer set (unset: the highest one)",
        },
        OptionField {
            name: "layerset",
            kind: OptionKind::U32,
            default: OptionValue::U32(0),
            help: "multi-layer: decode and output every layer of this layer set, auxiliary layers included (unset: the highest output layer set)",
        },
        OptionField {
            name: "output_uninitialized_layers",
            kind: OptionKind::Bool,
            default: OptionValue::Bool(false),
            help: "multi-layer: also output the pictures of an enhancement layer not initialized yet (entered at a non-IRAP picture)",
        },
    ];

    fn apply(&mut self, key: &str, value: &OptionValue) -> Result<()> {
        match key {
            "layer" => self.layer = Some(value.as_u32()?),
            "view" => self.view = Some(value.as_u32()?),
            "ols" => self.ols = Some(value.as_u32()?),
            "layerset" => self.layer_set = Some(value.as_u32()?),
            "output_uninitialized_layers" => {
                self.output_uninitialized_layers = value.as_bool()?;
            }
            other => {
                return Err(Error::InvalidData(format!("unknown option '{other}'")));
            }
        }
        Ok(())
    }
}

/// Direct factory endpoint: construct the software H.265 decoder.
///
/// The `extradata` form selects the packet framing: an `hvcC`
/// (`HEVCDecoderConfigurationRecord`) extradata activates its carried
/// parameter sets and switches packets to length-prefixed NAL runs;
/// Annex B extradata (or none) keeps start-code framing. An `hvcC`
/// record may be followed by an `lhvC` (`LHEVCDecoderConfigurationRecord`)
/// carrying the non-base layers' parameter sets — the extradata a
/// layered HEIF item (`lhv1`, e.g. a stereo / spatial photo) resolves
/// to; the packets then carry every layer's NAL units and the decoder
/// runs the Annex F/G/H multi-layer processes.
///
/// Codec options (multi-layer streams only; single-layer streams
/// ignore them): `layer=<nuh_layer_id>` decodes that layer (plus its
/// reference layers) and outputs it alone, `view=<ViewId>` selects the
/// layer carrying that Annex G view, `ols=<idx>` selects an output
/// layer set, `layerset=<idx>` decodes and outputs every layer of a
/// layer set (a primary picture with its auxiliary layers). Without any, the highest output layer set is decoded and
/// every one of its output layers is emitted — the frames of one access
/// unit come out consecutively in increasing `nuh_layer_id` order (the
/// base view first, then the second view).
/// `output_uninitialized_layers` (a boolean; default off) also emits the pictures of an
/// enhancement layer that is not initialized yet — a layer entered at
/// a non-IRAP picture, which F.8.1.6 otherwise decodes without output
/// ([`SequenceDecoder::set_output_uninitialized_layers`]).
/// [`H265DecoderOptions`] is the typed form of these keys (its schema
/// is declared on the registry entry); keys it does not list are
/// ignored.
///
/// Output description: `output_params` answers from the parameter sets
/// before the first frame, then describes the frames returned. A new
/// active SPS (or VPS layer structure) that changes it is announced by
/// one [`Frame::StreamParams`] event immediately before the first
/// frame of the new shape — frames of the old shape still queued for
/// reordering come out first — and `output_params_generation` moves by
/// one at that event. For a multi-layer stream the description is that
/// of the **highest output layer** (the highest `nuh_layer_id` the
/// target output layer set outputs); frames of lower output layers keep
/// their own plane geometry and never move the generation, since
/// `CodecParameters` states one picture shape per stream.
///
/// # Errors
/// [`Error::InvalidData`] when the `extradata` or an option fails to
/// parse.
pub fn make_decoder(params: &CodecParameters) -> Result<Box<dyn Decoder>> {
    let options = H265DecoderOptions::from_codec_options(&params.options)?;
    make_decoder_with_options(params, &options)
}

/// [`make_decoder`] with the options given in typed form: `options`
/// replaces whatever `params.options` holds.
///
/// # Errors
/// [`Error::InvalidData`] when the `extradata` fails to parse or an
/// option is out of range.
pub fn make_decoder_with_options(
    params: &CodecParameters,
    options: &H265DecoderOptions,
) -> Result<Box<dyn Decoder>> {
    let mut seq = SequenceDecoder::new();
    let mut nal_length_size = None;
    seq.set_layer_target(options.layer_target()?);
    seq.set_output_uninitialized_layers(options.output_uninitialized_layers);
    if !params.extradata.is_empty() {
        if extradata_is_hvcc(&params.extradata) {
            // hvcC record: out-of-band VPS/SPS/PPS (+ SEI) arrays,
            // optionally followed by an lhvC record with the non-base
            // layers' parameter sets.
            let (rec, end) = parse_hvcc_with_len(&params.extradata)
                .map_err(|e| Error::InvalidData(format!("h265 hvcC extradata: {e}")))?;
            for unit in rec.nal_units {
                seq.push_nal_unit(unit)
                    .map_err(|e| Error::InvalidData(format!("h265 hvcC extradata: {e}")))?;
            }
            nal_length_size = Some(rec.length_size);
            let rest = &params.extradata[end..];
            if !rest.is_empty() {
                if !extradata_is_lhvc(rest) {
                    return Err(Error::InvalidData(
                        "h265 hvcC extradata: trailing bytes are not an lhvC record".into(),
                    ));
                }
                let (lrec, _) = parse_lhvc(rest)
                    .map_err(|e| Error::InvalidData(format!("h265 lhvC extradata: {e}")))?;
                for unit in lrec.nal_units {
                    seq.push_nal_unit(unit)
                        .map_err(|e| Error::InvalidData(format!("h265 lhvC extradata: {e}")))?;
                }
            }
        } else {
            // Out-of-band parameter sets in Annex B form.
            seq.push_annexb(&params.extradata)
                .map_err(|e| Error::InvalidData(format!("h265 extradata: {e}")))?;
        }
    }
    Ok(Box::new(H265Decoder {
        codec_id: params.codec_id.clone(),
        seq,
        reorder: Vec::new(),
        ready: VecDeque::new(),
        last_output: None,
        nal_length_size,
        flushed: false,
        emitted: None,
        params_generation: 0,
    }))
}

impl H265Decoder {
    /// Move decoded pictures into the reorder buffer and emit every
    /// frame that is guaranteed next in output order.
    fn drain(&mut self, flush: bool) {
        // Decode order. A picture that empties the DPB without output
        // (§C.5.2.2) drops the pictures of earlier coded video sequences
        // still queued when it is reached: the ones before it are queued
        // and bumped first, as they were when it was decoded.
        for f in self.seq.take_decoded() {
            if f.no_output_of_prior_pics {
                self.emit(false);
                let cvs = f.cvs_index;
                self.reorder.retain(|p| p.cvs_index >= cvs);
            }
            self.reorder.push(f);
        }
        self.emit(flush);
    }

    /// Emit every queued frame that is guaranteed next in output order
    /// (every queued frame on a `flush`).
    fn emit(&mut self, flush: bool) {
        // Output order: POC within a CVS, the layers of one access unit
        // consecutively by increasing nuh_layer_id.
        self.reorder
            .sort_by_key(|f| (f.cvs_index, f.poc, f.layer_id));
        // The reorder bound counts access units; every output layer
        // of a multi-layer stream adds one frame per access unit.
        let layers_out = self.seq.layer_plan().1.len().max(1);
        let depth = if flush {
            0
        } else {
            self.seq
                .max_num_reorder_pics()
                .map_or(DEFAULT_REORDER, |n| n as usize)
                * layers_out
        };
        // Released planes are kept for the next pictures while decoding
        // continues; a flush ends the stream, so they are freed as soon
        // as they are packed.
        let recycle = !flush;
        let layers = self.seq.layer_structure();
        // The layer `output_params` describes: the highest output layer
        // of the decoded layer plan (layer 0 for a single-layer stream).
        let described_layer = self.seq.layer_plan().1.into_iter().max().unwrap_or(0);
        let layer_infos = layers.as_ref().map(|l| layer_infos(l)).unwrap_or_default();
        while self.reorder.len() > depth {
            let f = self.reorder.remove(0);
            if !f.output {
                if recycle {
                    for plane in f.picture.into_shared_planes() {
                        self.seq.recycle_plane(plane);
                    }
                }
                continue;
            }
            let layout = frame_layout(&f.picture, &f.crop);
            let (_, _, width, height) = visible_window(&f.picture, &f.crop);
            let shape = OutShape {
                width: width as u32,
                height: height as u32,
                pixel_format: layout.1,
                traits: self.seq.frame_traits(f.cvs_index, f.layer_id),
            };
            let picture = Planar::new(f.picture, &f.crop, f.pts);
            // A VideoPicture carries only pixels and PTS. Keep layer side
            // records on owned frames, and pack 8-bit samples immediately
            // rather than queueing twice their output size.
            let frame = if cfg!(target_endian = "little")
                && picture.wide
                && layers.is_none()
                && layout.1.is_some()
                && picture
                    .image_planes()
                    .iter()
                    .all(|p| p.width > 0 && p.rows > 0)
            {
                Output::Native(picture)
            } else {
                let mut frame = video_frame_owned(picture, recycle.then_some(&mut self.seq));
                if let Some(structure) = &layers {
                    let mut id =
                        LayerIdentity::new(u16::from(f.layer_id)).with_access_unit(f.au_index);
                    if let Some(v) = structure
                        .iter()
                        .find(|l| l.layer_id == f.layer_id)
                        .and_then(|l| l.view_id)
                    {
                        id = id.with_view_id(v);
                    }
                    frame.set_layer(id);
                }
                Output::Owned(Frame::Video(frame))
            };
            let desc = (f.layer_id == described_layer).then(|| OutDesc {
                shape,
                layers: layer_infos.clone(),
            });
            self.ready.push_back(Ready {
                frame,
                desc,
                layout,
            });
        }
        // Coded video sequences no queued picture belongs to any more
        // keep no output traits.
        if let Some(oldest) = self.reorder.iter().map(|f| f.cvs_index).min() {
            self.seq.forget_traits_before(oldest);
        }
    }

    /// The description of the output before the first shape-bearing
    /// frame: the next one released, else the parameter sets.
    fn announced(&self) -> Option<OutDesc> {
        if let Some(d) = self.ready.iter().find_map(|r| r.desc.as_ref()) {
            return Some(d.clone());
        }
        let shape = self.seq.announced_shape()?;
        let layers = self
            .seq
            .layer_structure()
            .map(|l| layer_infos(&l))
            .unwrap_or_default();
        Some(OutDesc { shape, layers })
    }

    /// The next item of `receive_frame`: the next ready frame, or — when
    /// it is the first shape-bearing frame of a new description — the
    /// `Frame::StreamParams` event announcing it (the frame itself stays
    /// queued and comes out on the next call). The description and the
    /// generation move together, exactly when the event is returned;
    /// the first description resolves silently.
    fn next_ready(&mut self) -> Option<Output> {
        let front = self.ready.front()?;
        if let Some(desc) = &front.desc
            && self.emitted.as_ref() != Some(desc)
        {
            let first = self.emitted.is_none();
            self.emitted = Some(desc.clone());
            if !first {
                self.params_generation = self.params_generation.wrapping_add(1);
                let params = self.output_params().expect("a description was just set");
                return Some(Output::Owned(Frame::StreamParams(Box::new(params))));
            }
        }
        let ready = self.ready.pop_front()?;
        self.last_output = Some(ready.layout);
        Some(ready.frame)
    }

    fn receive_output(&mut self) -> Result<Output> {
        if let Some(f) = self.next_ready() {
            return Ok(f);
        }
        if self.flushed {
            if !self.reorder.is_empty() {
                self.drain(true);
                if let Some(f) = self.next_ready() {
                    return Ok(f);
                }
            }
            return Err(Error::Eof);
        }
        Err(Error::NeedMore)
    }

    /// The [`Layout`] `output_*` report: the frame last returned, or before
    /// the first one the next frame in output order (never parameter sets
    /// no decoded picture uses yet).
    fn reported_layout(&self) -> Option<Layout> {
        self.last_output.or_else(|| {
            self.ready.front().map(|r| r.layout).or_else(|| {
                self.reorder
                    .iter()
                    .find(|f| f.output)
                    .map(|f| frame_layout(&f.picture, &f.crop))
            })
        })
    }
}

/// The `CodecParameters::layers` description of a VPS layer structure.
fn layer_infos(structure: &[crate::sequence::LayerDescription]) -> Vec<LayerInfo> {
    structure
        .iter()
        .map(|l| {
            let info = LayerInfo::new(u16::from(l.layer_id)).with_depends_on(
                l.direct_ref_layers
                    .iter()
                    .map(|&r| u16::from(r))
                    .collect::<Vec<_>>(),
            );
            match l.view_id {
                Some(v) => info.with_view_id(v),
                None => info,
            }
        })
        .collect()
}

impl Decoder for H265Decoder {
    fn codec_id(&self) -> &CodecId {
        &self.codec_id
    }

    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            // An empty packet is treated as a flush signal too.
            return self.flush();
        }
        self.flushed = false;
        self.seq.set_packet_timing(packet.pts, packet.flags.discard);
        if let Some(length_size) = self.nal_length_size {
            let units = split_length_prefixed(&packet.data, length_size)
                .map_err(|e| Error::InvalidData(format!("h265 decode: {e}")))?;
            for unit in units {
                self.seq
                    .push_nal_unit(unit)
                    .map_err(|e| Error::InvalidData(format!("h265 decode: {e}")))?;
            }
        } else {
            self.seq
                .push_annexb(&packet.data)
                .map_err(|e| Error::InvalidData(format!("h265 decode: {e}")))?;
        }
        self.drain(false);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        Ok(match self.receive_output()? {
            Output::Owned(frame) => frame,
            Output::Native(picture) => Frame::Video(video_frame_owned(
                picture,
                (!self.flushed).then_some(&mut self.seq),
            )),
        })
    }

    fn receive_decoded(&mut self) -> Result<CoreFrame> {
        Ok(match self.receive_output()? {
            Output::Owned(frame) => CoreFrame::Owned(frame),
            Output::Native(picture) => CoreFrame::Picture(Box::new(picture)),
        })
    }

    fn output_video_dimensions(&self) -> Option<(u32, u32)> {
        self.reported_layout().and_then(|(dims, _)| dims)
    }

    fn output_pixel_format(&self) -> Option<PixelFormat> {
        self.reported_layout().and_then(|(_, format)| format)
    }

    fn output_params(&self) -> Option<CodecParameters> {
        let desc = match &self.emitted {
            Some(d) => d.clone(),
            None => self.announced()?,
        };
        let mut params = desc.shape.to_params(&self.codec_id);
        // A multi-layer stream: its layer structure from the VPS.
        params.layers = desc.layers;
        Some(params)
    }

    fn output_params_generation(&self) -> u64 {
        self.params_generation
    }
    fn set_execution_context(&mut self, ctx: &oxideav_core::ExecutionContext) {
        // Bounded through the core contract: at most `threads` workers
        // for the per-picture wavefront / row-parallel filters.
        self.seq.set_threads(ctx.threads);
    }

    fn reset(&mut self) -> Result<()> {
        // A seek: nothing decoded before it is output. The description
        // of the last returned frame stays until the first frame of the
        // new position is about to be returned (the generation moves,
        // with a `Frame::StreamParams` event, only then and only if the
        // description differs).
        self.seq
            .reset()
            .map_err(|e| Error::InvalidData(format!("h265 reset: {e}")))?;
        self.reorder.clear();
        self.ready.clear();
        self.last_output = None;
        self.flushed = false;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        // Decode any pending picture and release the reorder queue.
        // A pending picture that fails to decode (a corrupt last slice)
        // is reported, but the decoder still reaches the flushed state:
        // the pictures decoded before it drain, and `receive_frame`
        // then answers `Eof` instead of asking for more input forever.
        let flushed = self.seq.flush();
        // End of stream: the reference pictures go, so the frames
        // drained below own their planes outright.
        self.seq.release_references();
        self.flushed = true;
        self.drain(true);
        flushed.map_err(|e| Error::InvalidData(format!("h265 flush: {e}")))
    }
}

/// The visible size and pixel layout of an output frame: `None` dimensions
/// for an empty cropped window, `None` layout where no [`PixelFormat`]
/// describes the packed planes.
type Layout = (Option<(u32, u32)>, Option<PixelFormat>);

/// The §7.4.3.2.1 conformance window `(x0, y0, width, height)` of `pic`,
/// clamped to the coded picture as [`Picture::cropped`] does.
fn visible_window(pic: &Picture, crop: &CropWindow) -> (usize, usize, usize, usize) {
    let (lw, lh) = pic.plane_dims(Plane::Luma);
    let (x0, y0) = (crop.x0.min(lw), crop.y0.min(lh));
    (x0, y0, crop.width.min(lw - x0), crop.height.min(lh - y0))
}

/// The [`Layout`] of the frame [`video_frame_owned`] packs from `pic`.
fn frame_layout(pic: &Picture, crop: &CropWindow) -> Layout {
    let (_, _, w, h) = visible_window(pic, crop);
    let dims = (w > 0 && h > 0)
        .then(|| Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?)))
        .flatten();
    let format = pixel_format(
        pic.chroma_array_type(),
        pic.bit_depth(Plane::Luma),
        pic.bit_depth(Plane::Cb),
    );
    (dims, format)
}

/// A conformance window in the original DPB allocation, in samples.
struct PlaneWindow {
    buf: Arc<Vec<u16>>,
    start: usize,
    stride: usize,
    width: usize,
    rows: usize,
}

impl PlaneWindow {
    fn row(&self, row: usize) -> &[u16] {
        let start = self.start + row * self.stride;
        &self.buf[start..start + self.width]
    }
}

/// Both output APIs use the same §7.4.3.2.1 crop and plane order.
struct Planar {
    planes: [PlaneWindow; 3],
    count: usize,
    wide: bool,
    pts: Option<i64>,
}

impl Planar {
    fn new(pic: Picture, crop: &CropWindow, pts: Option<i64>) -> Self {
        let chroma = pic.chroma_array_type() != 0;
        let wide = pic.bit_depth_luma() > 8 || (chroma && pic.bit_depth_chroma() > 8);
        let (x, y, w, h) = visible_window(&pic, crop);
        let (sw, sh) = sub_wh_c(pic.chroma_array_type());
        let lw = pic.plane_dims(Plane::Luma).0;
        let cw = pic.plane_dims(Plane::Cb).0;
        let [luma, cb, cr] = pic.into_shared_planes();
        let window = |buf: Arc<Vec<u16>>, stride: usize, sx: usize, sy: usize| PlaneWindow {
            start: (y / sy) * stride + x / sx,
            stride,
            width: w / sx,
            rows: (h / sy).min((buf.len() / stride.max(1)).saturating_sub(y / sy)),
            buf,
        };
        Self {
            planes: [
                window(luma, lw, 1, 1),
                window(cb, cw, sw, sh),
                window(cr, cw, sw, sh),
            ],
            count: if chroma { 3 } else { 1 },
            wide,
            pts,
        }
    }

    fn image_planes(&self) -> &[PlaneWindow] {
        &self.planes[..self.count]
    }
}

// Only wide, little-endian output is handed out as a VideoPicture.
impl VideoPicture for Planar {
    fn pts(&self) -> Option<i64> {
        self.pts
    }

    fn plane_count(&self) -> usize {
        self.count
    }

    fn rows(&self, plane: usize) -> usize {
        self.image_planes().get(plane).map_or(0, |p| p.rows)
    }

    fn row(&self, plane: usize, row: usize) -> Option<&[u8]> {
        let p = self.image_planes().get(plane)?;
        (row < p.rows).then(|| bytemuck::cast_slice(p.row(row)))
    }

    fn retained_bytes(&self) -> usize {
        self.planes.iter().map(|p| p.buf.capacity() * 2).sum()
    }
}

/// Pack only when required, returning each allocation to the decoder
/// as soon as its visible samples have been copied.
fn video_frame_owned(pic: Planar, mut recycle: Option<&mut SequenceDecoder>) -> VideoFrame {
    let mut planes = Vec::with_capacity(pic.count);
    for p in pic.planes.into_iter().take(pic.count) {
        let stride = p.width * if pic.wide { 2 } else { 1 };
        let mut data = Vec::with_capacity(stride * p.rows);
        if p.width > 0 {
            for r in 0..p.rows {
                let row = p.row(r);
                if !pic.wide {
                    data.extend(row.iter().map(|&v| v as u8));
                } else if cfg!(target_endian = "little") {
                    data.extend_from_slice(bytemuck::cast_slice(row));
                } else {
                    data.extend(row.iter().flat_map(|v| v.to_le_bytes()));
                }
            }
        }
        if let Some(seq) = recycle.as_deref_mut() {
            seq.recycle_plane(p.buf);
        }
        planes.push(VideoPlane { stride, data });
    }
    VideoFrame {
        pts: pic.pts,
        planes,
    }
}
