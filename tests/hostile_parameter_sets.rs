//! Parameter sets that contradict the pictures a stream still references,
//! or exceed their bit-depth bounds, are decode errors with either kernel
//! set — never panics or silently wrong samples — while the same streams
//! with valid parameter sets decode exactly as the unmodified ones (whose
//! complete output `availability_recovery.rs` checks against FFmpeg).

mod fixture_bytes;

use fixture_bytes::{I_THEN_P_HEVC, MAIN10_HEVC, QP_HIGH_HEVC};
use oxideav_h265::SequenceDecoder;
use oxideav_h265::encoder::bitwriter::BitWriter;
use oxideav_h265::encoder::nal::{annexb, nal_unit};
use oxideav_h265::nal::{NalUnit, collect_nal_units};
use oxideav_h265::pps::PicParameterSet;
use std::sync::Mutex;

const VPS: u8 = 32;
const SPS: u8 = 33;
const PPS: u8 = 34;
const TRAIL_R: u8 = 1;
const IDR_W_RADL: u8 = 19;
const IDR_N_LP: u8 = 20;

/// Serializes the decodes that flip the process-wide kernel switch.
static SWITCH: Mutex<()> = Mutex::new(());

/// Every output picture of `stream` (as little-endian 16-bit planes), or
/// its first error, decoded with the portable kernels and then with the
/// architecture ones.
fn decode_both(stream: &[u8]) -> [Result<Vec<Vec<u8>>, String>; 2] {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            oxideav_h265::simd::set_enabled(true);
        }
    }
    let _guard = SWITCH.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = Restore;
    [false, true].map(|arch| {
        oxideav_h265::simd::set_enabled(arch);
        let mut decoder = SequenceDecoder::new();
        decoder
            .push_annexb(stream)
            .and_then(|()| decoder.finish())
            .map(|frames| {
                frames
                    .iter()
                    .map(|f| f.output_picture().to_planar_le16())
                    .collect()
            })
            .map_err(|e| e.to_string())
    })
}

fn units(stream: &[u8]) -> Vec<NalUnit> {
    collect_nal_units(stream).expect("fixture NAL units")
}

/// The coded NAL unit `u` with its RBSP replaced by `rbsp`.
fn coded(u: &NalUnit, rbsp: &[u8]) -> Vec<u8> {
    nal_unit(
        u.header.nal_unit_type,
        u.header.nuh_layer_id,
        u.header.temporal_id,
        rbsp,
    )
}

/// The first NAL unit of `units` of each type in `types`, in that order.
fn pick(units: &[NalUnit], types: &[u8]) -> Vec<Vec<u8>> {
    types
        .iter()
        .map(|&t| {
            let u = units
                .iter()
                .find(|u| u.header.nal_unit_type == t)
                .unwrap_or_else(|| panic!("fixture NAL unit type {t}"));
            coded(u, &u.rbsp)
        })
        .collect()
}

/// The IDR of `first`, then the SPS, PPS and P slice of the 64×64 8-bit
/// `I_THEN_P_HEVC`: its SPS (same id) follows `first`'s, and the P slice's
/// RPS names POC 0, the picture coded under `first`'s SPS.
fn retained_across_an_sps_change(first: &[u8]) -> Vec<u8> {
    let first = units(first);
    let idr = first
        .iter()
        .find(|u| matches!(u.header.nal_unit_type, IDR_W_RADL | IDR_N_LP))
        .map(|u| u.header.nal_unit_type)
        .expect("fixture IDR");
    let mut stream = pick(&first, &[VPS, SPS, PPS, idr]);
    stream.extend(pick(&units(I_THEN_P_HEVC), &[SPS, PPS, TRAIL_R]));
    annexb(&stream)
}

/// As in FFmpeg, activating a changed SPS clears the layer's references
/// (hevcdec.c `hevc_frame_start`, `ff_hevc_clear_refs`), so the P picture
/// whose RPS names the old picture finds no reference and fails (refs.c
/// `add_candidate_ref`: "Could not find ref with POC 0"; FFmpeg 9.0.2
/// outputs the IDR and drops the P picture of both streams). Neither
/// reaches prediction from the stale picture.
fn assert_reference_missing(stream: &[u8], what: &str) {
    for result in decode_both(stream) {
        let error = result.expect_err(what);
        assert!(error.contains("no reference picture"), "{what}: {error}");
    }
}

/// A 10-bit picture kept across an 8-bit SPS: predicting from it read its
/// samples through 8-bit lanes before the format guard.
#[test]
fn a_reference_retained_across_an_sps_of_another_bit_depth_is_a_decode_error() {
    assert_reference_missing(
        &retained_across_an_sps_change(MAIN10_HEVC),
        "an 8-bit P picture naming a 10-bit picture",
    );
}

/// A 32×32 picture of the same format kept across a 64×64 SPS: the format
/// guard admits it, and predicting from it read a picture of another size.
#[test]
fn a_reference_retained_across_a_changed_sps_of_another_size_is_a_decode_error() {
    assert_reference_missing(
        &retained_across_an_sps_change(QP_HIGH_HEVC),
        "a 64x64 P picture naming a 32x32 picture",
    );
}

/// Re-sending the active SPS and PPS unchanged before a P slice keeps the
/// references (FFmpeg keeps a byte-identical SPS, ps.c `compare_sps`):
/// the stream decodes exactly as the fixture.
#[test]
fn an_identical_sps_resend_keeps_the_references() {
    let [expected, _] = decode_both(I_THEN_P_HEVC);
    let expected = expected.expect("the unmodified fixture decodes");
    assert_eq!(expected.len(), 2);
    for result in decode_both(&retained_across_an_sps_change(I_THEN_P_HEVC)) {
        assert_eq!(result.expect("a re-sent, unchanged SPS"), expected);
    }
}

// A row-aligned continuation can synchronize from the preceding row
// even when the original PPS forbids dependent segments. A second PPS
// cannot enable them in the middle of this picture (§7.4.7.1).
#[test]
fn a_wavefront_picture_cannot_switch_parameter_sets_between_rows() {
    use oxideav_h265::{SequenceError, SliceSegmentHeader, sps::SeqParameterSet};

    let input = fixture_bytes::r410::WPPSLICES_HEVC;
    let units = units(input);
    let original = units
        .iter()
        .find(|u| u.header.nal_unit_type == PPS)
        .unwrap();
    let pps = PicParameterSet::parse(&original.rbsp).unwrap();
    assert_eq!(
        (
            pps.pps_id,
            pps.sps_id,
            pps.dependent_slice_segments_enabled_flag
        ),
        (0, 0, false)
    );
    let sps = SeqParameterSet::parse(
        &units
            .iter()
            .find(|u| u.header.nal_unit_type == SPS)
            .unwrap()
            .rbsp,
    )
    .unwrap();
    let mut slices = units.iter().filter(|u| u.header.is_vcl());
    let first = slices.next().unwrap();
    let second = slices.next().unwrap();
    let h = SliceSegmentHeader::parse(&second.rbsp, IDR_N_LP, &sps, &pps).unwrap();
    let ctb = 1 << sps.log2_ctb_size();
    let cols = sps.pic_width_in_luma_samples.div_ceil(ctb);
    let rows = sps.pic_height_in_luma_samples.div_ceil(ctb);
    assert_eq!(h.slice_segment_address % cols, 0);

    // ue(15) takes eight more bits than ue(0). The SPS id stays 0.
    let mut alternate = original.rbsp.clone();
    alternate[0] = (alternate[0] & 0x7f) | 0x20;
    alternate.insert(0, 0x08);
    let alt = PicParameterSet::parse(&alternate).unwrap();
    assert_eq!(
        (alt.pps_id, alt.dependent_slice_segments_enabled_flag),
        (15, true)
    );
    let mut w = BitWriter::new();
    w.put_bits(u32::from(second.rbsp[0] >> 6), 2);
    w.ue(15);
    w.put_bit(1);
    w.put_bits(h.slice_segment_address, (rows * cols - 1).ilog2() as u8 + 1);
    let entries = h.entry_point_offsets.unwrap();
    w.ue(entries.num_entry_point_offsets);
    w.ue(u32::from(entries.offset_len_minus1));
    for off in entries.entry_point_offset_minus1 {
        w.put_bits(off, entries.offset_len_minus1 + 1);
    }
    w.rbsp_trailing_bits();
    let mut dependent = w.finish();
    dependent.extend_from_slice(&second.rbsp[h.byte_offset_to_slice_data.unwrap()..]);
    assert!(
        SliceSegmentHeader::parse(&dependent, IDR_N_LP, &sps, &alt)
            .unwrap()
            .dependent_slice_segment_flag
    );
    let mut stream = pick(&units, &[VPS, SPS, PPS]);
    stream.extend([
        coded(original, &alternate),
        coded(first, &first.rbsp),
        coded(second, &dependent),
    ]);
    for threads in [2, 5, 1] {
        let mut dec = SequenceDecoder::new();
        dec.set_threads(threads);
        dec.push_annexb(input).unwrap();
        dec.flush().unwrap();
        assert_eq!(
            dec.take_decoded()[0].picture.to_planar_u8().unwrap(),
            fixture_bytes::r410::WPPSLICES_YUV
        );
        dec.reset().unwrap();
        dec.push_annexb(&annexb(&stream)).unwrap();
        let next = dec.push_nal_unit(first.clone());
        assert!(
            matches!(
                next,
                Err(SequenceError::Malformed(
                    "picture changes slice parameter set"
                ))
            ),
            "budget {threads}: {next:?}"
        );
    }
}

/// `stream` with each PPS extended by a range extension that signals the
/// SAO offset scales `(luma, chroma)` and changes nothing else (the
/// fixture PPS ends with `pps_extension_present_flag == 0`).
fn with_sao_offset_scales(stream: &[u8], (luma, chroma): (u32, u32)) -> Vec<u8> {
    let rebuilt: Vec<_> = units(stream)
        .iter()
        .map(|u| {
            if u.header.nal_unit_type != PPS {
                return coded(u, &u.rbsp);
            }
            let rbsp = &u.rbsp;
            let pps = PicParameterSet::parse(rbsp).expect("fixture PPS");
            assert!(pps.pps_range_extension.is_none());
            let last = rbsp
                .iter()
                .rposition(|&b| b != 0)
                .expect("rbsp_stop_one_bit");
            let stop = last * 8 + 7 - rbsp[last].trailing_zeros() as usize;
            let bit = |i: usize| (rbsp[i / 8] >> (7 - i % 8)) & 1;
            assert_eq!(bit(stop - 1), 0, "pps_extension_present_flag");
            let mut w = BitWriter::new();
            for i in 0..stop - 1 {
                w.put_bit(bit(i));
            }
            w.put_bit(1); // pps_extension_present_flag
            w.put_bit(1); // pps_range_extension_flag
            w.put_bits(0, 3); // pps_multilayer / 3d / scc_extension_flag
            w.put_bits(0, 4); // pps_extension_4bits
            if pps.transform_skip_enabled_flag {
                w.ue(0); // log2_max_transform_skip_block_size_minus2
            }
            w.put_bit(0); // cross_component_prediction_enabled_flag
            w.put_bit(0); // chroma_qp_offset_list_enabled_flag
            w.ue(luma); // log2_sao_offset_scale_luma
            w.ue(chroma); // log2_sao_offset_scale_chroma
            w.rbsp_trailing_bits();
            let extended = w.finish();
            if luma > 6 || chroma > 6 {
                let (field, value) = if luma > 6 {
                    ("log2_sao_offset_scale_luma", luma)
                } else {
                    ("log2_sao_offset_scale_chroma", chroma)
                };
                assert_eq!(
                    PicParameterSet::parse(&extended).unwrap_err(),
                    oxideav_h265::pps::PpsError::ValueOutOfRange {
                        field,
                        got: i64::from(value),
                    }
                );
            } else {
                let range = PicParameterSet::parse(&extended)
                    .expect("extended PPS")
                    .pps_range_extension
                    .expect("range extension");
                assert_eq!(
                    (
                        range.log2_sao_offset_scale_luma,
                        range.log2_sao_offset_scale_chroma
                    ),
                    (luma, chroma)
                );
            }
            coded(u, &extended)
        })
        .collect();
    annexb(&rebuilt)
}

/// §7.4.3.3.2 bounds `log2_sao_offset_scale_luma` / `_chroma` by `Max( 0,
/// BitDepth − 10 )`, 0 for the 8-bit fixture (which signals SAO). A scale
/// of 31 would make an offset of 1 `i32::MIN`.
#[test]
fn sao_offset_scales_beyond_the_bit_depth_bound_are_decode_errors() {
    for scales in [(1, 0), (0, 1), (31, 0), (0, 31)] {
        for result in decode_both(&with_sao_offset_scales(I_THEN_P_HEVC, scales)) {
            let error = result.expect_err("an out-of-range SAO offset scale");
            assert!(
                error.contains("log2_sao_offset_scale"),
                "{scales:?}: {error}"
            );
        }
    }
    let [expected, _] = decode_both(I_THEN_P_HEVC);
    let expected = expected.expect("the unmodified fixture decodes");
    for result in decode_both(&with_sao_offset_scales(I_THEN_P_HEVC, (0, 0))) {
        assert_eq!(result.expect("in-range SAO offset scales"), expected);
    }
}

/// The fixture's IDR, VPS, SPS, PPS and P slice, and its decode.
struct Fixture {
    units: Vec<NalUnit>,
    idr: u8,
    expected: Vec<Vec<u8>>,
}

fn i_then_p() -> Fixture {
    let units = units(I_THEN_P_HEVC);
    let idr = units
        .iter()
        .find(|u| matches!(u.header.nal_unit_type, IDR_W_RADL | IDR_N_LP))
        .map(|u| u.header.nal_unit_type)
        .expect("fixture IDR");
    let [expected, _] = decode_both(I_THEN_P_HEVC);
    let expected = expected.expect("the unmodified fixture decodes");
    assert_eq!(expected.len(), 2);
    Fixture {
        units,
        idr,
        expected,
    }
}

impl Fixture {
    /// The fixture's VPS, SPS, PPS and IDR, then `tail`.
    fn after_idr(&self, tail: &[Vec<u8>]) -> Vec<u8> {
        let mut stream = pick(&self.units, &[VPS, SPS, PPS, self.idr]);
        stream.extend_from_slice(tail);
        annexb(&stream)
    }

    fn unit(&self, t: u8) -> &NalUnit {
        self.units
            .iter()
            .find(|u| u.header.nal_unit_type == t)
            .expect("fixture NAL unit")
    }
}

/// FFmpeg ps.c `remove_vps`: a VPS re-sent with other bytes (here one
/// `general_profile_compatibility_flag`, RBSP bit 71) drops the SPS that
/// refer to it. The same SPS bytes re-sent after it are then a new SPS
/// whose activation clears the references, and a PPS whose SPS went with
/// the VPS fails. The VPS's own bytes re-sent keep everything.
#[test]
fn a_changed_vps_drops_its_sps_and_their_references() {
    let f = i_then_p();
    let vps = f.unit(VPS);
    let mut rbsp = vps.rbsp.clone();
    rbsp[71 / 8] ^= 0x80 >> (71 % 8);
    let changed_vps = coded(vps, &rbsp);
    let [sps, pps, p] = [SPS, PPS, TRAIL_R].map(|t| {
        let u = f.unit(t);
        coded(u, &u.rbsp)
    });

    assert_reference_missing(
        &f.after_idr(&[changed_vps.clone(), sps.clone(), pps.clone(), p.clone()]),
        "a P picture after a changed VPS and its re-sent SPS",
    );
    for result in decode_both(&f.after_idr(&[changed_vps, pps.clone(), p.clone()])) {
        let error = result.expect_err("a PPS whose SPS went with its VPS");
        assert!(error.contains("sps id 0 was never activated"), "{error}");
    }
    let same_vps = coded(vps, &vps.rbsp);
    for result in decode_both(&f.after_idr(&[same_vps, sps, pps, p])) {
        assert_eq!(result.expect("a re-sent, unchanged VPS"), f.expected);
    }
}

/// FFmpeg compares an SPS over its bit length without the stop bit and
/// the zero bits after it, rounded up to bytes (h2645_parse.c
/// `get_bit_length`, get_bits.h `get_bits_bytesize`, ps.c
/// `compare_sps`). A resend that only adds a final standalone `0x80`
/// byte, or trailing zero bytes, is the same SPS and keeps the references.
#[test]
fn an_sps_resend_differing_only_past_its_stop_bit_keeps_the_references() {
    let f = i_then_p();
    let sps = f.unit(SPS);
    let mut body = sps.rbsp.clone();
    while body.last() == Some(&0) {
        body.pop();
    }
    let mut stop_byte = body.clone();
    stop_byte.push(0x80);
    let mut zero_bytes = coded(sps, &body);
    zero_bytes.extend_from_slice(&[0x00, 0x00, 0x03]);
    let [pps, p] = [PPS, TRAIL_R].map(|t| {
        let u = f.unit(t);
        coded(u, &u.rbsp)
    });
    for (what, resend) in [
        ("a final 0x80 byte", coded(sps, &stop_byte)),
        ("trailing zero bytes", zero_bytes),
    ] {
        for result in decode_both(&f.after_idr(&[resend.clone(), pps.clone(), p.clone()])) {
            assert_eq!(result.expect(what), f.expected, "{what}");
        }
    }
}
