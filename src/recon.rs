//! §8.4 intra sample reconstruction driver.
//!
//! This module is the rung between the §7.3.8 slice-data syntax walk
//! (the [`crate::slice_data`] CTU/CU/transform-tree structures) and the
//! per-block §8.4.4 intra prediction + §8.6 dequantization / inverse
//! transform primitives already implemented in [`crate::intra_pred`] and
//! [`crate::transform`]. It walks a decoded [`crate::slice_data::CodingTreeUnit`]
//! and writes reconstructed samples into a [`crate::picture::Picture`]:
//!
//! 1. §8.4.2 — derive `IntraPredModeY` for each luma prediction block
//!    from the signalled `prev_intra_luma_pred_flag` / `mpm_idx` /
//!    `rem_intra_luma_pred_mode` and the neighbour modes; §8.4.3 —
//!    derive `IntraPredModeC`.
//! 2. §8.4.4.1 — for every transform block, gather the §8.4.4.2.1
//!    reference samples from the already-reconstructed picture (the
//!    §6.4.1 availability of left / above neighbours), run §8.4.4.2
//!    prediction.
//! 3. §8.6.2 — dequantize + inverse-transform the coded residual block
//!    (when its coded-block-flag is set), add it to the prediction, and
//!    §8.4.4.1 clip to `[0, (1 << bitDepth) − 1]`, storing the result.
//!
//! The transform-tree recursion mirrors the §8.4.4.1 luma decode order
//! (the residual quadtree drives the transform-block grid) so each block
//! sees its left / above neighbours already reconstructed before it
//! predicts.

use crate::availability::PictureTiling;
use crate::binarization::{
    CuPredMode, LumaIntraModeSource, PartMode, derive_intra_pred_mode_c, derive_intra_pred_mode_y,
    intra_luma_cand_mode_list, luma_intra_mode_source_from_flag,
};
use crate::intra_mode_field::{IntraModeField, Neighbour};
use crate::intra_pred::{
    Component as IpComponent, INTRA_DC, IntraPredError, IntraPredParams, MarkedReferenceSamples,
    intra_predict_with_substitution,
};
use crate::picture::{Picture, Plane, sub_wh_c};
use crate::scaling_list::ScalingFactors;
use crate::slice_data::{CodingQuadtree, CodingTreeUnit, CodingUnit, IntraLumaMode};
use crate::transform::{
    BlockParams, Component as TfComponent, PredMode, TransformError, rdpcm_accumulate,
    residual_block_into_with_extent,
};
use crate::transform_tree::TransformTree;
use crate::transform_unit::TransformUnit;

/// Errors raised while reconstructing samples from a decoded CTU.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReconError {
    /// A §8.4.4.2 intra-prediction primitive failed.
    IntraPred(IntraPredError),
    /// A §8.6.2 dequantization / inverse-transform primitive failed.
    Transform(TransformError),
    /// A §8.5.3.3 inter-prediction primitive failed.
    InterPred(crate::inter_pred::InterPredError),
    /// The decoded CTU carried an inter prediction unit, which the intra
    /// reconstruction path does not handle.
    InterNotSupported,
    /// A prediction unit predicts from `RefPicListX[ refIdx ]` (§8.5.3.3.2)
    /// but that entry is "no reference picture" — the slice's §8.3.2
    /// reference picture set names a picture the DPB does not hold (a
    /// stream entered mid-sequence, or a lost picture) — or `ref_idx`
    /// lies outside the §8.3.4 list.
    MissingReference {
        /// `X` of `RefPicListX` (0 or 1).
        list: u8,
        /// The PU's `ref_idx_lX`.
        ref_idx: i32,
        /// The number of entries `RefPicListX` holds.
        list_len: usize,
        /// `PicOrderCntVal` of the picture being reconstructed, when known.
        poc: Option<i32>,
    },
    /// A P / B picture reached inter reconstruction with no §8.3.4
    /// reference picture lists (none were built for it).
    NoReferenceLists {
        /// `PicOrderCntVal` of the picture being reconstructed.
        poc: i32,
    },
    /// The §6.4.1 picture-tiling geometry needed for neighbour
    /// availability could not be built.
    Tiling(crate::availability::AvailabilityError),
}

impl core::fmt::Display for ReconError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::IntraPred(e) => write!(f, "intra prediction failed: {e}"),
            Self::Transform(e) => write!(f, "inverse transform failed: {e}"),
            Self::InterPred(e) => write!(f, "inter prediction failed: {e}"),
            Self::InterNotSupported => {
                f.write_str("inter prediction is not reconstructed by the intra path")
            }
            Self::MissingReference {
                list,
                ref_idx,
                list_len,
                poc,
            } => {
                if let Some(poc) = poc {
                    write!(f, "picture POC {poc}: ")?;
                }
                if (0..*list_len as i64).contains(&i64::from(*ref_idx)) {
                    write!(
                        f,
                        "RefPicList{list}[{ref_idx}] is \"no reference picture\" \
                         (the reference picture set names a picture the DPB does not hold)"
                    )
                } else {
                    write!(
                        f,
                        "ref_idx_l{list} = {ref_idx} lies outside RefPicList{list} \
                         ({list_len} entries)"
                    )
                }
            }
            Self::NoReferenceLists { poc } => write!(
                f,
                "picture POC {poc}: no reference picture lists were built for an inter picture"
            ),
            Self::Tiling(e) => write!(f, "picture tiling geometry invalid: {e}"),
        }
    }
}

impl std::error::Error for ReconError {}

impl ReconError {
    /// Attach the current picture's `PicOrderCntVal` to a
    /// [`Self::MissingReference`] that lacks it (other variants pass
    /// through unchanged).
    #[must_use]
    pub(crate) fn in_picture(self, picture_poc: i32) -> Self {
        match self {
            Self::MissingReference {
                list,
                ref_idx,
                list_len,
                poc: None,
            } => Self::MissingReference {
                list,
                ref_idx,
                list_len,
                poc: Some(picture_poc),
            },
            e => e,
        }
    }
}

impl From<IntraPredError> for ReconError {
    fn from(e: IntraPredError) -> Self {
        Self::IntraPred(e)
    }
}

impl From<TransformError> for ReconError {
    fn from(e: TransformError) -> Self {
        Self::Transform(e)
    }
}

/// SPS / PPS / slice-derived state constant across one picture's intra
/// reconstruction. Every field is a §8 input the per-block prediction /
/// dequantization reads.
#[derive(Debug, Clone)]
pub struct ReconParams {
    /// `ChromaArrayType` (0 = monochrome, 1 = 4:2:0, 2 = 4:2:2,
    /// 3 = 4:4:4).
    pub chroma_array_type: u8,
    /// `BitDepthY`.
    pub bit_depth_luma: u8,
    /// `BitDepthC`.
    pub bit_depth_chroma: u8,
    /// `intra_smoothing_disabled_flag` (§8.4.4.2.3 step-1 gate).
    pub intra_smoothing_disabled: bool,
    /// `strong_intra_smoothing_enabled_flag` (§8.4.4.2.3 `biIntFlag`).
    pub strong_intra_smoothing_enabled: bool,
    /// `SliceQpY` (§7.4.7.1) — the slice quantization parameter, the
    /// §8.6.1 luma-QP starting point (the tiny single-CU fixtures carry
    /// `CuQpDeltaVal == 0`, so `QpY == SliceQpY`).
    pub slice_qp_y: i32,
    /// `pps_cb_qp_offset + slice_cb_qp_offset` (§8.6.1 `qPiCb` offset).
    pub cb_qp_offset: i32,
    /// `pps_cr_qp_offset + slice_cr_qp_offset` (§8.6.1 `qPiCr` offset).
    pub cr_qp_offset: i32,
    /// `PpsActQpOffsetY + slice_act_y_qp_offset` — the §8.6.2 eq. 8-291
    /// luma qP offset applied when `tu_residual_act_flag == 1`.
    pub act_y_qp_offset: i32,
    /// `PpsActQpOffsetCb + slice_act_cb_qp_offset` — the §8.6.1
    /// eq. 8-287 `qPiCb` offset base for `tu_residual_act_flag == 1`
    /// transform units (replacing the pps + slice Cb offsets).
    pub act_cb_qp_offset: i32,
    /// `PpsActQpOffsetCr + slice_act_cr_qp_offset` (eq. 8-288).
    pub act_cr_qp_offset: i32,
    /// `transform_skip_rotation_enabled_flag`.
    pub transform_skip_rotation_enabled: bool,
    /// `implicit_rdpcm_enabled_flag` (§7.4.3.2.2) — gates the §8.4.4.1
    /// intra `residualDpcm` condition (transform skip or transquant
    /// bypass, predModeIntra 10 / 26) that invokes the §8.6.5
    /// directional residual modification, and (with transquant bypass)
    /// the §8.4.4.2.6 `disableIntraBoundaryFilter` derivation.
    pub implicit_rdpcm_enabled: bool,
    /// `intra_boundary_filtering_disabled_flag` (§7.4.3.2.3) — the
    /// first §8.4.4.2.6 `disableIntraBoundaryFilter` condition.
    pub intra_boundary_filtering_disabled: bool,
    /// `extended_precision_processing_flag`.
    pub extended_precision: bool,
    /// The active §7.4.5 `ScalingFactor` matrices when
    /// `scaling_list_enabled_flag == 1` (the PPS `scaling_list_data()`
    /// if present, else the SPS body, else the default lists); `None`
    /// when the flag is 0 (the §8.6.3 flat-16 path).
    pub scaling: Option<ScalingFactors>,
    /// `(cb_qp_offset_list[i], cr_qp_offset_list[i])` (§7.4.3.3.2) —
    /// the PPS range extension chroma QP offset lists dereferenced by
    /// `cu_chroma_qp_offset_idx`. Empty when
    /// `chroma_qp_offset_list_enabled_flag == 0`.
    pub chroma_qp_offset_list: Vec<(i32, i32)>,
    /// The live `( CuQpOffsetCb, CuQpOffsetCr )` state (§7.4.9.10):
    /// reset to `(0, 0)` at each slice start (§7.4.7.1), overwritten
    /// whenever a reconstructed transform unit / palette CU carries a
    /// parsed `cu_chroma_qp_offset_flag`, and consumed by the §8.6.1
    /// eqs. 8-285..8-288 chroma QP derivation. Interior-mutable so the
    /// decode-order state threads through the shared `&ReconParams`
    /// without touching every recursion signature (picture
    /// reconstruction is single-threaded).
    pub cu_qp_offset_c: core::cell::Cell<(i32, i32)>,
}

/// §7.4.9.10 — resolve a parsed `cu_chroma_qp_offset` element to the
/// `( CuQpOffsetCb, CuQpOffsetCr )` pair it selects (eqs. 7-87 / 7-88;
/// `(0, 0)` when the flag is 0) and store it in the live state.
fn apply_cu_chroma_qp_offset(params: &ReconParams, off: &crate::binarization::CuChromaQpOffset) {
    let pair = match off.offset_indices() {
        Some(idx) => params
            .chroma_qp_offset_list
            .get(idx as usize)
            .copied()
            .unwrap_or((0, 0)),
        None => (0, 0),
    };
    params.cu_qp_offset_c.set(pair);
}

/// §8.6.3 `m[ x ][ y ]` source selection: the `ScalingFactor[ sizeId ]
/// [ matrixId ]` matrix for a transform block, or `None` for the flat
/// 16 (scaling lists disabled, or the `transform_skip_flag == 1 &&
/// nTbS > 4` exception).
///
/// `sizeId` is Table 7-3 (`log2(nTbS) − 2`); `matrixId` is Table 7-4
/// (`(CuPredMode == MODE_INTRA ? 0 : 3) + cIdx`).
fn scaling_matrix(
    params: &ReconParams,
    n_tbs: usize,
    pred_mode: PredMode,
    cidx: TfComponent,
    transform_skip: bool,
) -> Option<&crate::scaling_list::ScalingFactorMatrix> {
    let sf = params.scaling.as_ref()?;
    if transform_skip && n_tbs > 4 {
        return None;
    }
    let size_id = match n_tbs {
        4 => 0usize,
        8 => 1,
        16 => 2,
        _ => 3,
    };
    let matrix_id = match pred_mode {
        PredMode::Intra => 0usize,
        _ => 3,
    } + match cidx {
        TfComponent::Luma => 0usize,
        TfComponent::Cb => 1,
        TfComponent::Cr => 2,
    };
    Some(&sf.factors[size_id][matrix_id])
}

/// `QpBdOffsetY = 6 * bit_depth_luma_minus8` (§7.4.3.2.1, eq. 7-4).
#[inline]
fn qp_bd_offset(bit_depth: u8) -> i32 {
    6 * (i32::from(bit_depth) - 8)
}

/// §8.6.1 — derive `Qp′Y` for a luma transform block.
///
/// `Qp′Y = QpY + QpBdOffsetY`, with `QpY` the slice QP plus any
/// `CuQpDeltaVal` (clipped per the §8.6.1 wrap). The neighbour-prediction
/// of `qPY_PRED` collapses to a single value when every coding unit in
/// the picture shares the slice QP (no `cu_qp_delta`); the recursion
/// threads `cu_qp_delta_val` so the general single-CU-per-QG case is
/// exact.
#[inline]
fn luma_qp(params: &ReconParams, qp_y: i32) -> u32 {
    // §8.6.1 eq. 8-284: Qp′Y = QpY + QpBdOffsetY, with `qp_y` the
    // already-derived (eq. 8-283) luma quantization parameter.
    let qp_bd = qp_bd_offset(params.bit_depth_luma);
    (qp_y + qp_bd) as u32
}

/// §8.6.2 eq. 8-291 — the luma qP of a `tu_residual_act_flag == 1`
/// transform block: `Clip3( 0, 51 + QpBdOffsetY, Qp′Y +
/// PpsActQpOffsetY + slice_act_y_qp_offset )`.
#[inline]
fn luma_qp_act(params: &ReconParams, qp_y: i32) -> u32 {
    let qp_bd = qp_bd_offset(params.bit_depth_luma);
    (qp_y + qp_bd + params.act_y_qp_offset).clamp(0, 51 + qp_bd) as u32
}

/// §8.6.1 eq. 8-283 with `qPY_PRED == SliceQpY` — the single-QG
/// fallback used when no picture-level QP state is initialized (the
/// standalone per-CTU helpers).
#[inline]
fn fallback_qp_y(params: &ReconParams, cu_qp_delta_val: i32) -> i32 {
    let qp_bd = qp_bd_offset(params.bit_depth_luma);
    let modulus = 52 + qp_bd;
    (params.slice_qp_y + cu_qp_delta_val + 52 + 2 * qp_bd).rem_euclid(modulus) - qp_bd
}

/// Table 8-10 — `ChromaArrayType == 1` chroma-QP mapping `QpC = f(qPi)`.
#[inline]
fn qpc_420(qpi: i32) -> i32 {
    match qpi {
        x if x < 30 => x,
        30 => 29,
        31 => 30,
        32 => 31,
        33 => 32,
        34 => 33,
        35 => 33,
        36 => 34,
        37 => 34,
        38 => 35,
        39 => 35,
        40 => 36,
        41 => 36,
        42 => 37,
        43 => 37,
        x => x - 6,
    }
}

/// §8.6.1 — derive `Qp′Cb` / `Qp′Cr` for a chroma transform block.
///
/// `qPiCx = Clip3( −QpBdOffsetC, 57, QpY + cQpOffset )`; for
/// `ChromaArrayType == 1` `qPCx = qPC_table( qPiCx )` (Table 8-10), for
/// the other chroma types `qPCx = Min( qPiCx, 51 )`; then
/// `Qp′Cx = qPCx + QpBdOffsetC` (eq. 8-260).
#[inline]
fn chroma_qp(params: &ReconParams, qp_y: i32, cidx: TfComponent) -> u32 {
    chroma_qp_act(params, qp_y, cidx, false)
}

/// §8.6.1 with the eq. 8-285..8-288 offset selection: for a
/// `tu_residual_act_flag == 1` transform unit the `qPiCx` offset base
/// is `PpsActQpOffsetCx + slice_act_cx_qp_offset` instead of the
/// pps + slice component offsets.
#[inline]
fn chroma_qp_act(params: &ReconParams, qp_y: i32, cidx: TfComponent, act: bool) -> u32 {
    let qp_bd_c = qp_bd_offset(params.bit_depth_chroma);
    // `qp_y` is the already-derived (eq. 8-283) QpY — the §8.6.1
    // chroma input.
    let qpy = qp_y;
    let (cu_off_cb, cu_off_cr) = params.cu_qp_offset_c.get();
    let offset = match (cidx, act) {
        (TfComponent::Cb, false) => params.cb_qp_offset + cu_off_cb,
        (TfComponent::Cr, false) => params.cr_qp_offset + cu_off_cr,
        (TfComponent::Cb, true) => params.act_cb_qp_offset + cu_off_cb,
        (TfComponent::Cr, true) => params.act_cr_qp_offset + cu_off_cr,
        (TfComponent::Luma, _) => 0,
    };
    let qpi = (qpy + offset).clamp(-qp_bd_c, 57);
    let qpc = if params.chroma_array_type == 1 {
        qpc_420(qpi)
    } else {
        qpi.min(51)
    };
    (qpc + qp_bd_c) as u32
}

/// Gather the §8.4.4.2.1 reference-sample array for a transform block at
/// plane position `(xb, yb)` of side `n_tbs` from the already-
/// reconstructed picture, marking each neighbour available per the §6.4.1
/// z-scan availability process (via [`ReconCtx::ref_sample_available`]):
/// a neighbour is available iff it is inside the picture, already decoded
/// in z-scan order, and in the same slice / tile. The unavailable samples
/// are substituted by [`intra_predict_with_substitution`].
fn gather_reference_samples(
    pic: &Picture,
    ctx: &ReconCtx,
    plane: Plane,
    xb: usize,
    yb: usize,
    n_tbs: usize,
) -> MarkedReferenceSamples {
    let (pw, ph) = pic.plane_dims(plane);
    let (sub_w, sub_h) = match plane {
        Plane::Luma => (1, 1),
        Plane::Cb | Plane::Cr => sub_wh_c(pic.chroma_array_type()),
    };
    // The §6.4.1 availability (and the §8.4.4.2.1 constrained-intra
    // gate) is a property of the neighbour's 4x4 luma min block, so one
    // test per run of `unit` plane samples covers the run: a 4-luma
    // unit is 4 / SubWidthC chroma samples along the top row and
    // 4 / SubHeightC down the left column. A plane width / height is a
    // multiple of the min coding block, so a unit never straddles the
    // picture edge.
    let avail = |x: i64, y: i64| -> bool {
        x >= 0
            && y >= 0
            && (x as usize) < pw
            && (y as usize) < ph
            && ctx.ref_sample_available(xb, yb, x, y, sub_w, sub_h)
    };
    let pi = match plane {
        Plane::Luma => 0,
        Plane::Cb => 1,
        Plane::Cr => 2,
    };
    let saved = ctx
        .unfiltered_above
        .as_ref()
        .map(|lines| &lines[pi])
        .filter(|(y, _)| yb > 0 && *y == yb - 1);
    let read = |x: i64, y: i64, ok: bool| -> (i32, bool) {
        if !ok {
            return (0, false);
        }
        match saved {
            Some((sy, line)) if y as usize == *sy => (i32::from(line[x as usize]), true),
            _ => (pic.sample(plane, x as usize, y as usize), true),
        }
    };
    // Corner p[−1][−1].
    let corner = read(
        xb as i64 - 1,
        yb as i64 - 1,
        avail(xb as i64 - 1, yb as i64 - 1),
    );
    // Left column p[−1][0 .. 2*nTbS−1].
    let unit_v = (4 / sub_h).max(1);
    let mut left = Vec::with_capacity(2 * n_tbs);
    let mut y = 0usize;
    while y < 2 * n_tbs {
        let ok = avail(xb as i64 - 1, (yb + y) as i64);
        let run = unit_v.min(2 * n_tbs - y);
        for k in 0..run {
            left.push(read(xb as i64 - 1, (yb + y + k) as i64, ok));
        }
        y += run;
    }
    // Top row p[0 .. 2*nTbS−1][−1].
    let unit_h = (4 / sub_w).max(1);
    let mut top = Vec::with_capacity(2 * n_tbs);
    let mut x = 0usize;
    while x < 2 * n_tbs {
        let ok = avail((xb + x) as i64, yb as i64 - 1);
        let run = unit_h.min(2 * n_tbs - x);
        for k in 0..run {
            top.push(read((xb + x + k) as i64, yb as i64 - 1, ok));
        }
        x += run;
    }
    MarkedReferenceSamples::new(n_tbs, corner, left, top)
        .expect("reference array dimensions match n_tbs")
}

/// §8.6.6 — residual modification for transform blocks using
/// cross-component prediction (`ChromaArrayType == 3` only):
///
/// `r[ x ][ y ] += ( ResScaleVal * ( ( rY[ x ][ y ] << BitDepthC ) >>
/// BitDepthY ) ) >> 3` (eq. 8-324), with `rY` the co-located luma
/// residual of the same transform unit. The intermediate runs in `i64`
/// so the `<< BitDepthC` cannot overflow at extended-precision coeff
/// ranges; the shifts are arithmetic per the §5.8 operator definitions.
fn apply_cross_comp_pred(
    r: &mut [i32],
    r_y: &[i32],
    res_scale_val: i32,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
) {
    debug_assert_eq!(r.len(), r_y.len());
    let bd_y = i64::from(bit_depth_luma);
    let bd_c = i64::from(bit_depth_chroma);
    let scale = i64::from(res_scale_val);
    for (rv, &ry) in r.iter_mut().zip(r_y.iter()) {
        let scaled = (scale * ((i64::from(ry) << bd_c) >> bd_y)) >> 3;
        *rv = (i64::from(*rv) + scaled) as i32;
    }
}

/// The §8.6.6 inputs for one chroma transform block: the co-located
/// luma residual array `rY` (post-§8.6.5, same `nTbS` — 4:4:4 only)
/// and the §7.4.9.12-derived `ResScaleVal`.
#[derive(Clone, Copy)]
struct CcpInput<'a> {
    luma_residual: &'a [i32],
    res_scale_val: i32,
}

impl<'a> CcpInput<'a> {
    /// Build the §8.6.6 input for one chroma component, when the
    /// bitstream carried a `cross_comp_pred( )` with a non-zero
    /// `ResScaleVal` and the transform unit has a luma residual to
    /// predict from (an all-zero `rY` contributes nothing).
    fn resolve(
        chroma_array_type: u8,
        ccp: Option<&crate::binarization::CrossCompPred>,
        luma_residual: Option<&'a [i32]>,
    ) -> Option<Self> {
        if chroma_array_type != 3 {
            return None;
        }
        let res_scale_val = ccp?.res_scale_val;
        if res_scale_val == 0 {
            return None;
        }
        Some(Self {
            luma_residual: luma_residual?,
            res_scale_val,
        })
    }
}

/// Predict one intra transform block, add its residual, clip, and store
/// into `pic`. `(xb, yb)` is the plane-coordinate top-left; `pred_mode`
/// is the §8.4.x prediction mode for the plane's component.
///
/// The final residual array (post-§8.6.5/§8.6.6 modification) is left
/// in `res_buf[ .. nTbS² ]` so a 4:4:4 caller can feed the luma
/// residual into the chroma blocks' §8.6.6 cross-component prediction;
/// returns `false` when the block carried no residual at all (the
/// array is then unspecified).
#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_block(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    plane: Plane,
    cidx: TfComponent,
    ip_component: IpComponent,
    xb: usize,
    yb: usize,
    n_tbs: usize,
    pred_mode_intra: u8,
    residual: Option<&crate::residual::ResidualBlock>,
    qp: u32,
    transquant_bypass: bool,
    transform_skip: bool,
    ccp: Option<CcpInput<'_>>,
    res_buf: &mut [i32],
) -> Result<bool, ReconError> {
    // A transform block is at most 32x32 (§7.4.3.2.1); the scratch
    // arrays are sized for that.
    let Some(res_buf) = res_buf.get_mut(..n_tbs * n_tbs) else {
        return Err(TransformError::InvalidBlockSize(n_tbs).into());
    };
    // §8.6.2 residual array (absent when the block has no coded coeffs).
    let mut has_res = false;
    if let Some(rb) = residual {
        intra_residual_into(
            params,
            cidx,
            n_tbs,
            pred_mode_intra,
            &rb.levels,
            qp,
            transquant_bypass,
            transform_skip,
            residual_support(rb),
            res_buf,
        )?;
        has_res = true;
    }

    // §8.4.4.1 step 8: cross-component prediction modifies the chroma
    // residual from the co-located luma residual (after the step-7
    // §8.6.5 modification, before the §8.6.7 add). A block with no
    // coded chroma residual still receives the scaled luma residual.
    if let Some(c) = ccp {
        if !has_res {
            res_buf.fill(0);
            has_res = true;
        }
        apply_cross_comp_pred(
            res_buf,
            c.luma_residual,
            c.res_scale_val,
            params.bit_depth_luma,
            params.bit_depth_chroma,
        );
    }

    predict_add_store(
        pic,
        params,
        ctx,
        plane,
        ip_component,
        xb,
        yb,
        n_tbs,
        pred_mode_intra,
        transquant_bypass,
        has_res.then_some(&*res_buf),
    )?;
    Ok(has_res)
}

/// A zeroed scratch block of at least `n_tbs²` samples on the stack,
/// sized by the block (a 4x4 / 8x8 block does not pay for a 32x32
/// one).
#[inline(always)]
fn with_block_buf<R>(n_tbs: usize, f: impl FnOnce(&mut [i32]) -> R) -> R {
    match n_tbs {
        0..=4 => f(&mut [0i32; 16]),
        5..=8 => f(&mut [0i32; 64]),
        9..=16 => f(&mut [0i32; 256]),
        _ => f(&mut [0i32; 1024]),
    }
}

/// Runs `f` with zeroed residual arrays of the given lengths, carved
/// from this thread's reusable buffer: the 4:4:4 §8.6.6 cross-component
/// and §8.6.8 colour-transform paths hold several arrays of one
/// transform unit at once. `f` must not call it again.
fn with_residual_arrays<const N: usize, R>(
    lens: [usize; N],
    f: impl FnOnce([&mut [i32]; N]) -> R,
) -> R {
    thread_local! {
        static RESIDUAL_ARRAYS: core::cell::RefCell<Vec<i32>> =
            const { core::cell::RefCell::new(Vec::new()) };
    }
    RESIDUAL_ARRAYS.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.resize(lens.iter().sum(), 0);
        let mut rest = buf.as_mut_slice();
        f(lens.map(|n| {
            let (array, tail) = core::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            array
        }))
    })
}

/// §8.6.2 + §8.6.5 — dequantize / inverse-transform one intra block's
/// coded levels into `r` (`nTbS²` samples) and apply the §8.4.4.1
/// implicit-RDPCM residual modification when its condition holds.
#[allow(clippy::too_many_arguments)]
fn intra_residual_into(
    params: &ReconParams,
    cidx: TfComponent,
    n_tbs: usize,
    pred_mode_intra: u8,
    levels: &[i32],
    qp: u32,
    transquant_bypass: bool,
    transform_skip: bool,
    extent: Option<(usize, usize)>,
    r: &mut [i32],
) -> Result<(), ReconError> {
    let bit_depth = match cidx {
        TfComponent::Luma => params.bit_depth_luma,
        TfComponent::Cb | TfComponent::Cr => params.bit_depth_chroma,
    };
    let bp = BlockParams {
        n_tbs,
        q_p: qp,
        component: cidx,
        pred_mode: PredMode::Intra,
        bit_depth,
        extended_precision: params.extended_precision,
        transquant_bypass,
        transform_skip,
        transform_skip_rotation_enabled: params.transform_skip_rotation_enabled,
    };
    let m = scaling_matrix(params, n_tbs, PredMode::Intra, cidx, transform_skip);
    residual_block_into_with_extent(levels, m, bp, extent, r)?;
    // §8.4.4.1: residualDpcm — implicit RDPCM applies the §8.6.5
    // directional residual modification to intra blocks in
    // transform-skip / transquant-bypass form whose prediction mode is
    // exactly horizontal (10) or vertical (26), with
    // mDir = predModeIntra / 26.
    if params.implicit_rdpcm_enabled
        && (transform_skip || transquant_bypass)
        && (pred_mode_intra == 10 || pred_mode_intra == 26)
    {
        rdpcm_accumulate(r, n_tbs, pred_mode_intra == 26);
    }
    Ok(())
}

/// §8.4.4.2.1 prediction + §8.6.7 picture construction for one intra
/// transform block: gather references, predict, add `res` (when
/// present), clip, store.
#[allow(clippy::too_many_arguments)]
fn predict_add_store(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    plane: Plane,
    ip_component: IpComponent,
    xb: usize,
    yb: usize,
    n_tbs: usize,
    pred_mode_intra: u8,
    transquant_bypass: bool,
    res: Option<&[i32]>,
) -> Result<(), ReconError> {
    let bit_depth = pic.bit_depth(plane);
    // §8.4.4.2.6: disableIntraBoundaryFilter is 1 when
    // intra_boundary_filtering_disabled_flag is 1, or when
    // implicit_rdpcm_enabled_flag and cu_transquant_bypass_flag are
    // both 1. That derivation gates only the ANGULAR mode-10 / mode-26
    // edge filters; the §8.4.4.2.5 INTRA_DC smoothing (eq. 8-48..8-51)
    // is gated on intra_boundary_filtering_disabled_flag alone, so the
    // implicit-RDPCM term is withheld for the DC mode.
    let disable_boundary_filter = params.intra_boundary_filtering_disabled
        || (pred_mode_intra != INTRA_DC && params.implicit_rdpcm_enabled && transquant_bypass);
    let ip_params = IntraPredParams {
        pred_mode_intra,
        cidx: ip_component,
        bit_depth,
        bit_depth_luma: params.bit_depth_luma,
        intra_smoothing_disabled: params.intra_smoothing_disabled,
        strong_intra_smoothing_enabled: params.strong_intra_smoothing_enabled,
        chroma_array_type_3: params.chroma_array_type == 3,
        disable_boundary_filter,
    };
    // The allocation-free path covers every block the syntax can
    // produce (a square 4 / 8 / 16 / 32 block, a Table 8-1 mode); the
    // general pipeline stays behind it.
    if matches!(n_tbs, 4 | 8 | 16 | 32) && pred_mode_intra <= 34 && (8..=16).contains(&bit_depth) {
        let mut refs = crate::intra_pred::Refs::empty();
        gather_refs(pic, ctx, plane, xb, yb, n_tbs, &mut refs);
        refs.substitute_marked(bit_depth);
        with_block_buf(n_tbs, |pred| {
            crate::intra_pred::predict_from_refs(&refs, &ip_params, pred);
            add_store(pic, plane, xb, yb, n_tbs, bit_depth, pred, res);
        });
    } else {
        let marked = gather_reference_samples(pic, ctx, plane, xb, yb, n_tbs);
        let pred = intra_predict_with_substitution(&marked, &ip_params)?;
        add_store(pic, plane, xb, yb, n_tbs, bit_depth, &pred, res);
    }
    Ok(())
}

/// §8.4.4.1 / §8.6.7: `recSamples = Clip1( predSamples + resSamples )`
/// for one `nTbS`x`nTbS` block at plane position `( xb, yb )`.
#[allow(clippy::too_many_arguments)]
fn add_store(
    pic: &mut Picture,
    plane: Plane,
    xb: usize,
    yb: usize,
    n_tbs: usize,
    bit_depth: u8,
    pred: &[i32],
    res: Option<&[i32]>,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let (buf, stride, (ox, oy)) = pic.plane_mut_origin(plane);
    for y in 0..n_tbs {
        let o = (yb + y - oy) * stride + (xb - ox);
        let row = &mut buf[o..o + n_tbs];
        let prow = &pred[y * n_tbs..(y + 1) * n_tbs];
        match res {
            Some(r) => {
                let rrow = &r[y * n_tbs..(y + 1) * n_tbs];
                for ((d, &p), &r) in row.iter_mut().zip(prow).zip(rrow) {
                    *d = (p + r).clamp(0, max_val) as u16;
                }
            }
            None => {
                for (d, &p) in row.iter_mut().zip(prow) {
                    *d = p.clamp(0, max_val) as u16;
                }
            }
        }
    }
}

/// [`gather_reference_samples`] into fixed arrays: `refs.left[ 0 ]` is
/// the corner `p[ −1 ][ −1 ]`, `refs.left[ 1 + y ] = p[ −1 ][ y ]`,
/// `refs.top[ 1 + x ] = p[ x ][ −1 ]`, a sample that is not available
/// for intra prediction marked [`crate::intra_pred::REF_UNAVAILABLE`].
fn gather_refs(
    pic: &Picture,
    ctx: &ReconCtx,
    plane: Plane,
    xb: usize,
    yb: usize,
    n_tbs: usize,
    refs: &mut crate::intra_pred::Refs,
) {
    use crate::intra_pred::REF_UNAVAILABLE;
    let (pw, ph) = pic.plane_dims(plane);
    let (sub_w, sub_h) = match plane {
        Plane::Luma => (1, 1),
        Plane::Cb | Plane::Cr => sub_wh_c(pic.chroma_array_type()),
    };
    // One §6.4.1 test per 4x4 luma min block (see
    // `gather_reference_samples`), the current block's side of it
    // derived once.
    let probe = ctx.tiling.probe((xb * sub_w) as u32, (yb * sub_h) as u32);
    let avail = |x: i64, y: i64| -> bool {
        if x < 0 || y < 0 || (x as usize) >= pw || (y as usize) >= ph {
            return false;
        }
        let (xl, yl) = (x as usize * sub_w, y as usize * sub_h);
        probe.available(xl as i32, yl as i32, |ctb_rs| ctx.slice_addr_of(ctb_rs))
            // §8.4.4.2.1: CuPredMode[ xNbY ][ yNbY ] != MODE_INTRA with
            // constrained_intra_pred_flag == 1 ⇒ not available.
            && (!ctx.constrained_intra || ctx.field.is_intra_at(xl, yl))
    };
    let pi = match plane {
        Plane::Luma => 0,
        Plane::Cb => 1,
        Plane::Cr => 2,
    };
    let (x0, y0, _) = pic.band(plane);
    let (buf, stride) = pic.plane_slice(plane);
    refs.n = n_tbs;
    let n2 = 2 * n_tbs;
    // The row above, with the plane column of its first entry: the
    // saved unfiltered line (a whole plane row) when a row-progressive
    // decode has already filtered the picture's, else the picture row
    // (stored from the band's first column).
    let saved = ctx
        .unfiltered_above
        .as_ref()
        .map(|lines| &lines[pi])
        .filter(|(y, _)| yb > 0 && *y == yb - 1);
    let (above, above_x0): (Option<&[u16]>, usize) = match saved {
        Some((_, line)) => (Some(&line[..]), 0),
        // A band stores no row above its first (the tile or slice
        // above is not available to it either).
        None if yb > y0 => {
            let o = (yb - 1 - y0) * stride;
            (buf.get(o..o + stride), x0)
        }
        None => (None, 0),
    };
    // Corner p[−1][−1].
    refs.left[0] = match above {
        Some(row) if avail(xb as i64 - 1, yb as i64 - 1) => i32::from(row[xb - 1 - above_x0]),
        _ => REF_UNAVAILABLE,
    };
    // Left column p[−1][0 .. 2*nTbS−1].
    let unit_v = (4 / sub_h).max(1);
    let mut y = 0usize;
    while y < n2 {
        let run = unit_v.min(n2 - y);
        if avail(xb as i64 - 1, (yb + y) as i64) {
            let mut o = (yb + y - y0) * stride + (xb - 1 - x0);
            for d in &mut refs.left[1 + y..1 + y + run] {
                *d = i32::from(buf[o]);
                o += stride;
            }
        } else {
            refs.left[1 + y..1 + y + run].fill(REF_UNAVAILABLE);
        }
        y += run;
    }
    // Top row p[0 .. 2*nTbS−1][−1].
    let unit_h = (4 / sub_w).max(1);
    let mut x = 0usize;
    while x < n2 {
        let run = unit_h.min(n2 - x);
        match above {
            Some(row) if avail((xb + x) as i64, yb as i64 - 1) => {
                let s = xb + x - above_x0;
                for (d, &v) in refs.top[1 + x..1 + x + run]
                    .iter_mut()
                    .zip(&row[s..s + run])
                {
                    *d = i32::from(v);
                }
            }
            _ => refs.top[1 + x..1 + x + run].fill(REF_UNAVAILABLE),
        }
        x += run;
    }
}

// ---------------------------------------------------------------------------
// §8.5 inter sample reconstruction
// ---------------------------------------------------------------------------

use crate::inter_pred::{InterPredGeometry, ListPrediction, RefPlane};

/// One reference list's fully-resolved per-PU motion: the
/// §8.5.3.2-derived luma motion vector, the §8.5.3.2.10 chroma motion
/// vector, and the §8.5.3.3.2-selected reference picture.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedList<'a> {
    /// `predFlagLX` — whether this list contributes.
    pub pred_flag: bool,
    /// `mvLX` in quarter-luma-sample units.
    pub mv_l: [i32; 2],
    /// `mvCLX` in eighth-chroma-sample units (§8.5.3.2.10).
    pub mv_c: [i32; 2],
    /// `RefPicListX[refIdxLX]` — the reference picture's samples.
    pub ref_pic: &'a Picture,
}

/// Build the §8.5.3.3.2 [`ListPrediction`] for one reference list,
/// borrowing the reference picture's luma + (when chroma is present)
/// Cb / Cr planes for the lifetime `'a`.
///
/// A used list's reference must share the current picture's chroma format
/// and component bit depths: the interpolation reads its samples at the
/// current bit depths (in 16-bit lanes up to 12 bits, with 16-bit sums at
/// 8 bits), which a picture coded under a replaced SPS of another format
/// would exceed.
fn build_list_prediction<'a>(
    list: &ResolvedList<'a>,
    params: &ReconParams,
) -> Result<ListPrediction<'a>, ReconError> {
    let chroma_array_type = params.chroma_array_type;
    let reference = list.ref_pic;
    if list.pred_flag
        && (reference.chroma_array_type() != chroma_array_type
            || reference.bit_depth(Plane::Luma) != params.bit_depth_luma
            || (chroma_array_type != 0
                && reference.bit_depth(Plane::Cb) != params.bit_depth_chroma))
    {
        return Err(ReconError::InterPred(
            crate::inter_pred::InterPredError::ReferenceFormatMismatch,
        ));
    }
    // A reference still being decoded by a frame-thread worker is read
    // through its published rows.
    let lp = RefPlane::of_picture(reference, Plane::Luma).map_err(ReconError::InterPred)?;
    let (cb, cr) = if chroma_array_type != 0 {
        (
            Some(RefPlane::of_picture(reference, Plane::Cb).map_err(ReconError::InterPred)?),
            Some(RefPlane::of_picture(reference, Plane::Cr).map_err(ReconError::InterPred)?),
        )
    } else {
        (None, None)
    };
    Ok(ListPrediction {
        pred_flag: list.pred_flag,
        luma: lp,
        cb,
        cr,
        mv_l: list.mv_l,
        mv_c: list.mv_c,
    })
}

/// §8.5.3.3 — reconstruct one inter prediction unit's motion-compensated
/// prediction into `pic`, then (when a residual block is supplied) add
/// the §8.6.2 residual and §8.6.5 / §8.4.4.1 clip.
///
/// `(x_pb, y_pb)` is the PU's luma top-left; `(n_pb_w, n_pb_h)` its luma
/// size. The L0 / L1 lists carry the resolved motion + reference picture.
/// `residual_luma` / `residual_cb` / `residual_cr` are the optional
/// §8.6.2-output residual arrays (already dequantized + inverse
/// transformed) for the PU's covering transform blocks; pass `None` for a
/// skip / zero-residual PU (the prediction is written directly).
///
/// # Errors
/// Propagates [`ReconError::InterNotSupported`] reuse is avoided here; the
/// §8.5.3.3 interpolation failures surface as [`ReconError`] via the
/// `InterPred` variant carrying the [`crate::inter_pred::InterPredError`].
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_inter_pu(
    pic: &mut Picture,
    params: &ReconParams,
    x_pb: usize,
    y_pb: usize,
    n_pb_w: usize,
    n_pb_h: usize,
    l0: ResolvedList<'_>,
    l1: ResolvedList<'_>,
    residual_luma: Option<&[i32]>,
    residual_cb: Option<&[i32]>,
    residual_cr: Option<&[i32]>,
) -> Result<(), ReconError> {
    reconstruct_inter_pu_weighted(
        pic,
        params,
        x_pb,
        y_pb,
        n_pb_w,
        n_pb_h,
        l0,
        l1,
        residual_luma,
        residual_cb,
        residual_cr,
        None,
    )
}

/// §8.5.3.3 — as [`reconstruct_inter_pu`], with the §8.5.3.3.4.1
/// weighted-sample-prediction dispatch: `weights == None` uses the
/// §8.5.3.3.4.2 default combine, `weights == Some(..)` the §8.5.3.3.4.3
/// explicit per-reference combine.
///
/// # Errors
/// Same contract as [`reconstruct_inter_pu`].
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_inter_pu_weighted(
    pic: &mut Picture,
    params: &ReconParams,
    x_pb: usize,
    y_pb: usize,
    n_pb_w: usize,
    n_pb_h: usize,
    l0: ResolvedList<'_>,
    l1: ResolvedList<'_>,
    residual_luma: Option<&[i32]>,
    residual_cb: Option<&[i32]>,
    residual_cr: Option<&[i32]>,
    weights: Option<&crate::inter_pred::PuWeights>,
) -> Result<(), ReconError> {
    predict_inter_pu_into(pic, params, (x_pb, y_pb, n_pb_w, n_pb_h), l0, l1, weights)?;
    if let Some(r) = residual_luma {
        add_residual(pic, Plane::Luma, (x_pb, y_pb), (n_pb_w, n_pb_h), r);
    }
    if params.chroma_array_type != 0 {
        let (sw, sh) = sub_wh_c(params.chroma_array_type);
        let (xc, yc) = (x_pb / sw, y_pb / sh);
        let size = (n_pb_w / sw, n_pb_h / sh);
        for (plane, r) in [(Plane::Cb, residual_cb), (Plane::Cr, residual_cr)] {
            if let Some(r) = r {
                add_residual(pic, plane, (xc, yc), size, r);
            }
        }
    }
    Ok(())
}

/// The §8.5.3.3.4 combine of one component.
#[derive(Debug, Clone, Copy)]
enum Combine {
    /// §8.5.3.3.4.2 default weighting.
    Default,
    /// §8.5.3.3.4.3 explicit `(log2WeightDenom, w0, o0, w1, o1)`.
    Explicit(u8, i32, i32, i32, i32),
}

thread_local! {
    /// Per-thread L0 / L1 intermediate prediction arrays.
    static MC_SCRATCH: core::cell::RefCell<(Vec<i32>, Vec<i32>)> =
        const { core::cell::RefCell::new((Vec::new(), Vec::new())) };
    /// The same at 16-bit intermediate precision (the default combine
    /// of pictures up to 12 bits).
    static MC_SCRATCH16: core::cell::RefCell<(Vec<i16>, Vec<i16>)> =
        const { core::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// §8.5.3.3 — write one inter prediction unit's motion-compensated
/// prediction samples for the PU rectangle `(xPb, yPb, nPbW, nPbH)` into
/// `pic`. A coding unit's residual is added afterwards, transform block by
/// transform block, by [`add_cu_residual`].
pub(crate) fn predict_inter_pu_into(
    pic: &mut Picture,
    params: &ReconParams,
    (x_pb, y_pb, n_pb_w, n_pb_h): (usize, usize, usize, usize),
    l0: ResolvedList<'_>,
    l1: ResolvedList<'_>,
    weights: Option<&crate::inter_pred::PuWeights>,
) -> Result<(), ReconError> {
    let cat = params.chroma_array_type;
    let (sw, sh) = if cat != 0 { sub_wh_c(cat) } else { (1, 1) };
    if n_pb_w < sw || n_pb_h < sh {
        return Err(ReconError::InterPred(crate::inter_pred::InterPredError::EmptyBlock));
    }
    if !l0.pred_flag && !l1.pred_flag {
        return Err(ReconError::InterPred(crate::inter_pred::InterPredError::EmptyPlane));
    }
    // The general SIMD path clips at the reference depth. A caller
    // supplying a different destination needs the per-plane path below.
    if crate::simd::wide_prediction()
        && pic.bit_depth_luma() == params.bit_depth_luma
        && (cat == 0 || pic.bit_depth_chroma() == params.bit_depth_chroma)
    {
        // Build the §8.5.3.3.2 reference planes for each used list.
        let lp0 = build_list_prediction(&l0, params)?;
        let lp1 = build_list_prediction(&l1, params)?;
        let geom = InterPredGeometry {
            x_pb: x_pb as i32,
            y_pb: y_pb as i32,
            n_pb_w,
            n_pb_h,
            chroma_array_type: cat,
            bit_depth_luma: params.bit_depth_luma,
            bit_depth_chroma: params.bit_depth_chroma,
        };
        return crate::inter_pred::for_each_plane_prediction(
            &lp0,
            &lp1,
            &geom,
            weights,
            |c_idx, pred| {
                let (plane, x0, y0) = match c_idx {
                    0 => (Plane::Luma, x_pb, y_pb),
                    c => {
                        let (sw, sh) = sub_wh_c(cat);
                        let plane = if c == 1 { Plane::Cb } else { Plane::Cr };
                        (plane, x_pb / sw, y_pb / sh)
                    }
                };
                let (w, h) = pred.size();
                let (buf, stride, (ox, oy)) = pic.plane_mut_origin(plane);
                for y in 0..h {
                    let o = (y0 + y - oy) * stride + (x0 - ox);
                    pred.row(y, &mut buf[o..o + w]);
                }
            },
        )
        .map_err(ReconError::InterPred);
    }

    for bd in [params.bit_depth_luma, params.bit_depth_chroma] {
        if !(8..=16).contains(&bd) {
            return Err(ReconError::InterPred(
                crate::inter_pred::InterPredError::InvalidBitDepth(bd),
            ));
        }
    }
    let lists = [l0, l1];
    for list in &lists {
        let reference = list.ref_pic;
        if list.pred_flag
            && (reference.chroma_array_type() != cat
                || reference.bit_depth(Plane::Luma) != params.bit_depth_luma
                || (cat != 0 && reference.bit_depth(Plane::Cb) != params.bit_depth_chroma))
        {
            return Err(ReconError::InterPred(
                crate::inter_pred::InterPredError::ReferenceFormatMismatch,
            ));
        }
    }
    fn ref_plane<'a>(
        list: &ResolvedList<'a>,
        plane: Plane,
    ) -> Result<Option<RefPlane<'a>>, ReconError> {
        if !list.pred_flag {
            return Ok(None);
        }
        RefPlane::of_picture(list.ref_pic, plane)
            .map(Some)
            .map_err(ReconError::InterPred)
    }
    let all = [Plane::Luma, Plane::Cb, Plane::Cr];
    let n_planes = if cat != 0 { 3 } else { 1 };
    let mut planes: [(Plane, [Option<RefPlane<'_>>; 2]); 3] = [(Plane::Luma, [None, None]); 3];
    for (slot, &plane) in planes.iter_mut().zip(&all).take(n_planes) {
        *slot = (
            plane,
            [ref_plane(&lists[0], plane)?, ref_plane(&lists[1], plane)?],
        );
    }
    for (ci, (plane, refs)) in planes.iter().take(n_planes).enumerate() {
        let luma = ci == 0;
        let (x0, y0, w, h) = if luma {
            (x_pb, y_pb, n_pb_w, n_pb_h)
        } else {
            (x_pb / sw, y_pb / sh, n_pb_w / sw, n_pb_h / sh)
        };
        let combine = match weights {
            None => Combine::Default,
            Some(wp) => match plane {
                Plane::Luma => Combine::Explicit(
                    wp.luma_log2_weight_denom,
                    wp.l0.w_luma,
                    wp.l0.o_luma,
                    wp.l1.w_luma,
                    wp.l1.o_luma,
                ),
                Plane::Cb => Combine::Explicit(
                    wp.chroma_log2_weight_denom,
                    wp.l0.w_cb,
                    wp.l0.o_cb,
                    wp.l1.w_cb,
                    wp.l1.o_cb,
                ),
                Plane::Cr => Combine::Explicit(
                    wp.chroma_log2_weight_denom,
                    wp.l0.w_cr,
                    wp.l0.o_cr,
                    wp.l1.w_cr,
                    wp.l1.o_cr,
                ),
            },
        };
        // Explicit neutral weights cancel their denominator, including
        // the rounding term. Only the lists in use contribute.
        let combine = match combine {
            Combine::Explicit(d, a, x, b, y) if d <= 7
                && (!lists[0].pred_flag || (a == 1 << d && x == 0))
                && (!lists[1].pred_flag || (b == 1 << d && y == 0)) => Combine::Default,
            other => other,
        };
        let bit_depth = pic.bit_depth(*plane);
        let ref_depth = if luma { params.bit_depth_luma } else { params.bit_depth_chroma };
        if ref_depth == bit_depth && matches!(combine, Combine::Default) {
            // §8.5.3.3.3–4: the full-pel left shifts cancel, leaving a
            // copy or a rounded average. Check chroma phases separately.
            let shift = if luma { 2 } else { 3 };
            let motion = |i: usize| if luma { lists[i].mv_l } else { lists[i].mv_c };
            let first = usize::from(!lists[0].pred_flag);
            let last = usize::from(lists[1].pred_flag);
            let (a, b) = (motion(first), motion(last));
            if (a[0] | a[1] | b[0] | b[1]) & ((1 << shift) - 1) == 0
                && let Some(reference) = &refs[first]
            {
                let pos = |mv: [i32; 2]| (x0 as i32 + (mv[0] >> shift), y0 as i32 + (mv[1] >> shift));
                let second = refs[1 - first].as_ref().map(|other| (other, pos(b)));
                let (dst, stride, (ox, oy)) = pic.plane_mut_origin(*plane);
                let offset = (y0 - oy) * stride + x0 - ox;
                if reference.predict_integer(pos(a), second, (w, h), &mut dst[offset..], stride) {
                    continue;
                }
            }
        }
        if ref_depth <= bit_depth && crate::inter_pred::mid_fits_16(bit_depth) {
            // The combine at 16-bit intermediate precision: the same
            // samples from narrower arrays.
            MC_SCRATCH16.with(|cell| {
                let mut guard = cell.borrow_mut();
                let (p0, p1) = &mut *guard;
                for (li, buf) in [&mut *p0, &mut *p1].into_iter().enumerate() {
                    let Some(rp) = refs[li].as_ref() else {
                        continue;
                    };
                    if buf.len() < w * h {
                        buf.resize(w * h, 0);
                    }
                    let buf = &mut buf[..w * h];
                    let mv_l = lists[li].mv_l;
                    let mv_c = lists[li].mv_c;
                    if luma {
                        crate::inter_pred::interp_luma_into16(
                            rp,
                            x_pb as i32 + (mv_l[0] >> 2),
                            y_pb as i32 + (mv_l[1] >> 2),
                            mv_l[0] & 3,
                            mv_l[1] & 3,
                            w,
                            h,
                            bit_depth,
                            buf,
                        );
                    } else {
                        crate::inter_pred::interp_chroma_into16(
                            rp,
                            x_pb as i32 / sw as i32 + (mv_c[0] >> 3),
                            y_pb as i32 / sh as i32 + (mv_c[1] >> 3),
                            mv_c[0] & 7,
                            mv_c[1] & 7,
                            w,
                            h,
                            bit_depth,
                            buf,
                        );
                    }
                }
                write_mc_block16(
                    pic,
                    *plane,
                    (x0, y0, w, h),
                    (lists[0].pred_flag, lists[1].pred_flag),
                    (&p0[..], &p1[..]),
                    combine,
                    bit_depth,
                );
            });
            continue;
        }
        MC_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (p0, p1) = &mut *guard;
            for (li, buf) in [&mut *p0, &mut *p1].into_iter().enumerate() {
                let Some(rp) = refs[li].as_ref() else {
                    continue;
                };
                if buf.len() < w * h {
                    buf.resize(w * h, 0);
                }
                let buf = &mut buf[..w * h];
                let mv_l = lists[li].mv_l;
                let mv_c = lists[li].mv_c;
                if luma {
                    // §8.5.3.3.3.1 eqs 8-214..8-217.
                    crate::inter_pred::interp_luma_into(
                        rp,
                        x_pb as i32 + (mv_l[0] >> 2),
                        y_pb as i32 + (mv_l[1] >> 2),
                        mv_l[0] & 3,
                        mv_l[1] & 3,
                        w,
                        h,
                        bit_depth,
                        buf,
                    );
                } else {
                    // Eqs 8-218..8-221.
                    crate::inter_pred::interp_chroma_into(
                        rp,
                        x_pb as i32 / sw as i32 + (mv_c[0] >> 3),
                        y_pb as i32 / sh as i32 + (mv_c[1] >> 3),
                        mv_c[0] & 7,
                        mv_c[1] & 7,
                        w,
                        h,
                        bit_depth,
                        buf,
                    );
                }
            }
            write_mc_block(
                pic,
                *plane,
                (x0, y0, w, h),
                (lists[0].pred_flag, lists[1].pred_flag),
                (&p0[..], &p1[..]),
                combine,
                bit_depth,
            );
        });
    }
    Ok(())
}

/// The §8.5.3.3.4 combine (default, eqs 8-262..8-264, or explicit, eqs
/// 8-265..8-277) of 16-bit intermediate arrays — which hold
/// `predSample − MID_BIAS` — and `Clip1`, into the picture.
#[allow(clippy::too_many_arguments)]
fn write_mc_block16(
    pic: &mut Picture,
    plane: Plane,
    (x0, y0, w, h): (usize, usize, usize, usize),
    flags: (bool, bool),
    (p0, p1): (&[i16], &[i16]),
    combine: Combine,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let bias = crate::inter_pred::MID_BIAS;
    let (buf, stride, (ox, oy)) = pic.plane_mut_origin(plane);
    let (x0, y0) = (x0 - ox, y0 - oy);
    let bi = flags.0 && flags.1;
    let a_all = if flags.0 { p0 } else { p1 };
    #[inline(always)]
    fn row<F: Fn(i32, i32) -> i32>(d: &mut [u16], a: &[i16], b: &[i16], f: F) {
        for ((d, &pa), &pb) in d.iter_mut().zip(a).zip(b) {
            *d = f(i32::from(pa), i32::from(pb)) as u16;
        }
    }
    let shift1 = core::cmp::max(2, 14 - i32::from(bit_depth));
    if matches!(combine, Combine::Default) {
        // The default combine in 16-bit lanes.
        let k = (bias + (1i32 << (shift1 - 1))) as i16;
        for y in 0..h {
            let o = (y0 + y) * stride + x0;
            let a = &a_all[y * w..(y + 1) * w];
            let b = bi.then(|| &p1[y * w..(y + 1) * w]);
            default_combine_row16(
                &mut buf[o..o + w],
                a,
                b,
                None,
                k,
                shift1 as u32,
                max_val as i16,
            );
        }
        return;
    }
    for y in 0..h {
        let o = (y0 + y) * stride + x0;
        let d = &mut buf[o..o + w];
        let a = &a_all[y * w..(y + 1) * w];
        let b = if bi { &p1[y * w..(y + 1) * w] } else { a };
        match combine {
            Combine::Default => unreachable!(),
            Combine::Explicit(denom, w0, o0, w1, o1) => {
                // 64-bit products, as the wide form.
                let log2_wd = i64::from(denom) + i64::from(shift1);
                let mv = i64::from(max_val);
                let (w0, o0, w1, o1) = (i64::from(w0), i64::from(o0), i64::from(w1), i64::from(o1));
                let bias = i64::from(bias);
                if bi {
                    let round = (o0 + o1 + 1) << log2_wd;
                    row(d, a, b, |pa, pb| {
                        (((i64::from(pa) + bias) * w0 + (i64::from(pb) + bias) * w1 + round)
                            >> (log2_wd + 1))
                            .clamp(0, mv) as i32
                    });
                } else {
                    let (wx, ox_) = if flags.0 { (w0, o0) } else { (w1, o1) };
                    let round = 1i64 << (log2_wd - 1);
                    row(d, a, b, |pa, _| {
                        ((((i64::from(pa) + bias) * wx + round) >> log2_wd) + ox_).clamp(0, mv)
                            as i32
                    });
                }
            }
        }
    }
}

/// One row of the §8.5.3.3.4.2 default combine (eqs 8-262..8-264) of
/// 16-bit intermediate samples (`predSample − MID_BIAS`) and `Clip1`,
/// entirely in 16-bit arithmetic. `k` is `MID_BIAS + ( 1 << ( shift1 − 1 ) )`,
/// `max` the largest sample value (at most 12 bits).
#[inline(always)]
fn default_combine_row16(
    d: &mut [u16],
    a: &[i16],
    b: Option<&[i16]>,
    res: Option<&[i32]>,
    k: i16,
    shift1: u32,
    max: i16,
) {
    #[inline(always)]
    fn pred(x: i16, k: i16, shift1: u32, max: i16) -> i16 {
        (x.saturating_add(k) >> shift1).clamp(0, max)
    }
    #[inline(always)]
    fn half_sum(a: i16, b: i16) -> i16 {
        ((i32::from(a) + i32::from(b)) >> 1) as i16
    }
    #[inline(always)]
    fn add_res(p: i16, r: i32, max: i16) -> u16 {
        (p + r.clamp(-i32::from(max), i32::from(max)) as i16).clamp(0, max) as u16
    }
    // `N` samples at once, one operation per pass over the lanes (each
    // pass is one vector instruction).
    #[inline(always)]
    fn lanes<const N: usize>(
        d: &mut [u16; N],
        a: &[i16; N],
        b: Option<&[i16; N]>,
        r: Option<&[i32; N]>,
        k: i16,
        shift1: u32,
        max: i16,
    ) {
        let mut x = *a;
        if let Some(b) = b {
            for (x, &b) in x.iter_mut().zip(b) {
                *x = half_sum(*x, b);
            }
        }
        for x in &mut x {
            *x = x.saturating_add(k);
        }
        for x in &mut x {
            *x >>= shift1;
        }
        for x in &mut x {
            *x = (*x).clamp(0, max);
        }
        if let Some(r) = r {
            let mut r16 = [0i16; N];
            for (o, &r) in r16.iter_mut().zip(r) {
                *o = r.clamp(-i32::from(max), i32::from(max)) as i16;
            }
            for (x, &r) in x.iter_mut().zip(&r16) {
                *x += r;
            }
            for x in &mut x {
                *x = (*x).clamp(0, max);
            }
        }
        for (d, &x) in d.iter_mut().zip(&x) {
            *d = x as u16;
        }
    }
    let w = d.len();
    let a = &a[..w];
    let b = b.map(|b| &b[..w]);
    let res = res.map(|r| &r[..w]);
    if w >= 32 {
        match (b, res) {
            (None, None) => {
                for (d, &a) in d.iter_mut().zip(a) {
                    *d = pred(a, k, shift1, max) as u16;
                }
            }
            (None, Some(r)) => {
                for ((d, &a), &r) in d.iter_mut().zip(a).zip(r) {
                    *d = add_res(pred(a, k, shift1, max), r, max);
                }
            }
            (Some(b), None) => {
                for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
                    *d = pred(half_sum(a, b), k, shift1, max) as u16;
                }
            }
            (Some(b), Some(r)) => {
                for (((d, &a), &b), &r) in d.iter_mut().zip(a).zip(b).zip(r) {
                    *d = add_res(pred(half_sum(a, b), k, shift1, max), r, max);
                }
            }
        }
        return;
    }
    let mut x = 0;
    while x + 8 <= w {
        lanes::<8>(
            (&mut d[x..x + 8]).try_into().expect("lanes"),
            a[x..x + 8].try_into().expect("lanes"),
            b.map(|b| b[x..x + 8].try_into().expect("lanes")),
            res.map(|r| r[x..x + 8].try_into().expect("lanes")),
            k,
            shift1,
            max,
        );
        x += 8;
    }
    if x + 4 <= w {
        lanes::<4>(
            (&mut d[x..x + 4]).try_into().expect("lanes"),
            a[x..x + 4].try_into().expect("lanes"),
            b.map(|b| b[x..x + 4].try_into().expect("lanes")),
            res.map(|r| r[x..x + 4].try_into().expect("lanes")),
            k,
            shift1,
            max,
        );
        x += 4;
    }
    while x < w {
        let p = pred(b.map_or(a[x], |b| half_sum(a[x], b[x])), k, shift1, max);
        d[x] = match res {
            Some(r) => add_res(p, r[x], max),
            None => p as u16,
        };
        x += 1;
    }
}

/// Combine the intermediate arrays per §8.5.3.3.4 (default or
/// explicit) and `Clip1` into the picture.
#[allow(clippy::too_many_arguments)]
fn write_mc_block(
    pic: &mut Picture,
    plane: Plane,
    (x0, y0, w, h): (usize, usize, usize, usize),
    flags: (bool, bool),
    (p0, p1): (&[i32], &[i32]),
    combine: Combine,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let (buf, stride, (ox, oy)) = pic.plane_mut_origin(plane);
    #[inline(always)]
    fn rows<F: Fn(i32, i32) -> i32>(
        buf: &mut [u16],
        stride: usize,
        (x0, y0, w, h): (usize, usize, usize, usize),
        (p0, p1): (&[i32], &[i32]),
        f: F,
    ) {
        for y in 0..h {
            let o = (y0 + y) * stride + x0;
            let row = &mut buf[o..o + w];
            let a = p0.get(y * w..(y + 1) * w).unwrap_or(&[]);
            let b = p1.get(y * w..(y + 1) * w).unwrap_or(&[]);
            let (a, b) = match (a.is_empty(), b.is_empty()) {
                (true, _) => (b, b),
                (_, true) => (a, a),
                _ => (a, b),
            };
            for ((d, &pa), &pb) in row.iter_mut().zip(a).zip(b) {
                *d = f(pa, pb) as u16;
            }
        }
    }
    let rect = (x0 - ox, y0 - oy, w, h);
    let (p0, p1) = match flags {
        (true, true) => (p0, p1),
        (true, false) => (p0, &[][..]),
        _ => (&[][..], p1),
    };
    match combine {
        Combine::Default => {
            let shift1 = core::cmp::max(2, 14 - i32::from(bit_depth));
            let shift2 = core::cmp::max(3, 15 - i32::from(bit_depth));
            let offset1 = 1i32 << (shift1 - 1);
            let offset2 = 1i32 << (shift2 - 1);
            if flags.0 && flags.1 {
                rows(buf, stride, rect, (p0, p1), |a, b| {
                    ((a + b + offset2) >> shift2).clamp(0, max_val)
                });
            } else {
                rows(buf, stride, rect, (p0, p1), |a, _| {
                    ((a + offset1) >> shift1).clamp(0, max_val)
                });
            }
        }
        Combine::Explicit(denom, w0, o0, w1, o1) => {
            let shift1 = core::cmp::max(2, 14 - i64::from(bit_depth));
            let log2_wd = i64::from(denom) + shift1;
            let mv = i64::from(max_val);
            let (w0, o0, w1, o1) = (i64::from(w0), i64::from(o0), i64::from(w1), i64::from(o1));
            match flags {
                (true, true) => {
                    let round = (o0 + o1 + 1) << log2_wd;
                    rows(buf, stride, rect, (p0, p1), |a, b| {
                        ((i64::from(a) * w0 + i64::from(b) * w1 + round) >> (log2_wd + 1))
                            .clamp(0, mv) as i32
                    });
                }
                _ => {
                    let (w, o) = if flags.0 { (w0, o0) } else { (w1, o1) };
                    let round = 1i64 << (log2_wd - 1);
                    rows(buf, stride, rect, (p0, p1), |a, _| {
                        (((i64::from(a) * w + round) >> log2_wd) + o).clamp(0, mv) as i32
                    });
                }
            }
        }
    }
}

/// §8.6.7 — add the `w × h` row-major `residual` onto the samples of
/// `plane` from `(x0, y0)`: `recSamples = Clip1( predSamples + resSamples
/// )`.
fn add_residual(
    pic: &mut Picture,
    plane: Plane,
    (x0, y0): (usize, usize),
    (w, h): (usize, usize),
    residual: &[i32],
) {
    if w == 0 {
        return;
    }
    let max = (1i32 << pic.bit_depth(plane)) - 1;
    let (buf, stride, (ox, oy)) = pic.plane_mut_origin(plane);
    for (y, r) in residual[..w * h].chunks_exact(w).enumerate() {
        let o = (y0 + y - oy) * stride + (x0 - ox);
        let dst_row = &mut buf[o..o + w];
        if !crate::simd::add_residual_row(dst_row, r, max) {
            for (d, &r) in dst_row.iter_mut().zip(r) {
                *d = (i32::from(*d) + r).clamp(0, max) as u16;
            }
        }
    }
}

/// [`add_residual`] for the `n × n` residual `block` of component `c` at
/// component position `at` (chroma-subsampled for Cb / Cr).
fn add_block(pic: &mut Picture, c: TfComponent, at: (usize, usize), n: usize, block: &[i32]) {
    let plane = match c {
        TfComponent::Luma => Plane::Luma,
        TfComponent::Cb => Plane::Cb,
        TfComponent::Cr => Plane::Cr,
    };
    add_residual(pic, plane, at, (n, n), block);
}

/// Map an `IpComponent` for the plane / cIdx pair.
#[inline]
fn ip_component_of(cidx: TfComponent) -> IpComponent {
    match cidx {
        TfComponent::Luma => IpComponent::Luma,
        TfComponent::Cb => IpComponent::Cb,
        TfComponent::Cr => IpComponent::Cr,
    }
}

/// §8.6.7 — add one inter coding unit's residual onto its prediction in
/// `pic`: §8.6.2 (the `MODE_INTER` path) for each transform block of the
/// §7.3.8.8 transform `tree` rooted at the luma coding block `(x_cb,
/// y_cb)` of side `1 << log2_cb_size`. The transform blocks tile the
/// coding block without overlap, so each sample receives its one
/// residual. `qp_y` is the CU's §8.6.1 `QpY`.
///
/// # Errors
/// Propagates [`ReconError::Transform`] from the §8.6.2 inverse transform.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_cu_residual(
    pic: &mut Picture,
    params: &ReconParams,
    tree: &TransformTree,
    x_cb: usize,
    y_cb: usize,
    log2_cb_size: u32,
    qp_y: i32,
    transquant_bypass: bool,
) -> Result<(), ReconError> {
    let walk = ResidualWalk {
        params,
        qp_y,
        transquant_bypass,
    };
    walk.tree(pic, tree, x_cb, y_cb, log2_cb_size)
}

/// The CU-constant inputs of the inter residual walk.
struct ResidualWalk<'a> {
    params: &'a ReconParams,
    qp_y: i32,
    transquant_bypass: bool,
}

impl ResidualWalk<'_> {
    /// Walk a transform-tree node, adding each leaf's residual blocks
    /// onto `pic`.
    fn tree(
        &self,
        pic: &mut Picture,
        tree: &TransformTree,
        x0: usize,
        y0: usize,
        log2_trafo_size: u32,
    ) -> Result<(), ReconError> {
        let &Self {
            params,
            qp_y,
            transquant_bypass,
        } = self;
        match tree {
            TransformTree::Split { children, .. } => {
                let half = 1usize << (log2_trafo_size - 1);
                let offsets = [(0, 0), (half, 0), (0, half), (half, half)];
                for (child, (dx, dy)) in children.iter().zip(offsets) {
                    self.tree(pic, child, x0 + dx, y0 + dy, log2_trafo_size - 1)?;
                }
                Ok(())
            }
            TransformTree::Leaf { unit, .. } => {
                let n_tbs = 1usize << log2_trafo_size;
                // §7.4.9.10 — thread the CuQpOffsetCb / CuQpOffsetCr state
                // in decode order on the inter residual path too.
                if let Some(off) = &unit.cu_chroma_qp_offset {
                    apply_cu_chroma_qp_offset(params, off);
                }
                // §8.5.4.1 step 4 — a tu_residual_act_flag == 1 unit
                // (4:4:4) derives all three co-located residual arrays
                // (ACT-adjusted qP), applies cross-component prediction,
                // then the §8.6.8.2 inverse colour transform, before the
                // arrays are added onto the prediction.
                if unit.tu_residual_act_flag == 1 && params.chroma_array_type == 3 {
                    // A cbf-clear component still takes part as a zero
                    // array of `nTbS²` samples; a coded one is its
                    // block's size.
                    let luma = unit.residual_luma.as_ref();
                    let coded_cb = unit.residual_cb.first().filter(|_| unit.cbf_cb_halves[0]);
                    let coded_cr = unit.residual_cr.first().filter(|_| unit.cbf_cr_halves[0]);
                    let len = |rb: Option<&crate::residual::ResidualBlock>| {
                        rb.map_or(n_tbs * n_tbs, |rb| rb.size() * rb.size())
                    };
                    let lens = [len(luma), len(coded_cb), len(coded_cr)];
                    return with_residual_arrays(
                        lens,
                        |[r_y, r_cb, r_cr]| -> Result<(), ReconError> {
                            if let Some(rb) = luma {
                                inter_residual_block_into(
                                    params,
                                    rb,
                                    TfComponent::Luma,
                                    luma_qp_act(params, qp_y),
                                    transquant_bypass,
                                    r_y,
                                )?;
                            }
                            for (r, rb, cidx) in [
                                (&mut *r_cb, coded_cb, TfComponent::Cb),
                                (&mut *r_cr, coded_cr, TfComponent::Cr),
                            ] {
                                if let Some(rb) = rb {
                                    inter_residual_block_into(
                                        params,
                                        rb,
                                        cidx,
                                        chroma_qp_act(params, qp_y, cidx, true),
                                        transquant_bypass,
                                        r,
                                    )?;
                                }
                            }
                            for (r, ccp) in [
                                (&mut *r_cb, unit.cross_comp_pred_cb.as_ref()),
                                (&mut *r_cr, unit.cross_comp_pred_cr.as_ref()),
                            ] {
                                if let Some(c) =
                                    CcpInput::resolve(params.chroma_array_type, ccp, Some(&*r_y))
                                {
                                    apply_cross_comp_pred(
                                        r,
                                        c.luma_residual,
                                        c.res_scale_val,
                                        params.bit_depth_luma,
                                        params.bit_depth_chroma,
                                    );
                                }
                            }
                            crate::transform::act_inverse(
                                r_y,
                                r_cb,
                                r_cr,
                                params.bit_depth_luma,
                                params.bit_depth_chroma,
                                params.extended_precision,
                                transquant_bypass,
                            );
                            add_block(pic, TfComponent::Luma, (x0, y0), n_tbs, r_y);
                            add_block(pic, TfComponent::Cb, (x0, y0), n_tbs, r_cb);
                            add_block(pic, TfComponent::Cr, (x0, y0), n_tbs, r_cr);
                            Ok(())
                        },
                    );
                }
                if unit.cross_comp_pred_cb.is_none() && unit.cross_comp_pred_cr.is_none() {
                    std::thread_local! {
                        static INTER_RES_BUF: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(Vec::new()) };
                    }
                    return INTER_RES_BUF.with(|cell| -> Result<(), ReconError> {
                        let mut buf = cell.borrow_mut();
                        if buf.len() < 1024 {
                            buf.resize(1024, 0);
                        }
                        if let Some(rb) = &unit.residual_luma {
                            let out = &mut buf[..n_tbs * n_tbs];
                            inter_residual_block_into(
                                params,
                                rb,
                                TfComponent::Luma,
                                luma_qp(params, qp_y),
                                transquant_bypass,
                                out,
                            )?;
                            add_block(pic, TfComponent::Luma, (x0, y0), n_tbs, out);
                        }
                        if params.chroma_array_type != 0 {
                            let (sw, sh) = sub_wh_c(params.chroma_array_type);
                            let (xb, yb) = if log2_trafo_size == 2 && params.chroma_array_type != 3
                            {
                                (x0 & !7, y0 & !7)
                            } else {
                                (x0, y0)
                            };
                            for (cidx, blocks) in [
                                (TfComponent::Cb, &unit.residual_cb),
                                (TfComponent::Cr, &unit.residual_cr),
                            ] {
                                let halves = if matches!(cidx, TfComponent::Cb) {
                                    unit.cbf_cb_halves
                                } else {
                                    unit.cbf_cr_halves
                                };
                                let mut next = 0;
                                let count = if params.chroma_array_type == 2 { 2 } else { 1 };
                                for (v, &coded) in halves.iter().enumerate().take(count) {
                                    if !coded {
                                        continue;
                                    }
                                    let Some(rb) = blocks.get(next) else {
                                        break;
                                    };
                                    next += 1;
                                    let n = rb.size();
                                    let out = &mut buf[..n * n];
                                    inter_residual_block_into(
                                        params,
                                        rb,
                                        cidx,
                                        chroma_qp(params, qp_y, cidx),
                                        transquant_bypass,
                                        out,
                                    )?;
                                    add_block(pic, cidx, (xb / sw, yb / sh + v * n), n, out);
                                }
                            }
                        }
                        Ok(())
                    });
                }
                // Luma residual (§8.6.2 with the MODE_INTER path). The
                // array is kept for the §8.5.4.3 step-5 cross-component
                // prediction of this unit's chroma blocks (4:4:4).
                let luma = unit.residual_luma.as_ref();
                let luma_len = luma.map_or(0, |rb| rb.size() * rb.size());
                with_residual_arrays([luma_len], |[luma_buf]| -> Result<(), ReconError> {
                    let luma_res = match luma {
                        Some(rb) => {
                            let qp = luma_qp(params, qp_y);
                            inter_residual_block_into(
                                params,
                                rb,
                                TfComponent::Luma,
                                qp,
                                transquant_bypass,
                                luma_buf,
                            )?;
                            add_block(pic, TfComponent::Luma, (x0, y0), n_tbs, luma_buf);
                            Some(&*luma_buf)
                        }
                        None => None,
                    };
                    // Chroma residuals, positioned at the chroma-subsampled
                    // coordinates of this luma node. §7.3.8.10 deferred
                    // chroma: a 4×4 luma leaf (ChromaArrayType != 3)
                    // carries no chroma of its own — the blkIdx == 3 child
                    // holds the PARENT node's chroma blocks, positioned at
                    // ( xBase, yBase ), the 8×8 parent's top-left (x0 / y0
                    // with the low 3 bits cleared).
                    if params.chroma_array_type != 0 {
                        let (x_base, y_base) =
                            if log2_trafo_size == 2 && params.chroma_array_type != 3 {
                                (x0 & !7, y0 & !7)
                            } else {
                                (x0, y0)
                            };
                        let (sw, sh) = sub_wh_c(params.chroma_array_type);
                        let (xc, yc) = (x_base / sw, y_base / sh);
                        let ccp_cb = CcpInput::resolve(
                            params.chroma_array_type,
                            unit.cross_comp_pred_cb.as_ref(),
                            luma_res,
                        );
                        let ccp_cr = CcpInput::resolve(
                            params.chroma_array_type,
                            unit.cross_comp_pred_cr.as_ref(),
                            luma_res,
                        );
                        for (cidx, blocks, halves, ccp) in [
                            (
                                TfComponent::Cb,
                                &unit.residual_cb,
                                unit.cbf_cb_halves,
                                ccp_cb,
                            ),
                            (
                                TfComponent::Cr,
                                &unit.residual_cr,
                                unit.cbf_cr_halves,
                                ccp_cr,
                            ),
                        ] {
                            add_chroma_residual_blocks(
                                params,
                                blocks,
                                halves,
                                cidx,
                                chroma_qp(params, qp_y, cidx),
                                transquant_bypass,
                                xc,
                                yc,
                                n_tbs,
                                ccp,
                                pic,
                            )?;
                        }
                    }
                    Ok(())
                })
            }
        }
    }
}

/// Add a transform unit's chroma residual blocks onto `pic`. The
/// `ChromaArrayType == 2` lower-half companion (when present as a second
/// block) is positioned `1 << log2TrafoSizeC` samples below the first.
///
/// `n_tbs_c` is the §7.3.8.10 chroma transform-block side of this unit
/// (equal to the luma side for 4:4:4) — needed when a `ccp` residual
/// modification must materialize a block whose cbf is clear. `ccp`
/// carries the §8.5.4.3 step-5 cross-component prediction input.
#[allow(clippy::too_many_arguments)]
fn add_chroma_residual_blocks(
    params: &ReconParams,
    blocks: &[crate::residual::ResidualBlock],
    coded_halves: [bool; 2],
    cidx: TfComponent,
    qp: u32,
    transquant_bypass: bool,
    xc: usize,
    yc: usize,
    n_tbs_c: usize,
    ccp: Option<CcpInput<'_>>,
    pic: &mut Picture,
) -> Result<(), ReconError> {
    // §7.3.8.10 codes the halves upper-then-lower, each gated on its
    // own cbf. The stacked pair exists ONLY for ChromaArrayType == 2
    // (§8.5.4.3: blkIdx proceeds over 0..( ChromaArrayType == 2 ? 1 :
    // 0 )) — 4:4:4 also has SubHeightC == 1 but codes a single chroma
    // block per transform unit, so keying on `sub_h` alone would
    // synthesize a phantom second block one TU-height below (visible
    // as a spurious §8.6.6 cross-component application on 4:4:4
    // cbf-clear blocks).
    let mut next_block = 0usize;
    let halves = if params.chroma_array_type == 2 { 2 } else { 1 };
    for (v, &coded) in coded_halves.iter().enumerate().take(halves) {
        let block = if coded {
            let Some(rb) = blocks.get(next_block) else {
                break;
            };
            next_block += 1;
            Some(rb)
        } else if ccp.is_some() {
            // §8.5.4.3 step 5 applies to every chroma transform block
            // of the unit; a cbf-clear block starts from zeros.
            None
        } else {
            continue;
        };
        let n = block.map_or(n_tbs_c, |rb| rb.size());
        with_block_buf(n, |buf| -> Result<(), ReconError> {
            let res = &mut buf[..(n * n).min(1024)];
            if let Some(rb) = block {
                inter_residual_block_into(params, rb, cidx, qp, transquant_bypass, res)?;
            }
            if let Some(c) = ccp {
                apply_cross_comp_pred(
                    res,
                    c.luma_residual,
                    c.res_scale_val,
                    params.bit_depth_luma,
                    params.bit_depth_chroma,
                );
            }
            let by = if v == 1 { yc + n } else { yc };
            add_block(pic, cidx, (xc, by), n, res);
            Ok(())
        })?;
    }
    Ok(())
}

/// [`inter_residual_block_into`] into a fresh array.
#[cfg(test)]
fn inter_residual_block(
    params: &ReconParams,
    rb: &crate::residual::ResidualBlock,
    cidx: TfComponent,
    qp: u32,
    transquant_bypass: bool,
) -> Result<Vec<i32>, ReconError> {
    let mut r = vec![0i32; rb.size() * rb.size()];
    inter_residual_block_into(params, rb, cidx, qp, transquant_bypass, &mut r)?;
    Ok(r)
}

/// §8.6.2 — dequantize + inverse-transform one residual block in the
/// `MODE_INTER` path into `r` (`nTbS²` samples; the §8.6.4 `trType`
/// selection always picks DCT-II for inter, vs. the §8.6.4.1 DST-VII gate
/// that only fires for 4×4 luma intra).
pub(crate) fn inter_residual_block_into(
    params: &ReconParams,
    rb: &crate::residual::ResidualBlock,
    cidx: TfComponent,
    qp: u32,
    transquant_bypass: bool,
    r: &mut [i32],
) -> Result<(), ReconError> {
    let n_tbs = rb.size();
    let bit_depth = match cidx {
        TfComponent::Luma => params.bit_depth_luma,
        TfComponent::Cb | TfComponent::Cr => params.bit_depth_chroma,
    };
    let bp = BlockParams {
        n_tbs,
        q_p: qp,
        component: cidx,
        pred_mode: PredMode::Inter,
        bit_depth,
        extended_precision: params.extended_precision,
        transquant_bypass,
        transform_skip: rb.transform_skip,
        transform_skip_rotation_enabled: params.transform_skip_rotation_enabled,
    };
    let m = scaling_matrix(params, n_tbs, PredMode::Inter, cidx, rb.transform_skip);
    let extent = residual_support(rb);
    residual_block_into_with_extent(&rb.levels, m, bp, extent, r)?;
    // §8.5.4.2 step 3 / §8.5.4.3 step 4: when explicit_rdpcm_flag is 1,
    // the §8.6.5 directional residual modification is invoked with
    // mDir = explicit_rdpcm_dir_flag (0 horizontal, 1 vertical).
    if rb.explicit_rdpcm_flag {
        rdpcm_accumulate(r, n_tbs, rb.explicit_rdpcm_dir_flag);
    }
    Ok(())
}

/// DC is the first cell in every supported scan; other scans may visit
/// columns or rows beyond the last cell, so conservatively retain the block.
fn residual_support(rb: &crate::residual::ResidualBlock) -> Option<(usize, usize)> {
    if rb.last_sig_coeff_x == 0 && rb.last_sig_coeff_y == 0 {
        Some((1, 1))
    } else if rb.last_sig_coeff_x < 4 && rb.last_sig_coeff_y < 4 {
        let n = rb.size();
        let mut cols = 1usize;
        let mut rows = 1usize;
        for y in 0..4.min(n) {
            let row = &rb.levels[y * n..y * n + 4.min(n)];
            for (x, &v) in row.iter().enumerate() {
                if v != 0 {
                    cols = cols.max(x + 1);
                    rows = y + 1;
                }
            }
        }
        Some((cols, rows))
    } else {
        None
    }
}

/// Per-picture intra-reconstruction neighbour state — the §8.4.2
/// `IntraPredModeY` field plus the §6.4.1 picture tiling that resolves
/// neighbour availability.
///
/// One [`ReconCtx`] is shared across every CTU of a slice so the §8.4.2
/// most-probable-mode derivation sees the actual left / above neighbour
/// modes (rather than the flat-single-CU `INTRA_DC` assumption). Build it
/// with [`ReconCtx::new`]; reconstruct each CTU in tile-scan order with
/// [`reconstruct_intra_ctu_ctx`].
#[derive(Debug)]
pub struct ReconCtx {
    field: IntraModeField,
    tiling: PictureTiling,
    /// `SliceAddrRs[ ctbAddrRs ]` — the raster address of the first CTB
    /// of the independent slice segment that owns each CTB. All-zero for a
    /// single-slice picture; the multi-slice driver populates it so the
    /// §6.4.1 z-scan availability denies neighbours across slice
    /// boundaries.
    slice_addr_rs: Vec<u32>,
    /// §8.6.1 per-picture luma-QP derivation state (`None` for the
    /// standalone per-CTU helpers, which fall back to the
    /// `qPY_PRED == SliceQpY` single-QG shortcut).
    qp: Option<QpState>,
    /// `constrained_intra_pred_flag` (§8.4.4.2.1) — when set, reference
    /// samples from non-`MODE_INTRA` coding units are "not available
    /// for intra prediction".
    constrained_intra: bool,
    /// The unfiltered last line of the CTB row above the one being
    /// reconstructed, per plane as `(plane row, samples)`: a row-
    /// progressive decode deblocks that row before this one predicts
    /// from it, so §8.4.4.2 reads its pre-filter samples from here.
    unfiltered_above: Option<[(usize, Vec<u16>); 3]>,
}

/// §8.6.1 quantization-parameter derivation state: the per-4×4 `QpY`
/// map (feeding the `qPY_A` / `qPY_B` neighbour reads and the §8.7.2
/// deblocking QP), the decode-order `qPY_PREV` thread, and the current
/// quantization group.
#[derive(Debug)]
struct QpState {
    /// Per-4×4-cell `QpY` (the stored rows `origin_cells ..`).
    map: Vec<i8>,
    w_cells: usize,
    h_cells: usize,
    /// First stored cell row (a wavefront band) — the §8.6.1 neighbour
    /// reads are same-CTB gated, so a band needs no halo.
    origin_cells: usize,
    rows_cells: usize,
    /// First stored cell column and stored width (a tile band).
    origin_cells_x: usize,
    cols_cells: usize,
    /// `Log2MinCuQpDeltaSize`.
    qg_log2: u32,
    /// `CtbLog2SizeY` (the §8.6.1 same-CTB gate on `qPY_A` / `qPY_B`).
    ctb_log2: u32,
    /// `SliceQpY`.
    slice_qp_y: i32,
    /// `QpBdOffsetY`.
    qp_bd_offset_y: i32,
    /// `QpY` of the most recent coding unit (becomes `qPY_PREV` when the
    /// next quantization group starts). `None` before the first QG of
    /// the slice.
    last_cu_qp: Option<i32>,
    /// The current quantization group's grid cell + its `qPY_PRED`.
    cur_qg: Option<(usize, usize)>,
    cur_pred: i32,
    /// `CuQpDeltaVal` accumulated for the current QG (0 until a CU in
    /// the group carries the decoded delta).
    cur_delta: i32,
    /// The most recent CU origin `derive_cu_qp` resolved (idempotence
    /// guard: the intra path may query the same CU twice).
    last_cu: Option<(usize, usize)>,
    last_qp: i32,
}

impl QpState {
    /// Stored index of the cell covering a luma location, `None`
    /// outside a band's stored rectangle.
    fn cell(&self, x: usize, y: usize) -> Option<usize> {
        let by = (y >> 2).min(self.h_cells - 1);
        let bx = (x >> 2).min(self.w_cells - 1);
        if by < self.origin_cells
            || by >= self.origin_cells + self.rows_cells
            || bx < self.origin_cells_x
            || bx >= self.origin_cells_x + self.cols_cells
        {
            return None;
        }
        Some((by - self.origin_cells) * self.cols_cells + (bx - self.origin_cells_x))
    }

    /// `QpY` of the cell covering a luma location (`SliceQpY` outside a
    /// band's stored rectangle — such a neighbour is in another tile /
    /// row and never a §8.6.1 predictor; the deblocking p-side QP comes
    /// from the merged map).
    fn qp_at(&self, x: usize, y: usize) -> i32 {
        self.cell(x, y)
            .map_or(self.slice_qp_y, |c| i32::from(self.map[c]))
    }
}

impl ReconCtx {
    /// Keep the unfiltered last line of each plane's CTB row above (see
    /// the `unfiltered_above` field): `lines[plane] = (plane row,
    /// samples)`.
    pub(crate) fn set_unfiltered_above(&mut self, lines: [(usize, Vec<u16>); 3]) {
        self.unfiltered_above = Some(lines);
    }

    /// The saved lines' buffers back, for reuse.
    pub(crate) fn take_unfiltered_above(&mut self) -> Option<[(usize, Vec<u16>); 3]> {
        self.unfiltered_above.take()
    }

    /// Build the neighbour context for a `pic_width` × `pic_height` luma
    /// picture with the given `CtbLog2SizeY` / `MinTbLog2SizeY` and tile
    /// layout.
    ///
    /// # Errors
    /// Propagates [`crate::availability::AvailabilityError`] (wrapped in
    /// [`ReconError::Tiling`]) when the geometry is degenerate.
    pub fn new(
        pic_width_luma: usize,
        pic_height_luma: usize,
        ctb_log2_size_y: u32,
        min_tb_log2_size_y: u32,
        tiles: &crate::availability::TilingParams,
    ) -> Result<Self, ReconError> {
        let ctb_size = 1usize << ctb_log2_size_y;
        let pic_w_ctbs = pic_width_luma.div_ceil(ctb_size) as u32;
        let pic_h_ctbs = pic_height_luma.div_ceil(ctb_size) as u32;
        let tiling = PictureTiling::new(
            pic_w_ctbs,
            pic_h_ctbs,
            pic_width_luma as u32,
            pic_height_luma as u32,
            ctb_log2_size_y,
            min_tb_log2_size_y,
            tiles,
        )
        .map_err(ReconError::Tiling)?;
        Ok(Self {
            field: IntraModeField::new(pic_width_luma, pic_height_luma, ctb_log2_size_y),
            tiling,
            slice_addr_rs: vec![0u32; (pic_w_ctbs * pic_h_ctbs) as usize],
            qp: None,
            constrained_intra: false,
            unfiltered_above: None,
        })
    }

    /// [`Self::new`] for a wavefront row band: the intra-mode field and
    /// the QP map store only the min-block rows covering luma rows
    /// `y_origin_luma .. y_origin_luma + band_rows_luma` (the band
    /// includes the four-line halo above the CTB row the §8.4.4.2.1
    /// constrained-intra gate reads); the slice-address map stays
    /// picture-wide.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_band(
        pic_width_luma: usize,
        pic_height_luma: usize,
        ctb_log2_size_y: u32,
        min_tb_log2_size_y: u32,
        tiles: &crate::availability::TilingParams,
        y_origin_luma: usize,
        band_rows_luma: usize,
    ) -> Result<Self, ReconError> {
        Self::new_rect_band(
            pic_width_luma,
            pic_height_luma,
            ctb_log2_size_y,
            min_tb_log2_size_y,
            tiles,
            (0, y_origin_luma, pic_width_luma, band_rows_luma),
        )
    }

    /// [`Self::new_band`] for a rectangle (a tile of the tile-parallel
    /// decoder): the cell maps store the luma rectangle `rect`.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_rect_band(
        pic_width_luma: usize,
        pic_height_luma: usize,
        ctb_log2_size_y: u32,
        min_tb_log2_size_y: u32,
        tiles: &crate::availability::TilingParams,
        rect: (usize, usize, usize, usize),
    ) -> Result<Self, ReconError> {
        let ctb_size = 1usize << ctb_log2_size_y;
        let pic_w_ctbs = pic_width_luma.div_ceil(ctb_size) as u32;
        let pic_h_ctbs = pic_height_luma.div_ceil(ctb_size) as u32;
        let tiling = PictureTiling::new(
            pic_w_ctbs,
            pic_h_ctbs,
            pic_width_luma as u32,
            pic_height_luma as u32,
            ctb_log2_size_y,
            min_tb_log2_size_y,
            tiles,
        )
        .map_err(ReconError::Tiling)?;
        Ok(Self {
            field: IntraModeField::new_rect_band(
                pic_width_luma,
                pic_height_luma,
                ctb_log2_size_y,
                rect,
            ),
            tiling,
            slice_addr_rs: vec![0u32; (pic_w_ctbs * pic_h_ctbs) as usize],
            qp: None,
            constrained_intra: false,
            unfiltered_above: None,
        })
    }

    /// The intra-mode field (the wavefront halo exchange reads / writes
    /// its min-block rows).
    pub(crate) fn intra_field_mut(&mut self) -> &mut IntraModeField {
        &mut self.field
    }

    /// The intra-mode field, read-only.
    pub(crate) fn intra_field(&self) -> &IntraModeField {
        &self.field
    }

    /// The stored `QpY` cells of cell row `by` (absolute).
    pub(crate) fn qp_row(&self, by: usize) -> Option<&[i8]> {
        self.qp.as_ref().map(|q| {
            let r = by - q.origin_cells;
            &q.map[r * q.cols_cells..(r + 1) * q.cols_cells]
        })
    }

    /// Enable the §8.4.4.2.1 `constrained_intra_pred_flag` gate:
    /// reference samples whose covering coding unit is not
    /// `MODE_INTRA` are treated as "not available for intra
    /// prediction" (they substitute per §8.4.4.2.2).
    pub fn set_constrained_intra(&mut self, on: bool) {
        self.constrained_intra = on;
    }

    /// Initialize the §8.6.1 per-picture QP-derivation state.
    ///
    /// `slice_qp_y` is `SliceQpY`; `qg_log2` is `Log2MinCuQpDeltaSize`
    /// (§7.4.3.3.1: `CtbLog2SizeY − diff_cu_qp_delta_depth`);
    /// `qp_bd_offset_y` is `QpBdOffsetY`. Must be called before the CU
    /// walk when the picture carries `cu_qp_delta` values; without it
    /// the per-CU derivation falls back to the `qPY_PRED == SliceQpY`
    /// single-QG shortcut.
    pub fn init_qp_state(&mut self, slice_qp_y: i32, qg_log2: u32, qp_bd_offset_y: i32) {
        // The 4×4 cell grid matches the intra-mode field's min-block grid
        // (and its band, for a wavefront row).
        let w_cells = self.field.w_blocks();
        let h_cells = self.field.h_blocks();
        let origin_cells = self.field.origin_blocks();
        let rows_cells = self.field.rows_blocks();
        let origin_cells_x = self.field.origin_blocks_x();
        let cols_cells = self.field.cols_blocks();
        self.qp = Some(QpState {
            map: vec![slice_qp_y as i8; cols_cells * rows_cells],
            w_cells,
            h_cells,
            origin_cells,
            rows_cells,
            origin_cells_x,
            cols_cells,
            qg_log2,
            ctb_log2: self.field.ctb_log2(),
            slice_qp_y,
            qp_bd_offset_y,
            last_cu_qp: None,
            cur_qg: None,
            cur_pred: slice_qp_y,
            cur_delta: 0,
            last_cu: None,
            last_qp: slice_qp_y,
        });
    }

    /// §8.6.1 — derive `QpY` for the coding unit at `(x_cb, y_cb)` of
    /// side `1 << log2_cb_size`, whose transform tree carries
    /// `cu_delta` (`Some` when a `cu_qp_delta` was decoded in it).
    ///
    /// Must be invoked once per coding unit **in decode order**; the
    /// derivation threads `qPY_PREV` across quantization groups and
    /// stamps the per-4×4 QP map. Re-invoking for the same CU origin
    /// returns the cached value. Returns the fallback single-QG value
    /// when [`Self::init_qp_state`] was not called.
    pub fn derive_cu_qp(
        &mut self,
        params: &ReconParams,
        x_cb: usize,
        y_cb: usize,
        log2_cb_size: u32,
        cu_delta: Option<i32>,
    ) -> i32 {
        let Some(_) = self.qp else {
            return fallback_qp_y(params, cu_delta.unwrap_or(0));
        };
        // Idempotence: the picture drivers may resolve the same CU twice
        // (once for the deblock descriptor, once inside the intra path).
        if let Some(qp) = self
            .qp
            .as_ref()
            .and_then(|q| (q.last_cu == Some((x_cb, y_cb))).then_some(q.last_qp))
        {
            return qp;
        }
        // The quantization-group origin (§8.6.1): xQg = xCb − (xCb &
        // ((1 << Log2MinCuQpDeltaSize) − 1)).
        let (qg_log2, cur_qg, ctb_log2) = {
            let q = self.qp.as_ref().unwrap();
            (q.qg_log2, q.cur_qg, q.ctb_log2)
        };
        let x_qg = x_cb & !((1usize << qg_log2) - 1);
        let y_qg = y_cb & !((1usize << qg_log2) - 1);
        let qg = (x_qg >> qg_log2, y_qg >> qg_log2);
        if cur_qg != Some(qg) {
            // New quantization group: derive qPY_PRED (steps 1–4).
            let q = self.qp.as_ref().unwrap();
            // Step 1 — qPY_PREV (first QG in slice ⇒ SliceQpY; the tile
            // / WPP CTB-row resets are follow-ups of those subsystems).
            let qp_prev = q.last_cu_qp.unwrap_or(q.slice_qp_y);
            // Step 2 — qPY_A from (xQg − 1, yQg), same-CTB gated.
            let same_ctb_a = x_qg > 0
                && (x_qg - 1) >> ctb_log2 == x_cb >> ctb_log2
                && y_qg >> ctb_log2 == y_cb >> ctb_log2;
            let avail_a =
                x_qg > 0 && same_ctb_a && self.available(x_cb, y_cb, x_qg as i64 - 1, y_qg as i64);
            let q = self.qp.as_ref().unwrap();
            let qp_a = if avail_a {
                q.qp_at(x_qg - 1, y_qg)
            } else {
                qp_prev
            };
            // Step 3 — qPY_B from (xQg, yQg − 1), same-CTB gated.
            let same_ctb_b = y_qg > 0
                && (y_qg - 1) >> ctb_log2 == y_cb >> ctb_log2
                && x_qg >> ctb_log2 == x_cb >> ctb_log2;
            let avail_b =
                y_qg > 0 && same_ctb_b && self.available(x_cb, y_cb, x_qg as i64, y_qg as i64 - 1);
            let q = self.qp.as_mut().unwrap();
            let qp_b = if avail_b {
                q.qp_at(x_qg, y_qg - 1)
            } else {
                qp_prev
            };
            // Step 4 — qPY_PRED (eq. 8-282).
            q.cur_pred = (qp_a + qp_b + 1) >> 1;
            q.cur_qg = Some(qg);
            q.cur_delta = 0;
        }
        let q = self.qp.as_mut().unwrap();
        // §7.4.9.14: CuQpDeltaVal applies from the CU that decodes it to
        // the end of the quantization group.
        if let Some(delta) = cu_delta {
            q.cur_delta = delta;
        }
        // Eq. 8-283.
        let modulus = 52 + q.qp_bd_offset_y;
        let qp_y = (q.cur_pred + q.cur_delta + 52 + 2 * q.qp_bd_offset_y).rem_euclid(modulus)
            - q.qp_bd_offset_y;
        // Stamp the CU area for later qPY_A / qPY_B reads + deblocking.
        // Every bound is a multiple of 4 and inside the stored cell
        // rectangle, so each covered cell row is one contiguous span.
        let n = 1usize << log2_cb_size;
        let y_end = (y_cb + n)
            .min(q.h_cells * 4)
            .min((q.origin_cells + q.rows_cells) * 4);
        let x_end = (x_cb + n)
            .min(q.w_cells * 4)
            .min((q.origin_cells_x + q.cols_cells) * 4);
        let (y0, x0) = (y_cb.max(q.origin_cells * 4), x_cb.max(q.origin_cells_x * 4));
        if x0 < x_end {
            let (bx0, bx1) = (
                (x0 >> 2) - q.origin_cells_x,
                (x_end >> 2) - q.origin_cells_x,
            );
            for by in (y0 >> 2)..(y_end >> 2) {
                let row = (by - q.origin_cells) * q.cols_cells;
                q.map[row + bx0..row + bx1].fill(qp_y as i8);
            }
        }
        q.last_cu_qp = Some(qp_y);
        q.last_cu = Some((x_cb, y_cb));
        q.last_qp = qp_y;
        qp_y
    }

    /// The `SliceAddrRs` of the CTB containing the luma position.
    #[must_use]
    pub fn slice_addr_rs_of_luma(&self, x_luma: usize, y_luma: usize) -> u32 {
        let ctb_log2 = self.field.ctb_log2();
        let w = self.tiling.pic_width_in_ctbs_y() as usize;
        let rs = (y_luma >> ctb_log2) * w + (x_luma >> ctb_log2);
        self.slice_addr_of(rs as u32)
    }

    /// The §6.5.1 `TileId` of the CTB containing the luma position.
    #[must_use]
    pub fn tile_id_of_luma(&self, x_luma: usize, y_luma: usize) -> u32 {
        let ctb_log2 = self.field.ctb_log2();
        let w = self.tiling.pic_width_in_ctbs_y() as usize;
        let rs = (y_luma >> ctb_log2) * w + (x_luma >> ctb_log2);
        self.tiling
            .tile_id(self.tiling.ctb_addr_rs_to_ts(rs as u32))
    }

    /// The per-4×4-cell §8.6.1 `QpY` map (for the §8.7.2 per-position
    /// `QpQ` / `QpP` reads). `None` when no QP state is initialized.
    #[must_use]
    pub fn qp_cells(&self) -> Option<(&[i8], usize)> {
        self.qp.as_ref().map(|q| (q.map.as_slice(), q.w_cells))
    }

    /// §8.6.1 step-1 — reset `qPY_PREV` to `SliceQpY` (invoked at the
    /// first quantization group of a CTB row when
    /// `entropy_coding_sync_enabled_flag` is set, and at tile starts).
    pub fn reset_qp_prev(&mut self) {
        if let Some(q) = self.qp.as_mut() {
            q.last_cu_qp = None;
        }
    }

    /// The §8.6.1-derived `QpY` recorded at a luma location (for the
    /// deblocking p-side QP). Returns `None` when no QP state is
    /// initialized.
    #[must_use]
    pub fn qp_y_at(&self, x_luma: usize, y_luma: usize) -> Option<i32> {
        self.qp.as_ref().map(|q| q.qp_at(x_luma, y_luma))
    }

    /// Debug: the recon-side §8.4.2 derived mode recorded at a luma
    /// location.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_mode_at(&self, x_luma: usize, y_luma: usize) -> Option<u8> {
        self.field.recorded_mode(x_luma, y_luma)
    }

    /// Set the per-CTB `SliceAddrRs` map (one entry per CTB raster
    /// address, `PicSizeInCtbsY` long). Each entry is the raster address
    /// of the first CTB of the independent slice segment owning that CTB.
    /// Used by the multi-slice driver so the §6.4.1 z-scan availability
    /// denies cross-slice neighbours.
    ///
    /// # Panics
    /// Panics if `map.len()` is not `PicSizeInCtbsY`.
    pub fn set_slice_addr_rs(&mut self, map: Vec<u32>) {
        assert_eq!(
            map.len(),
            self.slice_addr_rs.len(),
            "SliceAddrRs map must be PicSizeInCtbsY long"
        );
        self.slice_addr_rs = map;
    }

    /// Record `SliceAddrRs[ ctb_rs ]` for one CTB (the streaming driver
    /// fills the map as the CTUs arrive in decode order).
    pub fn set_slice_addr_rs_at(&mut self, ctb_rs: u32, slice_addr_rs: u32) {
        if let Some(e) = self.slice_addr_rs.get_mut(ctb_rs as usize) {
            *e = slice_addr_rs;
        }
    }

    /// `SliceAddrRs[ ctbAddrRs ]` for the CTB raster address.
    #[inline]
    fn slice_addr_of(&self, ctb_rs: u32) -> u32 {
        self.slice_addr_rs
            .get(ctb_rs as usize)
            .copied()
            .unwrap_or(0)
    }

    /// §6.4.1 z-scan availability of the neighbour luma location
    /// `( x_nb, y_nb )` for the current prediction block at
    /// `( x_curr, y_curr )`, consulting the per-CTB `SliceAddrRs` map so
    /// neighbours in a different slice segment are unavailable.
    fn available(&self, x_curr: usize, y_curr: usize, x_nb: i64, y_nb: i64) -> bool {
        self.tiling.z_scan_availability(
            x_curr as u32,
            y_curr as u32,
            x_nb as i32,
            y_nb as i32,
            |ctb_rs| self.slice_addr_of(ctb_rs),
        )
    }

    /// §8.4.4.2.1 reference-sample availability for one neighbour sample of
    /// a transform block. `(x_tb, y_tb)` is the current transform block's
    /// **plane** top-left and `(x_ref, y_ref)` the neighbour's **plane**
    /// coordinates; `(sub_w, sub_h)` is the plane's `(SubWidthC, SubHeightC)`
    /// (`(1, 1)` for luma). The §6.4.1 z-scan availability is evaluated on
    /// the corresponding luma locations.
    fn ref_sample_available(
        &self,
        x_tb: usize,
        y_tb: usize,
        x_ref: i64,
        y_ref: i64,
        sub_w: usize,
        sub_h: usize,
    ) -> bool {
        if x_ref < 0 || y_ref < 0 {
            return false;
        }
        // Map plane coordinates to luma for the §6.4.1 test.
        let x_curr_luma = x_tb * sub_w;
        let y_curr_luma = y_tb * sub_h;
        let x_nb_luma = (x_ref as usize * sub_w) as i64;
        let y_nb_luma = (y_ref as usize * sub_h) as i64;
        if !self.available(x_curr_luma, y_curr_luma, x_nb_luma, y_nb_luma) {
            return false;
        }
        // §8.4.4.2.1: CuPredMode[ xNbY ][ yNbY ] != MODE_INTRA with
        // constrained_intra_pred_flag == 1 ⇒ not available.
        !self.constrained_intra
            || self
                .field
                .is_intra_at(x_nb_luma as usize, y_nb_luma as usize)
    }

    /// Borrow the §6.4.1 / §6.5 picture tiling (the inter driver's §6.4.2
    /// prediction-block availability reads it).
    #[must_use]
    pub fn tiling(&self) -> &PictureTiling {
        &self.tiling
    }

    /// `SliceAddrRs[ ctbAddrRs ]` for the CTB containing the luma location
    /// (the inter driver's §6.4.2 availability uses the same map).
    #[must_use]
    pub fn slice_addr_rs_of(&self, ctb_rs: u32) -> u32 {
        self.slice_addr_of(ctb_rs)
    }

    /// Test-only: the §8.4.2 `IntraPredModeY` recorded at a luma location.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn recorded_mode(&self, x_luma: usize, y_luma: usize) -> Option<u8> {
        self.field.recorded_mode(x_luma, y_luma)
    }
}

/// Reconstruct one decoded coding tree unit's intra samples into `pic`,
/// driving the §8.4.2 most-probable-mode derivation off the shared
/// [`ReconCtx`] neighbour field. CTUs must be reconstructed in tile-scan
/// order so each one's left / above neighbours are already recorded.
///
/// # Errors
/// [`ReconError::InterNotSupported`] if any leaf coding unit is inter;
/// [`ReconError::IntraPred`] / [`ReconError::Transform`] on a primitive
/// failure.
pub fn reconstruct_intra_ctu_ctx(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &mut ReconCtx,
    ctu: &CodingTreeUnit,
) -> Result<(), ReconError> {
    reconstruct_quadtree(pic, params, ctx, &ctu.quadtree)
}

/// Reconstruct one **intra** leaf coding unit into `pic`, recording its
/// §8.4.2 `IntraPredModeY` into the shared [`ReconCtx`] neighbour field.
///
/// This is the per-CU entry the §8.5 picture-level inter driver calls for
/// an intra coding unit embedded in a P / B slice (mixed-mode pictures);
/// the inter coding units of the same picture go through
/// [`crate::inter_recon::resolve_and_reconstruct_inter_cu`].
///
/// # Errors
/// [`ReconError::IntraPred`] / [`ReconError::Transform`] on a primitive
/// failure; [`ReconError::InterNotSupported`] if `cu` is not intra.
pub fn reconstruct_intra_cu_ctx(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &mut ReconCtx,
    cu: &CodingUnit,
) -> Result<(), ReconError> {
    reconstruct_cu(pic, params, ctx, cu)
}

/// Reconstruct one decoded coding tree unit's intra samples into `pic`.
/// `(ctb_x, ctb_y)` is the CTB's luma top-left position.
///
/// This single-CTU convenience builds a fresh single-CTU [`ReconCtx`]
/// internally — its neighbours are the CTU's own already-reconstructed
/// blocks, so a multi-CTU picture must instead share one [`ReconCtx`]
/// across CTUs via [`reconstruct_intra_ctu_ctx`].
///
/// # Errors
/// [`ReconError::InterNotSupported`] if any leaf coding unit is inter;
/// [`ReconError::IntraPred`] / [`ReconError::Transform`] on a primitive
/// failure.
pub fn reconstruct_intra_ctu(
    pic: &mut Picture,
    params: &ReconParams,
    ctu: &CodingTreeUnit,
) -> Result<(), ReconError> {
    // A single CTB covers the whole synthetic picture for this path; the
    // CTB log2 size is the smallest power of two covering the picture.
    let max_dim = pic.width_luma().max(pic.height_luma()).max(1);
    let ctb_log2 = (usize::BITS - (max_dim - 1).leading_zeros()).max(4);
    let min_tb_log2 = 2;
    let mut ctx = ReconCtx::new(
        pic.width_luma(),
        pic.height_luma(),
        ctb_log2,
        min_tb_log2,
        &crate::availability::TilingParams::single_tile(),
    )?;
    reconstruct_intra_ctu_ctx(pic, params, &mut ctx, ctu)
}

/// One slice segment's §7.4.7.1 `SliceAddrRs`-derivation inputs: the
/// `slice_segment_address` (raster CTB address of its first CTB) and the
/// `dependent_slice_segment_flag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceSegmentBoundary {
    /// `slice_segment_address` (raster CTB address).
    pub slice_segment_address: u32,
    /// `dependent_slice_segment_flag`.
    pub dependent: bool,
}

/// §7.4.7.1 — build the per-CTB `SliceAddrRs[ ctbAddrRs ]` map for a
/// picture from its ordered slice segments.
///
/// `segments` are the picture's coded slice segments **in decode
/// (tile-scan-start) order**; each carries its `slice_segment_address`
/// (raster) and `dependent_slice_segment_flag`. An independent segment
/// (`dependent == false`) sets `SliceAddrRs = slice_segment_address`; a
/// dependent segment inherits the active independent segment's
/// `SliceAddrRs`. CTBs are partitioned in tile-scan order, so the run of
/// CTBs owned by a segment starts at `CtbAddrRsToTs[slice_segment_address]`
/// and extends until the next segment's tile-scan start.
///
/// Returns a `PicSizeInCtbsY`-long vector indexed by CTB **raster**
/// address. CTBs before the first segment (which shouldn't happen for a
/// well-formed picture, since the first segment starts at address 0) carry
/// `SliceAddrRs = 0`.
#[must_use]
pub fn build_slice_addr_map(tiling: &PictureTiling, segments: &[SliceSegmentBoundary]) -> Vec<u32> {
    let pic_size = (tiling.pic_width_in_ctbs_y() * tiling.pic_height_in_ctbs_y()) as usize;
    let mut map = vec![0u32; pic_size];

    // Resolve each segment's SliceAddrRs and its tile-scan start address.
    // (slice_addr_rs, ctb_addr_ts_start)
    let mut resolved: Vec<(u32, u32)> = Vec::with_capacity(segments.len());
    let mut active_slice_addr_rs = 0u32;
    for seg in segments {
        let slice_addr_rs = if seg.dependent {
            active_slice_addr_rs
        } else {
            seg.slice_segment_address
        };
        active_slice_addr_rs = slice_addr_rs;
        let ts_start = tiling.ctb_addr_rs_to_ts(seg.slice_segment_address);
        resolved.push((slice_addr_rs, ts_start));
    }
    // Sort by tile-scan start so the run boundaries are monotonic.
    resolved.sort_by_key(|&(_, ts)| ts);

    // Walk every CTB in tile-scan order, assigning the SliceAddrRs of the
    // latest segment whose tile-scan start is <= the CTB's tile-scan addr.
    for ts in 0..pic_size as u32 {
        // The owning segment is the last one with ts_start <= ts.
        let owner = resolved
            .iter()
            .rev()
            .find(|&&(_, ts_start)| ts_start <= ts)
            .map_or(0, |&(addr, _)| addr);
        let rs = tiling.ctb_addr_ts_to_rs(ts);
        map[rs as usize] = owner;
    }
    map
}

/// Picture-level intra decode parameters — the SPS/PPS/slice constants the
/// multi-CTU driver [`reconstruct_intra_picture`] needs beyond the
/// per-block [`ReconParams`].
#[derive(Debug, Clone)]
pub struct IntraPictureParams {
    /// `CtbLog2SizeY`.
    pub ctb_log2_size_y: u32,
    /// `MinTbLog2SizeY` (= `log2_min_luma_transform_block_size_minus2 + 2`).
    pub min_tb_log2_size_y: u32,
    /// The active PPS tile layout (§6.5.1).
    pub tiles: crate::availability::TilingParams,
    /// `slice_sao_luma_flag` (§8.7.3.1 luma gate).
    pub slice_sao_luma_flag: bool,
    /// `slice_sao_chroma_flag` (§8.7.3.1 chroma gate).
    pub slice_sao_chroma_flag: bool,
    /// `log2_sao_offset_scale_luma` (§7.4.3.3.2; 0 for 8-bit Main).
    pub log2_sao_offset_scale_luma: u8,
    /// `log2_sao_offset_scale_chroma`.
    pub log2_sao_offset_scale_chroma: u8,
}

/// One decoded CTU positioned in the picture for the multi-CTU driver.
#[derive(Debug)]
pub struct PlacedCtu<'a> {
    /// The CTB's luma top-left `( x_ctb, y_ctb )`.
    pub x_ctb: u32,
    /// The CTB's luma top-left `( x_ctb, y_ctb )`.
    pub y_ctb: u32,
    /// `SliceAddrRs` — the raster address of the first CTB of the
    /// independent slice segment that owns this CTB. `0` for a
    /// single-slice picture; the multi-slice driver
    /// ([`reconstruct_intra_multislice_picture`]) sets it to the slice's
    /// `slice_segment_address` so cross-slice neighbours are denied.
    pub slice_addr_rs: u32,
    /// The decoded coding tree unit.
    pub ctu: &'a CodingTreeUnit,
}

/// Reconstruct a full intra picture from its decoded CTUs and apply the
/// §8.7.3 sample-adaptive-offset in-loop filter.
///
/// `ctus` are the picture's decoded coding tree units **in tile-scan
/// (decode) order** — each one's left / above neighbours must already be
/// reconstructed when it is processed, which the tile-scan order
/// guarantees. The driver shares one [`ReconCtx`] across all CTUs so the
/// §8.4.2 most-probable-mode derivation sees the true neighbour modes, then
/// resolves each CTB's [`crate::sao::ResolvedSao`] (honouring
/// `sao_merge_left_flag` / `sao_merge_up_flag`) and runs
/// [`crate::sao::apply_sao_picture`].
///
/// The returned picture is the §8.7.3 SAO output (the in-loop deblocking
/// filter, §8.7.2, is applied by the caller via
/// [`crate::deblock::deblock_picture`] before SAO when deblocking is
/// enabled; this driver covers the recon + SAO stages).
///
/// # Errors
/// Propagates [`ReconError`] from the per-CTU reconstruction (including
/// [`ReconError::Tiling`] for degenerate geometry).
pub fn reconstruct_intra_picture(
    pic_width_luma: usize,
    pic_height_luma: usize,
    params: &ReconParams,
    pic_params: &IntraPictureParams,
    ctus: &[PlacedCtu<'_>],
) -> Result<Picture, ReconError> {
    let mut pic = Picture::new(
        pic_width_luma,
        pic_height_luma,
        params.chroma_array_type,
        params.bit_depth_luma,
        params.bit_depth_chroma,
    );
    let mut ctx = ReconCtx::new(
        pic_width_luma,
        pic_height_luma,
        pic_params.ctb_log2_size_y,
        pic_params.min_tb_log2_size_y,
        &pic_params.tiles,
    )?;

    let ctb_size = 1usize << pic_params.ctb_log2_size_y;
    let pic_w_ctbs = pic_width_luma.div_ceil(ctb_size);
    let pic_h_ctbs = pic_height_luma.div_ceil(ctb_size);

    // Build the per-CTB SliceAddrRs map from the placed CTUs (default 0
    // for any CTB not covered) and feed it to the neighbour context so the
    // §6.4.1 z-scan availability denies cross-slice neighbours.
    let mut slice_addr_map = vec![0u32; pic_w_ctbs * pic_h_ctbs];
    for placed in ctus {
        let rx = (placed.x_ctb as usize) >> pic_params.ctb_log2_size_y;
        let ry = (placed.y_ctb as usize) >> pic_params.ctb_log2_size_y;
        slice_addr_map[ry * pic_w_ctbs + rx] = placed.slice_addr_rs;
    }
    ctx.set_slice_addr_rs(slice_addr_map.clone());

    // §8.7.3.1 resolved-SAO grid (raster order), default all-off so a CTU
    // not present in `ctus` leaves its CTB unmodified.
    let mut sao_grid = vec![crate::sao::ResolvedSao::off(); pic_w_ctbs * pic_h_ctbs];

    for placed in ctus {
        reconstruct_intra_ctu_ctx(&mut pic, params, &mut ctx, placed.ctu)?;

        // §7.4.9.3 SAO merge: resolve against the already-resolved left /
        // above CTB in the grid, but only when that neighbour is in the
        // SAME slice segment (the merge candidate availability follows the
        // §6.4.1 slice-boundary rule). A neighbour in a different slice is
        // not a merge candidate.
        let rx = (placed.x_ctb as usize) >> pic_params.ctb_log2_size_y;
        let ry = (placed.y_ctb as usize) >> pic_params.ctb_log2_size_y;
        let here = slice_addr_map[ry * pic_w_ctbs + rx];
        if let Some(sao_params) = &placed.ctu.sao {
            let left = (rx > 0 && slice_addr_map[ry * pic_w_ctbs + (rx - 1)] == here)
                .then(|| sao_grid[ry * pic_w_ctbs + (rx - 1)]);
            let above = (ry > 0 && slice_addr_map[(ry - 1) * pic_w_ctbs + rx] == here)
                .then(|| sao_grid[(ry - 1) * pic_w_ctbs + rx]);
            sao_grid[ry * pic_w_ctbs + rx] = crate::sao::ResolvedSao::resolve(
                sao_params,
                left.as_ref(),
                above.as_ref(),
                pic_params.log2_sao_offset_scale_luma,
                pic_params.log2_sao_offset_scale_chroma,
            );
        }
    }

    // §8.7.3.1 — apply SAO across the whole picture (no-op when both slice
    // SAO flags are clear or every CTB resolved to type 0).
    crate::sao::apply_sao_picture_in_place(
        &mut pic,
        &sao_grid,
        pic_params.ctb_log2_size_y,
        params.chroma_array_type,
        pic_params.slice_sao_luma_flag,
        pic_params.slice_sao_chroma_flag,
        None,
        None,
    );
    Ok(pic)
}

fn reconstruct_quadtree(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &mut ReconCtx,
    qt: &CodingQuadtree,
) -> Result<(), ReconError> {
    match qt {
        CodingQuadtree::Split(children) => {
            for child in children {
                reconstruct_quadtree(pic, params, ctx, child)?;
            }
            Ok(())
        }
        CodingQuadtree::Leaf(cu) => reconstruct_cu(pic, params, ctx, cu),
    }
}

/// §8.4.2 — derive `IntraPredModeY` for one luma prediction block at
/// `( x_pb, y_pb )` of side `n_pb`, consulting the [`ReconCtx`] neighbour
/// field for the candidate modes, then record it back into the field.
fn derive_and_record_luma_mode(
    ctx: &mut ReconCtx,
    x_pb: usize,
    y_pb: usize,
    n_pb: usize,
    luma_mode: &IntraLumaMode,
    pcm_flag: bool,
) -> u8 {
    // Step 1 / 2 — candidate modes from the left (A) and above (B)
    // neighbours, gated on §6.4.1 z-scan availability.
    let avail_a = ctx.available(x_pb, y_pb, x_pb as i64 - 1, y_pb as i64);
    let avail_b = ctx.available(x_pb, y_pb, x_pb as i64, y_pb as i64 - 1);
    let cand_a = ctx
        .field
        .cand_intra_pred_mode(x_pb, y_pb, Neighbour::Left, avail_a);
    let cand_b = ctx
        .field
        .cand_intra_pred_mode(x_pb, y_pb, Neighbour::Above, avail_b);

    // Step 3 / 4 — candModeList + the prev_intra_luma_pred_flag selection.
    let cand_list = intra_luma_cand_mode_list(cand_a, cand_b);
    let source = luma_intra_mode_source_from_flag(u8::from(luma_mode.prev_intra_luma_pred_flag));
    let field_val = match source {
        LumaIntraModeSource::Mpm => luma_mode.mpm_idx.unwrap_or(0),
        LumaIntraModeSource::Remaining => luma_mode.rem_intra_luma_pred_mode.unwrap_or(0),
    };
    let mode = derive_intra_pred_mode_y(cand_list, source, field_val);
    ctx.field.record_intra_pb(x_pb, y_pb, n_pb, mode, pcm_flag);
    mode
}

/// Reconstruct one leaf coding unit. Only intra CUs are handled; each luma
/// prediction block's `IntraPredModeY` is derived per §8.4.2 from the
/// [`ReconCtx`] neighbour field (most-probable-mode), and chroma
/// `IntraPredModeC` per §8.4.3 from the first PB's luma mode.
/// §8.4.1 — write a PCM coding unit's (already scaled) samples into
/// the picture: `SL[xCb+i][yCb+j] = pcm_sample_luma[nCbS*j + i] <<
/// (BitDepthY − PcmBitDepthY)` (equation 8-12; the shift was applied
/// at parse time) and the chroma analogues.
/// §8.4.4.2.7 — write a palette CU's reconstructed components into
/// the picture. `qp_y` is the §8.6.1-derived QpY of the CU; per-
/// component `Qp′` values (eq. 8-73..8-75) feed the escape
/// dequantization.
fn write_palette_cu(
    pic: &mut Picture,
    params: &ReconParams,
    pal: &crate::palette::PaletteCu,
    x_cb: usize,
    y_cb: usize,
    qp_y: i32,
    transquant_bypass: bool,
) {
    // §7.4.9.10 — a chroma_qp_offset( ) parsed inside
    // palette_coding( ) updates the slice-wide state exactly like a
    // transform unit's.
    if let Some(off) = &pal.cu_chroma_qp_offset {
        apply_cu_chroma_qp_offset(params, off);
    }
    let qp_luma = luma_qp(params, qp_y) as i32;
    crate::palette::reconstruct_palette_component(
        pal,
        0,
        1,
        1,
        qp_luma,
        u32::from(params.bit_depth_luma),
        transquant_bypass,
        {
            let (buf, stride, (ox, oy)) = pic.plane_mut_origin(Plane::Luma);
            move |x, y, v| buf[(y_cb + y - oy) * stride + x_cb + x - ox] = v as u16
        },
    );
    if params.chroma_array_type != 0 {
        let (sub_w, sub_h) = sub_wh_c(params.chroma_array_type);
        let (cx, cy) = (x_cb / sub_w, y_cb / sub_h);
        for (c_idx, plane, comp) in [
            (1usize, Plane::Cb, TfComponent::Cb),
            (2, Plane::Cr, TfComponent::Cr),
        ] {
            let qp_c = chroma_qp(params, qp_y, comp) as i32;
            crate::palette::reconstruct_palette_component(
                pal,
                c_idx,
                sub_w,
                sub_h,
                qp_c,
                u32::from(params.bit_depth_chroma),
                transquant_bypass,
                {
                    let (buf, stride, (ox, oy)) = pic.plane_mut_origin(plane);
                    move |x, y, v| buf[(cy + y - oy) * stride + cx + x - ox] = v as u16
                },
            );
        }
    }
}

fn write_pcm_cu(
    pic: &mut Picture,
    chroma_array_type: u8,
    x_cb: usize,
    y_cb: usize,
    n_cb: usize,
    pcm: &crate::slice_data::PcmSamples,
) {
    let ox = pic.x_origin(Plane::Luma);
    for j in 0..n_cb {
        pic.row_mut(Plane::Luma, y_cb + j)[x_cb - ox..x_cb - ox + n_cb]
            .copy_from_slice(&pcm.luma[n_cb * j..n_cb * (j + 1)]);
    }
    if chroma_array_type != 0 {
        let (sub_w, sub_h) = sub_wh_c(chroma_array_type);
        let (cw, ch) = (n_cb / sub_w, n_cb / sub_h);
        let (cx, cy) = (x_cb / sub_w, y_cb / sub_h);
        for (plane, samples) in [(Plane::Cb, &pcm.cb), (Plane::Cr, &pcm.cr)] {
            let ox = pic.x_origin(plane);
            for j in 0..ch {
                pic.row_mut(plane, cy + j)[cx - ox..cx - ox + cw]
                    .copy_from_slice(&samples[cw * j..cw * (j + 1)]);
            }
        }
    }
}

fn reconstruct_cu(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &mut ReconCtx,
    cu: &CodingUnit,
) -> Result<(), ReconError> {
    if matches!(cu.cu_pred_mode, CuPredMode::Inter | CuPredMode::Skip) {
        // Record the inter CU so a later intra block's §8.4.2 neighbour
        // derivation maps it to INTRA_DC, then signal the inter path is
        // unhandled by this driver.
        ctx.field.record_non_intra_cu(
            cu.x0 as usize,
            cu.y0 as usize,
            1usize << cu.log2_cb_size,
            cu.cu_pred_mode,
        );
        return Err(ReconError::InterNotSupported);
    }

    let n_cb = 1usize << cu.log2_cb_size;
    let x_cb = cu.x0 as usize;
    let y_cb = cu.y0 as usize;

    if cu.pcm_flag {
        // §8.4.1 — PCM reconstruction: the parsed (already
        // bit-depth-scaled, equation 8-12) samples ARE the
        // reconstructed picture; stamp the mode field so neighbours
        // see a written block (→ DC).
        ctx.field.record_intra_pb(x_cb, y_cb, n_cb, INTRA_DC, true);
        if let Some(pcm) = cu.pcm.as_ref() {
            write_pcm_cu(pic, params.chroma_array_type, x_cb, y_cb, n_cb, pcm);
        }
        return Ok(());
    }

    if let Some(pal) = cu.palette.as_deref() {
        // §8.4.4.2.7 — palette-mode reconstruction. A palette CU has
        // no IntraPredModeY; neighbours derive INTRA_DC (the PCM
        // convention).
        ctx.field.record_intra_pb(x_cb, y_cb, n_cb, INTRA_DC, true);
        // §8.6.1 QP derivation feeds the escape dequantization; the
        // delta_qp( ) arrives inside palette_coding( ).
        let cu_delta = pal.cu_qp_delta.as_ref().map(|d| d.value);
        let qp_y = ctx.derive_cu_qp(params, x_cb, y_cb, cu.log2_cb_size, cu_delta);
        write_palette_cu(
            pic,
            params,
            pal,
            x_cb,
            y_cb,
            qp_y,
            cu.cu_transquant_bypass_flag,
        );
        return Ok(());
    }

    // §7.4.9.5: PART_NxN intra splits the CU into four nCbS/2 luma PBs in
    // raster order; PART_2Nx2N is one PB covering the CU.
    let is_nxn = cu.part_mode == PartMode::PartNxN;
    let n_pb = if is_nxn { n_cb / 2 } else { n_cb };
    let pb_origins: &[(usize, usize)] = if is_nxn {
        &[(0, 0), (1, 0), (0, 1), (1, 1)]
    } else {
        &[(0, 0)]
    };

    // §8.4.2 — derive (and record) each luma PB's IntraPredModeY. The
    // §8.4.3 chroma mode uses the CU-corner PB (blkIdx 0) for the
    // ChromaArrayType != 3 single-chroma-block case.
    let mut pb_modes = [INTRA_DC; 4];
    for (i, &(qx, qy)) in pb_origins.iter().enumerate() {
        let x_pb = x_cb + qx * n_pb;
        let y_pb = y_cb + qy * n_pb;
        let luma_mode = cu
            .intra_luma
            .get(i)
            .copied()
            .unwrap_or(crate::slice_data::IntraLumaMode {
                prev_intra_luma_pred_flag: true,
                mpm_idx: Some(0),
                rem_intra_luma_pred_mode: None,
            });
        pb_modes[i] = derive_and_record_luma_mode(ctx, x_pb, y_pb, n_pb, &luma_mode, false);
    }

    // §8.4.3 — IntraPredModeC. For ChromaArrayType != 3 the CU has one
    // chroma PB whose mode derives from the corner (blkIdx 0) luma PB;
    // for ChromaArrayType == 3 with PART_NxN, §7.3.8.5 signals four
    // intra_chroma_pred_mode elements and each chroma PB derives from
    // its OWN co-located luma PB's IntraPredModeY.
    let per_pb_chroma =
        params.chroma_array_type == 3 && is_nxn && cu.intra_chroma_pred_mode.len() == 4;
    let mut modes_c = [INTRA_DC; 4];
    // ChromaArrayType == 0 (monochrome): §7.3.8.5 signals no
    // intra_chroma_pred_mode and no chroma PB exists — keep the DC
    // placeholders (nothing downstream consumes them without a
    // chroma plane).
    if params.chroma_array_type != 0 {
        for (i, mode_c) in modes_c.iter_mut().enumerate() {
            let (raw, luma_for_c) = if per_pb_chroma {
                (cu.intra_chroma_pred_mode[i], pb_modes[i])
            } else {
                (cu.intra_chroma_pred_mode[0], pb_modes[0])
            };
            *mode_c = derive_intra_pred_mode_c(raw, luma_for_c, params.chroma_array_type == 2);
        }
    }
    let intra_pred_mode_c = modes_c[0];

    // §8.6.1 — derive the CU's QpY (threading qPY_PREV across
    // quantization groups when the picture-level QP state is
    // initialized; single-QG fallback otherwise).
    let cu_delta = cu.transform_tree.as_ref().and_then(first_tree_cu_qp_delta);
    let qp_y = ctx.derive_cu_qp(params, x_cb, y_cb, cu.log2_cb_size, cu_delta);

    // Walk the transform tree, reconstructing each leaf transform block.
    // For PART_NxN the top-level tree is a Split whose four children map to
    // the four luma PBs (each carrying that PB's luma mode); chroma uses
    // the CU-level IntraPredModeC throughout.
    if let Some(tree) = &cu.transform_tree {
        if is_nxn && let TransformTree::Split { children, .. } = tree {
            let half = n_cb / 2;
            // §7.3.8.10: when the four children are 4×4 luma leaves
            // (and ChromaArrayType != 3), the CU's chroma transform
            // blocks are decoded once, deferred to blkIdx == 3 — the
            // children carry no chroma of their own.
            let child_log2 = cu.log2_cb_size - 1;
            let defer_chroma =
                child_log2 == 2 && params.chroma_array_type != 0 && params.chroma_array_type != 3;
            let offsets = [(0, 0), (half, 0), (0, half), (half, half)];
            for (i, (child, (dx, dy))) in children.iter().zip(offsets).enumerate() {
                reconstruct_transform_tree(
                    pic,
                    params,
                    ctx,
                    child,
                    x_cb + dx,
                    y_cb + dy,
                    child_log2,
                    pb_modes[i],
                    modes_c[i],
                    qp_y,
                    cu.cu_transquant_bypass_flag,
                    defer_chroma,
                )?;
            }
            if defer_chroma {
                reconstruct_deferred_chroma(
                    pic,
                    params,
                    ctx,
                    children,
                    x_cb,
                    y_cb,
                    cu.log2_cb_size,
                    intra_pred_mode_c,
                    qp_y,
                    cu.cu_transquant_bypass_flag,
                )?;
            }
            return Ok(());
        }
        reconstruct_transform_tree(
            pic,
            params,
            ctx,
            tree,
            x_cb,
            y_cb,
            cu.log2_cb_size,
            pb_modes[0],
            intra_pred_mode_c,
            qp_y,
            cu.cu_transquant_bypass_flag,
            false,
        )?;
    }
    Ok(())
}

/// The §7.4.9.14 `cu_qp_delta` decoded inside a CU's transform tree
/// (the first leaf carrying one, in z-scan order), if any.
pub(crate) fn first_tree_cu_qp_delta(tree: &TransformTree) -> Option<i32> {
    match tree {
        TransformTree::Leaf { unit, .. } => unit.cu_qp_delta.as_ref().map(|d| d.value),
        TransformTree::Split { children, .. } => children.iter().find_map(first_tree_cu_qp_delta),
    }
}

/// §7.3.8.10 deferred-chroma reconstruction: the chroma transform blocks
/// of an 8×8 luma node whose children are 4×4 leaves are carried by the
/// `blkIdx == 3` child's transform unit and cover the whole node.
#[allow(clippy::too_many_arguments)]
fn reconstruct_deferred_chroma(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    children: &[TransformTree; 4],
    x0: usize,
    y0: usize,
    log2_trafo_size: u32,
    intra_pred_mode_c: u8,
    qp_y: i32,
    transquant_bypass: bool,
) -> Result<(), ReconError> {
    let TransformTree::Leaf { unit, .. } = &children[3] else {
        // A malformed tree (blkIdx 3 split below 4×4) cannot occur; the
        // §7.3.8.8 recursion bottoms out at MinTbLog2SizeY >= 2.
        return Ok(());
    };
    let (sw, sh) = sub_wh_c(params.chroma_array_type);
    let xc = x0 / sw;
    let yc = y0 / sh;
    // Chroma TB side: half the 8×8 node for 4:2:0 / 4:2:2 → 4.
    let n_tbs_c = (1usize << log2_trafo_size) / 2;
    reconstruct_chroma_blocks(
        pic,
        params,
        ctx,
        Plane::Cb,
        TfComponent::Cb,
        &unit.residual_cb,
        unit.cbf_cb_halves,
        xc,
        yc,
        n_tbs_c,
        intra_pred_mode_c,
        qp_y,
        transquant_bypass,
        None,
    )?;
    reconstruct_chroma_blocks(
        pic,
        params,
        ctx,
        Plane::Cr,
        TfComponent::Cr,
        &unit.residual_cr,
        unit.cbf_cr_halves,
        xc,
        yc,
        n_tbs_c,
        intra_pred_mode_c,
        qp_y,
        transquant_bypass,
        None,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_transform_tree(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    tree: &TransformTree,
    x0: usize,
    y0: usize,
    log2_trafo_size: u32,
    intra_pred_mode_y: u8,
    intra_pred_mode_c: u8,
    qp_y: i32,
    transquant_bypass: bool,
    skip_chroma: bool,
) -> Result<(), ReconError> {
    match tree {
        TransformTree::Split { children, .. } => {
            let child_log2 = log2_trafo_size - 1;
            // §7.3.8.10: 4×4 luma children (ChromaArrayType != 3) defer
            // their chroma to blkIdx == 3, covering this whole node.
            let defer_chroma = !skip_chroma
                && child_log2 == 2
                && params.chroma_array_type != 0
                && params.chroma_array_type != 3;
            let half = 1usize << child_log2;
            // raster order [tl, tr, bl, br].
            let offsets = [(0, 0), (half, 0), (0, half), (half, half)];
            for (child, (dx, dy)) in children.iter().zip(offsets) {
                reconstruct_transform_tree(
                    pic,
                    params,
                    ctx,
                    child,
                    x0 + dx,
                    y0 + dy,
                    child_log2,
                    intra_pred_mode_y,
                    intra_pred_mode_c,
                    qp_y,
                    transquant_bypass,
                    skip_chroma || defer_chroma,
                )?;
            }
            if defer_chroma {
                reconstruct_deferred_chroma(
                    pic,
                    params,
                    ctx,
                    children,
                    x0,
                    y0,
                    log2_trafo_size,
                    intra_pred_mode_c,
                    qp_y,
                    transquant_bypass,
                )?;
            }
            Ok(())
        }
        TransformTree::Leaf { unit, .. } => reconstruct_transform_unit(
            pic,
            params,
            ctx,
            unit,
            x0,
            y0,
            log2_trafo_size,
            intra_pred_mode_y,
            intra_pred_mode_c,
            qp_y,
            transquant_bypass,
            skip_chroma,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_transform_unit(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    unit: &TransformUnit,
    x0: usize,
    y0: usize,
    log2_trafo_size: u32,
    intra_pred_mode_y: u8,
    intra_pred_mode_c: u8,
    qp_y: i32,
    transquant_bypass: bool,
    skip_chroma: bool,
) -> Result<(), ReconError> {
    let n_tbs = 1usize << log2_trafo_size;
    let _ = unit.cu_qp_delta.as_ref();
    // §7.4.9.10 — a parsed chroma_qp_offset( ) element updates the
    // slice-wide CuQpOffsetCb / CuQpOffsetCr state in decode order.
    if let Some(off) = &unit.cu_chroma_qp_offset {
        apply_cu_chroma_qp_offset(params, off);
    }

    // §8.6.8 adaptive colour transform (4:4:4 only): the three
    // co-located residual arrays of this unit are jointly modified
    // before the per-component prediction + add.
    if unit.tu_residual_act_flag == 1 && params.chroma_array_type == 3 && !skip_chroma {
        return reconstruct_act_transform_unit(
            pic,
            params,
            ctx,
            unit,
            x0,
            y0,
            n_tbs,
            intra_pred_mode_y,
            intra_pred_mode_c,
            qp_y,
            transquant_bypass,
        );
    }

    // Luma block: `qp_y` is the CU's §8.6.1-derived QpY.
    let luma_qp = luma_qp(params, qp_y);
    let luma_levels = unit.residual_luma.as_ref();
    let luma_ts = unit
        .residual_luma
        .as_ref()
        .is_some_and(|rb| rb.transform_skip);
    // (§7.3.8.11: explicit_rdpcm_flag is only signalled for MODE_INTER
    // blocks — an intra unit's residual never carries it.)
    // The luma residual stays on the stack for the chroma blocks'
    // cross-component prediction.
    let mut small = [0i32; 64];
    let mut large: [i32; 1024];
    let luma_buf: &mut [i32] = if n_tbs <= 8 {
        &mut small
    } else {
        large = [0i32; 1024];
        &mut large
    };
    let has_luma_residual = reconstruct_intra_block(
        pic,
        params,
        ctx,
        Plane::Luma,
        TfComponent::Luma,
        IpComponent::Luma,
        x0,
        y0,
        n_tbs,
        intra_pred_mode_y,
        luma_levels,
        luma_qp,
        transquant_bypass,
        luma_ts,
        None,
        luma_buf,
    )?;

    // Chroma blocks. For 4:2:0 / 4:2:2 the chroma transform block sits at
    // (x0 >> SubWidthC, y0 >> SubHeightC) and is half the luma side for
    // 4:2:0; the §7.3.8.10 driver collects the chroma residual at the
    // parent node, so a chroma block is reconstructed once per luma node
    // that carries chroma residual (the residual_cb / residual_cr lists).
    if params.chroma_array_type != 0 && !skip_chroma {
        let (sw, sh) = sub_wh_c(params.chroma_array_type);
        let xc = x0 / sw;
        let yc = y0 / sh;
        // §7.3.8.10 log2TrafoSizeC = Max( 2, log2TrafoSize −
        // ( ChromaArrayType == 3 ? 0 : 1 ) ); the log2TrafoSize == 2
        // deferred case is handled by the parent (skip_chroma).
        let n_tbs_c = if params.chroma_array_type == 3 {
            1usize << log2_trafo_size
        } else {
            (1usize << log2_trafo_size) / 2
        };
        // §8.4.4.1 step 8 (4:4:4 only): the chroma residuals of this
        // transform unit are cross-component-predicted from its luma
        // residual, scaled by the §7.4.9.12 ResScaleVal per component.
        let luma_res = has_luma_residual.then_some(&luma_buf[..n_tbs * n_tbs]);
        let ccp_cb = CcpInput::resolve(
            params.chroma_array_type,
            unit.cross_comp_pred_cb.as_ref(),
            luma_res,
        );
        let ccp_cr = CcpInput::resolve(
            params.chroma_array_type,
            unit.cross_comp_pred_cr.as_ref(),
            luma_res,
        );
        reconstruct_chroma_blocks(
            pic,
            params,
            ctx,
            Plane::Cb,
            TfComponent::Cb,
            &unit.residual_cb,
            unit.cbf_cb_halves,
            xc,
            yc,
            n_tbs_c,
            intra_pred_mode_c,
            qp_y,
            transquant_bypass,
            ccp_cb,
        )?;
        reconstruct_chroma_blocks(
            pic,
            params,
            ctx,
            Plane::Cr,
            TfComponent::Cr,
            &unit.residual_cr,
            unit.cbf_cr_halves,
            xc,
            yc,
            n_tbs_c,
            intra_pred_mode_c,
            qp_y,
            transquant_bypass,
            ccp_cr,
        )?;
    }
    Ok(())
}

/// §8.4.4.1 with `residual_adaptive_colour_transform_enabled_flag` and
/// `tu_residual_act_flag == 1` (4:4:4): the transform unit's three
/// co-located residual arrays are derived (ACT-adjusted qP per
/// eq. 8-291 / 8-287 / 8-288), cross-component prediction applies
/// first (§8.4.4.1 step 8), then the §8.6.8.2 inverse colour
/// transform, then each component is predicted and stored.
#[allow(clippy::too_many_arguments)]
fn reconstruct_act_transform_unit(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    unit: &TransformUnit,
    x0: usize,
    y0: usize,
    n_tbs: usize,
    intra_pred_mode_y: u8,
    intra_pred_mode_c: u8,
    qp_y: i32,
    transquant_bypass: bool,
) -> Result<(), ReconError> {
    let qp_l = luma_qp_act(params, qp_y);
    let qp_cb = chroma_qp_act(params, qp_y, TfComponent::Cb, true);
    let qp_cr = chroma_qp_act(params, qp_y, TfComponent::Cr, true);

    // The §8.6.8.2 transform mixes the components, so a cbf-clear
    // component still needs a materialized (zero) residual array.
    let n = n_tbs * n_tbs;
    with_residual_arrays([n; 3], |[r_y, r_cb, r_cr]| -> Result<(), ReconError> {
        let coded = [
            (&mut *r_y, unit.residual_luma.as_ref(), TfComponent::Luma, intra_pred_mode_y, qp_l),
            (
                &mut *r_cb,
                unit.residual_cb.first().filter(|_| unit.cbf_cb_halves[0]),
                TfComponent::Cb,
                intra_pred_mode_c,
                qp_cb,
            ),
            (
                &mut *r_cr,
                unit.residual_cr.first().filter(|_| unit.cbf_cr_halves[0]),
                TfComponent::Cr,
                intra_pred_mode_c,
                qp_cr,
            ),
        ];
        for (r, rb, cidx, mode, qp) in coded {
            if let Some(rb) = rb {
                intra_residual_into(
                    params,
                    cidx,
                    n_tbs,
                    mode,
                    &rb.levels,
                    qp,
                    transquant_bypass,
                    rb.transform_skip,
                    None,
                    r,
                )?;
            }
        }

        // §8.4.4.1 step 8 — cross-component prediction precedes the
        // colour transform (the §8.4.1 step-2 ordering).
        for (r, ccp) in [
            (&mut *r_cb, unit.cross_comp_pred_cb.as_ref()),
            (&mut *r_cr, unit.cross_comp_pred_cr.as_ref()),
        ] {
            if let Some(c) = CcpInput::resolve(params.chroma_array_type, ccp, Some(&*r_y)) {
                apply_cross_comp_pred(
                    r,
                    c.luma_residual,
                    c.res_scale_val,
                    params.bit_depth_luma,
                    params.bit_depth_chroma,
                );
            }
        }

        // §8.6.8.2 — the inverse adaptive colour transformation.
        crate::transform::act_inverse(
            r_y,
            r_cb,
            r_cr,
            params.bit_depth_luma,
            params.bit_depth_chroma,
            params.extended_precision,
            transquant_bypass,
        );

        // Per-component §8.4.4.2.1 prediction + §8.6.7 construction
        // (4:4:4 — the chroma blocks are co-located and equal-sized).
        for (plane, component, mode, r) in [
            (Plane::Luma, IpComponent::Luma, intra_pred_mode_y, &*r_y),
            (
                Plane::Cb,
                ip_component_of(TfComponent::Cb),
                intra_pred_mode_c,
                &*r_cb,
            ),
            (
                Plane::Cr,
                ip_component_of(TfComponent::Cr),
                intra_pred_mode_c,
                &*r_cr,
            ),
        ] {
            predict_add_store(
                pic,
                params,
                ctx,
                plane,
                component,
                x0,
                y0,
                n_tbs,
                mode,
                transquant_bypass,
                Some(r),
            )?;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma_blocks(
    pic: &mut Picture,
    params: &ReconParams,
    ctx: &ReconCtx,
    plane: Plane,
    cidx: TfComponent,
    residual_blocks: &[crate::residual::ResidualBlock],
    coded_halves: [bool; 2],
    xc: usize,
    yc: usize,
    n_tbs_c: usize,
    intra_pred_mode_c: u8,
    qp_y: i32,
    transquant_bypass: bool,
    ccp: Option<CcpInput<'_>>,
) -> Result<(), ReconError> {
    let qp = chroma_qp(params, qp_y, cidx);
    // `ChromaArrayType == 2` stacks two square chroma TBs vertically per
    // luma node (upper then lower); every other type has one. A block
    // with no coded residual (cbf clear) is still intra-PREDICTED — only
    // the residual add is skipped.
    let vertical_blocks = if params.chroma_array_type == 2 { 2 } else { 1 };
    let mut next_block = 0usize;
    for (v, &half_coded) in coded_halves.iter().enumerate().take(vertical_blocks) {
        // §7.3.8.10 codes the halves upper-then-lower, each gated on
        // its own cbf — pair the residual list entries to the coded
        // halves.
        let block = if half_coded {
            let b = residual_blocks.get(next_block);
            next_block += 1;
            b
        } else {
            None
        };
        let levels = block;
        let ts = block.is_some_and(|rb| rb.transform_skip);
        with_block_buf(n_tbs_c, |buf| {
            reconstruct_intra_block(
                pic,
                params,
                ctx,
                plane,
                cidx,
                ip_component_of(cidx),
                xc,
                yc + v * n_tbs_c,
                n_tbs_c,
                intra_pred_mode_c,
                levels,
                qp,
                transquant_bypass,
                ts,
                ccp,
                buf,
            )
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::availability::TilingParams;
    use crate::binarization::{CuPredMode, PartMode};
    use crate::residual::ResidualBlock;
    use crate::slice_data::{CodingQuadtree, CodingTreeUnit, CodingUnit, IntraLumaMode};
    use crate::transform_tree::TransformTree;
    use crate::transform_unit::TransformUnit;

    /// §8 reconstruction params for a Main-profile 4:2:0 8-bit slice at
    /// SliceQpY = 25 (the tiny-i fixture geometry).
    fn tiny_params() -> ReconParams {
        ReconParams {
            chroma_array_type: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            intra_smoothing_disabled: false,
            strong_intra_smoothing_enabled: true,
            slice_qp_y: 25,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            act_y_qp_offset: 0,
            act_cb_qp_offset: 0,
            act_cr_qp_offset: 0,
            transform_skip_rotation_enabled: false,
            implicit_rdpcm_enabled: false,
            intra_boundary_filtering_disabled: false,
            extended_precision: false,
            scaling: None,
            chroma_qp_offset_list: Vec::new(),
            cu_qp_offset_c: core::cell::Cell::new((0, 0)),
        }
    }

    /// A single-DC residual block of side `1 << log2`.
    fn dc_block(log2: u32, dc: i32) -> ResidualBlock {
        let size = 1usize << log2;
        let mut levels = vec![0i32; size * size];
        levels[0] = dc;
        ResidualBlock {
            log2_trafo_size: log2,
            last_sig_coeff_x: 0,
            last_sig_coeff_y: 0,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        }
    }

    /// Build a flat 16x16 intra CU (PART_2Nx2N, PLANAR luma via mpm_idx 0)
    /// carrying the given luma / Cb / Cr DC residuals.
    fn flat_intra_ctu(luma_dc: i32, cb_dc: Option<i32>, cr_dc: Option<i32>) -> CodingTreeUnit {
        let mut unit = TransformUnit {
            residual_luma: Some(dc_block(4, luma_dc)),
            ..Default::default()
        };
        if let Some(d) = cb_dc {
            unit.residual_cb = vec![dc_block(3, d)];
            unit.cbf_cb_halves = [true, false];
        }
        if let Some(d) = cr_dc {
            unit.residual_cr = vec![dc_block(3, d)];
            unit.cbf_cr_halves = [true, false];
        }
        let tree = TransformTree::Leaf {
            cbf_luma: true,
            unit,
        };
        let cu = CodingUnit {
            x0: 0,
            y0: 0,
            log2_cb_size: 4,
            cu_pred_mode: CuPredMode::Intra,
            cu_transquant_bypass_flag: false,
            part_mode: PartMode::Part2Nx2N,
            pcm_flag: false,
            pcm: None,
            palette: None,
            prediction_units: vec![],
            // prev_intra_luma_pred_flag + mpm_idx 0 ⇒ candModeList[0] =
            // PLANAR for the all-DC neighbour fallback.
            intra_luma: vec![IntraLumaMode {
                prev_intra_luma_pred_flag: true,
                mpm_idx: Some(0),
                rem_intra_luma_pred_mode: None,
            }],
            // intra_chroma_pred_mode 4 ⇒ derived (= luma mode).
            intra_chroma_pred_mode: vec![4],
            rqt_root_cbf: true,
            transform_tree: Some(tree),
        };
        CodingTreeUnit {
            sao: None,
            quadtree: CodingQuadtree::Leaf(Box::new(cu)),
        }
    }

    /// Build a 16x16 transquant-bypass intra CTU whose single luma TB
    /// carries `levels` (row-major raw bypass residual) and whose luma
    /// mode comes from `luma_mode` (an MPM/rem selector against the
    /// no-neighbour candModeList {PLANAR, DC, 26}).
    fn bypass_intra_ctu(levels: Vec<i32>, luma_mode: IntraLumaMode) -> CodingTreeUnit {
        let unit = TransformUnit {
            residual_luma: Some(ResidualBlock {
                log2_trafo_size: 4,
                last_sig_coeff_x: 15,
                last_sig_coeff_y: 15,
                levels: levels.into(),
                transform_skip: false,
                explicit_rdpcm_flag: false,
                explicit_rdpcm_dir_flag: false,
            }),
            ..Default::default()
        };
        let cu = CodingUnit {
            x0: 0,
            y0: 0,
            log2_cb_size: 4,
            cu_pred_mode: CuPredMode::Intra,
            cu_transquant_bypass_flag: true,
            part_mode: PartMode::Part2Nx2N,
            pcm_flag: false,
            pcm: None,
            palette: None,
            prediction_units: vec![],
            intra_luma: vec![luma_mode],
            intra_chroma_pred_mode: vec![4],
            rqt_root_cbf: true,
            transform_tree: Some(TransformTree::Leaf {
                cbf_luma: true,
                unit,
            }),
        };
        CodingTreeUnit {
            sao: None,
            quadtree: CodingQuadtree::Leaf(Box::new(cu)),
        }
    }

    /// §8.4.4.1 implicit RDPCM, vertical: a transquant-bypass TB in
    /// mode 26 (candModeList[2] with no neighbours) whose residual has
    /// row 0 = 5 accumulates down every column (eq. 8-323), so the
    /// whole block reconstructs to 128 + 5.
    #[test]
    fn implicit_rdpcm_vertical_accumulates_bypass_residual() {
        let mut params = tiny_params();
        params.implicit_rdpcm_enabled = true;
        let mut levels = vec![0i32; 256];
        levels[..16].fill(5); // row 0 only
        let ctu = bypass_intra_ctu(
            levels,
            IntraLumaMode {
                prev_intra_luma_pred_flag: true,
                mpm_idx: Some(2), // candModeList[2] = 26 (vertical)
                rem_intra_luma_pred_mode: None,
            },
        );
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Luma, x, y), 133, "luma at ({x},{y})");
            }
        }
    }

    /// §8.4.4.1 implicit RDPCM, horizontal: mode 10
    /// (rem_intra_luma_pred_mode 8 against candModeList {0, 1, 26})
    /// with column 0 = 5 accumulates across every row (eq. 8-322).
    #[test]
    fn implicit_rdpcm_horizontal_accumulates_bypass_residual() {
        let mut params = tiny_params();
        params.implicit_rdpcm_enabled = true;
        let mut levels = vec![0i32; 256];
        for y in 0..16 {
            levels[y * 16] = 5; // column 0 only
        }
        let ctu = bypass_intra_ctu(
            levels,
            IntraLumaMode {
                prev_intra_luma_pred_flag: false,
                mpm_idx: None,
                // 8 → +1 for cand 0, +1 for cand 1 ⇒ IntraPredModeY 10.
                rem_intra_luma_pred_mode: Some(8),
            },
        );
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Luma, x, y), 133, "luma at ({x},{y})");
            }
        }
    }

    /// The implicit-RDPCM condition is exact: a bypass block whose mode
    /// is NOT 10 / 26 (here DC via mpm_idx 1) keeps its raw residual —
    /// row 0 is 128 + 5, every other row stays at the DC prediction.
    #[test]
    fn implicit_rdpcm_skips_non_directional_modes() {
        let mut params = tiny_params();
        params.implicit_rdpcm_enabled = true;
        let mut levels = vec![0i32; 256];
        levels[..16].fill(5);
        let ctu = bypass_intra_ctu(
            levels,
            IntraLumaMode {
                prev_intra_luma_pred_flag: true,
                mpm_idx: Some(1), // candModeList[1] = DC
                rem_intra_luma_pred_mode: None,
            },
        );
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for x in 0..16 {
            assert_eq!(pic.sample(Plane::Luma, x, 0), 133, "row 0 at x={x}");
            assert_eq!(pic.sample(Plane::Luma, x, 5), 128, "row 5 at x={x}");
        }
    }

    /// §8.5.4.2 step 3: an inter residual block with
    /// `explicit_rdpcm_flag == 1` runs the §8.6.5 modification with
    /// mDir = `explicit_rdpcm_dir_flag` before placement.
    #[test]
    fn explicit_rdpcm_inter_residual_accumulates() {
        let params = tiny_params();
        let mut levels = vec![0i32; 16];
        levels[..4].fill(3); // row 0
        let rb = ResidualBlock {
            log2_trafo_size: 2,
            last_sig_coeff_x: 3,
            last_sig_coeff_y: 3,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: true,
            explicit_rdpcm_dir_flag: true, // vertical
        };
        let r = inter_residual_block(&params, &rb, TfComponent::Luma, 25, true).unwrap();
        assert!(r.iter().all(|&v| v == 3), "vertical accumulation: {r:?}");

        let mut levels_h = vec![0i32; 16];
        for y in 0..4 {
            levels_h[y * 4] = 2; // column 0
        }
        let rb_h = ResidualBlock {
            explicit_rdpcm_dir_flag: false, // horizontal
            levels: levels_h.into(),
            ..rb
        };
        let r = inter_residual_block(&params, &rb_h, TfComponent::Luma, 25, true).unwrap();
        assert!(r.iter().all(|&v| v == 2), "horizontal accumulation: {r:?}");
    }

    #[test]
    fn flat_intra_luma_reconstructs_to_constant_field() {
        // pred = midlevel 128 (no neighbours); luma DC −67 dequant+IDCT
        // gives a uniform −47 residual, so recSamples = 128 − 47 = 81.
        let params = tiny_params();
        let ctu = flat_intra_ctu(-67, None, None);
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Luma, x, y), 81, "luma at ({x},{y})");
            }
        }
    }

    #[test]
    fn flat_intra_chroma_cb_reconstructs_exactly() {
        // Cb DC −27 at QpC(25)=25 gives a uniform −38 residual ⇒
        // 128 − 38 = 90 (the fixture's expected.yuv Cb plane value).
        let params = tiny_params();
        let ctu = flat_intra_ctu(-67, Some(-27), None);
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(pic.sample(Plane::Cb, x, y), 90, "cb at ({x},{y})");
            }
        }
    }

    #[test]
    fn chroma_residual_produces_uniform_field() {
        // A pure-DC chroma residual reconstructs to a constant plane (the
        // inverse-transform DC basis is flat); validates the chroma
        // predict + dequant + add + clip pipeline end to end.
        let params = tiny_params();
        let ctu = flat_intra_ctu(-67, Some(-27), Some(64));
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        let cr0 = pic.sample(Plane::Cr, 0, 0);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(pic.sample(Plane::Cr, x, y), cr0, "cr uniform at ({x},{y})");
            }
        }
        assert!(cr0 > 128, "positive DC raises the Cr plane");
    }

    #[test]
    fn clip_saturates_out_of_range_reconstruction() {
        // A large negative luma DC drives pred+res below 0; the §8.4.4.1
        // Clip1Y must clamp to 0 (not wrap).
        let params = tiny_params();
        let ctu = flat_intra_ctu(-400, None, None);
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        assert_eq!(pic.sample(Plane::Luma, 0, 0), 0);
    }

    /// Build an 8×8 intra CU at `(x0, y0)` carrying the given luma-mode
    /// signalling and a uniform DC luma residual (no chroma).
    fn intra_cu_8x8(
        x0: u32,
        y0: u32,
        luma: IntraLumaMode,
        luma_dc: i32,
        chroma_pred_mode: u8,
    ) -> CodingUnit {
        let unit = TransformUnit {
            residual_luma: Some(dc_block(3, luma_dc)),
            ..Default::default()
        };
        CodingUnit {
            x0,
            y0,
            log2_cb_size: 3,
            cu_pred_mode: CuPredMode::Intra,
            cu_transquant_bypass_flag: false,
            part_mode: PartMode::Part2Nx2N,
            pcm_flag: false,
            pcm: None,
            palette: None,
            prediction_units: vec![],
            intra_luma: vec![luma],
            intra_chroma_pred_mode: vec![chroma_pred_mode],
            rqt_root_cbf: true,
            transform_tree: Some(TransformTree::Leaf {
                cbf_luma: true,
                unit,
            }),
        }
    }

    /// The §8.4.2 neighbour MPM derivation makes a CU's IntraPredModeY
    /// depend on its already-reconstructed left / above neighbours. A right
    /// CU signalling `mpm_idx == 0` against a left neighbour coded with a
    /// non-DC angular mode picks up `candModeList[0]` = the neighbour's
    /// mode (proved by inspecting the recorded IntraModeField), whereas the
    /// flat-single-CU path would have derived INTRA_DC.
    #[test]
    fn neighbour_mpm_propagates_left_cu_mode_to_right_cu() {
        let params = tiny_params();
        // Left CU (0,0): remaining-mode angular 18. Both neighbours are
        // out-of-picture ⇒ candA == candB == INTRA_DC; the step-4 ordered
        // procedure maps rem_intra_luma_pred_mode 18 (with neither DC nor
        // PLANAR below it) up to IntraPredModeY 20.
        let left = IntraLumaMode {
            prev_intra_luma_pred_flag: false,
            mpm_idx: None,
            rem_intra_luma_pred_mode: Some(18),
        };
        // Right CU (8,0): mpm_idx 0 ⇒ IntraPredModeY = candModeList[0]. Its
        // left neighbour (7,*) is the left CU (mode 20, available in z-scan
        // order); its above neighbour is out-of-picture (DC). candA(20) !=
        // candB(DC) and neither is PLANAR ⇒ candModeList[0] == candA == 20.
        let right = IntraLumaMode {
            prev_intra_luma_pred_flag: true,
            mpm_idx: Some(0),
            rem_intra_luma_pred_mode: None,
        };
        let tl = intra_cu_8x8(0, 0, left, 0, 4);
        let tr = intra_cu_8x8(8, 0, right, 0, 4);
        let bl = intra_cu_8x8(0, 8, left, 0, 4);
        let br = intra_cu_8x8(8, 8, right, 0, 4);
        let ctu = CodingTreeUnit {
            sao: None,
            quadtree: CodingQuadtree::Split(vec![
                CodingQuadtree::Leaf(Box::new(tl)),
                CodingQuadtree::Leaf(Box::new(tr)),
                CodingQuadtree::Leaf(Box::new(bl)),
                CodingQuadtree::Leaf(Box::new(br)),
            ]),
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut ctx = ReconCtx::new(16, 16, 4, 2, &TilingParams::single_tile()).unwrap();
        reconstruct_intra_ctu_ctx(&mut pic, &params, &mut ctx, &ctu).unwrap();

        // The left CU's remaining-mode 18 resolves to IntraPredModeY 20.
        assert_eq!(ctx.recorded_mode(0, 0), Some(20), "left CU mode");
        // The right CU's mpm_idx 0 picked up the left neighbour's mode 20
        // through candModeList[0] — the §8.4.2 propagation under test.
        assert_eq!(
            ctx.recorded_mode(8, 0),
            Some(20),
            "right CU inherited the left neighbour's mode via MPM"
        );
    }

    /// Counter-case: with NO recorded left neighbour (a single isolated
    /// CU), the same `mpm_idx == 0` signalling derives candModeList[0] from
    /// the all-DC fallback ⇒ INTRA_PLANAR (0), not the angular 20 above.
    #[test]
    fn isolated_cu_mpm_zero_is_planar_not_neighbour_mode() {
        let params = tiny_params();
        let right = IntraLumaMode {
            prev_intra_luma_pred_flag: true,
            mpm_idx: Some(0),
            rem_intra_luma_pred_mode: None,
        };
        let cu = intra_cu_8x8(8, 0, right, 0, 4);
        let ctu = CodingTreeUnit {
            sao: None,
            quadtree: CodingQuadtree::Leaf(Box::new(cu)),
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        let mut ctx = ReconCtx::new(16, 16, 4, 2, &TilingParams::single_tile()).unwrap();
        reconstruct_intra_ctu_ctx(&mut pic, &params, &mut ctx, &ctu).unwrap();
        // candA == candB == DC ⇒ candModeList = [PLANAR, DC, 26]; index 0
        // is INTRA_PLANAR.
        assert_eq!(ctx.recorded_mode(8, 0), Some(0));
    }

    #[test]
    fn inter_cu_is_rejected_by_intra_path() {
        let params = tiny_params();
        let mut ctu = flat_intra_ctu(-67, None, None);
        if let CodingQuadtree::Leaf(cu) = &mut ctu.quadtree {
            cu.cu_pred_mode = CuPredMode::Inter;
        }
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        assert_eq!(
            reconstruct_intra_ctu(&mut pic, &params, &ctu),
            Err(ReconError::InterNotSupported)
        );
    }

    /// End-to-end §8.5 inter reconstruction: a uni-L0 P-block with a
    /// full-pel motion vector copies a shifted reference window, then a
    /// uniform residual is added and clipped.
    #[test]
    fn inter_uni_l0_full_pel_reconstructs() {
        let params = tiny_params();
        // Reference picture: luma ramp sample(x,y) == x (mod 256), flat
        // chroma 128.
        let mut refpic = Picture::new(16, 16, 1, 8, 8);
        for y in 0..16 {
            for x in 0..16 {
                refpic.set_sample(Plane::Luma, x, y, x as i32);
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                refpic.set_sample(Plane::Cb, x, y, 128);
                refpic.set_sample(Plane::Cr, x, y, 128);
            }
        }
        let l0 = ResolvedList {
            pred_flag: true,
            mv_l: [8, 0], // +2 full luma samples right.
            mv_c: [8, 0], // 4:2:0 ⇒ mvC = mvL.
            ref_pic: &refpic,
        };
        // Unused L1 points at the same picture but pred_flag is false.
        let l1 = ResolvedList {
            pred_flag: false,
            mv_l: [0, 0],
            mv_c: [0, 0],
            ref_pic: &refpic,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        // A flat +5 luma residual over the 8x8 PU at (0,0).
        let res = vec![5i32; 8 * 8];
        reconstruct_inter_pu(
            &mut pic,
            &params,
            0,
            0,
            8,
            8,
            l0,
            l1,
            Some(&res),
            None,
            None,
        )
        .unwrap();
        // predSamples[xL] reads ref column xPb + 2 + xL = 2 + xL; + 5 res.
        for yl in 0..8 {
            for xl in 0..8 {
                assert_eq!(
                    pic.sample(Plane::Luma, xl, yl),
                    (2 + xl as i32) + 5,
                    "luma ({xl},{yl})"
                );
            }
        }
        // Chroma: flat 128 prediction, no residual ⇒ 128.
        for yc in 0..4 {
            for xc in 0..4 {
                assert_eq!(pic.sample(Plane::Cb, xc, yc), 128);
                assert_eq!(pic.sample(Plane::Cr, xc, yc), 128);
            }
        }
    }

    #[test]
    fn inter_rejects_empty_components_and_preserves_wide_first_pass() {
        let mut params = tiny_params();
        params.bit_depth_luma = 12;
        params.bit_depth_chroma = 12;
        let mut reference = Picture::new(16, 16, 1, 12, 12);
        reference.set_sample(Plane::Luma, 4, 4, 1536);
        let list = |pred_flag| ResolvedList {
            pred_flag, mv_l: [1, 0], mv_c: [0; 2], ref_pic: &reference,
        };
        let actual = crate::simd::both(|| {
            let mut dst = Picture::new(16, 16, 1, 10, 10);
            for rect in [(4, 16, 8, 0), (16, 4, 0, 8), (0, 0, 1, 4), (0, 0, 4, 1)] {
                assert!(matches!(
                    predict_inter_pu_into(&mut dst, &params, rect, list(true), list(false), None),
                    Err(ReconError::InterPred(crate::inter_pred::InterPredError::EmptyBlock))
                ));
            }
            predict_inter_pu_into(&mut dst, &params, (4, 4, 8, 8), list(true), list(false), None).unwrap();
            dst.sample(Plane::Luma, 4, 4)
        });
        // Quarter-pel tap 58, >>2 then a rounded >>4, clipped to ten bits.
        assert_eq!(actual, (1023, 1023));
    }

    #[test]
    fn inter_integer_keeps_destination_clipping() {
        let mut params = tiny_params();
        params.bit_depth_luma = 10;
        params.bit_depth_chroma = 10;
        let mut reference = Picture::new(16, 16, 1, 10, 10);
        for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
            reference.plane_mut(plane).0.fill(600);
        }
        let inactive = Picture::new(16, 16, 0, 8, 8);
        crate::simd::both(|| {
            for mv in [[0, 0], [1, 0], [0, 3], [1, 1]] {
                let list = |pred_flag| ResolvedList {
                    pred_flag, mv_l: mv, mv_c: mv,
                    ref_pic: if pred_flag { &reference } else { &inactive },
                };
                let mut dst = Picture::new(16, 16, 1, 8, 8);
                predict_inter_pu_into(&mut dst, &params, (0, 0, 8, 8), list(true), list(false), None).unwrap();
                for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
                    assert_eq!(dst.sample(plane, 0, 0), 255);
                }
            }
        });
    }

    #[test]
    fn inter_weighted_prediction_clips_at_the_wider_destination() {
        use crate::inter_pred::{PuWeights, WpListWeights};
        let mut params = tiny_params();
        params.bit_depth_luma = 8;
        params.bit_depth_chroma = 8;
        let mut reference = Picture::new(16, 16, 1, 8, 8);
        reference.plane_mut(Plane::Luma).0.fill(200);
        let list = |pred_flag| ResolvedList {
            pred_flag, mv_l: [1, 1], mv_c: [0, 0], ref_pic: &reference,
        };
        let w = WpListWeights { w_luma: 2, o_luma: 0, w_cb: 1, o_cb: 0, w_cr: 1, o_cr: 0 };
        let weights = PuWeights {
            luma_log2_weight_denom: 0, chroma_log2_weight_denom: 0, l0: w, l1: w,
        };
        crate::simd::both(|| {
            let mut dst = Picture::new(16, 16, 1, 10, 10);
            predict_inter_pu_into(&mut dst, &params, (0, 0, 8, 8), list(false), list(true), Some(&weights)).unwrap();
            assert_eq!(dst.sample(Plane::Luma, 3, 3), 400);
            let result = predict_inter_pu_into(
                &mut dst, &params, (0, 0, 8, 8), list(false), list(false), None,
            );
            assert!(matches!(result, Err(ReconError::InterPred(
                crate::inter_pred::InterPredError::EmptyPlane
            ))));
            assert_eq!(dst.sample(Plane::Luma, 3, 3), 400);
        });
    }

    #[test]
    fn integer_bipred_rounds_odd_sums_and_extends_either_reference() {
        use crate::inter_pred::{PuWeights, WpListWeights};
        let neutral = WpListWeights { w_luma: 4, o_luma: 0, w_cb: 2, o_cb: 0, w_cr: 2, o_cr: 0 };
        let mut params = tiny_params();
        for depth in [8, 10, 12, 14, 16] {
            params.bit_depth_luma = depth;
            params.bit_depth_chroma = depth;
            let max = (1i32 << depth) - 1;
            let mut a = Picture::new(16, 16, 1, depth, depth);
            let mut b = Picture::new(16, 16, 1, depth, depth);
            for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
                for (pic, k) in [(&mut a, 23), (&mut b, 46)] {
                    for (i, v) in pic.plane_mut(plane).0.iter_mut().enumerate() {
                        *v = (max - ((i as i32 * k) & 127)) as u16;
                    }
                }
            }
            for (ma, mb) in [([8, -8], [-8, 8]), ([-24, 0], [0, 0]), ([0, 0], [0, 24])] {
                for extra in [0, 3] {
                    let weights = PuWeights {
                        luma_log2_weight_denom: 2,
                        chroma_log2_weight_denom: 1,
                        l0: WpListWeights { o_luma: extra, ..neutral },
                        l1: WpListWeights { o_luma: extra, ..neutral },
                    };
                    let mut dst = Picture::new(16, 16, 1, depth, depth);
                    predict_inter_pu_into(
                        &mut dst, &params, (4, 4, 8, 8),
                        ResolvedList { pred_flag: true, mv_l: ma, mv_c: ma, ref_pic: &a },
                        ResolvedList { pred_flag: true, mv_l: mb, mv_c: mb, ref_pic: &b },
                        Some(&weights),
                    ).unwrap();
                    for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
                        let (step, offset) = if plane == Plane::Luma { (4, extra) } else { (8, 0) };
                        let size = 64 / step;
                        for y in size / 4..3 * size / 4 {
                            for x in size / 4..3 * size / 4 {
                                let at = |p: &Picture, mv: [i32; 2]| p.sample(
                                    plane, (x + mv[0] / step).clamp(0, size - 1) as usize,
                                    (y + mv[1] / step).clamp(0, size - 1) as usize,
                                );
                                let avg = (at(&a, ma) + at(&b, mb) + 1) >> 1;
                                assert_eq!(dst.sample(plane, x as usize, y as usize), (avg + offset).min(max));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn inter_neutral_list1_keeps_chroma_phase_and_clipped_edges() {
        use crate::inter_pred::{PuWeights, WpListWeights};
        let mut params = tiny_params();
        let neutral = WpListWeights { w_luma: 8, o_luma: 0, w_cb: 4, o_cb: 0, w_cr: 4, o_cr: 0 };
        let weights = PuWeights {
            luma_log2_weight_denom: 3,
            chroma_log2_weight_denom: 2,
            l0: WpListWeights { w_luma: -3, o_cr: 2, ..neutral },
            l1: neutral,
        };
        for depth in [8, 10, 12, 14] {
            params.bit_depth_luma = depth;
            params.bit_depth_chroma = depth;
            let mut reference = Picture::new(16, 16, 1, depth, depth);
            for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
                for (i, v) in reference.plane_mut(plane).0.iter_mut().enumerate() {
                    *v = (((i * 79 + 13) & 255) << (depth - 8)) as u16;
                }
            }
            for mv in [[8, -8], [4, 0], [-24, 0], [0, 24]] {
                let list = |pred_flag| ResolvedList {
                    pred_flag, mv_l: mv, mv_c: mv, ref_pic: &reference,
                };
                let (portable, arch) = crate::simd::both(|| {
                    let mut dst = Picture::new(16, 16, 1, depth, depth);
                    predict_inter_pu_into(
                        &mut dst, &params, (4, 4, 8, 8), list(false), list(true), Some(&weights),
                    ).unwrap();
                    dst
                });
                for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
                    assert_eq!(portable.plane(plane), arch.plane(plane), "{depth} {mv:?} {plane:?}");
                }
                assert_eq!(portable.sample(Plane::Luma, 4, 4), reference.sample(
                    Plane::Luma, (4 + mv[0] / 4).clamp(0, 15) as usize,
                    (4 + mv[1] / 4).clamp(0, 15) as usize,
                ));
            }
        }
    }

    /// Bi-prediction averages two reference windows; a clip guards the
    /// out-of-range sum.
    #[test]
    fn inter_bi_averages_and_clips() {
        let params = tiny_params();
        let mut a = Picture::new(16, 16, 1, 8, 8);
        let mut b = Picture::new(16, 16, 1, 8, 8);
        for y in 0..16 {
            for x in 0..16 {
                a.set_sample(Plane::Luma, x, y, 40);
                b.set_sample(Plane::Luma, x, y, 200);
            }
        }
        let l0 = ResolvedList {
            pred_flag: true,
            mv_l: [0, 0],
            mv_c: [0, 0],
            ref_pic: &a,
        };
        let l1 = ResolvedList {
            pred_flag: true,
            mv_l: [0, 0],
            mv_c: [0, 0],
            ref_pic: &b,
        };
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_inter_pu(&mut pic, &params, 0, 0, 8, 8, l0, l1, None, None, None).unwrap();
        // (40 + 200) >> 1 == 120.
        for yl in 0..8 {
            for xl in 0..8 {
                assert_eq!(pic.sample(Plane::Luma, xl, yl), 120);
            }
        }
    }

    #[test]
    fn packed_output_matches_planar_layout() {
        let params = tiny_params();
        let ctu = flat_intra_ctu(-67, Some(-27), None);
        let mut pic = Picture::new(16, 16, 1, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        let packed = pic.to_planar_u8().unwrap();
        // 256 luma + 64 cb + 64 cr.
        assert_eq!(packed.len(), 384);
        assert!(packed[..256].iter().all(|&v| v == 81));
        assert!(packed[256..320].iter().all(|&v| v == 90));
    }

    /// Picture-level driver with SAO off: a single flat CTU reconstructs to
    /// the same constant field as the per-CTU path, and the SAO pass (type
    /// 0 / both flags clear) is a no-op.
    #[test]
    fn picture_driver_single_ctu_matches_per_ctu_no_sao() {
        let params = tiny_params();
        let ctu = flat_intra_ctu(-67, Some(-27), Some(64));
        let pic_params = IntraPictureParams {
            ctb_log2_size_y: 4,
            min_tb_log2_size_y: 2,
            tiles: TilingParams::single_tile(),
            slice_sao_luma_flag: false,
            slice_sao_chroma_flag: false,
            log2_sao_offset_scale_luma: 0,
            log2_sao_offset_scale_chroma: 0,
        };
        let placed = [PlacedCtu {
            x_ctb: 0,
            y_ctb: 0,
            slice_addr_rs: 0,
            ctu: &ctu,
        }];
        let out = reconstruct_intra_picture(16, 16, &params, &pic_params, &placed).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(out.sample(Plane::Luma, x, y), 81);
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out.sample(Plane::Cb, x, y), 90);
            }
        }
    }

    /// Picture-level driver applies the §8.7.3 SAO band offset: a flat luma
    /// field at 81 with a band-offset CTB shifts every covered sample by the
    /// band's offset.
    #[test]
    fn picture_driver_applies_sao_band_offset() {
        use crate::slice_data::{SaoComponent, SaoCtbParams};
        let params = tiny_params();
        let ctu = flat_intra_ctu(-67, Some(-27), Some(64));
        // SAO band offset on luma: band_position chosen so the 81-valued
        // luma band gets a +7 offset. band_shift = bitDepth-5 = 3, so
        // sample 81 >> 3 == 10 falls in band 10; bandTable maps four
        // consecutive bands from sao_band_position. Pick band_position 10 so
        // band 10 → bandTable index 1 → offset_val[1].
        let mut luma_sao = SaoComponent {
            sao_type_idx: 1, // band offset
            ..Default::default()
        };
        luma_sao.band_position = 10;
        luma_sao.offset_abs = [7, 0, 0, 0];
        luma_sao.offset_sign = [0, 0, 0, 0];
        let ctu_sao = CodingTreeUnit {
            sao: Some(SaoCtbParams {
                merge_left: false,
                merge_up: false,
                components: [luma_sao, SaoComponent::default(), SaoComponent::default()],
            }),
            quadtree: ctu.quadtree.clone(),
        };
        let pic_params = IntraPictureParams {
            ctb_log2_size_y: 4,
            min_tb_log2_size_y: 2,
            tiles: TilingParams::single_tile(),
            slice_sao_luma_flag: true,
            slice_sao_chroma_flag: false,
            log2_sao_offset_scale_luma: 0,
            log2_sao_offset_scale_chroma: 0,
        };
        let placed = [PlacedCtu {
            x_ctb: 0,
            y_ctb: 0,
            slice_addr_rs: 0,
            ctu: &ctu_sao,
        }];
        let out = reconstruct_intra_picture(16, 16, &params, &pic_params, &placed).unwrap();
        // Luma 81 (band 10, bandTable idx 1) + offset 7 = 88.
        assert_eq!(out.sample(Plane::Luma, 4, 4), 88, "SAO band offset applied");
    }

    /// Multi-slice neighbour isolation: two 16×16 CTUs side by side in a
    /// 32×16 picture. The right CTU's `mpm_idx == 0` inherits the left
    /// CTU's angular mode 20 through the §8.4.2 MPM when both share a slice
    /// (map `[0, 0]`), but falls back to INTRA_PLANAR when the right CTU is
    /// in a different slice (map `[0, 1]`) — the §6.4.1 z-scan availability
    /// denies a neighbour across the slice boundary.
    #[test]
    fn slice_boundary_blocks_neighbour_mpm() {
        let params = tiny_params();
        let left = IntraLumaMode {
            prev_intra_luma_pred_flag: false,
            mpm_idx: None,
            rem_intra_luma_pred_mode: Some(18),
        };
        let right = IntraLumaMode {
            prev_intra_luma_pred_flag: true,
            mpm_idx: Some(0),
            rem_intra_luma_pred_mode: None,
        };
        let make_ctus = || {
            (
                CodingTreeUnit {
                    sao: None,
                    quadtree: CodingQuadtree::Leaf(Box::new(intra_cu_16x16(0, 0, left))),
                },
                CodingTreeUnit {
                    sao: None,
                    quadtree: CodingQuadtree::Leaf(Box::new(intra_cu_16x16(16, 0, right))),
                },
            )
        };

        // Same-slice baseline (map [0, 0]): the right CTU inherits mode 20.
        let (l0, r0) = make_ctus();
        let mut pic = Picture::new(32, 16, 1, 8, 8);
        let mut ctx = ReconCtx::new(32, 16, 4, 2, &TilingParams::single_tile()).unwrap();
        ctx.set_slice_addr_rs(vec![0, 0]);
        reconstruct_intra_ctu_ctx(&mut pic, &params, &mut ctx, &l0).unwrap();
        reconstruct_intra_ctu_ctx(&mut pic, &params, &mut ctx, &r0).unwrap();
        assert_eq!(ctx.recorded_mode(16, 0), Some(20), "same-slice inherits 20");

        // Cross-slice (map [0, 1]): the right CTU's left neighbour (15,*)
        // is in slice 0 ⇒ denied ⇒ MPM falls back to PLANAR.
        let (l1, r1) = make_ctus();
        let mut pic2 = Picture::new(32, 16, 1, 8, 8);
        let mut ctx2 = ReconCtx::new(32, 16, 4, 2, &TilingParams::single_tile()).unwrap();
        ctx2.set_slice_addr_rs(vec![0, 1]);
        reconstruct_intra_ctu_ctx(&mut pic2, &params, &mut ctx2, &l1).unwrap();
        reconstruct_intra_ctu_ctx(&mut pic2, &params, &mut ctx2, &r1).unwrap();
        assert_eq!(ctx2.recorded_mode(0, 0), Some(20), "left CTU mode 20");
        assert_eq!(
            ctx2.recorded_mode(16, 0),
            Some(0),
            "cross-slice right CTU falls back to PLANAR (no cross-slice MPM)"
        );
    }

    /// §7.4.7.1 SliceAddrRs map for the `multi-slice-per-frame` fixture
    /// geometry: a 64×64 picture, 16×16 CTBs ⇒ a 4×4 CTB raster grid, four
    /// row-wise independent slices at addresses 0, 4, 8, 12 (no tiles).
    /// Each CTB's SliceAddrRs is the address of its slice's first CTB.
    #[test]
    fn slice_addr_map_partitions_four_row_slices() {
        let tiling = PictureTiling::new(4, 4, 64, 64, 4, 2, &TilingParams::single_tile()).unwrap();
        let segs = [
            SliceSegmentBoundary {
                slice_segment_address: 0,
                dependent: false,
            },
            SliceSegmentBoundary {
                slice_segment_address: 4,
                dependent: false,
            },
            SliceSegmentBoundary {
                slice_segment_address: 8,
                dependent: false,
            },
            SliceSegmentBoundary {
                slice_segment_address: 12,
                dependent: false,
            },
        ];
        let map = build_slice_addr_map(&tiling, &segs);
        // Row 0 (CTBs 0..3) ⇒ SliceAddrRs 0; row 1 (4..7) ⇒ 4; etc.
        assert_eq!(
            map,
            vec![0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12]
        );
    }

    /// A dependent slice segment inherits the SliceAddrRs of the preceding
    /// independent segment.
    #[test]
    fn slice_addr_map_dependent_inherits() {
        // 4×1 CTB row. Independent slice at 0, dependent continuation at 2.
        let tiling = PictureTiling::new(4, 1, 64, 16, 4, 2, &TilingParams::single_tile()).unwrap();
        let segs = [
            SliceSegmentBoundary {
                slice_segment_address: 0,
                dependent: false,
            },
            SliceSegmentBoundary {
                slice_segment_address: 2,
                dependent: true,
            },
        ];
        let map = build_slice_addr_map(&tiling, &segs);
        // The dependent segment inherits SliceAddrRs 0 ⇒ the whole row is
        // one slice (SliceAddrRs 0).
        assert_eq!(map, vec![0, 0, 0, 0]);
    }

    /// Two independent slices split a single CTB row.
    #[test]
    fn slice_addr_map_two_independent_in_a_row() {
        let tiling = PictureTiling::new(4, 1, 64, 16, 4, 2, &TilingParams::single_tile()).unwrap();
        let segs = [
            SliceSegmentBoundary {
                slice_segment_address: 0,
                dependent: false,
            },
            SliceSegmentBoundary {
                slice_segment_address: 2,
                dependent: false,
            },
        ];
        let map = build_slice_addr_map(&tiling, &segs);
        assert_eq!(map, vec![0, 0, 2, 2]);
    }

    /// A 16×16 PART_2Nx2N intra CU at `(x0, y0)` with a uniform DC luma
    /// residual and the given luma-mode signalling (test helper).
    fn intra_cu_16x16(x0: u32, y0: u32, luma: IntraLumaMode) -> CodingUnit {
        let unit = TransformUnit {
            residual_luma: Some(dc_block(4, 0)),
            ..Default::default()
        };
        CodingUnit {
            x0,
            y0,
            log2_cb_size: 4,
            cu_pred_mode: CuPredMode::Intra,
            cu_transquant_bypass_flag: false,
            part_mode: PartMode::Part2Nx2N,
            pcm_flag: false,
            pcm: None,
            palette: None,
            prediction_units: vec![],
            intra_luma: vec![luma],
            intra_chroma_pred_mode: vec![4],
            rqt_root_cbf: true,
            transform_tree: Some(TransformTree::Leaf {
                cbf_luma: true,
                unit,
            }),
        }
    }

    // -----------------------------------------------------------------
    // §8.6.6 cross-component prediction (4:4:4)
    // -----------------------------------------------------------------

    /// 4:4:4 8-bit params for the transquant-bypass CCP fixtures.
    fn params_444() -> ReconParams {
        ReconParams {
            chroma_array_type: 3,
            ..tiny_params()
        }
    }

    /// The residual [`add_cu_residual`] adds for the `n × n`
    /// transquant-bypass coding unit at the origin (QpY 25), per plane
    /// (`[luma, cb, cr]`, row-major): the sample change over a mid-grey
    /// prediction.
    fn inter_cu_residual(params: &ReconParams, tree: &TransformTree, n: usize) -> [Vec<i32>; 3] {
        let mut pic = Picture::new(
            n,
            n,
            params.chroma_array_type,
            params.bit_depth_luma,
            params.bit_depth_chroma,
        );
        let planes = [Plane::Luma, Plane::Cb, Plane::Cr];
        for p in planes {
            let mid = 1i32 << (pic.bit_depth(p) - 1);
            let (w, h) = pic.plane_dims(p);
            for y in 0..h {
                for x in 0..w {
                    pic.set_sample(p, x, y, mid);
                }
            }
        }
        add_cu_residual(&mut pic, params, tree, 0, 0, n.trailing_zeros(), 25, true).unwrap();
        planes.map(|p| {
            let mid = 1i32 << (pic.bit_depth(p) - 1);
            let (w, h) = pic.plane_dims(p);
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .map(|(x, y)| pic.sample(p, x, y) - mid)
                .collect()
        })
    }

    /// A §7.4.9.12 `cross_comp_pred()` result with the given
    /// `ResScaleVal` (a signed power of two in −8..=8).
    fn ccp(res_scale_val: i32) -> crate::binarization::CrossCompPred {
        let mag = res_scale_val.unsigned_abs();
        assert!(mag.is_power_of_two() && mag <= 8);
        crate::binarization::CrossCompPred {
            log2_res_scale_abs_plus1: mag.trailing_zeros() + 1,
            res_scale_sign_flag: Some(u8::from(res_scale_val < 0)),
            res_scale_val,
        }
    }

    /// A 16×16 transquant-bypass 4:4:4 intra CTU: PLANAR luma (mpm 0,
    /// no neighbours), derived chroma (mode 4), raw bypass residuals.
    fn ccp_intra_ctu(
        luma_levels: Vec<i32>,
        cb_levels: Option<Vec<i32>>,
        ccp_cb: Option<crate::binarization::CrossCompPred>,
        ccp_cr: Option<crate::binarization::CrossCompPred>,
    ) -> CodingTreeUnit {
        let raw = |levels: Vec<i32>| ResidualBlock {
            log2_trafo_size: 4,
            last_sig_coeff_x: 15,
            last_sig_coeff_y: 15,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        };
        let mut unit = TransformUnit {
            residual_luma: Some(raw(luma_levels)),
            cross_comp_pred_cb: ccp_cb,
            cross_comp_pred_cr: ccp_cr,
            ..Default::default()
        };
        if let Some(l) = cb_levels {
            unit.residual_cb = vec![raw(l)];
            unit.cbf_cb_halves = [true, false];
        }
        let cu = CodingUnit {
            x0: 0,
            y0: 0,
            log2_cb_size: 4,
            cu_pred_mode: CuPredMode::Intra,
            cu_transquant_bypass_flag: true,
            part_mode: PartMode::Part2Nx2N,
            pcm_flag: false,
            pcm: None,
            palette: None,
            prediction_units: vec![],
            intra_luma: vec![IntraLumaMode {
                prev_intra_luma_pred_flag: true,
                mpm_idx: Some(0),
                rem_intra_luma_pred_mode: None,
            }],
            intra_chroma_pred_mode: vec![4],
            rqt_root_cbf: true,
            transform_tree: Some(TransformTree::Leaf {
                cbf_luma: true,
                unit,
            }),
        };
        CodingTreeUnit {
            sao: None,
            quadtree: CodingQuadtree::Leaf(Box::new(cu)),
        }
    }

    /// Eq. 8-324 with a cbf-clear chroma block: the scaled luma
    /// residual alone modifies the chroma reconstruction.
    /// rY = 8, ResScaleVal = +1 ⇒ Cb += (8 >> 3) = 1; ResScaleVal = −1
    /// ⇒ Cr += (−8 >> 3) = −1 (arithmetic shift).
    #[test]
    fn ccp_intra_uncoded_chroma_receives_scaled_luma_residual() {
        let params = params_444();
        let ctu = ccp_intra_ctu(vec![8; 256], None, Some(ccp(1)), Some(ccp(-1)));
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Luma, x, y), 136, "luma at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cb, x, y), 129, "cb at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cr, x, y), 127, "cr at ({x},{y})");
            }
        }
    }

    /// Eq. 8-324 on top of a coded chroma residual: r += scaled rY
    /// AFTER the block's own §8.6.2 output. rY = 8, coded Cb = 4,
    /// ResScaleVal = +2 ⇒ Cb residual 4 + ((2·8) >> 3) = 6.
    #[test]
    fn ccp_intra_coded_chroma_adds_scaled_luma_residual() {
        let params = params_444();
        let ctu = ccp_intra_ctu(vec![8; 256], Some(vec![4; 256]), Some(ccp(2)), None);
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Cb, x, y), 134, "cb at ({x},{y})");
                // Cr carried no cross_comp_pred and no residual.
                assert_eq!(pic.sample(Plane::Cr, x, y), 128, "cr at ({x},{y})");
            }
        }
    }

    /// Eq. 8-324 bit-depth alignment: `( rY << BitDepthC ) >> BitDepthY`
    /// rescales the luma residual into the chroma depth before the
    /// ResScaleVal multiply.
    #[test]
    fn ccp_bit_depth_alignment_rescales_luma_residual() {
        // BitDepthY = 10, BitDepthC = 8: rY = 16 → (16 << 8) >> 10 = 4;
        // scale 4 ⇒ += (4·4) >> 3 = 2.
        let mut r = vec![10i32; 4];
        apply_cross_comp_pred(&mut r, &[16, 16, -16, -16], 4, 10, 8);
        assert_eq!(r, vec![12, 12, 8, 8]);
        // Chroma deeper than luma: rY = 3 → (3 << 12) >> 8 = 48;
        // scale −8 ⇒ += (−384) >> 3 = −48.
        let mut r = vec![0i32; 2];
        apply_cross_comp_pred(&mut r, &[3, -3], -8, 8, 12);
        assert_eq!(r, vec![-48, 48]);
    }

    /// §8.5.4.3 step 5 in the inter residual path: a cbf-clear Cb block
    /// still receives the scaled luma residual, and a coded Cr block is
    /// modified after its own inverse transform.
    #[test]
    fn ccp_inter_residual_modifies_chroma() {
        let params = params_444();
        let raw = |levels: Vec<i32>| ResidualBlock {
            log2_trafo_size: 3,
            last_sig_coeff_x: 7,
            last_sig_coeff_y: 7,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        };
        let mut unit = TransformUnit {
            residual_luma: Some(raw(vec![16; 64])),
            cross_comp_pred_cb: Some(ccp(2)),
            cross_comp_pred_cr: Some(ccp(-4)),
            ..Default::default()
        };
        unit.residual_cr = vec![raw(vec![5; 64])];
        unit.cbf_cr_halves = [true, false];
        let tree = TransformTree::Leaf {
            cbf_luma: true,
            unit,
        };
        let [luma, cb, cr] = inter_cu_residual(&params, &tree, 8);
        assert!(luma.iter().all(|&v| v == 16), "luma");
        // Cb (uncoded): (2·16) >> 3 = 4.
        assert!(cb.iter().all(|&v| v == 4), "cb: {:?}", &cb[..8]);
        // Cr (coded 5): 5 + ((−4·16) >> 3) = −3.
        assert!(cr.iter().all(|&v| v == -3), "cr: {:?}", &cr[..8]);
    }

    /// §8.5.4.3: the stacked upper/lower chroma-block pair exists only
    /// for `ChromaArrayType == 2` (`blkIdx` proceeds over
    /// `0..( ChromaArrayType == 2 ? 1 : 0 )`). A 4:4:4 transform unit
    /// codes ONE chroma block — a cbf-clear Cb with cross-component
    /// prediction must modify exactly its own `nTbS` square and never
    /// synthesize a second block one TU-height below (the phantom
    /// write previously corrupted the sibling leaf's region in every
    /// split transform tree).
    #[test]
    fn ccp_444_uncoded_chroma_writes_single_block_not_stacked_halves() {
        let params = params_444();
        let raw = |levels: Vec<i32>| ResidualBlock {
            log2_trafo_size: 3,
            last_sig_coeff_x: 7,
            last_sig_coeff_y: 7,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        };
        // Top-left 8×8 leaf: luma residual 16, CCP on a cbf-clear Cb
        // (contribution (2·16) >> 3 = 4). The other three leaves are
        // empty (no luma, no chroma, no CCP).
        let ccp_leaf = TransformTree::Leaf {
            cbf_luma: true,
            unit: TransformUnit {
                residual_luma: Some(raw(vec![16; 64])),
                cross_comp_pred_cb: Some(ccp(2)),
                ..Default::default()
            },
        };
        let empty_leaf = || TransformTree::Leaf {
            cbf_luma: false,
            unit: TransformUnit::default(),
        };
        let tree = TransformTree::Split {
            cbf_cb: true,
            cbf_cb_lower: false,
            cbf_cr: false,
            cbf_cr_lower: false,
            children: Box::new([ccp_leaf, empty_leaf(), empty_leaf(), empty_leaf()]),
        };
        let [_, cb, _] = inter_cu_residual(&params, &tree, 16);
        for y in 0..16 {
            for x in 0..16 {
                let expected = if x < 8 && y < 8 { 4 } else { 0 };
                assert_eq!(cb[y * 16 + x], expected, "cb residual at ({x},{y})");
            }
        }
    }

    /// A zero ResScaleVal (`log2_res_scale_abs_plus1 == 0`) is the
    /// signalled no-op: no chroma modification, cbf-clear blocks stay
    /// zero.
    #[test]
    fn ccp_zero_scale_is_noop() {
        let params = params_444();
        let none = crate::binarization::CrossCompPred {
            log2_res_scale_abs_plus1: 0,
            res_scale_sign_flag: None,
            res_scale_val: 0,
        };
        let ctu = ccp_intra_ctu(vec![8; 256], None, Some(none), Some(none));
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Cb, x, y), 128, "cb at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cr, x, y), 128, "cr at ({x},{y})");
            }
        }
    }

    // -----------------------------------------------------------------
    // §8.6.8 adaptive colour transform (4:4:4)
    // -----------------------------------------------------------------

    /// A 16×16 transquant-bypass 4:4:4 intra CTU whose single TU has
    /// `tu_residual_act_flag == 1` and carries the given raw bypass
    /// residuals per component (all-cbf-set unless a level vec is
    /// `None`).
    fn act_intra_ctu(
        luma_levels: Option<Vec<i32>>,
        cb_levels: Option<Vec<i32>>,
        cr_levels: Option<Vec<i32>>,
    ) -> CodingTreeUnit {
        let raw = |levels: Vec<i32>| ResidualBlock {
            log2_trafo_size: 4,
            last_sig_coeff_x: 15,
            last_sig_coeff_y: 15,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        };
        let mut unit = TransformUnit {
            tu_residual_act_flag: 1,
            ..Default::default()
        };
        let cbf_luma = luma_levels.is_some();
        if let Some(l) = luma_levels {
            unit.residual_luma = Some(raw(l));
        }
        if let Some(l) = cb_levels {
            unit.residual_cb = vec![raw(l)];
            unit.cbf_cb_halves = [true, false];
        }
        if let Some(l) = cr_levels {
            unit.residual_cr = vec![raw(l)];
            unit.cbf_cr_halves = [true, false];
        }
        let cu = CodingUnit {
            x0: 0,
            y0: 0,
            log2_cb_size: 4,
            cu_pred_mode: CuPredMode::Intra,
            cu_transquant_bypass_flag: true,
            part_mode: PartMode::Part2Nx2N,
            pcm_flag: false,
            pcm: None,
            palette: None,
            prediction_units: vec![],
            intra_luma: vec![IntraLumaMode {
                prev_intra_luma_pred_flag: true,
                mpm_idx: Some(0),
                rem_intra_luma_pred_mode: None,
            }],
            intra_chroma_pred_mode: vec![4],
            rqt_root_cbf: true,
            transform_tree: Some(TransformTree::Leaf { cbf_luma, unit }),
        };
        CodingTreeUnit {
            sao: None,
            quadtree: CodingQuadtree::Leaf(Box::new(cu)),
        }
    }

    /// §8.6.8.2 lossless inverse in the intra path: coded
    /// (Y, Cg, Co) = (4, 3, 14) lifts back to component residuals
    /// (6, −4, 10) — tmp = 4 − 1 = 3, rY = 6, rCb = 3 − 7 = −4,
    /// rCr = 14 − 4 = 10 — on top of the flat 128 prediction.
    #[test]
    fn act_intra_bypass_lifts_residual_triple() {
        let params = params_444();
        let ctu = act_intra_ctu(Some(vec![4; 256]), Some(vec![3; 256]), Some(vec![14; 256]));
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Luma, x, y), 134, "luma at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cb, x, y), 124, "cb at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cr, x, y), 138, "cr at ({x},{y})");
            }
        }
    }

    /// A cbf-clear component still participates in the §8.6.8.2
    /// mixing: chroma-only (Cg = 2) produces tmp = −1 ⇒
    /// (rY, rCb, rCr) = (1, −1, −1).
    #[test]
    fn act_intra_mixes_into_uncoded_components() {
        let params = params_444();
        let ctu = act_intra_ctu(None, Some(vec![2; 256]), None);
        let mut pic = Picture::new(16, 16, 3, 8, 8);
        reconstruct_intra_ctu(&mut pic, &params, &ctu).unwrap();
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(pic.sample(Plane::Luma, x, y), 129, "luma at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cb, x, y), 127, "cb at ({x},{y})");
                assert_eq!(pic.sample(Plane::Cr, x, y), 127, "cr at ({x},{y})");
            }
        }
    }

    /// §8.5.4.1 step 4 in the inter residual path: the same
    /// (4, 3, 14) → (6, −4, 10) lifting is added onto the inter
    /// prediction.
    #[test]
    fn act_inter_residual_lifts_triple() {
        let params = params_444();
        let raw = |levels: Vec<i32>| ResidualBlock {
            log2_trafo_size: 3,
            last_sig_coeff_x: 7,
            last_sig_coeff_y: 7,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        };
        let unit = TransformUnit {
            tu_residual_act_flag: 1,
            residual_luma: Some(raw(vec![4; 64])),
            residual_cb: vec![raw(vec![3; 64])],
            residual_cr: vec![raw(vec![14; 64])],
            cbf_cb_halves: [true, false],
            cbf_cr_halves: [true, false],
            ..Default::default()
        };
        let tree = TransformTree::Leaf {
            cbf_luma: true,
            unit,
        };
        let [luma, cb, cr] = inter_cu_residual(&params, &tree, 8);
        assert!(luma.iter().all(|&v| v == 6), "luma");
        assert!(cb.iter().all(|&v| v == -4), "cb");
        assert!(cr.iter().all(|&v| v == 10), "cr");
    }

    /// §8.4.4.1 step-8 ordering: cross-component prediction applies
    /// BEFORE the §8.6.8.2 colour transform. Luma coded 8 with
    /// ResScaleVal +8 on Cb: rCb becomes 8 before the lifting ⇒
    /// tmp = 8 − 4 = 4, rY = 12, rCb = 4, rCr = 4 (Cr CCP absent,
    /// rCr = 0 + rCb after eq. 8-339... rCr = 0 → rCb' = 4 ⇒ rCr = 4).
    #[test]
    fn act_applies_after_ccp() {
        let params = params_444();
        let raw = |levels: Vec<i32>| ResidualBlock {
            log2_trafo_size: 3,
            last_sig_coeff_x: 7,
            last_sig_coeff_y: 7,
            levels: levels.into(),
            transform_skip: false,
            explicit_rdpcm_flag: false,
            explicit_rdpcm_dir_flag: false,
        };
        let unit = TransformUnit {
            tu_residual_act_flag: 1,
            residual_luma: Some(raw(vec![8; 64])),
            cross_comp_pred_cb: Some(ccp(8)),
            ..Default::default()
        };
        let tree = TransformTree::Leaf {
            cbf_luma: true,
            unit,
        };
        let [luma, cb, cr] = inter_cu_residual(&params, &tree, 8);
        assert!(luma.iter().all(|&v| v == 12), "luma");
        assert!(cb.iter().all(|&v| v == 4), "cb");
        assert!(cr.iter().all(|&v| v == 4), "cr");
    }

    /// A used reference of another bit depth (a stream that replaced its
    /// SPS while still referencing a picture coded under the old one) is an
    /// error with either kernel set, never a panic or a prediction read
    /// through the current depth's narrow lanes: a constant 10-bit 1023
    /// reference, an 8-bit picture and an 8×8 half-sample `(2, 0)` luma
    /// phase, whose 8-bit tap sums would wrap in 16 bits.
    #[test]
    fn inter_prediction_rejects_a_reference_of_another_bit_depth() {
        let params = tiny_params();
        let mut reference = Picture::new(16, 16, 1, 10, 10);
        for plane in [Plane::Luma, Plane::Cb, Plane::Cr] {
            let (w, h) = reference.plane_dims(plane);
            for y in 0..h {
                for x in 0..w {
                    reference.set_sample(plane, x, y, 1023);
                }
            }
        }
        let list = |pred_flag| ResolvedList {
            pred_flag,
            mv_l: [2, 0],
            mv_c: crate::motion::derive_chroma_mv([2, 0], 2, 2),
            ref_pic: &reference,
        };
        let (portable, arch) = crate::simd::both(|| {
            let mut pic = Picture::new(16, 16, 1, 8, 8);
            reconstruct_inter_pu_weighted(
                &mut pic,
                &params,
                4,
                4,
                8,
                8,
                list(true),
                list(false),
                None,
                None,
                None,
                None,
            )
            .map_err(|e| e.to_string())
        });
        for result in [portable, arch] {
            let error = result.expect_err("a 10-bit reference of an 8-bit picture");
            assert!(error.contains("reference picture"), "{error}");
        }
    }
    /// The 16-bit default combine against eqs 8-262..8-264 evaluated in
    /// wide arithmetic: every bit depth of the 16-bit path, both list
    /// forms, with and without residual, over intermediate samples
    /// across their whole range (extremes included) and residuals far
    /// outside the sample range, at every row length up to 70.
    #[test]
    fn default_combine16_matches_the_wide_equations() {
        let bias = crate::inter_pred::MID_BIAS;
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for bd in 8u8..=12 {
            let max = (1i32 << bd) - 1;
            let shift1 = 14 - i32::from(bd);
            let offset1 = 1i32 << (shift1 - 1);
            let (shift2, offset2) = (shift1 + 1, 1i32 << shift1);
            let k = (bias + offset1) as i16;
            // The intermediate range of [`crate::inter_pred::mid_fits_16`].
            let (lo, hi) = (-16896i32, 33278i32);
            for w in 1..=70usize {
                let mid = |next: &mut dyn FnMut() -> u64| -> i16 {
                    let v = match next() % 8 {
                        0 => lo,
                        1 => hi,
                        2 => hi - (next() % 64) as i32,
                        3 => lo + (next() % 64) as i32,
                        _ => lo + (next() % (hi - lo + 1) as u64) as i32,
                    };
                    (v - bias) as i16
                };
                let a: Vec<i16> = (0..w).map(|_| mid(&mut next)).collect();
                let b: Vec<i16> = (0..w).map(|_| mid(&mut next)).collect();
                let r: Vec<i32> = (0..w)
                    .map(|_| match next() % 6 {
                        0 => i32::MAX,
                        1 => i32::MIN,
                        2 => (next() % 100_000) as i32 - 50_000,
                        _ => (next() % (2 * max as u64 + 1)) as i32 - max,
                    })
                    .collect();
                for bi in [false, true] {
                    for with_res in [false, true] {
                        let mut got = vec![0u16; w];
                        default_combine_row16(
                            &mut got,
                            &a,
                            bi.then_some(&b[..]),
                            with_res.then_some(&r[..]),
                            k,
                            shift1 as u32,
                            max as i16,
                        );
                        for x in 0..w {
                            let (pa, pb) = (i32::from(a[x]) + bias, i32::from(b[x]) + bias);
                            let p = if bi {
                                ((pa + pb + offset2) >> shift2).clamp(0, max)
                            } else {
                                ((pa + offset1) >> shift1).clamp(0, max)
                            };
                            let want = if with_res {
                                (i64::from(p) + i64::from(r[x])).clamp(0, i64::from(max)) as u16
                            } else {
                                p as u16
                            };
                            assert_eq!(got[x], want, "bd {bd} w {w} x {x} bi {bi} res {with_res}");
                        }
                    }
                }
            }
        }
    }
}
