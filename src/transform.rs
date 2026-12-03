//! §8.6.2 / §8.6.3 / §8.6.4 — scaling, transformation and residual
//! array construction prior to the deblocking filter process.
//!
//! This module turns the parsed `TransCoeffLevel[ xC ][ yC ]` array of
//! one transform block (produced by the [`crate::residual`] §7.3.8.11
//! driver) into the `(nTbS)x(nTbS)` array `r` of residual samples that
//! the picture-construction step (§8.6.7) adds to the prediction.
//!
//! Three ITU-T H.265 (08/2021) processes are implemented, in the
//! dependency order the spec invokes them:
//!
//! * §8.6.3 **scaling process for transform coefficients**
//!   ([`scale_coefficients`]) — the dequantization step. Each
//!   `TransCoeffLevel[ x ][ y ]` is multiplied by the scaling factor
//!   `m[ x ][ y ]` (a flat 16 when `scaling_list_enabled_flag == 0`,
//!   else `ScalingFactor[ sizeId ][ matrixId ][ x ][ y ]`), the
//!   `levelScale[ qP % 6 ]` rational-step list, and `1 << ( qP / 6 )`,
//!   then offset-rounded by `bdShift` and clipped to
//!   `[ coeffMin, coeffMax ]` (equations 8-300..8-309).
//! * §8.6.4 **transformation process for scaled transform
//!   coefficients** ([`inverse_transform`]) — the separable inverse
//!   transform. Each column then each row is passed through the
//!   §8.6.4.2 one-dimensional transform ([`transform_1d`]); the
//!   `trType == 1` 4x4 alternate transform (the DST-VII matrix of
//!   equation 8-316) is selected only for `MODE_INTRA` 4x4 luma
//!   blocks, every other block uses the `trType == 0` partial-butterfly
//!   DCT-II matrix of equations 8-318..8-321. The intermediate column
//!   result is offset-rounded by 7 and clipped (equation 8-314).
//! * §8.6.2 **scaling and transformation process** ([`residual_block`])
//!   — the orchestration that selects between the
//!   `cu_transquant_bypass_flag` pass-through (with the §8.6.2
//!   `rotateCoeffs` reordering, equation 8-297), the
//!   `transform_skip_flag` `tsShift` left-shift (equation 8-298), and
//!   the full scale-then-transform path, applying the final `bdShift`
//!   offset-round (equation 8-299).
//!
//! All arithmetic is integer-exact per the spec: products use `i64`
//! intermediates (the §8.6.3 scale product can exceed `i32` for the
//! `extended_precision_processing_flag` ranges), and every clip uses
//! the `Clip3` bounds the surrounding subclause derives.
//!
//! ## Scope
//!
//! The transform-domain numerics are self-contained: the inputs are
//! the decoded `TransCoeffLevel` array, the derived quantization
//! parameter `qP`, the bit depth, and the small set of SPS/PPS/CU
//! flags the three subclauses read. The §8.6.1 `qP` derivation, the
//! §8.6.5 transform-bypass RDPCM residual modification, the §8.6.6
//! cross-component-prediction modification, and the §8.6.7 picture
//! construction are the consumers' / follow-ups' responsibility — this
//! module stops at the `(nTbS)x(nTbS)` array `r`.

use std::cell::RefCell;

use crate::scaling_list::ScalingFactorMatrix;

/// §8.6.3 `levelScale[ k ]` rational quantization-step list, indexed by
/// `qP % 6` (the list is `{ 40, 45, 51, 57, 64, 72 }`).
pub const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// Colour component of the current transform block, naming the
/// `cIdx` value (0 = luma, 1 = Cb, 2 = Cr) the three subclauses branch
/// on for bit depth and `coeffMin` / `coeffMax`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Component {
    /// `cIdx == 0` — luma. Uses `BitDepthY` and `CoeffMin/MaxY`.
    Luma,
    /// `cIdx == 1` — Cb chroma. Uses `BitDepthC` and `CoeffMin/MaxC`.
    Cb,
    /// `cIdx == 2` — Cr chroma. Uses `BitDepthC` and `CoeffMin/MaxC`.
    Cr,
}

impl Component {
    /// `true` for the two chroma components (`cIdx != 0`).
    #[inline]
    #[must_use]
    pub fn is_chroma(self) -> bool {
        !matches!(self, Component::Luma)
    }
}

/// §8.6.4 `CuPredMode[ xTbY ][ yTbY ]` — the prediction mode of the
/// coding unit covering the transform block. Only the §8.6.2
/// `rotateCoeffs` and §8.6.4 `trType` derivations read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredMode {
    /// `MODE_INTRA`.
    Intra,
    /// `MODE_INTER` (or `MODE_SKIP`, which shares the inter transform
    /// path for residual purposes).
    Inter,
}

/// Errors from the §8.6.2 / §8.6.3 / §8.6.4 processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformError {
    /// `nTbS` (the `1 << log2TrafoSize` block side) was not one of the
    /// four legal transform-block sizes (4, 8, 16, 32).
    InvalidBlockSize(usize),
    /// The `TransCoeffLevel` (or `ScalingFactor`) input array did not
    /// hold exactly `nTbS * nTbS` elements.
    LengthMismatch {
        /// The `nTbS * nTbS` count the block requires.
        expected: usize,
        /// The element count actually supplied.
        got: usize,
    },
    /// `bitDepth` was outside the 8..=16 range the equations are
    /// dimensioned for.
    InvalidBitDepth(u8),
}

impl core::fmt::Display for TransformError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBlockSize(n) => {
                write!(
                    f,
                    "invalid transform block size nTbS = {n} (expected 4/8/16/32)"
                )
            }
            Self::LengthMismatch { expected, got } => {
                write!(
                    f,
                    "coefficient array length {got} != nTbS*nTbS = {expected}"
                )
            }
            Self::InvalidBitDepth(b) => write!(f, "invalid bitDepth {b} (expected 8..=16)"),
        }
    }
}

impl std::error::Error for TransformError {}

/// `log2( nTbS )` for a legal transform-block side, or `None` if `n_tbs`
/// is not 4 / 8 / 16 / 32.
#[inline]
fn log2_tbs(n_tbs: usize) -> Option<u32> {
    match n_tbs {
        4 => Some(2),
        8 => Some(3),
        16 => Some(4),
        32 => Some(5),
        _ => None,
    }
}

/// §7.4.5 equations 7-27..7-30 — `CoeffMin` / `CoeffMax` for the given
/// `bitDepth` and `extended_precision_processing_flag`.
///
/// Returns `( coeffMin, coeffMax )`. With the flag clear the range is
/// the fixed `[ −32768, 32767 ]`; with it set the magnitude widens to
/// `Max( 15, bitDepth + 6 )` bits.
#[inline]
#[must_use]
pub fn coeff_range(bit_depth: u8, extended_precision: bool) -> (i32, i32) {
    let log2_range = if extended_precision {
        core::cmp::max(15, bit_depth as i32 + 6)
    } else {
        15
    };
    let mag = 1i32 << log2_range;
    (-mag, mag - 1)
}

/// `Clip3( lo, hi, x )` — clamp `x` to the inclusive `[ lo, hi ]` range
/// (§5, the clause-8 `Clip3` operator), on `i64`.
#[inline]
fn clip3(lo: i64, hi: i64, x: i64) -> i64 {
    x.clamp(lo, hi)
}

/// §8.6.3 — scaling (dequantization) process for transform
/// coefficients.
///
/// Inputs:
/// * `levels` — the `TransCoeffLevel[ x ][ y ]` array, row-major by
///   `y` (`levels[ y * nTbS + x ]`), as [`crate::residual::ResidualBlock`]
///   stores it.
/// * `n_tbs` — the block side `nTbS` (4 / 8 / 16 / 32).
/// * `q_p` — the quantization parameter `qP` derived by §8.6.2.
/// * `bit_depth` — `BitDepthY` for luma, `BitDepthC` for chroma.
/// * `extended_precision` — `extended_precision_processing_flag`.
/// * `scaling` — the per-position scaling factor `m[ x ][ y ]`:
///   `Some( ScalingFactor )` when `scaling_list_enabled_flag == 1` and
///   the §8.6.3 "flat 16" exception does not apply, else `None` (a flat
///   16 is used). The matrix is indexed `at( x, y )`.
///
/// Output: the `(nTbS)x(nTbS)` array `d` of scaled coefficients,
/// row-major by `y`.
///
/// # Errors
/// [`TransformError::InvalidBlockSize`] for a non-4/8/16/32 `n_tbs`,
/// [`TransformError::LengthMismatch`] if `levels` (or `scaling`) is not
/// `n_tbs * n_tbs` long, [`TransformError::InvalidBitDepth`] for a
/// `bit_depth` outside 8..=16.
pub fn scale_coefficients(
    levels: &[i32],
    n_tbs: usize,
    q_p: u32,
    bit_depth: u8,
    extended_precision: bool,
    scaling: Option<&ScalingFactorMatrix>,
) -> Result<Vec<i32>, TransformError> {
    let mut d = vec![0i32; n_tbs.saturating_mul(n_tbs).min(1024)];
    scale_coefficients_into(
        levels,
        n_tbs,
        q_p,
        bit_depth,
        extended_precision,
        scaling,
        (n_tbs, n_tbs),
        &mut d,
    )?;
    Ok(d)
}

/// Scale a validated support rectangle into caller-owned storage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scale_coefficients_into(
    levels: &[i32],
    n_tbs: usize,
    q_p: u32,
    bit_depth: u8,
    extended_precision: bool,
    scaling: Option<&ScalingFactorMatrix>,
    (cols, rows): (usize, usize),
    out: &mut [i32],
) -> Result<(), TransformError> {
    let scaler = Scaler::new(levels, n_tbs, q_p, bit_depth, extended_precision, scaling)?;
    if out.len() != n_tbs * n_tbs {
        return Err(TransformError::LengthMismatch {
            expected: n_tbs * n_tbs,
            got: out.len(),
        });
    }
    out.fill(0);
    for y in 0..rows {
        for x in 0..cols {
            out[y * n_tbs + x] = scaler.scale(levels[y * n_tbs + x], x, y);
        }
    }
    Ok(())
}

/// The §8.6.3 scaling of one transform block's levels (equation 8-309),
/// with its inputs validated.
struct Scaler<'a> {
    level_scale: i64,
    qp_div6: u32,
    round: i64,
    bd_shift: i32,
    coeff_min: i64,
    coeff_max: i64,
    scaling: Option<&'a ScalingFactorMatrix>,
    /// `16 · levelScale` when the block scales in `i32` lanes: flat `m`,
    /// no extended precision and `qP / 6 <= bdShift + 3` (every
    /// conformant `qP`: `qP / 6 <= BitDepth` while `bdShift = BitDepth +
    /// log2( nTbS ) − 5`). For `|level| <= 2^15` each product
    /// `level · 16 · levelScale` then stays below 2^26 and each shifted
    /// value below 2^30.
    flat_i32: Option<i32>,
}

impl<'a> Scaler<'a> {
    /// Validates the [`scale_coefficients`] inputs and derives the
    /// block's scaling constants.
    fn new(
        levels: &[i32],
        n_tbs: usize,
        q_p: u32,
        bit_depth: u8,
        extended_precision: bool,
        scaling: Option<&'a ScalingFactorMatrix>,
    ) -> Result<Self, TransformError> {
        let log2_tbs = log2_tbs(n_tbs).ok_or(TransformError::InvalidBlockSize(n_tbs))?;
        if !(8..=16).contains(&bit_depth) {
            return Err(TransformError::InvalidBitDepth(bit_depth));
        }
        let count = n_tbs * n_tbs;
        if levels.len() != count {
            return Err(TransformError::LengthMismatch {
                expected: count,
                got: levels.len(),
            });
        }
        if let Some(m) = scaling {
            let m_count = m.dim as usize * m.dim as usize;
            if m_count != count {
                return Err(TransformError::LengthMismatch {
                    expected: count,
                    got: m_count,
                });
            }
        }

        // §8.6.3 equations 8-300/8-304 (log2TransformRange),
        // 8-301/8-305 (bdShift), 8-302..8-307 (coeffMin/coeffMax).
        let log2_transform_range = if extended_precision {
            core::cmp::max(15, bit_depth as i32 + 6)
        } else {
            15
        };
        let bd_shift = bit_depth as i32 + log2_tbs as i32 + 10 - log2_transform_range;
        let (coeff_min, coeff_max) = coeff_range(bit_depth, extended_precision);
        let qp_div6 = q_p / 6;
        let level_scale = LEVEL_SCALE[(q_p % 6) as usize];
        let flat_i32 = (scaling.is_none()
            && !extended_precision
            && i64::from(qp_div6) <= i64::from(bd_shift) + 3)
            .then(|| 16 * level_scale);
        Ok(Self {
            level_scale: i64::from(level_scale),
            qp_div6,
            // bdShift is always >= 1 for the dimensioned ranges (bitDepth
            // >= 8, log2TrafoSize >= 2, log2TransformRange <= bitDepth +
            // 6), so the (1 << (bdShift - 1)) rounding offset is
            // well-formed.
            round: 1i64 << (bd_shift - 1),
            bd_shift,
            coeff_min: i64::from(coeff_min),
            coeff_max: i64::from(coeff_max),
            scaling,
            flat_i32,
        })
    }

    /// Vectorized contiguous scaling of the first `rows` rows of `levels` into `d[..rows * n]`.
    fn scale_rows(&self, levels: &[i32], n: usize, rows: usize, d: &mut [i32]) {
        let len = rows * n;
        let levels = &levels[..len];
        let dst = &mut d[..len];
        if let Some(f) = self.flat_i32 {
            let (s, b) = (self.qp_div6 as i32, self.bd_shift);
            let (up, down, round) = if s < b {
                (0, b - s, 1 << (b - 1 - s))
            } else {
                (s - b, 0, 0)
            };
            let (lo, hi) = (self.coeff_min as i32, self.coeff_max as i32);
            let mut wide = false;
            for (o, &level) in dst.iter_mut().zip(levels) {
                wide |= level.unsigned_abs() > 1 << 15;
                *o = ((level.wrapping_mul(f) << up).wrapping_add(round) >> down).clamp(lo, hi);
            }
            if !wide {
                return;
            }
        }
        for (y, (row, out_row)) in levels
            .chunks_exact(n)
            .zip(dst.chunks_exact_mut(n))
            .enumerate()
        {
            for (x, (&level, o)) in row.iter().zip(out_row).enumerate() {
                *o = self.scale(level, x, y);
            }
        }
    }

    /// `d[ x ][ y ]` for `TransCoeffLevel[ x ][ y ] == level`.
    #[inline]
    fn scale(&self, level: i32, x: usize, y: usize) -> i32 {
        // A zero level scales to ( round >> bdShift ) == 0 (the offset is
        // 1 << ( bdShift − 1 )), so only coded positions need the
        // product.
        if level == 0 {
            return 0;
        }
        if let Some(f) = self.flat_i32
            && level.unsigned_abs() <= 1 << 15
        {
            let (s, b) = (self.qp_div6 as i32, self.bd_shift);
            let value = if s < b {
                (level * f + (1 << (b - 1 - s))) >> (b - s)
            } else {
                (level * f) << (s - b)
            };
            return value.clamp(self.coeff_min as i32, self.coeff_max as i32);
        }
        // §8.6.3 m[ x ][ y ]: flat 16 unless an explicit ScalingFactor
        // matrix is supplied (the caller folds the "transform_skip &&
        // nTbS > 4 ⇒ 16" exception into the `scaling` argument it passes).
        let m = self.scaling.map_or(16i64, |sf| sf.at(x, y) as i64);
        // §8.6.3 eq. 8-309: clip( (TransCoeffLevel * m * levelScale
        // << (qP/6)) + round ) >> bdShift.
        let prod = (level as i64) * m * self.level_scale;
        let shifted = (prod << self.qp_div6) + self.round;
        clip3(self.coeff_min, self.coeff_max, shifted >> self.bd_shift) as i32
    }
}

/// §8.6.4.2 equation 8-316 — the `trType == 1` 4x4 alternate (DST-VII)
/// transform matrix, `transMatrix[ i ][ j ]`, row-major.
#[rustfmt::skip]
pub(crate) const DST4: [[i32; 4]; 4] = [
    [29,  55,  74,  84],
    [74,  74,   0, -74],
    [84, -29, -74,  55],
    [55, -84,  74, -29],
];

/// §8.6.4.2 equations 8-318..8-321 — the `trType == 0` 32x32 DCT-II
/// transform matrix `transMatrix[ m ][ n ]` (`m`, `n` = 0..31),
/// row-major. The smaller 4 / 8 / 16 transforms subsample column `n`
/// at stride `1 << ( 5 − log2( nTbS ) )` per equation 8-317.
#[rustfmt::skip]
pub(crate) const DCT32: [[i32; 32]; 32] = [
    [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    [90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4, -4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90],
    [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90, -90, -87, -80, -70, -57, -43, -25, -9, 9, 25, 43, 57, 70, 80, 87, 90],
    [90, 82, 67, 46, 22, -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13, 13, 38, 61, 78, 88, 90, 85, 73, 54, 31, 4, -22, -46, -67, -82, -90],
    [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89, 89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
    [88, 67, 31, -13, -54, -82, -90, -78, -46, -4, 38, 73, 90, 85, 61, 22, -22, -61, -85, -90, -73, -38, 4, 46, 78, 90, 82, 54, 13, -31, -67, -88],
    [87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87, -87, -57, -9, 43, 80, 90, 70, 25, -25, -70, -90, -80, -43, 9, 57, 87],
    [85, 46, -13, -67, -90, -73, -22, 38, 82, 88, 54, -4, -61, -90, -78, -31, 31, 78, 90, 61, 4, -54, -88, -82, -38, 22, 73, 90, 67, 13, -46, -85],
    [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
    [82, 22, -54, -90, -61, 13, 78, 85, 31, -46, -90, -67, 4, 73, 88, 38, -38, -88, -73, -4, 67, 90, 46, -31, -85, -78, -13, 61, 90, 54, -22, -82],
    [80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80, -80, -9, 70, 87, 25, -57, -90, -43, 43, 90, 57, -25, -87, -70, 9, 80],
    [78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 31, 90, 54, -38, -90, -46, 46, 90, 38, -54, -90, -31, 61, 88, 22, -67, -85, -13, 73, 82, 4, -78],
    [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75, 75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
    [73, -31, -90, -22, 78, 67, -38, -90, -13, 82, 61, -46, -88, -4, 85, 54, -54, -85, 4, 88, 46, -61, -82, 13, 90, 38, -67, -78, 22, 90, 31, -73],
    [70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70, -70, 43, 87, -9, -90, -25, 80, 57, -57, -80, 25, 90, 9, -87, -43, 70],
    [67, -54, -78, 38, 85, -22, -90, 4, 90, 13, -88, -31, 82, 46, -73, -61, 61, 73, -46, -82, 31, 88, -13, -90, -4, 90, 22, -85, -38, 78, 54, -67],
    [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
    [61, -73, -46, 82, 31, -88, -13, 90, -4, -90, 22, 85, -38, -78, 54, 67, -67, -54, 78, 38, -85, -22, 90, 4, -90, 13, 88, -31, -82, 46, 73, -61],
    [57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57, -57, 80, 25, -90, 9, 87, -43, -70, 70, 43, -87, -9, 90, -25, -80, 57],
    [54, -85, -4, 88, -46, -61, 82, 13, -90, 38, 67, -78, -22, 90, -31, -73, 73, 31, -90, 22, 78, -67, -38, 90, -13, -82, 61, 46, -88, 4, 85, -54],
    [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50, 50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
    [46, -90, 38, 54, -90, 31, 61, -88, 22, 67, -85, 13, 73, -82, 4, 78, -78, -4, 82, -73, -13, 85, -67, -22, 88, -61, -31, 90, -54, -38, 90, -46],
    [43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43, -43, 90, -57, -25, 87, -70, -9, 80, -80, 9, 70, -87, 25, 57, -90, 43],
    [38, -88, 73, -4, -67, 90, -46, -31, 85, -78, 13, 61, -90, 54, 22, -82, 82, -22, -54, 90, -61, -13, 78, -85, 31, 46, -90, 67, 4, -73, 88, -38],
    [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
    [31, -78, 90, -61, 4, 54, -88, 82, -38, -22, 73, -90, 67, -13, -46, 85, -85, 46, 13, -67, 90, -73, 22, 38, -82, 88, -54, -4, 61, -90, 78, -31],
    [25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25, -25, 70, -90, 80, -43, -9, 57, -87, 87, -57, 9, 43, -80, 90, -70, 25],
    [22, -61, 85, -90, 73, -38, -4, 46, -78, 90, -82, 54, -13, -31, 67, -88, 88, -67, 31, 13, -54, 82, -90, 78, -46, 4, 38, -73, 90, -85, 61, -22],
    [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18, 18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
    [13, -38, 61, -78, 88, -90, 85, -73, 54, -31, 4, 22, -46, 67, -82, 90, -90, 82, -67, 46, -22, -4, 31, -54, 73, -85, 90, -88, 78, -61, 38, -13],
    [9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9, -9, 25, -43, 57, -70, 80, -87, 90, -90, 87, -80, 70, -57, 43, -25, 9],
    [4, -13, 22, -31, 38, -46, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90, 90, -90, 88, -85, 82, -78, 73, -67, 61, -54, 46, -38, 31, -22, 13, -4],
];

/// §8.6.4.2 — the one-dimensional transformation process.
///
/// `trType == 1` (the `tr_type == true` argument) applies the 4x4
/// DST-VII matrix multiplication of equation 8-316 (valid only for
/// `n_tbs == 4`); `trType == 0` applies the equation 8-317 DCT-II
/// matrix multiplication, subsampling the 32x32 base matrix's column
/// index at stride `1 << ( 5 − log2( nTbS ) )`.
///
/// `input` is the length-`n_tbs` list `x[ j ]`; the return is the
/// length-`n_tbs` list `y[ i ]`. Products accumulate in `i64`.
#[must_use]
#[cfg(test)]
fn transform_1d(input: &[i64], n_tbs: usize, tr_type: bool) -> Vec<i64> {
    let mut out = vec![0i64; n_tbs];
    if tr_type {
        // §8.6.4.2 eq. 8-315/8-316: y[i] = Σ_j transMatrix[i][j] * x[j],
        // the 4x4 DST. trType == 1 is only ever invoked with nTbS == 4.
        //
        // The printed eq.-8-316 matrix follows the same index convention
        // eq. 8-318 states for the DCT base table ("transMatrix[ m ][ n ]
        // ... with m = 0..15" — the first printed index is the column):
        // each printed brace row is a *column* of transMatrix, so
        // `transMatrix[ i ][ j ]` reads the in-code row-major [`DST4`]
        // at `[ j ][ i ]`, exactly like the transposed [`DCT32`] read
        // below. Verified byte-exact against the qp-high / qp-low
        // fixture decodes (a literal `[ i ][ j ]` read of the printed
        // rows diverges from the conformance output).
        for (i, oi) in out.iter_mut().enumerate() {
            let mut acc = 0i64;
            for (j, &xj) in input.iter().enumerate() {
                acc += DST4[j][i] as i64 * xj;
            }
            *oi = acc;
        }
    } else {
        // §8.6.4.2 eq. 8-317: y[i] = Σ_j transMatrix[i][j * stride] *
        // x[j], stride = 1 << (5 - log2(nTbS)).
        //
        // The §8.6.4.2 transMatrix is laid out (eq. 8-318/8-319) so that
        // `transMatrix[ m ][ n ]` = `transMatrixCol0to15[ m ][ n ]` with
        // `m` the column index 0..15 and `n` the row index 0..31; i.e.
        // the named base table is indexed [column][row]. The in-code
        // [`DCT32`] is the natural row-major listing of that base table,
        // so `DCT32[ a ][ b ] == transMatrix[ b ][ a ]`. Equation 8-317's
        // `transMatrix[ i ][ j*stride ]` therefore reads `DCT32[ j*stride
        // ][ i ]` — the column index `j*stride` becomes the DCT32 row.
        // (For DC-only input this yields the constant row-0 basis, the
        // uniform synthesis the inverse transform must produce.)
        let log2 = log2_tbs(n_tbs).expect("transform_1d called with non-2^k nTbS");
        let stride = 1usize << (5 - log2);
        for (i, oi) in out.iter_mut().enumerate() {
            let mut acc = 0i64;
            for (j, &xj) in input.iter().enumerate() {
                acc += DCT32[j * stride][i] as i64 * xj;
            }
            *oi = acc;
        }
    }
    out
}

/// Encoder-side forward DCT-II 1-D over the same §8.6.4.2 basis the
/// inverse synthesizes from: `y[ u ] = Σ_x DCT32[ u * stride ][ x ] *
/// x[ x ]` — the transpose of the [`transform_1d`] `trType == 0`
/// analysis, so an inverse-transformed forward output reproduces the
/// input up to the normalization shifts the encoder applies.
pub(crate) fn forward_dct_1d(input: &[i64], n_tbs: usize) -> Vec<i64> {
    let log2 = log2_tbs(n_tbs).expect("forward_dct_1d called with non-2^k nTbS");
    let stride = 1usize << (5 - log2);
    (0..n_tbs)
        .map(|u| {
            input
                .iter()
                .enumerate()
                .map(|(x, &xv)| DCT32[u * stride][x] as i64 * xv)
                .sum()
        })
        .collect()
}

/// Encoder-side forward DST-VII 1-D (the `trType == 1` 4x4 alternate
/// transform): `y[ i ] = Σ_j DST4[ i ][ j ] * x[ j ]` — the transpose of
/// the eq. 8-316 synthesis, so an inverse-transformed forward output
/// reproduces the input up to the encoder's normalization shifts.
pub(crate) fn forward_dst4_1d(input: &[i64]) -> Vec<i64> {
    debug_assert_eq!(input.len(), 4, "forward_dst4_1d is 4-point only");
    (0..4)
        .map(|i| {
            input
                .iter()
                .enumerate()
                .map(|(j, &xj)| DST4[i][j] as i64 * xj)
                .sum()
        })
        .collect()
}

/// §8.6.4 — transformation process for scaled transform coefficients.
///
/// Inputs:
/// * `d` — the scaled-coefficient array from §8.6.3, row-major by `y`
///   (`d[ y * nTbS + x ]`).
/// * `n_tbs` — the block side.
/// * `pred_mode` / `component` — select the §8.6.4 `trType` (the 4x4
///   DST is taken only for `MODE_INTRA`, `nTbS == 4`, luma).
/// * `bit_depth` / `extended_precision` — fix the §8.6.4 intermediate
///   `coeffMin` / `coeffMax` clip (equation 8-314).
///
/// Output: the `(nTbS)x(nTbS)` array `r` of pre-`bdShift` residual
/// samples, row-major by `y`. The final §8.6.2 equation-8-299
/// `bdShift` offset-round is applied by [`residual_block`], not here.
///
/// # Errors
/// [`TransformError::InvalidBlockSize`] / [`TransformError::LengthMismatch`]
/// / [`TransformError::InvalidBitDepth`] as for [`scale_coefficients`].
pub fn inverse_transform(
    d: &[i32],
    n_tbs: usize,
    pred_mode: PredMode,
    component: Component,
    bit_depth: u8,
    extended_precision: bool,
) -> Result<Vec<i32>, TransformError> {
    if log2_tbs(n_tbs).is_none() {
        return Err(TransformError::InvalidBlockSize(n_tbs));
    }
    if !(8..=16).contains(&bit_depth) {
        return Err(TransformError::InvalidBitDepth(bit_depth));
    }
    let count = n_tbs * n_tbs;
    if d.len() != count {
        return Err(TransformError::LengthMismatch {
            expected: count,
            got: d.len(),
        });
    }

    // §8.6.4 trType: 1 iff MODE_INTRA, nTbS == 4, cIdx == 0.
    let tr_type =
        matches!(pred_mode, PredMode::Intra) && n_tbs == 4 && matches!(component, Component::Luma);
    let mut r = vec![0i32; n_tbs * n_tbs];
    // The coded coefficients are sparse: the §7.3.8.11 scan never places
    // a level past the last significant position, so the rows below the
    // last non-zero row and the columns right of the last non-zero
    // column are all zero. Zero inputs contribute nothing to either
    // matrix product, so the passes run over the non-zero extent only (an
    // all-zero block synthesizes to all zeros).
    if let Some(extent) = nonzero_extent(d, n_tbs) {
        inverse_transform_passes(
            (d, n_tbs),
            n_tbs,
            tr_type,
            (bit_depth, extended_precision),
            extent,
            0,
            &mut r,
        );
    }
    Ok(r)
}

/// One past the last non-zero column and row of the row-major `n × n`
/// `block` (`n` a validated transform size), `None` when it is all zero.
fn nonzero_extent(block: &[i32], n: usize) -> Option<(usize, usize)> {
    match n {
        4 => extent_of::<4>(block),
        8 => extent_of::<8>(block),
        16 => extent_of::<16>(block),
        32 => extent_of::<32>(block),
        _ => unreachable!("transform size {n} validated by the caller"),
    }
}

/// [`nonzero_extent`] for `N × N`: every row ORed into one column mask,
/// without early exits, so each row is a few whole-vector operations.
fn extent_of<const N: usize>(block: &[i32]) -> Option<(usize, usize)> {
    let mut columns = [0i32; N];
    let mut rows = 0;
    for (y, row) in block.chunks_exact(N).enumerate() {
        let mut any = 0;
        for (c, &v) in columns.iter_mut().zip(row) {
            *c |= v;
            any |= v;
        }
        if any != 0 {
            rows = y + 1;
        }
    }
    let cols = columns.iter().rposition(|&c| c != 0)? + 1;
    Some((cols, rows))
}

/// The arithmetic type of the two §8.6.4 passes: `i32` holds every
/// intermediate when `extended_precision_processing_flag == 0` (inputs
/// clipped to 16 bits, 32 products of magnitude ≤ 90 · 2^15 per sum),
/// `i64` covers the extended-precision coefficient range.
trait TransformAcc:
    Copy
    + Default
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + From<i32>
{
    /// Equation 8-314: `Clip3( lo, hi, ( self + 64 ) >> 7 )`.
    fn clip_intermediate(self, lo: i32, hi: i32) -> Self;
    /// The row output narrowed to `i32` and offset-rounded by `bd_shift`
    /// (equation 8-299; `bd_shift == 0` leaves it unrounded).
    fn round_shift(self, bd_shift: i32) -> i32;
    /// Runs `f` with this thread's reusable intermediate buffer (fresh
    /// when it is already in use further up the stack).
    fn with_buffer<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R;
}

thread_local! {
    static BUFFER_I32: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
    static BUFFER_I64: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` with the buffer in `cell`, or a fresh one when it is borrowed.
fn with_cell_buffer<T, R>(cell: &RefCell<Vec<T>>, f: impl FnOnce(&mut Vec<T>) -> R) -> R {
    match cell.try_borrow_mut() {
        Ok(mut buf) => f(&mut buf),
        Err(_) => f(&mut Vec::new()),
    }
}

impl TransformAcc for i32 {
    // Without extended precision every column / row sum is at most
    // 32 · 90 · 2^15 < 2^27 in magnitude, so the round offsets
    // (≤ 2^11) cannot overflow `i32`.
    #[inline]
    fn clip_intermediate(self, lo: i32, hi: i32) -> Self {
        ((self + 64) >> 7).clamp(lo, hi)
    }
    #[inline]
    fn round_shift(self, bd_shift: i32) -> i32 {
        if bd_shift > 0 {
            (self + (1 << (bd_shift - 1))) >> bd_shift
        } else {
            self
        }
    }
    fn with_buffer<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R {
        BUFFER_I32.with(|cell| with_cell_buffer(cell, f))
    }
}

impl TransformAcc for i64 {
    #[inline]
    fn clip_intermediate(self, lo: i32, hi: i32) -> Self {
        clip3(i64::from(lo), i64::from(hi), (self + 64) >> 7)
    }
    #[inline]
    fn round_shift(self, bd_shift: i32) -> i32 {
        let pre = self as i32;
        if bd_shift > 0 {
            ((i64::from(pre) + (1i64 << (bd_shift - 1))) >> bd_shift) as i32
        } else {
            pre
        }
    }
    fn with_buffer<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R {
        BUFFER_I64.with(|cell| with_cell_buffer(cell, f))
    }
}

/// §8.6.4 steps 1 .. 3 over the non-zero extent `(cols, rows)` of the
/// scaled coefficients `d` (row stride `d_stride`): the column pass
/// (eq. 8-313), the eq. 8-314 intermediate clip and the row pass,
/// writing every residual of the `n_tbs × n_tbs` block `r`, each rounded
/// by the equation 8-299 `bd_shift` (`0`: left unrounded). `precision`
/// is `(bitDepth, extended_precision_processing_flag)`.
fn inverse_transform_passes(
    (d, d_stride): (&[i32], usize),
    n_tbs: usize,
    tr_type: bool,
    (bit_depth, extended_precision): (u8, bool),
    extent: (usize, usize),
    bd_shift: i32,
    r: &mut [i32],
) {
    // §8.6.4 eqs. 8-310..8-313: the intermediate-clip coeffMin/coeffMax.
    let coeff = coeff_range(bit_depth, extended_precision);
    let source = (d, d_stride);
    if extended_precision {
        extended_transform_passes(source, n_tbs, tr_type, coeff, extent, bd_shift, r);
        return;
    }
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    if !tr_type && crate::simd::enabled() {
        simd_dct_transform_passes(source, n_tbs, coeff, extent, bd_shift, r);
        return;
    }
    transform_passes::<i32>(source, n_tbs, tr_type, coeff, extent, bd_shift, r);
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod simd_lane {
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(super) struct SimdI32x4(int32x4_t);

    impl SimdI32x4 {
        #[inline(always)]
        pub(super) fn load_arr(a: [i32; 4]) -> Self {
            Self(unsafe { vld1q_s32(a.as_ptr()) })
        }
        #[inline(always)]
        pub(super) fn load_slice(s: &[i32]) -> Self {
            debug_assert!(s.len() >= 4);
            Self(unsafe { vld1q_s32(s.as_ptr()) })
        }
        #[inline(always)]
        pub(super) fn store_arr(self) -> [i32; 4] {
            let mut out = [0i32; 4];
            unsafe { vst1q_s32(out.as_mut_ptr(), self.0) };
            out
        }
        #[inline(always)]
        pub(super) fn store_slice(self, dst: &mut [i32]) {
            debug_assert!(dst.len() >= 4);
            unsafe { vst1q_s32(dst.as_mut_ptr(), self.0) };
        }
        #[inline(always)]
        pub(super) fn clip_col(self, cmin: i32, cmax: i32) -> Self {
            unsafe {
                let shifted = vshrq_n_s32::<7>(vaddq_s32(self.0, vdupq_n_s32(64)));
                Self(vmaxq_s32(
                    vdupq_n_s32(cmin),
                    vminq_s32(vdupq_n_s32(cmax), shifted),
                ))
            }
        }
        #[inline(always)]
        pub(super) fn finish_row(self, bd_shift: i32) -> [i32; 4] {
            // bdShift == 0 is the no-shift identity (as the scalar
            // `round_shift`).
            if bd_shift <= 0 {
                return self.store_arr();
            }
            // SAFETY: NEON is a baseline aarch64 feature; the intrinsics
            // operate on register values only.
            unsafe {
                let round = vdupq_n_s32(1 << (bd_shift - 1));
                let sh = vdupq_n_s32(-bd_shift);
                Self(vshlq_s32(vaddq_s32(self.0, round), sh)).store_arr()
            }
        }
    }

    impl super::PassLane<i32> for SimdI32x4 {
        #[inline(always)]
        fn zero() -> Self {
            Self(unsafe { vdupq_n_s32(0) })
        }
        #[inline(always)]
        fn mac(self, m: i32, v: Self) -> Self {
            Self(unsafe { vmlaq_n_s32(self.0, v.0, m) })
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self(unsafe { vaddq_s32(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Self(unsafe { vsubq_s32(self.0, o.0) })
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code)]
mod simd_lane {
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub(super) struct SimdI32x4(v128);

    impl SimdI32x4 {
        #[inline(always)]
        pub(super) fn load_arr(a: [i32; 4]) -> Self {
            Self(i32x4(a[0], a[1], a[2], a[3]))
        }
        #[inline(always)]
        pub(super) fn load_slice(s: &[i32]) -> Self {
            debug_assert!(s.len() >= 4);
            Self(unsafe { v128_load(s.as_ptr().cast()) })
        }
        #[inline(always)]
        pub(super) fn store_arr(self) -> [i32; 4] {
            let mut out = [0i32; 4];
            unsafe { v128_store(out.as_mut_ptr().cast(), self.0) };
            out
        }
        #[inline(always)]
        pub(super) fn store_slice(self, dst: &mut [i32]) {
            debug_assert!(dst.len() >= 4);
            unsafe { v128_store(dst.as_mut_ptr().cast(), self.0) };
        }
        #[inline(always)]
        pub(super) fn clip_col(self, cmin: i32, cmax: i32) -> Self {
            let shifted = i32x4_shr(i32x4_add(self.0, i32x4_splat(64)), 7);
            Self(i32x4_max(
                i32x4_splat(cmin),
                i32x4_min(i32x4_splat(cmax), shifted),
            ))
        }
        #[inline(always)]
        pub(super) fn finish_row(self, bd_shift: i32) -> [i32; 4] {
            // bdShift == 0 is the no-shift identity (as the scalar
            // `round_shift`).
            if bd_shift <= 0 {
                return self.store_arr();
            }
            let round = i32x4_splat(1 << (bd_shift - 1));
            Self(i32x4_shr(i32x4_add(self.0, round), bd_shift as u32)).store_arr()
        }
    }

    impl super::PassLane<i32> for SimdI32x4 {
        #[inline(always)]
        fn zero() -> Self {
            Self(i32x4_splat(0))
        }
        #[inline(always)]
        fn mac(self, m: i32, v: Self) -> Self {
            Self(i32x4_add(self.0, i32x4_mul(v.0, i32x4_splat(m))))
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self(i32x4_add(self.0, o.0))
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Self(i32x4_sub(self.0, o.0))
        }
    }
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
fn simd_dct_transform_passes(
    source: (&[i32], usize),
    n_tbs: usize,
    coeff: (i32, i32),
    extent: (usize, usize),
    bd_shift: i32,
    r: &mut [i32],
) {
    match n_tbs {
        4 => simd_dct_passes_n::<4>(source, extent, coeff, bd_shift, r),
        8 => simd_dct_passes_n::<8>(source, extent, coeff, bd_shift, r),
        16 => simd_dct_passes_n::<16>(source, extent, coeff, bd_shift, r),
        _ => simd_dct_passes_n::<32>(source, extent, coeff, bd_shift, r),
    }
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn simd_dct_passes_n<const N: usize>(
    (d, d_stride): (&[i32], usize),
    (cols, rows): (usize, usize),
    (cmin, cmax): (i32, i32),
    bd_shift: i32,
    r: &mut [i32],
) {
    use simd_lane::SimdI32x4;
    let clip1 = |v: i32| ((v + 64) >> 7).clamp(cmin, cmax);
    // bdShift == 0 is the no-shift identity (as the scalar `round_shift`).
    let finish1 = |v: i32| {
        if bd_shift > 0 {
            (v + (1i32 << (bd_shift - 1))) >> bd_shift
        } else {
            v
        }
    };

    let mut g_buf = [0i32; 32 * 32];
    let g = &mut g_buf[..N * cols];

    if rows == 1 {
        for (v, &x) in g[..cols].iter_mut().zip(&d[..cols]) {
            *v = clip1(64 * x);
        }
        let first = &g[..cols];
        let y = synthesis::<i32, i32, N>(|j| first[j], cols);
        for (o, v) in r[..N].iter_mut().zip(y) {
            *o = finish1(v);
        }
        for y_idx in 1..N {
            r.copy_within(..N, y_idx * N);
        }
        return;
    }

    let mut x = 0;
    while x + 4 <= cols {
        let y =
            synthesis::<i32, SimdI32x4, N>(|j| SimdI32x4::load_slice(&d[j * d_stride + x..]), rows);
        for (i, v) in y.into_iter().enumerate() {
            v.clip_col(cmin, cmax).store_slice(&mut g[i * cols + x..]);
        }
        x += 4;
    }
    while x < cols {
        let y = synthesis::<i32, i32, N>(|j| d[j * d_stride + x], rows);
        for (i, v) in y.into_iter().enumerate() {
            g[i * cols + x] = clip1(v);
        }
        x += 1;
    }

    if cols == 1 {
        for (out, &v) in r.chunks_exact_mut(N).zip(&*g) {
            out.fill(finish1(64 * v));
        }
        return;
    }

    // 4 rows at a time in 4-wide SIMD (`N` is always 4, 8, 16, or 32).
    let mut ry = 0;
    while ry < N {
        let r0 = &g[ry * cols..(ry + 1) * cols];
        let r1 = &g[(ry + 1) * cols..(ry + 2) * cols];
        let r2 = &g[(ry + 2) * cols..(ry + 3) * cols];
        let r3 = &g[(ry + 3) * cols..(ry + 4) * cols];
        let y4 = synthesis::<i32, SimdI32x4, N>(
            |j| SimdI32x4::load_arr([r0[j], r1[j], r2[j], r3[j]]),
            cols,
        );
        for (col_idx, v) in y4.into_iter().enumerate() {
            let [o0, o1, o2, o3] = v.finish_row(bd_shift);
            r[ry * N + col_idx] = o0;
            r[(ry + 1) * N + col_idx] = o1;
            r[(ry + 2) * N + col_idx] = o2;
            r[(ry + 3) * N + col_idx] = o3;
        }
        ry += 4;
    }
}

#[cold]
#[inline(never)]
fn extended_transform_passes(
    source: (&[i32], usize),
    n_tbs: usize,
    tr_type: bool,
    coeff: (i32, i32),
    extent: (usize, usize),
    bd_shift: i32,
    r: &mut [i32],
) {
    transform_passes::<i64>(source, n_tbs, tr_type, coeff, extent, bd_shift, r);
}

/// [`inverse_transform_passes`] with the accumulator type fixed.
fn transform_passes<T: TransformAcc>(
    (d, d_stride): (&[i32], usize),
    n_tbs: usize,
    tr_type: bool,
    (coeff_min, coeff_max): (i32, i32),
    (cols, rows): (usize, usize),
    bd_shift: i32,
    r: &mut [i32],
) {
    let clip = |v: T| v.clip_intermediate(coeff_min, coeff_max);
    // §8.6.4 step 3 leaves the row output unclipped; equation 8-299
    // narrows it by bdShift.
    let finish = |v: T| v.round_shift(bd_shift);
    // §8.6.4 steps 1 and 2: g[x][y] = clip( (e + 64) >> 7 ) of the
    // column transform e, kept for the non-zero columns only as an
    // `n_tbs × cols` array (every element written by the column pass);
    // later columns are zero and add nothing to the row pass.
    T::with_buffer(|buf| {
        let len = n_tbs * cols;
        if buf.len() < len {
            buf.resize(len, T::default());
        }
        let g = &mut buf[..len];
        if tr_type {
            // eq. 8-316 DST-VII, 4-point only.
            for x in 0..cols {
                for i in 0..4 {
                    let mut acc = T::default();
                    for j in 0..rows {
                        acc = acc + T::from(DST4[j][i]) * T::from(d[j * d_stride + x]);
                    }
                    g[i * cols + x] = clip(acc);
                }
            }
            // §8.6.4 step 3: the row transform.
            for (row, out) in g.chunks_exact(cols).zip(r.chunks_exact_mut(4)) {
                for (i, o) in out.iter_mut().enumerate() {
                    let mut acc = T::default();
                    for (j, &v) in row.iter().enumerate() {
                        acc = acc + T::from(DST4[j][i]) * v;
                    }
                    *o = finish(acc);
                }
            }
            return;
        }
        let source = (d, d_stride);
        match n_tbs {
            4 => dct_passes::<T, 4>(source, (cols, rows), clip, finish, g, r),
            8 => dct_passes::<T, 8>(source, (cols, rows), clip, finish, g, r),
            16 => dct_passes::<T, 16>(source, (cols, rows), clip, finish, g, r),
            _ => dct_passes::<T, 32>(source, (cols, rows), clip, finish, g, r),
        }
    });
}

/// §8.6.4 for the `N`-point DCT-II: steps 1 and 2 over the first `cols`
/// columns of `d` (row stride `d_stride`; rows from `rows` on are zero)
/// into the `N × cols` array `g`, then step 3 over every row of `g` into
/// `r`, each output through `finish`.
///
/// Basis row 0 is the constant 64, so a lone input at `j == 0`
/// synthesizes to 64 times itself at every output: a single non-zero
/// row makes every row of `g` (and so of `r`) the same, and a single
/// non-zero column makes each row of `r` one value. Both cases compute
/// those values once.
fn dct_passes<T: TransformAcc, const N: usize>(
    (d, d_stride): (&[i32], usize),
    (cols, rows): (usize, usize),
    clip: impl Fn(T) -> T,
    finish: impl Fn(T) -> i32,
    g: &mut [T],
    r: &mut [i32],
) {
    let dc = T::from(64);
    if rows == 1 {
        for (v, &x) in g[..cols].iter_mut().zip(&d[..cols]) {
            *v = clip(dc * T::from(x));
        }
        let first = &g[..cols];
        let y = synthesis::<T, T, N>(|j| first[j], cols);
        for (o, v) in r[..N].iter_mut().zip(y) {
            *o = finish(v);
        }
        for y in 1..N {
            r.copy_within(..N, y * N);
        }
        return;
    }
    // §8.6.4 steps 1 and 2, four columns at a time.
    let mut x = 0;
    while x + 4 <= cols {
        column_group::<T, N, 4>((d, d_stride), rows, x, cols, &clip, g);
        x += 4;
    }
    while x < cols {
        column_group::<T, N, 1>((d, d_stride), rows, x, cols, &clip, g);
        x += 1;
    }
    if cols == 1 {
        for (out, &v) in r.chunks_exact_mut(N).zip(&*g) {
            out.fill(finish(dc * v));
        }
        return;
    }
    for (row, out) in g.chunks_exact(cols).zip(r.chunks_exact_mut(N)) {
        let y = synthesis::<T, T, N>(|j| row[j], cols);
        for (o, v) in out.iter_mut().zip(y) {
            *o = finish(v);
        }
    }
}

/// [`dct_passes`] steps 1 and 2 for the `L` columns from `x` (inputs
/// `rows` deep, row stride `d_stride`): each column's synthesis, one
/// accumulator lane per column, clipped into rows `0..N` of the
/// `cols`-wide `g`.
#[inline(always)]
fn column_group<T: TransformAcc, const N: usize, const L: usize>(
    (d, d_stride): (&[i32], usize),
    rows: usize,
    x: usize,
    cols: usize,
    clip: &impl Fn(T) -> T,
    g: &mut [T],
) {
    let input = |j: usize| -> [T; L] {
        let v: &[i32; L] = d[j * d_stride + x..j * d_stride + x + L]
            .try_into()
            .unwrap();
        v.map(T::from)
    };
    let y = synthesis::<T, [T; L], N>(input, rows);
    for (i, y) in y.iter().enumerate() {
        for (o, &v) in g[i * cols + x..i * cols + x + L].iter_mut().zip(y) {
            *o = clip(v);
        }
    }
}

/// An operand of [`synthesis`]: a single accumulator (`T`, the outputs
/// spread across vector lanes) or one per column of a group (`[T; L]`,
/// the columns across lanes).
trait PassLane<T>: Copy {
    fn zero() -> Self;
    /// `self + m · v`.
    fn mac(self, m: i32, v: Self) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
}

impl<T: TransformAcc> PassLane<T> for T {
    #[inline(always)]
    fn zero() -> Self {
        T::default()
    }
    #[inline(always)]
    fn mac(self, m: i32, v: Self) -> Self {
        self + T::from(m) * v
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
}

impl<T: TransformAcc, const L: usize> PassLane<T> for [T; L] {
    #[inline(always)]
    fn zero() -> Self {
        [T::default(); L]
    }
    #[inline(always)]
    fn mac(self, m: i32, v: Self) -> Self {
        core::array::from_fn(|l| self[l] + T::from(m) * v[l])
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        core::array::from_fn(|l| self[l] + o[l])
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        core::array::from_fn(|l| self[l] - o[l])
    }
}

/// One `N`-point DCT-II synthesis `y[ i ] = Σ_j M[ j ][ i ] · input( j )`
/// over the inputs `j < count` (later inputs are zero), as the partial
/// butterfly: the same integer matrix product, only re-associated.
///
/// The `N`-point basis is row `j · 32 / N` of `DCT32`. Its even rows are
/// the `N / 2`-point basis, and `M[ j ][ N − 1 − i ] = (−1)^j · M[ j ][ i
/// ]`, so `y` is the `N / 2`-point synthesis `e` of the even inputs and
/// the odd-input sums `o` over the first `N / 2` outputs: `y[ i ] = e[ i
/// ] + o[ i ]`, `y[ N − 1 − i ] = e[ i ] − o[ i ]`. Recursing, an input
/// `j = 2^a · (odd)` feeds only the first `N >> ( a + 1 )` outputs of its
/// level, and input 0 the constant 64.
#[inline(always)]
fn synthesis<T, V: PassLane<T>, const N: usize>(
    input: impl Fn(usize) -> V + Copy,
    count: usize,
) -> [V; N] {
    let stride = 32 / N;
    // The output-size-`M` level: odd multiples of `N / M`.
    let y1 = [if count > 0 {
        V::zero().mac(64, input(0))
    } else {
        V::zero()
    }];
    let y2 = butterfly::<T, V, 1, 2>(y1, odd_level(input, count, N / 2, stride));
    let y4 = butterfly::<T, V, 2, 4>(y2, odd_level(input, count, N / 4, stride));
    if N == 4 {
        return core::array::from_fn(|i| y4[i]);
    }
    let y8 = butterfly::<T, V, 4, 8>(y4, odd_level(input, count, N / 8, stride));
    if N == 8 {
        return core::array::from_fn(|i| y8[i]);
    }
    let y16 = butterfly::<T, V, 8, 16>(y8, odd_level(input, count, N / 16, stride));
    if N == 16 {
        return core::array::from_fn(|i| y16[i]);
    }
    let y32 = butterfly::<T, V, 16, 32>(y16, odd_level(input, count, 1, stride));
    core::array::from_fn(|i| y32[i])
}

/// [`synthesis`]'s odd-input sums of one level: `o[ i ] = Σ_j M[ j ][ i ]
/// · input( j )` for `i < H` over `j = first, 3 · first, 5 · first, …`
/// below `count`, `M[ j ]` being row `j · stride` of `DCT32`.
#[inline(always)]
fn odd_level<T, V: PassLane<T>, const H: usize>(
    input: impl Fn(usize) -> V,
    count: usize,
    first: usize,
    stride: usize,
) -> [V; H] {
    let mut o = [V::zero(); H];
    for j in (first..count).step_by(2 * first) {
        let m: &[i32; H] = DCT32[j * stride][..H].try_into().unwrap();
        let v = input(j);
        for (o, &m) in o.iter_mut().zip(m) {
            *o = o.mac(m, v);
        }
    }
    o
}

/// `y[ i ] = e[ i ] + o[ i ]`, `y[ M − 1 − i ] = e[ i ] − o[ i ]` for
/// `i < H` (`M == 2 · H`).
#[inline(always)]
fn butterfly<T, V: PassLane<T>, const H: usize, const M: usize>(e: [V; H], o: [V; H]) -> [V; M] {
    let mut y = [V::zero(); M];
    for i in 0..H {
        y[i] = e[i].add(o[i]);
        y[M - 1 - i] = e[i].sub(o[i]);
    }
    y
}

/// Inputs to the §8.6.2 scaling-and-transformation orchestration that
/// the surrounding subclauses derive for one transform block, gathered
/// into one struct so [`residual_block`] has a stable signature as the
/// follow-up RDPCM / cross-component steps are added.
#[derive(Debug, Clone, Copy)]
pub struct BlockParams {
    /// `nTbS` — the transform-block side (4 / 8 / 16 / 32).
    pub n_tbs: usize,
    /// `qP` — the §8.6.1-derived quantization parameter for this block.
    pub q_p: u32,
    /// The colour component `cIdx`.
    pub component: Component,
    /// `CuPredMode[ xTbY ][ yTbY ]`.
    pub pred_mode: PredMode,
    /// `BitDepthY` for luma, `BitDepthC` for chroma.
    pub bit_depth: u8,
    /// `extended_precision_processing_flag`.
    pub extended_precision: bool,
    /// `cu_transquant_bypass_flag` — when set, §8.6.2 bypasses scaling
    /// and transformation entirely (with the `rotateCoeffs` reorder).
    pub transquant_bypass: bool,
    /// `transform_skip_flag[ xTbY ][ yTbY ][ cIdx ]` — when set (and
    /// not bypassed), §8.6.2 replaces the inverse transform with the
    /// `tsShift` left-shift (equation 8-298).
    pub transform_skip: bool,
    /// `transform_skip_rotation_enabled_flag` — gates the §8.6.2
    /// `rotateCoeffs` derivation (only meaningful for 4x4 intra blocks).
    pub transform_skip_rotation_enabled: bool,
}

/// §8.6.2 — the scaling and transformation process for one transform
/// block: turn `TransCoeffLevel` into the `(nTbS)x(nTbS)` residual
/// array `r`.
///
/// `levels` is the `TransCoeffLevel[ x ][ y ]` array, row-major by `y`
/// (as [`crate::residual::ResidualBlock::levels`] stores it). `scaling`
/// is the per-position `ScalingFactor` matrix when
/// `scaling_list_enabled_flag == 1` and the §8.6.3 flat-16 exception
/// does not apply, else `None`. Returns the residual array `r`,
/// row-major by `y`.
///
/// The three §8.6.2 branches are dispatched on `params`:
/// * `transquant_bypass` ⇒ pass `TransCoeffLevel` straight to `r`,
///   applying the `rotateCoeffs` reorder (equation 8-297);
/// * else `transform_skip` ⇒ scale (§8.6.3), `rotateCoeffs`-reorder if
///   applicable, then `<< tsShift` (equation 8-298) and the equation
///   8-299 `bdShift` offset-round;
/// * else ⇒ scale (§8.6.3), inverse-transform (§8.6.4), then the
///   equation 8-299 `bdShift` offset-round.
///
/// # Errors
/// [`TransformError`] as for [`scale_coefficients`] / [`inverse_transform`].
pub fn residual_block(
    levels: &[i32],
    scaling: Option<&ScalingFactorMatrix>,
    params: BlockParams,
) -> Result<Vec<i32>, TransformError> {
    let mut out = vec![0; params.n_tbs.saturating_mul(params.n_tbs).min(1024)];
    residual_block_into_with_extent(levels, scaling, params, None, &mut out)?;
    Ok(out)
}

/// [`residual_block`] into a caller array: `r` receives the `nTbS²`
/// residual samples (row-major by `y`; its previous contents are
/// overwritten).
///
/// # Errors
/// As [`residual_block`]; `r.len()` must be `nTbS²` as well.
pub fn residual_block_into(
    levels: &[i32],
    scaling: Option<&ScalingFactorMatrix>,
    params: BlockParams,
    r: &mut [i32],
) -> Result<(), TransformError> {
    residual_block_into_with_extent(levels, scaling, params, None, r)
}

/// Caller-owned residual storage; `extent` encloses every nonzero coefficient.
pub(crate) fn residual_block_into_with_extent(
    levels: &[i32],
    scaling: Option<&ScalingFactorMatrix>,
    params: BlockParams,
    extent: Option<(usize, usize)>,
    r: &mut [i32],
) -> Result<(), TransformError> {
    let n_tbs = params.n_tbs;
    let log2_tbs = log2_tbs(n_tbs).ok_or(TransformError::InvalidBlockSize(n_tbs))?;
    if !(8..=16).contains(&params.bit_depth) {
        return Err(TransformError::InvalidBitDepth(params.bit_depth));
    }
    let count = n_tbs * n_tbs;
    if levels.len() != count || r.len() != count {
        return Err(TransformError::LengthMismatch {
            expected: count,
            got: if levels.len() != count {
                levels.len()
            } else {
                r.len()
            },
        });
    }

    // §8.6.2 rotateCoeffs: 1 iff transform_skip_rotation_enabled_flag,
    // nTbS == 4, MODE_INTRA.
    let rotate = params.transform_skip_rotation_enabled
        && n_tbs == 4
        && matches!(params.pred_mode, PredMode::Intra);

    // §8.6.2 cu_transquant_bypass_flag == 1 path (eq. 8-297 / array
    // copy): no scaling, no transform, no bdShift.
    if params.transquant_bypass {
        if rotate {
            for (d, &l) in r.iter_mut().zip(levels.iter().rev()) {
                *d = l;
            }
        } else {
            r.copy_from_slice(levels);
        }
        return Ok(());
    }

    // §8.6.2 ordered step 1: the §8.6.3 scaling process.
    let scaler = Scaler::new(
        levels,
        n_tbs,
        params.q_p,
        params.bit_depth,
        params.extended_precision,
        scaling,
    )?;

    // §8.6.2 equations 8-294/8-295/8-296: bitDepth, bdShift, tsShift.
    let bd_shift = core::cmp::max(
        20 - params.bit_depth as i32,
        if params.extended_precision { 11 } else { 0 },
    );

    // §8.6.2 ordered steps 2 and 3. Step 3 (eq. 8-299) is
    // r = (r + (1 << (bdShift - 1))) >> bdShift; bdShift == 0 happens only
    // under extended precision with bitDepth == 20 (outside the 8..=16
    // domain), the no-shift identity.
    if params.transform_skip {
        // eq. 8-298: r[x][y] = (rotate ? d[n-x-1][n-y-1] : d[x][y]) << tsShift.
        let ts_shift = 5 + log2_tbs as i32;
        r.fill(0);
        for y in 0..n_tbs {
            for x in 0..n_tbs {
                let (sx, sy) = if rotate {
                    (n_tbs - x - 1, n_tbs - y - 1)
                } else {
                    (x, y)
                };
                let d = scaler.scale(levels[sy * n_tbs + sx], sx, sy);
                r[y * n_tbs + x] = ((d as i64) << ts_shift) as i32;
            }
        }
        if bd_shift > 0 {
            let round = 1i64 << (bd_shift - 1);
            for rv in r.iter_mut() {
                *rv = (((*rv as i64) + round) >> bd_shift) as i32;
            }
        }
        return Ok(());
    }
    // §8.6.4 transformation process (trType 1 iff MODE_INTRA, nTbS == 4,
    // cIdx == 0), with the eq. 8-299 round applied to its output.
    let tr_type = matches!(params.pred_mode, PredMode::Intra)
        && n_tbs == 4
        && matches!(params.component, Component::Luma);
    let support = extent.or_else(|| nonzero_extent(levels, n_tbs));
    if let Some((cols, rows)) = support {
        if cols == 1 && rows == 1 {
            let d0 = [scaler.scale(levels[0], 0, 0)];
            inverse_transform_passes(
                (&d0, 1),
                n_tbs,
                tr_type,
                (params.bit_depth, params.extended_precision),
                (1, 1),
                bd_shift,
                r,
            );
        } else {
            std::thread_local! {
                static SCALED_BUF: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
            }
            SCALED_BUF.with(|cell| {
                let mut buf = cell.borrow_mut();
                let need = rows * n_tbs;
                if buf.len() < need {
                    buf.resize(need, 0);
                }
                let d = &mut buf[..need];
                scaler.scale_rows(levels, n_tbs, rows, d);
                inverse_transform_passes(
                    (d, n_tbs),
                    n_tbs,
                    tr_type,
                    (params.bit_depth, params.extended_precision),
                    (cols, rows),
                    bd_shift,
                    r,
                );
            });
        }
    } else {
        r.fill(0);
    }
    Ok(())
}

/// §8.6.5 — residual modification process for blocks using a transform
/// bypass (RDPCM): the directional cumulative sum over the
/// `(nTbS)x(nTbS)` residual array `r`.
///
/// `vertical` is the process input `mDir`: `false` (mDir 0) applies the
/// horizontal accumulation of eq. 8-322 (`r[x][y] += r[x-1][y]`, x
/// proceeding 1..nTbS-1), `true` (mDir 1) the vertical accumulation of
/// eq. 8-323 (`r[x][y] += r[x][y-1]`, y proceeding 1..nTbS-1).
///
/// Invoked for inter blocks with `explicit_rdpcm_flag == 1` (mDir =
/// `explicit_rdpcm_dir_flag`, §8.5.4.2 / §8.5.4.3) and for intra blocks
/// under the implicit-RDPCM condition (`implicit_rdpcm_enabled_flag`,
/// transform skip or transquant bypass, predModeIntra 10 / 26, with
/// mDir = predModeIntra / 26 — §8.4.4.1).
///
/// `r` is row-major by `y` (as [`residual_block`] returns it); its
/// length must be `n_tbs * n_tbs`.
pub fn rdpcm_accumulate(r: &mut [i32], n_tbs: usize, vertical: bool) {
    debug_assert_eq!(r.len(), n_tbs * n_tbs);
    if vertical {
        // eq. 8-323: r[ x ][ y ] += r[ x ][ y − 1 ].
        for y in 1..n_tbs {
            for x in 0..n_tbs {
                r[y * n_tbs + x] = r[y * n_tbs + x].wrapping_add(r[(y - 1) * n_tbs + x]);
            }
        }
    } else {
        // eq. 8-322: r[ x ][ y ] += r[ x − 1 ][ y ].
        for y in 0..n_tbs {
            for x in 1..n_tbs {
                r[y * n_tbs + x] = r[y * n_tbs + x].wrapping_add(r[y * n_tbs + x - 1]);
            }
        }
    }
}

/// §8.6.8.2 — adaptive colour transformation process (inverse), applied
/// to the three co-located residual arrays of one 4:4:4 transform block
/// whose `tu_residual_act_flag` is 1.
///
/// Ordered per the clause:
/// 1. eq. 8-326..8-328 — clip each array to its `CoeffMin/Max` range
///    (luma range for `rY`, chroma range for `rCb` / `rCr`);
/// 2. when `cu_transquant_bypass_flag == 0`, eq. 8-329..8-335 —
///    bit-depth alignment to `Max( BitDepthY, BitDepthC )` with the
///    extra `<< 1` on both chroma arrays;
/// 3. eq. 8-336..8-339 — the lifting inverse:
///    `tmp = rY − ( rCb >> 1 ); rY = tmp + rCb;
///    rCb = tmp − ( rCr >> 1 ); rCr += rCb`;
/// 4. when `cu_transquant_bypass_flag == 0`, eq. 8-340..8-342 — the
///    rounded down-shift back to the component bit depths.
///
/// All three slices must have the same length (`nTbS * nTbS`).
pub fn act_inverse(
    r_y: &mut [i32],
    r_cb: &mut [i32],
    r_cr: &mut [i32],
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    extended_precision: bool,
    transquant_bypass: bool,
) {
    debug_assert_eq!(r_y.len(), r_cb.len());
    debug_assert_eq!(r_y.len(), r_cr.len());
    let (min_y, max_y) = coeff_range(bit_depth_luma, extended_precision);
    let (min_c, max_c) = coeff_range(bit_depth_chroma, extended_precision);
    // eq. 8-329..8-332.
    let max_bd = bit_depth_luma.max(bit_depth_chroma);
    let delta_bd_y = u32::from(max_bd - bit_depth_luma);
    let delta_bd_c = u32::from(max_bd - bit_depth_chroma);
    let offset_bd_y = if delta_bd_y != 0 {
        1i32 << (delta_bd_y - 1)
    } else {
        0
    };
    let offset_bd_c = if delta_bd_c != 0 {
        1i32 << (delta_bd_c - 1)
    } else {
        0
    };
    for i in 0..r_y.len() {
        // eq. 8-326..8-328.
        let mut y = r_y[i].clamp(min_y, max_y);
        let mut cb = r_cb[i].clamp(min_c, max_c);
        let mut cr = r_cr[i].clamp(min_c, max_c);
        // eq. 8-333..8-335 (lossy only).
        if !transquant_bypass {
            y <<= delta_bd_y;
            cb <<= delta_bd_c + 1;
            cr <<= delta_bd_c + 1;
        }
        // eq. 8-336..8-339.
        let tmp = y - (cb >> 1);
        y = tmp + cb;
        cb = tmp - (cr >> 1);
        cr += cb;
        // eq. 8-340..8-342 (lossy only).
        if !transquant_bypass {
            y = (y + offset_bd_y) >> delta_bd_y;
            cb = (cb + offset_bd_c) >> delta_bd_c;
            cr = (cr + offset_bd_c) >> delta_bd_c;
        }
        r_y[i] = y;
        r_cb[i] = cb;
        r_cr[i] = cr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_levels(n: usize, fill: &[(usize, usize, i32)]) -> Vec<i32> {
        let mut v = vec![0i32; n * n];
        for &(x, y, val) in fill {
            v[y * n + x] = val;
        }
        v
    }

    #[test]
    fn coeff_range_default_is_15bit() {
        assert_eq!(coeff_range(8, false), (-32768, 32767));
        assert_eq!(coeff_range(10, false), (-32768, 32767));
    }

    #[test]
    fn coeff_range_extended_widens_with_bitdepth() {
        // bitDepth + 6 = 18 > 15 -> magnitude 1 << 18.
        assert_eq!(coeff_range(12, true), (-(1 << 18), (1 << 18) - 1));
        // bitDepth + 6 = 14 < 15 -> still 15 bits.
        assert_eq!(coeff_range(8, true), (-32768, 32767));
    }

    /// §8.6.3 hand-computed scale of a single DC level. nTbS = 4
    /// (log2 = 2), bitDepth = 8, no scaling list (m = 16),
    /// extended_precision = 0. qP = 6 -> qP%6 = 0 (levelScale 40),
    /// qP/6 = 1. bdShift = 8 + 2 + 10 - 15 = 5, round = 16.
    /// d = clip( ((level * 16 * 40) << 1 + 16) >> 5 ).
    #[test]
    fn scale_single_dc_matches_hand_computation() {
        let n = 4;
        let levels = flat_levels(n, &[(0, 0, 3)]);
        let d = scale_coefficients(&levels, n, 6, 8, false, None).unwrap();
        // level 3: (3*16*40) = 1920; <<1 = 3840; +16 = 3856; >>5 = 120.
        assert_eq!(d[0], 120);
        // every other coefficient is 0 -> stays 0.
        assert!(d[1..].iter().all(|&v| v == 0));
    }

    /// qP/6 partition: qP = 4 -> qP%6 = 4 (levelScale 64), qP/6 = 0.
    /// level = -5, m = 16, bdShift = 5, round = 16.
    /// (-5*16*64) = -5120; <<0 = -5120; +16 = -5104; >>5 = -160 (arith).
    #[test]
    fn scale_negative_level_arithmetic_shift() {
        let n = 4;
        let levels = flat_levels(n, &[(1, 2, -5)]);
        let d = scale_coefficients(&levels, n, 4, 8, false, None).unwrap();
        assert_eq!(d[2 * n + 1], -160);
    }

    /// §8.6.3 clip to CoeffMax. A huge level * big qP saturates at
    /// 32767 for the default 15-bit range.
    #[test]
    fn scale_clips_to_coeff_max() {
        let n = 4;
        let levels = flat_levels(n, &[(0, 0, 30000)]);
        // qP = 51 -> qP/6 = 8, large left-shift -> saturates.
        let d = scale_coefficients(&levels, n, 51, 8, false, None).unwrap();
        assert_eq!(d[0], 32767);
    }

    /// §8.6.2 transquant-bypass copies TransCoeffLevel verbatim (no
    /// rotate when rotation not enabled).
    #[test]
    fn bypass_copies_levels_verbatim() {
        let n = 4;
        let levels = flat_levels(n, &[(0, 0, 7), (3, 3, -2), (1, 0, 5)]);
        let params = BlockParams {
            n_tbs: n,
            q_p: 26,
            component: Component::Luma,
            pred_mode: PredMode::Intra,
            bit_depth: 8,
            extended_precision: false,
            transquant_bypass: true,
            transform_skip: false,
            transform_skip_rotation_enabled: false,
        };
        let r = residual_block(&levels, None, params).unwrap();
        assert_eq!(r, levels);
    }

    /// §8.6.2 transquant-bypass with rotateCoeffs (4x4 intra,
    /// rotation enabled) mirrors x and y (eq. 8-297).
    #[test]
    fn bypass_rotate_mirrors_coefficients() {
        let n = 4;
        let levels = flat_levels(n, &[(0, 0, 9)]);
        let params = BlockParams {
            n_tbs: n,
            q_p: 0,
            component: Component::Luma,
            pred_mode: PredMode::Intra,
            bit_depth: 8,
            extended_precision: false,
            transquant_bypass: true,
            transform_skip: false,
            transform_skip_rotation_enabled: true,
        };
        let r = residual_block(&levels, None, params).unwrap();
        // r[x][y] = level[n-x-1][n-y-1]; the only nonzero level is at
        // (0,0) -> lands at r[3][3].
        assert_eq!(r[3 * n + 3], 9);
        assert_eq!(r[0], 0);
    }

    /// The inverse DCT of a single DC coefficient is a constant field:
    /// the DC basis function (transMatrix row 0, all-64 per eq. 8-319) is
    /// flat, so a `d[0][0]`-only input must reconstruct to a uniform `r`.
    /// This pins the §8.6.4 matrix-orientation: eq. 8-317's
    /// `transMatrix[ i ][ j*stride ]` reads the in-code [`DCT32`] as
    /// `DCT32[ j*stride ][ i ]` (the base table is laid out
    /// [column][row], eq. 8-318/8-319), so the DC input excites the
    /// constant row-0 basis.
    #[test]
    fn dc_only_dct_4x4_exact() {
        // d has only d[0][0] = 64 (n=4, trType=0/inter).
        let n = 4;
        let d = flat_levels(n, &[(0, 0, 64)]);
        let r = inverse_transform(&d, n, PredMode::Inter, Component::Luma, 8, false).unwrap();
        // Column transform of column 0 (input [64,0,0,0]):
        //   e[0][i] = transMatrix[i][0] * 64 = DCT32[0][i] * 64
        //           = 64 * 64 = 4096 (row 0 of DCT32 is all 64);
        //   every other column is 0.
        // g[x][y] = clip((e+64)>>7): g[0][.] = (4096+64)>>7 = 32;
        //   g[x>0][.] = (0+64)>>7 = 0.
        // Row transform of row y (only x=0 nonzero, value 32):
        //   r[i][y] = transMatrix[i][0] * 32 = 64 * 32 = 2048 for all i.
        // So the whole 4x4 block reconstructs to the constant 2048.
        assert!(
            r.iter().all(|&v| v == 2048),
            "DC-only must be uniform: {r:?}"
        );
    }

    /// trType selection: only MODE_INTRA / nTbS==4 / luma uses the DST.
    /// The DST and DCT matrices differ, so the same scaled-coefficient
    /// array must produce different residuals under the two prediction
    /// modes. (A DC-only impulse is a valid discriminator: DST column 0
    /// is {29,74,84,55} vs DCT column 0 {64,90,90,90}.)
    #[test]
    fn dst_path_selected_for_4x4_intra_luma() {
        let n = 4;
        let d = flat_levels(n, &[(0, 0, 100)]);
        let intra = inverse_transform(&d, n, PredMode::Intra, Component::Luma, 8, false).unwrap();
        let inter = inverse_transform(&d, n, PredMode::Inter, Component::Luma, 8, false).unwrap();
        assert_ne!(intra, inter, "DST (intra 4x4 luma) must differ from DCT");
        // The §8.6.4.2 column transform of [100,0,0,0] under the DST
        // gives e[i][0] = DST4[i][0] * 100 = [2900, 7400, 8400, 5500];
        // the DCT gives [6400, 9000, 9000, 9000]. So intra and inter
        // genuinely take different matrices.
    }

    /// 4x4 chroma intra must NOT use the DST (trType requires cIdx==0).
    /// A Cb 4x4 intra block must match the inter (DCT) result.
    #[test]
    fn chroma_4x4_intra_uses_dct_not_dst() {
        let n = 4;
        let d = flat_levels(n, &[(1, 2, 37), (0, 0, 100), (3, 1, -8)]);
        let cb_intra = inverse_transform(&d, n, PredMode::Intra, Component::Cb, 8, false).unwrap();
        let luma_inter =
            inverse_transform(&d, n, PredMode::Inter, Component::Luma, 8, false).unwrap();
        // Both take trType == 0 (DCT), so the residual arrays match.
        assert_eq!(cb_intra, luma_inter);
        // And both differ from the luma-intra DST path.
        let luma_intra =
            inverse_transform(&d, n, PredMode::Intra, Component::Luma, 8, false).unwrap();
        assert_ne!(cb_intra, luma_intra);
    }

    /// transform_skip path: scale then << tsShift then >> bdShift, no
    /// matrix transform. tsShift = 5 + log2(nTbS). For nTbS=4 -> 7.
    #[test]
    fn transform_skip_shifts_without_transform() {
        let n = 4;
        let levels = flat_levels(n, &[(2, 1, 1)]);
        let params = BlockParams {
            n_tbs: n,
            q_p: 4, // levelScale 64, qP/6 = 0
            component: Component::Luma,
            pred_mode: PredMode::Inter,
            bit_depth: 8,
            extended_precision: false,
            transquant_bypass: false,
            transform_skip: true,
            transform_skip_rotation_enabled: false,
        };
        let r = residual_block(&levels, None, params).unwrap();
        // §8.6.3 d for level 1: (1*16*64<<0 +16)>>5 = (1024+16)>>5 = 32.
        // §8.6.2 ts: 32 << (5+2=7) = 4096. bdShift = max(20-8,0)=12,
        // round 1<<11=2048. (4096+2048)>>12 = 6144>>12 = 1.
        // coefficient is at (x=2, y=1) -> index y*n + x = n + 2.
        assert_eq!(r[n + 2], 1);
        // the rest are zero -> 0 << 7 = 0 -> (0+2048)>>12 = 0.
        assert!(r.iter().enumerate().all(|(i, &v)| i == n + 2 || v == 0));
    }

    #[test]
    fn rejects_bad_block_size() {
        let levels = vec![0i32; 36]; // 6x6, illegal
        assert_eq!(
            scale_coefficients(&levels, 6, 26, 8, false, None),
            Err(TransformError::InvalidBlockSize(6))
        );
    }

    #[test]
    fn rejects_length_mismatch() {
        let levels = vec![0i32; 15]; // not 16
        assert_eq!(
            scale_coefficients(&levels, 4, 26, 8, false, None),
            Err(TransformError::LengthMismatch {
                expected: 16,
                got: 15,
            })
        );
    }

    #[test]
    fn rejects_bad_bit_depth() {
        let levels = vec![0i32; 16];
        assert_eq!(
            scale_coefficients(&levels, 4, 26, 7, false, None),
            Err(TransformError::InvalidBitDepth(7))
        );
    }

    /// The DST-VII matrix rows are orthogonal-ish but here we just pin
    /// the equation-8-316 matrix values so a future edit can't silently
    /// change them.
    #[test]
    fn dst_matrix_pinned() {
        assert_eq!(DST4[0], [29, 55, 74, 84]);
        assert_eq!(DST4[1], [74, 74, 0, -74]);
        assert_eq!(DST4[3], [55, -84, 74, -29]);
    }

    /// Pin a few DCT matrix cells across the col0to15 / col16to31 split.
    #[test]
    fn dct_matrix_pinned() {
        // row 0 is all 64.
        assert!(DCT32[0].iter().all(|&v| v == 64));
        // row 1, col 0 = 90, col 31 = -90 (eq. 8-319 first / 8-321 last).
        assert_eq!(DCT32[1][0], 90);
        assert_eq!(DCT32[1][31], -90);
        // row 31, col 0 = 4, col 31 = -4.
        assert_eq!(DCT32[31][0], 4);
        assert_eq!(DCT32[31][31], -4);
        // a col16to31 interior cell: row 2, col 16 = -90.
        assert_eq!(DCT32[2][16], -90);
    }

    /// §8.6.4 16x16 / 8x8 subsample stride: the nTbS=8 transform reads
    /// DCT32 columns at stride 4, nTbS=16 at stride 2, nTbS=4 at
    /// stride 8. Spot-check via a single-row impulse so the output is
    /// exactly one basis row.
    #[test]
    fn dct_subsample_stride_picks_right_columns() {
        // 8x8: eq. 8-317 reads transMatrix[i][j*stride] with stride 4,
        // which in the in-code [`DCT32`] ([column][row] layout) is
        // DCT32[j*stride][i].
        let mut x = vec![0i64; 8];
        x[0] = 1; // DC basis input (j = 0).
        let y = transform_1d(&x, 8, false);
        // y[i] = transMatrix[i][0] = DCT32[0][i] = 64 for all i (the
        // all-64 DC basis row).
        assert!(
            y.iter().all(|&v| v == 64),
            "DC basis must be flat 64: {y:?}"
        );
        // x[1] excites transform-matrix column 1*stride = 4, i.e.
        // DCT32 row 4 = [89, 75, 50, 18, ...].
        let mut x2 = vec![0i64; 8];
        x2[1] = 1;
        let y2 = transform_1d(&x2, 8, false);
        assert_eq!(y2[0], DCT32[4][0] as i64); // 89
        assert_eq!(y2[1], DCT32[4][1] as i64); // 75
    }

    /// Literal §8.6.4 reference: dense eq. 8-315 / 8-316 column
    /// products, the eq. 8-314 clip, then dense row products.
    fn dense_inverse(d: &[i32], n: usize, tr_type: bool, coeff: (i32, i32)) -> Vec<i32> {
        let (lo, hi) = (i64::from(coeff.0), i64::from(coeff.1));
        let mut e = vec![0i64; n * n];
        for x in 0..n {
            let col: Vec<i64> = (0..n).map(|y| i64::from(d[y * n + x])).collect();
            for (y, &v) in transform_1d(&col, n, tr_type).iter().enumerate() {
                e[y * n + x] = clip3(lo, hi, (v + 64) >> 7);
            }
        }
        let mut out = vec![0i32; n * n];
        for (y, row) in e.chunks_exact(n).enumerate() {
            for (x, &v) in transform_1d(row, n, tr_type).iter().enumerate() {
                out[y * n + x] = v as i32;
            }
        }
        out
    }

    /// The two-pass inverse transform equals the literal dense matrix
    /// form at every block size and trType, on both accumulator paths:
    /// every single-coefficient block, plus pseudo-random blocks of
    /// short, medium and full non-zero extents whose magnitudes reach
    /// the eq. 8-314 intermediate clip.
    #[test]
    fn inverse_transform_matches_dense_matrix_product() {
        let mut seed = 0x1234_5678u32;
        let mut next = move |mag: i32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 4) as i32).rem_euclid(2 * mag + 1) - mag
        };
        for (n, intra) in [(4, true), (4, false), (8, false), (16, false), (32, false)] {
            let mode = if intra {
                PredMode::Intra
            } else {
                PredMode::Inter
            };
            for (bit_depth, extended) in [(10u8, false), (16u8, true)] {
                let coeff = coeff_range(bit_depth, extended);
                let check = |d: &[i32], what: &str| {
                    let fast = inverse_transform(d, n, mode, Component::Luma, bit_depth, extended)
                        .unwrap();
                    let dense = dense_inverse(d, n, intra, coeff);
                    assert_eq!(
                        fast, dense,
                        "n {n} intra {intra} extended {extended} {what}"
                    );
                };
                for pos in 0..n * n {
                    let mut d = vec![0i32; n * n];
                    d[pos] = next(coeff.1);
                    check(&d, &format!("single coefficient {pos}"));
                }
                let extents = [1, 2, 3, n / 2 + 1, n];
                for &ey in &extents {
                    for &ex in &extents {
                        let mut d = vec![0i32; n * n];
                        for row in d.chunks_exact_mut(n).take(ey) {
                            for v in &mut row[..ex] {
                                *v = next(coeff.1);
                            }
                        }
                        check(&d, &format!("extent {ex}x{ey}"));
                    }
                }
            }
        }
    }

    /// `residual_block` scales only the levels' non-zero extent and folds
    /// the eq. 8-299 round into the transform; it equals the literal
    /// §8.6.2 order — scale every coefficient, transform, then round — at
    /// every size, on both accumulator paths, with flat and explicit
    /// scaling matrices, including coded levels that scale to zero.
    #[test]
    fn residual_block_matches_scale_transform_round() {
        let mut seed = 0x9e37_79b9u32;
        let mut next = move |mag: i32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 4) as i32).rem_euclid(2 * mag + 1) - mag
        };
        for (n, intra) in [(4, true), (4, false), (8, false), (16, false), (32, false)] {
            let pred_mode = if intra {
                PredMode::Intra
            } else {
                PredMode::Inter
            };
            let matrix = ScalingFactorMatrix {
                dim: n as u8,
                coef: (0..n * n).map(|i| 1 + (i * 37 % 64) as u16).collect(),
            };
            for (bit_depth, extended, q_p) in [(8u8, false, 4u32), (10, false, 37), (16, true, 51)]
            {
                for scaling in [None, Some(&matrix)] {
                    for (ex, ey) in [(1, 1), (2, 3), (n / 2 + 1, n), (n, n)] {
                        let mut levels = vec![0i32; n * n];
                        for row in levels.chunks_exact_mut(n).take(ey) {
                            for v in &mut row[..ex] {
                                *v = next(300);
                            }
                        }
                        let params = BlockParams {
                            n_tbs: n,
                            q_p,
                            component: Component::Luma,
                            pred_mode,
                            bit_depth,
                            extended_precision: extended,
                            transquant_bypass: false,
                            transform_skip: false,
                            transform_skip_rotation_enabled: false,
                        };
                        let d = scale_coefficients(&levels, n, q_p, bit_depth, extended, scaling)
                            .unwrap();
                        let pre = inverse_transform(
                            &d,
                            n,
                            pred_mode,
                            Component::Luma,
                            bit_depth,
                            extended,
                        )
                        .unwrap();
                        let bd_shift =
                            (20 - i32::from(bit_depth)).max(if extended { 11 } else { 0 });
                        let round = 1i64 << (bd_shift - 1);
                        let expected: Vec<i32> = pre
                            .iter()
                            .map(|&v| ((i64::from(v) + round) >> bd_shift) as i32)
                            .collect();
                        assert_eq!(
                            residual_block(&levels, scaling, params).unwrap(),
                            expected,
                            "n {n} intra {intra} bit depth {bit_depth} extended {extended} \
                             matrix {} extent {ex}x{ey}",
                            scaling.is_some()
                        );
                    }
                }
            }
        }
    }

    /// §8.6.5 eq. 8-322 — horizontal RDPCM is a running sum along each
    /// row (x proceeding over 1..nTbS − 1).
    #[test]
    fn rdpcm_horizontal_accumulates_rows() {
        // Row-major 4x4: row y holds [y+1, 1, -2, 3].
        let mut r: Vec<i32> = (0..4).flat_map(|y| vec![y + 1, 1, -2, 3]).collect();
        rdpcm_accumulate(&mut r, 4, false);
        for y in 0..4usize {
            let base = y as i32 + 1;
            assert_eq!(
                &r[y * 4..y * 4 + 4],
                &[base, base + 1, base - 1, base + 2],
                "row {y}"
            );
        }
    }

    /// §8.6.5 eq. 8-323 — vertical RDPCM is a running sum down each
    /// column (y proceeding over 1..nTbS − 1).
    #[test]
    fn rdpcm_vertical_accumulates_columns() {
        // Column x holds [x, 5, -3, 1] top to bottom.
        let mut r = vec![0i32; 16];
        for x in 0..4usize {
            r[x] = x as i32;
            r[4 + x] = 5;
            r[8 + x] = -3;
            r[12 + x] = 1;
        }
        rdpcm_accumulate(&mut r, 4, true);
        for x in 0..4usize {
            let x0 = x as i32;
            assert_eq!(
                [r[x], r[4 + x], r[8 + x], r[12 + x]],
                [x0, x0 + 5, x0 + 2, x0 + 3],
                "column {x}"
            );
        }
    }

    /// §8.6.8.2 lossless (transquant-bypass) inverse undoes the
    /// matching forward lifting exactly: forward
    /// `Co = c2 − c1; t = c1 + ( Co >> 1 ); Cg = c0 − t;
    /// Y = t + ( Cg >> 1 )` (component order c0/c1/c2 mapped onto the
    /// reconstructed rY/rCb/rCr outputs), inverse eq. 8-336..8-339.
    #[test]
    fn act_inverse_bypass_roundtrips_forward_lifting() {
        let triples: Vec<(i32, i32, i32)> = (0..64)
            .map(|i| {
                let a = ((i * 37) % 51) - 25;
                let b = ((i * 53) % 61) - 30;
                let c = ((i * 71) % 41) - 20;
                (a, b, c)
            })
            .collect();
        let mut r_y = Vec::new();
        let mut r_cb = Vec::new();
        let mut r_cr = Vec::new();
        for &(c0, c1, c2) in &triples {
            let co = c2 - c1;
            let t = c1 + (co >> 1);
            let cg = c0 - t;
            let y = t + (cg >> 1);
            r_y.push(y);
            r_cb.push(cg);
            r_cr.push(co);
        }
        act_inverse(&mut r_y, &mut r_cb, &mut r_cr, 8, 8, false, true);
        for (i, &(c0, c1, c2)) in triples.iter().enumerate() {
            assert_eq!((r_y[i], r_cb[i], r_cr[i]), (c0, c1, c2), "triple {i}");
        }
    }

    /// The lossy path pre-scales both chroma arrays by `<< 1`
    /// (eq. 8-334 / 8-335) even at equal bit depths (deltaBD = 0):
    /// rY = 0, rCb = 4, rCr = 0 ⇒ cb = 8, tmp = −4, y = 4, cb = −4,
    /// cr = −4.
    #[test]
    fn act_inverse_lossy_prescales_chroma() {
        let mut r_y = vec![0i32];
        let mut r_cb = vec![4i32];
        let mut r_cr = vec![0i32];
        act_inverse(&mut r_y, &mut r_cb, &mut r_cr, 8, 8, false, false);
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (4, -4, -4));
    }

    /// Bit-depth alignment (eq. 8-329..8-335 / 8-340..8-342): with
    /// BitDepthY = 10, BitDepthC = 8 a luma-only residual survives the
    /// up/down shift exactly (deltaBDY = 0, deltaBDC = 2), and a
    /// chroma-only rCb = 1 aligns to 1 << 3 = 8 before the lifting.
    #[test]
    fn act_inverse_lossy_aligns_bit_depths() {
        // Luma-only: chroma zero ⇒ y unchanged, cb/cr mirror −(y>>1)
        // pattern scaled back down.
        let mut r_y = vec![100i32];
        let mut r_cb = vec![0i32];
        let mut r_cr = vec![0i32];
        act_inverse(&mut r_y, &mut r_cb, &mut r_cr, 10, 8, false, false);
        // deltaBDY = 0: y = 100 − 0 + 0 = 100.
        // cb = tmp = 100 (aligned) → back: (100 + 2) >> 2 = 25.
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (100, 25, 25));
        // Chroma-only rCb = 1 at deltaBDC = 2: cb = 1 << 3 = 8;
        // tmp = −4; y = 4; cb = −4 → (−4 + 2) >> 2 = −1 (arithmetic);
        // cr = −4 → −1; y stays 10-bit (deltaBDY = 0).
        let mut r_y = vec![0i32];
        let mut r_cb = vec![1i32];
        let mut r_cr = vec![0i32];
        act_inverse(&mut r_y, &mut r_cb, &mut r_cr, 10, 8, false, false);
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (4, -1, -1));
    }

    /// Eq. 8-326..8-328 clip the INPUT arrays to the coefficient
    /// ranges before any lifting.
    #[test]
    fn act_inverse_clips_inputs_to_coeff_range() {
        let mut r_y = vec![40000i32];
        let mut r_cb = vec![-40000i32];
        let mut r_cr = vec![0i32];
        act_inverse(&mut r_y, &mut r_cb, &mut r_cr, 8, 8, false, true);
        // Clipped to (32767, −32768, 0): tmp = 32767 − (−16384) =
        // 49151; y = 49151 − 32768 = 16383; cb = 49151 − 0 = 49151;
        // cr = 0 + 49151 = 49151.
        assert_eq!((r_y[0], r_cb[0], r_cr[0]), (16383, 49151, 49151));
    }

    /// The first row (vertical) / first column (horizontal) is left
    /// unmodified — the accumulation index proceeds from 1.
    #[test]
    fn rdpcm_leaves_first_line_unmodified() {
        let src: Vec<i32> = (0..64).map(|i| (i * 7 % 23) - 11).collect();
        let mut h = src.clone();
        rdpcm_accumulate(&mut h, 8, false);
        for y in 0..8 {
            assert_eq!(h[y * 8], src[y * 8], "column 0, row {y}");
        }
        let mut v = src.clone();
        rdpcm_accumulate(&mut v, 8, true);
        assert_eq!(&v[..8], &src[..8], "row 0");
    }
}
