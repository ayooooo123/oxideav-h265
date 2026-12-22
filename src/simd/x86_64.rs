//! Eight independent §8.7.3.2 samples. `sao_ctb_core` selects these
//! lanes only for at most 14 bits and offsets in −1023..=1023.

use core::arch::x86_64::*;

#[inline(always)]
fn load(row: &[u16], x: usize) -> __m128i {
    bytemuck::cast(*row[x..].first_chunk::<8>().unwrap())
}

/// First pass of §8.5.3.3 on 8-bit reference samples. Dispatch once for
/// the block, including the extra rows of a two-dimensional filter.
pub(crate) fn horizontal_bytes<const N: usize, const W: usize>(
    src: &[u16],
    stride: usize,
    k: &[i16; N],
    sub: i16,
    dst: &mut [[i16; W]],
) -> bool {
    if !W.is_multiple_of(8) || !super::enabled() || !is_x86_feature_detected!("ssse3") {
        return false;
    }
    // SAFETY: SSSE3 checked above; loads and stores use bounded slices.
    unsafe { horizontal_ssse3(src, stride, k, sub, dst) };
    true
}

#[target_feature(enable = "ssse3")]
unsafe fn horizontal_ssse3<const N: usize, const W: usize>(
    src: &[u16],
    stride: usize,
    k: &[i16; N],
    sub: i16,
    dst: &mut [[i16; W]],
) {
    const { assert!(N == 4 || N == 8) };
    // Eight results require exactly N+7 inputs. Pack the first and last
    // eight (overlapping), and account for the overlap in the shuffle.
    // Even the very last row needs no reference padding.
    let mask = |tap: usize| -> __m128i {
        let bytes: [u8; 16] = core::array::from_fn(|i| {
            let p = tap + i / 2 + i % 2;
            if p < 8 { p as u8 } else { (p + 9 - N) as u8 }
        });
        bytemuck::cast(bytes)
    };
    let weights = |t: usize| _mm_set1_epi16(i16::from_le_bytes([k[t] as u8, k[t + 1] as u8]));
    let (m0, m2) = (mask(0), mask(2));
    let (k0, k2) = (weights(0), weights(2));
    let tail = (N == 8).then(|| (mask(4), mask(6), weights(4), weights(6)));
    let bias = _mm_set1_epi16(sub);
    for (y, out) in dst.iter_mut().enumerate() {
        let start = y * stride;
        let row = &src[start..start + W + N - 1];
        for (i, d) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let x = i * 8;
            let samples = _mm_packus_epi16(load(row, x), load(row, x + N - 1));
            // Each signed pair, and even the sum of all positive or all
            // negative HEVC taps, fits i16 at 8 bits. No saturation.
            let dot = |m, w| _mm_maddubs_epi16(_mm_shuffle_epi8(samples, m), w);
            let mut sum = _mm_add_epi16(dot(m0, k0), dot(m2, k2));
            if let Some((m4, m6, k4, k6)) = tail {
                sum = _mm_add_epi16(sum, _mm_add_epi16(dot(m4, k4), dot(m6, k6)));
            }
            *d = bytemuck::cast(_mm_sub_epi16(sum, bias));
        }
    }
}

#[inline]
#[target_feature(enable = "sse2")]
fn offset_row(
    dst: &mut [u16],
    src: &[u16],
    max: i32,
    classes: [i16; 4],
    offsets: [i32; 5],
    class: impl Fn(usize, __m128i) -> __m128i,
) -> usize {
    let n = dst.len();
    if n < 8 {
        return 0;
    }
    let max = _mm_set1_epi16(max as i16);
    let [default, a, b, c, d] = offsets;
    let base = _mm_set1_epi16(default as i16);
    let masks = classes.map(|v| _mm_set1_epi16(v));
    // At most one of the four distinct classes matches a given sample.
    let deltas = [a, b, c, d].map(|o| _mm_set1_epi16((o ^ default) as i16));
    for start in (0..n).step_by(8) {
        // The last complete vector may overlap the preceding store. All
        // inputs are the immutable pre-SAO rows, never that store.
        let x = start.min(n - 8);
        let c = load(src, x);
        let index = class(x, c);
        let mut delta = base;
        for k in 0..4 {
            let hit = _mm_cmpeq_epi16(index, masks[k]);
            delta = _mm_xor_si128(delta, _mm_and_si128(hit, deltas[k]));
        }
        let v = _mm_min_epi16(
            max,
            _mm_max_epi16(_mm_setzero_si128(), _mm_add_epi16(c, delta)),
        );
        *dst[x..].first_chunk_mut::<8>().unwrap() = bytemuck::cast(v);
    }
    n
}

#[inline]
pub(super) fn sao_edge(
    dst: &mut [u16],
    cur: &[u16],
    a: &[u16],
    b: &[u16],
    [lo, low, flat, high, hi]: [i32; 5],
    max: i32,
) -> usize {
    let offsets = [flat, lo, low, high, hi];
    // SAFETY: this module is compiled only with SSE2 enabled.
    unsafe {
        offset_row(dst, cur, max, [-2, -1, 1, 2], offsets, |x, c| {
            let sign = |v| _mm_sub_epi16(_mm_cmpgt_epi16(v, c), _mm_cmpgt_epi16(c, v));
            _mm_add_epi16(sign(load(a, x)), sign(load(b, x)))
        })
    }
}

#[inline]
pub(super) fn sao_band(
    dst: &mut [u16],
    cur: &[u16],
    shift: u32,
    bands: [u32; 4],
    offsets: &[i32; 5],
    max: i32,
) -> usize {
    // SAFETY: this module is compiled only with SSE2 enabled.
    unsafe {
        let count = _mm_cvtsi32_si128(shift as i32);
        offset_row(dst, cur, max, bands.map(|b| b as i16), *offsets, |_, c| {
            _mm_sra_epi16(c, count)
        })
    }
}
