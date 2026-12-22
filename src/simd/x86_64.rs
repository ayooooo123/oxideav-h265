//! Eight independent §8.7.3.2 samples. `sao_ctb_core` selects these
//! lanes only for at most 14 bits and offsets in −1023..=1023.

use core::arch::x86_64::*;

#[inline(always)]
fn load(row: &[u16], x: usize) -> __m128i {
    bytemuck::cast(*row[x..].first_chunk::<8>().unwrap())
}

/// §8.6.7. The predictor already lies in 0..=max. With max <= 32767
/// neither packing a larger residual nor saturating the sum at i16's
/// limits can move a clipped sample back into the visible range.
#[inline]
pub(super) fn add_residual_row(dst: &mut [u16], res: &[i32], max: i32) -> bool {
    if max > i16::MAX as i32 || dst.len() != res.len() || !dst.len().is_multiple_of(4) {
        return false;
    }
    // SAFETY: this module requires SSE2. Each load/store is within
    // the complete 8-sample chunk or its 4-sample remainder.
    unsafe {
        let zero = _mm_setzero_si128();
        let limit = _mm_set1_epi16(max as i16);
        let add = |p, lo, hi| {
            let sum = _mm_adds_epi16(p, _mm_packs_epi32(lo, hi));
            _mm_min_epi16(limit, _mm_max_epi16(zero, sum))
        };
        let n = dst.len() & !7;
        for x in (0..n).step_by(8) {
            let lo = _mm_loadu_si128(res.as_ptr().add(x).cast());
            let hi = _mm_loadu_si128(res.as_ptr().add(x + 4).cast());
            let p = dst.as_mut_ptr().add(x).cast();
            _mm_storeu_si128(p, add(_mm_loadu_si128(p), lo, hi));
        }
        if n != dst.len() {
            let lo = _mm_loadu_si128(res.as_ptr().add(n).cast());
            let p = dst.as_mut_ptr().add(n).cast();
            _mm_storel_epi64(p, add(_mm_loadl_epi64(p), lo, zero));
        }
    }
    true
}

#[cfg(test)]
#[test]
fn residual_matches_wide_sum_on_tails_and_saturation() {
    let deltas = [i32::MIN, -65536, -32768, -4095, -255, -1, 0, 1, 255, 4095, 32767, 65536, i32::MAX];
    for depth in [8, 10, 12, 14, 15, 16] {
        let max = (1 << depth) - 1;
        for n in [2usize, 4, 7, 8, 12, 16, 24, 32, 64] {
            for k in 0..deltas.len() {
                let mut actual = vec![0xbeef; n + 2];
                let mut expected = actual.clone();
                let mut residual = Vec::with_capacity(n);
                let supported = depth < 16 && n.is_multiple_of(4);
                for x in 0..n {
                    let p = [0, 1, max / 2, max - 1, max][x % 5];
                    let delta = deltas[(x + k) % deltas.len()];
                    residual.push(delta);
                    actual[1 + x] = p as u16;
                    expected[1 + x] = if supported {
                        (i64::from(p) + i64::from(delta)).clamp(0, i64::from(max)) as u16
                    } else {
                        p as u16
                    };
                }
                assert_eq!(add_residual_row(&mut actual[1..=n], &residual, max), supported);
                assert_eq!(actual, expected, "depth={depth} width={n} rotation={k}");
            }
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
