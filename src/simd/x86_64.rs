//! SSE2 interpolation, luma deblocking and sample adaptive offset kernels.

use core::arch::x86_64::*;

#[inline(always)]
fn load(row: &[u16], x: usize) -> __m128i {
    bytemuck::cast(*row[x..].first_chunk::<8>().unwrap())
}

/// Each pair of horizontal taps already lies in adjacent 16-bit lanes.
/// Accumulate even and odd outputs separately, then interleave once.
/// The 8–12-bit first pass fits i16 after the shift and subtraction.
#[inline]
pub(crate) fn horizontal<const N: usize, const W: usize>(
    src: &[u16],
    stride: usize,
    taps: &[i16; N],
    shift: i32,
    sub: i16,
    out: &mut [[i16; W]],
) -> bool {
    const { assert!(N == 4 || N == 8) };
    if !W.is_multiple_of(8) || !super::enabled() {
        return false;
    }
    // SAFETY: this module requires SSE2. All reads and writes use
    // bounded slices, including the final odd lane at W + N - 2.
    unsafe {
        let count = _mm_cvtsi32_si128(shift);
        let bias = _mm_set1_epi32(i32::from(sub));
        let pair = |t: usize| _mm_set1_epi32(i32::from(taps[t] as u16) | (i32::from(taps[t + 1]) << 16));
        let (k0, k1) = (pair(0), pair(2));
        let (k2, k3) = if N == 8 { (pair(4), pair(6)) } else { (k0, k1) };
        for (y, dst) in out.iter_mut().enumerate() {
            let row = &src[y * stride..][..W + N - 1];
            for (i, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let filter = |x| {
                    let mut sum = _mm_add_epi32(
                        _mm_madd_epi16(load(row, x), k0),
                        _mm_madd_epi16(load(row, x + 2), k1),
                    );
                    if N == 8 {
                        let tail = _mm_add_epi32(
                            _mm_madd_epi16(load(row, x + 4), k2),
                            _mm_madd_epi16(load(row, x + 6), k3),
                        );
                        sum = _mm_add_epi32(sum, tail);
                    }
                    _mm_sub_epi32(_mm_sra_epi32(sum, count), bias)
                };
                let v = _mm_packs_epi32(filter(8 * i), filter(8 * i + 1));
                *d = bytemuck::cast(_mm_unpacklo_epi16(v, _mm_srli_si128::<8>(v)));
            }
        }
    }
    true
}

/// `sao_ctb_core` selects these lanes only for at most 14 bits and
/// offsets in −1023..=1023.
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

/// Transpose two 4×4 blocks in parallel, one per half of each register.
#[inline]
#[target_feature(enable = "sse2")]
fn transpose([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
    let columns = |x, y| [_mm_unpacklo_epi32(x, y), _mm_unpackhi_epi32(x, y)];
    let [p01, p23] = columns(_mm_unpacklo_epi16(a, b), _mm_unpacklo_epi16(c, d));
    let [q01, q23] = columns(_mm_unpackhi_epi16(a, b), _mm_unpackhi_epi16(c, d));
    [
        _mm_unpacklo_epi64(p01, q01),
        _mm_unpackhi_epi64(p01, q01),
        _mm_unpacklo_epi64(p23, q23),
        _mm_unpackhi_epi64(p23, q23),
    ]
}

/// §8.7.2.5.7: each vector holds the four lines on the P side followed
/// by the same four on Q. Exchange halves for the opposite side.
#[inline]
pub(super) fn luma_edge(
    samples: &mut [u16],
    q00: usize,
    stride: usize,
    vertical: bool,
    decisions: (u8, u8, u8),
    tc: i32,
    max: i32,
) -> bool {
    // SAFETY: this module is compiled only with SSE2 enabled.
    unsafe { filter_edge(samples, q00, stride, vertical, decisions, tc, max) }
}

#[inline]
#[target_feature(enable = "sse2")]
fn filter_edge(
    samples: &mut [u16],
    q00: usize,
    stride: usize,
    vertical: bool,
    (de, dep, deq): (u8, u8, u8),
    tc: i32,
    max: i32,
) -> bool {
    if stride < if vertical { 8 } else { 4 } {
        return false;
    }
    let reverse_p = |v| _mm_shufflelo_epi16::<0x1b>(v);
    let row = |k: usize| q00 + k * stride - 4;
    let pos = |i: usize| (q00 - (i + 1) * stride, q00 + i * stride);
    let [a, b, c, d] = if vertical {
        transpose([0, 1, 2, 3].map(|k| reverse_p(load(samples, row(k)))))
    } else {
        let four = |i: usize| *samples[i..].first_chunk::<4>().unwrap();
        [0, 1, 2, 3].map(|i| {
            let (p, q) = pos(i);
            bytemuck::cast([four(p), four(q)])
        })
    };
    let limit = _mm_set1_epi16(max as i16);
    // Public sample planes may contain values outside their stated depth.
    let bits = _mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d));
    let zero = _mm_setzero_si128();
    if _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_andnot_si128(limit, bits), zero)) != 0xffff {
        return false;
    }
    let flip = |v| _mm_shuffle_epi32::<0x4e>(v);
    let add = |u, v| _mm_add_epi16(u, v);
    let sub = |u, v| _mm_sub_epi16(u, v);
    let clamp = |v, lo, hi| _mm_max_epi16(lo, _mm_min_epi16(hi, v));
    let splat = |n: i32| _mm_set1_epi16(n as i16);
    let filtered = if de == 2 {
        // The largest rounded sum is 8·4095 + 4, a signed 16-bit value.
        let s = add(a, flip(a));
        let u = add(add(c, b), s);
        let twice = |x| _mm_slli_epi16::<1>(x);
        let t = splat(2 * tc);
        let near = |v, x| clamp(v, sub(x, t), add(x, t));
        let rounded = add(u, splat(4));
        [
            near(
                _mm_srli_epi16::<3>(add(rounded, add(add(b, flip(b)), s))),
                a,
            ),
            near(_mm_srli_epi16::<2>(add(u, splat(2))), b),
            near(_mm_srli_epi16::<3>(add(rounded, twice(add(c, d)))), c),
            d,
        ]
    } else {
        // Round the signed delta once, then negate for Q. The product
        // can exceed 16 bits before the shift at 12-bit depth.
        let diff = _mm_unpacklo_epi16(sub(flip(a), a), sub(flip(b), b));
        let coeff = _mm_set1_epi32((-3 << 16) | 9);
        let sum = _mm_madd_epi16(diff, coeff);
        let wide = _mm_srai_epi32::<4>(_mm_add_epi32(sum, _mm_set1_epi32(8)));
        let delta = _mm_packs_epi32(wide, _mm_sub_epi32(zero, wide));
        let abs = _mm_max_epi16(delta, sub(zero, delta));
        let on = _mm_cmpgt_epi16(splat(10 * tc), abs);
        let adjust = |x, diff, t: i32, mask| {
            let step = _mm_and_si128(mask, clamp(diff, splat(-t), splat(t)));
            clamp(add(x, step), zero, limit)
        };
        let a1 = adjust(a, delta, tc, on);
        let b1 = if dep | deq != 0 && tc >= 2 {
            let sides = _mm_unpacklo_epi64(splat(-i32::from(dep)), splat(-i32::from(deq)));
            let mid = _mm_avg_epu16(a, c);
            let diff = add(sub(mid, b), clamp(delta, splat(-tc), splat(tc)));
            adjust(
                b,
                _mm_srai_epi16::<1>(diff),
                tc >> 1,
                _mm_and_si128(on, sides),
            )
        } else {
            b
        };
        [a1, b1, c, d]
    };
    if vertical {
        for (k, v) in transpose(filtered).into_iter().enumerate() {
            *samples[row(k)..].first_chunk_mut::<8>().unwrap() = bytemuck::cast(reverse_p(v));
        }
    } else {
        for (i, v) in filtered
            .into_iter()
            .take(if de == 2 { 3 } else { 2 })
            .enumerate()
        {
            let (p, q) = pos(i);
            let [left, right]: [[u16; 4]; 2] = bytemuck::cast(v);
            *samples[p..].first_chunk_mut::<4>().unwrap() = left;
            *samples[q..].first_chunk_mut::<4>().unwrap() = right;
        }
    }
    true
}

#[test]
fn four_lines_match_scalar_at_extreme_steps_and_rounding_ties() {
    use crate::deblock::filter_luma_sample;
    for vertical in [false, true] {
        for (de, dep, deq) in [(2, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1), (1, 0, 0)] {
            let mut buf = [0u16; 8 * 8];
            let index = |k: usize, x: usize| if vertical { k * 8 + x } else { x * 8 + k };
            let mut expected = buf;
            for k in 0..4 {
                let p = [2, 10, 4, 4095];
                let q = [
                    [10, 10, 5, 20],
                    [0, 12, 10, 14],
                    [4095, 0, 200, 2],
                    [2, 4095, 11, 99],
                ][k];
                let out = filter_luma_sample(p, q, de, dep, deq, 6, 12);
                for i in 0..4 {
                    let l = index(k, 3 - i);
                    let r = index(k, 4 + i);
                    buf[l] = p[i] as u16;
                    buf[r] = q[i] as u16;
                    expected[l] = if i < out.ndp { out.p[i] as u16 } else { buf[l] };
                    expected[r] = if i < out.ndq { out.q[i] as u16 } else { buf[r] };
                }
            }
            assert!(luma_edge(
                &mut buf,
                index(0, 4),
                8,
                vertical,
                (de, dep, deq),
                6,
                4095
            ));
            assert_eq!(buf, expected);
        }
    }
}
