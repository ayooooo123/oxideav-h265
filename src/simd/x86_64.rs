//! HEVC §8.7.2.5.4. Each vector holds p_i on four lines, then q_i.
use crate::deblock::LumaEdgeDecision;
use core::arch::x86_64::*;

/// Transpose the two 4×4 halves independently, in either direction.
#[inline]
#[target_feature(enable = "sse2")]
fn transpose([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
    let ac = _mm_unpacklo_epi16(a, c);
    let bd = _mm_unpacklo_epi16(b, d);
    let eg = _mm_unpackhi_epi16(a, c);
    let fh = _mm_unpackhi_epi16(b, d);
    let p01 = _mm_unpacklo_epi16(ac, bd);
    let p23 = _mm_unpackhi_epi16(ac, bd);
    let q01 = _mm_unpacklo_epi16(eg, fh);
    let q23 = _mm_unpackhi_epi16(eg, fh);
    [
        _mm_unpacklo_epi64(p01, q01),
        _mm_unpackhi_epi64(p01, q01),
        _mm_unpacklo_epi64(p23, q23),
        _mm_unpackhi_epi64(p23, q23),
    ]
}

#[inline]
pub(super) fn luma_edge(
    samples: &mut [u16],
    q00: usize,
    stride: usize,
    vertical: bool,
    decision: LumaEdgeDecision,
    (write_p, write_q): (bool, bool),
    max: i32,
) {
    let LumaEdgeDecision {
        de, dep, deq, tc, ..
    } = decision;
    // SAFETY: built only for SSE2. Every unaligned load and store uses
    // a checked slice of 4 (64 bits) or 8 (128 bits) u16 samples.
    unsafe {
        let reverse_p = |row| _mm_shufflelo_epi16::<0x1b>(row);
        let [a, b, c, d] = if vertical {
            transpose(core::array::from_fn(|k| {
                let at = q00 + k * stride - 4;
                reverse_p(_mm_loadu_si128(samples[at..at + 8].as_ptr().cast()))
            }))
        } else {
            let row = |i: usize| _mm_loadl_epi64(samples[i..i + 4].as_ptr().cast());
            core::array::from_fn(|i| {
                _mm_unpacklo_epi64(row(q00 - (i + 1) * stride), row(q00 + i * stride))
            })
        };
        let swap = |v| _mm_shuffle_epi32::<0x4e>(v);
        let add = _mm_add_epi16;
        let sub = _mm_sub_epi16;
        let splat = |x: i32| _mm_set1_epi16(x as i16);
        let clamp = |x, lo, hi| _mm_max_epi16(lo, _mm_min_epi16(hi, x));
        let [a, b, c] = if de == 2 {
            // Strong filter: 8 * 4095 + 4 still fits a signed lane.
            let pair = add(a, swap(a));
            let base = add(pair, add(b, c));
            let twice = add(c, d);
            let limit = splat(2 * tc);
            let clip = |x, y| clamp(y, sub(x, limit), add(x, limit));
            let centre = add(add(base, pair), add(b, swap(b)));
            [
                clip(a, _mm_srli_epi16::<3>(add(centre, splat(4)))),
                clip(b, _mm_srli_epi16::<2>(add(base, splat(2)))),
                clip(
                    c,
                    _mm_srli_epi16::<3>(add(add(base, add(twice, twice)), splat(4))),
                ),
            ]
        } else {
            // The weak numerator can exceed i16. Round once in i32,
            // then negate the rounded delta for the opposite side.
            let diff = _mm_unpacklo_epi16(sub(swap(a), a), sub(swap(b), b));
            let sum = _mm_madd_epi16(diff, _mm_set1_epi32((-3 << 16) | 9));
            let delta = _mm_srai_epi32::<4>(_mm_add_epi32(sum, _mm_set1_epi32(8)));
            let zero = _mm_setzero_si128();
            let step = _mm_packs_epi32(delta, _mm_sub_epi32(zero, delta));
            let active = _mm_cmpgt_epi16(splat(10 * tc), _mm_max_epi16(step, swap(step)));
            let apply = |x, diff, limit| {
                let clipped = clamp(diff, sub(zero, limit), limit);
                clamp(add(x, _mm_and_si128(active, clipped)), zero, splat(max))
            };
            let clipped = clamp(step, splat(-tc), splat(tc));
            let side = _mm_srai_epi16::<1>(add(sub(_mm_avg_epu16(c, a), b), clipped));
            let limits = _mm_unpacklo_epi64(
                splat(i32::from(dep) * (tc >> 1)),
                splat(i32::from(deq) * (tc >> 1)),
            );
            [apply(a, step, splat(tc)), apply(b, side, limits), c]
        };
        let store =
            |s: &mut [u16], i: usize, v| _mm_storel_epi64(s[i..i + 4].as_mut_ptr().cast(), v);
        if vertical {
            for (k, row) in transpose([a, b, c, d]).into_iter().enumerate() {
                let at = q00 + k * stride - 4;
                let row = reverse_p(row);
                if write_p && write_q {
                    _mm_storeu_si128(samples[at..at + 8].as_mut_ptr().cast(), row);
                } else if write_p {
                    store(samples, at, row);
                } else if write_q {
                    store(samples, at + 4, swap(row));
                }
            }
        } else {
            for (i, v) in [a, b, c]
                .into_iter()
                .take(if de == 2 { 3 } else { 2 })
                .enumerate()
            {
                if write_p {
                    store(samples, q00 - (i + 1) * stride, v);
                }
                if write_q {
                    store(samples, q00 + i * stride, swap(v));
                }
            }
        }
    }
}
