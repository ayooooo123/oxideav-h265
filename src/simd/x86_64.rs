//! SSE2 interpolation, deblocking and sample adaptive offset kernels.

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

/// Transpose the two 4×4 halves independently. The same operation
/// converts the filtered columns back into rows.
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

/// §8.7.2.5.4. Each vector contains p_i on four lines, then q_i on
/// those lines. Compute the two sides together from the original taps.
#[inline]
pub(super) fn luma_edge(
    samples: &mut [u16],
    q00: usize,
    stride: usize,
    vertical: bool,
    decision: crate::deblock::LumaEdgeDecision,
    (write_p, write_q): (bool, bool),
    max: i32,
) {
    let crate::deblock::LumaEdgeDecision { de, dep, deq, tc, .. } = decision;
    // SAFETY: this module requires SSE2. All memory access uses checked
    // slices. The caller restricts the source to at most 12 bits.
    unsafe {
        let reverse_p = |row| _mm_shufflelo_epi16::<0x1b>(row);
        let [a, b, c, d] = if vertical {
            transpose(core::array::from_fn(|k| reverse_p(load(samples, q00 + k * stride - 4))))
        } else {
            let row = |i: usize| *samples[i..].first_chunk::<4>().unwrap();
            core::array::from_fn(|i| bytemuck::cast([row(q00 - (i + 1) * stride), row(q00 + i * stride)]))
        };
        let swap = |v| _mm_shuffle_epi32::<0x4e>(v);
        let add = _mm_add_epi16;
        let sub = _mm_sub_epi16;
        let splat = |x: i32| _mm_set1_epi16(x as i16);
        let clamp = |x, lo, hi| _mm_max_epi16(lo, _mm_min_epi16(hi, x));
        let [a, b, c] = if de == 2 {
            // The largest numerator is 8 * 4095 + 4, still signed i16.
            let pair = add(a, swap(a));
            let base = add(pair, add(b, c));
            let twice = add(c, d);
            let limit = splat(2 * tc);
            let clip = |x, y| clamp(y, sub(x, limit), add(x, limit));
            let centre = add(add(base, pair), add(b, swap(b)));
            [
                clip(a, _mm_srli_epi16::<3>(add(centre, splat(4)))),
                clip(b, _mm_srli_epi16::<2>(add(base, splat(2)))),
                clip(c, _mm_srli_epi16::<3>(add(add(base, add(twice, twice)), splat(4)))),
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
            let limits = _mm_unpacklo_epi64(splat(i32::from(dep) * (tc >> 1)), splat(i32::from(deq) * (tc >> 1)));
            [apply(a, step, splat(tc)), apply(b, side, limits), c]
        };
        if vertical {
            for (k, row) in transpose([a, b, c, d]).into_iter().enumerate() {
                let at = q00 + k * stride - 4;
                let row = reverse_p(row);
                if write_p && write_q {
                    *samples[at..].first_chunk_mut::<8>().unwrap() = bytemuck::cast(row);
                } else {
                    let sides: [[u16; 4]; 2] = bytemuck::cast(row);
                    let side = usize::from(write_q);
                    *samples[at + 4 * side..].first_chunk_mut::<4>().unwrap() = sides[side];
                }
            }
        } else {
            for (i, v) in [a, b, c].into_iter().take(if de == 2 { 3 } else { 2 }).enumerate() {
                let [p, q]: [[u16; 4]; 2] = bytemuck::cast(v);
                if write_p {
                    *samples[q00 - (i + 1) * stride..].first_chunk_mut::<4>().unwrap() = p;
                }
                if write_q {
                    *samples[q00 + i * stride..].first_chunk_mut::<4>().unwrap() = q;
                }
            }
        }
    }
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
