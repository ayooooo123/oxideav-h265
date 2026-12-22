//! SSE2 interpolation and sample adaptive offset kernels.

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
        let pair =
            |t: usize| _mm_set1_epi32(i32::from(taps[t] as u16) | (i32::from(taps[t + 1]) << 16));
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

/// The second separable pass sees signed horizontal results. Walking
/// the even and odd outputs separately retains N-2 interleaved rows
/// between outputs. Widen before adding, including at half phase.
#[inline]
pub(crate) fn vertical<const N: usize, const W: usize>(
    mid: &[[i16; W]],
    taps: &[i16; N],
    sub: i32,
    out: &mut [[i16; W]],
) {
    const { assert!((N == 4 || N == 8) && (W == 4 || (W > 0 && W.is_multiple_of(8)))) };
    // SAFETY: SSE2 is enabled here. The four-column version accesses
    // exactly 64 bits per row. Wider rows consist of whole 128-bit
    // vectors. Row indices, including the last input y+N-1, are checked.
    unsafe {
        let bias = _mm_set1_epi32(sub);
        let coeff =
            |i: usize| _mm_set1_epi32(i32::from(taps[i] as u16) | (i32::from(taps[i + 1]) << 16));
        let (k0, k1) = (coeff(0), coeff(2));
        let (k2, k3) = if N == 8 {
            (coeff(4), coeff(6))
        } else {
            (k0, k1)
        };
        for x in (0..W).step_by(8) {
            let load = |i: usize| {
                let p = mid[i].as_ptr().add(x).cast();
                if W == 4 {
                    _mm_loadl_epi64(p)
                } else {
                    _mm_loadu_si128(p)
                }
            };
            let pair = |i| {
                let (a, b) = (load(i), load(i + 1));
                [_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b)]
            };
            for start in 0..out.len().min(2) {
                let mut a = pair(start);
                let (mut b, mut c) = if N == 8 {
                    (pair(start + 2), pair(start + 4))
                } else {
                    (a, a)
                };
                for y in (start..out.len()).step_by(2) {
                    let last = pair(y + N - 2);
                    let dot = |j: usize| {
                        let mut sum = _mm_madd_epi16(a[j], k0);
                        if N == 8 {
                            sum = _mm_add_epi32(sum, _mm_madd_epi16(b[j], k1));
                            sum = _mm_add_epi32(
                                sum,
                                _mm_add_epi32(
                                    _mm_madd_epi16(c[j], k2),
                                    _mm_madd_epi16(last[j], k3),
                                ),
                            );
                        } else {
                            sum = _mm_add_epi32(sum, _mm_madd_epi16(last[j], k1));
                        }
                        _mm_sub_epi32(_mm_srai_epi32::<6>(sum), bias)
                    };
                    let dst = out[y].as_mut_ptr().add(x).cast();
                    let lo = dot(0);
                    if W == 4 {
                        _mm_storel_epi64(dst, _mm_packs_epi32(lo, lo));
                    } else {
                        _mm_storeu_si128(dst, _mm_packs_epi32(lo, dot(1)));
                    }
                    if N == 8 {
                        (a, b, c) = (b, c, last);
                    } else {
                        a = last;
                    }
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
