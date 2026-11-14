//! WebAssembly SIMD128 (`v128`) forms of the portable H.265 kernels ([`super`]).
//! Bit-for-bit identical to the portable reference and `aarch64` NEON kernels.

use super::In16;
use core::arch::wasm32::*;

#[inline(always)]
fn pack_low16(lo: v128, hi: v128) -> v128 {
    u8x16_shuffle::<0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29>(lo, hi)
}

pub(crate) trait WasmOut: Copy {
    unsafe fn put8(dst: *mut Self, lo: v128, hi: v128);
    unsafe fn put4(dst: *mut Self, v: v128);
    unsafe fn put8_16(dst: *mut Self, v: v128);
    unsafe fn put4_16(dst: *mut Self, v: v128);
}

impl WasmOut for i16 {
    #[inline(always)]
    unsafe fn put8(dst: *mut i16, lo: v128, hi: v128) {
        unsafe { v128_store(dst.cast(), pack_low16(lo, hi)) }
    }
    #[inline(always)]
    unsafe fn put4(dst: *mut i16, v: v128) {
        unsafe { v128_store64_lane::<0>(pack_low16(v, v), dst.cast()) }
    }
    #[inline(always)]
    unsafe fn put8_16(dst: *mut i16, v: v128) {
        unsafe { v128_store(dst.cast(), v) }
    }
    #[inline(always)]
    unsafe fn put4_16(dst: *mut i16, v: v128) {
        unsafe { v128_store64_lane::<0>(v, dst.cast()) }
    }
}

impl WasmOut for i32 {
    #[inline(always)]
    unsafe fn put8(dst: *mut i32, lo: v128, hi: v128) {
        unsafe {
            v128_store(dst.cast(), lo);
            v128_store(dst.add(4).cast(), hi);
        }
    }
    #[inline(always)]
    unsafe fn put4(dst: *mut i32, v: v128) {
        unsafe { v128_store(dst.cast(), v) }
    }
    #[inline(always)]
    unsafe fn put8_16(dst: *mut i32, v: v128) {
        unsafe {
            v128_store(dst.cast(), i32x4_extend_low_i16x8(v));
            v128_store(dst.add(4).cast(), i32x4_extend_high_i16x8(v));
        }
    }
    #[inline(always)]
    unsafe fn put4_16(dst: *mut i32, v: v128) {
        unsafe { v128_store(dst.cast(), i32x4_extend_low_i16x8(v)) }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn filter16<S: In16, D: WasmOut, const TAPS: usize>(
    src: &[S],
    src_stride: usize,
    step: usize,
    k: &[i16; TAPS],
    acc16: bool,
    shift: u32,
    w: usize,
    dst: &mut [D],
) -> bool {
    debug_assert!(!acc16 || shift == 0);
    const {
        assert!(core::mem::size_of::<S>() == 2 && core::mem::align_of::<S>() == 2);
    }
    if w == 0 || w % 4 != 0 || dst.len() % w != 0 || TAPS == 0 || shift >= 32 {
        return false;
    }
    let h = dst.len() / w;
    if h == 0 {
        return true;
    }
    let last = (h - 1)
        .checked_mul(src_stride)
        .and_then(|rows| {
            (TAPS - 1)
                .checked_mul(step)
                .and_then(|taps| rows.checked_add(taps))
        })
        .and_then(|base| base.checked_add(w - 1));
    if last.map_or(true, |last| last >= src.len()) {
        return false;
    }
    let src = src.as_ptr().cast::<i16>();
    let dst = dst.as_mut_ptr();
    let bi8 =
        TAPS == 8 && k[0] == 0 && k[1] == 0 && k[2] == 0 && k[5] == 0 && k[6] == 0 && k[7] == 0;
    let kv: [v128; TAPS] = core::array::from_fn(|t| i16x8_splat(k[t]));
    for y in 0..h {
        let row = y * src_stride;
        let out = y * w;
        let mut x = 0;
        while x + 8 <= w {
            unsafe {
                let base = src.add(row + x);
                if acc16 {
                    let acc = if bi8 {
                        let v3 = v128_load(base.add(3 * step).cast());
                        let v4 = v128_load(base.add(4 * step).cast());
                        i16x8_add(i16x8_mul(v3, kv[3]), i16x8_mul(v4, kv[4]))
                    } else {
                        let mut a = i16x8_mul(v128_load(base.cast()), kv[0]);
                        for t in 1..TAPS {
                            let v = v128_load(base.add(t * step).cast());
                            a = i16x8_add(a, i16x8_mul(v, kv[t]));
                        }
                        a
                    };
                    D::put8_16(dst.add(out + x), acc);
                } else {
                    let (mut lo, mut hi) = if bi8 {
                        let v3 = v128_load(base.add(3 * step).cast());
                        let v4 = v128_load(base.add(4 * step).cast());
                        (
                            i32x4_add(
                                i32x4_extmul_low_i16x8(v3, kv[3]),
                                i32x4_extmul_low_i16x8(v4, kv[4]),
                            ),
                            i32x4_add(
                                i32x4_extmul_high_i16x8(v3, kv[3]),
                                i32x4_extmul_high_i16x8(v4, kv[4]),
                            ),
                        )
                    } else {
                        let v0 = v128_load(base.cast());
                        let mut l = i32x4_extmul_low_i16x8(v0, kv[0]);
                        let mut h_acc = i32x4_extmul_high_i16x8(v0, kv[0]);
                        for t in 1..TAPS {
                            let v = v128_load(base.add(t * step).cast());
                            let cv = kv[t];
                            l = i32x4_add(l, i32x4_extmul_low_i16x8(v, cv));
                            h_acc = i32x4_add(h_acc, i32x4_extmul_high_i16x8(v, cv));
                        }
                        (l, h_acc)
                    };
                    if shift > 0 {
                        lo = i32x4_shr(lo, shift);
                        hi = i32x4_shr(hi, shift);
                    }
                    D::put8(dst.add(out + x), lo, hi);
                }
            }
            x += 8;
        }
        if x < w {
            unsafe {
                let base = src.add(row + x);
                if acc16 {
                    let mut acc = i16x8_mul(v128_load64_zero(base.cast()), kv[0]);
                    for t in 1..TAPS {
                        let v = v128_load64_zero(base.add(t * step).cast());
                        acc = i16x8_add(acc, i16x8_mul(v, kv[t]));
                    }
                    D::put4_16(dst.add(out + x), acc);
                } else {
                    let mut acc = i32x4_extmul_low_i16x8(v128_load64_zero(base.cast()), kv[0]);
                    for t in 1..TAPS {
                        let v = v128_load64_zero(base.add(t * step).cast());
                        acc = i32x4_add(acc, i32x4_extmul_low_i16x8(v, kv[t]));
                    }
                    if shift > 0 {
                        acc = i32x4_shr(acc, shift);
                    }
                    D::put4(dst.add(out + x), acc);
                }
            }
        }
    }
    true
}

#[inline(always)]
fn sign_i16(c: v128, n: v128) -> v128 {
    i16x8_sub(i16x8_lt(c, n), i16x8_gt(c, n))
}

#[inline(always)]
fn entry_bytes(idx: v128) -> v128 {
    let low = u16x8_shl(idx, 1);
    v128_or(low, u16x8_shl(u16x8_add(low, u16x8_splat(1)), 8))
}

pub(super) fn sao_edge(
    span: &mut [u16],
    cur: &[u16],
    a: &[u16],
    b: &[u16],
    by_edge: [i32; 5],
    max: i32,
) -> usize {
    let n = span.len();
    if n < 8 || cur.len() < n || a.len() < n || b.len() < n {
        return 0;
    }
    let mut table = [0u8; 16];
    for (pair, &o) in table.chunks_exact_mut(2).zip(&by_edge) {
        pair.copy_from_slice(&(o as i16).to_le_bytes());
    }
    let (out, cur, a, b) = (span.as_mut_ptr(), cur.as_ptr(), a.as_ptr(), b.as_ptr());
    unsafe {
        let tbl = v128_load(table.as_ptr().cast());
        let (zero, top, two) = (i16x8_splat(0), i16x8_splat(max as i16), i16x8_splat(2));
        let group = |i: usize| {
            let c = v128_load(cur.add(i).cast());
            let sa = sign_i16(c, v128_load(a.add(i).cast()));
            let sb = sign_i16(c, v128_load(b.add(i).cast()));
            let idx = i16x8_add(i16x8_add(sa, sb), two);
            let off = u8x16_swizzle(tbl, entry_bytes(idx));
            let r = i16x8_min(i16x8_max(i16x8_add(c, off), zero), top);
            v128_store(out.add(i).cast(), r);
        };
        let mut i = 0;
        while i + 8 <= n {
            group(i);
            i += 8;
        }
        if i < n {
            group(n - 8);
        }
    }
    n
}

pub(super) fn sao_band(
    span: &mut [u16],
    cur: &[u16],
    band_shift: u32,
    bands: [u32; 4],
    off: &[i32; 5],
    max: i32,
) -> usize {
    let n = span.len();
    if n < 8 || cur.len() < n || off[0] != 0 || band_shift > 15 || bands.iter().any(|&b| b > 31) {
        return 0;
    }
    let mut entries = [0i16; 32];
    for (k, &band) in bands.iter().enumerate().rev() {
        entries[band as usize] = off[k + 1] as i16;
    }
    let mut table = [0u8; 64];
    for (pair, &o) in table.chunks_exact_mut(2).zip(&entries) {
        pair.copy_from_slice(&o.to_le_bytes());
    }
    let (out, cur) = (span.as_mut_ptr(), cur.as_ptr());
    unsafe {
        let p = table.as_ptr();
        let t0 = v128_load(p.cast());
        let t1 = v128_load(p.add(16).cast());
        let t2 = v128_load(p.add(32).cast());
        let t3 = v128_load(p.add(48).cast());
        let (s16, s32, s48) = (u8x16_splat(16), u8x16_splat(32), u8x16_splat(48));
        let cap32 = u16x8_splat(32);
        let (zero, top) = (i16x8_splat(0), i16x8_splat(max as i16));
        let group = |i: usize| {
            let raw = v128_load(cur.add(i).cast());
            let bidx = u16x8_min(u16x8_shr(raw, band_shift), cap32);
            let eb = entry_bytes(bidx);
            let o01 = v128_or(u8x16_swizzle(t0, eb), u8x16_swizzle(t1, u8x16_sub(eb, s16)));
            let o23 = v128_or(
                u8x16_swizzle(t2, u8x16_sub(eb, s32)),
                u8x16_swizzle(t3, u8x16_sub(eb, s48)),
            );
            let o = v128_or(o01, o23);
            let r = i16x8_min(i16x8_max(i16x8_add(raw, o), zero), top);
            v128_store(out.add(i).cast(), r);
        };
        let mut i = 0;
        while i + 8 <= n {
            group(i);
            i += 8;
        }
        if i < n {
            group(n - 8);
        }
    }
    n
}

pub(super) fn pred_default_row(
    out: &mut [u16],
    p0: &[i32],
    p1: Option<&[i32]>,
    shift: i32,
    offset: i32,
    max: i32,
) -> bool {
    let n = out.len();
    if n < 4
        || p0.len() < n
        || p1.is_some_and(|p| p.len() < n)
        || !(0..=31).contains(&shift)
        || !(0..=0xffff).contains(&max)
    {
        return false;
    }
    let sh = shift as u32;
    let (dst, a, b) = (out.as_mut_ptr(), p0.as_ptr(), p1.map(<[i32]>::as_ptr));
    unsafe {
        let (off, zero, top) = (i32x4_splat(offset), i32x4_splat(0), i32x4_splat(max));
        let four = |i: usize| -> v128 {
            let mut v = v128_load(a.add(i).cast());
            if let Some(b) = b {
                v = i32x4_add(v, v128_load(b.add(i).cast()));
            }
            let s = i32x4_shr(i32x4_add(v, off), sh);
            i32x4_min(i32x4_max(s, zero), top)
        };
        let mut i = 0;
        while i + 8 <= n {
            v128_store(dst.add(i).cast(), pack_low16(four(i), four(i + 4)));
            i += 8;
        }
        if i + 4 <= n {
            let f = four(i);
            v128_store64_lane::<0>(pack_low16(f, f), dst.add(i).cast());
            i += 4;
        }
        if i < n {
            let f = four(n - 4);
            v128_store64_lane::<0>(pack_low16(f, f), dst.add(n - 4).cast());
        }
    }
    true
}

pub(super) fn add_residual_row(dst: &mut [u16], res: &[i32], max: i32) -> bool {
    let n = dst.len();
    if n < 4 || res.len() < n || !(0..=0xffff).contains(&max) {
        return false;
    }
    let (dp, rp) = (dst.as_mut_ptr(), res.as_ptr());
    unsafe {
        let (zero, top) = (i32x4_splat(0), i32x4_splat(max));
        let mut i = 0;
        while i + 8 <= n {
            let cur = v128_load(dp.add(i).cast());
            let lo = i32x4_min(
                i32x4_max(
                    i32x4_add(u32x4_extend_low_u16x8(cur), v128_load(rp.add(i).cast())),
                    zero,
                ),
                top,
            );
            let hi = i32x4_min(
                i32x4_max(
                    i32x4_add(
                        u32x4_extend_high_u16x8(cur),
                        v128_load(rp.add(i + 4).cast()),
                    ),
                    zero,
                ),
                top,
            );
            v128_store(dp.add(i).cast(), pack_low16(lo, hi));
            i += 8;
        }
        if i + 4 <= n {
            let cur = v128_load64_zero(dp.add(i).cast());
            let v = i32x4_min(
                i32x4_max(
                    i32x4_add(u32x4_extend_low_u16x8(cur), v128_load(rp.add(i).cast())),
                    zero,
                ),
                top,
            );
            v128_store64_lane::<0>(pack_low16(v, v), dp.add(i).cast());
            i += 4;
        }
        if i < n {
            let k = n - 4;
            let cur = v128_load64_zero(dp.add(k).cast());
            let v = i32x4_min(
                i32x4_max(
                    i32x4_add(u32x4_extend_low_u16x8(cur), v128_load(rp.add(k).cast())),
                    zero,
                ),
                top,
            );
            v128_store64_lane::<0>(pack_low16(v, v), dp.add(k).cast());
        }
    }
    true
}

#[inline(always)]
fn transpose_4x8(r: [v128; 4]) -> [v128; 4] {
    let t0 = u16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(r[0], r[1]);
    let t1 = u16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(r[0], r[1]);
    let t2 = u16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(r[2], r[3]);
    let t3 = u16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(r[2], r[3]);
    [
        u32x4_shuffle::<0, 4, 2, 6>(t0, t2),
        u32x4_shuffle::<0, 4, 2, 6>(t1, t3),
        u32x4_shuffle::<1, 5, 3, 7>(t0, t2),
        u32x4_shuffle::<1, 5, 3, 7>(t1, t3),
    ]
}

#[inline(always)]
fn untranspose_4x8(u: [v128; 4]) -> [v128; 4] {
    let t0 = u32x4_shuffle::<0, 4, 2, 6>(u[0], u[2]);
    let t2 = u32x4_shuffle::<1, 5, 3, 7>(u[0], u[2]);
    let t1 = u32x4_shuffle::<0, 4, 2, 6>(u[1], u[3]);
    let t3 = u32x4_shuffle::<1, 5, 3, 7>(u[1], u[3]);
    [
        u16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(t0, t1),
        u16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(t0, t1),
        u16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(t2, t3),
        u16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(t2, t3),
    ]
}

#[inline(always)]
fn luma_strong(v: [v128; 8], tc: i32) -> [v128; 8] {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
    let tc2 = i32x4_splat(2 * tc);
    let near = |x: v128, p: v128| i32x4_max(i32x4_min(x, i32x4_add(p, tc2)), i32x4_sub(p, tc2));
    let sum = |terms: &[v128]| terms.iter().fold(i32x4_splat(0), |a, &t| i32x4_add(a, t));
    let (four, two) = (i32x4_splat(4), i32x4_splat(2));
    let p0n = i32x4_shr(sum(&[p2, p1, p1, p0, p0, q0, q0, q1, four]), 3);
    let p1n = i32x4_shr(sum(&[p2, p1, p0, q0, two]), 2);
    let p2n = i32x4_shr(sum(&[p3, p3, p2, p2, p2, p1, p0, q0, four]), 3);
    let q0n = i32x4_shr(sum(&[p1, p0, p0, q0, q0, q1, q1, q2, four]), 3);
    let q1n = i32x4_shr(sum(&[p0, q0, q1, q2, two]), 2);
    let q2n = i32x4_shr(sum(&[p0, q0, q1, q2, q2, q2, q3, q3, four]), 3);
    [
        p3,
        near(p2n, p2),
        near(p1n, p1),
        near(p0n, p0),
        near(q0n, q0),
        near(q1n, q1),
        near(q2n, q2),
        q3,
    ]
}

#[inline(always)]
fn luma_weak(v: [v128; 8], (dep, deq): (u8, u8), tc: i32, max: i32) -> [v128; 8] {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = v;
    let clamp =
        |x: v128, lo: i32, hi: i32| i32x4_max(i32x4_min(x, i32x4_splat(hi)), i32x4_splat(lo));
    let one = i32x4_splat(1);
    let delta = i32x4_shr(
        i32x4_add(
            i32x4_sub(
                i32x4_mul(i32x4_sub(q0, p0), i32x4_splat(9)),
                i32x4_mul(i32x4_sub(q1, p1), i32x4_splat(3)),
            ),
            i32x4_splat(8),
        ),
        4,
    );
    let on = i32x4_lt(i32x4_abs(delta), i32x4_splat(tc * 10));
    let d = clamp(delta, -tc, tc);
    let p0n = clamp(i32x4_add(p0, d), 0, max);
    let q0n = clamp(i32x4_sub(q0, d), 0, max);
    let p1n = if dep == 1 {
        let mid = i32x4_shr(i32x4_add(i32x4_add(p2, p0), one), 1);
        let dp = i32x4_shr(i32x4_add(i32x4_sub(mid, p1), d), 1);
        clamp(i32x4_add(p1, clamp(dp, -(tc >> 1), tc >> 1)), 0, max)
    } else {
        p1
    };
    let q1n = if deq == 1 {
        let mid = i32x4_shr(i32x4_add(i32x4_add(q2, q0), one), 1);
        let dq = i32x4_shr(i32x4_sub(i32x4_sub(mid, q1), d), 1);
        clamp(i32x4_add(q1, clamp(dq, -(tc >> 1), tc >> 1)), 0, max)
    } else {
        q1
    };
    let pick = |new: v128, old: v128| v128_bitselect(new, old, on);
    [
        p3,
        p2,
        pick(p1n, p1),
        pick(p0n, p0),
        pick(q0n, q0),
        pick(q1n, q1),
        q2,
        q3,
    ]
}

pub(super) fn luma_edge(
    samples: &mut [u16],
    q00: usize,
    stride: usize,
    vertical: bool,
    (de, dep, deq): (u8, u8, u8),
    tc: i32,
    max: i32,
) -> bool {
    if !(1..=2).contains(&de) || !(0..=0xffff).contains(&max) || !(0..=1 << 24).contains(&tc) {
        return false;
    }
    let first = if vertical {
        q00.checked_sub(4)
    } else {
        stride.checked_mul(4).and_then(|up| q00.checked_sub(up))
    };
    let last = stride
        .checked_mul(3)
        .and_then(|down| q00.checked_add(down))
        .and_then(|at| at.checked_add(3));
    let (Some(first), Some(last)) = (first, last) else {
        return false;
    };
    if last >= samples.len() {
        return false;
    }
    let base = samples.as_mut_ptr();
    unsafe {
        let v: [v128; 8] = if vertical {
            let u = transpose_4x8(core::array::from_fn(|k| {
                v128_load(base.add(first + k * stride).cast())
            }));
            [
                u32x4_extend_low_u16x8(u[0]),
                u32x4_extend_low_u16x8(u[1]),
                u32x4_extend_low_u16x8(u[2]),
                u32x4_extend_low_u16x8(u[3]),
                u32x4_extend_high_u16x8(u[0]),
                u32x4_extend_high_u16x8(u[1]),
                u32x4_extend_high_u16x8(u[2]),
                u32x4_extend_high_u16x8(u[3]),
            ]
        } else {
            core::array::from_fn(|j| {
                u32x4_extend_low_u16x8(v128_load64_zero(base.add(first + j * stride).cast()))
            })
        };
        let out = if de == 2 {
            luma_strong(v, tc)
        } else {
            luma_weak(v, (dep, deq), tc, max)
        };
        if vertical {
            let rows = untranspose_4x8(core::array::from_fn(|j| pack_low16(out[j], out[j + 4])));
            for (k, &row) in rows.iter().enumerate() {
                v128_store(base.add(first + k * stride).cast(), row);
            }
        } else {
            for (j, &row) in out.iter().enumerate() {
                v128_store64_lane::<0>(pack_low16(row, row), base.add(first + j * stride).cast());
            }
        }
    }
    true
}
