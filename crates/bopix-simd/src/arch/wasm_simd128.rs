//! WebAssembly SIMD128 slice microkernels (4x`f32` / 2x`f64` lanes).
//!
//! Compiled only when the `simd128` target feature is enabled; without it
//! the dispatcher selects the scalar tier. All loads/stores are unaligned
//! (`v128_load` / `v128_store`). Baseline `simd128` has no FMA instruction,
//! so `fma` evaluates the correctly rounded scalar `mul_add`. `min`/`max`
//! repair NaN and signed-zero cases with mask/blend fixups to match
//! [`super::scalar`] bit-for-bit. Transcendental kernels share the
//! fast-path domains and per-lane scalar fallback (Payne-Hanek included)
//! of the other tiers.

#![allow(
    clippy::approx_constant,
    clippy::cast_ptr_alignment,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]
#![allow(unused_unsafe)]

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::*;

/// `1 / ln(2)` as `f32`.
const INV_LN2_F32: f32 = 1.4426950216293335;
/// `ln(2)` high limb as `f32`.
const LN2_HI_F32: f32 = 0.693145751953125;
/// `ln(2)` low limb as `f32`.
const LN2_LO_F32: f32 = 1.428606765330187e-06;
/// `ln(2)` as `f32`.
const LN2_F32: f32 = 0.6931471824645996;
/// `exp(r)` Taylor coefficients `1/k!` for `k = 0..=7`.
const EXP_TAYLOR_F32: [f32; 8] = [
    1.0,
    1.0,
    0.5,
    0.1666666716337204,
    0.0416666679084301,
    0.008333333767950535,
    0.0013888889225199819,
    0.00019841270113829523,
];
/// `log(1+t)` atanh-series coefficients `1/(2k+1)` for `k = 0..=6`.
const LOG_SER_F32: [f32; 7] = [
    1.0,
    0.3333333432674408,
    0.20000000298023224,
    0.1428571492433548,
    0.1111111119389534,
    0.09090909361839294,
    0.07692307978868484,
];
/// `sin(r)/r` Taylor coefficients in `z = r*r`, `k = 0..=5`.
const SIN_TAYLOR_F32: [f32; 6] = [
    1.0,
    -0.1666666716337204,
    0.008333333767950535,
    -0.00019841270113829523,
    2.7557318844628753e-06,
    -2.5052107943679403e-08,
];
/// `cos(r)` Taylor coefficients in `z = r*r`, `k = 0..=5`.
const COS_TAYLOR_F32: [f32; 6] = [
    1.0,
    -0.5,
    0.0416666679084301,
    -0.0013888889225199819,
    2.4801587642286904e-05,
    -2.755731998149713e-07,
];
/// `2/pi` as `f32`.
const TWO_OVER_PI_F32: f32 = 0.6366197466850281;
/// `sqrt(2)` as `f32`.
const SQRT2_F32: f32 = 1.4142135381698608;
/// `1 / ln(2)` as `f64`.
const INV_LN2_F64: f64 = 1.4426950408889634;
/// `ln(2)` high Cody-Waite limb as `f64`.
const LN2_HI_F64: f64 = 0.693147180369123816490;
/// `ln(2)` middle limb as `f64`.
const LN2_LO_F64: f64 = 1.90821492927058770002e-10;
/// `ln(2)` trailing limb as `f64`.
const LN2_LO2_F64: f64 = 1.733514561765680755e-22;
/// `log(1+t)` atanh-series coefficients `1/(2k+1)` for `k = 0..=11`.
const LOG_SER_F64: [f64; 12] = [
    1.0,
    0.3333333333333333,
    0.2,
    0.14285714285714285,
    0.1111111111111111,
    0.09090909090909091,
    0.07692307692307693,
    0.06666666666666667,
    0.058823529411764705,
    0.05263157894736842,
    0.047619047619047616,
    0.043478260869565216,
];

/// Returns `true` when the `f32` exp fast path is valid for `x`.
#[inline]
#[must_use]
const fn exp_f32_fast(x: f32) -> bool {
    x.is_finite() && x >= -87.0 && x <= 87.0
}

/// Returns `true` when the `f64` exp fast path is valid for `x`.
#[inline]
#[must_use]
const fn exp_f64_fast(x: f64) -> bool {
    // Upper cap stays strictly below 1023.5 * ln(2) so round(x / ln(2)) <= 1023
    // and the exponent bias shift produces a finite power of two.
    x.is_finite() && x >= -700.0 && x <= 709.0
}

/// Returns `true` when the `f32` log fast path is valid for `x`.
#[inline]
#[must_use]
const fn log_f32_fast(x: f32) -> bool {
    // The e = 0, x in [1, 1.5) window has the largest relative rounding error in the
    // polynomial path (measured up to 3 ULP vs the accurate scalar kernel); route it to
    // the scalar fallback to keep every lane <= 2 ULP.
    x.is_finite() && x > 0.0 && ((x.to_bits() >> 23) & 0xff) != 0 && !(x >= 1.0 && x < 1.5)
}

/// Returns `true` when the `f64` log fast path is valid for `x`.
#[inline]
#[must_use]
const fn log_f64_fast(x: f64) -> bool {
    // Same cancellation-prone window as f32: fall back to the accurate scalar lane.
    x.is_finite() && x > 0.0 && ((x.to_bits() >> 52) & 0x7ff) != 0 && !(x >= 1.0 && x < 1.5)
}

/// Returns `true` when the `f64` trig fast path is valid for `x`.
#[inline]
#[must_use]
const fn trig_f64_fast(x: f64) -> bool {
    x.is_finite() && x != 0.0 && x >= -823543.0 && x <= 823543.0
}

/// Returns `true` when the `f32` trig fast path is valid for `x`.
#[inline]
#[must_use]
const fn trig_f32_fast(x: f32) -> bool {
    x.is_finite() && x != 0.0 && x >= -3211.0 && x <= 3211.0
}

/// Degree-7 Taylor polynomial for `exp(r)` (`f32x4`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn exp_poly_f32(r: v128) -> v128 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(EXP_TAYLOR_F32[7]) };
    let mut k = 6usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(acc, r) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(EXP_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `log(1+t)` atanh series `P(z)` for `f32x4`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn log_poly_f32(z: v128) -> v128 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(LOG_SER_F32[6]) };
    let mut k = 5usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(acc, z) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(LOG_SER_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `sin(r)/r` Taylor polynomial in `z` for `f32x4`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn sin_poly_f32(z: v128) -> v128 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(SIN_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(acc, z) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(SIN_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `cos(r)` Taylor polynomial in `z` for `f32x4`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn cos_poly_f32(z: v128) -> v128 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(COS_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(acc, z) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(COS_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// IEEE `min` fixup for `f32x4` (mask/blend NaN and signed-zero repair).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn min_f32_fix(a: v128, b: v128) -> v128 {
    // SAFETY: `simd128` is statically enabled for this module.
    let r0 = unsafe { f32x4_min(a, b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_a = unsafe { f32x4_ne(a, a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_b = unsafe { f32x4_ne(b, b) };
    // Match `scalar::min_f32_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: `simd128` is statically enabled for this module.
    let not_un_a = unsafe { v128_not(un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let fix_a = unsafe { v128_and(un_b, not_un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r1 = unsafe { v128_bitselect(b, r0, un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r2 = unsafe { v128_bitselect(a, r1, fix_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero = unsafe { f32x4_splat(0.0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let a_eq0 = unsafe { f32x4_eq(a, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let b_eq0 = unsafe { f32x4_eq(b, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let eq0 = unsafe { v128_and(a_eq0, b_eq0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let signmask = unsafe { i32x4_splat(i32::MIN) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero_i = unsafe { i32x4_splat(0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let or_ab = unsafe { v128_or(a, b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let any_sign = unsafe { v128_and(or_ab, signmask) };
    // SAFETY: `simd128` is statically enabled for this module.
    let sign_any = unsafe { i32x4_ne(any_sign, zero_i) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zmask = unsafe { v128_and(eq0, sign_any) };
    // SAFETY: `simd128` is statically enabled for this module.
    let neg_zero = unsafe { f32x4_splat(-0.0) };
    // SAFETY: `simd128` is statically enabled for this module.
    unsafe { v128_bitselect(neg_zero, r2, zmask) }
}

/// IEEE `max` fixup for `f32x4`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn max_f32_fix(a: v128, b: v128) -> v128 {
    // SAFETY: `simd128` is statically enabled for this module.
    let r0 = unsafe { f32x4_max(a, b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_a = unsafe { f32x4_ne(a, a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_b = unsafe { f32x4_ne(b, b) };
    // Match `scalar::max_f32_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: `simd128` is statically enabled for this module.
    let not_un_a = unsafe { v128_not(un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let fix_a = unsafe { v128_and(un_b, not_un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r1 = unsafe { v128_bitselect(b, r0, un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r2 = unsafe { v128_bitselect(a, r1, fix_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero = unsafe { f32x4_splat(0.0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let a_eq0 = unsafe { f32x4_eq(a, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let b_eq0 = unsafe { f32x4_eq(b, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let eq0 = unsafe { v128_and(a_eq0, b_eq0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let signmask = unsafe { i32x4_splat(i32::MIN) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero_i = unsafe { i32x4_splat(0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let sa = unsafe { v128_and(a, signmask) };
    // SAFETY: `simd128` is statically enabled for this module.
    let sb = unsafe { v128_and(b, signmask) };
    // SAFETY: `simd128` is statically enabled for this module.
    let neg_a = unsafe { i32x4_ne(sa, zero_i) };
    // SAFETY: `simd128` is statically enabled for this module.
    let neg_b = unsafe { i32x4_ne(sb, zero_i) };
    // SAFETY: `simd128` is statically enabled for this module.
    let both_neg = unsafe { v128_and(neg_a, neg_b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let not_both_neg = unsafe { v128_not(both_neg) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zmask = unsafe { v128_and(eq0, not_both_neg) };
    // SAFETY: `simd128` is statically enabled for this module.
    unsafe { v128_bitselect(zero, r2, zmask) }
}

/// IEEE `min` fixup for `f64x2`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn min_f64_fix(a: v128, b: v128) -> v128 {
    // SAFETY: `simd128` is statically enabled for this module.
    let r0 = unsafe { f64x2_min(a, b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_a = unsafe { f64x2_ne(a, a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_b = unsafe { f64x2_ne(b, b) };
    // Match `scalar::min_f64_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: `simd128` is statically enabled for this module.
    let not_un_a = unsafe { v128_not(un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let fix_a = unsafe { v128_and(un_b, not_un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r1 = unsafe { v128_bitselect(b, r0, un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r2 = unsafe { v128_bitselect(a, r1, fix_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero = unsafe { f64x2_splat(0.0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let a_eq0 = unsafe { f64x2_eq(a, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let b_eq0 = unsafe { f64x2_eq(b, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let eq0 = unsafe { v128_and(a_eq0, b_eq0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let signmask = unsafe { i64x2_splat(i64::MIN) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero_i = unsafe { i64x2_splat(0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let or_ab = unsafe { v128_or(a, b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let any_sign = unsafe { v128_and(or_ab, signmask) };
    // SAFETY: `simd128` is statically enabled for this module.
    let sign_any = unsafe { i64x2_ne(any_sign, zero_i) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zmask = unsafe { v128_and(eq0, sign_any) };
    // SAFETY: `simd128` is statically enabled for this module.
    let neg_zero = unsafe { f64x2_splat(-0.0) };
    // SAFETY: `simd128` is statically enabled for this module.
    unsafe { v128_bitselect(neg_zero, r2, zmask) }
}

/// IEEE `max` fixup for `f64x2`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn max_f64_fix(a: v128, b: v128) -> v128 {
    // SAFETY: `simd128` is statically enabled for this module.
    let r0 = unsafe { f64x2_max(a, b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_a = unsafe { f64x2_ne(a, a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let un_b = unsafe { f64x2_ne(b, b) };
    // Match `scalar::max_f64_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: `simd128` is statically enabled for this module.
    let not_un_a = unsafe { v128_not(un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let fix_a = unsafe { v128_and(un_b, not_un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r1 = unsafe { v128_bitselect(b, r0, un_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let r2 = unsafe { v128_bitselect(a, r1, fix_a) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero = unsafe { f64x2_splat(0.0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let a_eq0 = unsafe { f64x2_eq(a, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let b_eq0 = unsafe { f64x2_eq(b, zero) };
    // SAFETY: `simd128` is statically enabled for this module.
    let eq0 = unsafe { v128_and(a_eq0, b_eq0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let signmask = unsafe { i64x2_splat(i64::MIN) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zero_i = unsafe { i64x2_splat(0) };
    // SAFETY: `simd128` is statically enabled for this module.
    let sa = unsafe { v128_and(a, signmask) };
    // SAFETY: `simd128` is statically enabled for this module.
    let sb = unsafe { v128_and(b, signmask) };
    // SAFETY: `simd128` is statically enabled for this module.
    let neg_a = unsafe { i64x2_ne(sa, zero_i) };
    // SAFETY: `simd128` is statically enabled for this module.
    let neg_b = unsafe { i64x2_ne(sb, zero_i) };
    // SAFETY: `simd128` is statically enabled for this module.
    let both_neg = unsafe { v128_and(neg_a, neg_b) };
    // SAFETY: `simd128` is statically enabled for this module.
    let not_both_neg = unsafe { v128_not(both_neg) };
    // SAFETY: `simd128` is statically enabled for this module.
    let zmask = unsafe { v128_and(eq0, not_both_neg) };
    // SAFETY: `simd128` is statically enabled for this module.
    unsafe { v128_bitselect(zero, r2, zmask) }
}

/// Adds two `f32` slices elementwise (Wasm128, unaligned-safe).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn add_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f32` slices elementwise (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sub_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f32` slices elementwise (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn mul_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f32` slices elementwise (IEEE 754, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_div(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f32` slices (Wasm128 plus
/// NaN/signed-zero fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn min_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f32_fix(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::min_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f32` slices (Wasm128 plus
/// fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn max_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f32_fix(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::max_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Adds two `f64` slices elementwise (Wasm128, 2 lanes per vector).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn add_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f64` slices elementwise (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sub_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f64` slices elementwise (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn mul_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f64` slices elementwise (IEEE 754, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_div(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f64` slices (Wasm128 plus
/// NaN/signed-zero fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn min_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f64_fix(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::min_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f64` slices (Wasm128 plus
/// fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn max_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f64_fix(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::max_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f32` slice (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn abs_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { v128_load(sp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_abs(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::abs_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f32` slice (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn neg_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { v128_load(sp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_neg(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::neg_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f32` slice (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { v128_load(sp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sqrt(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f32(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f64` slice (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn abs_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { v128_load(sp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_abs(sv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::abs_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f64` slice (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn neg_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { v128_load(sp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_neg(sv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::neg_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f64` slice (Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { v128_load(sp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sqrt(sv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f64(src[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f32` slices. Baseline `simd128` has no FMA
/// instruction, so this evaluates the correctly rounded scalar `mul_add`
/// (single rounding, bit-identical to hardware FMA tiers).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn fma_f32_slice(lhs: &[f32], rhs: &[f32], addend: &[f32], dst: &mut [f32]) {
    for i in 0..dst.len() {
        dst[i] = super::scalar::fma_f32_elem(lhs[i], rhs[i], addend[i]);
    }
}

/// Computes `a * b + c` for `f64` slices via the scalar `mul_add` fallback
/// (no FMA instruction in baseline `simd128`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn fma_f64_slice(lhs: &[f64], rhs: &[f64], addend: &[f64], dst: &mut [f64]) {
    for i in 0..dst.len() {
        dst[i] = super::scalar::fma_f64_elem(lhs[i], rhs[i], addend[i]);
    }
}

/// Adds two `i32` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn add_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_add(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i32` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sub_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_sub(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i32` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn mul_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_mul(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `i32` slices (Wasm128 signed min).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn min_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_min(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i32` slices (Wasm128 signed max).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn max_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_max(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `u32` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn add_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u32x4_add(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `u32` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sub_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u32x4_sub(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `u32` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn mul_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u32x4_mul(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `u32` slices (Wasm128 unsigned min).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn min_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u32x4_min(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u32` slices (Wasm128 unsigned max).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn max_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u32x4_max(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `i64` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn add_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_add(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i64` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sub_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_sub(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i64` slices elementwise (wrapping, Wasm128 `i64x2.mul`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn mul_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_mul(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `i64` slices (signed compare +
/// bitselect; baseline `simd128` has no `i64x2.min`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn min_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(lv, rv, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_lt(lv, rv) }) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i64` slices (signed compare +
/// bitselect).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn max_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(rv, lv, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_lt(lv, rv) }) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `u64` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn add_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u64x2_add(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `u64` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sub_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u64x2_sub(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `u64` slices elementwise (wrapping, Wasm128).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn mul_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { u64x2_mul(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `u64` slices (sign-bit bias +
/// signed compare/bitselect; no unsigned 64-bit compare in `simd128`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn min_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let bias = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(i64::MIN) };
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let ba = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_xor(lv, bias) };
        let bb = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_xor(rv, bias) };
        let br = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(ba, bb, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_lt(ba, bb) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_xor(br, bias) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u64` slices (sign-bit bias +
/// signed compare/bitselect).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn max_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let bias = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(i64::MIN) };
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { v128_load(lp.cast::<v128>()) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { v128_load(rp.cast::<v128>()) };
        let ba = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_xor(lv, bias) };
        let bb = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_xor(rv, bias) };
        let br = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(bb, ba, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_lt(ba, bb) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_xor(br, bias) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Computes `exp` for an `f32` slice (Wasm128 fast path on `[-87, 87]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn exp_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_nearest(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(INV_LN2_F32) }) }) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_trunc_sat_f32x4(kf) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(LN2_HI_F32) }) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(LN2_LO_F32) }) },
        ) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { exp_poly_f32(r) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_shl(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_add(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(127) }) }, 23) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(p, scale) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 4 {
            if !exp_f32_fast(src[j]) {
                dst[j] = crate::transcendental::exp_f32(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::exp_f32(src[i]);
        i += 1;
    }
}

/// Computes `exp` for an `f64` slice (Wasm128 fast path on `[-700, 709]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn exp_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_nearest(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(INV_LN2_F64) }) }) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_trunc_sat_f64x2_zero(kf) };
        let ki64 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_extend_low_i32x4(ki32) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LN2_HI_F64) }) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LN2_LO_F64) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LN2_LO2_F64) }) },
        ) };
        let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::EXP_COEFF[12]) };
        let mut k = 11usize;
        loop {
            acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(acc, r) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::EXP_COEFF[k]) }) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_shl(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_add(ki64, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(1023) }) }, 52) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(acc, scale) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 2 {
            if !exp_f64_fast(src[j]) {
                dst[j] = crate::transcendental::exp_f64(src[j]);
            }
            j += 1;
        }
        i += 2;
    }
    while i < n {
        dst[i] = crate::transcendental::exp_f64(src[i]);
        i += 1;
    }
}

/// Computes `ln` for an `f32` slice (Wasm128 fast path for positive normals).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn log_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let e = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_sub(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_shr(x, 23) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(127) }) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_or(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(0x007f_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(0x3f80_0000) },
        ) };
        let mut m = mant_bits;
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_gt(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(SQRT2_F32) }) };
        let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_add(e, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(1) }) }) };
        let factor = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(0.5) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(1.0) }, over) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(m, factor) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_div(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(s, s) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { log_poly_f32(z) };
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_convert_i32x4(e_adj) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(2.0) }, s) }, p) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(LN2_F32) }) },
        ) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 4 {
            if !log_f32_fast(src[j]) {
                dst[j] = crate::transcendental::log_f32(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::log_f32(src[i]);
        i += 1;
    }
}

/// Computes `ln` for an `f64` slice (Wasm128 fast path for positive normals;
/// the biased exponent is gathered from the odd 32-bit lanes via a byte
/// shuffle because baseline `simd128` has no epi64-to-f64 convert).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn log_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let e_odd = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_shr(x, 20) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(0x7ff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(1023) },
        ) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_or(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(0x000f_ffff_ffff_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(0x3ff0_0000_0000_0000) },
        ) };
        let mut m = mant_bits;
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_gt(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(core::f64::consts::SQRT_2) }) };
        let e_odd_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_add(e_odd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(1) }) }) };
        let e32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i8x16_shuffle::<4, 5, 6, 7, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0>(
            e_odd_adj, e_odd_adj,
        ) };
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_convert_low_i32x4(e32) };
        let factor = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(0.5) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(1.0) }, over) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(m, factor) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_div(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(s, s) };
        let mut p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LOG_SER_F64[11]) };
        let mut k = 10usize;
        loop {
            p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(p, z) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LOG_SER_F64[k]) }) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(2.0) }, s) }, p) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LN2_HI_F64) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(LN2_LO_F64) }) },
        ) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 2 {
            if !log_f64_fast(src[j]) {
                dst[j] = crate::transcendental::log_f64(src[j]);
            }
            j += 1;
        }
        i += 2;
    }
    while i < n {
        dst[i] = crate::transcendental::log_f64(src[i]);
        i += 1;
    }
}

/// `sin`/`cos` quadrant selection for `f32x4` (Wasm128).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn sin_cos_select_f32(r: v128, q: v128, want_cos: bool) -> v128 {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(r, r) };
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_poly_f32(z) }) };
    let c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { cos_poly_f32(z) };
    let (v0, v1, v2, v3) = if want_cos {
        (
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f32x4_neg(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f32x4_neg(c) },
            s,
        )
    } else {
        (
            s,
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f32x4_neg(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f32x4_neg(c) },
        )
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(v1, res, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_eq(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(1) }) }) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(v2, res, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_eq(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(2) }) }) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(v3, res, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_eq(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(3) }) }) };
    res
}

/// Computes `sin` for an `f32` slice (Wasm128 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sin_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_nearest(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(TWO_OVER_PI_F32) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
                    x,
                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(crate::coeffs::PI_OVER_2_F32_HI) }) },
                ) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(crate::coeffs::PI_OVER_2_F32_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(crate::coeffs::PI_OVER_2_F32_LOW) }) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_trunc_sat_f32x4(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, false) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 4 {
            if !trig_f32_fast(src[j]) || dst[j].abs() < 0.25 {
                // Near-zero results lose relative precision in the f32 polynomial;
                // repair those lanes with the accurate scalar reduction.
                dst[j] = crate::transcendental::sin_f32(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::sin_f32(src[i]);
        i += 1;
    }
}

/// Computes `cos` for an `f32` slice (Wasm128 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn cos_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_nearest(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(TWO_OVER_PI_F32) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_sub(
                    x,
                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(crate::coeffs::PI_OVER_2_F32_HI) }) },
                ) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(crate::coeffs::PI_OVER_2_F32_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(crate::coeffs::PI_OVER_2_F32_LOW) }) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_trunc_sat_f32x4(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_splat(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, true) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 4 {
            if !trig_f32_fast(src[j]) || dst[j].abs() < 0.25 {
                // Near-zero results lose relative precision in the f32 polynomial;
                // repair those lanes with the accurate scalar reduction.
                dst[j] = crate::transcendental::cos_f32(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::cos_f32(src[i]);
        i += 1;
    }
}

/// `sin`/`cos` quadrant selection for `f64x2` (Wasm128).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
#[target_feature(enable = "simd128")]
unsafe fn sin_cos_select_f64(r: v128, q: v128, want_cos: bool) -> v128 {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(r, r) };
    let mut sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::SIN_KERNEL[7]) };
    let mut k = 6usize;
    loop {
        sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(sp, z) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::SIN_KERNEL[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(r, sp) };
    let mut c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::COS_KERNEL[8]) };
    let mut k2 = 7usize;
    loop {
        c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(c, z) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::COS_KERNEL[k2]) }) };
        if k2 == 0 {
            break;
        }
        k2 -= 1;
    }
    let (v0, v1, v2, v3) = if want_cos {
        (
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f64x2_neg(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f64x2_neg(c) },
            s,
        )
    } else {
        (
            s,
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f64x2_neg(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { f64x2_neg(c) },
        )
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(v1, res, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_eq(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(1) }) }) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(v2, res, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_eq(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(2) }) }) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_bitselect(v3, res, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_eq(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(3) }) }) };
    res
}

/// Computes `sin` for an `f64` slice (Wasm128 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn sin_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_nearest(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(core::f64::consts::FRAC_2_PI) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::PI_OVER_2_HI) }) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::PI_OVER_2_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::PI_OVER_2_LOW) }) },
        ) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_trunc_sat_f64x2_zero(kf) };
        let ki64 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_extend_low_i32x4(ki32) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(ki64, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, q, false) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 2 {
            if !trig_f64_fast(src[j]) {
                dst[j] = crate::transcendental::sin_f64(src[j]);
            }
            j += 1;
        }
        i += 2;
    }
    while i < n {
        dst[i] = crate::transcendental::sin_f64(src[i]);
        i += 1;
    }
}

/// Computes `cos` for an `f64` slice (Wasm128 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub unsafe fn cos_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { v128_load(sp.cast::<v128>()) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_nearest(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(core::f64::consts::FRAC_2_PI) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_sub(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::PI_OVER_2_HI) }) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::PI_OVER_2_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_mul(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(crate::coeffs::PI_OVER_2_LOW) }) },
        ) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i32x4_trunc_sat_f64x2_zero(kf) };
        let ki64 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_extend_low_i32x4(ki32) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { v128_and(ki64, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { i64x2_splat(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, q, true) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { v128_store(dp.cast::<v128>(), res) };
        let mut j = i;
        while j < i + 2 {
            if !trig_f64_fast(src[j]) {
                dst[j] = crate::transcendental::cos_f64(src[j]);
            }
            j += 1;
        }
        i += 2;
    }
    while i < n {
        dst[i] = crate::transcendental::cos_f64(src[i]);
        i += 1;
    }
}

/// Canonical 8-lane block sum for `f32` (two 4-lane vectors = 8 lanes).
///
/// # Safety
///
/// The caller must guarantee `src.len() <= BASE` on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[must_use]
pub unsafe fn sum_f32_block(src: &[f32]) -> f32 {
    let n = src.len();
    let mut acc0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(0.0) };
    let mut acc1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_splat(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p0 = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v0 = unsafe { v128_load(p0.cast::<v128>()) };
        // SAFETY: `i + 8 <= n`, so `i + 4` is in bounds for a 4-element read.
        let p1 = unsafe { src.as_ptr().add(i + 4) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v1 = unsafe { v128_load(p1.cast::<v128>()) };
        acc0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(acc0, v0) };
        acc1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f32x4_add(acc1, v1) };
        i += 8;
    }
    let mut acc = [0.0f32; 8];
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { v128_store(acc.as_mut_ptr().cast::<v128>(), acc0) };
    // SAFETY: `acc.as_mut_ptr().add(4)` is within the 8-element stack array.
    let hi_ptr = unsafe { acc.as_mut_ptr().add(4) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { v128_store(hi_ptr.cast::<v128>(), acc1) };
    while i < n {
        acc[i & 7] += src[i];
        i += 1;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}

/// Canonical 8-lane block sum for `f64` (four 2-lane vectors = 8 lanes).
///
/// # Safety
///
/// The caller must guarantee `src.len() <= BASE` on a `simd128` build.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[must_use]
pub unsafe fn sum_f64_block(src: &[f64]) -> f64 {
    let n = src.len();
    let mut a0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(0.0) };
    let mut a1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(0.0) };
    let mut a2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(0.0) };
    let mut a3 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_splat(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p0 = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v0 = unsafe { v128_load(p0.cast::<v128>()) };
        // SAFETY: `i + 8 <= n`, so `i + 2` is in bounds for a 2-element read.
        let p1 = unsafe { src.as_ptr().add(i + 2) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v1 = unsafe { v128_load(p1.cast::<v128>()) };
        // SAFETY: `i + 8 <= n`, so `i + 4` is in bounds for a 2-element read.
        let p2 = unsafe { src.as_ptr().add(i + 4) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v2 = unsafe { v128_load(p2.cast::<v128>()) };
        // SAFETY: `i + 8 <= n`, so `i + 6` is in bounds for a 2-element read.
        let p3 = unsafe { src.as_ptr().add(i + 6) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v3 = unsafe { v128_load(p3.cast::<v128>()) };
        a0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(a0, v0) };
        a1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(a1, v1) };
        a2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(a2, v2) };
        a3 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { f64x2_add(a3, v3) };
        i += 8;
    }
    let mut acc = [0.0f64; 8];
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { v128_store(acc.as_mut_ptr().cast::<v128>(), a0) };
    // SAFETY: `acc.as_mut_ptr().add(2)` is within the 8-element stack array.
    let q1 = unsafe { acc.as_mut_ptr().add(2) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { v128_store(q1.cast::<v128>(), a1) };
    // SAFETY: `acc.as_mut_ptr().add(4)` is within the 8-element stack array.
    let q2 = unsafe { acc.as_mut_ptr().add(4) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { v128_store(q2.cast::<v128>(), a2) };
    // SAFETY: `acc.as_mut_ptr().add(6)` is within the 8-element stack array.
    let q3 = unsafe { acc.as_mut_ptr().add(6) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { v128_store(q3.cast::<v128>(), a3) };
    while i < n {
        acc[i & 7] += src[i];
        i += 1;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}
