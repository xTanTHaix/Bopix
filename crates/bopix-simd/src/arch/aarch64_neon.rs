//! `AArch64` NEON slice microkernels (4x`f32` / 2x`f64` lanes per vector).
//!
//! NEON is part of the `AArch64` baseline, so correctness depends only on
//! slice bounds. All loads/stores are unaligned (`vld1q_*` / `vst1q_*`).
//! `min`/`max` repair NaN operand-order and signed-zero cases with bit
//! compares so results match [`super::scalar`] exactly. Packed 64-bit
//! integer multiply does not exist in NEON (no `vmulq_*64`), so `i64`/`u64`
//! multiply uses the scalar wrapping loop. Transcendental kernels share
//! the fast-path domains and per-lane scalar fallback of the x86 modules.

#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]
#![allow(unused_unsafe)]

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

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

/// Degree-7 Taylor polynomial for `exp(r)` (`f32x4`, FMA Horner).
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn exp_poly_f32(r: float32x4_t) -> float32x4_t {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(EXP_TAYLOR_F32[7]) };
    let mut k = 6usize;
    loop {
        // SAFETY: NEON is baseline on AArch64.
        let coeff = unsafe { vdupq_n_f32(EXP_TAYLOR_F32[k]) };
        // SAFETY: NEON `vfmaq_f32(a, b, c)` computes `a + b * c`, giving `coeff + acc * r`.
        acc = unsafe { vfmaq_f32(coeff, acc, r) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `log(1+t)` atanh series `P(z)` for `f32x4`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn log_poly_f32(z: float32x4_t) -> float32x4_t {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(LOG_SER_F32[6]) };
    let mut k = 5usize;
    loop {
        // SAFETY: NEON is baseline on AArch64.
        let coeff = unsafe { vdupq_n_f32(LOG_SER_F32[k]) };
        // SAFETY: NEON `vfmaq_f32(a, b, c)` computes `a + b * c`, giving `coeff + acc * z`.
        acc = unsafe { vfmaq_f32(coeff, acc, z) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `sin(r)/r` Taylor polynomial in `z` for `f32x4`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn sin_poly_f32(z: float32x4_t) -> float32x4_t {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(SIN_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        // SAFETY: NEON is baseline on AArch64.
        let coeff = unsafe { vdupq_n_f32(SIN_TAYLOR_F32[k]) };
        // SAFETY: NEON `vfmaq_f32(a, b, c)` computes `a + b * c`, giving `coeff + acc * z`.
        acc = unsafe { vfmaq_f32(coeff, acc, z) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `cos(r)` Taylor polynomial in `z` for `f32x4`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn cos_poly_f32(z: float32x4_t) -> float32x4_t {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(COS_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        // SAFETY: NEON is baseline on AArch64.
        let coeff = unsafe { vdupq_n_f32(COS_TAYLOR_F32[k]) };
        // SAFETY: NEON `vfmaq_f32(a, b, c)` computes `a + b * c`, giving `coeff + acc * z`.
        acc = unsafe { vfmaq_f32(coeff, acc, z) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// IEEE `min` fixup for `f32x4` (bit-compare NaN/signed-zero repair).
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn min_f32_fix(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is baseline on AArch64.
    let r0 = unsafe { vminq_f32(a, b) };
    // SAFETY: NEON is baseline on AArch64.
    let abits = unsafe { vreinterpretq_u32_f32(a) };
    // SAFETY: NEON is baseline on AArch64.
    let bbits = unsafe { vreinterpretq_u32_f32(b) };
    // SAFETY: NEON is baseline on AArch64.
    let abs_mask = unsafe { vdupq_n_u32(0x7fff_ffff) };
    // Strip the sign bit before comparing against +inf so negative values are not flagged as NaN.
    // SAFETY: NEON is baseline on AArch64.
    let aabs = unsafe { vandq_u32(abits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let babs = unsafe { vandq_u32(bbits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let inf_bits = unsafe { vdupq_n_u32(0x7f80_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let un_a = unsafe { vcgtq_u32(aabs, inf_bits) };
    // SAFETY: NEON is baseline on AArch64.
    let un_b = unsafe { vcgtq_u32(babs, inf_bits) };
    // Match `scalar::min_f32_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: NEON is baseline on AArch64.
    let not_un_a = unsafe { vmvnq_u32(un_a) };
    // SAFETY: NEON is baseline on AArch64.
    let fix_a = unsafe { vandq_u32(un_b, not_un_a) };
    // SAFETY: NEON is baseline on AArch64.
    let r1 = unsafe { vbslq_f32(un_a, b, r0) };
    // SAFETY: NEON is baseline on AArch64.
    let r2 = unsafe { vbslq_f32(fix_a, a, r1) };
    // SAFETY: NEON is baseline on AArch64.
    let zero = unsafe { vdupq_n_f32(0.0) };
    // SAFETY: NEON is baseline on AArch64.
    let a_eq0 = unsafe { vceqq_f32(a, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let b_eq0 = unsafe { vceqq_f32(b, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let eq0 = unsafe { vandq_u32(a_eq0, b_eq0) };
    // SAFETY: NEON is baseline on AArch64.
    let sign = unsafe { vdupq_n_u32(0x8000_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let or_ab = unsafe { vorrq_u32(abits, bbits) };
    // SAFETY: NEON is baseline on AArch64.
    let any_sign = unsafe { vandq_u32(or_ab, sign) };
    // SAFETY: NEON is baseline on AArch64.
    let zero_u = unsafe { vdupq_n_u32(0) };
    // SAFETY: NEON is baseline on AArch64.
    let sign_any = unsafe { vcgtq_u32(any_sign, zero_u) };
    // SAFETY: NEON is baseline on AArch64.
    let zmask = unsafe { vandq_u32(eq0, sign_any) };
    // SAFETY: NEON is baseline on AArch64.
    let neg_zero = unsafe { vdupq_n_f32(-0.0) };
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vbslq_f32(zmask, neg_zero, r2) }
}

/// IEEE `max` fixup for `f32x4`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn max_f32_fix(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is baseline on AArch64.
    let r0 = unsafe { vmaxq_f32(a, b) };
    // SAFETY: NEON is baseline on AArch64.
    let abits = unsafe { vreinterpretq_u32_f32(a) };
    // SAFETY: NEON is baseline on AArch64.
    let bbits = unsafe { vreinterpretq_u32_f32(b) };
    // SAFETY: NEON is baseline on AArch64.
    let abs_mask = unsafe { vdupq_n_u32(0x7fff_ffff) };
    // Strip the sign bit before comparing against +inf so negative values are not flagged as NaN.
    // SAFETY: NEON is baseline on AArch64.
    let aabs = unsafe { vandq_u32(abits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let babs = unsafe { vandq_u32(bbits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let inf_bits = unsafe { vdupq_n_u32(0x7f80_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let un_a = unsafe { vcgtq_u32(aabs, inf_bits) };
    // SAFETY: NEON is baseline on AArch64.
    let un_b = unsafe { vcgtq_u32(babs, inf_bits) };
    // Match `scalar::max_f32_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: NEON is baseline on AArch64.
    let not_un_a = unsafe { vmvnq_u32(un_a) };
    // SAFETY: NEON is baseline on AArch64.
    let fix_a = unsafe { vandq_u32(un_b, not_un_a) };
    // SAFETY: NEON is baseline on AArch64.
    let r1 = unsafe { vbslq_f32(un_a, b, r0) };
    // SAFETY: NEON is baseline on AArch64.
    let r2 = unsafe { vbslq_f32(fix_a, a, r1) };
    // SAFETY: NEON is baseline on AArch64.
    let zero = unsafe { vdupq_n_f32(0.0) };
    // SAFETY: NEON is baseline on AArch64.
    let a_eq0 = unsafe { vceqq_f32(a, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let b_eq0 = unsafe { vceqq_f32(b, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let eq0 = unsafe { vandq_u32(a_eq0, b_eq0) };
    // SAFETY: NEON is baseline on AArch64.
    let sign = unsafe { vdupq_n_u32(0x8000_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let zero_u = unsafe { vdupq_n_u32(0) };
    // SAFETY: NEON is baseline on AArch64.
    let sa = unsafe { vandq_u32(abits, sign) };
    // SAFETY: NEON is baseline on AArch64.
    let sb = unsafe { vandq_u32(bbits, sign) };
    // SAFETY: NEON is baseline on AArch64.
    let neg_a = unsafe { vcgtq_u32(sa, zero_u) };
    // SAFETY: NEON is baseline on AArch64.
    let neg_b = unsafe { vcgtq_u32(sb, zero_u) };
    // SAFETY: NEON is baseline on AArch64.
    let both_neg = unsafe { vandq_u32(neg_a, neg_b) };
    // SAFETY: NEON is baseline on AArch64.
    let not_both_neg = unsafe { vmvnq_u32(both_neg) };
    // SAFETY: NEON is baseline on AArch64.
    let zmask = unsafe { vandq_u32(eq0, not_both_neg) };
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vbslq_f32(zmask, zero, r2) }
}

/// IEEE `min` fixup for `f64x2`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn min_f64_fix(a: float64x2_t, b: float64x2_t) -> float64x2_t {
    // SAFETY: NEON is baseline on AArch64.
    let r0 = unsafe { vminq_f64(a, b) };
    // SAFETY: NEON is baseline on AArch64.
    let abits = unsafe { vreinterpretq_u64_f64(a) };
    // SAFETY: NEON is baseline on AArch64.
    let bbits = unsafe { vreinterpretq_u64_f64(b) };
    // SAFETY: NEON is baseline on AArch64.
    let abs_mask = unsafe { vdupq_n_u64(0x7fff_ffff_ffff_ffff) };
    // Strip the sign bit before comparing against +inf so negative values are not flagged as NaN.
    // SAFETY: NEON is baseline on AArch64.
    let aabs = unsafe { vandq_u64(abits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let babs = unsafe { vandq_u64(bbits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let inf_bits = unsafe { vdupq_n_u64(0x7ff0_0000_0000_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let un_a = unsafe { vcgtq_u64(aabs, inf_bits) };
    // SAFETY: NEON is baseline on AArch64.
    let un_b = unsafe { vcgtq_u64(babs, inf_bits) };
    // Match `scalar::min_f64_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: NEON is baseline on AArch64.
    let ones = unsafe { vdupq_n_u64(u64::MAX) };
    // SAFETY: NEON is baseline on AArch64.
    let not_un_a = unsafe { veorq_u64(un_a, ones) };
    // SAFETY: NEON is baseline on AArch64.
    let fix_a = unsafe { vandq_u64(un_b, not_un_a) };
    // SAFETY: NEON is baseline on AArch64.
    let r1 = unsafe { vbslq_f64(un_a, b, r0) };
    // SAFETY: NEON is baseline on AArch64.
    let r2 = unsafe { vbslq_f64(fix_a, a, r1) };
    // SAFETY: NEON is baseline on AArch64.
    let zero = unsafe { vdupq_n_f64(0.0) };
    // SAFETY: NEON is baseline on AArch64.
    let a_eq0 = unsafe { vceqq_f64(a, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let b_eq0 = unsafe { vceqq_f64(b, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let eq0 = unsafe { vandq_u64(a_eq0, b_eq0) };
    // SAFETY: NEON is baseline on AArch64.
    let sign = unsafe { vdupq_n_u64(0x8000_0000_0000_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let or_ab = unsafe { vorrq_u64(abits, bbits) };
    // SAFETY: NEON is baseline on AArch64.
    let any_sign = unsafe { vandq_u64(or_ab, sign) };
    // SAFETY: NEON is baseline on AArch64.
    let zero_u = unsafe { vdupq_n_u64(0) };
    // SAFETY: NEON is baseline on AArch64.
    let sign_any = unsafe { vcgtq_u64(any_sign, zero_u) };
    // SAFETY: NEON is baseline on AArch64.
    let zmask = unsafe { vandq_u64(eq0, sign_any) };
    // SAFETY: NEON is baseline on AArch64.
    let neg_zero = unsafe { vdupq_n_f64(-0.0) };
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vbslq_f64(zmask, neg_zero, r2) }
}

/// IEEE `max` fixup for `f64x2`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn max_f64_fix(a: float64x2_t, b: float64x2_t) -> float64x2_t {
    // SAFETY: NEON is baseline on AArch64.
    let r0 = unsafe { vmaxq_f64(a, b) };
    // SAFETY: NEON is baseline on AArch64.
    let abits = unsafe { vreinterpretq_u64_f64(a) };
    // SAFETY: NEON is baseline on AArch64.
    let bbits = unsafe { vreinterpretq_u64_f64(b) };
    // SAFETY: NEON is baseline on AArch64.
    let abs_mask = unsafe { vdupq_n_u64(0x7fff_ffff_ffff_ffff) };
    // Strip the sign bit before comparing against +inf so negative values are not flagged as NaN.
    // SAFETY: NEON is baseline on AArch64.
    let aabs = unsafe { vandq_u64(abits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let babs = unsafe { vandq_u64(bbits, abs_mask) };
    // SAFETY: NEON is baseline on AArch64.
    let inf_bits = unsafe { vdupq_n_u64(0x7ff0_0000_0000_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let un_a = unsafe { vcgtq_u64(aabs, inf_bits) };
    // SAFETY: NEON is baseline on AArch64.
    let un_b = unsafe { vcgtq_u64(babs, inf_bits) };
    // Match `scalar::max_f64_elem`: NaN `a` (including `(NaN, NaN)`) selects `b`;
    // non-NaN `a` with NaN `b` selects `a`.
    // SAFETY: NEON is baseline on AArch64.
    let ones = unsafe { vdupq_n_u64(u64::MAX) };
    // SAFETY: NEON is baseline on AArch64.
    let not_un_a = unsafe { veorq_u64(un_a, ones) };
    // SAFETY: NEON is baseline on AArch64.
    let fix_a = unsafe { vandq_u64(un_b, not_un_a) };
    // SAFETY: NEON is baseline on AArch64.
    let r1 = unsafe { vbslq_f64(un_a, b, r0) };
    // SAFETY: NEON is baseline on AArch64.
    let r2 = unsafe { vbslq_f64(fix_a, a, r1) };
    // SAFETY: NEON is baseline on AArch64.
    let zero = unsafe { vdupq_n_f64(0.0) };
    // SAFETY: NEON is baseline on AArch64.
    let a_eq0 = unsafe { vceqq_f64(a, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let b_eq0 = unsafe { vceqq_f64(b, zero) };
    // SAFETY: NEON is baseline on AArch64.
    let eq0 = unsafe { vandq_u64(a_eq0, b_eq0) };
    // SAFETY: NEON is baseline on AArch64.
    let sign = unsafe { vdupq_n_u64(0x8000_0000_0000_0000) };
    // SAFETY: NEON is baseline on AArch64.
    let zero_u = unsafe { vdupq_n_u64(0) };
    // SAFETY: NEON is baseline on AArch64.
    let sa = unsafe { vandq_u64(abits, sign) };
    // SAFETY: NEON is baseline on AArch64.
    let sb = unsafe { vandq_u64(bbits, sign) };
    // SAFETY: NEON is baseline on AArch64.
    let neg_a = unsafe { vcgtq_u64(sa, zero_u) };
    // SAFETY: NEON is baseline on AArch64.
    let neg_b = unsafe { vcgtq_u64(sb, zero_u) };
    // SAFETY: NEON is baseline on AArch64.
    let both_neg = unsafe { vandq_u64(neg_a, neg_b) };
    // SAFETY: NEON is baseline on AArch64.
    let not_both_neg = unsafe { veorq_u64(both_neg, ones) };
    // SAFETY: NEON is baseline on AArch64.
    let zmask = unsafe { vandq_u64(eq0, not_both_neg) };
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vbslq_f64(zmask, zero, r2) }
}

/// Adds two `f32` slices elementwise (NEON, unaligned-safe).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn add_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f32` slices elementwise (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sub_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f32` slices elementwise (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn mul_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f32` slices elementwise (IEEE 754, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdivq_f32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f32` slices (NEON plus
/// NaN/signed-zero fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn min_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f32_fix(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::min_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f32` slices (NEON plus
/// fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn max_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f32_fix(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::max_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Adds two `f64` slices elementwise (NEON, 2 lanes per vector).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn add_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f64` slices elementwise (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sub_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f64` slices elementwise (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn mul_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f64` slices elementwise (IEEE 754, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdivq_f64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f64` slices (NEON plus
/// NaN/signed-zero fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn min_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f64_fix(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::min_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f64` slices (NEON plus
/// fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn max_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f64_fix(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::max_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f32` slice (NEON `fabs`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn abs_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { vld1q_f32(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vabsq_f32(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::abs_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f32` slice (NEON `fneg`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn neg_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { vld1q_f32(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vnegq_f32(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::neg_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f32` slice (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { vld1q_f32(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsqrtq_f32(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f32(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f64` slice (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn abs_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { vld1q_f64(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vabsq_f64(sv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::abs_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f64` slice (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn neg_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { vld1q_f64(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vnegq_f64(sv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::neg_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f64` slice (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let sv = unsafe { vld1q_f64(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsqrtq_f64(sv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f64(src[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f32` slices with NEON FMA (single rounding).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn fma_f32_slice(lhs: &[f32], rhs: &[f32], addend: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f32(rp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let cp = unsafe { addend.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let cv = unsafe { vld1q_f32(cp) };
        // SAFETY: NEON `vfmaq_f32(a, b, c)` computes `a + b * c`, giving `cv + lv * rv`.
        let r = unsafe { vfmaq_f32(cv, lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::fma_f32_elem(lhs[i], rhs[i], addend[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f64` slices with NEON FMA.
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn fma_f64_slice(lhs: &[f64], rhs: &[f64], addend: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_f64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_f64(rp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let cp = unsafe { addend.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let cv = unsafe { vld1q_f64(cp) };
        // SAFETY: NEON `vfmaq_f64(a, b, c)` computes `a + b * c`, giving `cv + lv * rv`.
        let r = unsafe { vfmaq_f64(cv, lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = super::scalar::fma_f64_elem(lhs[i], rhs[i], addend[i]);
        i += 1;
    }
}

/// Adds two `i32` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn add_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_s32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i32` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sub_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_s32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i32` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn mul_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_s32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `i32` slices (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn min_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vminq_s32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i32` slices (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn max_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmaxq_s32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `u32` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn add_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_u32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `u32` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sub_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_u32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `u32` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn mul_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_u32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `u32` slices (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn min_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vminq_u32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u32` slices (NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn max_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u32(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u32(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmaxq_u32(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u32(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `i64` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn add_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_s64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i64` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sub_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_s64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i64` slices elementwise (wrapping; scalar loop because
/// NEON has no packed 64-bit multiply).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn mul_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    for i in 0..dst.len() {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
    }
}

/// Takes the elementwise minimum of two `i64` slices (compare + select;
/// NEON has no packed signed 64-bit min intrinsic in stdarch).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn min_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s64(rp) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcgtq_s64(lv, rv) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_s64(gt, rv, lv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i64` slices (compare + select).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn max_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_s64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_s64(rp) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcgtq_s64(rv, lv) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_s64(gt, rv, lv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_s64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `u64` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn add_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_u64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `u64` slices elementwise (wrapping, NEON).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sub_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u64(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_u64(lv, rv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `u64` slices elementwise (wrapping; scalar loop).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn mul_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    for i in 0..dst.len() {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
    }
}

/// Takes the elementwise minimum of two `u64` slices (unsigned compare +
/// select).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn min_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u64(rp) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcgtq_u64(lv, rv) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_u64(gt, rv, lv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u64` slices (unsigned compare +
/// select).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn max_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let lv = unsafe { vld1q_u64(lp) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let rv = unsafe { vld1q_u64(rp) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcgtq_u64(rv, lv) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_u64(gt, rv, lv) };
        // SAFETY: `i + 2 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_u64(dp, r) };
        i += 2;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Computes `exp` for an `f32` slice (NEON fast path on `[-87, 87]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn exp_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f32(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vrndnq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(INV_LN2_F32) }) }) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_s32_f32(kf) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(LN2_HI_F32) }) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(LN2_LO_F32) }) },
        ) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { exp_poly_f32(r) };
        let scale_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vshlq_n_s32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_s32(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(127) }) }, 23) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_f32_s32(scale_bits) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(p, scale) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, res) };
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

/// Computes `exp` for an `f64` slice (NEON fast path on `[-700, 709]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn exp_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f64(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vrndnq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(INV_LN2_F64) }) }) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_s64_f64(kf) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(LN2_HI_F64) }) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(LN2_LO_F64) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(LN2_LO2_F64) }) },
        ) };
        let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::EXP_COEFF[12]) };
        let mut k = 11usize;
        loop {
            // SAFETY: NEON is baseline on AArch64.
            let coeff = unsafe { vdupq_n_f64(crate::coeffs::EXP_COEFF[k]) };
            // SAFETY: NEON `vfmaq_f64(a, b, c)` computes `a + b * c`, giving `coeff + acc * r`.
            acc = unsafe { vfmaq_f64(coeff, acc, r) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let scale_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vshlq_n_s64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_s64(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(1023) }) }, 52) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_f64_s64(scale_bits) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(acc, scale) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, res) };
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

/// Computes `ln` for an `f32` slice (NEON fast path for positive normals).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn log_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f32(sp) };
        let bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_s32_f32(x) };
        let e = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_s32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vshrq_n_s32(bits, 23) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(127) }) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vorrq_s32(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s32(bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(0x007f_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(0x3f80_0000) },
        ) };
        let mut m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_f32_s32(mant_bits) };
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcgtq_f32(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(SQRT2_F32) }) };
        let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_s32(e, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_s32_u32(over) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(1) }) }) };
        let factor = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f32(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(0.5) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(1.0) }) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(m, factor) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdivq_f32(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f32(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(s, s) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { log_poly_f32(z) };
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_f32_s32(e_adj) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f32(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(2.0) }, s) }, p) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(LN2_F32) }) },
        ) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, res) };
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

/// Computes `ln` for an `f64` slice (NEON fast path for positive normals).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn log_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f64(sp) };
        let bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_s64_f64(x) };
        let e = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_s64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vshrq_n_s64(bits, 52) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(1023) }) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vorrq_s64(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s64(bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(0x000f_ffff_ffff_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(0x3ff0_0000_0000_0000) },
        ) };
        let mut m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_f64_s64(mant_bits) };
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcgtq_f64(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(core::f64::consts::SQRT_2) }) };
        let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_s64(e, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vreinterpretq_s64_u64(over) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(1) }) }) };
        let factor = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f64(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(0.5) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(1.0) }) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(m, factor) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdivq_f64(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(s, s) };
        let mut p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(LOG_SER_F64[11]) };
        let mut k = 10usize;
        loop {
            // SAFETY: NEON is baseline on AArch64.
            let coeff = unsafe { vdupq_n_f64(LOG_SER_F64[k]) };
            // SAFETY: NEON `vfmaq_f64(a, b, c)` computes `a + b * c`, giving `coeff + p * z`.
            p = unsafe { vfmaq_f64(coeff, p, z) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_f64_s64(e_adj) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(2.0) }, s) }, p) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(LN2_HI_F64) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(LN2_LO_F64) }) },
        ) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, res) };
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

/// `sin`/`cos` quadrant selection for `f32x4` (NEON).
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn sin_cos_select_f32(r: float32x4_t, q: int32x4_t, want_cos: bool) -> float32x4_t {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(r, r) };
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_poly_f32(z) }) };
    let c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { cos_poly_f32(z) };
    let (v0, v1, v2, v3) = if want_cos {
        (
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f32(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f32(c) },
            s,
        )
    } else {
        (
            s,
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f32(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f32(c) },
        )
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vceqq_s32(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(1) }) }, v1, res) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vceqq_s32(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(2) }) }, v2, res) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vceqq_s32(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(3) }) }, v3, res) };
    res
}

/// Computes `sin` for an `f32` slice (NEON Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sin_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f32(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vrndnq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(TWO_OVER_PI_F32) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
                    x,
                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(crate::coeffs::PI_OVER_2_F32_HI) }) },
                ) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(crate::coeffs::PI_OVER_2_F32_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(crate::coeffs::PI_OVER_2_F32_LOW) }) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_s32_f32(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s32(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, false) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, res) };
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

/// Computes `cos` for an `f32` slice (NEON Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn cos_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f32(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vrndnq_f32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(TWO_OVER_PI_F32) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f32(
                    x,
                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(crate::coeffs::PI_OVER_2_F32_HI) }) },
                ) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(crate::coeffs::PI_OVER_2_F32_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f32(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(crate::coeffs::PI_OVER_2_F32_LOW) }) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_s32_f32(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s32(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s32(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, true) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f32(dp, res) };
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

/// `sin`/`cos` quadrant selection for `f64x2` (NEON).
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
#[target_feature(enable = "neon")]
unsafe fn sin_cos_select_f64(r: float64x2_t, q: int64x2_t, want_cos: bool) -> float64x2_t {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(r, r) };
    let mut sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::SIN_KERNEL[7]) };
    let mut k = 6usize;
    loop {
        // SAFETY: NEON is baseline on AArch64.
        let coeff = unsafe { vdupq_n_f64(crate::coeffs::SIN_KERNEL[k]) };
        // SAFETY: NEON `vfmaq_f64(a, b, c)` computes `a + b * c`, giving `coeff + sp * z`.
        sp = unsafe { vfmaq_f64(coeff, sp, z) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(r, sp) };
    let mut c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::COS_KERNEL[8]) };
    let mut k2 = 7usize;
    loop {
        // SAFETY: NEON is baseline on AArch64.
        let coeff = unsafe { vdupq_n_f64(crate::coeffs::COS_KERNEL[k2]) };
        // SAFETY: NEON `vfmaq_f64(a, b, c)` computes `a + b * c`, giving `coeff + c * z`.
        c = unsafe { vfmaq_f64(coeff, c, z) };
        if k2 == 0 {
            break;
        }
        k2 -= 1;
    }
    let (v0, v1, v2, v3) = if want_cos {
        (
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f64(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f64(c) },
            s,
        )
    } else {
        (
            s,
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f64(s) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { vnegq_f64(c) },
        )
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vceqq_s64(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(1) }) }, v1, res) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vceqq_s64(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(2) }) }, v2, res) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vbslq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vceqq_s64(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(3) }) }, v3, res) };
    res
}

/// Computes `sin` for an `f64` slice (NEON Cody-Waite fast path; larger
/// arguments fall back per lane to Payne-Hanek).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn sin_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f64(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vrndnq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(core::f64::consts::FRAC_2_PI) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::PI_OVER_2_HI) }) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::PI_OVER_2_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::PI_OVER_2_LOW) }) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_s64_f64(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s64(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, q, false) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, res) };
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

/// Computes `cos` for an `f64` slice (NEON Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn cos_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let x = unsafe { vld1q_f64(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vrndnq_f64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(core::f64::consts::FRAC_2_PI) }) }) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vsubq_f64(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::PI_OVER_2_HI) }) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::PI_OVER_2_MID) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vmulq_f64(kf, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(crate::coeffs::PI_OVER_2_LOW) }) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vcvtq_s64_f64(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vandq_s64(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_s64(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, q, true) };
        // SAFETY: `i + 2 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
        unsafe { vst1q_f64(dp, res) };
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
/// The caller must guarantee `src.len() <= BASE` on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[must_use]
pub unsafe fn sum_f32_block(src: &[f32]) -> f32 {
    let n = src.len();
    let mut acc0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f32(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p0 = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v0 = unsafe { vld1q_f32(p0) };
        // SAFETY: `i + 8 <= n`, so `i + 4` is in bounds for a 4-element read.
        let p1 = unsafe { src.as_ptr().add(i + 4) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v1 = unsafe { vld1q_f32(p1) };
        acc0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f32(acc0, v0) };
        acc1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f32(acc1, v1) };
        i += 8;
    }
    let mut acc = [0.0f32; 8];
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { vst1q_f32(acc.as_mut_ptr(), acc0) };
    // SAFETY: `acc.as_mut_ptr().add(4)` is within the 8-element stack array.
    let hi_ptr = unsafe { acc.as_mut_ptr().add(4) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { vst1q_f32(hi_ptr, acc1) };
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
/// The caller must guarantee `src.len() <= BASE` on an `AArch64` target.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[must_use]
pub unsafe fn sum_f64_block(src: &[f64]) -> f64 {
    let n = src.len();
    let mut a0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(0.0) };
    let mut a1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(0.0) };
    let mut a2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(0.0) };
    let mut a3 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vdupq_n_f64(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p0 = unsafe { src.as_ptr().add(i) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v0 = unsafe { vld1q_f64(p0) };
        // SAFETY: `i + 8 <= n`, so `i + 2` is in bounds for a 2-element read.
        let p1 = unsafe { src.as_ptr().add(i + 2) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v1 = unsafe { vld1q_f64(p1) };
        // SAFETY: `i + 8 <= n`, so `i + 4` is in bounds for a 2-element read.
        let p2 = unsafe { src.as_ptr().add(i + 4) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v2 = unsafe { vld1q_f64(p2) };
        // SAFETY: `i + 8 <= n`, so `i + 6` is in bounds for a 2-element read.
        let p3 = unsafe { src.as_ptr().add(i + 6) };
        // SAFETY: pointer is in bounds for a full-vector read (`i + LANES <= n` by the caller contract); the load is unaligned-safe.
        let v3 = unsafe { vld1q_f64(p3) };
        a0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(a0, v0) };
        a1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(a1, v1) };
        a2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(a2, v2) };
        a3 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { vaddq_f64(a3, v3) };
        i += 8;
    }
    let mut acc = [0.0f64; 8];
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { vst1q_f64(acc.as_mut_ptr(), a0) };
    // SAFETY: `acc.as_mut_ptr().add(2)` is within the 8-element stack array.
    let q1 = unsafe { acc.as_mut_ptr().add(2) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { vst1q_f64(q1, a1) };
    // SAFETY: `acc.as_mut_ptr().add(4)` is within the 8-element stack array.
    let q2 = unsafe { acc.as_mut_ptr().add(4) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { vst1q_f64(q2, a2) };
    // SAFETY: `acc.as_mut_ptr().add(6)` is within the 8-element stack array.
    let q3 = unsafe { acc.as_mut_ptr().add(6) };
    // SAFETY: pointer is in bounds for a full-vector write (`i + LANES <= n` by the caller contract, or a valid stack lane array); the store is unaligned-safe and `dst` is exclusive.
    unsafe { vst1q_f64(q3, a3) };
    while i < n {
        acc[i & 7] += src[i];
        i += 1;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}
