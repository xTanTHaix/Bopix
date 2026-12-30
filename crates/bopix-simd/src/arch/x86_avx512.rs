#![cfg(all(feature = "avx512", target_arch = "x86_64"))]
//! AVX-512 slice microkernels (16x`f32` / 8x`f64` lanes per vector).
//!
//! This module is compiled only under `#[cfg(feature = "avx512")]` (the
//! feature is default-off and requires `rustc >= 1.89`). Kernels use
//! AVX-512F plus AVX-512DQ (`_mm512_movepi32_mask`, `_mm512_movepi64_mask`,
//! `_mm512_extractf32x8_ps`, and `_mm512_{and,or,xor}_p{s,d}`) and AVX2
//! (`_mm256_and_si256`), so the dispatcher must verify
//! `avx512f+avx512dq+avx512bw+avx512vl+avx2`. Loads/stores are unaligned
//! (`_mm512_loadu_*` / `_mm512_storeu_*`); tails use scalar semantics.
//! `min`/`max` masks repair NaN and signed-zero cases to match
//! [`super::scalar`]. The canonical f32 sum accumulates through
//! 256-bit lo/hi halves (two sequential 8-lane adds per 16 elements), which
//! preserves the exact `i & 7` lane order of the scalar definition.

// The `incompatible_msrv` allow below is deliberate: this module exists
// only behind the opt-in `avx512` feature, whose contract requires
// `rustc >= 1.89` (see the crate spec); the 1.85 MSRV governs the
// default build.
#![allow(
    clippy::approx_constant,
    clippy::cast_ptr_alignment,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::incompatible_msrv,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]
#![allow(unused_unsafe)]

use core::arch::x86_64::*;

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

/// Degree-7 Taylor polynomial for `exp(r)` (`f32x16`, FMA Horner).
#[inline]
#[must_use]
#[target_feature(enable = "avx512f")]
unsafe fn exp_poly_f32(r: __m512) -> __m512 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(EXP_TAYLOR_F32[7]) };
    let mut k = 6usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_ps(acc, r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(EXP_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `log(1+t)` atanh series `P(z)` for `f32x16`.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f")]
unsafe fn log_poly_f32(z: __m512) -> __m512 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(LOG_SER_F32[6]) };
    let mut k = 5usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_ps(acc, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(LOG_SER_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `sin(r)/r` Taylor polynomial in `z` for `f32x16`.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f")]
unsafe fn sin_poly_f32(z: __m512) -> __m512 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(SIN_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_ps(acc, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(SIN_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `cos(r)` Taylor polynomial in `z` for `f32x16`.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f")]
unsafe fn cos_poly_f32(z: __m512) -> __m512 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(COS_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_ps(acc, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(COS_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// IEEE `min` fixup for `f32x16` using compare masks.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn min_f32_fix(a: __m512, b: __m512) -> __m512 {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_min_ps(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q) };
    let fix_nan = un_b & !un_a;
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_ps(fix_nan, r0, a) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_setzero_ps() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(a, zero, _CMP_EQ_OQ) } & /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(b, zero, _CMP_EQ_OQ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(-0.0) };
    // SAFETY: AVX512DQ support (`vorps`) is enabled by `target_feature` and verified by the dispatcher.
    let or_ab = unsafe { _mm512_or_ps(a, b) };
    // SAFETY: AVX512DQ support (`vandps`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_bits = unsafe { _mm512_and_ps(or_ab, neg) };
    let cast_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castps_si512(sign_bits) };
    // SAFETY: AVX512DQ support (`vpmovd2m`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_any = unsafe { _mm512_movepi32_mask(cast_bits) };
    let zmask = eq0 & sign_any;
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm512_mask_blend_ps(zmask, r1, neg) }
}

/// IEEE `max` fixup for `f32x16`.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn max_f32_fix(a: __m512, b: __m512) -> __m512 {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_max_ps(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q) };
    let fix_nan = un_b & !un_a;
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_ps(fix_nan, r0, a) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_setzero_ps() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(a, zero, _CMP_EQ_OQ) } & /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(b, zero, _CMP_EQ_OQ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(-0.0) };
    // SAFETY: AVX512DQ support (`vandps`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_a = unsafe { _mm512_and_ps(a, neg) };
    // SAFETY: AVX512DQ support (`vandps`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_b = unsafe { _mm512_and_ps(b, neg) };
    let cast_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castps_si512(sign_a) };
    // SAFETY: AVX512DQ support (`vpmovd2m`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_a = unsafe { _mm512_movepi32_mask(cast_a) };
    let cast_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castps_si512(sign_b) };
    // SAFETY: AVX512DQ support (`vpmovd2m`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_b = unsafe { _mm512_movepi32_mask(cast_b) };
    let zmask = eq0 & !(neg_a & neg_b);
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm512_mask_blend_ps(zmask, r1, zero) }
}

/// IEEE `min` fixup for `f64x8`.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn min_f64_fix(a: __m512d, b: __m512d) -> __m512d {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_min_pd(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(a, a, _CMP_UNORD_Q) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(b, b, _CMP_UNORD_Q) };
    let fix_nan = un_b & !un_a;
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_pd(fix_nan, r0, a) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_setzero_pd() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(a, zero, _CMP_EQ_OQ) } & /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(b, zero, _CMP_EQ_OQ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(-0.0) };
    // SAFETY: AVX512DQ support (`vorpd`) is enabled by `target_feature` and verified by the dispatcher.
    let or_ab = unsafe { _mm512_or_pd(a, b) };
    // SAFETY: AVX512DQ support (`vandpd`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_bits = unsafe { _mm512_and_pd(or_ab, neg) };
    let cast_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castpd_si512(sign_bits) };
    // SAFETY: AVX512DQ support (`vpmovq2m`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_any = unsafe { _mm512_movepi64_mask(cast_bits) };
    let zmask = eq0 & sign_any;
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm512_mask_blend_pd(zmask, r1, neg) }
}

/// IEEE `max` fixup for `f64x8`.
#[inline]
#[must_use]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn max_f64_fix(a: __m512d, b: __m512d) -> __m512d {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_max_pd(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(a, a, _CMP_UNORD_Q) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(b, b, _CMP_UNORD_Q) };
    let fix_nan = un_b & !un_a;
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_pd(fix_nan, r0, a) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_setzero_pd() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(a, zero, _CMP_EQ_OQ) } & /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(b, zero, _CMP_EQ_OQ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(-0.0) };
    // SAFETY: AVX512DQ support (`vandpd`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_a = unsafe { _mm512_and_pd(a, neg) };
    // SAFETY: AVX512DQ support (`vandpd`) is enabled by `target_feature` and verified by the dispatcher.
    let sign_b = unsafe { _mm512_and_pd(b, neg) };
    let cast_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castpd_si512(sign_a) };
    // SAFETY: AVX512DQ support (`vpmovq2m`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_a = unsafe { _mm512_movepi64_mask(cast_a) };
    let cast_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castpd_si512(sign_b) };
    // SAFETY: AVX512DQ support (`vpmovq2m`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_b = unsafe { _mm512_movepi64_mask(cast_b) };
    let zmask = eq0 & !(neg_a & neg_b);
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm512_mask_blend_pd(zmask, r1, zero) }
}

/// Adds two `f32` slices elementwise (AVX-512, unaligned-safe).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_ps(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f32` slices elementwise (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f32` slices elementwise (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn mul_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f32` slices elementwise (IEEE 754, AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_div_ps(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f32` slices (AVX-512 masks
/// repair NaN/signed-zero cases to match the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn min_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f32_fix(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = super::scalar::min_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f32` slices (AVX-512 masks
/// repair NaN/signed-zero cases).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn max_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f32_fix(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = super::scalar::max_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Adds two `f64` slices elementwise (AVX-512, 8 lanes per vector).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_pd(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f64` slices elementwise (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f64` slices elementwise (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn mul_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f64` slices elementwise (IEEE 754, AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_div_pd(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f64` slices (AVX-512 masks).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn min_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f64_fix(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::min_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f64` slices (AVX-512 masks).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn max_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f64_fix(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::max_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f32` slice (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn abs_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castsi512_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(0x7fff_ffff) }) };
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let sv = unsafe { _mm512_loadu_ps(sp) };
        // SAFETY: AVX512DQ support (`vandps`) is enabled by `target_feature` and verified by the dispatcher.
        let r = unsafe { _mm512_and_ps(sv, mask) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = super::scalar::abs_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f32` slice (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn neg_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(-0.0) };
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let sv = unsafe { _mm512_loadu_ps(sp) };
        // SAFETY: AVX512DQ support (`vxorps`) is enabled by `target_feature` and verified by the dispatcher.
        let r = unsafe { _mm512_xor_ps(sv, mask) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = super::scalar::neg_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f32` slice (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let sv = unsafe { _mm512_loadu_ps(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sqrt_ps(sv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f32(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f64` slice (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn abs_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castsi512_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(0x7fff_ffff_ffff_ffff) }) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let sv = unsafe { _mm512_loadu_pd(sp) };
        // SAFETY: AVX512DQ support (`vandpd`) is enabled by `target_feature` and verified by the dispatcher.
        let r = unsafe { _mm512_and_pd(sv, mask) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::abs_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f64` slice (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn neg_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(-0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let sv = unsafe { _mm512_loadu_pd(sp) };
        // SAFETY: AVX512DQ support (`vxorpd`) is enabled by `target_feature` and verified by the dispatcher.
        let r = unsafe { _mm512_xor_pd(sv, mask) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::neg_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f64` slice (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let sv = unsafe { _mm512_loadu_pd(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sqrt_pd(sv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f64(src[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f32` slices with hardware FMA (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn fma_f32_slice(lhs: &[f32], rhs: &[f32], addend: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_ps(lp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_ps(rp) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let cp = unsafe { addend.as_ptr().add(i) };
        // SAFETY: `cp` is valid for a 16-element unaligned read.
        let cv = unsafe { _mm512_loadu_ps(cp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_ps(lv, rv, cv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, r) };
        i += 16;
    }
    while i < n {
        dst[i] = super::scalar::fma_f32_elem(lhs[i], rhs[i], addend[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f64` slices with hardware FMA (AVX-512).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn fma_f64_slice(lhs: &[f64], rhs: &[f64], addend: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_pd(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_pd(rp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let cp = unsafe { addend.as_ptr().add(i) };
        // SAFETY: `cp` is valid for an 8-element unaligned read.
        let cv = unsafe { _mm512_loadu_pd(cp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_pd(lv, rv, cv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::fma_f64_elem(lhs[i], rhs[i], addend[i]);
        i += 1;
    }
}

/// Adds two `i32` slices elementwise (wrapping, AVX-512 `vpaddd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i32` slices elementwise (wrapping, AVX-512 `vpsubd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i32` slices elementwise (wrapping, AVX-512 `vpmulld`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn mul_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mullo_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `i32` slices (AVX-512 `vpminsd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn min_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_min_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i32` slices (AVX-512 `vpmaxsd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn max_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_max_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `u32` slices elementwise (wrapping, `vpaddd` bit-identical).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `u32` slices elementwise (wrapping, `vpsubd` bit-identical).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `u32` slices elementwise (wrapping low half, `vpmulld`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn mul_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mullo_epi32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `u32` slices (AVX-512 `vpminud`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn min_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_min_epu32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u32` slices (AVX-512 `vpmaxud`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn max_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 16-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 16-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_max_epu32(lv, rv) };
        // SAFETY: `i + 16 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 16;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `i64` slices elementwise (wrapping, AVX-512 `vpaddq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi64(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i64` slices elementwise (wrapping, AVX-512 `vpsubq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_epi64(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i64` slices elementwise (wrapping; scalar loop because
/// packed 64-bit multiply needs AVX512DQ, which this module avoids).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn mul_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    for i in 0..dst.len() {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
    }
}

/// Takes the elementwise minimum of two `i64` slices (AVX-512 `vpminsq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn min_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_min_epi64(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i64` slices (AVX-512 `vpmaxsq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn max_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_max_epi64(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `u64` slices elementwise (wrapping, `vpaddq` bit-identical).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi64(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `u64` slices elementwise (wrapping, `vpsubq` bit-identical).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_epi64(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `u64` slices elementwise (wrapping; scalar loop, see
/// [`mul_i64_slice`]).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn mul_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    for i in 0..dst.len() {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
    }
}

/// Takes the elementwise minimum of two `u64` slices (sign-bit bias +
/// `vpminsq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn min_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let bias = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(i64::MIN) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let ba = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_xor_si512(lv, bias) };
        let bb = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_xor_si512(rv, bias) };
        let br = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_min_epi64(ba, bb) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_xor_si512(br, bias) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u64` slices (sign-bit bias +
/// `vpmaxsq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn max_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let bias = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(i64::MIN) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm512_loadu_si512(lp.cast::<__m512i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm512_loadu_si512(rp.cast::<__m512i>()) };
        let ba = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_xor_si512(lv, bias) };
        let bb = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_xor_si512(rv, bias) };
        let br = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_max_epi64(ba, bb) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_xor_si512(br, bias) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_si512(dp.cast::<__m512i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Computes `exp` for an `f32` slice (AVX-512 fast path on `[-87, 87]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn exp_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let inv_ln2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(INV_LN2_F32) };
    let ln2_hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(LN2_HI_F32) };
    let ln2_lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(LN2_LO_F32) };
    let bias127 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(127) };
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let x = unsafe { _mm512_loadu_ps(sp) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtps_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(x, inv_ln2) }) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_ps(ki) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, ln2_hi) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, ln2_lo) },
        ) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { exp_poly_f32(r) };
        let scale_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_slli_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi32(ki, bias127) }, 23) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castsi512_ps(scale_bits) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(p, scale) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 16 {
            if !exp_f32_fast(src[j]) {
                dst[j] = crate::transcendental::exp_f32(src[j]);
            }
            j += 1;
        }
        i += 16;
    }
    while i < n {
        dst[i] = crate::transcendental::exp_f32(src[i]);
        i += 1;
    }
}

/// Computes `exp` for an `f64` slice (AVX-512 fast path on `[-700, 709]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn exp_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let inv_ln2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(INV_LN2_F64) };
    let ln2_hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LN2_HI_F64) };
    let ln2_lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LN2_LO_F64) };
    let ln2_lo2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LN2_LO2_F64) };
    let bias1023 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(1023) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm512_loadu_pd(sp) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtpd_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(x, inv_ln2) }) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_pd(ki32) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, ln2_hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, ln2_lo) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, ln2_lo2) },
        ) };
        let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::EXP_COEFF[12]) };
        let mut k = 11usize;
        loop {
            acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_pd(acc, r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::EXP_COEFF[k]) }) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let ki64 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_epi64(ki32) };
        let scale_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_slli_epi64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi64(ki64, bias1023) }, 52) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castsi512_pd(scale_bits) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(acc, scale) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !exp_f64_fast(src[j]) {
                dst[j] = crate::transcendental::exp_f64(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::exp_f64(src[i]);
        i += 1;
    }
}

/// Computes `ln` for an `f32` slice (AVX-512 fast path for positive normals).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn log_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let x = unsafe { _mm512_loadu_ps(sp) };
        let bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castps_si512(x) };
        let e = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_srai_epi32(bits, 23) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(127) }) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_or_si512(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_and_si512(bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(0x007f_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(0x3f80_0000) },
        ) };
        let mut m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castsi512_ps(mant_bits) };
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_ps_mask(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(SQRT2_F32) }, _CMP_GT_OQ) };
        let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi32(e, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_maskz_mov_epi32(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(1) }) }) };
        let factor = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_ps(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(1.0) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(0.5) }) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(m, factor) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_div_ps(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_ps(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(s, s) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { log_poly_f32(z) };
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_ps(e_adj) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(2.0) }, s) }, p) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(LN2_F32) }) },
        ) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 16 {
            if !log_f32_fast(src[j]) {
                dst[j] = crate::transcendental::log_f32(src[j]);
            }
            j += 1;
        }
        i += 16;
    }
    while i < n {
        dst[i] = crate::transcendental::log_f32(src[i]);
        i += 1;
    }
}

/// Computes `ln` for an `f64` slice (AVX-512 fast path for positive normals).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F support.
#[target_feature(enable = "avx512f")]
pub unsafe fn log_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm512_loadu_pd(sp) };
        let bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castpd_si512(x) };
        let e = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_epi64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_srai_epi64(bits, 52) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(1023) }) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_or_si512(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_and_si512(bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(0x000f_ffff_ffff_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(0x3ff0_0000_0000_0000) },
        ) };
        let mut m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castsi512_pd(mant_bits) };
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(core::f64::consts::SQRT_2) }, _CMP_GT_OQ) };
        let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_epi64(e, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_maskz_mov_epi64(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi64(1) }) }) };
        let factor = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_pd(over, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(1.0) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(0.5) }) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(m, factor) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_div_pd(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_pd(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(s, s) };
        let mut p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LOG_SER_F64[11]) };
        let mut k = 10usize;
        loop {
            p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_pd(p, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LOG_SER_F64[k]) }) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let e32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi64_epi32(e_adj) };
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_pd(e32) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(2.0) }, s) }, p) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LN2_HI_F64) }) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(LN2_LO_F64) }) },
        ) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !log_f64_fast(src[j]) {
                dst[j] = crate::transcendental::log_f64(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::log_f64(src[i]);
        i += 1;
    }
}

/// `sin`/`cos` quadrant selection for `f32x16` (AVX-512 masks).
#[inline]
#[must_use]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn sin_cos_select_f32(r: __m512, q: __m512i, want_cos: bool) -> __m512 {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(r, r) };
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_poly_f32(z) }) };
    let c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { cos_poly_f32(z) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(-0.0) };
    // SAFETY: AVX512DQ support (`vxorps`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_s = unsafe { _mm512_xor_ps(s, neg) };
    // SAFETY: AVX512DQ support (`vxorps`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_c = unsafe { _mm512_xor_ps(c, neg) };
    let (v0, v1, v2, v3) = if want_cos {
        (c, neg_s, neg_c, s)
    } else {
        (s, c, neg_s, neg_c)
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmpeq_epi32_mask(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(1) }) }, res, v1) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmpeq_epi32_mask(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(2) }) }, res, v2) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmpeq_epi32_mask(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(3) }) }, res, v3) };
    res
}

/// Computes `sin` for an `f32` slice (AVX-512 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn sin_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(TWO_OVER_PI_F32) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(crate::coeffs::PI_OVER_2_F32_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(crate::coeffs::PI_OVER_2_F32_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(crate::coeffs::PI_OVER_2_F32_LOW) };
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let x = unsafe { _mm512_loadu_ps(sp) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtps_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(x, inv) }) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_ps(ki) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, low) },
        ) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_and_si512(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, false) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 16 {
            if !trig_f32_fast(src[j]) || dst[j].abs() < 0.25 {
                // Near-zero results lose relative precision in the f32 polynomial;
                // repair those lanes with the accurate scalar reduction.
                dst[j] = crate::transcendental::sin_f32(src[j]);
            }
            j += 1;
        }
        i += 16;
    }
    while i < n {
        dst[i] = crate::transcendental::sin_f32(src[i]);
        i += 1;
    }
}

/// Computes `cos` for an `f32` slice (AVX-512 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ support.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn cos_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(TWO_OVER_PI_F32) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(crate::coeffs::PI_OVER_2_F32_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(crate::coeffs::PI_OVER_2_F32_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_ps(crate::coeffs::PI_OVER_2_F32_LOW) };
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 16-element unaligned read.
        let x = unsafe { _mm512_loadu_ps(sp) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtps_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(x, inv) }) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_ps(ki) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_ps(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_ps(kf, low) },
        ) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_and_si512(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_epi32(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, true) };
        // SAFETY: `i + 16 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 16-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 16 {
            if !trig_f32_fast(src[j]) || dst[j].abs() < 0.25 {
                // Near-zero results lose relative precision in the f32 polynomial;
                // repair those lanes with the accurate scalar reduction.
                dst[j] = crate::transcendental::cos_f32(src[j]);
            }
            j += 1;
        }
        i += 16;
    }
    while i < n {
        dst[i] = crate::transcendental::cos_f32(src[i]);
        i += 1;
    }
}

/// `sin`/`cos` quadrant selection for `f64x8` (AVX-512 masks on the
/// quadrant values converted to `f64`).
#[inline]
#[must_use]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn sin_cos_select_f64(r: __m512d, qpd: __m512d, want_cos: bool) -> __m512d {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(r, r) };
    let mut sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::SIN_KERNEL[7]) };
    let mut k = 6usize;
    loop {
        sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_pd(sp, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::SIN_KERNEL[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(r, sp) };
    let mut c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::COS_KERNEL[8]) };
    let mut k2 = 7usize;
    loop {
        c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_fmadd_pd(c, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::COS_KERNEL[k2]) }) };
        if k2 == 0 {
            break;
        }
        k2 -= 1;
    }
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(-0.0) };
    // SAFETY: AVX512DQ support (`vxorpd`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_s = unsafe { _mm512_xor_pd(s, neg) };
    // SAFETY: AVX512DQ support (`vxorpd`) is enabled by `target_feature` and verified by the dispatcher.
    let neg_c = unsafe { _mm512_xor_pd(c, neg) };
    let (v0, v1, v2, v3) = if want_cos {
        (c, neg_s, neg_c, s)
    } else {
        (s, c, neg_s, neg_c)
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_pd(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(qpd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(1.0) }, _CMP_EQ_OQ) },
        res,
        v1,
    ) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_pd(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(qpd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(2.0) }, _CMP_EQ_OQ) },
        res,
        v2,
    ) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mask_blend_pd(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cmp_pd_mask(qpd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(3.0) }, _CMP_EQ_OQ) },
        res,
        v3,
    ) };
    res
}

/// Computes `sin` for an `f64` slice (AVX-512 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ+AVX2 support.
#[target_feature(enable = "avx512f,avx512dq,avx2")]
pub unsafe fn sin_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(core::f64::consts::FRAC_2_PI) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::PI_OVER_2_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::PI_OVER_2_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::PI_OVER_2_LOW) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm512_loadu_pd(sp) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtpd_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(x, inv) }) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_pd(ki32) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, low) },
        ) };
        let q32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_si256(ki32, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(3) }) };
        let qpd = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_pd(q32) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, qpd, false) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !trig_f64_fast(src[j]) {
                dst[j] = crate::transcendental::sin_f64(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::sin_f64(src[i]);
        i += 1;
    }
}

/// Computes `cos` for an `f64` slice (AVX-512 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX512F+AVX512DQ+AVX2 support.
#[target_feature(enable = "avx512f,avx512dq,avx2")]
pub unsafe fn cos_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(core::f64::consts::FRAC_2_PI) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::PI_OVER_2_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::PI_OVER_2_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_set1_pd(crate::coeffs::PI_OVER_2_LOW) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm512_loadu_pd(sp) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtpd_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(x, inv) }) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_pd(ki32) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_sub_pd(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_mul_pd(kf, low) },
        ) };
        let q32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_si256(ki32, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(3) }) };
        let qpd = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_cvtepi32_pd(q32) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, qpd, true) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm512_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !trig_f64_fast(src[j]) {
                dst[j] = crate::transcendental::cos_f64(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::cos_f64(src[i]);
        i += 1;
    }
}

/// Canonical 8-lane block sum for `f32`: a 256-bit accumulator fed by the
/// lo half then the hi half of each 512-bit load, preserving the exact
/// `i & 7` sequential lane order.
///
/// # Safety
///
/// The caller must guarantee `src.len() <= BASE` and AVX512F+AVX512DQ+AVX2 support.
#[target_feature(enable = "avx512f,avx512dq,avx2")]
#[must_use]
pub unsafe fn sum_f32_block(src: &[f32]) -> f32 {
    let n = src.len();
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_ps() };
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= BASE` and `src` has length `n`.
        let p = unsafe { src.as_ptr().add(i) };
        // SAFETY: `p` is valid for a 16-element unaligned read.
        let v = unsafe { _mm512_loadu_ps(p) };
        let lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_castps512_ps256(v) };
        // SAFETY: AVX512DQ support (`vextractf32x8`) is enabled by `target_feature` and verified by the dispatcher.
        let hi = unsafe { _mm512_extractf32x8_ps::<1>(v) };
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(acc, lo) };
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(acc, hi) };
        i += 16;
    }
    // Remaining 8..16 elements (or a short tail) go through the 256-bit
    // accumulator with a scalar tail, still in canonical lane order.
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p = unsafe { src.as_ptr().add(i) };
        // SAFETY: `p` is valid for an 8-element unaligned read.
        let v = unsafe { _mm256_loadu_ps(p) };
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(acc, v) };
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` is a valid 8-element stack array for an 8-element store.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    while i < n {
        lanes[i & 7] += src[i];
        i += 1;
    }
    let t0 = (lanes[0] + lanes[4]) + (lanes[1] + lanes[5]);
    let t1 = (lanes[2] + lanes[6]) + (lanes[3] + lanes[7]);
    t0 + t1
}

/// Canonical 8-lane block sum for `f64`: one 8-lane 512-bit accumulator.
///
/// # Safety
///
/// The caller must guarantee `src.len() <= BASE` and AVX512F support.
#[target_feature(enable = "avx512f")]
#[must_use]
pub unsafe fn sum_f64_block(src: &[f64]) -> f64 {
    let n = src.len();
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_setzero_pd() };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p = unsafe { src.as_ptr().add(i) };
        // SAFETY: `p` is valid for an 8-element unaligned read.
        let v = unsafe { _mm512_loadu_pd(p) };
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm512_add_pd(acc, v) };
        i += 8;
    }
    let mut lanes = [0.0f64; 8];
    // SAFETY: `lanes` is a valid 8-element stack array for an 8-element store.
    unsafe { _mm512_storeu_pd(lanes.as_mut_ptr(), acc) };
    while i < n {
        lanes[i & 7] += src[i];
        i += 1;
    }
    let t0 = (lanes[0] + lanes[4]) + (lanes[1] + lanes[5]);
    let t1 = (lanes[2] + lanes[6]) + (lanes[3] + lanes[7]);
    t0 + t1
}
