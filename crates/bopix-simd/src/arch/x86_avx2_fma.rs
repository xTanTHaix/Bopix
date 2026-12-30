//! AVX2+FMA slice microkernels (8x`f32` / 4x`f64` lanes per vector).
//!
//! Mirrors the SSE4.2 module at double width and uses hardware FMA
//! (`_mm256_fmadd_*`, single rounding, bit-identical to the scalar
//! `mul_add` reference). All loads/stores are unaligned
//! (`_mm256_loadu_*` / `_mm256_storeu_*`); tails use the scalar reference
//! semantics. `min`/`max` repair NaN operand-order and signed-zero cases
//! to match [`super::scalar`] exactly. Transcendental kernels use the same
//! fast-path domains and per-lane scalar fallback as the SSE4.2 module.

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

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `1 / ln(2)` as `f32`.
const INV_LN2_F32: f32 = 1.4426950216293335;
/// `ln(2)` high limb as `f32` (exact `k * hi` for `|k| < 128`).
const LN2_HI_F32: f32 = 0.693145751953125;
/// `ln(2)` low limb as `f32`.
const LN2_LO_F32: f32 = 1.428606765330187e-06;
/// `ln(2)` as `f32` for the `log` exponent contribution.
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

/// Sign-bit mask vector (`0x8000_0000` per lane) for `f32`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn sign_mask_f32() -> __m256 {
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm256_set1_ps(-0.0) }
}

/// Sign-bit mask vector for `f64`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn sign_mask_f64() -> __m256d {
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm256_set1_pd(-0.0) }
}

/// Degree-7 Taylor polynomial for `exp(r)` with FMA Horner steps.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_poly_f32(r: __m256) -> __m256 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(EXP_TAYLOR_F32[7]) };
    let mut k = 6usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_ps(acc, r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(EXP_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `log(1+t)` atanh series `P(z)` for `f32` (FMA Horner).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_poly_f32(z: __m256) -> __m256 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(LOG_SER_F32[6]) };
    let mut k = 5usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_ps(acc, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(LOG_SER_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `sin(r)/r` Taylor polynomial in `z` for `f32` (FMA Horner).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_poly_f32(z: __m256) -> __m256 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(SIN_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_ps(acc, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(SIN_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// `cos(r)` Taylor polynomial in `z` for `f32` (FMA Horner).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn cos_poly_f32(z: __m256) -> __m256 {
    let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(COS_TAYLOR_F32[5]) };
    let mut k = 4usize;
    loop {
        acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_ps(acc, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(COS_TAYLOR_F32[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    acc
}

/// IEEE `min` fixup for `f32` (see SSE4.2 module).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn min_f32_fix(a: __m256, b: __m256) -> __m256 {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_min_ps(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_UNORD_Q }>(a, a) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_UNORD_Q }>(b, b) };
    let fix_nan = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_andnot_ps(un_a, un_b) };
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_ps(r0, a, fix_nan) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_ps() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_EQ_OQ }>(a, zero) },
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_EQ_OQ }>(b, zero) },
    ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f32() };
    // Integer sign-bit test: float compare treats -0.0 and +0.0 as equal.
    let sign_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castps_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_or_ps(a, b) }, neg) }) };
    let no_sign = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi32(sign_bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_si256() }) };
    let sign_any = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(no_sign, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(-1) }) }) };
    let zmask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(eq0, sign_any) };
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm256_blendv_ps(r1, neg, zmask) }
}

/// IEEE `max` fixup for `f32`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn max_f32_fix(a: __m256, b: __m256) -> __m256 {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_max_ps(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_UNORD_Q }>(a, a) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_UNORD_Q }>(b, b) };
    let fix_nan = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_andnot_ps(un_a, un_b) };
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_ps(r0, a, fix_nan) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_ps() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_EQ_OQ }>(a, zero) },
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_EQ_OQ }>(b, zero) },
    ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f32() };
    // Integer sign-bit tests (float compare cannot distinguish -0.0 from +0.0).
    let bits_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castps_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(a, neg) }) };
    let bits_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castps_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(b, neg) }) };
    let ones = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(-1) };
    let neg_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi32(bits_a, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_si256() }) },
        ones,
    ) }) };
    let neg_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi32(bits_b, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_si256() }) },
        ones,
    ) }) };
    let both_neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(neg_a, neg_b) };
    let zmask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_andnot_ps(both_neg, eq0) };
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm256_blendv_ps(r1, zero, zmask) }
}

/// IEEE `min` fixup for `f64`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn min_f64_fix(a: __m256d, b: __m256d) -> __m256d {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_min_pd(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_UNORD_Q }>(a, a) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_UNORD_Q }>(b, b) };
    let fix_nan = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_andnot_pd(un_a, un_b) };
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_pd(r0, a, fix_nan) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_pd() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(a, zero) },
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(b, zero) },
    ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f64() };
    // Integer sign-bit test: float compare treats -0.0 and +0.0 as equal.
    let sign_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castpd_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_or_pd(a, b) }, neg) }) };
    let no_sign = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi64(sign_bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_si256() }) };
    let sign_any = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(no_sign, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi64x(-1) }) }) };
    let zmask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(eq0, sign_any) };
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm256_blendv_pd(r1, neg, zmask) }
}

/// IEEE `max` fixup for `f64`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn max_f64_fix(a: __m256d, b: __m256d) -> __m256d {
    let r0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_max_pd(a, b) };
    let un_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_UNORD_Q }>(a, a) };
    let un_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_UNORD_Q }>(b, b) };
    let fix_nan = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_andnot_pd(un_a, un_b) };
    let r1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_pd(r0, a, fix_nan) };
    let zero = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_pd() };
    let eq0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(a, zero) },
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(b, zero) },
    ) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f64() };
    // Integer sign-bit tests (float compare cannot distinguish -0.0 from +0.0).
    let bits_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castpd_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(a, neg) }) };
    let bits_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castpd_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(b, neg) }) };
    let ones = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi64x(-1) };
    let neg_a = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi64(bits_a, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_si256() }) },
        ones,
    ) }) };
    let neg_b = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi64(bits_b, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_si256() }) },
        ones,
    ) }) };
    let both_neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(neg_a, neg_b) };
    let zmask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_andnot_pd(both_neg, eq0) };
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe { _mm256_blendv_pd(r1, zero, zmask) }
}

/// Adds two `f32` slices elementwise (AVX2, unaligned-safe).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f32` slices elementwise (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sub_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f32` slices elementwise (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mul_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f32` slices elementwise (IEEE 754, AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_div_ps(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f32` slices (AVX2 plus
/// NaN/signed-zero fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn min_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f32_fix(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::min_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f32` slices (AVX2 plus
/// fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn max_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f32_fix(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::max_f32_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Adds two `f64` slices elementwise (AVX2, 4 lanes per vector).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_pd(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] + rhs[i];
        i += 1;
    }
}

/// Subtracts two `f64` slices elementwise (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sub_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] - rhs[i];
        i += 1;
    }
}

/// Multiplies two `f64` slices elementwise (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mul_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] * rhs[i];
        i += 1;
    }
}

/// Divides two `f64` slices elementwise (IEEE 754, AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_div_pd(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i] / rhs[i];
        i += 1;
    }
}

/// Takes the elementwise IEEE minimum of two `f64` slices (AVX2 plus
/// NaN/signed-zero fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn min_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { min_f64_fix(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::min_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise IEEE maximum of two `f64` slices (AVX2 plus
/// fixups matching the scalar reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn max_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { max_f64_fix(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::max_f64_elem(lhs[i], rhs[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f32` slice (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn abs_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(0x7fff_ffff) }) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let sv = unsafe { _mm256_loadu_ps(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_ps(sv, mask) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::abs_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f32` slice (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn neg_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f32() };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let sv = unsafe { _mm256_loadu_ps(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_ps(sv, mask) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::neg_f32_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f32` slice (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let sv = unsafe { _mm256_loadu_ps(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sqrt_ps(sv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f32(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact absolute value of an `f64` slice (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn abs_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi64x(0x7fff_ffff_ffff_ffff) }) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let sv = unsafe { _mm256_loadu_pd(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_pd(sv, mask) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::abs_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the bit-exact negation of an `f64` slice (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn neg_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mask = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f64() };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let sv = unsafe { _mm256_loadu_pd(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_pd(sv, mask) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::neg_f64_elem(src[i]);
        i += 1;
    }
}

/// Computes the correctly rounded square root of an `f64` slice (AVX2).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let sv = unsafe { _mm256_loadu_pd(sp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sqrt_pd(sv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::sqrt_f64(src[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f32` slices with hardware FMA (single
/// rounding, bit-identical to the scalar `mul_add` reference).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fma_f32_slice(lhs: &[f32], rhs: &[f32], addend: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_ps(lp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_ps(rp) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let cp = unsafe { addend.as_ptr().add(i) };
        // SAFETY: `cp` is valid for an 8-element unaligned read.
        let cv = unsafe { _mm256_loadu_ps(cp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_ps(lv, rv, cv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, r) };
        i += 8;
    }
    while i < n {
        dst[i] = super::scalar::fma_f32_elem(lhs[i], rhs[i], addend[i]);
        i += 1;
    }
}

/// Computes `a * b + c` for `f64` slices with hardware FMA.
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fma_f64_slice(lhs: &[f64], rhs: &[f64], addend: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_pd(lp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_pd(rp) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let cp = unsafe { addend.as_ptr().add(i) };
        // SAFETY: `cp` is valid for a 4-element unaligned read.
        let cv = unsafe { _mm256_loadu_pd(cp) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_pd(lv, rv, cv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, r) };
        i += 4;
    }
    while i < n {
        dst[i] = super::scalar::fma_f64_elem(lhs[i], rhs[i], addend[i]);
        i += 1;
    }
}

/// Adds two `i32` slices elementwise (wrapping, AVX2 `vpaddd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i32` slices elementwise (wrapping, AVX2 `vpsubd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sub_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i32` slices elementwise (wrapping, AVX2 `vpmulld`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mul_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mullo_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `i32` slices (AVX2 `vpminsd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn min_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_min_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i32` slices (AVX2 `vpmaxsd`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn max_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_max_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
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
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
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
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sub_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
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
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mul_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mullo_epi32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
        i += 1;
    }
}

/// Takes the elementwise minimum of two `u32` slices (AVX2 `vpminud`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn min_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_min_epu32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u32` slices (AVX2 `vpmaxud`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn max_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for an 8-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for an 8-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_max_epu32(lv, rv) };
        // SAFETY: `i + 8 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 8;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Adds two `i64` slices elementwise (wrapping, AVX2 `vpaddq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi64(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_add(rhs[i]);
        i += 1;
    }
}

/// Subtracts two `i64` slices elementwise (wrapping, AVX2 `vpsubq`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sub_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_epi64(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = lhs[i].wrapping_sub(rhs[i]);
        i += 1;
    }
}

/// Multiplies two `i64` slices elementwise (wrapping; scalar loop, AVX2 has
/// no packed 64-bit multiply).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mul_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    for i in 0..dst.len() {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
    }
}

/// Takes the elementwise minimum of two `i64` slices (`vpcmpgtq` + blend;
/// AVX2 has no packed signed 64-bit min).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn min_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpgt_epi64(lv, rv) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_epi8(lv, rv, gt) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `i64` slices (`vpcmpgtq` + blend).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn max_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpgt_epi64(rv, lv) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_epi8(lv, rv, gt) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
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
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi64(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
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
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sub_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_epi64(lv, rv) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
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
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn mul_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    for i in 0..dst.len() {
        dst[i] = lhs[i].wrapping_mul(rhs[i]);
    }
}

/// Takes the elementwise minimum of two `u64` slices (sign-bit bias +
/// signed compare/blend).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn min_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let bias = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi64x(i64::MIN) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let ba = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(lv, bias) };
        let bb = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(rv, bias) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpgt_epi64(ba, bb) };
        let br = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_epi8(ba, bb, gt) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(br, bias) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] < rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Takes the elementwise maximum of two `u64` slices (sign-bit bias +
/// signed compare/blend).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn max_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) {
    let n = dst.len();
    let bias = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi64x(i64::MIN) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let lp = unsafe { lhs.as_ptr().add(i) };
        // SAFETY: `lp` is valid for a 4-element unaligned read.
        let lv = unsafe { _mm256_loadu_si256(lp.cast::<__m256i>()) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let rp = unsafe { rhs.as_ptr().add(i) };
        // SAFETY: `rp` is valid for a 4-element unaligned read.
        let rv = unsafe { _mm256_loadu_si256(rp.cast::<__m256i>()) };
        let ba = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(lv, bias) };
        let bb = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(rv, bias) };
        let gt = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpgt_epi64(bb, ba) };
        let br = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_epi8(ba, bb, gt) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_xor_si256(br, bias) };
        // SAFETY: `i + 4 <= n` and the caller contract gives all slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_si256(dp.cast::<__m256i>(), r) };
        i += 4;
    }
    while i < n {
        dst[i] = if lhs[i] > rhs[i] { lhs[i] } else { rhs[i] };
        i += 1;
    }
}

/// Computes `exp` for an `f32` slice (AVX2 fast path on `[-87, 87]`, scalar
/// fallback elsewhere; see the SSE4.2 module).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let inv_ln2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(INV_LN2_F32) };
    let ln2_hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(LN2_HI_F32) };
    let ln2_lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(LN2_LO_F32) };
    let bias127 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(127) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm256_loadu_ps(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_round_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(x, inv_ln2) }, _MM_FROUND_TO_NEAREST_INT) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtps_epi32(kf) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, ln2_hi) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, ln2_lo) },
        ) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { exp_poly_f32(r) };
        let scale_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_slli_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi32(ki, bias127) }, 23) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(scale_bits) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(p, scale) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !exp_f32_fast(src[j]) {
                dst[j] = crate::transcendental::exp_f32(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::exp_f32(src[i]);
        i += 1;
    }
}

/// Computes `exp` for an `f64` slice (AVX2 fast path on `[-700, 709]`).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let inv_ln2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(INV_LN2_F64) };
    let ln2_hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(LN2_HI_F64) };
    let ln2_lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(LN2_LO_F64) };
    let ln2_lo2 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(LN2_LO2_F64) };
    let bias1023 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi64x(1023) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let x = unsafe { _mm256_loadu_pd(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_round_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(x, inv_ln2) }, _MM_FROUND_TO_NEAREST_INT) };
        let ki32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtpd_epi32(kf) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, ln2_hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, ln2_lo) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, ln2_lo2) },
        ) };
        let mut acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::EXP_COEFF[12]) };
        let mut k = 11usize;
        loop {
            acc = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_pd(acc, r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::EXP_COEFF[k]) }) };
            if k == 0 {
                break;
            }
            k -= 1;
        }
        let ki64 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtepi32_epi64(ki32) };
        let scale_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_slli_epi64(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi64(ki64, bias1023) }, 52) };
        let scale = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_pd(scale_bits) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(acc, scale) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 4 {
            if !exp_f64_fast(src[j]) {
                dst[j] = crate::transcendental::exp_f64(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::exp_f64(src[i]);
        i += 1;
    }
}

/// Computes `ln` for an `f32` slice (AVX2 fast path for positive normals).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn log_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm256_loadu_ps(sp) };
        let bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castps_si256(x) };
        let e = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_epi32(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_srai_epi32(bits, 23) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(127) }) };
        let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_or_si256(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_si256(bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(0x007f_ffff) }) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(0x3f80_0000) },
        ) };
        let mut m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(mant_bits) };
        let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_ps::<{ _CMP_GT_OQ }>(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(SQRT2_F32) }) };
        let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_epi32(
            e,
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_si256(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castps_si256(over) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(1) }) },
        ) };
        m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(
            m,
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(1.0) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(0.5) }, over) },
        ) };
        let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(1.0) }) };
        let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_div_ps(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(2.0) }) }) };
        let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(s, s) };
        let p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { log_poly_f32(z) };
        let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtepi32_ps(e_adj) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(2.0) }, s) }, p) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(LN2_F32) }) },
        ) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !log_f32_fast(src[j]) {
                dst[j] = crate::transcendental::log_f32(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::log_f32(src[i]);
        i += 1;
    }
}

/// Computes one 128-bit half of the `f64` log fast path (used for the
/// `AVX2` 256-bit loop, which lacks a packed epi64-to-pd convert).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_f64_half(x: __m128d) -> __m128d {
    let bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_castpd_si128(x) };
    // Biased exponent via odd 32-bit lanes (see the SSE4.2 module: the
    // epi64 shift/convert intrinsics lower to AVX512VL/DQ forms here).
    let e_odd = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_sub_epi32(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_and_si128(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_srli_epi32(bits, 20) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi32(0x7ff) }) },
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi32(1023) },
    ) };
    let mant_bits = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_or_si128(
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_and_si128(bits, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi64x(0x000f_ffff_ffff_ffff) }) },
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi64x(0x3ff0_0000_0000_0000) },
    ) };
    let mut m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_castsi128_pd(mant_bits) };
    let over = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_cmpgt_pd(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(core::f64::consts::SQRT_2) }) };
    let e_adj = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_add_epi32(
        e_odd,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_and_si128(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_castpd_si128(over) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi32(1) }) },
    ) };
    m = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_mul_pd(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_blendv_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(1.0) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(0.5) }, over) }) };
    let t = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_sub_pd(m, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(1.0) }) };
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_div_pd(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_add_pd(t, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(2.0) }) }) };
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_mul_pd(s, s) };
    let mut p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(LOG_SER_F64[11]) };
    let mut k = 10usize;
    loop {
        p = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_fmadd_pd(p, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_pd(LOG_SER_F64[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    // Gather odd lanes (exponents) into the low two 32-bit lanes.
    let gathered = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_shuffle_epi32::<0b11_01_11_01>(e_adj) };
    let ef = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_cvtepi32_pd(gathered) };
    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
    unsafe {
        _mm_add_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe {
                _mm_add_pd(
                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
                    unsafe {
                        _mm_mul_pd(
                            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
                            unsafe {
                                _mm_mul_pd(
                                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
                                    unsafe { _mm_set1_pd(2.0) },
                                    s,
                                )
                            },
                            p,
                        )
                    },
                    /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
                    unsafe {
                        _mm_mul_pd(
                            ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
                            unsafe { _mm_set1_pd(LN2_HI_F64) },
                        )
                    },
                )
            },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe {
                _mm_mul_pd(
                    ef, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
                    unsafe { _mm_set1_pd(LN2_LO_F64) },
                )
            },
        )
    }
}

/// Computes `ln` for an `f64` slice (two 128-bit halves per 256-bit load).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn log_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let x = unsafe { _mm256_loadu_pd(sp) };
        let lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castpd256_pd128(x) };
        let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_extractf128_pd::<1>(x) };
        let r_lo = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { log_f64_half(lo) };
        let r_hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { log_f64_half(hi) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_insertf128_pd::<1>(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castpd128_pd256(r_lo) }, r_hi) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 4 {
            if !log_f64_fast(src[j]) {
                dst[j] = crate::transcendental::log_f64(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::log_f64(src[i]);
        i += 1;
    }
}

/// `sin`/`cos` quadrant selection for `f32` (AVX2).
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_cos_select_f32(r: __m256, q: __m256i, want_cos: bool) -> __m256 {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(r, r) };
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(r, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_poly_f32(z) }) };
    let c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { cos_poly_f32(z) };
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f32() };
    let (v0, v1, v2, v3) = if want_cos {
        (
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_ps(s, neg) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_ps(c, neg) },
            s,
        )
    } else {
        (
            s,
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_ps(s, neg) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_ps(c, neg) },
        )
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_ps(
        res,
        v1,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi32(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(1) }) }) },
    ) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_ps(
        res,
        v2,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi32(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(2) }) }) },
    ) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_ps(
        res,
        v3,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_castsi256_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmpeq_epi32(q, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(3) }) }) },
    ) };
    res
}

/// Computes `sin` for an `f32` slice (AVX2 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sin_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(TWO_OVER_PI_F32) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(crate::coeffs::PI_OVER_2_F32_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(crate::coeffs::PI_OVER_2_F32_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(crate::coeffs::PI_OVER_2_F32_LOW) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm256_loadu_ps(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_round_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(x, inv) }, _MM_FROUND_TO_NEAREST_INT) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, low) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtps_epi32(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_si256(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, false) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !trig_f32_fast(src[j]) || dst[j].abs() < 0.25 {
                // Near-zero results lose relative precision in the f32 polynomial;
                // repair those lanes with the accurate scalar reduction.
                dst[j] = crate::transcendental::sin_f32(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::sin_f32(src[i]);
        i += 1;
    }
}

/// Computes `cos` for an `f32` slice (AVX2 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn cos_f32_slice(src: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(TWO_OVER_PI_F32) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(crate::coeffs::PI_OVER_2_F32_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(crate::coeffs::PI_OVER_2_F32_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_ps(crate::coeffs::PI_OVER_2_F32_LOW) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an 8-element unaligned read.
        let x = unsafe { _mm256_loadu_ps(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_round_ps(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(x, inv) }, _MM_FROUND_TO_NEAREST_INT) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_ps(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_ps(kf, low) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtps_epi32(kf) };
        let q = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_and_si256(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_epi32(3) }) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f32(r, q, true) };
        // SAFETY: `i + 8 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an 8-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_ps(dp, res) };
        let mut j = i;
        while j < i + 8 {
            if !trig_f32_fast(src[j]) || dst[j].abs() < 0.25 {
                // Near-zero results lose relative precision in the f32 polynomial;
                // repair those lanes with the accurate scalar reduction.
                dst[j] = crate::transcendental::cos_f32(src[j]);
            }
            j += 1;
        }
        i += 8;
    }
    while i < n {
        dst[i] = crate::transcendental::cos_f32(src[i]);
        i += 1;
    }
}

/// `sin`/`cos` quadrant selection for `f64` (AVX2). Quadrant masks are
/// built from float compares on the converted quadrant values.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
#[target_feature(enable = "avx2,fma")]
unsafe fn sin_cos_select_f64(r: __m256d, qpd: __m256d, want_cos: bool) -> __m256d {
    let z = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(r, r) };
    let mut sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::SIN_KERNEL[7]) };
    let mut k = 6usize;
    loop {
        sp = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_pd(sp, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::SIN_KERNEL[k]) }) };
        if k == 0 {
            break;
        }
        k -= 1;
    }
    let s = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(r, sp) };
    let mut c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::COS_KERNEL[8]) };
    let mut k2 = 7usize;
    loop {
        c = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_fmadd_pd(c, z, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::COS_KERNEL[k2]) }) };
        if k2 == 0 {
            break;
        }
        k2 -= 1;
    }
    let neg = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sign_mask_f64() };
    let (v0, v1, v2, v3) = if want_cos {
        (
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_pd(s, neg) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_pd(c, neg) },
            s,
        )
    } else {
        (
            s,
            c, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_pd(s, neg) }, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
            unsafe { _mm256_xor_pd(c, neg) },
        )
    };
    let mut res = v0;
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_pd(
        res,
        v1,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(qpd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(1.0) }) },
    ) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_pd(
        res,
        v2,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(qpd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(2.0) }) },
    ) };
    res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_blendv_pd(
        res,
        v3,
        /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cmp_pd::<{ _CMP_EQ_OQ }>(qpd, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(3.0) }) },
    ) };
    res
}

/// Computes `sin` for an `f64` slice (AVX2 Cody-Waite fast path; larger
/// arguments fall back per lane to the Payne-Hanek scalar kernel).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sin_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(core::f64::consts::FRAC_2_PI) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::PI_OVER_2_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::PI_OVER_2_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::PI_OVER_2_LOW) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let x = unsafe { _mm256_loadu_pd(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_round_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(x, inv) }, _MM_FROUND_TO_NEAREST_INT) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, low) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtpd_epi32(kf) };
        let q32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_and_si128(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi32(3) }) };
        let qpd = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtepi32_pd(q32) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, qpd, false) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 4 {
            if !trig_f64_fast(src[j]) {
                dst[j] = crate::transcendental::sin_f64(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::sin_f64(src[i]);
        i += 1;
    }
}

/// Computes `cos` for an `f64` slice (AVX2 Cody-Waite fast path).
///
/// # Safety
///
/// The caller must guarantee equal slice lengths and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn cos_f64_slice(src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let inv = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(core::f64::consts::FRAC_2_PI) };
    let hi = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::PI_OVER_2_HI) };
    let mid = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::PI_OVER_2_MID) };
    let low = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_set1_pd(crate::coeffs::PI_OVER_2_LOW) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-element unaligned read.
        let x = unsafe { _mm256_loadu_pd(sp) };
        let kf = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_round_pd(/* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(x, inv) }, _MM_FROUND_TO_NEAREST_INT) };
        let r = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_sub_pd(x, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, hi) }) },
                /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, mid) },
            ) },
            /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_mul_pd(kf, low) },
        ) };
        let ki = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtpd_epi32(kf) };
        let q32 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_and_si128(ki, /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm_set1_epi32(3) }) };
        let qpd = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_cvtepi32_pd(q32) };
        let res = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { sin_cos_select_f64(r, qpd, true) };
        // SAFETY: `i + 4 <= n` and the caller contract gives both slices length `n`.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-element unaligned write; `dst` is exclusive.
        unsafe { _mm256_storeu_pd(dp, res) };
        let mut j = i;
        while j < i + 4 {
            if !trig_f64_fast(src[j]) {
                dst[j] = crate::transcendental::cos_f64(src[j]);
            }
            j += 1;
        }
        i += 4;
    }
    while i < n {
        dst[i] = crate::transcendental::cos_f64(src[i]);
        i += 1;
    }
}

/// Canonical 8-lane block sum for `f32`: one 8-lane vector accumulator.
///
/// # Safety
///
/// The caller must guarantee `src.len() <= BASE` and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[must_use]
pub unsafe fn sum_f32_block(src: &[f32]) -> f32 {
    let n = src.len();
    let mut acc_v = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_ps() };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p = unsafe { src.as_ptr().add(i) };
        // SAFETY: `p` is valid for an 8-element unaligned read.
        let v = unsafe { _mm256_loadu_ps(p) };
        acc_v = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_ps(acc_v, v) };
        i += 8;
    }
    let mut acc = [0.0f32; 8];
    // SAFETY: `acc` is a valid 8-element stack array for an 8-element store.
    unsafe { _mm256_storeu_ps(acc.as_mut_ptr(), acc_v) };
    while i < n {
        acc[i & 7] += src[i];
        i += 1;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}

/// Canonical 8-lane block sum for `f64`: two 4-lane vectors = 8 lanes.
///
/// # Safety
///
/// The caller must guarantee `src.len() <= BASE` and AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[must_use]
pub unsafe fn sum_f64_block(src: &[f64]) -> f64 {
    let n = src.len();
    let mut acc0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_pd() };
    let mut acc1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_setzero_pd() };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= BASE` and `src` has length `n`.
        let p0 = unsafe { src.as_ptr().add(i) };
        // SAFETY: `p0` is valid for a 4-element unaligned read.
        let v0 = unsafe { _mm256_loadu_pd(p0) };
        // SAFETY: `i + 8 <= n`, so `i + 4` is in bounds for a 4-element read.
        let p1 = unsafe { src.as_ptr().add(i + 4) };
        // SAFETY: `p1` is valid for a 4-element unaligned read.
        let v1 = unsafe { _mm256_loadu_pd(p1) };
        acc0 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_pd(acc0, v0) };
        acc1 = /* SAFETY: target_feature operation; the enclosing kernel only runs after the dispatcher verified the matching CPU features */
unsafe { _mm256_add_pd(acc1, v1) };
        i += 8;
    }
    let mut acc = [0.0f64; 8];
    // SAFETY: `acc` is a valid 8-element stack array for a 4-element store.
    unsafe { _mm256_storeu_pd(acc.as_mut_ptr(), acc0) };
    // SAFETY: `acc.as_mut_ptr().add(4)` is within the 8-element array.
    let hi_ptr = unsafe { acc.as_mut_ptr().add(4) };
    // SAFETY: `hi_ptr` is valid for a 4-element unaligned store.
    unsafe { _mm256_storeu_pd(hi_ptr, acc1) };
    while i < n {
        acc[i & 7] += src[i];
        i += 1;
    }
    let t0 = (acc[0] + acc[4]) + (acc[1] + acc[5]);
    let t1 = (acc[2] + acc[6]) + (acc[3] + acc[7]);
    t0 + t1
}
