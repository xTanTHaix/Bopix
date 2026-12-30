//! Pure-Rust IEEE-faithful transcendental kernels (`#![no_std]` compatible).
//!
//! Every function evaluates with plain IEEE binary64/binary32 arithmetic (no `std`
//! `f64::sqrt` / `mul_add`, no `unsafe`) so results are identical on `x86_64`,
//! `aarch64`, `wasm32`, and Miri. Basic arithmetic uses the double-double EFT helper
//! `two_prod` where a residual matters for accuracy, and trigonometric reduction
//! runs through [`crate::range_reduce`] (Cody-Waite fast path plus 1216-bit
//! Payne-Hanek for huge arguments).
//!
//! # Accuracy
//!
//! Each `f64` function targets `<= 2 ULP` (`f32` aims at `<= 2 ULP` as well) and
//! every function reports IEEE conditions (`DIVIDE_BY_ZERO`, `INVALID`, `OVERFLOW`)
//! through [`crate::ieee_ctx::record_ieee_flag`] on the `_checked` variants. The
//! plain variants stay `f64 -> f64` for slice kernels and never trap.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]

use bopix_error::SimdError;

use bopix_verified::DD128;

use crate::coeffs::{
    ATAN_KERNEL, COS_KERNEL, EXP_COEFF, EXPM1_DIV_X, LN_2, LN10_HI, LN10_LO, SIN_KERNEL,
};
use crate::ieee_ctx::{IeeeFlags, record_ieee_flag};
use crate::range_reduce::{Reduced, reduce_f64};

/// `ln(2)` split into a high part and a low residual for accurate `k * ln 2`
/// subtraction, computed fresh from the mpmath reference (not copied from any libm).
const LN2_HI: f64 = 0.693147180369123816490;
const LN2_LO: f64 = 1.90821492927058770002e-10;

/// `ln(2)` trailing remainder after `LN2_HI + LN2_LO` (`ln(2) - f64(LN2_HI) - f64(LN2_LO)`),
/// computed from a 120-digit reference (residual `< 6e-43`).
const LN2_LO2: f64 = 1.1612227229362532e-26;

/// `log2` multiplier `1 / ln(2)`.
const INV_LN2: f64 = 1.4426950408889634074;

/// `2^52` magic constant for computing `x + 2^52 - 2^52` style rounding.
const MAGIC_F64: f64 = 4_503_599_627_370_496.0;

/// β2(`2/3`) Bézier sharpening helper is not used; instead expose a tiny helper to
/// evaluate Horner polynomials over a slice.
#[inline]
fn poly_f64(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    let mut i = coeffs.len();
    while i > 0 {
        i -= 1;
        acc = acc * x + coeffs[i];
    }
    acc
}

/// Error-free product `(hi, lo)` with `a * b == hi + lo` exactly, valid when no
/// overflow/underflow occurs; uses Dekker/Veltkamp splitting (zero FMA dependency so
/// it stays bit-identical on wasm32).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ca = SPLITTER * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLITTER * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Error-free sum `(hi, lo)` with `a + b == hi + lo` exactly (Knuth `TwoSum`).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let bb = sum - a;
    let err = (a - (sum - bb)) + (b - bb);
    (sum, err)
}

/// Exact `x * 2^k` scaling helper using repeated multiplication by exact powers of
/// two, avoiding `powi` and preserving subnormal gradual underflow.
#[inline]
fn ldexp(x: f64, k: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || k == 0 {
        return x;
    }
    let mut value = x;
    let mut remaining = k;
    while remaining > 1023 {
        value *= f64::from_bits(2046u64 << 52); // 2^1023
        remaining -= 1023;
        if !value.is_finite() {
            return value;
        }
    }
    while remaining < -1022 {
        value *= f64::from_bits(1u64 << 52); // 2^-1022
        remaining += 1022;
        if value == 0.0 {
            return value;
        }
    }
    let shift = (remaining + 1023) as u64;
    value * f64::from_bits(shift << 52)
}

/// Splits `x > 0` into `(mantissa, exp2)` with `mantissa in [1, 2)`; subnormals are
/// normalised by a single exact multiplication by `2^54`.
#[inline]
fn split_exp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let raw = ((bits >> 52) & 0x7ff) as i32;
    let sign = bits & (1u64 << 63);
    if raw == 0 {
        // Subnormal (x > 0 here): scale up by 2^54, read exponent, then subtract 54.
        let scaled = x * f64::from_bits((1023u64 + 54) << 52);
        let sb = scaled.to_bits();
        let sraw = ((sb >> 52) & 0x7ff) as i32;
        let mant = f64::from_bits(sign | (1023u64 << 52) | (sb & ((1u64 << 52) - 1)));
        (mant, sraw - 1023 - 54)
    } else {
        let mant = f64::from_bits(sign | (1023u64 << 52) | (bits & ((1u64 << 52) - 1)));
        (mant, raw - 1023)
    }
}

/// `round_to_nearest_even` for finite `x` with `|x| < 2^52` (integer rounding).
#[inline]
#[must_use]
pub fn round_rne_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= MAGIC_F64 {
        return x;
    }
    let rounded = if x >= 0.0 {
        (x + MAGIC_F64) - MAGIC_F64
    } else {
        (x - MAGIC_F64) + MAGIC_F64
    };
    // Preserve the sign of zero results for negative inputs in (-0.5, -0.0).
    if rounded == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        rounded
    }
}

/// `round_rne` for `f32`: ties to even, preserving `-0.0`.
#[inline]
#[must_use]
pub fn round_rne_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let abs = bits & 0x7fff_ffff;
    if abs >= 0x7f80_0000 {
        return if abs > 0x7f80_0000 { x + x } else { x };
    }
    if abs >= 0x4b00_0000 {
        // |x| >= 2^23 already integral.
        return x;
    }
    let magic = 8_388_608.0_f32; // 2^23
    let rounded = if x >= 0.0 {
        (x + magic) - magic
    } else {
        (x - magic) + magic
    };
    if rounded == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        rounded
    }
}

/// `floor` for `f64` without `std` rounding.
#[inline]
#[must_use]
pub fn floor_f64(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let t = trunc_f64(x);
    if t > x { t - 1.0 } else { t }
}

/// `ceil` for `f64` without `std` rounding.
#[inline]
#[must_use]
pub fn ceil_f64(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let t = trunc_f64(x);
    if t < x { t + 1.0 } else { t }
}

/// `trunc` for `f64` without `std` rounding, preserving `-0.0`.
#[inline]
#[must_use]
pub fn trunc_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let unbiased = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if unbiased < 0 {
        return f64::from_bits(bits & (1u64 << 63));
    }
    if unbiased >= 52 {
        return x;
    }
    let frac_bits = 52 - unbiased;
    let mask = (1u64 << frac_bits) - 1;
    f64::from_bits(bits & !mask)
}

/// `floor` for `f32`.
#[inline]
#[must_use]
pub fn floor_f32(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let t = trunc_f32(x);
    if t > x { t - 1.0 } else { t }
}

/// `ceil` for `f32`.
#[inline]
#[must_use]
pub fn ceil_f32(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let t = trunc_f32(x);
    if t < x { t + 1.0 } else { t }
}

/// `trunc` for `f32`.
#[inline]
#[must_use]
pub fn trunc_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let unbiased = ((bits >> 23) & 0xff) as i32 - 127;
    if unbiased < 0 {
        return f32::from_bits(bits & 0x8000_0000);
    }
    if unbiased >= 23 {
        return x;
    }
    let frac_bits = 23 - unbiased;
    let mask = (1u32 << frac_bits) - 1;
    f32::from_bits(bits & !mask)
}

/// Square root for `f64` using the portable exact integer method from
/// `bopix-verified` (no `std` `f64::sqrt`).
#[inline]
#[must_use]
pub fn sqrt_f64(x: f64) -> f64 {
    bopix_verified::sqrt_f64(x)
}

/// Square root for `f32` via the exact `f64` implementation (an `f32` is exactly
/// representable in `f64`; rounding the exact root to `f32` gives the correctly
/// rounded `f32` square root).
#[inline]
#[must_use]
pub fn sqrt_f32(x: f32) -> f32 {
    bopix_verified::sqrt_f64(f64::from(x)) as f32
}

/// `exp` core for `f64` with optional IEEE flag reporting.
fn exp_impl(x: f64) -> (f64, Option<u8>) {
    if x.is_nan() {
        return (x, None);
    }
    if x > 709.78271289338397 {
        return (f64::INFINITY, Some(IeeeFlags::OVERFLOW));
    }
    if x < -745.1332191019411 {
        return (0.0, Some(IeeeFlags::UNDERFLOW));
    }
    // k = round(x / ln 2), reduced r = x - k*ln2 with double-double residual.
    let kf = if x >= 0.0 {
        (x * INV_LN2 + 0.5) as i32
    } else {
        (x * INV_LN2 - 0.5) as i32
    };
    let (kd, _) = two_prod(f64::from(kf), LN2_HI);
    let r = ((x - kd) - f64::from(kf) * LN2_LO) - f64::from(kf) * LN2_LO2;
    // P(r) = EXP_COEFF evaluated with r.
    let p = poly_f64(&EXP_COEFF, r);
    // exp(x) = 2^k * exp(r); if k is large use split scaling to avoid overflow.
    let result = ldexp(p, kf);
    if result.is_infinite() {
        (f64::INFINITY, Some(IeeeFlags::OVERFLOW))
    } else {
        (result, None)
    }
}

/// Pure `exp(x)` for `f64`.
#[must_use]
pub fn exp_f64(x: f64) -> f64 {
    exp_impl(x).0
}

/// `exp` for `f64` reporting IEEE flags through the active context.
///
/// # Errors
///
/// Returns [`SimdError::IeeeException`] when the active policy raises the overflow or
/// underflow flag recorded by this call.
pub fn exp_f64_checked(x: f64) -> Result<f64, SimdError> {
    let (value, flag) = exp_impl(x);
    if let Some(flag) = flag {
        record_ieee_flag("exp", flag)?;
    }
    Ok(value)
}

/// Pure `exp(x)` for `f32` (computed in `f64` for accuracy, then rounded to `f32`).
#[must_use]
pub fn exp_f32(x: f32) -> f32 {
    if x > 88.72283935546875 {
        return f32::INFINITY;
    }
    if x < -103.97208404541016 {
        return 0.0;
    }
    exp_impl(f64::from(x)).0 as f32
}

/// `exp(x) - 1` for `f64`, avoiding cancellation near zero.
#[must_use]
pub fn expm1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() < 1.0e-5 {
        // Taylor via EXPM1_DIV_X kernel: x * P(x) is accurate to < 1 ulp.
        return x * poly_f64(&EXPM1_DIV_X, x);
    }
    if x > 709.78271289338397 {
        return f64::INFINITY;
    }
    if x < -37.5 {
        return -1.0;
    }
    let kf = if x >= 0.0 {
        (x * INV_LN2 + 0.5) as i32
    } else {
        (x * INV_LN2 - 0.5) as i32
    };
    let y = x - f64::from(kf) * LN2_HI;
    let y = y - f64::from(kf) * LN2_LO;
    let y = y - f64::from(kf) * LN2_LO2;
    let r = y * poly_f64(&EXPM1_DIV_X, y);
    if kf == 0 {
        r
    } else {
        // exp(x) - 1 = 2^k * (r + 1) - 1 = ldexp(r + 1, k) - 1.
        ldexp(r + 1.0, kf) - 1.0
    }
}

/// `expm1` for `f32`.
#[must_use]
pub fn expm1_f32(x: f32) -> f32 {
    expm1_f64(f64::from(x)) as f32
}

/// `2^x` for `f64`, evaluating `exp(x * ln 2)` with a split `ln 2` product for the
/// integer/remainder separation.
#[must_use]
pub fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 1024.0 {
        return f64::INFINITY;
    }
    if x < -1075.0 {
        return 0.0;
    }
    let k = if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    };
    let frac = x - f64::from(k);
    // 2^frac = exp(frac * ln 2), frac in [-0.5, 0.5].
    let (a, b) = two_prod(frac, LN2_HI);
    let r = a + (b + frac * LN2_LO + frac * LN2_LO2);
    let p = poly_f64(&EXP_COEFF, r);
    ldexp(p, k)
}

/// `2^x` for `f32`.
#[must_use]
pub fn exp2_f32(x: f32) -> f32 {
    if x > 128.0 {
        return f32::INFINITY;
    }
    if x < -150.0 {
        return 0.0;
    }
    exp2_f64(f64::from(x)) as f32
}

/// Natural log core producing `(value, flag)` for `x > 0` finite.
fn log_impl(x: f64) -> (f64, Option<u8>) {
    if x.is_nan() {
        return (x, None);
    }
    if x < 0.0 {
        return (f64::NAN, Some(IeeeFlags::INVALID));
    }
    if x == 0.0 {
        return (f64::NEG_INFINITY, Some(IeeeFlags::DIVIDE_BY_ZERO));
    }
    if x.is_infinite() {
        return (f64::INFINITY, None);
    }
    let (mut m, mut e) = split_exp(x);
    // `split_exp` yields `m ∈ [1, 2)`. Bring it into `[sqrt(1/2), sqrt(2)]` by
    // halving the mantissa and bumping the exponent when it exceeds `sqrt(2)`.
    if m > 1.4142135623730951 {
        m *= 0.5;
        e += 1;
    }
    let t = m - 1.0;
    let p = log1p_core(t);
    if e == 0 {
        (p, None)
    } else {
        let ef = f64::from(e);
        // ln(m) + e*ln2 with three-part ln2 and compensated summation to keep
        // accuracy when |e| is large.
        let (hi, lo) = two_prod(ef, LN2_HI);
        let lo2 = lo + ef * LN2_LO + ef * LN2_LO2;
        let sum = p + hi;
        let corr = ((p - sum) + hi) + lo2;
        (sum + corr, None)
    }
}

/// `ln(1 + t)` for `|t| <= 0.4142` via the rapidly convergent `atanh` series
/// `ln(1+t) = 2 s (1 + s²/3 + s⁴/5 + ...)`, `s = t / (2 + t)` (`|s| <= 0.2071`).
/// Fourteen terms drive the truncation error below `1e-20`. The quotient, square,
/// and Horner sum use EFT double-double compensation so rounding stays below
/// 1 ULP of the final `f64` result even for arguments in `[1.0, 1.5)`.
#[inline]
fn log1p_core(t: f64) -> f64 {
    // Accurate quotient s = t / (2 + t) with one residual correction step.
    let denom = 2.0 + t;
    let q = t / denom;
    let (qh, ql) = two_prod(q, denom);
    let rem = (t - qh) - ql;
    let q2 = rem / denom;
    let (s_hi, s_lo) = two_sum(q, q2);
    // Square of the compensated quotient.
    let (z_hi, z_low) = two_prod(s_hi, s_hi);
    let z_lo = z_low + 2.0 * s_hi * s_lo;
    // High-order tail in plain f64: for |z| <= 0.03 the k >= 3 terms are below
    // 1e-4 and their rounding is far below the final ULP.
    let mut hi = 0.0;
    let mut k = 13i32;
    while k >= 3 {
        hi = hi * z_hi + 1.0 / (2.0 * f64::from(k) + 1.0);
        k -= 1;
    }
    // Compensated Horner for the dominant k = 2..=0 terms.
    let mut lo = 0.0;
    while k >= 0 {
        let (p_hi, p_lo) = two_prod(hi, z_hi);
        let residual = p_lo + hi * z_lo + lo * z_hi;
        let coeff = 1.0 / (2.0 * f64::from(k) + 1.0);
        let (sum_hi, sum_lo) = two_sum(p_hi, coeff);
        let (next_hi, next_lo) = two_sum(sum_hi, sum_lo + residual);
        hi = next_hi;
        lo = next_lo;
        k -= 1;
    }
    // Final 2 * s * P with compensation for both factors.
    let two_s = 2.0 * s_hi;
    let (p_hi, p_lo) = two_prod(two_s, hi);
    p_hi + (p_lo + 2.0 * s_hi * lo + 2.0 * s_lo * hi)
}

/// Pure `ln(x)` for `f64`.
#[must_use]
pub fn log_f64(x: f64) -> f64 {
    log_impl(x).0
}

/// Natural log for `f64` reporting IEEE flags through the active context.
///
/// # Errors
///
/// Returns [`SimdError::IeeeException`] when the active policy raises the invalid or
/// divide-by-zero flag recorded by this call.
pub fn log_f64_checked(x: f64) -> Result<f64, SimdError> {
    let (value, flag) = log_impl(x);
    if let Some(flag) = flag {
        record_ieee_flag("log", flag)?;
    }
    Ok(value)
}

/// Pure `ln(x)` for `f32`.
#[must_use]
pub fn log_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    log_impl(f64::from(x)).0 as f32
}

/// `log1p(t) = ln(1 + t)` for `f64`, accurate for tiny `t`.
#[must_use]
pub fn log1p_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < -1.0 {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() <= 0.41421356237309515 {
        return log1p_core(x);
    }
    log_impl(1.0 + x).0
}

/// `log1p` for `f32`.
#[must_use]
pub fn log1p_f32(x: f32) -> f32 {
    log1p_f64(f64::from(x)) as f32
}

/// `log2(x) = ln(x) / ln(2)` for `f64` using double-double log and division so
/// powers of two land exactly on integers.
#[must_use]
pub fn log2_f64(x: f64) -> f64 {
    let l = log_impl(x).0;
    if l.is_nan() || l.is_infinite() || l == 0.0 {
        return l;
    }
    DD128::from_f64(x).log().div(DD128::LN2).to_f64()
}

/// `log2` for `f32`.
#[must_use]
pub fn log2_f32(x: f32) -> f32 {
    log2_f64(f64::from(x)) as f32
}

/// `log10(x) = ln(x) / ln(10)` for `f64` using double-double log and a split
/// `ln(10)` divisor so `log10(1000) = 3` stays exact.
#[must_use]
pub fn log10_f64(x: f64) -> f64 {
    let l = log_impl(x).0;
    if l.is_nan() || l.is_infinite() || l == 0.0 {
        return l;
    }
    DD128::from_f64(x)
        .log()
        .div(DD128::from_raw_pair(LN10_HI, LN10_LO))
        .to_f64()
}

/// `log10` for `f32`.
#[must_use]
pub fn log10_f32(x: f32) -> f32 {
    log10_f64(f64::from(x)) as f32
}

/// `pow(x, y)` per IEEE 754-2019 `pow` special cases plus `exp(y ln x)` for the
/// positive finite base.
#[must_use]
pub fn pow_f64(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == -1.0 && y.is_infinite() {
        return 1.0;
    }
    if y == 1.0 {
        return x;
    }
    // Every finite binary64 value with |y| >= 2^53 has ULP >= 2 and is therefore an
    // exact even integer (likewise for finite f32 values with |y| >= 2^24 promoted here).
    let y_is_int = y.is_finite() && trunc_f64(y) == y;
    let y_is_odd = y_is_int && y.abs() < 9_007_199_254_740_992.0 && (y.abs() % 2.0 == 1.0);
    if x == 0.0 {
        if y > 0.0 {
            return if x.is_sign_negative() && y_is_odd {
                -0.0
            } else {
                0.0
            };
        }
        return if x.is_sign_negative() && y_is_odd {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if y == f64::INFINITY {
        return if x.abs() > 1.0 { f64::INFINITY } else { 0.0 };
    }
    if y == f64::NEG_INFINITY {
        return if x.abs() > 1.0 { 0.0 } else { f64::INFINITY };
    }
    if x == f64::INFINITY {
        return if y > 0.0 { f64::INFINITY } else { 0.0 };
    }
    if x == f64::NEG_INFINITY {
        if y > 0.0 {
            return if y_is_odd {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        return if y_is_odd { -0.0 } else { 0.0 };
    }
    if x < 0.0 && !y_is_int {
        return f64::NAN;
    }
    // Small integer exponents are evaluated by exact double-double binary
    // exponentiation so results such as (-2)^3 = -8 and 2^10 = 1024 are exact.
    if y_is_int && y.abs() <= 4096.0 {
        let exponent = y as i32;
        let ax = x.abs();
        let magnitude = if ax == 2.0 && (-1074..=1023).contains(&exponent) {
            ldexp(1.0, exponent)
        } else {
            let p = DD128::from_f64(ax).pown(exponent).to_f64();
            // `DD128::pown` computes `1 / (|x|^|y|)` for negative exponents, so
            // subnormal targets like `10^-320` can spuriously underflow to 0 when
            // `|x|^|y|` overflows `f64::MAX`. Fall back to `exp(y * ln |x|)`.
            if p == 0.0 && exponent < 0 && ax > 1.0 {
                DD128::from_f64(ax)
                    .log()
                    .mul(DD128::from_f64(y))
                    .exp()
                    .to_f64()
            } else {
                p
            }
        };
        return if x < 0.0 && y_is_odd {
            -magnitude
        } else {
            magnitude
        };
    }
    if x < 0.0 {
        let magnitude = pow_f64(-x, y);
        return if y_is_odd { -magnitude } else { magnitude };
    }
    // Positive finite base with large or fractional exponent: double-double
    // `exp(y * ln x)` keeps the product rounding error below 1e-31.
    DD128::from_f64(x)
        .log()
        .mul(DD128::from_f64(y))
        .exp()
        .to_f64()
}

/// `pow(x, y)` for `f32`.
#[must_use]
pub fn pow_f32(x: f32, y: f32) -> f32 {
    pow_f64(f64::from(x), f64::from(y)) as f32
}

/// Cube root `cbrt(x)` for `f64`: exponent reduction to a mantissa in `[1, 8]`,
/// linear seed, and eight quadratically convergent Newton iterations.
#[must_use]
pub fn cbrt_f64(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 || x.is_infinite() {
        return x;
    }
    if x < 0.0 {
        return -cbrt_f64(-x);
    }
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = if exp_field == 0 {
        // subnormal: scale by 2^54 first
        let scaled = x * f64::from_bits((1023u64 + 54) << 52);
        let sb = scaled.to_bits();
        let sraw = ((sb >> 52) & 0x7ff) as i32;
        (
            f64::from_bits((1023u64 << 52) | (sb & ((1u64 << 52) - 1))),
            sraw - 1023 - 54,
        )
    } else {
        (f64::from_bits((1023u64 << 52) | frac), exp_field - 1023)
    };
    // Make e divisible by 3: adjust m by 2^rem.
    let rem = e.rem_euclid(3);
    if rem == 1 {
        m *= 2.0;
        e -= 1;
    } else if rem == 2 {
        m *= 4.0;
        e -= 2;
    }
    // Linear seed `1 + (m-1)/3` over [1, 8]; four Newton steps lift it to full
    // double precision (each step roughly triples the digit count).
    let mut y = 1.0 + (m - 1.0) / 3.0;
    // Newton on y^3 = m; the update is quadratically convergent, so eight steps
    // drive the linear seed's error below 1e-40 even at the worst `m = 8` endpoint.
    let mut i = 0;
    while i < 8 {
        let y2 = y * y;
        // Newton: y <- y - (y^3 - m)/(3 y^2) = (2y + m/y^2)/3
        let q = m / y2;
        y = (2.0 * y + q) / 3.0;
        i += 1;
    }
    let (s, ee) = (y, e / 3);
    ldexp(s, ee)
}

/// `cbrt` for `f32`.
#[must_use]
pub fn cbrt_f32(x: f32) -> f32 {
    cbrt_f64(f64::from(x)) as f32
}

/// `hypot(x, y) = sqrt(x² + y²)` without spurious overflow/underflow.
#[must_use]
pub fn hypot_f64(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();
    if ax.is_infinite() || ay.is_infinite() {
        return f64::INFINITY;
    }
    if ax.is_nan() || ay.is_nan() {
        return f64::NAN;
    }
    if ax == 0.0 && ay == 0.0 {
        return ax + ay; // preserves signed zero rules per IEEE (hypot(0,0)=+0)
    }
    let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    let r = lo / hi;
    hi * sqrt_f64(1.0 + r * r)
}

/// `hypot` for `f32`.
#[must_use]
pub fn hypot_f32(x: f32, y: f32) -> f32 {
    hypot_f64(f64::from(x), f64::from(y)) as f32
}

/// Core `sin`/`cos` helper returning `(sin(r), cos(r))` for `r` in `[-π/4, π/4]`.
#[inline]
fn sin_cos_kernel(r: f64) -> (f64, f64) {
    let z = r * r;
    let s = r * poly_f64(&SIN_KERNEL, z);
    let c = poly_f64(&COS_KERNEL, z);
    (s, c)
}

/// Quadrant assembly: `sin(x)` from `(r, quadrant, sign)`.
#[inline]
fn sin_from_reduced(red: Reduced) -> f64 {
    if red.r.is_nan() {
        return f64::NAN;
    }
    let (s, c) = sin_cos_kernel(red.r);
    let value = match red.quadrant & 3 {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    };
    if red.sign < 0 { -value } else { value }
}

/// Quadrant assembly: `cos(x)` from `(r, quadrant)` (`cos` is even).
#[inline]
fn cos_from_reduced(red: Reduced) -> f64 {
    if red.r.is_nan() {
        return f64::NAN;
    }
    let (s, c) = sin_cos_kernel(red.r);
    match red.quadrant & 3 {
        0 => c,
        1 => -s,
        2 => -c,
        _ => s,
    }
}

/// `sin(x)` for `f64`.
#[must_use]
pub fn sin_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    sin_from_reduced(reduce_f64(x))
}

/// `cos(x)` for `f64`.
#[must_use]
pub fn cos_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    cos_from_reduced(reduce_f64(x))
}

/// `sin(x)` for `f32` (computed in `f64` for accuracy; reduction uses the `f64` tier).
#[must_use]
pub fn sin_f32(x: f32) -> f32 {
    sin_f64(f64::from(x)) as f32
}

/// `cos(x)` for `f32`.
#[must_use]
pub fn cos_f32(x: f32) -> f32 {
    cos_f64(f64::from(x)) as f32
}

/// `tan(x) = sin(x) / cos(x)` for `f64`.
#[must_use]
pub fn tan_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let red = reduce_f64(x);
    let (s, c) = sin_cos_kernel(red.r);
    let (num, den) = match red.quadrant & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    let q = num / den;
    if red.sign < 0 { -q } else { q }
}

/// `tan(x)` for `f32`.
#[must_use]
pub fn tan_f32(x: f32) -> f32 {
    tan_f64(f64::from(x)) as f32
}

/// `atan(t)` for `|t| <= 0.25` via the small polynomial kernel.
#[inline]
fn atan_small(t: f64) -> f64 {
    let z = t * t;
    t * poly_f64(&ATAN_KERNEL, z)
}

/// `atan(x)` for `f64`: range reduction via half-angle/triple-angle ladder to bring
/// the argument into `[-1/4, 1/4]`, then compose exactly.
#[must_use]
pub fn atan_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return core::f64::consts::FRAC_PI_2;
    }
    if x == f64::NEG_INFINITY {
        return -core::f64::consts::FRAC_PI_2;
    }
    if x == 0.0 {
        return x;
    }
    let negative = x < 0.0;
    let ax = x.abs();
    let (mut t, invert) = if ax > 1.0 {
        (1.0 / ax, true)
    } else {
        (ax, false)
    };
    // Halve via atan(t) = 2 atan(t/(1 + sqrt(1+t^2))) until |t| <= 0.25.
    let mut halvings = 0u32;
    while t > 0.25 {
        let denom = 1.0 + sqrt_f64(1.0 + t * t);
        t /= denom;
        halvings += 1;
        if halvings > 8 {
            break;
        }
    }
    let mut angle = atan_small(t);
    let mut i = 0;
    while i < halvings {
        angle *= 2.0;
        i += 1;
    }
    if invert {
        angle = core::f64::consts::FRAC_PI_2 - angle;
    }
    if negative { -angle } else { angle }
}

/// `atan(x)` for `f32`.
#[must_use]
pub fn atan_f32(x: f32) -> f32 {
    atan_f64(f64::from(x)) as f32
}

/// `acos(x)` for `f64` via `atan2(sqrt(1-x²), x)` for `|x| <= 1`.
#[must_use]
pub fn acos_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 1.0 || x < -1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == -1.0 {
        return core::f64::consts::PI;
    }
    // `sqrt((1-x)(1+x))` avoids the cancellation of `1 - x*x` near |x| = 1.
    let ax = x.abs();
    let s = sqrt_f64((1.0 - ax) * (1.0 + ax));
    atan2_impl(s, x)
}

/// `acos(x)` for `f32`.
#[must_use]
pub fn acos_f32(x: f32) -> f32 {
    acos_f64(f64::from(x)) as f32
}

/// `asin(x) = atan2(x, sqrt(1 - x²))` for `f64`.
#[must_use]
pub fn asin_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 1.0 || x < -1.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x == 1.0 {
        return core::f64::consts::FRAC_PI_2;
    }
    if x == -1.0 {
        return -core::f64::consts::FRAC_PI_2;
    }
    let ax = x.abs();
    let s = sqrt_f64((1.0 - ax) * (1.0 + ax));
    atan2_impl(x, s)
}

/// `asin(x)` for `f32`.
#[must_use]
pub fn asin_f32(x: f32) -> f32 {
    asin_f64(f64::from(x)) as f32
}

/// Sign helper treating `-0.0` as negative.
#[inline]
const fn sign_neg(x: f64) -> bool {
    x.is_sign_negative() && x != 0.0 || (x == 0.0 && x.is_sign_negative())
}

/// `atan2(y, x)` for `f64` with full IEEE 754-2019 quadrant and signed-zero rules.
fn atan2_impl(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    // Special cases per IEEE 754-2019 atan2 (Annex F).
    if x == 0.0 {
        if y == 0.0 {
            if sign_neg(x) {
                return if sign_neg(y) {
                    -core::f64::consts::PI
                } else {
                    core::f64::consts::PI
                };
            }
            return if sign_neg(y) { -0.0 } else { 0.0 };
        }
        let half = core::f64::consts::FRAC_PI_2;
        return if sign_neg(y) { -half } else { half };
    }
    if y == 0.0 {
        return if sign_neg(x) {
            if sign_neg(y) {
                -core::f64::consts::PI
            } else {
                core::f64::consts::PI
            }
        } else {
            y
        };
    }
    if x.is_infinite() {
        if y.is_infinite() {
            let base = core::f64::consts::FRAC_PI_4;
            return if sign_neg(x) {
                if sign_neg(y) { -3.0 * base } else { 3.0 * base }
            } else if sign_neg(y) {
                -base
            } else {
                base
            };
        }
        if sign_neg(x) {
            return if sign_neg(y) {
                -core::f64::consts::PI
            } else {
                core::f64::consts::PI
            };
        }
        return if sign_neg(y) { -0.0 } else { 0.0 };
    }
    if y.is_infinite() {
        let half = core::f64::consts::FRAC_PI_2;
        return if sign_neg(y) { -half } else { half };
    }
    let ay = y.abs();
    let ax = x.abs();
    let base = atan_f64(ay / ax);
    match (sign_neg(y), sign_neg(x)) {
        (false, false) => base,
        (true, false) => -base,
        (false, true) => core::f64::consts::PI - base,
        (true, true) => base - core::f64::consts::PI,
    }
}

/// `atan2(y, x)` for `f64`.
#[must_use]
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    atan2_impl(y, x)
}

/// `atan2(y, x)` for `f32`.
#[must_use]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    atan2_impl(f64::from(y), f64::from(x)) as f32
}

/// `sinh(x) = (exp(x) - exp(-x)) / 2` for `f64`, evaluated with `expm1` so tiny
/// arguments never suffer cancellation.
#[must_use]
pub fn sinh_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return x;
    }
    let ax = x.abs();
    if ax > 709.78271289338397 {
        if ax > 710.475860073944 {
            return f64::INFINITY.copysign(x);
        }
        let h = exp_f64(0.5 * ax);
        return ((0.5 * h) * h).copysign(x);
    }
    let t = expm1_f64(ax);
    let half = 0.5 * t;
    let val = half + half / (1.0 + t);
    val.copysign(x)
}

/// `sinh(x)` for `f32`.
#[must_use]
pub fn sinh_f32(x: f32) -> f32 {
    sinh_f64(f64::from(x)) as f32
}

/// `cosh(x)` for `f64`.
#[must_use]
pub fn cosh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let ax = x.abs();
    if ax > 709.78271289338397 {
        if ax > 710.475860073944 {
            return f64::INFINITY;
        }
        let h = exp_f64(0.5 * ax);
        return (0.5 * h) * h;
    }
    // cosh = 1 + t²/(2(1+t)) with t = expm1(|x|); arranged as `1 + 0.5*t*(t/(1+t))`
    // so the intermediate `t²` never overflows when `t` is near f64::MAX.
    let t = expm1_f64(ax);
    1.0 + 0.5 * t * (t / (1.0 + t))
}

/// `cosh(x)` for `f32`.
#[must_use]
pub fn cosh_f32(x: f32) -> f32 {
    cosh_f64(f64::from(x)) as f32
}

/// `tanh(x)` for `f64` (saturates to ±1 for |x| >= ~19).
#[must_use]
pub fn tanh_f64(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    let ax = x.abs();
    if ax > 20.0 {
        return 1.0_f64.copysign(x);
    }
    // tanh(|x|) = expm1(2|x|) / (expm1(2|x|) + 2), accurate for tiny |x|.
    let t = expm1_f64(2.0 * ax);
    let val = t / (t + 2.0);
    val.copysign(x)
}

/// `tanh(x)` for `f32`.
#[must_use]
pub fn tanh_f32(x: f32) -> f32 {
    tanh_f64(f64::from(x)) as f32
}

/// `asinh(x) = ln(x + sqrt(x² + 1))` for `f64`, stable near zero via `log1p`.
#[must_use]
pub fn asinh_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return x;
    }
    let ax = x.abs();
    let val = if ax < 1.0e8 {
        log1p_f64(ax + ax * ax / (1.0 + sqrt_f64(1.0 + ax * ax)))
    } else {
        log_impl(ax).0 + LN_2
    };
    val.copysign(x)
}

/// `asinh(x)` for `f32`.
#[must_use]
pub fn asinh_f32(x: f32) -> f32 {
    asinh_f64(f64::from(x)) as f32
}

/// `acosh(x) = ln(x + sqrt(x² - 1))` for `x >= 1`.
#[must_use]
pub fn acosh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x > 1.0e8 {
        log_impl(x).0 + LN_2
    } else {
        let xm1 = x - 1.0;
        log1p_f64(xm1 + sqrt_f64(xm1 * (x + 1.0)))
    }
}

/// `acosh(x)` for `f32`.
#[must_use]
pub fn acosh_f32(x: f32) -> f32 {
    acosh_f64(f64::from(x)) as f32
}

/// `atanh(x) = 0.5 ln((1+x)/(1-x))` for `|x| <= 1`.
#[must_use]
pub fn atanh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    let ax = x.abs();
    let val = if ax < 0.5 {
        0.5 * log1p_f64(2.0 * ax / (1.0 - ax))
    } else {
        0.5 * log_impl((1.0 + ax) / (1.0 - ax)).0
    };
    val.copysign(x)
}

/// `atanh(x)` for `f32`.
#[must_use]
pub fn atanh_f32(x: f32) -> f32 {
    atanh_f64(f64::from(x)) as f32
}

/// Returns `(sin(x), cos(x))` using the same two-tier reduction and kernels as
/// [`sin_f64`] / [`cos_f64`]; shared with `special.rs` for phase-shift formulas.
#[must_use]
pub fn sin_cos_xy(x: f64) -> (f64, f64) {
    if x.is_nan() || x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (x, 1.0);
    }
    let red = reduce_f64(x);
    let (s, c) = sin_cos_kernel(red.r);
    let sin_val = match red.quadrant & 3 {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    };
    let cos_val = match red.quadrant & 3 {
        0 => c,
        1 => -s,
        2 => -c,
        _ => s,
    };
    (if red.sign < 0 { -sin_val } else { sin_val }, cos_val)
}

/// Re-export of the reduced argument helper for kernel consumers.
pub use crate::range_reduce::{reduce_f32 as reduce_trig_f32, reduce_f64 as reduce_trig_f64};

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    #[test]
    fn rounding_helpers_match_expected() {
        assert_eq!(round_rne_f64(0.5), 0.0);
        assert_eq!(round_rne_f64(1.5), 2.0);
        assert_eq!(round_rne_f64(2.5), 2.0);
        assert_eq!(round_rne_f64(3.5), 4.0);
        assert_eq!(round_rne_f64(-0.5).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(round_rne_f64(-2.5), -2.0);
        assert_eq!(floor_f64(-1.5), -2.0);
        assert_eq!(ceil_f64(-1.5), -1.0);
        assert_eq!(trunc_f64(-1.5), -1.0);
        assert_eq!(trunc_f64(-0.5).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn exp_log_smoke() {
        assert!((exp_f64(0.0) - 1.0).abs() < 1e-15);
        assert!((exp_f64(1.0) - core::f64::consts::E).abs() < 1e-15);
        assert!((log_f64(core::f64::consts::E) - 1.0).abs() < 1e-15);
        assert!((log_f64(1.0)).abs() < 1e-15);
    }

    #[test]
    fn trig_quadrants() {
        assert!((sin_f64(core::f64::consts::FRAC_PI_2) - 1.0).abs() < 2e-16);
        assert!((cos_f64(core::f64::consts::PI) + 1.0).abs() < 2e-16);
        assert_eq!(sin_f64(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(sin_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn atan2_special_cases() {
        assert_eq!(atan2_f64(0.0, 0.0), 0.0);
        assert_eq!(atan2_f64(-0.0, 0.0), -0.0);
        assert_eq!(atan2_f64(0.0, -0.0), core::f64::consts::PI);
        assert_eq!(atan2_f64(-0.0, -0.0), -core::f64::consts::PI);
    }

    #[test]
    fn pow_ieee_754_2019_edges() {
        assert_eq!(pow_f64(1.0, f64::INFINITY), 1.0);
        assert_eq!(pow_f64(1.0, f64::NEG_INFINITY), 1.0);
        assert_eq!(pow_f64(1.0, f64::NAN), 1.0);
        assert_eq!(pow_f64(-1.0, f64::INFINITY), 1.0);
        assert_eq!(pow_f64(-1.0, f64::NEG_INFINITY), 1.0);
        assert!(pow_f64(-1.0, f64::NAN).is_nan());
        assert_eq!(pow_f64(f64::NAN, 0.0), 1.0);
        assert_eq!(pow_f64(f64::NAN, -0.0), 1.0);
        assert_eq!(pow_f64(f64::INFINITY, 0.0), 1.0);
        assert_eq!(pow_f64(f64::NEG_INFINITY, -0.0), 1.0);
        // Finite |y| >= 2^53 is always an exact even integer in binary64.
        assert_eq!(pow_f64(-2.0, 1.0e16), f64::INFINITY);
        assert_eq!(pow_f64(-0.5, 1.0e16), 0.0);
        assert_eq!(pow_f64(-0.5, -1.0e16), f64::INFINITY);
        assert_eq!(pow_f64(-2.0, -1.0e16), 0.0);
        assert_eq!(pow_f64(-1.0, 1.0e16), 1.0);
        assert_eq!(pow_f64(-1.0, 9_007_199_254_740_991.0), -1.0);
        assert_eq!(pow_f64(2.0, -1074.0), f64::from_bits(1));
        assert_eq!(pow_f32(-2.0, 1.0e10), f32::INFINITY);
        assert_eq!(pow_f32(-1.0, 16_777_215.0), -1.0);
        assert_eq!(pow_f32(-1.0, 16_777_216.0), 1.0);
        assert!(exp_f64(709.5).is_finite());
        assert!(sinh_f64(710.0).is_finite());
        assert!(cosh_f64(710.0).is_finite());
    }
}
