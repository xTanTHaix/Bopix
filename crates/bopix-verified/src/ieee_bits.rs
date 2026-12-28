//! Portable IEEE 754-2019 bit-level primitives for `#![no_std]` targets.
//!
//! The workspace MSRV is 1.85, so `f64::next_up` / `f64::next_down` (stabilised in 1.86) and the
//! `std`-only `f64::sqrt` are both unavailable. Every routine here is pure bit manipulation or a
//! pure-integer restoring square root, which keeps the exact IEEE 754 rounding behaviour required
//! by IEEE 1788-2015 outward-rounded interval arithmetic on `wasm32` where `core` has no float
//! intrinsics.
//!
//! # Numeric casts
//!
//! This module decodes and re-encodes IEEE 754 fields, so casts between `i32` exponents, `u64`
//! bit patterns, and `f64` values are the operation itself rather than a lossy convenience. Every
//! cast below is guarded by a range check that makes the conversion exact, which the pedantic
//! `cast_*` lints cannot see.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

/// Sign bit of an IEEE 754 binary64 value.
const SIGN_MASK: u64 = 0x8000_0000_0000_0000;
/// Magnitude (exponent plus fraction) bits of an IEEE 754 binary64 value.
const ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
/// Biased exponent field mask.
const EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
/// Fraction field mask (52 bits).
const FRAC_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
/// Implicit leading significand bit of a normal binary64 value.
const HIDDEN_BIT: u64 = 0x0010_0000_0000_0000;
/// Biased exponent field of the value `1.0`, i.e. the field that encodes exponent `0`.
const ONE_EXPONENT: u64 = 1023 << 52;
/// Bit pattern of positive infinity.
const INF_BITS: u64 = 0x7FF0_0000_0000_0000;
/// Quiet bit of an IEEE 754 binary64 NaN payload (IEEE 754-2019 §6.2.1).
const QUIET_NAN_BIT: u64 = 0x0008_0000_0000_0000;

/// IEEE 754-2019 `nextUp(x)` implemented with pure bit manipulation.
///
/// Returns the smallest representable number greater than `x`. `+inf` is returned unchanged,
/// `-inf` maps to `-f64::MAX`, any `NaN` (including signaling `NaN`) returns a quiet `NaN`, and
/// both signed zeros map to `2^-1074` (the smallest positive subnormal), per IEEE 754-2019
/// §5.3.1 and §6.2.
#[inline]
#[must_use]
pub const fn next_up_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let abs = bits & ABS_MASK;
    if abs >= INF_BITS {
        // `-inf` steps to `-f64::MAX`, `+inf` stays `+inf`, and any NaN (including signaling)
        // must be quieted per IEEE 754-2019 §5.3.1 / §6.2.
        return if bits == (SIGN_MASK | INF_BITS) {
            -f64::MAX
        } else if abs > INF_BITS {
            f64::from_bits(bits | QUIET_NAN_BIT)
        } else {
            x
        };
    }
    // Normalise `-0.0` to `+0.0` so both signed zeros step to `+2^-1074`. Ascending the total
    // order then adds `1` for non-negative values and `u64::MAX` (`-1 mod 2^64`) for negative
    // sign-magnitude values, avoiding a nested branch on the finite hot path.
    let norm = if abs == 0 { 0u64 } else { bits };
    let delta = if (norm & SIGN_MASK) == 0 {
        1u64
    } else {
        u64::MAX
    };
    f64::from_bits(norm.wrapping_add(delta))
}

/// IEEE 754-2019 `nextDown(x)` implemented as the exact identity `-nextUp(-x)`.
///
/// Negation is bit-exact for all IEEE 754 binary64 values (including zeros, infinities, and
/// `NaN`), so this identity reproduces the standard's per-sign-case definition exactly.
#[inline]
#[must_use]
pub const fn next_down_f64(x: f64) -> f64 {
    -next_up_f64(-x)
}

/// Exact correctly rounded IEEE 754 `sqrt(x)` computed without `std`.
///
/// The algorithm normalises the operand to an integer significand `a` with the exponent forced
/// even, extracts the 54-bit integer square root of `a << 54` with a restoring digit-by-digit
/// algorithm, and finally rounds that 54-bit root to 53 bits using the discarded bit plus the
/// exact nonzero-remainder sticky flag. The portable restoring integer routine is kept even when
/// `std` is enabled so results stay guaranteed bit-identical across `x86_64`, `aarch64`, `wasm32`,
/// and Miri without depending on target libm implementations.
#[must_use]
pub fn sqrt_f64(x: f64) -> f64 {
    sqrt_f64_with_residual_sign(x).0
}

/// Correctly rounded square root paired with the exact sign of `x - r²`.
///
/// Returns `(r, sign)` where `r = RN(sqrt(x))` and `sign ∈ {-1, 0, 1}` certifies the sign of
/// the exact residual `x - r²` for finite `x >= 0`. A zero sign proves `x` is an exact square of
/// `r`, which lets interval endpoint rounding decide its direction even when `r²` underflows to
/// the subnormal range where [`crate::eft::two_prod_exact`] conservatively refuses to certify.
pub(crate) fn sqrt_f64_with_residual_sign(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let magnitude = bits & ABS_MASK;
    if magnitude == 0 {
        // `sqrt(±0) = ±0` preserving the sign, per IEEE 754-2019 §5.4.1.
        return (x, 0);
    }
    if (bits & SIGN_MASK) != 0 {
        // Negative operands (including `-inf`) yield the canonical quiet NaN.
        return (f64::NAN, 0);
    }
    if magnitude >= INF_BITS {
        // `+inf` maps to `+inf`, `NaN` propagates.
        return (x, 0);
    }

    let exp_field = ((magnitude & EXP_MASK) >> 52) as i32;
    let frac = magnitude & FRAC_MASK;
    let (significand, mut exponent) = if exp_field == 0 {
        // Subnormal: `frac != 0` here, so left-shifting by `leading_zeros - 11` normalises the
        // implicit leading one into bit 52. The exponent compensates for the shift.
        let shift = frac.leading_zeros() as i32 - 11;
        (frac << shift, -1074 - shift)
    } else {
        (frac | HIDDEN_BIT, exp_field - 1023 - 52)
    };

    // Force an even exponent so that `sqrt(a * 2^e) = sqrt(a) * 2^(e/2)` is exact.
    let mut scaled = significand;
    if exponent & 1 != 0 {
        scaled <<= 1;
        exponent -= 1;
    }

    // `scaled < 2^54`, hence `scaled << 54 < 2^108` and the 54-bit root is `floor(sqrt(...))`
    // with at least 53 significant bits plus one rounding bit and an exact sticky flag.
    let radicand = u128::from(scaled) << 54;
    let (root54, exact) = isqrt_u128(radicand);

    let mut rounded = root54 >> 1;
    let round_bit = (root54 & 1) != 0;
    // Round half to even: a set rounding bit only tilts upward when a sticky tail exists or the
    // surviving significand is already odd.
    let incremented = round_bit && (!exact || (rounded & 1) == 1);
    if incremented {
        rounded += 1;
    }
    // Rounding up always places `r` strictly above the true root; an exact even root is equal;
    // every other case truncates strictly below the true root.
    let residual_sign = if incremented { -1 } else { i32::from(!exact) };

    // `root54 ≈ sqrt(significand) * 2^27`, so the 53-bit significand `root54 >> 1` carries a
    // binary point 26 places above `2^-1`; `sqrt(x) = significand * 2^(exponent / 2 - 26)` and
    // the encoding stores `significand * 2^(unbiased - 52)`, which fixes `unbiased`.
    let mut unbiased = exponent / 2 + 26;
    if rounded == (1u128 << 53) {
        rounded >>= 1;
        unbiased += 1;
    }

    // `sqrt` of the smallest positive subnormal is `2^-537`, so the encoded exponent is always
    // positive and the result is always normal.
    let biased = (unbiased + 1023) as u64;
    let significand_bits = (rounded as u64) & FRAC_MASK;
    (
        f64::from_bits((biased << 52) | significand_bits),
        residual_sign,
    )
}

/// Restoring integer square root returning `(floor(sqrt(n)), is_perfect_square)`.
///
/// Operates on two-bit digits, which keeps every intermediate value inside `u128` for inputs below
/// `2^108` and needs no division instruction on any target.
const fn isqrt_u128(n: u128) -> (u128, bool) {
    let mut remainder = n;
    let mut root: u128 = 0;
    // Highest even power of four that does not exceed `n`.
    let mut bit: u128 = 1u128 << 106;
    while bit > remainder {
        bit >>= 2;
    }
    while bit != 0 {
        let trial = root + bit;
        if remainder >= trial {
            remainder -= trial;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    (root, remainder == 0)
}

/// Returns `2^k` exactly for the whole normal range `-1022 <= k <= 1023`.
///
/// Constructing the value from its bit pattern avoids `f64::powi`, which is not available in
/// `core`, and stays exact for every normal power of two.
#[inline]
pub(crate) fn pow2(k: i32) -> f64 {
    if k > 1023 {
        f64::INFINITY
    } else if k < -1022 {
        0.0
    } else {
        f64::from_bits(((k + 1023) as u64) << 52)
    }
}

/// Multiplies `x` by `2^k` exactly (`x` finite), returning `None` if the result underflows or
/// overflows.
///
/// Underflow is rejected rather than clamped because a caller relying on an exact rescaling of an
/// EFT residual must not silently lose the residual to subnormal rounding. The scaling is applied
/// in chunks so that an intermediate value never overflows before the final multiplication.
pub(crate) fn scale_pow2_checked(x: f64, k: i32) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    if !x.is_finite() {
        return None;
    }
    let mut remaining = k;
    let mut value = x;
    while remaining > 1000 {
        value *= pow2(1000);
        remaining -= 1000;
        if !value.is_normal() {
            return None;
        }
    }
    while remaining < -1000 {
        value *= pow2(-1000);
        remaining += 1000;
        if !value.is_normal() {
            return None;
        }
    }
    if remaining == 0 {
        if value.is_normal() { Some(value) } else { None }
    } else {
        let result = value * pow2(remaining);
        if result.is_finite() && result.is_normal() {
            Some(result)
        } else {
            None
        }
    }
}

/// Rounds a finite value toward zero to an integer, without `std` transcendental or rounding
/// helpers (which `core` does not provide).
pub(crate) fn truncate_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let unbiased = ((bits & EXP_MASK) >> 52) as i32 - 1023;
    if unbiased < 0 {
        // Every value below one truncates to a signed zero.
        return f64::from_bits(bits & SIGN_MASK);
    }
    if unbiased >= 52 {
        return x;
    }
    let fractional_bits = 52 - unbiased;
    let mask = (1u64 << fractional_bits) - 1;
    f64::from_bits(bits & !mask)
}

/// Rounds a finite value to the nearest integer with ties resolved to even.
///
/// Uses the classic "add and subtract `2^52`" trick, which forces the mantissa to drop its
/// fractional bits under the current rounding mode without any transcendental call.
pub(crate) fn round_nearest_f64(x: f64) -> f64 {
    const MAGIC: f64 = 4_503_599_627_370_496.0;
    if !x.is_finite() || x.abs() >= MAGIC {
        return x;
    }
    if x >= 0.0 {
        (x + MAGIC) - MAGIC
    } else {
        (x - MAGIC) + MAGIC
    }
}

/// Rounds a finite value down to the nearest integer.
pub(crate) fn floor_f64(x: f64) -> f64 {
    let truncated = truncate_f64(x);
    if truncated > x {
        truncated - 1.0
    } else {
        truncated
    }
}

/// Rounds a finite value up to the nearest integer.
pub(crate) fn ceil_f64(x: f64) -> f64 {
    let truncated = truncate_f64(x);
    if truncated < x {
        truncated + 1.0
    } else {
        truncated
    }
}

/// Multiplies `x` by `2^k`, allowing the result to become subnormal or zero.
///
/// Unlike [`scale_pow2_checked`] this never rejects the result, so it is used for exponent
/// rescaling of final values (where gradual underflow is the correct IEEE behaviour) rather than
/// for EFT residuals (where any loss would be a bug).
pub(crate) fn scalb(x: f64, k: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || k == 0 {
        return x;
    }
    let mut value = x;
    let mut remaining = k;
    while remaining > 1023 {
        value *= pow2(1023);
        remaining -= 1023;
        if !value.is_finite() {
            return value;
        }
    }
    while remaining < -1022 {
        value *= pow2(-1022);
        remaining += 1022;
        if value == 0.0 {
            return value;
        }
    }
    value * pow2(remaining)
}

/// Splits a finite nonzero value into `(mantissa, exponent)` with `|mantissa|` in `[1, 2)`.
///
/// Subnormal operands are renormalised by shifting the fraction field, so `x == mantissa * 2^exp`
/// holds exactly for the entire finite range.
pub(crate) fn split_exp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let sign = bits & SIGN_MASK;
    let exp_field = ((bits & EXP_MASK) >> 52) as i32;
    let frac = bits & FRAC_MASK;
    if exp_field == 0 {
        // Subnormal: `x = frac * 2^-1074`. Placing the highest set bit of `frac` into the hidden
        // bit position and dividing by that shift yields a mantissa in `[1, 2)`.
        let highest = 63 - frac.leading_zeros() as i32;
        let fraction_bits = (frac << (52 - highest)) - HIDDEN_BIT;
        let mantissa = f64::from_bits(sign | (1023u64 << 52) | fraction_bits);
        (mantissa, highest - 1074)
    } else {
        // Rebuild the float with the same fraction but exponent field 1023, giving `[1, 2)`.
        (f64::from_bits(sign | ONE_EXPONENT | frac), exp_field - 1023)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference `nextUp` expressed through the hardware float and a strict `<` comparison; the
    /// two implementations must agree on every input class.
    fn reference_next_up(x: f64) -> f64 {
        if x.is_nan() || x == f64::INFINITY {
            return x;
        }
        if x == f64::NEG_INFINITY {
            return -f64::MAX;
        }
        if x == 0.0 {
            return f64::from_bits(1);
        }
        let candidate = if x > 0.0 {
            f64::from_bits(x.to_bits() + 1)
        } else {
            f64::from_bits(x.to_bits() - 1)
        };
        if candidate.partial_cmp(&x) != Some(core::cmp::Ordering::Greater) {
            return x;
        }
        candidate
    }

    #[test]
    fn next_up_matches_ieee_754_sign_cases() {
        assert_eq!(next_up_f64(f64::NEG_INFINITY), -f64::MAX);
        assert_eq!(next_up_f64(-f64::MAX).to_bits(), (-f64::MAX).to_bits() - 1);
        assert_eq!(next_up_f64(-f64::from_bits(1)), -0.0);
        assert_eq!(next_up_f64(-0.0).to_bits(), 1);
        assert_eq!(next_up_f64(0.0).to_bits(), 1);
        assert_eq!(next_up_f64(f64::from_bits(1)).to_bits(), 2);
        assert_eq!(next_up_f64(1.0), 1.0 + f64::EPSILON);
        assert_eq!(next_up_f64(f64::MAX), f64::INFINITY);
        assert_eq!(next_up_f64(f64::INFINITY), f64::INFINITY);
        assert!(next_up_f64(f64::NAN).is_nan());
    }

    #[test]
    fn next_down_is_exact_negation_identity() {
        assert_eq!(next_down_f64(f64::INFINITY), f64::MAX);
        assert_eq!(next_down_f64(f64::MAX).to_bits(), f64::MAX.to_bits() - 1);
        assert_eq!(next_down_f64(0.0), -f64::from_bits(1));
        assert_eq!(next_down_f64(-0.0), -f64::from_bits(1));
        assert_eq!(
            next_down_f64(-f64::from_bits(1)).to_bits(),
            (-f64::from_bits(2)).to_bits()
        );
        assert_eq!(next_down_f64(1.0), 1.0 - f64::EPSILON / 2.0);
        assert_eq!(next_down_f64(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(next_down_f64(f64::NAN).is_nan());
    }

    #[test]
    fn next_up_down_round_trip_on_random_bit_patterns() {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for _ in 0..2_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let value = f64::from_bits(state);
            if value.is_nan() {
                continue;
            }
            let reference = reference_next_up(value);
            assert_eq!(next_up_f64(value).to_bits(), reference.to_bits());
            if !matches!(value, f64::NEG_INFINITY) {
                let back = next_down_f64(next_up_f64(value));
                if value == 0.0 {
                    assert_eq!(back, 0.0);
                } else {
                    assert_eq!(back.to_bits(), value.to_bits());
                }
            }
        }
    }

    #[test]
    fn sqrt_special_values() {
        assert_eq!(sqrt_f64(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(sqrt_f64(-0.0).to_bits(), (-0.0f64).to_bits());
        assert!(sqrt_f64(-1.0).is_nan());
        assert!(sqrt_f64(f64::NEG_INFINITY).is_nan());
        assert_eq!(sqrt_f64(f64::INFINITY), f64::INFINITY);
        assert!(sqrt_f64(f64::NAN).is_nan());
        assert_eq!(sqrt_f64(9.0), 3.0);
        assert_eq!(sqrt_f64(2.25), 1.5);
        assert_eq!(sqrt_f64(1.0), 1.0);
        // `sqrt(2^-1074) == 2^-537` is the largest exponent reachable from a subnormal operand.
        assert_eq!(
            sqrt_f64(f64::from_bits(1)).to_bits(),
            f64::from_bits(((1023 - 537) as u64) << 52).to_bits()
        );
        let (root, sign) = sqrt_f64_with_residual_sign(f64::from_bits(3));
        // `sqrt(3 * 2^-1074) ≈ 1.732 * 2^-537` is normal and irrational.
        assert_eq!(root.to_bits() >> 52, 1023 - 537);
        assert!(sign != 0);
    }

    #[test]
    fn sqrt_residual_sign_distinguishes_exact_and_inexact_roots() {
        let (_, exact) = sqrt_f64_with_residual_sign(2.25);
        assert_eq!(exact, 0);
        let (_, exact_subnormal) = sqrt_f64_with_residual_sign(f64::from_bits(1));
        assert_eq!(exact_subnormal, 0);
        let (root, sign) = sqrt_f64_with_residual_sign(2.0);
        assert!(sign != 0);
        assert!((root * root - 2.0) * f64::from(sign) < 0.0);
    }

    #[test]
    fn split_exp_reconstructs_the_operand() {
        for bits in [
            1u64,
            0x000F_FFFF_FFFF_FFFF,
            0x0010_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x7FEF_FFFF_FFFF_FFFF,
            0xFFEF_FFFF_FFFF_FFFF,
        ] {
            let value = f64::from_bits(bits);
            let (mantissa, exponent) = split_exp(value);
            assert!((1.0..2.0).contains(&mantissa.abs()));
            assert_eq!(
                scaled_product(mantissa, exponent).to_bits(),
                value.to_bits()
            );
        }
    }

    fn scaled_product(mantissa: f64, exponent: i32) -> f64 {
        let mut value = mantissa;
        let mut remaining = exponent;
        while remaining > 1000 {
            value *= pow2(1000);
            remaining -= 1000;
        }
        while remaining < -1000 {
            value *= pow2(-1000);
            remaining += 1000;
        }
        value * pow2(remaining)
    }
}
