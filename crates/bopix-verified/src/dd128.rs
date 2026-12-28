//! Software double-double `DD128` arithmetic with roughly 106 significand bits.
//!
//! A `DD128` is a pair of `f64` values `(hi, lo)` representing the unevaluated sum `hi + lo`,
//! where `hi` carries the leading 53 bits and `lo` the next 53 bits. The canonical invariant
//! `hi + lo == hi` (under round-to-nearest) guarantees that each pair denotes a unique real number
//! and that renormalisation is idempotent.
//!
//! The algorithms follow the error-free transformation formulations of Dekker, Knuth, and
//! Hida-Li-Bailey: every product is split exactly, every sum retains its rounding error, and no
//! operation relies on FMA or on a rounding-mode switch, so results are bit-identical on `wasm32`.
//!
//! Range-reduction constants are stored as multi-limb expansions (4–5 `f64` limbs, 212–265 bits)
//! so that `exp`, `log`, `sin`, and `cos` keep full double-double accuracy for `|x| <= 1e15`.
//!
//! # Lint allowances
//!
//! - `float_cmp`: exact equality is exactly what the EFT laws assert (`hi + lo == hi`, renormalised
//!   operand equals the original). An epsilon-based comparison would defeat the invariant check.
//! - `approx_constant`: the limb literals below are intentionally *not* the rounded
//!   `core::f64::consts` values. `PI_LIMBS[1]`, `E_LIMBS[1]`, `LN2_LIMBS[1]`, and the `π/2` limbs
//!   carry the digits beyond the first 53 bits, which the standard constants do not hold.
//! - `should_implement_trait`: `add` / `sub` / `mul` / `div` are the primary API names fixed by the
//!   module contract; the `core::ops` implementations delegate to them.
//! - `cast_precision_loss` / `cast_possible_truncation` / `cast_sign_loss`: the decimal parser and
//!   formatter convert digit counts and digit values, and every conversion is guarded by a range
//!   check, a `usize` bound, or a clamp before it happens.
#![allow(
    clippy::float_cmp,
    clippy::approx_constant,
    clippy::should_implement_trait,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

use bopix_error::VerifiedError;

use crate::eft::{quick_two_sum, two_prod_exact, two_prod_unscaled, two_sum};
use crate::ieee_bits::{
    next_down_f64, next_up_f64, round_nearest_f64, scalb, scale_pow2_checked, split_exp, sqrt_f64,
};
use crate::interval::IntervalF64;

/// `π` split into four `f64` limbs, most significant first (`Σ limbs = π` to ~265 bits).
const PI_LIMBS: [f64; 4] = [
    3.141_592_653_589_793,
    1.224_646_799_147_353_2e-16,
    -2.994_769_809_718_339_7e-33,
    1.112_454_220_863_365_3e-49,
];

/// `π/2` split into five `f64` limbs (enough for an exact quadrant reduction up to `|x| <= 1e15`).
const HALF_PI_LIMBS: [f64; 5] = [
    1.570_796_326_794_896_6,
    6.123_233_995_736_766e-17,
    -1.497_384_904_859_169_8e-33,
    5.562_271_104_316_826e-50,
    2.836_115_989_820_158e-66,
];

/// Precomputed `DD128` value of `π/2`, matching iterative accumulation of [`HALF_PI_LIMBS`].
const HALF_PI_DD: DD128 = DD128 {
    hi: HALF_PI_LIMBS[0],
    lo: HALF_PI_LIMBS[1],
};

/// `ln(2)` split into four `f64` limbs.
const LN2_LIMBS: [f64; 4] = [
    0.693_147_180_559_945_3,
    2.319_046_813_846_299_6e-17,
    5.707_708_438_416_212e-34,
    -3.582_432_210_601_811_4e-50,
];

/// `e` split into three `f64` limbs.
const E_LIMBS: [f64; 3] = [
    2.718_281_828_459_045,
    1.445_646_891_729_250_2e-16,
    -2.127_717_108_038_176_8e-33,
];

/// Exactly representable powers of ten used for decimal scaling (`10^0 ..= 10^22`).
const TEN_POW: [f64; 23] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Largest absolute argument accepted by the range reduction of `sin` / `cos`.
///
/// Beyond this bound the quadrant index `x / (π/2)` exceeds `2^53`, so no `f64` pair can represent
/// it exactly and the reduction would silently lose all significance.
const MAX_TRIG_ARGUMENT: f64 = 1.0e15;

/// Conservative relative error bound (`2^-100 = 16 * 2^-104`) for a single `DD128::mul_core`.
///
/// Analytic worst-case loss from dropping `a.lo * b.lo` and rounding the cross terms and
/// `p2 + mixed` is at most `8 * 2^-106 = 2^-103`; using `2^-100` provides an `8×` margin.
const DD_MUL_REL_BOUND: f64 = f64::from_bits(0x39B0_0000_0000_0000);

/// Largest decimal exponent accepted by [`DD128::from_decimal_str`].
const MAX_DECIMAL_EXPONENT: i64 = 100_000;

/// Maximum number of decimal significand digits accumulated exactly before the rest are dropped.
const MAX_ROOT_DIGITS: usize = 38;

/// Builds a malformed-literal error with the given explanation.
fn invalid_decimal(reason: &'static str) -> VerifiedError {
    VerifiedError::InvalidDecimalFormat { reason }
}

/// Consumes an optional leading sign and returns `(is_negative, offset_of_body)`.
fn scan_sign(bytes: &[u8]) -> Result<(bool, usize), VerifiedError> {
    match bytes.first() {
        Some(&b'-' | &b'+') => {
            if bytes.len() == 1 {
                return Err(invalid_decimal("sign without digits"));
            }
            Ok((bytes[0] == b'-', 1))
        }
        _ => Ok((false, 0)),
    }
}

/// Recognises the case-insensitive `nan` / `inf` spellings, which carry no digits.
fn scan_special(body: &[u8], negative: bool) -> Option<DD128> {
    if body.len() != 3 {
        return None;
    }
    if body.eq_ignore_ascii_case(b"nan") {
        return Some(DD128::NAN);
    }
    if body.eq_ignore_ascii_case(b"inf") {
        let infinity = DD128::from_f64(f64::INFINITY);
        return Some(if negative { infinity.neg() } else { infinity });
    }
    None
}

/// Result of scanning the significand: its digits plus the bookkeeping needed for scaling.
struct MantissaScan {
    /// The first [`MAX_ROOT_DIGITS`] significant digits as an integer.
    mantissa: u128,
    /// Number of digits after the decimal point.
    fractional_digits: i64,
    /// Significant digits that did not fit into `mantissa`.
    dropped_digits: i64,
    /// Number of bytes consumed, i.e. the offset of a following exponent marker.
    consumed: usize,
}

/// Scans the significand of a decimal literal, validating its syntax as it goes.
fn scan_mantissa(body: &[u8]) -> Result<MantissaScan, VerifiedError> {
    let mut mantissa: u128 = 0;
    let mut accumulated_digits = 0usize;
    let mut dropped_digits: i64 = 0;
    let mut fractional_digits: i64 = 0;
    let mut position = 0usize;
    let mut after_point = false;
    let mut saw_digit = false;
    let mut saw_point = false;

    while position < body.len() {
        let byte = body[position];
        match byte {
            b'0'..=b'9' => {
                saw_digit = true;
                if after_point {
                    fractional_digits += 1;
                }
                let digit = u128::from(byte - b'0');
                if accumulated_digits == 0 && digit == 0 {
                    // Leading zeros carry no significand bits; the decimal point position already
                    // encodes their weight.
                    position += 1;
                    continue;
                }
                if accumulated_digits < MAX_ROOT_DIGITS {
                    mantissa = mantissa * 10 + digit;
                    accumulated_digits += 1;
                } else {
                    dropped_digits += 1;
                }
            }
            b'.' => {
                if saw_point {
                    return Err(invalid_decimal("duplicate decimal point"));
                }
                saw_point = true;
                after_point = true;
            }
            b'e' | b'E' => {
                if !saw_digit {
                    return Err(invalid_decimal("exponent without mantissa digits"));
                }
                return Ok(MantissaScan {
                    mantissa,
                    fractional_digits,
                    dropped_digits,
                    consumed: position,
                });
            }
            _ => return Err(invalid_decimal("unexpected character in mantissa")),
        }
        position += 1;
    }

    if !saw_digit {
        return Err(invalid_decimal("no significant digits"));
    }
    Ok(MantissaScan {
        mantissa,
        fractional_digits,
        dropped_digits,
        consumed: position,
    })
}

/// Maximum number of decimal digits any rendering emits (keeps the digit loop bounded).
const MAX_RENDER_DIGITS: usize = 64;

/// Renders the zero value with the requested number of fractional digits.
fn render_zero(negative: bool, precision: usize) -> String {
    let mut text = String::new();
    if negative {
        text.push('-');
    }
    text.push('0');
    if precision > 0 {
        text.push('.');
        for _ in 0..precision {
            text.push('0');
        }
    }
    text
}

/// Scales a positive finite value into `[1, 10)` and reports the decimal exponent of its leading
/// digit, so that `value == scaled * 10^exponent`.
fn normalise_to_decade(magnitude: DD128) -> (DD128, i64) {
    let mut scaled = magnitude;
    let mut decimal_exponent: i64 = 0;
    let ten = DD128::from_f64(10.0);
    // Compare in full DD128 order so pairs like `(10.0, -1e-20)` stay `< 10` and
    // `(1.0, -1e-20)` scale up into `[1, 10)` instead of dropping trailing nines.
    while scaled.partial_cmp_total(ten) != Ordering::Less {
        scaled = scaled.div_f64(10.0);
        decimal_exponent += 1;
    }
    while scaled.partial_cmp_total(DD128::ONE) == Ordering::Less {
        scaled = scaled.mul_f64(10.0);
        decimal_exponent -= 1;
        if scaled.partial_cmp_total(ten) != Ordering::Less {
            // Multiplying a value just below `1.0` by `10.0` can round up to `10.0`; snap to
            // `1.0` at the next decade rather than bouncing between the two loops.
            scaled = DD128::ONE;
            decimal_exponent += 1;
            break;
        }
    }
    (scaled, decimal_exponent)
}

/// Extracts `count` decimal digits of a value already scaled into `[1, 10)`.
fn extract_digits(scaled: DD128, count: usize) -> Vec<u8> {
    let mut digits: Vec<u8> = Vec::with_capacity(count);
    let mut residual = scaled;
    for _ in 0..count {
        let mut digit = if residual.hi >= 9.0 {
            9u8
        } else if residual.hi <= 0.0 {
            0u8
        } else {
            residual.hi as u8
        };
        // Adjust using full DD128 order so pairs such as `(2.0, -1e-20)` emit `1` followed by
        // trailing nines instead of `2` followed by zeros.
        while digit > 0
            && residual.partial_cmp_total(DD128::from_f64(f64::from(digit))) == Ordering::Less
        {
            digit -= 1;
        }
        while digit < 9
            && residual.partial_cmp_total(DD128::from_f64(f64::from(digit + 1))) != Ordering::Less
        {
            digit += 1;
        }
        digits.push(digit);
        residual = residual
            .sub(DD128::from_f64(f64::from(digit)))
            .mul_f64(10.0);
    }
    digits
}

/// Drops the guard digit and rounds the remaining digits half away from zero.
fn bracket_round(digits: &mut Vec<u8>, decimal_exponent: &mut i64) {
    let guard = digits.pop().unwrap_or(0);
    if guard < 5 {
        return;
    }
    let mut index = digits.len();
    loop {
        if index == 0 {
            digits.insert(0, 1);
            *decimal_exponent += 1;
            return;
        }
        index -= 1;
        if digits[index] == 9 {
            digits[index] = 0;
        } else {
            digits[index] += 1;
            return;
        }
    }
}

/// Assembles the final text from the rounded digits and the decimal exponent.
///
/// `digits[0]` is the digit at place `10^decimal_exponent`; the slice contains every kept digit
/// required to fill the integer part and the `precision` fractional places.
fn render_digits(negative: bool, digits: &[u8], decimal_exponent: i64, precision: usize) -> String {
    let mut text = String::new();
    if negative {
        text.push('-');
    }
    let digit_at = |index: usize| digits.get(index).copied().unwrap_or(0);

    if decimal_exponent >= 0 {
        let integer_digits = usize::try_from(decimal_exponent + 1).unwrap_or(usize::MAX);
        for index in 0..integer_digits {
            text.push(char::from(b'0' + digit_at(index)));
        }
        if precision > 0 {
            text.push('.');
            for index in 0..precision {
                text.push(char::from(
                    b'0' + digit_at(integer_digits.saturating_add(index)),
                ));
            }
        }
    } else {
        let leading_zeros = usize::try_from(-decimal_exponent - 1).unwrap_or(usize::MAX);
        text.push('0');
        if precision > 0 {
            text.push('.');
            for _ in 0..leading_zeros.min(precision) {
                text.push('0');
            }
            let remaining = precision.saturating_sub(leading_zeros);
            for index in 0..remaining {
                text.push(char::from(b'0' + digit_at(index)));
            }
        }
    }
    text
}

/// Parses the optional exponent part that starts at `offset`.
///
/// Returns `0` when no exponent marker is present and rejects a marker without digits.
fn scan_exponent(body: &[u8], offset: usize) -> Result<i64, VerifiedError> {
    if offset >= body.len() {
        return Ok(0);
    }
    if body[offset] != b'e' && body[offset] != b'E' {
        return Err(invalid_decimal("unexpected trailing character"));
    }
    let mut position = offset + 1;
    let mut negative = false;
    if position < body.len() && (body[position] == b'+' || body[position] == b'-') {
        negative = body[position] == b'-';
        position += 1;
    }
    if position == body.len() {
        return Err(invalid_decimal("exponent without digits"));
    }

    let mut magnitude: i64 = 0;
    while position < body.len() {
        let byte = body[position];
        if !byte.is_ascii_digit() {
            return Err(invalid_decimal("unexpected character in exponent"));
        }
        magnitude = magnitude
            .checked_mul(10)
            .and_then(|value| value.checked_add(i64::from(byte - b'0')))
            .unwrap_or(MAX_DECIMAL_EXPONENT + 1);
        if magnitude > MAX_DECIMAL_EXPONENT {
            return Err(VerifiedError::Overflow);
        }
        position += 1;
    }
    Ok(if negative { -magnitude } else { magnitude })
}

impl DD128 {
    /// Multiplies both limbs by `2^exponent`, saturating to `±inf` / zero at the range edges.
    fn scale(self, exponent: i32) -> Self {
        if exponent == 0 || !self.hi.is_finite() || self.hi == 0.0 {
            return self;
        }
        let hi = scalb(self.hi, exponent);
        let lo = scalb(self.lo, exponent);
        Self::from_raw_pair(hi, lo)
    }

    /// Exact product of an integer-valued `f64` and a single limb, represented as a double-double.
    ///
    /// The integer is at most 53 bits, so the exact product has at most 106 significand bits and
    /// [`two_prod_exact`] recovers it without rounding. Keeping the residual limb is what makes
    /// range reduction accurate when the integer multiplier is large; rounding `integer * limb`
    /// to a single `f64` would discard up to half an ulp of the product and poison the residual.
    fn mul_integer_limb(integer: f64, limb: f64) -> Self {
        match two_prod_exact(integer, limb) {
            Some((product, error)) => Self::from_raw_pair(product, error),
            None => Self::from_f64(integer).mul(Self::from_f64(limb)),
        }
    }

    /// Core double-double addition for finite operands, following Hida-Li-Bailey.
    fn add_core(self, rhs: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let c = s2 + t1;
        let (v1, v2) = quick_two_sum(s1, c);
        let w = t2 + v2;
        let (hi, lo) = quick_two_sum(v1, w);
        Self { hi, lo }
    }

    /// Core double-double product assuming both operands are normalised into `[1, 4)`.
    ///
    /// Uses [`two_prod_unscaled`] directly because pre-scaled operands lie deep inside the
    /// normal Dekker window, avoiding redundant exponent extraction and rescaling.
    #[inline]
    fn mul_core(self, rhs: Self) -> Self {
        let (p1, p2) = two_prod_unscaled(self.hi, rhs.hi);
        let mixed = self.hi * rhs.lo + self.lo * rhs.hi;
        let (hi, lo) = quick_two_sum(p1, p2 + mixed);
        Self { hi, lo }
    }

    /// Accurate product of a double-double and a single `f64`.
    ///
    /// Avoids the zero-limb cross term and second `split_pair` call compared with
    /// `self.mul(DD128::from_f64(rhs))`.
    fn mul_f64(self, rhs: f64) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        if self.hi.is_infinite() || rhs.is_infinite() {
            if self.is_zero() || rhs == 0.0 {
                return Self::NAN;
            }
            return Self::from_f64(self.hi * rhs);
        }
        if self.is_zero() || rhs == 0.0 {
            let negative = (self.hi.is_sign_negative() != rhs.is_sign_negative())
                || (self.is_zero() && rhs != 0.0 && self.lo.is_sign_negative());
            return if negative {
                Self::ZERO.neg()
            } else {
                Self::ZERO
            };
        }

        let (left, left_exponent) = self.split_pair();
        let (right_mantissa, right_exponent) = split_exp(rhs);
        let (p1, p2) = two_prod_unscaled(left.hi, right_mantissa);
        let (hi, lo) = quick_two_sum(p1, p2 + left.lo * right_mantissa);
        Self { hi, lo }.scale(left_exponent + right_exponent)
    }

    /// Accurate quotient of a double-double divided by a single `f64`.
    ///
    /// Uses unscaled Dekker products for the leading quotient term and falls back to
    /// [`two_prod_exact`] for the refinement term in case `q2` is zero or subnormal.
    fn div_f64(self, rhs: f64) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        if rhs == 0.0 {
            if self.is_zero() {
                return Self::NAN;
            }
            let infinity = Self::from_f64(f64::INFINITY);
            return if self.hi.is_sign_negative() == rhs.is_sign_negative() {
                infinity
            } else {
                infinity.neg()
            };
        }
        if self.hi.is_infinite() {
            if rhs.is_infinite() {
                return Self::NAN;
            }
            return Self::from_f64(self.hi / rhs);
        }
        if rhs.is_infinite() || self.is_zero() {
            return Self::from_f64(self.hi / rhs);
        }

        let (numerator, numerator_exponent) = self.split_pair();
        let (denominator, denominator_exponent) = split_exp(rhs);

        let q1 = numerator.hi / denominator;
        let (p1_hi, p1_lo) = two_prod_unscaled(q1, denominator);
        let mut remainder = numerator.sub(Self {
            hi: p1_hi,
            lo: p1_lo,
        });
        let q2 = remainder.hi / denominator;
        let p2 = match two_prod_exact(q2, denominator) {
            Some((hi, lo)) => Self { hi, lo },
            None => Self::from_f64(q2 * denominator),
        };
        remainder = remainder.sub(p2);
        let q3 = remainder.hi / denominator;

        let (head, tail) = quick_two_sum(q1, q2);
        let (hi, lo) = quick_two_sum(head, tail + q3);
        Self { hi, lo }.scale(numerator_exponent - denominator_exponent)
    }

    /// Normalises a finite nonzero pair to `(mantissa, exponent)` with `|mantissa.hi| ∈ [1, 2)`.
    fn split_pair(self) -> (Self, i32) {
        let (mantissa, exponent) = split_exp(self.hi);
        let lo = scalb(self.lo, -exponent);
        (Self::from_raw_pair(mantissa, lo), exponent)
    }

    /// Evaluates the Taylor series `Σ term_k` until the next term falls below `2^-112` relative to
    /// the running sum, or until the iteration budget is exhausted.
    fn series_exp(argument: Self) -> Self {
        let mut sum = Self::ONE;
        let mut term = Self::ONE;
        let mut index = 1u32;
        // `exp` of the reduced argument `|r| < 0.35` converges in ~15 terms; the budget of 200
        // keeps the loop total without relying on a wall-clock or floating-point termination test
        // that could stall on a subnormal argument.
        while index < 200 {
            term = term.mul(argument).div_f64(f64::from(index));
            sum = sum.add(term);
            if term.hi.abs() <= sum.hi.abs() * 9.629_649_494_729_123e-35 {
                break;
            }
            index += 1;
        }
        sum
    }

    /// Evaluates `sin` and `cos` of the reduced argument `|r| <= π/4` simultaneously.
    fn series_sin_cos(argument: Self) -> (Self, Self) {
        let mut sin_term = argument;
        let mut cos_term = Self::ONE;
        let mut sin_sum = argument;
        let mut cos_sum = Self::ONE;
        let squared = argument.mul(argument);
        let mut index = 1u32;
        while index < 100 {
            let sin_denominator = f64::from(2 * index) * f64::from(2 * index + 1);
            sin_term = sin_term.mul(squared).div_f64(sin_denominator).neg();
            sin_sum = sin_sum.add(sin_term);

            let cos_denominator = f64::from(2 * index - 1) * f64::from(2 * index);
            cos_term = cos_term.mul(squared).div_f64(cos_denominator).neg();
            cos_sum = cos_sum.add(cos_term);

            let threshold = sin_sum.hi.abs() * 9.629_649_494_729_123e-35;
            if sin_term.hi.abs() <= threshold && cos_term.hi.abs() <= threshold {
                break;
            }
            index += 1;
        }
        (sin_sum, cos_sum)
    }

    /// Reduces `self` into `r ∈ (-π/4, π/4]` and returns `(r, quadrant)` with `quadrant ∈ 0..4`.
    fn reduce_quadrant(self) -> Option<(Self, i32)> {
        if self.hi.abs() > MAX_TRIG_ARGUMENT {
            return None;
        }
        let quotient = self.div(HALF_PI_DD);
        // `n` is exact because `|x| <= 1e15` keeps `n < 2^50`.
        let nearest = round_nearest_f64(quotient.to_f64());
        if !(-1.0e15..=1.0e15).contains(&nearest) {
            return None;
        }
        let mut quadrant = ((nearest as i64) & 3) as i32;
        // Subtract limb by limb; each integer-limb product is represented exactly as a
        // double-double pair, so cancellation leaves the residual accurate to the ~106 bits of
        // the difference rather than the ~53 bits of the unreduced argument.
        let mut reduced = self;
        let mut index = 0;
        while index < HALF_PI_LIMBS.len() {
            let product = Self::mul_integer_limb(nearest, HALF_PI_LIMBS[index]);
            if !product.is_finite() {
                return None;
            }
            reduced = reduced.sub(product);
            index += 1;
        }
        // A residual slightly outside the principal range means the quadrant estimate was off by
        // one; folding it back keeps the Taylor series inside its convergence window.
        let bound = HALF_PI_LIMBS[0];
        while reduced.hi > bound {
            reduced = reduced.sub(HALF_PI_DD);
            quadrant = (quadrant + 1) & 3;
        }
        while reduced.hi < -bound {
            reduced = reduced.add(HALF_PI_DD);
            quadrant = (quadrant + 3) & 3;
        }
        Some((reduced, quadrant))
    }

    /// Applies the pre-computed decimal exponent to `self` using exact power-of-ten chunks.
    fn scale_decimal(self, decimal_exponent: i64) -> Self {
        let mut value = self;
        let mut remaining = decimal_exponent;
        while remaining >= 22 {
            value = value.mul_f64(1e22);
            if !value.is_finite() {
                return value;
            }
            remaining -= 22;
        }
        while remaining <= -22 {
            value = value.div_f64(1e22);
            if value.is_zero() {
                return value;
            }
            remaining += 22;
        }
        if remaining > 0 {
            value = value.mul_f64(TEN_POW[remaining as usize]);
        } else if remaining < 0 {
            value = value.div_f64(TEN_POW[(-remaining) as usize]);
        }
        value
    }
}

/// Software double-double `(hi, lo)` giving ~106 significand bits (~31.9 decimal digits).
///
/// The 16-byte `#[repr(C)]` layout `{ hi, lo }` matches `ScalarKind::DoubleDouble128` wire ID
/// `201`, so a `DD128` buffer can be reinterpreted as the documented little-endian `[hi, lo]`
/// interchange format without conversion.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct DD128 {
    /// Leading limb: the correctly rounded 53-bit head of the value.
    hi: f64,
    /// Trailing limb: the next 53 bits of the value.
    lo: f64,
}

impl DD128 {
    /// The canonical NaN representation `(NaN, NaN)`.
    pub const NAN: Self = Self {
        hi: f64::NAN,
        lo: f64::NAN,
    };
    /// Additive identity `(0, 0)`.
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    /// Multiplicative identity `(1, 0)`.
    pub const ONE: Self = Self { hi: 1.0, lo: 0.0 };
    /// The exact value two.
    pub const TWO: Self = Self { hi: 2.0, lo: 0.0 };
    /// `π` to 106 bits.
    pub const PI: Self = Self {
        hi: PI_LIMBS[0],
        lo: PI_LIMBS[1],
    };
    /// `e` to 106 bits.
    pub const E: Self = Self {
        hi: E_LIMBS[0],
        lo: E_LIMBS[1],
    };
    /// `ln(2)` to 106 bits.
    pub const LN2: Self = Self {
        hi: LN2_LIMBS[0],
        lo: LN2_LIMBS[1],
    };
    /// `2^-104 ≈ 4.93e-32`, the spacing of `DD128` values near one.
    pub const EPS: Self = Self {
        hi: f64::from_bits(0x3970_0000_0000_0000),
        lo: 0.0,
    };

    /// Widens an `f64`; the result is exact because the low limb is zero.
    #[inline]
    #[must_use]
    pub const fn from_f64(value: f64) -> Self {
        if value.is_nan() {
            return Self::NAN;
        }
        if value.is_infinite() {
            return Self { hi: value, lo: 0.0 };
        }
        Self { hi: value, lo: 0.0 }
    }

    /// Converts an `i64` exactly: all 64 bits survive, unlike an `f64` cast (53 bits).
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        let magnitude = Self::from_u64(value.unsigned_abs());
        if value < 0 {
            magnitude.neg()
        } else {
            magnitude
        }
    }

    /// Converts a `u64` exactly by splitting it into two exact 32-bit halves.
    #[must_use]
    pub fn from_u64(value: u64) -> Self {
        let high = (value >> 32) as f64;
        let low = (value & 0xFFFF_FFFF) as f64;
        // Both terms are exact; `two_sum` recovers the identity of the sum without rounding.
        let (hi, lo) = two_sum(high * 4_294_967_296.0, low);
        Self { hi, lo }
    }

    /// Converts a `u128` by composing two exact `u64` halves (rounds beyond 106 bits).
    #[must_use]
    pub fn from_u128(value: u128) -> Self {
        let high = (value >> 64) as u64;
        let low = value as u64;
        if high == 0 {
            return Self::from_u64(low);
        }
        Self::from_u64(high).scale(64).add(Self::from_u64(low))
    }

    /// Builds a value from a raw limb pair and renormalises it.
    ///
    /// A `NaN` limb collapses the whole value to canonical `NaN`; an infinite head discards the
    /// tail because an infinite sum has no representable residual.
    #[must_use]
    pub fn from_raw_pair(hi: f64, lo: f64) -> Self {
        if hi.is_nan() || lo.is_nan() {
            return Self::NAN;
        }
        if hi.is_infinite() {
            return Self { hi, lo: 0.0 };
        }
        if lo.is_infinite() {
            return Self { hi: lo, lo: 0.0 };
        }
        let (head, tail) = two_sum(hi, lo);
        if head.is_nan() || tail.is_nan() {
            // Adding two finite opposite-sign infinities cannot happen, so a NaN here means the
            // finite sum overflowed to `±inf` (for example `MAX + MAX`).
            let sum = hi + lo;
            if sum.is_infinite() {
                return Self { hi: sum, lo: 0.0 };
            }
            return Self::NAN;
        }
        if head.is_infinite() {
            return Self { hi: head, lo: 0.0 };
        }
        Self { hi: head, lo: tail }
    }

    /// Parses a decimal literal such as `"-1.2345e-7"` into a double-double value.
    ///
    /// Up to 38 significant decimal digits are accumulated exactly, then scaled by the decimal
    /// exponent; the result therefore carries the full 106-bit precision of the type. Malformed
    /// syntax returns [`VerifiedError::InvalidDecimalFormat`] and an unrepresentable magnitude
    /// returns [`VerifiedError::Overflow`].
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::InvalidDecimalFormat`] for empty input, a sign without digits, a
    /// duplicate decimal point, a stray character, or an exponent without digits. Returns
    /// [`VerifiedError::Overflow`] when the decimal exponent exceeds `±100_000` or the scaled
    /// result is no longer finite.
    pub fn from_decimal_str(text: &str) -> Result<Self, VerifiedError> {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return Err(invalid_decimal("empty literal"));
        }

        let (negative, body_offset) = scan_sign(bytes)?;
        let body = &bytes[body_offset..];
        if let Some(special) = scan_special(body, negative) {
            return Ok(special);
        }

        let scan = scan_mantissa(body)?;
        // Validate the exponent even when the mantissa is zero so `"0e"`, `"0eINVALID"`, and
        // `"0e999999"` fail according to the documented contract.
        let exponent = scan_exponent(body, scan.consumed)?;
        if scan.mantissa == 0 {
            return Ok(if negative {
                Self::ZERO.neg()
            } else {
                Self::ZERO
            });
        }
        let decimal_exponent = exponent
            .saturating_add(scan.dropped_digits)
            .saturating_sub(scan.fractional_digits);
        if !(-MAX_DECIMAL_EXPONENT..=MAX_DECIMAL_EXPONENT).contains(&decimal_exponent) {
            return Err(VerifiedError::Overflow);
        }

        let magnitude = Self::from_u128(scan.mantissa).scale_decimal(decimal_exponent);
        if !magnitude.is_finite() {
            return Err(VerifiedError::Overflow);
        }
        Ok(if negative { magnitude.neg() } else { magnitude })
    }

    /// Renders the value with `precision` fractional decimal digits, rounding half away from zero.
    ///
    /// Digit extraction multiplies the residual by ten in double-double precision, so roughly 31
    /// significant digits are trustworthy; requesting more yields correct rounding of the
    /// double-double value rather than of the underlying real number.
    #[must_use]
    pub fn to_decimal_string(self, precision: usize) -> String {
        if self.is_nan() {
            return String::from("NaN");
        }
        if self.hi.is_infinite() {
            return String::from(if self.hi > 0.0 { "inf" } else { "-inf" });
        }

        let negative = self.hi < 0.0
            || (self.hi == 0.0 && (self.hi.is_sign_negative() || self.lo.is_sign_negative()));
        let magnitude = self.abs();
        if magnitude.is_zero() {
            return render_zero(negative, precision);
        }

        let (scaled, mut decimal_exponent) = normalise_to_decade(magnitude);
        // Keeping `k` significant digits is equivalent to rounding at the requested decimal
        // place: the leading digit sits at 10^E, so the cut after `precision` fractional digits
        // leaves exactly `E + precision + 1` significant digits.
        let precision_i64 = i64::try_from(precision).unwrap_or(i64::MAX / 2);
        let keep_signed = decimal_exponent
            .checked_add(precision_i64)
            .and_then(|value| value.checked_add(1))
            .unwrap_or(i64::MAX);
        if keep_signed < 0 {
            return render_zero(negative, precision);
        }
        if keep_signed == 0 {
            // The leading digit sits immediately below the rounding position: round the single
            // digit half away from zero into a carry at `10^decimal_exponent`.
            let first = extract_digits(scaled, 1).first().copied().unwrap_or(0);
            if first >= 5 {
                decimal_exponent += 1;
                return render_digits(negative, &[1u8], decimal_exponent, precision);
            }
            return render_zero(negative, precision);
        }

        let keep = usize::try_from(keep_signed)
            .unwrap_or(MAX_RENDER_DIGITS)
            .min(MAX_RENDER_DIGITS);
        let mut digits = extract_digits(scaled, keep.saturating_add(1));
        bracket_round(&mut digits, &mut decimal_exponent);
        render_digits(negative, &digits, decimal_exponent, precision)
    }

    /// Returns the leading limb.
    #[inline]
    #[must_use]
    pub const fn hi(self) -> f64 {
        self.hi
    }

    /// Returns the trailing limb.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> f64 {
        self.lo
    }

    /// Returns the value rounded to the nearest `f64`.
    #[inline]
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        self.hi
    }

    /// Returns the tightest `f64` interval that encloses `hi + lo`.
    ///
    /// The enclosure is exact to one unit in the last place: a representable value yields a
    /// degenerate interval, otherwise the endpoint on the side of the exact residual is nudged by
    /// a single `f64` step.
    #[must_use]
    pub fn to_interval_f64(self) -> IntervalF64 {
        if self.is_nan() {
            return IntervalF64::EMPTY;
        }
        if self.hi.is_infinite() {
            return if self.hi > 0.0 {
                IntervalF64::new(f64::MAX, f64::INFINITY).unwrap_or(IntervalF64::ENTIRE)
            } else {
                IntervalF64::new(f64::NEG_INFINITY, -f64::MAX).unwrap_or(IntervalF64::ENTIRE)
            };
        }
        let (sum, residual) = two_sum(self.hi, self.lo);
        if !sum.is_finite() {
            return if sum > 0.0 {
                IntervalF64::new(f64::MAX, f64::INFINITY).unwrap_or(IntervalF64::ENTIRE)
            } else {
                IntervalF64::new(f64::NEG_INFINITY, -f64::MAX).unwrap_or(IntervalF64::ENTIRE)
            };
        }
        if residual == 0.0 {
            return IntervalF64::new(sum, sum).unwrap_or(IntervalF64::EMPTY);
        }
        if residual > 0.0 {
            IntervalF64::new(sum, next_up_f64(sum)).unwrap_or(IntervalF64::EMPTY)
        } else {
            IntervalF64::new(next_down_f64(sum), sum).unwrap_or(IntervalF64::EMPTY)
        }
    }

    /// Serialises the value as `[hi, lo]` little-endian 64-bit lanes.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&self.hi.to_le_bytes());
        bytes[8..].copy_from_slice(&self.lo.to_le_bytes());
        bytes
    }

    /// Deserialises a value from `[hi, lo]` little-endian lanes and renormalises it.
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Self {
        let mut head = [0u8; 8];
        let mut tail = [0u8; 8];
        head.copy_from_slice(&bytes[..8]);
        tail.copy_from_slice(&bytes[8..]);
        Self::from_raw_pair(f64::from_le_bytes(head), f64::from_le_bytes(tail))
    }

    /// Reports whether both limbs are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }

    /// Reports whether either limb is `NaN`.
    #[inline]
    #[must_use]
    pub fn is_nan(self) -> bool {
        self.hi.is_nan() || self.lo.is_nan()
    }

    /// Reports whether the value is exactly zero.
    #[inline]
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }

    /// Reports whether the canonical invariant `hi + lo == hi` holds.
    #[must_use]
    pub fn is_canonical(self) -> bool {
        if self.is_nan() {
            return self.hi.is_nan() && self.lo.is_nan();
        }
        if self.hi.is_infinite() {
            return self.lo == 0.0;
        }
        if self.hi == 0.0 {
            return self.lo == 0.0;
        }
        self.hi + self.lo == self.hi
    }

    /// Returns the additive inverse.
    #[inline]
    #[must_use]
    pub fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// Returns the absolute value.
    #[must_use]
    pub fn abs(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            self.neg()
        } else {
            self
        }
    }

    /// Accurate double-double addition (`s + e == a + b` in exact arithmetic terms).
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        if self.hi.is_infinite() || rhs.hi.is_infinite() {
            let sum = self.hi + rhs.hi;
            return Self::from_f64(sum);
        }
        let head_sum = self.hi + rhs.hi;
        if head_sum.is_infinite() {
            // Finite overflow saturates to the signed infinity instead of corrupting the tail.
            return Self::from_f64(head_sum);
        }
        self.add_core(rhs)
    }

    /// Accurate double-double subtraction.
    #[inline]
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    /// Accurate double-double product with exponent rescaling.
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        if self.hi.is_infinite() || rhs.hi.is_infinite() {
            if self.is_zero() || rhs.is_zero() {
                return Self::NAN;
            }
            return Self::from_f64(self.hi * rhs.hi);
        }
        if self.is_zero() || rhs.is_zero() {
            // Preserve the sign of the product of the zero operand's sign bit.
            let negative = (self.hi.is_sign_negative() != rhs.hi.is_sign_negative())
                || (self.is_zero() && !rhs.is_zero() && self.lo.is_sign_negative())
                || (rhs.is_zero() && !self.is_zero() && rhs.lo.is_sign_negative());
            return if negative {
                Self::ZERO.neg()
            } else {
                Self::ZERO
            };
        }

        let (left, left_exponent) = self.split_pair();
        let (right, right_exponent) = rhs.split_pair();
        let product = left.mul_core(right);
        product.scale(left_exponent + right_exponent)
    }

    /// Accurate double-double division with three refinement steps.
    #[must_use]
    pub fn div(self, rhs: Self) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        if rhs.is_zero() {
            if self.is_zero() {
                return Self::NAN;
            }
            let infinity = Self::from_f64(f64::INFINITY);
            return if self.hi.is_sign_negative() == rhs.hi.is_sign_negative() {
                infinity
            } else {
                infinity.neg()
            };
        }
        if self.hi.is_infinite() {
            if rhs.hi.is_infinite() {
                return Self::NAN;
            }
            return Self::from_f64(self.hi / rhs.hi);
        }
        if rhs.hi.is_infinite() || self.is_zero() {
            return Self::from_f64(self.hi / rhs.hi);
        }

        let (numerator, numerator_exponent) = self.split_pair();
        let (denominator, denominator_exponent) = rhs.split_pair();

        let q1 = numerator.hi / denominator.hi;
        let mut remainder = numerator.sub(denominator.mul_f64(q1));
        let q2 = remainder.hi / denominator.hi;
        remainder = remainder.sub(denominator.mul_f64(q2));
        let q3 = remainder.hi / denominator.hi;

        let (head, tail) = quick_two_sum(q1, q2);
        let (hi, lo) = quick_two_sum(head, tail + q3);
        Self { hi, lo }.scale(numerator_exponent - denominator_exponent)
    }

    /// Accurate double-double square root (Newton refinement of the `f64` root).
    #[must_use]
    pub fn sqrt(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }
        if self.hi < 0.0 {
            return Self::NAN;
        }
        if self.hi.is_infinite() {
            return Self::from_f64(f64::INFINITY);
        }
        if self.is_zero() {
            return Self::from_f64(if self.hi.is_sign_negative() {
                -0.0
            } else {
                0.0
            });
        }
        let seed = sqrt_f64(self.hi);
        let seed_dd = Self::from_f64(seed);
        // One Newton step in double-double precision lifts the 53-bit seed to ~106 bits:
        // `x + (a - x²) / (2x)`.
        let residual = self.sub(seed_dd.mul_f64(seed));
        let correction = residual.div(seed_dd.scale(1));
        seed_dd.add(correction)
    }

    /// Raises the value to an integer power by binary exponentiation.
    #[must_use]
    pub fn pown(self, exponent: i32) -> Self {
        if exponent == 0 {
            return Self::ONE;
        }
        if self.is_nan() {
            return Self::NAN;
        }
        let result = self.pown_unsigned(exponent.unsigned_abs());
        if exponent < 0 {
            Self::ONE.div(result)
        } else {
            result
        }
    }

    /// Raises the value to a non-negative integer power by binary exponentiation.
    pub(crate) fn pown_unsigned(self, exponent: u32) -> Self {
        let mut result = Self::ONE;
        let mut factor = self;
        let mut power = exponent;
        while power > 0 {
            if power & 1 == 1 {
                result = result.mul(factor);
            }
            power >>= 1;
            if power > 0 {
                factor = factor.mul(factor);
            }
        }
        result
    }

    /// Multiplies two `DD128` values while tracking a conservative outward-rounded relative error
    /// bound `(product, rel_err)`.
    ///
    /// Returns `rel_err = 0.0` only when both inputs had zero error and the product is proven
    /// bit-exact; otherwise composes `(1 + err_a) * (1 + err_b) * (1 + DD_MUL_REL_BOUND) - 1`
    /// using outward-rounded upper bounds.
    fn mul_bounded(lhs: Self, lhs_err: f64, rhs: Self, rhs_err: f64) -> (Self, f64) {
        if lhs.is_nan() || rhs.is_nan() {
            return (Self::NAN, 1.0);
        }
        if lhs.hi.is_infinite() || rhs.hi.is_infinite() {
            if lhs.is_zero() || rhs.is_zero() {
                return (Self::NAN, 1.0);
            }
            return (Self::from_f64(lhs.hi * rhs.hi), 0.0);
        }
        if lhs.is_zero() || rhs.is_zero() {
            return (lhs.mul(rhs), 0.0);
        }

        let (left, left_exponent) = lhs.split_pair();
        let (right, right_exponent) = rhs.split_pair();
        let combined_exponent = left_exponent + right_exponent;
        let product = left.mul_core(right).scale(combined_exponent);

        // Certify exactness only when both low limbs are zero, the high product split is exact,
        // `two_sum` recovers the pair without rounding, and rescaling stays strictly normal.
        let step_exact = if left.lo == 0.0 && right.lo == 0.0 {
            let (p1, p2) = two_prod_unscaled(left.hi, right.hi);
            let (hi, lo) = quick_two_sum(p1, p2);
            let (check_hi, check_lo) = two_sum(p1, p2);
            let hi_ok = scale_pow2_checked(hi, combined_exponent)
                .is_some_and(|v| v.to_bits() == product.hi.to_bits());
            let lo_ok = lo == 0.0
                || scale_pow2_checked(lo, combined_exponent)
                    .is_some_and(|v| v.to_bits() == product.lo.to_bits());
            check_hi == hi && check_lo == lo && hi_ok && lo_ok
        } else {
            false
        };

        if step_exact && lhs_err == 0.0 && rhs_err == 0.0 {
            return (product, 0.0);
        }
        if lhs_err >= 0.5 || rhs_err >= 0.5 {
            return (product, 1.0);
        }
        let ab = IntervalF64::add_up(
            IntervalF64::add_up(lhs_err, rhs_err),
            IntervalF64::mul_up(lhs_err, rhs_err),
        );
        let err = IntervalF64::add_up(
            IntervalF64::add_up(ab, DD_MUL_REL_BOUND),
            IntervalF64::mul_up(ab, DD_MUL_REL_BOUND),
        );
        (product, err)
    }

    /// Raises `self` to a non-negative integer power while propagating a conservative relative
    /// error bound for certified interval endpoints.
    ///
    /// Exact integer/dyadic powers such as `(-2)^3` and `3^3` preserve `rel_err = 0.0`; inexact
    /// repeated squaring amplifies rounding error proportionally to the exponent (`~n * 2^-100`
    /// worst case) rather than `log2(n)`.
    pub(crate) fn pown_unsigned_bounded(self, exponent: u32) -> (Self, f64) {
        if exponent == 0 {
            return (Self::ONE, 0.0);
        }
        let mut have_result = false;
        let mut result = Self::ONE;
        let mut result_err = 0.0_f64;
        let mut factor = self;
        let mut factor_err = 0.0_f64;
        let mut power = exponent;
        while power > 0 {
            if power & 1 == 1 {
                if have_result {
                    (result, result_err) =
                        Self::mul_bounded(result, result_err, factor, factor_err);
                } else {
                    result = factor;
                    result_err = factor_err;
                    have_result = true;
                }
            }
            power >>= 1;
            if power > 0 {
                (factor, factor_err) = Self::mul_bounded(factor, factor_err, factor, factor_err);
            }
        }
        (result, result_err)
    }

    /// Computes `e^self` with double-double accuracy.
    ///
    /// The argument is reduced by `k·ln 2` using a four-limb `ln 2`, the residual is summed by the
    /// Taylor series, and the result is rescaled by the exact power of two `2^k`.
    #[must_use]
    pub fn exp(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }
        if self.hi.is_infinite() {
            return if self.hi > 0.0 {
                Self::from_f64(f64::INFINITY)
            } else {
                Self::ZERO
            };
        }
        // `ln(f64::MAX) ≈ 709.7827`; values above 710 certainly overflow the head limb, and
        // values below -746 round to zero, so they can be saturated without range reduction.
        if self.hi > 710.0 {
            return Self::from_f64(f64::INFINITY);
        }
        if self.hi < -746.0 {
            return Self::ZERO;
        }

        let quotient = self.div(Self::LN2);
        let nearest = round_nearest_f64(quotient.to_f64());
        if !(-1.0e4..=1.0e4).contains(&nearest) {
            return if nearest > 0.0 {
                Self::from_f64(f64::INFINITY)
            } else {
                Self::ZERO
            };
        }

        // Each integer-limb product is exact in double-double, so the reduced argument retains
        // full relative precision even for large `|self|`.
        let mut reduced = self;
        for &limb in &LN2_LIMBS {
            reduced = reduced.sub(Self::mul_integer_limb(nearest, limb));
        }
        Self::series_exp(reduced).scale(nearest as i32)
    }

    /// Computes the natural logarithm with double-double accuracy.
    ///
    /// The argument is normalised to `[1/√2, √2)`, where the `atanh` series in
    /// `s = (m - 1)/(m + 1)` converges geometrically, and the binary exponent is folded back
    /// through a four-limb `ln 2`.
    #[must_use]
    pub fn log(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }
        if self.hi < 0.0 {
            return Self::NAN;
        }
        if self.is_zero() {
            return Self::from_f64(f64::NEG_INFINITY);
        }
        if self.hi.is_infinite() {
            return Self::from_f64(f64::INFINITY);
        }

        let (mut mantissa, exponent) = self.split_pair();
        let sqrt_two_hi = 1.414_213_562_373_095_1;
        let effective_exponent = if mantissa.hi > sqrt_two_hi {
            // Bring the mantissa into `[1/√2, 1)`: `m·2^e = (m/2)·2^(e+1)`.
            mantissa = mantissa.scale(-1);
            exponent + 1
        } else {
            exponent
        };

        let numerator = mantissa.sub(Self::ONE);
        let denominator = mantissa.add(Self::ONE);
        let ratio = numerator.div(denominator);
        let squared = ratio.mul(ratio);

        let mut sum = ratio;
        let mut term = ratio;
        let mut index = 1u32;
        while index < 100 {
            term = term.mul(squared);
            let addend = term.div_f64(f64::from(2 * index + 1));
            sum = sum.add(addend);
            if addend.hi.abs() <= sum.hi.abs() * 9.629_649_494_729_123e-35 {
                break;
            }
            index += 1;
        }
        let logarithm_of_mantissa = sum.add(sum);

        if effective_exponent == 0 {
            logarithm_of_mantissa
        } else {
            let scale = f64::from(effective_exponent);
            let mut result = logarithm_of_mantissa;
            for &limb in &LN2_LIMBS {
                result = result.add(Self::mul_integer_limb(scale, limb));
            }
            result
        }
    }

    /// Clamps a trigonometric result to the exact mathematical range `[-1, 1]`.
    ///
    /// Range-reduction rounding can leave a value a few double-double ulps beyond `±1` near an
    /// extremum; snapping it to the exact endpoint keeps `DD128::sin`/`cos` within the real range
    /// and preserves containment when the interval layer clamps to `[-1, 1]`.
    fn clamp_unit(value: Self) -> Self {
        if value.hi > 1.0 || (value.hi == 1.0 && value.lo > 0.0) {
            Self::ONE
        } else if value.hi < -1.0 || (value.hi == -1.0 && value.lo < 0.0) {
            Self::ONE.neg()
        } else {
            value
        }
    }

    /// Computes `sin(self)` with double-double accuracy for `|self| <= 1e15`.
    ///
    /// Arguments beyond that bound would need a quadrant index wider than `2^53`; they return
    /// `NaN` rather than a silently wrong value, matching the documented accuracy contract.
    #[must_use]
    pub fn sin(self) -> Self {
        if self.is_nan() || self.hi.is_infinite() {
            return Self::NAN;
        }
        match self.reduce_quadrant() {
            Some((reduced, quadrant)) => {
                let (sine, cosine) = Self::series_sin_cos(reduced);
                let result = match quadrant {
                    0 => sine,
                    1 => cosine,
                    2 => sine.neg(),
                    _ => cosine.neg(),
                };
                Self::clamp_unit(result)
            }
            None => Self::NAN,
        }
    }

    /// Computes `cos(self)` with double-double accuracy for `|self| <= 1e15`.
    #[must_use]
    pub fn cos(self) -> Self {
        if self.is_nan() || self.hi.is_infinite() {
            return Self::NAN;
        }
        match self.reduce_quadrant() {
            Some((reduced, quadrant)) => {
                let (sine, cosine) = Self::series_sin_cos(reduced);
                let result = match quadrant {
                    0 => cosine,
                    1 => sine.neg(),
                    2 => cosine.neg(),
                    _ => sine,
                };
                Self::clamp_unit(result)
            }
            None => Self::NAN,
        }
    }

    /// Total ordering used by radix sorts: `NaN` sorts last, then `+0 == -0`, then numeric order.
    #[must_use]
    pub fn partial_cmp_total(self, rhs: Self) -> Ordering {
        let left_nan = self.is_nan();
        let right_nan = rhs.is_nan();
        if left_nan || right_nan {
            // `NaN` sorts after every number; two `NaN`s compare equal so that a sort is total.
            return match (left_nan, right_nan) {
                (false, true) => Ordering::Less,
                (true, false) => Ordering::Greater,
                (true, true) | (false, false) => Ordering::Equal,
            };
        }
        if self.hi < rhs.hi {
            return Ordering::Less;
        }
        if self.hi > rhs.hi {
            return Ordering::Greater;
        }
        if self.lo < rhs.lo {
            return Ordering::Less;
        }
        if self.lo > rhs.lo {
            return Ordering::Greater;
        }
        Ordering::Equal
    }
}

impl PartialEq for DD128 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hi == other.hi && self.lo == other.lo
    }
}

impl PartialOrd for DD128 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            None
        } else {
            Some(self.partial_cmp_total(*other))
        }
    }
}

impl Neg for DD128 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self::neg(self)
    }
}

impl Add for DD128 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::add(self, rhs)
    }
}

impl Sub for DD128 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::sub(self, rhs)
    }
}

impl Mul for DD128 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self::mul(self, rhs)
    }
}

impl Div for DD128 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        Self::div(self, rhs)
    }
}

impl fmt::Display for DD128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_nan() {
            return f.write_str("NaN");
        }
        let precision = f.precision().unwrap_or(30);
        f.pad_integral(
            !self.hi.is_sign_negative(),
            "",
            &self.abs().to_decimal_string(precision),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accumulate_limbs(limbs: &[f64]) -> DD128 {
        let mut accumulator = DD128::ZERO;
        for &limb in limbs.iter().rev() {
            accumulator = accumulator.add(DD128::from_f64(limb));
        }
        accumulator
    }

    #[test]
    fn precomputed_constants_match_limb_accumulation() {
        let half_pi = accumulate_limbs(&HALF_PI_LIMBS);
        assert_eq!(HALF_PI_DD.hi.to_bits(), half_pi.hi.to_bits());
        assert_eq!(HALF_PI_DD.lo.to_bits(), half_pi.lo.to_bits());

        let ln2 = accumulate_limbs(&LN2_LIMBS);
        assert_eq!(DD128::LN2.hi.to_bits(), ln2.hi.to_bits());
        assert_eq!(DD128::LN2.lo.to_bits(), ln2.lo.to_bits());
    }

    #[test]
    fn mul_f64_and_div_f64_match_full_dd128_ops() {
        for &a_pair in &[
            (1.5_f64, f64::from_bits(0x3C30_0000_0000_0000)),
            (-3.25_f64, f64::from_bits(0xBC10_0000_0000_0000)),
            (0.0_f64, 0.0),
            (-0.0_f64, -0.0),
            (f64::INFINITY, 0.0),
            (f64::NEG_INFINITY, 0.0),
            (f64::MAX, 0.0),
            (f64::MIN_POSITIVE, 0.0),
        ] {
            let a = DD128::from_raw_pair(a_pair.0, a_pair.1);
            for &b in &[
                0.0_f64,
                -0.0,
                1.0,
                -2.0,
                3.0,
                10.0,
                1e22,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ] {
                let db = DD128::from_f64(b);
                let got_mul = a.mul_f64(b);
                let exp_mul = a.mul(db);
                if exp_mul.is_nan() {
                    assert!(got_mul.is_nan());
                } else {
                    assert_eq!(got_mul.hi.to_bits(), exp_mul.hi.to_bits());
                    assert_eq!(got_mul.lo.to_bits(), exp_mul.lo.to_bits());
                }
                let got_div = a.div_f64(b);
                let exp_div = a.div(db);
                if exp_div.is_nan() {
                    assert!(got_div.is_nan());
                } else {
                    assert_eq!(got_div.hi.to_bits(), exp_div.hi.to_bits());
                    assert_eq!(got_div.lo.to_bits(), exp_div.lo.to_bits());
                }
            }
        }
    }
}
