//! Error-Free Transformations (EFT) for exact IEEE 754 binary64 arithmetic.
//!
//! Every routine here is a Knuth or Dekker transformation that produces an exact `(head, tail)`
//! pair: the floating-point head is the correctly rounded result and the tail carries the discarded
//! information. Interval and double-double arithmetic are built on these primitives, so a compiler
//! contraction (`-fp-contract=fast`) or reassociation would silently destroy the enclosure
//! guarantees. [`verify_eft_canary`] detects exactly that.
//!
//! Exact float comparisons are intentional here: the canary and the EFT laws assert bit-level
//! IEEE identities (`sum == 1.0`, `tail == 2^-53`), for which an epsilon margin would defeat the
//! test.
#![allow(clippy::float_cmp)]

use alloc::vec::Vec;

use bopix_error::VerifiedError;

use crate::ieee_bits::{scale_pow2_checked, split_exp, sqrt_f64};

/// Dekker splitter constant `2^27 + 1`.
///
/// Splitting a 53-bit significand with this constant yields two exactly representable halves of at
/// most 26 and 27 bits, which is the precondition for the exact product residual.
pub const VELTKAMP_SPLITTER: f64 = 134_217_729.0;

/// `2^-52`, the unit in the last place of values in `[1, 2)`.
const TWO_POW_NEG_52: f64 = f64::from_bits(0x3CB0_0000_0000_0000);
/// `2^-51`.
const TWO_POW_NEG_51: f64 = f64::from_bits(0x3CC0_0000_0000_0000);
/// `2^-104`.
const TWO_POW_NEG_104: f64 = f64::from_bits(0x3970_0000_0000_0000);
/// `2^-53`.
const TWO_POW_NEG_53: f64 = f64::from_bits(0x3CA0_0000_0000_0000);
/// `2^-459`, lower bound of the unscaled [`two_prod_exact`] fast-path box.
///
/// With both operands at least `2^-459`, the lowest representable product bit sits at exponent
/// `-459 + -459 - 104 = -1022`, which is `f64::MIN_POSITIVE`; every nonzero residual is therefore
/// strictly normal and matches the scaled path bit-for-bit.
const TWO_POW_NEG_459: f64 = f64::from_bits(0x2340_0000_0000_0000);
/// `2^490`, upper bound of the unscaled [`two_prod_exact`] fast-path box.
///
/// Well below both the Veltkamp split threshold (`2^995`) and the product overflow limit
/// (`sqrt(f64::MAX) ≈ 2^512`), so neither splitting nor any Dekker cross term can overflow.
const TWO_POW_490: f64 = f64::from_bits(0x5E90_0000_0000_0000);

/// Knuth's `TwoSum`: returns `(s, e)` with `s = RN(a + b)` and `s + e == a + b` exactly.
///
/// The six-operation form needs no magnitude ordering and is valid for every finite input whose
/// sum does not overflow. If `a + b` overflows to `±inf` the tail is meaningless and callers must
/// handle the infinite head separately.
#[inline]
#[must_use]
pub const fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

/// Fast `TwoSum` for operands already ordered by magnitude (`|a| >= |b|`).
///
/// Saves three floating-point operations relative to [`two_sum`] and is the hot path inside
/// double-double renormalisation, where the ordering invariant is maintained by construction.
#[inline]
#[must_use]
pub const fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let err = b - (s - a);
    (s, err)
}

/// Veltkamp split of a pre-scaled finite operand into 26/27-bit halves.
///
/// Returns `(hi, lo)` with `a == hi + lo` exactly. The operand must satisfy `|a| < 2^996` so that
/// `a * (2^27 + 1)` does not overflow; [`two_prod_exact`] guarantees that by pre-normalising both
/// factors into `[1, 2)`.
#[inline]
#[must_use]
pub const fn veltkamp_split(a: f64) -> (f64, f64) {
    let c = a * VELTKAMP_SPLITTER;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}

/// Unscaled Dekker `TwoProd` for pre-bounded finite operands.
///
/// Preconditions: `|a|, |b| < 2^996` (no Veltkamp split overflow), `|a * b|` and every Dekker
/// cross term stay finite, and either the residual is zero or strictly normal (`|a|, |b|` in
/// `[2^-459, 2^490]` suffices). Callers outside those bounds must use [`two_prod_exact`].
#[inline]
#[must_use]
pub(crate) const fn two_prod_unscaled(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    let (hi_a, lo_a) = veltkamp_split(a);
    let (hi_b, lo_b) = veltkamp_split(b);
    let residual = ((hi_a * hi_b - product) + hi_a * lo_b + lo_a * hi_b) + lo_a * lo_b;
    (product, residual)
}

/// Exact Dekker product: returns `(p, e)` with `p = RN(a * b)` and `p + e == a * b` exactly.
///
/// Returns `None` when the residual cannot be certified:
/// - any non-finite operand,
/// - a product that overflows to `±inf`,
/// - a residual that would need subnormal precision.
///
/// Operands inside `[2^-459, 2^490]` take an unscaled Dekker fast path with zero exponent
/// extraction or rescaling; everything outside that box falls back to the scaled path, keeping
/// exact coverage across the full finite binary64 range with bit-identical output.
#[must_use]
pub fn two_prod_exact(a: f64, b: f64) -> Option<(f64, f64)> {
    let abs_a = a.abs();
    let abs_b = b.abs();
    if (TWO_POW_NEG_459..=TWO_POW_490).contains(&abs_a)
        && (TWO_POW_NEG_459..=TWO_POW_490).contains(&abs_b)
    {
        return Some(two_prod_unscaled(a, b));
    }
    two_prod_scaled(a, b)
}

/// Scaled fallback for [`two_prod_exact`] outside `[2^-459, 2^490]`.
#[cold]
fn two_prod_scaled(a: f64, b: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let product = a * b;
    if !product.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        // `±0 * finite == ±0` exactly, and the residual is a signed zero.
        return Some((product, product * 0.0));
    }

    let (mantissa_a, exponent_a) = split_exp(a);
    let (mantissa_b, exponent_b) = split_exp(b);
    let combined_exponent = exponent_a + exponent_b;

    let (hi_a, lo_a) = veltkamp_split(mantissa_a);
    let (hi_b, lo_b) = veltkamp_split(mantissa_b);
    let product_scaled = mantissa_a * mantissa_b;
    let residual_scaled =
        ((hi_a * hi_b - product_scaled) + hi_a * lo_b + lo_a * hi_b) + lo_a * lo_b;

    // The scaled product must map back to the hardware product bit for bit, otherwise the scaling
    // window straddled an underflow boundary and no exact residual exists.
    let restored = scale_pow2_checked(product_scaled, combined_exponent)?;
    if restored.to_bits() != product.to_bits() {
        return None;
    }
    let residual = scale_pow2_checked(residual_scaled, combined_exponent)?;
    Some((product, residual))
}

/// Returns the exact sign (`-1`, `0`, `+1`) of a finite sum of floating-point terms.
///
/// The terms are accumulated into a Shewchuk non-overlapping expansion with `two_sum`, so no
/// intermediate rounding can swallow a small residual. The leading nonzero component of the
/// expansion carries the sign of the exact sum. Callers must only pass finite terms.
pub(crate) fn exact_sum_sign(terms: &[f64]) -> i32 {
    // Fast stack buffer covers internal callers (at most 3-4 terms) without allocating; longer
    // inputs spill into a heap-backed Shewchuk expansion so exactness never degrades.
    let mut stack = [0.0_f64; 16];
    let mut stack_len = 0usize;
    let mut heap: Vec<f64> = Vec::new();
    for &term in terms {
        if term == 0.0 {
            continue;
        }
        let mut carry = term;
        if heap.is_empty() {
            let mut index = 0usize;
            while index < stack_len {
                let (sum, error) = two_sum(carry, stack[index]);
                stack[index] = error;
                carry = sum;
                index += 1;
            }
            if carry != 0.0 {
                if stack_len < stack.len() {
                    stack[stack_len] = carry;
                    stack_len += 1;
                } else {
                    heap.reserve(stack_len + 8);
                    heap.extend_from_slice(&stack[..stack_len]);
                    heap.push(carry);
                }
            }
        } else {
            for slot in &mut heap {
                let (sum, error) = two_sum(carry, *slot);
                *slot = error;
                carry = sum;
            }
            if carry != 0.0 {
                heap.push(carry);
            }
        }
    }
    let expansion = if heap.is_empty() {
        &stack[..stack_len]
    } else {
        heap.as_slice()
    };
    let mut index = expansion.len();
    while index > 0 {
        index -= 1;
        let component = expansion[index];
        if component != 0.0 {
            return if component > 0.0 { 1 } else { -1 };
        }
    }
    0
}

/// Exact residual of `x - r * r` for a candidate square root `r`.
///
/// Returns `None` when [`two_prod_exact`] cannot certify the product. A positive residual means
/// `r < sqrt(x)` and a negative one means `r > sqrt(x)`, which fixes the outward rounding
/// direction of an interval root. A zero residual proves `x` is an exact square of `r`. The sign
/// and zero-ness of the returned value are exact; the magnitude is the rounded residual.
#[must_use]
pub fn sqrt_residual(x: f64, r: f64) -> Option<f64> {
    let (product, product_error) = two_prod_exact(r, r)?;
    if !x.is_finite() {
        return None;
    }
    let sign = exact_sum_sign(&[x, -product, -product_error]);
    if sign == 0 {
        return Some(0.0);
    }
    let (head, tail) = two_sum(x, -product);
    let residual = (head - product_error) + tail;
    if residual == 0.0 || (residual > 0.0) != (sign > 0) {
        // Preserve the certified sign even if the rounded residual cancelled to zero.
        return Some(if sign > 0 {
            f64::from_bits(1)
        } else {
            -f64::from_bits(1)
        });
    }
    Some(residual)
}

/// Fast-math canary: verifies that the compiler emits strict IEEE 754 operations.
///
/// Each check targets an identity that `-ffast-math` style optimisation is allowed to break:
/// rounding of inexact literals, reciprocal accuracy, non-associativity, and the exactness of the
/// `TwoSum` / `TwoProd` / `Veltkamp` laws. Any mismatch returns
/// [`VerifiedError::EftInvariantViolated`] carrying the identifier of the broken check.
///
/// # Errors
///
/// Returns [`VerifiedError::EftInvariantViolated`] naming the first check that failed, which
/// means the compiler emitted a non-strict floating-point operation and every enclosure in this
/// crate must be considered untrustworthy.
pub fn verify_eft_canary() -> Result<(), VerifiedError> {
    let violated = |check: &'static str| VerifiedError::EftInvariantViolated { check };

    // 1. Inexact decimal literals must round to nearest-even.
    let decimal_sum: f64 = 0.1_f64 + 0.2_f64;
    if decimal_sum.to_bits() != 0x3FD3_3333_3333_3334 {
        return Err(violated("decimal_rounding"));
    }
    // 2. Reciprocal must be correctly rounded, not a hardware reciprocal estimate.
    let reciprocal: f64 = 1.0_f64 / 3.0_f64;
    if reciprocal.to_bits() != 0x3FD5_5555_5555_5555 {
        return Err(violated("reciprocal_rounding"));
    }
    // 3. Addition must not be reassociated across magnitudes.
    if (1.0e16 + 1.0) + 1.0 == 1.0e16 + (1.0 + 1.0) {
        return Err(violated("reassociation"));
    }

    // 4. Knuth TwoSum must recover the exact rounding error for a tiny addend.
    let (sum, tail) = two_sum(1.0, TWO_POW_NEG_53);
    if sum != 1.0 || tail != TWO_POW_NEG_53 {
        return Err(violated("two_sum_tiny_addend"));
    }
    // 5. Knuth TwoSum must recover a unit addend far below the leading term.
    let (sum, tail) = two_sum(1.0e20, 1.0);
    if sum != 1.0e20 || tail != 1.0 {
        return Err(violated("two_sum_wide_addend"));
    }

    // 6. Dekker TwoProd: (1 + 2^-52)^2 == 1 + 2^-51 + 2^-104 exactly.
    match two_prod_exact(1.0 + TWO_POW_NEG_52, 1.0 + TWO_POW_NEG_52) {
        Some((product, residual)) => {
            if product != 1.0 + TWO_POW_NEG_51 {
                return Err(violated("two_prod_head"));
            }
            if residual != TWO_POW_NEG_104 {
                return Err(violated("two_prod_tail"));
            }
        }
        None => return Err(violated("two_prod_unavailable")),
    }

    // 7. Veltkamp splitting must reconstruct the operand exactly.
    let operand = 1.0 + TWO_POW_NEG_52;
    let (hi, lo) = veltkamp_split(operand);
    if hi + lo != operand || lo == 0.0 {
        return Err(violated("veltkamp_reconstruct"));
    }

    // 8. Square root must be correctly rounded on both rational and irrational inputs.
    if sqrt_f64(2.25) != 1.5 || sqrt_f64(2.0).to_bits() != 0x3FF6_A09E_667F_3BCD {
        return Err(violated("sqrt_rounding"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ieee_bits::pow2;

    #[test]
    fn exact_sum_sign_spills_past_stack_buffer_without_precision_loss() {
        // 17 non-overlapping powers fill the 16-slot stack buffer and force a heap spill before
        // the tiny residual and negations arrive; any lossy fallback would return 0.
        let mut terms_pos = alloc::vec::Vec::with_capacity(35);
        let mut terms_neg = alloc::vec::Vec::with_capacity(35);
        let mut terms_zero = alloc::vec::Vec::with_capacity(34);
        for step in 0..17_i32 {
            let power = pow2(step * 60);
            terms_pos.push(power);
            terms_neg.push(power);
            terms_zero.push(power);
        }
        let tiny_residual = pow2(-100);
        terms_pos.push(tiny_residual);
        terms_neg.push(-tiny_residual);
        for step in 0..17_i32 {
            let neg_power = -pow2(step * 60);
            terms_pos.push(neg_power);
            terms_neg.push(neg_power);
            terms_zero.push(neg_power);
        }
        assert_eq!(exact_sum_sign(&terms_pos), 1);
        assert_eq!(exact_sum_sign(&terms_neg), -1);
        assert_eq!(exact_sum_sign(&terms_zero), 0);

        // Interleaved zeros and reversed descending powers still cancel exactly.
        let mut reversed = alloc::vec::Vec::with_capacity(36);
        reversed.push(0.0);
        for step in (0..17_i32).rev() {
            reversed.push(pow2(step * 60));
        }
        reversed.push(tiny_residual);
        for step in (0..17_i32).rev() {
            reversed.push(-pow2(step * 60));
        }
        assert_eq!(exact_sum_sign(&reversed), 1);
    }

    #[test]
    fn two_prod_exact_matches_scaled_path_across_boundaries() {
        let mantissas = [1.0_f64, 1.0 + TWO_POW_NEG_52, 1.5, 2.0 - TWO_POW_NEG_52];
        let boundary_exponents = [-480_i32, -479, -460, -459, -458, 0, 489, 490, 491, 995, 996];
        let mut values = alloc::vec::Vec::new();
        for &exp in &boundary_exponents {
            let scale = pow2(exp);
            for &m in &mantissas {
                let v = m * scale;
                values.push(v);
                values.push(-v);
            }
        }
        values.push(f64::MAX);
        values.push(-f64::MAX);
        values.push(f64::MIN_POSITIVE);
        values.push(f64::from_bits(1));
        values.push(f64::from_bits(0x000F_FFFF_FFFF_FFFF));
        values.push(0.0);
        values.push(-0.0);

        for &a in &values {
            for &b in &values {
                let got = two_prod_exact(a, b);
                let expected = two_prod_scaled(a, b);
                match (got, expected) {
                    (Some((p1, e1)), Some((p2, e2))) => {
                        assert_eq!(
                            p1.to_bits(),
                            p2.to_bits(),
                            "head mismatch for {a:e} * {b:e}"
                        );
                        assert_eq!(
                            e1.to_bits(),
                            e2.to_bits(),
                            "tail mismatch for {a:e} * {b:e}"
                        );
                    }
                    (None, None) => {}
                    _ => panic!(
                        "Option mismatch for {a:e} * {b:e}: got {got:?}, expected {expected:?}"
                    ),
                }
            }
        }
    }
}
