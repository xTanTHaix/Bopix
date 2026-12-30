//! Slice-level public dispatch API (spec §2.3).
//!
//! Every function validates slice lengths first and returns
//! [`SimdError::InvalidBufferLength`] (`E0603`) on mismatch; empty slices
//! are accepted and return `Ok(())`. Elementwise arithmetic, `sqrt`,
//! `fma`, canonical sums, and the `exp`/`sin`/`cos`/`log` fast paths
//! delegate to [`crate::arch`] tier dispatch (scalar under Miri); the
//! remaining transcendentals and specials run the accurate scalar kernels
//! from [`crate::transcendental`] and [`crate::special`] lane by lane.
//! Batch `f16`/`bf16`/FP8 conversions live in [`crate::float_batch`] and
//! are re-exported at the crate root.

use bopix_error::SimdError;

use crate::ieee_ctx::{IeeeFlags, policy_records_flags, record_ieee_flag};

/// Validates that two slices in a unary operation share a length.
fn check_unary(op: &'static str, src: usize, dst: usize) -> Result<(), SimdError> {
    if src == dst {
        Ok(())
    } else {
        Err(SimdError::InvalidBufferLength {
            op,
            expected: src,
            actual: dst,
        })
    }
}

/// Validates that three slices in a binary operation share a length.
fn check_binary(op: &'static str, lhs: usize, rhs: usize, dst: usize) -> Result<(), SimdError> {
    if lhs != rhs {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: lhs,
            actual: rhs,
        });
    }
    check_unary(op, lhs, dst)
}

/// Pre-checks every lane of a unary `f32` slice before mutating `dst`.
///
/// Running the check pass before writing guarantees `dst` is left untouched when
/// an active `ErrAction::Raise` policy returns `SimdError::IeeeException` (`E0601`).
fn precheck_unary_f32(
    flag_op: &'static str,
    src: &[f32],
    classify: fn(f32) -> Option<u8>,
) -> Result<(), SimdError> {
    for &value in src {
        if let Some(flag) = classify(value) {
            record_ieee_flag(flag_op, flag)?;
        }
    }
    Ok(())
}

/// Pre-checks every lane of a unary `f64` slice before mutating `dst`.
fn precheck_unary_f64(
    flag_op: &'static str,
    src: &[f64],
    classify: fn(f64) -> Option<u8>,
) -> Result<(), SimdError> {
    for &value in src {
        if let Some(flag) = classify(value) {
            record_ieee_flag(flag_op, flag)?;
        }
    }
    Ok(())
}

/// Pre-checks every lane pair of a binary `f32` slice before mutating `dst`.
fn precheck_binary_f32(
    flag_op: &'static str,
    lhs: &[f32],
    rhs: &[f32],
    classify: fn(f32, f32) -> Option<u8>,
) -> Result<(), SimdError> {
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        if let Some(flag) = classify(a, b) {
            record_ieee_flag(flag_op, flag)?;
        }
    }
    Ok(())
}

/// Pre-checks every lane pair of a binary `f64` slice before mutating `dst`.
fn precheck_binary_f64(
    flag_op: &'static str,
    lhs: &[f64],
    rhs: &[f64],
    classify: fn(f64, f64) -> Option<u8>,
) -> Result<(), SimdError> {
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        if let Some(flag) = classify(a, b) {
            record_ieee_flag(flag_op, flag)?;
        }
    }
    Ok(())
}

/// IEEE 754-2019 division classifier for `f32` (`±inf / 0` and `qNaN / 0` raise no flag).
#[allow(clippy::float_cmp)]
fn classify_div_f32(a: f32, b: f32) -> Option<u8> {
    if a.is_nan() || b.is_nan() {
        return None;
    }
    if b == 0.0 {
        if a == 0.0 {
            return Some(IeeeFlags::INVALID);
        }
        if a.is_infinite() {
            return None;
        }
        return Some(IeeeFlags::DIVIDE_BY_ZERO);
    }
    if a.is_infinite() && b.is_infinite() {
        return Some(IeeeFlags::INVALID);
    }
    if a.is_finite() && b.is_finite() {
        let q = a / b;
        if q.is_infinite() {
            return Some(IeeeFlags::OVERFLOW);
        }
        if a != 0.0 && q == 0.0 {
            return Some(IeeeFlags::UNDERFLOW);
        }
    }
    None
}

/// IEEE 754-2019 division classifier for `f64` (`±inf / 0` and `qNaN / 0` raise no flag).
#[allow(clippy::float_cmp)]
fn classify_div_f64(a: f64, b: f64) -> Option<u8> {
    if a.is_nan() || b.is_nan() {
        return None;
    }
    if b == 0.0 {
        if a == 0.0 {
            return Some(IeeeFlags::INVALID);
        }
        if a.is_infinite() {
            return None;
        }
        return Some(IeeeFlags::DIVIDE_BY_ZERO);
    }
    if a.is_infinite() && b.is_infinite() {
        return Some(IeeeFlags::INVALID);
    }
    if a.is_finite() && b.is_finite() {
        let q = a / b;
        if q.is_infinite() {
            return Some(IeeeFlags::OVERFLOW);
        }
        if a != 0.0 && q == 0.0 {
            return Some(IeeeFlags::UNDERFLOW);
        }
    }
    None
}

/// IEEE domain classifier for `sqrt` (`x < 0` is invalid; quiet `NaN` and `-0.0` pass).
fn classify_sqrt_f32(x: f32) -> Option<u8> {
    if x < 0.0 {
        Some(IeeeFlags::INVALID)
    } else {
        None
    }
}

/// IEEE domain classifier for `sqrt` (`x < 0` is invalid; quiet `NaN` and `-0.0` pass).
fn classify_sqrt_f64(x: f64) -> Option<u8> {
    if x < 0.0 {
        Some(IeeeFlags::INVALID)
    } else {
        None
    }
}

/// IEEE domain classifier for `log`/`log2`/`log10` (quiet `NaN` raises no flag).
#[allow(clippy::float_cmp)]
fn classify_log_f32(x: f32) -> Option<u8> {
    if x < 0.0 {
        Some(IeeeFlags::INVALID)
    } else if x == 0.0 {
        Some(IeeeFlags::DIVIDE_BY_ZERO)
    } else {
        None
    }
}

/// IEEE domain classifier for `log`/`log2`/`log10` (quiet `NaN` raises no flag).
#[allow(clippy::float_cmp)]
fn classify_log_f64(x: f64) -> Option<u8> {
    if x < 0.0 {
        Some(IeeeFlags::INVALID)
    } else if x == 0.0 {
        Some(IeeeFlags::DIVIDE_BY_ZERO)
    } else {
        None
    }
}

/// IEEE domain classifier for `log1p` (`x < -1` invalid, `x == -1` pole).
#[allow(clippy::float_cmp)]
fn classify_log1p_f32(x: f32) -> Option<u8> {
    if x < -1.0 {
        Some(IeeeFlags::INVALID)
    } else if x == -1.0 {
        Some(IeeeFlags::DIVIDE_BY_ZERO)
    } else {
        None
    }
}

/// IEEE domain classifier for `log1p` (`x < -1` invalid, `x == -1` pole).
#[allow(clippy::float_cmp)]
fn classify_log1p_f64(x: f64) -> Option<u8> {
    if x < -1.0 {
        Some(IeeeFlags::INVALID)
    } else if x == -1.0 {
        Some(IeeeFlags::DIVIDE_BY_ZERO)
    } else {
        None
    }
}

/// IEEE range classifier for `exp`/`exp2` (`f32`).
#[allow(clippy::float_cmp)]
fn classify_exp_range_f32(x: f32, eval: fn(f32) -> f32) -> Option<u8> {
    if !x.is_finite() {
        return None;
    }
    let y = eval(x);
    if y.is_infinite() {
        Some(IeeeFlags::OVERFLOW)
    } else if y == 0.0 {
        Some(IeeeFlags::UNDERFLOW)
    } else {
        None
    }
}

/// IEEE range classifier for `exp`/`exp2` (`f64`).
#[allow(clippy::float_cmp)]
fn classify_exp_range_f64(x: f64, eval: fn(f64) -> f64) -> Option<u8> {
    if !x.is_finite() {
        return None;
    }
    let y = eval(x);
    if y.is_infinite() {
        Some(IeeeFlags::OVERFLOW)
    } else if y == 0.0 {
        Some(IeeeFlags::UNDERFLOW)
    } else {
        None
    }
}

fn classify_exp_f32(x: f32) -> Option<u8> {
    classify_exp_range_f32(x, crate::transcendental::exp_f32)
}

fn classify_exp_f64(x: f64) -> Option<u8> {
    classify_exp_range_f64(x, crate::transcendental::exp_f64)
}

fn classify_exp2_f32(x: f32) -> Option<u8> {
    classify_exp_range_f32(x, crate::transcendental::exp2_f32)
}

fn classify_exp2_f64(x: f64) -> Option<u8> {
    classify_exp_range_f64(x, crate::transcendental::exp2_f64)
}

/// IEEE range classifier for `expm1` (`f32`; exact zero yields zero without underflow).
#[allow(clippy::float_cmp)]
fn classify_expm1_f32(x: f32) -> Option<u8> {
    if !x.is_finite() || x == 0.0 {
        return None;
    }
    let y = crate::transcendental::expm1_f32(x);
    if y.is_infinite() {
        Some(IeeeFlags::OVERFLOW)
    } else if y == 0.0 {
        Some(IeeeFlags::UNDERFLOW)
    } else {
        None
    }
}

/// IEEE range classifier for `expm1` (`f64`; exact zero yields zero without underflow).
#[allow(clippy::float_cmp)]
fn classify_expm1_f64(x: f64) -> Option<u8> {
    if !x.is_finite() || x == 0.0 {
        return None;
    }
    let y = crate::transcendental::expm1_f64(x);
    if y.is_infinite() {
        Some(IeeeFlags::OVERFLOW)
    } else if y == 0.0 {
        Some(IeeeFlags::UNDERFLOW)
    } else {
        None
    }
}

/// IEEE 754-2019 classifier for `pow(a, b)` (`f32`).
#[allow(clippy::float_cmp)]
fn classify_pow_f32(a: f32, b: f32) -> Option<u8> {
    if b == 0.0 || a == 1.0 || a.is_nan() || b.is_nan() || b == 1.0 {
        return None;
    }
    if a == 0.0 {
        return if b.is_finite() && b < 0.0 {
            Some(IeeeFlags::DIVIDE_BY_ZERO)
        } else {
            None
        };
    }
    if a.is_finite() && b.is_finite() {
        if a < 0.0 && crate::transcendental::trunc_f32(b) != b {
            return Some(IeeeFlags::INVALID);
        }
        let y = crate::transcendental::pow_f32(a, b);
        if y.is_infinite() {
            return Some(IeeeFlags::OVERFLOW);
        }
        if y == 0.0 {
            return Some(IeeeFlags::UNDERFLOW);
        }
    }
    None
}

/// IEEE 754-2019 classifier for `pow(a, b)` (`f64`).
#[allow(clippy::float_cmp)]
fn classify_pow_f64(a: f64, b: f64) -> Option<u8> {
    if b == 0.0 || a == 1.0 || a.is_nan() || b.is_nan() || b == 1.0 {
        return None;
    }
    if a == 0.0 {
        return if b.is_finite() && b < 0.0 {
            Some(IeeeFlags::DIVIDE_BY_ZERO)
        } else {
            None
        };
    }
    if a.is_finite() && b.is_finite() {
        if a < 0.0 && crate::transcendental::trunc_f64(b) != b {
            return Some(IeeeFlags::INVALID);
        }
        let y = crate::transcendental::pow_f64(a, b);
        if y.is_infinite() {
            return Some(IeeeFlags::OVERFLOW);
        }
        if y == 0.0 {
            return Some(IeeeFlags::UNDERFLOW);
        }
    }
    None
}

/// IEEE domain classifier for `asin`/`acos` (`|x| > 1` is invalid; quiet `NaN` passes).
fn classify_unit_domain_f32(x: f32) -> Option<u8> {
    if x.abs() > 1.0 {
        Some(IeeeFlags::INVALID)
    } else {
        None
    }
}

/// IEEE domain classifier for `asin`/`acos` (`|x| > 1` is invalid; quiet `NaN` passes).
fn classify_unit_domain_f64(x: f64) -> Option<u8> {
    if x.abs() > 1.0 {
        Some(IeeeFlags::INVALID)
    } else {
        None
    }
}

/// IEEE domain classifier for `acosh` (`x < 1` is invalid; quiet `NaN` passes).
fn classify_acosh_f32(x: f32) -> Option<u8> {
    if x < 1.0 {
        Some(IeeeFlags::INVALID)
    } else {
        None
    }
}

/// IEEE domain classifier for `acosh` (`x < 1` is invalid; quiet `NaN` passes).
fn classify_acosh_f64(x: f64) -> Option<u8> {
    if x < 1.0 {
        Some(IeeeFlags::INVALID)
    } else {
        None
    }
}

/// IEEE domain classifier for `atanh` (`|x| == 1` pole, `|x| > 1` invalid).
#[allow(clippy::float_cmp)]
fn classify_atanh_f32(x: f32) -> Option<u8> {
    let ax = x.abs();
    if ax > 1.0 {
        Some(IeeeFlags::INVALID)
    } else if ax == 1.0 {
        Some(IeeeFlags::DIVIDE_BY_ZERO)
    } else {
        None
    }
}

/// IEEE domain classifier for `atanh` (`|x| == 1` pole, `|x| > 1` invalid).
#[allow(clippy::float_cmp)]
fn classify_atanh_f64(x: f64) -> Option<u8> {
    let ax = x.abs();
    if ax > 1.0 {
        Some(IeeeFlags::INVALID)
    } else if ax == 1.0 {
        Some(IeeeFlags::DIVIDE_BY_ZERO)
    } else {
        None
    }
}

/// Applies a scalar `f32 -> f32` kernel with IEEE pre-check when policy records flags.
fn unary_scalar_checked_f32(
    len_op: &'static str,
    flag_op: &'static str,
    src: &[f32],
    dst: &mut [f32],
    classify: fn(f32) -> Option<u8>,
    f: fn(f32) -> f32,
) -> Result<(), SimdError> {
    check_unary(len_op, src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f32(flag_op, src, classify)?;
    }
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f(*value);
    }
    Ok(())
}

/// Applies a scalar `f64 -> f64` kernel with IEEE pre-check when policy records flags.
fn unary_scalar_checked_f64(
    len_op: &'static str,
    flag_op: &'static str,
    src: &[f64],
    dst: &mut [f64],
    classify: fn(f64) -> Option<u8>,
    f: fn(f64) -> f64,
) -> Result<(), SimdError> {
    check_unary(len_op, src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f64(flag_op, src, classify)?;
    }
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f(*value);
    }
    Ok(())
}

/// Applies a scalar `(f32, f32) -> f32` kernel with IEEE pre-check when policy records flags.
fn binary_scalar_checked_f32(
    len_op: &'static str,
    flag_op: &'static str,
    lhs: &[f32],
    rhs: &[f32],
    dst: &mut [f32],
    classify: fn(f32, f32) -> Option<u8>,
    f: fn(f32, f32) -> f32,
) -> Result<(), SimdError> {
    check_binary(len_op, lhs.len(), rhs.len(), dst.len())?;
    if policy_records_flags() {
        precheck_binary_f32(flag_op, lhs, rhs, classify)?;
    }
    for ((out, a), b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = f(*a, *b);
    }
    Ok(())
}

/// Applies a scalar `(f64, f64) -> f64` kernel with IEEE pre-check when policy records flags.
fn binary_scalar_checked_f64(
    len_op: &'static str,
    flag_op: &'static str,
    lhs: &[f64],
    rhs: &[f64],
    dst: &mut [f64],
    classify: fn(f64, f64) -> Option<u8>,
    f: fn(f64, f64) -> f64,
) -> Result<(), SimdError> {
    check_binary(len_op, lhs.len(), rhs.len(), dst.len())?;
    if policy_records_flags() {
        precheck_binary_f64(flag_op, lhs, rhs, classify)?;
    }
    for ((out, a), b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = f(*a, *b);
    }
    Ok(())
}

/// Applies a scalar `f32 -> f32` kernel elementwise after length validation.
fn unary_scalar_f32(
    op: &'static str,
    src: &[f32],
    dst: &mut [f32],
    f: fn(f32) -> f32,
) -> Result<(), SimdError> {
    check_unary(op, src.len(), dst.len())?;
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f(*value);
    }
    Ok(())
}

/// Applies a scalar `f64 -> f64` kernel elementwise after length validation.
fn unary_scalar_f64(
    op: &'static str,
    src: &[f64],
    dst: &mut [f64],
    f: fn(f64) -> f64,
) -> Result<(), SimdError> {
    check_unary(op, src.len(), dst.len())?;
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f(*value);
    }
    Ok(())
}

/// Applies a scalar `(f32, f32) -> f32` kernel elementwise after length validation.
fn binary_scalar_f32(
    op: &'static str,
    lhs: &[f32],
    rhs: &[f32],
    dst: &mut [f32],
    f: fn(f32, f32) -> f32,
) -> Result<(), SimdError> {
    check_binary(op, lhs.len(), rhs.len(), dst.len())?;
    for ((out, a), b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = f(*a, *b);
    }
    Ok(())
}

/// Applies a scalar `(f64, f64) -> f64` kernel elementwise after length validation.
fn binary_scalar_f64(
    op: &'static str,
    lhs: &[f64],
    rhs: &[f64],
    dst: &mut [f64],
    f: fn(f64, f64) -> f64,
) -> Result<(), SimdError> {
    check_binary(op, lhs.len(), rhs.len(), dst.len())?;
    for ((out, a), b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *out = f(*a, *b);
    }
    Ok(())
}

/// Generates a tier-dispatched binary slice wrapper (`arch` or scalar under Miri).
macro_rules! arch_binary {
    ($(#[$doc:meta])* $name:ident, $ty:ty) => {
        $(#[$doc])*
        pub fn $name(lhs: &[$ty], rhs: &[$ty], dst: &mut [$ty]) -> Result<(), SimdError> {
            #[cfg(miri)]
            {
                return crate::arch::scalar::$name(lhs, rhs, dst);
            }
            #[cfg(not(miri))]
            {
                return crate::arch::$name(lhs, rhs, dst);
            }
        }
    };
}

/// Generates a tier-dispatched unary slice wrapper (`arch` or scalar under Miri).
macro_rules! arch_unary {
    ($(#[$doc:meta])* $name:ident, $ty:ty) => {
        $(#[$doc])*
        pub fn $name(src: &[$ty], dst: &mut [$ty]) -> Result<(), SimdError> {
            #[cfg(miri)]
            {
                return crate::arch::scalar::$name(src, dst);
            }
            #[cfg(not(miri))]
            {
                return crate::arch::$name(src, dst);
            }
        }
    };
}

/// Generates a scalar-loop binary slice wrapper around a `fn($ty, $ty) -> $ty` kernel.
macro_rules! binary_scalar {
    ($(#[$doc:meta])* $name:ident, $op:literal, $ty:ty, $helper:ident, $func:path) => {
        $(#[$doc])*
        pub fn $name(lhs: &[$ty], rhs: &[$ty], dst: &mut [$ty]) -> Result<(), SimdError> {
            $helper($op, lhs, rhs, dst, $func)
        }
    };
}

/// Generates a scalar-loop unary slice wrapper around a `fn($ty) -> $ty` kernel.
macro_rules! unary_scalar {
    ($(#[$doc:meta])* $name:ident, $op:literal, $ty:ty, $helper:ident, $func:path) => {
        $(#[$doc])*
        pub fn $name(src: &[$ty], dst: &mut [$ty]) -> Result<(), SimdError> {
            $helper($op, src, dst, $func)
        }
    };
}

arch_binary!(
    /// Elementwise `lhs + rhs` for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    add_f32_slice,
    f32
);
arch_binary!(
    /// Elementwise `lhs + rhs` for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    add_f64_slice,
    f64
);
arch_binary!(
    /// Elementwise `lhs - rhs` for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sub_f32_slice,
    f32
);
arch_binary!(
    /// Elementwise `lhs - rhs` for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sub_f64_slice,
    f64
);
arch_binary!(
    /// Elementwise `lhs * rhs` for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    mul_f32_slice,
    f32
);
arch_binary!(
    /// Elementwise `lhs * rhs` for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    mul_f64_slice,
    f64
);
/// Elementwise `lhs / rhs` for `f32` slices (IEEE 754 division by zero).
///
/// Under an IEEE policy whose divide-by-zero, overflow, underflow, or invalid action is
/// `Raise`, offending lanes record their flag and return [`SimdError::IeeeException`]
/// (`E0601`) without partially mutating `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("div_f32", lhs.len(), rhs.len(), dst.len())?;
    if policy_records_flags() {
        precheck_binary_f32("div", lhs, rhs, classify_div_f32)?;
        return crate::arch::scalar::div_f32_slice(lhs, rhs, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::div_f32_slice(lhs, rhs, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::div_f32_slice(lhs, rhs, dst)
    }
}

/// Elementwise `lhs / rhs` for `f64` slices (IEEE 754 division by zero).
///
/// Under an IEEE policy whose divide-by-zero, overflow, underflow, or invalid action is
/// `Raise`, offending lanes record their flag and return [`SimdError::IeeeException`]
/// (`E0601`) without partially mutating `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("div_f64", lhs.len(), rhs.len(), dst.len())?;
    if policy_records_flags() {
        precheck_binary_f64("div", lhs, rhs, classify_div_f64)?;
        return crate::arch::scalar::div_f64_slice(lhs, rhs, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::div_f64_slice(lhs, rhs, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::div_f64_slice(lhs, rhs, dst)
    }
}
arch_binary!(
    /// Elementwise minimum for `f32` slices (NaN-propagating-other, signed zeros).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    min_f32_slice,
    f32
);
arch_binary!(
    /// Elementwise minimum for `f64` slices (NaN-propagating-other, signed zeros).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    min_f64_slice,
    f64
);
arch_binary!(
    /// Elementwise maximum for `f32` slices (NaN-propagating-other, signed zeros).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    max_f32_slice,
    f32
);
arch_binary!(
    /// Elementwise maximum for `f64` slices (NaN-propagating-other, signed zeros).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    max_f64_slice,
    f64
);

arch_unary!(
    /// Elementwise absolute value for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    abs_f32_slice,
    f32
);
arch_unary!(
    /// Elementwise absolute value for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    abs_f64_slice,
    f64
);
arch_unary!(
    /// Elementwise negation for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    neg_f32_slice,
    f32
);
arch_unary!(
    /// Elementwise negation for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    neg_f64_slice,
    f64
);
/// Elementwise square root for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises on `x < 0`.
pub fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("sqrt_f32", src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f32("sqrt", src, classify_sqrt_f32)?;
        return crate::arch::scalar::sqrt_f32_slice(src, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::sqrt_f32_slice(src, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::sqrt_f32_slice(src, dst)
    }
}

/// Elementwise square root for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises on `x < 0`.
pub fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("sqrt_f64", src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f64("sqrt", src, classify_sqrt_f64)?;
        return crate::arch::scalar::sqrt_f64_slice(src, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::sqrt_f64_slice(src, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::sqrt_f64_slice(src, dst)
    }
}

/// Elementwise `exp` for `f32` slices (fast path with scalar fallback lanes).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises on overflow/underflow.
pub fn exp_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("exp_f32", src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f32("exp", src, classify_exp_f32)?;
        return crate::arch::scalar::exp_f32_slice(src, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::exp_f32_slice(src, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::exp_f32_slice(src, dst)
    }
}

/// Elementwise `exp` for `f64` slices (fast path with scalar fallback lanes).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises on overflow/underflow.
pub fn exp_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("exp_f64", src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f64("exp", src, classify_exp_f64)?;
        return crate::arch::scalar::exp_f64_slice(src, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::exp_f64_slice(src, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::exp_f64_slice(src, dst)
    }
}
arch_unary!(
    /// Elementwise `sin` for `f32` slices (fast path with scalar fallback lanes).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sin_f32_slice,
    f32
);
arch_unary!(
    /// Elementwise `sin` for `f64` slices (fast path with scalar fallback lanes).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sin_f64_slice,
    f64
);
arch_unary!(
    /// Elementwise `cos` for `f32` slices (fast path with scalar fallback lanes).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    cos_f32_slice,
    f32
);
arch_unary!(
    /// Elementwise `cos` for `f64` slices (fast path with scalar fallback lanes).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    cos_f64_slice,
    f64
);
/// Elementwise natural logarithm for `f32` slices (fast path with scalar fallback lanes).
///
/// Under an IEEE policy whose invalid or divide-by-zero action is `Raise`,
/// offending lanes record their flag and return [`SimdError::IeeeException`]
/// (`E0601`).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("log_f32", src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f32("log", src, classify_log_f32)?;
        return crate::arch::scalar::log_f32_slice(src, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::log_f32_slice(src, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::log_f32_slice(src, dst)
    }
}

/// Elementwise natural logarithm for `f64` slices (fast path with scalar fallback lanes).
///
/// Under an IEEE policy whose invalid or divide-by-zero action is `Raise`,
/// offending lanes record their flag and return [`SimdError::IeeeException`]
/// (`E0601`) without partially mutating `dst`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("log_f64", src.len(), dst.len())?;
    if policy_records_flags() {
        precheck_unary_f64("log", src, classify_log_f64)?;
        return crate::arch::scalar::log_f64_slice(src, dst);
    }
    #[cfg(miri)]
    {
        crate::arch::scalar::log_f64_slice(src, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::log_f64_slice(src, dst)
    }
}

/// Elementwise fused multiply-add `lhs * rhs + addend` for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn fma_f32_slice(
    lhs: &[f32],
    rhs: &[f32],
    addend: &[f32],
    dst: &mut [f32],
) -> Result<(), SimdError> {
    #[cfg(miri)]
    {
        crate::arch::scalar::fma_f32_slice(lhs, rhs, addend, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::fma_f32_slice(lhs, rhs, addend, dst)
    }
}

/// Elementwise fused multiply-add `lhs * rhs + addend` for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn fma_f64_slice(
    lhs: &[f64],
    rhs: &[f64],
    addend: &[f64],
    dst: &mut [f64],
) -> Result<(), SimdError> {
    #[cfg(miri)]
    {
        crate::arch::scalar::fma_f64_slice(lhs, rhs, addend, dst)
    }
    #[cfg(not(miri))]
    {
        crate::arch::fma_f64_slice(lhs, rhs, addend, dst)
    }
}

arch_binary!(
    /// Elementwise wrapping `lhs + rhs` for `i32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    add_i32_slice,
    i32
);
arch_binary!(
    /// Elementwise wrapping `lhs - rhs` for `i32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sub_i32_slice,
    i32
);
arch_binary!(
    /// Elementwise wrapping `lhs * rhs` for `i32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    mul_i32_slice,
    i32
);
arch_binary!(
    /// Elementwise minimum for `i32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    min_i32_slice,
    i32
);
arch_binary!(
    /// Elementwise maximum for `i32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    max_i32_slice,
    i32
);
arch_binary!(
    /// Elementwise wrapping `lhs + rhs` for `i64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    add_i64_slice,
    i64
);
arch_binary!(
    /// Elementwise wrapping `lhs - rhs` for `i64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sub_i64_slice,
    i64
);
arch_binary!(
    /// Elementwise wrapping `lhs * rhs` for `i64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    mul_i64_slice,
    i64
);
arch_binary!(
    /// Elementwise minimum for `i64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    min_i64_slice,
    i64
);
arch_binary!(
    /// Elementwise maximum for `i64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    max_i64_slice,
    i64
);
arch_binary!(
    /// Elementwise wrapping `lhs + rhs` for `u32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    add_u32_slice,
    u32
);
arch_binary!(
    /// Elementwise wrapping `lhs - rhs` for `u32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sub_u32_slice,
    u32
);
arch_binary!(
    /// Elementwise wrapping `lhs * rhs` for `u32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    mul_u32_slice,
    u32
);
arch_binary!(
    /// Elementwise minimum for `u32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    min_u32_slice,
    u32
);
arch_binary!(
    /// Elementwise maximum for `u32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    max_u32_slice,
    u32
);
arch_binary!(
    /// Elementwise wrapping `lhs + rhs` for `u64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    add_u64_slice,
    u64
);
arch_binary!(
    /// Elementwise wrapping `lhs - rhs` for `u64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sub_u64_slice,
    u64
);
arch_binary!(
    /// Elementwise wrapping `lhs * rhs` for `u64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    mul_u64_slice,
    u64
);
arch_binary!(
    /// Elementwise minimum for `u64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    min_u64_slice,
    u64
);
arch_binary!(
    /// Elementwise maximum for `u64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    max_u64_slice,
    u64
);
arch_binary!(
    /// Elementwise integer division for `i32` slices; zero divisors yield `0`.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    div_i32_slice,
    i32
);
arch_binary!(
    /// Elementwise integer division for `i64` slices; zero divisors yield `0`.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    div_i64_slice,
    i64
);
arch_binary!(
    /// Elementwise integer division for `u32` slices; zero divisors yield `0`.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    div_u32_slice,
    u32
);
arch_binary!(
    /// Elementwise integer division for `u64` slices; zero divisors yield `0`.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    div_u64_slice,
    u64
);

/// Elementwise `lhs.powf(rhs)` for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn pow_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    binary_scalar_checked_f32(
        "pow_f32",
        "pow",
        lhs,
        rhs,
        dst,
        classify_pow_f32,
        crate::transcendental::pow_f32,
    )
}

/// Elementwise `lhs.powf(rhs)` for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn pow_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    binary_scalar_checked_f64(
        "pow_f64",
        "pow",
        lhs,
        rhs,
        dst,
        classify_pow_f64,
        crate::transcendental::pow_f64,
    )
}
binary_scalar!(
    /// Elementwise `hypot(lhs, rhs)` for `f32` slices (overflow-safe).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    hypot_f32_slice,
    "hypot_f32",
    f32,
    binary_scalar_f32,
    crate::transcendental::hypot_f32
);
binary_scalar!(
    /// Elementwise `hypot(lhs, rhs)` for `f64` slices (overflow-safe).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    hypot_f64_slice,
    "hypot_f64",
    f64,
    binary_scalar_f64,
    crate::transcendental::hypot_f64
);
binary_scalar!(
    /// Elementwise `atan2(lhs, rhs)` for `f32` slices (`lhs` is `y`, `rhs` is `x`).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    atan2_f32_slice,
    "atan2_f32",
    f32,
    binary_scalar_f32,
    crate::transcendental::atan2_f32
);
binary_scalar!(
    /// Elementwise `atan2(lhs, rhs)` for `f64` slices (`lhs` is `y`, `rhs` is `x`).
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    atan2_f64_slice,
    "atan2_f64",
    f64,
    binary_scalar_f64,
    crate::transcendental::atan2_f64
);
binary_scalar!(
    /// Elementwise beta function `beta(lhs, rhs)` for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    beta_f32_slice,
    "beta_f32",
    f32,
    binary_scalar_f32,
    crate::special::beta_f32
);
binary_scalar!(
    /// Elementwise beta function `beta(lhs, rhs)` for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    beta_f64_slice,
    "beta_f64",
    f64,
    binary_scalar_f64,
    crate::special::beta_f64
);
binary_scalar!(
    /// Elementwise log-beta function `betaln(lhs, rhs)` for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    betaln_f32_slice,
    "betaln_f32",
    f32,
    binary_scalar_f32,
    crate::special::betaln_f32
);
binary_scalar!(
    /// Elementwise log-beta function `betaln(lhs, rhs)` for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    betaln_f64_slice,
    "betaln_f64",
    f64,
    binary_scalar_f64,
    crate::special::betaln_f64
);

unary_scalar!(
    /// Elementwise cube root for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    cbrt_f32_slice,
    "cbrt_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::cbrt_f32
);
unary_scalar!(
    /// Elementwise cube root for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    cbrt_f64_slice,
    "cbrt_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::cbrt_f64
);
/// Elementwise `exp(x) - 1` with cancellation near zero for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn expm1_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "expm1_f32",
        "expm1",
        src,
        dst,
        classify_expm1_f32,
        crate::transcendental::expm1_f32,
    )
}

/// Elementwise `exp(x) - 1` with cancellation near zero for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn expm1_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "expm1_f64",
        "expm1",
        src,
        dst,
        classify_expm1_f64,
        crate::transcendental::expm1_f64,
    )
}

/// Elementwise base-2 exponential for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn exp2_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "exp2_f32",
        "exp2",
        src,
        dst,
        classify_exp2_f32,
        crate::transcendental::exp2_f32,
    )
}

/// Elementwise base-2 exponential for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn exp2_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "exp2_f64",
        "exp2",
        src,
        dst,
        classify_exp2_f64,
        crate::transcendental::exp2_f64,
    )
}

/// Elementwise `ln(1 + x)` with cancellation near zero for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log1p_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "log1p_f32",
        "log1p",
        src,
        dst,
        classify_log1p_f32,
        crate::transcendental::log1p_f32,
    )
}

/// Elementwise `ln(1 + x)` with cancellation near zero for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log1p_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "log1p_f64",
        "log1p",
        src,
        dst,
        classify_log1p_f64,
        crate::transcendental::log1p_f64,
    )
}

/// Elementwise binary logarithm for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log2_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "log2_f32",
        "log2",
        src,
        dst,
        classify_log_f32,
        crate::transcendental::log2_f32,
    )
}

/// Elementwise binary logarithm for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log2_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "log2_f64",
        "log2",
        src,
        dst,
        classify_log_f64,
        crate::transcendental::log2_f64,
    )
}

/// Elementwise decimal logarithm for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log10_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "log10_f32",
        "log10",
        src,
        dst,
        classify_log_f32,
        crate::transcendental::log10_f32,
    )
}

/// Elementwise decimal logarithm for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn log10_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "log10_f64",
        "log10",
        src,
        dst,
        classify_log_f64,
        crate::transcendental::log10_f64,
    )
}
unary_scalar!(
    /// Elementwise tangent for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    tan_f32_slice,
    "tan_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::tan_f32
);
unary_scalar!(
    /// Elementwise tangent for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    tan_f64_slice,
    "tan_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::tan_f64
);
/// Elementwise arc sine for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn asin_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "asin_f32",
        "asin",
        src,
        dst,
        classify_unit_domain_f32,
        crate::transcendental::asin_f32,
    )
}

/// Elementwise arc sine for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn asin_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "asin_f64",
        "asin",
        src,
        dst,
        classify_unit_domain_f64,
        crate::transcendental::asin_f64,
    )
}

/// Elementwise arc cosine for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn acos_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "acos_f32",
        "acos",
        src,
        dst,
        classify_unit_domain_f32,
        crate::transcendental::acos_f32,
    )
}

/// Elementwise arc cosine for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn acos_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "acos_f64",
        "acos",
        src,
        dst,
        classify_unit_domain_f64,
        crate::transcendental::acos_f64,
    )
}
unary_scalar!(
    /// Elementwise arc tangent for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    atan_f32_slice,
    "atan_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::atan_f32
);
unary_scalar!(
    /// Elementwise arc tangent for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    atan_f64_slice,
    "atan_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::atan_f64
);
unary_scalar!(
    /// Elementwise hyperbolic sine for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sinh_f32_slice,
    "sinh_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::sinh_f32
);
unary_scalar!(
    /// Elementwise hyperbolic sine for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    sinh_f64_slice,
    "sinh_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::sinh_f64
);
unary_scalar!(
    /// Elementwise hyperbolic cosine for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    cosh_f32_slice,
    "cosh_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::cosh_f32
);
unary_scalar!(
    /// Elementwise hyperbolic cosine for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    cosh_f64_slice,
    "cosh_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::cosh_f64
);
unary_scalar!(
    /// Elementwise hyperbolic tangent for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    tanh_f32_slice,
    "tanh_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::tanh_f32
);
unary_scalar!(
    /// Elementwise hyperbolic tangent for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    tanh_f64_slice,
    "tanh_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::tanh_f64
);
unary_scalar!(
    /// Elementwise inverse hyperbolic sine for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    asinh_f32_slice,
    "asinh_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::asinh_f32
);
unary_scalar!(
    /// Elementwise inverse hyperbolic sine for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    asinh_f64_slice,
    "asinh_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::asinh_f64
);
/// Elementwise inverse hyperbolic cosine for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn acosh_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "acosh_f32",
        "acosh",
        src,
        dst,
        classify_acosh_f32,
        crate::transcendental::acosh_f32,
    )
}

/// Elementwise inverse hyperbolic cosine for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn acosh_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "acosh_f64",
        "acosh",
        src,
        dst,
        classify_acosh_f64,
        crate::transcendental::acosh_f64,
    )
}

/// Elementwise inverse hyperbolic tangent for `f32` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn atanh_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    unary_scalar_checked_f32(
        "atanh_f32",
        "atanh",
        src,
        dst,
        classify_atanh_f32,
        crate::transcendental::atanh_f32,
    )
}

/// Elementwise inverse hyperbolic tangent for `f64` slices.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ, or
/// [`SimdError::IeeeException`] when the active IEEE policy raises.
pub fn atanh_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    unary_scalar_checked_f64(
        "atanh_f64",
        "atanh",
        src,
        dst,
        classify_atanh_f64,
        crate::transcendental::atanh_f64,
    )
}
unary_scalar!(
    /// Elementwise round-to-nearest-even for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    round_rne_f32_slice,
    "round_rne_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::round_rne_f32
);
unary_scalar!(
    /// Elementwise round-to-nearest-even for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    round_rne_f64_slice,
    "round_rne_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::round_rne_f64
);
unary_scalar!(
    /// Elementwise floor for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    floor_f32_slice,
    "floor_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::floor_f32
);
unary_scalar!(
    /// Elementwise floor for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    floor_f64_slice,
    "floor_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::floor_f64
);
unary_scalar!(
    /// Elementwise ceiling for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    ceil_f32_slice,
    "ceil_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::ceil_f32
);
unary_scalar!(
    /// Elementwise ceiling for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    ceil_f64_slice,
    "ceil_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::ceil_f64
);
unary_scalar!(
    /// Elementwise truncation toward zero for `f32` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    trunc_f32_slice,
    "trunc_f32",
    f32,
    unary_scalar_f32,
    crate::transcendental::trunc_f32
);
unary_scalar!(
    /// Elementwise truncation toward zero for `f64` slices.
    ///
    /// # Errors
    ///
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    trunc_f64_slice,
    "trunc_f64",
    f64,
    unary_scalar_f64,
    crate::transcendental::trunc_f64
);
unary_scalar!(
    /// Elementwise error function for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    erf_f32_slice,
    "erf_f32",
    f32,
    unary_scalar_f32,
    crate::special::erf_f32
);
unary_scalar!(
    /// Elementwise error function for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    erf_f64_slice,
    "erf_f64",
    f64,
    unary_scalar_f64,
    crate::special::erf_f64
);
unary_scalar!(
    /// Elementwise complementary error function for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    erfc_f32_slice,
    "erfc_f32",
    f32,
    unary_scalar_f32,
    crate::special::erfc_f32
);
unary_scalar!(
    /// Elementwise complementary error function for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    erfc_f64_slice,
    "erfc_f64",
    f64,
    unary_scalar_f64,
    crate::special::erfc_f64
);
unary_scalar!(
    /// Elementwise gamma function for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    gamma_f32_slice,
    "gamma_f32",
    f32,
    unary_scalar_f32,
    crate::special::gamma_f32
);
unary_scalar!(
    /// Elementwise gamma function for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    gamma_f64_slice,
    "gamma_f64",
    f64,
    unary_scalar_f64,
    crate::special::gamma_f64
);
unary_scalar!(
    /// Elementwise log-gamma function for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    lgamma_f32_slice,
    "lgamma_f32",
    f32,
    unary_scalar_f32,
    crate::special::lgamma_f32
);
unary_scalar!(
    /// Elementwise log-gamma function for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    lgamma_f64_slice,
    "lgamma_f64",
    f64,
    unary_scalar_f64,
    crate::special::lgamma_f64
);
unary_scalar!(
    /// Elementwise digamma function for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    digamma_f32_slice,
    "digamma_f32",
    f32,
    unary_scalar_f32,
    crate::special::digamma_f32
);
unary_scalar!(
    /// Elementwise digamma function for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    digamma_f64_slice,
    "digamma_f64",
    f64,
    unary_scalar_f64,
    crate::special::digamma_f64
);
unary_scalar!(
    /// Elementwise Bessel function of the first kind, order 0 for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    j0_f32_slice,
    "j0_f32",
    f32,
    unary_scalar_f32,
    crate::special::j0_f32
);
unary_scalar!(
    /// Elementwise Bessel function of the first kind, order 0 for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    j0_f64_slice,
    "j0_f64",
    f64,
    unary_scalar_f64,
    crate::special::j0_f64
);
unary_scalar!(
    /// Elementwise Bessel function of the first kind, order 1 for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    j1_f32_slice,
    "j1_f32",
    f32,
    unary_scalar_f32,
    crate::special::j1_f32
);
unary_scalar!(
    /// Elementwise Bessel function of the first kind, order 1 for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    j1_f64_slice,
    "j1_f64",
    f64,
    unary_scalar_f64,
    crate::special::j1_f64
);
unary_scalar!(
    /// Elementwise Bessel function of the second kind, order 0 for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    y0_f32_slice,
    "y0_f32",
    f32,
    unary_scalar_f32,
    crate::special::y0_f32
);
unary_scalar!(
    /// Elementwise Bessel function of the second kind, order 0 for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    y0_f64_slice,
    "y0_f64",
    f64,
    unary_scalar_f64,
    crate::special::y0_f64
);
unary_scalar!(
    /// Elementwise Bessel function of the second kind, order 1 for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    y1_f32_slice,
    "y1_f32",
    f32,
    unary_scalar_f32,
    crate::special::y1_f32
);
unary_scalar!(
    /// Elementwise Bessel function of the second kind, order 1 for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    y1_f64_slice,
    "y1_f64",
    f64,
    unary_scalar_f64,
    crate::special::y1_f64
);
unary_scalar!(
    /// Elementwise logistic sigmoid `1 / (1 + exp(-x))` for `f32` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    expit_f32_slice,
    "expit_f32",
    f32,
    unary_scalar_f32,
    crate::special::expit_f32
);
unary_scalar!(
    /// Elementwise logistic sigmoid `1 / (1 + exp(-x))` for `f64` slices.
    ///
    /// # Errors
    /// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
    expit_f64_slice,
    "expit_f64",
    f64,
    unary_scalar_f64,
    crate::special::expit_f64
);

/// Canonical 8-lane deterministic sum for `f32` (bit-identical across tiers).
#[must_use]
pub fn sum_f32_canonical(src: &[f32]) -> f32 {
    #[cfg(miri)]
    {
        crate::arch::scalar::sum_f32_canonical(src)
    }
    #[cfg(not(miri))]
    {
        crate::arch::sum_f32_canonical(src)
    }
}

/// Canonical 8-lane deterministic sum for `f64` (bit-identical across tiers).
#[must_use]
pub fn sum_f64_canonical(src: &[f64]) -> f64 {
    #[cfg(miri)]
    {
        crate::arch::scalar::sum_f64_canonical(src)
    }
    #[cfg(not(miri))]
    {
        crate::arch::sum_f64_canonical(src)
    }
}

/// Numerically stable `logsumexp` for `f32`; empty input returns `-inf`.
///
/// # Errors
///
/// This function never fails; the `Result` mirrors the §2.3 slice-API contract.
pub fn logsumexp_f32(src: &[f32]) -> Result<f32, SimdError> {
    Ok(crate::special::logsumexp_f32(src))
}

/// Numerically stable `logsumexp` for `f64`; empty input returns `-inf`.
///
/// # Errors
///
/// This function never fails; the `Result` mirrors the §2.3 slice-API contract.
pub fn logsumexp_f64(src: &[f64]) -> Result<f64, SimdError> {
    Ok(crate::special::logsumexp_f64(src))
}

/// Softmax for `f32` slices with max-shift stability; empty slices are accepted.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
pub fn softmax_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("softmax_f32", src.len(), dst.len())?;
    if src.is_empty() {
        return Ok(());
    }
    let mut max = f32::NEG_INFINITY;
    for &v in src {
        if v.is_nan() {
            for slot in dst.iter_mut() {
                *slot = f32::NAN;
            }
            return Ok(());
        }
        if v > max {
            max = v;
        }
    }
    if max == f32::NEG_INFINITY {
        // Matches `special::softmax_f64_slice`: all `-inf` inputs are undefined (`NaN`).
        for slot in dst.iter_mut() {
            *slot = f32::NAN;
        }
        return Ok(());
    }
    if max == f32::INFINITY {
        // Avoid `inf - inf = NaN`: split probability mass evenly across `+inf` lanes.
        let mut count_pos_inf = 0usize;
        for &v in src {
            if v == f32::INFINITY {
                count_pos_inf += 1;
            }
        }
        let share = 1.0f32 / (count_pos_inf as f32);
        for (out, &v) in dst.iter_mut().zip(src.iter()) {
            *out = if v == f32::INFINITY { share } else { 0.0 };
        }
        return Ok(());
    }
    let mut sum = 0.0f32;
    for (out, &v) in dst.iter_mut().zip(src.iter()) {
        let e = crate::transcendental::exp_f32(v - max);
        *out = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for out in dst.iter_mut() {
        *out *= inv;
    }
    Ok(())
}

/// Softmax for `f64` slices with max-shift stability; empty slices are accepted.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn softmax_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("softmax_f64", src.len(), dst.len())?;
    crate::special::softmax_f64_slice(src, dst)
}
