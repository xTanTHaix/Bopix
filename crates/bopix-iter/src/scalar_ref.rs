//! Pure-safe scalar reference golden truth kernels.
//!
//! The kernels here are intentionally straightforward element-at-a-time implementations with
//! strict IEEE 754-2019 semantics. They serve as the bit-exact oracle for the three-speed dispatch
//! executor and as the reference for `matmul` and `conv` ground-truth checks.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use bopix_array::{NdArray, PadMode, checked_numel, compute_c_strides};
use bopix_dtype::{
    ByteOrder, DType, OverflowPolicy, ScalarKind, ScalarValue, promote_dtypes, swap_element_bytes,
};
use bopix_error::{ArrayError, IterError};
use bopix_mem::{MemoryGovernor, SharedBuffer};
use bopix_verified::{DD128, IntervalF64, sqrt_f64};

use crate::ufunc::{BinaryKernel, ReduceKernel, UnaryKernel};
use crate::util::{
    element_strides, get_array, normalize_axis, put_bytes, shape_error, visit_coords,
};

/// IEEE 754-2019 exact division helper exposing strict `N05` semantics.
#[inline]
#[must_use]
pub fn ieee_div_f64(a: f64, b: f64) -> f64 {
    a / b
}

/// IEEE 754-2019 exact multiplication helper exposing strict `N06` semantics.
#[inline]
#[must_use]
pub fn ieee_mul_f64(a: f64, b: f64) -> f64 {
    a * b
}

/// IEEE 754-2019 exact subtraction helper exposing strict `N06` semantics.
#[inline]
#[must_use]
pub fn ieee_sub_f64(a: f64, b: f64) -> f64 {
    a - b
}

/// Scalar reference unary kernel.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum RefUnary {
    /// Arithmetic negation.
    Neg,
    /// Absolute value.
    Abs,
    /// Square root (float, verified, and floor integer variants).
    Sqrt,
}

/// Scalar reference binary kernel.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum RefBinary {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division (IEEE for floats, safe zero-guard for integers, hull for intervals).
    Div,
    /// Minimum.
    Min,
    /// Maximum.
    Max,
}

/// Scalar reference associative reduction kernel.
///
/// `RefReduce::Add` uses a fixed midpoint-split pairwise tree with a base block of 128 elements
/// and 8 canonical sequential accumulator lanes inside each leaf block (matching Phase 3
/// `bopix-simd` §5.3). That improves accuracy for uniform-magnitude data and makes rounding
/// bit-deterministic across threads and ISAs; use `DD128` accumulation when cancellation immunity
/// is required.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum RefReduce {
    /// Sum reduction.
    Add,
    /// Product reduction.
    Mul,
    /// Minimum reduction (no identity).
    Min,
    /// Maximum reduction (no identity).
    Max,
}

impl RefReduce {
    fn to_binary(self) -> RefBinary {
        match self {
            Self::Add => RefBinary::Add,
            Self::Mul => RefBinary::Mul,
            Self::Min => RefBinary::Min,
            Self::Max => RefBinary::Max,
        }
    }
}

fn is_supported_kind(kind: ScalarKind) -> bool {
    matches!(
        kind,
        ScalarKind::Float32
            | ScalarKind::Float64
            | ScalarKind::Int32
            | ScalarKind::Int64
            | ScalarKind::IntervalF64
            | ScalarKind::DoubleDouble128
    )
}

fn decode_f32(bytes: &[u8]) -> Result<f32, IterError> {
    Ok(f32::from_ne_bytes(get_array::<4>(bytes)?))
}

fn encode_f32(out: &mut [u8], value: f32) -> Result<(), IterError> {
    put_bytes(out, &value.to_ne_bytes())
}

fn decode_f64(bytes: &[u8]) -> Result<f64, IterError> {
    Ok(f64::from_ne_bytes(get_array::<8>(bytes)?))
}

fn encode_f64(out: &mut [u8], value: f64) -> Result<(), IterError> {
    put_bytes(out, &value.to_ne_bytes())
}

fn decode_i32(bytes: &[u8]) -> Result<i32, IterError> {
    Ok(i32::from_ne_bytes(get_array::<4>(bytes)?))
}

fn encode_i32(out: &mut [u8], value: i32) -> Result<(), IterError> {
    put_bytes(out, &value.to_ne_bytes())
}

fn decode_i64(bytes: &[u8]) -> Result<i64, IterError> {
    Ok(i64::from_ne_bytes(get_array::<8>(bytes)?))
}

fn encode_i64(out: &mut [u8], value: i64) -> Result<(), IterError> {
    put_bytes(out, &value.to_ne_bytes())
}

fn decode_interval(bytes: &[u8]) -> Result<IntervalF64, IterError> {
    let lo = f64::from_ne_bytes(get_array::<8>(bytes)?);
    let tail = bytes
        .get(8..)
        .ok_or_else(|| shape_error("interval element requires 16 bytes"))?;
    let hi = f64::from_ne_bytes(get_array::<8>(tail)?);
    Ok(IntervalF64::from_raw_bounds(lo, hi)?)
}

fn encode_interval(out: &mut [u8], value: IntervalF64) -> Result<(), IterError> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.lo().to_ne_bytes());
    bytes[8..].copy_from_slice(&value.hi().to_ne_bytes());
    put_bytes(out, &bytes)
}

fn decode_dd128(bytes: &[u8]) -> Result<DD128, IterError> {
    let hi = f64::from_ne_bytes(get_array::<8>(bytes)?);
    let tail = bytes
        .get(8..)
        .ok_or_else(|| shape_error("double-double element requires 16 bytes"))?;
    let lo = f64::from_ne_bytes(get_array::<8>(tail)?);
    Ok(DD128::from_raw_pair(hi, lo))
}

fn encode_dd128(out: &mut [u8], value: DD128) -> Result<(), IterError> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.hi().to_ne_bytes());
    bytes[8..].copy_from_slice(&value.lo().to_ne_bytes());
    put_bytes(out, &bytes)
}

fn isqrt_u64(value: u64) -> u64 {
    let mut x = value;
    let mut result = 0u64;
    let mut bit = 1u64 << 62;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        let trial = result + bit;
        if x >= trial {
            x -= trial;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    result
}

// Exact zero comparison is required to propagate IEEE 754-2019 signed zeros in min/max.
#[allow(clippy::float_cmp)]
fn min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a < b {
        return a;
    }
    if b < a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        };
    }
    a
}

// Exact zero comparison is required to propagate IEEE 754-2019 signed zeros in min/max.
#[allow(clippy::float_cmp)]
fn max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a > b {
        return a;
    }
    if b > a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        };
    }
    a
}

// Exact zero comparison is required to propagate IEEE 754-2019 signed zeros in min/max.
#[allow(clippy::float_cmp)]
fn min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a < b {
        return a;
    }
    if b < a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        };
    }
    a
}

// Exact zero comparison is required to propagate IEEE 754-2019 signed zeros in min/max.
#[allow(clippy::float_cmp)]
fn max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a > b {
        return a;
    }
    if b > a {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        };
    }
    a
}

fn div_i32(a: i32, b: i32) -> i32 {
    if b == 0 { 0 } else { a.wrapping_div(b) }
}

fn div_i64(a: i64, b: i64) -> i64 {
    if b == 0 { 0 } else { a.wrapping_div(b) }
}

fn unary_i32_sqrt(value: i32) -> i32 {
    match u32::try_from(value) {
        Ok(mag) if mag > 0 => i32::try_from(isqrt_u64(u64::from(mag))).unwrap_or(0),
        _ => 0,
    }
}

fn unary_i64_sqrt(value: i64) -> i64 {
    match u64::try_from(value) {
        Ok(mag) if mag > 0 => i64::try_from(isqrt_u64(mag)).unwrap_or(0),
        _ => 0,
    }
}

#[inline]
fn unary_f32_sqrt(value: f32) -> f32 {
    // IEEE 754 f64->f32 RNE of exact sqrt(f32) avoids double-rounding (24 + 24 + 2 <= 53).
    #[allow(clippy::cast_possible_truncation)]
    {
        sqrt_f64(f64::from(value)) as f32
    }
}

#[inline]
fn read_ne_f32(b: [u8; 4]) -> f32 {
    f32::from_ne_bytes(b)
}

#[inline]
fn read_ne_f64(b: [u8; 8]) -> f64 {
    f64::from_ne_bytes(b)
}

#[inline]
fn read_ne_i32(b: [u8; 4]) -> i32 {
    i32::from_ne_bytes(b)
}

#[inline]
fn read_ne_i64(b: [u8; 8]) -> i64 {
    i64::from_ne_bytes(b)
}

#[inline]
fn read_ne_dd128(b: [u8; 16]) -> DD128 {
    let mut hi_b = [0u8; 8];
    let mut lo_b = [0u8; 8];
    hi_b.copy_from_slice(&b[..8]);
    lo_b.copy_from_slice(&b[8..]);
    DD128::from_raw_pair(f64::from_ne_bytes(hi_b), f64::from_ne_bytes(lo_b))
}

#[inline]
fn write_ne_dd128(v: DD128) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&v.hi().to_ne_bytes());
    out[8..].copy_from_slice(&v.lo().to_ne_bytes());
    out
}

#[inline]
fn read_ne_interval(b: [u8; 16]) -> Result<IntervalF64, IterError> {
    let mut lo_b = [0u8; 8];
    let mut hi_b = [0u8; 8];
    lo_b.copy_from_slice(&b[..8]);
    hi_b.copy_from_slice(&b[8..]);
    Ok(IntervalF64::from_raw_bounds(
        f64::from_ne_bytes(lo_b),
        f64::from_ne_bytes(hi_b),
    )?)
}

#[inline]
fn write_ne_interval(v: IntervalF64) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&v.lo().to_ne_bytes());
    out[8..].copy_from_slice(&v.hi().to_ne_bytes());
    out
}

fn map_unary_typed<const N: usize, T, D, E, F>(
    src: &[u8],
    dst: &mut [u8],
    decode: D,
    encode: E,
    f: F,
) where
    D: Fn([u8; N]) -> T,
    E: Fn(T) -> [u8; N],
    F: Fn(T) -> T,
{
    for (s, d) in src.chunks_exact(N).zip(dst.chunks_exact_mut(N)) {
        let mut raw = [0u8; N];
        raw.copy_from_slice(s);
        let out = encode(f(decode(raw)));
        d.copy_from_slice(&out);
    }
}

fn map_binary_typed<const N: usize, T, D, E, F>(
    lhs: &[u8],
    rhs: &[u8],
    dst: &mut [u8],
    decode: D,
    encode: E,
    f: F,
) where
    D: Fn([u8; N]) -> T,
    E: Fn(T) -> [u8; N],
    F: Fn(T, T) -> T,
{
    for ((a, b), d) in lhs
        .chunks_exact(N)
        .zip(rhs.chunks_exact(N))
        .zip(dst.chunks_exact_mut(N))
    {
        let mut raw_a = [0u8; N];
        let mut raw_b = [0u8; N];
        raw_a.copy_from_slice(a);
        raw_b.copy_from_slice(b);
        let out = encode(f(decode(raw_a), decode(raw_b)));
        d.copy_from_slice(&out);
    }
}

fn map_splat_lhs_typed<const N: usize, T: Copy, D, E, F>(
    lhs_scalar: [u8; N],
    rhs: &[u8],
    dst: &mut [u8],
    decode: D,
    encode: E,
    f: F,
) where
    D: Fn([u8; N]) -> T,
    E: Fn(T) -> [u8; N],
    F: Fn(T, T) -> T,
{
    let a = decode(lhs_scalar);
    for (b, d) in rhs.chunks_exact(N).zip(dst.chunks_exact_mut(N)) {
        let mut raw_b = [0u8; N];
        raw_b.copy_from_slice(b);
        let out = encode(f(a, decode(raw_b)));
        d.copy_from_slice(&out);
    }
}

fn map_splat_rhs_typed<const N: usize, T: Copy, D, E, F>(
    lhs: &[u8],
    rhs_scalar: [u8; N],
    dst: &mut [u8],
    decode: D,
    encode: E,
    f: F,
) where
    D: Fn([u8; N]) -> T,
    E: Fn(T) -> [u8; N],
    F: Fn(T, T) -> T,
{
    let b = decode(rhs_scalar);
    for (a, d) in lhs.chunks_exact(N).zip(dst.chunks_exact_mut(N)) {
        let mut raw_a = [0u8; N];
        raw_a.copy_from_slice(a);
        let out = encode(f(decode(raw_a), b));
        d.copy_from_slice(&out);
    }
}

fn interval_binary_op(
    op: RefBinary,
    a: IntervalF64,
    b: IntervalF64,
) -> Result<IntervalF64, IterError> {
    let value = match op {
        RefBinary::Add => a.add(b),
        RefBinary::Sub => a.sub(b),
        RefBinary::Mul => a.mul(b),
        RefBinary::Div => a.div_hull(b),
        // IEEE 1788-2015 set-based min/max propagate EMPTY and take endpoint-wise extrema.
        RefBinary::Min => {
            if a.is_empty() || b.is_empty() {
                IntervalF64::EMPTY
            } else {
                IntervalF64::new(a.lo().min(b.lo()), a.hi().min(b.hi()))?
            }
        }
        RefBinary::Max => {
            if a.is_empty() || b.is_empty() {
                IntervalF64::EMPTY
            } else {
                IntervalF64::new(a.lo().max(b.lo()), a.hi().max(b.hi()))?
            }
        }
    };
    Ok(value)
}

#[inline]
fn dd128_binary_op(op: RefBinary, a: DD128, b: DD128) -> DD128 {
    match op {
        RefBinary::Add => a.add(b),
        RefBinary::Sub => a.sub(b),
        RefBinary::Mul => a.mul(b),
        RefBinary::Div => a.div(b),
        RefBinary::Min => match a.partial_cmp_total(b) {
            Ordering::Greater => b,
            _ => a,
        },
        RefBinary::Max => match a.partial_cmp_total(b) {
            Ordering::Less => b,
            _ => a,
        },
    }
}

#[inline]
fn f32_binary_op(op: RefBinary, a: f32, b: f32) -> f32 {
    match op {
        RefBinary::Add => a + b,
        RefBinary::Sub => a - b,
        RefBinary::Mul => a * b,
        RefBinary::Div => a / b,
        RefBinary::Min => min_f32(a, b),
        RefBinary::Max => max_f32(a, b),
    }
}

#[inline]
fn f64_binary_op(op: RefBinary, a: f64, b: f64) -> f64 {
    match op {
        RefBinary::Add => a + b,
        RefBinary::Sub => a - b,
        RefBinary::Mul => a * b,
        RefBinary::Div => a / b,
        RefBinary::Min => min_f64(a, b),
        RefBinary::Max => max_f64(a, b),
    }
}

#[inline]
fn i32_binary_op(op: RefBinary, a: i32, b: i32) -> i32 {
    match op {
        RefBinary::Add => a.wrapping_add(b),
        RefBinary::Sub => a.wrapping_sub(b),
        RefBinary::Mul => a.wrapping_mul(b),
        RefBinary::Div => div_i32(a, b),
        RefBinary::Min => a.min(b),
        RefBinary::Max => a.max(b),
    }
}

#[inline]
fn i64_binary_op(op: RefBinary, a: i64, b: i64) -> i64 {
    match op {
        RefBinary::Add => a.wrapping_add(b),
        RefBinary::Sub => a.wrapping_sub(b),
        RefBinary::Mul => a.wrapping_mul(b),
        RefBinary::Div => div_i64(a, b),
        RefBinary::Min => a.min(b),
        RefBinary::Max => a.max(b),
    }
}

fn apply_binary_interval(
    op: RefBinary,
    lhs: &[u8],
    rhs: &[u8],
    out: &mut [u8],
) -> Result<(), IterError> {
    let a = decode_interval(lhs)?;
    let b = decode_interval(rhs)?;
    encode_interval(out, interval_binary_op(op, a, b)?)
}

fn apply_binary_dd128(
    op: RefBinary,
    lhs: &[u8],
    rhs: &[u8],
    out: &mut [u8],
) -> Result<(), IterError> {
    let a = decode_dd128(lhs)?;
    let b = decode_dd128(rhs)?;
    encode_dd128(out, dd128_binary_op(op, a, b))
}

fn apply_binary_elem(
    op: RefBinary,
    kind: ScalarKind,
    lhs: &[u8],
    rhs: &[u8],
    out: &mut [u8],
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => {
            encode_f32(out, f32_binary_op(op, decode_f32(lhs)?, decode_f32(rhs)?))
        }
        ScalarKind::Float64 => {
            encode_f64(out, f64_binary_op(op, decode_f64(lhs)?, decode_f64(rhs)?))
        }
        ScalarKind::Int32 => encode_i32(out, i32_binary_op(op, decode_i32(lhs)?, decode_i32(rhs)?)),
        ScalarKind::Int64 => encode_i64(out, i64_binary_op(op, decode_i64(lhs)?, decode_i64(rhs)?)),
        ScalarKind::IntervalF64 => apply_binary_interval(op, lhs, rhs, out),
        ScalarKind::DoubleDouble128 => apply_binary_dd128(op, lhs, rhs, out),
        _ => Err(IterError::UnsupportedOpDType {
            op: op.op_name(),
            dtype: format!("{kind:?}"),
        }),
    }
}

fn apply_unary_slice(
    op: RefUnary,
    kind: ScalarKind,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), IterError> {
    match (kind, op) {
        (ScalarKind::Float32, RefUnary::Neg) => {
            map_unary_typed(src, dst, read_ne_f32, f32::to_ne_bytes, |v| -v);
        }
        (ScalarKind::Float32, RefUnary::Abs) => {
            map_unary_typed(src, dst, read_ne_f32, f32::to_ne_bytes, f32::abs);
        }
        (ScalarKind::Float32, RefUnary::Sqrt) => {
            map_unary_typed(src, dst, read_ne_f32, f32::to_ne_bytes, unary_f32_sqrt);
        }
        (ScalarKind::Float64, RefUnary::Neg) => {
            map_unary_typed(src, dst, read_ne_f64, f64::to_ne_bytes, |v| -v);
        }
        (ScalarKind::Float64, RefUnary::Abs) => {
            map_unary_typed(src, dst, read_ne_f64, f64::to_ne_bytes, f64::abs);
        }
        (ScalarKind::Float64, RefUnary::Sqrt) => {
            map_unary_typed(src, dst, read_ne_f64, f64::to_ne_bytes, sqrt_f64);
        }
        (ScalarKind::Int32, RefUnary::Neg) => {
            map_unary_typed(src, dst, read_ne_i32, i32::to_ne_bytes, i32::wrapping_neg);
        }
        (ScalarKind::Int32, RefUnary::Abs) => {
            map_unary_typed(src, dst, read_ne_i32, i32::to_ne_bytes, i32::wrapping_abs);
        }
        (ScalarKind::Int32, RefUnary::Sqrt) => {
            map_unary_typed(src, dst, read_ne_i32, i32::to_ne_bytes, unary_i32_sqrt);
        }
        (ScalarKind::Int64, RefUnary::Neg) => {
            map_unary_typed(src, dst, read_ne_i64, i64::to_ne_bytes, i64::wrapping_neg);
        }
        (ScalarKind::Int64, RefUnary::Abs) => {
            map_unary_typed(src, dst, read_ne_i64, i64::to_ne_bytes, i64::wrapping_abs);
        }
        (ScalarKind::Int64, RefUnary::Sqrt) => {
            map_unary_typed(src, dst, read_ne_i64, i64::to_ne_bytes, unary_i64_sqrt);
        }
        (ScalarKind::DoubleDouble128, RefUnary::Neg) => {
            map_unary_typed(src, dst, read_ne_dd128, write_ne_dd128, DD128::neg);
        }
        (ScalarKind::DoubleDouble128, RefUnary::Abs) => {
            map_unary_typed(src, dst, read_ne_dd128, write_ne_dd128, DD128::abs);
        }
        (ScalarKind::DoubleDouble128, RefUnary::Sqrt) => {
            map_unary_typed(src, dst, read_ne_dd128, write_ne_dd128, DD128::sqrt);
        }
        (ScalarKind::IntervalF64, RefUnary::Neg) => {
            for (s, d) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                encode_interval(d, decode_interval(s)?.neg())?;
            }
        }
        (ScalarKind::IntervalF64, RefUnary::Abs) => {
            for (s, d) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                encode_interval(d, decode_interval(s)?.abs())?;
            }
        }
        (ScalarKind::IntervalF64, RefUnary::Sqrt) => {
            for (s, d) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                encode_interval(d, decode_interval(s)?.sqrt_tight())?;
            }
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: op.op_name(),
                dtype: format!("{kind:?}"),
            });
        }
    }
    Ok(())
}

fn dispatch_binary_f32(op: RefBinary, lhs: &[u8], rhs: &[u8], dst: &mut [u8]) {
    let enc = f32::to_ne_bytes;
    match op {
        RefBinary::Add => map_binary_typed(lhs, rhs, dst, read_ne_f32, enc, |a, b| a + b),
        RefBinary::Sub => map_binary_typed(lhs, rhs, dst, read_ne_f32, enc, |a, b| a - b),
        RefBinary::Mul => map_binary_typed(lhs, rhs, dst, read_ne_f32, enc, |a, b| a * b),
        RefBinary::Div => map_binary_typed(lhs, rhs, dst, read_ne_f32, enc, |a, b| a / b),
        RefBinary::Min => map_binary_typed(lhs, rhs, dst, read_ne_f32, enc, min_f32),
        RefBinary::Max => map_binary_typed(lhs, rhs, dst, read_ne_f32, enc, max_f32),
    }
}

fn dispatch_binary_f64(op: RefBinary, lhs: &[u8], rhs: &[u8], dst: &mut [u8]) {
    let enc = f64::to_ne_bytes;
    match op {
        RefBinary::Add => map_binary_typed(lhs, rhs, dst, read_ne_f64, enc, |a, b| a + b),
        RefBinary::Sub => map_binary_typed(lhs, rhs, dst, read_ne_f64, enc, |a, b| a - b),
        RefBinary::Mul => map_binary_typed(lhs, rhs, dst, read_ne_f64, enc, |a, b| a * b),
        RefBinary::Div => map_binary_typed(lhs, rhs, dst, read_ne_f64, enc, |a, b| a / b),
        RefBinary::Min => map_binary_typed(lhs, rhs, dst, read_ne_f64, enc, min_f64),
        RefBinary::Max => map_binary_typed(lhs, rhs, dst, read_ne_f64, enc, max_f64),
    }
}

fn dispatch_binary_i32(op: RefBinary, lhs: &[u8], rhs: &[u8], dst: &mut [u8]) {
    let enc = i32::to_ne_bytes;
    match op {
        RefBinary::Add => map_binary_typed(lhs, rhs, dst, read_ne_i32, enc, i32::wrapping_add),
        RefBinary::Sub => map_binary_typed(lhs, rhs, dst, read_ne_i32, enc, i32::wrapping_sub),
        RefBinary::Mul => map_binary_typed(lhs, rhs, dst, read_ne_i32, enc, i32::wrapping_mul),
        RefBinary::Div => map_binary_typed(lhs, rhs, dst, read_ne_i32, enc, div_i32),
        RefBinary::Min => map_binary_typed(lhs, rhs, dst, read_ne_i32, enc, i32::min),
        RefBinary::Max => map_binary_typed(lhs, rhs, dst, read_ne_i32, enc, i32::max),
    }
}

fn dispatch_binary_i64(op: RefBinary, lhs: &[u8], rhs: &[u8], dst: &mut [u8]) {
    let enc = i64::to_ne_bytes;
    match op {
        RefBinary::Add => map_binary_typed(lhs, rhs, dst, read_ne_i64, enc, i64::wrapping_add),
        RefBinary::Sub => map_binary_typed(lhs, rhs, dst, read_ne_i64, enc, i64::wrapping_sub),
        RefBinary::Mul => map_binary_typed(lhs, rhs, dst, read_ne_i64, enc, i64::wrapping_mul),
        RefBinary::Div => map_binary_typed(lhs, rhs, dst, read_ne_i64, enc, div_i64),
        RefBinary::Min => map_binary_typed(lhs, rhs, dst, read_ne_i64, enc, i64::min),
        RefBinary::Max => map_binary_typed(lhs, rhs, dst, read_ne_i64, enc, i64::max),
    }
}

fn apply_binary_slice(
    op: RefBinary,
    kind: ScalarKind,
    lhs: &[u8],
    rhs: &[u8],
    dst: &mut [u8],
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => dispatch_binary_f32(op, lhs, rhs, dst),
        ScalarKind::Float64 => dispatch_binary_f64(op, lhs, rhs, dst),
        ScalarKind::Int32 => dispatch_binary_i32(op, lhs, rhs, dst),
        ScalarKind::Int64 => dispatch_binary_i64(op, lhs, rhs, dst),
        ScalarKind::DoubleDouble128 => {
            map_binary_typed(lhs, rhs, dst, read_ne_dd128, write_ne_dd128, |a, b| {
                dd128_binary_op(op, a, b)
            });
        }
        ScalarKind::IntervalF64 => {
            for ((a, b), out) in lhs
                .chunks_exact(16)
                .zip(rhs.chunks_exact(16))
                .zip(dst.chunks_exact_mut(16))
            {
                apply_binary_interval(op, a, b, out)?;
            }
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: op.op_name(),
                dtype: format!("{kind:?}"),
            });
        }
    }
    Ok(())
}

fn apply_splat_lhs_slice(
    op: RefBinary,
    kind: ScalarKind,
    lhs_elem: &[u8],
    rhs: &[u8],
    dst: &mut [u8],
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => {
            let a = get_array::<4>(lhs_elem)?;
            map_splat_lhs_typed(a, rhs, dst, read_ne_f32, f32::to_ne_bytes, |x, y| {
                f32_binary_op(op, x, y)
            });
        }
        ScalarKind::Float64 => {
            let a = get_array::<8>(lhs_elem)?;
            map_splat_lhs_typed(a, rhs, dst, read_ne_f64, f64::to_ne_bytes, |x, y| {
                f64_binary_op(op, x, y)
            });
        }
        ScalarKind::Int32 => {
            let a = get_array::<4>(lhs_elem)?;
            map_splat_lhs_typed(a, rhs, dst, read_ne_i32, i32::to_ne_bytes, |x, y| {
                i32_binary_op(op, x, y)
            });
        }
        ScalarKind::Int64 => {
            let a = get_array::<8>(lhs_elem)?;
            map_splat_lhs_typed(a, rhs, dst, read_ne_i64, i64::to_ne_bytes, |x, y| {
                i64_binary_op(op, x, y)
            });
        }
        ScalarKind::DoubleDouble128 => {
            let a = get_array::<16>(lhs_elem)?;
            map_splat_lhs_typed(a, rhs, dst, read_ne_dd128, write_ne_dd128, |x, y| {
                dd128_binary_op(op, x, y)
            });
        }
        ScalarKind::IntervalF64 => {
            let a = decode_interval(lhs_elem)?;
            for (b, out) in rhs.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                let bv = decode_interval(b)?;
                encode_interval(out, interval_binary_op(op, a, bv)?)?;
            }
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: op.op_name(),
                dtype: format!("{kind:?}"),
            });
        }
    }
    Ok(())
}

fn apply_splat_rhs_slice(
    op: RefBinary,
    kind: ScalarKind,
    lhs: &[u8],
    rhs_elem: &[u8],
    dst: &mut [u8],
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => {
            let b = get_array::<4>(rhs_elem)?;
            map_splat_rhs_typed(lhs, b, dst, read_ne_f32, f32::to_ne_bytes, |x, y| {
                f32_binary_op(op, x, y)
            });
        }
        ScalarKind::Float64 => {
            let b = get_array::<8>(rhs_elem)?;
            map_splat_rhs_typed(lhs, b, dst, read_ne_f64, f64::to_ne_bytes, |x, y| {
                f64_binary_op(op, x, y)
            });
        }
        ScalarKind::Int32 => {
            let b = get_array::<4>(rhs_elem)?;
            map_splat_rhs_typed(lhs, b, dst, read_ne_i32, i32::to_ne_bytes, |x, y| {
                i32_binary_op(op, x, y)
            });
        }
        ScalarKind::Int64 => {
            let b = get_array::<8>(rhs_elem)?;
            map_splat_rhs_typed(lhs, b, dst, read_ne_i64, i64::to_ne_bytes, |x, y| {
                i64_binary_op(op, x, y)
            });
        }
        ScalarKind::DoubleDouble128 => {
            let b = get_array::<16>(rhs_elem)?;
            map_splat_rhs_typed(lhs, b, dst, read_ne_dd128, write_ne_dd128, |x, y| {
                dd128_binary_op(op, x, y)
            });
        }
        ScalarKind::IntervalF64 => {
            let b = decode_interval(rhs_elem)?;
            for (a, out) in lhs.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                let av = decode_interval(a)?;
                encode_interval(out, interval_binary_op(op, av, b)?)?;
            }
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: op.op_name(),
                dtype: format!("{kind:?}"),
            });
        }
    }
    Ok(())
}

impl UnaryKernel for RefUnary {
    fn op_name(&self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Sqrt => "sqrt",
        }
    }

    fn supports(&self, dtype: &DType) -> bool {
        is_supported_kind(dtype.scalar_kind())
    }

    fn apply_contig(
        &self,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !self.supports(dtype) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let src_slice = src
            .get(..expected)
            .ok_or_else(|| shape_error("source slice shorter than len * item_size"))?;
        let dst_slice = dst
            .get_mut(..expected)
            .ok_or_else(|| shape_error("destination slice shorter than len * item_size"))?;
        apply_unary_slice(*self, kind, src_slice, dst_slice)
    }
}

impl BinaryKernel for RefBinary {
    fn op_name(&self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Min => "min",
            Self::Max => "max",
        }
    }

    fn result_dtype(&self, lhs: &DType, rhs: &DType) -> Result<DType, IterError> {
        let promoted = promote_dtypes(lhs, rhs)?;
        if !is_supported_kind(promoted.scalar_kind()) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{promoted}"),
            });
        }
        Ok(promoted)
    }

    fn apply_contig(
        &self,
        lhs: &[u8],
        rhs: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let lhs_slice = lhs
            .get(..expected)
            .ok_or_else(|| shape_error("lhs slice shorter than len * item_size"))?;
        let rhs_slice = rhs
            .get(..expected)
            .ok_or_else(|| shape_error("rhs slice shorter than len * item_size"))?;
        let dst_slice = dst
            .get_mut(..expected)
            .ok_or_else(|| shape_error("dst slice shorter than len * item_size"))?;
        apply_binary_slice(*self, kind, lhs_slice, rhs_slice, dst_slice)
    }

    fn apply_splat_lhs(
        &self,
        lhs_scalar: &[u8],
        rhs: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let lhs_elem = lhs_scalar
            .get(..item_size)
            .ok_or_else(|| shape_error("splat lhs scalar is shorter than item_size"))?;
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let rhs_slice = rhs
            .get(..expected)
            .ok_or_else(|| shape_error("rhs slice shorter than len * item_size"))?;
        let dst_slice = dst
            .get_mut(..expected)
            .ok_or_else(|| shape_error("dst slice shorter than len * item_size"))?;
        apply_splat_lhs_slice(*self, kind, lhs_elem, rhs_slice, dst_slice)
    }

    fn apply_splat_rhs(
        &self,
        lhs: &[u8],
        rhs_scalar: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let rhs_elem = rhs_scalar
            .get(..item_size)
            .ok_or_else(|| shape_error("splat rhs scalar is shorter than item_size"))?;
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let lhs_slice = lhs
            .get(..expected)
            .ok_or_else(|| shape_error("lhs slice shorter than len * item_size"))?;
        let dst_slice = dst
            .get_mut(..expected)
            .ok_or_else(|| shape_error("dst slice shorter than len * item_size"))?;
        apply_splat_rhs_slice(*self, kind, lhs_slice, rhs_elem, dst_slice)
    }
}

impl ReduceKernel for RefReduce {
    fn op_name(&self) -> &'static str {
        match self {
            Self::Add => "reduce_add",
            Self::Mul => "reduce_mul",
            Self::Min => "reduce_min",
            Self::Max => "reduce_max",
        }
    }

    fn identity(&self, dtype: &DType) -> Option<ScalarValue> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return None;
        }
        match self {
            Self::Add => match kind {
                ScalarKind::Int32 | ScalarKind::Int64 => Some(ScalarValue::Int(0)),
                _ => Some(ScalarValue::Float(0.0)),
            },
            Self::Mul => match kind {
                ScalarKind::Int32 | ScalarKind::Int64 => Some(ScalarValue::Int(1)),
                _ => Some(ScalarValue::Float(1.0)),
            },
            Self::Min | Self::Max => None,
        }
    }

    fn combine_pair(
        &self,
        acc: &[u8],
        elem: &[u8],
        out: &mut [u8],
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        apply_binary_elem(self.to_binary(), kind, acc, elem, out)
    }

    fn accumulate_slice(
        &self,
        acc: &mut [u8],
        src: &[u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let src_slice = src
            .get(..expected)
            .ok_or_else(|| shape_error("src slice shorter than len * item_size"))?;
        let acc_slice = acc
            .get_mut(..item_size)
            .ok_or_else(|| shape_error("acc slice shorter than item_size"))?;
        let mut temp = [0u8; 16];
        for elem in src_slice.chunks_exact(item_size) {
            apply_binary_elem(
                self.to_binary(),
                kind,
                acc_slice,
                elem,
                &mut temp[..item_size],
            )?;
            put_bytes(acc_slice, &temp[..item_size])?;
        }
        Ok(())
    }

    fn accumulate_contig_prefix(
        &self,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let src_slice = src
            .get(..expected)
            .ok_or_else(|| shape_error("src slice shorter than len * item_size"))?;
        let dst_slice = dst
            .get_mut(..expected)
            .ok_or_else(|| shape_error("dst slice shorter than len * item_size"))?;
        accumulate_prefix_slice(*self, kind, src_slice, dst_slice)
    }

    fn reduce_pairwise_contig(
        &self,
        src: &[u8],
        len: usize,
        init: Option<&[u8]>,
        out: &mut [u8],
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !is_supported_kind(kind) {
            return Err(IterError::UnsupportedOpDType {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 || item_size > 16 {
            return Err(shape_error("unsupported element size for scalar reference"));
        }
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let src_slice = src
            .get(..expected)
            .ok_or_else(|| shape_error("src slice shorter than len * item_size"))?;
        let out_slice = out
            .get_mut(..item_size)
            .ok_or_else(|| shape_error("out slice shorter than item_size"))?;

        if len == 0 {
            if let Some(init_bytes) = init {
                let init_slice = init_bytes
                    .get(..item_size)
                    .ok_or_else(|| shape_error("initial value shorter than item_size"))?;
                return put_bytes(out_slice, init_slice);
            }
            if let Some(identity) = self.identity(dtype) {
                let (encoded, enc_len) = encode_scalar_native_stack(identity, dtype)?;
                return put_bytes(out_slice, &encoded[..enc_len]);
            }
            return Err(IterError::NoReductionIdentity {
                op: self.op_name(),
                dtype: format!("{dtype}"),
            });
        }

        let tree = reduce_tree(*self, kind, src_slice, len)?;
        if let Some(init_bytes) = init {
            let init_slice = init_bytes
                .get(..item_size)
                .ok_or_else(|| shape_error("initial value shorter than item_size"))?;
            let mut combined = [0u8; 16];
            apply_binary_elem(
                self.to_binary(),
                kind,
                init_slice,
                &tree[..item_size],
                &mut combined[..item_size],
            )?;
            put_bytes(out_slice, &combined[..item_size])
        } else {
            put_bytes(out_slice, &tree[..item_size])
        }
    }
}

fn scan_prefix_typed<const N: usize, T: Copy, D, E, F>(
    src: &[u8],
    dst: &mut [u8],
    decode: D,
    encode: E,
    f: F,
) where
    D: Fn([u8; N]) -> T,
    E: Fn(T) -> [u8; N],
    F: Fn(T, T) -> T,
{
    let mut pairs = src.chunks_exact(N).zip(dst.chunks_exact_mut(N));
    let Some((first_s, first_d)) = pairs.next() else {
        return;
    };
    let mut raw = [0u8; N];
    raw.copy_from_slice(first_s);
    let mut acc = decode(raw);
    first_d.copy_from_slice(first_s);
    for (s, d) in pairs {
        raw.copy_from_slice(s);
        acc = f(acc, decode(raw));
        d.copy_from_slice(&encode(acc));
    }
}

fn accumulate_prefix_slice(
    op: RefReduce,
    kind: ScalarKind,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), IterError> {
    let bin = op.to_binary();
    match kind {
        ScalarKind::Float32 => {
            let enc = f32::to_ne_bytes;
            match op {
                RefReduce::Add => scan_prefix_typed(src, dst, read_ne_f32, enc, |a, b| a + b),
                RefReduce::Mul => scan_prefix_typed(src, dst, read_ne_f32, enc, |a, b| a * b),
                RefReduce::Min => scan_prefix_typed(src, dst, read_ne_f32, enc, min_f32),
                RefReduce::Max => scan_prefix_typed(src, dst, read_ne_f32, enc, max_f32),
            }
        }
        ScalarKind::Float64 => {
            let enc = f64::to_ne_bytes;
            match op {
                RefReduce::Add => scan_prefix_typed(src, dst, read_ne_f64, enc, |a, b| a + b),
                RefReduce::Mul => scan_prefix_typed(src, dst, read_ne_f64, enc, |a, b| a * b),
                RefReduce::Min => scan_prefix_typed(src, dst, read_ne_f64, enc, min_f64),
                RefReduce::Max => scan_prefix_typed(src, dst, read_ne_f64, enc, max_f64),
            }
        }
        ScalarKind::Int32 => {
            let enc = i32::to_ne_bytes;
            match op {
                RefReduce::Add => {
                    scan_prefix_typed(src, dst, read_ne_i32, enc, i32::wrapping_add);
                }
                RefReduce::Mul => {
                    scan_prefix_typed(src, dst, read_ne_i32, enc, i32::wrapping_mul);
                }
                RefReduce::Min => scan_prefix_typed(src, dst, read_ne_i32, enc, i32::min),
                RefReduce::Max => scan_prefix_typed(src, dst, read_ne_i32, enc, i32::max),
            }
        }
        ScalarKind::Int64 => {
            let enc = i64::to_ne_bytes;
            match op {
                RefReduce::Add => {
                    scan_prefix_typed(src, dst, read_ne_i64, enc, i64::wrapping_add);
                }
                RefReduce::Mul => {
                    scan_prefix_typed(src, dst, read_ne_i64, enc, i64::wrapping_mul);
                }
                RefReduce::Min => scan_prefix_typed(src, dst, read_ne_i64, enc, i64::min),
                RefReduce::Max => scan_prefix_typed(src, dst, read_ne_i64, enc, i64::max),
            }
        }
        ScalarKind::DoubleDouble128 => {
            scan_prefix_typed(src, dst, read_ne_dd128, write_ne_dd128, |a, b| {
                dd128_binary_op(bin, a, b)
            });
        }
        ScalarKind::IntervalF64 => {
            let mut pairs = src.chunks_exact(16).zip(dst.chunks_exact_mut(16));
            let Some((first_s, first_d)) = pairs.next() else {
                return Ok(());
            };
            let mut acc = decode_interval(first_s)?;
            first_d.copy_from_slice(first_s);
            for (s, d) in pairs {
                acc = interval_binary_op(bin, acc, decode_interval(s)?)?;
                d.copy_from_slice(&write_ne_interval(acc));
            }
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: op.op_name(),
                dtype: format!("{kind:?}"),
            });
        }
    }
    Ok(())
}

const CANON_LANES: usize = 8;
const REDUCE_BASE_ELEMS: usize = 128;

fn reduce_tree_typed<const N: usize, T: Copy, D, F>(src: &[u8], len: usize, decode: D, f: F) -> T
where
    D: Fn([u8; N]) -> T + Copy,
    F: Fn(T, T) -> T + Copy,
{
    let load = |idx: usize| -> T {
        let mut raw = [0u8; N];
        raw.copy_from_slice(&src[idx * N..(idx + 1) * N]);
        decode(raw)
    };
    if len == 1 {
        return load(0);
    }
    if len <= CANON_LANES {
        let mut acc = load(0);
        for idx in 1..len {
            acc = f(acc, load(idx));
        }
        return acc;
    }
    if len <= REDUCE_BASE_ELEMS {
        let mut acc = [
            load(0),
            load(1),
            load(2),
            load(3),
            load(4),
            load(5),
            load(6),
            load(7),
        ];
        for idx in CANON_LANES..len {
            let lane = idx & (CANON_LANES - 1);
            acc[lane] = f(acc[lane], load(idx));
        }
        let t0 = f(f(acc[0], acc[4]), f(acc[1], acc[5]));
        let t1 = f(f(acc[2], acc[6]), f(acc[3], acc[7]));
        return f(t0, t1);
    }
    let mid = len / 2;
    let right_len = len - mid;
    let left = reduce_tree_typed(src, mid, decode, f);
    let right = reduce_tree_typed(&src[mid * N..], right_len, decode, f);
    f(left, right)
}

fn reduce_tree_interval(op: RefBinary, src: &[u8], len: usize) -> Result<IntervalF64, IterError> {
    let load = |idx: usize| -> Result<IntervalF64, IterError> {
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&src[idx * 16..(idx + 1) * 16]);
        read_ne_interval(raw)
    };
    if len == 1 {
        return load(0);
    }
    if len <= CANON_LANES {
        let mut acc = load(0)?;
        for idx in 1..len {
            acc = interval_binary_op(op, acc, load(idx)?)?;
        }
        return Ok(acc);
    }
    if len <= REDUCE_BASE_ELEMS {
        let mut acc = [
            load(0)?,
            load(1)?,
            load(2)?,
            load(3)?,
            load(4)?,
            load(5)?,
            load(6)?,
            load(7)?,
        ];
        for idx in CANON_LANES..len {
            let lane = idx & (CANON_LANES - 1);
            acc[lane] = interval_binary_op(op, acc[lane], load(idx)?)?;
        }
        let p0 = interval_binary_op(op, acc[0], acc[4])?;
        let p1 = interval_binary_op(op, acc[1], acc[5])?;
        let p2 = interval_binary_op(op, acc[2], acc[6])?;
        let p3 = interval_binary_op(op, acc[3], acc[7])?;
        let t0 = interval_binary_op(op, p0, p1)?;
        let t1 = interval_binary_op(op, p2, p3)?;
        return interval_binary_op(op, t0, t1);
    }
    let mid = len / 2;
    let right_len = len - mid;
    let left = reduce_tree_interval(op, src, mid)?;
    let right = reduce_tree_interval(op, &src[mid * 16..], right_len)?;
    interval_binary_op(op, left, right)
}

fn reduce_tree(
    op: RefReduce,
    kind: ScalarKind,
    src: &[u8],
    len: usize,
) -> Result<[u8; 16], IterError> {
    let bin = op.to_binary();
    let mut out = [0u8; 16];
    match kind {
        ScalarKind::Float32 => {
            let val = reduce_tree_typed(src, len, read_ne_f32, |a, b| f32_binary_op(bin, a, b));
            out[..4].copy_from_slice(&val.to_ne_bytes());
        }
        ScalarKind::Float64 => {
            let val = reduce_tree_typed(src, len, read_ne_f64, |a, b| f64_binary_op(bin, a, b));
            out[..8].copy_from_slice(&val.to_ne_bytes());
        }
        ScalarKind::Int32 => {
            let val = reduce_tree_typed(src, len, read_ne_i32, |a, b| i32_binary_op(bin, a, b));
            out[..4].copy_from_slice(&val.to_ne_bytes());
        }
        ScalarKind::Int64 => {
            let val = reduce_tree_typed(src, len, read_ne_i64, |a, b| i64_binary_op(bin, a, b));
            out[..8].copy_from_slice(&val.to_ne_bytes());
        }
        ScalarKind::DoubleDouble128 => {
            let val = reduce_tree_typed(src, len, read_ne_dd128, |a, b| dd128_binary_op(bin, a, b));
            out.copy_from_slice(&write_ne_dd128(val));
        }
        ScalarKind::IntervalF64 => {
            let val = reduce_tree_interval(bin, src, len)?;
            out.copy_from_slice(&write_ne_interval(val));
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: op.op_name(),
                dtype: format!("{kind:?}"),
            });
        }
    }
    Ok(out)
}

/// Encodes a scalar literal into a stack-allocated native-endian buffer `(bytes, item_size)`.
pub(crate) fn encode_scalar_native_stack(
    value: ScalarValue,
    dtype: &DType,
) -> Result<([u8; 16], usize), IterError> {
    let kind = dtype.scalar_kind();
    let item_size = dtype
        .item_size()
        .ok_or_else(|| shape_error("scalar dtype has no fixed byte size"))?;
    if item_size > 16 {
        return Err(shape_error("scalar element size exceeds 16 bytes"));
    }
    let mut bytes = [0u8; 16];
    value.encode_le(kind, &mut bytes[..item_size], OverflowPolicy::Checked)?;
    if !ByteOrder::Little.is_native() {
        swap_element_bytes(&mut bytes[..item_size], dtype);
    }
    Ok((bytes, item_size))
}

fn read_f64_logical(arr: &NdArray) -> Result<Vec<f64>, IterError> {
    let DType::Scalar {
        kind: ScalarKind::Float64,
        order,
    } = arr.dtype()
    else {
        return Err(IterError::UnsupportedOpDType {
            op: "read_f64_logical",
            dtype: format!("{}", arr.dtype()),
        });
    };
    let bytes = arr.to_logical_bytes()?;
    let numel = arr.numel()?;
    let mut out = Vec::with_capacity(numel);
    for chunk in bytes.chunks_exact(8) {
        let arr8 = get_array::<8>(chunk)?;
        let value = match order {
            ByteOrder::Little => f64::from_le_bytes(arr8),
            ByteOrder::Big => f64::from_be_bytes(arr8),
        };
        out.push(value);
    }
    Ok(out)
}

fn read_dd_logical(arr: &NdArray) -> Result<Vec<DD128>, IterError> {
    let DType::Scalar { kind, order } = arr.dtype() else {
        return Err(IterError::UnsupportedOpDType {
            op: "read_dd_logical",
            dtype: format!("{}", arr.dtype()),
        });
    };
    let bytes = arr.to_logical_bytes()?;
    let numel = arr.numel()?;
    let mut out = Vec::with_capacity(numel);
    match kind {
        ScalarKind::Float64 => {
            for chunk in bytes.chunks_exact(8) {
                let arr8 = get_array::<8>(chunk)?;
                let value = match order {
                    ByteOrder::Little => f64::from_le_bytes(arr8),
                    ByteOrder::Big => f64::from_be_bytes(arr8),
                };
                out.push(DD128::from_f64(value));
            }
        }
        ScalarKind::DoubleDouble128 => {
            for chunk in bytes.chunks_exact(16) {
                let hi_bytes = get_array::<8>(chunk)?;
                let tail = chunk
                    .get(8..)
                    .ok_or_else(|| shape_error("truncated double-double element"))?;
                let lo_bytes = get_array::<8>(tail)?;
                let (hi, lo) = match order {
                    ByteOrder::Little => {
                        (f64::from_le_bytes(hi_bytes), f64::from_le_bytes(lo_bytes))
                    }
                    ByteOrder::Big => (f64::from_be_bytes(hi_bytes), f64::from_be_bytes(lo_bytes)),
                };
                out.push(DD128::from_raw_pair(hi, lo));
            }
        }
        _ => {
            return Err(IterError::UnsupportedOpDType {
                op: "read_dd_logical",
                dtype: format!("{}", arr.dtype()),
            });
        }
    }
    Ok(out)
}

/// Naive `i-k-j` matrix multiplication reference in IEEE `f64`.
///
/// # Errors
///
/// Returns [`IterError::UnsupportedOpDType`] when an input is not `Float64`, or a wrapped shape
/// error when the ranks are not 2-D or the inner dimensions disagree.
pub fn matmul_ref_f64(a: &NdArray, b: &NdArray) -> Result<NdArray, IterError> {
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(IterError::Array(ArrayError::InvalidShape {
            reason: "matmul_ref_f64 requires two 2-D arrays",
        }));
    }
    let rows = a.shape()[0];
    let inner = a.shape()[1];
    let inner_rhs = b.shape()[0];
    let cols = b.shape()[1];
    if inner != inner_rhs {
        return Err(IterError::Array(ArrayError::InvalidShape {
            reason: "matmul_ref_f64 inner dimensions disagree",
        }));
    }
    let lhs_vals = read_f64_logical(a)?;
    let rhs_vals = read_f64_logical(b)?;
    let out_numel = checked_numel(&[rows, cols])?;
    let lhs_numel = checked_numel(&[rows, inner])?;
    let rhs_numel = checked_numel(&[inner, cols])?;
    let lhs_slice = lhs_vals
        .get(..lhs_numel)
        .ok_or_else(|| shape_error("matmul input buffer shorter than logical element count"))?;
    let rhs_slice = rhs_vals
        .get(..rhs_numel)
        .ok_or_else(|| shape_error("matmul input buffer shorter than logical element count"))?;
    let mut out = vec![0.0f64; out_numel];
    if rows > 0 && inner > 0 && cols > 0 {
        for (row_idx, out_row) in out.chunks_exact_mut(cols).enumerate() {
            let lhs_row = &lhs_slice[row_idx * inner..(row_idx + 1) * inner];
            for (&lhs_elem, rhs_row) in lhs_row.iter().zip(rhs_slice.chunks_exact(cols)) {
                for (dst, &rhs_elem) in out_row.iter_mut().zip(rhs_row.iter()) {
                    *dst += lhs_elem * rhs_elem;
                }
            }
        }
    }
    Ok(NdArray::from_f64_slice(&[rows, cols], &out, a.governor())?)
}

/// Exact 106-bit accumulation matrix multiplication reference returning `DoubleDouble128`.
///
/// # Errors
///
/// Returns [`IterError::UnsupportedOpDType`] when an input is not `Float64` or
/// `DoubleDouble128`, or a wrapped shape error when ranks/dimensions disagree.
pub fn matmul_ref_dd128(a: &NdArray, b: &NdArray) -> Result<NdArray, IterError> {
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(IterError::Array(ArrayError::InvalidShape {
            reason: "matmul_ref_dd128 requires two 2-D arrays",
        }));
    }
    let rows = a.shape()[0];
    let inner = a.shape()[1];
    let inner_rhs = b.shape()[0];
    let cols = b.shape()[1];
    if inner != inner_rhs {
        return Err(IterError::Array(ArrayError::InvalidShape {
            reason: "matmul_ref_dd128 inner dimensions disagree",
        }));
    }
    let lhs_vals = read_dd_logical(a)?;
    let rhs_vals = read_dd_logical(b)?;
    let out_numel = checked_numel(&[rows, cols])?;
    let lhs_numel = checked_numel(&[rows, inner])?;
    let rhs_numel = checked_numel(&[inner, cols])?;
    let lhs_slice = lhs_vals
        .get(..lhs_numel)
        .ok_or_else(|| shape_error("matmul input buffer shorter than logical element count"))?;
    let rhs_slice = rhs_vals
        .get(..rhs_numel)
        .ok_or_else(|| shape_error("matmul input buffer shorter than logical element count"))?;
    let mut out = vec![DD128::ZERO; out_numel];
    if rows > 0 && inner > 0 && cols > 0 {
        for (row_idx, out_row) in out.chunks_exact_mut(cols).enumerate() {
            let lhs_row = &lhs_slice[row_idx * inner..(row_idx + 1) * inner];
            for (&lhs_elem, rhs_row) in lhs_row.iter().zip(rhs_slice.chunks_exact(cols)) {
                for (dst, &rhs_elem) in out_row.iter_mut().zip(rhs_row.iter()) {
                    *dst = dst.add(lhs_elem.mul(rhs_elem));
                }
            }
        }
    }
    let mut raw = Vec::with_capacity(out_numel.saturating_mul(16));
    for value in &out {
        raw.extend_from_slice(&value.hi().to_ne_bytes());
        raw.extend_from_slice(&value.lo().to_ne_bytes());
    }
    let dtype = DType::scalar_native(ScalarKind::DoubleDouble128);
    let strides = compute_c_strides(&[rows, cols], 16)?;
    Ok(NdArray::from_raw_bytes_checked(
        &[rows, cols],
        &strides,
        0,
        dtype,
        &raw,
        a.governor(),
    )?)
}

/// Naive N-D convolution: `pad` the input with kernel-derived radii then compute direct dot
/// products in row-major kernel order.
///
/// # Errors
///
/// Returns [`IterError::UnsupportedOpDType`] for non-`Float64` operands, or wrapped shape/pad
/// errors when ranks differ, a kernel extent is zero, or the boundary mode rejects a zero-length
/// axis.
pub fn conv_nd_ref_f64(
    input: &NdArray,
    kernel: &NdArray,
    mode: PadMode,
) -> Result<NdArray, IterError> {
    for arr in [input, kernel] {
        if !matches!(
            arr.dtype(),
            DType::Scalar {
                kind: ScalarKind::Float64,
                ..
            }
        ) {
            return Err(IterError::UnsupportedOpDType {
                op: "conv_nd_ref_f64",
                dtype: format!("{}", arr.dtype()),
            });
        }
    }
    if input.ndim() != kernel.ndim() {
        return Err(IterError::Array(ArrayError::InvalidShape {
            reason: "conv_nd_ref_f64 requires matching input and kernel ranks",
        }));
    }
    let ndim = input.ndim();
    let mut radii = Vec::with_capacity(ndim);
    for &extent in kernel.shape() {
        if extent == 0 {
            return Err(IterError::Array(ArrayError::InvalidShape {
                reason: "conv_nd_ref_f64 kernel extent must be positive",
            }));
        }
        let before = (extent - 1) / 2;
        let after = extent - 1 - before;
        radii.push((before, after));
    }
    let padded = input.pad(&radii, mode)?;
    let padded_vals = read_f64_logical(&padded)?;
    let kernel_vals = read_f64_logical(kernel)?;
    let out_shape = input.shape().to_vec();
    let out_numel = checked_numel(&out_shape)?;
    let padded_strides = element_strides(padded.shape())?;
    let out_strides = element_strides(&out_shape)?;
    let mut out_vals = vec![0.0f64; out_numel];
    let mut kernel_coords = vec![0usize; ndim];

    visit_coords(&out_shape, |out_coords| {
        let mut acc = 0.0f64;
        let mut kernel_linear = 0usize;
        kernel_coords.fill(0);
        loop {
            let mut padded_linear = 0usize;
            for ((&out_c, &k_c), &p_stride) in out_coords
                .iter()
                .zip(kernel_coords.iter())
                .zip(padded_strides.iter())
            {
                let p_coord = out_c.saturating_add(k_c);
                padded_linear = padded_linear.saturating_add(p_coord.saturating_mul(p_stride));
            }
            let p_val = *padded_vals
                .get(padded_linear)
                .ok_or_else(|| shape_error("conv padded index out of range"))?;
            let k_val = *kernel_vals
                .get(kernel_linear)
                .ok_or_else(|| shape_error("conv kernel index out of range"))?;
            acc += p_val * k_val;
            kernel_linear += 1;
            if ndim == 0 || !crate::util::advance_coords(&mut kernel_coords, kernel.shape()) {
                break;
            }
        }
        let mut out_linear = 0usize;
        for (&out_c, &o_stride) in out_coords.iter().zip(out_strides.iter()) {
            out_linear = out_linear.saturating_add(out_c.saturating_mul(o_stride));
        }
        if let Some(slot) = out_vals.get_mut(out_linear) {
            *slot = acc;
        }
        Ok(())
    })?;

    Ok(NdArray::from_f64_slice(
        &out_shape,
        &out_vals,
        input.governor(),
    )?)
}

/// Validates that a reduction axis slice normalizes without duplicates.
pub(crate) fn normalize_reduce_axes(
    axes: Option<&[isize]>,
    ndim: usize,
) -> Result<Vec<usize>, IterError> {
    match axes {
        None => Ok((0..ndim).collect()),
        Some(list) => {
            let mut out = Vec::with_capacity(list.len());
            for &axis in list {
                let norm = normalize_axis(axis, ndim)?;
                if out.contains(&norm) {
                    return Err(IterError::Array(ArrayError::DuplicateAxis {
                        axis: norm,
                        ndim,
                    }));
                }
                out.push(norm);
            }
            out.sort_unstable();
            Ok(out)
        }
    }
}

/// Allocates a zeroed native-endian contiguous array backed by `SharedBuffer`.
pub(crate) fn alloc_contiguous_array(
    shape: &[usize],
    dtype: &DType,
    gov: &alloc::sync::Arc<MemoryGovernor>,
) -> Result<(SharedBuffer, Vec<isize>), IterError> {
    let numel = checked_numel(shape)?;
    let item_size = dtype
        .item_size()
        .ok_or_else(|| shape_error("dtype has no fixed byte size"))?;
    let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
    let strides = compute_c_strides(shape, item_size)?;
    let buffer = SharedBuffer::alloc_zeroed(byte_len, gov)?;
    Ok((buffer, strides))
}
