//! Phase 2 `bopix-iter` plug-in kernels backed by the Phase 3 SIMD dispatch (spec §2.4).
//!
//! [`SimdUnaryKernel`], [`SimdBinaryKernel`], and [`SimdReduceKernel`] implement the
//! `bopix_iter` kernel traits. Native `f32`/`f64` and integer work runs in
//! 1024-element stack tiles through [`crate::dispatch`]; low-precision
//! `f16`/`bf16`/FP8 work batch-unpacks into `[f32; 1024]` scratch via
//! [`crate::float_batch`], runs the `f32` kernel, and batch-packs back with
//! exact RNE. `IntervalF64` and `DoubleDouble128` delegate to `bopix-verified`
//! with no lossy downgrade. All byte movement uses safe native-endian
//! decode/encode, so unaligned buffers are accepted on every tier.

use alloc::format;

use bopix_dtype::{DType, OverflowPolicy, ScalarKind, ScalarValue, promote_dtypes};
use bopix_error::{ArrayError, IterError, SimdError};
use bopix_iter::{BinaryKernel, ReduceKernel, UnaryKernel};
use bopix_verified::{DD128, IntervalF64};

use crate::{dispatch, float_batch, special, transcendental};

/// Elements per stack tile for byte<->typed staging in every kernel path.
const TILE_ELEMS: usize = 1024;

/// Unary operations exposed to `bopix-iter` (spec §2.4).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum SimdUnaryOp {
    /// Arithmetic negation.
    Neg,
    /// Absolute value.
    Abs,
    /// Square root.
    Sqrt,
    /// Cube root.
    Cbrt,
    /// Exponential.
    Exp,
    /// `exp(x) - 1`.
    Expm1,
    /// Base-2 exponential.
    Exp2,
    /// Natural logarithm.
    Log,
    /// `ln(1 + x)`.
    Log1p,
    /// Binary logarithm.
    Log2,
    /// Decimal logarithm.
    Log10,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Arc sine.
    Asin,
    /// Arc cosine.
    Acos,
    /// Arc tangent.
    Atan,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Hyperbolic tangent.
    Tanh,
    /// Inverse hyperbolic sine.
    Asinh,
    /// Inverse hyperbolic cosine.
    Acosh,
    /// Inverse hyperbolic tangent.
    Atanh,
    /// Round to nearest, ties to even.
    RoundRne,
    /// Floor (greatest integer not exceeding `x`).
    Floor,
    /// Ceiling (smallest integer not less than `x`).
    Ceil,
    /// Truncation toward zero.
    Trunc,
    /// Error function.
    Erf,
    /// Complementary error function.
    Erfc,
    /// Gamma function.
    Gamma,
    /// Log-gamma function.
    Lgamma,
    /// Digamma function.
    Digamma,
    /// Bessel function of the first kind, order 0.
    J0,
    /// Bessel function of the first kind, order 1.
    J1,
    /// Bessel function of the second kind, order 0.
    Y0,
    /// Bessel function of the second kind, order 1.
    Y1,
    /// Logistic sigmoid.
    Expit,
}

/// Binary operations exposed to `bopix-iter` (spec §2.4).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum SimdBinaryOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Minimum.
    Min,
    /// Maximum.
    Max,
    /// Power.
    Pow,
    /// Hypotenuse.
    Hypot,
    /// Two-argument arc tangent.
    Atan2,
    /// Beta function.
    Beta,
    /// Log-beta function.
    Betaln,
}

/// Reduction operations exposed to `bopix-iter` (spec §2.4).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum SimdReduceOp {
    /// Sum reduction.
    Add,
    /// Product reduction.
    Mul,
    /// Minimum reduction.
    Min,
    /// Maximum reduction.
    Max,
}

impl SimdReduceOp {
    /// Maps this reduction to the matching binary operation.
    #[must_use]
    const fn to_binary(self) -> SimdBinaryOp {
        match self {
            Self::Add => SimdBinaryOp::Add,
            Self::Mul => SimdBinaryOp::Mul,
            Self::Min => SimdBinaryOp::Min,
            Self::Max => SimdBinaryOp::Max,
        }
    }
}

/// SIMD unary kernel plug-in for `bopix-iter` elementwise application.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SimdUnaryKernel(pub SimdUnaryOp);

/// SIMD binary kernel plug-in for `bopix-iter` elementwise application.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SimdBinaryKernel(pub SimdBinaryOp);

/// SIMD reduction kernel plug-in for `bopix-iter` reductions.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SimdReduceKernel(pub SimdReduceOp);

/// Stable diagnostic name of a unary operation.
const fn unary_op_name(op: SimdUnaryOp) -> &'static str {
    match op {
        SimdUnaryOp::Neg => "neg",
        SimdUnaryOp::Abs => "abs",
        SimdUnaryOp::Sqrt => "sqrt",
        SimdUnaryOp::Cbrt => "cbrt",
        SimdUnaryOp::Exp => "exp",
        SimdUnaryOp::Expm1 => "expm1",
        SimdUnaryOp::Exp2 => "exp2",
        SimdUnaryOp::Log => "log",
        SimdUnaryOp::Log1p => "log1p",
        SimdUnaryOp::Log2 => "log2",
        SimdUnaryOp::Log10 => "log10",
        SimdUnaryOp::Sin => "sin",
        SimdUnaryOp::Cos => "cos",
        SimdUnaryOp::Tan => "tan",
        SimdUnaryOp::Asin => "asin",
        SimdUnaryOp::Acos => "acos",
        SimdUnaryOp::Atan => "atan",
        SimdUnaryOp::Sinh => "sinh",
        SimdUnaryOp::Cosh => "cosh",
        SimdUnaryOp::Tanh => "tanh",
        SimdUnaryOp::Asinh => "asinh",
        SimdUnaryOp::Acosh => "acosh",
        SimdUnaryOp::Atanh => "atanh",
        SimdUnaryOp::RoundRne => "round_rne",
        SimdUnaryOp::Floor => "floor",
        SimdUnaryOp::Ceil => "ceil",
        SimdUnaryOp::Trunc => "trunc",
        SimdUnaryOp::Erf => "erf",
        SimdUnaryOp::Erfc => "erfc",
        SimdUnaryOp::Gamma => "gamma",
        SimdUnaryOp::Lgamma => "lgamma",
        SimdUnaryOp::Digamma => "digamma",
        SimdUnaryOp::J0 => "j0",
        SimdUnaryOp::J1 => "j1",
        SimdUnaryOp::Y0 => "y0",
        SimdUnaryOp::Y1 => "y1",
        SimdUnaryOp::Expit => "expit",
    }
}

/// Stable diagnostic name of a binary operation.
const fn binary_op_name(op: SimdBinaryOp) -> &'static str {
    match op {
        SimdBinaryOp::Add => "add",
        SimdBinaryOp::Sub => "sub",
        SimdBinaryOp::Mul => "mul",
        SimdBinaryOp::Div => "div",
        SimdBinaryOp::Min => "min",
        SimdBinaryOp::Max => "max",
        SimdBinaryOp::Pow => "pow",
        SimdBinaryOp::Hypot => "hypot",
        SimdBinaryOp::Atan2 => "atan2",
        SimdBinaryOp::Beta => "beta",
        SimdBinaryOp::Betaln => "betaln",
    }
}

/// Stable diagnostic name of a reduction operation.
const fn reduce_op_name(op: SimdReduceOp) -> &'static str {
    match op {
        SimdReduceOp::Add => "reduce_add",
        SimdReduceOp::Mul => "reduce_mul",
        SimdReduceOp::Min => "reduce_min",
        SimdReduceOp::Max => "reduce_max",
    }
}

/// Builds a structural shape error matching `bopix-iter`'s internal convention.
fn shape_err(reason: &'static str) -> IterError {
    IterError::Array(ArrayError::InvalidShape { reason })
}

/// Builds an unsupported-dtype error for an operation/dtype pair.
fn unsupported(op: &'static str, dtype: &DType) -> IterError {
    IterError::UnsupportedOpDType {
        op,
        dtype: format!("{dtype}"),
    }
}

/// Builds an unsupported-dtype error from a bare kind (post-promotion checks).
fn unsupported_kind(op: &'static str, kind: ScalarKind) -> IterError {
    IterError::UnsupportedOpDType {
        op,
        dtype: format!("{kind:?}"),
    }
}

/// Maps a dispatch result whose lengths were pre-validated to an iteration error.
fn map_simd(result: &Result<(), SimdError>) -> Result<(), IterError> {
    match result {
        Ok(()) => Ok(()),
        Err(SimdError::InvalidBufferLength { .. }) => {
            Err(shape_err("slice length mismatch inside SIMD kernel"))
        }
        Err(_) => Err(shape_err("dispatch failure inside SIMD kernel")),
    }
}

/// Returns the validated item size, rejecting zero or over-wide elements.
fn item_size_of(dtype: &DType) -> Result<usize, IterError> {
    let item_size = dtype.item_size().unwrap_or(0);
    if item_size == 0 || item_size > 16 {
        return Err(shape_err("unsupported element size for SIMD kernel"));
    }
    Ok(item_size)
}

/// Returns the first `len * item_size` bytes of `src`.
fn validated<'a>(
    src: &'a [u8],
    len: usize,
    item_size: usize,
    reason: &'static str,
) -> Result<&'a [u8], IterError> {
    let expected = len
        .checked_mul(item_size)
        .ok_or_else(|| shape_err("element count overflowed usize"))?;
    src.get(..expected).ok_or_else(|| shape_err(reason))
}

/// Returns the first `len * item_size` mutable bytes of `dst`.
fn validated_mut<'a>(
    dst: &'a mut [u8],
    len: usize,
    item_size: usize,
    reason: &'static str,
) -> Result<&'a mut [u8], IterError> {
    let expected = len
        .checked_mul(item_size)
        .ok_or_else(|| shape_err("element count overflowed usize"))?;
    dst.get_mut(..expected).ok_or_else(|| shape_err(reason))
}

/// Returns the first `item_size` bytes of a single-element operand.
fn elem_bytes<'a>(
    elem: &'a [u8],
    item_size: usize,
    reason: &'static str,
) -> Result<&'a [u8], IterError> {
    elem.get(..item_size).ok_or_else(|| shape_err(reason))
}

/// Writes `bytes` at the start of `out`, validating capacity.
fn write_elem(out: &mut [u8], bytes: &[u8]) -> Result<(), IterError> {
    let slot = out
        .get_mut(..bytes.len())
        .ok_or_else(|| shape_err("output slice shorter than item_size"))?;
    slot.copy_from_slice(bytes);
    Ok(())
}

/// Copies a 4-byte chunk into an array (short chunks zero-fill; callers guarantee lengths).
fn arr4(chunk: &[u8]) -> [u8; 4] {
    chunk.try_into().unwrap_or_default()
}

/// Copies an 8-byte chunk into an array (short chunks zero-fill; callers guarantee lengths).
fn arr8(chunk: &[u8]) -> [u8; 8] {
    chunk.try_into().unwrap_or_default()
}

/// Decodes native-endian `f32` elements from `bytes` into `out` (equal counts).
fn decode_f32s(bytes: &[u8], out: &mut [f32]) {
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *slot = f32::from_ne_bytes(arr4(chunk));
    }
}

/// Encodes native-endian `f32` elements from `src` into `bytes` (equal counts).
fn encode_f32s(src: &[f32], bytes: &mut [u8]) {
    for (slot, value) in bytes.chunks_exact_mut(4).zip(src.iter()) {
        slot.copy_from_slice(&value.to_ne_bytes());
    }
}

/// Decodes native-endian `f64` elements from `bytes` into `out` (equal counts).
fn decode_f64s(bytes: &[u8], out: &mut [f64]) {
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *slot = f64::from_ne_bytes(arr8(chunk));
    }
}

/// Encodes native-endian `f64` elements from `src` into `bytes` (equal counts).
fn encode_f64s(src: &[f64], bytes: &mut [u8]) {
    for (slot, value) in bytes.chunks_exact_mut(8).zip(src.iter()) {
        slot.copy_from_slice(&value.to_ne_bytes());
    }
}

/// Decodes native-endian `i32` elements from `bytes` into `out` (equal counts).
fn decode_i32s(bytes: &[u8], out: &mut [i32]) {
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *slot = i32::from_ne_bytes(arr4(chunk));
    }
}

/// Encodes native-endian `i32` elements from `src` into `bytes` (equal counts).
fn encode_i32s(src: &[i32], bytes: &mut [u8]) {
    for (slot, value) in bytes.chunks_exact_mut(4).zip(src.iter()) {
        slot.copy_from_slice(&value.to_ne_bytes());
    }
}

/// Decodes native-endian `i64` elements from `bytes` into `out` (equal counts).
fn decode_i64s(bytes: &[u8], out: &mut [i64]) {
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *slot = i64::from_ne_bytes(arr8(chunk));
    }
}

/// Encodes native-endian `i64` elements from `src` into `bytes` (equal counts).
fn encode_i64s(src: &[i64], bytes: &mut [u8]) {
    for (slot, value) in bytes.chunks_exact_mut(8).zip(src.iter()) {
        slot.copy_from_slice(&value.to_ne_bytes());
    }
}

/// Decodes one native-endian `f32` element.
fn dec_f32(bytes: &[u8]) -> f32 {
    f32::from_ne_bytes(arr4(bytes))
}

/// Decodes one native-endian `f64` element.
fn dec_f64(bytes: &[u8]) -> f64 {
    f64::from_ne_bytes(arr8(bytes))
}

/// Decodes one native-endian `i32` element.
fn dec_i32(bytes: &[u8]) -> i32 {
    i32::from_ne_bytes(arr4(bytes))
}

/// Decodes one native-endian `i64` element.
fn dec_i64(bytes: &[u8]) -> i64 {
    i64::from_ne_bytes(arr8(bytes))
}

/// Decodes one `IntervalF64` element from native-endian `(lo, hi)` bytes.
fn dec_interval(bytes: &[u8]) -> Result<IntervalF64, IterError> {
    let lo = dec_f64(bytes.get(..8).unwrap_or(&[]));
    let hi = dec_f64(bytes.get(8..16).unwrap_or(&[]));
    Ok(IntervalF64::from_raw_bounds(lo, hi)?)
}

/// Encodes one `IntervalF64` element as native-endian `(lo, hi)` bytes.
fn enc_interval(out: &mut [u8], value: IntervalF64) -> Result<(), IterError> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.lo().to_ne_bytes());
    bytes[8..].copy_from_slice(&value.hi().to_ne_bytes());
    write_elem(out, &bytes)
}

/// Decodes one `DD128` element from native-endian `(hi, lo)` bytes.
fn dec_dd128(bytes: &[u8]) -> DD128 {
    let hi = dec_f64(bytes.get(..8).unwrap_or(&[]));
    let lo = dec_f64(bytes.get(8..16).unwrap_or(&[]));
    DD128::from_raw_pair(hi, lo)
}

/// Encodes one `DD128` element as native-endian `(hi, lo)` bytes.
fn enc_dd128(out: &mut [u8], value: DD128) -> Result<(), IterError> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.hi().to_ne_bytes());
    bytes[8..].copy_from_slice(&value.lo().to_ne_bytes());
    write_elem(out, &bytes)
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

/// Floor square root of a `u64` magnitude (bit-by-bit, exact).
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

/// Integer floor square root matching the scalar reference (non-positive yields 0).
fn sqrt_i32(value: i32) -> i32 {
    match u32::try_from(value) {
        Ok(mag) if mag > 0 => i32::try_from(isqrt_u64(u64::from(mag))).unwrap_or(0),
        _ => 0,
    }
}

/// Integer floor square root matching the scalar reference (non-positive yields 0).
fn sqrt_i64(value: i64) -> i64 {
    match u64::try_from(value) {
        Ok(mag) if mag > 0 => i64::try_from(isqrt_u64(mag)).unwrap_or(0),
        _ => 0,
    }
}

/// Returns `true` for the low-precision float kinds routed through `f32` scratch.
const fn is_lowprec(kind: ScalarKind) -> bool {
    matches!(
        kind,
        ScalarKind::Float16 | ScalarKind::BFloat16 | ScalarKind::Fp8E4M3Fn | ScalarKind::Fp8E5M2
    )
}

/// Returns `true` when the unary operation supports `kind`.
const fn unary_supports(op: SimdUnaryOp, kind: ScalarKind) -> bool {
    match op {
        SimdUnaryOp::Neg | SimdUnaryOp::Abs | SimdUnaryOp::Sqrt => matches!(
            kind,
            ScalarKind::Float32
                | ScalarKind::Float64
                | ScalarKind::Int32
                | ScalarKind::Int64
                | ScalarKind::Float16
                | ScalarKind::BFloat16
                | ScalarKind::Fp8E4M3Fn
                | ScalarKind::Fp8E5M2
                | ScalarKind::IntervalF64
                | ScalarKind::DoubleDouble128
        ),
        SimdUnaryOp::Exp | SimdUnaryOp::Log | SimdUnaryOp::Sin | SimdUnaryOp::Cos => matches!(
            kind,
            ScalarKind::Float32
                | ScalarKind::Float64
                | ScalarKind::Float16
                | ScalarKind::BFloat16
                | ScalarKind::Fp8E4M3Fn
                | ScalarKind::Fp8E5M2
                | ScalarKind::IntervalF64
                | ScalarKind::DoubleDouble128
        ),
        _ => matches!(
            kind,
            ScalarKind::Float32
                | ScalarKind::Float64
                | ScalarKind::Float16
                | ScalarKind::BFloat16
                | ScalarKind::Fp8E4M3Fn
                | ScalarKind::Fp8E5M2
        ),
    }
}

/// Returns `true` when the binary operation supports `kind`.
const fn binary_supports(op: SimdBinaryOp, kind: ScalarKind) -> bool {
    match op {
        SimdBinaryOp::Add
        | SimdBinaryOp::Sub
        | SimdBinaryOp::Mul
        | SimdBinaryOp::Div
        | SimdBinaryOp::Min
        | SimdBinaryOp::Max => matches!(
            kind,
            ScalarKind::Float32
                | ScalarKind::Float64
                | ScalarKind::Int32
                | ScalarKind::Int64
                | ScalarKind::Float16
                | ScalarKind::BFloat16
                | ScalarKind::Fp8E4M3Fn
                | ScalarKind::Fp8E5M2
                | ScalarKind::IntervalF64
                | ScalarKind::DoubleDouble128
        ),
        _ => matches!(
            kind,
            ScalarKind::Float32
                | ScalarKind::Float64
                | ScalarKind::Float16
                | ScalarKind::BFloat16
                | ScalarKind::Fp8E4M3Fn
                | ScalarKind::Fp8E5M2
        ),
    }
}

/// Returns `true` when the reduction operation supports `kind` (mirrors the scalar reference).
const fn reduce_supports(kind: ScalarKind) -> bool {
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

/// Scalar `f32` kernel for unary operations without a tier-dispatched slice API.
fn scalar_unary_f32(op: SimdUnaryOp) -> Option<fn(f32) -> f32> {
    Some(match op {
        SimdUnaryOp::Cbrt => transcendental::cbrt_f32,
        SimdUnaryOp::Expm1 => transcendental::expm1_f32,
        SimdUnaryOp::Exp2 => transcendental::exp2_f32,
        SimdUnaryOp::Log1p => transcendental::log1p_f32,
        SimdUnaryOp::Log2 => transcendental::log2_f32,
        SimdUnaryOp::Log10 => transcendental::log10_f32,
        SimdUnaryOp::Tan => transcendental::tan_f32,
        SimdUnaryOp::Asin => transcendental::asin_f32,
        SimdUnaryOp::Acos => transcendental::acos_f32,
        SimdUnaryOp::Atan => transcendental::atan_f32,
        SimdUnaryOp::Sinh => transcendental::sinh_f32,
        SimdUnaryOp::Cosh => transcendental::cosh_f32,
        SimdUnaryOp::Tanh => transcendental::tanh_f32,
        SimdUnaryOp::Asinh => transcendental::asinh_f32,
        SimdUnaryOp::Acosh => transcendental::acosh_f32,
        SimdUnaryOp::Atanh => transcendental::atanh_f32,
        SimdUnaryOp::RoundRne => transcendental::round_rne_f32,
        SimdUnaryOp::Floor => transcendental::floor_f32,
        SimdUnaryOp::Ceil => transcendental::ceil_f32,
        SimdUnaryOp::Trunc => transcendental::trunc_f32,
        SimdUnaryOp::Erf => special::erf_f32,
        SimdUnaryOp::Erfc => special::erfc_f32,
        SimdUnaryOp::Gamma => special::gamma_f32,
        SimdUnaryOp::Lgamma => special::lgamma_f32,
        SimdUnaryOp::Digamma => special::digamma_f32,
        SimdUnaryOp::J0 => special::j0_f32,
        SimdUnaryOp::J1 => special::j1_f32,
        SimdUnaryOp::Y0 => special::y0_f32,
        SimdUnaryOp::Y1 => special::y1_f32,
        SimdUnaryOp::Expit => special::expit_f32,
        _ => return None,
    })
}

/// Scalar `f64` kernel for unary operations without a tier-dispatched slice API.
fn scalar_unary_f64(op: SimdUnaryOp) -> Option<fn(f64) -> f64> {
    Some(match op {
        SimdUnaryOp::Cbrt => transcendental::cbrt_f64,
        SimdUnaryOp::Expm1 => transcendental::expm1_f64,
        SimdUnaryOp::Exp2 => transcendental::exp2_f64,
        SimdUnaryOp::Log1p => transcendental::log1p_f64,
        SimdUnaryOp::Log2 => transcendental::log2_f64,
        SimdUnaryOp::Log10 => transcendental::log10_f64,
        SimdUnaryOp::Tan => transcendental::tan_f64,
        SimdUnaryOp::Asin => transcendental::asin_f64,
        SimdUnaryOp::Acos => transcendental::acos_f64,
        SimdUnaryOp::Atan => transcendental::atan_f64,
        SimdUnaryOp::Sinh => transcendental::sinh_f64,
        SimdUnaryOp::Cosh => transcendental::cosh_f64,
        SimdUnaryOp::Tanh => transcendental::tanh_f64,
        SimdUnaryOp::Asinh => transcendental::asinh_f64,
        SimdUnaryOp::Acosh => transcendental::acosh_f64,
        SimdUnaryOp::Atanh => transcendental::atanh_f64,
        SimdUnaryOp::RoundRne => transcendental::round_rne_f64,
        SimdUnaryOp::Floor => transcendental::floor_f64,
        SimdUnaryOp::Ceil => transcendental::ceil_f64,
        SimdUnaryOp::Trunc => transcendental::trunc_f64,
        SimdUnaryOp::Erf => special::erf_f64,
        SimdUnaryOp::Erfc => special::erfc_f64,
        SimdUnaryOp::Gamma => special::gamma_f64,
        SimdUnaryOp::Lgamma => special::lgamma_f64,
        SimdUnaryOp::Digamma => special::digamma_f64,
        SimdUnaryOp::J0 => special::j0_f64,
        SimdUnaryOp::J1 => special::j1_f64,
        SimdUnaryOp::Y0 => special::y0_f64,
        SimdUnaryOp::Y1 => special::y1_f64,
        SimdUnaryOp::Expit => special::expit_f64,
        _ => return None,
    })
}

/// Applies a unary operation to typed `f32` slices (equal lengths).
fn unary_f32(op: SimdUnaryOp, src: &[f32], dst: &mut [f32]) -> Result<(), IterError> {
    match op {
        SimdUnaryOp::Neg => map_simd(&dispatch::neg_f32_slice(src, dst)),
        SimdUnaryOp::Abs => map_simd(&dispatch::abs_f32_slice(src, dst)),
        SimdUnaryOp::Sqrt => map_simd(&dispatch::sqrt_f32_slice(src, dst)),
        SimdUnaryOp::Exp => map_simd(&dispatch::exp_f32_slice(src, dst)),
        SimdUnaryOp::Sin => map_simd(&dispatch::sin_f32_slice(src, dst)),
        SimdUnaryOp::Cos => map_simd(&dispatch::cos_f32_slice(src, dst)),
        SimdUnaryOp::Log => map_simd(&dispatch::log_f32_slice(src, dst)),
        _ => {
            let f = scalar_unary_f32(op)
                .ok_or_else(|| unsupported_kind(unary_op_name(op), ScalarKind::Float32))?;
            for (out, value) in dst.iter_mut().zip(src.iter()) {
                *out = f(*value);
            }
            Ok(())
        }
    }
}

/// Applies a unary operation to typed `f64` slices (equal lengths).
fn unary_f64(op: SimdUnaryOp, src: &[f64], dst: &mut [f64]) -> Result<(), IterError> {
    match op {
        SimdUnaryOp::Neg => map_simd(&dispatch::neg_f64_slice(src, dst)),
        SimdUnaryOp::Abs => map_simd(&dispatch::abs_f64_slice(src, dst)),
        SimdUnaryOp::Sqrt => map_simd(&dispatch::sqrt_f64_slice(src, dst)),
        SimdUnaryOp::Exp => map_simd(&dispatch::exp_f64_slice(src, dst)),
        SimdUnaryOp::Sin => map_simd(&dispatch::sin_f64_slice(src, dst)),
        SimdUnaryOp::Cos => map_simd(&dispatch::cos_f64_slice(src, dst)),
        SimdUnaryOp::Log => map_simd(&dispatch::log_f64_slice(src, dst)),
        _ => {
            let f = scalar_unary_f64(op)
                .ok_or_else(|| unsupported_kind(unary_op_name(op), ScalarKind::Float64))?;
            for (out, value) in dst.iter_mut().zip(src.iter()) {
                *out = f(*value);
            }
            Ok(())
        }
    }
}

/// Unpacks low-precision bytes into `f32` values (`out.len()` must be `<= 1024`).
fn unpack_lowprec(kind: ScalarKind, bytes: &[u8], out: &mut [f32]) -> Result<(), SimdError> {
    match kind {
        ScalarKind::Float16 | ScalarKind::BFloat16 => {
            let mut bits = [0u16; TILE_ELEMS];
            let count = out.len().min(TILE_ELEMS);
            for (slot, chunk) in bits[..count].iter_mut().zip(bytes.chunks_exact(2)) {
                *slot = u16::from_ne_bytes([chunk[0], chunk[1]]);
            }
            if kind == ScalarKind::Float16 {
                float_batch::f16_to_f32_slice(&bits[..count], &mut out[..count])
            } else {
                float_batch::bf16_to_f32_slice(&bits[..count], &mut out[..count])
            }
        }
        ScalarKind::Fp8E4M3Fn => float_batch::fp8_e4m3fn_to_f32_slice(bytes, out),
        ScalarKind::Fp8E5M2 => float_batch::fp8_e5m2_to_f32_slice(bytes, out),
        _ => Err(SimdError::InvalidFloatFormatParam {
            reason: "kind is not a low-precision float kind",
        }),
    }
}

/// Packs `f32` values into low-precision bytes (exact RNE; `src.len()` must be `<= 1024`).
fn pack_lowprec(kind: ScalarKind, src: &[f32], dst: &mut [u8]) -> Result<(), SimdError> {
    match kind {
        ScalarKind::Float16 | ScalarKind::BFloat16 => {
            let mut bits = [0u16; TILE_ELEMS];
            let count = src.len().min(TILE_ELEMS);
            if kind == ScalarKind::Float16 {
                float_batch::f32_to_f16_slice(&src[..count], &mut bits[..count])?;
            } else {
                float_batch::f32_to_bf16_slice(&src[..count], &mut bits[..count])?;
            }
            for (slot, value) in dst.chunks_exact_mut(2).zip(bits[..count].iter()) {
                slot.copy_from_slice(&value.to_ne_bytes());
            }
            Ok(())
        }
        ScalarKind::Fp8E4M3Fn => {
            let mut bytes = [0u8; TILE_ELEMS];
            let count = src.len().min(TILE_ELEMS);
            float_batch::f32_to_fp8_e4m3fn_slice(&src[..count], &mut bytes[..count])?;
            dst[..count].copy_from_slice(&bytes[..count]);
            Ok(())
        }
        ScalarKind::Fp8E5M2 => {
            let mut bytes = [0u8; TILE_ELEMS];
            let count = src.len().min(TILE_ELEMS);
            float_batch::f32_to_fp8_e5m2_slice(&src[..count], &mut bytes[..count])?;
            dst[..count].copy_from_slice(&bytes[..count]);
            Ok(())
        }
        _ => Err(SimdError::InvalidFloatFormatParam {
            reason: "kind is not a low-precision float kind",
        }),
    }
}

/// Unpacks a single low-precision element to `f32`.
fn unpack_one_lowprec(kind: ScalarKind, elem: &[u8]) -> Result<f32, IterError> {
    let mut out = [0.0f32; 1];
    unpack_lowprec(kind, elem, &mut out)
        .map_err(|_| shape_err("low-precision splat element could not be unpacked"))?;
    Ok(out[0])
}

/// Applies a unary operation over low-precision bytes in 1024-element tiles.
fn unary_lowprec(
    op: SimdUnaryOp,
    kind: ScalarKind,
    src: &[u8],
    dst: &mut [u8],
    len: usize,
    item_size: usize,
) -> Result<(), IterError> {
    let mut scratch_in = [0.0f32; TILE_ELEMS];
    let mut scratch_out = [0.0f32; TILE_ELEMS];
    let mut done = 0usize;
    while done < len {
        let count = (len - done).min(TILE_ELEMS);
        let byte_start = done * item_size;
        let byte_end = (done + count) * item_size;
        let src_chunk = src
            .get(byte_start..byte_end)
            .ok_or_else(|| shape_err("source slice shorter than len * item_size"))?;
        unpack_lowprec(kind, src_chunk, &mut scratch_in[..count])
            .map_err(|_| shape_err("low-precision unpack failed in SIMD kernel"))?;
        unary_f32(op, &scratch_in[..count], &mut scratch_out[..count])?;
        let dst_chunk = dst
            .get_mut(byte_start..byte_end)
            .ok_or_else(|| shape_err("destination slice shorter than len * item_size"))?;
        pack_lowprec(kind, &scratch_out[..count], dst_chunk)
            .map_err(|_| shape_err("low-precision pack failed in SIMD kernel"))?;
        done += count;
    }
    Ok(())
}

/// Applies a unary operation to `IntervalF64` bytes via `bopix-verified`.
fn unary_interval(op: SimdUnaryOp, src: &[u8], dst: &mut [u8]) -> Result<(), IterError> {
    let op_name = unary_op_name(op);
    for (s, d) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
        let value = dec_interval(s)?;
        let out = match op {
            SimdUnaryOp::Neg => value.neg(),
            SimdUnaryOp::Abs => value.abs(),
            SimdUnaryOp::Sqrt => value.sqrt_tight(),
            SimdUnaryOp::Exp => value.exp(),
            SimdUnaryOp::Log => value.log_tight(),
            SimdUnaryOp::Sin => value.sin(),
            SimdUnaryOp::Cos => value.cos(),
            _ => return Err(unsupported_kind(op_name, ScalarKind::IntervalF64)),
        };
        enc_interval(d, out)?;
    }
    Ok(())
}

/// Applies a unary operation to `DD128` bytes via `bopix-verified`.
fn unary_dd128(op: SimdUnaryOp, src: &[u8], dst: &mut [u8]) -> Result<(), IterError> {
    let op_name = unary_op_name(op);
    for (s, d) in src.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
        let value = dec_dd128(s);
        let out = match op {
            SimdUnaryOp::Neg => value.neg(),
            SimdUnaryOp::Abs => value.abs(),
            SimdUnaryOp::Sqrt => value.sqrt(),
            SimdUnaryOp::Exp => value.exp(),
            SimdUnaryOp::Log => value.log(),
            SimdUnaryOp::Sin => value.sin(),
            SimdUnaryOp::Cos => value.cos(),
            _ => return Err(unsupported_kind(op_name, ScalarKind::DoubleDouble128)),
        };
        enc_dd128(d, out)?;
    }
    Ok(())
}

impl UnaryKernel for SimdUnaryKernel {
    fn op_name(&self) -> &'static str {
        unary_op_name(self.0)
    }

    fn supports(&self, dtype: &DType) -> bool {
        unary_supports(self.0, dtype.scalar_kind())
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
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let src_slice = validated(
            src,
            len,
            item_size,
            "source slice shorter than len * item_size",
        )?;
        let dst_slice = validated_mut(
            dst,
            len,
            item_size,
            "destination slice shorter than len * item_size",
        )?;
        match kind {
            ScalarKind::Float32 => {
                let mut scratch_in = [0.0f32; TILE_ELEMS];
                let mut scratch_out = [0.0f32; TILE_ELEMS];
                for (src_chunk, dst_chunk) in src_slice
                    .chunks(TILE_ELEMS * 4)
                    .zip(dst_slice.chunks_mut(TILE_ELEMS * 4))
                {
                    let count = src_chunk.len() / 4;
                    decode_f32s(src_chunk, &mut scratch_in[..count]);
                    unary_f32(self.0, &scratch_in[..count], &mut scratch_out[..count])?;
                    encode_f32s(&scratch_out[..count], dst_chunk);
                }
                Ok(())
            }
            ScalarKind::Float64 => {
                let mut scratch_in = [0.0f64; TILE_ELEMS];
                let mut scratch_out = [0.0f64; TILE_ELEMS];
                for (src_chunk, dst_chunk) in src_slice
                    .chunks(TILE_ELEMS * 8)
                    .zip(dst_slice.chunks_mut(TILE_ELEMS * 8))
                {
                    let count = src_chunk.len() / 8;
                    decode_f64s(src_chunk, &mut scratch_in[..count]);
                    unary_f64(self.0, &scratch_in[..count], &mut scratch_out[..count])?;
                    encode_f64s(&scratch_out[..count], dst_chunk);
                }
                Ok(())
            }
            ScalarKind::Int32 => {
                for (dst_chunk, src_chunk) in
                    dst_slice.chunks_exact_mut(4).zip(src_slice.chunks_exact(4))
                {
                    let value = dec_i32(src_chunk);
                    let out = match self.0 {
                        SimdUnaryOp::Neg => value.wrapping_neg(),
                        SimdUnaryOp::Abs => value.wrapping_abs(),
                        SimdUnaryOp::Sqrt => sqrt_i32(value),
                        _ => return Err(unsupported_kind(self.op_name(), kind)),
                    };
                    dst_chunk.copy_from_slice(&out.to_ne_bytes());
                }
                Ok(())
            }
            ScalarKind::Int64 => {
                for (dst_chunk, src_chunk) in
                    dst_slice.chunks_exact_mut(8).zip(src_slice.chunks_exact(8))
                {
                    let value = dec_i64(src_chunk);
                    let out = match self.0 {
                        SimdUnaryOp::Neg => value.wrapping_neg(),
                        SimdUnaryOp::Abs => value.wrapping_abs(),
                        SimdUnaryOp::Sqrt => sqrt_i64(value),
                        _ => return Err(unsupported_kind(self.op_name(), kind)),
                    };
                    dst_chunk.copy_from_slice(&out.to_ne_bytes());
                }
                Ok(())
            }
            ScalarKind::IntervalF64 => unary_interval(self.0, src_slice, dst_slice),
            ScalarKind::DoubleDouble128 => unary_dd128(self.0, src_slice, dst_slice),
            _ if is_lowprec(kind) => {
                unary_lowprec(self.0, kind, src_slice, dst_slice, len, item_size)
            }
            _ => Err(unsupported(self.op_name(), dtype)),
        }
    }
}

/// Scalar `f32` kernel for binary operations without a tier-dispatched slice API.
fn scalar_binary_f32(op: SimdBinaryOp) -> Option<fn(f32, f32) -> f32> {
    Some(match op {
        SimdBinaryOp::Pow => transcendental::pow_f32,
        SimdBinaryOp::Hypot => transcendental::hypot_f32,
        SimdBinaryOp::Atan2 => transcendental::atan2_f32,
        SimdBinaryOp::Beta => special::beta_f32,
        SimdBinaryOp::Betaln => special::betaln_f32,
        _ => return None,
    })
}

/// Scalar `f64` kernel for binary operations without a tier-dispatched slice API.
fn scalar_binary_f64(op: SimdBinaryOp) -> Option<fn(f64, f64) -> f64> {
    Some(match op {
        SimdBinaryOp::Pow => transcendental::pow_f64,
        SimdBinaryOp::Hypot => transcendental::hypot_f64,
        SimdBinaryOp::Atan2 => transcendental::atan2_f64,
        SimdBinaryOp::Beta => special::beta_f64,
        SimdBinaryOp::Betaln => special::betaln_f64,
        _ => return None,
    })
}

/// Applies a binary operation to typed `f32` slices (equal lengths).
fn binary_f32(
    op: SimdBinaryOp,
    lhs: &[f32],
    rhs: &[f32],
    dst: &mut [f32],
) -> Result<(), IterError> {
    match op {
        SimdBinaryOp::Add => map_simd(&dispatch::add_f32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Sub => map_simd(&dispatch::sub_f32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Mul => map_simd(&dispatch::mul_f32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Div => map_simd(&dispatch::div_f32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Min => map_simd(&dispatch::min_f32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Max => map_simd(&dispatch::max_f32_slice(lhs, rhs, dst)),
        _ => {
            let f = scalar_binary_f32(op)
                .ok_or_else(|| unsupported_kind(binary_op_name(op), ScalarKind::Float32))?;
            for ((out, a), b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
                *out = f(*a, *b);
            }
            Ok(())
        }
    }
}

/// Applies a binary operation to typed `f64` slices (equal lengths).
fn binary_f64(
    op: SimdBinaryOp,
    lhs: &[f64],
    rhs: &[f64],
    dst: &mut [f64],
) -> Result<(), IterError> {
    match op {
        SimdBinaryOp::Add => map_simd(&dispatch::add_f64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Sub => map_simd(&dispatch::sub_f64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Mul => map_simd(&dispatch::mul_f64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Div => map_simd(&dispatch::div_f64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Min => map_simd(&dispatch::min_f64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Max => map_simd(&dispatch::max_f64_slice(lhs, rhs, dst)),
        _ => {
            let f = scalar_binary_f64(op)
                .ok_or_else(|| unsupported_kind(binary_op_name(op), ScalarKind::Float64))?;
            for ((out, a), b) in dst.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
                *out = f(*a, *b);
            }
            Ok(())
        }
    }
}

/// Applies an integer binary operation to typed `i32` slices (equal lengths).
fn binary_i32(
    op: SimdBinaryOp,
    lhs: &[i32],
    rhs: &[i32],
    dst: &mut [i32],
) -> Result<(), IterError> {
    match op {
        SimdBinaryOp::Add => map_simd(&dispatch::add_i32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Sub => map_simd(&dispatch::sub_i32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Mul => map_simd(&dispatch::mul_i32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Div => map_simd(&dispatch::div_i32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Min => map_simd(&dispatch::min_i32_slice(lhs, rhs, dst)),
        SimdBinaryOp::Max => map_simd(&dispatch::max_i32_slice(lhs, rhs, dst)),
        _ => Err(unsupported_kind(binary_op_name(op), ScalarKind::Int32)),
    }
}

/// Applies an integer binary operation to typed `i64` slices (equal lengths).
fn binary_i64(
    op: SimdBinaryOp,
    lhs: &[i64],
    rhs: &[i64],
    dst: &mut [i64],
) -> Result<(), IterError> {
    match op {
        SimdBinaryOp::Add => map_simd(&dispatch::add_i64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Sub => map_simd(&dispatch::sub_i64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Mul => map_simd(&dispatch::mul_i64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Div => map_simd(&dispatch::div_i64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Min => map_simd(&dispatch::min_i64_slice(lhs, rhs, dst)),
        SimdBinaryOp::Max => map_simd(&dispatch::max_i64_slice(lhs, rhs, dst)),
        _ => Err(unsupported_kind(binary_op_name(op), ScalarKind::Int64)),
    }
}

/// Combines two intervals with a binary operation (IEEE 1788 endpoint semantics).
fn interval_binary_op(
    op: SimdBinaryOp,
    a: IntervalF64,
    b: IntervalF64,
) -> Result<IntervalF64, IterError> {
    let value = match op {
        SimdBinaryOp::Add => a.add(b),
        SimdBinaryOp::Sub => a.sub(b),
        SimdBinaryOp::Mul => a.mul(b),
        SimdBinaryOp::Div => a.div_hull(b),
        SimdBinaryOp::Min => {
            if a.is_empty() || b.is_empty() {
                IntervalF64::EMPTY
            } else {
                IntervalF64::new(min_f64(a.lo(), b.lo()), min_f64(a.hi(), b.hi()))?
            }
        }
        SimdBinaryOp::Max => {
            if a.is_empty() || b.is_empty() {
                IntervalF64::EMPTY
            } else {
                IntervalF64::new(max_f64(a.lo(), b.lo()), max_f64(a.hi(), b.hi()))?
            }
        }
        _ => {
            return Err(unsupported_kind(
                binary_op_name(op),
                ScalarKind::IntervalF64,
            ));
        }
    };
    Ok(value)
}

/// Combines two `DD128` values with a binary operation via `bopix-verified`.
fn dd128_binary_op(op: SimdBinaryOp, a: DD128, b: DD128) -> Result<DD128, IterError> {
    let value = match op {
        SimdBinaryOp::Add => a.add(b),
        SimdBinaryOp::Sub => a.sub(b),
        SimdBinaryOp::Mul => a.mul(b),
        SimdBinaryOp::Div => a.div(b),
        SimdBinaryOp::Min => match a.partial_cmp_total(b) {
            core::cmp::Ordering::Greater => b,
            _ => a,
        },
        SimdBinaryOp::Max => match a.partial_cmp_total(b) {
            core::cmp::Ordering::Less => b,
            _ => a,
        },
        _ => {
            return Err(unsupported_kind(
                binary_op_name(op),
                ScalarKind::DoubleDouble128,
            ));
        }
    };
    Ok(value)
}

/// Applies a binary operation over low-precision bytes in 1024-element tiles.
fn binary_lowprec(
    op: SimdBinaryOp,
    kind: ScalarKind,
    lhs: &[u8],
    rhs: &[u8],
    dst: &mut [u8],
    len: usize,
    item_size: usize,
) -> Result<(), IterError> {
    let mut scratch_a = [0.0f32; TILE_ELEMS];
    let mut scratch_b = [0.0f32; TILE_ELEMS];
    let mut scratch_out = [0.0f32; TILE_ELEMS];
    let mut done = 0usize;
    while done < len {
        let count = (len - done).min(TILE_ELEMS);
        let byte_start = done * item_size;
        let byte_end = (done + count) * item_size;
        let lhs_chunk = lhs
            .get(byte_start..byte_end)
            .ok_or_else(|| shape_err("lhs slice shorter than len * item_size"))?;
        let rhs_chunk = rhs
            .get(byte_start..byte_end)
            .ok_or_else(|| shape_err("rhs slice shorter than len * item_size"))?;
        unpack_lowprec(kind, lhs_chunk, &mut scratch_a[..count])
            .map_err(|_| shape_err("low-precision unpack failed in SIMD kernel"))?;
        unpack_lowprec(kind, rhs_chunk, &mut scratch_b[..count])
            .map_err(|_| shape_err("low-precision unpack failed in SIMD kernel"))?;
        binary_f32(
            op,
            &scratch_a[..count],
            &scratch_b[..count],
            &mut scratch_out[..count],
        )?;
        let dst_chunk = dst
            .get_mut(byte_start..byte_end)
            .ok_or_else(|| shape_err("destination slice shorter than len * item_size"))?;
        pack_lowprec(kind, &scratch_out[..count], dst_chunk)
            .map_err(|_| shape_err("low-precision pack failed in SIMD kernel"))?;
        done += count;
    }
    Ok(())
}

/// Applies a contiguous binary operation on validated byte slices.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn binary_bytes(
    op: SimdBinaryOp,
    kind: ScalarKind,
    lhs: &[u8],
    rhs: &[u8],
    dst: &mut [u8],
    len: usize,
    item_size: usize,
    dtype: &DType,
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => {
            let mut scratch_a = [0.0f32; TILE_ELEMS];
            let mut scratch_b = [0.0f32; TILE_ELEMS];
            let mut scratch_out = [0.0f32; TILE_ELEMS];
            for ((lhs_chunk, rhs_chunk), dst_chunk) in lhs
                .chunks(TILE_ELEMS * 4)
                .zip(rhs.chunks(TILE_ELEMS * 4))
                .zip(dst.chunks_mut(TILE_ELEMS * 4))
            {
                let count = lhs_chunk.len() / 4;
                decode_f32s(lhs_chunk, &mut scratch_a[..count]);
                decode_f32s(rhs_chunk, &mut scratch_b[..count]);
                binary_f32(
                    op,
                    &scratch_a[..count],
                    &scratch_b[..count],
                    &mut scratch_out[..count],
                )?;
                encode_f32s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::Float64 => {
            let mut scratch_a = [0.0f64; TILE_ELEMS];
            let mut scratch_b = [0.0f64; TILE_ELEMS];
            let mut scratch_out = [0.0f64; TILE_ELEMS];
            for ((lhs_chunk, rhs_chunk), dst_chunk) in lhs
                .chunks(TILE_ELEMS * 8)
                .zip(rhs.chunks(TILE_ELEMS * 8))
                .zip(dst.chunks_mut(TILE_ELEMS * 8))
            {
                let count = lhs_chunk.len() / 8;
                decode_f64s(lhs_chunk, &mut scratch_a[..count]);
                decode_f64s(rhs_chunk, &mut scratch_b[..count]);
                binary_f64(
                    op,
                    &scratch_a[..count],
                    &scratch_b[..count],
                    &mut scratch_out[..count],
                )?;
                encode_f64s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::Int32 => {
            let mut scratch_a = [0i32; TILE_ELEMS];
            let mut scratch_b = [0i32; TILE_ELEMS];
            let mut scratch_out = [0i32; TILE_ELEMS];
            for ((lhs_chunk, rhs_chunk), dst_chunk) in lhs
                .chunks(TILE_ELEMS * 4)
                .zip(rhs.chunks(TILE_ELEMS * 4))
                .zip(dst.chunks_mut(TILE_ELEMS * 4))
            {
                let count = lhs_chunk.len() / 4;
                decode_i32s(lhs_chunk, &mut scratch_a[..count]);
                decode_i32s(rhs_chunk, &mut scratch_b[..count]);
                binary_i32(
                    op,
                    &scratch_a[..count],
                    &scratch_b[..count],
                    &mut scratch_out[..count],
                )?;
                encode_i32s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::Int64 => {
            let mut scratch_a = [0i64; TILE_ELEMS];
            let mut scratch_b = [0i64; TILE_ELEMS];
            let mut scratch_out = [0i64; TILE_ELEMS];
            for ((lhs_chunk, rhs_chunk), dst_chunk) in lhs
                .chunks(TILE_ELEMS * 8)
                .zip(rhs.chunks(TILE_ELEMS * 8))
                .zip(dst.chunks_mut(TILE_ELEMS * 8))
            {
                let count = lhs_chunk.len() / 8;
                decode_i64s(lhs_chunk, &mut scratch_a[..count]);
                decode_i64s(rhs_chunk, &mut scratch_b[..count]);
                binary_i64(
                    op,
                    &scratch_a[..count],
                    &scratch_b[..count],
                    &mut scratch_out[..count],
                )?;
                encode_i64s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::IntervalF64 => {
            for ((a, b), out) in lhs
                .chunks_exact(16)
                .zip(rhs.chunks_exact(16))
                .zip(dst.chunks_exact_mut(16))
            {
                let value = interval_binary_op(op, dec_interval(a)?, dec_interval(b)?)?;
                enc_interval(out, value)?;
            }
            Ok(())
        }
        ScalarKind::DoubleDouble128 => {
            for ((a, b), out) in lhs
                .chunks_exact(16)
                .zip(rhs.chunks_exact(16))
                .zip(dst.chunks_exact_mut(16))
            {
                let value = dd128_binary_op(op, dec_dd128(a), dec_dd128(b))?;
                enc_dd128(out, value)?;
            }
            Ok(())
        }
        _ if is_lowprec(kind) => binary_lowprec(op, kind, lhs, rhs, dst, len, item_size),
        _ => Err(unsupported(binary_op_name(op), dtype)),
    }
}

/// Applies a splat binary operation (one scalar operand) on validated byte slices.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn binary_splat_bytes(
    op: SimdBinaryOp,
    kind: ScalarKind,
    scalar_elem: &[u8],
    other: &[u8],
    dst: &mut [u8],
    len: usize,
    item_size: usize,
    scalar_is_lhs: bool,
    dtype: &DType,
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => {
            let scalar = dec_f32(scalar_elem);
            let mut scratch_a = [0.0f32; TILE_ELEMS];
            let mut scratch_b = [0.0f32; TILE_ELEMS];
            let mut scratch_out = [0.0f32; TILE_ELEMS];
            for (other_chunk, dst_chunk) in other
                .chunks(TILE_ELEMS * 4)
                .zip(dst.chunks_mut(TILE_ELEMS * 4))
            {
                let count = other_chunk.len() / 4;
                decode_f32s(other_chunk, &mut scratch_b[..count]);
                scratch_a[..count].fill(scalar);
                let (lhs_t, rhs_t) = if scalar_is_lhs {
                    (&scratch_a[..count], &scratch_b[..count])
                } else {
                    (&scratch_b[..count], &scratch_a[..count])
                };
                binary_f32(op, lhs_t, rhs_t, &mut scratch_out[..count])?;
                encode_f32s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::Float64 => {
            let scalar = dec_f64(scalar_elem);
            let mut scratch_a = [0.0f64; TILE_ELEMS];
            let mut scratch_b = [0.0f64; TILE_ELEMS];
            let mut scratch_out = [0.0f64; TILE_ELEMS];
            for (other_chunk, dst_chunk) in other
                .chunks(TILE_ELEMS * 8)
                .zip(dst.chunks_mut(TILE_ELEMS * 8))
            {
                let count = other_chunk.len() / 8;
                decode_f64s(other_chunk, &mut scratch_b[..count]);
                scratch_a[..count].fill(scalar);
                let (lhs_t, rhs_t) = if scalar_is_lhs {
                    (&scratch_a[..count], &scratch_b[..count])
                } else {
                    (&scratch_b[..count], &scratch_a[..count])
                };
                binary_f64(op, lhs_t, rhs_t, &mut scratch_out[..count])?;
                encode_f64s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::Int32 => {
            let scalar = dec_i32(scalar_elem);
            let mut scratch_a = [0i32; TILE_ELEMS];
            let mut scratch_b = [0i32; TILE_ELEMS];
            let mut scratch_out = [0i32; TILE_ELEMS];
            for (other_chunk, dst_chunk) in other
                .chunks(TILE_ELEMS * 4)
                .zip(dst.chunks_mut(TILE_ELEMS * 4))
            {
                let count = other_chunk.len() / 4;
                decode_i32s(other_chunk, &mut scratch_b[..count]);
                scratch_a[..count].fill(scalar);
                let (lhs_t, rhs_t) = if scalar_is_lhs {
                    (&scratch_a[..count], &scratch_b[..count])
                } else {
                    (&scratch_b[..count], &scratch_a[..count])
                };
                binary_i32(op, lhs_t, rhs_t, &mut scratch_out[..count])?;
                encode_i32s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::Int64 => {
            let scalar = dec_i64(scalar_elem);
            let mut scratch_a = [0i64; TILE_ELEMS];
            let mut scratch_b = [0i64; TILE_ELEMS];
            let mut scratch_out = [0i64; TILE_ELEMS];
            for (other_chunk, dst_chunk) in other
                .chunks(TILE_ELEMS * 8)
                .zip(dst.chunks_mut(TILE_ELEMS * 8))
            {
                let count = other_chunk.len() / 8;
                decode_i64s(other_chunk, &mut scratch_b[..count]);
                scratch_a[..count].fill(scalar);
                let (lhs_t, rhs_t) = if scalar_is_lhs {
                    (&scratch_a[..count], &scratch_b[..count])
                } else {
                    (&scratch_b[..count], &scratch_a[..count])
                };
                binary_i64(op, lhs_t, rhs_t, &mut scratch_out[..count])?;
                encode_i64s(&scratch_out[..count], dst_chunk);
            }
            Ok(())
        }
        ScalarKind::IntervalF64 => {
            let scalar = dec_interval(scalar_elem)?;
            for (other_chunk, out) in other.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                let other_value = dec_interval(other_chunk)?;
                let value = if scalar_is_lhs {
                    interval_binary_op(op, scalar, other_value)?
                } else {
                    interval_binary_op(op, other_value, scalar)?
                };
                enc_interval(out, value)?;
            }
            Ok(())
        }
        ScalarKind::DoubleDouble128 => {
            let scalar = dec_dd128(scalar_elem);
            for (other_chunk, out) in other.chunks_exact(16).zip(dst.chunks_exact_mut(16)) {
                let other_value = dec_dd128(other_chunk);
                let value = if scalar_is_lhs {
                    dd128_binary_op(op, scalar, other_value)?
                } else {
                    dd128_binary_op(op, other_value, scalar)?
                };
                enc_dd128(out, value)?;
            }
            Ok(())
        }
        _ if is_lowprec(kind) => {
            let scalar = unpack_one_lowprec(kind, scalar_elem)?;
            let mut scratch_a = [0.0f32; TILE_ELEMS];
            let mut scratch_b = [0.0f32; TILE_ELEMS];
            let mut scratch_out = [0.0f32; TILE_ELEMS];
            let mut done = 0usize;
            while done < len {
                let count = (len - done).min(TILE_ELEMS);
                let byte_start = done * item_size;
                let byte_end = (done + count) * item_size;
                let other_chunk = other
                    .get(byte_start..byte_end)
                    .ok_or_else(|| shape_err("operand slice shorter than len * item_size"))?;
                unpack_lowprec(kind, other_chunk, &mut scratch_b[..count])
                    .map_err(|_| shape_err("low-precision unpack failed in SIMD kernel"))?;
                scratch_a[..count].fill(scalar);
                let (lhs_t, rhs_t) = if scalar_is_lhs {
                    (&scratch_a[..count], &scratch_b[..count])
                } else {
                    (&scratch_b[..count], &scratch_a[..count])
                };
                binary_f32(op, lhs_t, rhs_t, &mut scratch_out[..count])?;
                let dst_chunk = dst
                    .get_mut(byte_start..byte_end)
                    .ok_or_else(|| shape_err("destination slice shorter than len * item_size"))?;
                pack_lowprec(kind, &scratch_out[..count], dst_chunk)
                    .map_err(|_| shape_err("low-precision pack failed in SIMD kernel"))?;
                done += count;
            }
            Ok(())
        }
        _ => Err(unsupported(binary_op_name(op), dtype)),
    }
}

impl BinaryKernel for SimdBinaryKernel {
    fn op_name(&self) -> &'static str {
        binary_op_name(self.0)
    }

    fn result_dtype(&self, lhs: &DType, rhs: &DType) -> Result<DType, IterError> {
        let promoted = promote_dtypes(lhs, rhs)?;
        if !binary_supports(self.0, promoted.scalar_kind()) {
            return Err(unsupported(self.op_name(), &promoted));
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
        if !binary_supports(self.0, kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let lhs_slice = validated(
            lhs,
            len,
            item_size,
            "lhs slice shorter than len * item_size",
        )?;
        let rhs_slice = validated(
            rhs,
            len,
            item_size,
            "rhs slice shorter than len * item_size",
        )?;
        let dst_slice = validated_mut(
            dst,
            len,
            item_size,
            "dst slice shorter than len * item_size",
        )?;
        binary_bytes(
            self.0, kind, lhs_slice, rhs_slice, dst_slice, len, item_size, dtype,
        )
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
        if !binary_supports(self.0, kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let scalar_elem = elem_bytes(
            lhs_scalar,
            item_size,
            "splat lhs scalar is shorter than item_size",
        )?;
        let rhs_slice = validated(
            rhs,
            len,
            item_size,
            "rhs slice shorter than len * item_size",
        )?;
        let dst_slice = validated_mut(
            dst,
            len,
            item_size,
            "dst slice shorter than len * item_size",
        )?;
        binary_splat_bytes(
            self.0,
            kind,
            scalar_elem,
            rhs_slice,
            dst_slice,
            len,
            item_size,
            true,
            dtype,
        )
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
        if !binary_supports(self.0, kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let scalar_elem = elem_bytes(
            rhs_scalar,
            item_size,
            "splat rhs scalar is shorter than item_size",
        )?;
        let lhs_slice = validated(
            lhs,
            len,
            item_size,
            "lhs slice shorter than len * item_size",
        )?;
        let dst_slice = validated_mut(
            dst,
            len,
            item_size,
            "dst slice shorter than len * item_size",
        )?;
        binary_splat_bytes(
            self.0,
            kind,
            scalar_elem,
            lhs_slice,
            dst_slice,
            len,
            item_size,
            false,
            dtype,
        )
    }
}

/// Combines two typed `f32` values under a reduction operation.
fn combine_f32_value(op: SimdReduceOp, a: f32, b: f32) -> f32 {
    match op {
        SimdReduceOp::Add => a + b,
        SimdReduceOp::Mul => a * b,
        SimdReduceOp::Min => min_f32(a, b),
        SimdReduceOp::Max => max_f32(a, b),
    }
}

/// Combines two typed `f64` values under a reduction operation.
fn combine_f64_value(op: SimdReduceOp, a: f64, b: f64) -> f64 {
    match op {
        SimdReduceOp::Add => a + b,
        SimdReduceOp::Mul => a * b,
        SimdReduceOp::Min => min_f64(a, b),
        SimdReduceOp::Max => max_f64(a, b),
    }
}

/// Combines two typed `i32` values under a reduction operation (wrapping arithmetic).
fn combine_i32_value(op: SimdReduceOp, a: i32, b: i32) -> i32 {
    match op {
        SimdReduceOp::Add => a.wrapping_add(b),
        SimdReduceOp::Mul => a.wrapping_mul(b),
        SimdReduceOp::Min => a.min(b),
        SimdReduceOp::Max => a.max(b),
    }
}

/// Combines two typed `i64` values under a reduction operation (wrapping arithmetic).
fn combine_i64_value(op: SimdReduceOp, a: i64, b: i64) -> i64 {
    match op {
        SimdReduceOp::Add => a.wrapping_add(b),
        SimdReduceOp::Mul => a.wrapping_mul(b),
        SimdReduceOp::Min => a.min(b),
        SimdReduceOp::Max => a.max(b),
    }
}

/// Combines one pair of elements under the reduction operation.
fn combine_elem(
    op: SimdReduceOp,
    kind: ScalarKind,
    acc: &[u8],
    elem: &[u8],
    out: &mut [u8],
) -> Result<(), IterError> {
    match kind {
        ScalarKind::Float32 => {
            let value = combine_f32_value(op, dec_f32(acc), dec_f32(elem));
            write_elem(out, &value.to_ne_bytes())
        }
        ScalarKind::Float64 => {
            let value = combine_f64_value(op, dec_f64(acc), dec_f64(elem));
            write_elem(out, &value.to_ne_bytes())
        }
        ScalarKind::Int32 => {
            let value = combine_i32_value(op, dec_i32(acc), dec_i32(elem));
            write_elem(out, &value.to_ne_bytes())
        }
        ScalarKind::Int64 => {
            let value = combine_i64_value(op, dec_i64(acc), dec_i64(elem));
            write_elem(out, &value.to_ne_bytes())
        }
        ScalarKind::IntervalF64 => {
            let value =
                interval_binary_op(op.to_binary(), dec_interval(acc)?, dec_interval(elem)?)?;
            enc_interval(out, value)
        }
        ScalarKind::DoubleDouble128 => {
            let value = dd128_binary_op(op.to_binary(), dec_dd128(acc), dec_dd128(elem))?;
            enc_dd128(out, value)
        }
        _ => Err(unsupported_kind(reduce_op_name(op), kind)),
    }
}

/// Seeded 8-lane pairwise tree over typed values (mirrors the scalar reference tree).
///
/// Precondition: `vals` is non-empty.
fn tree_typed<T: Copy, F: Fn(T, T) -> T>(vals: &[T], f: &F) -> T {
    if vals.len() == 1 {
        return vals[0];
    }
    if vals.len() <= 8 {
        let mut acc = vals[0];
        for &value in &vals[1..] {
            acc = f(acc, value);
        }
        return acc;
    }
    if vals.len() <= 128 {
        let mut acc = [
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
        ];
        for (idx, &value) in vals.iter().enumerate().skip(8) {
            let lane = idx & 7;
            acc[lane] = f(acc[lane], value);
        }
        let t0 = f(f(acc[0], acc[4]), f(acc[1], acc[5]));
        let t1 = f(f(acc[2], acc[6]), f(acc[3], acc[7]));
        return f(t0, t1);
    }
    let mid = vals.len() / 2;
    let (left, right) = vals.split_at(mid);
    f(tree_typed(left, f), tree_typed(right, f))
}

/// Fallible seeded-tree reduction for `DD128` values.
fn tree_dd128(vals: &[DD128], op: SimdBinaryOp) -> Result<DD128, IterError> {
    if vals.len() == 1 {
        return Ok(vals[0]);
    }
    if vals.len() <= 8 {
        let mut acc = vals[0];
        for &value in &vals[1..] {
            acc = dd128_binary_op(op, acc, value)?;
        }
        return Ok(acc);
    }
    if vals.len() <= 128 {
        let mut acc = [
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
        ];
        for (idx, &value) in vals.iter().enumerate().skip(8) {
            let lane = idx & 7;
            acc[lane] = dd128_binary_op(op, acc[lane], value)?;
        }
        let p0 = dd128_binary_op(op, acc[0], acc[4])?;
        let p1 = dd128_binary_op(op, acc[1], acc[5])?;
        let p2 = dd128_binary_op(op, acc[2], acc[6])?;
        let p3 = dd128_binary_op(op, acc[3], acc[7])?;
        let t0 = dd128_binary_op(op, p0, p1)?;
        let t1 = dd128_binary_op(op, p2, p3)?;
        return dd128_binary_op(op, t0, t1);
    }
    let mid = vals.len() / 2;
    let (left, right) = vals.split_at(mid);
    dd128_binary_op(op, tree_dd128(left, op)?, tree_dd128(right, op)?)
}

/// Fallible seeded-tree reduction for intervals.
fn tree_interval(vals: &[IntervalF64], op: SimdBinaryOp) -> Result<IntervalF64, IterError> {
    if vals.len() == 1 {
        return Ok(vals[0]);
    }
    if vals.len() <= 8 {
        let mut acc = vals[0];
        for &value in &vals[1..] {
            acc = interval_binary_op(op, acc, value)?;
        }
        return Ok(acc);
    }
    if vals.len() <= 128 {
        let mut acc = [
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
        ];
        for (idx, &value) in vals.iter().enumerate().skip(8) {
            let lane = idx & 7;
            acc[lane] = interval_binary_op(op, acc[lane], value)?;
        }
        let p0 = interval_binary_op(op, acc[0], acc[4])?;
        let p1 = interval_binary_op(op, acc[1], acc[5])?;
        let p2 = interval_binary_op(op, acc[2], acc[6])?;
        let p3 = interval_binary_op(op, acc[3], acc[7])?;
        let t0 = interval_binary_op(op, p0, p1)?;
        let t1 = interval_binary_op(op, p2, p3)?;
        return interval_binary_op(op, t0, t1);
    }
    let mid = vals.len() / 2;
    let (left, right) = vals.split_at(mid);
    interval_binary_op(op, tree_interval(left, op)?, tree_interval(right, op)?)
}

/// Encodes the reduction identity for `dtype` into `out` (validated by the caller).
fn encode_identity(op: SimdReduceOp, dtype: &DType, out: &mut [u8]) -> Result<(), IterError> {
    let kernel = SimdReduceKernel(op);
    let Some(value) = kernel.identity(dtype) else {
        return Err(IterError::NoReductionIdentity {
            op: kernel.op_name(),
            dtype: format!("{dtype}"),
        });
    };
    let item_size = item_size_of(dtype)?;
    let mut buffer = [0u8; 16];
    value.encode_ne(dtype.scalar_kind(), &mut buffer, OverflowPolicy::Wrap)?;
    write_elem(out, &buffer[..item_size])
}

/// Typed running-prefix scan with a single typed accumulator (fast path overriding the default).
fn scan_typed<const N: usize, T: Copy, D, E, F>(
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
    let Some((first_src, first_dst)) = pairs.next() else {
        return;
    };
    let mut raw = [0u8; N];
    raw.copy_from_slice(first_src);
    let mut acc = decode(raw);
    first_dst.copy_from_slice(first_src);
    for (src_chunk, dst_chunk) in pairs {
        raw.copy_from_slice(src_chunk);
        acc = f(acc, decode(raw));
        dst_chunk.copy_from_slice(&encode(acc));
    }
}

/// Canonical reduction block size matching `crate::arch::BASE` (`16 * 8` lanes).
const REDUCE_BASE: usize = crate::arch::BASE;

/// Recursive zero-allocation pairwise tree over native-endian `f32` bytes.
///
/// Splits at `len / 2` down to `REDUCE_BASE`-element leaves decoded into a single
/// caller-owned stack buffer. For `SimdReduceOp::Add`, leaves call
/// [`dispatch::sum_f32_canonical`] so the `[0.0; 8]` seed and all-`-0.0` sign match
/// `arch::scalar` bit-for-bit.
fn reduce_tree_f32(src: &[u8], len: usize, op: SimdReduceOp, buf: &mut [f32; REDUCE_BASE]) -> f32 {
    if len <= REDUCE_BASE {
        let leaf = &mut buf[..len];
        decode_f32s(src, leaf);
        return if op == SimdReduceOp::Add {
            dispatch::sum_f32_canonical(leaf)
        } else {
            tree_typed(leaf, &|a, b| combine_f32_value(op, a, b))
        };
    }
    let mid = len / 2;
    let (left, right) = src.split_at(mid * 4);
    combine_f32_value(
        op,
        reduce_tree_f32(left, mid, op, buf),
        reduce_tree_f32(right, len - mid, op, buf),
    )
}

/// Recursive zero-allocation pairwise tree over native-endian `f64` bytes.
///
/// Matches `arch::scalar::sum_f64_canonical` bit-for-bit for `SimdReduceOp::Add`
/// (including all-`-0.0` sign via the `[0.0; 8]` accumulator seed).
fn reduce_tree_f64(src: &[u8], len: usize, op: SimdReduceOp, buf: &mut [f64; REDUCE_BASE]) -> f64 {
    if len <= REDUCE_BASE {
        let leaf = &mut buf[..len];
        decode_f64s(src, leaf);
        return if op == SimdReduceOp::Add {
            dispatch::sum_f64_canonical(leaf)
        } else {
            tree_typed(leaf, &|a, b| combine_f64_value(op, a, b))
        };
    }
    let mid = len / 2;
    let (left, right) = src.split_at(mid * 8);
    combine_f64_value(
        op,
        reduce_tree_f64(left, mid, op, buf),
        reduce_tree_f64(right, len - mid, op, buf),
    )
}

/// Recursive zero-allocation pairwise tree over native-endian `i32` bytes.
fn reduce_tree_i32(src: &[u8], len: usize, op: SimdReduceOp, buf: &mut [i32; REDUCE_BASE]) -> i32 {
    if len <= REDUCE_BASE {
        let leaf = &mut buf[..len];
        decode_i32s(src, leaf);
        return tree_typed(leaf, &|a, b| combine_i32_value(op, a, b));
    }
    let mid = len / 2;
    let (left, right) = src.split_at(mid * 4);
    combine_i32_value(
        op,
        reduce_tree_i32(left, mid, op, buf),
        reduce_tree_i32(right, len - mid, op, buf),
    )
}

/// Recursive zero-allocation pairwise tree over native-endian `i64` bytes.
fn reduce_tree_i64(src: &[u8], len: usize, op: SimdReduceOp, buf: &mut [i64; REDUCE_BASE]) -> i64 {
    if len <= REDUCE_BASE {
        let leaf = &mut buf[..len];
        decode_i64s(src, leaf);
        return tree_typed(leaf, &|a, b| combine_i64_value(op, a, b));
    }
    let mid = len / 2;
    let (left, right) = src.split_at(mid * 8);
    combine_i64_value(
        op,
        reduce_tree_i64(left, mid, op, buf),
        reduce_tree_i64(right, len - mid, op, buf),
    )
}

/// Recursive zero-allocation pairwise tree over native-endian `DD128` bytes.
fn reduce_tree_dd128(
    src: &[u8],
    len: usize,
    op: SimdBinaryOp,
    buf: &mut [DD128; REDUCE_BASE],
) -> Result<DD128, IterError> {
    if len <= REDUCE_BASE {
        let leaf = &mut buf[..len];
        for (slot, chunk) in leaf.iter_mut().zip(src.chunks_exact(16)) {
            *slot = dec_dd128(chunk);
        }
        return tree_dd128(leaf, op);
    }
    let mid = len / 2;
    let (left, right) = src.split_at(mid * 16);
    dd128_binary_op(
        op,
        reduce_tree_dd128(left, mid, op, buf)?,
        reduce_tree_dd128(right, len - mid, op, buf)?,
    )
}

/// Recursive zero-allocation pairwise tree over native-endian `IntervalF64` bytes.
fn reduce_tree_interval(
    src: &[u8],
    len: usize,
    op: SimdBinaryOp,
    buf: &mut [IntervalF64; REDUCE_BASE],
) -> Result<IntervalF64, IterError> {
    if len <= REDUCE_BASE {
        let leaf = &mut buf[..len];
        for (slot, chunk) in leaf.iter_mut().zip(src.chunks_exact(16)) {
            *slot = dec_interval(chunk)?;
        }
        return tree_interval(leaf, op);
    }
    let mid = len / 2;
    let (left, right) = src.split_at(mid * 16);
    interval_binary_op(
        op,
        reduce_tree_interval(left, mid, op, buf)?,
        reduce_tree_interval(right, len - mid, op, buf)?,
    )
}

/// Computes the seeded-tree result bytes for a non-empty validated source without heap allocation.
fn reduce_tree_bytes(
    op: SimdReduceOp,
    kind: ScalarKind,
    src_slice: &[u8],
    len: usize,
) -> Result<[u8; 16], IterError> {
    let mut out = [0u8; 16];
    match kind {
        ScalarKind::Float32 => {
            let mut buf = [0.0f32; REDUCE_BASE];
            let value = reduce_tree_f32(src_slice, len, op, &mut buf);
            out[..4].copy_from_slice(&value.to_ne_bytes());
        }
        ScalarKind::Float64 => {
            let mut buf = [0.0f64; REDUCE_BASE];
            let value = reduce_tree_f64(src_slice, len, op, &mut buf);
            out[..8].copy_from_slice(&value.to_ne_bytes());
        }
        ScalarKind::Int32 => {
            let mut buf = [0i32; REDUCE_BASE];
            let value = reduce_tree_i32(src_slice, len, op, &mut buf);
            out[..4].copy_from_slice(&value.to_ne_bytes());
        }
        ScalarKind::Int64 => {
            let mut buf = [0i64; REDUCE_BASE];
            let value = reduce_tree_i64(src_slice, len, op, &mut buf);
            out[..8].copy_from_slice(&value.to_ne_bytes());
        }
        ScalarKind::DoubleDouble128 => {
            let mut buf = [DD128::ZERO; REDUCE_BASE];
            let value = reduce_tree_dd128(src_slice, len, op.to_binary(), &mut buf)?;
            out[..8].copy_from_slice(&value.hi().to_ne_bytes());
            out[8..].copy_from_slice(&value.lo().to_ne_bytes());
        }
        ScalarKind::IntervalF64 => {
            let mut buf = [IntervalF64::EMPTY; REDUCE_BASE];
            let value = reduce_tree_interval(src_slice, len, op.to_binary(), &mut buf)?;
            out[..8].copy_from_slice(&value.lo().to_ne_bytes());
            out[8..].copy_from_slice(&value.hi().to_ne_bytes());
        }
        _ => return Err(unsupported_kind(reduce_op_name(op), kind)),
    }
    Ok(out)
}

impl ReduceKernel for SimdReduceKernel {
    fn op_name(&self) -> &'static str {
        reduce_op_name(self.0)
    }

    fn identity(&self, dtype: &DType) -> Option<ScalarValue> {
        let kind = dtype.scalar_kind();
        if !reduce_supports(kind) {
            return None;
        }
        match self.0 {
            SimdReduceOp::Add => match kind {
                ScalarKind::Int32 | ScalarKind::Int64 => Some(ScalarValue::Int(0)),
                _ => Some(ScalarValue::Float(0.0)),
            },
            SimdReduceOp::Mul => match kind {
                ScalarKind::Int32 | ScalarKind::Int64 => Some(ScalarValue::Int(1)),
                _ => Some(ScalarValue::Float(1.0)),
            },
            SimdReduceOp::Min | SimdReduceOp::Max => None,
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
        if !reduce_supports(kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let acc_elem = elem_bytes(acc, item_size, "acc slice shorter than item_size")?;
        let elem_slice = elem_bytes(elem, item_size, "elem slice shorter than item_size")?;
        combine_elem(self.0, kind, acc_elem, elem_slice, out)
    }

    fn accumulate_slice(
        &self,
        acc: &mut [u8],
        src: &[u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !reduce_supports(kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_err("element count overflowed usize"))?;
        let src_slice = src
            .get(..expected)
            .ok_or_else(|| shape_err("src slice shorter than len * item_size"))?;
        let acc_slice = acc
            .get_mut(..item_size)
            .ok_or_else(|| shape_err("acc slice shorter than item_size"))?;
        match kind {
            ScalarKind::Float32 => {
                let mut value = dec_f32(acc_slice);
                for chunk in src_slice.chunks_exact(4) {
                    value = combine_f32_value(self.0, value, f32::from_ne_bytes(arr4(chunk)));
                }
                acc_slice.copy_from_slice(&value.to_ne_bytes());
                Ok(())
            }
            ScalarKind::Float64 => {
                let mut value = dec_f64(acc_slice);
                for chunk in src_slice.chunks_exact(8) {
                    value = combine_f64_value(self.0, value, f64::from_ne_bytes(arr8(chunk)));
                }
                acc_slice.copy_from_slice(&value.to_ne_bytes());
                Ok(())
            }
            ScalarKind::Int32 => {
                let mut value = dec_i32(acc_slice);
                for chunk in src_slice.chunks_exact(4) {
                    value = combine_i32_value(self.0, value, i32::from_ne_bytes(arr4(chunk)));
                }
                acc_slice.copy_from_slice(&value.to_ne_bytes());
                Ok(())
            }
            ScalarKind::Int64 => {
                let mut value = dec_i64(acc_slice);
                for chunk in src_slice.chunks_exact(8) {
                    value = combine_i64_value(self.0, value, i64::from_ne_bytes(arr8(chunk)));
                }
                acc_slice.copy_from_slice(&value.to_ne_bytes());
                Ok(())
            }
            ScalarKind::DoubleDouble128 => {
                let mut value = dec_dd128(acc_slice);
                for chunk in src_slice.chunks_exact(16) {
                    value = dd128_binary_op(self.0.to_binary(), value, dec_dd128(chunk))?;
                }
                enc_dd128(acc_slice, value)
            }
            ScalarKind::IntervalF64 => {
                let mut value = dec_interval(acc_slice)?;
                for chunk in src_slice.chunks_exact(16) {
                    value = interval_binary_op(self.0.to_binary(), value, dec_interval(chunk)?)?;
                }
                enc_interval(acc_slice, value)
            }
            _ => Err(unsupported(self.op_name(), dtype)),
        }
    }

    fn accumulate_contig_prefix(
        &self,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let kind = dtype.scalar_kind();
        if !reduce_supports(kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let src_slice = validated(
            src,
            len,
            item_size,
            "src slice shorter than len * item_size",
        )?;
        let dst_slice = validated_mut(
            dst,
            len,
            item_size,
            "dst slice shorter than len * item_size",
        )?;
        let op = self.0;
        match kind {
            ScalarKind::Float32 => {
                scan_typed(
                    src_slice,
                    dst_slice,
                    f32::from_ne_bytes,
                    f32::to_ne_bytes,
                    |a, b| combine_f32_value(op, a, b),
                );
                Ok(())
            }
            ScalarKind::Float64 => {
                scan_typed(
                    src_slice,
                    dst_slice,
                    f64::from_ne_bytes,
                    f64::to_ne_bytes,
                    |a, b| combine_f64_value(op, a, b),
                );
                Ok(())
            }
            ScalarKind::Int32 => {
                scan_typed(
                    src_slice,
                    dst_slice,
                    i32::from_ne_bytes,
                    i32::to_ne_bytes,
                    |a, b| combine_i32_value(op, a, b),
                );
                Ok(())
            }
            ScalarKind::Int64 => {
                scan_typed(
                    src_slice,
                    dst_slice,
                    i64::from_ne_bytes,
                    i64::to_ne_bytes,
                    |a, b| combine_i64_value(op, a, b),
                );
                Ok(())
            }
            ScalarKind::DoubleDouble128 => {
                let bin = op.to_binary();
                let mut pairs = src_slice
                    .chunks_exact(16)
                    .zip(dst_slice.chunks_exact_mut(16));
                let Some((first_src, first_dst)) = pairs.next() else {
                    return Ok(());
                };
                let mut acc = dec_dd128(first_src);
                first_dst.copy_from_slice(first_src);
                for (src_chunk, dst_chunk) in pairs {
                    acc = dd128_binary_op(bin, acc, dec_dd128(src_chunk))?;
                    let mut bytes = [0u8; 16];
                    bytes[..8].copy_from_slice(&acc.hi().to_ne_bytes());
                    bytes[8..].copy_from_slice(&acc.lo().to_ne_bytes());
                    dst_chunk.copy_from_slice(&bytes);
                }
                Ok(())
            }
            ScalarKind::IntervalF64 => {
                let bin = op.to_binary();
                let mut pairs = src_slice
                    .chunks_exact(16)
                    .zip(dst_slice.chunks_exact_mut(16));
                let Some((first_src, first_dst)) = pairs.next() else {
                    return Ok(());
                };
                let mut acc = dec_interval(first_src)?;
                first_dst.copy_from_slice(first_src);
                for (src_chunk, dst_chunk) in pairs {
                    acc = interval_binary_op(bin, acc, dec_interval(src_chunk)?)?;
                    let mut bytes = [0u8; 16];
                    bytes[..8].copy_from_slice(&acc.lo().to_ne_bytes());
                    bytes[8..].copy_from_slice(&acc.hi().to_ne_bytes());
                    dst_chunk.copy_from_slice(&bytes);
                }
                Ok(())
            }
            _ => Err(unsupported(self.op_name(), dtype)),
        }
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
        if !reduce_supports(kind) {
            return Err(unsupported(self.op_name(), dtype));
        }
        let item_size = item_size_of(dtype)?;
        let src_slice = validated(
            src,
            len,
            item_size,
            "src slice shorter than len * item_size",
        )?;
        let out_slice = out
            .get_mut(..item_size)
            .ok_or_else(|| shape_err("out slice shorter than item_size"))?;
        if len == 0 {
            if let Some(init_bytes) = init {
                let init_slice = init_bytes
                    .get(..item_size)
                    .ok_or_else(|| shape_err("initial value shorter than item_size"))?;
                return write_elem(out_slice, init_slice);
            }
            return encode_identity(self.0, dtype, out_slice);
        }
        let tree = reduce_tree_bytes(self.0, kind, src_slice, len)?;
        if let Some(init_bytes) = init {
            let init_slice = init_bytes
                .get(..item_size)
                .ok_or_else(|| shape_err("initial value shorter than item_size"))?;
            let mut combined = [0u8; 16];
            combine_elem(
                self.0,
                kind,
                init_slice,
                &tree[..item_size],
                &mut combined[..item_size],
            )?;
            return write_elem(out_slice, &combined[..item_size]);
        }
        write_elem(out_slice, &tree[..item_size])
    }
}
