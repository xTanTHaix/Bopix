//! Tagged scalar value container for factories, padding, and weak-scalar transport.

use alloc::string::String;
use core::cmp::Ordering;

use bopix_error::DTypeError;

use crate::casting::{
    OverflowPolicy, cast_f64_to_i8, cast_f64_to_i16, cast_f64_to_i32, cast_f64_to_i64,
    cast_f64_to_u8, cast_f64_to_u16, cast_f64_to_u32, cast_f64_to_u64,
};
use crate::float_conv::{f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3fn, f64_to_fp8_e5m2};
use crate::promote::WeakKind;
use crate::scalar_kind::ScalarKind;

/// Typed scalar literal carried without heap allocation.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum ScalarValue {
    /// Canonical boolean.
    Bool(bool),
    /// Signed 64-bit integer (also represents narrower signed literals).
    Int(i64),
    /// Unsigned 64-bit integer.
    UInt(u64),
    /// IEEE binary64 floating-point value.
    Float(f64),
    /// Interleaved complex pair `(re, im)`.
    Complex(f64, f64),
}

impl ScalarValue {
    /// Returns the NEP 50 [`WeakKind`] corresponding to this literal.
    #[inline]
    #[must_use]
    pub const fn weak_kind(self) -> WeakKind {
        match self {
            Self::Bool(_) => WeakKind::Bool,
            Self::Int(_) | Self::UInt(_) => WeakKind::Int,
            Self::Float(_) => WeakKind::Float,
            Self::Complex(_, _) => WeakKind::Complex,
        }
    }

    /// Interprets the scalar as `f64` (real part for complex).
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn to_f64_lossy(self) -> f64 {
        match self {
            Self::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Int(v) => v as f64,
            Self::UInt(v) => v as f64,
            Self::Float(v) => v,
            Self::Complex(re, _) => re,
        }
    }

    /// Encodes this scalar into exact little-endian bytes for `target`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`DTypeError::NonScalarDType`] for sub-byte, `Structured`, or `StringUtf8` targets.
    /// - [`DTypeError::InvalidFieldOffset`] when `out.len()` is smaller than `target`'s byte size.
    /// - [`DTypeError::ScalarOutOfRange`] when `policy == OverflowPolicy::Checked` rejects
    ///   narrowing (including `NaN`/`±Inf` into integers) or when encoding `NaN` into
    ///   `IntervalF64`.
    pub fn encode_le(
        self,
        target: ScalarKind,
        out: &mut [u8],
        policy: OverflowPolicy,
    ) -> Result<(), DTypeError> {
        let Some(needed) = target.byte_size() else {
            return Err(DTypeError::NonScalarDType {
                dtype: String::from(target.name()),
            });
        };
        if matches!(target, ScalarKind::Structured | ScalarKind::StringUtf8) {
            return Err(DTypeError::NonScalarDType {
                dtype: String::from(target.name()),
            });
        }
        if out.len() < needed {
            return Err(DTypeError::InvalidFieldOffset {
                field: String::from("encode_le"),
                offset: 0,
                size: needed,
                total: out.len(),
            });
        }

        match target {
            ScalarKind::Bool => {
                let b = match self {
                    Self::Bool(v) => v,
                    Self::Int(v) => v != 0,
                    Self::UInt(v) => v != 0,
                    Self::Float(v) => v != 0.0,
                    Self::Complex(r, i) => r != 0.0 || i != 0.0,
                };
                out[0] = u8::from(b);
            }
            ScalarKind::Int8 => out[0] = self.to_i8(policy)?.to_le_bytes()[0],
            ScalarKind::Int16 => out[..2].copy_from_slice(&self.to_i16(policy)?.to_le_bytes()),
            ScalarKind::Int32 => out[..4].copy_from_slice(&self.to_i32(policy)?.to_le_bytes()),
            ScalarKind::Int64 => out[..8].copy_from_slice(&self.to_i64(policy)?.to_le_bytes()),
            ScalarKind::UInt8 => out[0] = self.to_u8(policy)?.to_le_bytes()[0],
            ScalarKind::UInt16 => out[..2].copy_from_slice(&self.to_u16(policy)?.to_le_bytes()),
            ScalarKind::UInt32 => out[..4].copy_from_slice(&self.to_u32(policy)?.to_le_bytes()),
            ScalarKind::UInt64 => out[..8].copy_from_slice(&self.to_u64(policy)?.to_le_bytes()),
            ScalarKind::Float16 => {
                out[..2].copy_from_slice(&f64_to_f16(self.to_f64_lossy()).to_le_bytes());
            }
            ScalarKind::BFloat16 => {
                out[..2].copy_from_slice(&f64_to_bf16(self.to_f64_lossy()).to_le_bytes());
            }
            ScalarKind::Float32 => {
                #[allow(clippy::cast_possible_truncation)]
                let v = self.to_f64_lossy() as f32;
                out[..4].copy_from_slice(&v.to_le_bytes());
            }
            ScalarKind::Float64 => out[..8].copy_from_slice(&self.to_f64_lossy().to_le_bytes()),
            ScalarKind::Complex64 => {
                let (re, im) = self.to_complex();
                #[allow(clippy::cast_possible_truncation)]
                let (re32, im32) = (re as f32, im as f32);
                out[..4].copy_from_slice(&re32.to_le_bytes());
                out[4..8].copy_from_slice(&im32.to_le_bytes());
            }
            ScalarKind::Complex128 => {
                let (re, im) = self.to_complex();
                out[..8].copy_from_slice(&re.to_le_bytes());
                out[8..16].copy_from_slice(&im.to_le_bytes());
            }
            ScalarKind::Fp8E4M3Fn => out[0] = f64_to_fp8_e4m3fn(self.to_f64_lossy()),
            ScalarKind::Fp8E5M2 => out[0] = f64_to_fp8_e5m2(self.to_f64_lossy()),
            ScalarKind::IntervalF64 => {
                let (lo, hi) = self.to_interval_f64()?;
                out[..8].copy_from_slice(&lo.to_le_bytes());
                out[8..16].copy_from_slice(&hi.to_le_bytes());
            }
            ScalarKind::DoubleDouble128 => {
                let (hi, lo) = self.to_dd128();
                out[..8].copy_from_slice(&hi.to_le_bytes());
                out[8..16].copy_from_slice(&lo.to_le_bytes());
            }
            ScalarKind::Int2
            | ScalarKind::Int4
            | ScalarKind::UInt4
            | ScalarKind::Structured
            | ScalarKind::StringUtf8 => {
                return Err(DTypeError::NonScalarDType {
                    dtype: String::from(target.name()),
                });
            }
        }
        Ok(())
    }

    /// Encodes this scalar into exact native-endian bytes for `kind`.
    ///
    /// Delegates to [`Self::encode_le`] and swaps element bytes on big-endian hosts.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::encode_le`].
    #[inline]
    pub fn encode_ne(
        self,
        kind: ScalarKind,
        out: &mut [u8],
        overflow: OverflowPolicy,
    ) -> Result<(), DTypeError> {
        self.encode_le(kind, out, overflow)?;
        #[cfg(target_endian = "big")]
        if let Some(slice) = kind.byte_size().and_then(|needed| out.get_mut(..needed)) {
            crate::endian::swap_element_bytes(slice, &crate::dtype::DType::scalar_native(kind));
        }
        Ok(())
    }

    const fn to_complex(self) -> (f64, f64) {
        match self {
            Self::Complex(re, im) => (re, im),
            _ => (self.to_f64_lossy(), 0.0),
        }
    }

    fn to_interval_f64(self) -> Result<(f64, f64), DTypeError> {
        match self {
            Self::Bool(b) => {
                let v = if b { 1.0 } else { 0.0 };
                Ok((v, v))
            }
            Self::Int(v) => Ok(enclose_i128(i128::from(v))),
            Self::UInt(v) => Ok(enclose_i128(i128::from(v))),
            Self::Float(v) | Self::Complex(v, _) => {
                if v.is_nan() {
                    Err(DTypeError::ScalarOutOfRange {
                        scalar: alloc::format!("{v}"),
                        target: "interval_f64",
                    })
                } else if v == f64::INFINITY {
                    Ok((f64::MAX, f64::INFINITY))
                } else if v == f64::NEG_INFINITY {
                    Ok((f64::NEG_INFINITY, -f64::MAX))
                } else if v == 0.0 {
                    // Canonical IEEE 1788 intervals normalize -0.0 to +0.0.
                    Ok((0.0, 0.0))
                } else {
                    Ok((v, v))
                }
            }
        }
    }

    fn to_dd128(self) -> (f64, f64) {
        match self {
            Self::Bool(b) => (if b { 1.0 } else { 0.0 }, 0.0),
            Self::Int(v) => split_i128_dd128(i128::from(v)),
            Self::UInt(v) => split_i128_dd128(i128::from(v)),
            Self::Float(v) | Self::Complex(v, _) => (v, 0.0),
        }
    }

    fn to_i128_opt(self) -> Option<i128> {
        match self {
            Self::Bool(b) => Some(i128::from(b)),
            Self::Int(v) => Some(i128::from(v)),
            Self::UInt(v) => Some(i128::from(v)),
            Self::Float(_) | Self::Complex(_, _) => None,
        }
    }

    fn to_i8(self, policy: OverflowPolicy) -> Result<i8, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_i8(v, policy),
            None => float_to_i8(self.to_f64_lossy(), policy),
        }
    }

    fn to_i16(self, policy: OverflowPolicy) -> Result<i16, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_i16(v, policy),
            None => float_to_i16(self.to_f64_lossy(), policy),
        }
    }

    fn to_i32(self, policy: OverflowPolicy) -> Result<i32, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_i32(v, policy),
            None => float_to_i32(self.to_f64_lossy(), policy),
        }
    }

    fn to_i64(self, policy: OverflowPolicy) -> Result<i64, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_i64(v, policy),
            None => float_to_i64(self.to_f64_lossy(), policy),
        }
    }

    fn to_u8(self, policy: OverflowPolicy) -> Result<u8, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_u8(v, policy),
            None => float_to_u8(self.to_f64_lossy(), policy),
        }
    }

    fn to_u16(self, policy: OverflowPolicy) -> Result<u16, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_u16(v, policy),
            None => float_to_u16(self.to_f64_lossy(), policy),
        }
    }

    fn to_u32(self, policy: OverflowPolicy) -> Result<u32, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_u32(v, policy),
            None => float_to_u32(self.to_f64_lossy(), policy),
        }
    }

    fn to_u64(self, policy: OverflowPolicy) -> Result<u64, DTypeError> {
        match self.to_i128_opt() {
            Some(v) => narrow_u64(v, policy),
            None => float_to_u64(self.to_f64_lossy(), policy),
        }
    }
}

/// Pure bit-level IEEE 754 `nextUp(x)` avoiding Rust 1.86+ `f64::next_up` (MSRV 1.85).
const fn next_up_f64(x: f64) -> f64 {
    const SIGN_MASK: u64 = 0x8000_0000_0000_0000;
    const ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
    const INF_BITS: u64 = 0x7FF0_0000_0000_0000;
    let bits = x.to_bits();
    let abs = bits & ABS_MASK;
    if abs >= INF_BITS {
        return if bits == (SIGN_MASK | INF_BITS) {
            -f64::MAX
        } else {
            x
        };
    }
    if abs == 0 {
        return f64::from_bits(1);
    }
    let next = if (bits & SIGN_MASK) == 0 {
        bits + 1
    } else {
        bits - 1
    };
    f64::from_bits(next)
}

/// Pure bit-level IEEE 754 `nextDown(x)` via exact negation identity `-nextUp(-x)`.
const fn next_down_f64(x: f64) -> f64 {
    -next_up_f64(-x)
}

/// Encloses an `i64`/`u64` (widened to `i128`) in the tightest canonical binary64 interval.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn enclose_i128(v: i128) -> (f64, f64) {
    let rn = v as f64;
    // `i64`/`u64` round to `|rn| <= 2^64`, converting back to `i128` without loss or overflow.
    let back = rn as i128;
    match back.cmp(&v) {
        Ordering::Equal => {
            let z = if rn == 0.0 { 0.0 } else { rn };
            (z, z)
        }
        Ordering::Less => (rn, next_up_f64(rn)),
        Ordering::Greater => (next_down_f64(rn), rn),
    }
}

/// Splits an `i64`/`u64` (widened to `i128`) into a normalized, lossless `(hi, lo)` pair.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn split_i128_dd128(v: i128) -> (f64, f64) {
    let hi = v as f64;
    // `|v - hi| <= 0.5 * ULP(hi) <= 1024`, so the residual fits identically in `f64`.
    let lo = (v - (hi as i128)) as f64;
    (hi, lo)
}

/// Computes `trunc_toward_zero(v) mod 2^64` deterministically without UB or overflow traps.
///
/// `NaN`, `±Inf`, and values with `|v| < 1.0` return `0`. Finite values with unbiased exponent
/// `e >= 116` satisfy `M * 2^(e - 52)` with `e - 52 >= 64`, so the residue modulo `2^64` is `0`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const fn wrap_f64_to_u64_bits(v: f64) -> u64 {
    let bits = v.to_bits();
    let sign = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    if exp_bits == 0x7FF || exp_bits == 0 {
        return 0;
    }
    let e = exp_bits - 1023;
    if e < 0 || e >= 116 {
        return 0;
    }
    let mant = (bits & 0x000F_FFFF_FFFF_FFFF) | (1u64 << 52);
    let mag = if e <= 52 {
        mant >> ((52 - e) as u32)
    } else {
        mant << ((e - 52) as u32)
    };
    if sign { 0u64.wrapping_sub(mag) } else { mag }
}

macro_rules! impl_float_to_int {
    (
        $fn_name:ident, $ty:ty, $sat_fn:ident,
        incl $min:expr, $upper:expr, $label:expr
    ) => {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        fn $fn_name(v: f64, policy: OverflowPolicy) -> Result<$ty, DTypeError> {
            match policy {
                OverflowPolicy::Saturate => Ok($sat_fn(v)),
                OverflowPolicy::Wrap => Ok(wrap_f64_to_u64_bits(v) as $ty),
                OverflowPolicy::Checked => {
                    if v.is_finite() && ($min..=$upper).contains(&v) {
                        Ok(v as $ty)
                    } else {
                        Err(DTypeError::ScalarOutOfRange {
                            scalar: alloc::format!("{v}"),
                            target: $label,
                        })
                    }
                }
            }
        }
    };
    (
        $fn_name:ident, $ty:ty, $sat_fn:ident,
        excl $min:expr, $upper:expr, $label:expr
    ) => {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            clippy::cast_sign_loss,
            clippy::unnecessary_cast
        )]
        fn $fn_name(v: f64, policy: OverflowPolicy) -> Result<$ty, DTypeError> {
            match policy {
                OverflowPolicy::Saturate => Ok($sat_fn(v)),
                OverflowPolicy::Wrap => Ok(wrap_f64_to_u64_bits(v) as $ty),
                OverflowPolicy::Checked => {
                    if v.is_finite() && ($min..$upper).contains(&v) {
                        Ok(v as $ty)
                    } else {
                        Err(DTypeError::ScalarOutOfRange {
                            scalar: alloc::format!("{v}"),
                            target: $label,
                        })
                    }
                }
            }
        }
    };
}

impl_float_to_int!(float_to_i8, i8, cast_f64_to_i8, incl - 128.0, 127.0, "int8");
impl_float_to_int!(
    float_to_i16,
    i16,
    cast_f64_to_i16,
    incl - 32_768.0,
    32_767.0,
    "int16"
);
impl_float_to_int!(
    float_to_i32,
    i32,
    cast_f64_to_i32,
    incl - 2_147_483_648.0,
    2_147_483_647.0,
    "int32"
);
// 2^63 is strictly greater than i64::MAX, so the upper bound is exclusive.
impl_float_to_int!(
    float_to_i64,
    i64,
    cast_f64_to_i64,
    excl - 9_223_372_036_854_775_808.0,
    9_223_372_036_854_775_808.0,
    "int64"
);
impl_float_to_int!(float_to_u8, u8, cast_f64_to_u8, incl 0.0, 255.0, "uint8");
impl_float_to_int!(
    float_to_u16,
    u16,
    cast_f64_to_u16,
    incl 0.0,
    65_535.0,
    "uint16"
);
impl_float_to_int!(
    float_to_u32,
    u32,
    cast_f64_to_u32,
    incl 0.0,
    4_294_967_295.0,
    "uint32"
);
// 2^64 is strictly greater than u64::MAX, so the upper bound is exclusive.
impl_float_to_int!(
    float_to_u64,
    u64,
    cast_f64_to_u64,
    excl 0.0,
    18_446_744_073_709_551_616.0,
    "uint64"
);

macro_rules! impl_narrow {
    ($fn_name:ident, $ty:ty, $label:expr) => {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        fn $fn_name(v: i128, policy: OverflowPolicy) -> Result<$ty, DTypeError> {
            let min = i128::from(<$ty>::MIN);
            let max = i128::from(<$ty>::MAX);
            if v >= min && v <= max {
                return Ok(v as $ty);
            }
            match policy {
                OverflowPolicy::Wrap => Ok(v as $ty),
                OverflowPolicy::Saturate => Ok(if v < min { <$ty>::MIN } else { <$ty>::MAX }),
                OverflowPolicy::Checked => Err(DTypeError::ScalarOutOfRange {
                    scalar: alloc::format!("{v}"),
                    target: $label,
                }),
            }
        }
    };
}

impl_narrow!(narrow_i8, i8, "int8");
impl_narrow!(narrow_i16, i16, "int16");
impl_narrow!(narrow_i32, i32, "int32");
impl_narrow!(narrow_i64, i64, "int64");
impl_narrow!(narrow_u8, u8, "uint8");
impl_narrow!(narrow_u16, u16, "uint16");
impl_narrow!(narrow_u32, u32, "uint32");
impl_narrow!(narrow_u64, u64, "uint64");
