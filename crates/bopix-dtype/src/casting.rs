//! 5-level casting hierarchy, overflow policies (`N07`), and arch-safe saturating float casts (`N08`).

use crate::dtype::DType;
use crate::scalar_kind::{KindClass, ScalarKind};

/// Casting permissiveness hierarchy matching `NumPy`'s 5 levels.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(u8)]
pub enum CastingKind {
    /// Identical dtype and byte order.
    NoCast = 0,
    /// Identical element representation differing only in byte order.
    Equiv = 1,
    /// Lossless across the entire source domain.
    Safe = 2,
    /// Same semantic kind (e.g. `f64 -> f32`, `i64 -> i8`, `f16 <-> bf16`).
    SameKind = 3,
    /// Cross-kind potentially lossy cast (e.g. `f64 -> i32`, `c64 -> f32`).
    Unsafe = 4,
}

impl CastingKind {
    /// Returns the display label used in diagnostic messages.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoCast => "no",
            Self::Equiv => "equiv",
            Self::Safe => "safe",
            Self::SameKind => "same_kind",
            Self::Unsafe => "unsafe",
        }
    }
}

/// Deterministic integer overflow behavior (prevents Debug-vs-Release drift, trap `N07`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub enum OverflowPolicy {
    /// Two's-complement wraparound (`NumPy` default, identical in Debug and Release).
    #[default]
    Wrap,
    /// Clamp to `[MIN, MAX]`.
    Saturate,
    /// Return [`bopix_error::DTypeError::IntegerOverflow`].
    Checked,
}

/// Determines the minimum [`CastingKind`] required to cast `from` to `to`.
#[must_use]
pub fn casting_kind(from: &DType, to: &DType) -> CastingKind {
    if from == to {
        return CastingKind::NoCast;
    }
    match (from, to) {
        (DType::Scalar { kind: fk, .. }, DType::Scalar { kind: tk, .. }) if fk == tk => {
            CastingKind::Equiv
        }
        (DType::Scalar { kind: fk, .. }, DType::Scalar { kind: tk, .. }) => {
            if is_safe_scalar_cast(*fk, *tk) {
                CastingKind::Safe
            } else if (fk.kind_class() == tk.kind_class()
                && !matches!(fk.kind_class(), KindClass::Verified))
                || (is_float_family(*fk) && is_float_family(*tk))
                || (is_int_family(*fk) && is_int_family(*tk))
            {
                CastingKind::SameKind
            } else {
                CastingKind::Unsafe
            }
        }
        _ => CastingKind::Unsafe,
    }
}

const fn is_float_family(k: ScalarKind) -> bool {
    matches!(k.kind_class(), KindClass::Float | KindClass::Float8)
}

const fn is_int_family(k: ScalarKind) -> bool {
    matches!(
        k.kind_class(),
        KindClass::SignedInt
            | KindClass::UnsignedInt
            | KindClass::SubByteSigned
            | KindClass::SubByteUnsigned
    )
}

/// Returns `true` iff every value representable by `from` is exactly representable by `to`.
#[must_use]
pub const fn is_safe_scalar_cast(from: ScalarKind, to: ScalarKind) -> bool {
    match from.kind_class() {
        KindClass::Bool => is_safe_from_bool(to),
        KindClass::SubByteSigned | KindClass::SubByteUnsigned => is_safe_from_sub_byte(from, to),
        KindClass::SignedInt => is_safe_from_signed(from, to),
        KindClass::UnsignedInt => is_safe_from_unsigned(from, to),
        KindClass::Float | KindClass::Float8 => is_safe_from_float(from, to),
        KindClass::Complex => matches!((from, to), (ScalarKind::Complex64, ScalarKind::Complex128)),
        _ => false,
    }
}

const fn is_safe_from_bool(to: ScalarKind) -> bool {
    !matches!(
        to.kind_class(),
        KindClass::SubByteSigned
            | KindClass::SubByteUnsigned
            | KindClass::Structured
            | KindClass::String
    )
}

const fn is_safe_from_sub_byte(from: ScalarKind, to: ScalarKind) -> bool {
    use ScalarKind as S;
    matches!(
        (from, to),
        (
            S::Int2,
            S::Int4
                | S::Int8
                | S::Int16
                | S::Int32
                | S::Int64
                | S::Float16
                | S::BFloat16
                | S::Float32
                | S::Float64
        ) | (
            S::Int4,
            S::Int8
                | S::Int16
                | S::Int32
                | S::Int64
                | S::Float16
                | S::BFloat16
                | S::Float32
                | S::Float64
        ) | (
            S::UInt4,
            S::UInt8
                | S::UInt16
                | S::UInt32
                | S::UInt64
                | S::Int8
                | S::Int16
                | S::Int32
                | S::Int64
                | S::Float16
                | S::BFloat16
                | S::Float32
                | S::Float64
        )
    )
}

const fn is_safe_from_signed(from: ScalarKind, to: ScalarKind) -> bool {
    use ScalarKind as S;
    matches!(
        (from, to),
        (
            S::Int8,
            S::Int16
                | S::Int32
                | S::Int64
                | S::Float16
                | S::BFloat16
                | S::Float32
                | S::Float64
                | S::Complex64
                | S::Complex128
                | S::IntervalF64
                | S::DoubleDouble128
        ) | (
            S::Int16,
            S::Int32
                | S::Int64
                | S::Float32
                | S::Float64
                | S::Complex64
                | S::Complex128
                | S::IntervalF64
                | S::DoubleDouble128
        ) | (
            S::Int32,
            S::Int64 | S::Float64 | S::Complex128 | S::IntervalF64 | S::DoubleDouble128
        )
    )
}

const fn is_safe_from_unsigned(from: ScalarKind, to: ScalarKind) -> bool {
    use ScalarKind as S;
    matches!(
        (from, to),
        (
            S::UInt8,
            S::UInt16
                | S::UInt32
                | S::UInt64
                | S::Int16
                | S::Int32
                | S::Int64
                | S::Float16
                | S::BFloat16
                | S::Float32
                | S::Float64
                | S::Complex64
                | S::Complex128
                | S::IntervalF64
                | S::DoubleDouble128
        ) | (
            S::UInt16,
            S::UInt32
                | S::UInt64
                | S::Int32
                | S::Int64
                | S::Float32
                | S::Float64
                | S::Complex64
                | S::Complex128
                | S::IntervalF64
                | S::DoubleDouble128
        ) | (
            S::UInt32,
            S::UInt64 | S::Int64 | S::Float64 | S::Complex128 | S::IntervalF64 | S::DoubleDouble128
        )
    )
}

const fn is_safe_from_float(from: ScalarKind, to: ScalarKind) -> bool {
    use ScalarKind as S;
    matches!(
        (from, to),
        (
            S::Fp8E4M3Fn | S::Fp8E5M2,
            S::Float16 | S::BFloat16 | S::Float32 | S::Float64 | S::Complex64 | S::Complex128
        ) | (
            S::Float16 | S::BFloat16,
            S::Float32
                | S::Float64
                | S::Complex64
                | S::Complex128
                | S::IntervalF64
                | S::DoubleDouble128
        ) | (
            S::Float32,
            S::Float64 | S::Complex64 | S::Complex128 | S::IntervalF64 | S::DoubleDouble128
        ) | (
            S::Float64,
            S::Complex128 | S::IntervalF64 | S::DoubleDouble128
        )
    )
}

/// Architecture-independent saturating cast from `f64` to `i8` (`NaN -> 0`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn cast_f64_to_i8(x: f64) -> i8 {
    if x.is_nan() {
        0
    } else if x >= 127.0 {
        i8::MAX
    } else if x <= -128.0 {
        i8::MIN
    } else {
        x as i8
    }
}

/// Architecture-independent saturating cast from `f64` to `i16` (`NaN -> 0`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn cast_f64_to_i16(x: f64) -> i16 {
    if x.is_nan() {
        0
    } else if x >= 32_767.0 {
        i16::MAX
    } else if x <= -32_768.0 {
        i16::MIN
    } else {
        x as i16
    }
}

/// Architecture-independent saturating cast from `f64` to `i32` (`NaN -> 0`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn cast_f64_to_i32(x: f64) -> i32 {
    if x.is_nan() {
        0
    } else if x >= 2_147_483_647.0 {
        i32::MAX
    } else if x <= -2_147_483_648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// Architecture-independent saturating cast from `f64` to `i64` (`NaN -> 0`, exact `2^63` bound).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn cast_f64_to_i64(x: f64) -> i64 {
    const UPPER_EXCL: f64 = 9_223_372_036_854_775_808.0; // 2^63
    const LOWER_INCL: f64 = -9_223_372_036_854_775_808.0;
    if x.is_nan() {
        0
    } else if x >= UPPER_EXCL {
        i64::MAX
    } else if x <= LOWER_INCL {
        i64::MIN
    } else {
        x as i64
    }
}

/// Architecture-independent saturating cast from `f64` to `u8` (`NaN -> 0`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub const fn cast_f64_to_u8(x: f64) -> u8 {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= 255.0 {
        u8::MAX
    } else {
        x as u8
    }
}

/// Architecture-independent saturating cast from `f64` to `u16` (`NaN -> 0`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub const fn cast_f64_to_u16(x: f64) -> u16 {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= 65_535.0 {
        u16::MAX
    } else {
        x as u16
    }
}

/// Architecture-independent saturating cast from `f64` to `u32` (`NaN -> 0`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub const fn cast_f64_to_u32(x: f64) -> u32 {
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= 4_294_967_295.0 {
        u32::MAX
    } else {
        x as u32
    }
}

/// Architecture-independent saturating cast from `f64` to `u64` (`NaN -> 0`, exact `2^64` bound).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub const fn cast_f64_to_u64(x: f64) -> u64 {
    const UPPER_EXCL: f64 = 18_446_744_073_709_551_616.0; // 2^64
    if x.is_nan() || x <= 0.0 {
        0
    } else if x >= UPPER_EXCL {
        u64::MAX
    } else {
        x as u64
    }
}

/// Architecture-independent saturating cast from `f32` to `i8` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_i8(x: f32) -> i8 {
    cast_f64_to_i8(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `i16` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_i16(x: f32) -> i16 {
    cast_f64_to_i16(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `i32` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_i32(x: f32) -> i32 {
    cast_f64_to_i32(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `i64` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_i64(x: f32) -> i64 {
    cast_f64_to_i64(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `u8` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_u8(x: f32) -> u8 {
    cast_f64_to_u8(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `u16` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_u16(x: f32) -> u16 {
    cast_f64_to_u16(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `u32` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_u32(x: f32) -> u32 {
    cast_f64_to_u32(x as f64)
}

/// Architecture-independent saturating cast from `f32` to `u64` (`NaN -> 0`).
#[inline]
#[must_use]
pub const fn cast_f32_to_u64(x: f32) -> u64 {
    cast_f64_to_u64(x as f64)
}
