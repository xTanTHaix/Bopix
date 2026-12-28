//! NEP 50 weak-scalar and Python Array API strict type promotion lattice.

use bopix_error::DTypeError;

use crate::byte_order::ByteOrder;
use crate::dtype::DType;
use crate::scalar_kind::{KindClass, ScalarKind};

/// Weak scalar categories following NEP 50 semantics.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum WeakKind {
    /// Weak boolean literal.
    Bool,
    /// Weak integer literal (preserves array width).
    Int,
    /// Weak floating-point literal (preserves array float width).
    Float,
    /// Weak complex literal.
    Complex,
}

/// Promotes two [`DType`] values according to NEP 50 and Python Array API strict rules.
///
/// # Errors
///
/// Returns [`DTypeError::IncompatiblePromotion`] for `i64`/`u64`, `IntervalF64`/`DoubleDouble128`,
/// or mismatched structured/string layouts.
pub fn promote_dtypes(lhs: &DType, rhs: &DType) -> Result<DType, DTypeError> {
    if lhs == rhs {
        return Ok(lhs.clone().into_native_if_scalar());
    }
    match (lhs, rhs) {
        (DType::Scalar { kind: a, .. }, DType::Scalar { kind: b, .. }) => {
            let kind = promote_scalar_kinds(*a, *b)?;
            Ok(DType::scalar_native(kind))
        }
        (DType::StringUtf8, DType::StringUtf8) => Ok(DType::StringUtf8),
        (DType::Structured(a), DType::Structured(b)) if a == b => Ok(DType::Structured(a.clone())),
        _ => Err(DTypeError::IncompatiblePromotion {
            lhs: lhs.kind_name(),
            rhs: rhs.kind_name(),
        }),
    }
}

/// Promotes a strong array [`DType`] with a weak scalar literal category (NEP 50).
///
/// # Errors
///
/// Returns [`DTypeError::IncompatiblePromotion`] for non-numeric dtypes.
pub fn promote_with_weak(array_dtype: &DType, weak: WeakKind) -> Result<DType, DTypeError> {
    let DType::Scalar { kind, .. } = array_dtype else {
        return Err(DTypeError::IncompatiblePromotion {
            lhs: array_dtype.kind_name(),
            rhs: "weak_scalar",
        });
    };
    if matches!(kind.kind_class(), KindClass::Structured | KindClass::String) || kind.is_sub_byte()
    {
        let rhs = match weak {
            WeakKind::Bool => "weak_bool",
            WeakKind::Int => "weak_int",
            WeakKind::Float => "weak_float",
            WeakKind::Complex => "weak_complex",
        };
        return Err(DTypeError::IncompatiblePromotion {
            lhs: kind.name(),
            rhs,
        });
    }
    let promoted = match (*kind, weak) {
        (ScalarKind::Bool, WeakKind::Int) => ScalarKind::Int64,
        (k, WeakKind::Bool | WeakKind::Int) => k,
        (k, WeakKind::Float) => match k.kind_class() {
            KindClass::Float | KindClass::Float8 | KindClass::Complex | KindClass::Verified => k,
            KindClass::Bool | KindClass::SignedInt | KindClass::UnsignedInt => ScalarKind::Float64,
            _ => {
                return Err(DTypeError::IncompatiblePromotion {
                    lhs: k.name(),
                    rhs: "weak_float",
                });
            }
        },
        (k, WeakKind::Complex) => match k {
            ScalarKind::Float16
            | ScalarKind::BFloat16
            | ScalarKind::Float32
            | ScalarKind::Fp8E4M3Fn
            | ScalarKind::Fp8E5M2 => ScalarKind::Complex64,
            ScalarKind::Complex64 | ScalarKind::Complex128 => k,
            ScalarKind::Bool
            | ScalarKind::Int8
            | ScalarKind::Int16
            | ScalarKind::Int32
            | ScalarKind::Int64
            | ScalarKind::UInt8
            | ScalarKind::UInt16
            | ScalarKind::UInt32
            | ScalarKind::UInt64
            | ScalarKind::Float64 => ScalarKind::Complex128,
            _ => {
                return Err(DTypeError::IncompatiblePromotion {
                    lhs: k.name(),
                    rhs: "weak_complex",
                });
            }
        },
    };
    Ok(DType::Scalar {
        kind: promoted,
        order: if promoted.is_endian_invariant() {
            ByteOrder::Little
        } else {
            ByteOrder::NATIVE
        },
    })
}

/// Promotes two [`ScalarKind`] values strictly without silently degrading `i64 + u64` to `f64`.
///
/// # Errors
///
/// Returns [`DTypeError::IncompatiblePromotion`] when no common type exists.
pub const fn promote_scalar_kinds(a: ScalarKind, b: ScalarKind) -> Result<ScalarKind, DTypeError> {
    use KindClass as C;
    use ScalarKind as S;

    // Reject composite, string, and sub-byte kinds before the `Bool` short-circuit.
    if matches!(a.kind_class(), C::Structured | C::String)
        || matches!(b.kind_class(), C::Structured | C::String)
        || a.is_sub_byte()
        || b.is_sub_byte()
    {
        return Err(DTypeError::IncompatiblePromotion {
            lhs: a.name(),
            rhs: b.name(),
        });
    }
    if matches!((a, b), (S::Bool, _)) {
        return Ok(b);
    }
    if matches!((a, b), (_, S::Bool)) {
        return Ok(a);
    }
    if a as u8 == b as u8 {
        return Ok(a);
    }

    // Verified types absorb real/int numerics, never silently mix with each other or Complex.
    if matches!(a, S::IntervalF64) || matches!(b, S::IntervalF64) {
        let other = if matches!(a, S::IntervalF64) { b } else { a };
        return match other.kind_class() {
            C::SignedInt | C::UnsignedInt | C::Float => Ok(S::IntervalF64),
            _ => Err(DTypeError::IncompatiblePromotion {
                lhs: a.name(),
                rhs: b.name(),
            }),
        };
    }
    if matches!(a, S::DoubleDouble128) || matches!(b, S::DoubleDouble128) {
        let other = if matches!(a, S::DoubleDouble128) {
            b
        } else {
            a
        };
        return match other.kind_class() {
            C::SignedInt | C::UnsignedInt | C::Float => Ok(S::DoubleDouble128),
            _ => Err(DTypeError::IncompatiblePromotion {
                lhs: a.name(),
                rhs: b.name(),
            }),
        };
    }

    if matches!(a, S::Complex128) || matches!(b, S::Complex128) {
        return Ok(S::Complex128);
    }
    if matches!(a, S::Complex64) || matches!(b, S::Complex64) {
        let other = if matches!(a, S::Complex64) { b } else { a };
        return match other {
            S::Float16 | S::BFloat16 | S::Float32 | S::Fp8E4M3Fn | S::Fp8E5M2 => Ok(S::Complex64),
            S::Float64
            | S::Int8
            | S::Int16
            | S::UInt8
            | S::UInt16
            | S::Int32
            | S::UInt32
            | S::Int64
            | S::UInt64 => match other {
                S::Int8 | S::Int16 | S::UInt8 | S::UInt16 => Ok(S::Complex64),
                _ => Ok(S::Complex128),
            },
            _ => Err(DTypeError::IncompatiblePromotion {
                lhs: a.name(),
                rhs: b.name(),
            }),
        };
    }

    promote_real_or_int(a, b)
}

const fn promote_real_or_int(a: ScalarKind, b: ScalarKind) -> Result<ScalarKind, DTypeError> {
    use KindClass as C;
    use ScalarKind as S;

    match (a.kind_class(), b.kind_class()) {
        (C::SignedInt, C::SignedInt) => Ok(max_signed(a, b)),
        (C::UnsignedInt, C::UnsignedInt) => Ok(max_unsigned(a, b)),
        (C::SignedInt, C::UnsignedInt) => promote_signed_unsigned(a, b),
        (C::UnsignedInt, C::SignedInt) => promote_signed_unsigned(b, a),
        (C::Float8, C::Float8) => Ok(S::Float16),
        (C::Float8, C::Float) => Ok(max_float(S::Float16, b)),
        (C::Float, C::Float8) => Ok(max_float(a, S::Float16)),
        (C::Float, C::Float) => Ok(max_float(a, b)),
        (C::Float, C::SignedInt | C::UnsignedInt) => Ok(promote_float_int(a, b)),
        (C::SignedInt | C::UnsignedInt, C::Float) => Ok(promote_float_int(b, a)),
        (C::Float8, C::SignedInt | C::UnsignedInt) => Ok(promote_float_int(S::Float16, b)),
        (C::SignedInt | C::UnsignedInt, C::Float8) => Ok(promote_float_int(S::Float16, a)),
        _ => Err(DTypeError::IncompatiblePromotion {
            lhs: a.name(),
            rhs: b.name(),
        }),
    }
}

const fn max_signed(a: ScalarKind, b: ScalarKind) -> ScalarKind {
    use ScalarKind as S;
    let wa = a.byte_size();
    let wb = b.byte_size();
    match (wa, wb) {
        (Some(x), Some(y)) if x >= y => a,
        (Some(_), Some(_)) => b,
        _ => S::Int64,
    }
}

const fn max_unsigned(a: ScalarKind, b: ScalarKind) -> ScalarKind {
    use ScalarKind as S;
    match (a.byte_size(), b.byte_size()) {
        (Some(x), Some(y)) if x >= y => a,
        (Some(_), Some(_)) => b,
        _ => S::UInt64,
    }
}

const fn promote_signed_unsigned(s: ScalarKind, u: ScalarKind) -> Result<ScalarKind, DTypeError> {
    use ScalarKind as S;
    let needed = match u {
        S::UInt8 => S::Int16,
        S::UInt16 => S::Int32,
        S::UInt32 => S::Int64,
        // Array API strict rule: `u64` + any signed integer is forbidden (never silently f64).
        _ => {
            return Err(DTypeError::IncompatiblePromotion {
                lhs: s.name(),
                rhs: u.name(),
            });
        }
    };
    Ok(max_signed(s, needed))
}

const fn max_float(a: ScalarKind, b: ScalarKind) -> ScalarKind {
    use ScalarKind as S;
    match (a, b) {
        (S::Float64, _) | (_, S::Float64) => S::Float64,
        (S::Float32, _)
        | (_, S::Float32)
        | (S::Float16, S::BFloat16)
        | (S::BFloat16, S::Float16) => S::Float32,
        (S::BFloat16, _) | (_, S::BFloat16) => S::BFloat16,
        _ => S::Float16,
    }
}

const fn promote_float_int(f: ScalarKind, i: ScalarKind) -> ScalarKind {
    use ScalarKind as S;
    match (f, i) {
        (S::Float32, S::Int8 | S::UInt8 | S::Int16 | S::UInt16)
        | (S::Float16 | S::BFloat16, S::Int16 | S::UInt16) => S::Float32,
        (S::Float16, S::Int8 | S::UInt8) => S::Float16,
        // Every Int8 (-128..=127) and UInt8 (0..=255) is exact in BF16 (8-bit significand).
        (S::BFloat16, S::Int8 | S::UInt8) => S::BFloat16,
        _ => S::Float64,
    }
}
