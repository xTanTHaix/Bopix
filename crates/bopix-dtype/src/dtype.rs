//! Top-level [`DType`] descriptor and canonical `Bool` byte validators.

use alloc::sync::Arc;
use core::fmt;

use bopix_error::DTypeError;

use crate::byte_order::ByteOrder;
use crate::scalar_kind::ScalarKind;
use crate::string_slot::STRING_SLOT_SIZE;
use crate::structured::StructLayout;

/// Compact dtype descriptor with zero-heap fast path for all primitive and verified types.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub enum DType {
    /// Numeric, bool, FP8, sub-byte, or verified scalar kind with explicit byte order.
    Scalar {
        /// Element kind discriminant.
        kind: ScalarKind,
        /// Byte order (always normalized to `Little` for 1-byte / sub-byte types).
        order: ByteOrder,
    },
    /// Fixed 16-byte SSO UTF-8 string slot backed by an array-owned arena.
    StringUtf8,
    /// Structured record type sharing an immutable layout descriptor via `Arc`.
    Structured(Arc<StructLayout>),
}

impl DType {
    /// Constructs a native-endian scalar dtype.
    #[inline]
    #[must_use]
    pub const fn scalar_native(kind: ScalarKind) -> Self {
        let order = if kind.is_endian_invariant() {
            ByteOrder::Little
        } else {
            ByteOrder::NATIVE
        };
        Self::Scalar { kind, order }
    }

    /// Constructs a scalar dtype with explicit byte order (normalizing 1-byte kinds to `Little`).
    #[inline]
    #[must_use]
    pub const fn scalar_with_order(kind: ScalarKind, order: ByteOrder) -> Self {
        let normalized = if kind.is_endian_invariant() {
            ByteOrder::Little
        } else {
            order
        };
        Self::Scalar {
            kind,
            order: normalized,
        }
    }

    /// Constructs a structured dtype from an immutable layout descriptor.
    #[inline]
    #[must_use]
    pub fn structured(layout: StructLayout) -> Self {
        Self::Structured(Arc::new(layout))
    }

    /// Converts scalar byte order to native while preserving `StringUtf8` and `Structured`.
    #[inline]
    #[must_use]
    pub fn into_native_if_scalar(self) -> Self {
        match self {
            Self::Scalar { kind, .. } => Self::scalar_native(kind),
            other => other,
        }
    }

    /// Returns the short canonical kind label.
    #[inline]
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Scalar { kind, .. } => kind.name(),
            Self::StringUtf8 => "string_utf8",
            Self::Structured(_) => "structured",
        }
    }

    /// Returns `ScalarKind` tag.
    #[inline]
    #[must_use]
    pub const fn scalar_kind(&self) -> ScalarKind {
        match self {
            Self::Scalar { kind, .. } => *kind,
            Self::StringUtf8 => ScalarKind::StringUtf8,
            Self::Structured(_) => ScalarKind::Structured,
        }
    }

    /// Returns the element byte size (`None` for packed sub-byte kinds).
    #[inline]
    #[must_use]
    pub fn item_size(&self) -> Option<usize> {
        match self {
            Self::Scalar { kind, .. } => kind.byte_size(),
            Self::StringUtf8 => Some(STRING_SLOT_SIZE),
            Self::Structured(layout) => Some(layout.item_size()),
        }
    }

    /// Returns required byte alignment.
    #[inline]
    #[must_use]
    pub fn align(&self) -> usize {
        match self {
            Self::Scalar { kind, .. } => kind.align(),
            Self::StringUtf8 => 8,
            Self::Structured(layout) => layout.align(),
        }
    }

    /// Returns explicit byte order for scalar types (`Little` for strings/structs).
    #[inline]
    #[must_use]
    pub const fn byte_order(&self) -> ByteOrder {
        match self {
            Self::Scalar { order, .. } => *order,
            Self::StringUtf8 | Self::Structured(_) => ByteOrder::Little,
        }
    }

    /// Returns `true` when `self` requires byte-swapping to match host endianness.
    #[inline]
    #[must_use]
    pub fn needs_endian_swap(&self) -> bool {
        match self {
            Self::Scalar { kind, order } => !kind.is_endian_invariant() && !order.is_native(),
            Self::StringUtf8 => false,
            Self::Structured(layout) => layout.fields().iter().any(|f| f.dtype.needs_endian_swap()),
        }
    }

    /// Returns a copy with all scalar byte orders set to `order` (recursing into structs).
    #[must_use]
    pub fn with_byte_order(&self, order: ByteOrder) -> Self {
        match self {
            Self::Scalar { kind, .. } => Self::scalar_with_order(*kind, order),
            Self::StringUtf8 => Self::StringUtf8,
            Self::Structured(layout) => Self::Structured(Arc::new(layout.with_byte_order(order))),
        }
    }

    /// Convenience constant helper for `bool`.
    pub const BOOL: Self = Self::scalar_native(ScalarKind::Bool);
    /// Convenience constant helper for `int8`.
    pub const I8: Self = Self::scalar_native(ScalarKind::Int8);
    /// Convenience constant helper for `int16`.
    pub const I16: Self = Self::scalar_native(ScalarKind::Int16);
    /// Convenience constant helper for `int32`.
    pub const I32: Self = Self::scalar_native(ScalarKind::Int32);
    /// Convenience constant helper for `int64`.
    pub const I64: Self = Self::scalar_native(ScalarKind::Int64);
    /// Convenience constant helper for `uint8`.
    pub const U8: Self = Self::scalar_native(ScalarKind::UInt8);
    /// Convenience constant helper for `uint16`.
    pub const U16: Self = Self::scalar_native(ScalarKind::UInt16);
    /// Convenience constant helper for `uint32`.
    pub const U32: Self = Self::scalar_native(ScalarKind::UInt32);
    /// Convenience constant helper for `uint64`.
    pub const U64: Self = Self::scalar_native(ScalarKind::UInt64);
    /// Convenience constant helper for `float16`.
    pub const F16: Self = Self::scalar_native(ScalarKind::Float16);
    /// Convenience constant helper for `bfloat16`.
    pub const BF16: Self = Self::scalar_native(ScalarKind::BFloat16);
    /// Convenience constant helper for `float32`.
    pub const F32: Self = Self::scalar_native(ScalarKind::Float32);
    /// Convenience constant helper for `float64`.
    pub const F64: Self = Self::scalar_native(ScalarKind::Float64);
    /// Convenience constant helper for `complex64`.
    pub const C64: Self = Self::scalar_native(ScalarKind::Complex64);
    /// Convenience constant helper for `complex128`.
    pub const C128: Self = Self::scalar_native(ScalarKind::Complex128);
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar { kind, order } => {
                if kind.is_endian_invariant() {
                    write!(f, "{}", kind.name())
                } else {
                    write!(f, "{}{}", order.as_char(), kind.name())
                }
            }
            Self::StringUtf8 => write!(f, "string_utf8"),
            Self::Structured(layout) => {
                write!(
                    f,
                    "struct[size={}, align={}]",
                    layout.item_size(),
                    layout.align()
                )
            }
        }
    }
}

/// Validates that a raw boolean byte is canonical (`0x00` or `0x01`).
///
/// # Errors
///
/// Returns [`DTypeError::InvalidBoolByte`] for any value `>= 2`.
#[inline]
pub const fn validate_bool_byte(byte: u8) -> Result<bool, DTypeError> {
    match byte {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(DTypeError::InvalidBoolByte { byte }),
    }
}

/// Validates every byte in a raw canonical boolean buffer.
///
/// # Errors
///
/// Returns [`DTypeError::InvalidBoolByte`] at the first invalid byte.
pub fn validate_bool_slice(bytes: &[u8]) -> Result<(), DTypeError> {
    let chunks = bytes.chunks_exact(64);
    let remainder = chunks.remainder();
    for chunk in chunks {
        // OR-reduce each 64 B chunk without branching; any byte >= 2 sets a bit above bit 0.
        let mut acc = 0u8;
        for &b in chunk {
            acc |= b;
        }
        if acc > 1 {
            // Re-scan only the offending chunk to return the exact first invalid byte.
            for &b in chunk {
                let _ = validate_bool_byte(b)?;
            }
        }
    }
    for &b in remainder {
        let _ = validate_bool_byte(b)?;
    }
    Ok(())
}
