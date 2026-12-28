//! Fixed-discriminant `ScalarKind` registry with bijective `u16` wire IDs (`BUG-RS-008`)
//! and `DLPack` v1.0 dtype mapping (`BUG-RS-010`).

use bopix_error::DTypeError;

/// `DLPack` `DLDataType` descriptor matching `dlpack.h` (`BUG-RS-010`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(C)]
pub struct DLDataType {
    /// `kDLInt=0`, `kDLUInt=1`, `kDLFloat=2`, `kDLBfloat=4`, `kDLComplex=5`, `kDLBool=6`.
    pub code: u8,
    /// Bit width of a single element.
    pub bits: u8,
    /// Vector lanes (always `1` for scalar arrays).
    pub lanes: u16,
}

/// High-level semantic category governing casting and promotion rules.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum KindClass {
    /// Canonical boolean (`0x00` / `0x01`).
    Bool,
    /// Two's-complement signed integer.
    SignedInt,
    /// Unsigned integer.
    UnsignedInt,
    /// IEEE floating-point or `BFloat16`.
    Float,
    /// Interleaved complex pair `(re, im)`.
    Complex,
    /// Packed sub-byte signed integer (`int2`, `int4`).
    SubByteSigned,
    /// Packed sub-byte unsigned integer (`uint4`).
    SubByteUnsigned,
    /// 8-bit OCP floating-point (`E4M3FN`, `E5M2`).
    Float8,
    /// Verified numerics metadata types (arithmetic lives in Phase 2 `bopix-verified`).
    Verified,
    /// Composite structured record.
    Structured,
    /// Fixed 16-byte SSO UTF-8 string slot + arena.
    String,
}

/// Compact 1-byte discriminant identifying every supported `bopix` element kind.
///
/// Wire IDs returned by [`Self::to_wire_id`] are permanently frozen and bijective; never replace
/// them with a hasher or enum ordinal (`BUG-RS-008`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum ScalarKind {
    /// Canonical boolean (`0x00`/`0x01`).
    Bool,
    /// 8-bit signed integer.
    Int8,
    /// 16-bit signed integer.
    Int16,
    /// 32-bit signed integer.
    Int32,
    /// 64-bit signed integer.
    Int64,
    /// 8-bit unsigned integer.
    UInt8,
    /// 16-bit unsigned integer.
    UInt16,
    /// 32-bit unsigned integer.
    UInt32,
    /// 64-bit unsigned integer.
    UInt64,
    /// IEEE 754 binary16.
    Float16,
    /// Brain Float16 (1 sign, 8 exponent, 7 mantissa).
    BFloat16,
    /// IEEE 754 binary32.
    Float32,
    /// IEEE 754 binary64.
    Float64,
    /// Complex pair of IEEE binary32 `(re, im)`.
    Complex64,
    /// Complex pair of IEEE binary64 `(re, im)`.
    Complex128,
    /// Packed 2-bit signed integer `[-2, 1]`.
    Int2,
    /// Packed 4-bit signed integer `[-8, 7]`.
    Int4,
    /// Packed 4-bit unsigned integer `[0, 15]`.
    UInt4,
    /// OCP FP8 `E4M3FN` (bias 7, max 448, no inf, NaN `0x7F`/`0xFF`).
    Fp8E4M3Fn,
    /// OCP FP8 `E5M2` (bias 15, max 57344, inf `0x7C`/`0xFC`).
    Fp8E5M2,
    /// IEEE 1788 interval metadata `(lo: f64, hi: f64)` — kernels added in Phase 2.
    IntervalF64,
    /// Software double-double metadata `(hi: f64, lo: f64)` — kernels added in Phase 2.
    DoubleDouble128,
    /// Sentinel tag representing a composite structured dtype.
    Structured,
    /// Sentinel tag representing `StringDType` UTF-8 SSO slots.
    StringUtf8,
}

impl ScalarKind {
    /// Complete ordered list of all 24 defined kinds for exhaustive testing.
    pub const ALL: [Self; 24] = [
        Self::Bool,
        Self::Int8,
        Self::Int16,
        Self::Int32,
        Self::Int64,
        Self::UInt8,
        Self::UInt16,
        Self::UInt32,
        Self::UInt64,
        Self::Float16,
        Self::BFloat16,
        Self::Float32,
        Self::Float64,
        Self::Complex64,
        Self::Complex128,
        Self::Int2,
        Self::Int4,
        Self::UInt4,
        Self::Fp8E4M3Fn,
        Self::Fp8E5M2,
        Self::IntervalF64,
        Self::DoubleDouble128,
        Self::Structured,
        Self::StringUtf8,
    ];

    /// Returns the permanent bijective `u16` wire identifier (`BUG-RS-008`).
    #[inline]
    #[must_use]
    pub const fn to_wire_id(self) -> u16 {
        match self {
            Self::Bool => 1,
            Self::Int8 => 10,
            Self::Int16 => 11,
            Self::Int32 => 12,
            Self::Int64 => 13,
            Self::UInt8 => 20,
            Self::UInt16 => 21,
            Self::UInt32 => 22,
            Self::UInt64 => 23,
            Self::Float16 => 30,
            Self::BFloat16 => 31,
            Self::Float32 => 32,
            Self::Float64 => 33,
            Self::Complex64 => 40,
            Self::Complex128 => 41,
            Self::Int2 => 100,
            Self::Int4 => 101,
            Self::UInt4 => 102,
            Self::Fp8E4M3Fn => 110,
            Self::Fp8E5M2 => 111,
            Self::IntervalF64 => 200,
            Self::DoubleDouble128 => 201,
            Self::Structured => 1000,
            Self::StringUtf8 => 1001,
        }
    }

    /// Reconstructs a `ScalarKind` from its permanent wire identifier.
    ///
    /// # Errors
    ///
    /// Returns [`DTypeError::UnknownWireId`] for unrecognized values.
    #[inline]
    pub const fn from_wire_id(wire_id: u16) -> Result<Self, DTypeError> {
        let kind = match wire_id {
            1 => Self::Bool,
            10 => Self::Int8,
            11 => Self::Int16,
            12 => Self::Int32,
            13 => Self::Int64,
            20 => Self::UInt8,
            21 => Self::UInt16,
            22 => Self::UInt32,
            23 => Self::UInt64,
            30 => Self::Float16,
            31 => Self::BFloat16,
            32 => Self::Float32,
            33 => Self::Float64,
            40 => Self::Complex64,
            41 => Self::Complex128,
            100 => Self::Int2,
            101 => Self::Int4,
            102 => Self::UInt4,
            110 => Self::Fp8E4M3Fn,
            111 => Self::Fp8E5M2,
            200 => Self::IntervalF64,
            201 => Self::DoubleDouble128,
            1000 => Self::Structured,
            1001 => Self::StringUtf8,
            _ => return Err(DTypeError::UnknownWireId { wire_id }),
        };
        Ok(kind)
    }

    /// Returns the short canonical type name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::UInt8 => "uint8",
            Self::UInt16 => "uint16",
            Self::UInt32 => "uint32",
            Self::UInt64 => "uint64",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Complex64 => "complex64",
            Self::Complex128 => "complex128",
            Self::Int2 => "int2",
            Self::Int4 => "int4",
            Self::UInt4 => "uint4",
            Self::Fp8E4M3Fn => "fp8_e4m3fn",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::IntervalF64 => "interval_f64",
            Self::DoubleDouble128 => "f128_dd",
            Self::Structured => "structured",
            Self::StringUtf8 => "string_utf8",
        }
    }

    /// Returns semantic category for promotion and casting.
    #[inline]
    #[must_use]
    pub const fn kind_class(self) -> KindClass {
        match self {
            Self::Bool => KindClass::Bool,
            Self::Int8 | Self::Int16 | Self::Int32 | Self::Int64 => KindClass::SignedInt,
            Self::UInt8 | Self::UInt16 | Self::UInt32 | Self::UInt64 => KindClass::UnsignedInt,
            Self::Float16 | Self::BFloat16 | Self::Float32 | Self::Float64 => KindClass::Float,
            Self::Complex64 | Self::Complex128 => KindClass::Complex,
            Self::Int2 | Self::Int4 => KindClass::SubByteSigned,
            Self::UInt4 => KindClass::SubByteUnsigned,
            Self::Fp8E4M3Fn | Self::Fp8E5M2 => KindClass::Float8,
            Self::IntervalF64 | Self::DoubleDouble128 => KindClass::Verified,
            Self::Structured => KindClass::Structured,
            Self::StringUtf8 => KindClass::String,
        }
    }

    /// Returns element byte size for byte-addressable dense types (`None` for sub-byte / struct).
    #[inline]
    #[must_use]
    pub const fn byte_size(self) -> Option<usize> {
        match self {
            Self::Bool | Self::Int8 | Self::UInt8 | Self::Fp8E4M3Fn | Self::Fp8E5M2 => Some(1),
            Self::Int16 | Self::UInt16 | Self::Float16 | Self::BFloat16 => Some(2),
            Self::Int32 | Self::UInt32 | Self::Float32 => Some(4),
            Self::Int64 | Self::UInt64 | Self::Float64 | Self::Complex64 => Some(8),
            Self::Complex128 | Self::IntervalF64 | Self::DoubleDouble128 | Self::StringUtf8 => {
                Some(16)
            }
            Self::Int2 | Self::Int4 | Self::UInt4 | Self::Structured => None,
        }
    }

    /// Returns natural element alignment in bytes for byte-addressable types.
    #[inline]
    #[must_use]
    pub const fn align(self) -> usize {
        match self {
            Self::Bool
            | Self::Int8
            | Self::UInt8
            | Self::Int2
            | Self::Int4
            | Self::UInt4
            | Self::Fp8E4M3Fn
            | Self::Fp8E5M2
            | Self::Structured => 1,
            Self::Int16 | Self::UInt16 | Self::Float16 | Self::BFloat16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 | Self::Complex64 => 4,
            Self::Int64
            | Self::UInt64
            | Self::Float64
            | Self::Complex128
            | Self::IntervalF64
            | Self::DoubleDouble128
            | Self::StringUtf8 => 8,
        }
    }

    /// Returns `true` for packed sub-byte formats (`int2`, `int4`, `uint4`).
    #[inline]
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        matches!(self, Self::Int2 | Self::Int4 | Self::UInt4)
    }

    /// Returns `true` for byte-order-invariant 1-byte or sub-byte types.
    #[inline]
    #[must_use]
    pub const fn is_endian_invariant(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::Int8
                | Self::UInt8
                | Self::Int2
                | Self::Int4
                | Self::UInt4
                | Self::Fp8E4M3Fn
                | Self::Fp8E5M2
                | Self::StringUtf8
        )
    }

    /// Returns `true` when `self` supports dense strided `NdArray` storage directly.
    #[inline]
    #[must_use]
    pub const fn is_dense_array_kind(self) -> bool {
        !self.is_sub_byte()
    }

    /// Maps standard numeric types to `DLPack` v1.0 `DLDataType` (`BUG-RS-010`).
    #[inline]
    #[must_use]
    pub const fn to_dlpack(self) -> Option<DLDataType> {
        let dt = match self {
            Self::Bool => DLDataType {
                code: 6,
                bits: 8,
                lanes: 1,
            },
            Self::Int8 => DLDataType {
                code: 0,
                bits: 8,
                lanes: 1,
            },
            Self::Int16 => DLDataType {
                code: 0,
                bits: 16,
                lanes: 1,
            },
            Self::Int32 => DLDataType {
                code: 0,
                bits: 32,
                lanes: 1,
            },
            Self::Int64 => DLDataType {
                code: 0,
                bits: 64,
                lanes: 1,
            },
            Self::UInt8 => DLDataType {
                code: 1,
                bits: 8,
                lanes: 1,
            },
            Self::UInt16 => DLDataType {
                code: 1,
                bits: 16,
                lanes: 1,
            },
            Self::UInt32 => DLDataType {
                code: 1,
                bits: 32,
                lanes: 1,
            },
            Self::UInt64 => DLDataType {
                code: 1,
                bits: 64,
                lanes: 1,
            },
            Self::Float16 => DLDataType {
                code: 2,
                bits: 16,
                lanes: 1,
            },
            Self::BFloat16 => DLDataType {
                code: 4,
                bits: 16,
                lanes: 1,
            },
            Self::Float32 => DLDataType {
                code: 2,
                bits: 32,
                lanes: 1,
            },
            Self::Float64 => DLDataType {
                code: 2,
                bits: 64,
                lanes: 1,
            },
            Self::Complex64 => DLDataType {
                code: 5,
                bits: 64,
                lanes: 1,
            },
            Self::Complex128 => DLDataType {
                code: 5,
                bits: 128,
                lanes: 1,
            },
            Self::Int2
            | Self::Int4
            | Self::UInt4
            | Self::Fp8E4M3Fn
            | Self::Fp8E5M2
            | Self::IntervalF64
            | Self::DoubleDouble128
            | Self::Structured
            | Self::StringUtf8 => return None,
        };
        Some(dt)
    }
}
