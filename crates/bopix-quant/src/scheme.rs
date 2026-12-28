//! Quantization format, granularity, scale dtype, and panel layout descriptors.

use bopix_error::QuantError;

/// Supported sub-byte and 8-bit floating-point storage formats.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum QuantFormat {
    /// 2-bit two's complement (`[-2, 1]`, symmetric `[-1, 1]`), 4 values per byte.
    Int2,
    /// 4-bit two's complement (`[-8, 7]`, symmetric `[-7, 7]`), 2 values per byte.
    Int4,
    /// 4-bit unsigned (`[0, 15]`), 2 values per byte.
    UInt4,
    /// OCP FP8 `E4M3FN` (bias 7, max finite `448.0`), 1 value per byte.
    Fp8E4M3Fn,
    /// OCP FP8 `E5M2` (bias 15, max finite `57344.0`), 1 value per byte.
    Fp8E5M2,
}

impl QuantFormat {
    /// Number of quantized elements packed per byte.
    #[inline]
    #[must_use]
    pub const fn vals_per_byte(self) -> usize {
        match self {
            Self::Int2 => 4,
            Self::Int4 | Self::UInt4 => 2,
            Self::Fp8E4M3Fn | Self::Fp8E5M2 => 1,
        }
    }

    /// Returns `(qmin, qmax)` for integer formats (`None` for FP8 formats).
    #[inline]
    #[must_use]
    pub const fn int_range(self, mode: ZeroPointMode) -> Option<(i8, i8)> {
        match (self, mode) {
            (Self::Int2, ZeroPointMode::Symmetric) => Some((-1, 1)),
            (Self::Int2, ZeroPointMode::Asymmetric) => Some((-2, 1)),
            (Self::Int4, ZeroPointMode::Symmetric) => Some((-7, 7)),
            (Self::Int4, ZeroPointMode::Asymmetric) => Some((-8, 7)),
            (Self::UInt4, ZeroPointMode::Asymmetric) => Some((0, 15)),
            (Self::UInt4, ZeroPointMode::Symmetric) | (Self::Fp8E4M3Fn | Self::Fp8E5M2, _) => None,
        }
    }

    /// Validates whether `mode` is supported by this format.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError::UnsupportedScheme`] for `UInt4 + Symmetric` and
    /// `Fp8E4M3Fn | Fp8E5M2 + Asymmetric`.
    pub const fn validate_mode(self, mode: ZeroPointMode) -> Result<(), QuantError> {
        match (self, mode) {
            (Self::UInt4, ZeroPointMode::Symmetric) => Err(QuantError::UnsupportedScheme {
                reason: "uint4 does not support symmetric quantization",
            }),
            (Self::Fp8E4M3Fn | Self::Fp8E5M2, ZeroPointMode::Asymmetric) => {
                Err(QuantError::UnsupportedScheme {
                    reason: "fp8 formats do not support asymmetric zero-point quantization",
                })
            }
            _ => Ok(()),
        }
    }

    /// Returns maximum finite representable magnitude for FP8 formats.
    #[inline]
    #[must_use]
    pub const fn fp8_max_finite(self) -> Option<f32> {
        match self {
            Self::Fp8E4M3Fn => Some(448.0),
            Self::Fp8E5M2 => Some(57_344.0),
            _ => None,
        }
    }
}

/// Zero-point symmetry mode.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ZeroPointMode {
    /// Zero-point fixed at `0` (no zero-point buffer stored).
    Symmetric,
    /// Per-group integer zero-point stored alongside scales.
    Asymmetric,
}

/// Precision used to persist per-group/channel scale factors.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ScaleDType {
    /// IEEE binary16 scale (2 bytes).
    F16,
    /// `BFloat16` scale (2 bytes).
    Bf16,
    /// IEEE binary32 scale (4 bytes).
    F32,
}

impl ScaleDType {
    /// Byte size per stored scale element.
    #[inline]
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Scale sharing granularity across logical tensor elements.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum QuantGranularity {
    /// Single scale (and optional zero-point) for the entire tensor.
    PerTensor,
    /// One scale per slice along `axis`.
    PerChannel {
        /// Normalized channel axis index.
        axis: usize,
    },
    /// Contiguous groups along the innermost axis (standard: 32, 64, 128).
    BlockWise {
        /// Elements per quantization group (`>= 1`).
        group_size: usize,
    },
}

/// Memory ordering contract for packed quantized bytes.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum PackedPanelLayout {
    /// Logical row-major LSB-first contiguous packing.
    LinearRowMajor,
    /// Pre-interleaved panel contract consumed by Phase 5 BLIS register-dequant microkernels.
    NibbleInterleaved {
        /// Panel column tile width (`>= 1`).
        nr: usize,
        /// Panel K tile depth (`>= 1`).
        k_pack: usize,
    },
}
