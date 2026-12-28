//! Quantization metadata and validated buffer bundle [`QuantTensor`].

use alloc::vec::Vec;

use bopix_dtype::{bf16_to_f32, f16_to_f32};
use bopix_error::QuantError;
use bopix_mem::SharedBuffer;

use crate::packing::{packed_byte_len, validate_tail_padding};
use crate::scheme::{PackedPanelLayout, QuantFormat, QuantGranularity, ScaleDType, ZeroPointMode};

#[inline]
fn read_le_u16_checked(bytes: &[u8], group_index: usize) -> Result<u16, QuantError> {
    let off = group_index
        .checked_mul(2)
        .ok_or(QuantError::ScaleBufferMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
    let end = off.checked_add(2).ok_or(QuantError::ScaleBufferMismatch {
        expected: usize::MAX,
        actual: bytes.len(),
    })?;
    let slice = bytes.get(off..end).ok_or(QuantError::ScaleBufferMismatch {
        expected: end,
        actual: bytes.len(),
    })?;
    let mut arr = [0u8; 2];
    arr.copy_from_slice(slice);
    Ok(u16::from_le_bytes(arr))
}

/// Decodes and validates a single `F32` scale factor without allocating.
#[inline]
pub(crate) fn decode_scale_f32(bytes: &[u8], group_index: usize) -> Result<f32, QuantError> {
    let off = group_index
        .checked_mul(4)
        .ok_or(QuantError::ScaleBufferMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
    let end = off.checked_add(4).ok_or(QuantError::ScaleBufferMismatch {
        expected: usize::MAX,
        actual: bytes.len(),
    })?;
    let slice = bytes.get(off..end).ok_or(QuantError::ScaleBufferMismatch {
        expected: end,
        actual: bytes.len(),
    })?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    let val = f32::from_le_bytes(arr);
    if !val.is_finite() || val <= 0.0 {
        return Err(QuantError::InvalidScaleValue { group_index });
    }
    Ok(val)
}

/// Decodes and validates a single `F16` scale factor without allocating.
#[inline]
pub(crate) fn decode_scale_f16(bytes: &[u8], group_index: usize) -> Result<f32, QuantError> {
    let val = f16_to_f32(read_le_u16_checked(bytes, group_index)?);
    if !val.is_finite() || val <= 0.0 {
        return Err(QuantError::InvalidScaleValue { group_index });
    }
    Ok(val)
}

/// Decodes and validates a single `Bf16` scale factor without allocating.
#[inline]
pub(crate) fn decode_scale_bf16(bytes: &[u8], group_index: usize) -> Result<f32, QuantError> {
    let val = bf16_to_f32(read_le_u16_checked(bytes, group_index)?);
    if !val.is_finite() || val <= 0.0 {
        return Err(QuantError::InvalidScaleValue { group_index });
    }
    Ok(val)
}

/// Structural metadata describing a [`QuantTensor`].
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct QuantMeta {
    /// Logical dense tensor shape.
    pub shape: Vec<usize>,
    /// Bit-packed element format.
    pub format: QuantFormat,
    /// Symmetric vs asymmetric zero-point mode.
    pub zero_mode: ZeroPointMode,
    /// Storage precision for scale factors.
    pub scale_dtype: ScaleDType,
    /// Granularity of scale sharing.
    pub granularity: QuantGranularity,
    /// Ordering of bytes inside `packed`.
    pub panel_layout: PackedPanelLayout,
}

impl QuantMeta {
    /// Computes checked total element count.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError::InvalidGroupSize`] if element count overflows `usize`.
    pub fn numel(&self) -> Result<usize, QuantError> {
        let mut prod = 1usize;
        for &d in &self.shape {
            prod = prod.checked_mul(d).ok_or(QuantError::InvalidGroupSize {
                group_size: d,
                reason: "tensor shape element count overflowed usize",
            })?;
        }
        Ok(prod)
    }

    /// Computes expected number of quantization scale groups.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError`] for zero group size or out-of-range channel axis.
    pub fn group_count(&self) -> Result<usize, QuantError> {
        match self.granularity {
            QuantGranularity::PerTensor => Ok(1),
            QuantGranularity::PerChannel { axis } => {
                if axis >= self.shape.len() {
                    return Err(QuantError::AxisOutOfRange {
                        axis: isize::try_from(axis).unwrap_or(isize::MAX),
                        ndim: self.shape.len(),
                    });
                }
                Ok(self.shape[axis])
            }
            QuantGranularity::BlockWise { group_size } => {
                if group_size == 0 {
                    return Err(QuantError::InvalidGroupSize {
                        group_size,
                        reason: "group_size must be positive",
                    });
                }
                let Some(&cols) = self.shape.last() else {
                    return Ok(1);
                };
                let rows = if self.shape.len() == 1 {
                    1
                } else {
                    let mut r = 1usize;
                    for &d in &self.shape[..self.shape.len() - 1] {
                        r = r.checked_mul(d).ok_or(QuantError::InvalidGroupSize {
                            group_size,
                            reason: "outer row count overflowed usize",
                        })?;
                    }
                    r
                };
                rows.checked_mul(cols.div_ceil(group_size))
                    .ok_or(QuantError::InvalidGroupSize {
                        group_size,
                        reason: "group count overflowed usize",
                    })
            }
        }
    }
}

/// Self-describing quantized tensor with 64-byte-aligned backing buffers.
#[derive(Clone)]
pub struct QuantTensor {
    /// Scheme and shape metadata.
    pub meta: QuantMeta,
    /// Bit-packed weights/activations (`int2`/`int4`/`uint4`/`fp8`).
    pub packed: SharedBuffer,
    /// Scale factors stored in `meta.scale_dtype`.
    pub scales: SharedBuffer,
    /// Integer zero-points (present iff `Asymmetric` on integer formats).
    pub zero_points: Option<SharedBuffer>,
}

impl QuantTensor {
    /// Validates every structural invariant using already-acquired read leases for `packed` and
    /// `scales` to avoid redundant lease acquisitions on hot paths.
    ///
    /// # Errors
    ///
    /// Returns [`QuantError`] describing the first violated invariant.
    pub(crate) fn validate_invariants_with_bytes(
        &self,
        packed_bytes: &[u8],
        scales_bytes: &[u8],
    ) -> Result<(), QuantError> {
        self.meta.format.validate_mode(self.meta.zero_mode)?;
        let numel = self.meta.numel()?;
        let groups = self.meta.group_count()?;

        let (tail_elems, expected_packed) = match self.meta.panel_layout {
            PackedPanelLayout::LinearRowMajor => (numel, packed_byte_len(numel, self.meta.format)),
            PackedPanelLayout::NibbleInterleaved { nr, k_pack } => {
                if nr == 0 || k_pack == 0 {
                    return Err(QuantError::InvalidPanelSpec {
                        reason: "nr and k_pack must be non-zero",
                    });
                }
                if self.meta.shape.len() != 2 {
                    return Err(QuantError::InvalidPanelSpec {
                        reason: "NibbleInterleaved requires a 2-D matrix",
                    });
                }
                let rows = self.meta.shape[0];
                let cols = self.meta.shape[1];
                let padded_elems = rows
                    .div_ceil(k_pack)
                    .checked_mul(k_pack)
                    .and_then(|r| {
                        cols.div_ceil(nr)
                            .checked_mul(nr)
                            .and_then(|c| r.checked_mul(c))
                    })
                    .ok_or(QuantError::InvalidPanelSpec {
                        reason: "panel padded element count overflowed usize",
                    })?;
                (
                    padded_elems,
                    packed_byte_len(padded_elems, self.meta.format),
                )
            }
        };
        if packed_bytes.len() < expected_packed {
            return Err(QuantError::PackedBufferTooSmall {
                expected: expected_packed,
                actual: packed_bytes.len(),
            });
        }

        let expected_scales = groups
            .checked_mul(self.meta.scale_dtype.byte_size())
            .ok_or(QuantError::ScaleBufferMismatch {
                expected: usize::MAX,
                actual: scales_bytes.len(),
            })?;
        if scales_bytes.len() != expected_scales {
            return Err(QuantError::ScaleBufferMismatch {
                expected: expected_scales,
                actual: scales_bytes.len(),
            });
        }

        let needs_zp = self.meta.format.int_range(self.meta.zero_mode).is_some()
            && self.meta.zero_mode == ZeroPointMode::Asymmetric;
        match (needs_zp, &self.zero_points) {
            (true, Some(zp)) if zp.len() == groups => {}
            (true, Some(zp)) => {
                return Err(QuantError::ZeroPointMismatch {
                    expected: groups,
                    actual: zp.len(),
                });
            }
            (true, None) => {
                return Err(QuantError::ZeroPointMismatch {
                    expected: groups,
                    actual: 0,
                });
            }
            (false, Some(zp)) => {
                return Err(QuantError::ZeroPointMismatch {
                    expected: 0,
                    actual: zp.len(),
                });
            }
            (false, None) => {}
        }

        match self.meta.scale_dtype {
            ScaleDType::F32 => {
                for g in 0..groups {
                    decode_scale_f32(scales_bytes, g)?;
                }
            }
            ScaleDType::F16 => {
                for g in 0..groups {
                    decode_scale_f16(scales_bytes, g)?;
                }
            }
            ScaleDType::Bf16 => {
                for g in 0..groups {
                    decode_scale_bf16(scales_bytes, g)?;
                }
            }
        }

        validate_tail_padding(packed_bytes, tail_elems, self.meta.format)?;
        Ok(())
    }

    /// Validates every structural invariant (lengths, mode compatibility, tail padding).
    ///
    /// # Errors
    ///
    /// Returns [`QuantError`] describing the first violated invariant.
    pub fn validate_invariants(&self) -> Result<(), QuantError> {
        let scale_bytes = self.scales.try_begin_read()?;
        let packed_bytes = self.packed.try_begin_read()?;
        self.validate_invariants_with_bytes(&packed_bytes, &scale_bytes)
    }
}
