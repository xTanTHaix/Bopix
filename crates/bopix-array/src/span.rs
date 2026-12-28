//! Checked `i128` byte-span / bounding-box math and C/F stride constructors.

use alloc::vec;
use alloc::vec::Vec;

use bopix_error::ArrayError;

/// Inclusive-exclusive byte span `[min_byte, max_byte_excl)` touched by an array view.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ByteSpan {
    /// Lowest byte offset accessed (inclusive).
    pub min_byte: usize,
    /// Highest byte offset accessed (exclusive).
    pub max_byte_excl: usize,
}

/// Computes checked byte bounds supporting negative strides, zero strides, and empty arrays.
///
/// Returns `Ok(None)` when any axis has length `0` (empty arrays touch zero bytes and allow
/// `offset_bytes == buffer_len` as a one-past-end view).
///
/// # Errors
///
/// Returns [`ArrayError`] on length mismatch, zero `item_size`, arithmetic overflow, or OOB span.
pub fn compute_byte_span(
    offset_bytes: usize,
    dims: &[usize],
    strides: &[isize],
    item_size: usize,
    buffer_len: usize,
) -> Result<Option<ByteSpan>, ArrayError> {
    if dims.len() != strides.len() {
        return Err(ArrayError::ShapeStrideLenMismatch {
            shape_len: dims.len(),
            stride_len: strides.len(),
        });
    }
    if item_size == 0 {
        return Err(ArrayError::InvalidShape {
            reason: "item_size must be positive",
        });
    }
    if dims.contains(&0) {
        if offset_bytes > buffer_len {
            return Err(ArrayError::OffsetOutOfBounds {
                min_byte: offset_bytes as i128,
                max_byte: offset_bytes as i128,
                capacity: buffer_len,
            });
        }
        return Ok(None);
    }

    let mut min_rel: i128 = 0;
    let mut max_rel: i128 = 0;
    for (&dim, &stride) in dims.iter().zip(strides.iter()) {
        if dim == 1 || stride == 0 {
            continue;
        }
        let extent = (dim as i128) - 1;
        let delta = extent
            .checked_mul(stride as i128)
            .ok_or(ArrayError::InvalidShape {
                reason: "stride span overflowed i128",
            })?;
        if delta >= 0 {
            max_rel = max_rel.checked_add(delta).ok_or(ArrayError::InvalidShape {
                reason: "positive stride span overflowed i128",
            })?;
        } else {
            min_rel = min_rel.checked_add(delta).ok_or(ArrayError::InvalidShape {
                reason: "negative stride span overflowed i128",
            })?;
        }
    }

    let base = offset_bytes as i128;
    let abs_min = base.checked_add(min_rel).ok_or(ArrayError::InvalidShape {
        reason: "base offset underflowed i128",
    })?;
    let abs_max_excl = base
        .checked_add(max_rel)
        .and_then(|v| v.checked_add(item_size as i128))
        .ok_or(ArrayError::InvalidShape {
            reason: "max offset overflowed i128",
        })?;

    if abs_min < 0 || abs_max_excl > (buffer_len as i128) {
        return Err(ArrayError::OffsetOutOfBounds {
            min_byte: abs_min,
            max_byte: abs_max_excl,
            capacity: buffer_len,
        });
    }

    let min_byte = usize::try_from(abs_min).map_err(|_| ArrayError::InvalidShape {
        reason: "min_byte out of usize range",
    })?;
    let max_byte_excl = usize::try_from(abs_max_excl).map_err(|_| ArrayError::InvalidShape {
        reason: "max_byte_excl out of usize range",
    })?;
    Ok(Some(ByteSpan {
        min_byte,
        max_byte_excl,
    }))
}

/// Computes row-major (`C`) contiguous byte strides for `shape`.
///
/// # Errors
///
/// Returns [`ArrayError::InvalidShape`] if any stride overflows `isize`.
pub fn compute_c_strides(shape: &[usize], item_size: usize) -> Result<Vec<isize>, ArrayError> {
    let mut strides = vec![0isize; shape.len()];
    let mut acc = isize::try_from(item_size).map_err(|_| ArrayError::InvalidShape {
        reason: "item_size exceeds isize::MAX",
    })?;
    for (i, &dim) in shape.iter().enumerate().rev() {
        strides[i] = acc;
        if dim > 0 {
            let d = isize::try_from(dim).map_err(|_| ArrayError::InvalidShape {
                reason: "dimension exceeds isize::MAX",
            })?;
            // Avoid failing empty trailing dimensions; only multiply active strides.
            if i > 0 {
                acc = acc.checked_mul(d).ok_or(ArrayError::InvalidShape {
                    reason: "C-stride overflowed isize",
                })?;
            }
        } else {
            acc = isize::try_from(item_size).unwrap_or(1);
        }
    }
    Ok(strides)
}

/// Computes column-major (`F`) contiguous byte strides for `shape`.
///
/// # Errors
///
/// Returns [`ArrayError::InvalidShape`] if any stride overflows `isize`.
pub fn compute_f_strides(shape: &[usize], item_size: usize) -> Result<Vec<isize>, ArrayError> {
    let mut strides = vec![0isize; shape.len()];
    let mut acc = isize::try_from(item_size).map_err(|_| ArrayError::InvalidShape {
        reason: "item_size exceeds isize::MAX",
    })?;
    for (i, &dim) in shape.iter().enumerate() {
        strides[i] = acc;
        if dim > 0 {
            let d = isize::try_from(dim).map_err(|_| ArrayError::InvalidShape {
                reason: "dimension exceeds isize::MAX",
            })?;
            if i + 1 < shape.len() {
                acc = acc.checked_mul(d).ok_or(ArrayError::InvalidShape {
                    reason: "F-stride overflowed isize",
                })?;
            }
        } else {
            acc = isize::try_from(item_size).unwrap_or(1);
        }
    }
    Ok(strides)
}
