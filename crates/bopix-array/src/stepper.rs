//! Safe pure-Rust internal coordinate stepper used in Phase 1 prior to Phase 2 `bopix-iter`.

use alloc::vec;
use alloc::vec::Vec;

use bopix_error::ArrayError;

/// Computes the byte offset for a single coordinate vector using checked `i128` arithmetic.
pub(crate) fn coord_byte_offset(
    base_offset: usize,
    coords: &[usize],
    strides: &[isize],
) -> Result<usize, ArrayError> {
    let mut acc = base_offset as i128;
    for (&c, &s) in coords.iter().zip(strides.iter()) {
        let delta = (c as i128)
            .checked_mul(s as i128)
            .ok_or(ArrayError::InvalidShape {
                reason: "coordinate byte offset overflowed i128",
            })?;
        acc = acc.checked_add(delta).ok_or(ArrayError::InvalidShape {
            reason: "coordinate byte offset overflowed i128",
        })?;
    }
    usize::try_from(acc).map_err(|_| ArrayError::InvalidShape {
        reason: "negative or oversized coordinate byte offset",
    })
}

/// Advances an odometer coordinate vector in row-major order; returns `false` on completion.
#[inline]
pub(crate) fn advance_coords(coords: &mut [usize], shape: &[usize]) -> bool {
    for i in (0..shape.len()).rev() {
        coords[i] += 1;
        if coords[i] < shape[i] {
            return true;
        }
        coords[i] = 0;
    }
    false
}

/// Copies all elements in logical row-major order from a strided view into a dense buffer.
pub(crate) fn copy_strided_to_contiguous(
    src: &[u8],
    src_offset: usize,
    shape: &[usize],
    strides: &[isize],
    item_size: usize,
    dst: &mut [u8],
) -> Result<(), ArrayError> {
    if shape.contains(&0) {
        return Ok(());
    }
    if shape.is_empty() {
        let end = src_offset
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "scalar byte end overflow",
            })?;
        dst[..item_size].copy_from_slice(&src[src_offset..end]);
        return Ok(());
    }
    let mut coords: Vec<usize> = vec![0usize; shape.len()];
    let mut dst_pos = 0usize;
    loop {
        let off = coord_byte_offset(src_offset, &coords, strides)?;
        dst[dst_pos..dst_pos + item_size].copy_from_slice(&src[off..off + item_size]);
        dst_pos += item_size;
        if !advance_coords(&mut coords, shape) {
            break;
        }
    }
    Ok(())
}
