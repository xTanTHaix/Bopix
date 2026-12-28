//! Internal coordinate, bounds, and byte-slice helpers shared by the iterator modules.

use alloc::vec;
use alloc::vec::Vec;

use bopix_error::{ArrayError, IterError};

/// Builds a structural shape error wrapped in [`IterError`].
#[inline]
pub(crate) fn shape_error(reason: &'static str) -> IterError {
    IterError::Array(ArrayError::InvalidShape { reason })
}

/// Builds an out-of-bounds offset error wrapped in [`IterError`].
#[inline]
pub(crate) fn offset_error() -> IterError {
    IterError::Array(ArrayError::InvalidShape {
        reason: "iterator byte offset escaped backing buffer",
    })
}

/// Advances a row-major coordinate odometer within `shape`; returns `false` on wrap-around.
#[inline]
pub(crate) fn advance_coords(coords: &mut [usize], shape: &[usize]) -> bool {
    for (coord, &dim) in coords.iter_mut().zip(shape.iter()).rev() {
        *coord += 1;
        if *coord < dim {
            return true;
        }
        *coord = 0;
    }
    false
}

/// Visits every row-major coordinate tuple of `shape` (a single empty tuple when `shape` is empty).
pub(crate) fn visit_coords<F>(shape: &[usize], mut visit: F) -> Result<(), IterError>
where
    F: FnMut(&[usize]) -> Result<(), IterError>,
{
    if shape.contains(&0) {
        return Ok(());
    }
    if shape.is_empty() {
        return visit(&[]);
    }
    let mut coords = vec![0usize; shape.len()];
    loop {
        visit(&coords)?;
        if !advance_coords(&mut coords, shape) {
            break;
        }
    }
    Ok(())
}

/// Normalizes a possibly negative axis against `ndim`.
pub(crate) fn normalize_axis(axis: isize, ndim: usize) -> Result<usize, IterError> {
    let n = i128::try_from(ndim).map_err(|_| ArrayError::InvalidAxis { axis, ndim })?;
    let a = axis as i128;
    let norm = if a < 0 { a + n } else { a };
    if norm < 0 || norm >= n {
        return Err(IterError::Array(ArrayError::InvalidAxis { axis, ndim }));
    }
    usize::try_from(norm).map_err(|_| IterError::Array(ArrayError::InvalidAxis { axis, ndim }))
}

/// Normalizes a signed element index against `dim`, returning `E0209` when out of range.
pub(crate) fn normalize_index(axis: usize, index: isize, dim: usize) -> Result<usize, IterError> {
    let d = i128::try_from(dim).unwrap_or(0);
    let i = index as i128;
    let norm = if i < 0 { i + d } else { i };
    if norm < 0 || norm >= d {
        return Err(IterError::Array(ArrayError::IndexOutOfBounds {
            axis,
            index,
            dim,
        }));
    }
    usize::try_from(norm)
        .map_err(|_| IterError::Array(ArrayError::IndexOutOfBounds { axis, index, dim }))
}

/// Copies `src` into the leading bytes of `dst`.
#[inline]
pub(crate) fn put_bytes(dst: &mut [u8], src: &[u8]) -> Result<(), IterError> {
    let slot = dst
        .get_mut(..src.len())
        .ok_or_else(|| shape_error("destination byte slice is shorter than element size"))?;
    slot.copy_from_slice(src);
    Ok(())
}

/// Extracts a fixed-size byte array from the front of `slice`.
#[inline]
pub(crate) fn get_array<const N: usize>(slice: &[u8]) -> Result<[u8; N], IterError> {
    slice
        .get(..N)
        .and_then(|head| <[u8; N]>::try_from(head).ok())
        .ok_or_else(|| shape_error("source byte slice is shorter than element size"))
}

/// Computes row-major element strides (in elements) for `shape`.
pub(crate) fn element_strides(shape: &[usize]) -> Result<Vec<usize>, IterError> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for (stride, &dim) in strides.iter_mut().zip(shape.iter()).rev() {
        *stride = acc;
        acc = acc
            .checked_mul(dim)
            .ok_or_else(|| shape_error("element stride overflowed usize"))?;
    }
    Ok(strides)
}

/// Reads `item_size` bytes at signed `offset` from a byte slice into `dst[..item_size]`.
pub(crate) fn read_bytes_at(
    source: &[u8],
    offset: i128,
    item_size: usize,
    dst: &mut [u8],
) -> Result<(), IterError> {
    let off = usize::try_from(offset).map_err(|_| offset_error())?;
    let end = off.checked_add(item_size).ok_or_else(offset_error)?;
    let slice = source.get(off..end).ok_or_else(offset_error)?;
    put_bytes(dst, slice)
}

/// Writes `src` into `target` at signed byte `offset`.
pub(crate) fn write_bytes_at(target: &mut [u8], offset: i128, src: &[u8]) -> Result<(), IterError> {
    let off = usize::try_from(offset).map_err(|_| offset_error())?;
    let end = off.checked_add(src.len()).ok_or_else(offset_error)?;
    let slot = target.get_mut(off..end).ok_or_else(offset_error)?;
    slot.copy_from_slice(src);
    Ok(())
}
