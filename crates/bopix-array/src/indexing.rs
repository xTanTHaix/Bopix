//! Basic slicing (`i128` negative-step math), advanced integer indexing, and boolean mask indexing.

use alloc::vec;
use alloc::vec::Vec;

use bopix_dtype::DType;
use bopix_dtype::ScalarKind;
use bopix_error::ArrayError;

use crate::dims::{LayoutDims, SmallAxisBuf, checked_numel, normalize_axis};
use crate::ndarray::NdArray;
use crate::stepper::{advance_coords, coord_byte_offset};

/// Basic indexing specifier producing a zero-copy view in `O(ndim)`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum SliceArg {
    /// Selects a single coordinate (reduces rank by 1).
    Index(isize),
    /// Strided slice `start:stop:step` (preserves rank; `step` may be negative).
    Range {
        /// Optional start index.
        start: Option<isize>,
        /// Optional exclusive stop index.
        stop: Option<isize>,
        /// Non-zero step (`step == 0` returns `E0210`).
        step: isize,
    },
    /// Inserts a new size-1 axis (`stride = 0`).
    NewAxis,
    /// Expands to cover remaining axes (at most one allowed per call).
    Ellipsis,
}

impl SliceArg {
    /// Full axis slice `:` (`start = None, stop = None, step = 1`).
    pub const FULL: Self = Self::Range {
        start: None,
        stop: None,
        step: 1,
    };
}

/// Normalizes a slice spec using `i128` so `step == isize::MIN` and negative steps never overflow.
fn normalize_slice(
    axis: usize,
    len: usize,
    start: Option<isize>,
    stop: Option<isize>,
    inc: isize,
) -> Result<(usize, isize, usize), ArrayError> {
    if inc == 0 {
        return Err(ArrayError::ZeroSliceStep { axis });
    }
    // Fast path for step == 1 (avoids 128-bit division `__divti3` on common slices).
    if inc == 1 {
        let lo = match start {
            None => 0usize,
            Some(v) if v >= 0 => usize::try_from(v).unwrap_or(len).min(len),
            Some(v) => {
                let d = i128::try_from(len).unwrap_or(0);
                usize::try_from((d + v as i128).clamp(0, d)).unwrap_or(0)
            }
        };
        let hi = match stop {
            None => len,
            Some(v) if v >= 0 => usize::try_from(v).unwrap_or(len).min(len),
            Some(v) => {
                let d = i128::try_from(len).unwrap_or(0);
                usize::try_from((d + v as i128).clamp(0, d)).unwrap_or(0)
            }
        };
        let out_len = hi.saturating_sub(lo);
        return Ok((lo, 1, out_len));
    }
    let n = i128::try_from(len).unwrap_or(0);
    let s = inc as i128;
    if s > 0 {
        let lo = match start {
            None => 0,
            Some(v) => {
                let vi = v as i128;
                (if vi < 0 { vi + n } else { vi }).clamp(0, n)
            }
        };
        let hi = match stop {
            None => n,
            Some(v) => {
                let vi = v as i128;
                (if vi < 0 { vi + n } else { vi }).clamp(0, n)
            }
        };
        let out_len = if lo >= hi {
            0
        } else {
            usize::try_from(((hi - lo - 1) / s) + 1).unwrap_or(0)
        };
        let first = usize::try_from(lo.min(n)).unwrap_or(0);
        Ok((first, inc, out_len))
    } else {
        let lo = match start {
            None => n - 1,
            Some(v) => {
                let vi = v as i128;
                (if vi < 0 { vi + n } else { vi }).clamp(-1, n - 1)
            }
        };
        let hi = match stop {
            None => -1,
            Some(v) => {
                let vi = v as i128;
                (if vi < 0 { vi + n } else { vi }).clamp(-1, n - 1)
            }
        };
        let out_len = if lo <= hi {
            0
        } else if s == -1 {
            usize::try_from(lo - hi).unwrap_or(0)
        } else {
            usize::try_from(((lo - hi - 1) / (-s)) + 1).unwrap_or(0)
        };
        let first = if out_len == 0 {
            0
        } else {
            usize::try_from(lo).unwrap_or(0)
        };
        Ok((first, inc, out_len))
    }
}

impl NdArray {
    /// Applies basic slicing (`Index`, `Range`, `NewAxis`, `Ellipsis`), returning a zero-copy view.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for duplicate `Ellipsis`, zero step, rank overflow, or OOB index.
    pub fn slice(&self, args: &[SliceArg]) -> Result<Self, ArrayError> {
        let src_shape = self.shape();
        let src_strides = self.strides();
        let ndim = src_shape.len();
        let has_ellipsis = args.iter().any(|a| matches!(a, SliceArg::Ellipsis));
        if has_ellipsis {
            let expanded = expand_ellipsis(args, ndim)?;
            return self.apply_expanded_slice(expanded.as_slice(), src_shape, src_strides);
        }
        let consumed = args
            .iter()
            .filter(|a| matches!(a, SliceArg::Index(_) | SliceArg::Range { .. }))
            .count();
        if consumed > ndim {
            return Err(ArrayError::InvalidShape {
                reason: "too many indices for array rank",
            });
        }
        self.apply_expanded_slice(args, src_shape, src_strides)
    }

    fn apply_expanded_slice(
        &self,
        args: &[SliceArg],
        src_shape: &[usize],
        src_strides: &[isize],
    ) -> Result<Self, ArrayError> {
        let mut new_offset = i128::try_from(self.byte_offset()).unwrap_or(0);
        let mut new_dims = SmallAxisBuf::new(0usize);
        let mut new_strides = SmallAxisBuf::new(0isize);
        let mut src_axis = 0usize;
        let mut subset_same_offset = !self.flags().has_zero_stride()
            && !self.flags().has_neg_stride()
            && !src_shape.contains(&0);

        for &arg in args {
            match arg {
                SliceArg::NewAxis => {
                    new_dims.push(1);
                    new_strides.push(0);
                    subset_same_offset = false;
                }
                SliceArg::Index(idx) => {
                    let dim = src_shape[src_axis];
                    let norm = normalize_index(src_axis, idx, dim)?;
                    if norm > 0 {
                        let delta = (norm as i128) * (src_strides[src_axis] as i128);
                        new_offset =
                            new_offset
                                .checked_add(delta)
                                .ok_or(ArrayError::InvalidShape {
                                    reason: "slice offset overflowed i128",
                                })?;
                    }
                    subset_same_offset = false;
                    src_axis += 1;
                }
                SliceArg::Range { start, stop, step } => {
                    let dim = src_shape[src_axis];
                    let stride = src_strides[src_axis];
                    let (first, st, out_len) = normalize_slice(src_axis, dim, start, stop, step)?;
                    if out_len > 0 && first > 0 {
                        let delta = (first as i128) * (stride as i128);
                        new_offset =
                            new_offset
                                .checked_add(delta)
                                .ok_or(ArrayError::InvalidShape {
                                    reason: "slice offset overflowed i128",
                                })?;
                    }
                    if first != 0 || st != 1 || out_len == 0 || out_len > dim {
                        subset_same_offset = false;
                    }
                    let new_stride = if out_len == 0 {
                        0
                    } else if st == 1 {
                        stride
                    } else if out_len == 1 {
                        // A single-element axis never advances in memory; normalize to 0 so
                        // extreme steps such as `isize::MIN` on multi-byte types never wrap.
                        0
                    } else {
                        isize::try_from((stride as i128) * (st as i128)).map_err(|_| {
                            ArrayError::InvalidShape {
                                reason: "sliced stride overflowed isize",
                            }
                        })?
                    };
                    new_dims.push(out_len);
                    new_strides.push(new_stride);
                    src_axis += 1;
                }
                SliceArg::Ellipsis => {
                    return Err(ArrayError::InvalidShape {
                        reason: "ellipsis expansion failed",
                    });
                }
            }
        }

        // Trailing implicit FULL axes copy shape and strides directly without slice normalization.
        for (&dim, &stride) in src_shape[src_axis..]
            .iter()
            .zip(src_strides[src_axis..].iter())
        {
            new_dims.push(dim);
            new_strides.push(if dim == 0 { 0 } else { stride });
        }

        let layout = LayoutDims::from_axis_bufs(new_dims, new_strides)?;
        if subset_same_offset {
            let cf =
                crate::ndarray::compute_cf_pair(layout.dims(), layout.strides(), self.item_size());
            return Ok(self.view_permuted_owned(layout, false, Some(cf)));
        }
        let offset_usize = if layout.dims().contains(&0) {
            self.byte_offset().min(self.raw_buffer().len())
        } else {
            usize::try_from(new_offset).map_err(|_| ArrayError::InvalidShape {
                reason: "negative slice offset",
            })?
        };
        self.view_with_layout_owned(offset_usize, layout, self.flags().is_writable())
    }

    /// Gathers rows/elements matching a boolean mask prefix (`mask.shape == self.shape[..m]`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if `mask` is not `Bool` or shape prefix mismatches.
    pub fn boolean_index(&self, mask: &Self) -> Result<Self, ArrayError> {
        if !matches!(
            mask.dtype(),
            DType::Scalar {
                kind: ScalarKind::Bool,
                ..
            }
        ) {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "boolean_index",
                dtype: alloc::format!("{}", mask.dtype()),
            });
        }
        let m_rank = mask.ndim();
        if m_rank > self.ndim() || self.shape()[..m_rank] != *mask.shape() {
            return Err(ArrayError::BooleanMaskShapeMismatch {
                mask_shape: mask.shape().to_vec(),
                target_prefix: self.shape()[..self.ndim().min(m_rank)].to_vec(),
            });
        }
        let mask_bytes = mask.to_logical_bytes()?;
        let trailing = &self.shape()[m_rank..];
        let trailing_strides = &self.strides()[m_rank..];
        let (selected_offsets, selected_count) = if trailing.contains(&0) {
            (
                Vec::new(),
                mask_bytes.iter().filter(|&&flag| flag != 0).count(),
            )
        } else {
            let prefix_strides = &self.strides()[..m_rank];
            let mut offsets = Vec::new();
            let mut m_coords = vec![0usize; m_rank];
            if !mask_bytes.is_empty() {
                for &flag in &mask_bytes {
                    if flag != 0 {
                        offsets.push(coord_byte_offset(
                            self.byte_offset(),
                            &m_coords,
                            prefix_strides,
                        )?);
                    }
                    if m_rank > 0 && !advance_coords(&mut m_coords, mask.shape()) {
                        break;
                    }
                }
            }
            let count = offsets.len();
            (offsets, count)
        };
        let mut dst_shape = Vec::with_capacity(1 + trailing.len());
        dst_shape.push(selected_count);
        dst_shape.extend_from_slice(trailing);

        let src_read = self.raw_buffer().try_begin_read()?;
        let item_size = self.item_size();
        self.copy_with_coords(&dst_shape, |dst_c, out| {
            let off = coord_byte_offset(selected_offsets[dst_c[0]], &dst_c[1..], trailing_strides)?;
            out.copy_from_slice(&src_read[off..off + item_size]);
            Ok(())
        })
    }

    /// Advanced integer-array indexing along specified `axes` with `NumPy` subspace placement.
    ///
    /// When `axes` are contiguous (e.g. `[1, 2]`), the broadcasted index shape stays in place;
    /// when separated by basic axes (e.g. `[0, 2]`), the broadcasted index shape moves to axis 0.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on duplicate/invalid axis, shape mismatch, or OOB index.
    pub fn advanced_take(&self, axes: &[isize], indices: &[&Self]) -> Result<Self, ArrayError> {
        if axes.is_empty() || axes.len() != indices.len() {
            return Err(ArrayError::InvalidShape {
                reason: "axes and indices must be non-empty and equal length",
            });
        }
        let mut norm_axes = Vec::with_capacity(axes.len());
        for &a in axes {
            let na = normalize_axis(a, self.ndim())?;
            if norm_axes.contains(&na) {
                return Err(ArrayError::DuplicateAxis {
                    axis: na,
                    ndim: self.ndim(),
                });
            }
            norm_axes.push(na);
        }

        // Broadcast all integer index arrays together.
        let mut bcast_shape = indices[0].shape().to_vec();
        for idx_arr in &indices[1..] {
            bcast_shape =
                crate::broadcast::broadcast_shapes(&bcast_shape, idx_arr.shape(), "advanced_take")?;
        }
        let mut bcast_indices: Vec<Vec<isize>> = Vec::with_capacity(indices.len());
        for (pos, &idx_arr) in indices.iter().enumerate() {
            let view = idx_arr.broadcast_to(&bcast_shape)?;
            let dim = self.shape()[norm_axes[pos]];
            let vals = decode_index_array(&view, norm_axes[pos], dim)?;
            bcast_indices.push(vals);
        }

        let contiguous = is_contiguous_axes(&norm_axes);
        let insert_pos = if contiguous {
            norm_axes.iter().copied().min().unwrap_or(0)
        } else {
            0
        };
        let remaining_axes: Vec<usize> = (0..self.ndim())
            .filter(|a| !norm_axes.contains(a))
            .collect();

        let mut dst_shape = Vec::with_capacity(remaining_axes.len() + bcast_shape.len());
        let split_at = remaining_axes.iter().filter(|&&a| a < insert_pos).count();
        for &a in &remaining_axes[..split_at] {
            dst_shape.push(self.shape()[a]);
        }
        dst_shape.extend_from_slice(&bcast_shape);
        for &a in &remaining_axes[split_at..] {
            dst_shape.push(self.shape()[a]);
        }

        let b_rank = bcast_shape.len();
        let src_read = self.raw_buffer().try_begin_read()?;
        let item_size = self.item_size();
        let ndim = self.ndim();
        let mut full = vec![0usize; ndim];
        self.copy_with_coords(&dst_shape, |dst_c, out| {
            let mut rem_idx = 0usize;
            for &a in &remaining_axes[..split_at] {
                full[a] = dst_c[rem_idx];
                rem_idx += 1;
            }
            let flat_b = coords_to_linear(&dst_c[split_at..split_at + b_rank], &bcast_shape);
            for (k, &axis) in norm_axes.iter().enumerate() {
                let raw_i = bcast_indices[k][flat_b];
                full[axis] = usize::try_from(raw_i).unwrap_or(0);
            }
            for &a in &remaining_axes[split_at..] {
                full[a] = dst_c[split_at + b_rank + (rem_idx - split_at)];
                rem_idx += 1;
            }
            let off = coord_byte_offset(self.byte_offset(), &full, self.strides())?;
            out.copy_from_slice(&src_read[off..off + item_size]);
            Ok(())
        })
    }
}

fn expand_ellipsis(args: &[SliceArg], ndim: usize) -> Result<SmallAxisBuf<SliceArg>, ArrayError> {
    let ellipsis_count = args
        .iter()
        .filter(|a| matches!(a, SliceArg::Ellipsis))
        .count();
    if ellipsis_count > 1 {
        return Err(ArrayError::InvalidShape {
            reason: "at most one Ellipsis allowed per slice",
        });
    }
    let consumed = args
        .iter()
        .filter(|a| matches!(a, SliceArg::Index(_) | SliceArg::Range { .. }))
        .count();
    if consumed > ndim {
        return Err(ArrayError::InvalidShape {
            reason: "too many indices for array rank",
        });
    }
    let missing = ndim - consumed;
    let mut out = SmallAxisBuf::new(SliceArg::FULL);
    if ellipsis_count == 0 {
        for &a in args {
            out.push(a);
        }
        for _ in 0..missing {
            out.push(SliceArg::FULL);
        }
    } else {
        for &a in args {
            if matches!(a, SliceArg::Ellipsis) {
                for _ in 0..missing {
                    out.push(SliceArg::FULL);
                }
            } else {
                out.push(a);
            }
        }
    }
    Ok(out)
}

fn normalize_index(axis: usize, index: isize, dim: usize) -> Result<usize, ArrayError> {
    let d = i128::try_from(dim).unwrap_or(0);
    let i = index as i128;
    let norm = if i < 0 { i + d } else { i };
    if norm < 0 || norm >= d {
        return Err(ArrayError::IndexOutOfBounds { axis, index, dim });
    }
    Ok(usize::try_from(norm).unwrap_or(0))
}

fn decode_index_array(arr: &NdArray, axis: usize, dim: usize) -> Result<Vec<isize>, ArrayError> {
    let numel = checked_numel(arr.shape())?;
    let bytes = arr.to_logical_bytes()?;
    let mut out = Vec::with_capacity(numel);
    match arr.dtype() {
        DType::Scalar {
            kind: ScalarKind::Int64,
            order,
        } => {
            for chunk in bytes.chunks_exact(8) {
                let mut b = [0u8; 8];
                b.copy_from_slice(chunk);
                if !order.is_native() {
                    b.reverse();
                }
                let v = i64::from_ne_bytes(b);
                let idx = isize::try_from(v).map_err(|_| ArrayError::IndexOutOfBounds {
                    axis,
                    index: isize::MAX,
                    dim,
                })?;
                let norm = normalize_index(axis, idx, dim)?;
                out.push(isize::try_from(norm).unwrap_or(0));
            }
        }
        DType::Scalar {
            kind: ScalarKind::Int32,
            order,
        } => {
            for chunk in bytes.chunks_exact(4) {
                let mut b = [0u8; 4];
                b.copy_from_slice(chunk);
                if !order.is_native() {
                    b.reverse();
                }
                let idx = isize::try_from(i32::from_ne_bytes(b)).unwrap_or(isize::MAX);
                let norm = normalize_index(axis, idx, dim)?;
                out.push(isize::try_from(norm).unwrap_or(0));
            }
        }
        _ => {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "advanced_take (indices must be int32 or int64)",
                dtype: alloc::format!("{}", arr.dtype()),
            });
        }
    }
    Ok(out)
}

fn is_contiguous_axes(axes: &[usize]) -> bool {
    if axes.len() <= 1 {
        return true;
    }
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).all(|w| w[1] == w[0] + 1)
}

fn coords_to_linear(coords: &[usize], shape: &[usize]) -> usize {
    let mut lin = 0usize;
    for (&c, &d) in coords.iter().zip(shape.iter()) {
        lin = lin * d + c;
    }
    lin
}
