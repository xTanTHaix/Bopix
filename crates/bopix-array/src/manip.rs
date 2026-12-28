//! Complete Phase 1 array manipulation suite (`transpose`, `swapaxes`, `moveaxis`, `concatenate`,
//! `stack`, `hstack`, `vstack`, `dstack`, `split`, `array_split`, `pad`, `tile`, `repeat`, `roll`,
//! `flip`, `rot90`, and `sliding_window_view`).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use bopix_dtype::{
    CastingKind, DType, OverflowPolicy, ScalarValue, StringSlot, promote_dtypes, swap_element_bytes,
};
use bopix_error::ArrayError;
use bopix_mem::{MemoryGovernor, SharedBuffer};

use crate::dims::{LayoutDims, SmallAxisBuf, checked_numel, normalize_axis};
use crate::indexing::SliceArg;
use crate::ndarray::NdArray;
use crate::span::compute_c_strides;
use crate::stepper::{advance_coords, coord_byte_offset};
use crate::string_arena::StringArena;

/// Boundary fill strategy for [`NdArray::pad`].
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum PadMode {
    /// Pads with a constant scalar value converted using `OverflowPolicy::Checked`.
    Constant(ScalarValue),
    /// Repeats edge values.
    Edge,
    /// Mirrors without repeating the edge element (`dim == 1` stays index `0`).
    Reflect,
    /// Wraps modulo axis length (`rem_euclid`).
    Wrap,
}

impl NdArray {
    /// Reverses axis order (zero-copy view).
    ///
    /// # Errors
    ///
    /// Propagates view errors.
    #[inline]
    pub fn transpose(&self) -> Result<Self, ArrayError> {
        let mut layout = self.layout_clone_owned();
        match &mut layout {
            LayoutDims::Inline {
                ndim,
                dims,
                strides,
            } => {
                let n = usize::from(*ndim);
                dims[..n].reverse();
                strides[..n].reverse();
            }
            LayoutDims::Heap { dims, strides } => {
                dims.reverse();
                strides.reverse();
            }
        }
        Ok(self.view_permuted_owned(layout, true, None))
    }

    /// Shorthand alias for [`Self::transpose`].
    ///
    /// # Errors
    ///
    /// Propagates view errors.
    #[inline]
    pub fn t(&self) -> Result<Self, ArrayError> {
        self.transpose()
    }

    /// Reorders axes according to `axes` permutation (zero-copy view).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if length mismatches, an axis is out of bounds, or duplicated.
    pub fn permute(&self, axes: &[isize]) -> Result<Self, ArrayError> {
        if axes.len() != self.ndim() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: self.ndim(),
                stride_len: axes.len(),
            });
        }
        let mut seen = SmallAxisBuf::filled(false, self.ndim());
        let mut dims = SmallAxisBuf::new(0usize);
        let mut strides = SmallAxisBuf::new(0isize);
        let src_shape = self.shape();
        let src_strides = self.strides();
        for &ax in axes {
            let norm = normalize_axis(ax, src_shape.len())?;
            if seen.as_slice()[norm] {
                return Err(ArrayError::DuplicateAxis {
                    axis: norm,
                    ndim: src_shape.len(),
                });
            }
            seen.as_mut_slice()[norm] = true;
            dims.push(src_shape[norm]);
            strides.push(src_strides[norm]);
        }
        let layout = LayoutDims::from_axis_bufs(dims, strides)?;
        let cf = crate::ndarray::compute_cf_pair(layout.dims(), layout.strides(), self.item_size());
        Ok(self.view_permuted_owned(layout, false, Some(cf)))
    }

    /// Swaps two axes (zero-copy view).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidAxis`] if either axis is out of bounds.
    pub fn swapaxes(&self, axis1: isize, axis2: isize) -> Result<Self, ArrayError> {
        let a = normalize_axis(axis1, self.ndim())?;
        let b = normalize_axis(axis2, self.ndim())?;
        let mut dims = SmallAxisBuf::from_slice(self.shape(), 0usize);
        let mut strides = SmallAxisBuf::from_slice(self.strides(), 0isize);
        dims.swap(a, b);
        strides.swap(a, b);
        let layout = LayoutDims::from_axis_bufs(dims, strides)?;
        let cf = crate::ndarray::compute_cf_pair(layout.dims(), layout.strides(), self.item_size());
        Ok(self.view_permuted_owned(layout, false, Some(cf)))
    }

    /// Moves `source` axis to `destination` position (zero-copy view).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidAxis`] if either axis is out of bounds.
    pub fn moveaxis(&self, source: isize, destination: isize) -> Result<Self, ArrayError> {
        let src = normalize_axis(source, self.ndim())?;
        let dst = normalize_axis(destination, self.ndim())?;
        let mut order = SmallAxisBuf::new(0isize);
        for i in 0..self.ndim() {
            order.push(isize::try_from(i).unwrap_or(0));
        }
        let moved = order.remove(src, 0);
        order.insert(dst, moved);
        self.permute(order.as_slice())
    }

    /// Reverses elements along `axis` (zero-copy negative-stride view).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if axis is invalid or offset calculation overflows.
    pub fn flip(&self, axis: isize) -> Result<Self, ArrayError> {
        let ax = normalize_axis(axis, self.ndim())?;
        let dim = self.shape()[ax];
        let stride = self.strides()[ax];
        let mut strides = SmallAxisBuf::from_slice(self.strides(), 0isize);
        strides.as_mut_slice()[ax] = stride.checked_neg().ok_or(ArrayError::InvalidShape {
            reason: "negating stride overflowed isize",
        })?;
        let is_empty = self.numel()? == 0;
        let new_offset = if is_empty || dim <= 1 {
            self.byte_offset()
        } else {
            let delta = ((dim as i128) - 1).checked_mul(stride as i128).ok_or(
                ArrayError::InvalidShape {
                    reason: "flip offset overflowed i128",
                },
            )?;
            let off = i128::try_from(self.byte_offset())
                .ok()
                .and_then(|b| b.checked_add(delta))
                .ok_or(ArrayError::InvalidShape {
                    reason: "flip offset overflowed i128",
                })?;
            usize::try_from(off).map_err(|_| ArrayError::InvalidShape {
                reason: "flip produced negative byte offset",
            })?
        };
        let dims = SmallAxisBuf::from_slice(self.shape(), 0usize);
        let layout = LayoutDims::from_axis_bufs(dims, strides)?;
        self.view_with_layout_owned(new_offset, layout, self.flags().is_writable())
    }

    /// Rotates an array by `90 * k` degrees in the plane specified by `(ax0, ax1)` (zero-copy).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if rank `< 2`, axes coincide, or axes are out of bounds.
    pub fn rot90(&self, k: isize, axes: (isize, isize)) -> Result<Self, ArrayError> {
        if self.ndim() < 2 {
            return Err(ArrayError::InvalidShape {
                reason: "rot90 requires array rank >= 2",
            });
        }
        let a0 = normalize_axis(axes.0, self.ndim())?;
        let a1 = normalize_axis(axes.1, self.ndim())?;
        if a0 == a1 {
            return Err(ArrayError::DuplicateAxis {
                axis: a0,
                ndim: self.ndim(),
            });
        }
        let a0_i = isize::try_from(a0).unwrap_or(0);
        let a1_i = isize::try_from(a1).unwrap_or(0);
        match k.rem_euclid(4) {
            0 => self.view_with_layout(
                self.byte_offset(),
                self.shape(),
                self.strides(),
                self.flags().is_writable(),
            ),
            1 => self.flip(a1_i)?.swapaxes(a0_i, a1_i),
            2 => self.flip(a0_i)?.flip(a1_i),
            _ => self.swapaxes(a0_i, a1_i)?.flip(a1_i),
        }
    }

    /// Splits an array along `axis` into `sections` equal zero-copy views.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidSplit`] if `sections == 0` or axis length is not divisible.
    pub fn split(&self, sections: usize, axis: isize) -> Result<Vec<Self>, ArrayError> {
        let ax = normalize_axis(axis, self.ndim())?;
        let dim = self.shape()[ax];
        if sections == 0 || dim % sections != 0 {
            return Err(ArrayError::InvalidSplit {
                axis: ax,
                dim,
                reason: "axis extent is not evenly divisible by sections",
            });
        }
        let chunk = dim / sections;
        let mut out = Vec::with_capacity(sections);
        for i in 0..sections {
            let start = isize::try_from(i * chunk).map_err(|_| ArrayError::InvalidSplit {
                axis: ax,
                dim,
                reason: "split offset exceeded isize::MAX",
            })?;
            let stop = isize::try_from((i + 1) * chunk).map_err(|_| ArrayError::InvalidSplit {
                axis: ax,
                dim,
                reason: "split end exceeded isize::MAX",
            })?;
            out.push(self.slice_single_axis(ax, start, stop)?);
        }
        Ok(out)
    }

    /// Splits an array into `sections` near-equal zero-copy views (remainder goes to first chunks).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidSplit`] if `sections == 0`.
    pub fn array_split(&self, sections: usize, axis: isize) -> Result<Vec<Self>, ArrayError> {
        let ax = normalize_axis(axis, self.ndim())?;
        let dim = self.shape()[ax];
        if sections == 0 {
            return Err(ArrayError::InvalidSplit {
                axis: ax,
                dim,
                reason: "sections must be positive",
            });
        }
        let base = dim / sections;
        let rem = dim % sections;
        let mut cursor = 0usize;
        let mut out = Vec::with_capacity(sections);
        for i in 0..sections {
            let size = base + usize::from(i < rem);
            let start = isize::try_from(cursor).unwrap_or(isize::MAX);
            let stop = isize::try_from(cursor + size).unwrap_or(isize::MAX);
            out.push(self.slice_single_axis(ax, start, stop)?);
            cursor += size;
        }
        Ok(out)
    }

    /// Creates a read-only zero-copy sliding window view along `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::WindowTooLarge`] if `window > shape[axis]`.
    pub fn sliding_window_view(&self, window: usize, axis: isize) -> Result<Self, ArrayError> {
        let ax = normalize_axis(axis, self.ndim())?;
        let dim = self.shape()[ax];
        if window > dim {
            return Err(ArrayError::WindowTooLarge {
                axis: ax,
                window,
                dim,
            });
        }
        let out_count = if window == 0 {
            dim + 1
        } else {
            dim - window + 1
        };
        let mut new_dims = SmallAxisBuf::from_slice(self.shape(), 0usize);
        let mut new_strides = SmallAxisBuf::from_slice(self.strides(), 0isize);
        new_dims.as_mut_slice()[ax] = out_count;
        new_dims.push(window);
        new_strides.push(self.strides()[ax]);
        // Force read-only in Phase 1 until Phase 2 Layer-3 Diophantine overlap solver lands.
        let layout = LayoutDims::from_axis_bufs(new_dims, new_strides)?;
        self.view_with_layout_owned(self.byte_offset(), layout, false)
    }

    /// Pads an array according to `pad_widths` (`(before, after)` per axis) and `mode`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if `pad_widths.len() != ndim`, dtype unsupported, or overflow hits.
    pub fn pad(&self, pad_widths: &[(usize, usize)], mode: PadMode) -> Result<Self, ArrayError> {
        if pad_widths.len() != self.ndim() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: self.ndim(),
                stride_len: pad_widths.len(),
            });
        }
        let mut dst_shape = Vec::with_capacity(self.ndim());
        for (ax, (&(before, after), &dim)) in pad_widths.iter().zip(self.shape().iter()).enumerate()
        {
            if dim == 0 && !matches!(mode, PadMode::Constant(_)) && (before > 0 || after > 0) {
                return Err(ArrayError::InvalidPadWidth {
                    axis: ax,
                    reason: "cannot apply edge/reflect/wrap padding to a zero-length axis",
                });
            }
            let sum = dim
                .checked_add(before)
                .and_then(|v| v.checked_add(after))
                .ok_or(ArrayError::InvalidPadWidth {
                    axis: ax,
                    reason: "padded dimension overflowed usize",
                })?;
            dst_shape.push(sum);
        }

        let item_size = self.item_size();
        let mut fill_bytes = [0u8; 16];
        if let PadMode::Constant(val) = mode {
            let DType::Scalar { kind, order } = self.dtype() else {
                return Err(ArrayError::UnsupportedDTypeForOp {
                    op: "pad(Constant)",
                    dtype: alloc::format!("{}", self.dtype()),
                });
            };
            val.encode_le(*kind, &mut fill_bytes[..item_size], OverflowPolicy::Checked)?;
            if !order.is_native() && !kind.is_endian_invariant() {
                swap_element_bytes(&mut fill_bytes[..item_size], self.dtype());
            }
        }

        let src_read = self.raw_buffer().try_begin_read()?;
        let ndim = self.ndim();
        let mut src_c = vec![0usize; ndim];
        self.copy_with_coords(&dst_shape, |dst_c, out| {
            let mut outside = false;
            for ax in 0..ndim {
                let (before, _) = pad_widths[ax];
                let dim = self.shape()[ax];
                let pos = dst_c[ax];
                if pos >= before && pos - before < dim {
                    src_c[ax] = pos - before;
                } else {
                    outside = true;
                    match mode {
                        PadMode::Constant(_) => break,
                        PadMode::Edge => {
                            src_c[ax] = if pos < before { 0 } else { dim - 1 };
                        }
                        PadMode::Reflect => {
                            src_c[ax] = reflect_index(pos, before, dim);
                        }
                        PadMode::Wrap => {
                            let rel = i128::try_from(pos).unwrap_or(0)
                                - i128::try_from(before).unwrap_or(0);
                            let d = i128::try_from(dim).unwrap_or(1);
                            src_c[ax] = usize::try_from(rel.rem_euclid(d)).unwrap_or(0);
                        }
                    }
                }
            }
            if outside && matches!(mode, PadMode::Constant(_)) {
                out.copy_from_slice(&fill_bytes[..item_size]);
            } else {
                let off = coord_byte_offset(self.byte_offset(), &src_c, self.strides())?;
                out.copy_from_slice(&src_read[off..off + item_size]);
            }
            Ok(())
        })
    }

    /// Tiles `self` by repeating the entire array `reps` times along each axis.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on shape overflow or allocation failure.
    pub fn tile(&self, reps: &[usize]) -> Result<Self, ArrayError> {
        let out_rank = self.ndim().max(reps.len());
        let mut src_shape = vec![1usize; out_rank];
        let mut src_strides = vec![0isize; out_rank];
        let s_pad = out_rank - self.ndim();
        src_shape[s_pad..].copy_from_slice(self.shape());
        src_strides[s_pad..].copy_from_slice(self.strides());

        let mut rep_pad = vec![1usize; out_rank];
        let r_pad = out_rank - reps.len();
        rep_pad[r_pad..].copy_from_slice(reps);

        let mut dst_shape = Vec::with_capacity(out_rank);
        for (&d, &r) in src_shape.iter().zip(rep_pad.iter()) {
            let ext = d.checked_mul(r).ok_or(ArrayError::InvalidShape {
                reason: "tile dimension overflowed usize",
            })?;
            dst_shape.push(ext);
        }

        let item_size = self.item_size();
        let src_read = self.raw_buffer().try_begin_read()?;
        let mut src_c = vec![0usize; out_rank];
        self.copy_with_coords(&dst_shape, |dst_c, out| {
            for ax in 0..out_rank {
                src_c[ax] = dst_c[ax] % src_shape[ax];
            }
            let off = coord_byte_offset(self.byte_offset(), &src_c, &src_strides)?;
            out.copy_from_slice(&src_read[off..off + item_size]);
            Ok(())
        })
    }

    /// Repeats each element `repeats` times along `axis` (or flattens when `axis == None`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on invalid axis or size overflow.
    pub fn repeat(&self, repeats: usize, axis: Option<isize>) -> Result<Self, ArrayError> {
        let target = match axis {
            None => self.flatten()?,
            Some(_) => self.clone(),
        };
        let ax = match axis {
            None => 0usize,
            Some(a) => normalize_axis(a, target.ndim())?,
        };
        let mut dst_shape = target.shape().to_vec();
        dst_shape[ax] = dst_shape[ax]
            .checked_mul(repeats)
            .ok_or(ArrayError::InvalidShape {
                reason: "repeat dimension overflowed usize",
            })?;
        let item_size = target.item_size();
        let src_read = target.raw_buffer().try_begin_read()?;
        let mut src_c = vec![0usize; target.ndim()];
        target.copy_with_coords(&dst_shape, |dst_c, out| {
            src_c.copy_from_slice(dst_c);
            src_c[ax] = dst_c[ax].checked_div(repeats).unwrap_or(0);
            let off = coord_byte_offset(target.byte_offset(), &src_c, target.strides())?;
            out.copy_from_slice(&src_read[off..off + item_size]);
            Ok(())
        })
    }

    /// Circularly shifts elements along `axis` (supports negative or multi-wrap `shift`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on invalid axis.
    pub fn roll(&self, shift: isize, axis: isize) -> Result<Self, ArrayError> {
        let ax = normalize_axis(axis, self.ndim())?;
        let dim = self.shape()[ax];
        if dim <= 1 {
            return self.to_owned_contiguous();
        }
        let d_i = i128::try_from(dim).unwrap_or(1);
        let s_norm = usize::try_from((shift as i128).rem_euclid(d_i)).unwrap_or(0);
        if s_norm == 0 {
            return self.to_owned_contiguous();
        }
        let item_size = self.item_size();
        let src_read = self.raw_buffer().try_begin_read()?;
        let mut src_c = vec![0usize; self.ndim()];
        self.copy_with_coords(self.shape(), |dst_c, out| {
            src_c.copy_from_slice(dst_c);
            src_c[ax] = (dst_c[ax] + dim - s_norm) % dim;
            let off = coord_byte_offset(self.byte_offset(), &src_c, self.strides())?;
            out.copy_from_slice(&src_read[off..off + item_size]);
            Ok(())
        })
    }

    /// Concatenates arrays along `axis` (`None` ravels first), promoting dtypes via NEP 50.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on empty input list, incompatible dtypes, or shape mismatch.
    pub fn concatenate(arrays: &[&Self], axis: Option<isize>) -> Result<Self, ArrayError> {
        if arrays.is_empty() {
            return Err(ArrayError::EmptyInputList { op: "concatenate" });
        }
        let mut promoted = arrays[0].dtype().clone();
        for arr in &arrays[1..] {
            promoted = promote_dtypes(&promoted, arr.dtype())?;
        }
        let gov = Arc::clone(arrays[0].governor());

        let owned_inputs = promote_concat_inputs(arrays, &promoted, axis.is_none())?;

        let ax = match axis {
            None => 0usize,
            Some(a) => normalize_axis(a, owned_inputs[0].ndim())?,
        };
        let first_shape = owned_inputs[0].shape();
        let mut total_ax = first_shape[ax];
        for arr in &owned_inputs[1..] {
            if arr.ndim() != first_shape.len() {
                return Err(ArrayError::ConcatShapeMismatch {
                    axis: ax,
                    lhs_shape: first_shape.to_vec(),
                    rhs_shape: arr.shape().to_vec(),
                    mismatch_axis: 0,
                });
            }
            for (d_idx, (&l, &r)) in first_shape.iter().zip(arr.shape().iter()).enumerate() {
                if d_idx != ax && l != r {
                    return Err(ArrayError::ConcatShapeMismatch {
                        axis: ax,
                        lhs_shape: first_shape.to_vec(),
                        rhs_shape: arr.shape().to_vec(),
                        mismatch_axis: d_idx,
                    });
                }
            }
            total_ax = total_ax
                .checked_add(arr.shape()[ax])
                .ok_or(ArrayError::InvalidShape {
                    reason: "concat axis size overflowed usize",
                })?;
        }

        let mut dst_shape = first_shape.to_vec();
        dst_shape[ax] = total_ax;
        if matches!(promoted, DType::StringUtf8) {
            return concat_strings(&owned_inputs, ax, &dst_shape, &gov);
        }

        let item_size = promoted.item_size().unwrap_or(1);
        let numel = checked_numel(&dst_shape)?;
        let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let dst_strides = compute_c_strides(&dst_shape, item_size)?;
        let mut dst_buf = SharedBuffer::alloc_zeroed(byte_len, &gov)?;
        if numel > 0 {
            let mut dst_w = dst_buf.try_begin_write_in_place("concatenate")?;
            let mut ax_base = 0usize;
            for arr in &owned_inputs {
                let a_shape = arr.shape();
                let a_numel = checked_numel(a_shape)?;
                if a_numel > 0 {
                    let src_r = arr.raw_buffer().try_begin_read()?;
                    let mut c = vec![0usize; a_shape.len()];
                    let mut d_c = vec![0usize; a_shape.len()];
                    loop {
                        d_c.copy_from_slice(&c);
                        d_c[ax] += ax_base;
                        let s_off = coord_byte_offset(arr.byte_offset(), &c, arr.strides())?;
                        let d_off = coord_byte_offset(0, &d_c, &dst_strides)?;
                        dst_w[d_off..d_off + item_size]
                            .copy_from_slice(&src_r[s_off..s_off + item_size]);
                        if !advance_coords(&mut c, a_shape) {
                            break;
                        }
                    }
                }
                ax_base += a_shape[ax];
            }
        }
        Self::from_parts(
            dst_buf,
            0,
            &dst_shape,
            &dst_strides,
            promoted,
            true,
            None,
            gov,
        )
    }

    /// Joins equal-shape arrays along a new `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on empty input list, mismatched shapes, or invalid axis.
    pub fn stack(arrays: &[&Self], axis: isize) -> Result<Self, ArrayError> {
        if arrays.is_empty() {
            return Err(ArrayError::EmptyInputList { op: "stack" });
        }
        let ref_shape = arrays[0].shape();
        for arr in &arrays[1..] {
            if arr.shape() != ref_shape {
                return Err(ArrayError::ConcatShapeMismatch {
                    axis: 0,
                    lhs_shape: ref_shape.to_vec(),
                    rhs_shape: arr.shape().to_vec(),
                    mismatch_axis: ref_shape
                        .iter()
                        .zip(arr.shape().iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(0),
                });
            }
        }
        let mut expanded = Vec::with_capacity(arrays.len());
        for arr in arrays {
            expanded.push(arr.expand_dims(axis)?);
        }
        let refs: Vec<&Self> = expanded.iter().collect();
        let ax = normalize_axis(axis, ref_shape.len() + 1)?;
        Self::concatenate(&refs, Some(isize::try_from(ax).unwrap_or(0)))
    }

    /// Stacks arrays horizontally (column-wise for `>= 2-D`, axis 0 for `0-D`/`1-D`).
    ///
    /// Zero-dimensional scalar inputs are promoted to 1-D (`[1]`) to match `NumPy`'s `hstack`.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::concatenate`] errors.
    pub fn hstack(arrays: &[&Self]) -> Result<Self, ArrayError> {
        if arrays.is_empty() {
            return Err(ArrayError::EmptyInputList { op: "hstack" });
        }
        let mut promoted = Vec::with_capacity(arrays.len());
        for arr in arrays {
            if arr.ndim() == 0 {
                promoted.push(arr.expand_dims(0)?);
            } else {
                promoted.push((*arr).clone());
            }
        }
        let refs: Vec<&Self> = promoted.iter().collect();
        let axis = isize::from(refs[0].ndim() != 1);
        Self::concatenate(&refs, Some(axis))
    }

    /// Stacks arrays vertically (row-wise; promotes `1-D` inputs to `(1, N)`).
    ///
    /// # Errors
    ///
    /// Propagates [`Self::concatenate`] errors.
    pub fn vstack(arrays: &[&Self]) -> Result<Self, ArrayError> {
        if arrays.is_empty() {
            return Err(ArrayError::EmptyInputList { op: "vstack" });
        }
        let mut promoted = Vec::with_capacity(arrays.len());
        for arr in arrays {
            if arr.ndim() == 0 {
                promoted.push(arr.expand_dims(0)?.expand_dims(0)?);
            } else if arr.ndim() == 1 {
                promoted.push(arr.expand_dims(0)?);
            } else {
                promoted.push((*arr).clone());
            }
        }
        let refs: Vec<&Self> = promoted.iter().collect();
        Self::concatenate(&refs, Some(0))
    }

    /// Stacks arrays depth-wise along axis 2 (promoting `0-D`/`1-D`/`2-D` inputs).
    ///
    /// # Errors
    ///
    /// Propagates [`Self::concatenate`] errors.
    pub fn dstack(arrays: &[&Self]) -> Result<Self, ArrayError> {
        if arrays.is_empty() {
            return Err(ArrayError::EmptyInputList { op: "dstack" });
        }
        let mut promoted = Vec::with_capacity(arrays.len());
        for arr in arrays {
            match arr.ndim() {
                0 => promoted.push(arr.expand_dims(0)?.expand_dims(0)?.expand_dims(0)?),
                1 => promoted.push(arr.expand_dims(0)?.expand_dims(-1)?),
                2 => promoted.push(arr.expand_dims(-1)?),
                _ => promoted.push((*arr).clone()),
            }
        }
        let refs: Vec<&Self> = promoted.iter().collect();
        Self::concatenate(&refs, Some(2))
    }

    fn slice_single_axis(&self, ax: usize, start: isize, stop: isize) -> Result<Self, ArrayError> {
        let mut args = SmallAxisBuf::filled(SliceArg::FULL, self.ndim());
        args.as_mut_slice()[ax] = SliceArg::Range {
            start: Some(start),
            stop: Some(stop),
            step: 1,
        };
        self.slice(args.as_slice())
    }
}

/// Computes reflected source index without dividing by zero when `dim == 1`.
#[inline]
fn reflect_index(pos: usize, before: usize, dim: usize) -> usize {
    if dim <= 1 {
        return 0;
    }
    let period = i128::try_from(2 * (dim - 1)).unwrap_or(2);
    let rel = i128::try_from(pos).unwrap_or(0) - i128::try_from(before).unwrap_or(0);
    let m = rel.rem_euclid(period);
    let d_minus_1 = i128::try_from(dim - 1).unwrap_or(0);
    let idx = if m > d_minus_1 { period - m } else { m };
    usize::try_from(idx).unwrap_or(0)
}

fn promote_concat_inputs(
    arrays: &[&NdArray],
    promoted: &DType,
    ravel_first: bool,
) -> Result<Vec<NdArray>, ArrayError> {
    let mut owned_inputs = Vec::with_capacity(arrays.len());
    for &arr in arrays {
        let base = if ravel_first {
            arr.ravel()?
        } else {
            arr.clone()
        };
        if base.dtype() == promoted {
            owned_inputs.push(base);
        } else {
            owned_inputs.push(base.astype(promoted, CastingKind::Unsafe, OverflowPolicy::Wrap)?);
        }
    }
    Ok(owned_inputs)
}

fn concat_strings(
    inputs: &[NdArray],
    ax: usize,
    dst_shape: &[usize],
    gov: &Arc<MemoryGovernor>,
) -> Result<NdArray, ArrayError> {
    let mut arena = StringArena::new(Arc::clone(gov));
    let numel = checked_numel(dst_shape)?;
    let dst_strides = compute_c_strides(dst_shape, 16)?;
    let mut dst_buf =
        SharedBuffer::alloc_zeroed(MemoryGovernor::checked_byte_size(numel, 16)?, gov)?;
    if numel > 0 {
        let mut dst_w = dst_buf.try_begin_write_in_place("concat_strings")?;
        let mut ax_base = 0usize;
        for arr in inputs {
            let strings = arr.to_strings()?;
            let a_shape = arr.shape();
            if !strings.is_empty() {
                let mut c = vec![0usize; a_shape.len()];
                let mut d_c = vec![0usize; a_shape.len()];
                for item in &strings {
                    let slot = match item {
                        None => StringSlot::null(),
                        Some(s) => arena.intern(s)?,
                    };
                    d_c.copy_from_slice(&c);
                    d_c[ax] += ax_base;
                    let d_off = coord_byte_offset(0, &d_c, &dst_strides)?;
                    dst_w[d_off..d_off + 16].copy_from_slice(&slot.to_bytes());
                    if !advance_coords(&mut c, a_shape) {
                        break;
                    }
                }
            }
            ax_base += a_shape[ax];
        }
    }
    NdArray::from_parts(
        dst_buf,
        0,
        dst_shape,
        &dst_strides,
        DType::StringUtf8,
        true,
        Some(arena),
        Arc::clone(gov),
    )
}
