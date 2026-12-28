//! Universal function kernel seams and full ufunc method semantics.
//!
//! Includes elementwise `apply`, multi-axis `reduce` (with `initial`, `where`, and pairwise tree
//! reduction), `accumulate`, `reduceat`, `outer`, and unbuffered sequential `.at` / `.at_bool`
//! scatter-updates (`N17`).

use alloc::format;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use bopix_array::{DiophantineOracle, NdArray, OverlapVerdict, broadcast_shapes, checked_numel};
use bopix_dtype::{
    ByteOrder, CastingKind, DType, OverflowPolicy, ScalarKind, ScalarValue, swap_element_bytes,
};
use bopix_error::{ArrayError, IterError, MemError};

use crate::coalesce::CoalescedPlan;
use crate::dispatch::{ElemBuf, run_binary, run_unary};
use crate::scalar_ref::{
    alloc_contiguous_array, encode_scalar_native_stack, normalize_reduce_axes,
};
use crate::util::{
    advance_coords, element_strides, get_array, normalize_axis, normalize_index, offset_error,
    put_bytes, read_bytes_at, shape_error, visit_coords, write_bytes_at,
};

/// Generic unary kernel seam (Phase 2 scalar impls; Phase 3 SIMD plugs in here).
pub trait UnaryKernel: Send + Sync {
    /// Returns the stable operation name used in diagnostics.
    fn op_name(&self) -> &'static str;
    /// Reports whether this kernel supports `dtype`.
    fn supports(&self, dtype: &DType) -> bool;
    /// Processes `len` contiguous native-endian elements.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] if `dtype` is unsupported, or a shape/domain
    /// error when slice lengths disagree with `len * item_size`.
    fn apply_contig(
        &self,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError>;
}

/// Generic binary kernel seam (supports contiguous + splat RHS/LHS).
pub trait BinaryKernel: Send + Sync {
    /// Returns the stable operation name used in diagnostics.
    fn op_name(&self) -> &'static str;
    /// Computes the promoted result dtype of `lhs` and `rhs`.
    ///
    /// # Errors
    ///
    /// Returns wrapped promotion errors or [`IterError::UnsupportedOpDType`].
    fn result_dtype(&self, lhs: &DType, rhs: &DType) -> Result<DType, IterError>;
    /// Processes `len` contiguous native-endian elements.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] or slice/domain errors.
    fn apply_contig(
        &self,
        lhs: &[u8],
        rhs: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError>;
    /// Processes `len` elements with a scalar left-hand operand and contiguous right-hand operand.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] or slice/domain errors.
    fn apply_splat_lhs(
        &self,
        lhs_scalar: &[u8],
        rhs: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError>;
    /// Processes `len` elements with a contiguous left-hand operand and scalar right-hand operand.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] or slice/domain errors.
    fn apply_splat_rhs(
        &self,
        lhs: &[u8],
        rhs_scalar: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError>;
}

/// Associative reduction kernel seam (supports identity + pairwise tree hook).
pub trait ReduceKernel: Send + Sync {
    /// Returns the stable operation name used in diagnostics.
    fn op_name(&self) -> &'static str;
    /// Returns the reduction identity for `dtype`, or `None` when no identity exists.
    fn identity(&self, dtype: &DType) -> Option<ScalarValue>;
    /// Combines `acc` and `elem` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] or slice/domain errors.
    fn combine_pair(
        &self,
        acc: &[u8],
        elem: &[u8],
        out: &mut [u8],
        dtype: &DType,
    ) -> Result<(), IterError>;
    /// Accumulates `len` contiguous elements from `src` into `acc`.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] or slice/domain errors.
    fn accumulate_slice(
        &self,
        acc: &mut [u8],
        src: &[u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError>;
    /// Computes the running prefix scan over `len` contiguous native-endian elements from `src`,
    /// writing all `len` prefix outputs into `dst`.
    ///
    /// The default implementation delegates element-by-element to [`Self::combine_pair`] using
    /// stack-inline buffers for standard `<= 16 B` scalars.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::UnsupportedOpDType`] or slice/domain errors.
    fn accumulate_contig_prefix(
        &self,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        let item_size = dtype.item_size().unwrap_or(0);
        if item_size == 0 {
            return Err(shape_error("unsupported element size for accumulate"));
        }
        let expected = len
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("element count overflowed usize"))?;
        let src_slice = src
            .get(..expected)
            .ok_or_else(|| shape_error("src slice shorter than len * item_size"))?;
        let dst_slice = dst
            .get_mut(..expected)
            .ok_or_else(|| shape_error("dst slice shorter than len * item_size"))?;
        let mut acc = ElemBuf::new(item_size);
        let mut tmp = ElemBuf::new(item_size);
        for (i, (elem, out)) in src_slice
            .chunks_exact(item_size)
            .zip(dst_slice.chunks_exact_mut(item_size))
            .enumerate()
        {
            if i == 0 {
                acc.as_mut_slice().copy_from_slice(elem);
            } else {
                self.combine_pair(acc.as_slice(), elem, tmp.as_mut_slice(), dtype)?;
                acc.as_mut_slice().copy_from_slice(tmp.as_slice());
            }
            out.copy_from_slice(acc.as_slice());
        }
        Ok(())
    }
    /// Fixed-tree pairwise reduction for deterministic floating-point error control (`N03`/`N20`).
    ///
    /// # Errors
    ///
    /// Returns [`IterError::NoReductionIdentity`] for empty input without `init` or identity,
    /// [`IterError::UnsupportedOpDType`], or slice/domain errors.
    fn reduce_pairwise_contig(
        &self,
        src: &[u8],
        len: usize,
        init: Option<&[u8]>,
        out: &mut [u8],
        dtype: &DType,
    ) -> Result<(), IterError>;
}

fn validate_out(
    out: &NdArray,
    expected_shape: &[usize],
    expected_dtype: &DType,
    operation: &'static str,
    require_unique: bool,
) -> Result<(), IterError> {
    if out.shape() != expected_shape {
        return Err(IterError::OutputShapeMismatch {
            expected: expected_shape.to_vec(),
            actual: out.shape().to_vec(),
        });
    }
    if out.dtype().scalar_kind() != expected_dtype.scalar_kind()
        || out.dtype().item_size() != expected_dtype.item_size()
    {
        return Err(IterError::OutputDTypeMismatch {
            expected: format!("{expected_dtype}"),
            actual: format!("{}", out.dtype()),
        });
    }
    let raw = out.raw_buffer();
    let export_count = raw.export_count();
    if raw.is_frozen() || export_count > 0 {
        return Err(IterError::Mem(MemError::BufferExported {
            export_count,
            operation,
        }));
    }
    if !out.flags().is_writable() {
        return Err(IterError::Array(ArrayError::ReadOnlyView { operation }));
    }
    if require_unique && raw.strong_count() != 1 {
        return Err(IterError::Mem(MemError::BufferExported {
            export_count,
            operation,
        }));
    }
    Ok(())
}

fn copy_contiguous_into_view(out: &mut NdArray, native_flat: &[u8]) -> Result<(), IterError> {
    let numel = out.numel()?;
    let item_size = out.item_size();
    if numel == 0 {
        return Ok(());
    }
    let expected = numel
        .checked_mul(item_size)
        .ok_or_else(|| shape_error("output byte size overflowed"))?;
    let source_bytes = native_flat
        .get(..expected)
        .ok_or_else(|| shape_error("result buffer shorter than logical bytes"))?;
    let swapped: Option<Vec<u8>> = if out.dtype().needs_endian_swap() {
        let mut buffer = source_bytes.to_vec();
        for chunk in buffer.chunks_exact_mut(item_size) {
            swap_element_bytes(chunk, out.dtype());
        }
        Some(buffer)
    } else {
        None
    };
    let source: &[u8] = match &swapped {
        Some(buffer) => buffer,
        None => source_bytes,
    };
    let mut coords = vec![0usize; out.ndim()];
    let mut pos = 0usize;
    loop {
        let end = pos
            .checked_add(item_size)
            .ok_or_else(|| shape_error("output offset overflowed"))?;
        let elem = source
            .get(pos..end)
            .ok_or_else(|| shape_error("output buffer too small"))?;
        out.set_element_bytes(&coords, elem)?;
        pos = end;
        if out.ndim() == 0 || !advance_coords(&mut coords, out.shape()) {
            break;
        }
    }
    Ok(())
}

/// Applies a unary kernel over `x`, optionally writing into an explicit `out` buffer.
///
/// When `x` and (if present) `out` are disjoint, C-contiguous, and native-endian, execution takes
/// a zero-allocation contiguous fast path that bypasses [`CoalescedPlan`] construction and writes
/// directly via `out`'s exclusive `WriteLease`. Overlapping, non-contiguous, or big-endian `out`
/// targets fall back to staged native-endian execution so partial writes never leak on aliasing.
/// The `_oracle` parameter is retained for signature compatibility with callers sharing the
/// Layer-3 oracle.
///
/// # Errors
///
/// Returns [`IterError::UnsupportedOpDType`] when the kernel rejects the dtype,
/// [`IterError::OutputShapeMismatch`] / [`IterError::OutputDTypeMismatch`] for an incompatible
/// `out`, [`IterError::Mem`] (`E0106`) when `out` is frozen, exported, or non-aliasing and shared,
/// or wrapped array/memory errors.
pub fn ufunc_unary(
    kernel: &dyn UnaryKernel,
    x: &NdArray,
    out: Option<&mut NdArray>,
    _oracle: &DiophantineOracle,
) -> Result<NdArray, IterError> {
    let native_dtype = x.dtype().clone().into_native_if_scalar();
    if !kernel.supports(&native_dtype) {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", x.dtype()),
        });
    }
    let Some(item_size) = native_dtype.item_size() else {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", x.dtype()),
        });
    };
    let out_shape = x.shape().to_vec();
    let numel = x.numel()?;
    let x_contig_native = x.flags().is_c_contiguous() && !x.dtype().needs_endian_swap();

    if let Some(dst) = out {
        let shares_input = x.raw_buffer().ptr_eq(dst.raw_buffer());
        validate_out(dst, &out_shape, &native_dtype, "ufunc_unary", !shares_input)?;
        let dst_contig_native = dst.flags().is_c_contiguous() && !dst.dtype().needs_endian_swap();
        if !shares_input && dst_contig_native {
            if numel == 0 {
                return Ok(dst.clone());
            }
            if x_contig_native {
                if let Some((x_lease, x_range)) = x.try_as_contig_bytes()? {
                    if let Some((mut dst_lease, dst_range)) = dst.try_as_contig_bytes_mut()? {
                        kernel.apply_contig(
                            &x_lease[x_range],
                            &mut dst_lease[dst_range],
                            numel,
                            &native_dtype,
                        )?;
                    }
                }
                return Ok(dst.clone());
            }
            let plan = CoalescedPlan::build_for_fresh_out(&[x], &out_shape, item_size, true, None)?;
            if let Some((mut dst_lease, dst_range)) = dst.try_as_contig_bytes_mut()? {
                run_unary(kernel, &plan, x, &mut dst_lease[dst_range], &native_dtype)?;
            }
            return Ok(dst.clone());
        }
        let result = exec_unary_fresh(
            kernel,
            x,
            &out_shape,
            &native_dtype,
            item_size,
            numel,
            x_contig_native,
        )?;
        let flat = result.to_logical_bytes()?;
        copy_contiguous_into_view(dst, &flat)?;
        return Ok(dst.clone());
    }

    exec_unary_fresh(
        kernel,
        x,
        &out_shape,
        &native_dtype,
        item_size,
        numel,
        x_contig_native,
    )
}

fn exec_unary_fresh(
    kernel: &dyn UnaryKernel,
    x: &NdArray,
    out_shape: &[usize],
    native_dtype: &DType,
    item_size: usize,
    numel: usize,
    x_contig_native: bool,
) -> Result<NdArray, IterError> {
    let (mut buffer, strides) = alloc_contiguous_array(out_shape, native_dtype, x.governor())?;
    if numel > 0 {
        if x_contig_native {
            if let Some((x_lease, x_range)) = x.try_as_contig_bytes()? {
                let mut out_lease = buffer.try_begin_write_in_place("ufunc_unary")?;
                kernel.apply_contig(&x_lease[x_range], &mut out_lease, numel, native_dtype)?;
            }
        } else {
            let plan = CoalescedPlan::build_for_fresh_out(&[x], out_shape, item_size, true, None)?;
            let mut lease = buffer.try_begin_write_in_place("ufunc_unary")?;
            run_unary(kernel, &plan, x, &mut lease, native_dtype)?;
        }
    }
    Ok(NdArray::from_parts(
        buffer,
        0,
        out_shape,
        &strides,
        native_dtype.clone(),
        true,
        None,
        Arc::clone(x.governor()),
    )?)
}

/// Applies a binary kernel over broadcasted `lhs` and `rhs`, optionally writing into `out`.
///
/// When both inputs are same-shape, C-contiguous, and native-endian (and `out`, if present, is
/// disjoint, unique, C-contiguous, and native-endian), execution takes a zero-allocation contiguous
/// fast path bypassing [`CoalescedPlan`] construction and writing directly via `out`'s exclusive
/// `WriteLease`. Overlapping, non-contiguous, or big-endian `out` targets fall back to staged
/// native-endian execution. The `_oracle` parameter is retained for signature compatibility with
/// callers sharing the Layer-3 oracle.
///
/// # Errors
///
/// Returns [`IterError::UnsupportedOpDType`] for unsupported dtypes, wrapped promotion/broadcast
/// errors, [`IterError::OutputShapeMismatch`] / [`IterError::OutputDTypeMismatch`] for an
/// incompatible `out`, [`IterError::Mem`] (`E0106`) when `out` is frozen, exported, or non-aliasing
/// and shared, or wrapped array/memory errors.
pub fn ufunc_binary(
    kernel: &dyn BinaryKernel,
    lhs: &NdArray,
    rhs: &NdArray,
    out: Option<&mut NdArray>,
    _oracle: &DiophantineOracle,
) -> Result<NdArray, IterError> {
    let result_dtype = kernel.result_dtype(lhs.dtype(), rhs.dtype())?;
    let native_dtype = result_dtype.into_native_if_scalar();
    let Some(item_size) = native_dtype.item_size() else {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{native_dtype}"),
        });
    };
    let target_kind = native_dtype.scalar_kind();
    let lhs_cast = if lhs.dtype().scalar_kind() == target_kind {
        None
    } else {
        Some(lhs.astype(&native_dtype, CastingKind::Unsafe, OverflowPolicy::Wrap)?)
    };
    let rhs_cast = if rhs.dtype().scalar_kind() == target_kind {
        None
    } else {
        Some(rhs.astype(&native_dtype, CastingKind::Unsafe, OverflowPolicy::Wrap)?)
    };
    let lhs_ref: &NdArray = match &lhs_cast {
        Some(arr) => arr,
        None => lhs,
    };
    let rhs_ref: &NdArray = match &rhs_cast {
        Some(arr) => arr,
        None => rhs,
    };
    let out_shape = broadcast_shapes(lhs_ref.shape(), rhs_ref.shape(), kernel.op_name())?;
    let numel = checked_numel(&out_shape)?;
    let both_contig_native = lhs_ref.shape() == out_shape.as_slice()
        && rhs_ref.shape() == out_shape.as_slice()
        && lhs_ref.flags().is_c_contiguous()
        && rhs_ref.flags().is_c_contiguous()
        && !lhs_ref.dtype().needs_endian_swap()
        && !rhs_ref.dtype().needs_endian_swap();

    if let Some(dst) = out {
        let shares_input = lhs_ref.raw_buffer().ptr_eq(dst.raw_buffer())
            || rhs_ref.raw_buffer().ptr_eq(dst.raw_buffer());
        validate_out(
            dst,
            &out_shape,
            &native_dtype,
            "ufunc_binary",
            !shares_input,
        )?;
        let dst_contig_native = dst.flags().is_c_contiguous() && !dst.dtype().needs_endian_swap();
        if !shares_input && dst_contig_native {
            return exec_binary_disjoint_contig_out(
                kernel,
                lhs_ref,
                rhs_ref,
                dst,
                &out_shape,
                &native_dtype,
                item_size,
                numel,
                both_contig_native,
            );
        }
        let result = exec_binary_fresh(
            kernel,
            lhs_ref,
            rhs_ref,
            &out_shape,
            &native_dtype,
            item_size,
            numel,
            both_contig_native,
        )?;
        let flat = result.to_logical_bytes()?;
        copy_contiguous_into_view(dst, &flat)?;
        return Ok(dst.clone());
    }

    exec_binary_fresh(
        kernel,
        lhs_ref,
        rhs_ref,
        &out_shape,
        &native_dtype,
        item_size,
        numel,
        both_contig_native,
    )
}

#[allow(clippy::too_many_arguments)]
fn exec_binary_disjoint_contig_out(
    kernel: &dyn BinaryKernel,
    lhs_ref: &NdArray,
    rhs_ref: &NdArray,
    dst: &mut NdArray,
    out_shape: &[usize],
    native_dtype: &DType,
    item_size: usize,
    numel: usize,
    both_contig_native: bool,
) -> Result<NdArray, IterError> {
    if numel == 0 {
        return Ok(dst.clone());
    }
    if both_contig_native {
        if let Some((lhs_lease, lhs_range)) = lhs_ref.try_as_contig_bytes()? {
            if let Some((rhs_lease, rhs_range)) = rhs_ref.try_as_contig_bytes()? {
                if let Some((mut dst_lease, dst_range)) = dst.try_as_contig_bytes_mut()? {
                    kernel.apply_contig(
                        &lhs_lease[lhs_range],
                        &rhs_lease[rhs_range],
                        &mut dst_lease[dst_range],
                        numel,
                        native_dtype,
                    )?;
                }
            }
        }
        return Ok(dst.clone());
    }
    let plan =
        CoalescedPlan::build_for_fresh_out(&[lhs_ref, rhs_ref], out_shape, item_size, true, None)?;
    if let Some((mut dst_lease, dst_range)) = dst.try_as_contig_bytes_mut()? {
        run_binary(
            kernel,
            &plan,
            lhs_ref,
            rhs_ref,
            &mut dst_lease[dst_range],
            native_dtype,
        )?;
    }
    Ok(dst.clone())
}

#[allow(clippy::too_many_arguments)]
fn exec_binary_fresh(
    kernel: &dyn BinaryKernel,
    lhs_ref: &NdArray,
    rhs_ref: &NdArray,
    out_shape: &[usize],
    native_dtype: &DType,
    item_size: usize,
    numel: usize,
    both_contig_native: bool,
) -> Result<NdArray, IterError> {
    let (mut buffer, strides) =
        alloc_contiguous_array(out_shape, native_dtype, lhs_ref.governor())?;
    if numel > 0 {
        if both_contig_native {
            if let Some((lhs_lease, lhs_range)) = lhs_ref.try_as_contig_bytes()? {
                if let Some((rhs_lease, rhs_range)) = rhs_ref.try_as_contig_bytes()? {
                    let mut out_lease = buffer.try_begin_write_in_place("ufunc_binary")?;
                    kernel.apply_contig(
                        &lhs_lease[lhs_range],
                        &rhs_lease[rhs_range],
                        &mut out_lease,
                        numel,
                        native_dtype,
                    )?;
                }
            }
        } else {
            let plan = CoalescedPlan::build_for_fresh_out(
                &[lhs_ref, rhs_ref],
                out_shape,
                item_size,
                true,
                None,
            )?;
            let mut lease = buffer.try_begin_write_in_place("ufunc_binary")?;
            run_binary(kernel, &plan, lhs_ref, rhs_ref, &mut lease, native_dtype)?;
        }
    }
    Ok(NdArray::from_parts(
        buffer,
        0,
        out_shape,
        &strides,
        native_dtype.clone(),
        true,
        None,
        Arc::clone(lhs_ref.governor()),
    )?)
}

fn validate_where_mask(
    x: &NdArray,
    where_mask: Option<&NdArray>,
) -> Result<Option<Vec<u8>>, IterError> {
    let Some(mask) = where_mask else {
        return Ok(None);
    };
    let is_bool = matches!(
        mask.dtype(),
        DType::Scalar {
            kind: ScalarKind::Bool,
            ..
        }
    );
    if !is_bool {
        return Err(IterError::WhereMaskShapeMismatch {
            mask_shape: mask.shape().to_vec(),
            expected_shape: x.shape().to_vec(),
        });
    }
    let compatible = broadcast_shapes(x.shape(), mask.shape(), "where_mask")
        .is_ok_and(|shape| shape == x.shape());
    if !compatible {
        return Err(IterError::WhereMaskShapeMismatch {
            mask_shape: mask.shape().to_vec(),
            expected_shape: x.shape().to_vec(),
        });
    }
    let view = mask
        .broadcast_to(x.shape())
        .map_err(|_| IterError::WhereMaskShapeMismatch {
            mask_shape: mask.shape().to_vec(),
            expected_shape: x.shape().to_vec(),
        })?;
    Ok(Some(view.to_logical_bytes()?))
}

fn copy_owned_native(
    x: &NdArray,
    native_dtype: &DType,
    item_size: usize,
) -> Result<NdArray, IterError> {
    if !x.dtype().needs_endian_swap() {
        return Ok(x.to_owned_contiguous()?);
    }
    let out_shape = x.shape().to_vec();
    let (mut buffer, strides) = alloc_contiguous_array(&out_shape, native_dtype, x.governor())?;
    let staged = stage_native_bytes(x, item_size)?;
    if !staged.is_empty() {
        let mut lease = buffer.try_begin_write_in_place("ufunc_reduce")?;
        write_bytes_at(&mut lease, 0, &staged)?;
    }
    Ok(NdArray::from_parts(
        buffer,
        0,
        &out_shape,
        &strides,
        native_dtype.clone(),
        true,
        None,
        Arc::clone(x.governor()),
    )?)
}

struct ReduceCtx<'a> {
    x: &'a NdArray,
    x_lease: &'a [u8],
    x_base: i128,
    x_item: usize,
    x_swap: bool,
    elem_strides: &'a [usize],
    mask_flat: Option<&'a [u8]>,
    reduced_axes: &'a [usize],
    reduced_shape: &'a [usize],
    native_dtype: &'a DType,
    init_bytes: Option<&'a [u8]>,
}

fn gather_and_reduce_lane(
    kernel: &dyn ReduceKernel,
    ctx: &ReduceCtx<'_>,
    base_coords: &mut [usize],
    gathered: &mut Vec<u8>,
    out_elem: &mut [u8],
) -> Result<(), IterError> {
    let item_size = out_elem.len();
    gathered.clear();
    visit_coords(ctx.reduced_shape, |red_coords| {
        for (&axis, &coord) in ctx.reduced_axes.iter().zip(red_coords.iter()) {
            if let Some(slot) = base_coords.get_mut(axis) {
                *slot = coord;
            }
        }
        let mut linear = 0usize;
        for (&coord, &stride) in base_coords.iter().zip(ctx.elem_strides.iter()) {
            linear = linear.saturating_add(coord.saturating_mul(stride));
        }
        if ctx
            .mask_flat
            .is_some_and(|flat| flat.get(linear).copied().unwrap_or(0) == 0)
        {
            return Ok(());
        }
        let mut offset = ctx.x_base;
        for (&coord, &stride) in base_coords.iter().zip(ctx.x.strides().iter()) {
            offset = offset
                .checked_add(
                    i128::try_from(coord)
                        .unwrap_or(i128::MAX)
                        .saturating_mul(stride as i128),
                )
                .ok_or_else(offset_error)?;
        }
        let start = gathered.len();
        let needed = start
            .checked_add(ctx.x_item)
            .ok_or_else(|| shape_error("gather buffer overflowed"))?;
        gathered.resize(needed, 0);
        let slot = gathered
            .get_mut(start..needed)
            .ok_or_else(|| shape_error("gather slice out of range"))?;
        read_bytes_at(ctx.x_lease, offset, ctx.x_item, slot)?;
        if ctx.x_swap {
            swap_element_bytes(slot, ctx.x.dtype());
        }
        Ok(())
    })?;
    let count = gathered.len() / item_size;
    if count == 0 {
        if let Some(init) = ctx.init_bytes {
            return put_bytes(out_elem, init);
        }
        if let Some(identity) = kernel.identity(ctx.native_dtype) {
            let (encoded, enc_len) = encode_scalar_native_stack(identity, ctx.native_dtype)?;
            return put_bytes(out_elem, &encoded[..enc_len]);
        }
        return Err(IterError::NoReductionIdentity {
            op: kernel.op_name(),
            dtype: format!("{}", ctx.native_dtype),
        });
    }
    kernel.reduce_pairwise_contig(gathered, count, ctx.init_bytes, out_elem, ctx.native_dtype)
}

/// Reduces `x` over `axes` with optional `keepdims`, `initial`, and `where` mask.
///
/// # Errors
///
/// Returns [`IterError::NoReductionIdentity`] for an empty or all-masked lane without an initial
/// value or identity, wrapped duplicate/invalid-axis errors, [`IterError::WhereMaskShapeMismatch`]
/// for an incompatible mask, or wrapped array/memory errors.
pub fn ufunc_reduce(
    kernel: &dyn ReduceKernel,
    x: &NdArray,
    axes: Option<&[isize]>,
    keepdims: bool,
    initial: Option<ScalarValue>,
    where_mask: Option<&NdArray>,
) -> Result<NdArray, IterError> {
    let native_dtype = x.dtype().clone().into_native_if_scalar();
    let Some(item_size) = native_dtype.item_size() else {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", x.dtype()),
        });
    };
    let mask_flat = validate_where_mask(x, where_mask)?;
    // Validate `where_mask` and normalize endianness even for the empty-axis identity reduction.
    if matches!(axes, Some([])) {
        return copy_owned_native(x, &native_dtype, item_size);
    }
    let (reduced_axes, kept_axes, out_shape) = compute_reduce_layout(x.shape(), axes, keepdims)?;
    let out_numel = checked_numel(&out_shape)?;
    let (mut buffer, out_c_strides) =
        alloc_contiguous_array(&out_shape, &native_dtype, x.governor())?;
    if out_numel > 0 {
        let init_stack = match initial {
            Some(value) => Some(encode_scalar_native_stack(value, &native_dtype)?),
            None => None,
        };
        let init_slice: Option<&[u8]> = match &init_stack {
            Some((bytes, len)) => Some(&bytes[..*len]),
            None => None,
        };
        let reduced_shape: Vec<usize> = reduced_axes.iter().map(|&axis| x.shape()[axis]).collect();
        let num_reduced = checked_numel(&reduced_shape)?;
        let is_trailing_reduced = reduced_axes
            .iter()
            .enumerate()
            .all(|(i, &axis)| axis == x.ndim() - reduced_axes.len() + i);
        if mask_flat.is_none()
            && !x.dtype().needs_endian_swap()
            && x.flags().is_c_contiguous()
            && is_trailing_reduced
        {
            let x_lease = x.raw_buffer().try_begin_read()?;
            let mut out_lease = buffer.try_begin_write_in_place("ufunc_reduce")?;
            reduce_trailing_contig_lanes(
                kernel,
                &x_lease,
                x.byte_offset(),
                &mut out_lease,
                out_numel,
                num_reduced,
                item_size,
                init_slice,
                &native_dtype,
            )?;
        } else {
            let mut out_lease = buffer.try_begin_write_in_place("ufunc_reduce")?;
            reduce_strided_lanes(
                kernel,
                x,
                &kept_axes,
                &reduced_axes,
                &reduced_shape,
                num_reduced,
                item_size,
                mask_flat.as_deref(),
                init_slice,
                &native_dtype,
                &mut out_lease,
            )?;
        }
    }
    Ok(NdArray::from_parts(
        buffer,
        0,
        &out_shape,
        &out_c_strides,
        native_dtype,
        true,
        None,
        Arc::clone(x.governor()),
    )?)
}

#[allow(clippy::too_many_arguments)]
fn reduce_strided_lanes(
    kernel: &dyn ReduceKernel,
    x: &NdArray,
    kept_axes: &[usize],
    reduced_axes: &[usize],
    reduced_shape: &[usize],
    num_reduced: usize,
    item_size: usize,
    mask_flat: Option<&[u8]>,
    init_slice: Option<&[u8]>,
    native_dtype: &DType,
    out_slice: &mut [u8],
) -> Result<(), IterError> {
    let kept_shape: Vec<usize> = kept_axes.iter().map(|&axis| x.shape()[axis]).collect();
    let elem_strides = element_strides(x.shape())?;
    let x_lease = x.raw_buffer().try_begin_read()?;
    let ctx = ReduceCtx {
        x,
        x_lease: &x_lease,
        x_base: x.byte_offset() as i128,
        x_item: x.item_size(),
        x_swap: x.dtype().needs_endian_swap(),
        elem_strides: &elem_strides,
        mask_flat,
        reduced_axes,
        reduced_shape,
        native_dtype,
        init_bytes: init_slice,
    };
    let mut gathered: Vec<u8> = Vec::with_capacity(num_reduced.saturating_mul(item_size));
    let mut out_elem = ElemBuf::new(item_size);
    let mut base_coords = vec![0usize; x.ndim()];
    let mut lane = 0usize;
    visit_coords(&kept_shape, |kept_coords| {
        for (&axis, &coord) in kept_axes.iter().zip(kept_coords.iter()) {
            if let Some(slot) = base_coords.get_mut(axis) {
                *slot = coord;
            }
        }
        gather_and_reduce_lane(
            kernel,
            &ctx,
            &mut base_coords,
            &mut gathered,
            out_elem.as_mut_slice(),
        )?;
        let out_offset = lane
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("reduction output offset overflowed"))?;
        write_bytes_at(out_slice, out_offset as i128, out_elem.as_slice())?;
        lane += 1;
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn reduce_trailing_contig_lanes(
    kernel: &dyn ReduceKernel,
    x_lease: &[u8],
    x_base: usize,
    out_slice: &mut [u8],
    out_numel: usize,
    num_reduced: usize,
    item_size: usize,
    init_slice: Option<&[u8]>,
    native_dtype: &DType,
) -> Result<(), IterError> {
    let lane_bytes = num_reduced
        .checked_mul(item_size)
        .ok_or_else(|| shape_error("reduction lane byte size overflowed"))?;
    for lane in 0..out_numel {
        let start = lane
            .checked_mul(lane_bytes)
            .and_then(|off| x_base.checked_add(off))
            .ok_or_else(offset_error)?;
        let end = start.checked_add(lane_bytes).ok_or_else(offset_error)?;
        let src_lane = x_lease.get(start..end).ok_or_else(offset_error)?;
        let out_start = lane
            .checked_mul(item_size)
            .ok_or_else(|| shape_error("reduction output offset overflowed"))?;
        let out_end = out_start
            .checked_add(item_size)
            .ok_or_else(|| shape_error("reduction output offset overflowed"))?;
        let out_slot = out_slice
            .get_mut(out_start..out_end)
            .ok_or_else(|| shape_error("reduction output slice too small"))?;
        kernel.reduce_pairwise_contig(src_lane, num_reduced, init_slice, out_slot, native_dtype)?;
    }
    Ok(())
}

type ReduceLayout = (Vec<usize>, Vec<usize>, Vec<usize>);

fn compute_reduce_layout(
    shape: &[usize],
    axes: Option<&[isize]>,
    keepdims: bool,
) -> Result<ReduceLayout, IterError> {
    let ndim = shape.len();
    let reduced_axes = normalize_reduce_axes(axes, ndim)?;
    let mut reduced_flags = vec![false; ndim];
    for &axis in &reduced_axes {
        if let Some(flag) = reduced_flags.get_mut(axis) {
            *flag = true;
        }
    }
    let mut out_shape = Vec::with_capacity(ndim);
    let mut kept_axes = Vec::with_capacity(ndim);
    for (axis, (&flag, &dim)) in reduced_flags.iter().zip(shape.iter()).enumerate() {
        if flag {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(dim);
            kept_axes.push(axis);
        }
    }
    Ok((reduced_axes, kept_axes, out_shape))
}

fn compute_fiber_start(
    x: &NdArray,
    coords: &[usize],
    out_elem_strides: &[usize],
) -> Result<(i128, usize), IterError> {
    let mut x_off = x.byte_offset() as i128;
    let mut out_linear = 0usize;
    for ((&coord, &x_stride), &out_stride) in coords
        .iter()
        .zip(x.strides().iter())
        .zip(out_elem_strides.iter())
    {
        x_off = x_off
            .checked_add(
                i128::try_from(coord)
                    .unwrap_or(i128::MAX)
                    .saturating_mul(x_stride as i128),
            )
            .ok_or_else(offset_error)?;
        out_linear = out_linear.saturating_add(coord.saturating_mul(out_stride));
    }
    Ok((x_off, out_linear))
}

/// Computes the running accumulation of `x` along `axis`, preserving shape.
///
/// # Errors
///
/// Returns wrapped invalid-axis errors, unsupported dtype errors from the kernel, or wrapped
/// array/memory errors.
pub fn ufunc_accumulate(
    kernel: &dyn ReduceKernel,
    x: &NdArray,
    axis: isize,
) -> Result<NdArray, IterError> {
    let native_dtype = x.dtype().clone().into_native_if_scalar();
    let Some(item_size) = native_dtype.item_size() else {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", x.dtype()),
        });
    };
    let ax = normalize_axis(axis, x.ndim())?;
    let out_shape = x.shape().to_vec();
    let numel = x.numel()?;
    let (mut buffer, strides) = alloc_contiguous_array(&out_shape, &native_dtype, x.governor())?;
    if numel == 0 {
        return Ok(NdArray::from_parts(
            buffer,
            0,
            &out_shape,
            &strides,
            native_dtype,
            true,
            None,
            Arc::clone(x.governor()),
        )?);
    }
    let dim = x.shape()[ax];
    let x_swap = x.dtype().needs_endian_swap();
    let x_item = x.item_size();
    let x_lease = x.raw_buffer().try_begin_read()?;
    let out_elem_strides = element_strides(&out_shape)?;
    let other_axes: Vec<usize> = (0..x.ndim()).filter(|&a| a != ax).collect();
    let other_shape: Vec<usize> = other_axes.iter().map(|&a| x.shape()[a]).collect();
    let mut coords = vec![0usize; x.ndim()];
    let x_axis_stride_raw = x.strides()[ax];
    let x_axis_stride = x_axis_stride_raw as i128;
    let out_axis_stride = out_elem_strides[ax];
    let contig_fiber = !x_swap
        && x_item == item_size
        && out_axis_stride == 1
        && isize::try_from(x_item).ok() == Some(x_axis_stride_raw);
    let mut out_lease = buffer.try_begin_write_in_place("ufunc_accumulate")?;
    {
        let out_slice: &mut [u8] = &mut out_lease;
        if contig_fiber {
            let fiber_bytes = dim
                .checked_mul(item_size)
                .ok_or_else(|| shape_error("accumulate fiber byte size overflowed"))?;
            visit_coords(&other_shape, |other_coords| {
                coords.fill(0);
                for (&other_ax, &coord) in other_axes.iter().zip(other_coords.iter()) {
                    if let Some(slot) = coords.get_mut(other_ax) {
                        *slot = coord;
                    }
                }
                let (x_off, out_linear) = compute_fiber_start(x, &coords, &out_elem_strides)?;
                let x_start = usize::try_from(x_off).map_err(|_| offset_error())?;
                let x_end = x_start.checked_add(fiber_bytes).ok_or_else(offset_error)?;
                let src_fiber = x_lease.get(x_start..x_end).ok_or_else(offset_error)?;
                let out_start = out_linear.checked_mul(item_size).ok_or_else(offset_error)?;
                let out_end = out_start
                    .checked_add(fiber_bytes)
                    .ok_or_else(offset_error)?;
                let dst_fiber = out_slice
                    .get_mut(out_start..out_end)
                    .ok_or_else(offset_error)?;
                kernel.accumulate_contig_prefix(src_fiber, dst_fiber, dim, &native_dtype)
            })?;
        } else {
            accumulate_strided_fibers(
                kernel,
                x,
                &x_lease,
                out_slice,
                &other_axes,
                &other_shape,
                &out_elem_strides,
                dim,
                x_axis_stride,
                out_axis_stride,
                x_item,
                x_swap,
                item_size,
                &native_dtype,
                &mut coords,
            )?;
        }
    }
    drop(out_lease);
    Ok(NdArray::from_parts(
        buffer,
        0,
        &out_shape,
        &strides,
        native_dtype,
        true,
        None,
        Arc::clone(x.governor()),
    )?)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_strided_fibers(
    kernel: &dyn ReduceKernel,
    x: &NdArray,
    x_lease: &[u8],
    out_slice: &mut [u8],
    other_axes: &[usize],
    other_shape: &[usize],
    out_elem_strides: &[usize],
    dim: usize,
    x_axis_stride: i128,
    out_axis_stride: usize,
    x_item: usize,
    x_swap: bool,
    item_size: usize,
    native_dtype: &DType,
    coords: &mut [usize],
) -> Result<(), IterError> {
    let mut acc = ElemBuf::new(item_size);
    let mut elem = ElemBuf::new(item_size);
    let mut temp = ElemBuf::new(item_size);
    visit_coords(other_shape, |other_coords| {
        coords.fill(0);
        for (&other_ax, &coord) in other_axes.iter().zip(other_coords.iter()) {
            if let Some(slot) = coords.get_mut(other_ax) {
                *slot = coord;
            }
        }
        let (x_off, out_linear) = compute_fiber_start(x, coords, out_elem_strides)?;
        for step in 0..dim {
            let off = x_off
                .checked_add((step as i128).saturating_mul(x_axis_stride))
                .ok_or_else(offset_error)?;
            read_bytes_at(x_lease, off, x_item, elem.as_mut_slice())?;
            if x_swap {
                swap_element_bytes(elem.as_mut_slice(), x.dtype());
            }
            if step == 0 {
                acc.as_mut_slice().copy_from_slice(elem.as_slice());
            } else {
                kernel.combine_pair(
                    acc.as_slice(),
                    elem.as_slice(),
                    temp.as_mut_slice(),
                    native_dtype,
                )?;
                acc.as_mut_slice().copy_from_slice(temp.as_slice());
            }
            let out_pos = out_linear
                .saturating_add(step.saturating_mul(out_axis_stride))
                .saturating_mul(item_size);
            write_bytes_at(out_slice, out_pos as i128, acc.as_slice())?;
        }
        Ok(())
    })
}

/// Reduces slices of `x` along `axis` at the given `indices` following `NumPy`'s `reduceat` rules.
///
/// # Errors
///
/// Returns wrapped index-out-of-bounds errors (`E0209`), invalid-axis errors, or kernel errors.
pub fn ufunc_reduceat(
    kernel: &dyn ReduceKernel,
    x: &NdArray,
    indices: &[isize],
    axis: isize,
) -> Result<NdArray, IterError> {
    let native_dtype = x.dtype().clone().into_native_if_scalar();
    let Some(item_size) = native_dtype.item_size() else {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", x.dtype()),
        });
    };
    let ax = normalize_axis(axis, x.ndim())?;
    let dim = x.shape()[ax];
    let mut norm_indices = Vec::with_capacity(indices.len());
    for &index in indices {
        norm_indices.push(normalize_index(ax, index, dim)?);
    }
    let mut out_shape = x.shape().to_vec();
    out_shape[ax] = norm_indices.len();
    let out_numel = checked_numel(&out_shape)?;
    let (mut buffer, strides) = alloc_contiguous_array(&out_shape, &native_dtype, x.governor())?;
    if out_numel == 0 {
        return Ok(NdArray::from_parts(
            buffer,
            0,
            &out_shape,
            &strides,
            native_dtype,
            true,
            None,
            Arc::clone(x.governor()),
        )?);
    }
    let out_elem_strides = element_strides(&out_shape)?;
    let other_axes: Vec<usize> = (0..x.ndim()).filter(|&a| a != ax).collect();
    let other_shape: Vec<usize> = other_axes.iter().map(|&a| x.shape()[a]).collect();
    let x_lease = x.raw_buffer().try_begin_read()?;
    let x_axis_stride = x.strides()[ax] as i128;
    let out_axis_stride = out_elem_strides[ax];
    let mut coords = vec![0usize; x.ndim()];
    let mut gathered: Vec<u8> = Vec::new();
    let mut out_elem = ElemBuf::new(item_size);
    let mut out_lease = buffer.try_begin_write_in_place("ufunc_reduceat")?;
    {
        let out_slice: &mut [u8] = &mut out_lease;
        let ctx = ReduceAtCtx {
            x,
            x_lease: &x_lease,
            norm_indices: &norm_indices,
            dim,
            x_axis_stride,
            out_axis_stride,
            native_dtype: &native_dtype,
        };
        visit_coords(&other_shape, |other_coords| {
            coords.fill(0);
            for (&other_ax, &coord) in other_axes.iter().zip(other_coords.iter()) {
                if let Some(slot) = coords.get_mut(other_ax) {
                    *slot = coord;
                }
            }
            let (x_off, out_linear) = compute_fiber_start(x, &coords, &out_elem_strides)?;
            reduceat_fiber(
                kernel,
                &ctx,
                x_off,
                out_linear,
                &mut gathered,
                out_elem.as_mut_slice(),
                out_slice,
            )
        })?;
    }
    drop(out_lease);
    Ok(NdArray::from_parts(
        buffer,
        0,
        &out_shape,
        &strides,
        native_dtype,
        true,
        None,
        Arc::clone(x.governor()),
    )?)
}

struct ReduceAtCtx<'a> {
    x: &'a NdArray,
    x_lease: &'a [u8],
    norm_indices: &'a [usize],
    dim: usize,
    x_axis_stride: i128,
    out_axis_stride: usize,
    native_dtype: &'a DType,
}

fn reduceat_fiber(
    kernel: &dyn ReduceKernel,
    ctx: &ReduceAtCtx<'_>,
    x_off: i128,
    out_linear: usize,
    gathered: &mut Vec<u8>,
    out_elem: &mut [u8],
    out_slice: &mut [u8],
) -> Result<(), IterError> {
    let x_item = ctx.x.item_size();
    let x_swap = ctx.x.dtype().needs_endian_swap();
    let item_size = out_elem.len();
    for (idx_pos, &start) in ctx.norm_indices.iter().enumerate() {
        let end = ctx
            .norm_indices
            .get(idx_pos + 1)
            .copied()
            .unwrap_or(ctx.dim);
        let out_pos = out_linear
            .saturating_add(idx_pos.saturating_mul(ctx.out_axis_stride))
            .saturating_mul(item_size);
        if start < end {
            gathered.clear();
            for step in start..end {
                let off = x_off
                    .checked_add((step as i128).saturating_mul(ctx.x_axis_stride))
                    .ok_or_else(offset_error)?;
                let start_len = gathered.len();
                let needed = start_len
                    .checked_add(x_item)
                    .ok_or_else(|| shape_error("reduceat gather overflowed"))?;
                gathered.resize(needed, 0);
                let slot = gathered
                    .get_mut(start_len..needed)
                    .ok_or_else(|| shape_error("reduceat gather slice out of range"))?;
                read_bytes_at(ctx.x_lease, off, x_item, slot)?;
                if x_swap {
                    swap_element_bytes(slot, ctx.x.dtype());
                }
            }
            kernel.reduce_pairwise_contig(
                gathered,
                end - start,
                None,
                out_elem,
                ctx.native_dtype,
            )?;
        } else {
            let off = x_off
                .checked_add((start as i128).saturating_mul(ctx.x_axis_stride))
                .ok_or_else(offset_error)?;
            read_bytes_at(ctx.x_lease, off, x_item, out_elem)?;
            if x_swap {
                swap_element_bytes(out_elem, ctx.x.dtype());
            }
        }
        write_bytes_at(out_slice, out_pos as i128, out_elem)?;
    }
    Ok(())
}

/// Computes the outer product/binary combination with output shape `a.shape ++ b.shape`.
///
/// # Errors
///
/// Propagates [`ufunc_binary`] errors.
pub fn ufunc_outer(
    kernel: &dyn BinaryKernel,
    a: &NdArray,
    b: &NdArray,
) -> Result<NdArray, IterError> {
    let mut a_exp = a.clone();
    for _ in 0..b.ndim() {
        a_exp = a_exp.expand_dims(-1)?;
    }
    let mut b_exp = b.clone();
    for _ in 0..a.ndim() {
        b_exp = b_exp.expand_dims(0)?;
    }
    ufunc_binary(
        kernel,
        &a_exp,
        &b_exp,
        None,
        &DiophantineOracle::default_oracle(),
    )
}

fn check_at_target(
    target: &NdArray,
    operation: &'static str,
    require_unique: bool,
) -> Result<(), IterError> {
    let raw = target.raw_buffer();
    let export_count = raw.export_count();
    if raw.is_frozen() || export_count > 0 {
        return Err(IterError::Mem(MemError::BufferExported {
            export_count,
            operation,
        }));
    }
    if !target.flags().is_writable() {
        return Err(IterError::Array(ArrayError::ReadOnlyView { operation }));
    }
    if require_unique && raw.strong_count() != 1 {
        return Err(IterError::Mem(MemError::BufferExported {
            export_count,
            operation,
        }));
    }
    Ok(())
}

fn decode_int_chunk(kind: ScalarKind, order: ByteOrder, chunk: &[u8]) -> Option<i128> {
    let value: i128 = match kind {
        ScalarKind::Int8 => i128::from(i8::from_le_bytes([*chunk.first()?])),
        ScalarKind::Int16 => {
            let bytes = get_array::<2>(chunk).ok()?;
            let raw = match order {
                ByteOrder::Little => i16::from_le_bytes(bytes),
                ByteOrder::Big => i16::from_be_bytes(bytes),
            };
            i128::from(raw)
        }
        ScalarKind::Int32 => {
            let bytes = get_array::<4>(chunk).ok()?;
            let raw = match order {
                ByteOrder::Little => i32::from_le_bytes(bytes),
                ByteOrder::Big => i32::from_be_bytes(bytes),
            };
            i128::from(raw)
        }
        ScalarKind::Int64 => {
            let bytes = get_array::<8>(chunk).ok()?;
            let raw = match order {
                ByteOrder::Little => i64::from_le_bytes(bytes),
                ByteOrder::Big => i64::from_be_bytes(bytes),
            };
            i128::from(raw)
        }
        ScalarKind::UInt8 => i128::from(*chunk.first()?),
        ScalarKind::UInt16 => {
            let bytes = get_array::<2>(chunk).ok()?;
            let raw = match order {
                ByteOrder::Little => u16::from_le_bytes(bytes),
                ByteOrder::Big => u16::from_be_bytes(bytes),
            };
            i128::from(raw)
        }
        ScalarKind::UInt32 => {
            let bytes = get_array::<4>(chunk).ok()?;
            let raw = match order {
                ByteOrder::Little => u32::from_le_bytes(bytes),
                ByteOrder::Big => u32::from_be_bytes(bytes),
            };
            i128::from(raw)
        }
        ScalarKind::UInt64 => {
            let bytes = get_array::<8>(chunk).ok()?;
            let raw = match order {
                ByteOrder::Little => u64::from_le_bytes(bytes),
                ByteOrder::Big => u64::from_be_bytes(bytes),
            };
            i128::from(raw)
        }
        _ => return None,
    };
    Some(value)
}

fn decode_index_array(
    view: &NdArray,
    axis: usize,
    dim: usize,
    operation: &'static str,
) -> Result<Vec<usize>, IterError> {
    let DType::Scalar { kind, order } = view.dtype() else {
        return Err(IterError::ScatterShapeMismatch {
            op: operation,
            reason: "index arrays must have an integer dtype",
        });
    };
    let kind = *kind;
    let order = *order;
    if !matches!(
        kind,
        ScalarKind::Int8
            | ScalarKind::Int16
            | ScalarKind::Int32
            | ScalarKind::Int64
            | ScalarKind::UInt8
            | ScalarKind::UInt16
            | ScalarKind::UInt32
            | ScalarKind::UInt64
    ) {
        return Err(IterError::ScatterShapeMismatch {
            op: operation,
            reason: "index arrays must have an integer dtype",
        });
    }
    let Some(item_size) = kind.byte_size() else {
        return Err(IterError::ScatterShapeMismatch {
            op: operation,
            reason: "index arrays must have a fixed byte size",
        });
    };
    let bytes = view.to_logical_bytes()?;
    let mut out = Vec::with_capacity(view.numel()?);
    let dim_i = i128::try_from(dim).unwrap_or(i128::MAX);
    for chunk in bytes.chunks_exact(item_size) {
        let Some(raw) = decode_int_chunk(kind, order, chunk) else {
            return Err(IterError::ScatterShapeMismatch {
                op: operation,
                reason: "index arrays must have an integer dtype",
            });
        };
        let norm = if raw < 0 { raw + dim_i } else { raw };
        if norm < 0 || norm >= dim_i {
            return Err(IterError::Array(ArrayError::IndexOutOfBounds {
                axis,
                index: isize::try_from(raw).unwrap_or(isize::MAX),
                dim,
            }));
        }
        out.push(usize::try_from(norm).map_err(|_| {
            IterError::Array(ArrayError::IndexOutOfBounds {
                axis,
                index: isize::try_from(raw).unwrap_or(isize::MAX),
                dim,
            })
        })?);
    }
    Ok(out)
}

fn stage_native_bytes(view: &NdArray, item_size: usize) -> Result<Vec<u8>, IterError> {
    let numel = view.numel()?;
    let lease = view.raw_buffer().try_begin_read()?;
    let base = view.byte_offset() as i128;
    let swap = view.dtype().needs_endian_swap();
    let mut out = Vec::with_capacity(numel.saturating_mul(item_size));
    visit_coords(view.shape(), |coords| {
        let mut offset = base;
        for (&coord, &stride) in coords.iter().zip(view.strides().iter()) {
            offset = offset
                .checked_add(
                    i128::try_from(coord)
                        .unwrap_or(i128::MAX)
                        .saturating_mul(stride as i128),
                )
                .ok_or_else(offset_error)?;
        }
        let start = out.len();
        let needed = start
            .checked_add(item_size)
            .ok_or_else(|| shape_error("staging buffer overflowed"))?;
        out.resize(needed, 0);
        let slot = out
            .get_mut(start..needed)
            .ok_or_else(|| shape_error("staging slice out of range"))?;
        read_bytes_at(&lease, offset, item_size, slot)?;
        if swap {
            swap_element_bytes(slot, view.dtype());
        }
        Ok(())
    })?;
    Ok(out)
}

fn read_view_elem_native(
    view: &NdArray,
    lease: &[u8],
    coords: &[usize],
    item_size: usize,
    dst: &mut [u8],
) -> Result<(), IterError> {
    let mut offset = view.byte_offset() as i128;
    for (&coord, &stride) in coords.iter().zip(view.strides().iter()) {
        offset = offset
            .checked_add(
                i128::try_from(coord)
                    .unwrap_or(i128::MAX)
                    .saturating_mul(stride as i128),
            )
            .ok_or_else(offset_error)?;
    }
    read_bytes_at(lease, offset, item_size, dst)?;
    if view.dtype().needs_endian_swap() {
        let slot = dst
            .get_mut(..item_size)
            .ok_or_else(|| shape_error("value element buffer too small"))?;
        swap_element_bytes(slot, view.dtype());
    }
    Ok(())
}

struct ScatterCtx<'a> {
    target_native: &'a DType,
    target_swap: bool,
    item_size: usize,
}

fn apply_scatter_element(
    kernel: &dyn BinaryKernel,
    target: &mut NdArray,
    coords: &[usize],
    value_native: &[u8],
    ctx: &ScatterCtx<'_>,
    out_buf: &mut [u8],
) -> Result<(), IterError> {
    let mut current = target.get_element_bytes(coords)?;
    if ctx.target_swap {
        let chunk = current
            .get_mut(..ctx.item_size)
            .ok_or_else(|| shape_error("target element truncated"))?;
        swap_element_bytes(chunk, target.dtype());
    }
    let current_slice = current
        .get(..ctx.item_size)
        .ok_or_else(|| shape_error("target element truncated"))?;
    let value_slice = value_native
        .get(..ctx.item_size)
        .ok_or_else(|| shape_error("value element truncated"))?;
    let out_slice = out_buf
        .get_mut(..ctx.item_size)
        .ok_or_else(|| shape_error("scatter result buffer too small"))?;
    kernel.apply_contig(current_slice, value_slice, out_slice, 1, ctx.target_native)?;
    if ctx.target_swap {
        swap_element_bytes(out_slice, target.dtype());
    }
    target.set_element_bytes(coords, out_slice)?;
    Ok(())
}

fn prepare_at_indices(
    target: &NdArray,
    indices: &[&NdArray],
) -> Result<(Vec<usize>, Vec<Vec<usize>>), IterError> {
    if indices.is_empty() {
        return Err(IterError::EmptyOperandList { op: "ufunc_at" });
    }
    if indices.len() > target.ndim() {
        return Err(IterError::ScatterShapeMismatch {
            op: "ufunc_at",
            reason: "more index arrays than target axes",
        });
    }
    let mut bcast_shape = indices[0].shape().to_vec();
    for arr in &indices[1..] {
        bcast_shape = broadcast_shapes(&bcast_shape, arr.shape(), "ufunc_at").map_err(|_| {
            IterError::ScatterShapeMismatch {
                op: "ufunc_at",
                reason: "index arrays cannot broadcast together",
            }
        })?;
    }
    let mut norm_indices: Vec<Vec<usize>> = Vec::with_capacity(indices.len());
    for (axis, arr) in indices.iter().enumerate() {
        let view = arr
            .broadcast_to(&bcast_shape)
            .map_err(|_| IterError::ScatterShapeMismatch {
                op: "ufunc_at",
                reason: "index array cannot broadcast to common index shape",
            })?;
        let dim = target.shape()[axis];
        norm_indices.push(decode_index_array(&view, axis, dim, "ufunc_at")?);
    }
    Ok((bcast_shape, norm_indices))
}

fn validate_and_cast_at_values(
    kernel: &dyn BinaryKernel,
    target: &NdArray,
    values: &NdArray,
    expected_shape: &[usize],
    op: &'static str,
    reason: &'static str,
) -> Result<(DType, usize, Option<NdArray>), IterError> {
    let target_native = target.dtype().clone().into_native_if_scalar();
    let target_kind = target_native.scalar_kind();
    let Some(item_size) = target_native.item_size() else {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", target.dtype()),
        });
    };
    let result_dtype = kernel.result_dtype(&target_native, &target_native)?;
    if result_dtype.scalar_kind() != target_kind {
        return Err(IterError::UnsupportedOpDType {
            op: kernel.op_name(),
            dtype: format!("{}", target.dtype()),
        });
    }
    let values_cast = if values.dtype().scalar_kind() == target_kind {
        None
    } else {
        Some(values.astype(&target_native, CastingKind::Unsafe, OverflowPolicy::Wrap)?)
    };
    let values_ref: &NdArray = match &values_cast {
        Some(arr) => arr,
        None => values,
    };
    let _ = values_ref
        .broadcast_to(expected_shape)
        .map_err(|_| IterError::ScatterShapeMismatch { op, reason })?;
    Ok((target_native, item_size, values_cast))
}

struct ScatterLeaseCtx<'a> {
    target_native: &'a DType,
    target_dtype: &'a DType,
    target_swap: bool,
    item_size: usize,
    elem_strides: &'a [usize],
}

fn apply_scatter_in_lease(
    kernel: &dyn BinaryKernel,
    target_slice: &mut [u8],
    coords: &[usize],
    value_native: &[u8],
    ctx: &ScatterLeaseCtx<'_>,
    scratch: (&mut [u8], &mut [u8]),
) -> Result<(), IterError> {
    let (cur_buf, out_buf) = scratch;
    let mut linear = 0usize;
    for (&coord, &stride) in coords.iter().zip(ctx.elem_strides.iter()) {
        linear = linear.saturating_add(coord.saturating_mul(stride));
    }
    let byte_off = linear
        .checked_mul(ctx.item_size)
        .ok_or_else(|| shape_error("scatter byte offset overflowed"))?;
    let byte_end = byte_off
        .checked_add(ctx.item_size)
        .ok_or_else(|| shape_error("scatter byte offset overflowed"))?;
    let slot = target_slice
        .get(byte_off..byte_end)
        .ok_or_else(offset_error)?;
    let cur_slice = cur_buf
        .get_mut(..ctx.item_size)
        .ok_or_else(|| shape_error("target element buffer too small"))?;
    cur_slice.copy_from_slice(slot);
    if ctx.target_swap {
        swap_element_bytes(cur_slice, ctx.target_dtype);
    }
    let value_slice = value_native
        .get(..ctx.item_size)
        .ok_or_else(|| shape_error("value element truncated"))?;
    let out_slice = out_buf
        .get_mut(..ctx.item_size)
        .ok_or_else(|| shape_error("scatter result buffer too small"))?;
    kernel.apply_contig(cur_slice, value_slice, out_slice, 1, ctx.target_native)?;
    if ctx.target_swap {
        swap_element_bytes(out_slice, ctx.target_dtype);
    }
    let slot_mut = target_slice
        .get_mut(byte_off..byte_end)
        .ok_or_else(offset_error)?;
    slot_mut.copy_from_slice(out_slice);
    Ok(())
}

/// Unbuffered in-place scatter-update (`N17`): mutates `target` sequentially handling duplicate
/// indices and staging an aliased RHS before the first write.
///
/// When `target` is C-contiguous and disjoint from `values`, a single exclusive `WriteLease` is
/// held across the entire scatter loop to avoid per-element allocation and atomic CAS traffic.
///
/// # Errors
///
/// Returns wrapped read-only (`E0214`) / exported or non-aliasing shared (`E0106`) target errors,
/// [`IterError::ScatterShapeMismatch`] for incompatible index/value shapes,
/// wrapped out-of-bounds index errors (`E0209`), or kernel errors.
pub fn ufunc_at(
    kernel: &dyn BinaryKernel,
    target: &mut NdArray,
    indices: &[&NdArray],
    values: &NdArray,
    oracle: &DiophantineOracle,
) -> Result<(), IterError> {
    check_at_target(target, "ufunc_at", false)?;
    let (bcast_shape, norm_indices) = prepare_at_indices(target, indices)?;
    let indexed_axes = indices.len();
    let trailing_shape = target.shape()[indexed_axes..].to_vec();
    let mut expected_shape = bcast_shape.clone();
    expected_shape.extend_from_slice(&trailing_shape);
    let expected_numel = checked_numel(&expected_shape)?;
    let (target_native, item_size, values_cast) = validate_and_cast_at_values(
        kernel,
        target,
        values,
        &expected_shape,
        "ufunc_at",
        "values shape cannot broadcast onto indexed target slice",
    )?;
    let values_ref: &NdArray = match &values_cast {
        Some(arr) => arr,
        None => values,
    };
    let bcast_values = values_ref.broadcast_to(&expected_shape)?;
    if expected_numel == 0 {
        return Ok(());
    }
    let overlap = oracle.analyze(target, values_ref) != OverlapVerdict::Disjoint
        || values_ref.raw_buffer().ptr_eq(target.raw_buffer());
    if !overlap && !values.raw_buffer().ptr_eq(target.raw_buffer()) {
        check_at_target(target, "ufunc_at", true)?;
    }
    let staged = if overlap {
        Some(stage_native_bytes(&bcast_values, item_size)?)
    } else {
        None
    };
    let values_lease = if staged.is_none() {
        Some(bcast_values.raw_buffer().try_begin_read()?)
    } else {
        None
    };
    let trailing_numel = checked_numel(&trailing_shape)?;
    let bcast_rank = bcast_shape.len();

    if !overlap && target.flags().is_c_contiguous() {
        return scatter_at_contig_lease(
            kernel,
            target,
            &bcast_values,
            values_lease.as_deref(),
            &expected_shape,
            &norm_indices,
            indexed_axes,
            bcast_rank,
            trailing_numel,
            &target_native,
            item_size,
        );
    }

    scatter_at_fallback(
        kernel,
        target,
        &bcast_values,
        staged.as_deref(),
        values_lease.as_deref(),
        &expected_shape,
        &norm_indices,
        indexed_axes,
        bcast_rank,
        trailing_numel,
        &target_native,
        item_size,
    )
}

fn fill_at_target_coords(
    target_coords: &mut [usize],
    norm_indices: &[Vec<usize>],
    coords: &[usize],
    indexed_axes: usize,
    bcast_rank: usize,
    expected_lin: usize,
    trailing_numel: usize,
) -> Result<(), IterError> {
    let bcast_lin = expected_lin.checked_div(trailing_numel).unwrap_or(0);
    for (slot, list) in target_coords[..indexed_axes]
        .iter_mut()
        .zip(norm_indices.iter())
    {
        *slot = list
            .get(bcast_lin)
            .copied()
            .ok_or_else(|| shape_error("normalized index missing"))?;
    }
    for (slot, &coord) in target_coords[indexed_axes..]
        .iter_mut()
        .zip(coords[bcast_rank..].iter())
    {
        *slot = coord;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scatter_at_fallback(
    kernel: &dyn BinaryKernel,
    target: &mut NdArray,
    bcast_values: &NdArray,
    staged: Option<&[u8]>,
    values_lease: Option<&[u8]>,
    expected_shape: &[usize],
    norm_indices: &[Vec<usize>],
    indexed_axes: usize,
    bcast_rank: usize,
    trailing_numel: usize,
    target_native: &DType,
    item_size: usize,
) -> Result<(), IterError> {
    let ctx = ScatterCtx {
        target_native,
        target_swap: target.dtype().needs_endian_swap(),
        item_size,
    };
    let mut target_coords = vec![0usize; target.ndim()];
    let mut value_elem = ElemBuf::new(item_size);
    let mut out_elem = ElemBuf::new(item_size);
    let mut expected_lin = 0usize;
    visit_coords(expected_shape, |coords| {
        fill_at_target_coords(
            &mut target_coords,
            norm_indices,
            coords,
            indexed_axes,
            bcast_rank,
            expected_lin,
            trailing_numel,
        )?;
        if let Some(staged_bytes) = staged {
            let start = expected_lin
                .checked_mul(item_size)
                .ok_or_else(|| shape_error("staged value offset overflowed"))?;
            let end = start
                .checked_add(item_size)
                .ok_or_else(|| shape_error("staged value offset overflowed"))?;
            let src = staged_bytes
                .get(start..end)
                .ok_or_else(|| shape_error("staged values buffer too short"))?;
            put_bytes(value_elem.as_mut_slice(), src)?;
        } else if let Some(lease) = values_lease {
            read_view_elem_native(
                bcast_values,
                lease,
                coords,
                item_size,
                value_elem.as_mut_slice(),
            )?;
        }
        apply_scatter_element(
            kernel,
            &mut *target,
            &target_coords,
            value_elem.as_slice(),
            &ctx,
            out_elem.as_mut_slice(),
        )?;
        expected_lin += 1;
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn scatter_at_contig_lease(
    kernel: &dyn BinaryKernel,
    target: &mut NdArray,
    bcast_values: &NdArray,
    values_lease: Option<&[u8]>,
    expected_shape: &[usize],
    norm_indices: &[Vec<usize>],
    indexed_axes: usize,
    bcast_rank: usize,
    trailing_numel: usize,
    target_native: &DType,
    item_size: usize,
) -> Result<(), IterError> {
    let target_dtype = target.dtype().clone();
    let target_swap = target_dtype.needs_endian_swap();
    let elem_strides = element_strides(target.shape())?;
    let lease_ctx = ScatterLeaseCtx {
        target_native,
        target_dtype: &target_dtype,
        target_swap,
        item_size,
        elem_strides: &elem_strides,
    };
    let mut target_coords = vec![0usize; target.ndim()];
    let mut value_elem = ElemBuf::new(item_size);
    let mut cur_elem = ElemBuf::new(item_size);
    let mut out_elem = ElemBuf::new(item_size);
    let mut expected_lin = 0usize;
    let Some((mut target_lease, target_range)) = target.try_as_contig_bytes_mut()? else {
        return Err(shape_error(
            "expected C-contiguous target for scatter lease",
        ));
    };
    let target_slice = &mut target_lease[target_range];
    visit_coords(expected_shape, |coords| {
        fill_at_target_coords(
            &mut target_coords,
            norm_indices,
            coords,
            indexed_axes,
            bcast_rank,
            expected_lin,
            trailing_numel,
        )?;
        if let Some(lease) = values_lease {
            read_view_elem_native(
                bcast_values,
                lease,
                coords,
                item_size,
                value_elem.as_mut_slice(),
            )?;
        }
        apply_scatter_in_lease(
            kernel,
            target_slice,
            &target_coords,
            value_elem.as_slice(),
            &lease_ctx,
            (cur_elem.as_mut_slice(), out_elem.as_mut_slice()),
        )?;
        expected_lin += 1;
        Ok(())
    })
}

fn select_bool_coords(target: &NdArray, mask: &NdArray) -> Result<Vec<Vec<usize>>, IterError> {
    let is_bool = matches!(
        mask.dtype(),
        DType::Scalar {
            kind: ScalarKind::Bool,
            ..
        }
    );
    if !is_bool {
        return Err(IterError::ScatterShapeMismatch {
            op: "ufunc_at_bool",
            reason: "mask must have Bool dtype",
        });
    }
    let compatible = broadcast_shapes(target.shape(), mask.shape(), "ufunc_at_bool")
        .is_ok_and(|shape| shape == target.shape());
    if !compatible {
        return Err(IterError::ScatterShapeMismatch {
            op: "ufunc_at_bool",
            reason: "mask shape cannot broadcast onto target shape",
        });
    }
    let mask_view =
        mask.broadcast_to(target.shape())
            .map_err(|_| IterError::ScatterShapeMismatch {
                op: "ufunc_at_bool",
                reason: "mask shape cannot broadcast onto target shape",
            })?;
    let mask_bytes = mask_view.to_logical_bytes()?;
    let mut selected: Vec<Vec<usize>> = Vec::new();
    let mut linear = 0usize;
    visit_coords(target.shape(), |coords| {
        if mask_bytes.get(linear).copied().unwrap_or(0) != 0 {
            selected.push(coords.to_vec());
        }
        linear += 1;
        Ok(())
    })?;
    Ok(selected)
}

/// Boolean-mask variant of [`ufunc_at`]: updates target positions selected by `mask` in row-major
/// order with sequential duplicate-safe semantics.
///
/// # Errors
///
/// Returns wrapped read-only / exported target errors, [`IterError::ScatterShapeMismatch`] for a
/// non-`Bool` or incompatible mask / value shape, or kernel errors.
pub fn ufunc_at_bool(
    kernel: &dyn BinaryKernel,
    target: &mut NdArray,
    mask: &NdArray,
    values: &NdArray,
    oracle: &DiophantineOracle,
) -> Result<(), IterError> {
    check_at_target(target, "ufunc_at_bool", false)?;
    let selected = select_bool_coords(target, mask)?;
    let expected_shape = vec![selected.len()];
    let (target_native, item_size, values_cast) = validate_and_cast_at_values(
        kernel,
        target,
        values,
        &expected_shape,
        "ufunc_at_bool",
        "values cannot broadcast onto selected element count",
    )?;
    let values_ref: &NdArray = match &values_cast {
        Some(arr) => arr,
        None => values,
    };
    let bcast_values = values_ref.broadcast_to(&expected_shape)?;
    if selected.is_empty() {
        return Ok(());
    }
    let overlap = oracle.analyze(target, values_ref) != OverlapVerdict::Disjoint
        || values_ref.raw_buffer().ptr_eq(target.raw_buffer());
    if !overlap && !values.raw_buffer().ptr_eq(target.raw_buffer()) {
        check_at_target(target, "ufunc_at_bool", true)?;
    }
    let staged = if overlap {
        Some(stage_native_bytes(&bcast_values, item_size)?)
    } else {
        None
    };
    let values_lease = if staged.is_none() {
        Some(bcast_values.raw_buffer().try_begin_read()?)
    } else {
        None
    };
    let mut value_elem = ElemBuf::new(item_size);
    let mut out_elem = ElemBuf::new(item_size);

    if !overlap && target.flags().is_c_contiguous() {
        return scatter_at_bool_contig_lease(
            kernel,
            target,
            &bcast_values,
            values_lease.as_deref(),
            &selected,
            &target_native,
            item_size,
        );
    }

    let ctx = ScatterCtx {
        target_native: &target_native,
        target_swap: target.dtype().needs_endian_swap(),
        item_size,
    };
    for (idx, coords) in selected.iter().enumerate() {
        if let Some(staged_bytes) = &staged {
            let start = idx
                .checked_mul(item_size)
                .ok_or_else(|| shape_error("staged value offset overflowed"))?;
            let end = start
                .checked_add(item_size)
                .ok_or_else(|| shape_error("staged value offset overflowed"))?;
            let src = staged_bytes
                .get(start..end)
                .ok_or_else(|| shape_error("staged values buffer too short"))?;
            put_bytes(value_elem.as_mut_slice(), src)?;
        } else if let Some(lease) = &values_lease {
            let linear_coords = [idx];
            read_view_elem_native(
                &bcast_values,
                lease,
                &linear_coords,
                item_size,
                value_elem.as_mut_slice(),
            )?;
        }
        apply_scatter_element(
            kernel,
            target,
            coords,
            value_elem.as_slice(),
            &ctx,
            out_elem.as_mut_slice(),
        )?;
    }
    Ok(())
}

fn scatter_at_bool_contig_lease(
    kernel: &dyn BinaryKernel,
    target: &mut NdArray,
    bcast_values: &NdArray,
    values_lease: Option<&[u8]>,
    selected: &[Vec<usize>],
    target_native: &DType,
    item_size: usize,
) -> Result<(), IterError> {
    let target_dtype = target.dtype().clone();
    let target_swap = target_dtype.needs_endian_swap();
    let elem_strides = element_strides(target.shape())?;
    let lease_ctx = ScatterLeaseCtx {
        target_native,
        target_dtype: &target_dtype,
        target_swap,
        item_size,
        elem_strides: &elem_strides,
    };
    let mut value_elem = ElemBuf::new(item_size);
    let mut cur_elem = ElemBuf::new(item_size);
    let mut out_elem = ElemBuf::new(item_size);
    let Some((mut target_lease, target_range)) = target.try_as_contig_bytes_mut()? else {
        return Err(shape_error(
            "expected C-contiguous target for scatter lease",
        ));
    };
    let target_slice = &mut target_lease[target_range];
    for (idx, coords) in selected.iter().enumerate() {
        if let Some(lease) = values_lease {
            let linear_coords = [idx];
            read_view_elem_native(
                bcast_values,
                lease,
                &linear_coords,
                item_size,
                value_elem.as_mut_slice(),
            )?;
        }
        apply_scatter_in_lease(
            kernel,
            target_slice,
            coords,
            value_elem.as_slice(),
            &lease_ctx,
            (cur_elem.as_mut_slice(), out_elem.as_mut_slice()),
        )?;
    }
    Ok(())
}
