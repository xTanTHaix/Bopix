//! Safe overlap-guarded assignments and directional zero-staging subview copies (Spec 06).
//!
//! All mutation acquires `bopix-mem` leases directly so `AtomicExportState` and COW invariants
//! remain intact. `&mut self` on [`NdArray::assign_subview`] proves unique ownership of the
//! parent handle while allowing same-buffer overlapping copies with a single `WriteLease`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use bopix_dtype::{DType, STRING_SLOT_SIZE, StringSlot};
use bopix_error::{ArrayError, BroadcastMismatch, MemError};
use bopix_mem::{MemoryGovernor, ReservationGuard, SharedBuffer};

use crate::dims::SmallAxisBuf;
use crate::indexing::SliceArg;
use crate::ndarray::NdArray;
use crate::overlap_l3::{
    DiophantineOracle, OpAccessPattern, OverlapDecision, OverlapVerdict, directional_safe_copy,
};
use crate::stepper::advance_coords;
use crate::string_arena::StringArena;

/// Maximum element size buffered on the stack during same-buffer overlapping copies.
const STACK_SCRATCH_BYTES: usize = 64;

/// Owned copy plan extracted from two validated views before mutating.
struct CopyPlan {
    dims: SmallAxisBuf<usize>,
    dst_strides: SmallAxisBuf<isize>,
    dst_offset: usize,
    dst_c_contig: bool,
    item_size: usize,
    numel: usize,
    src_strides: SmallAxisBuf<isize>,
    src_offset: usize,
    src_c_contig: bool,
}

fn shape_mismatch(op: &'static str, dst: &[usize], src: &[usize]) -> ArrayError {
    let max_rank = dst.len().max(src.len());
    let dst_pad = max_rank - dst.len();
    let src_pad = max_rank - src.len();
    let mut mismatch_axis = 0usize;
    let mut dst_dim = 1usize;
    let mut src_dim = 1usize;
    for col in 0..max_rank {
        let l = col.checked_sub(dst_pad).map_or(1, |i| dst[i]);
        let r = col.checked_sub(src_pad).map_or(1, |i| src[i]);
        if l != r {
            mismatch_axis = col;
            dst_dim = l;
            src_dim = r;
            break;
        }
    }
    ArrayError::BroadcastMismatch(Box::new(BroadcastMismatch {
        op,
        lhs_shape: dst.to_vec(),
        rhs_shape: src.to_vec(),
        mismatch_axis,
        lhs_dim: dst_dim,
        rhs_dim: src_dim,
        hint: "assign requires identical shapes; reshape or broadcast explicitly first.",
    }))
}

fn byte_offset_of(base: usize, coords: &[usize], strides: &[isize]) -> Result<usize, ArrayError> {
    let mut acc = base as i128;
    for (&c, &s) in coords.iter().zip(strides.iter()) {
        let delta = match isize::try_from(c).ok().and_then(|ci| ci.checked_mul(s)) {
            Some(d) => d as i128,
            None => (c as i128)
                .checked_mul(s as i128)
                .ok_or(ArrayError::InvalidShape {
                    reason: "assign coordinate offset overflowed i128",
                })?,
        };
        acc = acc.checked_add(delta).ok_or(ArrayError::InvalidShape {
            reason: "assign coordinate offset overflowed i128",
        })?;
    }
    usize::try_from(acc).map_err(|_| ArrayError::InvalidShape {
        reason: "negative or oversized assign coordinate offset",
    })
}

/// Applies `offset + delta` (with `delta = -stride` or `+stride`) safely in `usize`.
#[inline]
fn step_offset(offset: usize, stride: isize, subtract: bool) -> Result<usize, ArrayError> {
    let fast = if subtract {
        stride
            .checked_neg()
            .and_then(|s| offset.checked_add_signed(s))
    } else {
        offset.checked_add_signed(stride)
    };
    if let Some(next) = fast {
        return Ok(next);
    }
    let delta = if subtract {
        -(stride as i128)
    } else {
        stride as i128
    };
    let next = (offset as i128)
        .checked_add(delta)
        .ok_or(ArrayError::InvalidShape {
            reason: "assign byte offset overflowed i128",
        })?;
    usize::try_from(next).map_err(|_| ArrayError::InvalidShape {
        reason: "negative or oversized assign byte offset",
    })
}

/// Rolls `offset` across an axis wrap of `extent = dim - 1` elements.
#[inline]
fn wrap_offset(offset: usize, dim: usize, stride: isize, add: bool) -> Result<usize, ArrayError> {
    if dim <= 1 || stride == 0 {
        return Ok(offset);
    }
    let ext = dim - 1;
    let fast_span = isize::try_from(ext)
        .ok()
        .and_then(|e| e.checked_mul(stride));
    if let Some(span) = fast_span {
        let signed = if add { Some(span) } else { span.checked_neg() };
        if let Some(s) = signed {
            if let Some(next) = offset.checked_add_signed(s) {
                return Ok(next);
            }
        }
    }
    let span = (ext as i128) * (stride as i128);
    let delta = if add { span } else { -span };
    let next = (offset as i128)
        .checked_add(delta)
        .ok_or(ArrayError::InvalidShape {
            reason: "assign rollover byte offset overflowed i128",
        })?;
    usize::try_from(next).map_err(|_| ArrayError::InvalidShape {
        reason: "negative or oversized assign rollover offset",
    })
}

/// Advances odometer coordinates and one running byte offset in row-major order.
#[inline]
fn advance_one_offset(
    coords: &mut [usize],
    dims: &[usize],
    strides: &[isize],
    off: &mut usize,
) -> Result<bool, ArrayError> {
    for i in (0..dims.len()).rev() {
        coords[i] += 1;
        if coords[i] < dims[i] {
            *off = step_offset(*off, strides[i], false)?;
            return Ok(true);
        }
        coords[i] = 0;
        *off = wrap_offset(*off, dims[i], strides[i], false)?;
    }
    Ok(false)
}

/// Advances odometer coordinates and both source/destination running byte offsets.
#[inline]
fn advance_pair_offsets(
    coords: &mut [usize],
    dims: &[usize],
    src_strides: &[isize],
    dst_strides: &[isize],
    src_off: &mut usize,
    dst_off: &mut usize,
) -> Result<bool, ArrayError> {
    for i in (0..dims.len()).rev() {
        coords[i] += 1;
        if coords[i] < dims[i] {
            *src_off = step_offset(*src_off, src_strides[i], false)?;
            *dst_off = step_offset(*dst_off, dst_strides[i], false)?;
            return Ok(true);
        }
        coords[i] = 0;
        *src_off = wrap_offset(*src_off, dims[i], src_strides[i], false)?;
        *dst_off = wrap_offset(*dst_off, dims[i], dst_strides[i], false)?;
    }
    Ok(false)
}

/// Retreats odometer coordinates and both source/destination running byte offsets in reverse order.
#[inline]
fn retreat_pair_offsets(
    coords: &mut [usize],
    dims: &[usize],
    src_strides: &[isize],
    dst_strides: &[isize],
    src_off: &mut usize,
    dst_off: &mut usize,
) -> Result<bool, ArrayError> {
    for i in (0..dims.len()).rev() {
        if coords[i] > 0 {
            coords[i] -= 1;
            *src_off = step_offset(*src_off, src_strides[i], true)?;
            *dst_off = step_offset(*dst_off, dst_strides[i], true)?;
            return Ok(true);
        }
        coords[i] = dims[i].saturating_sub(1);
        *src_off = wrap_offset(*src_off, dims[i], src_strides[i], true)?;
        *dst_off = wrap_offset(*dst_off, dims[i], dst_strides[i], true)?;
    }
    Ok(false)
}

/// Validates common preconditions for guarded writes into `dst`.
fn check_writable_target(dst: &NdArray, operation: &'static str) -> Result<(), ArrayError> {
    let raw = dst.raw_buffer();
    if raw.is_frozen() || raw.export_count() > 0 {
        return Err(ArrayError::Mem(MemError::BufferExported {
            export_count: raw.export_count(),
            operation,
        }));
    }
    if !dst.flags().is_writable() {
        return Err(ArrayError::ReadOnlyView { operation });
    }
    Ok(())
}

/// Validates matching shape and dtype for assignment.
fn validate_assign_pair(dst: &NdArray, src: &NdArray) -> Result<(), ArrayError> {
    if dst.dtype() != src.dtype() {
        return Err(ArrayError::UnsupportedDTypeForOp {
            op: "assign",
            dtype: alloc::format!("{} <- {}", dst.dtype(), src.dtype()),
        });
    }
    if dst.shape() != src.shape() {
        return Err(shape_mismatch("assign", dst.shape(), src.shape()));
    }
    Ok(())
}

/// Reads all source elements in logical row-major order into a governed flat byte buffer.
fn stage_source<'a>(
    src: &SharedBuffer,
    plan: &CopyPlan,
    gov: &'a MemoryGovernor,
) -> Result<(Vec<u8>, ReservationGuard<'a>), ArrayError> {
    let item_size = plan.item_size;
    let byte_len = MemoryGovernor::checked_byte_size(plan.numel, item_size)?;
    let guard = gov.try_reserve(byte_len)?;
    let mut bytes = vec![0u8; byte_len];
    let lease = src.try_begin_read()?;
    if plan.src_c_contig {
        let end = plan
            .src_offset
            .checked_add(byte_len)
            .ok_or(ArrayError::InvalidShape {
                reason: "staged copy range overflow",
            })?;
        let chunk = lease
            .get(plan.src_offset..end)
            .ok_or(ArrayError::InvalidShape {
                reason: "staged copy source range outside buffer",
            })?;
        bytes.copy_from_slice(chunk);
        return Ok((bytes, guard));
    }
    let dims = plan.dims.as_slice();
    let src_strides = plan.src_strides.as_slice();
    let mut coords = SmallAxisBuf::filled(0usize, dims.len());
    let mut src_off = plan.src_offset;
    let mut pos = 0usize;
    loop {
        let end = src_off
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "staged copy range overflow",
            })?;
        let chunk = lease.get(src_off..end).ok_or(ArrayError::InvalidShape {
            reason: "staged copy source range outside buffer",
        })?;
        bytes[pos..pos + item_size].copy_from_slice(chunk);
        pos += item_size;
        if !advance_one_offset(coords.as_mut_slice(), dims, src_strides, &mut src_off)? {
            break;
        }
    }
    Ok((bytes, guard))
}

/// Writes staged flat row-major bytes into `dst` holding a single `WriteLease`.
fn write_staged_bytes(
    dst_raw: &mut SharedBuffer,
    plan: &CopyPlan,
    bytes: &[u8],
    operation: &'static str,
) -> Result<(), ArrayError> {
    let mut dst_w = dst_raw.try_begin_write_in_place(operation)?;
    if plan.dst_c_contig {
        let end = plan
            .dst_offset
            .checked_add(bytes.len())
            .ok_or(ArrayError::InvalidShape {
                reason: "staged write range overflow",
            })?;
        let target = dst_w
            .get_mut(plan.dst_offset..end)
            .ok_or(ArrayError::InvalidShape {
                reason: "staged write destination range outside buffer",
            })?;
        target.copy_from_slice(bytes);
        return Ok(());
    }
    let item_size = plan.item_size;
    let dims = plan.dims.as_slice();
    let dst_strides = plan.dst_strides.as_slice();
    let mut coords = SmallAxisBuf::filled(0usize, dims.len());
    let mut dst_off = plan.dst_offset;
    let mut pos = 0usize;
    loop {
        let end = dst_off
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "staged write range overflow",
            })?;
        let target = dst_w
            .get_mut(dst_off..end)
            .ok_or(ArrayError::InvalidShape {
                reason: "staged write destination range outside buffer",
            })?;
        target.copy_from_slice(&bytes[pos..pos + item_size]);
        pos += item_size;
        if !advance_one_offset(coords.as_mut_slice(), dims, dst_strides, &mut dst_off)? {
            break;
        }
    }
    Ok(())
}

/// Checks whether two `StringUtf8` arrays share the exact same backing arena and active length.
fn string_arenas_equal(dst: &NdArray, src: &NdArray) -> bool {
    match (dst.string_arena(), src.string_arena()) {
        (Some(da), Some(sa)) => da.ptr_eq(sa),
        _ => false,
    }
}

fn decode_string_slot_at(
    lease: &[u8],
    offset: usize,
    src_arena: &StringArena,
    elem_idx: usize,
) -> Result<Option<String>, ArrayError> {
    let end = offset
        .checked_add(STRING_SLOT_SIZE)
        .ok_or(ArrayError::InvalidShape {
            reason: "string copy range overflow",
        })?;
    let chunk = lease.get(offset..end).ok_or(ArrayError::InvalidShape {
        reason: "string copy source range outside buffer",
    })?;
    let mut slot_bytes = [0u8; STRING_SLOT_SIZE];
    slot_bytes.copy_from_slice(chunk);
    src_arena.resolve_owned(&StringSlot::from_bytes(slot_bytes), elem_idx)
}

/// Resolves all source `StringSlot` values against `src`'s arena, re-interns them into `dst`'s
/// arena, and writes the remapped slots into `dst` under a single `WriteLease`.
fn copy_strings_cross_arena(
    dst: &mut NdArray,
    src: &NdArray,
    plan: &CopyPlan,
) -> Result<(), ArrayError> {
    let src_arena = src.string_arena().ok_or(ArrayError::InvalidShape {
        reason: "source StringUtf8 array missing StringArena",
    })?;
    let dims = plan.dims.as_slice();
    let src_strides = plan.src_strides.as_slice();
    let mut decoded: Vec<Option<String>> = Vec::with_capacity(plan.numel);
    let lease = src.raw_buffer().try_begin_read()?;
    if dims.is_empty() {
        decoded.push(decode_string_slot_at(
            &lease,
            plan.src_offset,
            src_arena,
            0,
        )?);
    } else {
        let mut coords = SmallAxisBuf::filled(0usize, dims.len());
        let mut src_off = plan.src_offset;
        let mut elem_idx = 0usize;
        loop {
            decoded.push(decode_string_slot_at(&lease, src_off, src_arena, elem_idx)?);
            elem_idx += 1;
            if !advance_one_offset(coords.as_mut_slice(), dims, src_strides, &mut src_off)? {
                break;
            }
        }
    }
    drop(lease);

    let gov = Arc::clone(dst.governor());
    let slot_bytes_len = MemoryGovernor::checked_byte_size(plan.numel, STRING_SLOT_SIZE)?;
    let _slot_guard = gov.try_reserve(slot_bytes_len)?;
    let mut encoded: Vec<[u8; STRING_SLOT_SIZE]> = Vec::with_capacity(plan.numel);
    {
        let dst_arena = dst.string_arena_mut().ok_or(ArrayError::InvalidShape {
            reason: "destination StringUtf8 array missing StringArena",
        })?;
        for item in &decoded {
            let slot = match item {
                None => StringSlot::null(),
                Some(text) => dst_arena.intern(text)?,
            };
            encoded.push(slot.to_bytes());
        }
    }

    let mut dst_w = dst
        .raw_buffer_mut()
        .try_begin_write_in_place("copy_strings_cross_arena")?;
    let dst_strides = plan.dst_strides.as_slice();
    if dims.is_empty() {
        let end =
            plan.dst_offset
                .checked_add(STRING_SLOT_SIZE)
                .ok_or(ArrayError::InvalidShape {
                    reason: "string write range overflow",
                })?;
        let target = dst_w
            .get_mut(plan.dst_offset..end)
            .ok_or(ArrayError::InvalidShape {
                reason: "string write destination range outside buffer",
            })?;
        target.copy_from_slice(&encoded[0]);
        return Ok(());
    }
    let mut coords = SmallAxisBuf::filled(0usize, dims.len());
    let mut dst_off = plan.dst_offset;
    for slot_bytes in &encoded {
        let end = dst_off
            .checked_add(STRING_SLOT_SIZE)
            .ok_or(ArrayError::InvalidShape {
                reason: "string write range overflow",
            })?;
        let target = dst_w
            .get_mut(dst_off..end)
            .ok_or(ArrayError::InvalidShape {
                reason: "string write destination range outside buffer",
            })?;
        target.copy_from_slice(slot_bytes);
        if !advance_coords(coords.as_mut_slice(), dims) {
            break;
        }
        dst_off = byte_offset_of(plan.dst_offset, coords.as_slice(), dst_strides)?;
    }
    Ok(())
}

/// Executes a planned copy for a full-array destination from a distinct source buffer,
/// holding one `ReadLease` and one `WriteLease` outside the element loop.
fn execute_full_plan(
    dst: &mut NdArray,
    source: &SharedBuffer,
    plan: &CopyPlan,
    decision: OverlapDecision,
) -> Result<(), ArrayError> {
    if plan.numel == 0 || decision == OverlapDecision::ExactIdentical {
        return Ok(());
    }
    if decision == OverlapDecision::MustStage {
        let gov = Arc::clone(dst.governor());
        let (bytes, _guard) = stage_source(source, plan, &gov)?;
        return write_staged_bytes(dst.raw_buffer_mut(), plan, &bytes, "execute_full_plan");
    }

    let item_size = plan.item_size;
    let backward = decision == OverlapDecision::BackwardSafe;
    let src_r = source.try_begin_read()?;
    let mut dst_w = dst
        .raw_buffer_mut()
        .try_begin_write_in_place("execute_full_plan")?;

    if !backward && plan.dst_c_contig && plan.src_c_contig {
        let byte_len = MemoryGovernor::checked_byte_size(plan.numel, item_size)?;
        let src_end = plan
            .src_offset
            .checked_add(byte_len)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign source range overflow",
            })?;
        let dst_end = plan
            .dst_offset
            .checked_add(byte_len)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign destination range overflow",
            })?;
        let src_slice = src_r
            .get(plan.src_offset..src_end)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign source range outside backing buffer",
            })?;
        let dst_slice =
            dst_w
                .get_mut(plan.dst_offset..dst_end)
                .ok_or(ArrayError::InvalidShape {
                    reason: "assign destination range outside backing buffer",
                })?;
        dst_slice.copy_from_slice(src_slice);
        return Ok(());
    }

    let dims = plan.dims.as_slice();
    let src_strides = plan.src_strides.as_slice();
    let dst_strides = plan.dst_strides.as_slice();
    let mut coords = SmallAxisBuf::filled(0usize, dims.len());
    if backward {
        for (c, &d) in coords.as_mut_slice().iter_mut().zip(dims.iter()) {
            *c = d.saturating_sub(1);
        }
    }
    let mut src_off = byte_offset_of(plan.src_offset, coords.as_slice(), src_strides)?;
    let mut dst_off = byte_offset_of(plan.dst_offset, coords.as_slice(), dst_strides)?;
    loop {
        let src_end = src_off
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign source range overflow",
            })?;
        let dst_end = dst_off
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign destination range overflow",
            })?;
        let src_chunk = src_r
            .get(src_off..src_end)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign source range outside backing buffer",
            })?;
        let dst_chunk = dst_w
            .get_mut(dst_off..dst_end)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign destination range outside backing buffer",
            })?;
        dst_chunk.copy_from_slice(src_chunk);
        let more = if backward {
            retreat_pair_offsets(
                coords.as_mut_slice(),
                dims,
                src_strides,
                dst_strides,
                &mut src_off,
                &mut dst_off,
            )?
        } else {
            advance_pair_offsets(
                coords.as_mut_slice(),
                dims,
                src_strides,
                dst_strides,
                &mut src_off,
                &mut dst_off,
            )?
        };
        if !more {
            break;
        }
    }
    Ok(())
}

/// Copies elements within a single `WriteLease` using a stack scratch buffer for small items.
fn execute_same_buffer_plan(
    raw: &mut SharedBuffer,
    plan: &CopyPlan,
    backward: bool,
) -> Result<(), ArrayError> {
    let item_size = plan.item_size;
    let dims = plan.dims.as_slice();
    let src_strides = plan.src_strides.as_slice();
    let dst_strides = plan.dst_strides.as_slice();
    let mut stack_buf = [0u8; STACK_SCRATCH_BYTES];
    let mut heap_buf = if item_size > STACK_SCRATCH_BYTES {
        vec![0u8; item_size]
    } else {
        Vec::new()
    };
    let scratch: &mut [u8] = if item_size <= STACK_SCRATCH_BYTES {
        &mut stack_buf[..item_size]
    } else {
        &mut heap_buf[..item_size]
    };

    let mut coords = SmallAxisBuf::filled(0usize, dims.len());
    if backward {
        for (c, &d) in coords.as_mut_slice().iter_mut().zip(dims.iter()) {
            *c = d.saturating_sub(1);
        }
    }
    let mut src_off = byte_offset_of(plan.src_offset, coords.as_slice(), src_strides)?;
    let mut dst_off = byte_offset_of(plan.dst_offset, coords.as_slice(), dst_strides)?;
    let mut buf_w = raw.try_begin_write_in_place("assign_subview")?;
    loop {
        let src_end = src_off
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign_subview source range overflow",
            })?;
        let dst_end = dst_off
            .checked_add(item_size)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign_subview destination range overflow",
            })?;
        let src_chunk = buf_w
            .get(src_off..src_end)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign_subview source range outside buffer",
            })?;
        scratch.copy_from_slice(src_chunk);
        let dst_chunk = buf_w
            .get_mut(dst_off..dst_end)
            .ok_or(ArrayError::InvalidShape {
                reason: "assign_subview destination range outside buffer",
            })?;
        dst_chunk.copy_from_slice(scratch);
        let more = if backward {
            retreat_pair_offsets(
                coords.as_mut_slice(),
                dims,
                src_strides,
                dst_strides,
                &mut src_off,
                &mut dst_off,
            )?
        } else {
            advance_pair_offsets(
                coords.as_mut_slice(),
                dims,
                src_strides,
                dst_strides,
                &mut src_off,
                &mut dst_off,
            )?
        };
        if !more {
            break;
        }
    }
    Ok(())
}

impl NdArray {
    /// Mutates a subview of `self` from a source subview of the same backing buffer.
    ///
    /// Taking `&mut self` proves exclusive access to the owning array handle so same-buffer
    /// directional copies (`a[:-1] = a[1:]` and the reverse) execute in place without detaching
    /// any view or allocating a staging buffer. Overlapping non-directional copies (`MustStage`)
    /// stage through a temporary logical copy while staying inside `self`'s backing buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ReadOnlyView`] if `self` is not writable,
    /// [`ArrayError::Mem`] with [`MemError::BufferExported`] if the backing buffer is frozen,
    /// externally exported, or shared (`strong_count != 1`), or shape/view errors from slicing.
    pub fn assign_subview(
        &mut self,
        dst_args: &[SliceArg],
        src_args: &[SliceArg],
    ) -> Result<(), ArrayError> {
        self.assign_subview_with_oracle(dst_args, src_args, &DiophantineOracle::default_oracle())
    }

    /// Oracle-parameterized variant of [`NdArray::assign_subview`].
    ///
    /// # Errors
    ///
    /// Propagates the same validation, shape, and buffer-state errors as
    /// [`NdArray::assign_subview`].
    pub fn assign_subview_with_oracle(
        &mut self,
        dst_args: &[SliceArg],
        src_args: &[SliceArg],
        oracle: &DiophantineOracle,
    ) -> Result<(), ArrayError> {
        check_writable_target(self, "assign_subview")?;
        if self.raw_buffer().strong_count() != 1 {
            return Err(ArrayError::Mem(MemError::BufferExported {
                export_count: self.raw_buffer().export_count(),
                operation: "assign_subview",
            }));
        }
        let (plan, decision) = {
            let dst_view = self.slice(dst_args)?;
            let src_view = self.slice(src_args)?;
            if dst_view.shape() != src_view.shape() {
                return Err(shape_mismatch(
                    "assign_subview",
                    dst_view.shape(),
                    src_view.shape(),
                ));
            }
            let numel = dst_view.numel()?;
            let src_numel = src_view.numel()?;
            if numel != src_numel {
                return Err(shape_mismatch(
                    "assign_subview",
                    dst_view.shape(),
                    src_view.shape(),
                ));
            }
            let plan = CopyPlan {
                dims: SmallAxisBuf::from_slice(dst_view.shape(), 0usize),
                dst_strides: SmallAxisBuf::from_slice(dst_view.strides(), 0isize),
                dst_offset: dst_view.byte_offset(),
                dst_c_contig: dst_view.flags().is_c_contiguous(),
                item_size: dst_view.item_size(),
                numel,
                src_strides: SmallAxisBuf::from_slice(src_view.strides(), 0isize),
                src_offset: src_view.byte_offset(),
                src_c_contig: src_view.flags().is_c_contiguous(),
            };
            let decision = oracle.decide_copy(&dst_view, &src_view, OpAccessPattern::Elementwise);
            (plan, decision)
        };
        if plan.numel == 0 || decision == OverlapDecision::ExactIdentical {
            return Ok(());
        }
        if decision == OverlapDecision::MustStage {
            let gov = Arc::clone(self.governor());
            let (bytes, _guard) = stage_source(self.raw_buffer(), &plan, &gov)?;
            return write_staged_bytes(self.raw_buffer_mut(), &plan, &bytes, "assign_subview");
        }
        execute_same_buffer_plan(
            self.raw_buffer_mut(),
            &plan,
            decision == OverlapDecision::BackwardSafe,
        )
    }
}

/// Safely executes `dst = src` for matching shape and dtype, handling overlap and exports.
///
/// For two-handle calls, `dst` must be uniquely owned (not exported, not frozen, and
/// `strong_count == 1`) whenever any write is required. Sharing a backing buffer between `dst`
/// and `src` with two live handles returns [`MemError::BufferExported`] unless the views are
/// [`OverlapDecision::ExactIdentical`]; use [`NdArray::assign_subview`] for in-place same-owner
/// subview mutation (`a[:-1] = a[1:]`) so no view is silently detached.
///
/// For `DType::StringUtf8` inputs with distinct [`crate::StringArena`] backing stores, source
/// slots are decoded and re-interned into `dst`'s arena rather than copying raw slot references.
///
/// # Errors
///
/// Returns [`ArrayError::ReadOnlyView`], [`ArrayError::UnsupportedDTypeForOp`],
/// [`ArrayError::BroadcastMismatch`], or [`ArrayError::Mem`] / [`MemError::BufferExported`].
pub fn assign_with_overlap_guard(
    dst: &mut NdArray,
    src: &NdArray,
    oracle: &DiophantineOracle,
) -> Result<(), ArrayError> {
    check_writable_target(dst, "assign_with_overlap_guard")?;
    validate_assign_pair(dst, src)?;
    let numel = dst.numel()?;
    if numel == 0 {
        return Ok(());
    }
    let decision = oracle.decide_copy(dst, src, OpAccessPattern::Elementwise);
    if decision == OverlapDecision::ExactIdentical {
        return Ok(());
    }
    // Two live handles share the backing buffer; mutating through `dst` would detach `dst` from
    // its parent view, so refuse rather than silently diverge.
    if dst.raw_buffer().ptr_eq(src.raw_buffer()) || dst.raw_buffer().strong_count() != 1 {
        return Err(ArrayError::Mem(MemError::BufferExported {
            export_count: dst.raw_buffer().export_count(),
            operation: "assign_with_overlap_guard",
        }));
    }
    let plan = CopyPlan {
        dims: SmallAxisBuf::from_slice(dst.shape(), 0usize),
        dst_strides: SmallAxisBuf::from_slice(dst.strides(), 0isize),
        dst_offset: dst.byte_offset(),
        dst_c_contig: dst.flags().is_c_contiguous(),
        item_size: dst.item_size(),
        numel,
        src_strides: SmallAxisBuf::from_slice(src.strides(), 0isize),
        src_offset: src.byte_offset(),
        src_c_contig: src.flags().is_c_contiguous(),
    };
    if matches!(dst.dtype(), DType::StringUtf8) && !string_arenas_equal(dst, src) {
        return copy_strings_cross_arena(dst, src, &plan);
    }
    execute_full_plan(dst, src.raw_buffer(), &plan, decision)
}

/// Strict zero-copy assignment: refuses staging allocation and cross-arena string re-interning.
///
/// Returns [`ArrayError::OverlappingInPlace`] (`E0215`) when bytes provably overlap without a
/// valid directional safe-copy plan, [`ArrayError::OverlapSolverExhausted`] (`E0226`) when the
/// deterministic solver budget was exhausted, and [`ArrayError::UnsupportedDTypeForOp`] when
/// `DType::StringUtf8` inputs use distinct [`crate::StringArena`] instances.
///
/// # Errors
///
/// Also propagates validation, shape, dtype, and export errors.
pub fn assign_inplace_strict(
    dst: &mut NdArray,
    src: &NdArray,
    oracle: &DiophantineOracle,
) -> Result<(), ArrayError> {
    check_writable_target(dst, "assign_inplace_strict")?;
    validate_assign_pair(dst, src)?;
    let numel = dst.numel()?;
    if numel == 0 {
        return Ok(());
    }
    if matches!(dst.dtype(), DType::StringUtf8) && !string_arenas_equal(dst, src) {
        return Err(ArrayError::UnsupportedDTypeForOp {
            op: "assign_inplace_strict (cross-arena StringUtf8)",
            dtype: alloc::format!("{}", dst.dtype()),
        });
    }
    let verdict = oracle.analyze(dst, src);
    let decision = match verdict {
        OverlapVerdict::Disjoint => OverlapDecision::Disjoint,
        OverlapVerdict::ExactIdentical => OverlapDecision::ExactIdentical,
        OverlapVerdict::ProvenOverlap { .. } => {
            let d = directional_safe_copy(dst, src, OpAccessPattern::Elementwise);
            match d {
                OverlapDecision::ForwardSafe | OverlapDecision::BackwardSafe => d,
                _ => {
                    return Err(ArrayError::OverlappingInPlace {
                        operation: "assign_inplace_strict",
                    });
                }
            }
        }
        OverlapVerdict::UnknownBudgetExhausted { .. } => {
            return Err(ArrayError::OverlapSolverExhausted {
                operation: "assign_inplace_strict",
                max_nodes: oracle.max_nodes(),
            });
        }
    };
    if decision == OverlapDecision::ExactIdentical {
        return Ok(());
    }
    if dst.raw_buffer().ptr_eq(src.raw_buffer()) || dst.raw_buffer().strong_count() != 1 {
        return Err(ArrayError::Mem(MemError::BufferExported {
            export_count: dst.raw_buffer().export_count(),
            operation: "assign_inplace_strict",
        }));
    }
    let plan = CopyPlan {
        dims: SmallAxisBuf::from_slice(dst.shape(), 0usize),
        dst_strides: SmallAxisBuf::from_slice(dst.strides(), 0isize),
        dst_offset: dst.byte_offset(),
        dst_c_contig: dst.flags().is_c_contiguous(),
        item_size: dst.item_size(),
        numel,
        src_strides: SmallAxisBuf::from_slice(src.strides(), 0isize),
        src_offset: src.byte_offset(),
        src_c_contig: src.flags().is_c_contiguous(),
    };
    execute_full_plan(dst, src.raw_buffer(), &plan, decision)
}
