//! Three-speed inner-loop execution engine with big-endian swap and zero-alloc fast paths.
//!
//! The executor consumes a [`CoalescedPlan`] and writes into a freshly allocated contiguous
//! native-endian output buffer. Explicit `out` targets are validated and copied by [`crate::ufunc`]
//! after the result is complete, which makes aliasing between `out` and any input safe and
//! error-atomic by construction.

use alloc::vec;
use alloc::vec::Vec;

use bopix_array::NdArray;
use bopix_dtype::{DType, swap_element_bytes};
use bopix_error::IterError;

use crate::coalesce::{CoalescedPlan, InnerDispatch};
use crate::ufunc::{BinaryKernel, UnaryKernel};
use crate::util::{offset_error, read_bytes_at, shape_error, write_bytes_at};

const SPLAT_CHUNK_BYTES: usize = 4096;
const STACK_SCRATCH_BYTES: usize = 4096;
const INLINE_RANK: usize = 8;
const INLINE_ELEM_BYTES: usize = 16;

/// 64-byte aligned stack scratch buffer for cache-line and SIMD-ready staging.
#[repr(align(64))]
struct AlignedScratch<const N: usize>([u8; N]);

/// Inline-first coordinate buffer avoiding heap allocation for ranks `<= INLINE_RANK`.
enum Coords {
    Inline {
        data: [usize; INLINE_RANK],
        len: usize,
    },
    Heap(Vec<usize>),
}

impl Coords {
    fn new(rank: usize) -> Self {
        if rank <= INLINE_RANK {
            Self::Inline {
                data: [0usize; INLINE_RANK],
                len: rank,
            }
        } else {
            Self::Heap(vec![0usize; rank])
        }
    }

    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Inline { data, len } => &mut data[..*len],
            Self::Heap(buf) => buf.as_mut_slice(),
        }
    }
}

/// Inline-first element buffer avoiding heap allocation for standard `<= 16 B` scalars.
pub(crate) enum ElemBuf {
    Inline {
        data: [u8; INLINE_ELEM_BYTES],
        len: usize,
    },
    Heap(Vec<u8>),
}

impl ElemBuf {
    pub(crate) fn new(len: usize) -> Self {
        if len <= INLINE_ELEM_BYTES {
            Self::Inline {
                data: [0u8; INLINE_ELEM_BYTES],
                len,
            }
        } else {
            Self::Heap(vec![0u8; len])
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(buf) => buf.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Inline { data, len } => &mut data[..*len],
            Self::Heap(buf) => buf.as_mut_slice(),
        }
    }
}

struct OperandRef<'a> {
    lease: &'a [u8],
    strides: &'a [isize],
    item_size: usize,
    needs_swap: bool,
    dtype: &'a DType,
}

impl OperandRef<'_> {
    fn read_elem(&self, offset: i128, dst: &mut [u8]) -> Result<(), IterError> {
        read_bytes_at(self.lease, offset, self.item_size, dst)?;
        if self.needs_swap {
            let chunk = dst
                .get_mut(..self.item_size)
                .ok_or_else(|| shape_error("destination element buffer too small"))?;
            swap_element_bytes(chunk, self.dtype);
        }
        Ok(())
    }

    fn inner_stride(&self, rank: usize) -> isize {
        self.strides[rank - 1]
    }
}

struct OutputRef<'a> {
    strides: &'a [isize],
    item_size: usize,
}

impl OutputRef<'_> {
    fn inner_stride(&self, rank: usize) -> isize {
        self.strides[rank - 1]
    }
}

struct ExecTarget<'a> {
    shape: &'a [usize],
    out_buf: &'a mut [u8],
    dtype: &'a DType,
}

fn slice_checked(source: &[u8], offset: i128, len: usize) -> Result<&[u8], IterError> {
    let off = usize::try_from(offset).map_err(|_| offset_error())?;
    let end = off.checked_add(len).ok_or_else(offset_error)?;
    source.get(off..end).ok_or_else(offset_error)
}

fn slice_checked_mut(target: &mut [u8], offset: i128, len: usize) -> Result<&mut [u8], IterError> {
    let off = usize::try_from(offset).map_err(|_| offset_error())?;
    let end = off.checked_add(len).ok_or_else(offset_error)?;
    target.get_mut(off..end).ok_or_else(offset_error)
}

fn checked_byte_len(elems: usize, item_size: usize, msg: &'static str) -> Result<usize, IterError> {
    elems.checked_mul(item_size).ok_or_else(|| shape_error(msg))
}

fn fill_repeated(scalar: &[u8], count: usize, dst: &mut [u8]) -> Result<(), IterError> {
    let item_size = scalar.len();
    let needed = checked_byte_len(count, item_size, "splat buffer size overflowed")?;
    let target = dst
        .get_mut(..needed)
        .ok_or_else(|| shape_error("splat buffer too small"))?;
    for chunk in target.chunks_exact_mut(item_size) {
        chunk.copy_from_slice(scalar);
    }
    Ok(())
}

fn advance_outer<const N: usize>(
    coords: &mut [usize],
    outer_shape: &[usize],
    strides: [&[isize]; N],
    offsets: &mut [i128; N],
) -> bool {
    for axis in (0..outer_shape.len()).rev() {
        coords[axis] += 1;
        for op in 0..N {
            offsets[op] += strides[op][axis] as i128;
        }
        if coords[axis] < outer_shape[axis] {
            return true;
        }
        let dim = outer_shape[axis] as i128;
        coords[axis] = 0;
        for op in 0..N {
            offsets[op] -= dim * (strides[op][axis] as i128);
        }
    }
    false
}

/// Executes a unary kernel over `plan` writing contiguous native-endian bytes into `out_buf`.
pub(crate) fn run_unary(
    kernel: &dyn UnaryKernel,
    plan: &CoalescedPlan,
    x: &NdArray,
    out_buf: &mut [u8],
    dtype: &DType,
) -> Result<(), IterError> {
    if plan.total_numel == 0 || plan.dispatch == InnerDispatch::Empty {
        return Ok(());
    }
    let x_lease = x.raw_buffer().try_begin_read()?;
    let src = OperandRef {
        lease: &x_lease,
        strides: &plan.strides_per_op[0],
        item_size: plan.item_sizes[0],
        needs_swap: x.dtype().needs_endian_swap(),
        dtype: x.dtype(),
    };
    let out = OutputRef {
        strides: &plan.strides_per_op[1],
        item_size: plan.item_sizes[1],
    };
    let x_base = x.byte_offset() as i128;

    match plan.dispatch {
        InnerDispatch::Empty => Ok(()),
        InnerDispatch::Scalar => run_unary_scalar(kernel, &src, x_base, out_buf, dtype),
        InnerDispatch::ContiguousFastPath => {
            run_unary_contig(kernel, &plan.shape, &src, &out, x_base, out_buf, dtype)
        }
        InnerDispatch::BroadcastSplat => {
            run_unary_splat(kernel, &plan.shape, &src, &out, x_base, out_buf, dtype)
        }
        InnerDispatch::L1BufferedGatherScatter { tile_elems } => {
            let mut target = ExecTarget {
                shape: &plan.shape,
                out_buf,
                dtype,
            };
            run_unary_tiled(kernel, &src, &out, x_base, &mut target, tile_elems)
        }
    }
}

fn run_unary_scalar(
    kernel: &dyn UnaryKernel,
    src: &OperandRef<'_>,
    x_base: i128,
    out_buf: &mut [u8],
    dtype: &DType,
) -> Result<(), IterError> {
    let out_item = dtype
        .item_size()
        .ok_or_else(|| shape_error("output dtype has no fixed byte size"))?;
    let mut src_buf = ElemBuf::new(src.item_size);
    let mut dst_buf = ElemBuf::new(out_item);
    src.read_elem(x_base, src_buf.as_mut_slice())?;
    kernel.apply_contig(src_buf.as_slice(), dst_buf.as_mut_slice(), 1, dtype)?;
    write_bytes_at(out_buf, 0, dst_buf.as_slice())
}

fn run_unary_contig(
    kernel: &dyn UnaryKernel,
    shape: &[usize],
    src: &OperandRef<'_>,
    out: &OutputRef<'_>,
    x_base: i128,
    out_buf: &mut [u8],
    dtype: &DType,
) -> Result<(), IterError> {
    let rank = shape.len();
    let inner_dim = shape[rank - 1];
    let outer_shape = &shape[..rank - 1];
    let src_len = checked_byte_len(
        inner_dim,
        src.item_size,
        "contiguous source byte length overflowed",
    )?;
    let dst_len = checked_byte_len(
        inner_dim,
        out.item_size,
        "contiguous destination byte length overflowed",
    )?;
    let mut offsets = [x_base, 0i128];
    let mut coords = if outer_shape.is_empty() {
        None
    } else {
        Some(Coords::new(outer_shape.len()))
    };

    loop {
        let src_slice = slice_checked(src.lease, offsets[0], src_len)?;
        let dst_slice = slice_checked_mut(out_buf, offsets[1], dst_len)?;
        kernel.apply_contig(src_slice, dst_slice, inner_dim, dtype)?;
        let Some(coords_buf) = coords.as_mut() else {
            break;
        };
        if !advance_outer(
            coords_buf.as_mut_slice(),
            outer_shape,
            [src.strides, out.strides],
            &mut offsets,
        ) {
            break;
        }
    }
    Ok(())
}

fn run_unary_splat(
    kernel: &dyn UnaryKernel,
    shape: &[usize],
    src: &OperandRef<'_>,
    out: &OutputRef<'_>,
    x_base: i128,
    out_buf: &mut [u8],
    dtype: &DType,
) -> Result<(), IterError> {
    let rank = shape.len();
    let inner_dim = shape[rank - 1];
    let outer_shape = &shape[..rank - 1];
    let out_inner = out.inner_stride(rank);
    if out_inner != isize::try_from(out.item_size).unwrap_or(isize::MAX) {
        return Err(shape_error(
            "BroadcastSplat requires contiguous output inner stride",
        ));
    }

    let max_item = src.item_size.max(out.item_size).max(1);
    let splat_chunk = (SPLAT_CHUNK_BYTES / max_item).max(1).min(inner_dim);
    let splat_bytes =
        checked_byte_len(splat_chunk, src.item_size, "splat scratch size overflowed")?;
    let mut splat_stack = AlignedScratch([0u8; SPLAT_CHUNK_BYTES]);
    let mut splat_heap: Vec<u8> = Vec::new();
    let splat_buf: &mut [u8] = if splat_bytes <= SPLAT_CHUNK_BYTES {
        &mut splat_stack.0[..splat_bytes]
    } else {
        splat_heap.resize(splat_bytes, 0);
        &mut splat_heap[..splat_bytes]
    };
    let mut splat_scalar = ElemBuf::new(src.item_size);
    let mut offsets = [x_base, 0i128];
    let mut coords = if outer_shape.is_empty() {
        None
    } else {
        Some(Coords::new(outer_shape.len()))
    };
    let src_contig = src.inner_stride(rank) == isize::try_from(src.item_size).unwrap_or(isize::MAX)
        && !src.needs_swap;
    let mut target = ExecTarget {
        shape,
        out_buf,
        dtype,
    };

    loop {
        if src_contig {
            let src_len = checked_byte_len(
                inner_dim,
                src.item_size,
                "splat source byte length overflowed",
            )?;
            let dst_len = checked_byte_len(
                inner_dim,
                out.item_size,
                "splat destination byte length overflowed",
            )?;
            let src_slice = slice_checked(src.lease, offsets[0], src_len)?;
            let dst_slice = slice_checked_mut(target.out_buf, offsets[1], dst_len)?;
            kernel.apply_contig(src_slice, dst_slice, inner_dim, target.dtype)?;
        } else {
            run_unary_splat_chunks(
                kernel,
                src,
                out,
                offsets,
                splat_chunk,
                (&mut splat_scalar, splat_buf),
                &mut target,
            )?;
        }
        let Some(coords_buf) = coords.as_mut() else {
            break;
        };
        if !advance_outer(
            coords_buf.as_mut_slice(),
            outer_shape,
            [src.strides, out.strides],
            &mut offsets,
        ) {
            break;
        }
    }
    Ok(())
}

fn run_unary_splat_chunks(
    kernel: &dyn UnaryKernel,
    src: &OperandRef<'_>,
    out: &OutputRef<'_>,
    offsets: [i128; 2],
    splat_chunk: usize,
    scratch: (&mut ElemBuf, &mut [u8]),
    target: &mut ExecTarget<'_>,
) -> Result<(), IterError> {
    let (splat_scalar, splat_buf) = scratch;
    let rank = target.shape.len();
    let inner_dim = target.shape[rank - 1];
    let out_inner = out.inner_stride(rank);
    src.read_elem(offsets[0], splat_scalar.as_mut_slice())?;
    let mut processed = 0usize;
    while processed < inner_dim {
        let chunk = (inner_dim - processed).min(splat_chunk);
        fill_repeated(splat_scalar.as_slice(), chunk, splat_buf)?;
        let dst_len = checked_byte_len(chunk, out.item_size, "splat chunk byte length overflowed")?;
        let step = i128::try_from(processed).unwrap_or(i128::MAX);
        let dst_offset = offsets[1]
            .checked_add(step.saturating_mul(out_inner as i128))
            .ok_or_else(offset_error)?;
        let dst_slice = slice_checked_mut(target.out_buf, dst_offset, dst_len)?;
        let src_len = checked_byte_len(chunk, src.item_size, "splat chunk byte length overflowed")?;
        let src_slice = splat_buf
            .get(..src_len)
            .ok_or_else(|| shape_error("splat buffer too small"))?;
        kernel.apply_contig(src_slice, dst_slice, chunk, target.dtype)?;
        processed += chunk;
    }
    Ok(())
}

fn run_unary_tiled(
    kernel: &dyn UnaryKernel,
    src: &OperandRef<'_>,
    out: &OutputRef<'_>,
    x_base: i128,
    target: &mut ExecTarget<'_>,
    tile_elems: usize,
) -> Result<(), IterError> {
    let rank = target.shape.len();
    let inner_dim = target.shape[rank - 1];
    let outer_shape = &target.shape[..rank - 1];
    let src_inner = src.inner_stride(rank);
    let out_inner = out.inner_stride(rank);
    let src_cap = checked_byte_len(tile_elems, src.item_size, "L1 source scratch overflowed")?;
    let dst_cap = checked_byte_len(
        tile_elems,
        out.item_size,
        "L1 destination scratch overflowed",
    )?;
    let total = src_cap
        .checked_add(dst_cap)
        .ok_or_else(|| shape_error("L1 scratch size overflowed"))?;
    let mut stack = AlignedScratch([0u8; STACK_SCRATCH_BYTES]);
    let mut heap: Vec<u8> = Vec::new();
    let scratch: &mut [u8] = if total <= STACK_SCRATCH_BYTES {
        &mut stack.0[..total]
    } else {
        heap.resize(total, 0);
        &mut heap[..total]
    };
    let (src_tile, dst_tile) = scratch.split_at_mut(src_cap);
    let mut offsets = [x_base, 0i128];
    let mut coords = if outer_shape.is_empty() {
        None
    } else {
        Some(Coords::new(outer_shape.len()))
    };

    loop {
        let mut processed = 0usize;
        while processed < inner_dim {
            let chunk = (inner_dim - processed).min(tile_elems);
            gather_into_tile(src, offsets[0], src_inner, processed, chunk, src_tile)?;
            let src_len = checked_byte_len(chunk, src.item_size, "tile byte length overflowed")?;
            let dst_len = checked_byte_len(chunk, out.item_size, "tile byte length overflowed")?;
            let src_slice = src_tile
                .get(..src_len)
                .ok_or_else(|| shape_error("tile source slice too small"))?;
            let dst_slice = dst_tile
                .get_mut(..dst_len)
                .ok_or_else(|| shape_error("tile destination slice too small"))?;
            kernel.apply_contig(src_slice, dst_slice, chunk, target.dtype)?;
            scatter_from_tile(
                dst_tile,
                out.item_size,
                offsets[1],
                out_inner,
                processed,
                chunk,
                target.out_buf,
            )?;
            processed += chunk;
        }
        let Some(coords_buf) = coords.as_mut() else {
            break;
        };
        if !advance_outer(
            coords_buf.as_mut_slice(),
            outer_shape,
            [src.strides, out.strides],
            &mut offsets,
        ) {
            break;
        }
    }
    Ok(())
}

fn checked_tile_span_start(
    base_off: i128,
    inner_stride: isize,
    processed: usize,
    chunk: usize,
) -> Result<(i128, Option<(usize, usize)>), IterError> {
    let start_step = i128::try_from(processed).unwrap_or(i128::MAX);
    let start_off = base_off
        .checked_add(start_step.saturating_mul(inner_stride as i128))
        .ok_or_else(offset_error)?;
    let last_step = i128::try_from(chunk - 1).unwrap_or(i128::MAX);
    let Some(end_off) = start_off.checked_add(last_step.saturating_mul(inner_stride as i128))
    else {
        return Ok((start_off, None));
    };
    let (min_off, max_off) = if start_off <= end_off {
        (start_off, end_off)
    } else {
        (end_off, start_off)
    };
    let fast = match (
        usize::try_from(start_off),
        usize::try_from(min_off),
        usize::try_from(max_off),
    ) {
        (Ok(s), Ok(_), Ok(hi)) => Some((s, hi)),
        _ => None,
    };
    Ok((start_off, fast))
}

fn gather_into_tile(
    op: &OperandRef<'_>,
    base_off: i128,
    inner_stride: isize,
    processed: usize,
    chunk: usize,
    tile: &mut [u8],
) -> Result<(), IterError> {
    if chunk == 0 {
        return Ok(());
    }
    let item_size = op.item_size;
    let tile_bytes = checked_byte_len(chunk, item_size, "tile offset overflowed")?;
    let tile_slice = tile
        .get_mut(..tile_bytes)
        .ok_or_else(|| shape_error("tile source slice too small"))?;
    let (start_off, fast_span) = checked_tile_span_start(base_off, inner_stride, processed, chunk)?;
    if let Some((start_usize, max_usize)) = fast_span {
        if max_usize
            .checked_add(item_size)
            .is_some_and(|end| end <= op.lease.len())
        {
            let mut off = start_usize;
            for (elem_idx, slot) in tile_slice.chunks_exact_mut(item_size).enumerate() {
                let end = off + item_size;
                let src = op.lease.get(off..end).ok_or_else(offset_error)?;
                slot.copy_from_slice(src);
                if op.needs_swap {
                    swap_element_bytes(slot, op.dtype);
                }
                if elem_idx + 1 < chunk {
                    off = off.wrapping_add_signed(inner_stride);
                }
            }
            return Ok(());
        }
    }
    let stride_wide = inner_stride as i128;
    for (elem_idx, slot) in tile_slice.chunks_exact_mut(item_size).enumerate() {
        let step = i128::try_from(elem_idx).unwrap_or(i128::MAX);
        let elem_offset = start_off
            .checked_add(step.saturating_mul(stride_wide))
            .ok_or_else(offset_error)?;
        op.read_elem(elem_offset, slot)?;
    }
    Ok(())
}

fn scatter_from_tile(
    tile: &[u8],
    item_size: usize,
    base_off: i128,
    inner_stride: isize,
    processed: usize,
    chunk: usize,
    out_buf: &mut [u8],
) -> Result<(), IterError> {
    if chunk == 0 {
        return Ok(());
    }
    let tile_bytes = checked_byte_len(chunk, item_size, "tile offset overflowed")?;
    let tile_slice = tile
        .get(..tile_bytes)
        .ok_or_else(|| shape_error("tile destination slice too small"))?;
    let (start_off, fast_span) = checked_tile_span_start(base_off, inner_stride, processed, chunk)?;
    if let Some((start_usize, max_usize)) = fast_span {
        if max_usize
            .checked_add(item_size)
            .is_some_and(|end| end <= out_buf.len())
        {
            let mut off = start_usize;
            for (elem_idx, elem) in tile_slice.chunks_exact(item_size).enumerate() {
                let end = off + item_size;
                let dst = out_buf.get_mut(off..end).ok_or_else(offset_error)?;
                dst.copy_from_slice(elem);
                if elem_idx + 1 < chunk {
                    off = off.wrapping_add_signed(inner_stride);
                }
            }
            return Ok(());
        }
    }
    let stride_wide = inner_stride as i128;
    for (elem_idx, elem) in tile_slice.chunks_exact(item_size).enumerate() {
        let step = i128::try_from(elem_idx).unwrap_or(i128::MAX);
        let elem_offset = start_off
            .checked_add(step.saturating_mul(stride_wide))
            .ok_or_else(offset_error)?;
        write_bytes_at(out_buf, elem_offset, elem)?;
    }
    Ok(())
}

/// Executes a binary kernel over `plan` writing contiguous native-endian bytes into `out_buf`.
pub(crate) fn run_binary(
    kernel: &dyn BinaryKernel,
    plan: &CoalescedPlan,
    lhs: &NdArray,
    rhs: &NdArray,
    out_buf: &mut [u8],
    dtype: &DType,
) -> Result<(), IterError> {
    if plan.total_numel == 0 || plan.dispatch == InnerDispatch::Empty {
        return Ok(());
    }
    let lhs_lease = lhs.raw_buffer().try_begin_read()?;
    let rhs_lease = rhs.raw_buffer().try_begin_read()?;
    let lhs_op = OperandRef {
        lease: &lhs_lease,
        strides: &plan.strides_per_op[0],
        item_size: plan.item_sizes[0],
        needs_swap: lhs.dtype().needs_endian_swap(),
        dtype: lhs.dtype(),
    };
    let rhs_op = OperandRef {
        lease: &rhs_lease,
        strides: &plan.strides_per_op[1],
        item_size: plan.item_sizes[1],
        needs_swap: rhs.dtype().needs_endian_swap(),
        dtype: rhs.dtype(),
    };
    let out_op = OutputRef {
        strides: &plan.strides_per_op[2],
        item_size: plan.item_sizes[2],
    };
    let bases = [lhs.byte_offset() as i128, rhs.byte_offset() as i128];

    match plan.dispatch {
        InnerDispatch::Empty => Ok(()),
        InnerDispatch::Scalar => run_binary_scalar(kernel, &lhs_op, &rhs_op, bases, out_buf, dtype),
        InnerDispatch::ContiguousFastPath => {
            let mut target = ExecTarget {
                shape: &plan.shape,
                out_buf,
                dtype,
            };
            run_binary_contig(kernel, &lhs_op, &rhs_op, &out_op, bases, &mut target)
        }
        InnerDispatch::BroadcastSplat => {
            let mut target = ExecTarget {
                shape: &plan.shape,
                out_buf,
                dtype,
            };
            run_binary_splat(kernel, &lhs_op, &rhs_op, &out_op, bases, &mut target)
        }
        InnerDispatch::L1BufferedGatherScatter { tile_elems } => {
            let mut target = ExecTarget {
                shape: &plan.shape,
                out_buf,
                dtype,
            };
            run_binary_tiled(
                kernel,
                &lhs_op,
                &rhs_op,
                &out_op,
                bases,
                &mut target,
                tile_elems,
            )
        }
    }
}

fn run_binary_scalar(
    kernel: &dyn BinaryKernel,
    lhs: &OperandRef<'_>,
    rhs: &OperandRef<'_>,
    bases: [i128; 2],
    out_buf: &mut [u8],
    dtype: &DType,
) -> Result<(), IterError> {
    let out_item = dtype
        .item_size()
        .ok_or_else(|| shape_error("output dtype has no fixed byte size"))?;
    let mut lhs_buf = ElemBuf::new(lhs.item_size);
    let mut rhs_buf = ElemBuf::new(rhs.item_size);
    let mut dst_buf = ElemBuf::new(out_item);
    lhs.read_elem(bases[0], lhs_buf.as_mut_slice())?;
    rhs.read_elem(bases[1], rhs_buf.as_mut_slice())?;
    kernel.apply_contig(
        lhs_buf.as_slice(),
        rhs_buf.as_slice(),
        dst_buf.as_mut_slice(),
        1,
        dtype,
    )?;
    write_bytes_at(out_buf, 0, dst_buf.as_slice())
}

fn run_binary_contig(
    kernel: &dyn BinaryKernel,
    lhs: &OperandRef<'_>,
    rhs: &OperandRef<'_>,
    out: &OutputRef<'_>,
    bases: [i128; 2],
    target: &mut ExecTarget<'_>,
) -> Result<(), IterError> {
    let rank = target.shape.len();
    let inner_dim = target.shape[rank - 1];
    let outer_shape = &target.shape[..rank - 1];
    let lhs_len = checked_byte_len(
        inner_dim,
        lhs.item_size,
        "contiguous lhs byte length overflowed",
    )?;
    let rhs_len = checked_byte_len(
        inner_dim,
        rhs.item_size,
        "contiguous rhs byte length overflowed",
    )?;
    let dst_len = checked_byte_len(
        inner_dim,
        out.item_size,
        "contiguous dst byte length overflowed",
    )?;
    let mut offsets = [bases[0], bases[1], 0i128];
    let mut coords = if outer_shape.is_empty() {
        None
    } else {
        Some(Coords::new(outer_shape.len()))
    };

    loop {
        let lhs_slice = slice_checked(lhs.lease, offsets[0], lhs_len)?;
        let rhs_slice = slice_checked(rhs.lease, offsets[1], rhs_len)?;
        let dst_slice = slice_checked_mut(target.out_buf, offsets[2], dst_len)?;
        kernel.apply_contig(lhs_slice, rhs_slice, dst_slice, inner_dim, target.dtype)?;
        let Some(coords_buf) = coords.as_mut() else {
            break;
        };
        if !advance_outer(
            coords_buf.as_mut_slice(),
            outer_shape,
            [lhs.strides, rhs.strides, out.strides],
            &mut offsets,
        ) {
            break;
        }
    }
    Ok(())
}

#[derive(Copy, Clone)]
enum BinarySplatMode {
    BothContig,
    SplatRhs,
    SplatLhs,
    BothSplat,
}

fn run_binary_splat(
    kernel: &dyn BinaryKernel,
    lhs: &OperandRef<'_>,
    rhs: &OperandRef<'_>,
    out: &OutputRef<'_>,
    bases: [i128; 2],
    target: &mut ExecTarget<'_>,
) -> Result<(), IterError> {
    let rank = target.shape.len();
    let inner_dim = target.shape[rank - 1];
    let outer_shape = &target.shape[..rank - 1];
    if out.inner_stride(rank) != isize::try_from(out.item_size).unwrap_or(isize::MAX) {
        return Err(shape_error(
            "BroadcastSplat requires contiguous output inner stride",
        ));
    }
    let lhs_contig = lhs.inner_stride(rank) == isize::try_from(lhs.item_size).unwrap_or(isize::MAX);
    let rhs_contig = rhs.inner_stride(rank) == isize::try_from(rhs.item_size).unwrap_or(isize::MAX);
    let lhs_zero = lhs.inner_stride(rank) == 0;
    let rhs_zero = rhs.inner_stride(rank) == 0;
    let mode = if lhs_contig && rhs_contig {
        BinarySplatMode::BothContig
    } else if lhs_contig && rhs_zero {
        BinarySplatMode::SplatRhs
    } else if lhs_zero && rhs_contig {
        BinarySplatMode::SplatLhs
    } else if lhs_zero && rhs_zero {
        BinarySplatMode::BothSplat
    } else {
        return Err(shape_error(
            "BroadcastSplat inner strides are neither contiguous nor splat",
        ));
    };
    let dst_len = checked_byte_len(
        inner_dim,
        out.item_size,
        "splat destination byte length overflowed",
    )?;
    let mut lhs_scalar = if lhs_zero {
        Some(ElemBuf::new(lhs.item_size))
    } else {
        None
    };
    let mut rhs_scalar = if rhs_zero {
        Some(ElemBuf::new(rhs.item_size))
    } else {
        None
    };
    let mut offsets = [bases[0], bases[1], 0i128];
    let mut coords = if outer_shape.is_empty() {
        None
    } else {
        Some(Coords::new(outer_shape.len()))
    };

    loop {
        let dst_slice = slice_checked_mut(target.out_buf, offsets[2], dst_len)?;
        let mut scalars = (lhs_scalar.as_mut(), rhs_scalar.as_mut());
        apply_binary_splat_row(
            kernel,
            mode,
            (lhs, rhs),
            offsets,
            (inner_dim, dst_slice, target.dtype),
            &mut scalars,
        )?;
        let Some(coords_buf) = coords.as_mut() else {
            break;
        };
        if !advance_outer(
            coords_buf.as_mut_slice(),
            outer_shape,
            [lhs.strides, rhs.strides, out.strides],
            &mut offsets,
        ) {
            break;
        }
    }
    Ok(())
}

fn apply_binary_splat_row(
    kernel: &dyn BinaryKernel,
    mode: BinarySplatMode,
    ops: (&OperandRef<'_>, &OperandRef<'_>),
    offsets: [i128; 3],
    dst_info: (usize, &mut [u8], &DType),
    scalars: &mut (Option<&mut ElemBuf>, Option<&mut ElemBuf>),
) -> Result<(), IterError> {
    let (lhs, rhs) = ops;
    let (inner_dim, dst_slice, dtype) = dst_info;
    match mode {
        BinarySplatMode::BothContig => {
            let lhs_len =
                checked_byte_len(inner_dim, lhs.item_size, "splat lhs byte length overflowed")?;
            let rhs_len =
                checked_byte_len(inner_dim, rhs.item_size, "splat rhs byte length overflowed")?;
            let lhs_slice = slice_checked(lhs.lease, offsets[0], lhs_len)?;
            let rhs_slice = slice_checked(rhs.lease, offsets[1], rhs_len)?;
            kernel.apply_contig(lhs_slice, rhs_slice, dst_slice, inner_dim, dtype)
        }
        BinarySplatMode::SplatRhs => {
            let lhs_len =
                checked_byte_len(inner_dim, lhs.item_size, "splat lhs byte length overflowed")?;
            let lhs_slice = slice_checked(lhs.lease, offsets[0], lhs_len)?;
            let rhs_buf = scalars
                .1
                .as_deref_mut()
                .ok_or_else(|| shape_error("missing rhs splat scalar buffer"))?;
            rhs.read_elem(offsets[1], rhs_buf.as_mut_slice())?;
            kernel.apply_splat_rhs(lhs_slice, rhs_buf.as_slice(), dst_slice, inner_dim, dtype)
        }
        BinarySplatMode::SplatLhs => {
            let rhs_len =
                checked_byte_len(inner_dim, rhs.item_size, "splat rhs byte length overflowed")?;
            let rhs_slice = slice_checked(rhs.lease, offsets[1], rhs_len)?;
            let lhs_buf = scalars
                .0
                .as_deref_mut()
                .ok_or_else(|| shape_error("missing lhs splat scalar buffer"))?;
            lhs.read_elem(offsets[0], lhs_buf.as_mut_slice())?;
            kernel.apply_splat_lhs(lhs_buf.as_slice(), rhs_slice, dst_slice, inner_dim, dtype)
        }
        BinarySplatMode::BothSplat => {
            let lhs_buf = scalars
                .0
                .as_deref_mut()
                .ok_or_else(|| shape_error("missing lhs splat scalar buffer"))?;
            let rhs_buf = scalars
                .1
                .as_deref_mut()
                .ok_or_else(|| shape_error("missing rhs splat scalar buffer"))?;
            lhs.read_elem(offsets[0], lhs_buf.as_mut_slice())?;
            rhs.read_elem(offsets[1], rhs_buf.as_mut_slice())?;
            run_double_splat(
                kernel,
                lhs_buf.as_slice(),
                rhs_buf.as_slice(),
                dst_slice,
                inner_dim,
                dtype,
            )
        }
    }
}

fn run_double_splat(
    kernel: &dyn BinaryKernel,
    lhs_scalar: &[u8],
    rhs_scalar: &[u8],
    dst: &mut [u8],
    inner_dim: usize,
    dtype: &DType,
) -> Result<(), IterError> {
    let lhs_item = lhs_scalar.len();
    let out_item = dtype
        .item_size()
        .ok_or_else(|| shape_error("output dtype has no fixed byte size"))?;
    let max_item = lhs_item.max(rhs_scalar.len()).max(out_item).max(1);
    let splat_chunk = (SPLAT_CHUNK_BYTES / max_item).max(1).min(inner_dim);
    let splat_bytes = checked_byte_len(splat_chunk, lhs_item, "splat scratch size overflowed")?;
    let mut stack = AlignedScratch([0u8; SPLAT_CHUNK_BYTES]);
    let mut heap: Vec<u8> = Vec::new();
    let splat_buf: &mut [u8] = if splat_bytes <= SPLAT_CHUNK_BYTES {
        &mut stack.0[..splat_bytes]
    } else {
        heap.resize(splat_bytes, 0);
        &mut heap[..splat_bytes]
    };
    let mut processed = 0usize;
    while processed < inner_dim {
        let chunk = (inner_dim - processed).min(splat_chunk);
        fill_repeated(lhs_scalar, chunk, splat_buf)?;
        let dst_start = checked_byte_len(processed, out_item, "splat offset overflowed")?;
        let dst_len = checked_byte_len(chunk, out_item, "splat chunk byte length overflowed")?;
        let dst_end = dst_start
            .checked_add(dst_len)
            .ok_or_else(|| shape_error("splat offset overflowed"))?;
        let chunk_dst = dst
            .get_mut(dst_start..dst_end)
            .ok_or_else(|| shape_error("splat destination slice too small"))?;
        let src_len = checked_byte_len(chunk, lhs_item, "splat chunk byte length overflowed")?;
        let src_slice = splat_buf
            .get(..src_len)
            .ok_or_else(|| shape_error("splat buffer too small"))?;
        kernel.apply_splat_rhs(src_slice, rhs_scalar, chunk_dst, chunk, dtype)?;
        processed += chunk;
    }
    Ok(())
}

fn run_binary_tiled(
    kernel: &dyn BinaryKernel,
    lhs: &OperandRef<'_>,
    rhs: &OperandRef<'_>,
    out: &OutputRef<'_>,
    bases: [i128; 2],
    target: &mut ExecTarget<'_>,
    tile_elems: usize,
) -> Result<(), IterError> {
    let rank = target.shape.len();
    let inner_dim = target.shape[rank - 1];
    let outer_shape = &target.shape[..rank - 1];
    let lhs_inner = lhs.inner_stride(rank);
    let rhs_inner = rhs.inner_stride(rank);
    let out_inner = out.inner_stride(rank);
    let lhs_cap = checked_byte_len(tile_elems, lhs.item_size, "tile lhs scratch overflowed")?;
    let rhs_cap = checked_byte_len(tile_elems, rhs.item_size, "tile rhs scratch overflowed")?;
    let dst_cap = checked_byte_len(tile_elems, out.item_size, "tile dst scratch overflowed")?;
    let total = lhs_cap
        .checked_add(rhs_cap)
        .and_then(|value| value.checked_add(dst_cap))
        .ok_or_else(|| shape_error("L1 scratch size overflowed"))?;
    let mut stack = AlignedScratch([0u8; STACK_SCRATCH_BYTES]);
    let mut heap: Vec<u8> = Vec::new();
    let scratch: &mut [u8] = if total <= STACK_SCRATCH_BYTES {
        &mut stack.0[..total]
    } else {
        heap.resize(total, 0);
        &mut heap[..total]
    };
    let (lhs_tile, rest) = scratch.split_at_mut(lhs_cap);
    let (rhs_tile, dst_tile) = rest.split_at_mut(rhs_cap);
    let mut offsets = [bases[0], bases[1], 0i128];
    let mut coords = if outer_shape.is_empty() {
        None
    } else {
        Some(Coords::new(outer_shape.len()))
    };

    loop {
        let mut processed = 0usize;
        while processed < inner_dim {
            let chunk = (inner_dim - processed).min(tile_elems);
            gather_into_tile(lhs, offsets[0], lhs_inner, processed, chunk, lhs_tile)?;
            gather_into_tile(rhs, offsets[1], rhs_inner, processed, chunk, rhs_tile)?;
            let lhs_bytes = checked_byte_len(chunk, lhs.item_size, "tile byte length overflowed")?;
            let rhs_bytes = checked_byte_len(chunk, rhs.item_size, "tile byte length overflowed")?;
            let dst_bytes = checked_byte_len(chunk, out.item_size, "tile byte length overflowed")?;
            let lhs_slice = lhs_tile
                .get(..lhs_bytes)
                .ok_or_else(|| shape_error("tile lhs slice too small"))?;
            let rhs_slice = rhs_tile
                .get(..rhs_bytes)
                .ok_or_else(|| shape_error("tile rhs slice too small"))?;
            let dst_slice = dst_tile
                .get_mut(..dst_bytes)
                .ok_or_else(|| shape_error("tile dst slice too small"))?;
            kernel.apply_contig(lhs_slice, rhs_slice, dst_slice, chunk, target.dtype)?;
            scatter_from_tile(
                dst_tile,
                out.item_size,
                offsets[2],
                out_inner,
                processed,
                chunk,
                target.out_buf,
            )?;
            processed += chunk;
        }
        let Some(coords_buf) = coords.as_mut() else {
            break;
        };
        if !advance_outer(
            coords_buf.as_mut_slice(),
            outer_shape,
            [lhs.strides, rhs.strides, out.strides],
            &mut offsets,
        ) {
            break;
        }
    }
    Ok(())
}
