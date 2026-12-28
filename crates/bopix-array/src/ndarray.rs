//! Core [`NdArray`] struct, invariant validation, zero-copy views, endian/cast, and field views.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use bopix_dtype::{
    ByteOrder, CastingKind, DType, OverflowPolicy, ScalarKind, ScalarValue, StringSlot,
    casting_kind, swap_element_bytes, swap_slice_bytes, validate_bool_slice,
};
use bopix_error::ArrayError;
use bopix_mem::{ExportLease, MemoryGovernor, ReadLease, SharedBuffer, WriteLease};

use crate::dims::{LayoutDims, checked_numel};
use crate::flags::{ArrayFlags, compute_flags};
use crate::span::{compute_byte_span, compute_c_strides};
use crate::stepper::{advance_coords, coord_byte_offset, copy_strided_to_contiguous};
use crate::string_arena::StringArena;

/// Strided N-dimensional array backed by 64-byte-aligned COW storage (`SharedBuffer`).
#[derive(Clone)]
pub struct NdArray {
    raw: SharedBuffer,
    offset: usize,
    dtype: DType,
    flags: ArrayFlags,
    string_arena: Option<Box<StringArena>>,
    layout: LayoutDims,
    gov: Arc<MemoryGovernor>,
}

impl NdArray {
    /// Builds a validated [`NdArray`] from an existing [`SharedBuffer`] and explicit layout.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if dtype is sub-byte, span is out of bounds, or invariants fail.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        raw: SharedBuffer,
        offset: usize,
        dims: &[usize],
        strides: &[isize],
        dtype: DType,
        requested_writable: bool,
        string_arena: Option<StringArena>,
        gov: Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let layout = LayoutDims::from_slices(dims, strides)?;
        Self::from_parts_with_layout(
            raw,
            offset,
            layout,
            dtype,
            requested_writable,
            string_arena.map(Box::new),
            gov,
        )
    }

    /// Single-pass validated constructor taking owned [`LayoutDims`] (`T2-OPT`).
    ///
    /// Eliminates redundant `checked_numel`, `compute_byte_span`, and `compute_flags` passes
    /// while enforcing all 8 structural invariants identically to [`Self::from_parts`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts_with_layout(
        raw: SharedBuffer,
        offset: usize,
        layout: LayoutDims,
        dtype: DType,
        requested_writable: bool,
        string_arena: Option<Box<StringArena>>,
        gov: Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let Some(item_size) = dtype.item_size() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "NdArray::from_parts (use QuantTensor for sub-byte)",
                dtype: alloc::format!("{dtype}"),
            });
        };
        if item_size == 0 {
            return Err(ArrayError::InvalidShape {
                reason: "item_size must be positive",
            });
        }
        if let DType::Scalar { kind, order } = dtype {
            if kind.is_endian_invariant() && order != ByteOrder::Little {
                return Err(ArrayError::InvalidShape {
                    reason: "endian-invariant dtype must use Little order",
                });
            }
        }
        if matches!(dtype, DType::StringUtf8) && string_arena.is_none() {
            return Err(ArrayError::InvalidShape {
                reason: "StringUtf8 array requires StringArena",
            });
        }
        if !matches!(dtype, DType::StringUtf8) && string_arena.is_some() {
            return Err(ArrayError::InvalidShape {
                reason: "non-StringUtf8 array must not carry StringArena",
            });
        }

        let dims = layout.dims();
        let strides = layout.strides();
        let raw_len = raw.len();
        let flags = validate_layout_and_compute_flags(
            dims,
            strides,
            item_size,
            offset,
            raw_len,
            &dtype,
            &raw,
            requested_writable,
        )?;
        let arr = Self {
            raw,
            offset,
            dtype,
            flags,
            string_arena,
            layout,
            gov,
        };
        debug_assert!(arr.validate_invariants().is_ok());
        Ok(arr)
    }

    /// Validates raw user bytes (bounds, alignment, canonical `Bool`, UTF-8 string slots).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if any security or structural invariant fails.
    pub fn from_raw_bytes_checked(
        dims: &[usize],
        strides: &[isize],
        offset: usize,
        dtype: DType,
        bytes: &[u8],
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let Some(item_size) = dtype.item_size() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "from_raw_bytes_checked",
                dtype: alloc::format!("{dtype}"),
            });
        };
        let _ = compute_byte_span(offset, dims, strides, item_size, bytes.len())?;
        if matches!(
            dtype,
            DType::Scalar {
                kind: ScalarKind::Bool,
                ..
            }
        ) || matches!(dtype, DType::Structured(_))
        {
            let numel = checked_numel(dims)?;
            let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
            let _guard = gov.try_reserve(byte_len)?;
            let mut flat = vec![0u8; byte_len];
            copy_strided_to_contiguous(bytes, offset, dims, strides, item_size, &mut flat)?;
            for idx in 0..numel {
                let s = idx * item_size;
                validate_bytes_for_dtype(&flat[s..s + item_size], &dtype)?;
            }
        }
        let arena = if matches!(dtype, DType::StringUtf8) {
            let a = StringArena::new(Arc::clone(gov));
            let numel = checked_numel(dims)?;
            let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
            let _guard = gov.try_reserve(byte_len)?;
            let mut flat = vec![0u8; byte_len];
            copy_strided_to_contiguous(bytes, offset, dims, strides, item_size, &mut flat)?;
            for idx in 0..numel {
                let s = idx * item_size;
                a.validate_slot_bytes(&flat[s..s + item_size], idx)?;
            }
            Some(a)
        } else {
            None
        };
        let raw = SharedBuffer::from_bytes(bytes, gov)?;
        Self::from_parts(
            raw,
            offset,
            dims,
            strides,
            dtype,
            true,
            arena,
            Arc::clone(gov),
        )
    }

    /// Checks all 8 structural invariants of this array.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] describing the first violated invariant.
    pub fn validate_invariants(&self) -> Result<(), ArrayError> {
        let dims = self.layout.dims();
        let strides = self.layout.strides();
        if dims.len() != strides.len() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: dims.len(),
                stride_len: strides.len(),
            });
        }
        let _ = checked_numel(dims)?;
        let Some(item_size) = self.dtype.item_size() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "validate_invariants",
                dtype: alloc::format!("{}", self.dtype),
            });
        };
        let _ = compute_byte_span(self.offset, dims, strides, item_size, self.raw.len())?;
        if let DType::Scalar { kind, order } = self.dtype {
            if kind.is_endian_invariant() && order != ByteOrder::Little {
                return Err(ArrayError::InvalidShape {
                    reason: "endian-invariant dtype must use Little order",
                });
            }
        }
        if matches!(self.dtype, DType::StringUtf8) != self.string_arena.is_some() {
            return Err(ArrayError::InvalidShape {
                reason: "StringArena presence must match StringUtf8 dtype",
            });
        }
        let expected_flags = compute_flags(
            dims,
            strides,
            &self.dtype,
            &self.raw,
            self.offset,
            self.flags.is_writable(),
        );
        if expected_flags.bits() != self.flags.bits() {
            return Err(ArrayError::InvalidShape {
                reason: "cached ArrayFlags drifted from actual layout",
            });
        }
        if self.flags.has_zero_stride() && self.flags.is_writable() {
            return Err(ArrayError::InvalidShape {
                reason: "broadcast view with zero stride must never be writable",
            });
        }
        Ok(())
    }

    /// Returns logical shape extents.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        self.layout.dims()
    }

    /// Returns byte strides per axis.
    #[inline]
    #[must_use]
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    /// Returns array rank (`ndim`).
    #[inline]
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.layout.ndim()
    }

    /// Returns `true` when shape and strides reside on the stack (`ndim <= 8`).
    #[inline]
    #[must_use]
    pub const fn is_inline_layout(&self) -> bool {
        self.layout.is_inline()
    }

    /// Returns total logical element count.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidShape`] on overflow.
    #[inline]
    pub fn numel(&self) -> Result<usize, ArrayError> {
        self.layout.checked_numel()
    }

    /// Returns element [`DType`].
    #[inline]
    #[must_use]
    pub const fn dtype(&self) -> &DType {
        &self.dtype
    }

    /// Returns element byte size.
    #[inline]
    #[must_use]
    pub fn item_size(&self) -> usize {
        self.dtype.item_size().unwrap_or(1)
    }

    /// Returns cached [`ArrayFlags`].
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> ArrayFlags {
        self.flags
    }

    /// Returns byte offset inside backing buffer.
    #[inline]
    #[must_use]
    pub const fn byte_offset(&self) -> usize {
        self.offset
    }

    /// Exposes the underlying [`SharedBuffer`] for Phase 2–8 interop seams.
    #[inline]
    #[must_use]
    pub const fn raw_buffer(&self) -> &SharedBuffer {
        &self.raw
    }

    /// Mutable internal handle to the backing [`SharedBuffer`] for leased hot loops.
    #[inline]
    pub(crate) fn raw_buffer_mut(&mut self) -> &mut SharedBuffer {
        &mut self.raw
    }

    /// Acquires a `'static + Send + Sync` exclusive writable export lease over the backing
    /// buffer (Phase 8 FFI / Tri-Bridge seam).
    ///
    /// While the returned [`ExportLease`] is live, reads, in-place writes, and additional exports
    /// fail with [`bopix_error::MemError::BufferExported`].
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ReadOnlyView`] if the logical view is not writable, or
    /// [`ArrayError::Mem`] with [`bopix_error::MemError::BufferExported`] if frozen, shared
    /// (`strong_count() != 1`), or already leased.
    pub fn begin_export_rw(&mut self) -> Result<ExportLease, ArrayError> {
        if self.raw.is_frozen() {
            return Err(ArrayError::Mem(bopix_error::MemError::BufferExported {
                export_count: self.raw.export_count(),
                operation: "begin_export_rw",
            }));
        }
        if !self.flags.is_writable() {
            return Err(ArrayError::ReadOnlyView {
                operation: "begin_export_rw",
            });
        }
        Ok(self.raw.begin_export_rw()?)
    }

    /// Borrows contiguous raw bytes covering this array's logical elements for SIMD fast paths
    /// (Phase 3 seam). Returns `Ok(None)` when the layout is not C-contiguous.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on byte-size overflow, out-of-bounds offset, or active RW export.
    pub fn try_as_contig_bytes(&self) -> Result<Option<(ReadLease<'_>, Range<usize>)>, ArrayError> {
        if !self.flags.is_c_contiguous() {
            return Ok(None);
        }
        let byte_len = MemoryGovernor::checked_byte_size(self.numel()?, self.item_size())?;
        let end = self
            .offset
            .checked_add(byte_len)
            .ok_or(ArrayError::InvalidShape {
                reason: "contiguous byte range overflowed usize",
            })?;
        if end > self.raw.len() {
            return Err(ArrayError::OffsetOutOfBounds {
                min_byte: self.offset as i128,
                max_byte: end as i128,
                capacity: self.raw.len(),
            });
        }
        let lease = self.raw.try_begin_read()?;
        Ok(Some((lease, self.offset..end)))
    }

    /// Mutably borrows contiguous raw bytes covering this array's logical elements for SIMD fast
    /// paths (Phase 3 seam). Returns `Ok(None)` when the layout is not C-contiguous.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ReadOnlyView`] if non-writable, [`ArrayError::Mem`] with
    /// [`bopix_error::MemError::BufferExported`] if frozen/shared/exported, or overflow/OOB errors.
    pub fn try_as_contig_bytes_mut(
        &mut self,
    ) -> Result<Option<(WriteLease<'_>, Range<usize>)>, ArrayError> {
        if !self.flags.is_c_contiguous() {
            return Ok(None);
        }
        if self.raw.is_frozen() {
            return Err(ArrayError::Mem(bopix_error::MemError::BufferExported {
                export_count: self.raw.export_count(),
                operation: "try_as_contig_bytes_mut",
            }));
        }
        if !self.flags.is_writable() {
            return Err(ArrayError::ReadOnlyView {
                operation: "try_as_contig_bytes_mut",
            });
        }
        let byte_len = MemoryGovernor::checked_byte_size(self.numel()?, self.item_size())?;
        let end = self
            .offset
            .checked_add(byte_len)
            .ok_or(ArrayError::InvalidShape {
                reason: "contiguous byte range overflowed usize",
            })?;
        if end > self.raw.len() {
            return Err(ArrayError::OffsetOutOfBounds {
                min_byte: self.offset as i128,
                max_byte: end as i128,
                capacity: self.raw.len(),
            });
        }
        let lease = self
            .raw
            .try_begin_write_in_place("try_as_contig_bytes_mut")?;
        Ok(Some((lease, self.offset..end)))
    }

    /// Returns the governing [`MemoryGovernor`].
    #[inline]
    #[must_use]
    pub const fn governor(&self) -> &Arc<MemoryGovernor> {
        &self.gov
    }

    /// Returns optional backing [`StringArena`].
    #[inline]
    #[must_use]
    pub fn string_arena(&self) -> Option<&StringArena> {
        self.string_arena.as_deref()
    }

    /// Returns mutable access to the optional backing [`StringArena`].
    #[inline]
    pub(crate) fn string_arena_mut(&mut self) -> Option<&mut StringArena> {
        self.string_arena.as_deref_mut()
    }

    /// Creates a zero-copy view over the same backing storage with new shape, strides, and offset.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if the new view fails span or invariant checks.
    pub fn view_with_layout(
        &self,
        offset: usize,
        dims: &[usize],
        strides: &[isize],
        writable: bool,
    ) -> Result<Self, ArrayError> {
        let layout = LayoutDims::from_slices(dims, strides)?;
        Self::from_parts_with_layout(
            self.raw.clone(),
            offset,
            layout,
            self.dtype.clone(),
            writable && self.flags.is_writable(),
            self.string_arena.clone(),
            Arc::clone(&self.gov),
        )
    }

    /// Returns a cloned [`LayoutDims`] for direct in-place permutation helpers (`T2-OPT`).
    #[inline]
    pub(crate) fn layout_clone_owned(&self) -> LayoutDims {
        self.layout.clone()
    }

    /// Constructs a validated view preserving existing span/alignment invariants across pure
    /// axis permutations (`transpose`, `swapaxes`, `permute`, `moveaxis`), swapping `C`/`F` bits
    /// directly when `swap_cf` is `true` and refreshing `WRITABLE` against concurrent `freeze`.
    #[inline]
    pub(crate) fn view_permuted_owned(
        &self,
        layout: LayoutDims,
        swap_cf: bool,
        recompute_cf: Option<(bool, bool)>,
    ) -> Self {
        let mut bits = self.flags.bits();
        if let Some((c_ok, f_ok)) = recompute_cf {
            bits &= !(ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS);
            bits |= u16::from(c_ok) * ArrayFlags::C_CONTIGUOUS;
            bits |= u16::from(f_ok) * ArrayFlags::F_CONTIGUOUS;
        } else if swap_cf {
            let c_was = (bits & ArrayFlags::C_CONTIGUOUS) != 0;
            let f_was = (bits & ArrayFlags::F_CONTIGUOUS) != 0;
            bits &= !(ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS);
            bits |= u16::from(f_was) * ArrayFlags::C_CONTIGUOUS;
            bits |= u16::from(c_was) * ArrayFlags::F_CONTIGUOUS;
        }
        if (bits & ArrayFlags::WRITABLE) != 0 && self.raw.is_frozen() {
            bits &= !ArrayFlags::WRITABLE;
        }
        let arr = Self {
            raw: self.raw.clone(),
            offset: self.offset,
            dtype: self.dtype.clone(),
            flags: ArrayFlags::from_bits(bits),
            string_arena: self.string_arena.clone(),
            layout,
            gov: Arc::clone(&self.gov),
        };
        debug_assert!(arr.validate_invariants().is_ok());
        arr
    }

    /// Zero-copy view constructor taking owned [`LayoutDims`] to skip slice re-copying (`T2-OPT`).
    #[inline]
    pub(crate) fn view_with_layout_owned(
        &self,
        offset: usize,
        layout: LayoutDims,
        writable: bool,
    ) -> Result<Self, ArrayError> {
        Self::from_parts_with_layout(
            self.raw.clone(),
            offset,
            layout,
            self.dtype.clone(),
            writable && self.flags.is_writable(),
            self.string_arena.clone(),
            Arc::clone(&self.gov),
        )
    }

    /// Returns a fresh C-contiguous owned copy of this array.
    ///
    /// # Errors
    ///
    /// Propagates allocation or layout errors.
    pub fn to_owned_contiguous(&self) -> Result<Self, ArrayError> {
        let item_size = self.item_size();
        let numel = self.numel()?;
        let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let c_strides = compute_c_strides(self.shape(), item_size)?;
        let mut dst_buf = SharedBuffer::alloc_zeroed(byte_len, &self.gov)?;
        if byte_len > 0 {
            let src = self.raw.try_begin_read()?;
            let mut dst = dst_buf.try_begin_write_in_place("to_owned_contiguous")?;
            if self.flags.is_c_contiguous() {
                dst.copy_from_slice(&src[self.offset..self.offset + byte_len]);
            } else {
                copy_strided_to_contiguous(
                    &src,
                    self.offset,
                    self.shape(),
                    self.strides(),
                    item_size,
                    &mut dst,
                )?;
            }
        }
        let layout = LayoutDims::from_slices(self.shape(), &c_strides)?;
        Self::from_parts_with_layout(
            dst_buf,
            0,
            layout,
            self.dtype.clone(),
            true,
            self.string_arena.clone(),
            Arc::clone(&self.gov),
        )
    }

    /// Converts all scalar bytes (including nested structured fields) to `target_order`,
    /// returning a contiguous array.
    ///
    /// # Errors
    ///
    /// Propagates allocation or layout errors.
    pub fn as_endian(&self, target_order: ByteOrder) -> Result<Self, ArrayError> {
        let mut out = self.to_owned_contiguous()?;
        let new_dtype = self.dtype.with_byte_order(target_order);
        if dtype_needs_swap_to(&self.dtype, target_order) {
            if let Some(item_size) = new_dtype.item_size() {
                if item_size > 1 {
                    let mut w = out.raw.try_begin_write_in_place("as_endian")?;
                    if dtype_uniformly_needs_swap_to(&self.dtype, target_order) {
                        swap_slice_bytes(&mut w, &self.dtype);
                    } else {
                        for chunk in w.chunks_exact_mut(item_size) {
                            swap_element_bytes_to(chunk, &self.dtype, target_order);
                        }
                    }
                }
            }
        }
        out.dtype = new_dtype;
        out.flags = compute_flags(
            out.shape(),
            out.strides(),
            &out.dtype,
            &out.raw,
            out.offset,
            true,
        );
        Ok(out)
    }

    /// Casts elements into `target` respecting `max_casting` and `overflow`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if cast violates `max_casting`, dtype is non-scalar, or overflow hits.
    pub fn astype(
        &self,
        target: &DType,
        max_casting: CastingKind,
        overflow: OverflowPolicy,
    ) -> Result<Self, ArrayError> {
        let required = casting_kind(&self.dtype, target);
        if required > max_casting {
            return Err(ArrayError::DType(bopix_error::DTypeError::DisallowedCast {
                from: alloc::format!("{}", self.dtype),
                to: alloc::format!("{target}"),
                required: required.as_str(),
                allowed: max_casting.as_str(),
            }));
        }
        if self.dtype == *target {
            return self.to_owned_contiguous();
        }
        if required == CastingKind::Equiv {
            return self.as_endian(target.byte_order());
        }
        let (
            DType::Scalar {
                kind: src_kind,
                order: src_order,
            },
            DType::Scalar {
                kind: dst_kind,
                order: dst_order,
            },
        ) = (&self.dtype, target)
        else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "astype",
                dtype: alloc::format!("{} -> {}", self.dtype, target),
            });
        };
        let (Some(src_sz), Some(dst_sz)) = (src_kind.byte_size(), dst_kind.byte_size()) else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "astype",
                dtype: alloc::format!("{} -> {}", self.dtype, target),
            });
        };
        if matches!(
            src_kind,
            ScalarKind::IntervalF64
                | ScalarKind::DoubleDouble128
                | ScalarKind::Int2
                | ScalarKind::Int4
                | ScalarKind::UInt4
                | ScalarKind::Structured
                | ScalarKind::StringUtf8
        ) {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "astype",
                dtype: alloc::format!("{} -> {}", self.dtype, target),
            });
        }

        let numel = self.numel()?;
        let dst_bytes = MemoryGovernor::checked_byte_size(numel, dst_sz)?;
        let c_strides = compute_c_strides(self.shape(), dst_sz)?;
        let mut dst_buf = SharedBuffer::alloc_zeroed(dst_bytes, &self.gov)?;
        if numel > 0 {
            let src_bytes = MemoryGovernor::checked_byte_size(numel, src_sz)?;
            let owned_tmp = if self.flags.is_c_contiguous() {
                None
            } else {
                Some(self.to_owned_contiguous()?)
            };
            let (src_read, src_off) = match &owned_tmp {
                Some(contig) => (contig.raw.try_begin_read()?, 0usize),
                None => (self.raw.try_begin_read()?, self.offset),
            };
            let src_window = src_read.get(src_off..src_off + src_bytes).ok_or(
                ArrayError::OffsetOutOfBounds {
                    min_byte: src_off as i128,
                    max_byte: (src_off + src_bytes) as i128,
                    capacity: src_read.len(),
                },
            )?;
            let mut dst_write = dst_buf.try_begin_write_in_place("astype")?;
            let mut elem_tmp = [0u8; 16];
            for i in 0..numel {
                elem_tmp[..src_sz].copy_from_slice(&src_window[i * src_sz..(i + 1) * src_sz]);
                if !src_order.is_native() && !src_kind.is_endian_invariant() {
                    swap_element_bytes(&mut elem_tmp[..src_sz], &self.dtype);
                }
                let scalar = decode_native_scalar(*src_kind, &elem_tmp[..src_sz])?;
                let dst_slice = &mut dst_write[i * dst_sz..(i + 1) * dst_sz];
                scalar.encode_le(*dst_kind, dst_slice, overflow)?;
                if !dst_order.is_native() && !dst_kind.is_endian_invariant() {
                    swap_element_bytes(dst_slice, target);
                }
            }
        }
        Self::from_parts(
            dst_buf,
            0,
            self.shape(),
            &c_strides,
            target.clone(),
            true,
            None,
            Arc::clone(&self.gov),
        )
    }

    /// Returns a zero-copy strided projection view of a named structured field.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::UnsupportedDTypeForOp`] or [`ArrayError::FieldNotFound`].
    pub fn field(&self, name: &str) -> Result<Self, ArrayError> {
        let DType::Structured(layout) = &self.dtype else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "field",
                dtype: alloc::format!("{}", self.dtype),
            });
        };
        let Some(field) = layout.field(name) else {
            return Err(ArrayError::FieldNotFound {
                name: alloc::string::String::from(name),
            });
        };
        let new_offset = self
            .offset
            .checked_add(field.offset)
            .ok_or(ArrayError::InvalidShape {
                reason: "field offset overflowed usize",
            })?;
        Self::from_parts(
            self.raw.clone(),
            new_offset,
            self.shape(),
            self.strides(),
            field.dtype.clone(),
            self.flags.is_writable(),
            None,
            Arc::clone(&self.gov),
        )
    }

    /// Reads raw bytes of the element at exact coordinates `coords`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if rank mismatches or coordinates fall out of bounds.
    pub fn get_element_bytes(&self, coords: &[usize]) -> Result<Vec<u8>, ArrayError> {
        if coords.len() != self.ndim() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: self.ndim(),
                stride_len: coords.len(),
            });
        }
        for (axis, (&c, &d)) in coords.iter().zip(self.shape().iter()).enumerate() {
            if c >= d {
                return Err(ArrayError::IndexOutOfBounds {
                    axis,
                    index: isize::try_from(c).unwrap_or(isize::MAX),
                    dim: d,
                });
            }
        }
        let off = coord_byte_offset(self.offset, coords, self.strides())?;
        let sz = self.item_size();
        let lease = self.raw.try_begin_read()?;
        Ok(lease[off..off + sz].to_vec())
    }

    /// Writes a single element into a writable array using COW when buffer is shared or exported.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ReadOnlyView`] if view is non-writable (e.g. broadcast or window),
    /// or [`ArrayError::Mem`] with [`bopix_error::MemError::BufferExported`] if the backing
    /// buffer has been frozen read-only.
    pub fn set_element_bytes(&mut self, coords: &[usize], value: &[u8]) -> Result<(), ArrayError> {
        if self.raw.is_frozen() {
            return Err(ArrayError::Mem(bopix_error::MemError::BufferExported {
                export_count: self.raw.export_count(),
                operation: "set_element_bytes",
            }));
        }
        if !self.flags.is_writable() {
            return Err(ArrayError::ReadOnlyView {
                operation: "set_element_bytes",
            });
        }
        if value.len() != self.item_size() {
            return Err(ArrayError::InvalidShape {
                reason: "value byte length does not match dtype item_size",
            });
        }
        if coords.len() != self.ndim() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: self.ndim(),
                stride_len: coords.len(),
            });
        }
        for (axis, (&c, &d)) in coords.iter().zip(self.shape().iter()).enumerate() {
            if c >= d {
                return Err(ArrayError::IndexOutOfBounds {
                    axis,
                    index: isize::try_from(c).unwrap_or(isize::MAX),
                    dim: d,
                });
            }
        }
        let off = coord_byte_offset(self.offset, coords, self.strides())?;
        let mut w = self.raw.make_unique_write()?;
        w[off..off + value.len()].copy_from_slice(value);
        Ok(())
    }

    /// Decodes every element of a `StringUtf8` array into owned strings (validating arena bounds).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if dtype is not `StringUtf8` or any slot/UTF-8 is corrupted.
    pub fn to_strings(&self) -> Result<Vec<Option<alloc::string::String>>, ArrayError> {
        let Some(arena) = &self.string_arena else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "to_strings",
                dtype: alloc::format!("{}", self.dtype),
            });
        };
        let contig = self.to_owned_contiguous()?;
        let numel = contig.numel()?;
        let lease = contig.raw.try_begin_read()?;
        let mut out = Vec::with_capacity(numel);
        for i in 0..numel {
            let mut slot_bytes = [0u8; 16];
            slot_bytes.copy_from_slice(&lease[i * 16..(i + 1) * 16]);
            let slot = StringSlot::from_bytes(slot_bytes);
            out.push(arena.resolve_owned(&slot, i)?);
        }
        Ok(out)
    }

    /// Rebuilds this `StringUtf8` array with a compacted arena dropping unreferenced strings.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if dtype is not `StringUtf8` or slot validation fails.
    pub fn compact_strings(&self) -> Result<Self, ArrayError> {
        let Some(arena) = &self.string_arena else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "compact_strings",
                dtype: alloc::format!("{}", self.dtype),
            });
        };
        let contig = self.to_owned_contiguous()?;
        let numel = contig.numel()?;
        let raw_read = contig.raw.try_begin_read()?;
        let mut slots = Vec::with_capacity(numel);
        for i in 0..numel {
            let mut b = [0u8; 16];
            b.copy_from_slice(&raw_read[i * 16..(i + 1) * 16]);
            slots.push(StringSlot::from_bytes(b));
        }
        drop(raw_read);
        let (new_arena, remapped) = arena.compact(&slots)?;
        let byte_len = MemoryGovernor::checked_byte_size(numel, 16)?;
        let mut new_buf = SharedBuffer::alloc_zeroed(byte_len, &self.gov)?;
        if numel > 0 {
            let mut w = new_buf.try_begin_write_in_place("compact_strings")?;
            for (i, s) in remapped.iter().enumerate() {
                w[i * 16..(i + 1) * 16].copy_from_slice(&s.to_bytes());
            }
        }
        let strides = compute_c_strides(self.shape(), 16)?;
        Self::from_parts(
            new_buf,
            0,
            self.shape(),
            &strides,
            DType::StringUtf8,
            true,
            Some(new_arena),
            Arc::clone(&self.gov),
        )
    }

    /// Returns a contiguous flat `Vec<u8>` copy of logical element order.
    ///
    /// # Errors
    ///
    /// Propagates layout or read lease errors.
    pub fn to_logical_bytes(&self) -> Result<Vec<u8>, ArrayError> {
        let item_size = self.item_size();
        let numel = self.numel()?;
        let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let _guard = self.gov.try_reserve(byte_len)?;
        let mut out = vec![0u8; byte_len];
        if !out.is_empty() {
            let lease = self.raw.try_begin_read()?;
            copy_strided_to_contiguous(
                &lease,
                self.offset,
                self.shape(),
                self.strides(),
                item_size,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Builds a read-only flat copy of element byte vectors for sorting/comparison helpers.
    pub(crate) fn copy_with_coords<F>(
        &self,
        dst_shape: &[usize],
        mut src_bytes_for_coord: F,
    ) -> Result<Self, ArrayError>
    where
        F: FnMut(&[usize], &mut [u8]) -> Result<(), ArrayError>,
    {
        let item_size = self.item_size();
        let numel = checked_numel(dst_shape)?;
        let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let strides = compute_c_strides(dst_shape, item_size)?;
        let mut buf = SharedBuffer::alloc_zeroed(byte_len, &self.gov)?;
        if numel > 0 {
            let mut w = buf.try_begin_write_in_place("copy_with_coords")?;
            if dst_shape.is_empty() {
                src_bytes_for_coord(&[], &mut w[..item_size])?;
            } else {
                let mut coords = vec![0usize; dst_shape.len()];
                let mut pos = 0usize;
                loop {
                    src_bytes_for_coord(&coords, &mut w[pos..pos + item_size])?;
                    pos += item_size;
                    if !advance_coords(&mut coords, dst_shape) {
                        break;
                    }
                }
            }
        }
        let layout = LayoutDims::from_slices(dst_shape, &strides)?;
        Self::from_parts_with_layout(
            buf,
            0,
            layout,
            self.dtype.clone(),
            true,
            self.string_arena.clone(),
            Arc::clone(&self.gov),
        )
    }
}

fn accumulate_axis_span(
    dim: usize,
    stride: isize,
    min_rel: &mut i128,
    max_rel: &mut i128,
) -> Result<(), ArrayError> {
    // Fast path uses native signed `imul`; widen to `i128` only on overflow.
    // `(dim - 1) * stride` fits strictly in `i128` for all 32-bit and 64-bit targets:
    // max `(2^64 - 2) * (2^63 - 1) < 2^127 - 1`, min `(2^64 - 2) * (-2^63) > -2^127`.
    let delta = match isize::try_from(dim - 1)
        .ok()
        .and_then(|ext| ext.checked_mul(stride))
    {
        Some(d) => d as i128,
        None => ((dim as i128) - 1) * (stride as i128),
    };
    if delta >= 0 {
        *max_rel = max_rel.checked_add(delta).ok_or(ArrayError::InvalidShape {
            reason: "positive stride span overflowed i128",
        })?;
    } else {
        *min_rel = min_rel.checked_add(delta).ok_or(ArrayError::InvalidShape {
            reason: "negative stride span overflowed i128",
        })?;
    }
    Ok(())
}

#[inline]
fn step_expected_stride(expected: &mut isize, dim: usize, stride: isize, ok: &mut bool) {
    if !*ok || dim == 1 {
        return;
    }
    if stride != *expected {
        *ok = false;
    } else if let Some(next) = isize::try_from(dim)
        .ok()
        .and_then(|d| expected.checked_mul(d))
    {
        *expected = next;
    } else {
        *ok = false;
    }
}

pub(crate) fn compute_cf_pair(dims: &[usize], strides: &[isize], item_size: usize) -> (bool, bool) {
    if dims.is_empty() || dims.contains(&0) {
        return (true, true);
    }
    let item_isize_opt = isize::try_from(item_size).ok();
    let mut f_ok = item_isize_opt.is_some();
    let mut expected_f = item_isize_opt.unwrap_or(0);
    for (&dim, &stride) in dims.iter().zip(strides.iter()) {
        step_expected_stride(&mut expected_f, dim, stride, &mut f_ok);
        if !f_ok {
            break;
        }
    }
    let c_ok = if dims.len() <= 1 {
        f_ok
    } else {
        check_c_contiguity(dims, strides, item_isize_opt)
    };
    (c_ok, f_ok)
}

fn check_c_contiguity(dims: &[usize], strides: &[isize], item_isize_opt: Option<isize>) -> bool {
    let mut c_ok = item_isize_opt.is_some();
    let mut expected_c = item_isize_opt.unwrap_or(0);
    for (&dim, &stride) in dims.iter().zip(strides.iter()).rev() {
        step_expected_stride(&mut expected_c, dim, stride, &mut c_ok);
        if !c_ok {
            break;
        }
    }
    c_ok
}

/// Validates `numel`, `i128` byte span, and derives exact [`ArrayFlags`] in a single forward pass
/// (plus one short reverse check strictly for C-contiguity when non-empty).
#[allow(clippy::too_many_arguments)]
fn validate_layout_and_compute_flags(
    dims: &[usize],
    strides: &[isize],
    item_size: usize,
    offset_bytes: usize,
    buffer_len: usize,
    dtype: &DType,
    raw: &SharedBuffer,
    requested_writable: bool,
) -> Result<ArrayFlags, ArrayError> {
    if dims.len() != strides.len() {
        return Err(ArrayError::ShapeStrideLenMismatch {
            shape_len: dims.len(),
            stride_len: strides.len(),
        });
    }
    let item_isize_opt = isize::try_from(item_size).ok();
    let mut numel = 1usize;
    let mut numel_overflow = false;
    let mut has_empty = false;
    let mut min_rel: i128 = 0;
    let mut max_rel: i128 = 0;
    let mut span_err: Option<ArrayError> = None;
    let mut has_zero = false;
    let mut has_neg = false;
    let mut f_ok = item_isize_opt.is_some();
    let mut expected_f = item_isize_opt.unwrap_or(0);

    for (&dim, &stride) in dims.iter().zip(strides.iter()) {
        if dim == 0 {
            has_empty = true;
            continue;
        }
        if !has_empty && !numel_overflow {
            match numel.checked_mul(dim) {
                Some(next) => numel = next,
                None => numel_overflow = true,
            }
        }
        if dim > 1 {
            has_zero |= stride == 0;
            has_neg |= stride < 0;
            if span_err.is_none() && stride != 0 {
                span_err = accumulate_axis_span(dim, stride, &mut min_rel, &mut max_rel).err();
            }
            step_expected_stride(&mut expected_f, dim, stride, &mut f_ok);
        }
    }

    if numel_overflow {
        return Err(ArrayError::InvalidShape {
            reason: "shape element count overflowed usize",
        });
    }
    let (c_contig, f_contig) = if has_empty {
        if offset_bytes > buffer_len {
            return Err(ArrayError::OffsetOutOfBounds {
                min_byte: offset_bytes as i128,
                max_byte: offset_bytes as i128,
                capacity: buffer_len,
            });
        }
        (true, true)
    } else {
        if let Some(err) = span_err {
            return Err(err);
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
        let c_ok = if dims.len() <= 1 {
            f_ok
        } else {
            check_c_contiguity(dims, strides, item_isize_opt)
        };
        (c_ok, f_ok)
    };

    let addr_opt = raw.as_ptr().addr().checked_add(offset_bytes);
    let dtype_align = dtype.align();
    let is_aligned = dtype_align > 0
        && dtype_align.is_power_of_two()
        && addr_opt.is_some_and(|addr| (addr & (dtype_align - 1)) == 0);
    let is_simd_64 = addr_opt.is_some_and(|addr| (addr & (bopix_mem::BUFFER_ALIGN - 1)) == 0);

    let mut bits = 0u16;
    bits |= u16::from(c_contig) * ArrayFlags::C_CONTIGUOUS;
    bits |= u16::from(f_contig) * ArrayFlags::F_CONTIGUOUS;
    bits |= u16::from(has_zero) * ArrayFlags::HAS_ZERO_STRIDE;
    bits |= u16::from(has_neg) * ArrayFlags::HAS_NEG_STRIDE;
    bits |= u16::from(requested_writable && !has_zero && !raw.is_frozen()) * ArrayFlags::WRITABLE;
    bits |= u16::from(is_aligned) * ArrayFlags::ALIGNED;
    bits |= u16::from(is_simd_64) * ArrayFlags::SIMD_ALIGNED_64;
    Ok(ArrayFlags::from_bits(bits))
}

fn dtype_needs_swap_to(dtype: &DType, target_order: ByteOrder) -> bool {
    match dtype {
        DType::Scalar { kind, order } => !kind.is_endian_invariant() && *order != target_order,
        DType::StringUtf8 => false,
        DType::Structured(layout) => layout
            .fields()
            .iter()
            .any(|field| dtype_needs_swap_to(&field.dtype, target_order)),
    }
}

fn dtype_uniformly_needs_swap_to(dtype: &DType, target_order: ByteOrder) -> bool {
    match dtype {
        DType::Scalar { kind, order } => kind.is_endian_invariant() || *order != target_order,
        DType::StringUtf8 => true,
        DType::Structured(layout) => layout
            .fields()
            .iter()
            .all(|field| dtype_uniformly_needs_swap_to(&field.dtype, target_order)),
    }
}

fn swap_element_bytes_to(bytes: &mut [u8], dtype: &DType, target_order: ByteOrder) {
    match dtype {
        DType::StringUtf8 => {}
        DType::Scalar { kind, order } => {
            if !kind.is_endian_invariant() && *order != target_order {
                swap_element_bytes(bytes, dtype);
            }
        }
        DType::Structured(layout) => {
            for field in layout.fields() {
                if let Some(size) = field.dtype.item_size() {
                    if let Some(end) = field.offset.checked_add(size) {
                        if let Some(slice) = bytes.get_mut(field.offset..end) {
                            swap_element_bytes_to(slice, &field.dtype, target_order);
                        }
                    }
                }
            }
        }
    }
}

fn validate_bytes_for_dtype(elem: &[u8], dtype: &DType) -> Result<(), ArrayError> {
    match dtype {
        DType::Scalar {
            kind: ScalarKind::Bool,
            ..
        } => {
            validate_bool_slice(elem)?;
            Ok(())
        }
        DType::Structured(layout) => {
            for field in layout.fields() {
                let Some(size) = field.dtype.item_size() else {
                    continue;
                };
                if let Some(end) = field.offset.checked_add(size) {
                    if let Some(sub) = elem.get(field.offset..end) {
                        validate_bytes_for_dtype(sub, &field.dtype)?;
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(crate) fn decode_native_scalar(
    kind: ScalarKind,
    bytes: &[u8],
) -> Result<ScalarValue, ArrayError> {
    let val = match kind {
        ScalarKind::Bool => ScalarValue::Bool(bytes[0] != 0),
        ScalarKind::Int8 => ScalarValue::Int(i64::from(i8::from_ne_bytes([bytes[0]]))),
        ScalarKind::Int16 => ScalarValue::Int(i64::from(i16::from_ne_bytes([bytes[0], bytes[1]]))),
        ScalarKind::Int32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[..4]);
            ScalarValue::Int(i64::from(i32::from_ne_bytes(b)))
        }
        ScalarKind::Int64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[..8]);
            ScalarValue::Int(i64::from_ne_bytes(b))
        }
        ScalarKind::UInt8 => ScalarValue::UInt(u64::from(bytes[0])),
        ScalarKind::UInt16 => {
            ScalarValue::UInt(u64::from(u16::from_ne_bytes([bytes[0], bytes[1]])))
        }
        ScalarKind::UInt32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[..4]);
            ScalarValue::UInt(u64::from(u32::from_ne_bytes(b)))
        }
        ScalarKind::UInt64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[..8]);
            ScalarValue::UInt(u64::from_ne_bytes(b))
        }
        ScalarKind::Float16 => {
            ScalarValue::Float(f64::from(bopix_dtype::f16_to_f32(u16::from_ne_bytes([
                bytes[0], bytes[1],
            ]))))
        }
        ScalarKind::BFloat16 => {
            ScalarValue::Float(f64::from(bopix_dtype::bf16_to_f32(u16::from_ne_bytes([
                bytes[0], bytes[1],
            ]))))
        }
        ScalarKind::Float32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[..4]);
            ScalarValue::Float(f64::from(f32::from_ne_bytes(b)))
        }
        ScalarKind::Float64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[..8]);
            ScalarValue::Float(f64::from_ne_bytes(b))
        }
        ScalarKind::Complex64 => {
            let mut r = [0u8; 4];
            let mut im = [0u8; 4];
            r.copy_from_slice(&bytes[..4]);
            im.copy_from_slice(&bytes[4..8]);
            ScalarValue::Complex(
                f64::from(f32::from_ne_bytes(r)),
                f64::from(f32::from_ne_bytes(im)),
            )
        }
        ScalarKind::Complex128 => {
            let mut r = [0u8; 8];
            let mut im = [0u8; 8];
            r.copy_from_slice(&bytes[..8]);
            im.copy_from_slice(&bytes[8..16]);
            ScalarValue::Complex(f64::from_ne_bytes(r), f64::from_ne_bytes(im))
        }
        ScalarKind::Fp8E4M3Fn => {
            ScalarValue::Float(f64::from(bopix_dtype::fp8_e4m3fn_to_f32(bytes[0])))
        }
        ScalarKind::Fp8E5M2 => {
            ScalarValue::Float(f64::from(bopix_dtype::fp8_e5m2_to_f32(bytes[0])))
        }
        ScalarKind::IntervalF64
        | ScalarKind::DoubleDouble128
        | ScalarKind::Int2
        | ScalarKind::Int4
        | ScalarKind::UInt4
        | ScalarKind::Structured
        | ScalarKind::StringUtf8 => {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "astype",
                dtype: alloc::string::String::from(kind.name()),
            });
        }
    };
    Ok(val)
}

impl core::fmt::Debug for NdArray {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NdArray")
            .field("shape", &self.shape())
            .field("strides", &self.strides())
            .field("dtype", &self.dtype)
            .field("offset", &self.offset)
            .field("flags", &self.flags)
            .finish_non_exhaustive()
    }
}
