//! Quarantined 64-byte aligned allocator and strict-provenance zero-byte sentinel.
//!
//! This module is one of four files in `bopix-mem` permitted to contain `unsafe` (alongside
//! `raw_buffer.rs`, `shared_buffer.rs`, and `sync.rs`).

#![allow(unsafe_code)]

use alloc::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use core::ptr::NonNull;

use bopix_error::MemError;

/// Cache-line and AVX-512 alignment mandate (64 bytes).
pub const BUFFER_ALIGN: usize = 64;

/// Maximum byte allocation permitted so `Layout` and `slice::from_raw_parts`
/// can never violate Rust's `isize::MAX` object-size invariant (`BUG-RS-013`).
pub const MAX_ALLOC_BYTES: usize = (isize::MAX as usize) & !(BUFFER_ALIGN - 1);

/// Returns a non-null, 64-byte-aligned dangling pointer with no provenance for zero-byte buffers.
///
/// Passing this sentinel to `dealloc` is strictly forbidden.
#[inline]
#[must_use]
pub const fn dangling_aligned_ptr() -> NonNull<u8> {
    let raw = core::ptr::without_provenance_mut::<u8>(BUFFER_ALIGN);
    // SAFETY: `BUFFER_ALIGN` (64) is strictly non-zero and 64-byte aligned.
    unsafe { NonNull::new_unchecked(raw) }
}

/// Rounds `bytes` up to a multiple of [`BUFFER_ALIGN`] (64), returning `0` for `0`.
///
/// # Errors
///
/// Returns [`MemError::SizeOverflow`] on `usize` overflow or [`MemError::ExceedsIsizeMax`] when
/// the aligned size exceeds [`MAX_ALLOC_BYTES`].
#[inline]
pub fn align_up_64(bytes: usize) -> Result<usize, MemError> {
    if bytes == 0 {
        return Ok(0);
    }
    let rounded = bytes
        .checked_add(BUFFER_ALIGN - 1)
        .ok_or(MemError::SizeOverflow {
            count: bytes,
            item_size: 1,
        })?
        & !(BUFFER_ALIGN - 1);
    if rounded > MAX_ALLOC_BYTES {
        return Err(MemError::ExceedsIsizeMax {
            requested: bytes,
            max: MAX_ALLOC_BYTES,
        });
    }
    Ok(rounded)
}

/// Constructs the exact 64-byte-aligned `Layout` shared between allocation and deallocation.
fn aligned_layout(capacity: usize) -> Result<Layout, MemError> {
    if capacity == 0 || (capacity & (BUFFER_ALIGN - 1)) != 0 {
        return Err(MemError::InvalidAlignment { align: capacity });
    }
    if capacity > MAX_ALLOC_BYTES {
        return Err(MemError::ExceedsIsizeMax {
            requested: capacity,
            max: MAX_ALLOC_BYTES,
        });
    }
    Layout::from_size_align(capacity, BUFFER_ALIGN).map_err(|_| MemError::InvalidAlignment {
        align: BUFFER_ALIGN,
    })
}

/// Exclusively owned, 64-byte-aligned memory block carrying its exact deallocation capacity.
///
/// Because `OwnedBlock` owns the allocation uniquely, transferring it into pool freelists
/// or `RawBuffer` preserves Miri strict provenance without converting pointers to integers.
pub(crate) struct OwnedBlock {
    ptr: NonNull<u8>,
    capacity: usize,
}

// SAFETY: `OwnedBlock` uniquely owns its heap allocation and bytes (`u8`) are `Send`.
unsafe impl Send for OwnedBlock {}
// SAFETY: Shared references only expose immutable byte slices under external borrow discipline.
unsafe impl Sync for OwnedBlock {}

impl OwnedBlock {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            ptr: dangling_aligned_ptr(),
            capacity: 0,
        }
    }

    pub(crate) fn allocate(requested_bytes: usize, zeroed: bool) -> Result<Self, MemError> {
        let capacity = align_up_64(requested_bytes)?;
        if capacity == 0 {
            return Ok(Self::empty());
        }
        Self::allocate_exact(capacity, zeroed)
    }

    pub(crate) fn allocate_exact(capacity: usize, zeroed: bool) -> Result<Self, MemError> {
        let layout = aligned_layout(capacity)?;
        let raw = if zeroed {
            // SAFETY: `layout.size()` is strictly positive, a multiple of 64, and `<= MAX_ALLOC_BYTES`.
            unsafe { alloc_zeroed(layout) }
        } else {
            // SAFETY: `layout.size()` is strictly positive, a multiple of 64, and `<= MAX_ALLOC_BYTES`.
            unsafe { alloc(layout) }
        };
        let ptr = NonNull::new(raw).ok_or(MemError::OutOfMemory {
            requested: capacity,
        })?;
        debug_assert_eq!(ptr.as_ptr().addr() % BUFFER_ALIGN, 0);
        Ok(Self { ptr, capacity })
    }

    #[inline]
    pub(crate) const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Releases ownership of the backing allocation into raw `(ptr, capacity)` parts without
    /// running [`Drop`].
    #[inline]
    pub(crate) fn into_raw_parts(self) -> (NonNull<u8>, usize) {
        let me = core::mem::ManuallyDrop::new(self);
        (me.ptr, me.capacity)
    }

    /// Reconstructs an [`OwnedBlock`] previously decomposed via [`Self::into_raw_parts`].
    ///
    /// # Safety
    ///
    /// If `capacity > 0`, `ptr` must have originated from `OwnedBlock` (64-byte-aligned global
    /// allocation of exact size `capacity`) and must not be aliased or freed elsewhere. If
    /// `capacity == 0`, `ptr` must be [`dangling_aligned_ptr`].
    #[inline]
    pub(crate) unsafe fn from_raw_parts(ptr: NonNull<u8>, capacity: usize) -> Self {
        Self { ptr, capacity }
    }

    /// Borrows the initialized prefix `[0..len]` as an immutable slice.
    #[inline]
    #[cfg(test)]
    pub(crate) fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.capacity);
        // SAFETY: `self.ptr` is non-null, 64-byte aligned, live for `self.capacity` bytes
        // (`<= MAX_ALLOC_BYTES <= isize::MAX`), and valid for `len == 0` with dangling sentinel.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    /// Initializes `[0..len]` bytes to `fill_byte` without assuming prior initialization.
    #[inline]
    pub(crate) fn fill_prefix(&mut self, len: usize, fill_byte: u8) {
        assert!(
            len <= self.capacity,
            "fill_prefix length exceeds block capacity"
        );
        if len > 0 {
            // SAFETY: `self.ptr` is uniquely owned and valid for writes of `self.capacity >= len`
            // bytes (`<= MAX_ALLOC_BYTES`). Using `write_bytes` avoids forming `&mut [u8]` over
            // uninitialized bytes returned by `alloc`.
            unsafe {
                core::ptr::write_bytes(self.ptr.as_ptr(), fill_byte, len);
            }
        }
    }

    /// Initializes `[0..bytes.len()]` bytes from `bytes` without assuming prior initialization.
    #[inline]
    pub(crate) fn copy_from_prefix(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        assert!(
            len <= self.capacity,
            "copy_from_prefix length exceeds block capacity"
        );
        if len > 0 {
            // SAFETY: `&mut self` guarantees `self.ptr` is uniquely owned and strictly disjoint
            // from `bytes`; both are valid for `len` bytes and aligned for `u8`. Using
            // `copy_nonoverlapping` avoids forming `&mut [u8]` over uninitialized memory.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.as_ptr(), len);
            }
        }
    }

    /// Zeroes `[0..len]` bytes in place without assuming prior initialization.
    #[inline]
    pub(crate) fn zero_prefix(&mut self, len: usize) {
        self.fill_prefix(len, 0);
    }
}

/// Intrusive freelist link stored in bytes `[0..size_of::<FreeNode>()]` of idle `>= 64 B` blocks.
#[repr(C)]
struct FreeNode {
    next: Option<NonNull<FreeNode>>,
}

/// Zero-allocation intrusive LIFO stack owning uniformly sized, 64-byte-aligned [`OwnedBlock`]s.
///
/// Storing the link pointer directly inside each idle block preserves Miri strict provenance and
/// eliminates `Vec` heap growth inside `PoolCore::release` even when `max_blocks_per_bin > 16`.
/// Callers must drain all nodes via [`Self::pop`] before drop.
pub(crate) struct IntrusiveFreeStack {
    head: Option<NonNull<FreeNode>>,
    len: usize,
}

// SAFETY: `IntrusiveFreeStack` uniquely owns every queued `OwnedBlock` heap allocation and raw
// byte storage (`u8`) is `Send`.
unsafe impl Send for IntrusiveFreeStack {}

impl IntrusiveFreeStack {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { head: None, len: 0 }
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Pushes an idle 64-byte-aligned block onto the LIFO stack without allocating.
    ///
    /// # Panics
    ///
    /// Panics if `block.capacity() < BUFFER_ALIGN` (64 bytes).
    #[inline]
    pub(crate) fn push(&mut self, block: OwnedBlock) {
        let cap = block.capacity();
        assert!(
            cap >= BUFFER_ALIGN && cap >= core::mem::size_of::<FreeNode>(),
            "intrusive freelist block smaller than minimum aligned size"
        );
        debug_assert_eq!(block.as_ptr().addr() % BUFFER_ALIGN, 0);
        debug_assert_eq!(cap % BUFFER_ALIGN, 0);
        let (ptr, _cap) = block.into_raw_parts();
        let node_ptr: NonNull<FreeNode> = ptr.cast();
        let prev_head = self.head;
        // SAFETY: `node_ptr` is uniquely owned, 64-byte aligned (`>= align_of::<FreeNode>()`),
        // and valid for writes of `cap >= size_of::<FreeNode>()` bytes.
        unsafe {
            core::ptr::write(node_ptr.as_ptr(), FreeNode { next: prev_head });
        }
        self.head = Some(node_ptr);
        self.len += 1;
    }

    /// Pops the most recently pushed block, reconstructing its [`OwnedBlock`] with `capacity`.
    ///
    /// When `zero_header` is `true`, bytes `[0..size_of::<FreeNode>()]` are wiped to `0` so the
    /// embedded freelist link pointer is never exposed to callers.
    #[inline]
    pub(crate) fn pop(&mut self, capacity: usize, zero_header: bool) -> Option<OwnedBlock> {
        let node_ptr = self.head?;
        debug_assert!(capacity >= BUFFER_ALIGN);
        // SAFETY: `node_ptr` was written by `Self::push` as an initialized `FreeNode` with the
        // same unique allocation ownership and alignment.
        let node = unsafe { core::ptr::read(node_ptr.as_ptr()) };
        self.head = node.next;
        self.len -= 1;
        let raw_ptr: NonNull<u8> = node_ptr.cast();
        // SAFETY: `raw_ptr` and `capacity` originated from a pushed `OwnedBlock` of the bin's
        // fixed capacity and are now exclusively owned by the returned `OwnedBlock`.
        let mut block = unsafe { OwnedBlock::from_raw_parts(raw_ptr, capacity) };
        if zero_header {
            block.zero_prefix(core::mem::size_of::<FreeNode>());
        }
        Some(block)
    }
}

impl Drop for IntrusiveFreeStack {
    fn drop(&mut self) {
        debug_assert_eq!(
            self.len, 0,
            "IntrusiveFreeStack dropped without draining owned blocks"
        );
    }
}

impl Drop for OwnedBlock {
    fn drop(&mut self) {
        if self.capacity == 0 {
            return;
        }
        if let Ok(layout) = aligned_layout(self.capacity) {
            // SAFETY: `self.ptr` was obtained from `alloc`/`alloc_zeroed` with the identical
            // `layout` returned by `aligned_layout(self.capacity)`, and `capacity > 0`.
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
        }
        self.capacity = 0;
        self.ptr = dangling_aligned_ptr();
    }
}
