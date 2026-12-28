//! Reference-counted raw buffer combining aligned storage, backing strategy, and export state.
//!
//! This module is one of four files in `bopix-mem` permitted to contain `unsafe` (alongside
//! `aligned_alloc.rs`, `shared_buffer.rs`, and `sync.rs`).

#![allow(unsafe_code)]

use alloc::sync::Arc;
use core::ptr::NonNull;
use core::slice;

use bopix_error::MemError;

use crate::aligned_alloc::{BUFFER_ALIGN, MAX_ALLOC_BYTES, OwnedBlock, dangling_aligned_ptr};
use crate::export_guard::AtomicExportState;
use crate::governor::MemoryGovernor;
use crate::pool::PoolCore;

/// Marker trait keeping a foreign buffer owner (such as `mmap` or `DLPack`) alive until drop.
pub trait ExternalBufferOwner: Send + Sync + 'static {}

/// Ownership strategy determining how backing bytes are released on final `Arc` drop.
pub enum BufferBacking {
    /// Zero-byte sentinel (no allocation or release).
    Empty,
    /// Directly allocated via 64-byte-aligned global allocator under `gov`.
    Global {
        /// Governing budget accounting instance.
        gov: Arc<MemoryGovernor>,
    },
    /// Acquired from `pool`; returned to freelist upon final `Arc` drop.
    Pooled {
        /// Pool keeping backing storage alive independently of caller handles.
        pool: Arc<PoolCore>,
    },
    /// Externally owned memory (for example, `mmap` or `DLPack`); never passed to `dealloc`.
    External(Arc<dyn ExternalBufferOwner>),
}

/// Core heap allocation metadata shared across views via `Arc<RawBuffer>`.
pub struct RawBuffer {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    export_state: AtomicExportState,
    backing: BufferBacking,
}

// SAFETY: `RawBuffer` only exposes `&[u8]` when `export_state` guarantees no writer is active,
// and `&mut [u8]` only when `export_state` holds exclusive `WRITING_BIT`.
unsafe impl Send for RawBuffer {}
// SAFETY: Concurrent access is synchronized strictly through `AtomicExportState`.
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    /// Creates the zero-byte sentinel raw buffer.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ptr: dangling_aligned_ptr(),
            len: 0,
            capacity: 0,
            export_state: AtomicExportState::new(),
            backing: BufferBacking::Empty,
        }
    }

    /// Allocates a global 64-byte-aligned zero-initialized buffer accounted by `gov`.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`] on overflow, budget cap, or allocator failure.
    pub fn new_global_zeroed(len: usize, gov: &Arc<MemoryGovernor>) -> Result<Self, MemError> {
        if len == 0 {
            return Ok(Self::empty());
        }
        let guard = gov.try_reserve(len)?;
        let block = OwnedBlock::allocate(guard.bytes(), true)?;
        let _ = guard.commit();
        Ok(Self::from_block(
            block,
            len,
            BufferBacking::Global {
                gov: Arc::clone(gov),
            },
        ))
    }

    /// Wraps an externally owned memory region without taking allocator ownership.
    ///
    /// When `readonly` is `true`, the returned buffer is permanently frozen read-only so in-place
    /// and mutable-export writes are always rejected.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::InvalidRange`] if `len > capacity` or [`MemError::ExceedsIsizeMax`] if
    /// `capacity > MAX_ALLOC_BYTES`.
    ///
    /// # Safety
    ///
    /// Caller must guarantee that:
    /// - If `capacity > 0`, `ptr` is valid for reads (and writes when `!readonly`) for `capacity`
    ///   contiguous bytes and remains live until `owner` is dropped.
    /// - When `!readonly`, no other handle reads or writes the region concurrently with exclusive
    ///   write leases on the returned buffer.
    /// - When `readonly`, the region is not mutated while any reference or lease exists.
    pub unsafe fn new_external(
        ptr: NonNull<u8>,
        len: usize,
        capacity: usize,
        readonly: bool,
        owner: Arc<dyn ExternalBufferOwner>,
    ) -> Result<Self, MemError> {
        if len > capacity {
            return Err(MemError::InvalidRange {
                offset: 0,
                len,
                capacity,
            });
        }
        if capacity > MAX_ALLOC_BYTES {
            return Err(MemError::ExceedsIsizeMax {
                requested: capacity,
                max: MAX_ALLOC_BYTES,
            });
        }
        let safe_ptr = if capacity == 0 {
            dangling_aligned_ptr()
        } else {
            ptr
        };
        let export_state = AtomicExportState::new();
        if readonly {
            export_state.freeze_readonly();
        }
        Ok(Self {
            ptr: safe_ptr,
            len,
            capacity,
            export_state,
            backing: BufferBacking::External(owner),
        })
    }

    /// Allocates a pooled 64-byte-aligned buffer (optionally zeroed).
    ///
    /// Restricted to `pub(crate)` so callers outside `bopix-mem` cannot obtain an uninitialized
    /// `RawBuffer` by passing `zeroed = false`.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`] on overflow, budget cap, lock poison, or allocator failure.
    pub(crate) fn new_pooled(
        len: usize,
        pool: &Arc<PoolCore>,
        zeroed: bool,
    ) -> Result<Self, MemError> {
        if len == 0 {
            return Ok(Self::empty());
        }
        let block = pool.acquire(len, zeroed)?;
        Ok(Self::from_block(
            block,
            len,
            BufferBacking::Pooled {
                pool: Arc::clone(pool),
            },
        ))
    }

    /// Allocates a pooled buffer and initializes `[0..len]` to `fill_byte` via raw pointer writes
    /// before exposing `RawBuffer`.
    pub(crate) fn new_pooled_filled_with(
        len: usize,
        pool: &Arc<PoolCore>,
        fill_byte: u8,
    ) -> Result<Self, MemError> {
        if len == 0 {
            return Ok(Self::empty());
        }
        let mut block = pool.acquire(len, false)?;
        block.fill_prefix(len, fill_byte);
        Ok(Self::from_block(
            block,
            len,
            BufferBacking::Pooled {
                pool: Arc::clone(pool),
            },
        ))
    }

    /// Allocates a pooled buffer and initializes `[0..bytes.len()]` from `bytes` via raw pointer
    /// copy before exposing `RawBuffer`.
    pub(crate) fn new_pooled_from_bytes(
        bytes: &[u8],
        pool: &Arc<PoolCore>,
    ) -> Result<Self, MemError> {
        if bytes.is_empty() {
            return Ok(Self::empty());
        }
        let mut block = pool.acquire(bytes.len(), false)?;
        block.copy_from_prefix(bytes);
        Ok(Self::from_block(
            block,
            bytes.len(),
            BufferBacking::Pooled {
                pool: Arc::clone(pool),
            },
        ))
    }

    fn from_block(block: OwnedBlock, len: usize, backing: BufferBacking) -> Self {
        let (ptr, capacity) = block.into_raw_parts();
        debug_assert!(len <= capacity);
        debug_assert_eq!(ptr.as_ptr().addr() % BUFFER_ALIGN, 0);
        Self {
            ptr,
            len,
            capacity,
            export_state: AtomicExportState::new(),
            backing,
        }
    }

    /// Logical initialized byte length (`<= capacity`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `len() == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Physical allocated capacity in bytes (exact multiple of 64 for owned buffers, or 0 for
    /// empty sentinel).
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Raw base pointer (64-byte-aligned for owned buffers and dangling sentinel when empty).
    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns `true` when the base pointer is aligned to power-of-two `align`.
    #[inline]
    #[must_use]
    pub fn is_aligned_to_pow2(&self, align: usize) -> bool {
        debug_assert!(align.is_power_of_two());
        (self.as_ptr().addr() & (align - 1)) == 0
    }

    /// Reference to the atomic export/mutation state word.
    #[inline]
    #[must_use]
    pub const fn export_state(&self) -> &AtomicExportState {
        &self.export_state
    }

    /// Returns the backing strategy tag.
    #[inline]
    #[must_use]
    pub const fn backing(&self) -> &BufferBacking {
        &self.backing
    }

    /// Exposes an immutable slice while caller holds a read or RO-export lease.
    ///
    /// # Safety
    ///
    /// Caller must hold an active read-only lease ensuring `WRITING_BIT == 0` for `'a`.
    #[inline]
    pub(crate) unsafe fn read_slice_unchecked(&self) -> &[u8] {
        // SAFETY: While `WRITING_BIT == 0`, no mutable reference exists into the backing region.
        // `self.ptr` is non-null, aligned for `u8`, and valid for `self.capacity >= self.len`
        // bytes (`<= MAX_ALLOC_BYTES <= isize::MAX`).
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Exposes a mutable slice while caller holds an exclusive write lease.
    ///
    /// # Safety
    ///
    /// Caller must hold exclusive `WRITING_BIT` ownership with no live readers or exports.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn write_slice_unchecked(&self) -> &mut [u8] {
        // SAFETY: Exclusive `WRITING_BIT` guarantees uniqueness and rejects frozen/read-only
        // external buffers. `self.ptr` retains write provenance and is valid for
        // `self.capacity >= self.len` bytes (`<= MAX_ALLOC_BYTES <= isize::MAX`).
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        // `&mut self` from final `Arc::drop` already establishes happens-before.
        let active_exports = self.export_state.export_count_relaxed();
        debug_assert_eq!(active_exports, 0, "RawBuffer dropped with active exports");
        if active_exports > 0 {
            // Quarantine owned allocations instead of risking UAF across FFI boundaries.
            return;
        }
        match &self.backing {
            BufferBacking::Empty | BufferBacking::External(_) => {}
            BufferBacking::Global { gov } => {
                // SAFETY: `self.ptr` and `self.capacity` originated from `OwnedBlock` when
                // `BufferBacking::Global` was constructed and have not been freed.
                let block = unsafe { OwnedBlock::from_raw_parts(self.ptr, self.capacity) };
                let cap = block.capacity();
                drop(block);
                gov.release(cap);
            }
            BufferBacking::Pooled { pool } => {
                // SAFETY: `self.ptr` and `self.capacity` originated from `OwnedBlock` when
                // `BufferBacking::Pooled` was constructed and have not been freed.
                let block = unsafe { OwnedBlock::from_raw_parts(self.ptr, self.capacity) };
                pool.release(block);
            }
        }
    }
}
