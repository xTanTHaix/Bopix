//! Copy-On-Write (`Arc<RawBuffer>`) buffer wrapper with RAII read, write, and export leases.

use alloc::sync::Arc;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

use bopix_error::MemError;

use crate::governor::MemoryGovernor;
use crate::pool::PoolCore;
use crate::raw_buffer::{BufferBacking, ExternalBufferOwner, RawBuffer};

/// RAII read-only borrow of a [`SharedBuffer`], mutually exclusive with writers/RW exports.
pub struct ReadLease<'a> {
    raw: &'a RawBuffer,
    slice: &'a [u8],
}

impl Deref for ReadLease<'_> {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.slice
    }
}

impl Drop for ReadLease<'_> {
    #[inline]
    fn drop(&mut self) {
        self.raw.export_state().end_export_ro();
    }
}

/// RAII exclusive mutable borrow of a [`SharedBuffer`].
pub struct WriteLease<'a> {
    raw: &'a RawBuffer,
    slice: &'a mut [u8],
}

impl Deref for WriteLease<'_> {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.slice
    }
}

impl DerefMut for WriteLease<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slice
    }
}

impl Drop for WriteLease<'_> {
    #[inline]
    fn drop(&mut self) {
        self.raw.export_state().end_write();
    }
}

/// Owned `'static + Send + Sync` export lease protecting buffers across FFI / Tri-Bridge boundaries.
pub struct ExportLease {
    raw: Arc<RawBuffer>,
    writable: bool,
}

impl ExportLease {
    /// Returns the base 64-byte-aligned pointer held alive by this lease.
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.raw.as_ptr()
    }

    /// Returns the initialized byte length covered by this lease.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// Returns `true` when `len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Returns `true` if this lease grants exclusive mutable export access.
    #[inline]
    #[must_use]
    pub const fn is_writable(&self) -> bool {
        self.writable
    }

    /// Exposes an immutable byte view for read-only consumers.
    ///
    /// Returns `None` if this is an exclusive writable export lease.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        if self.writable {
            return None;
        }
        // SAFETY: Non-writable `ExportLease` incremented `export_count` while `WRITING_BIT == 0`.
        #[allow(unsafe_code)]
        unsafe {
            Some(self.raw.read_slice_unchecked())
        }
    }

    /// Exposes an exclusive mutable byte view for writable export consumers.
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> Option<&mut [u8]> {
        if !self.writable {
            return None;
        }
        // SAFETY: Writable `ExportLease` uniquely holds `WRITING_BIT | EXPORT_STEP`.
        #[allow(unsafe_code)]
        unsafe {
            Some(self.raw.write_slice_unchecked())
        }
    }
}

impl Drop for ExportLease {
    fn drop(&mut self) {
        if self.writable {
            self.raw.export_state().end_export_rw();
        } else {
            self.raw.export_state().end_export_ro();
        }
    }
}

/// Cheaply cloneable, 64-byte-aligned COW buffer handle (`Arc<RawBuffer>`).
#[derive(Clone)]
pub struct SharedBuffer(Arc<RawBuffer>);

impl SharedBuffer {
    /// Returns a zero-byte sentinel buffer with zero heap allocation beyond the shared `Arc`.
    #[must_use]
    pub fn empty() -> Self {
        Self(Arc::new(RawBuffer::empty()))
    }

    /// Allocates a global 64-byte-aligned zero-initialized buffer governed by `gov`.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`].
    pub fn alloc_zeroed(len: usize, gov: &Arc<MemoryGovernor>) -> Result<Self, MemError> {
        RawBuffer::new_global_zeroed(len, gov).map(|r| Self(Arc::new(r)))
    }

    /// Allocates a pooled 64-byte-aligned zero-initialized buffer from `pool`.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`].
    pub fn alloc_pooled_zeroed(len: usize, pool: &Arc<PoolCore>) -> Result<Self, MemError> {
        RawBuffer::new_pooled(len, pool, true).map(|r| Self(Arc::new(r)))
    }

    /// Allocates a pooled buffer without zeroing when caller will immediately overwrite every byte.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`].
    pub fn alloc_pooled_filled_with(
        len: usize,
        pool: &Arc<PoolCore>,
        fill_byte: u8,
    ) -> Result<Self, MemError> {
        RawBuffer::new_pooled_filled_with(len, pool, fill_byte).map(|r| Self(Arc::new(r)))
    }

    /// Allocates a 64-byte-aligned buffer initialized with a copy of `bytes`.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`].
    pub fn from_bytes(bytes: &[u8], gov: &Arc<MemoryGovernor>) -> Result<Self, MemError> {
        if bytes.is_empty() {
            return Ok(Self::empty());
        }
        let mut buf = Self::alloc_zeroed(bytes.len(), gov)?;
        buf.try_begin_write_in_place("from_bytes")?
            .copy_from_slice(bytes);
        Ok(buf)
    }

    /// Allocates a pooled 64-byte-aligned buffer initialized with a copy of `bytes`.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`].
    pub fn from_bytes_pooled(bytes: &[u8], pool: &Arc<PoolCore>) -> Result<Self, MemError> {
        RawBuffer::new_pooled_from_bytes(bytes, pool).map(|r| Self(Arc::new(r)))
    }

    /// Wraps an externally owned memory region (for example, `mmap` or `DLPack`) without taking
    /// allocator ownership.
    ///
    /// When `readonly` is `true`, the buffer is permanently frozen read-only so in-place and
    /// mutable-export writes always fail with [`MemError::BufferExported`].
    ///
    /// # Errors
    ///
    /// Returns [`MemError::InvalidRange`] if `len > capacity` or [`MemError::ExceedsIsizeMax`] if
    /// `capacity > MAX_ALLOC_BYTES`.
    ///
    /// # Safety
    ///
    /// Caller must guarantee that `ptr` is valid for reads (and writes if `!readonly`) for
    /// `capacity` contiguous bytes, aligned to at least `1`, and remains live until `owner` is
    /// dropped. Caller must also prevent external writes while read leases exist and prevent
    /// external reads/writes while exclusive write leases exist.
    #[allow(unsafe_code)]
    pub unsafe fn from_external(
        ptr: NonNull<u8>,
        len: usize,
        capacity: usize,
        readonly: bool,
        owner: Arc<dyn ExternalBufferOwner>,
    ) -> Result<Self, MemError> {
        // SAFETY: Caller upholds all validity, lifetime, and aliasing preconditions documented
        // on `SharedBuffer::from_external`.
        let raw = unsafe { RawBuffer::new_external(ptr, len, capacity, readonly, owner) }?;
        Ok(Self(Arc::new(raw)))
    }

    /// Returns the governing [`MemoryGovernor`] when backed by global or pooled memory.
    #[inline]
    #[must_use]
    pub fn governor(&self) -> Option<&Arc<MemoryGovernor>> {
        match self.0.backing() {
            BufferBacking::Global { gov } => Some(gov),
            BufferBacking::Pooled { pool } => Some(pool.governor()),
            BufferBacking::Empty | BufferBacking::External(_) => None,
        }
    }

    /// Returns logical initialized byte length.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when `len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns physical aligned capacity in bytes.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }

    /// Returns the base 64-byte-aligned address.
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }

    /// Returns `true` when `base_ptr + offset` is aligned to `align` (must be power of two).
    #[inline]
    #[must_use]
    pub fn is_aligned_to(&self, offset: usize, align: usize) -> bool {
        if align == 0 || !align.is_power_of_two() {
            return false;
        }
        self.0
            .as_ptr()
            .addr()
            .checked_add(offset)
            .is_some_and(|addr| (addr & (align - 1)) == 0)
    }

    /// Returns `true` when the base pointer is aligned to power-of-two `align`.
    #[inline]
    #[must_use]
    pub fn is_aligned_to_pow2(&self, align: usize) -> bool {
        self.0.is_aligned_to_pow2(align)
    }

    /// Returns `true` if `self` and `other` reference the exact same allocation.
    #[inline]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Returns current `Arc` strong reference count.
    #[inline]
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    /// Returns active export/read lease count.
    #[inline]
    #[must_use]
    pub fn export_count(&self) -> usize {
        self.0.export_state().export_count()
    }

    /// Returns `true` if permanently frozen read-only.
    #[inline]
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.0.export_state().is_frozen()
    }

    /// Permanently marks this buffer read-only across all clones.
    #[inline]
    pub fn freeze_readonly(&self) {
        self.0.export_state().freeze_readonly();
    }

    /// Acquires a checked read-only lease.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] if an exclusive writer/RW export is active.
    #[inline]
    pub fn try_begin_read(&self) -> Result<ReadLease<'_>, MemError> {
        self.0.export_state().try_begin_export_ro()?;
        // SAFETY: `try_begin_export_ro` succeeded, guaranteeing `WRITING_BIT == 0` until drop.
        #[allow(unsafe_code)]
        let slice = unsafe { self.0.read_slice_unchecked() };
        Ok(ReadLease {
            raw: &self.0,
            slice,
        })
    }

    /// Acquires an exclusive in-place write lease without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] if shared (`strong_count > 1`), exported, or frozen.
    pub fn try_begin_write_in_place(
        &mut self,
        operation: &'static str,
    ) -> Result<WriteLease<'_>, MemError> {
        if Arc::strong_count(&self.0) != 1 {
            return Err(MemError::BufferExported {
                export_count: self.export_count(),
                operation,
            });
        }
        self.0.export_state().try_begin_write(operation)?;
        // SAFETY: `strong_count == 1` and `try_begin_write` transitioned `0 -> WRITING_BIT`.
        #[allow(unsafe_code)]
        let slice = unsafe { self.0.write_slice_unchecked() };
        Ok(WriteLease {
            raw: &self.0,
            slice,
        })
    }

    /// Returns an exclusive write lease, cloning into a fresh aligned buffer if shared, exported,
    /// or frozen.
    ///
    /// Copy-on-write allocates a fresh mutable clone even when the prior buffer is frozen or
    /// externally exported (`N32`), leaving existing clones and export leases unchanged.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`] if allocating the copy-on-write buffer fails (for example,
    /// [`MemError::BudgetExceeded`], [`MemError::OutOfMemory`], or [`MemError::LockPoisoned`]).
    pub fn make_unique_write(&mut self) -> Result<WriteLease<'_>, MemError> {
        let can_reuse = Arc::strong_count(&self.0) == 1
            && self
                .0
                .export_state()
                .try_begin_write("make_unique_write")
                .is_ok();
        if can_reuse {
            // SAFETY: `strong_count == 1` and `try_begin_write` succeeded atomically.
            #[allow(unsafe_code)]
            let slice = unsafe { self.0.write_slice_unchecked() };
            return Ok(WriteLease {
                raw: &self.0,
                slice,
            });
        }
        let cloned = self.deep_copy(None)?;
        *self = cloned;
        self.try_begin_write_in_place("make_unique_write_cloned")
    }

    /// Acquires a `'static` read-only export lease for external consumers.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] or [`MemError::ExportCountOverflow`].
    pub fn begin_export_ro(&self) -> Result<ExportLease, MemError> {
        self.0.export_state().try_begin_export_ro()?;
        Ok(ExportLease {
            raw: Arc::clone(&self.0),
            writable: false,
        })
    }

    /// Acquires a `'static` exclusive writable export lease.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] if shared, exported, or frozen.
    pub fn begin_export_rw(&mut self) -> Result<ExportLease, MemError> {
        if Arc::strong_count(&self.0) != 1 {
            return Err(MemError::BufferExported {
                export_count: self.export_count(),
                operation: "begin_export_rw",
            });
        }
        self.0
            .export_state()
            .try_begin_export_rw("begin_export_rw")?;
        Ok(ExportLease {
            raw: Arc::clone(&self.0),
            writable: true,
        })
    }

    /// Creates an independent deep copy of this buffer's bytes.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`].
    pub fn deep_copy(&self, pool_override: Option<&Arc<PoolCore>>) -> Result<Self, MemError> {
        if self.is_empty() {
            return Ok(Self::empty());
        }
        let read = self.try_begin_read()?;
        match pool_override {
            Some(pool) => Self::from_bytes_pooled(&read, pool),
            None => match self.0.backing() {
                BufferBacking::Pooled { pool } => Self::from_bytes_pooled(&read, pool),
                BufferBacking::Global { gov } => Self::from_bytes(&read, gov),
                BufferBacking::Empty => Ok(Self::empty()),
                BufferBacking::External(_) => Err(MemError::BufferExported {
                    export_count: self.export_count(),
                    operation: "deep_copy_external",
                }),
            },
        }
    }
}

impl core::fmt::Debug for SharedBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedBuffer")
            .field("len", &self.len())
            .field("capacity", &self.capacity())
            .field("strong_count", &self.strong_count())
            .field("export_count", &self.export_count())
            .field("frozen", &self.is_frozen())
            .finish()
    }
}
