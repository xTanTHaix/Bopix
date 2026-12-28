//! Single-word atomic export & write-exclusion state machine preventing TOCTOU races.
//!
//! Bit layout of `AtomicExportState(AtomicUsize)`:
//! - Bit 0 (`WRITING_BIT`): exclusive writer active (in-place Rust write or mutable external export)
//! - Bit 1 (`FROZEN_BIT`): buffer permanently read-only
//! - Bits `2..` (`EXPORT_STEP = 4`): reference count of active read-only leases / exports

use core::sync::atomic::{AtomicUsize, Ordering};

use bopix_error::MemError;

const WRITING_BIT: usize = 0b01;
const FROZEN_BIT: usize = 0b10;
const COUNT_MASK: usize = !(WRITING_BIT | FROZEN_BIT);
const EXPORT_STEP: usize = 1 << 2;
const MAX_EXPORTS: usize = usize::MAX >> 2;

/// Consistent single-load view of [`AtomicExportState`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ExportStateSnapshot {
    /// `true` when an exclusive writer or mutable export currently owns the buffer.
    pub writing: bool,
    /// `true` when the buffer is permanently frozen read-only.
    pub frozen: bool,
    /// Number of active read-only or mutable export leases.
    pub export_count: usize,
}

/// Lock-free state machine guarding a buffer against concurrent write and export aliasing.
pub struct AtomicExportState(AtomicUsize);

impl AtomicExportState {
    /// Creates an idle state (0 exports, writable, unfrozen).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// Returns a consistent snapshot of all state flags from a single `Acquire` load.
    #[inline]
    #[must_use]
    pub fn snapshot(&self) -> ExportStateSnapshot {
        let raw = self.0.load(Ordering::Acquire);
        ExportStateSnapshot {
            writing: (raw & WRITING_BIT) != 0,
            frozen: (raw & FROZEN_BIT) != 0,
            export_count: raw >> 2,
        }
    }

    /// Returns the number of active read or export leases (including an active RW export).
    #[inline]
    #[must_use]
    pub fn export_count(&self) -> usize {
        self.0.load(Ordering::Acquire) >> 2
    }

    /// Returns the active export count with `Relaxed` ordering for exclusive `Drop` paths.
    #[inline]
    #[must_use]
    pub(crate) fn export_count_relaxed(&self) -> usize {
        self.0.load(Ordering::Relaxed) >> 2
    }

    /// Returns `true` if the buffer is permanently frozen read-only.
    #[inline]
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        (self.0.load(Ordering::Acquire) & FROZEN_BIT) != 0
    }

    /// Returns `true` if an exclusive writer or mutable export currently owns the buffer.
    #[inline]
    #[must_use]
    pub fn is_writing(&self) -> bool {
        (self.0.load(Ordering::Acquire) & WRITING_BIT) != 0
    }

    /// Permanently prevents future in-place or mutable-export writes.
    #[inline]
    pub fn freeze_readonly(&self) {
        self.0.fetch_or(FROZEN_BIT, Ordering::AcqRel);
    }

    /// Transitions `Idle (0) -> Writing (0b01)` atomically.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] if frozen, exported, or already writing.
    #[inline]
    pub fn try_begin_write(&self, operation: &'static str) -> Result<(), MemError> {
        match self
            .0
            .compare_exchange(0, WRITING_BIT, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => Ok(()),
            Err(state) => Err(MemError::BufferExported {
                export_count: state >> 2,
                operation,
            }),
        }
    }

    /// Releases an exclusive Rust write lease acquired via [`Self::try_begin_write`].
    #[inline]
    pub fn end_write(&self) {
        let prev = self.0.fetch_and(!WRITING_BIT, Ordering::Release);
        debug_assert_ne!(prev & WRITING_BIT, 0, "end_write without active write");
    }

    /// Increments the read-only export counter if no exclusive writer is active.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] if an exclusive writer holds the buffer, or
    /// [`MemError::ExportCountOverflow`] if the counter is full.
    pub fn try_begin_export_ro(&self) -> Result<(), MemError> {
        let mut cur = self.0.load(Ordering::Acquire);
        loop {
            if (cur & WRITING_BIT) != 0 {
                return Err(MemError::BufferExported {
                    export_count: cur >> 2,
                    operation: "begin_export_ro",
                });
            }
            if (cur >> 2) >= MAX_EXPORTS {
                return Err(MemError::ExportCountOverflow);
            }
            let Some(next) = cur.checked_add(EXPORT_STEP) else {
                return Err(MemError::ExportCountOverflow);
            };
            match self
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Decrements the read-only export counter.
    #[inline]
    pub fn end_export_ro(&self) {
        let prev = self.0.fetch_sub(EXPORT_STEP, Ordering::AcqRel);
        debug_assert!((prev & COUNT_MASK) >= EXPORT_STEP, "export count underflow");
    }

    /// Transitions `Idle (0) -> ExportedRW (EXPORT_STEP | WRITING_BIT)` atomically.
    ///
    /// # Errors
    ///
    /// Returns [`MemError::BufferExported`] if frozen, exported, or already writing.
    #[inline]
    pub fn try_begin_export_rw(&self, operation: &'static str) -> Result<(), MemError> {
        match self.0.compare_exchange(
            0,
            EXPORT_STEP | WRITING_BIT,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(state) => Err(MemError::BufferExported {
                export_count: state >> 2,
                operation,
            }),
        }
    }

    /// Transitions `ExportedRW (EXPORT_STEP | WRITING_BIT) -> Idle (0)` atomically.
    #[inline]
    pub fn end_export_rw(&self) {
        let prev = self
            .0
            .fetch_and(!(EXPORT_STEP | WRITING_BIT), Ordering::Release);
        debug_assert_eq!(
            prev & (EXPORT_STEP | WRITING_BIT),
            EXPORT_STEP | WRITING_BIT,
            "end_export_rw without active RW export"
        );
    }

    /// Forces the export count to saturation for unit-testing overflow protection.
    #[cfg(test)]
    pub(crate) fn set_max_exports_for_test(&self) {
        self.0.store(MAX_EXPORTS << 2, Ordering::SeqCst);
    }
}

impl Default for AtomicExportState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_count_overflow_rejected_without_wrapping() {
        let st = AtomicExportState::new();
        st.set_max_exports_for_test();
        let err = st.try_begin_export_ro().unwrap_err();
        assert_eq!(err.code(), bopix_error::ErrorCode::MemExportCountOverflow);
        assert_eq!(st.export_count(), MAX_EXPORTS);
    }
}
