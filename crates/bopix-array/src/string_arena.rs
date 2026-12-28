//! Append-only UTF-8 string arena backed by `bopix-mem::SharedBuffer` with COW and compaction.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use bopix_dtype::{STRING_SLOT_SIZE, StringSlot};
use bopix_error::ArrayError;
use bopix_mem::{MemoryGovernor, SharedBuffer};

/// Shared append-only UTF-8 backing store paired with `StringDType` 16-byte SSO slots.
#[derive(Clone)]
pub struct StringArena {
    buf: SharedBuffer,
    used: usize,
    gov: Arc<MemoryGovernor>,
}

impl StringArena {
    /// Creates an empty arena governed by `gov`.
    #[inline]
    #[must_use]
    pub fn new(gov: Arc<MemoryGovernor>) -> Self {
        Self {
            buf: SharedBuffer::empty(),
            used: 0,
            gov,
        }
    }

    /// Returns bytes currently occupied by valid appended UTF-8 payloads.
    #[inline]
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used
    }

    /// Returns `true` when both arenas share the exact same backing buffer and active length.
    #[inline]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.buf.ptr_eq(&other.buf) && self.used == other.used
    }

    /// Interns `value` into a fixed 16-byte [`StringSlot`], storing inline if `<= 14 bytes`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or slot encoding errors.
    pub fn intern(&mut self, value: &str) -> Result<StringSlot, ArrayError> {
        if let Some(inline) = StringSlot::try_inline(value) {
            return Ok(inline);
        }
        let raw = value.as_bytes();
        let start = self.used;
        let needed = start
            .checked_add(raw.len())
            .ok_or(ArrayError::InvalidShape {
                reason: "string arena size overflowed usize",
            })?;
        self.ensure_capacity(needed)?;
        {
            let mut w = self.buf.make_unique_write()?;
            w[start..needed].copy_from_slice(raw);
        }
        self.used = needed;
        let off_u64 = u64::try_from(start).map_err(|_| ArrayError::InvalidShape {
            reason: "string arena offset overflowed u64",
        })?;
        let len_u64 = u64::try_from(raw.len()).map_err(|_| ArrayError::InvalidShape {
            reason: "string length overflowed u64",
        })?;
        StringSlot::arena_ref(off_u64, len_u64).ok_or(ArrayError::InvalidStringSlot {
            element_index: 0,
            offset: off_u64,
            len: len_u64,
            arena_len: self.used,
        })
    }

    /// Resolves a [`StringSlot`] against this arena, validating bounds and UTF-8.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidStringSlot`] or [`ArrayError::InvalidUtf8`].
    pub fn resolve_owned(
        &self,
        slot: &StringSlot,
        element_index: usize,
    ) -> Result<Option<alloc::string::String>, ArrayError> {
        let lease = self.buf.try_begin_read()?;
        let active = &lease[..self.used.min(lease.len())];
        slot.resolve(active, element_index)
            .map(|opt| opt.map(alloc::string::String::from))
    }

    /// Validates an encoded 16-byte slot buffer against this arena.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidStringSlot`] or [`ArrayError::InvalidUtf8`].
    pub fn validate_slot_bytes(
        &self,
        slot_bytes: &[u8],
        element_index: usize,
    ) -> Result<(), ArrayError> {
        if slot_bytes.len() != STRING_SLOT_SIZE {
            return Err(ArrayError::InvalidStringSlot {
                element_index,
                offset: 0,
                len: slot_bytes.len() as u64,
                arena_len: self.used,
            });
        }
        let mut arr = [0u8; STRING_SLOT_SIZE];
        arr.copy_from_slice(slot_bytes);
        let slot = StringSlot::from_bytes(arr);
        let lease = self.buf.try_begin_read()?;
        let active = &lease[..self.used.min(lease.len())];
        let _ = slot.resolve(active, element_index)?;
        Ok(())
    }

    /// Builds a compacted arena containing only the strings still referenced by `slots`.
    ///
    /// # Errors
    ///
    /// Propagates slot validation or allocation errors.
    pub fn compact(&self, slots: &[StringSlot]) -> Result<(Self, Vec<StringSlot>), ArrayError> {
        let mut fresh = Self::new(Arc::clone(&self.gov));
        let mut remapped = vec![StringSlot::empty(); slots.len()];
        let lease = self.buf.try_begin_read()?;
        let active = &lease[..self.used.min(lease.len())];

        for (i, slot) in slots.iter().enumerate() {
            match slot.resolve(active, i)? {
                None => remapped[i] = StringSlot::null(),
                Some(text) => remapped[i] = fresh.intern(text)?,
            }
        }
        Ok((fresh, remapped))
    }

    /// Returns the governing [`MemoryGovernor`].
    #[inline]
    #[must_use]
    pub fn governor(&self) -> &Arc<MemoryGovernor> {
        &self.gov
    }

    fn ensure_capacity(&mut self, needed: usize) -> Result<(), ArrayError> {
        if self.buf.len() >= needed {
            return Ok(());
        }
        let grown = self
            .buf
            .len()
            .max(64)
            .checked_mul(2)
            .unwrap_or(needed)
            .max(needed);
        let mut next = SharedBuffer::alloc_zeroed(grown, &self.gov)?;
        if self.used > 0 {
            let old = self.buf.try_begin_read()?;
            let mut dst = next.try_begin_write_in_place("string_arena_grow")?;
            dst[..self.used].copy_from_slice(&old[..self.used]);
        }
        self.buf = next;
        Ok(())
    }
}

impl core::fmt::Debug for StringArena {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StringArena")
            .field("used", &self.used)
            .field("capacity", &self.buf.len())
            .finish_non_exhaustive()
    }
}
