//! Fixed 16-byte Small-String-Optimization (SSO) slot encoding for `StringDType`.
//!
//! Layout (little-endian wire format, 16 bytes per element — 100% POD and stridable):
//! - Tag byte `[15]` in `0x00..=0x0E`: inline UTF-8 bytes in `[0..tag]`, trailing bytes zeroed.
//! - Tag byte `[15] == 0xFE`: arena reference (`[0..8]` = `u64` offset, `[8..15]` = 56-bit len LE).
//! - Tag byte `[15] == 0xFF`: missing/null sentinel (`bytes[0..15] == 0`).

use bopix_error::ArrayError;

/// Fixed byte width of every `StringDType` element.
pub const STRING_SLOT_SIZE: usize = 16;
/// Maximum UTF-8 byte length stored directly inline without touching the arena.
pub const MAX_INLINE_STR_LEN: usize = 14;
const ARENA_TAG: u8 = 0xFE;
const NULL_TAG: u8 = 0xFF;

/// Fixed 16-byte POD slot representing either an inline string, arena reference, or `NA`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(transparent)]
pub struct StringSlot([u8; STRING_SLOT_SIZE]);

/// Decoded interpretation of a [`StringSlot`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum StringSlotDecoded<'a> {
    /// Null / missing sentinel.
    Null,
    /// Inline UTF-8 slice living inside the slot itself.
    Inline(&'a str),
    /// Byte slice reference inside the array's backing UTF-8 arena.
    ArenaRef {
        /// Start byte offset inside arena.
        offset: u64,
        /// UTF-8 byte length inside arena.
        len: u64,
    },
}

impl StringSlot {
    /// Encodes the empty string (`""`).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self([0u8; STRING_SLOT_SIZE])
    }

    /// Encodes the null / missing sentinel.
    #[inline]
    #[must_use]
    pub const fn null() -> Self {
        let mut bytes = [0u8; STRING_SLOT_SIZE];
        bytes[15] = NULL_TAG;
        Self(bytes)
    }

    /// Encodes a short UTF-8 string (`<= 14 bytes`) inline, returning `None` if longer.
    #[inline]
    #[must_use]
    pub fn try_inline(s: &str) -> Option<Self> {
        let raw = s.as_bytes();
        if raw.len() > MAX_INLINE_STR_LEN {
            return None;
        }
        let mut bytes = [0u8; STRING_SLOT_SIZE];
        bytes[..raw.len()].copy_from_slice(raw);
        bytes[15] = u8::try_from(raw.len()).ok()?;
        Some(Self(bytes))
    }

    /// Encodes an arena reference (`len` must fit in 56 bits).
    #[inline]
    #[must_use]
    pub fn arena_ref(offset: u64, len: u64) -> Option<Self> {
        if len >= (1u64 << 56) {
            return None;
        }
        let mut bytes = [0u8; STRING_SLOT_SIZE];
        bytes[..8].copy_from_slice(&offset.to_le_bytes());
        let len_le = len.to_le_bytes();
        bytes[8..15].copy_from_slice(&len_le[..7]);
        bytes[15] = ARENA_TAG;
        Some(Self(bytes))
    }

    /// Constructs a slot from 16 raw bytes.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; STRING_SLOT_SIZE]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 16-byte wire representation.
    #[inline]
    #[must_use]
    pub const fn to_bytes(self) -> [u8; STRING_SLOT_SIZE] {
        self.0
    }

    /// Decodes and validates slot structure and inline UTF-8 encoding.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidStringSlot`] or [`ArrayError::InvalidUtf8`].
    pub fn decode(&self, element_index: usize) -> Result<StringSlotDecoded<'_>, ArrayError> {
        let tag = self.0[15];
        match tag {
            0..=14 => {
                let len = tag as usize;
                // Enforce canonical zeroed trailing bytes so equal slots compare/hash identically.
                if self.0[len..15].iter().any(|&b| b != 0) {
                    return Err(ArrayError::InvalidStringSlot {
                        element_index,
                        offset: 0,
                        len: u64::from(tag),
                        arena_len: 0,
                    });
                }
                let s = core::str::from_utf8(&self.0[..len])
                    .map_err(|_| ArrayError::InvalidUtf8 { element_index })?;
                Ok(StringSlotDecoded::Inline(s))
            }
            ARENA_TAG => {
                let mut off_bytes = [0u8; 8];
                off_bytes.copy_from_slice(&self.0[..8]);
                let mut len_bytes = [0u8; 8];
                len_bytes[..7].copy_from_slice(&self.0[8..15]);
                Ok(StringSlotDecoded::ArenaRef {
                    offset: u64::from_le_bytes(off_bytes),
                    len: u64::from_le_bytes(len_bytes),
                })
            }
            NULL_TAG => {
                if self.0[..15].iter().any(|&b| b != 0) {
                    return Err(ArrayError::InvalidStringSlot {
                        element_index,
                        offset: 0,
                        len: u64::from(tag),
                        arena_len: 0,
                    });
                }
                Ok(StringSlotDecoded::Null)
            }
            _ => Err(ArrayError::InvalidStringSlot {
                element_index,
                offset: 0,
                len: u64::from(tag),
                arena_len: 0,
            }),
        }
    }

    /// Resolves this slot against `arena_bytes`, verifying bounds and UTF-8 validity.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidStringSlot`] or [`ArrayError::InvalidUtf8`].
    pub fn resolve<'a>(
        &'a self,
        arena_bytes: &'a [u8],
        element_index: usize,
    ) -> Result<Option<&'a str>, ArrayError> {
        match self.decode(element_index)? {
            StringSlotDecoded::Null => Ok(None),
            StringSlotDecoded::Inline(s) => Ok(Some(s)),
            StringSlotDecoded::ArenaRef { offset, len } => {
                let start = usize::try_from(offset).map_err(|_| ArrayError::InvalidStringSlot {
                    element_index,
                    offset,
                    len,
                    arena_len: arena_bytes.len(),
                })?;
                let byte_len = usize::try_from(len).map_err(|_| ArrayError::InvalidStringSlot {
                    element_index,
                    offset,
                    len,
                    arena_len: arena_bytes.len(),
                })?;
                let end = start
                    .checked_add(byte_len)
                    .ok_or(ArrayError::InvalidStringSlot {
                        element_index,
                        offset,
                        len,
                        arena_len: arena_bytes.len(),
                    })?;
                let slice = arena_bytes
                    .get(start..end)
                    .ok_or(ArrayError::InvalidStringSlot {
                        element_index,
                        offset,
                        len,
                        arena_len: arena_bytes.len(),
                    })?;
                let s = core::str::from_utf8(slice)
                    .map_err(|_| ArrayError::InvalidUtf8 { element_index })?;
                Ok(Some(s))
            }
        }
    }
}
