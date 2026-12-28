//! Byte-order representation (`<` little-endian, `>` big-endian, native constant).

use core::fmt;

/// Byte order tag matching `NumPy` `<` (little) and `>` (big) conventions.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum ByteOrder {
    /// Least-significant byte first (`<`).
    Little = 0,
    /// Most-significant byte first (`>`).
    Big = 1,
}

impl ByteOrder {
    /// Host target endianness resolved at compile time.
    #[cfg(target_endian = "little")]
    pub const NATIVE: Self = Self::Little;
    /// Host target endianness resolved at compile time.
    #[cfg(target_endian = "big")]
    pub const NATIVE: Self = Self::Big;

    /// Returns the NumPy-style prefix character (`'<'` or `'>'`).
    #[inline]
    #[must_use]
    pub const fn as_char(self) -> char {
        match self {
            Self::Little => '<',
            Self::Big => '>',
        }
    }

    /// Returns `true` when `self` matches the host byte order.
    #[inline]
    #[must_use]
    pub const fn is_native(self) -> bool {
        matches!(
            (self, Self::NATIVE),
            (Self::Little, Self::Little) | (Self::Big, Self::Big)
        )
    }
}

impl Default for ByteOrder {
    #[inline]
    fn default() -> Self {
        Self::NATIVE
    }
}

impl fmt::Display for ByteOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_char())
    }
}
