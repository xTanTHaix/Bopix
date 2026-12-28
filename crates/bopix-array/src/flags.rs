//! Layout, alignment, and aliasing flags matching the exact Phase 1 truth table.

use bopix_dtype::DType;
use bopix_mem::{BUFFER_ALIGN, SharedBuffer};

/// Compact flag bitfield summarizing contiguity, alignment, mutability, and stride hazards.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct ArrayFlags(u16);

impl ArrayFlags {
    /// Row-major dense layout (ignoring size-1 axes; 0-D and empty arrays are `true`).
    pub const C_CONTIGUOUS: u16 = 1 << 0;
    /// Column-major dense layout (ignoring size-1 axes; 0-D and empty arrays are `true`).
    pub const F_CONTIGUOUS: u16 = 1 << 1;
    /// Logical view allows mutation (still gated by buffer `export_state` at write time).
    pub const WRITABLE: u16 = 1 << 2;
    /// `(base_ptr + offset) % dtype.align() == 0`.
    pub const ALIGNED: u16 = 1 << 3;
    /// `(base_ptr + offset) % 64 == 0` (Phase 3 SIMD aligned fast-path hint).
    pub const SIMD_ALIGNED_64: u16 = 1 << 4;
    /// At least one axis with `dim > 1` has `stride == 0` (broadcast self-aliasing).
    pub const HAS_ZERO_STRIDE: u16 = 1 << 5;
    /// At least one axis with `dim > 1` has `stride < 0` (reverse view).
    pub const HAS_NEG_STRIDE: u16 = 1 << 6;

    /// Constructs flags from raw bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Returns raw flag bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Returns `true` if row-major contiguous.
    #[inline]
    #[must_use]
    pub const fn is_c_contiguous(self) -> bool {
        (self.0 & Self::C_CONTIGUOUS) != 0
    }

    /// Returns `true` if column-major contiguous.
    #[inline]
    #[must_use]
    pub const fn is_f_contiguous(self) -> bool {
        (self.0 & Self::F_CONTIGUOUS) != 0
    }

    /// Returns `true` if logical view permits mutation.
    #[inline]
    #[must_use]
    pub const fn is_writable(self) -> bool {
        (self.0 & Self::WRITABLE) != 0
    }

    /// Returns `true` if naturally aligned for element dtype.
    #[inline]
    #[must_use]
    pub const fn is_aligned(self) -> bool {
        (self.0 & Self::ALIGNED) != 0
    }

    /// Returns `true` if aligned on a 64-byte cache-line / AVX-512 boundary.
    #[inline]
    #[must_use]
    pub const fn is_simd_aligned_64(self) -> bool {
        (self.0 & Self::SIMD_ALIGNED_64) != 0
    }

    /// Returns `true` if any active axis (`dim > 1`) has zero stride.
    #[inline]
    #[must_use]
    pub const fn has_zero_stride(self) -> bool {
        (self.0 & Self::HAS_ZERO_STRIDE) != 0
    }

    /// Returns `true` if any active axis (`dim > 1`) has negative stride.
    #[inline]
    #[must_use]
    pub const fn has_neg_stride(self) -> bool {
        (self.0 & Self::HAS_NEG_STRIDE) != 0
    }

    /// Returns a copy with the `WRITABLE` bit cleared.
    #[inline]
    #[must_use]
    pub const fn without_writable(self) -> Self {
        Self(self.0 & !Self::WRITABLE)
    }
}

/// Computes exact [`ArrayFlags`] for a validated view descriptor.
///
/// Broadcast views (`HAS_ZERO_STRIDE`) always force `WRITABLE = false` to prevent aliased
/// in-place writes from corrupting sibling elements.
#[must_use]
pub fn compute_flags(
    dims: &[usize],
    strides: &[isize],
    dtype: &DType,
    raw: &SharedBuffer,
    offset: usize,
    requested_writable: bool,
) -> ArrayFlags {
    let item_size = dtype.item_size().unwrap_or(1);
    let (c_contig, f_contig) = compute_contiguity(dims, strides, item_size);
    let has_zero = dims
        .iter()
        .zip(strides.iter())
        .any(|(&d, &s)| d > 1 && s == 0);
    let has_neg = dims
        .iter()
        .zip(strides.iter())
        .any(|(&d, &s)| d > 1 && s < 0);

    let mut bits = 0u16;
    if c_contig {
        bits |= ArrayFlags::C_CONTIGUOUS;
    }
    if f_contig {
        bits |= ArrayFlags::F_CONTIGUOUS;
    }
    if has_zero {
        bits |= ArrayFlags::HAS_ZERO_STRIDE;
    }
    if has_neg {
        bits |= ArrayFlags::HAS_NEG_STRIDE;
    }
    if requested_writable && !has_zero && !raw.is_frozen() {
        bits |= ArrayFlags::WRITABLE;
    }
    if raw.is_aligned_to(offset, dtype.align()) {
        bits |= ArrayFlags::ALIGNED;
    }
    if raw.is_aligned_to(offset, BUFFER_ALIGN) {
        bits |= ArrayFlags::SIMD_ALIGNED_64;
    }
    ArrayFlags::from_bits(bits)
}

fn compute_contiguity(dims: &[usize], strides: &[isize], item_size: usize) -> (bool, bool) {
    if dims.is_empty() || dims.contains(&0) {
        return (true, true);
    }
    let Ok(item_isize) = isize::try_from(item_size) else {
        return (false, false);
    };

    let mut c_ok = true;
    let mut expected_c = item_isize;
    for (&dim, &stride) in dims.iter().zip(strides.iter()).rev() {
        if dim == 1 {
            continue;
        }
        if stride != expected_c {
            c_ok = false;
            break;
        }
        let Ok(d_isize) = isize::try_from(dim) else {
            c_ok = false;
            break;
        };
        let Some(next) = expected_c.checked_mul(d_isize) else {
            c_ok = false;
            break;
        };
        expected_c = next;
    }

    let mut f_ok = true;
    let mut expected_f = item_isize;
    for (&dim, &stride) in dims.iter().zip(strides.iter()) {
        if dim == 1 {
            continue;
        }
        if stride != expected_f {
            f_ok = false;
            break;
        }
        let Ok(d_isize) = isize::try_from(dim) else {
            f_ok = false;
            break;
        };
        let Some(next) = expected_f.checked_mul(d_isize) else {
            f_ok = false;
            break;
        };
        expected_f = next;
    }

    (c_ok, f_ok)
}
