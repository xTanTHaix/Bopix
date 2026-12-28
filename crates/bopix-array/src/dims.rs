//! Inline 8-axis stack storage (`LayoutDims`) with heap spill for rank > 8.

use alloc::boxed::Box;
use alloc::vec::Vec;

use bopix_error::ArrayError;

/// Inline stack capacity matching the Master Blueprint requirement (rank `0..=8`).
pub const INLINE_RANK: usize = 8;

/// Convenience alias for shape slices stored inline up to rank 8.
pub type SmallDims = [usize; INLINE_RANK];
/// Convenience alias for byte stride slices stored inline up to rank 8.
pub type SmallStrides = [isize; INLINE_RANK];

/// Unified inline storage for shape and byte strides sharing a single discriminant tag.
///
/// Unused tail entries in `Inline` are kept strictly zero so derived equality is exact.
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum LayoutDims {
    /// Stack-resident metadata for ranks `0..=8`.
    Inline {
        /// Active axis count (`<= 8`).
        ndim: u8,
        /// Active shape extents in `dims[..ndim]`.
        dims: SmallDims,
        /// Active byte strides in `strides[..ndim]`.
        strides: SmallStrides,
    },
    /// Heap-resident metadata for ranks `> 8`.
    Heap {
        /// Shape extents.
        dims: Box<[usize]>,
        /// Byte strides.
        strides: Box<[isize]>,
    },
}

impl LayoutDims {
    /// Constructs [`LayoutDims`] directly from [`SmallAxisBuf`] storage without extra copies.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ShapeStrideLenMismatch`] if lengths differ.
    #[inline]
    pub(crate) fn from_axis_bufs(
        dims: SmallAxisBuf<usize>,
        strides: SmallAxisBuf<isize>,
    ) -> Result<Self, ArrayError> {
        if dims.len() != strides.len() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: dims.len(),
                stride_len: strides.len(),
            });
        }
        match (dims.storage, strides.storage) {
            (
                SmallAxisStorage::Inline {
                    len: d_len,
                    buf: d_buf,
                },
                SmallAxisStorage::Inline { buf: s_buf, .. },
            ) => Ok(Self::Inline {
                ndim: d_len,
                dims: d_buf,
                strides: s_buf,
            }),
            (SmallAxisStorage::Heap(d_vec), SmallAxisStorage::Heap(s_vec)) => Ok(Self::Heap {
                dims: d_vec.into_boxed_slice(),
                strides: s_vec.into_boxed_slice(),
            }),
            (d_other, s_other) => {
                let d_wrap = SmallAxisBuf { storage: d_other };
                let s_wrap = SmallAxisBuf { storage: s_other };
                Self::from_slices(d_wrap.as_slice(), s_wrap.as_slice())
            }
        }
    }

    /// Constructs [`LayoutDims`], choosing `Inline` whenever `dims.len() <= INLINE_RANK`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::ShapeStrideLenMismatch`] if lengths differ.
    pub fn from_slices(dims: &[usize], strides: &[isize]) -> Result<Self, ArrayError> {
        if dims.len() != strides.len() {
            return Err(ArrayError::ShapeStrideLenMismatch {
                shape_len: dims.len(),
                stride_len: strides.len(),
            });
        }
        if dims.len() <= INLINE_RANK {
            let mut d = [0usize; INLINE_RANK];
            let mut s = [0isize; INLINE_RANK];
            d[..dims.len()].copy_from_slice(dims);
            s[..strides.len()].copy_from_slice(strides);
            let ndim = u8::try_from(dims.len()).map_err(|_| ArrayError::InvalidShape {
                reason: "rank exceeded inline limit",
            })?;
            Ok(Self::Inline {
                ndim,
                dims: d,
                strides: s,
            })
        } else {
            Ok(Self::Heap {
                dims: dims.into(),
                strides: strides.into(),
            })
        }
    }

    /// Returns the rank (number of axes).
    #[inline]
    #[must_use]
    pub fn ndim(&self) -> usize {
        match self {
            Self::Inline { ndim, .. } => usize::from(*ndim),
            Self::Heap { dims, .. } => dims.len(),
        }
    }

    /// Returns active shape extents.
    #[inline]
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        match self {
            Self::Inline { ndim, dims, .. } => &dims[..usize::from(*ndim)],
            Self::Heap { dims, .. } => dims,
        }
    }

    /// Returns active byte strides.
    #[inline]
    #[must_use]
    pub fn strides(&self) -> &[isize] {
        match self {
            Self::Inline { ndim, strides, .. } => &strides[..usize::from(*ndim)],
            Self::Heap { strides, .. } => strides,
        }
    }

    /// Returns `true` when stored on the stack without heap allocation.
    #[inline]
    #[must_use]
    pub const fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }

    /// Returns total elements using checked multiplication.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidShape`] on `usize` overflow.
    #[inline]
    pub fn checked_numel(&self) -> Result<usize, ArrayError> {
        checked_numel(self.dims())
    }

    /// Copies shape into a `Vec<usize>` (for diagnostics and dynamic builders).
    #[inline]
    #[must_use]
    pub fn dims_vec(&self) -> Vec<usize> {
        self.dims().to_vec()
    }
}

/// Computes the checked product of `shape` (`1` for 0-D scalars, `0` if any axis is `0`).
///
/// # Errors
///
/// Returns [`ArrayError::InvalidShape`] on `usize` overflow.
pub fn checked_numel(shape: &[usize]) -> Result<usize, ArrayError> {
    let mut prod = 1usize;
    for &dim in shape {
        if dim == 0 {
            return Ok(0);
        }
        prod = prod.checked_mul(dim).ok_or(ArrayError::InvalidShape {
            reason: "shape element count overflowed usize",
        })?;
    }
    Ok(prod)
}

/// Normalizes a possibly negative axis against `ndim` (`-ndim <= axis < ndim`).
///
/// # Errors
///
/// Returns [`ArrayError::InvalidAxis`] if out of range.
pub(crate) fn normalize_axis(axis: isize, ndim: usize) -> Result<usize, ArrayError> {
    let n = i128::try_from(ndim).map_err(|_| ArrayError::InvalidAxis { axis, ndim })?;
    let a = axis as i128;
    let norm = if a < 0 { a + n } else { a };
    if norm < 0 || norm >= n {
        return Err(ArrayError::InvalidAxis { axis, ndim });
    }
    usize::try_from(norm).map_err(|_| ArrayError::InvalidAxis { axis, ndim })
}

enum SmallAxisStorage<T: Copy> {
    Inline { len: u8, buf: [T; INLINE_RANK] },
    Heap(Vec<T>),
}

/// Stack-inline axis buffer avoiding temporary heap allocations for rank `0..=8` (`T2-OPT`).
///
/// Unused inline tail elements remain equal to the initial `pad` (pass `0` for `usize`/`isize`
/// so moving directly into [`LayoutDims::Inline`] preserves its strict zero-tail invariant).
pub(crate) struct SmallAxisBuf<T: Copy> {
    storage: SmallAxisStorage<T>,
}

impl<T: Copy> SmallAxisBuf<T> {
    /// Creates an empty buffer using `pad` to fill unused inline tail slots.
    #[inline]
    pub(crate) const fn new(pad: T) -> Self {
        Self {
            storage: SmallAxisStorage::Inline {
                len: 0,
                buf: [pad; INLINE_RANK],
            },
        }
    }

    /// Creates a buffer initialized from `slice`, spilling to `Vec` only when `slice.len() > 8`.
    #[inline]
    pub(crate) fn from_slice(slice: &[T], pad: T) -> Self {
        if slice.len() <= INLINE_RANK {
            let mut buf = [pad; INLINE_RANK];
            buf[..slice.len()].copy_from_slice(slice);
            Self {
                storage: SmallAxisStorage::Inline {
                    #[allow(clippy::cast_possible_truncation)]
                    len: slice.len() as u8,
                    buf,
                },
            }
        } else {
            Self {
                storage: SmallAxisStorage::Heap(slice.to_vec()),
            }
        }
    }

    /// Creates a buffer filled with `len` copies of `pad`.
    #[inline]
    pub(crate) fn filled(pad: T, len: usize) -> Self {
        if len <= INLINE_RANK {
            Self {
                storage: SmallAxisStorage::Inline {
                    #[allow(clippy::cast_possible_truncation)]
                    len: len as u8,
                    buf: [pad; INLINE_RANK],
                },
            }
        } else {
            Self {
                storage: SmallAxisStorage::Heap(alloc::vec![pad; len]),
            }
        }
    }

    /// Returns the number of active elements.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match &self.storage {
            SmallAxisStorage::Inline { len, .. } => usize::from(*len),
            SmallAxisStorage::Heap(vec) => vec.len(),
        }
    }

    /// Returns active elements as an immutable slice.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match &self.storage {
            SmallAxisStorage::Inline { len, buf } => &buf[..usize::from(*len)],
            SmallAxisStorage::Heap(vec) => vec.as_slice(),
        }
    }

    /// Returns active elements as a mutable slice.
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.storage {
            SmallAxisStorage::Inline { len, buf } => &mut buf[..usize::from(*len)],
            SmallAxisStorage::Heap(vec) => vec.as_mut_slice(),
        }
    }

    /// Appends `value`, spilling from stack to heap transparently past `INLINE_RANK`.
    #[inline]
    pub(crate) fn push(&mut self, value: T) {
        match &mut self.storage {
            SmallAxisStorage::Inline { len, buf } if usize::from(*len) < INLINE_RANK => {
                buf[usize::from(*len)] = value;
                *len += 1;
            }
            SmallAxisStorage::Inline { len, buf } => {
                let n = usize::from(*len);
                let mut vec = Vec::with_capacity(n + 1);
                vec.extend_from_slice(&buf[..n]);
                vec.push(value);
                self.storage = SmallAxisStorage::Heap(vec);
            }
            SmallAxisStorage::Heap(vec) => vec.push(value),
        }
    }

    /// Swaps elements at indices `a` and `b`.
    #[inline]
    pub(crate) fn swap(&mut self, a: usize, b: usize) {
        self.as_mut_slice().swap(a, b);
    }

    /// Removes and returns the element at `idx`, preserving the `pad` tail invariant.
    pub(crate) fn remove(&mut self, idx: usize, pad: T) -> T {
        match &mut self.storage {
            SmallAxisStorage::Inline { len, buf } => {
                let n = usize::from(*len);
                let value = buf[idx];
                buf.copy_within(idx + 1..n, idx);
                *len -= 1;
                buf[usize::from(*len)] = pad;
                value
            }
            SmallAxisStorage::Heap(vec) => vec.remove(idx),
        }
    }

    /// Inserts `value` at `idx`, spilling to heap if inline capacity is full.
    pub(crate) fn insert(&mut self, idx: usize, value: T) {
        match &mut self.storage {
            SmallAxisStorage::Inline { len, buf } if usize::from(*len) < INLINE_RANK => {
                let n = usize::from(*len);
                buf.copy_within(idx..n, idx + 1);
                buf[idx] = value;
                *len += 1;
            }
            SmallAxisStorage::Inline { len, buf } => {
                let n = usize::from(*len);
                let mut vec = Vec::with_capacity(n + 1);
                vec.extend_from_slice(&buf[..n]);
                vec.insert(idx, value);
                self.storage = SmallAxisStorage::Heap(vec);
            }
            SmallAxisStorage::Heap(vec) => vec.insert(idx, value),
        }
    }
}
