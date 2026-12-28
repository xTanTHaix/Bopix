//! Zero-copy generalized chunk-coalescing reshape (`_attempt_nocopy_reshape`), `-1` inference,
//! `ravel`, `flatten`, `squeeze`, and `expand_dims`.

use alloc::vec;
use alloc::vec::Vec;

use bopix_error::ArrayError;

use crate::dims::normalize_axis;
use crate::ndarray::NdArray;
use crate::span::compute_c_strides;

impl NdArray {
    /// Reshapes `self` into `target_shape` (supporting at most one `-1` inferred axis), returning
    /// a zero-copy view whenever stride chunks coalesce cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::AmbiguousReshape`] or [`ArrayError::ReshapeSizeMismatch`].
    pub fn reshape(&self, target_shape: &[isize]) -> Result<Self, ArrayError> {
        let from_numel = self.numel()?;
        let new_shape = resolve_reshape_target(self.shape(), from_numel, target_shape)?;

        if from_numel == 0 {
            let empty_strides = compute_c_strides(&new_shape, self.item_size())?;
            return self.view_with_layout(
                self.byte_offset().min(self.raw_buffer().len()),
                &new_shape,
                &empty_strides,
                self.flags().is_writable(),
            );
        }

        if let Some(new_strides) = attempt_nocopy_reshape(self.shape(), self.strides(), &new_shape)
        {
            return self.view_with_layout(
                self.byte_offset(),
                &new_shape,
                &new_strides,
                self.flags().is_writable(),
            );
        }

        let contig = self.to_owned_contiguous()?;
        let c_strides = compute_c_strides(&new_shape, contig.item_size())?;
        contig.view_with_layout(0, &new_shape, &c_strides, true)
    }

    /// Flattens to 1-D, returning a zero-copy view if stride layout permits.
    ///
    /// # Errors
    ///
    /// Propagates reshape errors.
    #[inline]
    pub fn ravel(&self) -> Result<Self, ArrayError> {
        let n = isize::try_from(self.numel()?).map_err(|_| ArrayError::InvalidShape {
            reason: "numel exceeds isize::MAX",
        })?;
        self.reshape(&[n])
    }

    /// Flattens to a fresh contiguous 1-D copy (mutations never affect `self`).
    ///
    /// # Errors
    ///
    /// Propagates allocation or layout errors.
    pub fn flatten(&self) -> Result<Self, ArrayError> {
        let contig = self.to_owned_contiguous()?;
        let n = contig.numel()?;
        let c_strides = compute_c_strides(&[n], contig.item_size())?;
        contig.view_with_layout(0, &[n], &c_strides, true)
    }

    /// Removes size-1 axes (`axes == None` removes every size-1 axis), zero-copy.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidShape`] if a specified axis does not have size `1`.
    pub fn squeeze(&self, axes: Option<&[isize]>) -> Result<Self, ArrayError> {
        let mut drop_flags = vec![false; self.ndim()];
        match axes {
            None => {
                for (i, &d) in self.shape().iter().enumerate() {
                    if d == 1 {
                        drop_flags[i] = true;
                    }
                }
            }
            Some(list) => {
                for &ax in list {
                    let norm = normalize_axis(ax, self.ndim())?;
                    if drop_flags[norm] {
                        return Err(ArrayError::DuplicateAxis {
                            axis: norm,
                            ndim: self.ndim(),
                        });
                    }
                    if self.shape()[norm] != 1 {
                        return Err(ArrayError::InvalidShape {
                            reason: "cannot squeeze axis whose extent is not 1",
                        });
                    }
                    drop_flags[norm] = true;
                }
            }
        }
        let mut dims = Vec::new();
        let mut strides = Vec::new();
        for (i, &dropped) in drop_flags.iter().enumerate() {
            if !dropped {
                dims.push(self.shape()[i]);
                strides.push(self.strides()[i]);
            }
        }
        self.view_with_layout(
            self.byte_offset(),
            &dims,
            &strides,
            self.flags().is_writable(),
        )
    }

    /// Inserts a new size-1 axis at `axis` (`-(ndim+1)..=ndim`), zero-copy.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidAxis`] if out of range.
    pub fn expand_dims(&self, axis: isize) -> Result<Self, ArrayError> {
        let pos = normalize_axis(axis, self.ndim() + 1)?;
        let mut dims = self.shape().to_vec();
        let mut strides = self.strides().to_vec();
        dims.insert(pos, 1);
        strides.insert(pos, 0);
        self.view_with_layout(
            self.byte_offset(),
            &dims,
            &strides,
            self.flags().is_writable(),
        )
    }
}

fn resolve_reshape_target(
    from_shape: &[usize],
    from_numel: usize,
    target: &[isize],
) -> Result<Vec<usize>, ArrayError> {
    let mut infer_idx: Option<usize> = None;
    let mut known_prod = 1usize;
    let mut out = vec![0usize; target.len()];

    for (i, &dim) in target.iter().enumerate() {
        match dim.cmp(&-1) {
            core::cmp::Ordering::Equal => {
                if infer_idx.is_some() {
                    return Err(ArrayError::AmbiguousReshape {
                        reason: "only one -1 dimension is allowed",
                    });
                }
                infer_idx = Some(i);
            }
            core::cmp::Ordering::Less => {
                return Err(ArrayError::InvalidShape {
                    reason: "reshape dimensions must be >= -1",
                });
            }
            core::cmp::Ordering::Greater => {
                let d = usize::try_from(dim).map_err(|_| ArrayError::InvalidShape {
                    reason: "reshape dimension out of range",
                })?;
                out[i] = d;
                known_prod = known_prod.checked_mul(d).ok_or(ArrayError::InvalidShape {
                    reason: "reshape product overflowed usize",
                })?;
            }
        }
    }

    if let Some(pos) = infer_idx {
        if known_prod == 0 {
            if from_numel == 0 {
                return Err(ArrayError::AmbiguousReshape {
                    reason: "cannot infer -1 axis when known product is 0 and total elements is 0",
                });
            }
            return Err(ArrayError::ReshapeSizeMismatch {
                from_shape: from_shape.to_vec(),
                to_shape: target.to_vec(),
                from_numel,
            });
        }
        if from_numel % known_prod != 0 {
            return Err(ArrayError::ReshapeSizeMismatch {
                from_shape: from_shape.to_vec(),
                to_shape: target.to_vec(),
                from_numel,
            });
        }
        out[pos] = from_numel / known_prod;
    } else if known_prod != from_numel {
        return Err(ArrayError::ReshapeSizeMismatch {
            from_shape: from_shape.to_vec(),
            to_shape: target.to_vec(),
            from_numel,
        });
    }
    Ok(out)
}

/// Coalesces compatible adjacent non-1 source axes into contiguous chunks and subdivides them
/// greedily to match `new_shape` without copying backing memory.
fn attempt_nocopy_reshape(
    old_dims: &[usize],
    old_strides: &[isize],
    new_dims: &[usize],
) -> Option<Vec<isize>> {
    // Build coalesced (extent, element_step_stride) chunks ignoring size-1 axes.
    let mut chunks: Vec<(usize, isize)> = Vec::new();
    for (&d, &s) in old_dims.iter().zip(old_strides.iter()) {
        if d == 1 {
            continue;
        }
        if let Some(prev) = chunks.last_mut() {
            let expected_prev = s.checked_mul(isize::try_from(d).ok()?);
            if Some(prev.1) == expected_prev {
                prev.0 = prev.0.checked_mul(d)?;
                prev.1 = s;
                continue;
            }
        }
        chunks.push((d, s));
    }

    let mut new_strides = vec![0isize; new_dims.len()];
    let mut chunk_idx = 0usize;
    let mut rem_extent = chunks.first().map_or(1, |c| c.0);
    let mut rem_stride = chunks.first().map_or(0, |c| c.1);

    for (i, &nd) in new_dims.iter().enumerate() {
        if nd == 1 {
            new_strides[i] = 0;
            continue;
        }
        // Consume one axis at a time from the current coalesced chunk.
        if chunk_idx >= chunks.len() || nd == 0 || rem_extent % nd != 0 {
            return None;
        }
        rem_extent /= nd;
        new_strides[i] = rem_stride.checked_mul(isize::try_from(rem_extent).ok()?)?;
        if rem_extent == 1 {
            chunk_idx += 1;
            if let Some(&(e, s)) = chunks.get(chunk_idx) {
                rem_extent = e;
                rem_stride = s;
            }
        }
    }

    if chunk_idx != chunks.len() {
        return None;
    }
    Some(new_strides)
}
