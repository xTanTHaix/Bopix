//! Right-aligned broadcasting rules and zero-copy `stride = 0` broadcast views.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use bopix_error::{ArrayError, BroadcastMismatch};

use crate::ndarray::NdArray;

/// Computes the broadcasted output shape of two shapes with rich diagnostic mismatch metadata.
///
/// # Errors
///
/// Returns [`ArrayError::BroadcastMismatch`] identifying the exact colliding axis.
pub fn broadcast_shapes(
    lhs: &[usize],
    rhs: &[usize],
    op: &'static str,
) -> Result<Vec<usize>, ArrayError> {
    let max_rank = lhs.len().max(rhs.len());
    let lhs_pad = max_rank - lhs.len();
    let rhs_pad = max_rank - rhs.len();
    let mut out = vec![0usize; max_rank];

    for col in (0..max_rank).rev() {
        let l = col.checked_sub(lhs_pad).map_or(1, |i| lhs[i]);
        let r = col.checked_sub(rhs_pad).map_or(1, |i| rhs[i]);
        if l == r {
            out[col] = l;
        } else if l == 1 {
            out[col] = r;
        } else if r == 1 {
            out[col] = l;
        } else {
            return Err(ArrayError::BroadcastMismatch(Box::new(BroadcastMismatch {
                op,
                lhs_shape: lhs.to_vec(),
                rhs_shape: rhs.to_vec(),
                mismatch_axis: col,
                lhs_dim: l,
                rhs_dim: r,
                hint: "Use `.reshape(...)` or `.slice(...)` to align this axis before broadcasting.",
            })));
        }
    }
    Ok(out)
}

impl NdArray {
    /// Returns a zero-copy read-only view broadcast to `target_shape` (`stride = 0` on expansions).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::BroadcastMismatch`] if `self` cannot broadcast to `target_shape`.
    pub fn broadcast_to(&self, target_shape: &[usize]) -> Result<Self, ArrayError> {
        let src_shape = self.shape();
        if target_shape.len() < src_shape.len() {
            return Err(ArrayError::BroadcastMismatch(Box::new(BroadcastMismatch {
                op: "broadcast_to",
                lhs_shape: src_shape.to_vec(),
                rhs_shape: target_shape.to_vec(),
                mismatch_axis: 0,
                lhs_dim: src_shape.first().copied().unwrap_or(1),
                rhs_dim: 1,
                hint: "Target rank must be greater than or equal to source rank.",
            })));
        }
        let pad = target_shape.len() - src_shape.len();
        let mut new_strides = vec![0isize; target_shape.len()];
        let mut expanded = false;

        for col in 0..target_shape.len() {
            let t = target_shape[col];
            if let Some(src_i) = col.checked_sub(pad) {
                let s = src_shape[src_i];
                if s == t {
                    new_strides[col] = self.strides()[src_i];
                } else if s == 1 {
                    new_strides[col] = 0;
                    if t > 1 {
                        expanded = true;
                    }
                } else {
                    return Err(ArrayError::BroadcastMismatch(Box::new(BroadcastMismatch {
                        op: "broadcast_to",
                        lhs_shape: src_shape.to_vec(),
                        rhs_shape: target_shape.to_vec(),
                        mismatch_axis: col,
                        lhs_dim: s,
                        rhs_dim: t,
                        hint: "Cannot broadcast a non-unit axis to a different extent.",
                    })));
                }
            } else {
                new_strides[col] = 0;
                if t > 1 {
                    expanded = true;
                }
            }
        }

        let writable = !expanded && self.flags().is_writable();
        self.view_with_layout(self.byte_offset(), target_shape, &new_strides, writable)
    }
}

/// Broadcasts all arrays to a common shape, returning zero-copy views.
///
/// # Errors
///
/// Returns [`ArrayError::EmptyInputList`] or [`ArrayError::BroadcastMismatch`].
pub fn broadcast_arrays(arrays: &[&NdArray]) -> Result<Vec<NdArray>, ArrayError> {
    if arrays.is_empty() {
        return Err(ArrayError::EmptyInputList {
            op: "broadcast_arrays",
        });
    }
    let mut target = arrays[0].shape().to_vec();
    for arr in &arrays[1..] {
        target = broadcast_shapes(&target, arr.shape(), "broadcast_arrays")?;
    }
    let mut out = Vec::with_capacity(arrays.len());
    for arr in arrays {
        out.push(arr.broadcast_to(&target)?);
    }
    Ok(out)
}
