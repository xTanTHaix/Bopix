//! Set operations (`unique`, `isin`, `intersect1d`) with deterministic total-order semantics
//! (`-0.0 == +0.0` numeric equality and all `NaN` values grouped at the end).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use bopix_dtype::{DType, ScalarKind};
use bopix_error::ArrayError;
use bopix_mem::{MemoryGovernor, SharedBuffer};

use crate::ndarray::{NdArray, decode_native_scalar};
use crate::span::compute_c_strides;

/// Return bundle produced by [`NdArray::unique`].
pub struct UniqueResult {
    /// Sorted unique 1-D values.
    pub values: NdArray,
    /// First-occurrence index in flattened input for each unique value (if requested).
    pub return_index: Option<NdArray>,
    /// Index into `values` reconstructing the flattened input (if requested).
    pub return_inverse: Option<NdArray>,
    /// Occurrence count of each unique value (if requested).
    pub return_counts: Option<NdArray>,
}

impl NdArray {
    /// Extracts sorted unique elements with optional index, inverse, and count outputs.
    ///
    /// Numeric equality treats `-0.0 == +0.0` and groups every `NaN` together at the tail.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for unsupported dtypes or allocation failure.
    pub fn unique(
        &self,
        want_index: bool,
        want_inverse: bool,
        want_counts: bool,
    ) -> Result<UniqueResult, ArrayError> {
        let (res, _) = self.unique_with_keys(want_index, want_inverse, want_counts, false)?;
        Ok(res)
    }

    #[allow(clippy::fn_params_excessive_bools)]
    fn unique_with_keys(
        &self,
        want_index: bool,
        want_inverse: bool,
        want_counts: bool,
        want_keys: bool,
    ) -> Result<(UniqueResult, Vec<SortKey>), ArrayError> {
        let numel = self.numel()?;
        let item_size = self.item_size();
        let flat = self.to_logical_bytes()?;
        let keys = extract_sort_keys(self.dtype(), &flat, numel, item_size, self.string_arena())?;

        // Sort indices stably so first-occurrence index is deterministic.
        let mut order: Vec<usize> = (0..numel).collect();
        order.sort_by(|&a, &b| cmp_keys(&keys[a], &keys[b]).then_with(|| a.cmp(&b)));

        let mut unique_src_idx = Vec::new();
        let mut counts = Vec::new();
        let mut inverse = vec![0i64; numel];

        for orig_idx in order {
            let is_new = unique_src_idx
                .last()
                .is_none_or(|&prev_i| cmp_keys(&keys[prev_i], &keys[orig_idx]) != Ordering::Equal);
            if is_new {
                unique_src_idx.push(orig_idx);
                counts.push(1i64);
            } else if let Some(last_c) = counts.last_mut() {
                *last_c += 1;
            }
            let u_pos = unique_src_idx.len() - 1;
            inverse[orig_idx] = i64::try_from(u_pos).unwrap_or(i64::MAX);
        }

        let u_len = unique_src_idx.len();
        let mut u_bytes = vec![0u8; u_len * item_size];
        for (dst_i, &src_i) in unique_src_idx.iter().enumerate() {
            u_bytes[dst_i * item_size..(dst_i + 1) * item_size]
                .copy_from_slice(&flat[src_i * item_size..(src_i + 1) * item_size]);
        }
        let u_buf = SharedBuffer::from_bytes(&u_bytes, self.governor())?;
        let u_strides = compute_c_strides(&[u_len], item_size)?;
        let values = Self::from_parts(
            u_buf,
            0,
            &[u_len],
            &u_strides,
            self.dtype().clone(),
            true,
            self.string_arena().cloned(),
            Arc::clone(self.governor()),
        )?;

        let return_index = if want_index {
            let idxs: Vec<i64> = unique_src_idx
                .iter()
                .map(|&i| i64::try_from(i).unwrap_or(i64::MAX))
                .collect();
            Some(Self::from_i64_slice(&[u_len], &idxs, self.governor())?)
        } else {
            None
        };
        let return_inverse = if want_inverse {
            Some(Self::from_i64_slice(&[numel], &inverse, self.governor())?)
        } else {
            None
        };
        let return_counts = if want_counts {
            Some(Self::from_i64_slice(&[u_len], &counts, self.governor())?)
        } else {
            None
        };
        let unique_keys = if want_keys {
            let mut slots: Vec<Option<SortKey>> = keys.into_iter().map(Some).collect();
            let mut out_keys = Vec::with_capacity(u_len);
            for &src_i in &unique_src_idx {
                if let Some(k) = slots[src_i].take() {
                    out_keys.push(k);
                }
            }
            out_keys
        } else {
            Vec::new()
        };

        Ok((
            UniqueResult {
                values,
                return_index,
                return_inverse,
                return_counts,
            },
            unique_keys,
        ))
    }

    /// Tests element-wise membership of `self` in `test_elements` (`Bool` array of `self.shape`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for incompatible/unsupported dtypes.
    pub fn isin(&self, test_elements: &Self) -> Result<Self, ArrayError> {
        if self.dtype() != test_elements.dtype() {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "isin (requires matching dtype)",
                dtype: alloc::format!("{} vs {}", self.dtype(), test_elements.dtype()),
            });
        }
        let (_, t_keys) = test_elements.unique_with_keys(false, false, false, true)?;
        let item_size = self.item_size();
        let s_len = self.numel()?;
        let s_bytes = self.to_logical_bytes()?;
        let s_keys = extract_sort_keys(
            self.dtype(),
            &s_bytes,
            s_len,
            item_size,
            self.string_arena(),
        )?;

        let mut flags = Vec::with_capacity(s_len);
        for key in &s_keys {
            let found = t_keys
                .binary_search_by(|probe| cmp_keys(probe, key))
                .is_ok();
            flags.push(found);
        }
        Self::from_bool_slice(self.shape(), &flags, self.governor())
    }

    /// Returns sorted unique values common to both arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for mismatched or unsupported dtypes.
    pub fn intersect1d(&self, other: &Self) -> Result<Self, ArrayError> {
        if self.dtype() != other.dtype() {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "intersect1d (requires matching dtype)",
                dtype: alloc::format!("{} vs {}", self.dtype(), other.dtype()),
            });
        }
        let (u1, k1) = self.unique_with_keys(false, false, false, true)?;
        let (_, k2) = other.unique_with_keys(false, false, false, true)?;
        let n1 = k1.len();
        let n2 = k2.len();
        let item_size = self.item_size();
        let b1 = u1.values.raw_buffer().try_begin_read()?;

        let mut out_bytes = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < n1 && j < n2 {
            match cmp_keys(&k1[i], &k2[j]) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    out_bytes.extend_from_slice(&b1[i * item_size..(i + 1) * item_size]);
                    i += 1;
                    j += 1;
                }
            }
        }
        drop(b1);
        let count = out_bytes.len() / item_size;
        let buf = SharedBuffer::from_bytes(&out_bytes, self.governor())?;
        let strides = compute_c_strides(&[count], item_size)?;
        let gov = Arc::clone(self.governor());
        let _ = MemoryGovernor::checked_byte_size(count, item_size)?;
        Self::from_parts(
            buf,
            0,
            &[count],
            &strides,
            self.dtype().clone(),
            true,
            u1.values.string_arena().cloned(),
            gov,
        )
    }
}

enum SortKey {
    Bool(bool),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
    Complex(f64, f64),
    Text(Option<alloc::string::String>),
}

fn extract_sort_keys(
    dtype: &DType,
    bytes: &[u8],
    numel: usize,
    item_size: usize,
    arena: Option<&crate::string_arena::StringArena>,
) -> Result<Vec<SortKey>, ArrayError> {
    let mut keys = Vec::with_capacity(numel);
    match dtype {
        DType::Scalar { kind, order } => {
            if matches!(kind, ScalarKind::IntervalF64 | ScalarKind::DoubleDouble128) {
                return Err(ArrayError::UnsupportedDTypeForOp {
                    op: "setops",
                    dtype: alloc::format!("{dtype}"),
                });
            }
            let mut tmp = [0u8; 16];
            for i in 0..numel {
                tmp[..item_size].copy_from_slice(&bytes[i * item_size..(i + 1) * item_size]);
                if !order.is_native() && !kind.is_endian_invariant() {
                    bopix_dtype::swap_element_bytes(&mut tmp[..item_size], dtype);
                }
                let s = decode_native_scalar(*kind, &tmp[..item_size])?;
                let key = match s {
                    bopix_dtype::ScalarValue::Bool(b) => SortKey::Bool(b),
                    bopix_dtype::ScalarValue::Int(v) => SortKey::Signed(v),
                    bopix_dtype::ScalarValue::UInt(v) => SortKey::Unsigned(v),
                    bopix_dtype::ScalarValue::Float(v) => SortKey::Float(v),
                    bopix_dtype::ScalarValue::Complex(r, im) => SortKey::Complex(r, im),
                };
                keys.push(key);
            }
        }
        DType::StringUtf8 => {
            let Some(ar) = arena else {
                return Err(ArrayError::InvalidShape {
                    reason: "StringUtf8 missing StringArena",
                });
            };
            for i in 0..numel {
                let mut sb = [0u8; 16];
                sb.copy_from_slice(&bytes[i * 16..(i + 1) * 16]);
                let slot = bopix_dtype::StringSlot::from_bytes(sb);
                keys.push(SortKey::Text(ar.resolve_owned(&slot, i)?));
            }
        }
        DType::Structured(_) => {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "setops",
                dtype: alloc::format!("{dtype}"),
            });
        }
    }
    Ok(keys)
}

fn cmp_f64_numeric(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            // Treat `-0.0` and `+0.0` as equal per NumPy set-op equality semantics.
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else {
                a.total_cmp(&b)
            }
        }
    }
}

fn cmp_keys(a: &SortKey, b: &SortKey) -> Ordering {
    match (a, b) {
        (SortKey::Bool(x), SortKey::Bool(y)) => x.cmp(y),
        (SortKey::Signed(x), SortKey::Signed(y)) => x.cmp(y),
        (SortKey::Unsigned(x), SortKey::Unsigned(y)) => x.cmp(y),
        (SortKey::Float(x), SortKey::Float(y)) => cmp_f64_numeric(*x, *y),
        (SortKey::Complex(r1, i1), SortKey::Complex(r2, i2)) => {
            cmp_f64_numeric(*r1, *r2).then_with(|| cmp_f64_numeric(*i1, *i2))
        }
        (SortKey::Text(x), SortKey::Text(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}
