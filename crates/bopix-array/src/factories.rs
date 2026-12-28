//! Safe array constructors (`empty` is strictly zero-initialized to forbid uninit UB).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use bopix_dtype::{DType, OverflowPolicy, ScalarKind, ScalarValue, swap_element_bytes};
use bopix_error::ArrayError;
use bopix_mem::{MemoryGovernor, SharedBuffer};

use crate::broadcast::broadcast_arrays;
use crate::dims::checked_numel;
use crate::ndarray::NdArray;
use crate::span::compute_c_strides;
use crate::string_arena::StringArena;

/// Indexing convention for [`NdArray::meshgrid`].
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum MeshIndexing {
    /// Cartesian `(x, y)` indexing swapping the first two axes.
    Xy,
    /// Matrix `(i, j)` indexing preserving axis order.
    Ij,
}

impl NdArray {
    /// Creates a zero-initialized array (supports 0-D `[]`, empty `[0, n]`, structs, and strings).
    ///
    /// # Errors
    ///
    /// Propagates overflow, budget, or unsupported-dtype errors.
    pub fn zeros(
        shape: &[usize],
        dtype: DType,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let Some(item_size) = dtype.item_size() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "zeros",
                dtype: alloc::format!("{dtype}"),
            });
        };
        let numel = checked_numel(shape)?;
        let bytes = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let strides = compute_c_strides(shape, item_size)?;
        let raw = SharedBuffer::alloc_zeroed(bytes, gov)?;
        let arena = if matches!(dtype, DType::StringUtf8) {
            Some(StringArena::new(Arc::clone(gov)))
        } else {
            None
        };
        Self::from_parts(raw, 0, shape, &strides, dtype, true, arena, Arc::clone(gov))
    }

    /// Safe zero-initialized constructor matching `empty()` API without exposing uninit memory.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::zeros`] errors.
    #[inline]
    pub fn empty(
        shape: &[usize],
        dtype: DType,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        Self::zeros(shape, dtype, gov)
    }

    /// Creates an array filled with `value` encoded under `OverflowPolicy::Checked`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for non-scalar dtypes or out-of-range literals.
    pub fn full(
        shape: &[usize],
        value: ScalarValue,
        dtype: DType,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let DType::Scalar { kind, order } = dtype else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "full",
                dtype: alloc::format!("{dtype}"),
            });
        };
        let Some(item_size) = kind.byte_size() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "full",
                dtype: alloc::format!("{dtype}"),
            });
        };
        let mut elem = [0u8; 16];
        value.encode_le(kind, &mut elem[..item_size], OverflowPolicy::Checked)?;
        if !order.is_native() && !kind.is_endian_invariant() {
            swap_element_bytes(&mut elem[..item_size], &dtype);
        }
        let numel = checked_numel(shape)?;
        let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let strides = compute_c_strides(shape, item_size)?;
        let mut raw = SharedBuffer::alloc_zeroed(byte_len, gov)?;
        if numel > 0 {
            let mut lease = raw.try_begin_write_in_place("full")?;
            for chunk in lease.chunks_exact_mut(item_size) {
                chunk.copy_from_slice(&elem[..item_size]);
            }
        }
        Self::from_parts(raw, 0, shape, &strides, dtype, true, None, Arc::clone(gov))
    }

    /// Creates an array filled with `1`.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::full`] errors.
    #[inline]
    pub fn ones(
        shape: &[usize],
        dtype: DType,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let one = match dtype.scalar_kind() {
            ScalarKind::Bool => ScalarValue::Bool(true),
            ScalarKind::Complex64 | ScalarKind::Complex128 => ScalarValue::Complex(1.0, 0.0),
            _ => ScalarValue::Int(1),
        };
        Self::full(shape, one, dtype, gov)
    }

    /// Creates a 0-D scalar array.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::full`] errors.
    #[inline]
    pub fn scalar(
        value: ScalarValue,
        dtype: DType,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        Self::full(&[], value, dtype, gov)
    }

    /// Creates a dense native-endian array from any supported [`crate::ScalarElement`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidShape`] when slice length disagrees with `shape`.
    pub fn from_slice<T: crate::element::ScalarElement>(
        shape: &[usize],
        data: &[T],
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let numel = checked_numel(shape)?;
        if numel != data.len() {
            return Err(ArrayError::InvalidShape {
                reason: "slice length does not match product of shape",
            });
        }
        let dtype = T::dtype();
        let item_size = dtype.item_size().unwrap_or(1);
        let byte_len = MemoryGovernor::checked_byte_size(numel, item_size)?;
        let mut raw_bytes = Vec::with_capacity(byte_len);
        for &val in data {
            val.write_ne_bytes(&mut raw_bytes);
        }
        let strides = compute_c_strides(shape, item_size)?;
        Self::from_raw_bytes_checked(shape, &strides, 0, dtype, &raw_bytes, gov)
    }

    /// Creates a dense array from typed little-endian native `f64` values.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidShape`] when element count disagrees with `shape`.
    pub fn from_f64_slice(
        shape: &[usize],
        data: &[f64],
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let numel = checked_numel(shape)?;
        if numel != data.len() {
            return Err(ArrayError::InvalidShape {
                reason: "slice length does not match product of shape",
            });
        }
        let mut raw_bytes = Vec::with_capacity(numel * 8);
        for &v in data {
            raw_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let strides = compute_c_strides(shape, 8)?;
        Self::from_raw_bytes_checked(shape, &strides, 0, DType::F64, &raw_bytes, gov)
    }

    /// Creates a dense `i64` array from slice.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on shape mismatch or allocation failure.
    pub fn from_i64_slice(
        shape: &[usize],
        data: &[i64],
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let numel = checked_numel(shape)?;
        if numel != data.len() {
            return Err(ArrayError::InvalidShape {
                reason: "slice length does not match product of shape",
            });
        }
        let mut raw_bytes = Vec::with_capacity(numel * 8);
        for &v in data {
            raw_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let strides = compute_c_strides(shape, 8)?;
        Self::from_raw_bytes_checked(shape, &strides, 0, DType::I64, &raw_bytes, gov)
    }

    /// Creates a canonical `Bool` array from slice.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on shape mismatch or allocation failure.
    pub fn from_bool_slice(
        shape: &[usize],
        data: &[bool],
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let numel = checked_numel(shape)?;
        if numel != data.len() {
            return Err(ArrayError::InvalidShape {
                reason: "slice length does not match product of shape",
            });
        }
        let raw_bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
        let strides = compute_c_strides(shape, 1)?;
        Self::from_raw_bytes_checked(shape, &strides, 0, DType::BOOL, &raw_bytes, gov)
    }

    /// Creates a `StringUtf8` array interning strings into a fresh COW arena.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] on shape mismatch or allocation failure.
    pub fn from_str_slice(
        shape: &[usize],
        items: &[Option<&str>],
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let numel = checked_numel(shape)?;
        if numel != items.len() {
            return Err(ArrayError::InvalidShape {
                reason: "string slice length does not match product of shape",
            });
        }
        let mut arena = StringArena::new(Arc::clone(gov));
        let mut slots_bytes = Vec::with_capacity(numel * 16);
        for item in items {
            let slot = match item {
                None => bopix_dtype::StringSlot::null(),
                Some(s) => arena.intern(s)?,
            };
            slots_bytes.extend_from_slice(&slot.to_bytes());
        }
        let raw = SharedBuffer::from_bytes(&slots_bytes, gov)?;
        let strides = compute_c_strides(shape, 16)?;
        Self::from_parts(
            raw,
            0,
            shape,
            &strides,
            DType::StringUtf8,
            true,
            Some(arena),
            Arc::clone(gov),
        )
    }

    /// Generates half-open evenly stepped `f64` values `[start, stop)`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidRangeParams`] for non-finite inputs or `step == 0.0`.
    pub fn arange(
        start: f64,
        stop: f64,
        delta: f64,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        if !start.is_finite() || !stop.is_finite() || !delta.is_finite() || delta == 0.0 {
            return Err(ArrayError::InvalidRangeParams {
                reason: "start, stop, and step must be finite with step != 0",
            });
        }
        if (stop >= start && delta < 0.0) || (stop <= start && delta > 0.0) {
            return Self::zeros(&[0], DType::F64, gov);
        }
        let span = (stop - start) / delta;
        if !span.is_finite() {
            return Err(ArrayError::InvalidRangeParams {
                reason: "arange step span overflowed finite f64 range",
            });
        }
        if span <= 0.0 {
            return Self::zeros(&[0], DType::F64, gov);
        }
        let item_size = core::mem::size_of::<f64>();
        let max_count = bopix_mem::MAX_ALLOC_BYTES / item_size;
        #[allow(clippy::cast_precision_loss)]
        if span > (max_count as f64) {
            return Err(ArrayError::InvalidRangeParams {
                reason: "arange length exceeds maximum allocation size",
            });
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut count = span as usize;
        #[allow(clippy::cast_precision_loss)]
        if (count as f64) < span {
            count = count.checked_add(1).ok_or(ArrayError::InvalidRangeParams {
                reason: "arange length overflowed usize",
            })?;
        }
        if count > max_count {
            return Err(ArrayError::InvalidRangeParams {
                reason: "arange length exceeds maximum allocation size",
            });
        }
        let byte_len = MemoryGovernor::checked_byte_size(count, item_size)?;
        let mut raw = SharedBuffer::alloc_zeroed(byte_len, gov)?;
        if count > 0 {
            let mut lease = raw.try_begin_write_in_place("arange")?;
            for (i, chunk) in lease.chunks_exact_mut(item_size).enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let val = start + (i as f64) * delta;
                chunk.copy_from_slice(&val.to_ne_bytes());
            }
        }
        let strides = compute_c_strides(&[count], item_size)?;
        Self::from_parts(
            raw,
            0,
            &[count],
            &strides,
            DType::F64,
            true,
            None,
            Arc::clone(gov),
        )
    }

    /// Generates `num` evenly spaced `f64` values over `[start, stop]` (or `[start, stop)`).
    ///
    /// When `endpoint == true` and `num >= 2`, the final element is forced equal to `stop`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::InvalidRangeParams`] for non-finite endpoints.
    pub fn linspace(
        start: f64,
        stop: f64,
        num: usize,
        endpoint: bool,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        if !start.is_finite() || !stop.is_finite() {
            return Err(ArrayError::InvalidRangeParams {
                reason: "linspace endpoints must be finite",
            });
        }
        if num == 0 {
            return Self::zeros(&[0], DType::F64, gov);
        }
        if num == 1 {
            return Self::from_f64_slice(&[1], &[start], gov);
        }
        let denom = if endpoint { num - 1 } else { num };
        #[allow(clippy::cast_precision_loss)]
        let delta = (stop - start) / (denom as f64);
        let mut data = Vec::with_capacity(num);
        for i in 0..num {
            if endpoint && i == num - 1 {
                data.push(stop);
            } else {
                #[allow(clippy::cast_precision_loss)]
                data.push(start + (i as f64) * delta);
            }
        }
        Self::from_f64_slice(&[num], &data, gov)
    }

    /// Constructs a 2-D identity/shifted-diagonal matrix.
    ///
    /// # Errors
    ///
    /// Propagates allocation or dtype errors.
    pub fn eye(
        rows: usize,
        cols: usize,
        k: isize,
        dtype: DType,
        gov: &Arc<MemoryGovernor>,
    ) -> Result<Self, ArrayError> {
        let mut arr = Self::zeros(&[rows, cols], dtype, gov)?;
        let DType::Scalar { kind, order } = *arr.dtype() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "eye",
                dtype: alloc::format!("{}", arr.dtype()),
            });
        };
        let sz = arr.item_size();
        let mut one = [0u8; 16];
        let val = if matches!(kind, ScalarKind::Bool) {
            ScalarValue::Bool(true)
        } else {
            ScalarValue::Int(1)
        };
        val.encode_le(kind, &mut one[..sz], OverflowPolicy::Checked)?;
        if !order.is_native() && !kind.is_endian_invariant() {
            swap_element_bytes(&mut one[..sz], arr.dtype());
        }
        let stride0 = arr.strides()[0];
        let stride1 = arr.strides()[1];
        if rows > 0 && cols > 0 {
            let mut dst = arr.raw_buffer_mut().try_begin_write_in_place("eye")?;
            for r in 0..rows {
                let c_i = i128::try_from(r).unwrap_or(0) + (k as i128);
                if c_i >= 0 && c_i < i128::try_from(cols).unwrap_or(0) {
                    let c = usize::try_from(c_i).unwrap_or(0);
                    let off = crate::stepper::coord_byte_offset(0, &[r, c], &[stride0, stride1])?;
                    dst[off..off + sz].copy_from_slice(&one[..sz]);
                }
            }
        }
        Ok(arr)
    }

    /// Extracts a 2-D diagonal as a zero-copy strided view, or embeds a 1-D vector into 2-D.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if input rank is neither 1 nor 2.
    pub fn diag(&self, k: isize) -> Result<Self, ArrayError> {
        match self.ndim() {
            1 => {
                let n = self.shape()[0];
                let pad = k.unsigned_abs();
                let side = n.checked_add(pad).ok_or(ArrayError::InvalidShape {
                    reason: "diag matrix size overflow",
                })?;
                let mut out = Self::zeros(&[side, side], self.dtype().clone(), self.governor())?;
                if matches!(self.dtype(), DType::StringUtf8) {
                    let src_arena = self.string_arena().ok_or(ArrayError::InvalidShape {
                        reason: "StringUtf8 array missing StringArena",
                    })?;
                    for i in 0..n {
                        let (r, c) = if k >= 0 { (i, i + pad) } else { (i + pad, i) };
                        let elem = self.get_element_bytes(&[i])?;
                        let mut slot_bytes = [0u8; 16];
                        slot_bytes.copy_from_slice(&elem);
                        let slot = bopix_dtype::StringSlot::from_bytes(slot_bytes);
                        let new_slot = match src_arena.resolve_owned(&slot, i)? {
                            None => bopix_dtype::StringSlot::null(),
                            Some(text) => {
                                let dst_arena =
                                    out.string_arena_mut().ok_or(ArrayError::InvalidShape {
                                        reason: "StringUtf8 output array missing StringArena",
                                    })?;
                                dst_arena.intern(&text)?
                            }
                        };
                        out.set_element_bytes(&[r, c], &new_slot.to_bytes())?;
                    }
                } else if n > 0 {
                    let sz = self.item_size();
                    let src_base = self.byte_offset();
                    let src_stride = self.strides()[0];
                    let dst_s0 = out.strides()[0];
                    let dst_s1 = out.strides()[1];
                    let src = self.raw_buffer().try_begin_read()?;
                    let mut dst = out.raw_buffer_mut().try_begin_write_in_place("diag")?;
                    for i in 0..n {
                        let (r, c) = if k >= 0 { (i, i + pad) } else { (i + pad, i) };
                        let s_off =
                            crate::stepper::coord_byte_offset(src_base, &[i], &[src_stride])?;
                        let d_off =
                            crate::stepper::coord_byte_offset(0, &[r, c], &[dst_s0, dst_s1])?;
                        dst[d_off..d_off + sz].copy_from_slice(&src[s_off..s_off + sz]);
                    }
                }
                Ok(out)
            }
            2 => {
                let rows = self.shape()[0];
                let cols = self.shape()[1];
                let r_i = i128::try_from(rows).unwrap_or(0);
                let c_i = i128::try_from(cols).unwrap_or(0);
                let k_i = k as i128;
                let (start_r, start_c, len) = if k_i >= 0 {
                    let avail = (c_i - k_i).max(0);
                    let len = usize::try_from(r_i.min(avail)).unwrap_or(0);
                    (0usize, usize::try_from(k_i).unwrap_or(0).min(cols), len)
                } else {
                    let r_off = -k_i;
                    let avail = (r_i - r_off).max(0);
                    let len = usize::try_from(c_i.min(avail)).unwrap_or(0);
                    (usize::try_from(r_off).unwrap_or(0).min(rows), 0usize, len)
                };
                if len == 0 {
                    return self.view_with_layout(
                        self.raw_buffer().len(),
                        &[0],
                        &[self.item_size().try_into().unwrap_or(1)],
                        false,
                    );
                }
                let s0 = self.strides()[0];
                let s1 = self.strides()[1];
                let new_off = crate::stepper::coord_byte_offset(
                    self.byte_offset(),
                    &[start_r, start_c],
                    self.strides(),
                )?;
                let diag_stride = s0.checked_add(s1).ok_or(ArrayError::InvalidShape {
                    reason: "diag stride overflowed isize",
                })?;
                self.view_with_layout(new_off, &[len], &[diag_stride], self.flags().is_writable())
            }
            _ => Err(ArrayError::InvalidShape {
                reason: "diag requires a 1-D or 2-D array",
            }),
        }
    }

    /// Returns zero-copy broadcast coordinate grids from 1-D arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] if any input is not 1-D.
    pub fn meshgrid(arrays: &[&Self], indexing: MeshIndexing) -> Result<Vec<Self>, ArrayError> {
        if arrays.is_empty() {
            return Ok(Vec::new());
        }
        let ndim = arrays.len();
        let mut shaped = Vec::with_capacity(ndim);
        for (i, &arr) in arrays.iter().enumerate() {
            if arr.ndim() != 1 {
                return Err(ArrayError::InvalidShape {
                    reason: "meshgrid inputs must be 1-D",
                });
            }
            let mut new_shape = vec![1usize; ndim];
            new_shape[i] = arr.shape()[0];
            shaped.push(arr.reshape_copy_if_needed(&new_shape)?);
        }
        if matches!(indexing, MeshIndexing::Xy) && ndim >= 2 {
            let s0 = shaped[0].swapaxes(0, 1)?;
            let s1 = shaped[1].swapaxes(0, 1)?;
            shaped[0] = s0;
            shaped[1] = s1;
        }
        let refs: Vec<&Self> = shaped.iter().collect();
        broadcast_arrays(&refs)
    }

    fn reshape_copy_if_needed(&self, new_shape: &[usize]) -> Result<Self, ArrayError> {
        let signed: Vec<isize> = new_shape
            .iter()
            .map(|&d| isize::try_from(d).unwrap_or(isize::MAX))
            .collect();
        self.reshape(&signed)
    }
}
