//! Bitwise operations (`packbits`, `unpackbits`, logical bitwise, and deterministic shifts).

use alloc::sync::Arc;
use alloc::vec;

use bopix_dtype::{DType, ScalarKind};
use bopix_error::ArrayError;
use bopix_mem::SharedBuffer;

use crate::broadcast::broadcast_shapes;
use crate::dims::normalize_axis;
use crate::ndarray::NdArray;
use crate::span::compute_c_strides;
use crate::stepper::coord_byte_offset;

/// Bit ordering inside each packed `u8` byte.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum BitOrder {
    /// Most-significant bit first (`NumPy` default).
    Big,
    /// Least-significant bit first.
    Little,
}

impl NdArray {
    /// Packs `Bool`/`UInt8` elements (`!= 0` -> bit `1`) into `UInt8` bytes along `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for unsupported dtype or invalid axis.
    pub fn packbits(&self, axis: Option<isize>, bitorder: BitOrder) -> Result<Self, ArrayError> {
        if !matches!(
            self.dtype(),
            DType::Scalar {
                kind: ScalarKind::Bool | ScalarKind::UInt8,
                ..
            }
        ) {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "packbits",
                dtype: alloc::format!("{}", self.dtype()),
            });
        }
        let target = match axis {
            None => self.flatten()?,
            Some(_) => self.clone(),
        };
        let ax = match axis {
            None => 0usize,
            Some(a) => normalize_axis(a, target.ndim())?,
        };
        let dim = target.shape()[ax];
        let packed_len = dim.div_ceil(8);
        let mut dst_shape = target.shape().to_vec();
        dst_shape[ax] = packed_len;
        let dst_numel: usize = dst_shape.iter().product();
        let dst_strides = compute_c_strides(&dst_shape, 1)?;
        let mut out_buf = SharedBuffer::alloc_zeroed(dst_numel, self.governor())?;

        if dst_numel > 0 && dim > 0 {
            let src_r = target.raw_buffer().try_begin_read()?;
            let mut out_w = out_buf.try_begin_write_in_place("packbits")?;
            let mut dst_c = vec![0usize; dst_shape.len()];
            let mut src_c = vec![0usize; dst_shape.len()];
            loop {
                let mut byte = 0u8;
                src_c.copy_from_slice(&dst_c);
                let base_i = dst_c[ax] * 8;
                for bit in 0..8usize {
                    let pos = base_i + bit;
                    if pos >= dim {
                        break;
                    }
                    src_c[ax] = pos;
                    let off = coord_byte_offset(target.byte_offset(), &src_c, target.strides())?;
                    if src_r[off] != 0 {
                        let shift = match bitorder {
                            BitOrder::Big => 7 - bit,
                            BitOrder::Little => bit,
                        };
                        byte |= 1u8 << shift;
                    }
                }
                let d_off = coord_byte_offset(0, &dst_c, &dst_strides)?;
                out_w[d_off] = byte;
                if !crate::stepper::advance_coords(&mut dst_c, &dst_shape) {
                    break;
                }
            }
        }
        Self::from_parts(
            out_buf,
            0,
            &dst_shape,
            &dst_strides,
            DType::U8,
            true,
            None,
            Arc::clone(self.governor()),
        )
    }

    /// Unpacks bits from a `UInt8` array into `0`/`1` `UInt8` elements along `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for non-`UInt8` dtype or invalid axis.
    pub fn unpackbits(
        &self,
        axis: Option<isize>,
        count: Option<usize>,
        bitorder: BitOrder,
    ) -> Result<Self, ArrayError> {
        if !matches!(
            self.dtype(),
            DType::Scalar {
                kind: ScalarKind::UInt8,
                ..
            }
        ) {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "unpackbits",
                dtype: alloc::format!("{}", self.dtype()),
            });
        }
        let target = match axis {
            None => self.flatten()?,
            Some(_) => self.clone(),
        };
        let ax = match axis {
            None => 0usize,
            Some(a) => normalize_axis(a, target.ndim())?,
        };
        let max_bits = target.shape()[ax]
            .checked_mul(8)
            .ok_or(ArrayError::InvalidShape {
                reason: "unpackbits length overflow",
            })?;
        let out_bits = count.map_or(max_bits, |c| c.min(max_bits));
        let mut dst_shape = target.shape().to_vec();
        dst_shape[ax] = out_bits;
        let src_r = target.raw_buffer().try_begin_read()?;
        let mut src_c = vec![0usize; dst_shape.len()];
        let out_bytes = target.copy_with_coords(&dst_shape, |dst_c, out| {
            src_c.copy_from_slice(dst_c);
            let b_idx = dst_c[ax] / 8;
            let bit = dst_c[ax] % 8;
            src_c[ax] = b_idx;
            let off = coord_byte_offset(target.byte_offset(), &src_c, target.strides())?;
            let shift = match bitorder {
                BitOrder::Big => 7 - bit,
                BitOrder::Little => bit,
            };
            out[0] = (src_r[off] >> shift) & 1;
            Ok(())
        })?;
        Ok(out_bytes)
    }

    /// Elementwise bitwise AND across broadcasted integer/bool arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for dtype or broadcast mismatch.
    pub fn bit_and(&self, rhs: &Self) -> Result<Self, ArrayError> {
        self.binary_int_op(rhs, "bit_and", |a, b| a & b)
    }

    /// Elementwise bitwise OR across broadcasted integer/bool arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for dtype or broadcast mismatch.
    pub fn bit_or(&self, rhs: &Self) -> Result<Self, ArrayError> {
        self.binary_int_op(rhs, "bit_or", |a, b| a | b)
    }

    /// Elementwise bitwise XOR across broadcasted integer/bool arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for dtype or broadcast mismatch.
    pub fn bit_xor(&self, rhs: &Self) -> Result<Self, ArrayError> {
        self.binary_int_op(rhs, "bit_xor", |a, b| a ^ b)
    }

    /// Elementwise bitwise NOT (logical inversion for `Bool`).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for non-integer dtypes.
    pub fn bit_not(&self) -> Result<Self, ArrayError> {
        let DType::Scalar { kind, .. } = self.dtype() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "bit_not",
                dtype: alloc::format!("{}", self.dtype()),
            });
        };
        let bytes = self.to_logical_bytes()?;
        let mut out = bytes;
        match kind {
            ScalarKind::Bool => {
                for b in &mut out {
                    *b = u8::from(*b == 0);
                }
            }
            ScalarKind::Int8
            | ScalarKind::Int16
            | ScalarKind::Int32
            | ScalarKind::Int64
            | ScalarKind::UInt8
            | ScalarKind::UInt16
            | ScalarKind::UInt32
            | ScalarKind::UInt64 => {
                for b in &mut out {
                    *b = !*b;
                }
            }
            _ => {
                return Err(ArrayError::UnsupportedDTypeForOp {
                    op: "bit_not",
                    dtype: alloc::format!("{}", self.dtype()),
                });
            }
        }
        let buf = SharedBuffer::from_bytes(&out, self.governor())?;
        let strides = compute_c_strides(self.shape(), self.item_size())?;
        Self::from_parts(
            buf,
            0,
            self.shape(),
            &strides,
            self.dtype().clone(),
            true,
            None,
            Arc::clone(self.governor()),
        )
    }

    /// Deterministic left bit shift (`shift >= bit_width` produces `0`, never wraps mod width).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for unsupported dtype.
    pub fn shl(&self, shift: u32) -> Result<Self, ArrayError> {
        self.unary_shift(shift, true)
    }

    /// Deterministic right bit shift (arithmetic sign-fill for signed, `0`-fill for unsigned).
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] for unsupported dtype.
    pub fn shr(&self, shift: u32) -> Result<Self, ArrayError> {
        self.unary_shift(shift, false)
    }

    fn binary_int_op(
        &self,
        rhs: &Self,
        op: &'static str,
        func: fn(u8, u8) -> u8,
    ) -> Result<Self, ArrayError> {
        if self.dtype() != rhs.dtype() {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op,
                dtype: alloc::format!("{} vs {}", self.dtype(), rhs.dtype()),
            });
        }
        if !matches!(
            self.dtype().scalar_kind(),
            ScalarKind::Bool
                | ScalarKind::Int8
                | ScalarKind::Int16
                | ScalarKind::Int32
                | ScalarKind::Int64
                | ScalarKind::UInt8
                | ScalarKind::UInt16
                | ScalarKind::UInt32
                | ScalarKind::UInt64
        ) {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op,
                dtype: alloc::format!("{}", self.dtype()),
            });
        }
        let out_shape = broadcast_shapes(self.shape(), rhs.shape(), op)?;
        let lv = self.broadcast_to(&out_shape)?;
        let rv = rhs.broadcast_to(&out_shape)?;
        let mut lb = lv.to_logical_bytes()?;
        let rb = rv.to_logical_bytes()?;
        for (a, &b) in lb.iter_mut().zip(rb.iter()) {
            *a = func(*a, b);
        }
        let buf = SharedBuffer::from_bytes(&lb, self.governor())?;
        let strides = compute_c_strides(&out_shape, self.item_size())?;
        Self::from_parts(
            buf,
            0,
            &out_shape,
            &strides,
            self.dtype().clone(),
            true,
            None,
            Arc::clone(self.governor()),
        )
    }

    fn unary_shift(&self, shift: u32, left: bool) -> Result<Self, ArrayError> {
        let DType::Scalar { kind, order } = self.dtype() else {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "shift",
                dtype: alloc::format!("{}", self.dtype()),
            });
        };
        let is_signed = matches!(
            kind,
            ScalarKind::Int8 | ScalarKind::Int16 | ScalarKind::Int32 | ScalarKind::Int64
        );
        let is_unsigned = matches!(
            kind,
            ScalarKind::UInt8 | ScalarKind::UInt16 | ScalarKind::UInt32 | ScalarKind::UInt64
        );
        if !is_signed && !is_unsigned {
            return Err(ArrayError::UnsupportedDTypeForOp {
                op: "shift",
                dtype: alloc::format!("{}", self.dtype()),
            });
        }
        let item_size = self.item_size();
        let mut bytes = self.to_logical_bytes()?;
        for chunk in bytes.chunks_exact_mut(item_size) {
            if !order.is_native() {
                bopix_dtype::swap_element_bytes(chunk, self.dtype());
            }
            apply_shift_le(chunk, *kind, shift, left);
            if !order.is_native() {
                bopix_dtype::swap_element_bytes(chunk, self.dtype());
            }
        }
        let buf = SharedBuffer::from_bytes(&bytes, self.governor())?;
        let strides = compute_c_strides(self.shape(), item_size)?;
        Self::from_parts(
            buf,
            0,
            self.shape(),
            &strides,
            self.dtype().clone(),
            true,
            None,
            Arc::clone(self.governor()),
        )
    }
}

fn apply_shift_le(chunk: &mut [u8], kind: ScalarKind, shift: u32, left: bool) {
    match kind {
        ScalarKind::UInt8 => {
            chunk[0] = shift_u64(u64::from(chunk[0]), 8, shift, left).to_le_bytes()[0];
        }
        ScalarKind::UInt16 => {
            let v = u16::from_le_bytes([chunk[0], chunk[1]]);
            let r = shift_u64(u64::from(v), 16, shift, left).to_le_bytes();
            chunk.copy_from_slice(&r[..2]);
        }
        ScalarKind::UInt32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(chunk);
            let r = shift_u64(u64::from(u32::from_le_bytes(b)), 32, shift, left).to_le_bytes();
            chunk.copy_from_slice(&r[..4]);
        }
        ScalarKind::UInt64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(chunk);
            let r = shift_u64(u64::from_le_bytes(b), 64, shift, left).to_le_bytes();
            chunk.copy_from_slice(&r);
        }
        ScalarKind::Int8 => {
            let v = i8::from_le_bytes([chunk[0]]);
            chunk[0] = shift_i64(i64::from(v), 8, shift, left).to_le_bytes()[0];
        }
        ScalarKind::Int16 => {
            let v = i16::from_le_bytes([chunk[0], chunk[1]]);
            let r = shift_i64(i64::from(v), 16, shift, left).to_le_bytes();
            chunk.copy_from_slice(&r[..2]);
        }
        ScalarKind::Int32 => {
            let mut b = [0u8; 4];
            b.copy_from_slice(chunk);
            let r = shift_i64(i64::from(i32::from_le_bytes(b)), 32, shift, left).to_le_bytes();
            chunk.copy_from_slice(&r[..4]);
        }
        ScalarKind::Int64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(chunk);
            let r = shift_i64(i64::from_le_bytes(b), 64, shift, left).to_le_bytes();
            chunk.copy_from_slice(&r);
        }
        _ => {}
    }
}

#[inline]
const fn shift_u64(val: u64, bits: u32, shift: u32, left: bool) -> u64 {
    if shift >= bits {
        0
    } else if left {
        val << shift
    } else {
        val >> shift
    }
}

#[inline]
const fn shift_i64(val: i64, bits: u32, shift: u32, left: bool) -> i64 {
    if shift >= bits {
        if left {
            0
        } else if val < 0 {
            -1
        } else {
            0
        }
    } else if left {
        val << shift
    } else {
        val >> shift
    }
}
