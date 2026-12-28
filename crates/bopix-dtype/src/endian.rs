//! Endianness byte-swapping across scalars, complex pairs (lane-wise), and structured records.

use crate::dtype::DType;
use crate::scalar_kind::ScalarKind;

/// Swaps byte order of one encoded element slice in place.
///
/// Complex numbers swap each real/imaginary lane independently rather than reversing the whole
/// complex pair. Structured types recursively swap each field at its exact offset.
pub fn swap_element_bytes(bytes: &mut [u8], dtype: &DType) {
    match dtype {
        DType::StringUtf8 => {} // Always encoded as little-endian wire slot.
        DType::Scalar { kind, .. } => swap_scalar_bytes(bytes, *kind),
        DType::Structured(layout) => {
            for field in layout.fields() {
                let Some(size) = field.dtype.item_size() else {
                    continue;
                };
                if let Some(slice) = field
                    .offset
                    .checked_add(size)
                    .and_then(|end| bytes.get_mut(field.offset..end))
                {
                    swap_element_bytes(slice, &field.dtype);
                }
            }
        }
    }
}

/// Swaps byte order across a contiguous slice of encoded elements in place.
///
/// Dispatches once on `dtype` outside the element loop so LLVM can auto-vectorize contiguous
/// 2-, 4-, and 8-byte lane swaps. Trailing partial elements shorter than `dtype`'s item size are
/// left untouched to match [`swap_element_bytes`]. Complex, interval, and double-double scalars
/// swap each lane independently.
pub fn swap_slice_bytes(buf: &mut [u8], dtype: &DType) {
    match dtype {
        DType::StringUtf8 => {} // Always encoded as little-endian wire slot.
        DType::Scalar { kind, .. } => match kind {
            ScalarKind::Bool
            | ScalarKind::Int8
            | ScalarKind::UInt8
            | ScalarKind::Fp8E4M3Fn
            | ScalarKind::Fp8E5M2
            | ScalarKind::Int2
            | ScalarKind::Int4
            | ScalarKind::UInt4
            | ScalarKind::Structured
            | ScalarKind::StringUtf8 => {}
            ScalarKind::Int16 | ScalarKind::UInt16 | ScalarKind::Float16 | ScalarKind::BFloat16 => {
                swap_chunks_2(buf);
            }
            ScalarKind::Int32 | ScalarKind::UInt32 | ScalarKind::Float32 => {
                swap_chunks_4(buf);
            }
            ScalarKind::Int64 | ScalarKind::UInt64 | ScalarKind::Float64 => {
                swap_chunks_8(buf);
            }
            ScalarKind::Complex64 => {
                let usable = buf.len() - (buf.len() % 8);
                if let Some(full) = buf.get_mut(..usable) {
                    swap_chunks_4(full);
                }
            }
            ScalarKind::Complex128 | ScalarKind::IntervalF64 | ScalarKind::DoubleDouble128 => {
                let usable = buf.len() - (buf.len() % 16);
                if let Some(full) = buf.get_mut(..usable) {
                    swap_chunks_8(full);
                }
            }
        },
        DType::Structured(layout) => {
            let item_size = layout.item_size();
            if item_size > 0 {
                for record in buf.chunks_exact_mut(item_size) {
                    swap_element_bytes(record, dtype);
                }
            }
        }
    }
}

fn swap_chunks_2(buf: &mut [u8]) {
    for chunk in buf.chunks_exact_mut(2) {
        let [a, b] = chunk else {
            continue;
        };
        let [x, y] = u16::from_ne_bytes([*a, *b]).swap_bytes().to_ne_bytes();
        *a = x;
        *b = y;
    }
}

fn swap_chunks_4(buf: &mut [u8]) {
    for chunk in buf.chunks_exact_mut(4) {
        let [b0, b1, b2, b3] = chunk else {
            continue;
        };
        let [o0, o1, o2, o3] = u32::from_ne_bytes([*b0, *b1, *b2, *b3])
            .swap_bytes()
            .to_ne_bytes();
        *b0 = o0;
        *b1 = o1;
        *b2 = o2;
        *b3 = o3;
    }
}

fn swap_chunks_8(buf: &mut [u8]) {
    for chunk in buf.chunks_exact_mut(8) {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = chunk else {
            continue;
        };
        let [o0, o1, o2, o3, o4, o5, o6, o7] =
            u64::from_ne_bytes([*b0, *b1, *b2, *b3, *b4, *b5, *b6, *b7])
                .swap_bytes()
                .to_ne_bytes();
        *b0 = o0;
        *b1 = o1;
        *b2 = o2;
        *b3 = o3;
        *b4 = o4;
        *b5 = o5;
        *b6 = o6;
        *b7 = o7;
    }
}

fn swap_scalar_bytes(bytes: &mut [u8], kind: ScalarKind) {
    match kind {
        ScalarKind::Bool
        | ScalarKind::Int8
        | ScalarKind::UInt8
        | ScalarKind::Fp8E4M3Fn
        | ScalarKind::Fp8E5M2
        | ScalarKind::Int2
        | ScalarKind::Int4
        | ScalarKind::UInt4
        | ScalarKind::Structured
        | ScalarKind::StringUtf8 => {}
        ScalarKind::Int16 | ScalarKind::UInt16 | ScalarKind::Float16 | ScalarKind::BFloat16 => {
            if bytes.len() == 2 {
                bytes.reverse();
            }
        }
        ScalarKind::Int32 | ScalarKind::UInt32 | ScalarKind::Float32 => {
            if bytes.len() == 4 {
                bytes.reverse();
            }
        }
        ScalarKind::Int64 | ScalarKind::UInt64 | ScalarKind::Float64 => {
            if bytes.len() == 8 {
                bytes.reverse();
            }
        }
        ScalarKind::Complex64 => {
            if bytes.len() == 8 {
                let (re, im) = bytes.split_at_mut(4);
                re.reverse();
                im.reverse();
            }
        }
        ScalarKind::Complex128 | ScalarKind::IntervalF64 | ScalarKind::DoubleDouble128 => {
            if bytes.len() == 16 {
                let (first, second) = bytes.split_at_mut(8);
                first.reverse();
                second.reverse();
            }
        }
    }
}
