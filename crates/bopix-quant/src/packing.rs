//! Overflow-safe LSB-first packing, unpacking, and canonical zero-tail padding validation.

use alloc::string::ToString;

use bopix_error::{DTypeError, QuantError};

use crate::scheme::QuantFormat;

/// Computes exact packed byte length using overflow-safe `div_ceil`.
#[inline]
#[must_use]
pub const fn packed_byte_len(numel: usize, format: QuantFormat) -> usize {
    numel.div_ceil(format.vals_per_byte())
}

/// Validates that `format` is a packed integer format before buffer length checks.
#[inline]
const fn ensure_integer_format(
    format: QuantFormat,
    reason: &'static str,
) -> Result<(), QuantError> {
    if matches!(format, QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2) {
        return Err(QuantError::UnsupportedScheme { reason });
    }
    Ok(())
}

/// Validates that every code falls strictly inside the representable range for `format`.
fn validate_codes_range(codes: &[i8], format: QuantFormat) -> Result<(), QuantError> {
    let (min, max, target) = match format {
        QuantFormat::Int2 => (-2i8, 1i8, "int2"),
        QuantFormat::Int4 => (-8i8, 7i8, "int4"),
        QuantFormat::UInt4 => (0i8, 15i8, "uint4"),
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
            return Err(QuantError::UnsupportedScheme {
                reason: "use quantize_f32 for FP8 byte formats instead of pack_codes",
            });
        }
    };
    for &val in codes {
        if val < min || val > max {
            return Err(QuantError::DType(DTypeError::ScalarOutOfRange {
                scalar: val.to_string(),
                target,
            }));
        }
    }
    Ok(())
}

/// Branchlessly sign-extends a 2-bit two's complement pattern (`0..=3`) to `[-2, 1]`.
#[inline]
pub(crate) const fn sext2(raw: u8) -> i8 {
    i8::from_ne_bytes([(raw & 0x03) ^ 0x02]).wrapping_sub(2)
}

/// Branchlessly sign-extends a 4-bit two's complement pattern (`0..=15`) to `[-8, 7]`.
#[inline]
pub(crate) const fn sext4(raw: u8) -> i8 {
    i8::from_ne_bytes([(raw & 0x0F) ^ 0x08]).wrapping_sub(8)
}

/// Encodes a validated integer quantized code into its raw unsigned LSB-first bit pattern.
#[inline]
pub(crate) const fn encode_subbyte_raw(code: i8, format: QuantFormat) -> u8 {
    match format {
        QuantFormat::Int2 => code.to_ne_bytes()[0] & 0x03,
        QuantFormat::Int4 | QuantFormat::UInt4 => code.to_ne_bytes()[0] & 0x0F,
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => code.to_ne_bytes()[0],
    }
}

/// Writes a raw unsigned bit pattern into a zero-initialized LSB-first packed slot at `index`.
///
/// Callers must guarantee `packed` starts zeroed and each `index` is written at most once.
#[inline]
pub(crate) fn write_subbyte_raw(packed: &mut [u8], index: usize, raw: u8, format: QuantFormat) {
    match format {
        QuantFormat::Int2 => {
            packed[index >> 2] |= (raw & 0x03) << ((index & 3) * 2);
        }
        QuantFormat::Int4 | QuantFormat::UInt4 => {
            packed[index >> 1] |= (raw & 0x0F) << ((index & 1) * 4);
        }
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
            packed[index] = raw;
        }
    }
}

/// Packs 4 `int2` codes (LSB-first) into 1 byte using carry-free SWAR multiplication.
#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn pack4_int2_u8(c0: i8, c1: i8, c2: i8, c3: i8) -> u8 {
    let x = u32::from_le_bytes([
        c0.to_ne_bytes()[0],
        c1.to_ne_bytes()[0],
        c2.to_ne_bytes()[0],
        c3.to_ne_bytes()[0],
    ]) & 0x0303_0303_u32;
    // Term (i, j) lands at bit 8*i + 24 - 6*j; for i,j in 0..4 all 2-bit windows are disjoint,
    // so byte 3 receives (c0) | (c1 << 2) | (c2 << 4) | (c3 << 6) with zero carries.
    (x.wrapping_mul(0x0104_1040_u32) >> 24) as u8
}

/// Packs 8 nibble codes (LSB-first) into 4 bytes inside a `u32` via pure SWAR shifts/masks.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
const fn pack8_nibbles_u32(c0: i8, c1: i8, c2: i8, c3: i8, c4: i8, c5: i8, c6: i8, c7: i8) -> u32 {
    let v = u64::from_le_bytes([
        c0.to_ne_bytes()[0],
        c1.to_ne_bytes()[0],
        c2.to_ne_bytes()[0],
        c3.to_ne_bytes()[0],
        c4.to_ne_bytes()[0],
        c5.to_ne_bytes()[0],
        c6.to_ne_bytes()[0],
        c7.to_ne_bytes()[0],
    ]);
    let even = v & 0x000F_000F_000F_000F_u64;
    let odd = (v & 0x0F00_0F00_0F00_0F00_u64) >> 4;
    let merged = even | odd;
    let pairs = (merged | (merged >> 8)) & 0x0000_FFFF_0000_FFFF_u64;
    (pairs | (pairs >> 16)) as u32
}

/// Unpacks 2 `int2`-packed bytes (8 codes) into 8 lane-aligned signed `i8` bytes inside a `u64`.
#[inline]
fn unpack8_int2_u64(packed_u16: u16) -> u64 {
    let v = u64::from(packed_u16);
    let s1 = (v | (v << 24)) & 0x0000_00FF_0000_00FF_u64;
    let raw8 = (s1 & 0x0000_0003_0000_0003_u64)
        | ((s1 & 0x0000_000C_0000_000C_u64) << 6)
        | ((s1 & 0x0000_0030_0000_0030_u64) << 12)
        | ((s1 & 0x0000_00C0_0000_00C0_u64) << 18);
    // Setting bit 7 in every lane prevents cross-lane borrow when subtracting bias 2.
    (raw8 ^ 0x8282_8282_8282_8282_u64).wrapping_sub(0x0202_0202_0202_0202_u64)
        ^ 0x8080_8080_8080_8080_u64
}

/// Unpacks 4 nibble-packed bytes (8 codes) into 8 lane-aligned `i8` bytes inside a `u64`.
#[inline]
fn unpack8_nibbles_u64<const SIGNED: bool>(packed_u32: u32) -> u64 {
    let v = u64::from(packed_u32);
    let spread1 = (v | (v << 16)) & 0x0000_FFFF_0000_FFFF_u64;
    let spread2 = (spread1 | (spread1 << 8)) & 0x00FF_00FF_00FF_00FF_u64;
    let lo = spread2 & 0x000F_000F_000F_000F_u64;
    let hi = (spread2 & 0x00F0_00F0_00F0_00F0_u64) << 4;
    let raw8 = lo | hi;
    if SIGNED {
        // Setting bit 7 in every lane prevents cross-lane borrow when subtracting bias 8.
        (raw8 ^ 0x8888_8888_8888_8888_u64).wrapping_sub(0x0808_0808_0808_0808_u64)
            ^ 0x8080_8080_8080_8080_u64
    } else {
        raw8
    }
}

#[inline]
fn write_i8_word(dst: &mut [i8], word: u64) {
    for (slot, byte) in dst.iter_mut().zip(word.to_le_bytes()) {
        *slot = i8::from_ne_bytes([byte]);
    }
}

fn pack_int2_bulk(codes: &[i8], out: &mut [u8]) {
    let mut src_chunks = codes.chunks_exact(32);
    let mut dst_chunks = out.chunks_exact_mut(8);
    for (src, dst) in src_chunks.by_ref().zip(dst_chunks.by_ref()) {
        if let &[
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
            c8,
            c9,
            c10,
            c11,
            c12,
            c13,
            c14,
            c15,
            c16,
            c17,
            c18,
            c19,
            c20,
            c21,
            c22,
            c23,
            c24,
            c25,
            c26,
            c27,
            c28,
            c29,
            c30,
            c31,
        ] = src
        {
            let word = u64::from_le_bytes([
                pack4_int2_u8(c0, c1, c2, c3),
                pack4_int2_u8(c4, c5, c6, c7),
                pack4_int2_u8(c8, c9, c10, c11),
                pack4_int2_u8(c12, c13, c14, c15),
                pack4_int2_u8(c16, c17, c18, c19),
                pack4_int2_u8(c20, c21, c22, c23),
                pack4_int2_u8(c24, c25, c26, c27),
                pack4_int2_u8(c28, c29, c30, c31),
            ]);
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
}

fn pack_nibbles_bulk(codes: &[i8], out: &mut [u8]) {
    let mut src_chunks = codes.chunks_exact(16);
    let mut dst_chunks = out.chunks_exact_mut(8);
    for (src, dst) in src_chunks.by_ref().zip(dst_chunks.by_ref()) {
        if let &[
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
            c8,
            c9,
            c10,
            c11,
            c12,
            c13,
            c14,
            c15,
        ] = src
        {
            let lo = pack8_nibbles_u32(c0, c1, c2, c3, c4, c5, c6, c7);
            let hi = pack8_nibbles_u32(c8, c9, c10, c11, c12, c13, c14, c15);
            let word = u64::from(lo) | (u64::from(hi) << 32);
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
}

fn unpack_int2_bulk(packed: &[u8], out: &mut [i8]) {
    let mut src_chunks = packed.chunks_exact(8);
    let mut dst_chunks = out.chunks_exact_mut(32);
    for (src, dst) in src_chunks.by_ref().zip(dst_chunks.by_ref()) {
        if let &[b0, b1, b2, b3, b4, b5, b6, b7] = src {
            let pairs = [
                u16::from_le_bytes([b0, b1]),
                u16::from_le_bytes([b2, b3]),
                u16::from_le_bytes([b4, b5]),
                u16::from_le_bytes([b6, b7]),
            ];
            for (out8, pair) in dst.chunks_exact_mut(8).zip(pairs) {
                write_i8_word(out8, unpack8_int2_u64(pair));
            }
        }
    }
}

fn unpack_nibbles_bulk<const SIGNED: bool>(packed: &[u8], out: &mut [i8]) {
    let mut src_chunks = packed.chunks_exact(8);
    let mut dst_chunks = out.chunks_exact_mut(16);
    for (src, dst) in src_chunks.by_ref().zip(dst_chunks.by_ref()) {
        if let &[b0, b1, b2, b3, b4, b5, b6, b7] = src {
            let quads = [
                u32::from_le_bytes([b0, b1, b2, b3]),
                u32::from_le_bytes([b4, b5, b6, b7]),
            ];
            for (out8, quad) in dst.chunks_exact_mut(8).zip(quads) {
                write_i8_word(out8, unpack8_nibbles_u64::<SIGNED>(quad));
            }
        }
    }
}

/// Packs integer quantized codes (`i8`) into `out` in canonical LSB-first order.
///
/// Any unused trailing slots in the final byte are guaranteed to be zeroed.
///
/// # Errors
///
/// Returns [`QuantError::UnsupportedScheme`] for FP8 formats, [`QuantError::PackedBufferTooSmall`]
/// when `out` cannot hold the packed output, or [`QuantError::DType`]
/// ([`DTypeError::ScalarOutOfRange`]) when any code falls outside the target format range.
pub fn pack_codes(codes: &[i8], format: QuantFormat, out: &mut [u8]) -> Result<(), QuantError> {
    ensure_integer_format(
        format,
        "use quantize_f32 for FP8 byte formats instead of pack_codes",
    )?;
    let expected = packed_byte_len(codes.len(), format);
    if out.len() < expected {
        return Err(QuantError::PackedBufferTooSmall {
            expected,
            actual: out.len(),
        });
    }
    // Validate the full input before mutating `out` so failures leave caller memory untouched.
    validate_codes_range(codes, format)?;

    match format {
        QuantFormat::Int2 => {
            let word_count = codes.len() / 32;
            let bulk_elems = word_count * 32;
            let bulk_bytes = word_count * 8;
            pack_int2_bulk(&codes[..bulk_elems], &mut out[..bulk_bytes]);
            for (offset, chunk) in codes[bulk_elems..].chunks(4).enumerate() {
                let mut packed = 0u8;
                for (slot, &val) in chunk.iter().enumerate() {
                    packed |= (val.to_ne_bytes()[0] & 0x03) << (slot * 2);
                }
                out[bulk_bytes + offset] = packed;
            }
        }
        QuantFormat::Int4 | QuantFormat::UInt4 => {
            let word_count = codes.len() / 16;
            let bulk_elems = word_count * 16;
            let bulk_bytes = word_count * 8;
            pack_nibbles_bulk(&codes[..bulk_elems], &mut out[..bulk_bytes]);
            for (offset, chunk) in codes[bulk_elems..].chunks(2).enumerate() {
                let lo = chunk[0].to_ne_bytes()[0] & 0x0F;
                let hi = chunk.get(1).map_or(0, |&v| v.to_ne_bytes()[0] & 0x0F);
                out[bulk_bytes + offset] = lo | (hi << 4);
            }
        }
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
            return Err(QuantError::UnsupportedScheme {
                reason: "use quantize_f32 for FP8 byte formats instead of pack_codes",
            });
        }
    }
    Ok(())
}

/// Unpacks `numel` integer quantized codes from LSB-first `packed` bytes into `out`.
///
/// # Errors
///
/// Returns [`QuantError::UnsupportedScheme`], [`QuantError::PackedBufferTooSmall`], or
/// [`QuantError::NonZeroTailPadding`].
pub fn unpack_codes(
    packed: &[u8],
    numel: usize,
    format: QuantFormat,
    out: &mut [i8],
) -> Result<(), QuantError> {
    ensure_integer_format(
        format,
        "use dequantize_f32 for FP8 byte formats instead of unpack_codes",
    )?;
    let expected = packed_byte_len(numel, format);
    if packed.len() < expected {
        return Err(QuantError::PackedBufferTooSmall {
            expected,
            actual: packed.len(),
        });
    }
    if out.len() < numel {
        return Err(QuantError::PackedBufferTooSmall {
            expected: numel,
            actual: out.len(),
        });
    }
    validate_tail_padding(&packed[..expected], numel, format)?;

    match format {
        QuantFormat::Int2 => {
            let word_count = numel / 32;
            let bulk_elems = word_count * 32;
            let bulk_bytes = word_count * 8;
            unpack_int2_bulk(&packed[..bulk_bytes], &mut out[..bulk_elems]);
            for (offset, dst) in out[bulk_elems..numel].iter_mut().enumerate() {
                let idx = bulk_elems + offset;
                let raw = (packed[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
                *dst = sext2(raw);
            }
        }
        QuantFormat::Int4 => {
            let word_count = numel / 16;
            let bulk_elems = word_count * 16;
            let bulk_bytes = word_count * 8;
            unpack_nibbles_bulk::<true>(&packed[..bulk_bytes], &mut out[..bulk_elems]);
            for (offset, dst) in out[bulk_elems..numel].iter_mut().enumerate() {
                let idx = bulk_elems + offset;
                let raw = (packed[idx >> 1] >> ((idx & 1) * 4)) & 0x0F;
                *dst = sext4(raw);
            }
        }
        QuantFormat::UInt4 => {
            let word_count = numel / 16;
            let bulk_elems = word_count * 16;
            let bulk_bytes = word_count * 8;
            unpack_nibbles_bulk::<false>(&packed[..bulk_bytes], &mut out[..bulk_elems]);
            for (offset, dst) in out[bulk_elems..numel].iter_mut().enumerate() {
                let idx = bulk_elems + offset;
                let raw = (packed[idx >> 1] >> ((idx & 1) * 4)) & 0x0F;
                *dst = i8::from_ne_bytes([raw]);
            }
        }
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
            return Err(QuantError::UnsupportedScheme {
                reason: "use dequantize_f32 for FP8 byte formats instead of unpack_codes",
            });
        }
    }
    Ok(())
}

/// Ensures unused trailing sub-byte padding bits in the final packed byte are strictly zero.
///
/// # Errors
///
/// Returns [`QuantError::NonZeroTailPadding`] if stray bits are set.
pub fn validate_tail_padding(
    packed: &[u8],
    numel: usize,
    format: QuantFormat,
) -> Result<(), QuantError> {
    let vpb = format.vals_per_byte();
    if vpb == 1 || numel == 0 {
        return Ok(());
    }
    let expected = packed_byte_len(numel, format);
    if packed.len() < expected {
        return Err(QuantError::PackedBufferTooSmall {
            expected,
            actual: packed.len(),
        });
    }
    let rem = numel % vpb;
    if rem == 0 {
        return Ok(());
    }
    let bits_used = rem * (8 / vpb);
    let mask = !((1u8 << bits_used) - 1);
    let last_idx = expected - 1;
    let last = packed[last_idx];
    if (last & mask) != 0 {
        return Err(QuantError::NonZeroTailPadding {
            byte_index: last_idx,
            byte_value: last,
        });
    }
    Ok(())
}
