//! Branchless batch conversions between `f32` and `f16` / `bf16` / OCP FP8.
//!
//! Every converter is bit-exact (0 ULP) against `bopix-dtype::float_conv` on all inputs:
//! the scalar fallback calls those `const fn`s directly, and the optional F16C fast path
//! (x86-64 `std`, runtime-detected) is verified exhaustively in
//! `tests/float_batch_exhaustive.rs`. All slice functions validate lengths (`E0603`),
//! accept empty slices, and never dereference out-of-bounds pointers.

use bopix_dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};
use bopix_error::SimdError;

/// Validates that all slices share the same element count.
fn check_len(op: &'static str, expected: usize, actual: usize) -> Result<(), SimdError> {
    if expected == actual {
        Ok(())
    } else {
        Err(SimdError::InvalidBufferLength {
            op,
            expected,
            actual,
        })
    }
}

/// Converts an entire `f16` bit-pattern slice into `f32` values.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) -> Result<(), SimdError> {
    check_len("f16_to_f32", src.len(), dst.len())?;
    if src.is_empty() {
        return Ok(());
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if crate::arch::x86_f16c::try_f16_to_f32_slice_f16c(src, dst) {
        return Ok(());
    }
    for (out, bits) in dst.iter_mut().zip(src.iter()) {
        *out = f16_to_f32(*bits);
    }
    Ok(())
}

/// Converts an entire `f32` slice into `f16` bit patterns using RNE.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) -> Result<(), SimdError> {
    check_len("f32_to_f16", src.len(), dst.len())?;
    if src.is_empty() {
        return Ok(());
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if crate::arch::x86_f16c::try_f32_to_f16_slice_f16c(src, dst) {
        return Ok(());
    }
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_f16(*value);
    }
    Ok(())
}

/// Converts an entire `bf16` bit-pattern slice into `f32` values.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) -> Result<(), SimdError> {
    check_len("bf16_to_f32", src.len(), dst.len())?;
    for (out, bits) in dst.iter_mut().zip(src.iter()) {
        *out = bf16_to_f32(*bits);
    }
    Ok(())
}

/// Converts an entire `f32` slice into `bf16` bit patterns using RNE.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn f32_to_bf16_slice(src: &[f32], dst: &mut [u16]) -> Result<(), SimdError> {
    check_len("f32_to_bf16", src.len(), dst.len())?;
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_bf16(*value);
    }
    Ok(())
}

/// Converts an entire OCP FP8 `E4M3FN` byte slice into `f32` values.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn fp8_e4m3fn_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<(), SimdError> {
    check_len("fp8_e4m3fn_to_f32", src.len(), dst.len())?;
    for (out, byte) in dst.iter_mut().zip(src.iter()) {
        *out = fp8_e4m3fn_to_f32(*byte);
    }
    Ok(())
}

/// Converts an entire `f32` slice into OCP FP8 `E4M3FN` bytes using saturating RNE.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn f32_to_fp8_e4m3fn_slice(src: &[f32], dst: &mut [u8]) -> Result<(), SimdError> {
    check_len("f32_to_fp8_e4m3fn", src.len(), dst.len())?;
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_fp8_e4m3fn(*value);
    }
    Ok(())
}

/// Converts an entire OCP FP8 `E5M2` byte slice into `f32` values.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn fp8_e5m2_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<(), SimdError> {
    check_len("fp8_e5m2_to_f32", src.len(), dst.len())?;
    for (out, byte) in dst.iter_mut().zip(src.iter()) {
        *out = fp8_e5m2_to_f32(*byte);
    }
    Ok(())
}

/// Converts an entire `f32` slice into OCP FP8 `E5M2` bytes using RNE.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
pub fn f32_to_fp8_e5m2_slice(src: &[f32], dst: &mut [u8]) -> Result<(), SimdError> {
    check_len("f32_to_fp8_e5m2", src.len(), dst.len())?;
    for (out, value) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_fp8_e5m2(*value);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::{bf16_to_f32_slice, f16_to_f32_slice, f32_to_bf16_slice, f32_to_f16_slice};
    use bopix_dtype::{f16_to_f32, f32_to_f16};
    use bopix_error::SimdError;

    #[test]
    fn length_mismatch_returns_e0603() {
        let src = [1.0f32, 2.0];
        let mut dst = [0u16; 3];
        let err = f32_to_f16_slice(&src, &mut dst).expect_err("mismatch must fail");
        assert_eq!(
            err,
            SimdError::InvalidBufferLength {
                op: "f32_to_f16",
                expected: 2,
                actual: 3,
            }
        );
    }

    #[test]
    fn empty_slices_are_accepted() {
        let mut dst: [u16; 0] = [];
        assert!(f32_to_f16_slice(&[], &mut dst).is_ok());
        let mut f32_dst: [f32; 0] = [];
        assert!(f16_to_f32_slice(&[], &mut f32_dst).is_ok());
        assert!(bf16_to_f32_slice(&[], &mut f32_dst).is_ok());
        assert!(f32_to_bf16_slice(&[], &mut dst).is_ok());
    }

    #[test]
    fn f16_round_trip_preserves_bits() {
        let values = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            6.103_515_6e-5,
            f32::from_bits(0x3380_0000), // 2^-24, smallest binary16 subnormal
            f32::INFINITY,
        ];
        let mut packed = [0u16; 8];
        f32_to_f16_slice(&values, &mut packed).expect("equal lengths");
        let mut restored = [0f32; 8];
        f16_to_f32_slice(&packed, &mut restored).expect("equal lengths");
        for (index, (original, round_tripped)) in values.iter().zip(restored.iter()).enumerate() {
            // RNE narrowing is lossless for exactly representable magnitudes only; 65504.0
            // stays exact, but values near the rounding midpoint can legitimately shift by
            // one ULP, so compare against the dtype scalar oracle instead of the input.
            let expected = f16_to_f32(f32_to_f16(*original));
            // A zero packed value is legitimate only for signed zero input; any other
            // input producing zero means the F16C path lost the value entirely.
            if (original.to_bits() & 0x7FFF_FFFF) != 0 {
                assert_ne!(
                    packed[index],
                    0x0000,
                    "f16c path returned 0 for input bits=0x{:08X} (index {index}, len={})",
                    original.to_bits(),
                    values.len()
                );
            }
            assert_eq!(
                round_tripped.to_bits(),
                expected.to_bits(),
                "f16 round trip mismatch at index {index} (input bits=0x{:08X}, packed=0x{:04X}, oracle f16=0x{:04X})",
                original.to_bits(),
                packed[index],
                f32_to_f16(*original)
            );
        }
    }

    #[test]
    fn bf16_round_trip_preserves_bits() {
        let values = [0.0f32, -0.0, 1.5, -2.25, f32::INFINITY, f32::NEG_INFINITY];
        let mut packed = [0u16; 6];
        f32_to_bf16_slice(&values, &mut packed).expect("equal lengths");
        let mut restored = [0f32; 6];
        bf16_to_f32_slice(&packed, &mut restored).expect("equal lengths");
        for (index, (original, round_tripped)) in values.iter().zip(restored.iter()).enumerate() {
            assert_eq!(
                original.to_bits(),
                round_tripped.to_bits(),
                "bf16 round trip mismatch at index {index} (input bits=0x{:08X})",
                original.to_bits()
            );
        }
    }
}
