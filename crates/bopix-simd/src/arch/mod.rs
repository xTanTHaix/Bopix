//! Multi-ISA SIMD slice dispatch.
//!
//! Safe slice kernels for elementwise arithmetic, canonical 8-lane sum
//! reduction, and vectorized `exp`/`sin`/`cos`/`log` fast paths. Each
//! function validates slice lengths first (`E0603`), then dispatches to
//! the best tier reported by [`crate::detect::effective_tier`] (runtime
//! CPUID under `std`, compile-time target features otherwise, scalar
//! under Miri). The AVX-512 module is compiled only under
//! `#[cfg(feature = "avx512")]` (default off; requires `rustc >= 1.89`).
//! All slice kernels accept arbitrary alignment (unaligned loads) and the
//! canonical sum is bit-identical across Scalar/SSE4.2/AVX2/AVX-512/NEON/
//! Wasm128 for finite inputs.

#![allow(unsafe_code)]

use bopix_error::SimdError;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::detect::{SimdTier, effective_tier};

/// NEON microkernels (AArch64).
#[cfg(target_arch = "aarch64")]
pub mod aarch64_neon;
/// Portable scalar reference kernels and the canonical reduction definition.
pub mod scalar;
/// WebAssembly SIMD128 microkernels (only with `+simd128`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm_simd128;
/// AVX2+FMA microkernels (x86_64).
#[cfg(target_arch = "x86_64")]
pub mod x86_avx2_fma;
/// AVX-512 microkernels (x86_64, opt-in `avx512` feature only).
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
pub mod x86_avx512;
/// F16C batch float conversion microkernels (x86 / x86_64).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod x86_f16c;
/// SSE4.2 microkernels (x86_64).
#[cfg(target_arch = "x86_64")]
pub mod x86_sse42;

pub use scalar::{BASE, CANON_LANES};

/// Validates binary slice lengths.
fn check_binary(op: &'static str, lhs: usize, rhs: usize, dst: usize) -> Result<(), SimdError> {
    if rhs != lhs {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: lhs,
            actual: rhs,
        });
    }
    if dst != lhs {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: lhs,
            actual: dst,
        });
    }
    Ok(())
}

/// Validates unary slice lengths.
fn check_unary(op: &'static str, src: usize, dst: usize) -> Result<(), SimdError> {
    if dst != src {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: src,
            actual: dst,
        });
    }
    Ok(())
}

/// Validates ternary slice lengths.
fn check_ternary(
    op: &'static str,
    first: usize,
    second: usize,
    third: usize,
    dst: usize,
) -> Result<(), SimdError> {
    check_binary(op, first, second, dst)?;
    if third != first {
        return Err(SimdError::InvalidBufferLength {
            op,
            expected: first,
            actual: third,
        });
    }
    Ok(())
}

/// Elementwise dispatch for `add_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("add_f32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::add_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::add_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::add_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::add_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::add_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::add_f32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `add_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("add_f64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::add_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::add_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::add_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::add_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::add_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::add_f64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `sub_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("sub_f32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sub_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sub_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sub_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sub_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sub_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::sub_f32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `sub_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("sub_f64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sub_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sub_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sub_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sub_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sub_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::sub_f64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `mul_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("mul_f32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::mul_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::mul_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::mul_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::mul_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::mul_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::mul_f32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `mul_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("mul_f64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::mul_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::mul_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::mul_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::mul_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::mul_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::mul_f64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `div_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("div_f32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::div_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::div_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::div_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::div_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::div_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::div_f32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `div_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("div_f64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::div_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::div_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::div_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::div_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::div_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::div_f64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `min_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("min_f32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::min_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::min_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::min_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::min_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::min_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::min_f32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `min_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("min_f64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::min_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::min_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::min_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::min_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::min_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::min_f64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `max_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_f32_slice(lhs: &[f32], rhs: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_binary("max_f32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::max_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::max_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::max_f32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::max_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::max_f32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::max_f32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `max_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_f64_slice(lhs: &[f64], rhs: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_binary("max_f64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::max_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::max_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::max_f64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::max_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::max_f64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::max_f64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `abs_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn abs_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("abs_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::abs_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::abs_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::abs_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::abs_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::abs_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::abs_f32_slice(src, dst)
}

/// Elementwise dispatch for `abs_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn abs_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("abs_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::abs_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::abs_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::abs_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::abs_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::abs_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::abs_f64_slice(src, dst)
}

/// Elementwise dispatch for `neg_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn neg_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("neg_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::neg_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::neg_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::neg_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::neg_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::neg_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::neg_f32_slice(src, dst)
}

/// Elementwise dispatch for `neg_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn neg_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("neg_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::neg_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::neg_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::neg_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::neg_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::neg_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::neg_f64_slice(src, dst)
}

/// Elementwise dispatch for `sqrt_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sqrt_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("sqrt_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sqrt_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sqrt_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sqrt_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sqrt_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sqrt_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::sqrt_f32_slice(src, dst)
}

/// Elementwise dispatch for `sqrt_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sqrt_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("sqrt_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sqrt_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sqrt_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sqrt_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sqrt_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sqrt_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::sqrt_f64_slice(src, dst)
}

/// Fused multiply-add `lhs * rhs + addend` dispatch for `fma_f32_slice`
/// (single rounding on every tier).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn fma_f32_slice(
    lhs: &[f32],
    rhs: &[f32],
    addend: &[f32],
    dst: &mut [f32],
) -> Result<(), SimdError> {
    check_ternary("fma_f32", lhs.len(), rhs.len(), addend.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::fma_f32_slice(lhs, rhs, addend, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::fma_f32_slice(lhs, rhs, addend, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::fma_f32_slice(lhs, rhs, addend, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::fma_f32_slice(lhs, rhs, addend, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::fma_f32_slice(lhs, rhs, addend, dst) };
            return Ok(());
        }
    }
    scalar::fma_f32_slice(lhs, rhs, addend, dst)
}

/// Fused multiply-add `lhs * rhs + addend` dispatch for `fma_f64_slice`
/// (single rounding on every tier).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn fma_f64_slice(
    lhs: &[f64],
    rhs: &[f64],
    addend: &[f64],
    dst: &mut [f64],
) -> Result<(), SimdError> {
    check_ternary("fma_f64", lhs.len(), rhs.len(), addend.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::fma_f64_slice(lhs, rhs, addend, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::fma_f64_slice(lhs, rhs, addend, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::fma_f64_slice(lhs, rhs, addend, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::fma_f64_slice(lhs, rhs, addend, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::fma_f64_slice(lhs, rhs, addend, dst) };
            return Ok(());
        }
    }
    scalar::fma_f64_slice(lhs, rhs, addend, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `exp_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn exp_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("exp_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::exp_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::exp_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::exp_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::exp_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::exp_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::exp_f32_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `exp_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn exp_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("exp_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::exp_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::exp_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::exp_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::exp_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::exp_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::exp_f64_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `sin_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sin_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("sin_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sin_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sin_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sin_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sin_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sin_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::sin_f32_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `sin_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sin_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("sin_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sin_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sin_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sin_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sin_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sin_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::sin_f64_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `cos_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn cos_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("cos_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::cos_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::cos_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::cos_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::cos_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::cos_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::cos_f32_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `cos_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn cos_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("cos_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::cos_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::cos_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::cos_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::cos_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::cos_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::cos_f64_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `log_f32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn log_f32_slice(src: &[f32], dst: &mut [f32]) -> Result<(), SimdError> {
    check_unary("log_f32", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::log_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::log_f32_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::log_f32_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::log_f32_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::log_f32_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::log_f32_slice(src, dst)
}

/// Vectorized fast path with accurate scalar fallback for out-of-domain lanes. Elementwise dispatch for `log_f64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn log_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    check_unary("log_f64", src.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::log_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::log_f64_slice(src, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::log_f64_slice(src, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::log_f64_slice(src, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::log_f64_slice(src, dst) };
            return Ok(());
        }
    }
    scalar::log_f64_slice(src, dst)
}

/// Elementwise dispatch for `add_i32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("add_i32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::add_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::add_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::add_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::add_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::add_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::add_i32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `sub_i32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("sub_i32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sub_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sub_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sub_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sub_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sub_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::sub_i32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `mul_i32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("mul_i32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::mul_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::mul_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::mul_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::mul_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::mul_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::mul_i32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `min_i32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("min_i32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::min_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::min_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::min_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::min_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::min_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::min_i32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `max_i32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    check_binary("max_i32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::max_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::max_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::max_i32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::max_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::max_i32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::max_i32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `add_i64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("add_i64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::add_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::add_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::add_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::add_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::add_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::add_i64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `sub_i64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("sub_i64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sub_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sub_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sub_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sub_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sub_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::sub_i64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `mul_i64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("mul_i64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::mul_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::mul_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::mul_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::mul_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::mul_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::mul_i64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `min_i64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("min_i64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::min_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::min_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::min_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::min_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::min_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::min_i64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `max_i64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    check_binary("max_i64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::max_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::max_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::max_i64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::max_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::max_i64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::max_i64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `add_u32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("add_u32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::add_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::add_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::add_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::add_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::add_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::add_u32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `sub_u32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("sub_u32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sub_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sub_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sub_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sub_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sub_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::sub_u32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `mul_u32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("mul_u32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::mul_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::mul_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::mul_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::mul_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::mul_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::mul_u32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `min_u32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("min_u32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::min_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::min_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::min_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::min_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::min_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::min_u32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `max_u32_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    check_binary("max_u32", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::max_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::max_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::max_u32_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::max_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::max_u32_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::max_u32_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `add_u64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn add_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("add_u64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::add_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::add_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::add_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::add_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::add_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::add_u64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `sub_u64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn sub_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("sub_u64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::sub_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::sub_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::sub_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::sub_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::sub_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::sub_u64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `mul_u64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn mul_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("mul_u64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::mul_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::mul_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::mul_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::mul_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::mul_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::mul_u64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `min_u64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn min_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("min_u64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::min_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::min_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::min_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::min_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::min_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::min_u64_slice(lhs, rhs, dst)
}

/// Elementwise dispatch for `max_u64_slice`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn max_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    check_binary("max_u64", lhs.len(), rhs.len(), dst.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx512::max_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Avx2Fma => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_avx2_fma::max_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            SimdTier::Sse42 => {
                // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
                unsafe { x86_sse42::max_u64_slice(lhs, rhs, dst) };
                return Ok(());
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { aarch64_neon::max_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: lengths validated above; `effective_tier()` guarantees the ISA features this kernel requires.
            unsafe { wasm_simd128::max_u64_slice(lhs, rhs, dst) };
            return Ok(());
        }
    }
    scalar::max_u64_slice(lhs, rhs, dst)
}

/// Integer division dispatch for `div_i32_slice`. Packed integer divide
/// does not exist on any supported ISA, so this always uses the scalar
/// kernel (zero divisor yields `0`, matching the reference guard).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_i32_slice(lhs: &[i32], rhs: &[i32], dst: &mut [i32]) -> Result<(), SimdError> {
    scalar::div_i32_slice(lhs, rhs, dst)
}

/// Integer division dispatch for `div_i64_slice`. Packed integer divide
/// does not exist on any supported ISA, so this always uses the scalar
/// kernel (zero divisor yields `0`, matching the reference guard).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_i64_slice(lhs: &[i64], rhs: &[i64], dst: &mut [i64]) -> Result<(), SimdError> {
    scalar::div_i64_slice(lhs, rhs, dst)
}

/// Integer division dispatch for `div_u32_slice`. Packed integer divide
/// does not exist on any supported ISA, so this always uses the scalar
/// kernel (zero divisor yields `0`, matching the reference guard).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_u32_slice(lhs: &[u32], rhs: &[u32], dst: &mut [u32]) -> Result<(), SimdError> {
    scalar::div_u32_slice(lhs, rhs, dst)
}

/// Integer division dispatch for `div_u64_slice`. Packed integer divide
/// does not exist on any supported ISA, so this always uses the scalar
/// kernel (zero divisor yields `0`, matching the reference guard).
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when the slice lengths differ.
pub fn div_u64_slice(lhs: &[u64], rhs: &[u64], dst: &mut [u64]) -> Result<(), SimdError> {
    scalar::div_u64_slice(lhs, rhs, dst)
}

/// Canonical 8-lane block dispatch for `f64` (at most [`BASE`] elements).
#[must_use]
fn sum_block_f64(src: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: `effective_tier()` guarantees AVX512F support; the
                // length precondition (`<= BASE`) is enforced by the caller.
                return unsafe { x86_avx512::sum_f64_block(src) };
            }
            SimdTier::Avx2Fma => {
                // SAFETY: `effective_tier()` guarantees AVX2+FMA support; the
                // length precondition (`<= BASE`) is enforced by the caller.
                return unsafe { x86_avx2_fma::sum_f64_block(src) };
            }
            SimdTier::Sse42 => {
                // SAFETY: `effective_tier()` guarantees SSE4.2 support; the
                // length precondition (`<= BASE`) is enforced by the caller.
                return unsafe { x86_sse42::sum_f64_block(src) };
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: NEON is the AArch64 baseline and the tier was verified;
            // the length precondition (`<= BASE`) is enforced by the caller.
            return unsafe { aarch64_neon::sum_f64_block(src) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: the `simd128` target feature is enabled for this build
            // and the tier was verified; the length precondition (`<= BASE`)
            // is enforced by the caller.
            return unsafe { wasm_simd128::sum_f64_block(src) };
        }
    }
    scalar::sum_f64_block(src)
}

/// Canonical 8-lane block dispatch for `f32` (at most [`BASE`] elements).
#[must_use]
fn sum_block_f32(src: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        match effective_tier() {
            #[cfg(feature = "avx512")]
            SimdTier::Avx512 => {
                // SAFETY: `effective_tier()` guarantees AVX-512 (f+dq+bw+vl+avx2)
                // support; the length precondition (`<= BASE`) is enforced by the caller.
                return unsafe { x86_avx512::sum_f32_block(src) };
            }
            SimdTier::Avx2Fma => {
                // SAFETY: `effective_tier()` guarantees AVX2+FMA support; the
                // length precondition (`<= BASE`) is enforced by the caller.
                return unsafe { x86_avx2_fma::sum_f32_block(src) };
            }
            SimdTier::Sse42 => {
                // SAFETY: `effective_tier()` guarantees SSE4.2 support; the
                // length precondition (`<= BASE`) is enforced by the caller.
                return unsafe { x86_sse42::sum_f32_block(src) };
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if matches!(effective_tier(), SimdTier::Neon) {
            // SAFETY: NEON is the AArch64 baseline and the tier was verified;
            // the length precondition (`<= BASE`) is enforced by the caller.
            return unsafe { aarch64_neon::sum_f32_block(src) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if matches!(effective_tier(), SimdTier::WasmSimd128) {
            // SAFETY: the `simd128` target feature is enabled for this build
            // and the tier was verified; the length precondition (`<= BASE`)
            // is enforced by the caller.
            return unsafe { wasm_simd128::sum_f32_block(src) };
        }
    }
    scalar::sum_f32_block(src)
}

/// Canonical deterministic sum of an `f32` slice: [`BASE`]-element blocks
/// with 8 lanes (`i & 7`) merged by the fixed binary tree, longer slices
/// split at `len / 2`. Bit-identical across all tiers for finite inputs;
/// an empty slice sums to `0.0`.
#[must_use]
pub fn sum_f32_canonical(src: &[f32]) -> f32 {
    if src.len() <= BASE {
        return sum_block_f32(src);
    }
    let mid = src.len() / 2;
    sum_f32_canonical(&src[..mid]) + sum_f32_canonical(&src[mid..])
}

/// Canonical deterministic sum of an `f64` slice; see [`sum_f32_canonical`].
#[must_use]
pub fn sum_f64_canonical(src: &[f64]) -> f64 {
    if src.len() <= BASE {
        return sum_block_f64(src);
    }
    let mid = src.len() / 2;
    sum_f64_canonical(&src[..mid]) + sum_f64_canonical(&src[mid..])
}
