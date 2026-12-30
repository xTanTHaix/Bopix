#![cfg(any(target_arch = "x86", target_arch = "x86_64"))]
//! x86 F16C batch conversion microkernels (4x`f32` <-> 4xIEEE binary16 per vector).
//!
//! Uses `VCVTPS2PH` (RNE, `imm8 = 0`) and `VCVTPH2PS` on 4-lane chunks with
//! unaligned 64-bit half-float loads/stores (`_mm_loadl_epi64` / `_mm_storel_epi64`),
//! which work identically on both 32-bit `x86` and `x86_64`. Any NaN lane is
//! canonicalized through [`bopix_dtype::f32_to_f16`] /
//! [`bopix_dtype::f16_to_f32`] so output bits match the scalar
//! reference exactly across all quiet and signaling NaN encodings.

#![allow(clippy::cast_ptr_alignment)]
// Intrinsics became safe inside matching `#[target_feature]` functions on newer
// rustc releases; keep explicit `unsafe` blocks for MSRV 1.85 compatibility.
#![allow(unused_unsafe)]

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    __m128i, _mm_cmpunord_ps, _mm_cvtph_ps, _mm_cvtps_ph, _mm_loadl_epi64, _mm_loadu_ps,
    _mm_movemask_ps, _mm_storel_epi64, _mm_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_cmpunord_ps, _mm_cvtph_ps, _mm_cvtps_ph, _mm_loadl_epi64, _mm_loadu_ps,
    _mm_movemask_ps, _mm_storel_epi64, _mm_storeu_ps,
};

use bopix_dtype::{f16_to_f32, f32_to_f16};

/// Returns `true` when F16C is statically enabled for this x86/x86-64 target build.
#[cfg(all(not(miri), target_feature = "f16c"))]
#[inline]
#[must_use]
const fn f16c_available() -> bool {
    true
}

/// Returns `true` when the x86/x86-64 F16C hardware path is detected at runtime.
#[cfg(all(feature = "std", not(miri), not(target_feature = "f16c")))]
#[inline]
#[must_use]
fn f16c_available() -> bool {
    std::is_x86_feature_detected!("f16c")
}

/// Returns `false` under Miri or `no_std` builds without compile-time `target_feature = "f16c"`.
#[cfg(any(miri, all(not(feature = "std"), not(target_feature = "f16c"))))]
#[inline]
#[must_use]
const fn f16c_available() -> bool {
    false
}

/// Runs the F16C `f32 -> f16` batch converter when F16C is available on this CPU/build.
///
/// Returns `true` if the conversion completed on the F16C fast path, or `false`
/// when the caller should run the portable scalar fallback.
#[inline]
pub fn try_f32_to_f16_slice_f16c(src: &[f32], dst: &mut [u16]) -> bool {
    if !f16c_available() {
        return false;
    }
    // SAFETY: `f16c_available()` verified CPU/build F16C support; both functions
    // bound iteration by `src.len().min(dst.len())`.
    unsafe {
        f32_to_f16_slice_f16c(src, dst);
    }
    true
}

/// Runs the F16C `f16 -> f32` batch converter when F16C is available on this CPU/build.
///
/// Returns `true` if the conversion completed on the F16C fast path, or `false`
/// when the caller should run the portable scalar fallback.
#[inline]
pub fn try_f16_to_f32_slice_f16c(src: &[u16], dst: &mut [f32]) -> bool {
    if !f16c_available() {
        return false;
    }
    // SAFETY: `f16c_available()` verified CPU/build F16C support; both functions
    // bound iteration by `src.len().min(dst.len())`.
    unsafe {
        f16_to_f32_slice_f16c(src, dst);
    }
    true
}

/// Converts an `f32` slice into IEEE 754 binary16 bit patterns using F16C (RNE).
///
/// Processes 4 lanes per iteration and falls back to [`f32_to_f16`] for the tail
/// and for any NaN lane so output bits match `f32_to_f16` exactly (including
/// canonical `sign | 0x7E00` NaNs, `±0.0`, subnormals, `±inf`, and halfway ties).
/// When slice lengths differ, only `src.len().min(dst.len())` elements are written.
///
/// # Safety
///
/// The caller must guarantee that the host CPU supports `f16c` (which implies
/// `avx`, `sse2`, and `sse`). Callers should pass slices with `src.len() == dst.len()`.
#[target_feature(enable = "f16c")]
pub unsafe fn f32_to_f16_slice_f16c(src: &[f32], dst: &mut [u16]) {
    let len = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len <= src.len()`, so the offset pointer stays in bounds.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for a 4-`f32` unaligned read; `f16c` implies `sse`.
        let v = unsafe { _mm_loadu_ps(sp) };
        // SAFETY: caller guarantees runtime `f16c` support; `imm8 = 0` selects IEEE RNE.
        let ph = unsafe { _mm_cvtps_ph::<0>(v) };
        // SAFETY: `i + 4 <= len <= dst.len()`, so the offset pointer stays in bounds.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for an unaligned 64-bit (4-`u16`) write, `dst` is exclusive,
        // and `f16c` implies `sse2`.
        unsafe { _mm_storel_epi64(dp.cast::<__m128i>(), ph) };
        // SAFETY: `f16c` implies `sse`; flags every quiet and signaling NaN lane in `v`.
        let unord = unsafe { _mm_cmpunord_ps(v, v) };
        // SAFETY: `f16c` implies `sse`; bit `k` is set iff lane `k` is NaN.
        let nan_mask = unsafe { _mm_movemask_ps(unord) };
        if nan_mask != 0 {
            // `VCVTPS2PH` preserves NaN payload bits, whereas `f32_to_f16` emits `sign | 0x7E00`.
            let mut lane = 0usize;
            while lane < 4 {
                if (nan_mask & (1 << lane)) != 0 {
                    dst[i + lane] = f32_to_f16(src[i + lane]);
                }
                lane += 1;
            }
        }
        i += 4;
    }
    while i < len {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

/// Converts IEEE 754 binary16 bit patterns into `f32` using F16C.
///
/// Processes 4 lanes per iteration and falls back to [`f16_to_f32`] for the tail
/// and for any NaN lane so output bits match `f16_to_f32` exactly (including
/// NaN sign/payload canonicalization, `±0.0`, subnormals, and `±inf`).
/// When slice lengths differ, only `src.len().min(dst.len())` elements are written.
///
/// # Safety
///
/// The caller must guarantee that the host CPU supports `f16c` (which implies
/// `avx`, `sse2`, and `sse`). Callers should pass slices with `src.len() == dst.len()`.
#[target_feature(enable = "f16c")]
pub unsafe fn f16_to_f32_slice_f16c(src: &[u16], dst: &mut [f32]) {
    let len = src.len().min(dst.len());
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len <= src.len()`, so the offset pointer stays in bounds.
        let sp = unsafe { src.as_ptr().add(i) };
        // SAFETY: `sp` is valid for an unaligned 64-bit (4-`u16`) read; `f16c` implies `sse2`.
        let ph = unsafe { _mm_loadl_epi64(sp.cast::<__m128i>()) };
        // SAFETY: caller guarantees runtime `f16c` support; converts the low 4 f16 lanes.
        let v = unsafe { _mm_cvtph_ps(ph) };
        // SAFETY: `i + 4 <= len <= dst.len()`, so the offset pointer stays in bounds.
        let dp = unsafe { dst.as_mut_ptr().add(i) };
        // SAFETY: `dp` is valid for a 4-`f32` unaligned write, `dst` is exclusive,
        // and `f16c` implies `sse`.
        unsafe { _mm_storeu_ps(dp, v) };
        // SAFETY: `f16c` implies `sse`; `VCVTPH2PS` outputs NaN iff the source `f16` is NaN.
        let unord = unsafe { _mm_cmpunord_ps(v, v) };
        // SAFETY: `f16c` implies `sse`; bit `k` is set iff lane `k` is NaN.
        let nan_mask = unsafe { _mm_movemask_ps(unord) };
        if nan_mask != 0 {
            // Canonicalize NaN lanes via the scalar reference for bit-exact parity across vendors.
            let mut lane = 0usize;
            while lane < 4 {
                if (nan_mask & (1 << lane)) != 0 {
                    dst[i + lane] = f16_to_f32(src[i + lane]);
                }
                lane += 1;
            }
        }
        i += 4;
    }
    while i < len {
        dst[i] = f16_to_f32(src[i]);
        i += 1;
    }
}
