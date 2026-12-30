---
title: "crates/bopix-simd/src/float_batch.rs"
crate: bopix-simd
source: crates/bopix-simd/src/float_batch.rs
source_sha256: 1165b5f4bdc4
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Exposes eight slice-level conversions between `f32` and IEEE `f16`, `bf16`, OCP FP8 `E4M3FN`, and OCP FP8 `E5M2`. Every function validates slice lengths (`E0603`), accepts empty slices, and guarantees bit-exact (0 ULP) parity with `bopix-dtype::float_conv`, optionally accelerating `f16 <-> f32` via `arch::x86_f16c` on `x86`/`x86_64`.

## Inputs & Outputs

All eight functions return `Result<(), SimdError>` (`SimdError::InvalidBufferLength` when `src.len() != dst.len()`):

- `pub fn f16_to_f32_slice(src: &[u16], dst: &mut [f32]) -> Result<(), SimdError>`
- `pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) -> Result<(), SimdError>` (RNE)
- `pub fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) -> Result<(), SimdError>`
- `pub fn f32_to_bf16_slice(src: &[f32], dst: &mut [u16]) -> Result<(), SimdError>` (RNE)
- `pub fn fp8_e4m3fn_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<(), SimdError>`
- `pub fn f32_to_fp8_e4m3fn_slice(src: &[f32], dst: &mut [u8]) -> Result<(), SimdError>` (saturating RNE)
- `pub fn fp8_e5m2_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<(), SimdError>`
- `pub fn f32_to_fp8_e5m2_slice(src: &[f32], dst: &mut [u8]) -> Result<(), SimdError>` (RNE)

## Algorithm & Dataflow

- **Length guard:** `check_len(op, src.len(), dst.len())` fails fast with `SimdError::InvalidBufferLength { op, expected: src.len(), actual: dst.len() }` (`E0603`) before reading or writing data.
- **`f16` fast path (`f16_to_f32_slice`, `f32_to_f16_slice`):**
  - Returns `Ok(())` immediately if `src.is_empty()`.
  - On `#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]`, calls `crate::arch::x86_f16c::try_f16_to_f32_slice_f16c` / `try_f32_to_f16_slice_f16c`. That backend gates on compile-time `target_feature = "f16c"` or runtime `std::is_x86_feature_detected!("f16c")` (never `cfg!(feature = "f16c")`, and always `false` under Miri or `no_std` without `+f16c`). When active, it runs 4-lane `VCVTPH2PS` / `VCVTPS2PH` and canonicalizes any NaN lane via `bopix_dtype::{f16_to_f32, f32_to_f16}`.
  - Otherwise falls back elementwise to `bopix_dtype::f16_to_f32` / `f32_to_f16`.
- **`bf16`, `fp8_e4m3fn`, `fp8_e5m2` paths:** Loop directly over `dst.iter_mut().zip(src.iter())` calling the `const fn` converters in `bopix_dtype::float_conv` (`bf16_to_f32`, `f32_to_bf16`, `fp8_e4m3fn_to_f32`, `f32_to_fp8_e4m3fn`, `fp8_e5m2_to_f32`, `f32_to_fp8_e5m2`).
- **Complexity:** O(n) time and O(1) auxiliary space; zero allocation.

```mermaid
flowchart LR
    in_s["src: &[u16|u8|f32], dst: &mut [f32|u16|u8]"]
    chk{"src.len() == dst.len()?"}
    err["Err(InvalidBufferLength E0603)"]
    empty{"src.is_empty()?"}
    f16c{"f16 op and x86/x86_64 F16C available?"}
    fast["arch::x86_f16c (4-lane + NaN canonicalization)"]
    scalar["bopix_dtype::float_conv scalar loop"]
    ok["Ok(())"]

    in_s --> chk
    chk -- "no" --> err
    chk -- "yes" --> empty
    empty -- "yes" --> ok
    empty -- "no" --> f16c
    f16c -- "yes" --> fast --> ok
    f16c -- "no" --> scalar --> ok
```

## Invariants & Edge Cases

- **Bit-exact parity (0 ULP):** Scalar paths invoke `bopix-dtype` converters directly; the F16C path handles subnormal/halfway rounding in hardware and canonicalizes NaN payloads via `bopix-dtype` so results match across all inputs. Module docs cite exhaustive verification in `tests/float_batch_exhaustive.rs`.
- **Empty slices:** Explicitly accepted and return `Ok(())` without entering F16C or loop bodies.
- **No partial write on length mismatch:** `check_len` runs prior to any mutation of `dst`.
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md). All `unsafe` intrinsics for F16C remain isolated inside [arch/x86_f16c.md](./arch/x86_f16c.md).
- **Feature-flag note:** Although `Cargo.toml` defines `f16c = []`, dispatch here delegates to `x86_f16c::try_*`, which checks `target_feature = "f16c"` / runtime CPUID rather than `cfg!(feature = "f16c")`.
- **Unit tests (4):** `length_mismatch_returns_e0603`, `empty_slices_are_accepted`, `f16_round_trip_preserves_bits`, and `bf16_round_trip_preserves_bits`.

## Connections

- Source: [float_batch.rs](../../../crates/bopix-simd/src/float_batch.rs)
- Calls / uses: `bopix_dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2, fp8_e4m3fn_to_f32, fp8_e5m2_to_f32}` ([float_conv.md](../bopix-dtype/float_conv.md)), `bopix_error::SimdError` ([types.md](../bopix-error/types.md)), [arch/x86_f16c.md](./arch/x86_f16c.md) (`x86`/`x86_64`)
- Used by: [lib.md](./lib.md) (re-exports all 8 functions), [kernels.md](./kernels.md) (unpack/pack low-precision 1024-element tiles)
