---
title: "crates/bopix-simd/src/arch/mod.rs"
crate: bopix-simd
source: crates/bopix-simd/src/arch/mod.rs
source_sha256: 98269e1102c0
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Multi-ISA SIMD slice dispatcher for `bopix-simd` (2,569 lines, 104,903 bytes). It declares the seven backend submodules, re-exports `BASE` and `CANON_LANES` from [`scalar.rs`](./scalar.md), validates slice lengths before entering `unsafe` blocks, and routes 54 public slice and canonical-sum entry points to the highest tier reported by [`effective_tier`](../../../../crates/bopix-simd/src/detect.rs).

## Inputs & Outputs

Re-exported constants from [scalar.md](./scalar.md):

- `BASE: usize` (`128`) — canonical reduction leaf block size in elements (`16 * 8` lanes).
- `CANON_LANES: usize` (`8`) — canonical reduction accumulator lane count (`i & 7`).

Submodule declarations and compile-time `#[cfg]` gates:

- `pub mod scalar` — always compiled; see [scalar.md](./scalar.md).
- `pub mod x86_sse42` — `#[cfg(target_arch = "x86_64")]`; see [x86_sse42.md](./x86_sse42.md).
- `pub mod x86_avx2_fma` — `#[cfg(target_arch = "x86_64")]`; see [x86_avx2_fma.md](./x86_avx2_fma.md).
- `pub mod x86_avx512` — `#[cfg(all(target_arch = "x86_64", feature = "avx512"))]`; see [x86_avx512.md](./x86_avx512.md).
- `pub mod x86_f16c` — `#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]`; see [x86_f16c.md](./x86_f16c.md).
- `pub mod aarch64_neon` — `#[cfg(target_arch = "aarch64")]`; see [aarch64_neon.md](./aarch64_neon.md).
- `pub mod wasm_simd128` — `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]`; see [wasm_simd128.md](./wasm_simd128.md).

Public functions (54 total; plus 5 private helpers `check_binary`, `check_unary`, `check_ternary`, `sum_block_f32`, `sum_block_f64`):

- Floating-point binary (`&[T], &[T], &mut [T] -> Result<(), SimdError>`, `f32`/`f64`, 12 functions): `add`, `sub`, `mul`, `div`, `min`, `max`.
- Floating-point unary (`&[T], &mut [T] -> Result<(), SimdError>`, `f32`/`f64`, 14 functions): `abs`, `neg`, `sqrt`, `exp`, `sin`, `cos`, `log`.
- Floating-point ternary (`&[T], &[T], &[T], &mut [T] -> Result<(), SimdError>`, `f32`/`f64`, 2 functions): `fma_f32_slice`, `fma_f64_slice`.
- Integer binary (`&[T], &[T], &mut [T] -> Result<(), SimdError>`, `i32`/`i64`/`u32`/`u64`, 20 dispatched + 4 scalar-only): `add`, `sub`, `mul`, `min`, `max` (20) dispatch to SIMD backends; `div_i32_slice`, `div_i64_slice`, `div_u32_slice`, `div_u64_slice` (4) always forward directly to `scalar::div_*_slice`.
- Canonical deterministic reductions (2 functions): `sum_f32_canonical(&[f32]) -> f32`, `sum_f64_canonical(&[f64]) -> f64`.

## Algorithm & Dataflow

Each dispatched slice function runs a length guard first, queries `effective_tier()`, invokes the matching backend microkernel inside a single `unsafe` block (50 call sites per backend, 250 total), and falls back to `scalar` when no SIMD tier is active or supported on the build target. Canonical reductions recursively split slices longer than `BASE = 128` at `len / 2` and dispatch leaf blocks to `sum_block_f32` / `sum_block_f64`.

```mermaid
flowchart LR
    caller["Caller (dispatch.rs / kernels.rs)"]
    check["Length check (check_unary / check_binary / check_ternary)"]
    err["Err(SimdError::InvalidBufferLength / E0603)"]
    tier["effective_tier() (detect.rs)"]
    avx512["x86_avx512 (feature avx512, 5-flag gate)"]
    avx2["x86_avx2_fma (avx2+fma)"]
    sse42["x86_sse42 (sse4.2)"]
    neon["aarch64_neon (neon)"]
    wasm["wasm_simd128 (+simd128)"]
    scalar["scalar (safe reference)"]
    canon["sum_f32_canonical / sum_f64_canonical (BASE = 128 split at len / 2)"]

    caller --> check
    check -- "mismatch" --> err
    check -- "equal lengths" --> tier
    caller --> canon
    canon -- "len <= BASE" --> tier
    tier -- "Avx512" --> avx512
    tier -- "Avx2Fma" --> avx2
    tier -- "Sse42" --> sse42
    tier -- "Neon" --> neon
    tier -- "WasmSimd128" --> wasm
    tier -- "Scalar / fallback" --> scalar
```

## Invariants & Edge Cases

- **`unsafe` quarantine boundary:** The crate root [`lib.rs`](../../../../crates/bopix-simd/src/lib.rs) sets `#![deny(unsafe_code)]`; `arch/mod.rs` is the single module-level `#![allow(unsafe_code)]` boundary covering `arch` and its submodules. `mod.rs` itself defines `0` `unsafe fn`s and contains `250` `unsafe { ... }` call-site blocks (`50` dispatched operations × `5` SIMD backends: `x86_avx512`, `x86_avx2_fma`, `x86_sse42`, `aarch64_neon`, `wasm_simd128`).
- **Pre-dispatch bounds validation:** All 48 SIMD-dispatched elementwise functions call `check_binary`, `check_unary`, or `check_ternary` before invoking any backend kernel, returning `SimdError::InvalidBufferLength` (error code `603` / `E0603` in `bopix-error`) on mismatch. The 4 integer division functions delegate length checking to `scalar::div_*_slice`.
- **Exact AVX-512 gate:** `x86_avx512` is only compiled when `feature = "avx512"` is enabled on `x86_64` (default off; requires `rustc >= 1.89`). At dispatch time, `effective_tier()` returns `SimdTier::Avx512` only after `detect::avx512_supported()` verifies all five flags: `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, and `avx2` (runtime CPUID under `std`, compile-time `target_feature` under `no_std`, `false` under Miri).
- **Canonical 8-lane reduction (`BASE = 128`, `CANON_LANES = 8`):** Slices with `len <= 128` enter `sum_block_f32` / `sum_block_f64`; longer slices split recursively at `mid = len / 2` and add the two halves. Every tier accumulates element `i` into lane `i & 7` and merges with `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))`, yielding bit-identical sums across Scalar, SSE4.2, AVX2+FMA, AVX-512, NEON, and Wasm128 for finite inputs.
- **Integer division fallback:** Packed integer divide does not exist on any supported ISA, so `div_i32_slice`, `div_i64_slice`, `div_u32_slice`, and `div_u64_slice` unconditionally call `scalar::div_*_slice` (zero divisor yields `0`).
- **Alignment:** All dispatched backend kernels perform unaligned loads and stores, so slices at arbitrary byte offsets are safe.
- **Unwired sibling module:** `x86_f16c` is declared publicly in `arch/mod.rs` but is not dispatched by any function in `mod.rs`; it is invoked directly by [`float_batch.rs`](../../../../crates/bopix-simd/src/float_batch.rs).
- **Empty slices and Miri:** Empty slices satisfy the length checks and produce no out-of-bounds memory access (`sum_*_canonical(&[])` yields `0.0`). Under Miri, `detect::effective_tier()` always returns `SimdTier::Scalar`.

## Connections

- Source: [mod.rs](../../../../crates/bopix-simd/src/arch/mod.rs)
- Calls / uses: [scalar.md](./scalar.md), [x86_sse42.md](./x86_sse42.md), [x86_avx2_fma.md](./x86_avx2_fma.md), [x86_avx512.md](./x86_avx512.md), [aarch64_neon.md](./aarch64_neon.md), [wasm_simd128.md](./wasm_simd128.md), [`detect.rs`](../../../../crates/bopix-simd/src/detect.rs), [`bopix-error/src/codes.rs`](../../../../crates/bopix-error/src/codes.rs)
- Declares (called externally): [x86_f16c.md](./x86_f16c.md) (used by [`float_batch.rs`](../../../../crates/bopix-simd/src/float_batch.rs))
- Used by: Crate overview [README.md](../README.md), [`dispatch.rs`](../../../../crates/bopix-simd/src/dispatch.rs), [`kernels.rs`](../../../../crates/bopix-simd/src/kernels.rs)
