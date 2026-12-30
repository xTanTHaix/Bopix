---
title: "crates/bopix-simd/src/arch/scalar.rs"
crate: bopix-simd
source: crates/bopix-simd/src/arch/scalar.rs
source_sha256: 7ed01fe4cf64
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Portable, completely safe scalar reference module for every `arch` slice operation (1,388 lines, 43,015 bytes). It defines IEEE 754-2019 semantics for elementwise operators (including signed zeros, NaN propagation, bit-exact `abs`/`neg`, and an exact 256-bit software FMA), supplies the canonical 8-lane reduction definition (`BASE = 128`, `CANON_LANES = 8`), and serves as both the fallback tier and the tail/edge-case oracle for every SIMD backend.

## Inputs & Outputs

Public constants:

- `pub const BASE: usize = 128` — canonical reduction leaf block size (`16 * 8` lanes).
- `pub const CANON_LANES: usize = 8` — canonical reduction accumulator lane count (`i & 7`).

Private constants:

- `const FMA_OFF: i32 = 140` — fixed bit alignment offset inside the 4-limb (`[u64; 4]`) software FMA accumulator.

Functions (82 total: 54 `pub fn`, 16 `pub(crate) fn`, 12 private helpers):

- `pub fn` slice kernels (52):
  - `f32`/`f64` binary (12): `add`, `sub`, `mul`, `div`, `min`, `max`.
  - `f32`/`f64` ternary (2): `fma_f32_slice`, `fma_f64_slice`.
  - `f32`/`f64` unary (14): `abs`, `neg`, `sqrt`, `exp`, `sin`, `cos`, `log`.
  - `i32`/`i64`/`u32`/`u64` binary (24): `add`, `sub`, `mul`, `div`, `min`, `max` (all wrapping for arithmetic; `div` yields `0` on zero divisor).
- `pub fn` canonical reductions (2): `sum_f32_canonical(&[f32]) -> f32`, `sum_f64_canonical(&[f64]) -> f64`.
- `pub(crate) fn` element and block helpers (16): `min_f32_elem`, `max_f32_elem`, `min_f64_elem`, `max_f64_elem`, `abs_f32_elem`, `neg_f32_elem`, `abs_f64_elem`, `neg_f64_elem`, `fma_f32_elem`, `fma_f64_elem`, `div_i32_elem`, `div_i64_elem`, `div_u32_elem`, `div_u64_elem`, `sum_f32_block`, `sum_f64_block`.
- Private helpers (12): `check_binary`, `check_unary`, `check_ternary`, `fma_shifted`, `fma_add_mag`, `fma_sub_mag`, `fma_msb`, `fma_shr_u64`, `fma_any_below`, `fma_soft`, `parts_f32`, `parts_f64`.

All slice functions validate lengths and return `Result<(), SimdError>` (`SimdError::InvalidBufferLength` / `E0603` on mismatch).

## Algorithm & Dataflow

Elementwise arithmetic iterates zipped slices with no indexing panics. `fma_f32_elem` / `fma_f64_elem` decompose finite operands via `parts_f32` / `parts_f64`, compute the exact product (`mant_a * mant_b`, up to 106 bits), align both terms into a 256-bit `[u64; 4]` accumulator shifted by `FMA_OFF = 140` with a sticky bit for discarded fraction bits, and apply round-to-nearest-even (including subnormal results). `sqrt_*`, `exp_*`, `sin_*`, `cos_*`, and `log_*` delegate elementwise to `crate::transcendental`. `sum_*_canonical` splits slices larger than `BASE = 128` at `len / 2` and reduces leaf blocks across 8 accumulators.

```mermaid
flowchart LR
    in_slices["Input slices (&[T], &mut [T])"]
    check["check_binary / check_unary / check_ternary"]
    err["Err(SimdError::InvalidBufferLength / E0603)"]
    arith["IEEE arith / wrapping int / zero-guarded div"]
    minmax["min/max (NaN -> other, signed-zero fix)"]
    fma["fma_soft (4x u64 256-bit acc, FMA_OFF=140, sticky bit)"]
    trans["crate::transcendental (sqrt/exp/sin/cos/log)"]
    sum["sum_f32_block / sum_f64_block (8 lanes, BASE=128)"]
    tree["Fixed merge: ((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))"]

    in_slices --> check
    check -- "mismatch" --> err
    check -- "valid" --> arith
    check -- "valid" --> minmax
    check -- "valid" --> fma
    check -- "valid" --> trans
    in_slices --> sum
    sum --> tree
```

## Invariants & Edge Cases

- **ZERO `unsafe`:** `scalar.rs` contains `0` `unsafe fn` definitions, `0` `unsafe { ... }` blocks, and `0` occurrences of the `unsafe` keyword anywhere in the file, and does not emit `#![allow(unsafe_code)]`.
- **No `#[target_feature]`:** Every function compiles as plain portable Rust on all targets and under Miri (no SIMD intrinsics, no alignment constraints).
- **Exact `min`/`max` semantics:** If either operand is NaN, `min_*_elem` and `max_*_elem` return the other operand (preserving quiet/signaling non-NaN values). On zeros, `min(-0.0, +0.0) = -0.0` and `max(-0.0, +0.0) = +0.0`.
- **Bit-exact `abs`/`neg`:** `abs_f32_elem` clears `0x8000_0000` (`& 0x7fff_ffff`), `neg_f32_elem` flips `0x8000_0000`; `f64` equivalents mask `0x7fff_ffff_ffff_ffff` and XOR `0x8000_0000_0000_0000`, preserving NaN payloads.
- **Exact software FMA:** Special cases (NaN, `±inf * 0`, opposite-signed infinities, exact zero sum sign) are handled before `fma_soft`. The 256-bit magnitude accumulator avoids platform `mul_add` libcalls without hardware FMA, producing bit-identical results to hardware FMA across `x86_avx2_fma`, `x86_avx512`, and `aarch64_neon`.
- **Canonical 8-lane sum (`BASE = 128`, `CANON_LANES = 8`):** Element `i` accumulates into `acc[i & 7]` starting from `0.0`, merged via `((acc[0]+acc[4]) + (acc[1]+acc[5])) + ((acc[2]+acc[6]) + (acc[3]+acc[7]))`. Slices longer than `128` split at `src.len() / 2` recursively; empty slices sum to `0.0`.
- **Zero-guarded wrapping integer division:** `div_{i32,i64,u32,u64}_elem` return `0` when the divisor is `0` and `a.wrapping_div(b)` otherwise, preventing division-by-zero traps and `INT_MIN / -1` overflow panics.
- **No panics on empty slices:** All slice kernels accept length-`0` slices and return `Ok(())` without allocating.

## Connections

- Source: [scalar.rs](../../../../crates/bopix-simd/src/arch/scalar.rs)
- Calls / uses: [`transcendental.rs`](../../../../crates/bopix-simd/src/transcendental.rs) (Cody-Waite + 1216-bit Payne-Hanek scalar math and exact integer `sqrt`), [`bopix-error/src/codes.rs`](../../../../crates/bopix-error/src/codes.rs) (`SimdError`)
- Used by: Crate overview [README.md](../README.md), [mod.md](./mod.md), [`dispatch.rs`](../../../../crates/bopix-simd/src/dispatch.rs), [`kernels.rs`](../../../../crates/bopix-simd/src/kernels.rs), and as tail/element fallback by [x86_sse42.md](./x86_sse42.md), [x86_avx2_fma.md](./x86_avx2_fma.md), [x86_avx512.md](./x86_avx512.md), [aarch64_neon.md](./aarch64_neon.md), and [wasm_simd128.md](./wasm_simd128.md)
