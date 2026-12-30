---
title: "crates/bopix-simd/src/arch/wasm_simd128.rs"
crate: bopix-simd
source: crates/bopix-simd/src/arch/wasm_simd128.rs
source_sha256: c758a1bac438
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** WebAssembly SIMD128 slice microkernels processing 128-bit `v128` vectors (4×`f32`/`i32`/`u32` or 2×`f64`/`i64`/`u64` lanes per vector; 2,536 lines, 142,599 bytes). Compiled only when `+simd128` is statically enabled on `wasm32`, it uses unaligned `v128_load` / `v128_store`, mask/blend `min`/`max` fixups, vectorized 64-bit integer multiply (`i64x2_mul` / `u64x2_mul`), and scalar FMA fallback because baseline `simd128` has no FMA instruction.

## Inputs & Outputs

All 50 public entry points are `pub unsafe fn` gated by `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]` (module-gated by `mod.rs`) and `#[target_feature(enable = "simd128")]`:

- Floating-point binary (12): `add`, `sub`, `mul`, `div`, `min`, `max` for `f32`/`f64`.
- Floating-point unary (14): `abs`, `neg`, `sqrt`, `exp`, `log`, `sin`, `cos` for `f32`/`f64`.
- Floating-point ternary (2): `fma_f32_slice`, `fma_f64_slice` (scalar loop calling `super::scalar::fma_f{32,64}_elem`).
- Integer binary (20): `add`, `sub`, `mul`, `min`, `max` for `i32`/`u32`/`i64`/`u64` (including vectorized `i64x2_mul` and `u64x2_mul`).
- Canonical block reductions (2): `sum_f32_block(&[f32]) -> f32`, `sum_f64_block(&[f64]) -> f64`.

Private items:

- 10 `unsafe fn` helpers (all `#[target_feature(enable = "simd128")]`): `min_f32_fix`, `max_f32_fix`, `min_f64_fix`, `max_f64_fix`, `exp_poly_f32`, `log_poly_f32`, `sin_poly_f32`, `cos_poly_f32`, `sin_cos_select_f32`, `sin_cos_select_f64`.
- 6 `const fn` domain predicates: `exp_f32_fast`, `exp_f64_fast`, `log_f32_fast`, `log_f64_fast`, `trig_f32_fast`, `trig_f64_fast`.
- 15 local constants matching the coefficient tables in `x86_sse42.rs`.

Callers must guarantee equal slice lengths (or `src.len() <= BASE` for `sum_*_block`) on a `+simd128` `wasm32` build.

## Algorithm & Dataflow

Vector loops process `N / LANES` chunks with unaligned `v128_load` / `v128_store`. Unlike the x86 and NEON backends, baseline Wasm SIMD128 executes `i64x2_mul` and `u64x2_mul` directly in vector lanes, while `fma_f{32,64}_slice` delegate to `super::scalar::fma_f{32,64}_elem` because relaxed-simd FMA is outside baseline `simd128`. Out-of-domain transcendental lanes fall back to `crate::transcendental`, and remaining `N % LANES` tails execute scalar helpers.

```mermaid
flowchart LR
    in_data["Validated slices (equal lengths or len <= BASE)"]
    loop["Vector loop (4x f32/i32/u32 or 2x f64/i64/u64, v128_load)"]
    minmax["min/max fixup (f*x*_{min,max,eq,ne} + v128_bitselect)"]
    i64mul["Vectorized 64-bit mul (i64x2_mul / u64x2_mul)"]
    trans["Fast-path poly (exp/log/sin/cos) + per-lane guard"]
    repair["Scalar fallback (crate::transcendental / super::scalar)"]
    store["Unaligned store (v128_store)"]
    tail["Tail loop (N % LANES elements via scalar)"]
    sum["sum_f32_block (2x v128 f32x4) / sum_f64_block (4x v128 f64x2)"]

    in_data --> loop
    loop --> minmax --> store
    loop --> i64mul --> store
    loop --> trans
    trans -- "out-of-domain lane" --> repair --> store
    trans -- "in-domain lane" --> store
    store --> tail
    in_data --> sum --> tail
```

## Invariants & Edge Cases

- **`#[target_feature]` and `unsafe` quarantine:** Inherits `#![allow(unsafe_code)]` from [mod.md](./mod.md). Contains `60` `unsafe fn`s (`50` public, `10` private) all annotated `#[target_feature(enable = "simd128")]`, and `640` `unsafe { ... }` blocks. `#![allow(unused_unsafe)]` is kept for MSRV 1.85 compatibility.
- **Static compile-time gate:** `wasm32` builds without `-C target-feature=+simd128` do not compile this module; [mod.md](./mod.md) falls back to [scalar.md](./scalar.md).
- **Unaligned memory access:** All vector loads/stores use `v128_load` / `v128_store` on `.cast::<v128>()` pointers, valid at arbitrary alignment.
- **NaN and `±0.0` `min`/`max` fixups:** `min_f32_fix`, `max_f32_fix`, `min_f64_fix`, and `max_f64_fix` wrap `f{32,64}x{4,2}_{min,max}` with `f*x*_ne` (NaN detection), `f*x*_eq` (zero detection), `v128_and`, `v128_not`, and `v128_bitselect` so NaN operands yield the non-NaN operand and `min(-0.0, +0.0) = -0.0`, `max(-0.0, +0.0) = +0.0`.
- **Canonical 8-lane reduction (`BASE = 128`, `CANON_LANES = 8`):** `sum_f32_block` uses two 4-lane `v128` accumulators (`acc0`, `acc1`) stepping by `8`; `sum_f64_block` uses four 2-lane `v128` accumulators (`a0`..`a3`) stepping by `8`. Tail elements add into `acc[i & 7]` before merging `((acc[0]+acc[4])+(acc[1]+acc[5])) + ((acc[2]+acc[6])+(acc[3]+acc[7]))`.
- **Transcendental fast-path domain guards:**
  - `exp_f32_fast`: finite and `x` in `[-87.0, 87.0]`.
  - `exp_f64_fast`: finite and `x` in `[-700.0, 709.0]` (stays strictly below `1023.5 * ln(2)` so `round(x / ln(2)) <= 1023` keeps the exponent bias shift finite).
  - `log_f32_fast`: finite, `x > 0.0`, non-subnormal, excluding `[1.0, 1.5)`.
  - `log_f64_fast`: finite, `x > 0.0`, non-subnormal, excluding `[1.0, 1.5)`.
  - `trig_f32_fast`: finite, `x != 0.0`, `x` in `[-3211.0, 3211.0]`; `sin_f32_slice` and `cos_f32_slice` also re-evaluate lanes where `dst[j].abs() < 0.25`.
  - `trig_f64_fast`: finite, `x != 0.0`, `x` in `[-823543.0, 823543.0]`.
- **64-bit integer differences vs x86/NEON:** `mul_i64_slice` and `mul_u64_slice` are vectorized (`i64x2_mul` / `u64x2_mul`). `min_i64_slice` uses `i64x2_lt` + `v128_bitselect`; `min_u64_slice` XOR-biases with `i64x2_splat(i64::MIN)` around `i64x2_lt` + `v128_bitselect`.
- **No hardware FMA:** Baseline `simd128` omits FMA, so `fma_f{32,64}_slice` evaluate `super::scalar::fma_f{32,64}_elem` elementwise for exact single-rounding parity.

## Connections

- Source: [wasm_simd128.rs](../../../../crates/bopix-simd/src/arch/wasm_simd128.rs)
- Calls / uses: [scalar.md](./scalar.md) (`min_*_elem`, `max_*_elem`, `abs_*_elem`, `neg_*_elem`, `fma_*_elem`), [`transcendental.rs`](../../../../crates/bopix-simd/src/transcendental.rs), [`coeffs.rs`](../../../../crates/bopix-simd/src/coeffs.rs) (`EXP_COEFF`, `SIN_KERNEL`, `COS_KERNEL`, `PI_OVER_2_*`)
- Used by: Crate overview [README.md](../README.md), [mod.md](./mod.md)
