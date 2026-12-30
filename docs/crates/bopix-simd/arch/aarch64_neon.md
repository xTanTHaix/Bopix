---
title: "crates/bopix-simd/src/arch/aarch64_neon.rs"
crate: bopix-simd
source: crates/bopix-simd/src/arch/aarch64_neon.rs
source_sha256: 561ad1830111
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** `AArch64` NEON slice microkernels processing 128-bit vectors (4×`f32`/`i32`/`u32` or 2×`f64`/`i64`/`u64` lanes per vector; 2,579 lines, 137,119 bytes). NEON is baseline on `AArch64`; the module implements all 50 dispatched operations with unaligned `vld1q_*` / `vst1q_*` loads and stores, hardware `vfmaq_f{32,64}`, bit-compare NaN and signed-zero `min`/`max` fixups, and scalar fallbacks where NEON lacks 64-bit integer multiply.

## Inputs & Outputs

All 50 public entry points are `pub unsafe fn` gated by `#[cfg(target_arch = "aarch64")]` (module-gated by `mod.rs`) and `#[target_feature(enable = "neon")]`:

- Floating-point binary (12): `add`, `sub`, `mul`, `div`, `min`, `max` for `f32`/`f64`.
- Floating-point unary (14): `abs`, `neg`, `sqrt`, `exp`, `log`, `sin`, `cos` for `f32`/`f64`.
- Floating-point ternary (2): `fma_f32_slice` (`vfmaq_f32(cv, lv, rv)`), `fma_f64_slice` (`vfmaq_f64(cv, lv, rv)`).
- Integer binary (20): `add`, `sub`, `mul`, `min`, `max` for `i32`/`u32`/`i64`/`u64` (`mul_i64_slice` and `mul_u64_slice` run scalar `wrapping_mul` loops; `min_i64_slice` / `min_u64_slice` use `vcgtq_{s,u}64` + `vbslq_{s,u}64`).
- Canonical block reductions (2): `sum_f32_block(&[f32]) -> f32`, `sum_f64_block(&[f64]) -> f64`.

Private items:

- 10 `unsafe fn` helpers (all `#[target_feature(enable = "neon")]`): `min_f32_fix`, `max_f32_fix`, `min_f64_fix`, `max_f64_fix`, `exp_poly_f32`, `log_poly_f32`, `sin_poly_f32`, `cos_poly_f32`, `sin_cos_select_f32`, `sin_cos_select_f64`.
- 6 `const fn` domain predicates: `exp_f32_fast`, `exp_f64_fast`, `log_f32_fast`, `log_f64_fast`, `trig_f32_fast`, `trig_f64_fast`.
- 15 local constants matching the coefficient tables in `x86_sse42.rs`.

Callers must guarantee equal slice lengths (or `src.len() <= BASE` for `sum_*_block`) on an `AArch64` target.

## Algorithm & Dataflow

Vector loops process `N / LANES` chunks using `vld1q_{f32,f64,s32,s64,u32,u64}` and `vst1q_{f32,f64,s32,s64,u32,u64}`. Hardware FMA uses NEON's accumulator-first signature `vfmaq_f{32,64}(cv, lv, rv)` (`cv + lv * rv`). Bit-compare fixups repair `vminq`/`vmaxq` NaN and signed-zero differences, and transcendental loops run per-lane scalar fallback guards through `crate::transcendental`. Remaining `N % LANES` elements use scalar helpers.

```mermaid
flowchart LR
    in_data["Validated slices (equal lengths or len <= BASE)"]
    loop["Vector loop (4x f32/i32/u32 or 2x f64/i64/u64, vld1q_*)"]
    fma["Hardware FMA (vfmaq_f32 / vfmaq_f64, acc + a * b)"]
    minmax["min/max bit-compare fixup (vminq/vmaxq + vcgtq_u* + vbslq_*)"]
    trans["Fast-path poly (exp/log/sin/cos) + per-lane guard"]
    repair["Scalar fallback (crate::transcendental / super::scalar)"]
    store["Unaligned store (vst1q_*)"]
    tail["Tail loop (N % LANES elements via scalar)"]
    sum["sum_f32_block (2x float32x4_t) / sum_f64_block (4x float64x2_t)"]

    in_data --> loop
    loop --> fma --> store
    loop --> minmax --> store
    loop --> trans
    trans -- "out-of-domain lane" --> repair --> store
    trans -- "in-domain lane" --> store
    store --> tail
    in_data --> sum --> tail
```

## Invariants & Edge Cases

- **`#[target_feature]` and `unsafe` quarantine:** Inherits `#![allow(unsafe_code)]` from [mod.md](./mod.md). Contains `60` `unsafe fn`s (`50` public, `10` private) all annotated `#[target_feature(enable = "neon")]`, and `656` `unsafe { ... }` blocks. `#![allow(unused_unsafe)]` is kept for MSRV 1.85 compatibility.
- **Unaligned memory access:** `vld1q_{f32,f64,s32,s64,u32,u64}` and `vst1q_{f32,f64,s32,s64,u32,u64}` require no vector alignment beyond the Rust slice reference contract.
- **NaN and `±0.0` `min`/`max` fixups:** `min_f32_fix`, `max_f32_fix`, `min_f64_fix`, and `max_f64_fix` wrap `vminq_f{32,64}` / `vmaxq_f{32,64}` with bit-level NaN and sign checks (`vreinterpretq_u{32,64}_f{32,64}`, `vcgtq_u*`, `vandq_u*`, `vmvnq_u32` / `veorq_u64`, `vbslq_f32`) to match `scalar::min_*_elem` / `scalar::max_*_elem` bit-for-bit (preserving non-NaN operands and `min(-0.0, +0.0) = -0.0`, `max(-0.0, +0.0) = +0.0`).
- **Canonical 8-lane reduction (`BASE = 128`, `CANON_LANES = 8`):** `sum_f32_block` uses two `float32x4_t` accumulators (`acc0`, `acc1`) stepping by `8`; `sum_f64_block` uses four `float64x2_t` accumulators (`a0`..`a3`) stepping by `8`. Tail elements add into `acc[i & 7]` before merging `((acc[0]+acc[4])+(acc[1]+acc[5])) + ((acc[2]+acc[6])+(acc[3]+acc[7]))`.
- **Transcendental fast-path domain guards:**
  - `exp_f32_fast`: finite and `x` in `[-87.0, 87.0]`.
  - `exp_f64_fast`: finite and `x` in `[-700.0, 709.0]` (stays strictly below `1023.5 * ln(2)` so `round(x / ln(2)) <= 1023` yields a finite power of two).
  - `log_f32_fast`: finite, `x > 0.0`, non-subnormal, excluding `[1.0, 1.5)`.
  - `log_f64_fast`: finite, `x > 0.0`, non-subnormal, excluding `[1.0, 1.5)`.
  - `trig_f32_fast`: finite, `x != 0.0`, `x` in `[-3211.0, 3211.0]`; `sin_f32_slice` and `cos_f32_slice` also re-evaluate lanes with `dst[j].abs() < 0.25`.
  - `trig_f64_fast`: finite, `x != 0.0`, `x` in `[-823543.0, 823543.0]`.
- **NEON 64-bit integer limits:** NEON has no packed 64-bit integer multiply (`vmulq_*64` does not exist), so `mul_i64_slice` and `mul_u64_slice` fall back to scalar `wrapping_mul` loops. `min_i64_slice` and `min_u64_slice` use compare-and-select (`vcgtq_{s,u}64` + `vbslq_{s,u}64`) because `stdarch` lacks packed 64-bit NEON min intrinsics.
- **Bit-exact FMA parity:** `vfmaq_f32(cv, lv, rv)` and `vfmaq_f64(cv, lv, rv)` perform single-rounding fused multiply-add, matching `scalar::fma_f{32,64}_elem`.

## Connections

- Source: [aarch64_neon.rs](../../../../crates/bopix-simd/src/arch/aarch64_neon.rs)
- Calls / uses: [scalar.md](./scalar.md) (`min_*_elem`, `max_*_elem`, `abs_*_elem`, `neg_*_elem`, `fma_*_elem`), [`transcendental.rs`](../../../../crates/bopix-simd/src/transcendental.rs), [`coeffs.rs`](../../../../crates/bopix-simd/src/coeffs.rs) (`EXP_COEFF`, `SIN_KERNEL`, `COS_KERNEL`, `PI_OVER_2_*`)
- Used by: Crate overview [README.md](../README.md), [mod.md](./mod.md)
