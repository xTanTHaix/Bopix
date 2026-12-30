---
title: "crates/bopix-simd/src/arch/x86_avx2_fma.rs"
crate: bopix-simd
source: crates/bopix-simd/src/arch/x86_avx2_fma.rs
source_sha256: 09bc1550bcf7
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** `x86_64` AVX2+FMA slice microkernels processing 256-bit vectors (8×`f32`/`i32`/`u32` or 4×`f64`/`i64`/`u64` lanes per vector; 2,654 lines, 141,430 bytes). It doubles the lane width of [`x86_sse42.rs`](./x86_sse42.md), uses single-rounding hardware FMA (`_mm256_fmadd_ps` / `_mm256_fmadd_pd`), preserves unaligned memory access and bit-exact IEEE `min`/`max` fixups, and shares the same transcendental fast-path domains.

## Inputs & Outputs

All 50 public entry points are `pub unsafe fn` gated by `#[cfg(target_arch = "x86_64")]` (module-gated by `mod.rs`) and `#[target_feature(enable = "avx2,fma")]`:

- Floating-point binary (12): `add`, `sub`, `mul`, `div`, `min`, `max` for `f32`/`f64`.
- Floating-point unary (14): `abs`, `neg`, `sqrt`, `exp`, `log`, `sin`, `cos` for `f32`/`f64`.
- Floating-point ternary (2): `fma_f32_slice` (`_mm256_fmadd_ps`), `fma_f64_slice` (`_mm256_fmadd_pd`).
- Integer binary (20): `add`, `sub`, `mul`, `min`, `max` for `i32`/`u32`/`i64`/`u64` (`mul_i64_slice` and `mul_u64_slice` run scalar `wrapping_mul` loops).
- Canonical block reductions (2): `sum_f32_block(&[f32]) -> f32`, `sum_f64_block(&[f64]) -> f64`.

Private items:

- 13 `unsafe fn` helpers (all `#[target_feature(enable = "avx2,fma")]`): `min_f32_fix`, `max_f32_fix`, `min_f64_fix`, `max_f64_fix`, `sign_mask_f32`, `sign_mask_f64`, `exp_poly_f32`, `log_poly_f32`, `log_f64_half` (`__m128d -> __m128d`), `sin_poly_f32`, `cos_poly_f32`, `sin_cos_select_f32`, `sin_cos_select_f64`.
- 6 `const fn` domain predicates: `exp_f32_fast`, `exp_f64_fast`, `log_f32_fast`, `log_f64_fast`, `trig_f32_fast`, `trig_f64_fast`.
- 15 local constants matching the coefficient tables in `x86_sse42.rs`.

Callers must guarantee equal slice lengths (or `src.len() <= BASE` for `sum_*_block`) and runtime `avx2` + `fma` CPU support.

## Algorithm & Dataflow

Full vectors run at 256-bit width using `_mm256_loadu_{ps,pd,si256}` / `_mm256_storeu_{ps,pd,si256}`. Hardware FMA accelerates `fma_f{32,64}_slice` and polynomial evaluations. For `log_f64_slice`, each 4-lane vector is split across the 128-bit helper `log_f64_half` before per-lane fallback checks. Tails of length `N % LANES` run via scalar helpers.

```mermaid
flowchart LR
    in_data["Validated slices (equal lengths or len <= BASE)"]
    loop["Vector loop (8x f32/i32/u32 or 4x f64/i64/u64, _mm256_loadu_*)"]
    fma["Hardware FMA (_mm256_fmadd_ps / _mm256_fmadd_pd)"]
    minmax["min/max fixup (_mm256_cmp_* + _mm256_blendv_*)"]
    trans["Fast-path poly (log_f64 via log_f64_half) + lane guard"]
    repair["Scalar fallback (crate::transcendental / super::scalar)"]
    store["Unaligned store (_mm256_storeu_*)"]
    tail["Tail loop (N % LANES elements via scalar)"]
    sum["sum_f32_block (1x __m256) / sum_f64_block (2x __m256d)"]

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

- **`#[target_feature]` and `unsafe` quarantine:** Inherits `#![allow(unsafe_code)]` from [mod.md](./mod.md). Contains `63` `unsafe fn`s (`50` public, `13` private) all annotated `#[target_feature(enable = "avx2,fma")]`, and `657` `unsafe { ... }` blocks. `#![allow(unused_unsafe)]` is kept for MSRV 1.85 compatibility.
- **Unaligned memory access:** All vector loads/stores use `_mm256_loadu_ps`, `_mm256_loadu_pd`, `_mm256_loadu_si256`, `_mm256_storeu_ps`, `_mm256_storeu_pd`, and `_mm256_storeu_si256`.
- **NaN and `±0.0` `min`/`max` fixups:** `min_f32_fix`, `max_f32_fix`, `min_f64_fix`, and `max_f64_fix` wrap `_mm256_{min,max}_{ps,pd}` with `_mm256_cmp_{ps,pd}`, sign/zero bit masks, and `_mm256_blendv_{ps,pd}` so NaN operands yield the non-NaN operand and `min(-0.0, +0.0) = -0.0`, `max(-0.0, +0.0) = +0.0`.
- **Canonical 8-lane reduction (`BASE = 128`, `CANON_LANES = 8`):** `sum_f32_block` uses a single 8-lane `__m256` accumulator (`acc_v`), directly matching `CANON_LANES = 8`; `sum_f64_block` uses two 4-lane `__m256d` accumulators (`acc0`, `acc1`). Remaining elements fold into `acc[i & 7]` before merging `((acc[0]+acc[4])+(acc[1]+acc[5])) + ((acc[2]+acc[6])+(acc[3]+acc[7]))`.
- **Transcendental fast-path domain guards:**
  - `exp_f32_fast`: finite and `x` in `[-87.0, 87.0]`.
  - `exp_f64_fast`: finite and `x` in `[-700.0, 709.0]` (stays strictly below `1023.5 * ln(2)` so `round(x / ln(2)) <= 1023` yields a finite power of two).
  - `log_f32_fast`: finite, `x > 0.0`, non-subnormal (`((x.to_bits() >> 23) & 0xff) != 0`), excluding `[1.0, 1.5)`.
  - `log_f64_fast`: finite, `x > 0.0`, non-subnormal (`((x.to_bits() >> 52) & 0x7ff) != 0`), excluding `[1.0, 1.5)`.
  - `trig_f32_fast`: finite, `x != 0.0`, `x` in `[-3211.0, 3211.0]`; `sin_f32_slice` and `cos_f32_slice` also fall back when `dst[j].abs() < 0.25`.
  - `trig_f64_fast`: finite, `x != 0.0`, `x` in `[-823543.0, 823543.0]`.
- **64-bit integer gaps in AVX2:** AVX2 lacks packed 64-bit integer multiply and packed signed/unsigned 64-bit min/max, so `mul_i64_slice` and `mul_u64_slice` use scalar `wrapping_mul` loops, `min_i64_slice` uses `_mm256_cmpgt_epi64` + `_mm256_blendv_epi8`, and `min_u64_slice` XOR-biases operands with `i64::MIN` before compare+blend.
- **Bit-exact FMA parity:** `_mm256_fmadd_ps` and `_mm256_fmadd_pd` compute single-rounding fused multiply-add, matching `scalar::fma_f{32,64}_elem` bit-for-bit.

## Connections

- Source: [x86_avx2_fma.rs](../../../../crates/bopix-simd/src/arch/x86_avx2_fma.rs)
- Calls / uses: [scalar.md](./scalar.md) (`min_*_elem`, `max_*_elem`, `abs_*_elem`, `neg_*_elem`, `fma_*_elem`), [`transcendental.rs`](../../../../crates/bopix-simd/src/transcendental.rs), [`coeffs.rs`](../../../../crates/bopix-simd/src/coeffs.rs) (`EXP_COEFF`, `SIN_KERNEL`, `COS_KERNEL`, `PI_OVER_2_*`)
- Used by: Crate overview [README.md](../README.md), [mod.md](./mod.md)
