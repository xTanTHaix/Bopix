---
title: "crates/bopix-simd/src/coeffs.rs"
crate: bopix-simd
source: crates/bopix-simd/src/coeffs.rs
source_sha256: 1ec5309324b1
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Holds 36 clean-room numeric constants, multi-precision trigonometric range-reduction tables, polynomial/Chebyshev approximations, and Lanczos gamma coefficients (all generated fresh with mpmath 1.4.1 on `2026-12-28T17:46:04Z` except the published Lanczos series and standard math constants), plus `verify_coeff_tables()` for runtime self-checking (`E0607`).

## Inputs & Outputs

36 `pub const` items:

- **Cody-Waite `π/2` limbs (6):**
  - `f64`: `PI_OVER_2_HI: f64` (22 trailing zero mantissa bits), `PI_OVER_2_MID: f64` (22 trailing zero bits), `PI_OVER_2_LOW: f64`.
  - `f32`: `PI_OVER_2_F32_HI: f32` (16 trailing zero bits), `PI_OVER_2_F32_MID: f32` (12 trailing zero bits), `PI_OVER_2_F32_LOW: f32`.
- **Payne-Hanek fixed-point constants (4):** `INV_TWO_OVER_PI: [u64; 19]` (1216 fractional bits of `2/π`, MSB-first), `PI_OVER_2_128_HI: u64`, `PI_OVER_2_128_LO: u64` (Q4.124), `PI_OVER_2_256_LE: [u64; 4]` (Q4.252, little-endian limbs).
- **Transcendental kernels (6):** `EXP_COEFF: [f64; 13]` (deg 12, max err `4.47e-19`), `EXPM1_DIV_X: [f64; 13]` (deg 12, `1.19e-18`), `LOG1P_DIV_T: [f64; 17]` (deg 16, `2.24e-14`), `SIN_KERNEL: [f64; 8]` (deg 7 in `x²`, `5.66e-18`), `COS_KERNEL: [f64; 9]` (deg 8 in `x²`, `8.02e-19`), `ATAN_KERNEL: [f64; 11]` (deg 10 in `t²`, `8.53e-19`).
- **Error-function tables (7):** `ERF_POLY: [f64; 23]` (deg 22, `[0, 2]`), `ERF_KERNEL_CHEB: [f64; 18]` (`z = x² ∈ [0, 4]`, rel `2.74e-18`), `ERFCX_LOW_CHEB: [f64; 18]` (`[0, 1]`, `9.69e-18`), `ERFCX_HIGH_CHEB: [f64; 16]` (`[1, 2]`, `2.13e-17`), `ERFCX_MID_A_CHEB: [f64; 18]` (`[2, 4]`, `7.57e-17`), `ERFCX_MID_B_CHEB: [f64; 16]` (`[4, 6]`, `2.24e-17`), `ERFCX_MID_C_CHEB: [f64; 16]` (`[6, 8]`, `2.63e-19`).
- **Double-double log constants (4):** `LN_SQRT_2PI_HI: f64`, `LN_SQRT_2PI_LO: f64`, `LN10_HI: f64`, `LN10_LO: f64`.
- **Bessel and Lanczos tables (6):** `J0_POLY: [f64; 21]` (`[0, 8]`), `J1_POLY: [f64; 22]` (`[0, 8]`), `Y0K_POLY: [f64; 19]` (`[0.25, 8]`), `Y1K_POLY: [f64; 19]` (`[0.25, 8]`), `LANCZOS_G: f64` (`7.0`), `LANCZOS_COEFF: [f64; 9]`.
- **Scalar constants (3):** `EULER_GAMMA: f64`, `SQRT_PI: f64`, `LN_2: f64`.

Public function:

- `pub fn verify_coeff_tables() -> Result<(), bopix_error::SimdError>`: runs all internal invariants across the 36 constants and returns `SimdError::CoeffValidationFailed { table }` (`E0607`) naming the first failing table.

## Algorithm & Dataflow

`verify_coeff_tables()` executes four validation stages sequentially using `while` loops (`no_std`, zero allocation, O(1) fixed work):

- **`check_cody_waite()`:** verifies finiteness, zero low mantissa alignment bits (`>= 20` bits for `f64` `HI`/`MID`, `>= 12` bits for `f32` `HI`/`MID`), and reconstruction error against `core::f64::consts::FRAC_PI_2` (`< 1e-15`) and `core::f32::consts::FRAC_PI_2` (`< 1e-6`).
- **`check_payne_hanek_constants()`:** verifies `INV_TWO_OVER_PI` length (`19`), accuracy vs `FRAC_2_PI` (`< 1e-16`), `PI_OVER_2_128_{HI,LO}` consistency with `PI_OVER_2_256_LE`, and performs an exact 4x4 `u64` limb multiplication of Q4.252 `π/2` by Q0.256 `2/π` checking the 512-bit product lies in `(2^508 - 2^257, 2^508)`.
- **Polynomial & Chebyshev checks (`check_poly_table`, `check_cheb_table`):** verify expected lengths, all entries finite, non-zero first and last entries, leading-term sanity bounds, and strict monotone magnitude decay (`|c[i]| < |c[i-1]|`) across all 6 Chebyshev tables.
- **Scalar & double-double checks:** verify `LN_SQRT_2PI`, `LN10`, `LN_2`, `EULER_GAMMA` within `< 1e-15` and `SQRT_PI^2 - π < 1e-14`.

```mermaid
flowchart LR
    call["verify_coeff_tables()"]
    cw["check_cody_waite() (f64/f32 limbs)"]
    ph["check_payne_hanek_constants() (4x4 limb mul)"]
    poly["check_poly_table + check_cheb_table (decay)"]
    sc["Scalar / double-double checks"]
    ok["Ok(())"]
    err["Err(CoeffValidationFailed E0607)"]

    call --> cw --> ph --> poly --> sc --> ok
    cw -- "fail" --> err
    ph -- "fail" --> err
    poly -- "fail" --> err
    sc -- "fail" --> err
```

## Invariants & Edge Cases

- **Clean-room provenance:** Module header states tables were fitted fresh via dev-only `tools/gen_coeffs.py` (mpmath 1.4.1, UTC `2026-12-28T17:46:04Z`, not shipped) rather than copied from `fdlibm`/`glibc`/`cephes`/`sleef`/`libm`; `LANCZOS_COEFF` is noted as the published Lanczos (1964) series.
- **Active vs retained tables:** All 36 constants are validated by `verify_coeff_tables()`. Not every table is currently imported by `special.rs` or `transcendental.rs` — for example, `transcendental.rs` uses an EFT-compensated `atanh` series instead of `LOG1P_DIV_T`, and `special.rs` uses `DD128` Stirling/digamma/Bessel series and a Laplace continued fraction for `erfcx` (`x > 6.0`) instead of `ERF_POLY`, `ERFCX_MID_C_CHEB`, `J0_POLY`, `J1_POLY`, `Y0K_POLY`, `Y1K_POLY`, and `LANCZOS_COEFF`.
- **No `powi` in verification/tests:** Uses exact IEEE power-of-two bit patterns (`0x3BF0_0000_0000_0000` for `2^-64`, `0x37F0_0000_0000_0000` for `2^-128`) so Miri matches native rounding.
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).
- **Unit tests (5):** `two_over_pi_leading_limb_matches_double`, `cody_waite_hi_has_20_trailing_zero_bits`, `f32_cody_waite_hi_has_12_trailing_zero_bits`, `pi_over_2_limbs_reconstruct`, and `verify_coeff_tables_passes_and_fixed_point_limbs_align`.

## Connections

- Source: [coeffs.rs](../../../crates/bopix-simd/src/coeffs.rs)
- Calls / uses: `bopix_error::SimdError` ([types.md](../bopix-error/types.md))
- Used by: [range_reduce.md](./range_reduce.md), [transcendental.md](./transcendental.md), [special.md](./special.md), and SIMD backends ([x86_sse42.md](./arch/x86_sse42.md), [x86_avx2_fma.md](./arch/x86_avx2_fma.md), [x86_avx512.md](./arch/x86_avx512.md), [aarch64_neon.md](./arch/aarch64_neon.md), [wasm_simd128.md](./arch/wasm_simd128.md))
