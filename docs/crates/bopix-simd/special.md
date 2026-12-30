---
title: "crates/bopix-simd/src/special.rs"
crate: bopix-simd
source: crates/bopix-simd/src/special.rs
source_sha256: b64c6043e180
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Pure-Rust, `#![no_std]`, allocation-free implementations of 14 special and ML aggregate functions (27 public symbols covering `f64`/`f32` plus `softmax_f64_slice`). Uses Clenshaw Chebyshev evaluation, `DD128` Laplace continued fractions, `DD128` Stirling/digamma/Bessel ascending series, and phase-folded Hankel asymptotics without `unsafe` or `std` float intrinsics.

## Inputs & Outputs

27 `pub fn` items (`f32` variants promote inputs to `f64` and round back, except `logsumexp_f32` which accumulates `exp_f64(... ) as f32` into an `f32` sum):

- **Error functions (4):** `erf_f64`, `erf_f32`, `erfc_f64`, `erfc_f32`.
- **Gamma family (10):** `gamma_f64`, `gamma_f32`, `lgamma_f64`, `lgamma_f32`, `digamma_f64`, `digamma_f32`, `beta_f64`, `beta_f32`, `betaln_f64`, `betaln_f32`.
- **Bessel functions (8):** `j0_f64`, `j0_f32`, `j1_f64`, `j1_f32`, `y0_f64`, `y0_f32`, `y1_f64`, `y1_f32`.
- **ML aggregates (5):** `logsumexp_f64(&[f64]) -> f64`, `logsumexp_f32(&[f32]) -> f32`, `expit_f64`, `expit_f32`, `softmax_f64_slice(&[f64], &mut [f64]) -> Result<(), SimdError>` (`E0603` on length mismatch). *Note:* `softmax_f32_slice` lives in [dispatch.md](./dispatch.md), not here.

## Algorithm & Dataflow

- **`erf` / `erfc`:**
  - `erf_positive`: for `x <= 2`, evaluates `x * clenshaw(&ERF_KERNEL_CHEB, x²/2 - 1)`; for `(2, 6)`, evaluates `1 - erfc_positive(x)`; for `>= 6`, returns `1.0`.
  - `erfc_positive`: uses four Chebyshev panels for `erfcx` (`[0, 1]` `ERFCX_LOW_CHEB`, `(1, 2]` `ERFCX_HIGH_CHEB`, `(2, 4]` `ERFCX_MID_A_CHEB`, `(4, 6]` `ERFCX_MID_B_CHEB`), multiplying by `exp_f64(-x²)` on `[0, 2]` and `DD128` `exp(-x²)` on `(2, 6]`. For `x > 6.0`, calls `erfc_tail_dd` using the `DD128` Laplace continued fraction `erfcx_cf_dd` (`40` steps on `(6, 8]`, `32` steps above `8`), shifting `exp(-x²)` up by `2^64` for `x ∈ (26.5, 27.5]` and returning `0.0` for `x > 27.5`.
- **`gamma` / `lgamma` / `digamma` / `beta` / `betaln`:**
  - `lgamma_dd_general`: shifts `y` up to `>= 20` accumulating `ln(x + j)` in `DD128`, then evaluates the 9-term local `STIRLING_SERIES` in `1/y²`. Negative non-integers apply Euler reflection with `sin_pi` (exact zero at integers).
  - `digamma_dd`: shifts `y` up to `>= 16` subtracting `1/y` in `DD128`, then evaluates the 7-term local `DIGAMMA_SERIES`. Negative non-integers reflect via `sin_pi(0.5 - x) / sin_pi(x)` so half-integers give exact zero cotangent.
  - `beta_f64` / `betaln_f64`: compute `lgamma(a) + lgamma(b) - lgamma(a + b)` in `DD128` without rounding `a + b` back to `f64` first, with explicit handling for `±inf`, `±0`, and negative-integer poles.
- **Bessel `j0` / `j1` / `y0` / `y1`:** For `|x| <= BESSEL_SERIES_LIMIT` (`24.0`), evaluates up to 200-term `DD128` ascending power/harmonic series (stopping when `|term.hi()| < 1e-34`) to eliminate alternating-sign cancellation. For `x > 24.0`, `bessel_asymptotic` evaluates the Hankel expansion (up to 64 terms, optimal-truncation stop on growth or `< 1e-23`) with phase offsets `π/4` and `3π/4` folded algebraically into `sin_cos_xy(x)`.
- **`logsumexp` / `expit` / `softmax_f64_slice`:** `logsumexp` shifts by slice max (empty -> `-inf`). `expit` splits at `x >= 0` (`1/(1+e^-x)`) vs `x < 0` (`e^x/(1+e^x)`) to preserve subnormal tail down to `exp(-745.133...)`. `softmax_f64_slice` handles length mismatch (`E0603`), empty slices (`Ok(())`), any `NaN` or all-`-inf` (fills `dst` with `NaN`), and one or more `+inf` (uniform `1 / count_pos_inf` across `+inf` entries and `0.0` elsewhere).

```mermaid
flowchart LR
    in_x["x (or a, b, or slice)"]
    erf["erf / erfc (Chebyshev + DD128 CF)"]
    gam["gamma / lgamma / digamma / beta (DD128 Stirling)"]
    bes["j0 / j1 / y0 / y1 (DD128 series / Hankel)"]
    ml["logsumexp / expit / softmax_f64_slice"]
    deps["coeffs + transcendental + DD128"]
    out["f64 / f32 / Result<(), SimdError>"]

    in_x --> erf --> out
    in_x --> gam --> out
    in_x --> bes --> out
    in_x --> ml --> out
    deps --> erf
    deps --> gam
    deps --> bes
    deps --> ml
```

## Invariants & Edge Cases

- **`erfc` switching boundary:** `erfc_positive` uses four Chebyshev panels across `[0, 6]` and switches to the `DD128` Laplace continued fraction `erfc_tail_dd(x, 40)` at `x > 6.0` (`32` steps above `8.0`, returning `0.0` above `27.5`), matching its module header comment.
- **Poles & infinities:** `gamma(0.0) = +inf`, `gamma(-0.0) = -inf`, `gamma(-n) = NaN`, `lgamma(-n) = +inf`, `digamma(0.0) = -inf`, `digamma(-0.0) = +inf`, `y0(0)/y1(0) = -inf`, `y0(x<0)/y1(x<0) = NaN`. `beta(0.0, 2.0) = +inf`, `beta(-0.0, 2.0) = -inf`, `beta(-1.0, 2.0) = NaN`, `beta(-0.5, -0.5) = 0.0`.
- **Single-pass `NaN` propagation:** `logsumexp` returns `NaN` if any element is `NaN`; `softmax_f64_slice` fills the entire `dst` slice with `NaN` if any input is `NaN` or all inputs are `-inf`.
- **No `unsafe`:** Contains zero `unsafe` blocks (the single `unsafe` token is in a doc comment); inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).
- **Unit tests (9):** `erf_known_values`, `erfc_tail_accurate`, `gamma_poles`, `bessel_special_values`, `logsumexp_softmax_basic`, `expit_extremes`, `beta_signs_poles_and_infinities`, `softmax_handles_infinities`, and `erfc_transition_near_eight`.

## Connections

- Source: [special.rs](../../../crates/bopix-simd/src/special.rs)
- Calls / uses: [coeffs.md](./coeffs.md) (`ERF_KERNEL_CHEB`, `ERFCX_{LOW,HIGH,MID_A,MID_B}_CHEB`, `EULER_GAMMA`, `LN_SQRT_2PI_{HI,LO}`, test `SQRT_PI`), [transcendental.md](./transcendental.md) (`exp_f64`, `log_f64`, `sin_cos_xy`, `sqrt_f64`, `round_rne_f64`, `trunc_f64`), `bopix_verified::DD128` ([dd128.md](../bopix-verified/dd128.md)), `bopix_error::SimdError` ([types.md](../bopix-error/types.md))
- Used by: [dispatch.md](./dispatch.md), [kernels.md](./kernels.md)
