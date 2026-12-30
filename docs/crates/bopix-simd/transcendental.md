---
title: "crates/bopix-simd/src/transcendental.rs"
crate: bopix-simd
source: crates/bopix-simd/src/transcendental.rs
source_sha256: 26e43ede9a5c
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Pure-Rust, `#![no_std]` IEEE-faithful scalar transcendental and rounding library providing 59 public functions (plus 2 range-reduction re-exports) evaluated with plain binary64/binary32 arithmetic, EFT helpers (`two_prod`, `two_sum`), `bopix_verified::DD128`, and `range_reduce` so outputs stay identical across `x86_64`, `aarch64`, `wasm32`, and Miri.

## Inputs & Outputs

59 `pub fn` items (all `f32` variants widen inputs to `f64` for accuracy and round back, except rounding helpers `round_rne_f32`/`floor_f32`/`ceil_f32`/`trunc_f32` which operate directly on `f32` bits):

- **Rounding (8):** `round_rne_f64`, `round_rne_f32`, `floor_f64`, `ceil_f64`, `trunc_f64`, `floor_f32`, `ceil_f32`, `trunc_f32`.
- **Square root (2):** `sqrt_f64`, `sqrt_f32` (delegate to `bopix_verified::sqrt_f64`).
- **Exponentials (7):** `exp_f64`, `exp_f64_checked -> Result<f64, SimdError>`, `exp_f32`, `expm1_f64`, `expm1_f32`, `exp2_f64`, `exp2_f32`.
- **Logarithms (9):** `log_f64`, `log_f64_checked -> Result<f64, SimdError>`, `log_f32`, `log1p_f64`, `log1p_f32`, `log2_f64`, `log2_f32`, `log10_f64`, `log10_f32`.
- **Power & roots (6):** `pow_f64`, `pow_f32`, `cbrt_f64`, `cbrt_f32`, `hypot_f64`, `hypot_f32`.
- **Trigonometric & inverse trig (14):** `sin_f64`, `cos_f64`, `sin_f32`, `cos_f32`, `tan_f64`, `tan_f32`, `atan_f64`, `atan_f32`, `acos_f64`, `acos_f32`, `asin_f64`, `asin_f32`, `atan2_f64`, `atan2_f32`.
- **Hyperbolic & inverse hyperbolic (12):** `sinh_f64`, `sinh_f32`, `cosh_f64`, `cosh_f32`, `tanh_f64`, `tanh_f32`, `asinh_f64`, `asinh_f32`, `acosh_f64`, `acosh_f32`, `atanh_f64`, `atanh_f32`.
- **Shared trig pair helper (1):** `sin_cos_xy(x: f64) -> (f64, f64)` (used by [special.md](./special.md)).

Re-exports (2): `pub use crate::range_reduce::{reduce_f32 as reduce_trig_f32, reduce_f64 as reduce_trig_f64};`.

## Algorithm & Dataflow

- **EFT & scaling helpers (private):** `two_prod` (Dekker/Veltkamp split with `SPLITTER = 2^27 + 1`, avoiding FMA for `wasm32` bit-identity), `two_sum` (Knuth `TwoSum`), `ldexp` (iterative multiply by exact `2^1023`/`2^-1022` preserving subnormal gradual underflow), `split_exp` (normalizes subnormals by `2^54`), and Horner evaluator `poly_f64`.
- **`exp`/`expm1`/`exp2`:** Argument reduction `x = k*ln(2) + r` with 3-part `LN2_HI`/`LN2_LO`/`LN2_LO2` (`residual < 6e-43`), Horner evaluation of `EXP_COEFF` or `EXPM1_DIV_X` (degree 12), and `ldexp` scaling. `expm1` uses `x * P(x)` directly for `|x| < 1e-5`.
- **`log`/`log1p`/`log2`/`log10`:** Reduces `x` into `m ∈ [sqrt(1/2), sqrt(2)]` via `split_exp`; evaluates `log1p_core(t)` using the 14-term `atanh` series `2 s (1 + s²/3 + ...)` with `s = t / (2 + t)` (residual correction on `s`, plain `f64` tail `k = 13..=3`, compensated Horner for `k = 2..=0`), then compensates `e * ln(2)`. `log2` and `log10` evaluate `DD128::from_f64(x).log().div(...)` so exact powers land on integers.
- **`pow_f64`:** Handles IEEE 754-2019 special cases (`pow(±1, ±inf) = 1`, `pow(x, ±0) = 1`, `pow(1, NaN) = 1`, signed-zero odd/even parity, finite `|y| >= 2^53` treated as even integer). Small integer exponents (`|y| <= 4096`) use `ldexp(1.0, e)` for `|x| == 2` (`-1074..=1023`) or `DD128::pown` (falling back to `DD128::exp(y * ln |x|)` if `1 / |x|^|y|` spuriously underflows for subnormal targets such as `10^-320`).
- **`cbrt`/`hypot`:** `cbrt_f64` adjusts `e mod 3`, starts from linear seed `1 + (m - 1)/3`, and runs 8 Newton steps `(2y + m/y²)/3`. `hypot_f64` scales by `max(|x|, |y|)` before `sqrt_f64(1 + (lo/hi)²)`.
- **Trig / hyperbolic:** `sin`/`cos`/`tan`/`sin_cos_xy` reduce through `range_reduce::reduce_f64` and evaluate `SIN_KERNEL`/`COS_KERNEL` on `z = r²`. `atan` halves with `t / (1 + sqrt(1 + t²))` (up to 8 times) until `|t| <= 0.25`, then evaluates `ATAN_KERNEL`. `asin`/`acos` use `sqrt((1 - |x|)(1 + |x|))` to avoid cancellation near `±1` and route through `atan2_impl`. `sinh`/`cosh`/`tanh` build on `expm1_f64` (with half-argument `exp_f64(0.5 * |x|)` in `(709.78, 710.48]` to avoid premature overflow). `asinh`/`acosh`/`atanh` build on `log1p_f64`.

```mermaid
flowchart LR
    in_v["x: f64 / f32 (or y, x)"]
    rr["range_reduce::reduce_f64"]
    coeffs["coeffs (EXP/EXPM1/SIN/COS/ATAN/LN10)"]
    dd["bopix_verified (DD128, sqrt_f64)"]
    ieee["ieee_ctx::record_ieee_flag (_checked only)"]
    out["Result (<= 2 ULP target; Result on _checked)"]

    in_v --> rr --> out
    in_v --> coeffs --> out
    in_v --> dd --> out
    in_v --> ieee --> out
```

## Invariants & Edge Cases

- **Accuracy & error policy:** Module docs state a `<= 2 ULP` target; only `exp_f64_checked` and `log_f64_checked` call `record_ieee_flag` (`OVERFLOW`/`UNDERFLOW` or `INVALID`/`DIVIDE_BY_ZERO`). Plain variants never trap.
- **No `std` float intrinsics or FMA:** Avoids `f64::sqrt`, `mul_add`, and `powi` so `x86_64`, `aarch64`, `wasm32`, and Miri match without target-dependent rounding differences.
- **Signed zero preservation:** `round_rne`, `trunc`, `sin`, `tan`, `atan`, `asin`, `sinh`, `tanh`, `asinh`, `atanh`, and `atan2` preserve `-0.0` per IEEE 754-2019; `hypot(±0.0, ±0.0)` returns `+0.0`.
- **No `unsafe`:** Contains zero `unsafe` blocks (the single `unsafe` token is in a doc comment); inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).
- **Unit tests (5):** `rounding_helpers_match_expected`, `exp_log_smoke`, `trig_quadrants`, `atan2_special_cases`, and `pow_ieee_754_2019_edges`.

## Connections

- Source: [transcendental.rs](../../../crates/bopix-simd/src/transcendental.rs)
- Calls / uses: [coeffs.md](./coeffs.md), [range_reduce.md](./range_reduce.md), [ieee_ctx.md](./ieee_ctx.md), `bopix_verified::{DD128, sqrt_f64}` ([dd128.md](../bopix-verified/dd128.md), [ieee_bits.md](../bopix-verified/ieee_bits.md)), `bopix_error::SimdError` ([types.md](../bopix-error/types.md))
- Used by: [dispatch.md](./dispatch.md), [kernels.md](./kernels.md), [special.md](./special.md), [arch/scalar.md](./arch/scalar.md), and all five vector backends ([x86_sse42.md](./arch/x86_sse42.md), [x86_avx2_fma.md](./arch/x86_avx2_fma.md), [x86_avx512.md](./arch/x86_avx512.md), [aarch64_neon.md](./arch/aarch64_neon.md), [wasm_simd128.md](./arch/wasm_simd128.md))
