---
title: "crates/bopix-simd/src/dispatch.rs"
crate: bopix-simd
source: crates/bopix-simd/src/dispatch.rs
source_sha256: 65bf89c38a78
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Implements the crate's 128 public slice-level and aggregate API functions (all flatly re-exported from `lib.rs`). Validates buffer lengths (`E0603`), enforces scoped IEEE exception pre-checks when `ieee_ctx::policy_records_flags()` is active, routes 54 core ops through `crate::arch` (or `arch::scalar` under Miri), and executes the remaining transcendentals/specials lane by lane via `transcendental` and `special`.

## Inputs & Outputs

All 128 public functions validate lengths (`SimdError::InvalidBufferLength`, `E0603`) and accept empty slices (except `sum_*_canonical` which return `f32`/`f64` directly):

- **Tier-dispatched via `crate::arch` (54):**
  - Unchecked `arch_binary!` (34): `add`/`sub`/`mul`/`min`/`max` for `f32`, `f64`, `i32`, `i64`, `u32`, `u64` (30) plus wrapping/zero-on-zero-divisor `div` for `i32`, `i64`, `u32`, `u64` (4).
  - Unchecked `arch_unary!` (8): `abs`, `neg`, `sin`, `cos` for `f32` and `f64`.
  - IEEE-checked `arch` wrappers (8): `div`, `sqrt`, `exp`, `log` for `f32` and `f64` (return `E0601` on `ErrAction::Raise`).
  - Ternary (2): `fma_f32_slice`, `fma_f64_slice` (delegate directly to `arch::fma_*`).
  - Canonical reductions (2): `sum_f32_canonical(&[f32]) -> f32`, `sum_f64_canonical(&[f64]) -> f64`.
- **IEEE-checked scalar slice wrappers (20):** `pow` (binary) and `expm1`, `exp2`, `log1p`, `log2`, `log10`, `asin`, `acos`, `acosh`, `atanh` (unary), each for `f32` and `f64`.
- **Unchecked scalar slice wrappers (50):**
  - `binary_scalar!` (8): `hypot`, `atan2`, `beta`, `betaln` for `f32` and `f64`.
  - `unary_scalar!` (42): `cbrt`, `tan`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `round_rne`, `floor`, `ceil`, `trunc`, `erf`, `erfc`, `gamma`, `lgamma`, `digamma`, `j0`, `j1`, `y0`, `y1`, `expit` for `f32` and `f64`.
- **ML aggregates (4):** `logsumexp_f32(&[f32]) -> Result<f32, SimdError>`, `logsumexp_f64(&[f64]) -> Result<f64, SimdError>` (never fail; `Result` matches the slice-API contract), `softmax_f32_slice` (implemented directly here), and `softmax_f64_slice` (delegates to `special::softmax_f64_slice`).

## Algorithm & Dataflow

- **Length validation:** `check_unary` and `check_binary` run before any write; `fma_*_slice` relies on `arch::fma_*` / `arch::scalar::fma_*` for ternary length checks.
- **Two-pass IEEE pre-check (`precheck_unary_*`, `precheck_binary_*`):** Whenever `policy_records_flags()` is `true` (any class is `Warn` or `Raise`), the checked wrappers scan every lane with a domain/range classifier (`classify_div_*`, `classify_sqrt_*`, `classify_log_*`, `classify_log1p_*`, `classify_exp_*`, `classify_exp2_*`, `classify_expm1_*`, `classify_pow_*`, `classify_unit_domain_*`, `classify_acosh_*`, `classify_atanh_*`) and invoke `record_ieee_flag`. If `Raise` fires, the function returns `Err(SimdError::IeeeException)` (`E0601`) before mutating `dst`. For the 8 `arch`-backed checked ops, recording flags forces `arch::scalar::*` rather than SIMD lanes.
- **Range classifiers:** `classify_div_*` implements IEEE 754-2019 division rules (`±inf / 0` and `qNaN / 0` raise no flag; `0/0` and `inf/inf` raise `INVALID`; finite nonzero `/ 0` raises `DIVIDE_BY_ZERO`). `classify_exp*`, `classify_expm1_*`, `classify_pow_*`, and `classify_div_*` evaluate the scalar kernel during pre-check to detect `OVERFLOW`/`UNDERFLOW`.
- **`softmax_f32_slice`:** Mirrors `special::softmax_f64_slice`: returns `Ok(())` on empty, fills `dst` with `NaN` on any `NaN` or all-`-inf`, splits `1.0 / count_pos_inf` evenly across `+inf` lanes (others `0.0`), and otherwise computes `exp_f32(v - max) / sum`.
- **Miri routing:** All `arch_binary!`, `arch_unary!`, `div`/`sqrt`/`exp`/`log`/`fma`, and `sum_*_canonical` route directly to `crate::arch::scalar::*` under `cfg(miri)`.
- **Complexity:** O(n) time and O(1) auxiliary space (2x work on checked ops when `policy_records_flags()` is `true` because the pre-check pass runs before writing `dst`).

```mermaid
flowchart LR
    call["dispatch::*_slice API (128 fns)"]
    len{"Lengths match?"}
    err_len["Err(InvalidBufferLength E0603)"]
    pol{"Checked op and policy_records_flags()?"}
    pre["precheck_* -> record_ieee_flag"]
    err_ieee["Err(IeeeException E0601, dst untouched)"]
    miri{"cfg(miri) or flagged?"}
    scalar_arch["arch::scalar::*"]
    arch_tier["arch::* (tier dispatch)"]
    scalar_math["transcendental / special loop"]
    ok["Ok(())"]

    call --> len
    len -- "no" --> err_len
    len -- "yes" --> pol
    pol -- "yes" --> pre
    pre -- "Raise" --> err_ieee
    pre -- "ok" --> scalar_arch --> ok
    pol -- "no (arch op)" --> miri
    miri -- "yes" --> scalar_arch
    miri -- "no" --> arch_tier --> ok
    pol -- "no (scalar op)" --> scalar_math --> ok
```

## Invariants & Edge Cases

- **No partial mutation on `Raise`:** Pre-checking all input lanes guarantees `dst` is completely unmodified if any lane triggers `ErrAction::Raise` (`E0601`).
- **Sticky flag ordering:** Because `policy_records_flags()` triggers on `Warn` as well as `Raise`, sticky flags are recorded deterministically per lane on `Warn` policies; on `Raise`, recording stops at the first raising lane.
- **Unchecked `arch` ops:** `add`, `sub`, `mul`, `min`, `max`, `abs`, `neg`, `sin`, `cos`, `fma`, and all integer ops bypass `policy_records_flags()` and dispatch straight to `crate::arch` (or `arch::scalar` under Miri).
- **Double-evaluation trade-off under flags:** `classify_div_*`, `classify_exp*`, `classify_expm1_*`, and `classify_pow_*` execute the arithmetic/transcendental function once in pre-check and once during the output write loop when `Warn`/`Raise` is active. Zero overhead when policy is `IGNORE_ALL` (default).
- **Zero-divisor integer semantics:** `div_{i32,i64,u32,u64}_slice` yield `0` on zero divisors (delegated to `arch`).
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).

## Connections

- Source: [dispatch.rs](../../../crates/bopix-simd/src/dispatch.rs)
- Calls / uses: [arch/mod.md](./arch/mod.md), [arch/scalar.md](./arch/scalar.md), [ieee_ctx.md](./ieee_ctx.md), [transcendental.md](./transcendental.md), [special.md](./special.md), `bopix_error::SimdError` ([types.md](../bopix-error/types.md))
- Used by: [lib.md](./lib.md) (re-exports all 128 functions), [kernels.md](./kernels.md)
