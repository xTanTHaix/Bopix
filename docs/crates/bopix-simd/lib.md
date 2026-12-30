---
title: "crates/bopix-simd/src/lib.rs"
crate: bopix-simd
source: crates/bopix-simd/src/lib.rs
source_sha256: c9729110a03c
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Crate root for `bopix-simd`, compiling under `#![no_std]` with `extern crate alloc` (plus `extern crate std` when feature `std` is enabled) and `#![deny(unsafe_code)]`. It exposes all 10 submodules publicly and flatly re-exports 156 items spanning tier detection, scoped IEEE error context, batch low-precision float conversion, slice dispatch APIs, and `bopix-iter` plug-in kernels.

## Inputs & Outputs

No functions, traits, or types are defined directly in `lib.rs`.

Public submodules:

- `pub mod` [arch](./arch/mod.md), [coeffs](./coeffs.md), [detect](./detect.md), [dispatch](./dispatch.md), [float_batch](./float_batch.md), [ieee_ctx](./ieee_ctx.md), [kernels](./kernels.md), [range_reduce](./range_reduce.md), [special](./special.md), [transcendental](./transcendental.md).

Flat crate-root re-exports (156 total):

- From [detect.md](./detect.md) (6 items): `SimdTier`, `detected_tier`, `effective_tier`, `is_tier_available`, `tier_name`, `with_simd_tier`.
- From [dispatch.md](./dispatch.md) (128 items): all 128 public slice and aggregate functions (`add`/`sub`/`mul`/`div`/`min`/`max` for `f32`/`f64`/`i32`/`i64`/`u32`/`u64`, `abs`/`neg`/`sqrt`/`fma` and `sin`/`cos`/`tan`/`asin`/`acos`/`atan`/`atan2`, `exp`/`exp2`/`expm1`/`log`/`log2`/`log10`/`log1p`, `pow`/`cbrt`/`hypot`, `sinh`/`cosh`/`tanh`/`asinh`/`acosh`/`atanh`, `round_rne`/`floor`/`ceil`/`trunc`, `erf`/`erfc`/`gamma`/`lgamma`/`digamma`/`beta`/`betaln`/`j0`/`j1`/`y0`/`y1`/`expit`/`logsumexp`/`softmax`, and `sum_f32_canonical`/`sum_f64_canonical`).
- From [float_batch.md](./float_batch.md) (8 items): `bf16_to_f32_slice`, `f16_to_f32_slice`, `f32_to_bf16_slice`, `f32_to_f16_slice`, `f32_to_fp8_e4m3fn_slice`, `f32_to_fp8_e5m2_slice`, `fp8_e4m3fn_to_f32_slice`, `fp8_e5m2_to_f32_slice`.
- From [ieee_ctx.md](./ieee_ctx.md) (8 items): `ErrAction`, `IeeeErrorGuard`, `IeeeErrorPolicy`, `IeeeFlags`, `clear_ieee_flags`, `current_ieee_flags`, `enter_ieee_policy`, `record_ieee_flag`.
- From [kernels.md](./kernels.md) (6 items): `SimdBinaryKernel`, `SimdBinaryOp`, `SimdReduceKernel`, `SimdReduceOp`, `SimdUnaryKernel`, `SimdUnaryOp`.

## Algorithm & Dataflow

`lib.rs` performs compile-time module assembly and flat re-exporting only (O(1), zero runtime overhead).

```mermaid
flowchart LR
    root["bopix_simd (lib.rs)"]
    mods["10 pub mod declarations"]
    re_detect["detect (6 items)"]
    re_dispatch["dispatch (128 items)"]
    re_float["float_batch (8 items)"]
    re_ieee["ieee_ctx (8 items)"]
    re_kernels["kernels (6 items)"]
    api["Crate-root API (156 re-exports + 10 modules)"]

    root --> mods
    root --> re_detect
    root --> re_dispatch
    root --> re_float
    root --> re_ieee
    root --> re_kernels
    re_detect --> api
    re_dispatch --> api
    re_float --> api
    re_ieee --> api
    re_kernels --> api
```

## Invariants & Edge Cases

- `#![no_std]` with unconditional `extern crate alloc`; `extern crate std` is compiled only under `#[cfg(feature = "std")]`.
- `#![deny(unsafe_code)]` (not `forbid`): enforces safe code across the crate while permitting [arch/mod.md](./arch/mod.md) to declare `#![allow(unsafe_code)]` as the single quarantine boundary.
- Unlike `bopix-error`, submodules remain `pub mod`, so callers can also access `coeffs`, `range_reduce`, `special`, `transcendental`, and `arch` directly.
- Every single one of `dispatch`'s 128 public functions is re-exported at the crate root; scalar helpers in `transcendental`, `special`, `range_reduce`, and `coeffs` are accessed through their submodules rather than the root.

## Connections

- Source: [lib.rs](../../../crates/bopix-simd/src/lib.rs)
- Calls / uses: All 10 submodules ([arch/mod.md](./arch/mod.md), [coeffs.md](./coeffs.md), [detect.md](./detect.md), [dispatch.md](./dispatch.md), [float_batch.md](./float_batch.md), [ieee_ctx.md](./ieee_ctx.md), [kernels.md](./kernels.md), [range_reduce.md](./range_reduce.md), [special.md](./special.md), [transcendental.md](./transcendental.md))
- Used by: Crate overview [README.md](./README.md)
