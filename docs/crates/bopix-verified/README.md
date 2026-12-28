---
title: bopix-verified Crate Overview
crate: bopix-verified
source: crates/bopix-verified/Cargo.toml
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** `bopix-verified` is a pure-math leaf crate implementing IEEE 1788-2015 set-based interval arithmetic (`IntervalF64`, `DecoratedInterval`, `Decoration`, `ExtendedDiv`) and ~106-bit software double-double arithmetic (`DD128`). Compiled with `#![no_std]` and `#![forbid(unsafe_code)]`, it depends only on `bopix-error`, performs zero heap allocation for arithmetic operations, and achieves outward rounding solely through Error-Free Transformations (EFT) rather than hardware rounding-mode switches—guaranteeing bit-identical results on targets such as `wasm32` where rounding-mode control does not exist.

## Crate Attributes & Configuration

- **Attributes:** `#![no_std]`, `#![forbid(unsafe_code)]`, `extern crate alloc;` (used only for `exact_sum_sign` heap spill and `DD128` decimal string rendering).
- **Cargo features:** `default = ["std"]`, `std = ["bopix-error/std"]` ([Cargo.toml](../../../crates/bopix-verified/Cargo.toml)).
- **Dependencies:** `bopix-error` only (workspace dependency), re-exporting `bopix_error::VerifiedError` (`E0551..=E0558`).
- **Workspace lints:** Inherited via `[lints] workspace = true`; test builds allow `clippy::unwrap_used`, `clippy::expect_used`, and `clippy::panic`.
- **MSRV posture:** Portable bit-level `next_up_f64`, `next_down_f64`, and restoring integer `sqrt_f64` keep the crate compatible with Rust 1.85 and independent of target libm implementations.

## Architecture & Module Map

```mermaid
flowchart TD
    ERR["bopix-error::VerifiedError"]
    LIB["lib.rs (Public Facade)"]
    BITS["ieee_bits.rs (Bit-level IEEE 754 Primitives)"]
    EFT["eft.rs (Knuth / Dekker EFT + Canary)"]
    DD["dd128.rs (DD128 ~106-bit Double-Double)"]
    IV["interval.rs (IEEE 1788-2015 IntervalF64 & DecoratedInterval)"]

    BITS --> EFT
    BITS --> DD
    BITS --> IV
    EFT --> DD
    EFT --> IV
    DD --> IV
    ERR --> EFT
    ERR --> DD
    ERR --> IV
    BITS --> LIB
    EFT --> LIB
    DD --> LIB
    IV --> LIB
```

| File | Documentation | Role |
| --- | --- | --- |
| [lib.rs](../../../crates/bopix-verified/src/lib.rs) | [lib.md](./lib.md) | Crate-level contract, `#![no_std]` / `#![forbid(unsafe_code)]` gates, public re-exports |
| [ieee_bits.rs](../../../crates/bopix-verified/src/ieee_bits.rs) | [ieee_bits.md](./ieee_bits.md) | Portable `next_up_f64`, `next_down_f64`, restoring integer `sqrt_f64`, exponent scaling and rounding helpers |
| [eft.rs](../../../crates/bopix-verified/src/eft.rs) | [eft.md](./eft.md) | `two_sum`, `quick_two_sum`, `veltkamp_split`, `two_prod_unscaled`, `two_prod_exact`, `exact_sum_sign`, `sqrt_residual`, `verify_eft_canary` |
| [dd128.rs](../../../crates/bopix-verified/src/dd128.rs) | [dd128.md](./dd128.md) | `#[repr(C)]` `(hi, lo)` double-double arithmetic, multi-limb constants, quadrant reduction, bounded `pown`, decimal I/O |
| [interval.rs](../../../crates/bopix-verified/src/interval.rs) | [interval.md](./interval.md) | `#[repr(C)]` `[lo, hi]` interval arithmetic, 9 sign-class `mul`, strict/hull/extended division, certified transcendentals, decoration lattice |

## Accuracy & Safety Model

1. **Error-Free Transformations instead of rounding-mode switches:** `two_sum` and `two_prod_exact` (backed by the unscaled fast path `two_prod_unscaled` inside `[2^-459, 2^490]`) recover exact rounding residuals, allowing `IntervalF64` to widen endpoints with `next_up_f64` / `next_down_f64` only when a real result falls strictly off a binary64 grid point.
2. **Tight basic ops, conservative certified transcendentals:** Basic operations (`add`, `sub`, `mul`, `div_*`, `sqr`, `sqrt_*`) produce the tightest representable binary64 enclosure. `exp`, `log_*`, `sin`, `cos`, and `pown` (`|exp| >= 3`) evaluate in `DD128` and apply explicit outward-rounded error bounds (`DD_TRANS_REL_BOUND = 2^-90`, `DD_TRIG_ABS_BOUND = 2^-90`, and `DD_MUL_REL_BOUND = 2^-100` compounded per squaring/multiply).
3. **Runtime fast-math defense:** `verify_eft_canary` executes 8 strict IEEE 754 checks and returns `VerifiedError::EftInvariantViolated` if compiler contraction or reassociation breaks EFT identities.
4. **Canonical wire layouts:** `IntervalF64` matches `ScalarKind::IntervalF64` (`[lo, hi]`, 16 bytes, `#[repr(C)]`, wire ID `200`). `DD128` matches `ScalarKind::DoubleDouble128` (`[hi, lo]`, 16 bytes, `#[repr(C)]`, wire ID `201`).

## Connections

- **Upstream dependency:** `bopix-error` (`VerifiedError`).
- **Downstream consumers:** [bopix-iter](../bopix-iter/README.md) consumes `DD128`, `IntervalF64`, and `sqrt_f64` in [scalar_ref.md](../bopix-iter/scalar_ref.md) for scalar reference ufuncs and `matmul_ref_dd128`.
