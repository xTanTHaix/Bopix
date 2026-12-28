---
title: lib.rs — Public Facade & Safety Contract
crate: bopix-verified
source: crates/bopix-verified/src/lib.rs
source_sha256: 54fdacf90243
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [lib.rs](../../../crates/bopix-verified/src/lib.rs) defines the crate-wide compilation guarantees (`#![no_std]`, `#![forbid(unsafe_code)]`), accuracy contract, and public API surface for `bopix-verified`, unifying IEEE 754 bit primitives, Error-Free Transformations, `DD128`, and `IntervalF64` behind a single pure-math leaf interface.

## Inputs & Outputs

| Re-export | Origin Module | Visibility |
| --- | --- | --- |
| `VerifiedError` | `bopix_error::VerifiedError` | `pub use` |
| `eft` (module) | [eft.rs](../../../crates/bopix-verified/src/eft.rs) | `pub mod` |
| `VELTKAMP_SPLITTER`, `quick_two_sum`, `sqrt_residual`, `two_prod_exact`, `two_sum`, `veltkamp_split`, `verify_eft_canary` | `eft` | `pub use` |
| `DD128` | `dd128` (private module) | `pub use` |
| `next_down_f64`, `next_up_f64`, `sqrt_f64` | `ieee_bits` (private module) | `pub use` |
| `DecoratedInterval`, `Decoration`, `ExtendedDiv`, `IntervalF64` | `interval` (private module) | `pub use` |

Internal helpers in `ieee_bits` (`pow2`, `scale_pow2_checked`, `truncate_f64`, `round_nearest_f64`, `floor_f64`, `ceil_f64`, `scalb`, `split_exp`, `sqrt_f64_with_residual_sign`), `eft` (`two_prod_unscaled`, `exact_sum_sign`), and `dd128` (`pown_unsigned`, `pown_unsigned_bounded`) remain `pub(crate)` so callers depend only on audited public contracts.

## Algorithm & Dataflow

`lib.rs` contains no runtime logic; it enforces compile-time module encapsulation and wires the public re-export graph in `O(1)` compile-time cost.

```mermaid
flowchart LR
    MOD_BITS["mod ieee_bits"] --> PUB["pub use surface"]
    MOD_EFT["pub mod eft"] --> PUB
    MOD_DD["mod dd128"] --> PUB
    MOD_IV["mod interval"] --> PUB
    ERR["bopix_error::VerifiedError"] --> PUB
```

## Invariants & Edge Cases

- `#![no_std]` with `extern crate alloc;` guarantees compatibility with bare-metal and `wasm32` targets; `extern crate std;` is gated under `#[cfg(test)]`.
- `#![forbid(unsafe_code)]` cannot be overridden by any submodule.
- Panic-allowing lints (`clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`) are relaxed exclusively under `#[cfg(test)]`.
- Callers are instructed by the module contract to invoke `verify_eft_canary` once during startup so aggressive compiler contraction (`-C llvm-args=-fp-contract=fast`) fails loudly with `VerifiedError::EftInvariantViolated`.

## Connections

- **Internal modules:** [ieee_bits.md](./ieee_bits.md), [eft.md](./eft.md), [dd128.md](./dd128.md), [interval.md](./interval.md).
- **Crate overview:** [README.md](./README.md).
