---
title: lib.rs — Public Facade & Re-exports
crate: bopix-iter
source: crates/bopix-iter/src/lib.rs
source_sha256: b202b37c97af
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [lib.rs](../../../crates/bopix-iter/src/lib.rs) establishes the `#![no_std]` and `#![forbid(unsafe_code)]` compilation contract for `bopix-iter`, exposes the five public submodules (`coalesce`, `dispatch`, `scalar_ref`, `stencil`, `ufunc`), keeps `util` crate-private, and re-exports the core types, kernel traits, and entry points.

## Inputs & Outputs

| Visibility | Item | Origin |
| --- | --- | --- |
| `pub mod` | `coalesce`, `dispatch`, `scalar_ref`, `stencil`, `ufunc` | Submodules |
| private `mod` | `util` | Internal helpers |
| `pub use` | `IterError` (`E0501..=E0511`) | `bopix_error::IterError` |
| `pub use` | `CoalescedPlan`, `InnerDispatch`, `L1_TILE_BYTES`, `MAX_TILE_ELEMS`, `MIN_TILE_ELEMS` | `coalesce` |
| `pub use` | `RefBinary`, `RefReduce`, `RefUnary`, `conv_nd_ref_f64`, `ieee_div_f64`, `ieee_mul_f64`, `ieee_sub_f64`, `matmul_ref_dd128`, `matmul_ref_f64` | `scalar_ref` |
| `pub use` | `DomainBox`, `HaloPartition`, `StencilRegion`, `for_each_stencil_site`, `partition_halo_domain`, `resolve_halo_index` | `stencil` |
| `pub use` | `BinaryKernel`, `ReduceKernel`, `UnaryKernel`, `ufunc_accumulate`, `ufunc_at`, `ufunc_at_bool`, `ufunc_binary`, `ufunc_outer`, `ufunc_reduce`, `ufunc_reduceat`, `ufunc_unary` | `ufunc` |

## Algorithm & Dataflow

`lib.rs` performs no runtime computation (`O(1)` compile-time facade).

```mermaid
flowchart LR
    UTIL["mod util (private)"] --> DISP["pub mod dispatch"]
    UTIL --> UF["pub mod ufunc"]
    UTIL --> REF["pub mod scalar_ref"]
    COAL["pub mod coalesce"] --> DISP
    COAL --> UF
    DISP --> UF
    UF --> REF
    ST["pub mod stencil"] --> FACADE["pub use crate root"]
    COAL --> FACADE
    UF --> FACADE
    REF --> FACADE
    ERR["bopix_error::IterError"] --> FACADE
```

## Invariants & Edge Cases

- `#![no_std]` with `extern crate alloc;` guarantees no accidental `std` dependency.
- `#![forbid(unsafe_code)]` forbids `unsafe` across every submodule.
- `clippy::unwrap_used`, `clippy::expect_used`, and `clippy::panic` are allowed only under `#[cfg(test)]`.
- `dispatch` is `pub mod`, though its internal execution entry points (`run_unary`, `run_binary`) and `ElemBuf` are `pub(crate)`.

## Connections

- **Internal modules:** [coalesce.md](./coalesce.md), [dispatch.md](./dispatch.md), [scalar_ref.md](./scalar_ref.md), [stencil.md](./stencil.md), [ufunc.md](./ufunc.md), [util.md](./util.md).
- **Crate overview:** [README.md](./README.md).
