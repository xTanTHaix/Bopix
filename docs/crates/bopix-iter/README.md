---
title: bopix-iter Crate Overview
crate: bopix-iter
source: crates/bopix-iter/Cargo.toml
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** `bopix-iter` implements `#![no_std]`, `#![forbid(unsafe_code)]` array iterators with joint multi-operand axis coalescing, a three-speed dispatch engine, complete ufunc method semantics (`apply`, `reduce`, `accumulate`, `reduceat`, `outer`, `.at`, `.at_bool`), non-overlapping N-D halo stencil partitioning, and pure-safe golden-truth scalar reference kernels backed by `bopix-verified`.

## Crate Attributes & Configuration

- **Attributes:** `#![no_std]`, `#![forbid(unsafe_code)]`, `extern crate alloc;` ([lib.rs](../../../crates/bopix-iter/src/lib.rs)).
- **Cargo features:** `default = ["std"]`, `std` propagating to `bopix-error/std`, `bopix-mem/std`, `bopix-dtype/std`, `bopix-array/std`, and `bopix-verified/std` ([Cargo.toml](../../../crates/bopix-iter/Cargo.toml)).
- **Dependencies:** `bopix-error`, `bopix-mem`, `bopix-dtype`, `bopix-array`, `bopix-verified`.
- **Workspace lints:** Inherited via `[lints] workspace = true`; test builds allow `clippy::unwrap_used`, `clippy::expect_used`, and `clippy::panic`.

## Three-Speed Dispatch & Fast-Path Architecture

```mermaid
flowchart TD
    IN["ufunc_unary / ufunc_binary"] --> FAST{"Disjoint, same-shape,\nC-contiguous, native-endian?"}
    FAST -- "yes" --> DIRECT["Direct WriteLease Fast Path\n(bypasses CoalescedPlan -> apply_contig)"]
    FAST -- "no" --> PLAN["CoalescedPlan::build_for_fresh_out\n(broadcast, drop size-1 axes, sort, merge)"]
    PLAN --> D{"InnerDispatch"}
    D -- "Empty" --> NOOP["No-op (0 elems)"]
    D -- "Scalar" --> SC["Scalar (1 elem, ElemBuf)"]
    D -- "ContiguousFastPath" --> C["Speed 1: ContiguousFastPath\n(outer coords -> apply_contig)"]
    D -- "BroadcastSplat" --> S["Speed 2: BroadcastSplat\n(apply_splat_lhs/rhs or 4 KiB chunked fill)"]
    D -- "L1BufferedGatherScatter" --> T["Speed 3: L1BufferedGatherScatter\n(32 KiB L1 budget tile gather/apply/scatter)"]
```

Additional specialized fast paths in [ufunc.rs](../../../crates/bopix-iter/src/ufunc.rs) and [scalar_ref.rs](../../../crates/bopix-iter/src/scalar_ref.rs):

- **Direct `WriteLease` scatter/binary paths:** `ufunc_unary` and `ufunc_binary` write directly into disjoint, unique, C-contiguous, native-endian `out` buffers via `try_as_contig_bytes_mut()`; `ufunc_at` (`scatter_at_contig_lease`) and `ufunc_at_bool` (`scatter_at_bool_contig_lease`) hold a single exclusive `WriteLease` across the entire scatter loop when `target` is C-contiguous and disjoint from `values`.
- **`accumulate_contig_prefix` fiber fast path:** When `ufunc_accumulate` detects a contiguous native-endian fiber (`out_axis_stride == 1`, `x_axis_stride == item_size`, `!x_swap`), it calls `ReduceKernel::accumulate_contig_prefix` directly on the slice instead of element-by-element `combine_pair`.
- **8 canonical reduction lanes:** `RefReduce::Add` (and `RefReduce::{Mul, Min, Max}`) uses a deterministic midpoint-split pairwise tree with `REDUCE_BASE_ELEMS = 128` and `CANON_LANES = 8` sequential accumulator lanes inside each leaf block, preparing bit-deterministic parity with Phase 3 SIMD.

## Module Map

| File | Documentation | Role |
| --- | --- | --- |
| [lib.rs](../../../crates/bopix-iter/src/lib.rs) | [lib.md](./lib.md) | Crate attributes, `IterError` re-export, public module and symbol surface |
| [coalesce.rs](../../../crates/bopix-iter/src/coalesce.rs) | [coalesce.md](./coalesce.md) | Joint multi-operand axis coalescing, stride sorting, `InnerDispatch` classification, 64-byte SIMD alignment flag |
| [dispatch.rs](../../../crates/bopix-iter/src/dispatch.rs) | [dispatch.md](./dispatch.md) | Three-speed inner-loop executor (`run_unary`, `run_binary`), `ElemBuf`, `Coords`, `AlignedScratch`, endian swap, L1 gather/scatter |
| [ufunc.rs](../../../crates/bopix-iter/src/ufunc.rs) | [ufunc.md](./ufunc.md) | `UnaryKernel` / `BinaryKernel` / `ReduceKernel` traits, `ufunc_unary`, `ufunc_binary`, `ufunc_reduce`, `ufunc_accumulate`, `ufunc_reduceat`, `ufunc_outer`, `ufunc_at`, `ufunc_at_bool` |
| [scalar_ref.rs](../../../crates/bopix-iter/src/scalar_ref.rs) | [scalar_ref.md](./scalar_ref.md) | `RefUnary`, `RefBinary`, `RefReduce` (8 canonical lanes), `ieee_*_f64`, `matmul_ref_f64`, `matmul_ref_dd128`, `conv_nd_ref_f64` |
| [stencil.rs](../../../crates/bopix-iter/src/stencil.rs) | [stencil.md](./stencil.md) | Non-overlapping interior + `<= 2 * ndim` boundary slab partitioner and `resolve_halo_index` |
| [util.rs](../../../crates/bopix-iter/src/util.rs) | [util.md](./util.md) | Private coordinate odometers, axis/index normalization, checked byte-slice I/O |

## Connections

- **Upstream crates:** `bopix-error` (`IterError`, `ArrayError`, `MemError`), `bopix-mem` (`MemoryGovernor`, `SharedBuffer`), `bopix-dtype` (`DType`, `ScalarKind`, `ScalarValue`, `promote_dtypes`, `swap_element_bytes`), `bopix-array` (`NdArray`, `PadMode`, `DiophantineOracle`, `OverlapVerdict`, `broadcast_shapes`, `checked_numel`, `compute_c_strides`), [bopix-verified](../bopix-verified/README.md) (`DD128`, `IntervalF64`, `sqrt_f64`).
