---
title: lib.rs — Crate Root & Public API
crate: bopix-array
source: crates/bopix-array/src/lib.rs
source_sha256: 9bddc4b79616
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [lib.rs](../../../crates/bopix-array/src/lib.rs) defines the crate-level safety attributes (`#![no_std]`, `#![forbid(unsafe_code)]`), declares all 18 private submodules (with `extern crate alloc`), and establishes the flat public re-export surface of `bopix-array`.

## Inputs & Outputs

- **Crate Attributes:** `#![no_std]`, `#![forbid(unsafe_code)]`, and `#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]`.
- **Re-exported Public Types, Traits, Constants, and Functions:**
  - Assignment (`assign`): `assign_inplace_strict`, `assign_with_overlap_guard`
  - Bitwise (`bitwise`): `BitOrder`
  - Broadcasting (`broadcast`): `broadcast_arrays`, `broadcast_shapes`
  - Layout dimensions (`dims`): `INLINE_RANK`, `LayoutDims`, `SmallDims`, `SmallStrides`, `checked_numel`
  - Scalar element trait (`element`): `ScalarElement`
  - Factories (`factories`): `MeshIndexing`
  - Flags (`flags`): `ArrayFlags`, `compute_flags`
  - Indexing (`indexing`): `SliceArg`
  - Manipulation (`manip`): `PadMode`
  - Core array (`ndarray`): `NdArray`
  - Phase 1 overlap (`overlap`): `OverlapOracle`, `OverlapStatus`, `check_overlap_l1_l2`
  - Phase 2 overlap (`overlap_l3`): `BufferRegion`, `DEFAULT_SOLVER_MAX_NODES`, `DiophantineConfig`, `DiophantineOracle`, `IntervalOverlapIndex`, `OpAccessPattern`, `OverlapDecision`, `OverlapVerdict`, `check_overlap`
  - Set operations (`setops`): `UniqueResult`
  - Span & stride helpers (`span`): `ByteSpan`, `compute_byte_span`, `compute_c_strides`, `compute_f_strides`
  - String storage (`string_arena`): `StringArena`
- **Internal-only module:** `stepper` has no public re-exports.

## Algorithm & Dataflow

`lib.rs` contains no runtime logic or allocations (`O(1)` compile-time module wiring). Keeping all submodules private ensures callers depend solely on the curated flat API rather than internal helpers such as `SmallAxisBuf`, `copy_with_coords`, or `coord_byte_offset`.

## Invariants & Edge Cases

- `#![forbid(unsafe_code)]` cannot be overridden by any submodule in `bopix-array`.
- `#![no_std]` with `extern crate alloc` keeps the crate usable in non-`std` environments when the `std` feature is disabled.
- All `NdArray` methods live in `impl NdArray` blocks spread across feature modules (`ndarray`, `factories`, `broadcast`, `indexing`, `reshape`, `manip`, `bitwise`, `setops`, `assign`) and are automatically available wherever `bopix_array::NdArray` is imported.
- Note on doc comment: the top-level doc comment in [lib.rs](../../../crates/bopix-array/src/lib.rs) mentions "Layer-1/2 overlap guards", while the module also declares and re-exports the Phase 2 Layer-3 solver from `overlap_l3` and safe assignment functions from `assign`.

## Connections

- Crate overview: [README.md](./README.md)
- Re-exports symbols from all submodules except [stepper.md](./stepper.md): [assign.md](./assign.md), [bitwise.md](./bitwise.md), [broadcast.md](./broadcast.md), [dims.md](./dims.md), [element.md](./element.md), [factories.md](./factories.md), [flags.md](./flags.md), [indexing.md](./indexing.md), [manip.md](./manip.md), [ndarray.md](./ndarray.md), [overlap.md](./overlap.md), [overlap_l3.md](./overlap_l3.md), [reshape.md](./reshape.md), [setops.md](./setops.md), [span.md](./span.md), [string_arena.md](./string_arena.md).
