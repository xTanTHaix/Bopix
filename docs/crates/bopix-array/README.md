---
title: bopix-array Engineering Wiki
crate: bopix-array
source: crates/bopix-array/src
status: active
phase: P1+P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** `bopix-array` is the `#![no_std]` (`extern crate alloc`) and `#![forbid(unsafe_code)]` strided N-dimensional array core of Bopix. It pairs 64-byte-aligned copy-on-write storage from `bopix-mem` and typed metadata from `bopix-dtype` with inline 8-axis stack descriptors (`INLINE_RANK = 8`), zero-copy views (slicing, broadcasting, permutations, chunk-coalescing reshape, sliding windows, structured field projections), a UTF-8 `StringArena`, full manipulation/set/bitwise suites, Phase 1 Layer-1/2 overlap guards, and Phase 2 Layer-3 exact bounded Diophantine overlap analysis with directional safe-copy assignment.

## Crate Attributes & Dependencies

From [Cargo.toml](../../../crates/bopix-array/Cargo.toml) and [lib.rs](../../../crates/bopix-array/src/lib.rs):

- **Safety & Runtime:** `#![no_std]`, `#![forbid(unsafe_code)]`, `extern crate alloc`.
- **Feature Flags:** `default = ["std"]`; `std` forwards to `bopix-error/std`, `bopix-mem/std`, and `bopix-dtype/std`.
- **Workspace Dependencies:** `bopix-error`, `bopix-mem`, `bopix-dtype`.
- **Module Count:** 18 Rust source modules (16 `P1`, 2 `P2`: [assign.md](./assign.md) and [overlap_l3.md](./overlap_l3.md)).

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Core["NdArray Core & Metadata (P1)"]
        NdArray["NdArray (ndarray.rs)"]
        Layout["LayoutDims / SmallAxisBuf<br/>INLINE_RANK = 8 (dims.rs)"]
        Flags["ArrayFlags (flags.rs)"]
        Span["ByteSpan / C & F strides (span.rs)"]
        Arena["StringArena (string_arena.rs)"]
        Step["coord_byte_offset / advance_coords (stepper.rs)"]
        Elem["ScalarElement (element.rs)"]
    end

    subgraph Ops["View & Materializing Ops (P1)"]
        Fact["factories.rs (zeros, full, arange, diag, meshgrid)"]
        Bcast["broadcast.rs (broadcast_shapes, broadcast_to)"]
        Idx["indexing.rs (SliceArg, slice, boolean_index, advanced_take)"]
        Resh["reshape.rs (attempt_nocopy_reshape, ravel, squeeze)"]
        Manip["manip.rs (transpose, flip, rot90, split, pad, concat)"]
        Bits["bitwise.rs (packbits, unpackbits, shifts)"]
        Sets["setops.rs (unique, isin, intersect1d)"]
    end

    subgraph Overlap["Layer-1 / Layer-2 / Layer-3 Overlap & Safe Assignment"]
        L12["Layer 1 (O(1) ptr_eq + ByteSpan)<br/>Layer 2 (O(ndim) ExactIdentical)<br/>overlap.rs (P1)"]
        L3["Layer 3 DiophantineOracle<br/>Stein binary GCD + StackVec&lt;CoalescedTerm, 16&gt;<br/>IntervalOverlapIndex · overlap_l3.rs (P2)"]
        Assign["assign_with_overlap_guard<br/>assign_inplace_strict<br/>NdArray::assign_subview · assign.rs (P2)"]
    end

    subgraph Seams["Interop Seams"]
        Export["begin_export_rw -> ExportLease"]
        Contig["try_as_contig_bytes / try_as_contig_bytes_mut"]
        Mem["bopix-mem::SharedBuffer & MemoryGovernor"]
        DType["bopix-dtype::DType & StringSlot"]
    end

    NdArray --> Layout
    NdArray --> Flags
    NdArray --> Arena
    NdArray --> Mem
    NdArray --> DType
    NdArray --> Export
    NdArray --> Contig
    Flags --> Span
    Fact --> NdArray
    Bcast --> NdArray
    Idx --> NdArray
    Resh --> NdArray
    Manip --> NdArray
    Bits --> NdArray
    Sets --> NdArray
    Idx --> Step
    Manip --> Step
    Fact --> Elem
    Assign --> L3
    L3 --> L12
    L12 --> Span
    L12 --> NdArray
```

## Module Index

### Phase 1 (`P1`) Modules

| Module | Source | Key Symbols & Responsibilities |
| :--- | :--- | :--- |
| [lib.md](./lib.md) | [lib.rs](../../../crates/bopix-array/src/lib.rs) | Crate attributes (`#![no_std]`, `#![forbid(unsafe_code)]`), module declarations, and public re-exports. |
| [dims.md](./dims.md) | [dims.rs](../../../crates/bopix-array/src/dims.rs) | `INLINE_RANK = 8`, `SmallDims`, `SmallStrides`, `LayoutDims`, `SmallAxisBuf`, `checked_numel`, `normalize_axis`. |
| [span.md](./span.md) | [span.rs](../../../crates/bopix-array/src/span.rs) | `ByteSpan`, checked `i128` `compute_byte_span`, `compute_c_strides`, `compute_f_strides`. |
| [flags.md](./flags.md) | [flags.rs](../../../crates/bopix-array/src/flags.rs) | `ArrayFlags` bitfield (`C_CONTIGUOUS`, `F_CONTIGUOUS`, `WRITABLE`, `ALIGNED`, `SIMD_ALIGNED_64`, `HAS_ZERO_STRIDE`, `HAS_NEG_STRIDE`), `compute_flags`. |
| [element.md](./element.md) | [element.rs](../../../crates/bopix-array/src/element.rs) | Sealed `ScalarElement` trait for native-endian typed construction via `NdArray::from_slice`. |
| [stepper.md](./stepper.md) | [stepper.rs](../../../crates/bopix-array/src/stepper.rs) | Internal `coord_byte_offset`, `advance_coords`, and `copy_strided_to_contiguous`. |
| [string_arena.md](./string_arena.md) | [string_arena.rs](../../../crates/bopix-array/src/string_arena.rs) | `StringArena` append-only COW UTF-8 backing store paired with 16-byte `StringSlot` SSO entries and compaction. |
| [ndarray.md](./ndarray.md) | [ndarray.rs](../../../crates/bopix-array/src/ndarray.rs) | Core `NdArray` struct, single-pass `validate_layout_and_compute_flags`, `begin_export_rw`, `try_as_contig_bytes`/`_mut`, views, `as_endian`, `astype`, `field`, string helpers. |
| [factories.md](./factories.md) | [factories.rs](../../../crates/bopix-array/src/factories.rs) | `MeshIndexing` and safe zero-initialized constructors (`zeros`, `empty`, `full`, `ones`, `scalar`, `from_*_slice`, `arange`, `linspace`, `eye`, `diag`, `meshgrid`). |
| [broadcast.md](./broadcast.md) | [broadcast.rs](../../../crates/bopix-array/src/broadcast.rs) | `broadcast_shapes`, zero-copy `stride = 0` `NdArray::broadcast_to`, `broadcast_arrays`. |
| [indexing.md](./indexing.md) | [indexing.rs](../../../crates/bopix-array/src/indexing.rs) | `SliceArg`, `i128` negative-step `slice`, `boolean_index`, and `advanced_take`. |
| [reshape.md](./reshape.md) | [reshape.rs](../../../crates/bopix-array/src/reshape.rs) | Chunk-coalescing zero-copy `reshape`, `-1` inference, `ravel`, `flatten`, `squeeze`, `expand_dims`. |
| [manip.md](./manip.md) | [manip.rs](../../../crates/bopix-array/src/manip.rs) | `PadMode` and zero-copy/materializing manipulation (`transpose`, `t`, `permute`, `swapaxes`, `moveaxis`, `flip`, `rot90`, `split`, `array_split`, `sliding_window_view`, `pad`, `tile`, `repeat`, `roll`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`). |
| [bitwise.md](./bitwise.md) | [bitwise.rs](../../../crates/bopix-array/src/bitwise.rs) | `BitOrder`, `packbits`, `unpackbits`, `bit_and`, `bit_or`, `bit_xor`, `bit_not`, deterministic `shl`/`shr`. |
| [setops.md](./setops.md) | [setops.rs](../../../crates/bopix-array/src/setops.rs) | `UniqueResult`, `unique`, `isin`, `intersect1d` with `-0.0 == +0.0` and tail-grouped `NaN` total order. |
| [overlap.md](./overlap.md) | [overlap.rs](../../../crates/bopix-array/src/overlap.rs) | `OverlapStatus`, `OverlapOracle` trait seam, `check_overlap_l1_l2`, and `check_overlap_l1_l2_with_spans`. |

### Phase 2 (`P2`) Modules

| Module | Source | Key Symbols & Responsibilities |
| :--- | :--- | :--- |
| [overlap_l3.md](./overlap_l3.md) | [overlap_l3.rs](../../../crates/bopix-array/src/overlap_l3.rs) | `DiophantineOracle`, `DiophantineConfig`, `DEFAULT_SOLVER_MAX_NODES`, `OverlapVerdict`, `OverlapDecision`, `OpAccessPattern`, `StackVec<CoalescedTerm, 16>`, Stein binary GCD (`gcd_nonneg`), `O(log min(c0, c1))` 2-term solver, bounded branch-and-bound, `directional_safe_copy`, `IntervalOverlapIndex`, `BufferRegion`. |
| [assign.md](./assign.md) | [assign.rs](../../../crates/bopix-array/src/assign.rs) | `assign_with_overlap_guard`, `assign_inplace_strict`, `NdArray::assign_subview`, `NdArray::assign_subview_with_oracle`, cross-arena `StringUtf8` re-interning, `STACK_SCRATCH_BYTES = 64` single-lease directional copy. |

## Core Architectural Highlights

1. **Inline 8-Axis Metadata:** `LayoutDims` and `SmallAxisBuf<T>` keep shape and byte strides stack-resident for ranks `0..=8` (`INLINE_RANK = 8`), spilling to heap only when rank exceeds 8.
2. **Strict Memory & Lease Safety:** All writes go through `bopix-mem` leases (`try_begin_read`, `try_begin_write_in_place`, `make_unique_write`). `NdArray::begin_export_rw` hands out a `'static + Send + Sync` `ExportLease` for FFI interop, while `try_as_contig_bytes` / `try_as_contig_bytes_mut` provide C-contiguous borrowed byte ranges for SIMD kernels.
3. **Deterministic Layer-1/2/3 Overlap Stack:** `overlap_l3.rs` layers a positive `i128` linear Diophantine inequality solver with `StackVec<CoalescedTerm, 16>` (inline `[CoalescedTerm; 16]`), branch-free-modulo Stein binary GCD (`gcd_nonneg`), and a per-buffer `IntervalOverlapIndex` on top of Phase 1's `O(1)` bounding-box and `O(ndim)` exact-identity guards.
4. **Zero-Staging Directional Mutation:** `NdArray::assign_subview` proves exclusive ownership via `&mut self` and `strong_count() == 1`, enabling in-place overlapping shifts (`ForwardSafe` / `BackwardSafe`) under a single `WriteLease` with a 64-byte stack scratch buffer.
