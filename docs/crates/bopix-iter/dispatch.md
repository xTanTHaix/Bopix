---
title: dispatch.rs — Three-Speed Inner-Loop Execution Engine
crate: bopix-iter
source: crates/bopix-iter/src/dispatch.rs
source_sha256: 990a7729d980
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [dispatch.rs](../../../crates/bopix-iter/src/dispatch.rs) executes a `CoalescedPlan` for unary and binary kernels across the three dispatch speeds (`ContiguousFastPath`, `BroadcastSplat`, `L1BufferedGatherScatter`) plus `Empty` and `Scalar` handling. It uses 64-byte aligned stack scratch buffers (`AlignedScratch`), inline-first coordinate/element buffers (`Coords`, `ElemBuf`), and explicit big-endian element byte swapping so all kernel calls receive contiguous native-endian slices.

## Inputs & Outputs

| Symbol | Visibility | Role |
| --- | --- | --- |
| `ElemBuf` | `pub(crate) enum` | Inline-first byte buffer (`[u8; 16]` for `<= 16 B` scalars, heap `Vec<u8>` above) |
| `Coords` | private `enum` | Inline-first coordinate odometer (`[usize; 8]` for rank `<= 8`, heap above) |
| `AlignedScratch<N>` | private `struct` | `#[repr(align(64))]` byte array for cache-line and SIMD-ready staging |
| `run_unary` | `pub(crate) fn` | `(kernel, plan, x, out_buf, dtype) -> Result<(), IterError>` |
| `run_binary` | `pub(crate) fn` | `(kernel, plan, lhs, rhs, out_buf, dtype) -> Result<(), IterError>` |

Constants: `SPLAT_CHUNK_BYTES = 4096`, `STACK_SCRATCH_BYTES = 4096`, `INLINE_RANK = 8`, `INLINE_ELEM_BYTES = 16`.

## Algorithm & Dataflow

Time complexity is `O(total_numel)` for all three speeds; auxiliary memory is `O(1)` stack for standard ranks (`<= 8`), element sizes (`<= 16 B`), and scratch footprints (`<= 4 KiB`), spilling to heap only when exceeded.

```mermaid
flowchart TD
    EXEC["run_unary / run_binary"] --> LEASE["Acquire read lease(s) on input SharedBuffer(s)"]
    LEASE --> MATCH{"plan.dispatch"}
    MATCH -- "Empty" --> DONE["Ok(())"]
    MATCH -- "Scalar" --> SC["read_elem -> apply_contig(len=1) -> write_bytes_at"]
    MATCH -- "ContiguousFastPath" --> CG["Row loop: slice_checked -> apply_contig -> advance_outer"]
    MATCH -- "BroadcastSplat" --> SP["Unary: src_contig or 4 KiB fill_repeated\nBinary: BothContig / SplatRhs / SplatLhs / BothSplat"]
    MATCH -- "L1BufferedGatherScatter" --> TI["Chunk loop (tile_elems):\ngather_into_tile -> apply_contig -> scatter_from_tile"]
```

### Binary BroadcastSplat Modes (`BinarySplatMode`)

- `BothContig`: Direct `kernel.apply_contig`.
- `SplatRhs`: Reads scalar RHS once per outer row, invokes `kernel.apply_splat_rhs`.
- `SplatLhs`: Reads scalar LHS once per outer row, invokes `kernel.apply_splat_lhs`.
- `BothSplat`: Calls `run_double_splat`, repeating the LHS scalar into a 4 KiB aligned scratch buffer (`fill_repeated`) and calling `kernel.apply_splat_rhs` per chunk.

### Gather/Scatter Fast Span Check (`checked_tile_span_start`)

Before looping over elements in `gather_into_tile` and `scatter_from_tile`, `checked_tile_span_start` computes the first and last byte offsets of the chunk in `i128` (handling both positive and negative strides). When both endpoints fit in `usize` and `max_off + item_size <= buf.len()`, the inner loop avoids per-element `i128 -> usize` checked conversions and advances using `wrapping_add_signed(inner_stride)`; otherwise it falls back to per-element checked `read_elem` / `write_bytes_at`.

## Invariants & Edge Cases

- **Aliasing safety by caller contract:** `dispatch.rs` always writes into a separate native-endian `out_buf`; [ufunc.md](./ufunc.md) guarantees disjointness before passing an explicit `out` lease directly.
- **Big-endian handling:** `OperandRef::read_elem` and `gather_into_tile` call `bopix_dtype::swap_element_bytes` whenever `needs_endian_swap()` is `true`, ensuring kernels see native-endian bytes.
- **Outer odometer (`advance_outer`):** Uses signed `i128` offsets to handle negative strides without unsigned underflow when wrapping coordinates back to `0`.
- **Contiguous output check in splat:** `run_unary_splat` and `run_binary_splat` explicitly verify that `out.inner_stride(rank) == out.item_size` before entering the row loop.
- **Overflow guards:** Every byte length and offset calculation uses `checked_byte_len`, `checked_add`, or `slice_checked` / `slice_checked_mut`.

## Connections

- **Uses [coalesce.md](./coalesce.md):** `CoalescedPlan`, `InnerDispatch`.
- **Uses [ufunc.md](./ufunc.md):** `UnaryKernel`, `BinaryKernel`.
- **Uses [util.md](./util.md):** `offset_error`, `read_bytes_at`, `shape_error`, `write_bytes_at`.
- **Called by [ufunc.md](./ufunc.md):** `run_unary`, `run_binary`, and `ElemBuf` (reused in `ufunc_reduce`, `ufunc_accumulate`, `ufunc_reduceat`, `ufunc_at`, `ufunc_at_bool`).
