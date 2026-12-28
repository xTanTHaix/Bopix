---
title: overlap.rs — Layer-1 & Layer-2 Memory Overlap Guard
crate: bopix-array
source: crates/bopix-array/src/overlap.rs
source_sha256: 33ed67498ddf
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [overlap.rs](../../../crates/bopix-array/src/overlap.rs) implements the frozen Phase 1 Layer-1 (`O(1)` allocation pointer and `ByteSpan` bounding-box) and Layer-2 (`O(ndim)` exact elementwise identity) overlap checks, plus the `OverlapOracle: Send + Sync` extension trait implemented by Phase 2's `DiophantineOracle`.

## Inputs & Outputs

- **`OverlapStatus`** (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`):
  - `Disjoint` — mathematically proven zero overlapping bytes.
  - `ExactIdentical` — same buffer, byte offset, item size, shape, and non-broadcast strides.
  - `MaybeOverlap` — bounding boxes intersect; caller must stage or escalate to Layer-3.
- **`pub trait OverlapOracle: Send + Sync`:**
  - `fn check_overlap(&self, a: &NdArray, b: &NdArray) -> OverlapStatus;`
- **Functions:**
  - `check_overlap_l1_l2(a: &NdArray, b: &NdArray) -> OverlapStatus`
  - `check_overlap_l1_l2_with_spans(a: &NdArray, b: &NdArray) -> (OverlapStatus, Option<(ByteSpan, ByteSpan)>)` (`pub(crate)`)

## Algorithm & Dataflow

1. **Layer 1a (Distinct Allocation):** If `!a.raw_buffer().ptr_eq(b.raw_buffer())`, returns `Disjoint`.
2. **Layer 1b (Byte Bounding Box):** Computes `compute_byte_span` for both views; empty views (`Ok(None)`) or disjoint intervals (`sa.max_byte_excl <= sb.min_byte || sb.max_byte_excl <= sa.min_byte`) return `Disjoint`.
3. **Layer 2 (Exact Identity):** If `byte_offset`, `item_size`, `shape`, and `strides` all match and `!a.flags().has_zero_stride()`, returns `ExactIdentical`.
4. **Fallback:** Returns `MaybeOverlap` along with `Some((sa, sb))` so Layer-3 (`overlap_l3.rs`) reuses the already-computed `ByteSpan` pair without recomputing bounding boxes.
- **Complexity:** `O(1)` on distinct buffers, `O(ndim)` when sharing the same `SharedBuffer`.

## Invariants & Edge Cases

- **No Integer Pointer Casts:** Uses `SharedBuffer::ptr_eq` exclusively (strict-provenance safe).
- **Zero-Stride Excluded from `ExactIdentical`:** Broadcast views (`has_zero_stride() == true`) never return `ExactIdentical`, because writing to element `i` would alias element `j != i`.
- **Conservative Error Handling:** Missing `item_size` or failing `compute_byte_span` returns `(OverlapStatus::MaybeOverlap, None)`.
- **Strict-Containment / Interleaved Views:** e.g. `a[::2]` vs `a[1::2]` share the same bounding box and return `MaybeOverlap` from Layer-1/2; Phase 2's [overlap_l3.md](./overlap_l3.md) resolves these as `Disjoint`.

## Connections

- Uses [span.md](./span.md) (`ByteSpan`, `compute_byte_span`) and [ndarray.md](./ndarray.md).
- Implemented and wrapped by [overlap_l3.md](./overlap_l3.md) (`DiophantineOracle` implements `OverlapOracle` and calls `check_overlap_l1_l2_with_spans`).
- Re-exported in [lib.md](./lib.md).
