---
title: span.rs — Checked Byte-Span Bounds & Contiguous Strides
crate: bopix-array
source: crates/bopix-array/src/span.rs
source_sha256: b36240135f42
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [span.rs](../../../crates/bopix-array/src/span.rs) computes overflow-proof `i128` inclusive-exclusive byte bounding boxes (`ByteSpan`) for arbitrary strided views (including negative and zero strides) and constructs row-major (`C`) and column-major (`F`) contiguous byte strides.

## Inputs & Outputs

- **`ByteSpan`** (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`):
  - `pub min_byte: usize` — lowest byte offset accessed (inclusive).
  - `pub max_byte_excl: usize` — highest byte offset accessed (exclusive).
- **`compute_byte_span(offset_bytes: usize, dims: &[usize], strides: &[isize], item_size: usize, buffer_len: usize) -> Result<Option<ByteSpan>, ArrayError>`**
  - Returns `Ok(None)` when any axis has length `0`.
  - Returns `Ok(Some(ByteSpan))` for non-empty views strictly within `0..=buffer_len`.
- **`compute_c_strides(shape: &[usize], item_size: usize) -> Result<Vec<isize>, ArrayError>`**
- **`compute_f_strides(shape: &[usize], item_size: usize) -> Result<Vec<isize>, ArrayError>`**

## Algorithm & Dataflow

1. **`compute_byte_span`:**
   - Rejects `dims.len() != strides.len()` (`ShapeStrideLenMismatch`) and `item_size == 0` (`InvalidShape`).
   - If `dims.contains(&0)`, checks only `offset_bytes <= buffer_len` (allowing one-past-end empty views) and returns `Ok(None)`.
   - Otherwise accumulates `min_rel: i128` (sum of negative `(dim - 1) * stride`) and `max_rel: i128` (sum of positive `(dim - 1) * stride`), skipping axes with `dim == 1` or `stride == 0`.
   - Computes `abs_min = offset_bytes + min_rel` and `abs_max_excl = offset_bytes + max_rel + item_size` using checked `i128` arithmetic.
   - Verifies `abs_min >= 0` and `abs_max_excl <= buffer_len`, then narrows to `usize`.
2. **`compute_c_strides` / `compute_f_strides`:**
   - `C`: walks axes in reverse starting from `acc = item_size`, multiplying `acc *= dim` for `i > 0` when `dim > 0`; resets `acc = item_size` on `dim == 0`.
   - `F`: mirrors the loop forward, multiplying for `i + 1 < shape.len()`.
- **Complexity:** `O(ndim)` time for all three functions; `O(1)` extra space for `compute_byte_span`, `O(ndim)` output `Vec` for stride constructors.

## Invariants & Edge Cases

- **Negative Strides:** A reversed view starts at a high `offset_bytes` and walks downward; `min_rel < 0` ensures the lowest accessed byte `abs_min >= 0` is verified alongside `abs_max_excl = offset_bytes + item_size <= buffer_len`.
- **Empty Views:** One-past-end `offset_bytes == buffer_len` is valid when any axis has extent `0`, and `compute_byte_span` returns `Ok(None)` so overlap checkers treat empty views as trivially `Disjoint`.
- **Zero-Stride Axes:** Skipped during span accumulation, so broadcast axes never inflate the bounding box.
- **0-D Scalars:** Empty `dims`/`strides` yield `ByteSpan { min_byte: offset_bytes, max_byte_excl: offset_bytes + item_size }`.
- **Empty Dimension Stride Reset:** Resets `acc` to `item_size` when encountering a `0`-length axis to avoid propagating zero strides across outer axes.

## Connections

- Used by [ndarray.md](./ndarray.md) (`from_raw_bytes_checked`, `validate_invariants`, `to_owned_contiguous`, `astype`, `compact_strings`).
- Used by [overlap.md](./overlap.md) (`check_overlap_l1_l2_with_spans`) and [overlap_l3.md](./overlap_l3.md) (`IntervalOverlapIndex::from_arrays`, `query_bbox_overlaps`).
- Stride builders used by [factories.md](./factories.md), [reshape.md](./reshape.md), [manip.md](./manip.md), [bitwise.md](./bitwise.md), and [setops.md](./setops.md).
- Re-exported in [lib.md](./lib.md).
