---
title: broadcast.rs — Right-Aligned Broadcasting
crate: bopix-array
source: crates/bopix-array/src/broadcast.rs
source_sha256: dcbbfdda86c8
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [broadcast.rs](../../../crates/bopix-array/src/broadcast.rs) implements NumPy-compatible right-aligned shape broadcasting (`broadcast_shapes`), zero-copy `stride = 0` broadcast views (`NdArray::broadcast_to`), and multi-array broadcasting (`broadcast_arrays`) with structured `BroadcastMismatch` diagnostics.

## Inputs & Outputs

- `broadcast_shapes(lhs: &[usize], rhs: &[usize], op: &'static str) -> Result<Vec<usize>, ArrayError>`
- `NdArray::broadcast_to(&self, target_shape: &[usize]) -> Result<Self, ArrayError>`
- `broadcast_arrays(arrays: &[&NdArray]) -> Result<Vec<NdArray>, ArrayError>`

## Algorithm & Dataflow

1. **`broadcast_shapes`:**
   - Computes `max_rank = lhs.len().max(rhs.len())` and left-pads shorter shapes virtually with `1`.
   - Walks columns from right to left; accepts matching dimensions or either side being `1`, otherwise returns `ArrayError::BroadcastMismatch` naming `op`, both shapes, `mismatch_axis`, `lhs_dim`, `rhs_dim`, and a remediation hint.
2. **`NdArray::broadcast_to`:**
   - Rejects `target_shape.len() < src_shape.len()`.
   - For each target axis, preserves the source stride when `s == t`, assigns `stride = 0` when prepending a new axis or expanding a size-1 axis (`expanded = true` if `t > 1`).
   - Sets `writable = !expanded && self.flags().is_writable()` and delegates to `view_with_layout`.
3. **`broadcast_arrays`:**
   - Rejects empty input slices (`EmptyInputList`).
   - Folds `broadcast_shapes` across all inputs to find the common target shape, then calls `broadcast_to(&target)` on each input.
- **Complexity:**
  - `broadcast_shapes`, `broadcast_to`: `O(max_rank)`.
  - `broadcast_arrays`: `O(k * max_rank)` for `k` arrays, zero element copies.

## Invariants & Edge Cases

- **Zero-Stride Writability Safety:** Expanding any axis to `t > 1` sets `stride = 0` and forces `WRITABLE = false` (also enforced defensively by `compute_flags` / `validate_layout_and_compute_flags`).
- **Expanding Size-1 Axis to Size-1:** Preserves writability if the source view was writable because `expanded` remains `false`.
- **Rank Reduction Forbidden:** `broadcast_to` never drops leading axes even if they have extent `1`.

## Connections

- Used by [factories.md](./factories.md) (`meshgrid`), [indexing.md](./indexing.md) (`advanced_take`), and [bitwise.md](./bitwise.md) (`binary_int_op`).
- `broadcast_shapes` and `broadcast_arrays` are re-exported in [lib.md](./lib.md).
