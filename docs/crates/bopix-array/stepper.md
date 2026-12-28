---
title: stepper.rs — Safe Coordinate Stepper
crate: bopix-array
source: crates/bopix-array/src/stepper.rs
source_sha256: 9e3258928c19
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [stepper.rs](../../../crates/bopix-array/src/stepper.rs) holds three crate-internal (`pub(crate)`) pure-Rust coordinate iteration helpers used by Phase 1 operations prior to the Phase 2 `bopix-iter` engine.

## Inputs & Outputs

All items are `pub(crate)` (not re-exported in `lib.rs`):

- `coord_byte_offset(base_offset: usize, coords: &[usize], strides: &[isize]) -> Result<usize, ArrayError>`
- `advance_coords(coords: &mut [usize], shape: &[usize]) -> bool`
- `copy_strided_to_contiguous(src: &[u8], src_offset: usize, shape: &[usize], strides: &[isize], item_size: usize, dst: &mut [u8]) -> Result<(), ArrayError>`

## Algorithm & Dataflow

- **`coord_byte_offset`:** Starts at `acc = base_offset as i128`, adds checked `(c as i128) * (s as i128)` for each zipped axis, and narrows to `usize`.
- **`advance_coords`:** Standard row-major odometer loop scanning `i` from `shape.len() - 1` down to `0`; increments `coords[i]`, returns `true` if `< shape[i]`, otherwise resets `coords[i] = 0` and carries left. Returns `false` when all axes wrap.
- **`copy_strided_to_contiguous`:** Returns `Ok(())` on empty shapes (`shape.contains(&0)`). Copies a single element directly for 0-D scalars (`shape.is_empty()`). For N-D views, drives `advance_coords` over a `Vec<usize>` coordinate cursor and copies `item_size` bytes per step into consecutive slots of `dst`.
- **Complexity:**
  - `coord_byte_offset`: `O(ndim)`.
  - `advance_coords`: `O(1)` amortized, `O(ndim)` worst case.
  - `copy_strided_to_contiguous`: `O(numel * ndim)` time due to full dot-product recomputation per element; `O(ndim)` scratch space.

## Invariants & Edge Cases

- **Negative Strides:** `i128` accumulation allows intermediate negative deltas (e.g., negative strides offsetting a positive `base_offset`) as long as the final byte offset fits in `usize` (`>= 0`).
- **0-D Scalars:** Handled explicitly before entering the odometer loop so `advance_coords` is never relied upon to terminate an empty axis loop.
- **Precondition on Slice Bounds:** `copy_strided_to_contiguous` assumes callers have already validated `compute_byte_span` for `src` and sized `dst` to `numel * item_size` (exact bounds checking occurs on slice indexing).

## Connections

- Used by [ndarray.md](./ndarray.md), [factories.md](./factories.md), [indexing.md](./indexing.md), [manip.md](./manip.md), [bitwise.md](./bitwise.md), and [assign.md](./assign.md).
- For hot-path copies in [assign.md](./assign.md), `assign.rs` supplements `advance_coords` with incremental running-offset steppers (`advance_one_offset`, `advance_pair_offsets`, `retreat_pair_offsets`) to avoid `O(ndim)` dot products per element.
