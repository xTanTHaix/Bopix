---
title: reshape.rs — Chunk-Coalescing Zero-Copy Reshape
crate: bopix-array
source: crates/bopix-array/src/reshape.rs
source_sha256: 8ba81e6cf9fc
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [reshape.rs](../../../crates/bopix-array/src/reshape.rs) implements generalized chunk-coalescing zero-copy reshape (`attempt_nocopy_reshape`) with at most one `-1` inferred axis, plus `ravel`, `flatten`, `squeeze`, and `expand_dims`.

## Inputs & Outputs

Methods on `impl NdArray`:

- `reshape(&self, target_shape: &[isize]) -> Result<Self, ArrayError>`
- `ravel(&self) -> Result<Self, ArrayError>` — 1-D view if possible, else copy.
- `flatten(&self) -> Result<Self, ArrayError>` — always returns a fresh C-contiguous 1-D owned copy.
- `squeeze(&self, axes: Option<&[isize]>) -> Result<Self, ArrayError>` — drops size-1 axes (zero-copy).
- `expand_dims(&self, axis: isize) -> Result<Self, ArrayError>` — inserts a size-1 axis with `stride = 0` at `-(ndim + 1)..=ndim` (zero-copy).

## Algorithm & Dataflow

1. **`resolve_reshape_target`:** Scans `target` allowing at most one `-1` (`AmbiguousReshape` on duplicate `-1` or negative `< -1`). Computes `known_prod` with checked `usize` math and verifies exact divisibility against `from_numel` (rejecting `known_prod == 0` when inferring `-1`).
2. **`attempt_nocopy_reshape`:**
   - Skips size-1 source axes and coalesces adjacent source axes into contiguous `(extent, elem_step_stride)` chunks whenever `prev.1 == s * d`.
   - Walks `new_dims` greedily: assigns `stride = 0` for size-1 target axes; for non-1 axes, requires `rem_extent % nd == 0`, computes `new_stride = rem_stride * (rem_extent / nd)`, and advances to the next chunk when `rem_extent == 1`.
   - Succeeds only if all coalesced chunks are completely consumed (`chunk_idx == chunks.len()`).
3. **Fallback:** When `attempt_nocopy_reshape` returns `None`, `reshape` calls `to_owned_contiguous()` and attaches fresh C-strides.
- **Complexity:**
  - `attempt_nocopy_reshape`, `squeeze`, `expand_dims`: `O(old_ndim + new_ndim)`.
  - `reshape` (copy fallback) and `flatten`: `O(numel * item_size)` (plus `O(numel * ndim)` if source is strided).

## Invariants & Edge Cases

- **Empty Arrays (`from_numel == 0`):** Zero-copy reshape attaches C-strides and clamps byte offset to `raw_buffer().len()`.
- **Non-Contiguous Zero-Copy Support:** Handles strided arrays such as sliced rows or padded 2-D matrices as long as target axes factor cleanly within coalesced source chunks.
- **`squeeze` Strictness:** Passing an explicit axis whose size is not `1` fails with `InvalidShape`; duplicate axes fail with `DuplicateAxis`.
- **`expand_dims` Writability:** Inserts `stride = 0` with `dim = 1`; because `flags.rs` ignores size-1 axes, `WRITABLE` is preserved.

## Connections

- Uses [dims.md](./dims.md) (`normalize_axis`), [span.md](./span.md) (`compute_c_strides`), and [ndarray.md](./ndarray.md).
- Called by [factories.md](./factories.md) (`meshgrid`), [manip.md](./manip.md) (`repeat`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`), and [bitwise.md](./bitwise.md) (`packbits`, `unpackbits`).
