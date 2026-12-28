---
title: indexing.rs — Basic, Boolean & Advanced Indexing
crate: bopix-array
source: crates/bopix-array/src/indexing.rs
source_sha256: 89b590985538
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [indexing.rs](../../../crates/bopix-array/src/indexing.rs) provides zero-copy basic slicing (`SliceArg`, `NdArray::slice`) with overflow-free `i128` negative-step math, boolean mask prefix gathering (`boolean_index`), and NumPy-semantic advanced integer indexing (`advanced_take`).

## Inputs & Outputs

- **`SliceArg`** (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`):
  - `Index(isize)` — selects one coordinate (reduces rank by 1).
  - `Range { start: Option<isize>, stop: Option<isize>, step: isize }` — strided slice (preserves rank; `step == 0` fails with `ZeroSliceStep`).
  - `NewAxis` — inserts a size-1 axis (`stride = 0`).
  - `Ellipsis` — expands to cover omitted axes (at most one per call).
  - `SliceArg::FULL` — constant `Range { start: None, stop: None, step: 1 }`.
- **Methods on `impl NdArray`:**
  - `slice(&self, args: &[SliceArg]) -> Result<Self, ArrayError>`
  - `boolean_index(&self, mask: &Self) -> Result<Self, ArrayError>`
  - `advanced_take(&self, axes: &[isize], indices: &[&Self]) -> Result<Self, ArrayError>`

## Algorithm & Dataflow

1. **Basic Slicing (`slice` -> `apply_expanded_slice`):**
   - Expands `Ellipsis` using `expand_ellipsis` into a stack-inline `SmallAxisBuf<SliceArg>` when present.
   - Normalizes each `Range` via `normalize_slice`: takes a fast path for `step == 1` (avoiding 128-bit division `__divti3`), and uses `i128` math for positive/negative steps (including `isize::MIN`).
   - Accumulates `new_offset` in `i128` and builds `new_dims`/`new_strides` in `SmallAxisBuf`.
   - Trailing unmentioned axes copy shape and strides directly.
   - Fast path: when `subset_same_offset` remains `true` (no `NewAxis`, no `Index`, no `first != 0`, no `st != 1`, no zero/neg strides, no empty axes), calls `view_permuted_owned` with precomputed `compute_cf_pair` instead of full span revalidation.
2. **Boolean Mask (`boolean_index`):**
   - Requires `mask` dtype `Bool` and `mask.shape == self.shape[..mask.ndim]`.
   - Converts `mask` to logical bytes, collects byte offsets for every `flag != 0` entry (or counts only if trailing axes contain `0`), and copies trailing slices into `[selected_count, ...trailing]` via `copy_with_coords`.
3. **Advanced Integer Indexing (`advanced_take`):**
   - Normalizes and deduplicates `axes`, broadcasts all index arrays together (`broadcast_shapes` / `broadcast_to`), and decodes `Int32`/`Int64` indices (byte-swapping non-native endianness) with negative-index wrap and bounds checks.
   - Subspace placement rule (`is_contiguous_axes`): if normalized axes are contiguous (e.g. `[1, 2]`), inserts the broadcasted index shape at `min(axes)`; if separated (e.g. `[0, 2]`), places it at axis `0`.
   - Materializes via `copy_with_coords`.
- **Complexity:**
  - `slice`: `O(ndim)` time, zero allocations for rank `<= 8`, zero data copies.
  - `boolean_index`: `O(mask_numel * mask_ndim + selected * trailing_numel * ndim)`.
  - `advanced_take`: `O(dst_numel * ndim)`.

## Invariants & Edge Cases

- **`isize::MIN` & Single-Element Slice Strides:** If `out_len == 1` and `st != 1`, `new_stride` is normalized to `0` so extreme steps like `isize::MIN` on multi-byte dtypes never overflow `stride * step`.
- **Empty Slices (`out_len == 0`):** Emit `new_stride = 0` and clamp `offset_usize` to `self.byte_offset().min(self.raw_buffer().len())`.
- **Duplicate `Ellipsis` / Too Many Indices:** Rejected with `InvalidShape`.
- **`advanced_take` Index DTypes:** Accepts only `Int32` and `Int64` (any byte order); rejects other dtypes with `UnsupportedDTypeForOp` and duplicate axes with `DuplicateAxis`.

## Connections

- Uses [dims.md](./dims.md) (`LayoutDims`, `SmallAxisBuf`, `checked_numel`, `normalize_axis`), [broadcast.md](./broadcast.md), [stepper.md](./stepper.md), and [ndarray.md](./ndarray.md).
- `SliceArg` is used by [manip.md](./manip.md) (`slice_single_axis`) and [assign.md](./assign.md) (`assign_subview`).
- `SliceArg` is re-exported in [lib.md](./lib.md).
