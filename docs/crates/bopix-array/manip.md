---
title: manip.rs — Array Manipulation Suite
crate: bopix-array
source: crates/bopix-array/src/manip.rs
source_sha256: 378c9a9b2c39
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [manip.rs](../../../crates/bopix-array/src/manip.rs) implements the complete Phase 1 array manipulation suite, spanning zero-copy axis/window views (`transpose`, `t`, `permute`, `swapaxes`, `moveaxis`, `flip`, `rot90`, `split`, `array_split`, `sliding_window_view`) and materializing transformations (`pad`, `tile`, `repeat`, `roll`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`).

## Inputs & Outputs

- **`PadMode`** (`#[derive(Copy, Clone, PartialEq, Debug)]`):
  - `Constant(ScalarValue)` — encoded via `OverflowPolicy::Checked` (endian-adjusted if non-native).
  - `Edge` — clamps out-of-bounds indices to `0` or `dim - 1`.
  - `Reflect` — mirrors without repeating edge elements (`dim == 1` maps to `0`).
  - `Wrap` — wraps modulo `dim` via `rem_euclid`.
- **Zero-Copy View Methods on `impl NdArray`:**
  - `transpose`, `t`, `permute(axes)`, `swapaxes(axis1, axis2)`, `moveaxis(source, destination)`
  - `flip(axis)`, `rot90(k, (ax0, ax1))`
  - `split(sections, axis)`, `array_split(sections, axis)`
  - `sliding_window_view(window, axis)`
- **Materializing Methods on `impl NdArray`:**
  - `pad(pad_widths, mode)`
  - `tile(reps)`, `repeat(repeats, axis)`, `roll(shift, axis)`
  - `concatenate(arrays, axis)`, `stack(arrays, axis)`, `hstack(arrays)`, `vstack(arrays)`, `dstack(arrays)`

## Algorithm & Dataflow

- **Axis Permutations (`transpose`, `permute`, `swapaxes`, `moveaxis`):** Manipulate `LayoutDims` or `SmallAxisBuf` directly on the stack (for rank `<= 8`) and return via `view_permuted_owned`. `transpose` swaps `C`/`F` contiguity bits in `O(1)`; `permute` and `swapaxes` recompute exact `(c, f)` bits via `compute_cf_pair`.
- **`flip` & `rot90`:** `flip` negates `strides[ax]` and shifts `byte_offset` by `(dim - 1) * stride` in `i128`. `rot90` normalizes `k.rem_euclid(4)` and composes `flip` + `swapaxes` (zero-copy).
- **`split` & `array_split`:** Divide axis length into equal (`split`, fails on remainder) or near-equal (`array_split`, first `dim % sections` chunks get `+1`) ranges via `slice_single_axis`.
- **`sliding_window_view`:** Replaces `dims[ax]` with `dim - window + 1` (or `dim + 1` when `window == 0`), appends a trailing axis of length `window` with stride `strides[ax]`, and forces `writable = false`.
- **`pad` / `tile` / `repeat` / `roll`:** All compute target shapes with checked arithmetic and fill contiguous output via `copy_with_coords`.
  - `reflect_index` guards `dim <= 1` against division by zero, otherwise folds `rel.rem_euclid(2 * (dim - 1))`.
  - `roll` normalizes negative or multi-wrap shifts via `rem_euclid`; short-circuits to `to_owned_contiguous()` when `dim <= 1` or normalized shift is `0`.
- **`concatenate` & Stack Variants:**
  - Promotes dtypes across all inputs via `bopix_dtype::promote_dtypes` (NEP 50), casts inputs via `astype(..., CastingKind::Unsafe, OverflowPolicy::Wrap)` (`promote_concat_inputs`), validates non-concat axes match, and copies element-by-element into a C-contiguous buffer (or via `concat_strings` re-interning into a fresh `StringArena` for `DType::StringUtf8`).
  - `stack` validates identical shapes, calls `expand_dims`, and concatenates.
  - `hstack` promotes 0-D scalars to 1-D (`[1]`) and concatenates on axis `0` (for 1-D) or axis `1` (for `>= 2-D`).
  - `vstack` promotes 0-D/1-D to 2-D `(1, ...)` and concatenates on axis `0`.
  - `dstack` promotes 0-D/1-D/2-D to 3-D and concatenates on axis `2`.
- **Complexity:**
  - Permutations, `flip`, `rot90`, `sliding_window_view`: `O(ndim)` zero-copy.
  - `split`, `array_split`: `O(sections * ndim)` zero-copy.
  - `pad`, `tile`, `repeat`, `roll`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`: `O(dst_numel * ndim)` (plus `O(dst_numel * item_size)` for allocation).

## Invariants & Edge Cases

- **`sliding_window_view` Read-Only:** Always returns a read-only view (`writable = false`) to prevent overlapping window writes from silently aliasing; note in code cites Phase 1 read-only policy prior to Layer-3 solver.
- **`pad` on Zero-Length Axis:** Allows `PadMode::Constant` on length-0 axes; rejects `Edge`, `Reflect`, and `Wrap` with `InvalidPadWidth` when `dim == 0` and `(before > 0 || after > 0)`.
- **`pad(Constant)` Non-Scalar:** Rejects non-scalar dtypes with `UnsupportedDTypeForOp`.
- **`rot90` Constraints:** Requires `ndim >= 2` and distinct normalized axes.
- **`concatenate` Empty Input List:** Returns `EmptyInputList`.

## Connections

- Uses [dims.md](./dims.md), [indexing.md](./indexing.md), [ndarray.md](./ndarray.md), [reshape.md](./reshape.md), [span.md](./span.md), [stepper.md](./stepper.md), and [string_arena.md](./string_arena.md).
- Called by [factories.md](./factories.md) (`meshgrid` calls `swapaxes`).
- `PadMode` is re-exported in [lib.md](./lib.md).
