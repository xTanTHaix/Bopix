---
title: dims.rs — Inline 8-Axis Metadata & Axis Helpers
crate: bopix-array
source: crates/bopix-array/src/dims.rs
source_sha256: be317c6c00a2
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [dims.rs](../../../crates/bopix-array/src/dims.rs) provides stack-inline 8-axis metadata storage (`INLINE_RANK = 8`) via `LayoutDims` and the crate-internal `SmallAxisBuf<T>`, plus checked element counting (`checked_numel`) and signed axis normalization (`normalize_axis`). Arrays of rank `0..=8` store both shape and byte strides on the stack with zero heap allocations.

## Inputs & Outputs

- **Constants & Aliases:**
  - `INLINE_RANK: usize = 8` — stack capacity threshold.
  - `SmallDims = [usize; INLINE_RANK]`
  - `SmallStrides = [isize; INLINE_RANK]`
- **`LayoutDims`** (`#[derive(Clone, Eq, PartialEq, Debug)]`):
  - `Inline { ndim: u8, dims: SmallDims, strides: SmallStrides }` — single discriminant tag shared by shape and strides for rank `0..=8`.
  - `Heap { dims: Box<[usize]>, strides: Box<[isize]> }` — spill representation for rank `> 8`.
  - Methods: `from_slices(&[usize], &[isize]) -> Result<Self, ArrayError>`, `from_axis_bufs(SmallAxisBuf<usize>, SmallAxisBuf<isize>) -> Result<Self, ArrayError>` (`pub(crate)`), `ndim(&self) -> usize`, `dims(&self) -> &[usize]`, `strides(&self) -> &[isize]`, `is_inline(&self) -> bool`, `checked_numel(&self) -> Result<usize, ArrayError>`, `dims_vec(&self) -> Vec<usize>`.
- **Free Functions:**
  - `checked_numel(shape: &[usize]) -> Result<usize, ArrayError>` — returns `1` for 0-D scalars, `0` if any axis is `0`, or checked product.
  - `normalize_axis(axis: isize, ndim: usize) -> Result<usize, ArrayError>` (`pub(crate)`) — maps `-ndim..ndim` into `0..ndim` using `i128` arithmetic.
- **`SmallAxisBuf<T: Copy>`** (`pub(crate)`):
  - Stack-inline scratch buffer (`Inline { len: u8, buf: [T; INLINE_RANK] }` / `Heap(Vec<T>)`) used across slicing, permutations, and copy planning.
  - Methods: `new(pad)`, `from_slice(slice, pad)`, `filled(pad, len)`, `len()`, `as_slice()`, `as_mut_slice()`, `push(value)`, `swap(a, b)`, `remove(idx, pad)`, `insert(idx, value)`.

## Algorithm & Dataflow

```mermaid
flowchart LR
    In["dims & strides (len = r)"] --> Check{"r == strides.len()?"}
    Check -- No --> Err["ArrayError::ShapeStrideLenMismatch"]
    Check -- Yes --> Inline{"r <= INLINE_RANK (8)?"}
    Inline -- Yes --> Stack["LayoutDims::Inline<br/>zero-padded tail [0; 8]"]
    Inline -- No --> Heap["LayoutDims::Heap<br/>Box<[usize]>, Box<[isize]>"]
```

- **`LayoutDims::from_axis_bufs`:** Moves inline `[T; 8]` arrays or `Vec<T>` buffers directly into `LayoutDims` without re-copying when both buffers agree on storage kind; falls back to `from_slices` if one spilled to heap and the other stayed inline.
- **`SmallAxisBuf::push` / `insert`:** Mutates inline array in place while `len < INLINE_RANK`; on the 9th element, allocates `Vec::with_capacity(n + 1)`, copies active elements, inserts/pushes, and switches to `Heap`.
- **Complexity:**
  - `ndim`, `dims`, `strides`, `is_inline`: `O(1)`.
  - `from_slices`, `checked_numel`, `dims_vec`: `O(ndim)`.
  - `from_axis_bufs` (matching storage variants): `O(1)` for `Inline`, `O(1)` move/shrink for `Heap`.
  - `SmallAxisBuf::remove` / `insert`: `O(ndim)` via `copy_within` when inline or `Vec::remove`/`insert` on heap.
  - `normalize_axis`: `O(1)`.

## Invariants & Edge Cases

- **Zero-Tail Equality Invariant:** Unused slots `dims[ndim..8]` and `strides[ndim..8]` in `LayoutDims::Inline` are always zero. Derived `PartialEq`/`Eq` is therefore exact without manual slice comparisons. Callers moving `SmallAxisBuf` into `LayoutDims` must pass `pad = 0`.
- **`SmallAxisBuf::remove`:** Explicitly writes `pad` back into the vacated slot `buf[len]` to preserve the tail invariant.
- **`checked_numel` Short-Circuit:** Checks `if dim == 0 { return Ok(0); }` before multiplying, so shapes like `[0, usize::MAX]` return `Ok(0)` instead of overflowing.
- **`normalize_axis` Overflow Safety:** Widens `ndim` and `axis` to `i128`, preventing `isize::MIN` wraparound when adding `ndim`.
- **Rank > 8:** Supported transparently via heap spill with no artificial rank cap in `LayoutDims`.

## Connections

- Used by [ndarray.md](./ndarray.md) (`NdArray.layout`, `from_parts`, `from_parts_with_layout`, `view_with_layout_owned`, `view_permuted_owned`).
- `SmallAxisBuf` is used by [indexing.md](./indexing.md), [manip.md](./manip.md), and [assign.md](./assign.md).
- `normalize_axis` is used by [bitwise.md](./bitwise.md), [indexing.md](./indexing.md), [manip.md](./manip.md), and [reshape.md](./reshape.md).
- `checked_numel` is used by [factories.md](./factories.md), [indexing.md](./indexing.md), [manip.md](./manip.md), and [ndarray.md](./ndarray.md).
- Publicly re-exported in [lib.md](./lib.md).
