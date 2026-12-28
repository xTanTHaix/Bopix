---
title: util.rs — Internal Coordinate, Normalization & Byte-Slice Helpers
crate: bopix-iter
source: crates/bopix-iter/src/util.rs
source_sha256: 1c0c80c400d4
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [util.rs](../../../crates/bopix-iter/src/util.rs) centralizes crate-private (`pub(crate)`) coordinate odometers, signed axis and index normalization, element-stride calculation, and bounds-checked byte-slice read/write helpers shared across `dispatch`, `scalar_ref`, and `ufunc`.

## Inputs & Outputs

| Symbol | Inputs | Output | Complexity |
| --- | --- | --- | --- |
| `shape_error` | `reason: &'static str` | `IterError::Array(ArrayError::InvalidShape)` | `O(1)` |
| `offset_error` | — | `IterError::Array(ArrayError::InvalidShape)` | `O(1)` |
| `advance_coords` | `coords: &mut [usize], shape: &[usize]` | `bool` (`false` on wrap-around) | `O(ndim)` worst, `O(1)` amortized |
| `visit_coords` | `shape: &[usize], visit: F` | `Result<(), IterError>` | `O(numel)` |
| `normalize_axis` | `axis: isize, ndim: usize` | `Result<usize, IterError>` (`ArrayError::InvalidAxis`) | `O(1)` |
| `normalize_index` | `axis: usize, index: isize, dim: usize` | `Result<usize, IterError>` (`ArrayError::IndexOutOfBounds` / `E0209`) | `O(1)` |
| `put_bytes` | `dst: &mut [u8], src: &[u8]` | `Result<(), IterError>` | `O(src.len())` |
| `get_array<const N: usize>` | `slice: &[u8]` | `Result<[u8; N], IterError>` | `O(1)` |
| `element_strides` | `shape: &[usize]` | `Result<Vec<usize>, IterError>` (row-major element strides) | `O(ndim)` |
| `read_bytes_at` | `source: &[u8], offset: i128, item_size: usize, dst: &mut [u8]` | `Result<(), IterError>` | `O(item_size)` |
| `write_bytes_at` | `target: &mut [u8], offset: i128, src: &[u8]` | `Result<(), IterError>` | `O(src.len())` |

## Algorithm & Dataflow

```mermaid
flowchart LR
    CALL["dispatch / scalar_ref / ufunc"] --> COORD["advance_coords / visit_coords / element_strides"]
    CALL --> NORM["normalize_axis / normalize_index (i128 arithmetic)"]
    CALL --> IO["get_array / put_bytes / read_bytes_at / write_bytes_at"]
    IO --> ERR["shape_error / offset_error -> IterError"]
```

- `advance_coords` increments a row-major coordinate odometer from innermost to outermost axis, resetting wrapped axes to `0` and returning `false` when the outermost axis wraps.
- `normalize_axis` and `normalize_index` widen operands to `i128` before adding `ndim` or `dim` for negative indices, eliminating signed-overflow edge cases near `isize::MIN`.
- `read_bytes_at` and `write_bytes_at` convert `i128` byte offsets via `usize::try_from`, compute `off.checked_add(len)`, and slice with `.get` / `.get_mut`—returning `offset_error()` on any negative, overflowing, or out-of-bounds access.

## Invariants & Edge Cases

- **Empty shapes in `visit_coords`:** If `shape` contains `0`, the callback is never invoked and `Ok(())` is returned. If `shape` is empty (`0-D`), the callback is invoked exactly once with `&[]`.
- **Overflow-safe element strides:** `element_strides` multiplies dimensions with `checked_mul`, failing cleanly with `shape_error` instead of wrapping.
- **No panicking indexing:** Every byte-slice read and write uses fallible `.get` / `.get_mut` and `try_from`.
- **Module visibility:** `util` is declared as private `mod util;` in [lib.rs](../../../crates/bopix-iter/src/lib.rs); none of its helpers are part of the public crate API.

## Connections

- **Used by [dispatch.md](./dispatch.md):** `offset_error`, `read_bytes_at`, `shape_error`, `write_bytes_at`.
- **Used by [scalar_ref.md](./scalar_ref.md):** `advance_coords`, `element_strides`, `get_array`, `normalize_axis`, `put_bytes`, `shape_error`, `visit_coords`.
- **Used by [ufunc.md](./ufunc.md):** `advance_coords`, `element_strides`, `get_array`, `normalize_axis`, `normalize_index`, `offset_error`, `put_bytes`, `read_bytes_at`, `shape_error`, `visit_coords`, `write_bytes_at`.
