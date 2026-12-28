---
title: stencil.rs — Non-Overlapping Halo Domain Partitioner
crate: bopix-iter
source: crates/bopix-iter/src/stencil.rs
source_sha256: 3fd19000b142
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [stencil.rs](../../../crates/bopix-iter/src/stencil.rs) partitions any N-D domain with asymmetric halo radii `(before, after)` into one branch-free `Interior` box plus at most `2 * ndim` disjoint `Boundary` slabs so every coordinate is visited exactly once, and resolves out-of-bounds indices via `resolve_halo_index` with semantics matching `bopix_array::NdArray::pad` bit-for-bit.

## Inputs & Outputs

| Symbol | Kind | Contract | Complexity |
| --- | --- | --- | --- |
| `StencilRegion` | `pub enum` | `Interior` (zero boundary branches) or `Boundary` (halo margin) | — |
| `DomainBox` | `pub struct` | `{ start: Vec<usize>, end: Vec<usize>, region: StencilRegion }` (half-open `[start[k], end[k])`) | — |
| `HaloPartition` | `pub struct` | `{ interior: Option<DomainBox>, boundary_slabs: Vec<DomainBox> }` | — |
| `partition_halo_domain` | `pub fn` | `(shape: &[usize], radii: &[(usize, usize)]) -> Result<HaloPartition, IterError>` | `O(ndim^2)` |
| `resolve_halo_index` | `pub fn` | `(pos: i128, dim: usize, mode: PadMode) -> Option<usize>` | `O(1)` |
| `for_each_stencil_site` | `pub fn` | Visits `interior` first, then each slab in `boundary_slabs` | `O(numel)` |

## Algorithm & Dataflow

```mermaid
flowchart TD
    IN["shape, radii = [(lo_k, hi_k)]"] --> LEN{"radii.len() == shape.len()?"}
    LEN -- "no" --> ERR["IterError::StencilRadiusMismatch"]
    LEN -- "yes" --> Z{"shape contains 0?"}
    Z -- "yes" --> EMPTY["interior: None, boundary_slabs: []"]
    Z -- "no" --> FIT{"for all k: dim_k > lo_k + hi_k?"}
    FIT -- "no" --> ALL_B["interior: None, 1 Boundary box [0..shape]"]
    FIT -- "yes" --> SPLIT["interior = [lo_k .. dim_k - hi_k)\nbuild_boundary_slabs (<= 2 * ndim)"]
```

To guarantee zero overlap between slabs, `build_boundary_slabs` clips axis `j` differently depending on its relation to slab axis `axis`:

- For `j < axis`: clipped to the interior span `[lo_j, dim_j - hi_j)` (already covered by earlier slabs).
- For `j == axis`: `[0, lo_axis)` (if `lo_axis > 0`) and/or `[dim_axis - hi_axis, dim_axis)` (if `hi_axis > 0`).
- For `j > axis`: full extent `[0, dim_j)`.

This produces an exact partition of `[0, shape[0]) × ... × [0, shape[d-1])` with at most `2 * ndim` boundary slabs.

### Boundary Resolution (`resolve_halo_index`)

Fast path converts `(pos, dim)` to `isize`; values outside `isize` fall back to `resolve_halo_index_wide` using `i128`:

- In-bounds (`0 <= pos < dim`): returns `Some(pos)`.
- `PadMode::Constant(_)`: returns `None`.
- `PadMode::Edge`: clamps to `Some(0)` or `Some(dim - 1)`.
- `PadMode::Reflect`: folds with `period = 2 * (dim - 1)` via `rem_euclid`; returns `Some(0)` when `dim == 1`.
- `PadMode::Wrap`: wraps via `pos.rem_euclid(dim)`.

## Invariants & Edge Cases

- **Zero-length axes:** `partition_halo_domain` returns an empty partition; `resolve_halo_index` returns `None` for non-constant modes; `for_each_stencil_site` rejects non-constant modes with positive radii using `IterError::InvalidStencilBoundary`.
- **Overflow-safe interior test:** Checks `lo.checked_add(hi).is_some_and(|sum| dim > sum)` so oversized radii never wrap into a bogus interior box.
- **Period overflow in Reflect:** If `2 * (dim - 1)` overflows `isize`, `resolve_halo_index` delegates to the `i128` wide path.
- **0-D domains:** `visit_box` calls `visit(&[], box_.region)` once.

## Connections

- **Upstream dependency:** `bopix_array::PadMode`, `bopix_error::IterError`.
- **Re-exported by [lib.md](./lib.md):** `DomainBox`, `HaloPartition`, `StencilRegion`, `for_each_stencil_site`, `partition_halo_domain`, `resolve_halo_index`.
