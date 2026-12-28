---
title: ufunc.rs — Kernel Seams, Ufunc Methods & Direct WriteLease Paths
crate: bopix-iter
source: crates/bopix-iter/src/ufunc.rs
source_sha256: c6881b73622b
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [ufunc.rs](../../../crates/bopix-iter/src/ufunc.rs) defines the pluggable kernel traits (`UnaryKernel`, `BinaryKernel`, `ReduceKernel`) and implements all universal function methods: elementwise `ufunc_unary` / `ufunc_binary`, multi-axis `ufunc_reduce` (with `keepdims`, `initial`, and `where`), `ufunc_accumulate` (with contiguous fiber fast path), `ufunc_reduceat`, `ufunc_outer`, and sequential unbuffered scatter-update (`ufunc_at`, `ufunc_at_bool`). It includes direct exclusive `WriteLease` fast paths that eliminate temporary allocations and per-element atomic lease overhead for disjoint C-contiguous targets.

## Inputs & Outputs

| Symbol | Kind | Responsibility | Complexity |
| --- | --- | --- | --- |
| `UnaryKernel` | `pub trait: Send + Sync` | `op_name`, `supports`, `apply_contig` | Kernel-defined |
| `BinaryKernel` | `pub trait: Send + Sync` | `op_name`, `result_dtype`, `apply_contig`, `apply_splat_lhs`, `apply_splat_rhs` | Kernel-defined |
| `ReduceKernel` | `pub trait: Send + Sync` | `op_name`, `identity`, `combine_pair`, `accumulate_slice`, `accumulate_contig_prefix` (default impl), `reduce_pairwise_contig` | Kernel-defined |
| `ufunc_unary` | `pub fn` | Elementwise unary op with optional `out` | `O(numel)` |
| `ufunc_binary` | `pub fn` | Broadcasted binary op with dtype promotion and optional `out` | `O(out_numel)` |
| `ufunc_reduce` | `pub fn` | Multi-axis reduction with `keepdims`, `initial`, `where_mask` | `O(numel)` |
| `ufunc_accumulate` | `pub fn` | Inclusive running scan along `axis`, preserving shape | `O(numel)` |
| `ufunc_reduceat` | `pub fn` | NumPy-compatible slice reductions along `axis` at `indices` | `O(out_numel + total_slice_len)` |
| `ufunc_outer` | `pub fn` | Outer binary combination with output shape `a.shape ++ b.shape` | `O(numel(a) * numel(b))` |
| `ufunc_at` | `pub fn` | Unbuffered sequential index scatter-update (`N17`) | `O(expected_numel)` |
| `ufunc_at_bool` | `pub fn` | Unbuffered sequential boolean-mask scatter-update | `O(numel(target) + selected)` |

## Algorithm & Dataflow

### Direct `WriteLease` Binary & Unary Paths

```mermaid
flowchart TD
    CALL["ufunc_unary / ufunc_binary(out = Some(dst))"] --> CHK["validate_out + shares_input check"]
    CHK --> DISJ{"!shares_input &&\ndst C-contiguous & native?"}
    DISJ -- "no (alias / strided / BE)" --> STAGED["exec_*_fresh -> to_logical_bytes -> copy_contiguous_into_view"]
    DISJ -- "yes" --> IN_C{"input(s) same-shape,\nC-contiguous & native?"}
    IN_C -- "yes" --> DIRECT["try_as_contig_bytes_mut()\n-> direct kernel.apply_contig (zero CoalescedPlan)"]
    IN_C -- "no" --> PLAN["CoalescedPlan::build_for_fresh_out\n-> run_unary / run_binary directly into dst lease"]
```

- When `out` is `None`, `exec_unary_fresh` and `exec_binary_fresh` allocate a zeroed contiguous buffer and still bypass `CoalescedPlan` when inputs are same-shape, C-contiguous, and native-endian, writing through `buffer.try_begin_write_in_place`.

### `ufunc_accumulate` Fiber Fast Path (`accumulate_contig_prefix`)

`ufunc_accumulate` inspects the target axis stride:

- **Fast path (`contig_fiber == true`):** When `!x_swap`, `x_item == item_size`, `out_axis_stride == 1`, and `x.strides()[ax] == x_item`, it slices each source and destination fiber directly out of `x_lease` and `out_lease` and invokes `kernel.accumulate_contig_prefix(src_fiber, dst_fiber, dim, &native_dtype)`.
- **Fallback (`accumulate_strided_fibers`):** Uses inline `ElemBuf` accumulators (`acc`, `elem`, `temp`), byte-swapping per element if needed and calling `kernel.combine_pair`.

### Direct `WriteLease` Scatter Paths (`ufunc_at`, `ufunc_at_bool`)

Both `ufunc_at` and `ufunc_at_bool` check overlap via `DiophantineOracle::analyze` **and** `ptr_eq`:

- **Disjoint C-contiguous fast path:** Calls `scatter_at_contig_lease` or `scatter_at_bool_contig_lease`, acquiring **one** exclusive `WriteLease` via `target.try_as_contig_bytes_mut()` for the entire scatter loop and executing `apply_scatter_in_lease` with inline `ElemBuf` scratch—eliminating per-element allocation and atomic CAS traffic.
- **Aliased or strided fallback:** When `overlap` is `true`, `stage_native_bytes` snapshots all broadcasted values into native-endian memory *before* the first write, then applies sequential updates via `apply_scatter_element`.

### `ufunc_reduce` Fast Path

When `mask_flat.is_none()`, `!x.dtype().needs_endian_swap()`, `x.flags().is_c_contiguous()`, and `reduced_axes` are trailing, `ufunc_reduce` runs `reduce_trailing_contig_lanes`, feeding contiguous lane slices straight into `kernel.reduce_pairwise_contig`. Otherwise `reduce_strided_lanes` gathers unmasked elements per lane.

## Invariants & Edge Cases

- **Output buffer safety (`validate_out`, `check_at_target`):** Rejects frozen or exported buffers (`E0106`), read-only views (`E0214`), and shared non-aliasing targets (`raw.strong_count() != 1`) before writing. Aliasing targets (e.g., `ufunc_binary(..., a, b, Some(&mut a))`) are permitted because the fresh result is staged first.
- **Identity reduction (`axes = Some([])`):** `ufunc_reduce` still validates `where_mask` and normalizes endianness via `copy_owned_native`.
- **Duplicate indices in `ufunc_at`:** Updates are applied sequentially in row-major order without buffering, so duplicate target coordinates accumulate every corresponding update in order (`N17`).
- **`ufunc_reduceat` empty-slice rule:** When `start >= end` (i.e., `norm_indices[i] >= norm_indices[i + 1]`), NumPy semantics pass through the single element at `start` unreduced.
- **Where-mask validation (`validate_where_mask`):** Requires `ScalarKind::Bool` and broadcast-compatibility strictly onto `x.shape()` (cannot expand `x`'s shape), else returns `IterError::WhereMaskShapeMismatch`.
- **Compatibility parameter:** `_oracle: &DiophantineOracle` is retained on `ufunc_unary` and `ufunc_binary` for signature parity with Layer-3 callers.

## Connections

- **Uses [coalesce.md](./coalesce.md):** `CoalescedPlan::build_for_fresh_out`.
- **Uses [dispatch.md](./dispatch.md):** `ElemBuf`, `run_unary`, `run_binary`.
- **Uses [scalar_ref.md](./scalar_ref.md):** `alloc_contiguous_array`, `encode_scalar_native_stack`, `normalize_reduce_axes`.
- **Uses [util.md](./util.md):** Coordinate, axis/index normalization, and checked byte-slice helpers.
- **Re-exported by [lib.md](./lib.md):** All 3 traits and all 8 `ufunc_*` functions.
