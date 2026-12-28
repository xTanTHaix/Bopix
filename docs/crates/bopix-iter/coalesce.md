---
title: coalesce.rs — Joint Multi-Operand Axis Coalescing
crate: bopix-iter
source: crates/bopix-iter/src/coalesce.rs
source_sha256: ee05c03edbfc
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [coalesce.rs](../../../crates/bopix-iter/src/coalesce.rs) builds a joint `CoalescedPlan` across `N` broadcasted operands by validating shapes and tile budgets, dropping unit axes, sorting surviving axes from outermost to innermost by byte stride, merging adjacent axes that are jointly contiguous across *every* operand, and classifying the inner loop into `InnerDispatch` for the three-speed executor.

## Inputs & Outputs

| Symbol | Kind | Contract |
| --- | --- | --- |
| `L1_TILE_BYTES` | `pub const usize` | `32 * 1024` (32 KiB L1 working-set budget per tile) |
| `MIN_TILE_ELEMS` | `pub const usize` | `256` (minimum tile count when L1 budget permits) |
| `MAX_TILE_ELEMS` | `pub const usize` | `1024` (maximum elements per gather/scatter tile) |
| `InnerDispatch` | `pub enum` | `Empty`, `Scalar`, `ContiguousFastPath`, `BroadcastSplat`, `L1BufferedGatherScatter { tile_elems }` |
| `CoalescedPlan` | `pub struct` | `{ shape, strides_per_op, item_sizes, dispatch, total_numel, simd_aligned_64 }` |
| `CoalescedPlan::build` | `pub fn` | `(operands: &[&NdArray], has_output: bool, tile_override: Option<usize>) -> Result<Self, IterError>` |
| `CoalescedPlan::build_for_fresh_out` | `pub fn` | `(inputs: &[&NdArray], out_shape: &[usize], out_item_size: usize, out_native: bool, tile_override: Option<usize>) -> Result<Self, IterError>` |
| `CoalescedPlan::default_tile_elems` | `pub fn` | `(item_sizes: &[usize]) -> usize` |

## Algorithm & Dataflow

Time complexity is `O(N * D + D log D)` where `N` is operand count and `D` is broadcast rank; space complexity is `O(N * D)`.

```mermaid
flowchart TD
    IN["operands / inputs + optional out"] --> VAL["collect_item_sizes + validate_tile_override"]
    VAL --> SHAPE["resolve_target_shape / broadcast_shapes\n(out must match exact broadcast shape)"]
    SHAPE --> EXP["expand_strides (right-aligned, dim==1 -> stride 0)"]
    EXP --> ZERO{"Any dim == 0?"}
    ZERO -- "yes" --> RET_E["InnerDispatch::Empty"]
    ZERO -- "no" --> ONE{"total_numel == 1?"}
    ONE -- "yes" --> RET_S["InnerDispatch::Scalar"]
    ONE -- "no" --> SORT["collect_sorted_axes\n(drop dim<=1, sort desc by primary_key)"]
    SORT --> MERGE["coalesce_axes\n(merge iff outer == inner * dim for ALL ops)"]
    MERGE --> CLASS["classify_dispatch\n(all_native required for FastPath / BroadcastSplat)"]
```

### Axis Sort Key (`AxisInfo`)

- `primary_key()` uses `out_abs` (output non-zero byte stride magnitude) when `has_output` is `true` and output stride is nonzero; otherwise it uses `min_input_abs` (smallest nonzero input stride magnitude), defaulting to `i128::MAX`.
- Sorting order is descending `primary_key`, then descending `has_input_zero` (broadcast axes move inward/toward equal-stride ties), then ascending original `axis` index for determinism.

### Dispatch Classification (`classify_dispatch`)

1. **`ContiguousFastPath`:** `all_native` is `true` and every operand's innermost stride equals `+item_size`.
2. **`BroadcastSplat`:** `all_native` is `true`. When `has_output == true`, output inner stride equals `+item_size`, at least one input has inner stride `0`, and all other inputs equal `+item_size`. When `has_output == false`, at least one operand is contiguous, at least one is `0`, and all are one or the other.
3. **`L1BufferedGatherScatter { tile_elems }`:** Everything else (negative strides, non-unit strides, big-endian operands). `tile_elems` uses `tile_override` if supplied, else `default_tile_elems`: `(L1_TILE_BYTES / total_item_bytes.max(1)).clamp(1, MAX_TILE_ELEMS)`.

## Invariants & Edge Cases

- **No silent output broadcast:** When `has_output == true`, `out` must already match the broadcasted input shape or `IterError::OutputShapeMismatch` is returned.
- **L1 budget precedence:** If summed element size exceeds `128 B/elem` (`L1_TILE_BYTES / MIN_TILE_ELEMS`), `default_tile_elems` shrinks below `MIN_TILE_ELEMS` (down to `1`) so the tile stays within 32 KiB.
- **Tile override validation:** `validate_tile_override` rejects `0`, `> MAX_TILE_ELEMS`, or `requested * total_item_bytes > L1_TILE_BYTES` with `IterError::InvalidTileSize`.
- **SIMD alignment seam:** `is_operand_simd_aligned_64` checks `raw_buffer().is_aligned_to_pow2(64)` and `byte_offset().trailing_zeros() >= 6`. `build_for_fresh_out` assumes freshly allocated output buffers are 64-byte aligned at offset `0`.
- **Sub-byte dtypes:** Rejected with `IterError::UnsupportedOpDType` when `dtype().item_size()` is `None` or `out_item_size == 0`.
- **Overflow-safe merge:** `coalesce_axes` checks both `inner_stride.checked_mul(dim_isize)` and `shape[last].checked_mul(dim)` before merging.

## Connections

- **Consumed by [dispatch.md](./dispatch.md):** `run_unary` and `run_binary` dispatch directly on `CoalescedPlan`.
- **Consumed by [ufunc.md](./ufunc.md):** Non-fast-path calls construct plans via `CoalescedPlan::build_for_fresh_out`.
- **Re-exported by [lib.md](./lib.md):** `CoalescedPlan`, `InnerDispatch`, `L1_TILE_BYTES`, `MIN_TILE_ELEMS`, `MAX_TILE_ELEMS`.
