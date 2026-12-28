---
title: assign.rs — Safe Overlap-Guarded & Directional Assignment
crate: bopix-array
source: crates/bopix-array/src/assign.rs
source_sha256: 36e2e9053a15
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [assign.rs](../../../crates/bopix-array/src/assign.rs) implements safe overlap-guarded assignment (`assign_with_overlap_guard`), strict zero-staging assignment (`assign_inplace_strict`), and exclusive same-buffer directional subview mutation (`NdArray::assign_subview` / `assign_subview_with_oracle`). All writes acquire `bopix-mem` leases directly to preserve `AtomicExportState` and COW invariants.

## Inputs & Outputs

- **Constant:** `STACK_SCRATCH_BYTES: usize = 64` — stack element buffer for same-buffer overlapping copies.
- **Free Functions:**
  - `assign_with_overlap_guard(dst: &mut NdArray, src: &NdArray, oracle: &DiophantineOracle) -> Result<(), ArrayError>`
  - `assign_inplace_strict(dst: &mut NdArray, src: &NdArray, oracle: &DiophantineOracle) -> Result<(), ArrayError>`
- **Methods on `impl NdArray`:**
  - `assign_subview(&mut self, dst_args: &[SliceArg], src_args: &[SliceArg]) -> Result<(), ArrayError>`
  - `assign_subview_with_oracle(&mut self, dst_args: &[SliceArg], src_args: &[SliceArg], oracle: &DiophantineOracle) -> Result<(), ArrayError>`

## Algorithm & Dataflow

```mermaid
flowchart TD
    Sub["NdArray::assign_subview(&mut self, dst_args, src_args)"] --> Gate["check_writable_target &<br/>strong_count() == 1"]
    Gate --> Slice["slice dst_view & src_view,<br/>validate identical shape/numel"]
    Slice --> Decide["oracle.decide_copy(..., Elementwise)"]
    Decide -- "ExactIdentical / numel == 0" --> Noop["Ok(())"]
    Decide -- "ForwardSafe / BackwardSafe" --> Same["execute_same_buffer_plan<br/>single WriteLease + 64B stack scratch<br/>incremental advance/retreat_pair_offsets"]
    Decide -- "MustStage" --> Stage["stage_source (MemoryGovernor)<br/>-> write_staged_bytes"]

    Two["assign_with_overlap_guard(dst, src, oracle)"] --> V2["check_writable_target &<br/>validate_assign_pair"]
    V2 --> D2["oracle.decide_copy(..., Elementwise)"]
    D2 -- "ExactIdentical" --> Noop2["Ok(())"]
    D2 -- "other" --> Shared{"ptr_eq or strong_count != 1?"}
    Shared -- Yes --> ErrExp["MemError::BufferExported"]
    Shared -- No --> Str{"StringUtf8 & !string_arenas_equal?"}
    Str -- Yes --> XArena["copy_strings_cross_arena<br/>decode -> re-intern -> write slots"]
    Str -- No --> Full["execute_full_plan<br/>(bulk copy_from_slice if C-contig & !backward)"]
```

- **Incremental Offset Steppers:** `advance_one_offset`, `advance_pair_offsets`, and `retreat_pair_offsets` maintain running byte offsets via `step_offset` / `wrap_offset` (native checked `isize` fast path widening to `i128` only on overflow), avoiding `O(ndim)` dot products per element inside hot copy loops.
- **Same-Buffer Directional Copy (`execute_same_buffer_plan`):** Acquires a single `WriteLease`, buffers one element at a time in a `[0u8; 64]` stack array (falling back to `Vec` only when `item_size > 64`), and iterates forward or backward according to `OverlapDecision`. This executes shifts such as `a[:-1] = a[1:]` and `a[1:] = a[:-1]` in place with zero staging allocation.
- **Cross-Arena String Copy (`copy_strings_cross_arena`):** Decodes all source `StringSlot` entries under a `ReadLease`, drops the read lease, reserves `numel * STRING_SLOT_SIZE` via `MemoryGovernor`, re-interns every non-null string into `dst`'s `StringArena`, and writes the remapped 16-byte slots under one `WriteLease`.
- **Full-Array Plan (`execute_full_plan`):** Uses a single `copy_from_slice` when `!backward && dst_c_contig && src_c_contig`; stages through `stage_source` (governed by `MemoryGovernor`) when `decision == OverlapDecision::MustStage`.
- **`assign_inplace_strict`:** Refuses staging allocation and cross-arena string re-interning; returns `ArrayError::OverlappingInPlace` (`E0215`) on non-directional proven overlap, `ArrayError::OverlapSolverExhausted` (`E0226`) on exhausted budget, and `ArrayError::UnsupportedDTypeForOp` for cross-arena `StringUtf8`.
- **Complexity:**
  - `ForwardSafe` / `BackwardSafe` / `Disjoint` non-contiguous: `O(numel * item_size)` with `O(1)` amortized offset updates and `O(1)` stack scratch (`item_size <= 64`).
  - Contiguous `Disjoint`: single bulk `copy_from_slice` (`O(byte_len)`).
  - `MustStage`: `O(byte_len)` extra governed staging buffer plus two passes.

## Invariants & Edge Cases

- **No Silent View Detachment:** For two-handle calls (`assign_with_overlap_guard`, `assign_inplace_strict`), sharing a backing buffer (`ptr_eq`) or having `strong_count() != 1` returns `MemError::BufferExported` unless `ExactIdentical` (which is a no-op). Callers must use `NdArray::assign_subview` for same-owner overlapping subview mutation.
- **Exact Shape & DType Required:** Both `assign_with_overlap_guard` and `assign_inplace_strict` require identical dtype and shape (no implicit broadcasting); mismatches report `BroadcastMismatch` with a hint to reshape/broadcast explicitly.
- **Frozen / Exported / Read-Only Rejection:** `check_writable_target` rejects frozen or exported buffers with `MemError::BufferExported` and non-writable views with `ReadOnlyView`.
- **Empty Arrays (`numel == 0`):** Short-circuit to `Ok(())` after precondition checks.
- **0-D Cross-Arena Strings:** Handled explicitly in `copy_strings_cross_arena` without invoking `advance_coords` on an empty shape.

## Connections

- Uses [overlap_l3.md](./overlap_l3.md) (`DiophantineOracle`, `OpAccessPattern`, `OverlapDecision`, `OverlapVerdict`, `directional_safe_copy`), [indexing.md](./indexing.md) (`SliceArg`, `slice`), [dims.md](./dims.md) (`SmallAxisBuf`), [stepper.md](./stepper.md) (`advance_coords`), [string_arena.md](./string_arena.md), and [ndarray.md](./ndarray.md).
- `assign_with_overlap_guard` and `assign_inplace_strict` are re-exported in [lib.md](./lib.md); `assign_subview` and `assign_subview_with_oracle` are public methods on `NdArray`.
