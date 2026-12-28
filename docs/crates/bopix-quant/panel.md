---
title: panel.rs — 2-D NibbleInterleaved Panel Contract
crate: bopix-quant
source: crates/bopix-quant/src/panel.rs
source_sha256: 7856e26d7b14
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [panel.rs](../../../crates/bopix-quant/src/panel.rs) converts 2-D quantized matrices between `LinearRowMajor` and `NibbleInterleaved { nr, k_pack }` layouts—the pre-interleaved panel contract consumed by Phase 5 BLIS register-dequantization microkernels—using hoisted 4-level tile loops and zero-initialized governor-accounted buffers.

## Inputs & Outputs

- **`pack_panel_nibble_interleaved(src: &QuantTensor, nr: usize, k_pack: usize, gov: &Arc<MemoryGovernor>) -> Result<QuantTensor, QuantError>`** — reorders a 2-D `LinearRowMajor` tensor into tiled panel order.
- **`unpack_panel_nibble_interleaved(src: &QuantTensor, gov: &Arc<MemoryGovernor>) -> Result<QuantTensor, QuantError>`** — restores a `NibbleInterleaved` tensor back to exact `LinearRowMajor` layout bit-for-bit.
- `scales` and `zero_points` `SharedBuffer`s are cloned (zero-copy `Arc` bump inside `SharedBuffer`); only `packed` is re-allocated and reordered.

## Algorithm & Dataflow

### Panel Coordinate Mapping

For a matrix of `(rows, cols)` and tile dimensions `(k_pack, nr)`:

- `k_tiles = rows.div_ceil(k_pack)`
- `n_tiles = cols.div_ceil(nr)`
- `tile_elems = k_pack * nr`
- `padded_elems = k_tiles * n_tiles * tile_elems`
- Logical `(r, c)` maps to:
  - `kt = r / k_pack`, `kr = r % k_pack`
  - `nt = c / nr`, `nc = c % nr`
  - `panel_index = ((kt * n_tiles + nt) * k_pack + kr) * nr + nc`

```mermaid
flowchart TD
    IN["src: &QuantTensor"] --> VAL["Acquire src read leases & validate_invariants_with_bytes"]
    VAL --> CHK["Verify nr > 0, k_pack > 0, 2-D shape, expected source layout"]
    CHK --> DIM["checked_panel_dims (checked_mul for linear, tile, padded counts)"]
    DIM --> ALLOC["SharedBuffer::alloc_zeroed(packed_byte_len(out_elems), gov)"]
    ALLOC --> CP["copy_panel::<TO_PANEL> (hoisted format dispatch)"]
    CP -- "Int2" --> S2["copy_panel_subbyte::<2, 3, 1, 0x03, TO_PANEL>"]
    CP -- "Int4 / UInt4" --> S4["copy_panel_subbyte::<1, 1, 2, 0x0F, TO_PANEL>"]
    CP -- "Fp8E4M3Fn / Fp8E5M2" --> BY["copy_panel_bytes::<TO_PANEL> (slice copy_from_slice)"]
    S2 --> VFY["Drop src lease, construct QuantTensor, validate dst invariants"]
    S4 --> VFY
    BY --> VFY
```

- **Const-generic format specialization**: `copy_panel_subbyte` parameterizes `IDX_SHIFT`, `IDX_MASK`, `BIT_SHIFT`, `VAL_MASK`, and `TO_PANEL` as compile-time constants hoisted outside all four nested tile loops `(kt, nt, kr, nc)`, avoiding per-element format or direction branches.
- **FP8 byte copy**: `copy_panel_bytes` copies full contiguous tile rows (`nc_len` bytes) with `copy_from_slice`.
- **Complexity**: `O(rows × cols)` time (visiting only live in-bounds elements; padded slots stay zero from `alloc_zeroed`); `O(packed_byte_len(padded_elems))` memory for packing and `O(packed_byte_len(rows × cols))` for unpacking.

## Invariants & Edge Cases

- **Bit-exact round-trip**: Out-of-bounds tile padding slots and trailing sub-byte bits remain strictly zero because the destination buffer is allocated via `SharedBuffer::alloc_zeroed`.
- **Zero-dimension / non-2-D rejection**: `nr == 0`, `k_pack == 0`, non-2-D shapes, or wrong source `PackedPanelLayout` return `QuantError::InvalidPanelSpec`.
- **Overflow safety**: `checked_panel_dims` guards `rows * cols`, `k_pack * nr`, and `k_tiles * n_tiles * tile_elems` with `checked_mul`, plus `MemoryGovernor::checked_byte_size`.
- **No scratch heap buffers**: Reorders directly from `src_read` into `dst_write` under `gov`.
- **Internal equivalence test**: Unit test `nested_tile_loops_match_panel_index` verifies the hoisted 4-level loop matches the closed-form `panel_index` formula across `(1, 1, 4, 8)`, `(5, 7, 4, 2)`, and `(17, 19, 8, 4)` in both directions.

## Connections

- Uses [scheme.md](./scheme.md), [packing.md](./packing.md) (`packed_byte_len`), [tensor.md](./tensor.md) (`QuantMeta`, `QuantTensor`), `bopix_mem::{MemoryGovernor, SharedBuffer}`, and `bopix_error::QuantError`.
