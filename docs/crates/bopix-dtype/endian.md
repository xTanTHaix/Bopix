---
title: endian.rs — Lane-Wise Endian Byte Swapping
crate: bopix-dtype
source: crates/bopix-dtype/src/endian.rs
source_sha256: 22e7f0d7547b
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [endian.rs](../../../crates/bopix-dtype/src/endian.rs) performs in-place byte-order swapping for single elements (`swap_element_bytes`) and contiguous slices (`swap_slice_bytes`), keeping multi-lane scalars (`Complex64`, `Complex128`, `IntervalF64`, `DoubleDouble128`) swapped independently per lane and recursing field-by-field for structured records.

## Inputs & Outputs

- `swap_element_bytes(bytes: &mut [u8], dtype: &DType)` — swaps a single encoded element slice in place.
- `swap_slice_bytes(buf: &mut [u8], dtype: &DType)` — swaps all complete elements in a contiguous buffer in place.
- Both functions return `()` and are infallible; mismatched or trailing partial element slices are left untouched.

## Algorithm & Dataflow

`swap_slice_bytes` hoists `DType` / `ScalarKind` dispatch outside the element loop so LLVM can auto-vectorize homogeneous lane swaps:

```mermaid
flowchart TD
    IN["buf: &mut [u8], dtype: &DType"] --> D{"Match dtype"}
    D -- "StringUtf8 or 1B / sub-byte" --> NOP["No-op (LE wire slot or endian-invariant)"]
    D -- "Int16/UInt16/F16/BF16" --> C2["swap_chunks_2 (u16::swap_bytes)"]
    D -- "Int32/UInt32/F32" --> C4["swap_chunks_4 (u32::swap_bytes)"]
    D -- "Int64/UInt64/F64" --> C8["swap_chunks_8 (u64::swap_bytes)"]
    D -- "Complex64" --> C64["Trim to multiple of 8, then swap_chunks_4"]
    D -- "Complex128/IntervalF64/DD128" --> C128["Trim to multiple of 16, then swap_chunks_8"]
    D -- "Structured(layout)" --> ST["For each record chunk: swap_element_bytes"]
```

- `swap_chunks_2`, `swap_chunks_4`, and `swap_chunks_8` convert chunks via `u{16,32,64}::from_ne_bytes(...).swap_bytes().to_ne_bytes()`, emitting `bswap`/SIMD byte-shuffle instructions without `unsafe`.
- For `Structured` types, `swap_element_bytes` computes `field.offset.checked_add(size)` and slices `bytes.get_mut(field.offset..end)`, leaving inter-field and tail padding bytes unmodified.
- **Complexity**:
  - Contiguous scalars: `O(n)` time, `O(1)` auxiliary space.
  - Structured records: `O(n × F)` time (where `F` is total leaf fields per record), `O(depth)` stack space bounded by `MAX_STRUCT_DEPTH = 16`.

## Invariants & Edge Cases

- **Lane-wise swapping**: Reversing an entire 8-byte `Complex64` would swap `(re, im)` into `(im, re)`. Trimming to a multiple of 8 bytes and calling `swap_chunks_4` (or trimming to 16 and calling `swap_chunks_8` for 16-byte pairs) guarantees each lane reverses independently.
- **Partial trailing elements**: `swap_slice_bytes` uses `chunks_exact_mut` (and explicit `buf.len() - (buf.len() % element_size)` for paired types), so trailing partial elements are never corrupted.
- **Single-element length guard**: `swap_scalar_bytes` requires exact length equality (`2`, `4`, `8`, or `16`); shorter or longer slices are no-ops.
- **`StringUtf8`**: Always encoded as little-endian wire slots and therefore never byte-swapped.
- **Zero-sized/sub-byte guards**: `swap_slice_bytes` checks `item_size > 0` before calling `chunks_exact_mut`, and `swap_element_bytes` skips any struct field where `item_size()` returns `None`.

## Connections

- Uses [dtype.md](./dtype.md) (`DType`) and [scalar_kind.md](./scalar_kind.md) (`ScalarKind`).
- Called by [scalar_value.md](./scalar_value.md) (`ScalarValue::encode_ne`) on big-endian hosts.
