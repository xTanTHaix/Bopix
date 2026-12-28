---
title: flags.rs — Array Layout & Aliasing Flags
crate: bopix-array
source: crates/bopix-array/src/flags.rs
source_sha256: ff85454147e8
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [flags.rs](../../../crates/bopix-array/src/flags.rs) defines the compact `u16` bitfield `ArrayFlags` and the `compute_flags` function summarizing contiguity, alignment, mutability, zero-stride broadcasting, and negative-stride reversal for any validated view.

## Inputs & Outputs

- **`ArrayFlags(u16)`** (`#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]`):
  - `C_CONTIGUOUS = 1 << 0` — row-major dense layout (ignoring size-1 axes).
  - `F_CONTIGUOUS = 1 << 1` — column-major dense layout (ignoring size-1 axes).
  - `WRITABLE = 1 << 2` — logical view allows mutation (still gated by backing buffer export state at write time).
  - `ALIGNED = 1 << 3` — `(base_ptr + offset) % dtype.align() == 0`.
  - `SIMD_ALIGNED_64 = 1 << 4` — `(base_ptr + offset) % BUFFER_ALIGN == 0` (64-byte alignment hint).
  - `HAS_ZERO_STRIDE = 1 << 5` — at least one axis with `dim > 1` has `stride == 0`.
  - `HAS_NEG_STRIDE = 1 << 6` — at least one axis with `dim > 1` has `stride < 0`.
  - Accessors & constructors: `from_bits(u16)`, `bits(self) -> u16`, `is_c_contiguous`, `is_f_contiguous`, `is_writable`, `is_aligned`, `is_simd_aligned_64`, `has_zero_stride`, `has_neg_stride`, `without_writable`.
- **`compute_flags(dims: &[usize], strides: &[isize], dtype: &DType, raw: &SharedBuffer, offset: usize, requested_writable: bool) -> ArrayFlags`**.

## Algorithm & Dataflow

1. **Contiguity (`compute_contiguity`):**
   - Returns `(true, true)` immediately for 0-D (`dims.is_empty()`) or empty (`dims.contains(&0)`) arrays.
   - Walks axes in reverse for C-contiguity starting from `expected_c = item_size`, skipping `dim == 1`, verifying `stride == expected_c`, and advancing `expected_c *= dim` with checked `isize` math.
   - Walks axes forward identically for F-contiguity.
2. **Hazard Scans:** Checks `any(|(&d, &s)| d > 1 && s == 0)` for `HAS_ZERO_STRIDE` and `any(|(&d, &s)| d > 1 && s < 0)` for `HAS_NEG_STRIDE`.
3. **Writability Gate:** Sets `WRITABLE` if and only if `requested_writable && !has_zero && !raw.is_frozen()`.
4. **Alignment Probes:** Queries `raw.is_aligned_to(offset, dtype.align())` and `raw.is_aligned_to(offset, bopix_mem::BUFFER_ALIGN)`.
- **Complexity:** `O(ndim)` time, `O(1)` stack space.

## Invariants & Edge Cases

- **Broadcast Views Are Never Writable:** Whenever `HAS_ZERO_STRIDE` is set, `WRITABLE` is unconditionally cleared so aliased in-place writes cannot corrupt sibling elements.
- **Frozen Backing Buffers:** `raw.is_frozen()` unconditionally clears `WRITABLE` at flag computation time.
- **Size-1 Axes Ignored:** A size-1 axis with `stride = 0` or arbitrary stride does not trigger `HAS_ZERO_STRIDE`, `HAS_NEG_STRIDE`, or break C/F contiguity.
- **Stride Overflow:** If `item_size` or running `expected_c`/`expected_f` overflows `isize`, contiguity safely reports `false`.
- **Single-Pass Equivalent in `ndarray.rs`:** `NdArray::from_parts_with_layout` computes identical bits in a fused single pass (`validate_layout_and_compute_flags`), and `debug_assert!` cross-checks it against `compute_flags` via `validate_invariants`.

## Connections

- Consumed by [ndarray.md](./ndarray.md) (`NdArray.flags`, `validate_invariants`, `as_endian`, `try_as_contig_bytes`/`_mut`, `view_permuted_owned`).
- Read by [broadcast.md](./broadcast.md), [indexing.md](./indexing.md), [assign.md](./assign.md), [overlap.md](./overlap.md), and [overlap_l3.md](./overlap_l3.md).
- Re-exported in [lib.md](./lib.md).
