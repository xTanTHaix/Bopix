---
title: ndarray.rs — Core NdArray Struct, Validation & Interop Seams
crate: bopix-array
source: crates/bopix-array/src/ndarray.rs
source_sha256: 4f51741cf1d8
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [ndarray.rs](../../../crates/bopix-array/src/ndarray.rs) defines the core `NdArray` handle, single-pass layout/flag validation (`validate_layout_and_compute_flags`), zero-copy view constructors, FFI export leasing (`begin_export_rw`), C-contiguous SIMD byte-borrowing seams (`try_as_contig_bytes` / `try_as_contig_bytes_mut`), endianness conversion (`as_endian`), safe dtype casting (`astype`), structured field projections (`field`), single-element accessors, and `StringUtf8` extraction/compaction.

## Inputs & Outputs

- **`NdArray`** (`#[derive(Clone)]`, custom `Debug` using `finish_non_exhaustive`):
  - Fields: `raw: SharedBuffer`, `offset: usize`, `dtype: DType`, `flags: ArrayFlags`, `string_arena: Option<Box<StringArena>>`, `layout: LayoutDims`, `gov: Arc<MemoryGovernor>`.
- **Construction & Validation:**
  - `from_parts(...) -> Result<Self, ArrayError>`
  - `from_parts_with_layout(...) -> Result<Self, ArrayError>` (`pub(crate)`)
  - `from_raw_bytes_checked(dims, strides, offset, dtype, bytes, gov) -> Result<Self, ArrayError>`
  - `validate_invariants(&self) -> Result<(), ArrayError>`
- **Metadata Accessors:** `shape`, `strides`, `ndim`, `is_inline_layout`, `numel`, `dtype`, `item_size`, `flags`, `byte_offset`, `raw_buffer`, `raw_buffer_mut` (`pub(crate)`), `governor`, `string_arena`, `string_arena_mut` (`pub(crate)`).
- **Interop & Fast-Path Seams:**
  - `begin_export_rw(&mut self) -> Result<ExportLease, ArrayError>` — acquires a `'static + Send + Sync` exclusive writable export lease (Phase 8 FFI / Tri-Bridge seam).
  - `try_as_contig_bytes(&self) -> Result<Option<(ReadLease<'_>, Range<usize>)>, ArrayError>` — borrows C-contiguous bytes for SIMD fast paths (Phase 3 seam).
  - `try_as_contig_bytes_mut(&mut self) -> Result<Option<(WriteLease<'_>, Range<usize>)>, ArrayError>` — mutably borrows C-contiguous bytes under `WriteLease`.
- **Views, Copies, Casting & Fields:**
  - `view_with_layout`, `view_with_layout_owned` (`pub(crate)`), `view_permuted_owned` (`pub(crate)`), `layout_clone_owned` (`pub(crate)`).
  - `to_owned_contiguous`, `as_endian`, `astype`, `field`, `get_element_bytes`, `set_element_bytes`, `to_strings`, `compact_strings`, `to_logical_bytes`, `copy_with_coords` (`pub(crate)`).
- **Internal Helpers:** `compute_cf_pair`, `decode_native_scalar`.

## Algorithm & Dataflow

```mermaid
flowchart LR
    FP["from_parts / view_with_layout"] --> FPL["from_parts_with_layout"]
    FPL --> Val["validate_layout_and_compute_flags<br/>single forward pass + optional C reverse pass"]
    Val --> Inv["debug_assert!(validate_invariants().is_ok())"]
    Inv --> Arr["NdArray"]

    Arr --> Exp["begin_export_rw<br/>-> ExportLease ('static + Send + Sync)"]
    Arr --> CB["try_as_contig_bytes<br/>-> Option<(ReadLease, Range)>"]
    Arr --> CBM["try_as_contig_bytes_mut<br/>-> Option<(WriteLease, Range)>"]
```

- **Single-Pass Validation (`validate_layout_and_compute_flags`):** Computes `numel` (checked `usize`), `i128` relative byte span (`accumulate_axis_span` with native `isize` fast path widening to `i128` only on overflow), `HAS_ZERO_STRIDE`, `HAS_NEG_STRIDE`, and F-contiguity in one forward pass over `(dims, strides)`, then performs a reverse C-contiguity scan only for non-empty arrays with `ndim > 1`. Checks raw address alignment against `dtype.align()` and `bopix_mem::BUFFER_ALIGN` (64 bytes).
- **Pure Permutation View (`view_permuted_owned`):** Skips span/alignment recomputation because axis permutations preserve accessed byte addresses and alignment; either swaps `C_CONTIGUOUS`/`F_CONTIGUOUS` bits in `O(1)` (`swap_cf == true`) or applies precomputed `compute_cf_pair`, and clears `WRITABLE` if `raw.is_frozen()`.
- **`begin_export_rw`:** Rejects frozen buffers (`MemError::BufferExported`) and non-writable views (`ReadOnlyView`), then delegates to `SharedBuffer::begin_export_rw()`, locking out reads, in-place writes, and duplicate exports until the `ExportLease` drops.
- **`try_as_contig_bytes` / `try_as_contig_bytes_mut`:** Returns `Ok(None)` immediately when `!self.flags.is_c_contiguous()`. For C-contiguous views, computes checked `offset..offset + numel * item_size`, verifies `end <= raw.len()`, and acquires a `ReadLease` (or `WriteLease` after checking `!is_frozen()` and `is_writable()`).
- **`as_endian`:** Clones contiguously, then swaps bytes using `swap_slice_bytes` when every field/scalar uniformly requires swapping, or element-by-element via `swap_element_bytes_to` for mixed-endian structured records.
- **`astype`:** Enforces `casting_kind(&self.dtype, target) <= max_casting`, delegates identical dtypes to `to_owned_contiguous`, `CastingKind::Equiv` to `as_endian`, and converts scalar elements through `decode_native_scalar` + `ScalarValue::encode_le(..., overflow)`.
- **`field`:** Adds `field.offset` to `self.offset` and constructs a zero-copy strided view sharing `self.raw` and the parent shape/strides.
- **Complexity:**
  - Metadata accessors, `view_permuted_owned(swap_cf = true)`: `O(1)`.
  - `from_parts_with_layout`, `validate_invariants`, `field`: `O(ndim)`.
  - `begin_export_rw`, `try_as_contig_bytes`/`_mut`: `O(1)` after contiguity flag check.
  - `to_owned_contiguous`, `to_logical_bytes`: `O(numel * item_size)` for contiguous copy, `O(numel * ndim)` for strided copy.
  - `as_endian`, `astype`, `compact_strings`: `O(numel * item_size)`.

## Invariants & Edge Cases

The 8 structural invariants enforced by `validate_invariants`:
1. `dims.len() == strides.len()`.
2. `checked_numel(dims)` does not overflow `usize`.
3. `dtype.item_size()` is `Some(sz)` with `sz > 0` (sub-byte quantized types are rejected with guidance to use `QuantTensor`).
4. `compute_byte_span` stays within `0..=raw.len()`.
5. Endian-invariant scalar dtypes use `ByteOrder::Little`.
6. `string_arena.is_some()` matches `matches!(dtype, DType::StringUtf8)`.
7. Cached `ArrayFlags` bits exactly match `compute_flags(...)`.
8. Broadcast views (`HAS_ZERO_STRIDE`) are never `WRITABLE`.

Additional edge cases:
- `from_raw_bytes_checked` validates canonical `Bool` bytes (`0` or `1`) recursively inside `DType::Structured` records and validates all `StringUtf8` slots against a fresh `StringArena`.
- `set_element_bytes` rejects frozen buffers (`MemError::BufferExported`), non-writable views (`ReadOnlyView`), mismatched byte lengths, and out-of-bounds coordinates before calling `self.raw.make_unique_write()`.
- `astype` rejects non-scalar and special dtypes (`IntervalF64`, `DoubleDouble128`, `Int2`, `Int4`, `UInt4`, `Structured`, `StringUtf8`).
- `view_with_layout` intersects requested writability with `self.flags.is_writable()`, so a child view can never escalate a read-only parent into writable.

## Connections

- Uses [dims.md](./dims.md), [flags.md](./flags.md), [span.md](./span.md), [stepper.md](./stepper.md), and [string_arena.md](./string_arena.md).
- Extended by `impl NdArray` blocks in [factories.md](./factories.md), [broadcast.md](./broadcast.md), [indexing.md](./indexing.md), [reshape.md](./reshape.md), [manip.md](./manip.md), [bitwise.md](./bitwise.md), [setops.md](./setops.md), and [assign.md](./assign.md).
- Analyzed by [overlap.md](./overlap.md) and [overlap_l3.md](./overlap_l3.md).
- Re-exported in [lib.md](./lib.md).
