---
title: setops.rs — Deterministic Set Operations
crate: bopix-array
source: crates/bopix-array/src/setops.rs
source_sha256: 4359d4084beb
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [setops.rs](../../../crates/bopix-array/src/setops.rs) implements `unique`, `isin`, and `intersect1d` over a deterministic total order that treats `-0.0 == +0.0` and groups every `NaN` value together at the tail.

## Inputs & Outputs

- **`UniqueResult`:**
  - `pub values: NdArray` — sorted unique 1-D values.
  - `pub return_index: Option<NdArray>` — `Int64` first-occurrence indices in flattened input.
  - `pub return_inverse: Option<NdArray>` — `Int64` indices reconstructing flattened input from `values`.
  - `pub return_counts: Option<NdArray>` — `Int64` occurrence counts per unique value.
- **Methods on `impl NdArray`:**
  - `unique(&self, want_index: bool, want_inverse: bool, want_counts: bool) -> Result<UniqueResult, ArrayError>`
  - `isin(&self, test_elements: &Self) -> Result<Self, ArrayError>` (`Bool` array with `self.shape()`)
  - `intersect1d(&self, other: &Self) -> Result<Self, ArrayError>` (sorted unique 1-D common values)

## Algorithm & Dataflow

1. **Key Extraction (`extract_sort_keys`):** Converts logical bytes into `SortKey` variants (`Bool`, `Signed`, `Unsigned`, `Float`, `Complex`, `Text`), byte-swapping non-native scalars via `decode_native_scalar` and resolving `StringUtf8` slots via `StringArena::resolve_owned`.
2. **Total Order (`cmp_keys` / `cmp_f64_numeric`):**
   - `(NaN, NaN)` -> `Ordering::Equal`; `NaN` sorts strictly greater than all non-`NaN` values.
   - `(-0.0, +0.0)` and `(+0.0, -0.0)` -> `Ordering::Equal`.
   - All other floats use `f64::total_cmp`.
   - Complex numbers compare real part first, then imaginary part.
3. **`unique` (`unique_with_keys`):** Stably sorts index permutation `0..numel` by `(cmp_keys, orig_idx)`, guaranteeing the first occurrence in flattened order wins for `return_index`. Deduplicates adjacent equal keys while accumulating `counts` and populating `inverse[orig_idx]`.
4. **`isin`:** Extracts unique sorted keys from `test_elements` and probes each element of `self` via `binary_search_by`.
5. **`intersect1d`:** Computes sorted unique arrays/keys for both operands and runs a classic two-pointer merge scan.
- **Complexity:**
  - `unique`: `O(n log n)` time, `O(n)` extra space.
  - `isin`: `O(m log m + n log m)` for `n = self.numel()`, `m = test_elements.numel()`.
  - `intersect1d`: `O(n log n + m log m)`.

## Invariants & Edge Cases

- **Deterministic Tie-Breaking:** Breaking equal-key ties by `orig_idx` ensures `return_index` always selects the earliest flattened position (including among distinct `NaN` bit patterns or `-0.0` vs `+0.0`).
- **Unsupported DTypes:** Rejects `IntervalF64`, `DoubleDouble128`, and `Structured` dtypes with `UnsupportedDTypeForOp`.
- **Matching DType Requirement:** `isin` and `intersect1d` require `self.dtype() == other.dtype()`.
- **String Arena Preservation:** `unique` and `intersect1d` clone the source `StringArena` onto the output array so existing `StringSlot` references remain valid without re-interning.

## Connections

- Uses [ndarray.md](./ndarray.md) (`decode_native_scalar`, `to_logical_bytes`, `string_arena`), [span.md](./span.md), and [string_arena.md](./string_arena.md).
- `UniqueResult` is re-exported in [lib.md](./lib.md).
