---
title: factories.rs — Safe Array Constructors & Mesh Grids
crate: bopix-array
source: crates/bopix-array/src/factories.rs
source_sha256: 43682c8cc1ef
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [factories.rs](../../../crates/bopix-array/src/factories.rs) implements all safe `NdArray` constructors (`zeros`, `empty`, `full`, `ones`, `scalar`, `from_slice`, `from_f64_slice`, `from_i64_slice`, `from_bool_slice`, `from_str_slice`, `arange`, `linspace`, `eye`, `diag`, and `meshgrid`). `empty` is strictly zero-initialized via `zeros` to prevent exposing uninitialized memory.

## Inputs & Outputs

- **`MeshIndexing`** (`#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]`):
  - `Xy` — Cartesian `(x, y)` indexing swapping the first two axes.
  - `Ij` — Matrix `(i, j)` indexing preserving axis order.
- **Constructors on `impl NdArray`:**
  - `zeros(shape, dtype, gov)`, `empty(shape, dtype, gov)` (alias to `zeros`).
  - `full(shape, value: ScalarValue, dtype, gov)`, `ones(shape, dtype, gov)`, `scalar(value, dtype, gov)`.
  - `from_slice<T: ScalarElement>(shape, data, gov)`, `from_f64_slice`, `from_i64_slice`, `from_bool_slice`, `from_str_slice(shape, items: &[Option<&str>], gov)`.
  - `arange(start: f64, stop: f64, delta: f64, gov)`, `linspace(start: f64, stop: f64, num: usize, endpoint: bool, gov)`.
  - `eye(rows, cols, k: isize, dtype, gov)`, `diag(&self, k: isize)`, `meshgrid(arrays: &[&Self], indexing: MeshIndexing)`.

## Algorithm & Dataflow

- **`zeros` / `empty`:** Validates `dtype.item_size()`, computes checked `numel`, `byte_len`, and C-strides, allocates via `SharedBuffer::alloc_zeroed`, attaches a fresh `StringArena` for `DType::StringUtf8`, and constructs via `from_parts`.
- **`full` / `ones` / `scalar`:** Encodes `value` under `OverflowPolicy::Checked`, byte-swaps if `!order.is_native() && !kind.is_endian_invariant()`, allocates zeroed storage, and tiles the encoded bytes across element chunks under a single `WriteLease`.
- **`from_slice` / `from_*_slice`:** Verifies `checked_numel(shape) == data.len()`, serializes native-endian bytes, and validates via `from_raw_bytes_checked`.
- **`from_str_slice`:** Interns every `Some(s)` into a fresh `StringArena` and stores `StringSlot::null()` for `None`.
- **`arange`:** Checks finiteness and `delta != 0.0`, bounds `span = (stop - start) / delta` against `bopix_mem::MAX_ALLOC_BYTES / size_of::<f64>()`, computes ceiling element count, and fills `start + i * delta` in place under one `WriteLease`.
- **`linspace`:** Returns `[0]` for `num == 0` and `[start]` for `num == 1`; otherwise computes `delta = (stop - start) / denom` (`num - 1` when `endpoint`, else `num`) and forces the final element equal to `stop` when `endpoint == true`.
- **`eye`:** Allocates zeroed `[rows, cols]`, encodes `1` (or `true` for `Bool`), and writes along `c = r + k` where in bounds.
- **`diag`:**
  - On 1-D input (length `n`): allocates square `[n + |k|, n + |k|]` and copies elements to the `k`-th diagonal (re-interning `StringUtf8` slots into the output array's new arena).
  - On 2-D input: returns a zero-copy strided 1-D view starting at `(start_r, start_c)` with stride `s0 + s1`.
- **`meshgrid`:** Reshapes each 1-D input into a unit-broadcast shape along its axis, swaps axes 0 and 1 for `MeshIndexing::Xy` when `ndim >= 2`, and calls `broadcast_arrays`.
- **Complexity:**
  - `zeros`, `full`, `arange`, `linspace`, `from_*_slice`: `O(numel * item_size)`.
  - `eye`: `O(rows * cols * item_size)` allocation/zeroing plus `O(min(rows, cols))` writes.
  - `diag` (2-D): `O(1)` zero-copy view. `diag` (1-D): `O((n + |k|)^2 * item_size)`.
  - `meshgrid`: `O(ndim)` zero-copy views (copies only if an input requires copy on reshape).

## Invariants & Edge Cases

- **No Uninitialized Memory:** `empty` delegates directly to `zeros`.
- **Empty & 0-D Support:** `zeros(&[], ...)` creates a 0-D scalar; `zeros(&[0, n], ...)` creates an empty array.
- **`diag` Empty Diagonal:** When `|k|` exceeds matrix dimensions (`len == 0`), returns a read-only zero-length 1-D view at `raw_buffer().len()`.
- **`diag` Non-1D/2D:** Rejects rank 0 or rank `>= 3` with `InvalidShape`.
- **`arange` Safety:** Returns empty `[0]` when step moves away from `stop`; rejects `NaN`, `Inf`, `delta == 0.0`, and spans exceeding `MAX_ALLOC_BYTES` with `InvalidRangeParams`.
- **`linspace` Exact Endpoint:** Pins the last value strictly to `stop` when `endpoint && num >= 2` to prevent floating-point drift.

## Connections

- Uses [dims.md](./dims.md), [element.md](./element.md), [span.md](./span.md), [stepper.md](./stepper.md), [string_arena.md](./string_arena.md), [broadcast.md](./broadcast.md), [reshape.md](./reshape.md), and [manip.md](./manip.md) (`swapaxes`).
- `MeshIndexing` is re-exported in [lib.md](./lib.md).
