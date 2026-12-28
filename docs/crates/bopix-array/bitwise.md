---
title: bitwise.rs — Bit Packing, Logic & Deterministic Shifts
crate: bopix-array
source: crates/bopix-array/src/bitwise.rs
source_sha256: a7ffb33c7079
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [bitwise.rs](../../../crates/bopix-array/src/bitwise.rs) implements bit packing/unpacking (`packbits`, `unpackbits` with `BitOrder`), broadcasted elementwise bitwise logic (`bit_and`, `bit_or`, `bit_xor`, `bit_not`), and deterministic non-wrapping bit shifts (`shl`, `shr`).

## Inputs & Outputs

- **`BitOrder`** (`#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]`):
  - `Big` — most-significant bit first (NumPy default).
  - `Little` — least-significant bit first.
- **Methods on `impl NdArray`:**
  - `packbits(&self, axis: Option<isize>, bitorder: BitOrder) -> Result<Self, ArrayError>` (`Bool` or `UInt8` -> `UInt8`)
  - `unpackbits(&self, axis: Option<isize>, count: Option<usize>, bitorder: BitOrder) -> Result<Self, ArrayError>` (`UInt8` -> `UInt8` of `0`/`1`)
  - `bit_and(&self, rhs: &Self)`, `bit_or(&self, rhs: &Self)`, `bit_xor(&self, rhs: &Self)`
  - `bit_not(&self)`
  - `shl(&self, shift: u32)`, `shr(&self, shift: u32)`

## Algorithm & Dataflow

- **`packbits`:** Flattens when `axis == None`; computes `packed_len = dim.div_ceil(8)`, writes one packed `u8` per 8 source elements (`src != 0` sets bit `7 - bit` for `Big`, `bit` for `Little`).
- **`unpackbits`:** Flattens when `axis == None`; computes `max_bits = shape[ax] * 8` (checked), caps output length to `count.map_or(max_bits, |c| c.min(max_bits))`, and extracts `(src >> shift) & 1` via `copy_with_coords`.
- **`bit_and` / `bit_or` / `bit_xor` (`binary_int_op`):** Require matching dtypes in `{Bool, Int8..64, UInt8..64}`, broadcast via `broadcast_shapes` / `broadcast_to`, materialize both operands to logical bytes, and combine byte-by-byte.
- **`bit_not`:** Maps `Bool` bytes via `u8::from(b == 0)`; inverts all integer bytes via `!b`.
- **`shl` / `shr` (`unary_shift` -> `apply_shift_le`):** Accepts signed/unsigned integer scalars (not `Bool`). Converts non-native elements to native endianness before shifting and swaps back afterward. Uses `shift_u64` and `shift_i64` so shifts are deterministic across platforms:
  - When `shift >= bit_width`: `shl` yields `0`; unsigned `shr` yields `0`; signed `shr` yields `-1` if negative else `0` (arithmetic sign-fill).
- **Complexity:**
  - `packbits`, `unpackbits`: `O(out_bits * ndim)`.
  - `bit_and`, `bit_or`, `bit_xor`, `bit_not`, `shl`, `shr`: `O(numel * item_size)` (+ `O(numel * ndim)` if strided).

## Invariants & Edge Cases

- **No Modulo-Width Shift Wrapping:** `shift_u64` and `shift_i64` never invoke Rust wrapping shifts when `shift >= bits`.
- **Canonical `Bool` Inversion:** `bit_not` maps `0 -> 1` and any non-zero `-> 0` for `Bool` (never `0xFF`).
- **Endianness Safety:** `unary_shift` swaps non-native elements around `apply_shift_le`, keeping big-endian integer arrays exact.
- **Note on Host Endianness Assumption:** `unary_shift` swaps when `!order.is_native()` and passes bytes to `from_le_bytes`/`to_le_bytes` in `apply_shift_le`, which matches native-endian layout on little-endian targets.
- **`packbits` Trailing Partial Byte:** Unfilled bit positions remain `0` because the output buffer is zero-allocated.

## Connections

- Uses [broadcast.md](./broadcast.md), [dims.md](./dims.md) (`normalize_axis`), [reshape.md](./reshape.md) (`flatten`), [span.md](./span.md), [stepper.md](./stepper.md), and [ndarray.md](./ndarray.md).
- `BitOrder` is re-exported in [lib.md](./lib.md).
