---
title: packing.rs — SWAR Sub-Byte Packing, Unpacking & Tail Validation
crate: bopix-quant
source: crates/bopix-quant/src/packing.rs
source_sha256: 91ace9c4273e
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [packing.rs](../../../crates/bopix-quant/src/packing.rs) implements overflow-safe LSB-first packing and unpacking for `Int2` (4 codes/byte), `Int4` (2 codes/byte), and `UInt4` (2 codes/byte) using carry-free SWAR multiplication/bit-folding into `u64` words, branchless sign extension (`sext2`, `sext4`), and strict zero-tail padding validation.

## Inputs & Outputs

- **Public functions**:
  - `packed_byte_len(numel: usize, format: QuantFormat) -> usize` (`const`) — `numel.div_ceil(format.vals_per_byte())`.
  - `pack_codes(codes: &[i8], format: QuantFormat, out: &mut [u8]) -> Result<(), QuantError>`.
  - `unpack_codes(packed: &[u8], numel: usize, format: QuantFormat, out: &mut [i8]) -> Result<(), QuantError>`.
  - `validate_tail_padding(packed: &[u8], numel: usize, format: QuantFormat) -> Result<(), QuantError>`.
- **Crate-internal helpers**:
  - `sext2(raw: u8) -> i8` (`const`), `sext4(raw: u8) -> i8` (`const`).
  - `encode_subbyte_raw(code: i8, format: QuantFormat) -> u8` (`const`).
  - `write_subbyte_raw(packed: &mut [u8], index: usize, raw: u8, format: QuantFormat)`.

## Algorithm & Dataflow

### Carry-Free SWAR Packing

- **`pack4_int2_u8(c0, c1, c2, c3)`** — packs 4 `int2` codes into 1 byte using a single 32-bit multiply:
  - Packs the 4 signed bytes into a little-endian `u32` masked by `0x0303_0303`.
  - Multiplies by `0x0104_1040_u32`: term `(i, j)` lands at bit `8*i + 24 - 6*j`, so all 2-bit windows in byte 3 are strictly disjoint with zero carries.
  - Shifts `>> 24` to yield `(c0) | (c1 << 2) | (c2 << 4) | (c3 << 6)`.
- **`pack8_nibbles_u32(c0..c7)`** — packs 8 nibble codes into 4 bytes inside a `u32`:
  - Loads 8 bytes into `v: u64`.
  - Separates `even = v & 0x000F_000F_000F_000F` and `odd = (v & 0x0F00_0F00_0F00_0F00) >> 4`, ORs into `merged`.
  - Folds by `(merged | (merged >> 8)) & 0x0000_FFFF_0000_FFFF`, then `(pairs | (pairs >> 16)) as u32`.
- **Bulk loops**:
  - `pack_int2_bulk`: processes **32 codes -> 8 bytes (`u64`)** per iteration using 8 calls to `pack4_int2_u8`.
  - `pack_nibbles_bulk`: processes **16 codes -> 8 bytes (`u64`)** per iteration using 2 calls to `pack8_nibbles_u32`.
  - Scalar tail handles remaining elements and guarantees unused high bits in the final byte are zeroed.

### SWAR Unpacking & Branchless Sign Extension

- **`unpack8_int2_u64(packed_u16)`** — expands 2 bytes (8 `int2` codes) into 8 signed `i8` lanes inside a `u64`:
  - Spreads bytes via `s1 = (v | (v << 24)) & 0x0000_00FF_0000_00FF`.
  - Distributes 2-bit slices to 8 byte lanes (`0x03 << 0`, `0x0C << 6`, `0x30 << 12`, `0xC0 << 18`).
  - Performs borrow-free parallel two's-complement sign extension:
    `(raw8 ^ 0x8282_8282_8282_8282).wrapping_sub(0x0202_0202_0202_0202) ^ 0x8080_8080_8080_8080`.
    Setting bit 7 in every lane prevents cross-lane borrow while subtracting bias `2`.
- **`unpack8_nibbles_u64::<SIGNED>(packed_u32)`** — expands 4 bytes (8 nibbles) into 8 lanes inside a `u64`:
  - Spreads via `spread1 = (v | (v << 16)) & 0x0000_FFFF_0000_FFFF` and `spread2 = (spread1 | (spread1 << 8)) & 0x00FF_00FF_00FF_00FF`.
  - Merges low and high nibbles (`lo = spread2 & 0x000F_...`, `hi = (spread2 & 0x00F0_...) << 4`).
  - When `SIGNED == true`, performs borrow-free bias subtraction:
    `(raw8 ^ 0x8888_8888_8888_8888).wrapping_sub(0x0808_0808_0808_0808) ^ 0x8080_8080_8080_8080`.
- **Scalar sign extension**:
  - `sext2(raw)`: `i8::from_ne_bytes([(raw & 0x03) ^ 0x02]).wrapping_sub(2)` (`0..=3 -> [-2, 1]`).
  - `sext4(raw)`: `i8::from_ne_bytes([(raw & 0x0F) ^ 0x08]).wrapping_sub(8)` (`0..=15 -> [-8, 7]`).

### Canonical Zero-Tail Validation (`validate_tail_padding`)

```mermaid
flowchart TD
    IN["packed: &[u8], numel, format"] --> VPB{"vpb == 1 or numel == 0?"}
    VPB -- "Yes" --> OK["Ok(())"]
    VPB -- "No" --> LEN{"packed.len() >= div_ceil(numel, vpb)?"}
    LEN -- "No" --> E1["Err(PackedBufferTooSmall)"]
    LEN -- "Yes" --> REM{"rem = numel % vpb; rem == 0?"}
    REM -- "Yes" --> OK
    REM -- "No" --> MASK["bits_used = rem * (8 / vpb); mask = !((1u8 << bits_used) - 1)"]
    MASK --> CHK{"(packed[last_idx] & mask) != 0?"}
    CHK -- "Yes" --> E2["Err(NonZeroTailPadding)"]
    CHK -- "No" --> OK
```

- **Complexity**:
  - `packed_byte_len`, `validate_tail_padding`: `O(1)` time, `O(1)` space.
  - `pack_codes`, `unpack_codes`: `O(n)` time (`O(n/32)` SWAR iterations for `Int2`, `O(n/16)` for `Int4`/`UInt4`), `O(1)` auxiliary space.

## Invariants & Edge Cases

- **FP8 rejection**: `pack_codes` and `unpack_codes` reject `Fp8E4M3Fn` and `Fp8E5M2` with `QuantError::UnsupportedScheme` (callers must use `quantize_f32` / `dequantize_f32`).
- **Pre-mutation validation**: `pack_codes` validates the entire `codes` slice via `validate_codes_range` (`Int2: [-2, 1]`, `Int4: [-8, 7]`, `UInt4: [0, 15]`) **before** writing to `out`, leaving caller memory untouched on error.
- **`write_subbyte_raw` precondition**: Assumes `packed` starts zeroed and each element index is written at most once (OR-accumulates into the slot).
- **Strict tail zeros**: `unpack_codes` runs `validate_tail_padding` before unpacking so corrupted high bits in the final byte fail immediately with `QuantError::NonZeroTailPadding { byte_index, byte_value }`.

## Connections

- Uses [scheme.md](./scheme.md) (`QuantFormat`).
- Called by [quantize.md](./quantize.md) and [tensor.md](./tensor.md).
- Upstream error types: `bopix_error::{DTypeError, QuantError}`.
