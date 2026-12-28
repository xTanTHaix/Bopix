---
title: dtype.rs — DType Descriptor & Bool Validators
crate: bopix-dtype
source: crates/bopix-dtype/src/dtype.rs
source_sha256: 3065f15b0af6
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [dtype.rs](../../../crates/bopix-dtype/src/dtype.rs) defines `DType`—the top-level element descriptor combining `ScalarKind` with `ByteOrder`, fixed 16-byte `StringUtf8` slots, or `Arc<StructLayout>` records—along with canonical boolean byte validators (`0x00` or `0x01`).

## Inputs & Outputs

- **`DType` enum**:
  - `DType::Scalar { kind: ScalarKind, order: ByteOrder }` — zero-heap fast path for all primitive, sub-byte, FP8, and verified kinds.
  - `DType::StringUtf8` — fixed 16-byte SSO UTF-8 slot (`STRING_SLOT_SIZE`).
  - `DType::Structured(Arc<StructLayout>)` — reference-counted immutable record layout.
- **Associated constants**: `BOOL`, `I8`, `I16`, `I32`, `I64`, `U8`, `U16`, `U32`, `U64`, `F16`, `BF16`, `F32`, `F64`, `C64`, `C128` (all native-endian `DType::Scalar`).
- **Constructors & transforms**:
  - `scalar_native(kind: ScalarKind) -> Self` (`const`).
  - `scalar_with_order(kind: ScalarKind, order: ByteOrder) -> Self` (`const`).
  - `structured(layout: StructLayout) -> Self`.
  - `into_native_if_scalar(self) -> Self`.
  - `with_byte_order(&self, order: ByteOrder) -> Self` (recursively rewrites struct fields).
- **Queries**: `kind_name()`, `scalar_kind()`, `item_size() -> Option<usize>`, `align() -> usize`, `byte_order() -> ByteOrder`, `needs_endian_swap() -> bool`, and `Display` (`<float32`, `>int16`, `uint8`, `string_utf8`, `struct[size=..., align=...]`).
- **Boolean validators**:
  - `validate_bool_byte(byte: u8) -> Result<bool, DTypeError>` (`const`).
  - `validate_bool_slice(bytes: &[u8]) -> Result<(), DTypeError>`.

## Algorithm & Dataflow

### Endian Normalization

`scalar_native` and `scalar_with_order` enforce that any `ScalarKind` with `is_endian_invariant() == true` stores `ByteOrder::Little`. Consequently, `needs_endian_swap()` returns `false` for all 1-byte/sub-byte scalars and `StringUtf8`, and checks `fields().iter().any(|f| f.dtype.needs_endian_swap())` for `Structured` layouts.

### Chunked Boolean Slice Validation

```mermaid
flowchart TD
    IN["bytes: &[u8]"] --> CH["chunks_exact(64)"]
    CH --> OR["OR-reduce 64 bytes into acc: u8"]
    OR --> CMP{"acc > 1?"}
    CMP -- "No (all bytes in 0..=1)" --> NEXT["Next 64 B chunk"]
    CMP -- "Yes (some byte >= 2)" --> RESCAN["Scan offending chunk via validate_bool_byte"]
    RESCAN --> ERR["Return Err(InvalidBoolByte) at first bad byte"]
    NEXT --> REM["Validate remainder (< 64 B) byte-by-byte"]
    REM --> OK["Return Ok(())"]
```

Any byte `>= 2` sets at least one bit above bit 0, so a branchless OR reduction guarantees `acc > 1` iff the chunk contains an invalid byte. Only the offending chunk is re-scanned to report the exact first invalid byte value.

- **Complexity**:
  - Scalar descriptor queries: `O(1)` time, `O(1)` space.
  - `StructLayout` queries (`needs_endian_swap`, `with_byte_order`): `O(T)` time over total leaf fields `T`.
  - `validate_bool_slice`: `O(n)` time, `O(1)` auxiliary space.

## Invariants & Edge Cases

- `DType::StringUtf8` reports `item_size() == Some(16)`, `align() == 8`, and `byte_order() == ByteOrder::Little`.
- `DType::Display` omits the `<`/`>` prefix when `kind.is_endian_invariant()` is `true`.
- `validate_bool_byte` accepts only `0` and `1`; any byte `2..=255` returns `DTypeError::InvalidBoolByte { byte }`.
- `validate_bool_slice` handles empty slices and lengths not divisible by 64 via `chunks_exact(64).remainder()`.

## Connections

- Uses [byte_order.md](./byte_order.md), [scalar_kind.md](./scalar_kind.md), [string_slot.md](./string_slot.md) (`STRING_SLOT_SIZE`), and [structured.md](./structured.md) (`StructLayout`).
- Used by [promote.md](./promote.md), [casting.md](./casting.md), [endian.md](./endian.md), and [structured.md](./structured.md).
