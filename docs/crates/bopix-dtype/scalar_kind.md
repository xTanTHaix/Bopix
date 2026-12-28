---
title: scalar_kind.rs — ScalarKind Registry, Wire IDs & DLPack
crate: bopix-dtype
source: crates/bopix-dtype/src/scalar_kind.rs
source_sha256: dee5855b1ba9
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [scalar_kind.rs](../../../crates/bopix-dtype/src/scalar_kind.rs) defines the 24-variant `#[repr(u8)]` `ScalarKind` registry, its 11-category `KindClass` taxonomy, permanently frozen bijective `u16` wire identifiers, element size/alignment metadata, and `DLPack` v1.0 `DLDataType` conversion.

## Inputs & Outputs

- **`DLDataType`** (`#[repr(C)]`): C-ABI descriptor matching `dlpack.h` with `code: u8`, `bits: u8`, and `lanes: u16`.
- **`KindClass`** (`#[repr(u8)]`): 11 semantic categories (`Bool`, `SignedInt`, `UnsignedInt`, `Float`, `Complex`, `SubByteSigned`, `SubByteUnsigned`, `Float8`, `Verified`, `Structured`, `String`).
- **`ScalarKind`** (`#[repr(u8)]`): 24 element discriminants plus `ScalarKind::ALL: [Self; 24]` for exhaustive testing.
- **Public `const` methods on `ScalarKind`**:
  - `to_wire_id(self) -> u16` / `from_wire_id(wire_id: u16) -> Result<Self, DTypeError>`.
  - `name(self) -> &'static str`.
  - `kind_class(self) -> KindClass`.
  - `byte_size(self) -> Option<usize>` (`None` for packed sub-byte and `Structured`).
  - `align(self) -> usize`.
  - `is_sub_byte(self) -> bool`, `is_endian_invariant(self) -> bool`, `is_dense_array_kind(self) -> bool`.
  - `to_dlpack(self) -> Option<DLDataType>`.

## Algorithm & Dataflow

Every lookup is an exhaustive `const fn` match compiled to a direct jump table or constant mapping with no hashing, global state, or allocation.

### Wire ID & DLPack Mapping Table

| `ScalarKind` | `name()` | `KindClass` | Wire ID (`u16`) | `byte_size()` | `align()` | `DLDataType` `(code, bits, lanes)` |
| --- | --- | --- | --- | --- | --- | --- |
| `Bool` | `"bool"` | `Bool` | `1` | `Some(1)` | `1` | `(6, 8, 1)` (`kDLBool`) |
| `Int8` | `"int8"` | `SignedInt` | `10` | `Some(1)` | `1` | `(0, 8, 1)` (`kDLInt`) |
| `Int16` | `"int16"` | `SignedInt` | `11` | `Some(2)` | `2` | `(0, 16, 1)` |
| `Int32` | `"int32"` | `SignedInt` | `12` | `Some(4)` | `4` | `(0, 32, 1)` |
| `Int64` | `"int64"` | `SignedInt` | `13` | `Some(8)` | `8` | `(0, 64, 1)` |
| `UInt8` | `"uint8"` | `UnsignedInt` | `20` | `Some(1)` | `1` | `(1, 8, 1)` (`kDLUInt`) |
| `UInt16` | `"uint16"` | `UnsignedInt` | `21` | `Some(2)` | `2` | `(1, 16, 1)` |
| `UInt32` | `"uint32"` | `UnsignedInt` | `22` | `Some(4)` | `4` | `(1, 32, 1)` |
| `UInt64` | `"uint64"` | `UnsignedInt` | `23` | `Some(8)` | `8` | `(1, 64, 1)` |
| `Float16` | `"float16"` | `Float` | `30` | `Some(2)` | `2` | `(2, 16, 1)` (`kDLFloat`) |
| `BFloat16` | `"bfloat16"` | `Float` | `31` | `Some(2)` | `2` | `(4, 16, 1)` (`kDLBfloat`) |
| `Float32` | `"float32"` | `Float` | `32` | `Some(4)` | `4` | `(2, 32, 1)` |
| `Float64` | `"float64"` | `Float` | `33` | `Some(8)` | `8` | `(2, 64, 1)` |
| `Complex64` | `"complex64"` | `Complex` | `40` | `Some(8)` | `4` | `(5, 64, 1)` (`kDLComplex`) |
| `Complex128` | `"complex128"` | `Complex` | `41` | `Some(16)` | `8` | `(5, 128, 1)` |
| `Int2` | `"int2"` | `SubByteSigned` | `100` | `None` | `1` | `None` |
| `Int4` | `"int4"` | `SubByteSigned` | `101` | `None` | `1` | `None` |
| `UInt4` | `"uint4"` | `SubByteUnsigned` | `102` | `None` | `1` | `None` |
| `Fp8E4M3Fn` | `"fp8_e4m3fn"` | `Float8` | `110` | `Some(1)` | `1` | `None` |
| `Fp8E5M2` | `"fp8_e5m2"` | `Float8` | `111` | `Some(1)` | `1` | `None` |
| `IntervalF64` | `"interval_f64"` | `Verified` | `200` | `Some(16)` | `8` | `None` |
| `DoubleDouble128` | `"f128_dd"` | `Verified` | `201` | `Some(16)` | `8` | `None` |
| `Structured` | `"structured"` | `Structured` | `1000` | `None` | `1` | `None` |
| `StringUtf8` | `"string_utf8"` | `String` | `1001` | `Some(16)` | `8` | `None` |

- **Complexity**: All methods execute in `O(1)` time and `O(1)` space (`size_of::<ScalarKind>() == 1`).

## Invariants & Edge Cases

- **Frozen bijective wire IDs**: `to_wire_id` and `from_wire_id` form an explicit bijection decoupled from enum ordinals and hashers, so reordering or adding variants never corrupts persisted wire IDs. Unknown IDs return `DTypeError::UnknownWireId { wire_id }`.
- **Sub-byte vs dense storage**: `is_dense_array_kind()` is `!is_sub_byte()`; `Int2`, `Int4`, and `UInt4` return `byte_size() == None` because multiple elements share a byte.
- **Endian invariance**: `Bool`, `Int8`, `UInt8`, `Int2`, `Int4`, `UInt4`, `Fp8E4M3Fn`, `Fp8E5M2`, and `StringUtf8` return `is_endian_invariant() == true`.
- **Verified & composite alignment**: `Complex64` aligns to 4 bytes (two `f32` lanes), while `Complex128`, `IntervalF64`, `DoubleDouble128`, and `StringUtf8` align to 8 bytes (matching their 64-bit component lanes).
- **DLPack scope**: `DLDataType` uses `kDLInt = 0`, `kDLUInt = 1`, `kDLFloat = 2`, `kDLBfloat = 4`, `kDLComplex = 5`, `kDLBool = 6` with `lanes = 1` (`code = 3` is unused/reserved in DLPack for opaque handles). Sub-byte, FP8, verified, structured, and string kinds return `None`.
- **`IntervalF64` / `DoubleDouble128`**: Present as metadata tags in Phase 1; arithmetic kernels live outside this crate in Phase 2 (`bopix-verified`).

## Connections

- Upstream error type: `bopix_error::DTypeError`.
- Consumed across the entire crate: [dtype.md](./dtype.md), [promote.md](./promote.md), [casting.md](./casting.md), [endian.md](./endian.md), and [scalar_value.md](./scalar_value.md).
