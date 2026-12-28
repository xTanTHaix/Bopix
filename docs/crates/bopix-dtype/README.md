---
title: bopix-dtype Crate Overview
crate: bopix-dtype
source: crates/bopix-dtype
source_sha256: b481fe4d16c2
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** `bopix-dtype` defines the core data type system for `bopix`: 24 fixed-discriminant scalar kinds with bijective `u16` wire identifiers and `DLPack` v1.0 mappings, endian-aware `DType` descriptors, canonical boolean byte validation, exact pure-Rust IEEE/OCP floating-point conversions, NEP 50 / Array API strict promotion rules, 5-level casting and architecture-independent saturating casts, lane-wise endian swapping, C-aligned and packed structured layouts, and 16-byte POD small-string-optimization (SSO) slots.

## Architecture & Guarantees

Configured in [Cargo.toml](../../../crates/bopix-dtype/Cargo.toml) and [lib.rs](../../../crates/bopix-dtype/src/lib.rs), `bopix-dtype` enforces:

- **`#![no_std]` with `extern crate alloc`**: Core scalar metadata, conversions, promotion, and casting run without `std`; `alloc` is used only for `Arc<StructLayout>`, field names, and error diagnostic strings.
- **`#![forbid(unsafe_code)]`**: All bit manipulation, LUT lookups, endian swaps, and byte validations are pure safe Rust.
- **Single workspace dependency**: Depends solely on `bopix-error`, exposing a `std` feature flag forwarding to `bopix-error/std`.
- **Zero-heap primitive fast path**: All 22 scalar kinds in `DType::Scalar` are stack values with no heap allocation. Only `DType::Structured` wraps its immutable layout in `Arc<StructLayout>`.

## Inputs & Outputs

- **Inputs**: Raw wire identifiers (`u16`), `ScalarKind` / `DType` descriptors, `WeakKind` literals, `ScalarValue` constants, raw element byte slices, IEEE binary16/binary32/binary64/BF16/FP8 bit patterns, UTF-8 strings, and structured field lists.
- **Outputs**: Validated `DType` and `StructLayout` descriptors, `DLDataType` structs, exact converted bit patterns or `f32` values, promoted `DType` / `ScalarKind` results, `CastingKind` classifications, byte-swapped buffers, `StringSlot` 16-byte wire slots, and `bopix_error::{DTypeError, ArrayError}` errors on invalid inputs.

## Algorithm & Dataflow

The diagram below shows how promotion, casting, and representation modules connect across `bopix-dtype`:

```mermaid
flowchart TD
    BO["byte_order.rs (ByteOrder)"] --> DT["dtype.rs (DType)"]
    SK["scalar_kind.rs (ScalarKind, DLDataType, KindClass)"] --> DT
    ST["structured.rs (StructLayout, StructField)"] --> DT
    SS["string_slot.rs (StringSlot)"] --> DT

    DT --> PR["promote.rs (promote_dtypes, promote_with_weak)"]
    SK --> PR
    DT --> CA["casting.rs (casting_kind, OverflowPolicy, cast_f64_to_*)"]
    SK --> CA
    DT --> EN["endian.rs (swap_element_bytes, swap_slice_bytes)"]
    SK --> EN

    FC["float_conv.rs (f16, bf16, fp8 LUTs & RNE)"] --> SV["scalar_value.rs (ScalarValue::encode_le/ne)"]
    CA --> SV
    PR --> SV
    SK --> SV
    EN --> SV
```

### Complexity Summary

- Wire ID encoding/decoding and `DLPack` mapping: `O(1)` constant-time match.
- IEEE/OCP float conversions: `O(1)` branchless/LUT (`2 × 1 KiB` compile-time FP8 lookup tables; single `leading_zeros` normalization for subnormal `f16`).
- Type promotion and casting classification: `O(1)` for scalars; `O(F)` equality/field scan for `Structured` layouts of `F` fields.
- Boolean slice validation: `O(n)` using 64-byte branchless OR-reduction chunks.
- Endian byte-swapping: `O(n)` contiguous chunk swaps (`2`, `4`, `8` bytes) with dispatch hoisted outside element loops; `O(n × F)` recursive traversal for structured records.

## Module Index

| Module | Source | Summary |
| --- | --- | --- |
| [lib.md](./lib.md) | [lib.rs](../../../crates/bopix-dtype/src/lib.rs) | Crate root, `#![no_std]` / `#![forbid(unsafe_code)]` attributes, and flat public re-exports. |
| [byte_order.md](./byte_order.md) | [byte_order.rs](../../../crates/bopix-dtype/src/byte_order.rs) | `ByteOrder` enum (`<` / `>`), compile-time `NATIVE` constant, and formatting. |
| [scalar_kind.md](./scalar_kind.md) | [scalar_kind.rs](../../../crates/bopix-dtype/src/scalar_kind.rs) | 24-variant `ScalarKind`, `KindClass`, frozen bijective `u16` wire IDs, and `DLPack` v1.0 `DLDataType`. |
| [dtype.md](./dtype.md) | [dtype.rs](../../../crates/bopix-dtype/src/dtype.rs) | `DType` descriptor enum, scalar convenience constants, and 64 B chunked bool validators. |
| [structured.md](./structured.md) | [structured.rs](../../../crates/bopix-dtype/src/structured.rs) | C-aligned and packed `StructLayout` builder with `MAX_STRUCT_DEPTH = 16`. |
| [string_slot.md](./string_slot.md) | [string_slot.rs](../../../crates/bopix-dtype/src/string_slot.rs) | Fixed 16-byte POD `StringSlot` supporting inline UTF-8 (`<= 14 B`), 56-bit arena refs, and `Null`. |
| [float_conv.md](./float_conv.md) | [float_conv.rs](../../../crates/bopix-dtype/src/float_conv.rs) | Bit-exact `f16`, `bf16`, `fp8_e4m3fn`, and `fp8_e5m2` conversions with 1 KiB LUTs and single-step `f64` RNE. |
| [promote.md](./promote.md) | [promote.rs](../../../crates/bopix-dtype/src/promote.rs) | NEP 50 weak-scalar and Python Array API strict promotion lattice. |
| [casting.md](./casting.md) | [casting.rs](../../../crates/bopix-dtype/src/casting.rs) | 5-level `CastingKind`, `OverflowPolicy`, `is_safe_scalar_cast`, and arch-safe saturating float-to-int casts. |
| [scalar_value.md](./scalar_value.md) | [scalar_value.rs](../../../crates/bopix-dtype/src/scalar_value.rs) | Tagged `ScalarValue` container and policy-aware `encode_le` / `encode_ne` encoders. |
| [endian.md](./endian.md) | [endian.rs](../../../crates/bopix-dtype/src/endian.rs) | Lane-wise in-place byte swapping for scalars, complex/verified pairs, and nested structs. |

## Invariants & Edge Cases

- 1-byte and sub-byte scalar kinds are normalized to `ByteOrder::Little` so equality and hashing ignore meaningless endian tags.
- `i64`/`u64` promotion is strictly rejected instead of silently widening to lossy `f64`.
- Sub-byte formats (`Int2`, `Int4`, `UInt4`) return `None` for `byte_size()` / `item_size()` and are excluded from `DLPack` and `ScalarValue::encode_le`.
- Nested `StringUtf8` fields inside `StructLayout` are rejected in Phase 1.

## Connections

- **Upstream**: `bopix-error` supplies `DTypeError` and `ArrayError`.
- **Downstream**: [bopix-quant](../bopix-quant/README.md) imports `f16_to_f32`, `bf16_to_f32`, `f64_to_f16`, `f64_to_bf16`, `f64_to_fp8_e4m3fn`, `f64_to_fp8_e5m2`, `fp8_e4m3fn_to_f32`, and `fp8_e5m2_to_f32` directly from `bopix-dtype`.
