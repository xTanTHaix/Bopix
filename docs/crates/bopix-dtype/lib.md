---
title: lib.rs — Crate Root & Public Surface
crate: bopix-dtype
source: crates/bopix-dtype/src/lib.rs
source_sha256: b481fe4d16c2
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [lib.rs](../../../crates/bopix-dtype/src/lib.rs) is the crate root of `bopix-dtype`. It declares all 10 private submodules, enforces `#![no_std]` and `#![forbid(unsafe_code)]`, enables `extern crate alloc`, and flattens every public type, constant, and function into a single top-level namespace.

## Inputs & Outputs

[lib.rs](../../../crates/bopix-dtype/src/lib.rs) defines no executable logic of its own; it exposes the public API surface of `bopix-dtype`:

- **Byte order & descriptors**: `ByteOrder`, `DType`, `ScalarKind`, `KindClass`, `DLDataType`, `validate_bool_byte`, `validate_bool_slice`.
- **Floating-point conversions**: `f16_to_f32`, `f32_to_f16`, `bf16_to_f32`, `f32_to_bf16`, `fp8_e4m3fn_to_f32`, `f32_to_fp8_e4m3fn`, `fp8_e5m2_to_f32`, `f32_to_fp8_e5m2`, `f64_to_f16`, `f64_to_bf16`, `f64_to_fp8_e4m3fn`, `f64_to_fp8_e5m2`.
- **Promotion & casting**: `WeakKind`, `promote_dtypes`, `promote_scalar_kinds`, `promote_with_weak`, `CastingKind`, `OverflowPolicy`, `casting_kind`, `is_safe_scalar_cast`, and all 16 `cast_f32_to_*` / `cast_f64_to_*` functions.
- **Values, endianness, strings & structs**: `ScalarValue`, `swap_element_bytes`, `swap_slice_bytes`, `MAX_INLINE_STR_LEN`, `STRING_SLOT_SIZE`, `StringSlot`, `StringSlotDecoded`, `MAX_STRUCT_DEPTH`, `StructField`, `StructLayout`.

## Algorithm & Dataflow

All submodules remain private (`mod ...`) while curated items are re-exported with `pub use`:

```mermaid
flowchart LR
    LIB["lib.rs (no_std, forbid unsafe)"]
    LIB --> BO["byte_order"]
    LIB --> CA["casting"]
    LIB --> DT["dtype"]
    LIB --> EN["endian"]
    LIB --> FC["float_conv"]
    LIB --> PR["promote"]
    LIB --> SK["scalar_kind"]
    LIB --> SV["scalar_value"]
    LIB --> SS["string_slot"]
    LIB --> ST["structured"]
```

- **Compile-time & runtime cost**: Zero runtime overhead (`pub use` re-exports resolve purely at compile time).

## Invariants & Edge Cases

- `#![no_std]` ensures compatibility with freestanding and embedded targets that provide `alloc`.
- `#![forbid(unsafe_code)]` cannot be overridden by any submodule attribute (`#[allow(unsafe_code)]` is a hard compile error).
- Test-only lint relaxation (`#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]`) never applies to production builds.
- Internal helper functions (such as `StructLayout::with_byte_order`) stay `pub(crate)` or private and are not exposed outside the crate.

## Connections

- Crate overview: [README.md](./README.md).
- Re-exported modules: [byte_order.md](./byte_order.md), [casting.md](./casting.md), [dtype.md](./dtype.md), [endian.md](./endian.md), [float_conv.md](./float_conv.md), [promote.md](./promote.md), [scalar_kind.md](./scalar_kind.md), [scalar_value.md](./scalar_value.md), [string_slot.md](./string_slot.md), [structured.md](./structured.md).
