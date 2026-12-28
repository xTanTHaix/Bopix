---
title: element.rs — Sealed ScalarElement Trait
crate: bopix-array
source: crates/bopix-array/src/element.rs
source_sha256: 791db1530bb5
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [element.rs](../../../crates/bopix-array/src/element.rs) defines the sealed `ScalarElement` trait that maps Rust primitive scalar types (`bool`, `i8..i64`, `u8..u64`, `f32`, `f64`) to their native-endian `bopix-dtype` metadata and byte encoding for generic `NdArray::from_slice`.

## Inputs & Outputs

- **`private::Sealed`:** Unreachable private supertrait preventing downstream crates from implementing `ScalarElement` for arbitrary types.
- **`pub trait ScalarElement: Copy + private::Sealed`:**
  - `const KIND: ScalarKind;`
  - `fn write_ne_bytes(self, out: &mut alloc::vec::Vec<u8>);`
  - `fn dtype() -> DType` (default impl returning `DType::scalar_native(Self::KIND)`).
- **Implemented Types (11 total):** `bool`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f32`, `f64`.

## Algorithm & Dataflow

Each numeric type is implemented via `impl_scalar_element!`, which appends `self.to_ne_bytes()` directly to the output buffer. `bool` is implemented explicitly to encode canonical `0u8`/`1u8` bytes via `u8::from(self)`.

- **Complexity:** `O(1)` per element (`O(numel * sizeof(T))` across a slice in `NdArray::from_slice`).

## Invariants & Edge Cases

- **Sealed Contract:** Guarantees `dtype().item_size()` matches the exact number of bytes appended by `write_ne_bytes`.
- **Canonical `Bool`:** Encodes strictly `0` or `1`, satisfying `bopix-dtype::validate_bool_slice`.
- **Native Endianness:** Always writes native-endian bytes matching `DType::scalar_native(Self::KIND)`. Note that `Float16`, `BFloat16`, `Fp8*`, and `Complex*` are not implemented for `ScalarElement`.

## Connections

- Consumed by `NdArray::from_slice` in [factories.md](./factories.md).
- Re-exported in [lib.md](./lib.md).
