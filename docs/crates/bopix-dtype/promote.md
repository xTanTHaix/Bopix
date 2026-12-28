---
title: promote.rs — NEP 50 & Array API Strict Promotion Lattice
crate: bopix-dtype
source: crates/bopix-dtype/src/promote.rs
source_sha256: 76ca731496cb
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [promote.rs](../../../crates/bopix-dtype/src/promote.rs) implements NEP 50 weak-scalar promotion and Python Array API strict type promotion rules. Unlike legacy NumPy behavior, it strictly forbids silently degrading `i64 + u64` to lossy `f64`, preserves verified types (`IntervalF64`, `DoubleDouble128`) under real/int promotion, and rejects composite, string, and packed sub-byte promotion.

## Inputs & Outputs

- **`WeakKind` enum**: `Bool`, `Int`, `Float`, `Complex` (NEP 50 literal categories).
- **`promote_dtypes(lhs: &DType, rhs: &DType) -> Result<DType, DTypeError>`**: Promotes two full `DType` descriptors; returns native-endian `DType::Scalar` for scalars, `DType::StringUtf8` for identical string dtypes, or cloned `Arc<StructLayout>` when both structured layouts are equal.
- **`promote_with_weak(array_dtype: &DType, weak: WeakKind) -> Result<DType, DTypeError>`**: Promotes a strong array `DType` against a weak scalar literal without inflating array precision unnecessarily.
- **`promote_scalar_kinds(a: ScalarKind, b: ScalarKind) -> Result<ScalarKind, DTypeError>`** (`const fn`): Strict scalar lattice lookup.

## Algorithm & Dataflow

### `promote_scalar_kinds` Evaluation Order

```mermaid
flowchart TD
    IN["(a: ScalarKind, b: ScalarKind)"] --> REJ{"Structured, String, or Sub-byte?"}
    REJ -- "Yes" --> ERR["Err(IncompatiblePromotion)"]
    REJ -- "No" --> BOOL{"Either is Bool?"}
    BOOL -- "Yes" --> OTHER["Return the other kind"]
    BOOL -- "No" --> EQ{"a == b?"}
    EQ -- "Yes" --> SAME["Return a"]
    EQ -- "No" --> VER{"IntervalF64 or DoubleDouble128?"}
    VER -- "Yes" --> VCHK{"Other is SignedInt/UnsignedInt/Float?"}
    VCHK -- "Yes" --> VRET["Return verified kind"]
    VCHK -- "No" --> ERR
    VER -- "No" --> C128{"Either is Complex128?"}
    C128 -- "Yes" --> RC128["Ok(Complex128)"]
    C128 -- "No" --> C64{"Either is Complex64?"}
    C64 -- "Yes" --> C64M["F16/BF16/F32/FP8/I8/I16/U8/U16 -> C64; F64/I32/U32/I64/U64 -> C128"]
    C64 -- "No" --> RI["promote_real_or_int(a, b)"]
```

### Real & Integer Lattice (`promote_real_or_int`)

- **Signed + Signed**: Wider signed integer (`max_signed`).
- **Unsigned + Unsigned**: Wider unsigned integer (`max_unsigned`).
- **Signed + Unsigned** (`promote_signed_unsigned`):
  - `UInt8` requires at least `Int16`; `UInt16` requires `Int32`; `UInt32` requires `Int64`.
  - `UInt64` paired with **any** signed integer returns `Err(DTypeError::IncompatiblePromotion)`.
- **Float8 + Float8**: Promotes to `Float16`.
- **Float8 + Float / Int**: Promotes `Float8` through `Float16` via `max_float` / `promote_float_int`.
- **Float + Float** (`max_float`): `Float64` dominates; `Float16 + BFloat16 -> Float32` (neither subsumes the other); otherwise wider type.
- **Float + Int** (`promote_float_int`):
  - `Float32` with `I8/U8/I16/U16` -> `Float32`.
  - `Float16` or `BFloat16` with `I16/U16` -> `Float32`.
  - `Float16` with `I8/U8` -> `Float16`.
  - `BFloat16` with `I8/U8` -> `BFloat16` (every `i8` and `u8` value is exact in BF16's 8-bit significand).
  - All other pairings (including 32-bit and 64-bit ints) -> `Float64`.

### `promote_with_weak` Rules

- Rejects `StringUtf8`, `Structured`, and sub-byte kinds.
- `(Bool, WeakKind::Int) -> Int64`; any other numeric kind with `WeakKind::Bool | WeakKind::Int` preserves the array kind.
- `WeakKind::Float`: preserves `Float`, `Float8`, `Complex`, and `Verified`; widens `Bool`, `SignedInt`, and `UnsignedInt` to `Float64`.
- `WeakKind::Complex`: `Float16`, `BFloat16`, `Float32`, `Fp8E4M3Fn`, `Fp8E5M2` -> `Complex64`; `Complex64`/`Complex128` preserved; `Bool`, all 8-64-bit ints, and `Float64` -> `Complex128`; `Verified` returns `Err(IncompatiblePromotion)`.

- **Complexity**: `O(1)` time and `O(1)` space for scalar kinds; `O(F)` equality check in `promote_dtypes` when comparing two `Structured` layouts of `F` fields.

## Invariants & Edge Cases

- Rejecting `Structured`, `String`, and sub-byte kinds happens **before** the `Bool` short-circuit so `Bool + StringUtf8` or `Bool + Int4` never succeeds.
- `IntervalF64` and `DoubleDouble128` never silently mix with each other, `Float8`, or `Complex`.
- `promote_dtypes` normalizes equal scalar operands to native byte order via `into_native_if_scalar()`.
- `promote_scalar_kinds` is a `const fn`, allowing compile-time lattice verification.

## Connections

- Uses [byte_order.md](./byte_order.md), [dtype.md](./dtype.md), and [scalar_kind.md](./scalar_kind.md).
- `WeakKind` is produced by [scalar_value.md](./scalar_value.md) (`ScalarValue::weak_kind`).
- Upstream error type: `bopix_error::DTypeError::IncompatiblePromotion`.
