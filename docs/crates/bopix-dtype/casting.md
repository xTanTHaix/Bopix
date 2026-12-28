---
title: casting.rs — 5-Level Casting Hierarchy & Saturating Float Casts
crate: bopix-dtype
source: crates/bopix-dtype/src/casting.rs
source_sha256: 9db236fc88d2
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [casting.rs](../../../crates/bopix-dtype/src/casting.rs) implements NumPy's 5-level casting hierarchy (`CastingKind`), deterministic integer overflow semantics (`OverflowPolicy`), an exact lossless cast predicate (`is_safe_scalar_cast`), and 16 architecture-independent saturating float-to-integer casts mapping `NaN -> 0`.

## Inputs & Outputs

- **`CastingKind`** (`#[repr(u8)]`, ordered `Ord + PartialOrd`):
  - `NoCast = 0` (`"no"`), `Equiv = 1` (`"equiv"`), `Safe = 2` (`"safe"`), `SameKind = 3` (`"same_kind"`), `Unsafe = 4` (`"unsafe"`).
  - `as_str(self) -> &'static str`.
- **`OverflowPolicy`** (`Default = Wrap`):
  - `Wrap` — deterministic two's-complement wraparound in both Debug and Release builds.
  - `Saturate` — clamp to `[MIN, MAX]`.
  - `Checked` — return error on overflow (`bopix_error::DTypeError`).
- **Classification functions**:
  - `casting_kind(from: &DType, to: &DType) -> CastingKind`.
  - `is_safe_scalar_cast(from: ScalarKind, to: ScalarKind) -> bool` (`const fn`).
- **Saturating casts** (`const fn`):
  - `cast_f64_to_{i8, i16, i32, i64, u8, u16, u32, u64}(x: f64)`
  - `cast_f32_to_{i8, i16, i32, i64, u8, u16, u32, u64}(x: f32)` (widens `x as f64` and delegates to `cast_f64_to_*`).

## Algorithm & Dataflow

```mermaid
flowchart TD
    IN["(from: &DType, to: &DType)"] --> EQ{"from == to?"}
    EQ -- "Yes" --> NC["CastingKind::NoCast (0)"]
    EQ -- "No" --> SC{"Both DType::Scalar?"}
    SC -- "No" --> UN["CastingKind::Unsafe (4)"]
    SC -- "Yes" --> KE{"from.kind == to.kind?"}
    KE -- "Yes (only order differs)" --> EV["CastingKind::Equiv (1)"]
    KE -- "No" --> SF{"is_safe_scalar_cast(fk, tk)?"}
    SF -- "Yes" --> SA["CastingKind::Safe (2)"]
    SF -- "No" --> SK{"Same non-Verified KindClass, or both float family, or both int family?"}
    SK -- "Yes" --> SM["CastingKind::SameKind (3)"]
    SK -- "No" --> UN
```

- **Float family**: `KindClass::Float | KindClass::Float8`.
- **Int family**: `KindClass::SignedInt | KindClass::UnsignedInt | KindClass::SubByteSigned | KindClass::SubByteUnsigned`.
- **Safe cast predicate (`is_safe_scalar_cast`)**:
  - `Bool`: safe to every `KindClass` except `SubByteSigned`, `SubByteUnsigned`, `Structured`, and `String`.
  - `Int2` / `Int4`: safe to wider signed ints and `Float16`, `BFloat16`, `Float32`, `Float64`.
  - `UInt4`: safe to `UInt8..=UInt64`, `Int8..=Int64`, and `Float16`, `BFloat16`, `Float32`, `Float64`.
  - `SignedInt`: `Int8` -> `Int16..=Int64`, `F16`, `BF16`, `F32`, `F64`, `C64`, `C128`, `IntervalF64`, `DD128`; `Int16` -> `Int32..=Int64`, `F32`, `F64`, `C64`, `C128`, `IntervalF64`, `DD128`; `Int32` -> `Int64`, `F64`, `C128`, `IntervalF64`, `DD128`.
  - `UnsignedInt`: `UInt8` -> `UInt16..=UInt64`, `Int16..=Int64`, `F16`, `BF16`, `F32`, `F64`, `C64`, `C128`, `IntervalF64`, `DD128`; `UInt16` -> `UInt32..=UInt64`, `Int32..=Int64`, `F32`, `F64`, `C64`, `C128`, `IntervalF64`, `DD128`; `UInt32` -> `UInt64`, `Int64`, `F64`, `C128`, `IntervalF64`, `DD128`.
  - `Float8` (`E4M3FN`, `E5M2`): safe to `F16`, `BF16`, `F32`, `F64`, `C64`, `C128`.
  - `F16`/`BF16` -> `F32`, `F64`, `C64`, `C128`, `IntervalF64`, `DD128`; `F32` -> `F64`, `C64`, `C128`, `IntervalF64`, `DD128`; `F64` -> `C128`, `IntervalF64`, `DD128`.
  - `Complex64` -> `Complex128`.
  - `Verified`, `Structured`, `String`: returns `false`.
- **Complexity**: `O(1)` time and `O(1)` space for scalar classification and every saturating cast; `O(F)` equality check in `casting_kind` for two `Structured` layouts.

## Invariants & Edge Cases

- **Exact `2^63` / `2^64` bounds**: Because `i64::MAX` (`2^63 - 1`) and `u64::MAX` (`2^64 - 1`) cannot be represented exactly in `f64`, `cast_f64_to_i64` compares against `UPPER_EXCL = 2^63` (`9_223_372_036_854_775_808.0`) and `LOWER_INCL = -2^63`, and `cast_f64_to_u64` compares against `UPPER_EXCL = 2^64` (`18_446_744_073_709_551_616.0`).
- **Deterministic `NaN` handling**: Every saturating cast explicitly checks `x.is_nan()` first and returns `0`, avoiding x86 vs ARM hardware divergence.
- **No `Verified` `SameKind`**: `IntervalF64` and `DoubleDouble128` are intentionally excluded from `SameKind` with each other so casting between them is classified as `Unsafe`.
- **`f32` precision**: Widening `f32 as f64` is exact and lossless, so all `cast_f32_to_*` helpers reuse the exact `f64` boundary logic.

## Connections

- Uses [dtype.md](./dtype.md) and [scalar_kind.md](./scalar_kind.md).
- Reused by [scalar_value.md](./scalar_value.md) for `OverflowPolicy::Saturate` integer encoding.
