---
title: scalar_value.rs — Tagged ScalarValue & Policy-Aware Byte Encoders
crate: bopix-dtype
source: crates/bopix-dtype/src/scalar_value.rs
source_sha256: 31ac83461d1e
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [scalar_value.rs](../../../crates/bopix-dtype/src/scalar_value.rs) provides `ScalarValue`, a stack-allocated tagged scalar container used for array factories, padding, and weak-scalar transport, with deterministic little-endian (`encode_le`) and native-endian (`encode_ne`) encoders respecting `OverflowPolicy`, exact `nextUp`/`nextDown` IEEE 1788 interval enclosure, and lossless `DoubleDouble128` splitting for 64-bit integers.

## Inputs & Outputs

- **`ScalarValue` enum** (`Copy + Clone + PartialEq + Debug`):
  - `Bool(bool)`
  - `Int(i64)`
  - `UInt(u64)`
  - `Float(f64)`
  - `Complex(f64, f64)`
- **Methods**:
  - `weak_kind(self) -> WeakKind` (`const`) — maps to NEP 50 `WeakKind`.
  - `to_f64_lossy(self) -> f64` (`const`) — real part for `Complex`, `1.0`/`0.0` for `Bool`.
  - `encode_le(self, target: ScalarKind, out: &mut [u8], policy: OverflowPolicy) -> Result<(), DTypeError>`.
  - `encode_ne(self, kind: ScalarKind, out: &mut [u8], overflow: OverflowPolicy) -> Result<(), DTypeError>`.

## Algorithm & Dataflow

```mermaid
flowchart TD
    IN["ScalarValue + target: ScalarKind + policy"] --> SZ{"target.byte_size() == Some(n) and not Struct/String?"}
    SZ -- "No" --> ERR_NS["Err(NonScalarDType)"]
    SZ -- "Yes" --> LEN{"out.len() >= n?"}
    LEN -- "No" --> ERR_LEN["Err(InvalidFieldOffset)"]
    LEN -- "Yes" --> ENC{"Target category"}
    ENC -- "Bool" --> B["0x00 or 0x01"]
    ENC -- "Int8..64 / UInt8..64" --> INT["narrow_* (i128) or float_to_* (Wrap/Saturate/Checked)"]
    ENC -- "F16 / BF16 / FP8" --> FC["float_conv::f64_to_* single-step RNE"]
    ENC -- "F32 / F64 / C64 / C128" --> IEEE["Standard LE bytes"]
    ENC -- "IntervalF64" --> IV["enclose_i128 via next_up_f64 / next_down_f64"]
    ENC -- "DoubleDouble128" --> DD["split_i128_dd128 (hi, lo)"]
```

- **Pure bit-level `next_up_f64` / `next_down_f64`**: Implemented directly on IEEE 754 `u64` bit patterns for MSRV 1.85 compatibility (without Rust 1.86+ `f64::next_up`). `next_down_f64(x)` uses `-next_up_f64(-x)`.
- **Exact interval enclosure (`enclose_i128`)**: Widens `i64`/`u64` to `i128`, computes `rn = v as f64`, converts back `back = rn as i128`, and emits `(rn, rn)` if equal (normalizing `-0.0` to `+0.0`), `(rn, next_up_f64(rn))` if `back < v`, or `(next_down_f64(rn), rn)` if `back > v`.
- **Lossless double-double split (`split_i128_dd128`)**: Sets `hi = v as f64` and `lo = (v - (hi as i128)) as f64`. Because `|v - hi| <= 0.5 * ULP(hi) <= 1024`, the residual fits identically in `f64`.
- **Deterministic float wrap (`wrap_f64_to_u64_bits`)**: Computes `trunc_toward_zero(v) mod 2^64` via bit extraction (`mant = frac | (1 << 52)`, shifting by `e - 52` or `52 - e`, negating via `0u64.wrapping_sub(mag)`). Returns `0` for `NaN`, `±Inf`, `|v| < 1.0`, and `e >= 116` (where `e - 52 >= 64` so all low 64 bits are zero).
- **`encode_ne`**: Calls `encode_le` and, under `#[cfg(target_endian = "big")]`, swaps bytes in place via `endian::swap_element_bytes`.
- **Complexity**: Time `O(1)`, space `O(1)`.

## Invariants & Edge Cases

- `IntervalF64` rejects `NaN` with `DTypeError::ScalarOutOfRange`, maps `+Inf` to `(f64::MAX, +Inf)`, maps `-Inf` to `(-Inf, -f64::MAX)`, and normalizes `-0.0` to `(0.0, 0.0)`.
- `encode_le` rejects `Int2`, `Int4`, `UInt4`, `Structured`, and `StringUtf8` with `DTypeError::NonScalarDType`.
- `OverflowPolicy::Checked` for `float_to_i64` / `float_to_u64` uses half-open intervals (`[-2^63, 2^63)` and `[0.0, 2^64)`) because `2^63 > i64::MAX` and `2^64 > u64::MAX`.
- Integer narrowing converts through `i128` so `i64` and `u64` share one unified macro (`impl_narrow!`).
- Short output buffers return `DTypeError::InvalidFieldOffset` without writing partial bytes.

## Connections

- Uses [casting.md](./casting.md), [endian.md](./endian.md), [float_conv.md](./float_conv.md), [promote.md](./promote.md), [scalar_kind.md](./scalar_kind.md), and [dtype.md](./dtype.md).
