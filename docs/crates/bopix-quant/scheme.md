---
title: scheme.rs — Quantization Formats, Modes & Layout Descriptors
crate: bopix-quant
source: crates/bopix-quant/src/scheme.rs
source_sha256: 7cd5a175f24d
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [scheme.rs](../../../crates/bopix-quant/src/scheme.rs) defines the value-level descriptors that configure every quantization operation: `QuantFormat`, `ZeroPointMode`, `ScaleDType`, `QuantGranularity`, and `PackedPanelLayout`, together with `const fn` validation and range helpers.

## Inputs & Outputs

- **`QuantFormat`** (`#[repr(u8)]`):
  - `Int2` (4 values/byte, symmetric `[-1, 1]`, asymmetric `[-2, 1]`).
  - `Int4` (2 values/byte, symmetric `[-7, 7]`, asymmetric `[-8, 7]`).
  - `UInt4` (2 values/byte, asymmetric `[0, 15]`).
  - `Fp8E4M3Fn` (1 value/byte, bias 7, max finite `448.0`).
  - `Fp8E5M2` (1 value/byte, bias 15, max finite `57_344.0`).
  - Methods: `vals_per_byte()`, `int_range(mode) -> Option<(i8, i8)>`, `validate_mode(mode) -> Result<(), QuantError>`, `fp8_max_finite() -> Option<f32>`.
- **`ZeroPointMode`**: `Symmetric` (fixed zero-point `0`, no buffer) | `Asymmetric` (per-group `i8` zero-point buffer).
- **`ScaleDType`**: `F16` (`2 B`) | `Bf16` (`2 B`) | `F32` (`4 B`), with `byte_size() -> usize`.
- **`QuantGranularity`**: `PerTensor` | `PerChannel { axis }` | `BlockWise { group_size }`.
- **`PackedPanelLayout`**: `LinearRowMajor` | `NibbleInterleaved { nr, k_pack }`.

## Algorithm & Dataflow

### Format × Mode Compatibility Matrix

| `QuantFormat` | `vals_per_byte()` | `Symmetric` | `Asymmetric` | `fp8_max_finite()` |
| --- | --- | --- | --- | --- |
| `Int2` | `4` | `Some((-1, 1))` | `Some((-2, 1))` | `None` |
| `Int4` | `2` | `Some((-7, 7))` | `Some((-8, 7))` | `None` |
| `UInt4` | `2` | **Error** (`UnsupportedScheme`) | `Some((0, 15))` | `None` |
| `Fp8E4M3Fn` | `1` | Valid (`int_range == None`) | **Error** (`UnsupportedScheme`) | `Some(448.0)` |
| `Fp8E5M2` | `1` | Valid (`int_range == None`) | **Error** (`UnsupportedScheme`) | `Some(57_344.0)` |

- **Complexity**: All descriptor methods are `const fn` executing in `O(1)` time and `O(1)` space.

## Invariants & Edge Cases

- `validate_mode` rejects `UInt4 + Symmetric` and `{Fp8E4M3Fn, Fp8E5M2} + Asymmetric` with `QuantError::UnsupportedScheme`.
- `BlockWise { group_size: 0 }` and `NibbleInterleaved { nr: 0 | k_pack: 0 }` are structurally representable in the enum and rejected at runtime by `QuantMeta::group_count`, `QuantTensor::validate_invariants_with_bytes`, and `panel.rs`.
- `NibbleInterleaved` requires a 2-D tensor shape.

## Connections

- Imported by every other module in `bopix-quant`: [packing.md](./packing.md), [tensor.md](./tensor.md), [quantize.md](./quantize.md), and [panel.md](./panel.md).
- Upstream error type: `bopix_error::QuantError`.
