---
title: float_conv.rs — Exact IEEE binary16, BF16 & OCP FP8 Conversions
crate: bopix-dtype
source: crates/bopix-dtype/src/float_conv.rs
source_sha256: 5337dabe2942
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [float_conv.rs](../../../crates/bopix-dtype/src/float_conv.rs) implements bit-exact, pure-Rust, `const fn` conversions between IEEE binary32/binary64 and narrow floating-point formats: IEEE binary16 (`f16`), `BFloat16` (`bf16`), and OCP FP8 (`E4M3FN` and `E5M2`). Every encoder enforces Round-to-Nearest-Even (RNE), avoiding double rounding on `f64` inputs via a single-step `NarrowFloatSpec` encoder, while FP8 decoding uses compile-time 1 KiB lookup tables.

## Inputs & Outputs

| Function | Signature | Semantics |
| --- | --- | --- |
| `f16_to_f32` | `const fn(u16) -> f32` | Exact binary16 widening (`lzcnt` subnormal normalization). |
| `f32_to_f16` | `const fn(f32) -> u16` | Branchless RNE narrowing to IEEE binary16. |
| `bf16_to_f32` | `const fn(u16) -> f32` | Exact zero-pad left shift by 16 bits. |
| `f32_to_bf16` | `const fn(f32) -> u16` | RNE narrowing with explicit NaN canonicalization (`0x7FC0`). |
| `fp8_e4m3fn_to_f32` | `const fn(u8) -> f32` | 1 KiB compile-time LUT lookup (bias 7, max 448, no inf, NaN `0x7F`/`0xFF`). |
| `f32_to_fp8_e4m3fn` | `const fn(f32) -> u8` | Saturating RNE narrowing (overflow/±Inf clamp to `0x7E` = `448.0`). |
| `fp8_e5m2_to_f32` | `const fn(u8) -> f32` | 1 KiB compile-time LUT lookup (bias 15, max 57344, inf `0x7C`/`0xFC`). |
| `f32_to_fp8_e5m2` | `const fn(f32) -> u8` | IEEE-aligned RNE narrowing. |
| `f64_to_f16` | `const fn(f64) -> u16` | Single-step RNE via `F16_SPEC`. |
| `f64_to_bf16` | `const fn(f64) -> u16` | Single-step RNE via `BF16_SPEC`. |
| `f64_to_fp8_e4m3fn` | `const fn(f64) -> u8` | Single-step saturating RNE via `FP8_E4M3FN_SPEC`. |
| `f64_to_fp8_e5m2` | `const fn(f64) -> u8` | Single-step RNE via `FP8_E5M2_SPEC`. |

## Algorithm & Dataflow

### Binary16 Widening (`f16_to_f32_bits`)

- Extracts `sign = ((bits & 0x8000) as u32) << 16`, `exp = (bits >> 10) & 0x1F`, and `mant = bits & 0x03FF`.
- **Zero**: `exp == 0 && mant == 0` returns signed zero.
- **Subnormal (`exp == 0, mant != 0`)**: Uses a single `leading_zeros()` instruction (`lzcnt`/`bsr`) with zero loops:
  - `shift = m.leading_zeros() - 21` (since bit 10 `0x0400` has 21 leading zeros in `u32`).
  - `e = 113 - shift` (`127 - 15 + 1 - shift`).
  - `f32_mant = ((m << shift) & 0x03FF) << 13`.
- **Inf / NaN (`exp == 0x1F`)**: `mant == 0` yields `sign | 0x7F80_0000`; nonzero yields quiet NaN `sign | 0x7FC0_0000 | ((mant as u32) << 13)`.
- **Normal**: Re-biases `f32_exp = exp + 112` (`127 - 15`) and shifts mantissa left by 13.

### Compile-Time 1 KiB FP8 Lookup Tables

Both FP8 decoders index `[u32; 256]` tables (`256 × 4 B = 1024 B = 1 KiB` each) populated completely at compile time via `const` loops:

- **`FP8_E4M3FN_TO_F32_LUT`** (`compute_fp8_e4m3fn_entry`):
  - `mag == 0`: returns signed zero.
  - `mag == 0x7F`: returns canonical quiet NaN `sign | 0x7FC0_0000`.
  - Subnormal (`exp == 0`): `shift = m.leading_zeros() - 28` (placing leading 1 at bit 3), `e = 121 - shift`, mantissa `((m << shift) & 0x07) << 20`.
  - Normal: `f32_exp = exp + 120` (`127 - 7`), mantissa `mant << 20`.
- **`FP8_E5M2_TO_F32_LUT`** (`compute_fp8_e5m2_entry`):
  - `(byte & 0x7F) > 0x7C`: canonicalizes all NaN encodings (`0x7D..=0x7F`, `0xFD..=0xFF`) to `sign | 0x7FC0_0000`.
  - All other encodings share the exact `1 + 5` sign/exponent format with binary16 and delegate directly to `f16_to_f32_bits((byte as u16) << 8)`.

### Branchless `f32` Narrowing Thresholds & RNE Carry-Add

```mermaid
flowchart TD
    IN["f32 bits"] --> NAN{"abs > 0x7F80_0000?"}
    NAN -- "Yes" --> QNAN["Return sign | canonical qNaN"]
    NAN -- "No" --> OVF{"abs >= overflow_thresh?"}
    OVF -- "Yes" --> INF["Return sign | inf (or 0x7E for E4M3FN)"]
    OVF -- "No" --> UNF{"abs <= underflow_thresh?"}
    UNF -- "Yes" --> ZERO["Return signed zero"]
    UNF -- "No" --> SUB{"abs < normal_min?"}
    SUB -- "Yes" --> SROUND["Subnormal mant + (half - 1) + lsb >> shift"]
    SUB -- "No" --> NROUND["Re-bias exp + branchless RNE carry-add"]
```

| Encoder | qNaN | Overflow Threshold | Overflow Out | Underflow Threshold | Normal Min | Subnormal Shift | Normal Carry Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `f32_to_f16` | `0x7E00` | `0x477F_F000` (midpoint of `65504`, `65536`) | `0x7C00` | `0x3300_0000` (`2^-25`) | `0x3880_0000` (`2^-14`) | `126 - (abs >> 23)` (`14..=24`) | `0x0FFF + ((shifted >> 13) & 1)` |
| `f32_to_fp8_e4m3fn` | `0x7F` | `0x43E0_0000` (`448.0`) | `0x7E` | `0x3A80_0000` (`2^-10`) | `0x3C80_0000` (`2^-6`) | `141 - (abs >> 23)` (`21..=24`) | `0x0007_FFFF + ((shifted >> 20) & 1)` |
| `f32_to_fp8_e5m2` | `0x7F` | `0x4770_0000` (`61440.0`) | `0x7C` | `0x3700_0000` (`2^-17`) | `0x3880_0000` (`2^-14`) | `134 - (abs >> 23)` (`22..=24`) | `0x000F_FFFF + ((shifted >> 21) & 1)` |

- **`f32_to_bf16`** guards NaN explicitly before adding `round_bias = 0x7FFF + ((bits >> 16) & 1)`, preventing `0x7FFF_FFFF` from wrapping across the `u32` boundary into `-0.0` (`0x8000`).

### Single-Step `f64` Narrowing (`f64_to_narrow_bits`)

Converting `f64 -> f32 -> narrow` can suffer double rounding near midpoints. `f64_to_narrow_bits` encodes binary64 directly in a single step using `NarrowFloatSpec`:

- `F16_SPEC`: `mant_bits = 10`, `bias = 15`, `e_max = 15`, `saturate_max = None`, `inf_mag = 0x7C00`, `qnan_mag = 0x7E00`, `sign_shift = 15`.
- `BF16_SPEC`: `mant_bits = 7`, `bias = 127`, `e_max = 127`, `saturate_max = None`, `inf_mag = 0x7F80`, `qnan_mag = 0x7FC0`, `sign_shift = 15`.
- `FP8_E4M3FN_SPEC`: `mant_bits = 3`, `bias = 7`, `e_max = 8`, `saturate_max = Some(0x7E)`, `inf_mag = 0x7E`, `qnan_mag = 0x7F`, `sign_shift = 7`.
- `FP8_E5M2_SPEC`: `mant_bits = 2`, `bias = 15`, `e_max = 15`, `saturate_max = None`, `inf_mag = 0x7C`, `qnan_mag = 0x7F`, `sign_shift = 7`.

Handles `exp64 == 0x7FF` (NaN/Inf), `exp64 == 0` (subnormal binary64 always underflows to signed zero for these formats), `e > e_max`, `e < e_sub_min - 1`, exact tie `e == e_sub_min - 1` (rounds to zero if `frac64 == 0`, else minimum subnormal `1`), subnormal `e < e_min` (using implicit bit `1u64 << 52` plus round/sticky bits), and normal range with post-round carry clamping for saturating `E4M3FN`.

- **Complexity**: Time `O(1)` for every conversion; static read-only space `2 KiB` total (`1 KiB` per FP8 LUT), zero runtime heap allocation.

## Invariants & Edge Cases

- Signed zero (`+0.0` / `-0.0`) is preserved across every widening and narrowing conversion.
- In `f32_to_fp8_e4m3fn`, any finite magnitude below `0x43E0_0000` (`448.0`) rounds to at most `0x7E`, and `>= 0x43E0_0000` saturates to `0x7E`; `f64_to_narrow_bits` explicitly clamps post-round carry against `saturate_max` so `0x7E` never spills into NaN (`0x7F`).
- In `f32_to_f16`, `f32_to_fp8_e4m3fn`, and `f32_to_fp8_e5m2`, rounding carry from the maximum mantissa of exponent `e` naturally increments the exponent field (`wrapping_add`).
- Narrowing casts (`#![allow(clippy::cast_possible_truncation)]`) are range-checked by IEEE/OCP field widths.

## Connections

- Used by [scalar_value.md](./scalar_value.md) (`f64_to_f16`, `f64_to_bf16`, `f64_to_fp8_e4m3fn`, `f64_to_fp8_e5m2`).
- Used directly by [bopix-quant](../bopix-quant/quantize.md) and [bopix-quant](../bopix-quant/tensor.md) for scale encoding/decoding and FP8 quantization/dequantization.
