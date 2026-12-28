---
title: quantize.rs — Symmetric/Asymmetric f32 Quantizer & Dequantizer
crate: bopix-quant
source: crates/bopix-quant/src/quantize.rs
source_sha256: e062fd68d8d5
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [quantize.rs](../../../crates/bopix-quant/src/quantize.rs) implements safe-Rust symmetric and asymmetric quantization (`quantize_f32`) and dequantization (`dequantize_f32`) across `PerTensor`, `PerChannel`, and `BlockWise` granularities. It features governor-accounted zero-initialized allocations, `f64` intermediate domain arithmetic, fused IEEE 754 magic-bias Round-to-Nearest-Even (`clamp_round_i8`), and back-projection overflow guards.

## Inputs & Outputs

- **`quantize_f32(...) -> Result<QuantTensor, QuantError>`**:
  - Inputs: `input: &[f32]`, `shape: Vec<usize>`, `format: QuantFormat`, `zero_mode: ZeroPointMode`, `scale_dtype: ScaleDType`, `granularity: QuantGranularity`, `gov: &Arc<MemoryGovernor>`.
  - Output: Validated `QuantTensor` in `PackedPanelLayout::LinearRowMajor`.
- **`dequantize_f32(qt: &QuantTensor) -> Result<Vec<f32>, QuantError>`**:
  - Input: Validated `QuantTensor` in `LinearRowMajor` layout.
  - Output: Exact-sized `Vec<f32>` allocated fallibly via `try_reserve_exact` (mapping failure to `MemError::OutOfMemory`).

## Algorithm & Dataflow

```mermaid
flowchart TD
    IN["input: &[f32], shape, scheme, gov"] --> VAL["Validate mode, numel == input.len(), group_count, GroupLayout"]
    VAL --> ALLOC["SharedBuffer::alloc_zeroed for packed, scales, optional zero_points"]
    ALLOC --> GRP["For each group g in 0..groups"]
    GRP --> SCAN["compute_group_scale (f32 non-finite check, min/max/abs_max in f64)"]
    SCAN --> RND["encode_and_round_scale (F32 / f64_to_f16 / f64_to_bf16)"]
    RND --> ZP["Derive asymmetric zp against rounded scale_q via clamp_round_i8"]
    ZP --> APP["apply_group_quant (f64 division + FP8 or int code + overflow guard)"]
    APP --> VFY["qt.validate_invariants()"]
    VFY --> OUT["Ok(QuantTensor)"]
```

### Scale & Zero-Point Computation (`compute_group_scale`)

- **Non-finite check**: Bit-level `is_non_finite_f32(v) = (v.to_bits() & 0x7F80_0000) == 0x7F80_0000`.
- **All-zero or empty group**: Returns `(scale = 1.0, domain_min = 0.0, is_all_zero = true)` so scale stays strictly positive and finite.
- **FP8 (`E4M3FN`, `E5M2`)**: `scale_raw = f64::from(abs_max) / f64::from(fp8_max)`.
- **Symmetric integer**: `scale_raw = f64::from(abs_max) / f64::from(qmax)`.
- **Asymmetric integer**: Always includes `0.0` in the domain (`domain_min = f64::from(min_v).min(0.0)`, `domain_max = f64::from(max_v).max(0.0)`), computes `span_val = domain_max - domain_min` in `f64` to prevent `f32` overflow, and divides by `i16::from(qmax) - i16::from(qmin)`.
- **Rounded scale derivation**: `encode_and_round_scale` converts `scale_raw` into `F32`, `F16` (`f64_to_f16` -> `f16_to_f32`), or `Bf16` (`f64_to_bf16` -> `bf16_to_f32`), verifying the decoded value is finite and `> 0.0`. Asymmetric `zp` is then derived from the **stored rounded `scale_q`**, not `scale_raw`:
  `raw_zp = f64::from(qmin) - (domain_min / f64::from(scale_q))`.

### Fused Magic-Bias Round-to-Nearest-Even (`clamp_round_i8`)

Because `#![no_std]` omits `f64::round_ties_even`, `clamp_round_i8` implements branchless exact IEEE 754 RNE using `MAGIC_F64 = 2^52` (`4_503_599_627_370_496.0`):

1. Non-finite inputs clamp to `qmax` (positive) or `qmin` (negative).
2. Values `<= lo` or `>= hi` clamp directly to `qmin` / `qmax`.
3. For `x` strictly in `(lo, hi) ⊆ (-128.0, 127.0)`, sets `magic = f64::from_bits(MAGIC_F64.to_bits() | (x.to_bits() & (1u64 << 63)))` (sign-matched `±2^52`).
4. Evaluates `(x + magic) - magic`, shifting the ULP to exactly `1.0` so hardware floating-point addition executes exact IEEE 754 round-half-to-even, then casts `rounded as i8`.

### Back-Projection Overflow Guard (`apply_group_quant`)

- Divides directly in `f64` (`f64::from(input[idx]) / scale_f64`) instead of multiplying by `1.0 / scale_f32`, avoiding `1.0 / subnormal_f32 == +Inf` and `0.0 * Inf == NaN`.
- For integer formats, steps `code` one unit at a time toward `params.zp` while `!((f32::from(i16::from(code) - i16::from(params.zp))) * params.scale_q).is_finite()`. This prevents extreme symmetric-range inputs (e.g., `[-f32::MAX, f32::MAX]` under asymmetric `Int4` where `round(-7.5) == -8`) from dequantizing to `±Inf`.

### Dequantization Dispatch (`dequantize_f32` / `dequantize_by_scale`)

- Acquires read leases once on `scales`, `packed`, and optional `zero_points`.
- Hoists both `ScaleDType` (passing `decode_scale_f32`, `decode_scale_f16`, or `decode_scale_bf16`) and `QuantFormat` outside the group loop.
- Computes `f32::from(i16::from(code) - zp) * scale` for integer formats (avoiding `i8` subtraction overflow) and `fp8_*_to_f32(byte) * scale` for FP8 formats.

- **Complexity**: `O(n)` time for both `quantize_f32` and `dequantize_f32`; `O(packed + scales + zp)` governor-accounted memory for `quantize_f32` and `O(n × 4 B)` for `dequantize_f32`.

## Invariants & Edge Cases

- **`NonFiniteInput` error precedence**: If `encode_and_round_scale` fails (scale overflow/underflow), `quantize_f32` scans `input` with `find_first_non_finite` on the error path so `NonFiniteInput` always takes precedence over `InvalidScaleValue` without adding a second pass to the finite happy path.
- **`PerChannel` exact offending index**: Because `PerChannel` visits non-contiguous slices across groups, encountering a non-finite value re-scans `input[..bad_idx]` to report the lowest offending `element_index`.
- **Zeroed trailing bits**: `SharedBuffer::alloc_zeroed` guarantees unused trailing sub-byte padding bits start at `0`.
- **Layout restriction**: `dequantize_f32` rejects `NibbleInterleaved` tensors with `QuantError::InvalidPanelSpec`.

## Connections

- Uses [scheme.md](./scheme.md), [packing.md](./packing.md), [tensor.md](./tensor.md), `bopix_mem::{MemoryGovernor, SharedBuffer}`, `bopix_error::{MemError, QuantError}`, and [float_conv.md](../bopix-dtype/float_conv.md).
