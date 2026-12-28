---
title: tensor.rs — QuantMeta, QuantTensor & Invariant Validation
crate: bopix-quant
source: crates/bopix-quant/src/tensor.rs
source_sha256: 988d76ac1c21
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [tensor.rs](../../../crates/bopix-quant/src/tensor.rs) defines `QuantMeta` and `QuantTensor`—the self-describing, 64-byte-aligned quantized tensor bundle backed by `bopix_mem::SharedBuffer`—along with non-allocating scale decoders and single-lease structural invariant verification.

## Inputs & Outputs

- **`QuantMeta`** (`Clone + Eq + PartialEq + Hash + Debug`):
  - Fields: `shape: Vec<usize>`, `format: QuantFormat`, `zero_mode: ZeroPointMode`, `scale_dtype: ScaleDType`, `granularity: QuantGranularity`, `panel_layout: PackedPanelLayout`.
  - `numel(&self) -> Result<usize, QuantError>` — checked product over `shape`.
  - `group_count(&self) -> Result<usize, QuantError>` — expected number of scale groups (`1` for `PerTensor`, `shape[axis]` for `PerChannel`, `outer_rows * cols.div_ceil(group_size)` for `BlockWise`).
- **`QuantTensor`** (`Clone`):
  - Fields: `meta: QuantMeta`, `packed: SharedBuffer`, `scales: SharedBuffer`, `zero_points: Option<SharedBuffer>`.
  - `validate_invariants(&self) -> Result<(), QuantError>`.
  - `pub(crate) validate_invariants_with_bytes(&self, packed_bytes: &[u8], scales_bytes: &[u8]) -> Result<(), QuantError>`.
- **Crate-internal scale decoders**:
  - `decode_scale_f32(bytes: &[u8], group_index: usize) -> Result<f32, QuantError>`.
  - `decode_scale_f16(bytes: &[u8], group_index: usize) -> Result<f32, QuantError>`.
  - `decode_scale_bf16(bytes: &[u8], group_index: usize) -> Result<f32, QuantError>`.

## Algorithm & Dataflow

`validate_invariants_with_bytes` accepts already-acquired `SharedBuffer` read leases so callers (`quantize.rs`, `panel.rs`) avoid redundant lease acquisitions on hot paths:

```mermaid
flowchart TD
    V["validate_invariants_with_bytes"] --> M["meta.format.validate_mode(zero_mode)"]
    M --> NG["Compute numel & groups (checked)"]
    NG --> PL{"panel_layout"}
    PL -- "LinearRowMajor" --> LR["tail = numel, expected = packed_byte_len(numel)"]
    PL -- "NibbleInterleaved" --> NI["Check nr>0, k_pack>0, 2-D; tail = padded_elems"]
    LR --> PB{"packed.len() >= expected?"}
    NI --> PB
    PB -- "No" --> EP["Err(PackedBufferTooSmall)"]
    PB -- "Yes" --> SC{"scales.len() == groups * scale_dtype.byte_size()?"}
    SC -- "No" --> ES["Err(ScaleBufferMismatch)"]
    SC -- "Yes" --> ZP["Check zero_points presence & len == groups iff Asymmetric integer"]
    ZP --> DS["Decode every scale (f32/f16/bf16); reject !finite or <= 0.0"]
    DS --> TP["validate_tail_padding(packed_bytes, tail_elems, format)"]
```

- **Complexity**: `O(ndim + G)` time (where `G` is `group_count()`), `O(1)` auxiliary space.

## Invariants & Edge Cases

- **Strict scale validity**: Every stored scale factor must be finite and strictly positive (`> 0.0`); `0.0`, negative values, `NaN`, and `±Inf` fail with `QuantError::InvalidScaleValue { group_index }`.
- **Zero-point presence rule**: `zero_points` must be `Some(buf)` with `buf.len() == groups` iff `format.int_range(zero_mode).is_some() && zero_mode == ZeroPointMode::Asymmetric`; otherwise it must be `None` (mismatches return `QuantError::ZeroPointMismatch`).
- **Overflow-safe indexing**: `read_le_u16_checked` and `decode_scale_f32` use `checked_mul` and `checked_add` with slice `.get(off..end)` so corrupted group indices cannot panic.
- **0-D tensors**: `numel()` yields `1` for empty `shape` (empty product), and `BlockWise` returns `Ok(1)` when `shape.last()` is `None`.
- **`packed_bytes.len() >= expected_packed`**: Allows buffers to be at least `expected_packed` bytes while `scales_bytes.len()` requires exact equality.

## Connections

- Uses [scheme.md](./scheme.md), [packing.md](./packing.md), `bopix_mem::SharedBuffer`, `bopix_error::QuantError`, and [float_conv.md](../bopix-dtype/float_conv.md) (`f16_to_f32`, `bf16_to_f32`).
- Consumed by [quantize.md](./quantize.md) and [panel.md](./panel.md).
