---
title: bopix-quant Crate Overview
crate: bopix-quant
source: crates/bopix-quant
source_sha256: 0a3d9bb2d590
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** `bopix-quant` implements native sub-byte (`int2`, `int4`, `uint4`) and OCP FP8 (`E4M3FN`, `E5M2`) quantization, SWAR-accelerated LSB-first bit packing with canonical zero-tail validation, governor-accounted `QuantTensor` storage, symmetric/asymmetric `f32` quantizers and dequantizers using fused magic-bias RNE, and 2-D `NibbleInterleaved` panel interleaving for Phase 5 BLIS microkernels.

## Architecture & Guarantees

Configured in [Cargo.toml](../../../crates/bopix-quant/Cargo.toml) and [lib.rs](../../../crates/bopix-quant/src/lib.rs), `bopix-quant` enforces:

- **`#![no_std]` with `extern crate alloc`**: Runs without `std`; forwards `std` to `bopix-error/std`, `bopix-mem/std`, and `bopix-dtype/std`.
- **`#![forbid(unsafe_code)]`**: Every SWAR packer, bit-unpacker, tile interleave loop, and magic-bias rounder is pure safe Rust.
- **Strict budget accounting**: All output buffers (`packed`, `scales`, `zero_points`, interleaved panels) are allocated zero-initialized directly via `bopix_mem::SharedBuffer::alloc_zeroed` under `MemoryGovernor`, eliminating ungoverned scratch `Vec`s.

## Inputs & Outputs

- **Inputs**: `f32` row-major slices, integer quantized code slices (`&[i8]`), `QuantFormat`, `ZeroPointMode`, `ScaleDType`, `QuantGranularity`, `PackedPanelLayout`, panel dimensions `(nr, k_pack)`, and `Arc<MemoryGovernor>`.
- **Outputs**: Validated `QuantTensor` bundles (with 64-byte-aligned `SharedBuffer`s), packed byte slices, unpacked `i8` code slices, dequantized `Vec<f32>`, and `bopix_error::QuantError` on invariant, finite-input, range, tail-padding, or budget failures.

## Algorithm & Dataflow

The end-to-end quantization, panel interleaving, and dequantization pipeline is illustrated below:

```mermaid
flowchart LR
    F32["Input &[f32] + QuantMeta"] --> Q["quantize.rs (quantize_f32)"]
    SC["scheme.rs (QuantFormat, ZeroPointMode, ScaleDType, Granularity)"] --> Q
    DT["bopix-dtype (float_conv)"] --> Q
    DT --> TE["tensor.rs (QuantTensor, QuantMeta)"]
    PK["packing.rs (SWAR pack/unpack, tail check)"] --> Q
    PK --> TE
    Q --> QT_LIN["QuantTensor (LinearRowMajor)"]
    QT_LIN --> PAN_P["panel.rs (pack_panel_nibble_interleaved)"]
    PAN_P --> QT_PAN["QuantTensor (NibbleInterleaved { nr, k_pack })"]
    QT_PAN --> PAN_U["panel.rs (unpack_panel_nibble_interleaved)"]
    PAN_U --> QT_LIN
    QT_LIN --> DQ["quantize.rs (dequantize_f32)"]
    DQ --> OUT["Output Vec<f32>"]
```

### Complexity Summary

- `pack_codes` / `unpack_codes`: `O(n)` with bulk SWAR `u64` throughput (`32 int2` or `16 int4/uint4` codes per `u64` word) and scalar remainder tail.
- `quantize_f32`: `O(n)` (two passes over each group: scale/range scan followed by rounding and packing).
- `dequantize_f32`: `O(n)` with scale-dtype and format dispatch hoisted outside group loops.
- `pack_panel_nibble_interleaved` / `unpack_panel_nibble_interleaved`: `O(rows × cols)` over hoisted 4-level tile loops.
- `QuantTensor::validate_invariants`: `O(G + tail)` where `G` is scale group count (plus `O(1)` tail-padding byte check).

## Module Index

| Module | Source | Summary |
| --- | --- | --- |
| [lib.md](./lib.md) | [lib.rs](../../../crates/bopix-quant/src/lib.rs) | Crate root, `#![no_std]` / `#![forbid(unsafe_code)]`, and flat public re-exports. |
| [scheme.md](./scheme.md) | [scheme.rs](../../../crates/bopix-quant/src/scheme.rs) | `QuantFormat`, `ZeroPointMode`, `ScaleDType`, `QuantGranularity`, and `PackedPanelLayout`. |
| [packing.md](./packing.md) | [packing.rs](../../../crates/bopix-quant/src/packing.rs) | Overflow-safe `packed_byte_len`, SWAR `u64` packing/unpacking, `sext2`/`sext4`, and zero-tail validation. |
| [tensor.md](./tensor.md) | [tensor.rs](../../../crates/bopix-quant/src/tensor.rs) | `QuantMeta`, `QuantTensor`, scale decoders, and single-lease invariant validation. |
| [quantize.md](./quantize.md) | [quantize.rs](../../../crates/bopix-quant/src/quantize.rs) | Scalar `quantize_f32` / `dequantize_f32`, fused magic-bias RNE, and finite/overflow guards. |
| [panel.md](./panel.md) | [panel.rs](../../../crates/bopix-quant/src/panel.rs) | 2-D `NibbleInterleaved` panel packing/unpacking with hoisted tile loops and zeroed tile padding. |

## Invariants & Edge Cases

- Unused trailing sub-byte bits in the final packed byte (and out-of-bounds panel tile padding slots) must be strictly zero.
- `UInt4` forbids `Symmetric` mode; FP8 (`E4M3FN`, `E5M2`) forbids `Asymmetric` mode.
- Every stored scale factor must be strictly finite and positive (`> 0.0`).
- `dequantize_f32` requires `LinearRowMajor` layout; interleaved panels must be unpacked first.

## Connections

- **Upstream**:
  - `bopix-error` (`QuantError`, `DTypeError`, `MemError`).
  - `bopix-mem` (`MemoryGovernor`, `SharedBuffer`).
  - [bopix-dtype](../bopix-dtype/README.md) ([float_conv.md](../bopix-dtype/float_conv.md) for `f16`, `bf16`, `fp8_e4m3fn`, `fp8_e5m2`).
