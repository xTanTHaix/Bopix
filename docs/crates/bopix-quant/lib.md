---
title: lib.rs — Crate Root & Public Surface
crate: bopix-quant
source: crates/bopix-quant/src/lib.rs
source_sha256: 0a3d9bb2d590
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [lib.rs](../../../crates/bopix-quant/src/lib.rs) is the crate root of `bopix-quant`. It enforces `#![no_std]` and `#![forbid(unsafe_code)]`, enables `extern crate alloc`, declares the 5 private submodules, and re-exports the flat public quantization API.

## Inputs & Outputs

Re-exported public symbols:

- From `packing`: `pack_codes`, `packed_byte_len`, `unpack_codes`, `validate_tail_padding`.
- From `panel`: `pack_panel_nibble_interleaved`, `unpack_panel_nibble_interleaved`.
- From `quantize`: `dequantize_f32`, `quantize_f32`.
- From `scheme`: `PackedPanelLayout`, `QuantFormat`, `QuantGranularity`, `ScaleDType`, `ZeroPointMode`.
- From `tensor`: `QuantMeta`, `QuantTensor`.

## Algorithm & Dataflow

```mermaid
flowchart LR
    LIB["lib.rs (no_std, forbid unsafe)"]
    LIB --> SC["scheme"]
    LIB --> PK["packing"]
    LIB --> TE["tensor"]
    LIB --> QU["quantize"]
    LIB --> PA["panel"]
```

- **Complexity**: Zero runtime overhead (compile-time re-exports only).

## Invariants & Edge Cases

- `#![forbid(unsafe_code)]` prohibits `unsafe` across every submodule.
- Test-only lint relaxation (`unwrap_used`, `expect_used`, `panic`) applies only under `cfg(test)`.
- Internal helpers (`sext2`, `sext4`, `encode_subbyte_raw`, `write_subbyte_raw`, `decode_scale_*`, `validate_invariants_with_bytes`) stay `pub(crate)`.

## Connections

- Crate overview: [README.md](./README.md).
- Submodules: [scheme.md](./scheme.md), [packing.md](./packing.md), [tensor.md](./tensor.md), [quantize.md](./quantize.md), [panel.md](./panel.md).
