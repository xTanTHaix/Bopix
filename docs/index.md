---
title: "Bopix Engineering Wiki Index"
crate: workspace
status: active
phase: P1+P2+P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Master single-line registry mapping every source file under `crates/*/src/**/*.rs` (77 files across 8 crates) to its dedicated English documentation page. Validated automatically by `scripts/check_docs.py`.

## Top-Level Navigation

- [architecture.md](./architecture.md) - Crate topology (Mermaid), global invariants, end-to-end dataflow, `ErrorCode` ranges, and maintenance protocol.
- [bopix-error](./crates/bopix-error/README.md) | [bopix-mem](./crates/bopix-mem/README.md) | [bopix-dtype](./crates/bopix-dtype/README.md) | [bopix-quant](./crates/bopix-quant/README.md) | [bopix-array](./crates/bopix-array/README.md) | [bopix-verified](./crates/bopix-verified/README.md) | [bopix-iter](./crates/bopix-iter/README.md) | [bopix-simd](./crates/bopix-simd/README.md)

## Source-to-Doc Registry (77 Modules)

| Source | Doc Page | Phase | Status | `source_sha256` |
| :--- | :--- | :---: | :---: | :--- |
| `crates/bopix-array/src/assign.rs` | [bopix-array/assign.md](./crates/bopix-array/assign.md) | P2 | active | `36e2e9053a15` |
| `crates/bopix-array/src/bitwise.rs` | [bopix-array/bitwise.md](./crates/bopix-array/bitwise.md) | P1 | active | `a7ffb33c7079` |
| `crates/bopix-array/src/broadcast.rs` | [bopix-array/broadcast.md](./crates/bopix-array/broadcast.md) | P1 | active | `dcbbfdda86c8` |
| `crates/bopix-array/src/dims.rs` | [bopix-array/dims.md](./crates/bopix-array/dims.md) | P1 | active | `be317c6c00a2` |
| `crates/bopix-array/src/element.rs` | [bopix-array/element.md](./crates/bopix-array/element.md) | P1 | active | `791db1530bb5` |
| `crates/bopix-array/src/factories.rs` | [bopix-array/factories.md](./crates/bopix-array/factories.md) | P1 | active | `43682c8cc1ef` |
| `crates/bopix-array/src/flags.rs` | [bopix-array/flags.md](./crates/bopix-array/flags.md) | P1 | active | `ff85454147e8` |
| `crates/bopix-array/src/indexing.rs` | [bopix-array/indexing.md](./crates/bopix-array/indexing.md) | P1 | active | `89b590985538` |
| `crates/bopix-array/src/lib.rs` | [bopix-array/lib.md](./crates/bopix-array/lib.md) | P1 | active | `9bddc4b79616` |
| `crates/bopix-array/src/manip.rs` | [bopix-array/manip.md](./crates/bopix-array/manip.md) | P1 | active | `378c9a9b2c39` |
| `crates/bopix-array/src/ndarray.rs` | [bopix-array/ndarray.md](./crates/bopix-array/ndarray.md) | P1 | active | `4f51741cf1d8` |
| `crates/bopix-array/src/overlap.rs` | [bopix-array/overlap.md](./crates/bopix-array/overlap.md) | P1 | active | `33ed67498ddf` |
| `crates/bopix-array/src/overlap_l3.rs` | [bopix-array/overlap_l3.md](./crates/bopix-array/overlap_l3.md) | P2 | active | `1842ad8a8010` |
| `crates/bopix-array/src/reshape.rs` | [bopix-array/reshape.md](./crates/bopix-array/reshape.md) | P1 | active | `8ba81e6cf9fc` |
| `crates/bopix-array/src/setops.rs` | [bopix-array/setops.md](./crates/bopix-array/setops.md) | P1 | active | `4359d4084beb` |
| `crates/bopix-array/src/span.rs` | [bopix-array/span.md](./crates/bopix-array/span.md) | P1 | active | `b36240135f42` |
| `crates/bopix-array/src/stepper.rs` | [bopix-array/stepper.md](./crates/bopix-array/stepper.md) | P1 | active | `9e3258928c19` |
| `crates/bopix-array/src/string_arena.rs` | [bopix-array/string_arena.md](./crates/bopix-array/string_arena.md) | P1 | active | `f4213a1f3137` |
| `crates/bopix-dtype/src/byte_order.rs` | [bopix-dtype/byte_order.md](./crates/bopix-dtype/byte_order.md) | P1 | active | `ec181fa202d3` |
| `crates/bopix-dtype/src/casting.rs` | [bopix-dtype/casting.md](./crates/bopix-dtype/casting.md) | P1 | active | `9db236fc88d2` |
| `crates/bopix-dtype/src/dtype.rs` | [bopix-dtype/dtype.md](./crates/bopix-dtype/dtype.md) | P1 | active | `3065f15b0af6` |
| `crates/bopix-dtype/src/endian.rs` | [bopix-dtype/endian.md](./crates/bopix-dtype/endian.md) | P1 | active | `22e7f0d7547b` |
| `crates/bopix-dtype/src/float_conv.rs` | [bopix-dtype/float_conv.md](./crates/bopix-dtype/float_conv.md) | P1 | active | `5337dabe2942` |
| `crates/bopix-dtype/src/lib.rs` | [bopix-dtype/lib.md](./crates/bopix-dtype/lib.md) | P1 | active | `b481fe4d16c2` |
| `crates/bopix-dtype/src/promote.rs` | [bopix-dtype/promote.md](./crates/bopix-dtype/promote.md) | P1 | active | `76ca731496cb` |
| `crates/bopix-dtype/src/scalar_kind.rs` | [bopix-dtype/scalar_kind.md](./crates/bopix-dtype/scalar_kind.md) | P1 | active | `dee5855b1ba9` |
| `crates/bopix-dtype/src/scalar_value.rs` | [bopix-dtype/scalar_value.md](./crates/bopix-dtype/scalar_value.md) | P1 | active | `31ac83461d1e` |
| `crates/bopix-dtype/src/string_slot.rs` | [bopix-dtype/string_slot.md](./crates/bopix-dtype/string_slot.md) | P1 | active | `61f3adef93a9` |
| `crates/bopix-dtype/src/structured.rs` | [bopix-dtype/structured.md](./crates/bopix-dtype/structured.md) | P1 | active | `d252154c1248` |
| `crates/bopix-error/src/codes.rs` | [bopix-error/codes.md](./crates/bopix-error/codes.md) | P1 | active | `1d13c14d6f79` |
| `crates/bopix-error/src/diagnostic.rs` | [bopix-error/diagnostic.md](./crates/bopix-error/diagnostic.md) | P1 | active | `1e1eaca8a3d1` |
| `crates/bopix-error/src/lib.rs` | [bopix-error/lib.md](./crates/bopix-error/lib.md) | P1 | active | `acc3e92cda8b` |
| `crates/bopix-error/src/types.rs` | [bopix-error/types.md](./crates/bopix-error/types.md) | P1 | active | `2966a36b7a3c` |
| `crates/bopix-iter/src/coalesce.rs` | [bopix-iter/coalesce.md](./crates/bopix-iter/coalesce.md) | P2 | active | `ee05c03edbfc` |
| `crates/bopix-iter/src/dispatch.rs` | [bopix-iter/dispatch.md](./crates/bopix-iter/dispatch.md) | P2 | active | `990a7729d980` |
| `crates/bopix-iter/src/lib.rs` | [bopix-iter/lib.md](./crates/bopix-iter/lib.md) | P2 | active | `b202b37c97af` |
| `crates/bopix-iter/src/scalar_ref.rs` | [bopix-iter/scalar_ref.md](./crates/bopix-iter/scalar_ref.md) | P2 | active | `fddb0e43ecbd` |
| `crates/bopix-iter/src/stencil.rs` | [bopix-iter/stencil.md](./crates/bopix-iter/stencil.md) | P2 | active | `3fd19000b142` |
| `crates/bopix-iter/src/ufunc.rs` | [bopix-iter/ufunc.md](./crates/bopix-iter/ufunc.md) | P2 | active | `c6881b73622b` |
| `crates/bopix-iter/src/util.rs` | [bopix-iter/util.md](./crates/bopix-iter/util.md) | P2 | active | `1c0c80c400d4` |
| `crates/bopix-mem/src/aligned_alloc.rs` | [bopix-mem/aligned_alloc.md](./crates/bopix-mem/aligned_alloc.md) | P1 | active | `1a8999c357a7` |
| `crates/bopix-mem/src/export_guard.rs` | [bopix-mem/export_guard.md](./crates/bopix-mem/export_guard.md) | P1 | active | `404d71973eab` |
| `crates/bopix-mem/src/governor.rs` | [bopix-mem/governor.md](./crates/bopix-mem/governor.md) | P1 | active | `367d4a4e3c3e` |
| `crates/bopix-mem/src/lib.rs` | [bopix-mem/lib.md](./crates/bopix-mem/lib.md) | P1 | active | `5e043cde2471` |
| `crates/bopix-mem/src/pool.rs` | [bopix-mem/pool.md](./crates/bopix-mem/pool.md) | P1 | active | `f36a7cdb0739` |
| `crates/bopix-mem/src/raw_buffer.rs` | [bopix-mem/raw_buffer.md](./crates/bopix-mem/raw_buffer.md) | P1 | active | `542fecb655d0` |
| `crates/bopix-mem/src/shared_buffer.rs` | [bopix-mem/shared_buffer.md](./crates/bopix-mem/shared_buffer.md) | P1 | active | `86dd6203d88e` |
| `crates/bopix-mem/src/sync.rs` | [bopix-mem/sync.md](./crates/bopix-mem/sync.md) | P1 | active | `000b177277e8` |
| `crates/bopix-quant/src/lib.rs` | [bopix-quant/lib.md](./crates/bopix-quant/lib.md) | P1 | active | `0a3d9bb2d590` |
| `crates/bopix-quant/src/packing.rs` | [bopix-quant/packing.md](./crates/bopix-quant/packing.md) | P1 | active | `91ace9c4273e` |
| `crates/bopix-quant/src/panel.rs` | [bopix-quant/panel.md](./crates/bopix-quant/panel.md) | P1 | active | `7856e26d7b14` |
| `crates/bopix-quant/src/quantize.rs` | [bopix-quant/quantize.md](./crates/bopix-quant/quantize.md) | P1 | active | `e062fd68d8d5` |
| `crates/bopix-quant/src/scheme.rs` | [bopix-quant/scheme.md](./crates/bopix-quant/scheme.md) | P1 | active | `7cd5a175f24d` |
| `crates/bopix-quant/src/tensor.rs` | [bopix-quant/tensor.md](./crates/bopix-quant/tensor.md) | P1 | active | `988d76ac1c21` |
| `crates/bopix-simd/src/arch/aarch64_neon.rs` | [bopix-simd/arch/aarch64_neon.md](./crates/bopix-simd/arch/aarch64_neon.md) | P3 | active | `561ad1830111` |
| `crates/bopix-simd/src/arch/mod.rs` | [bopix-simd/arch/mod.md](./crates/bopix-simd/arch/mod.md) | P3 | active | `98269e1102c0` |
| `crates/bopix-simd/src/arch/scalar.rs` | [bopix-simd/arch/scalar.md](./crates/bopix-simd/arch/scalar.md) | P3 | active | `7ed01fe4cf64` |
| `crates/bopix-simd/src/arch/wasm_simd128.rs` | [bopix-simd/arch/wasm_simd128.md](./crates/bopix-simd/arch/wasm_simd128.md) | P3 | active | `c758a1bac438` |
| `crates/bopix-simd/src/arch/x86_avx2_fma.rs` | [bopix-simd/arch/x86_avx2_fma.md](./crates/bopix-simd/arch/x86_avx2_fma.md) | P3 | active | `09bc1550bcf7` |
| `crates/bopix-simd/src/arch/x86_avx512.rs` | [bopix-simd/arch/x86_avx512.md](./crates/bopix-simd/arch/x86_avx512.md) | P3 | active | `77b7c6a28515` |
| `crates/bopix-simd/src/arch/x86_f16c.rs` | [bopix-simd/arch/x86_f16c.md](./crates/bopix-simd/arch/x86_f16c.md) | P3 | active | `afe7d06d45e8` |
| `crates/bopix-simd/src/arch/x86_sse42.rs` | [bopix-simd/arch/x86_sse42.md](./crates/bopix-simd/arch/x86_sse42.md) | P3 | active | `e944c91d91f6` |
| `crates/bopix-simd/src/coeffs.rs` | [bopix-simd/coeffs.md](./crates/bopix-simd/coeffs.md) | P3 | active | `1ec5309324b1` |
| `crates/bopix-simd/src/detect.rs` | [bopix-simd/detect.md](./crates/bopix-simd/detect.md) | P3 | active | `3fe9161e1d26` |
| `crates/bopix-simd/src/dispatch.rs` | [bopix-simd/dispatch.md](./crates/bopix-simd/dispatch.md) | P3 | active | `65bf89c38a78` |
| `crates/bopix-simd/src/float_batch.rs` | [bopix-simd/float_batch.md](./crates/bopix-simd/float_batch.md) | P3 | active | `1165b5f4bdc4` |
| `crates/bopix-simd/src/ieee_ctx.rs` | [bopix-simd/ieee_ctx.md](./crates/bopix-simd/ieee_ctx.md) | P3 | active | `b43049ddc639` |
| `crates/bopix-simd/src/kernels.rs` | [bopix-simd/kernels.md](./crates/bopix-simd/kernels.md) | P3 | active | `069ce8c2d1ab` |
| `crates/bopix-simd/src/lib.rs` | [bopix-simd/lib.md](./crates/bopix-simd/lib.md) | P3 | active | `c9729110a03c` |
| `crates/bopix-simd/src/range_reduce.rs` | [bopix-simd/range_reduce.md](./crates/bopix-simd/range_reduce.md) | P3 | active | `9206467830de` |
| `crates/bopix-simd/src/special.rs` | [bopix-simd/special.md](./crates/bopix-simd/special.md) | P3 | active | `b64c6043e180` |
| `crates/bopix-simd/src/transcendental.rs` | [bopix-simd/transcendental.md](./crates/bopix-simd/transcendental.md) | P3 | active | `26e43ede9a5c` |
| `crates/bopix-verified/src/dd128.rs` | [bopix-verified/dd128.md](./crates/bopix-verified/dd128.md) | P2 | active | `d9fb53fe8c83` |
| `crates/bopix-verified/src/eft.rs` | [bopix-verified/eft.md](./crates/bopix-verified/eft.md) | P2 | active | `9a2143659497` |
| `crates/bopix-verified/src/ieee_bits.rs` | [bopix-verified/ieee_bits.md](./crates/bopix-verified/ieee_bits.md) | P2 | active | `842dc1776992` |
| `crates/bopix-verified/src/interval.rs` | [bopix-verified/interval.md](./crates/bopix-verified/interval.md) | P2 | active | `1f299c935f53` |
| `crates/bopix-verified/src/lib.rs` | [bopix-verified/lib.md](./crates/bopix-verified/lib.md) | P2 | active | `54fdacf90243` |

## Drift & Integrity Check

```bash
python scripts/check_docs.py --warn-stale
```
