---
title: "crates/bopix-simd/src/kernels.rs"
crate: bopix-simd
source: crates/bopix-simd/src/kernels.rs
source_sha256: 069ce8c2d1ab
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Adapts `bopix-simd` to the `bopix-iter` execution engine by implementing `UnaryKernel`, `BinaryKernel`, and `ReduceKernel` for `SimdUnaryKernel`, `SimdBinaryKernel`, and `SimdReduceKernel`. Accepts unaligned native-endian byte slices via 1024-element stack tiles, routes low-precision floats through `float_batch` `f32` scratch buffers, delegates `IntervalF64` and `DD128` losslessly to `bopix-verified`, and matches `arch::scalar` canonical reduction bit-for-bit.

## Inputs & Outputs

- `pub enum SimdUnaryOp` (37 variants): `Neg`, `Abs`, `Sqrt`, `Cbrt`, `Exp`, `Expm1`, `Exp2`, `Log`, `Log1p`, `Log2`, `Log10`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Tanh`, `Asinh`, `Acosh`, `Atanh`, `RoundRne`, `Floor`, `Ceil`, `Trunc`, `Erf`, `Erfc`, `Gamma`, `Lgamma`, `Digamma`, `J0`, `J1`, `Y0`, `Y1`, `Expit`.
- `pub enum SimdBinaryOp` (11 variants): `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`, `Pow`, `Hypot`, `Atan2`, `Beta`, `Betaln`.
- `pub enum SimdReduceOp` (4 variants): `Add`, `Mul`, `Min`, `Max`.
- Wrapper structs (`Copy, Clone, Eq, PartialEq, Hash, Debug`):
  - `pub struct SimdUnaryKernel(pub SimdUnaryOp)` — `impl bopix_iter::UnaryKernel` (`op_name`, `supports`, `apply_contig`).
  - `pub struct SimdBinaryKernel(pub SimdBinaryOp)` — `impl bopix_iter::BinaryKernel` (`op_name`, `result_dtype`, `apply_contig`, `apply_splat_lhs`, `apply_splat_rhs`).
  - `pub struct SimdReduceKernel(pub SimdReduceOp)` — `impl bopix_iter::ReduceKernel` (`op_name`, `identity`, `combine_pair`, `accumulate_slice`, `accumulate_contig_prefix`, `reduce_pairwise_contig`).

## Algorithm & Dataflow

- **DType support matrix:**
  - Unary `Neg`/`Abs`/`Sqrt`: `f32`, `f64`, `i32`, `i64`, `f16`, `bf16`, `fp8_e4m3fn`, `fp8_e5m2`, `IntervalF64`, `DD128`.
  - Unary `Exp`/`Log`/`Sin`/`Cos`: all of the above except `i32`/`i64`.
  - Remaining 30 unary ops: `f32`, `f64`, and the 4 low-precision float kinds only.
  - Binary `Add`/`Sub`/`Mul`/`Div`/`Min`/`Max`: `f32`, `f64`, `i32`, `i64`, 4 low-precision floats, `IntervalF64`, `DD128`.
  - Binary `Pow`/`Hypot`/`Atan2`/`Beta`/`Betaln`: `f32`, `f64`, and the 4 low-precision float kinds only.
  - Reduce (all 4 ops): `f32`, `f64`, `i32`, `i64`, `IntervalF64`, `DD128` (no low-precision float reduction).
- **1024-element stack tiling (`TILE_ELEMS = 1024`):** Decodes native-endian bytes via `from_ne_bytes` into stack arrays (accepting arbitrary alignment), runs the kernel, and encodes back via `to_ne_bytes`. Low-precision floats (`f16`, `bf16`, FP8 `E4M3FN`/`E5M2`) unpack into `[f32; 1024]` through [float_batch.md](./float_batch.md), run the `f32` op, and pack back with exact RNE.
- **Dispatch vs direct scalar routing:**
  - `unary_f32`/`unary_f64` call `dispatch::*_slice` for the 7 core ops (`Neg`, `Abs`, `Sqrt`, `Exp`, `Sin`, `Cos`, `Log`) and call `transcendental`/`special` functions directly for the other 30 ops (bypassing `dispatch::*_slice` IEEE pre-checks).
  - `binary_f32`/`binary_f64` call `dispatch::*_slice` for 6 ops (`Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`) and call `transcendental`/`special` directly for `Pow`/`Hypot`/`Atan2`/`Beta`/`Betaln` (also bypassing `dispatch::pow_*` IEEE pre-checks).
  - `binary_i32`/`binary_i64` call `dispatch::*_slice` for all 6 integer ops.
- **Verified types (`IntervalF64`, `DD128`):** Decoded as 16-byte native-endian pairs (`(lo, hi)` for `IntervalF64`, `(hi, lo)` for `DD128`) and routed straight to `bopix-verified` (`sqrt_tight`, `log_tight`, `div_hull`, `partial_cmp_total`, etc.) without narrowing.
- **Canonical zero-alloc pairwise reduction (`reduce_pairwise_contig`):** Splits at `len / 2` down to `REDUCE_BASE = crate::arch::BASE` (`128`) leaves using a single stack buffer per type. `SimdReduceOp::Add` leaves on `f32`/`f64` call `dispatch::sum_f32_canonical` / `dispatch::sum_f64_canonical`; other ops use `tree_typed` (8-lane seeded accumulator for `9..=128`). `accumulate_contig_prefix` uses `scan_typed` with a running accumulator.
- **Complexity:** O(n) time, O(1) stack scratch for unary/binary/scan, and O(log n) recursion depth (zero heap allocation) for `reduce_pairwise_contig`.

```mermaid
flowchart LR
    iter["bopix-iter caller (raw &[u8])"]
    chk["supports / promote_dtypes / item_size_of / validated"]
    tile["1024-elem stack tile (decode NE bytes)"]
    lp["float_batch unpack/pack (f16/bf16/FP8 -> f32)"]
    disp["dispatch::*_slice (core ops + sum_canonical)"]
    scal["transcendental / special (remaining ops)"]
    ver["bopix-verified (IntervalF64 / DD128)"]
    enc["encode NE bytes to dst / out"]

    iter --> chk
    chk --> tile --> disp --> enc
    chk --> lp --> disp
    lp --> scal --> enc
    tile --> scal
    chk --> ver --> enc
```

## Invariants & Edge Cases

- **Unaligned safety:** Uses `from_ne_bytes`/`to_ne_bytes` and `chunks_exact`, never pointer casts, so unaligned byte slices are accepted safely on all targets.
- **Byte-length & overflow validation:** `item_size_of` rejects `0` or `> 16` byte elements; `validated`/`validated_mut` use `checked_mul` and `.get(..)` returning `IterError::Array(ArrayError::InvalidShape)`.
- **Integer semantics:** `i32`/`i64` `Neg`, `Abs`, and reductions (`Add`, `Mul`) use wrapping arithmetic; integer `Sqrt` computes exact bit-by-bit floor root via `isqrt_u64` (returning `0` for non-positive inputs).
- **Empty reductions & identities:** `identity` returns `Some(0)`/`Some(1)` (`Int` for integers, `Float` for floats/verified) for `Add`/`Mul`, and `None` for `Min`/`Max` (returning `IterError::NoReductionIdentity` when `len == 0` and `init.is_none()`).
- **IEEE `min`/`max` parity:** Local `min_f32`/`max_f32`/`min_f64`/`max_f64` propagate the non-NaN operand and IEEE 754-2019 signed-zero precedence (`min(+0, -0) = -0`, `max(+0, -0) = +0`) for reductions and `IntervalF64` endpoints.
- **Bypassed IEEE pre-check note:** Because `scalar_unary_*` and `scalar_binary_*` call `transcendental`/`special` directly instead of `dispatch::*_slice`, `pow`, `expm1`, `exp2`, `log1p`, `log2`, `log10`, `asin`, `acos`, `acosh`, and `atanh` invoked through `SimdUnaryKernel`/`SimdBinaryKernel` do **not** consult `ieee_ctx::policy_records_flags()`.
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).

## Connections

- Source: [kernels.rs](../../../crates/bopix-simd/src/kernels.rs)
- Calls / uses: [dispatch.md](./dispatch.md), [float_batch.md](./float_batch.md), [transcendental.md](./transcendental.md), [special.md](./special.md), [arch/mod.md](./arch/mod.md) (`BASE`), `bopix_iter::{BinaryKernel, ReduceKernel, UnaryKernel}` ([ufunc.md](../bopix-iter/ufunc.md)), `bopix_dtype` ([promote.md](../bopix-dtype/promote.md), [scalar_kind.md](../bopix-dtype/scalar_kind.md), [scalar_value.md](../bopix-dtype/scalar_value.md)), `bopix_verified::{DD128, IntervalF64}` ([dd128.md](../bopix-verified/dd128.md), [interval.md](../bopix-verified/interval.md)), `bopix_error::{ArrayError, IterError, SimdError}` ([types.md](../bopix-error/types.md))
- Used by: [lib.md](./lib.md) (re-exports all 6 public items)
