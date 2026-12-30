# `bopix-simd`

`#![no_std]` crate (with `extern crate alloc`, optional `std`) providing multi-ISA SIMD slice dispatch, scoped IEEE 754 exception policy/flags, bit-exact branchless low-precision float batch conversion, pure-Rust transcendental and special-function kernels, and `bopix-iter` plug-in kernels for `bopix`.

## Crate Contract

- **Attributes:** `#![no_std]` and `#![deny(unsafe_code)]` in [lib.rs](../../../crates/bopix-simd/src/lib.rs). Using `deny` rather than `forbid` allows only the architecture quarantine module [arch/mod.md](./arch/mod.md) to opt in via `#![allow(unsafe_code)]`.
- **Workspace dependencies** (declared in [Cargo.toml](../../../crates/bopix-simd/Cargo.toml)):
  - Used directly in `src/`: [`bopix-error`](../bopix-error/README.md) (`SimdError`, `ArrayError`, `IterError`), [`bopix-dtype`](../bopix-dtype/README.md) (`float_conv`, `DType`, `ScalarKind`, `ScalarValue`, `OverflowPolicy`, `promote_dtypes`), [`bopix-iter`](../bopix-iter/README.md) (`UnaryKernel`, `BinaryKernel`, `ReduceKernel`), and [`bopix-verified`](../bopix-verified/README.md) (`DD128`, `IntervalF64`, `sqrt_f64`).
  - Declared in `Cargo.toml` for feature unification (not imported by any `src/*.rs` file): [`bopix-mem`](../bopix-mem/README.md) and [`bopix-array`](../bopix-array/README.md).
- **Error codes:** Uses `SimdError` (`E0601`–`E0608`) from [codes.rs](../../../crates/bopix-error/src/codes.rs) (defined in [types.rs](../../../crates/bopix-error/src/types.rs)): `E0601` (`IeeeException`), `E0602` (`UnsupportedArchTier`), `E0603` (`InvalidBufferLength`), `E0604` (`NonFiniteSpecialDomain`), `E0605` (`UnsupportedDType`), `E0606` (`AlignmentError`), `E0607` (`CoeffValidationFailed`), and `E0608` (`InvalidFloatFormatParam`).
- **`unsafe` quarantine:** All `unsafe` blocks and vendor intrinsics are confined to `crates/bopix-simd/src/arch/` — specifically `#![allow(unsafe_code)]` in [arch/mod.md](./arch/mod.md) and its SIMD backend submodules ([x86_sse42.md](./arch/x86_sse42.md), [x86_avx2_fma.md](./arch/x86_avx2_fma.md), [x86_avx512.md](./arch/x86_avx512.md), [x86_f16c.md](./arch/x86_f16c.md), [aarch64_neon.md](./arch/aarch64_neon.md), [wasm_simd128.md](./arch/wasm_simd128.md)). All 10 non-`arch` modules and [arch/scalar.md](./arch/scalar.md) contain zero `unsafe` code (`transcendental.rs` and `special.rs` mention the word only in doc comments).
- **Public module layout:** Unlike `bopix-error`, all 10 submodules declared in [lib.rs](../../../crates/bopix-simd/src/lib.rs) are `pub mod`, and the crate root also flatly re-exports 156 items (6 from `detect`, 128 from `dispatch`, 8 from `float_batch`, 8 from `ieee_ctx`, and 6 from `kernels`).
- **Miri compatibility:** Under `cfg(miri)`, [detect.md](./detect.md) always reports `SimdTier::Scalar`, [dispatch.md](./dispatch.md) routes directly to `arch::scalar`, and [x86_f16c.md](./arch/x86_f16c.md) returns `false` so callers stay on scalar fallbacks.

## Feature Flags

| Feature | Definition in `Cargo.toml` | Effect in `src/` |
| --- | --- | --- |
| `default` | `["std"]` | Enables `std` by default. |
| `std` | `["bopix-mem/std", "bopix-error/std", "bopix-dtype/std", "bopix-array/std", "bopix-iter/std", "bopix-verified/std"]` | Links `extern crate std`; enables runtime x86 CPUID detection in `detect` and `x86_f16c`, plus `thread_local!` storage in `detect` and `ieee_ctx` (without `std`, those slots fall back to process-wide atomics and compile-time `target_feature` checks). |
| `avx512` | `[]` (opt-in) | Compiles `arch::x86_avx512` on `x86_64`, enables `avx512_supported()` in `detect` (requiring `avx512f`, `avx512bw`, `avx512vl`, `avx512dq`, and `avx2`), and activates `SimdTier::Avx512` arms in `arch::mod`. Source docs note `rustc >= 1.89` is required. |
| `f16c` | `[]` (opt-in) | Declared as an empty Cargo feature flag in `Cargo.toml`. In current code, `arch::x86_f16c` does **not** check `cfg!(feature = "f16c")`; instead it gates on `target_feature = "f16c"` at compile time or `std::is_x86_feature_detected!("f16c")` at runtime (always `false` under Miri or `no_std` without `+f16c`). |

## Module Dependency & Dataflow

```mermaid
flowchart LR
    lib["lib.rs (pub mod + 156 re-exports)"]
    kernels["kernels.rs (bopix-iter plug-ins)"]
    dispatch["dispatch.rs (128 slice APIs)"]
    float_batch["float_batch.rs (8 low-precision converters)"]
    detect["detect.rs (SimdTier + override)"]
    ieee_ctx["ieee_ctx.rs (policy + sticky flags)"]
    special["special.rs (27 special/ML functions)"]
    trans["transcendental.rs (59 math functions + 2 re-exports)"]
    rr["range_reduce.rs (Cody-Waite + Payne-Hanek)"]
    coeffs["coeffs.rs (36 consts + self-check)"]
    arch["arch/mod.rs (unsafe quarantine + 7 backends)"]

    lib --> kernels
    lib --> dispatch
    lib --> float_batch
    lib --> detect
    lib --> ieee_ctx
    lib --> special
    lib --> trans
    lib --> rr
    lib --> coeffs
    lib --> arch

    kernels --> dispatch
    kernels --> float_batch
    kernels --> trans
    kernels --> special
    kernels --> arch

    dispatch --> arch
    dispatch --> ieee_ctx
    dispatch --> trans
    dispatch --> special

    float_batch --> arch
    arch --> detect
    arch --> coeffs
    arch --> trans

    special --> coeffs
    special --> trans
    trans --> coeffs
    trans --> ieee_ctx
    trans --> rr
    rr --> coeffs
```

*Note:* The `arch --> coeffs` and `arch --> trans` edges represent imports from backend submodules (`scalar.rs` uses `crate::transcendental`; the five SIMD vector backends use `crate::coeffs` and `crate::transcendental`; `x86_f16c.rs` imports `bopix_dtype` only). `kernels.rs` reads `crate::arch::BASE` (`128`) as its reduction tree leaf size.

## Files

All 18 source files under `crates/bopix-simd/src/`:

| Page | Source | Role |
| --- | --- | --- |
| [lib.md](./lib.md) | [lib.rs](../../../crates/bopix-simd/src/lib.rs) | Crate root, `#![no_std]` / `#![deny(unsafe_code)]`, 10 public submodules, 156 re-exports |
| [detect.md](./detect.md) | [detect.rs](../../../crates/bopix-simd/src/detect.rs) | `SimdTier`, cached one-time detection, `is_tier_available`, scoped `with_simd_tier` override |
| [ieee_ctx.md](./ieee_ctx.md) | [ieee_ctx.rs](../../../crates/bopix-simd/src/ieee_ctx.rs) | `IeeeFlags`, `ErrAction`, `IeeeErrorPolicy`, `IeeeErrorGuard`, packed `policy \| (flags << 8)` state |
| [float_batch.md](./float_batch.md) | [float_batch.rs](../../../crates/bopix-simd/src/float_batch.rs) | 8 bit-exact slice converters for `f16`, `bf16`, FP8 `E4M3FN`, and FP8 `E5M2` |
| [dispatch.md](./dispatch.md) | [dispatch.rs](../../../crates/bopix-simd/src/dispatch.rs) | 128 public slice APIs: 54 `arch`-dispatched, 20 IEEE-checked scalar, 50 unchecked scalar, 4 aggregates |
| [kernels.md](./kernels.md) | [kernels.rs](../../../crates/bopix-simd/src/kernels.rs) | `SimdUnaryKernel`, `SimdBinaryKernel`, `SimdReduceKernel` implementing `bopix-iter` traits |
| [coeffs.md](./coeffs.md) | [coeffs.rs](../../../crates/bopix-simd/src/coeffs.rs) | 36 clean-room constants/polynomial/Chebyshev/fixed-point tables and `verify_coeff_tables` |
| [range_reduce.md](./range_reduce.md) | [range_reduce.rs](../../../crates/bopix-simd/src/range_reduce.rs) | Two-tier trig argument reduction: 3-limb Cody-Waite and 1216-bit integer Payne-Hanek |
| [transcendental.md](./transcendental.md) | [transcendental.rs](../../../crates/bopix-simd/src/transcendental.rs) | 59 pure-Rust rounding, `sqrt`, `exp`/`log`, `pow`/`cbrt`/`hypot`, trig, and hyperbolic kernels |
| [special.md](./special.md) | [special.rs](../../../crates/bopix-simd/src/special.rs) | 27 pure-Rust error, gamma-family, Bessel `j0`/`j1`/`y0`/`y1`, `logsumexp`, `expit`, and `softmax` kernels |
| [arch/mod.md](./arch/mod.md) | [arch/mod.rs](../../../crates/bopix-simd/src/arch/mod.rs) | `#![allow(unsafe_code)]` quarantine boundary and tier-dispatching slice wrappers |
| [arch/scalar.md](./arch/scalar.md) | [arch/scalar.rs](../../../crates/bopix-simd/src/arch/scalar.rs) | Safe portable scalar reference kernels and canonical 8-lane reduction (`BASE = 128`, `CANON_LANES = 8`) |
| [arch/x86_sse42.md](./arch/x86_sse42.md) | [arch/x86_sse42.rs](../../../crates/bopix-simd/src/arch/x86_sse42.rs) | `x86_64` SSE4.2 128-bit microkernels |
| [arch/x86_avx2_fma.md](./arch/x86_avx2_fma.md) | [arch/x86_avx2_fma.rs](../../../crates/bopix-simd/src/arch/x86_avx2_fma.rs) | `x86_64` AVX2+FMA 256-bit microkernels |
| [arch/x86_avx512.md](./arch/x86_avx512.md) | [arch/x86_avx512.rs](../../../crates/bopix-simd/src/arch/x86_avx512.rs) | `x86_64` AVX-512 512-bit microkernels (gated by `#[cfg(all(target_arch = "x86_64", feature = "avx512"))]`) |
| [arch/x86_f16c.md](./arch/x86_f16c.md) | [arch/x86_f16c.rs](../../../crates/bopix-simd/src/arch/x86_f16c.rs) | `x86` / `x86_64` F16C 4-lane `f32` <-> `f16` conversion microkernels with scalar NaN canonicalization |
| [arch/aarch64_neon.md](./arch/aarch64_neon.md) | [arch/aarch64_neon.rs](../../../crates/bopix-simd/src/arch/aarch64_neon.rs) | `aarch64` NEON 128-bit microkernels |
| [arch/wasm_simd128.md](./arch/wasm_simd128.md) | [arch/wasm_simd128.rs](../../../crates/bopix-simd/src/arch/wasm_simd128.rs) | `wasm32` SIMD128 128-bit microkernels (gated by `target_feature = "simd128"`) |

## Downstream Consumers

No other workspace crate currently declares `bopix-simd` in its `Cargo.toml`. Within the crate, [examples/phase3_bench.rs](../../../crates/bopix-simd/examples/phase3_bench.rs) and integration tests (`tests/float_batch_exhaustive.rs`, `tests/golden_simd.rs`, `tests/ulp_audit.rs`) exercise the public API.
