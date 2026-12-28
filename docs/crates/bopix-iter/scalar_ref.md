---
title: scalar_ref.rs — Golden-Truth Scalar Reference Kernels
crate: bopix-iter
source: crates/bopix-iter/src/scalar_ref.rs
source_sha256: fddb0e43ecbd
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [scalar_ref.rs](../../../crates/bopix-iter/src/scalar_ref.rs) implements pure-safe, element-at-a-time golden-truth kernels (`RefUnary`, `RefBinary`, `RefReduce`) with strict IEEE 754-2019 semantics across `Float32`, `Float64`, `Int32`, `Int64`, `IntervalF64`, and `DoubleDouble128`. It defines the deterministic 8-canonical-lane pairwise reduction tree (`CANON_LANES = 8`, `REDUCE_BASE_ELEMS = 128`), a specialized `accumulate_contig_prefix` override, strict IEEE helper shims, and reference `matmul` / N-D `conv` routines.

## Inputs & Outputs

| Symbol | Kind | Supported DTypes | Complexity |
| --- | --- | --- | --- |
| `ieee_div_f64`, `ieee_mul_f64`, `ieee_sub_f64` | `pub fn` | `f64` (`N05` / `N06` strict wrappers) | `O(1)` |
| `RefUnary` (`Neg`, `Abs`, `Sqrt`) | `pub enum` (`impl UnaryKernel`) | `f32`, `f64`, `i32`, `i64`, `IntervalF64`, `DD128` | `O(len)` |
| `RefBinary` (`Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`) | `pub enum` (`impl BinaryKernel`) | Same 6 kinds (uses `promote_dtypes`) | `O(len)` |
| `RefReduce` (`Add`, `Mul`, `Min`, `Max`) | `pub enum` (`impl ReduceKernel`) | Same 6 kinds (identity: `Add -> 0`, `Mul -> 1`, `Min`/`Max -> None`) | `O(len)` |
| `matmul_ref_f64` | `pub fn` | 2-D `Float64` (`i-k-j` loop) | `O(M * K * N)` |
| `matmul_ref_dd128` | `pub fn` | 2-D `Float64` / `DoubleDouble128` -> `DoubleDouble128` | `O(M * K * N)` |
| `conv_nd_ref_f64` | `pub fn` | Matching-rank `Float64` + `PadMode` | `O(numel(in) * numel(k))` |
| `normalize_reduce_axes`, `encode_scalar_native_stack`, `alloc_contiguous_array` | `pub(crate) fn` | Shared helpers used by [ufunc.md](./ufunc.md) | `O(ndim log ndim)` / `O(1)` / `O(bytes)` |

## Algorithm & Dataflow

### 8 Canonical Reduction Lanes (`reduce_tree_typed` / `reduce_tree_interval`)

`RefReduce::reduce_pairwise_contig` runs a fixed midpoint-split pairwise tree with `REDUCE_BASE_ELEMS = 128` and `CANON_LANES = 8` (matching Phase 3 `bopix-simd` §5.3):

```mermaid
flowchart TD
    IN["Contiguous slice of length len"] --> C1{"len == 1?"}
    C1 -- "yes" --> R1["Return elem[0]"]
    C1 -- "no" --> C2{"len <= 8 (CANON_LANES)?"}
    C2 -- "yes" --> R2["Sequential fold 0..len"]
    C2 -- "no" --> C3{"len <= 128 (REDUCE_BASE_ELEMS)?"}
    C3 -- "yes" --> L8["8 lanes: acc[idx & 7] = f(acc[idx & 7], elem[idx])\nPairwise merge:\nt0 = f(f(a0,a4), f(a1,a5))\nt1 = f(f(a2,a6), f(a3,a7))\nresult = f(t0, t1)"]
    C3 -- "no" --> SPLIT["mid = len / 2\nleft = tree(src[..mid])\nright = tree(src[mid..])\nresult = f(left, right)"]
```

This fixed topology makes floating-point rounding deterministic across threads and ISAs while keeping uniform-magnitude summation accurate. If `init` is provided, it is combined with the tree result as `f(init, tree)`.

### `accumulate_contig_prefix` Override

`RefReduce::accumulate_contig_prefix` overrides the trait default with typed monomorphized loops (`scan_prefix_typed` for `f32`, `f64`, `i32`, `i64`, `DD128`, plus a dedicated `IntervalF64` loop). It eliminates per-element dynamic dispatch and `ElemBuf` copying on the [ufunc.md](./ufunc.md) contiguous fiber fast path.

### Reference `matmul` & `conv`

- `matmul_ref_f64` and `matmul_ref_dd128` iterate in `i-k-j` order for cache-friendly row sweeps. `matmul_ref_dd128` accumulates products in `DD128` (~106 bits) and emits native-endian `DoubleDouble128` bytes.
- `conv_nd_ref_f64` computes asymmetric kernel radii `before = (extent - 1) / 2`, `after = extent - 1 - before`, calls `input.pad(&radii, mode)`, and evaluates direct dot products in row-major kernel order.

## Invariants & Edge Cases

- **No double-rounding for `f32::sqrt`:** `unary_f32_sqrt` computes `sqrt_f64(f64::from(value)) as f32`; because `24 + 24 + 2 <= 53`, the `f64 -> f32` round-to-nearest-even conversion is exact without double-rounding.
- **Integer division & wrapping:** `i32` / `i64` arithmetic uses wrapping ops (`wrapping_add`, `wrapping_sub`, `wrapping_mul`, `wrapping_neg`, `wrapping_abs`), and `div_i32` / `div_i64` return `0` on divisor `0` (`a.wrapping_div(b)` otherwise). Integer `sqrt` uses restoring `isqrt_u64`, returning `0` for negative inputs.
- **IEEE 754-2019 `min`/`max`:** `min_f32`, `max_f32`, `min_f64`, `max_f64` propagate non-NaN operands over NaN and handle signed zeros (`min(-0.0, +0.0) == -0.0`, `max(-0.0, +0.0) == +0.0`).
- **Interval semantics:** `RefBinary::Div` uses `IntervalF64::div_hull`; `RefUnary::Sqrt` uses `IntervalF64::sqrt_tight`; `Min`/`Max` propagate `EMPTY` and take endpoint-wise extrema.
- **Total ordering for `DD128`:** `dd128_binary_op` uses `DD128::partial_cmp_total` for `Min`/`Max`.
- **Empty reductions:** `reduce_pairwise_contig` returns `init` if supplied, else `identity(dtype)`, else `IterError::NoReductionIdentity`.
- **Element size cap:** All slice helpers enforce `0 < item_size <= 16`.
- **Zero-extent kernels:** `conv_nd_ref_f64` rejects any kernel extent of `0` with `ArrayError::InvalidShape`.

## Connections

- **Uses [bopix-verified](../bopix-verified/README.md):** `DD128` ([dd128.md](../bopix-verified/dd128.md)), `IntervalF64` ([interval.md](../bopix-verified/interval.md)), `sqrt_f64` ([ieee_bits.md](../bopix-verified/ieee_bits.md)).
- **Implements traits from [ufunc.md](./ufunc.md):** `UnaryKernel`, `BinaryKernel`, `ReduceKernel`.
- **Uses [util.md](./util.md):** `element_strides`, `get_array`, `normalize_axis`, `put_bytes`, `shape_error`, `visit_coords`, `advance_coords`.
- **Re-exported by [lib.md](./lib.md):** `RefUnary`, `RefBinary`, `RefReduce`, `ieee_*_f64`, `matmul_ref_f64`, `matmul_ref_dd128`, `conv_nd_ref_f64`.
