---
title: interval.rs — IEEE 1788-2015 Interval Arithmetic
crate: bopix-verified
source: crates/bopix-verified/src/interval.rs
source_sha256: 1f299c935f53
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [interval.rs](../../../crates/bopix-verified/src/interval.rs) implements IEEE 1788-2015 set-based interval arithmetic (`IntervalF64`, `ExtendedDiv`, `Decoration`, `DecoratedInterval`). Stored as `#[repr(C)]` `[lo, hi]` (16 bytes, matching `ScalarKind::IntervalF64` wire ID `200`), every basic operation produces the tightest representable outward-rounded enclosure using EFT residuals instead of rounding-mode switches, while transcendentals and higher powers widen `DD128` evaluations by explicit certified bounds.

## Inputs & Outputs

| Type / Group | Key Symbols | Complexity |
| --- | --- | --- |
| Constants | `EMPTY`, `ENTIRE`, `ZERO`, `ONE`, `PI` (1 ULP wide), `E` (1 ULP wide) | `O(1)` |
| Construction & wire | `new`, `point`, `empty`, `entire`, `from_raw_bounds`, `to_le_bytes`, `from_le_bytes` | `O(1)` |
| Queries & set ops | `lo`, `hi`, `is_empty`, `is_entire`, `is_bounded`, `is_singleton`, `contains`, `contains_zero`, `is_subset_of`, `overlaps`, `hull`, `intersect`, `bisect`, `mid`, `wid`, `rad`, `mig`, `mag` | `O(1)` |
| Arithmetic | `neg`, `abs`, `add`, `sub`, `mul`, `sqr`, `div_strict`, `div_hull`, `div_extended`, `sqrt_tight`, `sqrt_strict`, plus `core::ops::{Add, Sub, Mul, Div, Neg}` (`Div` delegates to `div_hull`) | `O(1)` |
| Powers & transcendentals | `pown`, `exp`, `log_tight`, `log_strict`, `sin`, `cos` | `O(log |exp|)` / `O(1)` bounded |
| Decoration lattice | `Decoration` (`Ill < Trv < Def < Dac < Com`, `min_decor`, `as_str`), `DecoratedInterval` (`new`, `common`, `add`, `sub`, `mul`, `div`, `sqrt`, `sqr`, `log`, `exp`) | `O(1)` |
| Extended division | `ExtendedDiv::{Empty, Single(IntervalF64), Split(IntervalF64, IntervalF64)}` | `O(1)` |

## Algorithm & Dataflow

### Directed EFT Primitives

- `add_down` / `add_up`: Execute `two_sum(a, b)`; step by `next_down_f64` when `error < 0.0` (lower) or `next_up_f64` when `error > 0.0` (upper). Finite overflow saturates to `[f64::MAX, +inf]` or `[-inf, -f64::MAX]`.
- `mul_directed`: Shares one `two_prod_exact(a, b)` call across both rounding directions. Preserves the set-based zero rule (`0 * x = 0`, even for `±inf`). If `two_prod_exact` returns `None`, underflow maps to `[0, TINY_SUBNORMAL]` or `[-TINY_SUBNORMAL, 0]`; otherwise it brackets `product` by `[next_down_f64(p), next_up_f64(p)]`.
- `divide_directed`: Computes `q = a / b`, evaluates exact residual `a - q * b` via `two_prod_exact(q, b)` and `two_sum(a, -product)`, and steps `q` only on the side proven by `(residual > 0.0) == (b > 0.0)`.
- `sqrt_bounds`: Calls `sqrt_f64_with_residual_sign` on both bounds; decrements `lower` when `lower_sign < 0` and increments `upper` when `upper_sign > 0`.

### 9 Sign-Class `IntervalF64::mul`

`sign_class` partitions non-empty intervals into `Negative` (`hi < 0`), `Zero` (`lo <= 0 <= hi`), and `Positive` (`lo > 0`). After short-circuiting `EMPTY` and `ZERO` (`[0, 0] * ENTIRE = [0, 0]`), `mul` evaluates only **2** endpoint products in 8 of the 9 classes and **4** cross products only in `Zero × Zero`:

| `self` \ `rhs` | `Positive` (`c > 0`) | `Zero` (`c <= 0 <= d`) | `Negative` (`d < 0`) |
| --- | --- | --- | --- |
| `Positive` (`a > 0`) | `[a·c↓, b·d↑]` | `[b·c↓, b·d↑]` | `[b·c↓, a·d↑]` |
| `Zero` (`a <= 0 <= b`) | `[a·d↓, b·d↑]` | `[min(a·d↓, b·c↓), max(a·c↑, b·d↑)]` | `[b·c↓, a·c↑]` |
| `Negative` (`b < 0`) | `[a·d↓, b·c↑]` | `[a·d↓, a·c↑]` | `[b·d↓, a·c↑]` |

### Division Variants

- `div_strict`: Returns `VerifiedError::DivisionByZeroInterval` if `rhs.contains_zero()`.
- `div_hull`: Returns `EMPTY` for `rhs == [0, 0]`, `ENTIRE` for any other divisor containing zero.
- `div_extended`: Splits around zero via `div_negative_side` and `div_positive_side`, returning `ExtendedDiv::Split(left, right)` with `left.hi <= 0 <= right.lo` (or merging to `Single` when rays overlap or touch `ENTIRE`).

### Certified Transcendentals & `widen_dd128_enclosure`

```mermaid
flowchart LR
    DD["DD128 Evaluation v"] --> BASE["v.to_interval_f64()"]
    ERR["(rel_err, abs_err)"] --> DELTA["delta = (abs_err + mag * rel_err) / (1 - rel_err) (rounded up)"]
    BASE --> DELTA
    DELTA --> WIDEN["[add_down(lo, -delta), add_up(hi, delta)]"]
    WIDEN --> CLAMP["Clamp domain (e.g. exp >= 0, trig in [-1, 1])"]
```

- `exp` / `log_*`: Use `DD_TRANS_REL_BOUND = 2^-90` (`0x3A50_0000_0000_0000`); `exp` adds `TINY_SUBNORMAL` when `|v.hi| < f64::MIN_POSITIVE`.
- `pown`: Handles `0` (`[1, 1]`), `1`, `2` (tight `sqr`), and `|exp| >= 3` via `DD128::pown_unsigned_bounded` (using monotonicity `[mig^n, mag^n]` for even powers and endpoints for odd powers). Negative exponents handle underflow to zero by escaping reciprocals to `±inf` or `ENTIRE`.
- `sin` / `cos`: Immediately return `[-1, 1]` for unbounded intervals, width `>= TAU`, or `|endpoint| > 1e15`. Otherwise certify both endpoints (`abs_err = 0` for `|x| <= 0.5`, else `DD_TRIG_ABS_BOUND = 2^-90`) and scan candidate interior extrema (up to 32 turns) inside a widened window `magnitude * f64::EPSILON * 8.0 + 1.0e-12`.

## Invariants & Edge Cases

- **Canonical representation:** Empty is `(NaN, NaN)`; non-empty satisfies `lo <= hi`, `lo != +inf`, `hi != -inf`, with `-0.0` normalized to `+0.0` via `normalise_bound`.
- **Exact `PartialEq`:** Two `EMPTY` intervals compare equal; non-empty intervals compare bounds directly.
- **Overflow-safe `mid`:** Computes `lo / 2.0 + hi / 2.0` and clamps to `[lo, hi]` so `[-1e308, 1e308].mid() == 0.0` and subnormal intervals cannot escape their own bounds.
- **Tight `sqr`:** Exploits `x^2 >= 0` (`[-2, 3].sqr() == [0, 9]`, not `[-6, 9]`).
- **Decoration demotion:** `DecoratedInterval::new` demotes `EMPTY` to `Trv` and caps `Com` at `Dac` for unbounded sets. `div`, `sqrt`, `sqr` (unbounded), and `log` demote to `Trv` when domain clipping or zero-crossing occurs; `exp` preserves decoration unchanged.
- **Exact float comparisons:** `clippy::float_cmp` and `clippy::should_implement_trait` are allowed intentionally.

## Connections

- **Uses [eft.md](./eft.md):** `two_sum`, `two_prod_exact`.
- **Uses [ieee_bits.md](./ieee_bits.md):** `ceil_f64`, `floor_f64`, `next_down_f64`, `next_up_f64`, `sqrt_f64_with_residual_sign`.
- **Uses [dd128.md](./dd128.md):** `DD128::{from_f64, pown_unsigned_bounded, exp, log, sin, cos, to_interval_f64}`.
- **Downstream consumer:** [scalar_ref.md](../bopix-iter/scalar_ref.md) (`RefUnary`, `RefBinary`, `RefReduce`).
