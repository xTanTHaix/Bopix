---
title: eft.rs — Error-Free Transformations & Fast-Math Canary
crate: bopix-verified
source: crates/bopix-verified/src/eft.rs
source_sha256: 9a2143659497
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [eft.rs](../../../crates/bopix-verified/src/eft.rs) provides Knuth, Dekker, and Shewchuk Error-Free Transformations (EFT) that recover exact IEEE 754 binary64 rounding residuals as `(head, tail)` pairs without FMA or rounding-mode switching. It includes the unscaled `two_prod_unscaled` fast path inside the normal Dekker box `[2^-459, 2^490]` and the runtime `verify_eft_canary` guard against fast-math compilation.

## Inputs & Outputs

| Symbol | Visibility | Signature / Value | Contract | Complexity |
| --- | --- | --- | --- | --- |
| `VELTKAMP_SPLITTER` | `pub const f64` | `134_217_729.0` (`2^27 + 1`) | Splits a 53-bit significand into 26/27-bit halves | `O(1)` |
| `two_sum` | `pub const fn` | `(a: f64, b: f64) -> (f64, f64)` | Knuth 6-op EFT: `s + e == a + b` exact (no ordering needed) | `O(1)` |
| `quick_two_sum` | `pub const fn` | `(a: f64, b: f64) -> (f64, f64)` | Fast 3-op EFT requiring `|a| >= |b|` | `O(1)` |
| `veltkamp_split` | `pub const fn` | `(a: f64) -> (f64, f64)` | Splits `|a| < 2^996` into exact `(hi, lo)` | `O(1)` |
| `two_prod_unscaled` | `pub(crate) const fn` | `(a: f64, b: f64) -> (f64, f64)` | Unscaled Dekker product for pre-bounded finite operands | `O(1)` |
| `two_prod_exact` | `pub fn` | `(a: f64, b: f64) -> Option<(f64, f64)>` | Total exact product across finite binary64; `None` if uncertifiable | `O(1)` |
| `exact_sum_sign` | `pub(crate) fn` | `(terms: &[f64]) -> i32` | Exact sign `{-1, 0, +1}` via Shewchuk expansion (16-slot stack, heap spill) | `O(n^2)` worst case |
| `sqrt_residual` | `pub fn` | `(x: f64, r: f64) -> Option<f64>` | Exact-sign residual of `x - r^2` | `O(1)` |
| `verify_eft_canary` | `pub fn` | `() -> Result<(), VerifiedError>` | Proves strict IEEE 754 codegen via 8 identity checks | `O(1)` |

## Algorithm & Dataflow

### Fast-Path vs. Scaled `two_prod_exact`

`two_prod_unscaled` computes `p = a * b`, splits both operands via `veltkamp_split`, and recovers the exact residual as `((hi_a * hi_b - p) + hi_a * lo_b + lo_a * hi_b) + lo_a * lo_b`.

To guarantee bit-identical output without exponent extraction or rescaling on normal inputs, `two_prod_exact` checks whether both `|a|` and `|b|` lie within the box `[TWO_POW_NEG_459, TWO_POW_490]` (`[2^-459, 2^490]`):

- **Lower bound (`2^-459`):** The lowest representable residual bit sits at exponent `-459 + (-459) - 104 = -1022` (`f64::MIN_POSITIVE`), so every nonzero residual is guaranteed strictly normal.
- **Upper bound (`2^490`):** Safely below both the Veltkamp split overflow threshold (`2^995`) and the product overflow limit (`sqrt(f64::MAX) ≈ 2^512`), preventing overflow in any Dekker cross term.

```mermaid
flowchart TD
    IN["two_prod_exact(a, b)"] --> BOX{"|a|, |b| in [2^-459, 2^490]?"}
    BOX -- "yes" --> FAST["two_prod_unscaled(a, b) -> Some((p, e))"]
    BOX -- "no (cold)" --> SCALED["two_prod_scaled(a, b)"]
    SCALED --> FIN{"a, b, a*b finite?"}
    FIN -- "no" --> NONE["None"]
    FIN -- "yes" --> ZERO{"a == 0 or b == 0?"}
    ZERO -- "yes" --> ZRET["Some((p, p * 0.0))"]
    ZERO -- "no" --> SPLIT["split_exp + veltkamp_split + scale_pow2_checked"]
    SPLIT --> MATCH{"restored.to_bits() == product.to_bits()?"}
    MATCH -- "yes" --> SRET["Some((product, residual))"]
    MATCH -- "no" --> NONE
```

### Shewchuk Expansion (`exact_sum_sign`)

`exact_sum_sign` accumulates finite terms into a non-overlapping expansion using `two_sum`. A 16-slot stack buffer handles internal callers (typically 3–4 terms) with zero allocation; longer expansions spill seamlessly to a heap `Vec<f64>`. The sign of the highest-index nonzero component equals the exact mathematical sign of the sum.

### `sqrt_residual`

Computes `(product, product_error) = two_prod_exact(r, r)?`, determines the exact sign via `exact_sum_sign(&[x, -product, -product_error])`, and computes the rounded residual `(head - product_error) + tail`. If cancellation collapses the rounded residual to `0.0` (or flips its sign) while `sign != 0`, it substitutes `±f64::from_bits(1)` to preserve the certified sign.

### `verify_eft_canary` Checks

1. `decimal_rounding`: `(0.1 + 0.2).to_bits() == 0x3FD3_3333_3333_3334`.
2. `reciprocal_rounding`: `(1.0 / 3.0).to_bits() == 0x3FD5_5555_5555_5555`.
3. `reassociation`: `(1.0e16 + 1.0) + 1.0 != 1.0e16 + (1.0 + 1.0)`.
4. `two_sum_tiny_addend`: `two_sum(1.0, 2^-53) == (1.0, 2^-53)`.
5. `two_sum_wide_addend`: `two_sum(1.0e20, 1.0) == (1.0e20, 1.0)`.
6. `two_prod_head` / `two_prod_tail` / `two_prod_unavailable`: `two_prod_exact(1 + 2^-52, 1 + 2^-52) == Some((1 + 2^-51, 2^-104))`.
7. `veltkamp_reconstruct`: `hi + lo == 1 + 2^-52` and `lo != 0.0`.
8. `sqrt_rounding`: `sqrt_f64(2.25) == 1.5` and `sqrt_f64(2.0).to_bits() == 0x3FF6_A09E_667F_3BCD`.

## Invariants & Edge Cases

- `two_sum` overflows produce meaningless tails when `a + b` becomes `±inf`; callers (`IntervalF64::add_down`, `DD128::add`) check finiteness before consuming the residual.
- `two_prod_unscaled` is `pub(crate)` and requires callers to enforce its magnitude preconditions (`DD128::mul_core`, `DD128::mul_f64`, `DD128::div_f64`, and `DD128::mul_bounded` pre-scale operands with `split_pair` / `split_exp`).
- `two_prod_scaled` returns `None` if `restored.to_bits() != product.to_bits()` (meaning the scaling window straddled an underflow boundary) or if `scale_pow2_checked` detects a subnormal residual.
- `clippy::float_cmp` is intentionally allowed because EFT identities assert bit-exact equality.

## Connections

- **Uses [ieee_bits.md](./ieee_bits.md):** `scale_pow2_checked`, `split_exp`, `sqrt_f64`.
- **Used by [dd128.md](./dd128.md):** `quick_two_sum`, `two_sum`, `two_prod_unscaled`, `two_prod_exact`.
- **Used by [interval.md](./interval.md):** `two_sum`, `two_prod_exact`.
- **Error type:** `bopix_error::VerifiedError::EftInvariantViolated`.
