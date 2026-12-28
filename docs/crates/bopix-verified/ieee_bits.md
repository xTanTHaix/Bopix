---
title: ieee_bits.rs — Portable IEEE 754-2019 Bit-Level Primitives
crate: bopix-verified
source: crates/bopix-verified/src/ieee_bits.rs
source_sha256: 842dc1776992
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [ieee_bits.rs](../../../crates/bopix-verified/src/ieee_bits.rs) implements `#![no_std]`-compatible binary64 bit manipulation and a pure-integer restoring square root so outward-rounded interval arithmetic and `DD128` behave identically on `x86_64`, `aarch64`, `wasm32`, and Miri without relying on `std`-only float intrinsics or Rust 1.86's `f64::next_up` / `f64::next_down`.

## Inputs & Outputs

| Symbol | Visibility | Inputs | Output | Complexity |
| --- | --- | --- | --- | --- |
| `next_up_f64` | `pub const fn` | `x: f64` | Smallest `f64` strictly greater than `x` | `O(1)` |
| `next_down_f64` | `pub const fn` | `x: f64` | `-next_up_f64(-x)` | `O(1)` |
| `sqrt_f64` | `pub fn` | `x: f64` | Correctly rounded `RN(sqrt(x))` | `O(1)` (54 iterations max) |
| `sqrt_f64_with_residual_sign` | `pub(crate) fn` | `x: f64` | `(r, sign)` with `sign in {-1, 0, 1}` matching `sign(x - r^2)` | `O(1)` |
| `isqrt_u128` | private `const fn` | `n: u128` (`< 2^108`) | `(floor(sqrt(n)), remainder == 0)` | `O(1)` |
| `pow2` | `pub(crate) fn` | `k: i32` | Exact `2^k` for `-1022 <= k <= 1023`, `0.0` below, `+inf` above | `O(1)` |
| `scale_pow2_checked` | `pub(crate) fn` | `x: f64`, `k: i32` | `Option<f64>` rejecting non-finite or subnormal results | `O(|k| / 1000)` |
| `scalb` | `pub(crate) fn` | `x: f64`, `k: i32` | `x * 2^k` permitting gradual underflow/overflow | `O(|k| / 1022)` |
| `split_exp` | `pub(crate) fn` | `x: f64` (finite, nonzero) | `(mantissa, exponent)` with `|mantissa| in [1, 2)` | `O(1)` |
| `truncate_f64`, `round_nearest_f64`, `floor_f64`, `ceil_f64` | `pub(crate) fn` | `x: f64` | Integer-rounded `f64` without `std` libm | `O(1)` |

## Algorithm & Dataflow

### `next_up_f64` / `next_down_f64`

IEEE 754 binary64 bit patterns are monotonic in sign-magnitude order. `next_up_f64` handles `abs >= INF_BITS` explicitly (`-inf -> -f64::MAX`, `+inf -> +inf`, `NaN -> bits | QUIET_NAN_BIT`), normalizes `-0.0` to `0u64`, and applies `wrapping_add(1)` for non-negative values or `wrapping_add(u64::MAX)` (decrement) for negative values. `next_down_f64` delegates to `-next_up_f64(-x)` because IEEE negation is bit-exact across all classes.

### Restoring Integer Square Root (`sqrt_f64_with_residual_sign`)

```mermaid
flowchart TD
    IN["Input x: f64"] --> SPEC{"x == ±0, x < 0, inf, or NaN?"}
    SPEC -- "yes" --> RET_SPEC["Return (±0,0), (NaN,0), or (x,0)"]
    SPEC -- "no" --> DEC["Decode/normalize significand a & unbiased exponent e"]
    DEC --> EVEN{"e & 1 != 0?"}
    EVEN -- "yes" --> SHIFT["scaled = a << 1; e -= 1"]
    EVEN -- "no" --> KEEP["scaled = a"]
    SHIFT --> ISQRT["isqrt_u128(scaled << 54) -> (root54, exact)"]
    KEEP --> ISQRT
    ISQRT --> RNE["Round 54-bit root to 53 bits (round-half-to-even + sticky)"]
    RNE --> SIGN["residual_sign: -1 if incremented, 0 if exact, +1 otherwise"]
    SIGN --> PACK["Normalize carry (1<<53), pack biased exponent = e/2 + 26 + 1023"]
```

Because `scaled < 2^54`, `scaled << 54 < 2^108` fits cleanly in `u128`, and `isqrt_u128` extracts two-bit digits starting from `1u128 << 106` with zero division instructions. Returning the exact `residual_sign` lets `IntervalF64::sqrt_bounds` determine outward rounding even when `r^2` underflows into the subnormal range where `two_prod_exact` declines to certify.

## Invariants & Edge Cases

- **NaN quieting:** `next_up_f64` sets `QUIET_NAN_BIT` (`0x0008_0000_0000_0000`) for any signaling or quiet NaN payload, matching IEEE 754-2019 §5.3.1 / §6.2.
- **Signed zeros:** Both `-0.0` and `+0.0` step up to `2^-1074` (`f64::from_bits(1)`) and down to `-2^-1074`. `sqrt_f64(-0.0)` preserves `-0.0`.
- **Subnormal roots:** `sqrt(2^-1074) = 2^-537`, which is strictly normal; packed exponent values from `sqrt_f64_with_residual_sign` never underflow to subnormal.
- **Checked vs. unchecked power-of-two scaling:** `scale_pow2_checked` rejects subnormal intermediate or final results (`!value.is_normal()`) so EFT residuals cannot be silently rounded away. `scalb` permits subnormal underflow and saturation for final values.
- **Round-to-nearest trick:** `round_nearest_f64` adds and subtracts `MAGIC = 2^52` (`4_503_599_627_370_496.0`) for `|x| < 2^52` to perform ties-to-even rounding using pure IEEE arithmetic.
- **Module-level cast allowance:** `cast_precision_loss`, `cast_possible_truncation`, `cast_sign_loss`, and `cast_possible_wrap` are allowed strictly because every conversion operates on range-checked IEEE 754 bit fields.

## Connections

- **Used by [eft.md](./eft.md):** `scale_pow2_checked`, `split_exp`, `sqrt_f64`.
- **Used by [dd128.md](./dd128.md):** `next_down_f64`, `next_up_f64`, `round_nearest_f64`, `scalb`, `scale_pow2_checked`, `split_exp`, `sqrt_f64`.
- **Used by [interval.md](./interval.md):** `ceil_f64`, `floor_f64`, `next_down_f64`, `next_up_f64`, `sqrt_f64_with_residual_sign`.
- **Re-exported by [lib.md](./lib.md):** `next_down_f64`, `next_up_f64`, `sqrt_f64`.
