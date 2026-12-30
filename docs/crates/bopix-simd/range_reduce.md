---
title: "crates/bopix-simd/src/range_reduce.rs"
crate: bopix-simd
source: crates/bopix-simd/src/range_reduce.rs
source_sha256: 9206467830de
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Implements two-tier trigonometric argument reduction (`x = k * (π/2) + r`, `r ∈ [-π/4, π/4]`, quadrant `k & 3`) with zero heap allocation and no `std` math dependencies: a 3-limb exact Cody-Waite fast path for small/medium arguments and an integer-only 1216-bit Payne-Hanek reducer up to `f64::MAX` (`BUG-RS-012`, `N24`).

## Inputs & Outputs

- `pub struct Reduced` (`Copy, Clone, Debug, PartialEq`):
  - `pub r: f64` — reduced argument in `[-π/4, π/4]` (or `NaN` for `±inf`/`NaN` inputs).
  - `pub quadrant: u32` — quadrant index `k & 3`.
  - `pub sign: i32` — sign of the original input (`+1` or `-1`, preserving `-0.0`).
- `pub fn reduce_cody_waite_f64(x: f64) -> (f64, i64)`: Tier-1 3-part Cody-Waite reduction returning `(r, k)`.
- `pub fn reduce_cody_waite_f32(x: f32) -> (f32, i32)`: Tier-1 `f32` analogue returning `(r, k)`.
- `pub fn reduce_payne_hanek_f64(x: f64) -> Reduced`: Tier-2 integer-only 1216-bit Payne-Hanek reduction handling `±0.0`, subnormals, `±inf`, `NaN`, and finite values up to `f64::MAX`.
- `pub fn reduce_f64(x: f64) -> Reduced`: dispatches `|x| <= 823_543.0` (`2^19 * π/2`) to Cody-Waite and larger finite values to Payne-Hanek.
- `pub fn reduce_f32(x: f32) -> (f32, i32)`: dispatches `|x| <= 3_211.0` (`2^11 * π/2`) to `f32` Cody-Waite and larger values through `reduce_f64(f64::from(|x|))`.

## Algorithm & Dataflow

- **Tier 1 (Cody-Waite):** Computes `k = round(x * FRAC_2_PI)` without `std::round` (`(kd + 0.5) as i64/i32` for non-negative, `(kd - 0.5)` for negative), then subtracts `((x - k * HI) - k * MID) - k * LOW` using the `π/2` limbs from [coeffs.md](./coeffs.md). Because `PI_OVER_2_HI` and `PI_OVER_2_MID` carry `>= 20` trailing zero mantissa bits (`>= 12` for `f32`), the first two products are exact inside the tier threshold.
- **Tier 2 (Payne-Hanek):**
  1. Preserves `sign` (including `-0.0`), returns `r = NaN` for `±inf`/`NaN`, and fast-returns `{ r: |x|, quadrant: 0, sign }` when `|x| <= FRAC_PI_4` (handling `±0.0` and all subnormals without normal-bit decomposition).
  2. Decomposes normal `|x| = n * 2^e` (`n ∈ [2^52, 2^53)`, `e = raw_exp - 1023 - 52`).
  3. Extracts a 192-bit window `[g0, g1, g2]` from `INV_TWO_OVER_PI` at stream bit offset `s = e - 2` (`phi_window`, zero-padding outside the table).
  4. Multiplies the window by `n` with `u128` carries (`mul_window_by_significand`) into a 256-bit little-endian product `p`.
  5. Reads `quadrant_base = (p[2] >> 62) & 0x3` and the 128-bit fraction from product bits `62..189`.
  6. `frac_to_signed_half_turn(frac)` maps `frac / 2^128` into `f ∈ [-0.5, 0.5)` and `bump ∈ {0, 1}` using `u128::wrapping_neg` before casting to `f64` (preventing catastrophic cancellation near `2^128`) and folding rounded `0.5` back to `-0.5` with `bump + 1`.
  7. Scales `r = (f * PI_OVER_2_HI) + ((f * PI_OVER_2_MID) + (f * PI_OVER_2_LOW))` and returns `quadrant = (quadrant_base + bump) & 3`.
- **Complexity:** O(1) time (fixed 3-limb multiplication and shifts) and O(1) stack space; zero allocation.

```mermaid
flowchart LR
    in_x["x: f64 / f32"]
    spec{"NaN or ±inf?"}
    nan["Reduced(r=NaN, q=0, sign)"]
    lim{"|x| <= CODY_WAITE_LIMIT?"}
    cw["Tier 1: 3-limb Cody-Waite"]
    ph["Tier 2: 1216-bit Payne-Hanek (192x53 u128 mul)"]
    out["Reduced(r in [-π/4, π/4], quadrant, sign)"]

    in_x --> spec
    spec -- "yes" --> nan
    spec -- "no" --> lim
    lim -- "yes" --> cw --> out
    lim -- "no" --> ph --> out
```

## Invariants & Edge Cases

- **No subnormal UB/mis-scaling:** `reduce_payne_hanek_f64` checks `ax <= FRAC_PI_4` before inserting the implicit leading mantissa bit `1u64 << 52`, covering `±0.0` and all subnormals directly.
- **Rounding edge near `0.5`:** `frac = (1u128 << 127) - 1` rounds up to `0.5` in `f64`; `frac_to_signed_half_turn` explicitly checks `if f >= 0.5` to shift `f -= 1.0` and increment `bump`.
- **Cancellation near `1.0`:** Subtracting from `2^128` via `frac.wrapping_neg()` in `u128` keeps full significand precision down to `-2^-128` (`u128::MAX`).
- **Negative zero sign:** Both `reduce_f64` and `reduce_payne_hanek_f64` preserve `sign = -1` for `-0.0`.
- **`f32` huge arguments:** For `|x| > 3_211.0`, `reduce_f32` widens `|x|` losslessly to `f64` and delegates to `reduce_f64`, returning `(reduced.r as f32, reduced.quadrant as i32)`.
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).
- **Unit tests (5):** `cody_waite_reduces_basic_quadrants`, `payne_hanek_matches_expected_remainder_for_large_values`, `reduce_f32_large_arg_uses_f64_tier`, `payne_hanek_frac_rounding_and_cancellation`, and `payne_hanek_guards_special_inputs`.

## Connections

- Source: [range_reduce.rs](../../../crates/bopix-simd/src/range_reduce.rs)
- Calls / uses: `crate::coeffs::{INV_TWO_OVER_PI, PI_OVER_2_F32_HI, PI_OVER_2_F32_LOW, PI_OVER_2_F32_MID, PI_OVER_2_HI, PI_OVER_2_LOW, PI_OVER_2_MID}` ([coeffs.md](./coeffs.md))
- Used by: [transcendental.md](./transcendental.md) (`reduce_f64`, and re-exports `reduce_f32 as reduce_trig_f32`, `reduce_f64 as reduce_trig_f64`)
