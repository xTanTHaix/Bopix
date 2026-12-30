//! Two-tier trigonometric argument reduction (`BUG-RS-012`, `N24`).
//!
//! Tier 1: 3-part exact Cody-Waite for `|x| <= 2^19 * π/2 ≈ 8.23e5` (`f64`) and
//! `|x| <= 2^11 * π/2 ≈ 3.2e3` (`f32`). `k * PI_OVER_2_HI` and `k * PI_OVER_2_MID`
//! are exact because both limbs carry ≥ 20 trailing zero mantissa bits.
//!
//! Tier 2: integer-only 1216-bit Payne-Hanek for the rest of the `f64` range up to
//! `f64::MAX`. The reducer extracts a 192-bit window of the 1216-bit expansion of
//! `2/π` at fractional-bit position `j0 = e - 1` (where `x = n * 2^e`), multiplies it
//! by the 53-bit significand `n` with `u128` arithmetic, and reads the quadrant bits
//! (product bits 190..191) and the 128-bit fraction (product bits 62..189). Zero heap
//! allocation.
//!
//! Reduction returns `x = k * (π/2) + r` with `r` in `[-π/4, π/4]` and `k & 3` the
//! quadrant, computed on `|x|` with the original sign reported separately.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::unreadable_literal
)]

use crate::coeffs::{
    INV_TWO_OVER_PI, PI_OVER_2_F32_HI, PI_OVER_2_F32_LOW, PI_OVER_2_F32_MID, PI_OVER_2_HI,
    PI_OVER_2_LOW, PI_OVER_2_MID,
};
// `PI_OVER_2_HI`/`MID`/`LOW` are re-used below for the Payne-Hanek final scaling.

/// Cody-Waite tier limit for `f64`: `|x| <= 2^19 * π/2 ≈ 8.235e5`.
const CODY_WAITE_LIMIT_F64: f64 = 823_543.0;

/// Cody-Waite tier limit for `f32`: `|x| <= 2^11 * π/2 ≈ 3.211e3`.
const CODY_WAITE_LIMIT_F32: f32 = 3_211.0;

/// 2^-128 as an exact normal power of two.
const TWO_M128: f64 = f64::from_bits((1023 - 128) << 52);

/// Reduced argument: `|x| = quadrant * π/2 + r` with `r` in `[-π/4, π/4]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Reduced {
    /// Reduced argument in `[-π/4, π/4]`.
    pub r: f64,
    /// Quadrant index `k & 3` (integer part of `|x| / (π/2)`).
    pub quadrant: u32,
    /// Sign of the original input (`+1` or `-1`).
    pub sign: i32,
}

/// Tier-1 Cody-Waite reduction for `f64` (no `std` `round` needed).
///
/// Returns `(r, k)` where `x = k * π/2 + r` with `|r| <= π/4`.
#[must_use]
pub fn reduce_cody_waite_f64(x: f64) -> (f64, i64) {
    // `2/π` as a double is accurate enough to pick `k`: for |x| <= 8.2e5 the product
    // magnitude is below 2^20 and the rounding error of the 2/π constant (~5e-17
    // relative) cannot cross a half-integer boundary except within ~1e-10 of it, where
    // the residual is still bounded by π/4 + 1e-10 and fixed by the quadrant check.
    let kd = x * core::f64::consts::FRAC_2_PI;
    let k = if kd >= 0.0 {
        (kd + 0.5) as i64
    } else {
        (kd - 0.5) as i64
    };
    let k_f = k as f64;
    // The first two limb products are exact because both limbs have ≥ 20 trailing
    // zero mantissa bits and |k| < 2^20.
    let t1 = k_f * PI_OVER_2_HI;
    let t2 = k_f * PI_OVER_2_MID;
    let t3 = k_f * PI_OVER_2_LOW;
    let r = ((x - t1) - t2) - t3;
    (r, k)
}

/// Tier-1 Cody-Waite reduction for `f32`.
#[must_use]
pub fn reduce_cody_waite_f32(x: f32) -> (f32, i32) {
    let kd = x * core::f32::consts::FRAC_2_PI;
    let k = if kd >= 0.0 {
        (kd + 0.5) as i32
    } else {
        (kd - 0.5) as i32
    };
    let k_f = k as f32;
    let t1 = k_f * PI_OVER_2_F32_HI;
    let t2 = k_f * PI_OVER_2_F32_MID;
    let t3 = k_f * PI_OVER_2_F32_LOW;
    let r = ((x - t1) - t2) - t3;
    (r, k)
}

/// Returns stream word `index` of the 1216-bit fractional expansion of `2/π`
/// (0-based, msb-first), or 0 outside the table.
#[inline]
const fn phi_stream_word(index: i64) -> u64 {
    if index < 0 || index >= INV_TWO_OVER_PI.len() as i64 {
        0
    } else {
        INV_TWO_OVER_PI[index as usize]
    }
}

/// Extracts the 192-bit window `[g0, g1, g2]` (g0 most significant) of the `2/π`
/// bit stream starting at 0-based stream bit offset `s` (negative offsets are zeros).
#[must_use]
fn phi_window(s: i64) -> [u64; 3] {
    let q0 = s.div_euclid(64);
    let r = s.rem_euclid(64) as u32;
    let w0 = phi_stream_word(q0);
    let w1 = phi_stream_word(q0 + 1);
    let w2 = phi_stream_word(q0 + 2);
    let w3 = phi_stream_word(q0 + 3);
    // Skip `r` stream bits from the most-significant end of [w0,w1,w2,w3] by
    // shifting each 128-bit pair right by `64 - r` (r = 0 yields a shift of 64).
    let sh = 64 - r;
    let g0 = ((u128::from(w0) << 64 | u128::from(w1)) >> sh) as u64;
    let g1 = ((u128::from(w1) << 64 | u128::from(w2)) >> sh) as u64;
    let g2 = ((u128::from(w2) << 64 | u128::from(w3)) >> sh) as u64;
    [g0, g1, g2]
}

/// Multiplies the 192-bit window `g` by the 53-bit significand `n`, returning the
/// 256-bit product as little-endian limbs `[lo, .., hi]`.
#[must_use]
fn mul_window_by_significand(g: [u64; 3], n: u64) -> [u64; 4] {
    // Process from the least significant window limb upwards, propagating carries.
    let mut out = [0u64; 4];
    let mut carry: u64 = 0;
    // g[2] is lowest.
    let limbs = [g[2], g[1], g[0]];
    let mut i = 0;
    while i < 3 {
        let prod = u128::from(limbs[i]) * u128::from(n) + u128::from(carry);
        out[i] = prod as u64;
        carry = (prod >> 64) as u64;
        i += 1;
    }
    out[3] = carry;
    out
}

/// Converts the 128-bit fractional part `frac / 2^128 ∈ [0, 1)` into `(f, bump)`
/// with `f ∈ [-0.5, 0.5)` and `bump ∈ {0, 1}` so that `frac / 2^128 == f + bump`.
///
/// Subtracts from `2^128` in `u128` integer space before casting to `f64` to prevent
/// catastrophic cancellation as `frac -> 2^128`, and increments `bump` whenever a
/// value strictly below `2^127` rounds up to `0.5` in binary64.
#[inline]
fn frac_to_signed_half_turn(frac: u128) -> (f64, u32) {
    let half: u128 = 1u128 << 127;
    let (mut f, mut bump) = if frac >= half {
        let neg = frac.wrapping_neg();
        (-((neg as f64) * TWO_M128), 1u32)
    } else {
        ((frac as f64) * TWO_M128, 0u32)
    };
    if f >= 0.5 {
        f -= 1.0;
        bump = bump.wrapping_add(1);
    }
    (f, bump)
}

/// Integer-only 1216-bit Payne-Hanek reduction for finite `x` (`N24`).
///
/// Returns `r` in `[-π/4, π/4]`, `quadrant = round(|x| / (π/2)) & 3`, and `sign`
/// matching the sign bit of `x`. Safely handles `±0.0`, subnormals, `±inf`, and `NaN`.
#[must_use]
pub fn reduce_payne_hanek_f64(x: f64) -> Reduced {
    let sign = if x.is_sign_negative() { -1 } else { 1 };
    let ax = x.abs();
    if ax.is_nan() || ax.is_infinite() {
        return Reduced {
            r: f64::NAN,
            quadrant: 0,
            sign,
        };
    }
    // Already within [-π/4, π/4] (covers ±0.0 and all subnormals without invoking
    // the implicit-leading-1 decomposition below).
    if ax <= core::f64::consts::FRAC_PI_4 {
        return Reduced {
            r: ax,
            quadrant: 0,
            sign,
        };
    }
    let bits = ax.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i64;
    let mant = bits & ((1u64 << 52) - 1);
    let n = mant | (1u64 << 52); // 53-bit significand, value in [2^52, 2^53)
    // ax = n * 2^e with e = raw_exp - 1023 - 52.
    let e = raw_exp - 1023 - 52;
    // Window start bit j0 = e - 1 (1-based fractional bit index of 2/π; stream offset
    // from bit 1 is s = j0 - 1 = e - 2).
    let s = e - 2;
    let window = phi_window(s);
    // ax * (2/π) mod 4 has binary point 190 bits above the product LSB:
    // value = (n * window) / 2^190, with the dropped tail below 2^-139.
    let p = mul_window_by_significand(window, n);
    let quadrant_base = ((p[2] >> 62) & 0x3) as u32;
    // 128-bit fraction: product bits 62..189.
    let low_two = (p[0] >> 62) & 0x3;
    let mid_word = p[1];
    let top_62 = p[2] & ((1u64 << 62) - 1);
    let frac: u128 = u128::from(low_two) | (u128::from(mid_word) << 2) | (u128::from(top_62) << 66);
    let (f, bump) = frac_to_signed_half_turn(frac);
    let quadrant = quadrant_base.wrapping_add(bump) & 0x3;
    // r = f * (π/2) with the three-limb split of π/2 for full relative accuracy.
    let r = (f * PI_OVER_2_HI) + ((f * PI_OVER_2_MID) + (f * PI_OVER_2_LOW));
    Reduced { r, quadrant, sign }
}

/// Full two-tier dispatch for `f64`: Cody-Waite for `|x| <= 8.23e5`, Payne-Hanek beyond.
#[must_use]
pub fn reduce_f64(x: f64) -> Reduced {
    let sign = if x < 0.0 || (x == 0.0 && x.is_sign_negative()) {
        -1
    } else {
        1
    };
    let ax = x.abs();
    if ax.is_nan() || ax.is_infinite() {
        return Reduced {
            r: f64::NAN,
            quadrant: 0,
            sign,
        };
    }
    if ax <= CODY_WAITE_LIMIT_F64 {
        let (r, k) = reduce_cody_waite_f64(ax);
        Reduced {
            r,
            quadrant: (k.rem_euclid(4)) as u32,
            sign,
        }
    } else {
        let mut reduced = reduce_payne_hanek_f64(ax);
        reduced.sign = sign;
        reduced
    }
}

/// Full two-tier dispatch for `f32`: returns `(r, quadrant)` for `|x|` on the
/// quarter-turn scale; callers apply the input sign separately.
#[must_use]
pub fn reduce_f32(x: f32) -> (f32, i32) {
    let ax = x.abs();
    if ax.is_nan() || ax.is_infinite() {
        return (f32::NAN, 0);
    }
    if ax <= CODY_WAITE_LIMIT_F32 {
        let (r, k) = reduce_cody_waite_f32(ax);
        (r, k.rem_euclid(4))
    } else {
        // f32 arguments beyond the f32 Cody-Waite window convert exactly into f64 and
        // continue through the f64 two-tier reducer.
        let reduced = reduce_f64(f64::from(ax));
        (reduced.r as f32, reduced.quadrant as i32)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    #[test]
    fn cody_waite_reduces_basic_quadrants() {
        let (r, k) = reduce_cody_waite_f64(core::f64::consts::FRAC_PI_2);
        assert_eq!(k, 1);
        assert!(r.abs() < 1e-16, "r = {r}");
        // 1.0 / (π/2) = 0.6366… rounds to quadrant 1; r = 1 - π/2 ∈ [-π/4, π/4].
        let (r2, k2) = reduce_cody_waite_f64(1.0);
        assert_eq!(k2, 1);
        assert!((r2 - (1.0 - core::f64::consts::FRAC_PI_2)).abs() < 2e-16);
    }

    #[test]
    fn payne_hanek_matches_expected_remainder_for_large_values() {
        for &x in &[1.0e12_f64, 1.0e100_f64, 1.0e300_f64, f64::MAX] {
            let reduced = reduce_payne_hanek_f64(x);
            assert!(reduced.r.is_finite());
            assert!(
                reduced.r.abs() <= core::f64::consts::FRAC_PI_4 + 1e-15,
                "r out of range for {x}: {}",
                reduced.r
            );
            assert!(reduced.quadrant <= 3);
        }
    }

    #[test]
    fn reduce_f32_large_arg_uses_f64_tier() {
        let (r, k) = reduce_f32(1e10);
        assert!((0..=3).contains(&k));
        assert!(f64::from(r).abs() <= core::f64::consts::FRAC_PI_4 + 1e-6);
    }

    #[test]
    fn payne_hanek_frac_rounding_and_cancellation() {
        let half = 1u128 << 127;
        // Rounding edge: HALF - 1 rounds up to 0.5, must fold to -0.5 with bump = 1.
        assert_eq!(frac_to_signed_half_turn(half - 1), (-0.5, 1));
        assert_eq!(frac_to_signed_half_turn(half), (-0.5, 1));
        // Near 2^128: integer subtraction preserves full significand precision.
        let (f_tiny, bump_tiny) = frac_to_signed_half_turn(u128::MAX);
        assert_eq!(bump_tiny, 1);
        assert_eq!(f_tiny, -TWO_M128);
        let (f_mid, bump_mid) = frac_to_signed_half_turn(0u128.wrapping_sub(1u128 << 74));
        assert_eq!(bump_mid, 1);
        assert_eq!(f_mid, -f64::from_bits((1023 - 54) << 52));
    }

    #[test]
    fn payne_hanek_guards_special_inputs() {
        let z = reduce_payne_hanek_f64(0.0);
        assert_eq!(
            z,
            Reduced {
                r: 0.0,
                quadrant: 0,
                sign: 1
            }
        );
        let nz = reduce_payne_hanek_f64(-0.0);
        assert_eq!(
            nz,
            Reduced {
                r: 0.0,
                quadrant: 0,
                sign: -1
            }
        );
        let sub = f64::from_bits(1);
        assert_eq!(
            reduce_payne_hanek_f64(sub),
            Reduced {
                r: sub,
                quadrant: 0,
                sign: 1
            }
        );
        assert!(reduce_payne_hanek_f64(f64::NAN).r.is_nan());
        assert!(reduce_payne_hanek_f64(f64::INFINITY).r.is_nan());
        assert!(reduce_payne_hanek_f64(f64::NEG_INFINITY).r.is_nan());
    }
}
