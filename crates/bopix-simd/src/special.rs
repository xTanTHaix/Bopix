//! Pure-Rust special functions (error, gamma family, Bessel, ML aggregates).
//!
//! Covers the 14 contract functions: `erf`, `erfc`, `gamma`, `lgamma`, `digamma`,
//! `beta`, `betaln`, `j0`, `j1`, `y0`, `y1`, `logsumexp`, `softmax`, `expit`.
//! All routines stay `#![no_std]`-compatible, allocation-free, and free of `unsafe`
//! and `std` float intrinsics.
//!
//! # Accuracy strategy
//!
//! - `erf`/`erfc`: Clenshaw Chebyshev evaluation of `erf(x)/x` on `x² ∈ [0, 4]` and
//!   of `erfcx(x) = exp(x²) erfc(x)` on `[0, 6]` across Chebyshev panels; beyond
//!   `6.0` (up to `27.5`), the double-double Laplace continued fraction `erfc_tail_dd`
//!   is multiplied directly by double-double `exp(-x²)` (with a `2^64` shift for
//!   `26.5 < x <= 27.5` to avoid double rounding in subnormals), returning `0.0` above
//!   `27.5` so the tail is never formed as `1 - erf(x)`.
//! - `gamma`/`lgamma`: double-double Stirling series after shifting `x` to `>= 20`,
//!   with reflection for negative non-integer inputs.
//! - `digamma`: double-double recurrence shift to `x >= 16` plus the Bernoulli
//!   asymptotic series.
//! - Bessel `j0`/`j1`/`y0`/`y1`: double-double (`DD128`) power/ascending series for
//!   `x <= 24` (immune to the cancellation of the alternating terms) and the Hankel
//!   asymptotic expansion for `x > 24` with algebraically folded phases.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use bopix_error::SimdError;
use bopix_verified::DD128;

#[cfg(test)]
use crate::coeffs::SQRT_PI;
use crate::coeffs::{
    ERF_KERNEL_CHEB, ERFCX_HIGH_CHEB, ERFCX_LOW_CHEB, ERFCX_MID_A_CHEB, ERFCX_MID_B_CHEB,
    EULER_GAMMA, LN_SQRT_2PI_HI, LN_SQRT_2PI_LO,
};
use crate::transcendental::{exp_f64, log_f64, sin_cos_xy, sqrt_f64};

/// Static 1/π, 2/π, and double-double 1/√π constants for Bessel and erfc formulas.
const TWO_OVER_PI: f64 = 0.63661977236758134308;
const ONE_OVER_PI: f64 = 0.31830988618379067154;
const ONE_OVER_SQRT_PI_HI: f64 = 0.5641895835477563;
const ONE_OVER_SQRT_PI_LO: f64 = 7.66772980658294e-18;

/// Largest `|x|` for which the Bessel power/ascending series is evaluated in
/// double-double precision; beyond this the Hankel asymptotic expansion is used.
const BESSEL_SERIES_LIMIT: f64 = 24.0;

/// Stirling series coefficients for `n = 1..=9`, evaluated by Horner's rule in
/// `1/y^2`: from `1/12` through `-3617/122400` and `43867/244188`.
const STIRLING_SERIES: [f64; 9] = [
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
    -3617.0 / 122400.0,
    43867.0 / 244188.0,
];

/// Digamma asymptotic coefficients for `psi(y) = ln y - 1/(2y) - inv2·P(inv2)`
/// with `P(z) = 1/12 - z/120 + z²/252 - z³/240 + z⁴/132 - z⁵·691/32760 + z⁶/12`.
const DIGAMMA_SERIES: [f64; 7] = [
    1.0 / 12.0,
    -1.0 / 120.0,
    1.0 / 252.0,
    -1.0 / 240.0,
    1.0 / 132.0,
    -691.0 / 32760.0,
    1.0 / 12.0,
];

/// Clenshaw evaluation of a Chebyshev series `c[0] + Σ c[k] T_k(t)`.
#[inline]
fn clenshaw(coeffs: &[f64], t: f64) -> f64 {
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    let mut i = coeffs.len();
    while i > 1 {
        i -= 1;
        let b0 = 2.0 * t * b1 - b2 + coeffs[i];
        b2 = b1;
        b1 = b0;
    }
    t * b1 - b2 + coeffs[0]
}

/// `erf(x)` for non-negative `x` via the Chebyshev kernel on `[0, 2]`, then
/// `1 - erfc(x)` up to 6 and exact `1` beyond.
fn erf_positive(x: f64) -> f64 {
    if x <= 2.0 {
        let z = x * x;
        // z ∈ [0, 4] mapped to t ∈ [-1, 1] by t = z/2 - 1.
        x * clenshaw(&ERF_KERNEL_CHEB, z * 0.5 - 1.0)
    } else if x < 6.0 {
        1.0 - erfc_positive(x)
    } else {
        1.0
    }
}

/// `erf(x)` for `f64`.
///
/// `erf(±inf) = ±1`, `erf(±0) = ±0`, tiny `|x|` keeps full relative accuracy
/// (`erf(x) ≈ 2x/√π`).
#[must_use]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return x.signum();
    }
    if x == 0.0 {
        return x;
    }
    let value = erf_positive(x.abs());
    if x.is_sign_negative() { -value } else { value }
}

/// `erf(x)` for `f32`.
#[must_use]
pub fn erf_f32(x: f32) -> f32 {
    erf_f64(f64::from(x)) as f32
}

/// Accurate `exp(-x²)` for the erfc tail: the square and exponential are evaluated
/// in double-double so the argument rounding never leaks into the result.
fn exp_neg_x2_dd(x: f64) -> f64 {
    let xd = DD128::from_f64(x);
    xd.mul(xd).neg().exp().to_f64()
}

/// Double-double Laplace continued fraction for `erfcx(x) = exp(x²) erfc(x)`:
/// `(1/√π) / (x + 0.5 / (x + 1.0 / (x + 1.5 / (x + ...))))`.
///
/// Converges monotonically for all `x > 0` without the optimal-truncation error
/// floor of the divergent asymptotic power series (`steps = 40` reaches `< 2e-34`
/// relative error at `x = 6.0`; `steps = 32` reaches `< 3e-36` at `x = 8.0`).
fn erfcx_cf_dd(x: f64, steps: u32) -> DD128 {
    let xd = DD128::from_f64(x);
    let inv_sqrt_pi = DD128::from_raw_pair(ONE_OVER_SQRT_PI_HI, ONE_OVER_SQRT_PI_LO);
    let mut f = DD128::ZERO;
    let mut k = steps;
    while k >= 1 {
        let num = DD128::from_f64(0.5 * f64::from(k));
        f = num.div(xd.add(f));
        k -= 1;
    }
    inv_sqrt_pi.div(xd.add(f))
}

/// Evaluates `erfc(x) = exp(-x²) * erfcx(x)` in `DD128` for `x > 6.0`, shifting
/// `exp(-x²)` up by `2^64` near the subnormal tail so rounding happens once.
fn erfc_tail_dd(x: f64, cf_steps: u32) -> f64 {
    if x > 27.5 {
        return 0.0;
    }
    let xd = DD128::from_f64(x);
    let neg_x2 = xd.mul(xd).neg();
    let erfcx_dd = erfcx_cf_dd(x, cf_steps);
    if x > 26.5 {
        let shifted = neg_x2.add(DD128::LN2.mul(DD128::from_f64(64.0))).exp();
        let scaled = shifted.mul(erfcx_dd).to_f64();
        scaled * f64::from_bits((1023u64 - 64) << 52)
    } else {
        neg_x2.exp().mul(erfcx_dd).to_f64()
    }
}

/// `erfc(x)` for non-negative `x`.
fn erfc_positive(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x <= 1.0 {
        let e = exp_f64(-x * x);
        // [0, 1] mapped to t = 2x - 1.
        e * clenshaw(&ERFCX_LOW_CHEB, 2.0 * x - 1.0)
    } else if x <= 2.0 {
        let e = exp_f64(-x * x);
        // [1, 2] mapped to t = 2x - 3.
        e * clenshaw(&ERFCX_HIGH_CHEB, 2.0 * x - 3.0)
    } else if x <= 4.0 {
        exp_neg_x2_dd(x) * clenshaw(&ERFCX_MID_A_CHEB, x - 3.0)
    } else if x <= 6.0 {
        exp_neg_x2_dd(x) * clenshaw(&ERFCX_MID_B_CHEB, x - 5.0)
    } else if x <= 8.0 {
        erfc_tail_dd(x, 40)
    } else {
        erfc_tail_dd(x, 32)
    }
}

/// `erfc(x)` for `f64`: accurate tail, never computed as `1 - erf(x)` for large `x`.
#[must_use]
pub fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    if x >= 0.0 {
        erfc_positive(x)
    } else {
        2.0 - erfc_positive(-x)
    }
}

/// `erfc(x)` for `f32`.
#[must_use]
pub fn erfc_f32(x: f32) -> f32 {
    erfc_f64(f64::from(x)) as f32
}

/// Reflection helper `sin(π x)` accurate near integers using the reduced argument.
fn sin_pi(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    let n = crate::transcendental::round_rne_f64(x);
    if n == x {
        return 0.0_f64.copysign(x);
    }
    let r = x - n;
    let sign = if (n as i64) & 1 == 0 { 1.0 } else { -1.0 };
    let pr = core::f64::consts::PI * r;
    let (s, _) = sin_cos_xy(pr);
    sign * s
}

/// Double-double `ln|gamma(x)|` for finite `x > 0` via the Stirling series after
/// shifting `x` up to `>= 20` with the recurrence `Γ(x) = Γ(x+n)/(x(x+1)...(x+n-1))`.
fn lgamma_dd(x: f64) -> DD128 {
    lgamma_dd_general(DD128::from_f64(x), x)
}

/// Double-double `ln|gamma|` accepting an already-extended positive argument `xd`
/// (used by `betaln` so `a + b` is not rounded back to `f64` before the log).
fn lgamma_dd_general(xd: DD128, approx: f64) -> DD128 {
    let half_ln_2pi = DD128::from_raw_pair(LN_SQRT_2PI_HI, LN_SQRT_2PI_LO);
    let mut y = xd;
    let mut log_prod = DD128::ZERO;
    if approx < 20.0 {
        // Form each `x + j` exactly in double-double: repeated f64 `+= 1.0`
        // would round off the low bits of `x` as the magnitude grows.
        let mut j = 0u32;
        while approx + f64::from(j) < 20.0 {
            let term = xd.add(DD128::from_f64(f64::from(j)));
            log_prod = log_prod.add(term.log());
            j += 1;
        }
        y = xd.add(DD128::from_f64(f64::from(j)));
    }
    let inv = DD128::ONE.div(y);
    let inv2 = inv.mul(inv);
    // Bernoulli series Σ B_{2n}/(2n(2n-1) y^{2n-1}) through n = 9, evaluated by
    // Horner's rule in `inv2` (coefficients in `STIRLING_SERIES`).
    let mut poly = DD128::from_f64(STIRLING_SERIES[8]);
    let mut idx = 8usize;
    while idx > 0 {
        idx -= 1;
        poly = poly.mul(inv2).add(DD128::from_f64(STIRLING_SERIES[idx]));
    }
    let series = inv.mul(poly);
    let ln_y = y.log();
    y.sub(DD128::from_f64(0.5))
        .mul(ln_y)
        .sub(y)
        .add(half_ln_2pi)
        .add(series)
        .sub(log_prod)
}

/// `gamma(x)` for `f64`, evaluated in double-double via the Stirling series so
/// relative error stays below 1 ULP.
#[must_use]
pub fn gamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if x < 0.0 && x == crate::transcendental::trunc_f64(x) {
        return f64::NAN;
    }
    if x > 0.0 {
        return lgamma_dd(x).exp().to_f64();
    }
    // Negative non-integer: reflection Γ(x) = π / (sin(πx) Γ(1-x)).
    let s = sin_pi(x);
    if s == 0.0 {
        return f64::NAN;
    }
    let denom = DD128::from_f64(s).mul(lgamma_dd(1.0 - x).exp());
    DD128::PI.div(denom).to_f64()
}

/// `gamma(x)` for `f32`.
#[must_use]
pub fn gamma_f32(x: f32) -> f32 {
    gamma_f64(f64::from(x)) as f32
}

/// `lgamma(x) = ln|gamma(x)|` for `f64` via the double-double Stirling series.
#[must_use]
pub fn lgamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x < 0.0 {
        if x == crate::transcendental::trunc_f64(x) {
            return f64::INFINITY;
        }
        let s = sin_pi(x).abs();
        let ratio = DD128::PI.div(DD128::from_f64(s));
        return ratio.log().sub(lgamma_dd(1.0 - x)).to_f64();
    }
    lgamma_dd(x).to_f64()
}

/// `lgamma(x)` for `f32`.
#[must_use]
pub fn lgamma_f32(x: f32) -> f32 {
    lgamma_f64(f64::from(x)) as f32
}

/// Double-double `digamma(x)` for finite `x > 0`: recurrence shift to `x >= 16`
/// plus the Bernoulli asymptotic series, all evaluated in `DD128`.
fn digamma_dd(x: f64) -> DD128 {
    let mut result = DD128::ZERO;
    let mut y = DD128::from_f64(x);
    while y.hi() < 16.0 {
        result = result.sub(DD128::ONE.div(y));
        y = y.add(DD128::ONE);
    }
    let inv = DD128::ONE.div(y);
    let inv2 = inv.mul(inv);
    // psi(y) = ln y - 1/(2y) - inv2 * P(inv2), with `DIGAMMA_SERIES`.
    let mut poly = DD128::from_f64(DIGAMMA_SERIES[6]);
    let mut idx = 6usize;
    while idx > 0 {
        idx -= 1;
        poly = poly.mul(inv2).add(DD128::from_f64(DIGAMMA_SERIES[idx]));
    }
    let asym = DD128::from_f64(-0.5).mul(inv).sub(inv2.mul(poly));
    result.add(y.log()).add(asym)
}

/// `digamma(x) = d/dx ln(gamma(x))` for `f64`.
#[must_use]
pub fn digamma_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return if x > 0.0 { f64::INFINITY } else { f64::NAN };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if x < 0.0 {
        if x == crate::transcendental::trunc_f64(x) {
            return f64::NAN;
        }
        // Reflection: psi(x) = psi(1 - x) - π cot(π x), with cos(πx) = sin(π(1/2 - x))
        // so half-integer arguments evaluate the cotangent to exact zero.
        let s = sin_pi(x);
        if s == 0.0 {
            return f64::NAN;
        }
        let c = sin_pi(0.5 - x);
        let reflected = digamma_dd(1.0 - x).to_f64();
        return reflected - core::f64::consts::PI * c / s;
    }
    digamma_dd(x).to_f64()
}

/// `digamma(x)` for `f32`.
#[must_use]
pub fn digamma_f32(x: f32) -> f32 {
    digamma_f64(f64::from(x)) as f32
}

/// Double-double `ln B(a, b)` for finite `a > 0, b > 0`:
/// `lgamma(a) + lgamma(b) - lgamma(a + b)` evaluated without intermediate rounding.
fn betaln_dd_positive(a: f64, b: f64) -> DD128 {
    let sum_dd = DD128::from_f64(a).add(DD128::from_f64(b));
    lgamma_dd(a)
        .add(lgamma_dd(b))
        .sub(lgamma_dd_general(sum_dd, a + b))
}

/// Double-double `(ln|Γ(x)|, sign(Γ(x)))` for finite non-pole `x`.
fn lgamma_dd_signed(x: f64) -> (DD128, f64) {
    if x > 0.0 {
        (lgamma_dd(x), 1.0)
    } else {
        let s = sin_pi(x);
        let sign = if s < 0.0 { -1.0 } else { 1.0 };
        let log_abs = DD128::PI
            .div(DD128::from_f64(s.abs()))
            .log()
            .sub(lgamma_dd(1.0 - x));
        (log_abs, sign)
    }
}

/// Returns whether finite `x` sits on a pole of `Γ` (`0`, `-0`, or negative integer).
#[inline]
fn is_gamma_pole(x: f64) -> bool {
    x <= 0.0 && x == crate::transcendental::trunc_f64(x)
}

/// `beta(a, b) = gamma(a) gamma(b) / gamma(a + b)` for `f64`, overflow-safe and
/// sign-preserving via double-double `lgamma` and reflection.
#[must_use]
pub fn beta_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        if a == f64::INFINITY && b == f64::INFINITY {
            return 0.0;
        }
        let finite = if a == f64::INFINITY { b } else { a };
        return if finite > 0.0 { 0.0 } else { f64::NAN };
    }
    if a > 0.0 && b > 0.0 {
        if !(a + b).is_finite() {
            return 0.0;
        }
        return betaln_dd_positive(a, b).exp().to_f64();
    }
    let ab = a + b;
    let a_pole = is_gamma_pole(a);
    let b_pole = is_gamma_pole(b);
    let ab_pole = ab.is_finite() && is_gamma_pole(ab);
    if a_pole || b_pole {
        if (a_pole && b_pole) || ab_pole {
            return f64::NAN;
        }
        // Only ±0 produces a signed pole; negative integers yield unsigned NaN like `gamma_f64`.
        if a == 0.0 {
            return f64::INFINITY.copysign(a);
        }
        if b == 0.0 {
            return f64::INFINITY.copysign(b);
        }
        return f64::NAN;
    }
    if ab_pole {
        // Finite nonzero numerator over a pole of Γ(a + b).
        return 0.0;
    }
    if !ab.is_finite() {
        return f64::NAN;
    }
    let (la, sa) = lgamma_dd_signed(a);
    let (lb, sb) = lgamma_dd_signed(b);
    let (lab, sab) = if ab > 0.0 {
        let sum_dd = DD128::from_f64(a).add(DD128::from_f64(b));
        (lgamma_dd_general(sum_dd, ab), 1.0)
    } else {
        lgamma_dd_signed(ab)
    };
    sa * sb * sab * la.add(lb).sub(lab).exp().to_f64()
}

/// `beta(a, b)` for `f32`.
#[must_use]
pub fn beta_f32(a: f32, b: f32) -> f32 {
    beta_f64(f64::from(a), f64::from(b)) as f32
}

/// `ln(beta(a, b)) = lgamma(a) + lgamma(b) - lgamma(a + b)` for `f64`.
#[must_use]
pub fn betaln_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        if a == f64::INFINITY && b == f64::INFINITY {
            return f64::NEG_INFINITY;
        }
        let finite = if a == f64::INFINITY { b } else { a };
        return if finite > 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
    }
    if a > 0.0 && b > 0.0 {
        if !(a + b).is_finite() {
            return f64::NEG_INFINITY;
        }
        return betaln_dd_positive(a, b).to_f64();
    }
    if is_gamma_pole(a) || is_gamma_pole(b) {
        return f64::INFINITY;
    }
    lgamma_f64(a) + lgamma_f64(b) - lgamma_f64(a + b)
}

/// `betaln(a, b)` for `f32`.
#[must_use]
pub fn betaln_f32(a: f32, b: f32) -> f32 {
    betaln_f64(f64::from(a), f64::from(b)) as f32
}

/// Double-double `J0` ascending series `Σ (-1)^k t^k/(k!)²`, `t = x²/4`.
fn j0_series_dd(x: f64) -> DD128 {
    let xd = DD128::from_f64(x);
    let t = xd.mul(xd).div(DD128::from_f64(4.0));
    let mut term = DD128::ONE;
    let mut sum = DD128::ONE;
    let mut k = 1u32;
    while k <= 200 {
        let kf = f64::from(k);
        term = term.mul(t).div(DD128::from_f64(kf * kf)).neg();
        sum = sum.add(term);
        if term.hi().abs() < 1.0e-34 {
            break;
        }
        k += 1;
    }
    sum
}

/// Double-double `J1` ascending series `(x/2) Σ (-1)^k t^k/(k!(k+1)!)`.
fn j1_series_dd(x: f64) -> DD128 {
    let xd = DD128::from_f64(x);
    let t = xd.mul(xd).div(DD128::from_f64(4.0));
    let mut term = xd.div(DD128::from_f64(2.0));
    let mut sum = term;
    let mut k = 1u32;
    while k <= 200 {
        let kf = f64::from(k);
        term = term.mul(t).div(DD128::from_f64(kf * (kf + 1.0))).neg();
        sum = sum.add(term);
        if term.hi().abs() < 1.0e-34 {
            break;
        }
        k += 1;
    }
    sum
}

/// Double-double `Y0` ascending series with `ln(x/2) + γ` and harmonic numbers.
fn y0_series_dd(x: f64) -> DD128 {
    let xd = DD128::from_f64(x);
    let two_over_pi_dd = DD128::from_f64(TWO_OVER_PI);
    let t = xd.mul(xd).div(DD128::from_f64(4.0));
    let j0 = j0_series_dd(x);
    let log_term = xd
        .div(DD128::from_f64(2.0))
        .log()
        .add(DD128::from_f64(EULER_GAMMA));
    let base = two_over_pi_dd.mul(log_term).mul(j0);
    let mut term = DD128::ONE;
    let mut harmonic = DD128::ZERO;
    let mut series = DD128::ZERO;
    let mut k = 1u32;
    while k <= 200 {
        let kf = f64::from(k);
        term = term.mul(t).div(DD128::from_f64(kf * kf)).neg();
        harmonic = harmonic.add(DD128::from_f64(1.0).div(DD128::from_f64(kf)));
        let contribution = harmonic.mul(term).neg();
        series = series.add(contribution);
        if contribution.hi().abs() < 1.0e-34 {
            break;
        }
        k += 1;
    }
    base.add(two_over_pi_dd.mul(series))
}

/// Double-double `Y1` ascending series:
/// `Y1 = (2/π)(ln(x/2)+γ) J1 - 2/(π x) - (1/π)(x/2) Σ (-1)^k (H_k+H_{k+1}) t^k/(k!(k+1)!)`.
fn y1_series_dd(x: f64) -> DD128 {
    let xd = DD128::from_f64(x);
    let two_over_pi_dd = DD128::from_f64(TWO_OVER_PI);
    let one_over_pi_dd = DD128::from_f64(ONE_OVER_PI);
    let t = xd.mul(xd).div(DD128::from_f64(4.0));
    let j1 = j1_series_dd(x);
    let log_term = xd
        .div(DD128::from_f64(2.0))
        .log()
        .add(DD128::from_f64(EULER_GAMMA));
    let base = two_over_pi_dd
        .mul(log_term)
        .mul(j1)
        .sub(two_over_pi_dd.div(xd));
    // term_0 = x/2, term_k = -term_{k-1} * t / (k (k+1)).
    let mut term = xd.div(DD128::from_f64(2.0));
    let mut harmonic_k = DD128::ZERO; // H_0
    let mut harmonic_k1 = DD128::ONE; // H_1
    let mut series = harmonic_k1.mul(term);
    let mut k = 1u32;
    while k <= 200 {
        let kf = f64::from(k);
        term = term.mul(t).div(DD128::from_f64(kf * (kf + 1.0))).neg();
        harmonic_k = harmonic_k.add(DD128::from_f64(1.0).div(DD128::from_f64(kf)));
        harmonic_k1 = harmonic_k1.add(DD128::from_f64(1.0).div(DD128::from_f64(kf + 1.0)));
        let contribution = harmonic_k.add(harmonic_k1).mul(term);
        series = series.add(contribution);
        if contribution.hi().abs() < 1.0e-34 {
            break;
        }
        k += 1;
    }
    base.sub(one_over_pi_dd.mul(series))
}

/// Hankel asymptotic expansion for `J_nu(x)` and `Y_nu(x)` with `nu ∈ {0, 1}` and
/// `x > 24`, evaluated with an optimal-truncation term recurrence.
fn bessel_asymptotic(nu: u32, x: f64) -> (f64, f64) {
    let nu_f = f64::from(nu);
    // Fold the π/4 and 3π/4 phase offsets into exact algebraic combinations of
    // sin(x) and cos(x); subtracting π/4 from a large x in f64 would lose low bits.
    let (sx, cx) = sin_cos_xy(x);
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    let (s, c) = if nu == 0 {
        ((sx - cx) * inv_sqrt2, (sx + cx) * inv_sqrt2)
    } else {
        (-(sx + cx) * inv_sqrt2, (sx - cx) * inv_sqrt2)
    };
    let scale = sqrt_f64(2.0 * ONE_OVER_PI / x);
    let four_nu2 = 4.0 * nu_f * nu_f;
    let mut t = 1.0;
    let mut p = 0.0;
    let mut q = 0.0;
    let mut prev_abs = f64::INFINITY;
    let mut k = 0u32;
    while k <= 64 {
        if k > 0 {
            let kf = f64::from(k);
            let odd = 2.0 * kf - 1.0;
            let factor = (four_nu2 - odd * odd) / (kf * 8.0 * x);
            t *= factor;
        }
        let abs_t = t.abs();
        if k > 0 && (abs_t > prev_abs || abs_t < 1.0e-23) {
            break;
        }
        prev_abs = abs_t;
        let m = k / 2;
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        if k % 2 == 0 {
            p += sign * t;
        } else {
            q += sign * t;
        }
        k += 1;
    }
    (scale * (p * c - q * s), scale * (p * s + q * c))
}

/// Bessel `J0(x)` for `f64`.
#[must_use]
pub fn j0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let ax = x.abs(); // J0 is even
    if ax == 0.0 {
        return 1.0;
    }
    if ax <= BESSEL_SERIES_LIMIT {
        j0_series_dd(ax).to_f64()
    } else {
        bessel_asymptotic(0, ax).0
    }
}

/// Bessel `J0(x)` for `f32`.
#[must_use]
pub fn j0_f32(x: f32) -> f32 {
    j0_f64(f64::from(x)) as f32
}

/// Bessel `J1(x)` for `f64`.
#[must_use]
pub fn j1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() || x == 0.0 {
        return 0.0;
    }
    let ax = x.abs();
    let mag = if ax <= BESSEL_SERIES_LIMIT {
        j1_series_dd(ax).to_f64()
    } else {
        bessel_asymptotic(1, ax).0
    };
    if x < 0.0 { -mag } else { mag }
}

/// Bessel `J1(x)` for `f32`.
#[must_use]
pub fn j1_f32(x: f32) -> f32 {
    j1_f64(f64::from(x)) as f32
}

/// Bessel `Y0(x)` for `f64`.
#[must_use]
pub fn y0_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= BESSEL_SERIES_LIMIT {
        y0_series_dd(x).to_f64()
    } else {
        bessel_asymptotic(0, x).1
    }
}

/// Bessel `Y0(x)` for `f32`.
#[must_use]
pub fn y0_f32(x: f32) -> f32 {
    y0_f64(f64::from(x)) as f32
}

/// Bessel `Y1(x)` for `f64`.
#[must_use]
pub fn y1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x <= BESSEL_SERIES_LIMIT {
        y1_series_dd(x).to_f64()
    } else {
        bessel_asymptotic(1, x).1
    }
}

/// Bessel `Y1(x)` for `f32`.
#[must_use]
pub fn y1_f32(x: f32) -> f32 {
    y1_f64(f64::from(x)) as f32
}

/// Numerically stable `logsumexp` over a slice for `f64`.
///
/// Empty slices return `-inf` (the additive identity of the log-sum-exp monoid).
#[must_use]
pub fn logsumexp_f64(src: &[f64]) -> f64 {
    if src.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max = f64::NEG_INFINITY;
    let mut i = 0;
    while i < src.len() {
        let v = src[i];
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max {
            max = v;
        }
        i += 1;
    }
    if max == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if max == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    let mut j = 0;
    while j < src.len() {
        sum += exp_f64(src[j] - max);
        j += 1;
    }
    max + log_f64(sum)
}

/// `logsumexp` for `f32`.
#[must_use]
pub fn logsumexp_f32(src: &[f32]) -> f32 {
    if src.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut max = f32::NEG_INFINITY;
    let mut i = 0;
    while i < src.len() {
        let v = src[i];
        if v.is_nan() {
            return f32::NAN;
        }
        if v > max {
            max = v;
        }
        i += 1;
    }
    if max == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    if max == f32::INFINITY {
        return f32::INFINITY;
    }
    let mut sum = 0.0_f32;
    let mut j = 0;
    while j < src.len() {
        sum += exp_f64(f64::from(src[j] - max)) as f32;
        j += 1;
    }
    max + log_f64(f64::from(sum)) as f32
}

/// `expit(x) = 1 / (1 + exp(-x))` for `f64`, preserving full normal and subnormal
/// precision in the negative tail down to `exp(-745.133...)` without premature clamping.
#[must_use]
pub fn expit_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x >= 0.0 {
        let e = exp_f64(-x);
        1.0 / (1.0 + e)
    } else {
        let e = exp_f64(x);
        e / (1.0 + e)
    }
}

/// `expit(x) = 1 / (1 + exp(-x))` for `f32`.
#[must_use]
pub fn expit_f32(x: f32) -> f32 {
    expit_f64(f64::from(x)) as f32
}

/// In-place softmax over `f64` with max-shift stability.
///
/// Any `NaN` entry or an all-`-inf` input fills `dst` with `NaN` (matching
/// `dispatch::softmax_f32_slice`). If one or more `+inf` entries are present
/// with no `NaN`, probability mass `1.0 / count_pos_inf` is divided evenly across
/// the `+inf` entries and all finite/`-inf` entries receive `0.0`.
///
/// # Errors
///
/// Returns [`SimdError::InvalidBufferLength`] when `src.len() != dst.len()`.
/// Empty slices return `Ok(())`.
pub fn softmax_f64_slice(src: &[f64], dst: &mut [f64]) -> Result<(), SimdError> {
    if src.len() != dst.len() {
        return Err(SimdError::InvalidBufferLength {
            op: "softmax",
            expected: src.len(),
            actual: dst.len(),
        });
    }
    if src.is_empty() {
        return Ok(());
    }
    let mut max = f64::NEG_INFINITY;
    let mut pos_inf_count = 0usize;
    for &v in src {
        if v.is_nan() {
            for slot in dst.iter_mut() {
                *slot = f64::NAN;
            }
            return Ok(());
        }
        if v == f64::INFINITY {
            pos_inf_count += 1;
        }
        if v > max {
            max = v;
        }
    }
    if max == f64::NEG_INFINITY {
        for slot in dst.iter_mut() {
            *slot = f64::NAN;
        }
        return Ok(());
    }
    if max == f64::INFINITY {
        let share = 1.0 / (pos_inf_count as f64);
        for (slot, &v) in dst.iter_mut().zip(src.iter()) {
            *slot = if v == f64::INFINITY { share } else { 0.0 };
        }
        return Ok(());
    }
    let mut sum = 0.0;
    let mut i = 0;
    while i < src.len() {
        let e = exp_f64(src[i] - max);
        dst[i] = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    let mut j = 0;
    while j < dst.len() {
        dst[j] *= inv;
        j += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    #[test]
    fn erf_known_values() {
        assert!((erf_f64(0.0)).abs() < 1e-16);
        assert!((erf_f64(0.5) - 0.5204998778130465).abs() < 1e-12);
        assert!((erf_f64(3.0) - 0.9999779095030014).abs() < 1e-12);
        // Small-x relative accuracy: erf(1e-12) ≈ 2/sqrt(pi) * 1e-12.
        let small = erf_f64(1.0e-12);
        let expected = 1.0e-12 * 2.0 / SQRT_PI;
        assert!((small / expected - 1.0).abs() < 1e-15, "small = {small}");
    }

    #[test]
    fn erfc_tail_accurate() {
        let tail = erfc_f64(20.0);
        let expected = 5.395865611607901e-176_f64;
        assert!((tail / expected - 1.0).abs() < 0.05, "tail = {tail}");
        // Mid-range relative accuracy.
        let mid = erfc_f64(1.5);
        let expected_mid = 0.03389485352468927;
        assert!((mid / expected_mid - 1.0).abs() < 1e-13, "mid = {mid}");
    }

    #[test]
    fn gamma_poles() {
        assert_eq!(gamma_f64(0.0), f64::INFINITY);
        assert_eq!(gamma_f64(-0.0), f64::NEG_INFINITY);
        assert!(gamma_f64(-1.0).is_nan());
        assert!((gamma_f64(0.5) - SQRT_PI).abs() < 1e-12);
    }

    #[test]
    fn bessel_special_values() {
        assert_eq!(j0_f64(0.0), 1.0);
        assert_eq!(j1_f64(0.0), 0.0);
        assert_eq!(y0_f64(0.0), f64::NEG_INFINITY);
        assert!(y0_f64(-1.0).is_nan());
        // Known values from the ascending series.
        assert!((j0_f64(1.0) - 0.7651976865579666).abs() < 1e-13);
        assert!((j1_f64(1.0) - 0.4400505857449335).abs() < 1e-13);
        assert!((y0_f64(1.0) - 0.08825696421567696).abs() < 1e-13);
        assert!((y1_f64(1.0) - (-0.7812128213002887)).abs() < 1e-13);
    }

    #[test]
    fn logsumexp_softmax_basic() {
        let v = [1000.0, 1001.0];
        let l = logsumexp_f64(&v);
        assert!(l.is_finite());
        let expected = 1001.0 + log_f64(1.0 + exp_f64(-1.0));
        assert!((l - expected).abs() < 1e-12);
    }

    #[test]
    fn expit_extremes() {
        assert_eq!(expit_f64(1000.0), 1.0);
        assert_eq!(expit_f64(-1000.0), 0.0);
        assert!((expit_f64(0.0) - 0.5).abs() < 1e-16);
        assert!((expit_f64(-100.0) / exp_f64(-100.0) - 1.0).abs() < 1e-15);
        assert!(expit_f64(-708.0) > 0.0 && expit_f64(-708.0).is_normal());
        assert!(expit_f64(-745.0) > 0.0 && expit_f64(-745.0).is_subnormal());
    }

    #[test]
    fn beta_signs_poles_and_infinities() {
        assert!((beta_f64(-0.5, 1.0) - (-2.0)).abs() < 1e-13);
        assert!((beta_f64(-1.5, 1.0) - (-2.0 / 3.0)).abs() < 1e-13);
        assert!((beta_f64(-1.5, 2.0) - (4.0 / 3.0)).abs() < 1e-13);
        assert_eq!(beta_f64(-0.5, -0.5), 0.0);
        assert_eq!(beta_f64(-0.5, 0.5), 0.0);
        assert!(beta_f64(f64::INFINITY, 0.0).is_nan());
        assert!(beta_f64(f64::NEG_INFINITY, 1.0).is_nan());
        assert_eq!(beta_f64(f64::INFINITY, 2.0), 0.0);
        assert_eq!(beta_f64(f64::INFINITY, f64::INFINITY), 0.0);
        assert_eq!(beta_f64(0.0, 2.0), f64::INFINITY);
        assert_eq!(beta_f64(-0.0, 2.0), f64::NEG_INFINITY);
        assert!(beta_f64(-1.0, 2.0).is_nan());
        assert_eq!(sin_pi(-0.0).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn softmax_handles_infinities() {
        let mut out = [0.0; 3];
        assert!(softmax_f64_slice(&[f64::INFINITY, 1.0, f64::NEG_INFINITY], &mut out).is_ok());
        assert_eq!(out, [1.0, 0.0, 0.0]);
        assert!(softmax_f64_slice(&[f64::INFINITY, 1.0, f64::INFINITY], &mut out).is_ok());
        assert_eq!(out, [0.5, 0.0, 0.5]);
        let mut neg = [0.0; 2];
        assert!(softmax_f64_slice(&[f64::NEG_INFINITY, f64::NEG_INFINITY], &mut neg).is_ok());
        assert!(neg.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn erfc_transition_near_eight() {
        for &(x, expected_bits) in &[
            (8.0_f64, 0x39ec_74fc_4121_7dfb_u64),
            (8.001_f64, 0x39ec_0076_a045_5614_u64),
            (27.0_f64, 0x0000_0000_0001_9e0f_u64),
        ] {
            let got_bits = erfc_f64(x).to_bits();
            let ulp = got_bits.abs_diff(expected_bits);
            assert!(
                ulp <= 2,
                "x={x} got=0x{got_bits:016x} expected=0x{expected_bits:016x} ulp={ulp}"
            );
        }
    }
}
