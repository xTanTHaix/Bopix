//! IEEE 1788-2015 set-based interval arithmetic over `f64`.
//!
//! The representation is the canonical `#[repr(C)]` pair `[lo, hi]` (16 bytes, align 8) matching
//! `ScalarKind::IntervalF64` wire ID `200`. An interval is either empty (both bounds `NaN`) or a
//! non-empty closed set whose bounds satisfy `lo <= hi`, `lo != +inf`, and `hi != -inf`, with
//! `-0.0` normalised to `+0.0` on both ends.
//!
//! Two implementation choices keep this crate sound on `wasm32`:
//!
//! 1. **No rounding-mode switching.** Every outward step is derived from an Error-Free
//!    Transformation residual: the exact rounding error of a sum or product tells which side of
//!    the correctly rounded result the real value lies on, so `next_up_f64` / `next_down_f64` can
//!    widen by exactly one unit in the last place when (and only when) needed.
//! 2. **Set-based semantics for zero products.** IEEE 1788-2015 defines intervals as sets of real
//!    numbers, so `[0, 0] * [-inf, +inf] = [0, 0]` rather than `NaN`: `{x * 0 : x ∈ ℝ} = {0}`.
//!
//! Every arithmetic operation is total and panic-free; only the explicitly strict variants return
//! [`VerifiedError`].
//!
//! # Lint allowances
//!
//! - `float_cmp`: exact comparisons are the point of this module. `e == 0.0` decides whether an
//!   outward step is required, `lo == hi` decides whether an interval is a singleton, and
//!   `residual > 0.0` decides the rounding direction. Approximate comparison would silently break
//!   every enclosure guarantee.
//! - `should_implement_trait`: the inherent constructors `add` / `sub` / `mul` / `div` are the
//!   primary API named by the specification; the `core::ops` impls delegate to them, so renaming
//!   the inherent forms would only obscure the documented surface.
#![allow(clippy::float_cmp, clippy::should_implement_trait)]

use core::ops::{Add, Div, Mul, Neg, Sub};

use bopix_error::VerifiedError;

use crate::dd128::DD128;
use crate::eft::{two_prod_exact, two_sum};
use crate::ieee_bits::{
    ceil_f64, floor_f64, next_down_f64, next_up_f64, sqrt_f64_with_residual_sign,
};

/// IEEE 1788-2015 decoration lattice, ordered `Ill < Trv < Def < Dac < Com`.
///
/// The discriminants carry the partial order of the standard so that decoration propagation is a
/// plain `min` over the lattice.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(u8)]
pub enum Decoration {
    /// The interval is not closed or is unbounded in a way that invalidates all properties.
    Ill = 0,
    /// The interval is a valid enclosure, but the function is not defined and continuous on it.
    Trv = 1,
    /// The function is defined and continuous on the interval.
    Def = 2,
    /// The function is continuous, defined, and its enclosure is thin (a function of a singleton).
    Dac = 3,
    /// The interval is common: bounded, non-empty, and the function is defined everywhere on it.
    Com = 4,
}

impl Decoration {
    /// Returns the weaker of two decorations (`min` in the lattice order).
    #[inline]
    #[must_use]
    pub const fn min_decor(self, other: Self) -> Self {
        if (self as u8) <= (other as u8) {
            self
        } else {
            other
        }
    }

    /// Returns a one-line ASCII description of the decoration.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ill => "ill",
            Self::Trv => "trv",
            Self::Def => "def",
            Self::Dac => "dac",
            Self::Com => "com",
        }
    }
}

/// Result of IEEE 1788-2015 extended division on a divisor interval containing zero.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum ExtendedDiv {
    /// The quotient set is empty (`0 / [0, 0]`).
    Empty,
    /// The quotient set is a single interval.
    Single(IntervalF64),
    /// The quotient set is the disjoint union of two intervals separated by the gap around zero.
    Split(IntervalF64, IntervalF64),
}

/// Median endpoint classification used by the nine sign cases of interval multiplication.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum SignClass {
    /// `hi < 0`
    Negative,
    /// `lo <= 0 <= hi`
    Zero,
    /// `lo > 0`
    Positive,
}

/// Set-based IEEE 1788-2015 interval `[lo, hi]`.
///
/// The layout is exactly two little-endian `f64` lanes, so a slice of `IntervalF64` is the
/// documented wire representation of `ScalarKind::IntervalF64`.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct IntervalF64 {
    /// Lower bound; `NaN` for the empty interval.
    lo: f64,
    /// Upper bound; `NaN` for the empty interval.
    hi: f64,
}

/// Smallest positive subnormal binary64 value (`2^-1074`).
const TINY_SUBNORMAL: f64 = f64::from_bits(1);

/// Conservative certified relative error bound (`2^-90 ≈ 8.08e-28`) applied on top of `DD128`
/// transcendental evaluations (`exp`, `log`, and small-argument `sin`/`cos`).
///
/// Covers `DD128` range-reduction error, Taylor/atanh series truncation remainder, and accumulated
/// double-double rounding with several orders of magnitude of margin; kept explicitly conservative
/// until tighter theorem constants are formally audited.
const DD_TRANS_REL_BOUND: f64 = f64::from_bits(0x3A50_0000_0000_0000);

/// Conservative certified absolute error bound (`2^-90 ≈ 8.08e-28`) for range-reduced `sin`/`cos`
/// when `0.5 < |x| <= 1e15`, ensuring enclosures remain sound arbitrarily close to zeros.
const DD_TRIG_ABS_BOUND: f64 = f64::from_bits(0x3A50_0000_0000_0000);

/// Normalises a bound: negative zero becomes positive zero so that equality and byte layout agree.
#[inline]
const fn normalise_bound(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

impl IntervalF64 {
    /// The empty interval `(NaN, NaN)`.
    pub const EMPTY: Self = Self {
        lo: f64::NAN,
        hi: f64::NAN,
    };
    /// `[-inf, +inf]`.
    pub const ENTIRE: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };
    /// `[0, 0]`.
    pub const ZERO: Self = Self { lo: 0.0, hi: 0.0 };
    /// `[1, 1]`.
    pub const ONE: Self = Self { lo: 1.0, hi: 1.0 };
    /// The tightest one-unit-in-the-last-place enclosure of `π`: `[π↓, π↑]`.
    ///
    /// The nearest binary64 value (`0x400921FB54442D18`) lies just below `π`, so the enclosure
    /// comprises it and its immediate successor, making the interval provably one ULP wide.
    pub const PI: Self = Self {
        lo: f64::from_bits(0x4009_21FB_5444_2D18),
        hi: f64::from_bits(0x4009_21FB_5444_2D19),
    };
    /// The tightest one-unit-in-the-last-place enclosure of `e`: `[e↓, e↑]`.
    ///
    /// The nearest binary64 value (`0x4005BF0A8B145769`) lies just below `e`, so the enclosure
    /// comprises it and its immediate successor, making the interval provably one ULP wide.
    pub const E: Self = Self {
        lo: f64::from_bits(0x4005_BF0A_8B14_5769),
        hi: f64::from_bits(0x4005_BF0A_8B14_576A),
    };

    /// Builds an interval after validating the canonical invariants.
    ///
    /// Rejects unordered bounds, a lone `NaN`, and the degenerate `[+inf, +inf]` / `[-inf, -inf]`
    /// pairs with [`VerifiedError::InvalidIntervalBounds`].
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::InvalidIntervalBounds`] when either bound is `NaN`, when
    /// `lo > hi`, when `lo` is `+inf`, or when `hi` is `-inf`.
    pub fn new(lo: f64, hi: f64) -> Result<Self, VerifiedError> {
        let invalid = VerifiedError::InvalidIntervalBounds {
            lo_bits: lo.to_bits(),
            hi_bits: hi.to_bits(),
        };
        if lo.is_nan() || hi.is_nan() {
            return Err(invalid);
        }
        // Both bounds are non-NaN here, so `partial_cmp` is total and the "not less-or-equal"
        // test is exactly `lo > hi`.
        if lo.partial_cmp(&hi) == Some(core::cmp::Ordering::Greater) {
            return Err(invalid);
        }
        if lo == f64::INFINITY || hi == f64::NEG_INFINITY {
            return Err(invalid);
        }
        Ok(Self {
            lo: normalise_bound(lo),
            hi: normalise_bound(hi),
        })
    }

    /// Builds a degenerate interval `[x, x]`, rejecting `NaN` and both infinities.
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::NonFiniteValue`] for `NaN` and for either infinity.
    pub fn point(x: f64) -> Result<Self, VerifiedError> {
        if !x.is_finite() {
            return Err(VerifiedError::NonFiniteValue {
                op: "IntervalF64::point",
            });
        }
        Self::new(x, x)
    }

    /// Returns the empty interval.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    /// Returns `[-inf, +inf]`.
    #[inline]
    #[must_use]
    pub const fn entire() -> Self {
        Self::ENTIRE
    }

    /// Returns the lower bound.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> f64 {
        self.lo
    }

    /// Returns the upper bound.
    #[inline]
    #[must_use]
    pub const fn hi(self) -> f64 {
        self.hi
    }

    /// Reports whether the interval is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.lo.is_nan() && self.hi.is_nan()
    }

    /// Reports whether the interval is `[-inf, +inf]`.
    #[inline]
    #[must_use]
    pub const fn is_entire(self) -> bool {
        self.lo == f64::NEG_INFINITY && self.hi == f64::INFINITY
    }

    /// Reports whether both bounds are finite.
    #[inline]
    #[must_use]
    pub fn is_bounded(self) -> bool {
        !self.is_empty() && self.lo.is_finite() && self.hi.is_finite()
    }

    /// Reports whether the interval contains exactly one point.
    #[inline]
    #[must_use]
    pub fn is_singleton(self) -> bool {
        !self.is_empty() && self.lo == self.hi
    }

    /// Reports membership of `x`; the empty interval contains nothing and `NaN` is never a member.
    #[must_use]
    pub fn contains(self, x: f64) -> bool {
        if self.is_empty() || x.is_nan() {
            return false;
        }
        self.lo <= x && x <= self.hi
    }

    /// Reports whether zero belongs to the interval.
    #[inline]
    #[must_use]
    pub fn contains_zero(self) -> bool {
        self.contains(0.0)
    }

    /// Reports whether every point of `self` belongs to `other`.
    #[must_use]
    pub fn is_subset_of(self, other: Self) -> bool {
        if self.is_empty() {
            return true;
        }
        if other.is_empty() {
            return false;
        }
        other.lo <= self.lo && self.hi <= other.hi
    }

    /// Reports whether the two intervals share at least one point.
    #[must_use]
    pub fn overlaps(self, other: Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.lo <= other.hi && other.lo <= self.hi
    }

    /// Returns the smallest interval containing both operands.
    #[must_use]
    pub fn hull(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let lo = if self.lo < other.lo {
            self.lo
        } else {
            other.lo
        };
        let hi = if self.hi > other.hi {
            self.hi
        } else {
            other.hi
        };
        Self {
            lo: normalise_bound(lo),
            hi: normalise_bound(hi),
        }
    }

    /// Returns the intersection, or [`IntervalF64::EMPTY`] when the operands are disjoint.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let lo = if self.lo > other.lo {
            self.lo
        } else {
            other.lo
        };
        let hi = if self.hi < other.hi {
            self.hi
        } else {
            other.hi
        };
        // Every bound here is non-NaN, so `partial_cmp` is total and `>` is equivalent to
        // "strictly greater"; comparing through `partial_cmp` keeps the intent explicit.
        if lo.partial_cmp(&hi) != Some(core::cmp::Ordering::Less)
            && lo.partial_cmp(&hi) != Some(core::cmp::Ordering::Equal)
        {
            return Self::EMPTY;
        }
        Self {
            lo: normalise_bound(lo),
            hi: normalise_bound(hi),
        }
    }

    /// Splits the interval at its midpoint; both halves include the split point.
    #[must_use]
    pub fn bisect(self) -> (Self, Self) {
        if self.is_empty() {
            return (Self::EMPTY, Self::EMPTY);
        }
        let mid = self.mid();
        if mid.is_nan() {
            return (self, Self::EMPTY);
        }
        (
            Self {
                lo: self.lo,
                hi: mid,
            },
            Self {
                lo: mid,
                hi: self.hi,
            },
        )
    }

    /// Returns a finite midpoint without overflowing, or `0.0` for unbounded intervals.
    ///
    /// `(lo + hi) / 2` is replaced by `lo/2 + hi/2`, which stays finite for every bounded interval
    /// (the canonical `[-1e308, 1e308]` case yields exactly `0.0`). An interval with one infinite
    /// end keeps its finite end as the reference point so that bisection still makes progress.
    #[must_use]
    pub fn mid(self) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        if self.lo == f64::NEG_INFINITY && self.hi == f64::INFINITY {
            return 0.0;
        }
        if self.lo == f64::NEG_INFINITY {
            return self.hi;
        }
        if self.hi == f64::INFINITY {
            return self.lo;
        }
        let half_sum = self.lo / 2.0 + self.hi / 2.0;
        // Rounding of the halved operands can step just outside a tiny subnormal interval; clamp
        // to keep `mid` inside `[lo, hi]` so `bisect` always produces canonical subintervals.
        if half_sum < self.lo {
            self.lo
        } else if half_sum > self.hi {
            self.hi
        } else {
            half_sum
        }
    }

    /// Returns the width `hi - lo` rounded up.
    #[must_use]
    pub fn wid(self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        if self.lo == f64::NEG_INFINITY || self.hi == f64::INFINITY {
            return f64::INFINITY;
        }
        // An exact subtraction needs no widening; an inexact one does.
        let (difference, error) = two_sum(self.hi, -self.lo);
        if error > 0.0 {
            next_up_f64(difference)
        } else {
            difference
        }
    }

    /// Returns the radius `max(mid - lo, hi - mid)` rounded up.
    #[must_use]
    pub fn rad(self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        if !self.is_bounded() {
            return f64::INFINITY;
        }
        let mid = self.mid();
        let lower = Self::widening_difference(mid, self.lo);
        let upper = Self::widening_difference(self.hi, mid);
        if lower > upper { lower } else { upper }
    }

    /// Returns `a - b` rounded towards `+inf`.
    fn widening_difference(a: f64, b: f64) -> f64 {
        let (difference, error) = two_sum(a, -b);
        if error > 0.0 {
            next_up_f64(difference)
        } else {
            difference
        }
    }

    /// Returns the mignitude: the smallest absolute value in the interval.
    #[must_use]
    pub fn mig(self) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        if self.contains_zero() {
            return 0.0;
        }
        if self.lo > 0.0 { self.lo } else { -self.hi }
    }

    /// Returns the magnitude: the largest absolute value in the interval.
    #[must_use]
    pub fn mag(self) -> f64 {
        if self.is_empty() {
            return f64::NAN;
        }
        let lower = self.lo.abs();
        let upper = self.hi.abs();
        if lower > upper { lower } else { upper }
    }

    /// Serialises as `[lo, hi]` little-endian 64-bit lanes.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&self.lo.to_le_bytes());
        bytes[8..].copy_from_slice(&self.hi.to_le_bytes());
        bytes
    }

    /// Deserialises `[lo, hi]` little-endian lanes, validating the canonical invariants.
    ///
    /// # Errors
    ///
    /// Propagates [`VerifiedError::InvalidIntervalBounds`] for any byte pattern whose decoded
    /// bounds violate the canonical interval invariants.
    pub fn from_le_bytes(bytes: [u8; 16]) -> Result<Self, VerifiedError> {
        let mut lower = [0u8; 8];
        let mut upper = [0u8; 8];
        lower.copy_from_slice(&bytes[..8]);
        upper.copy_from_slice(&bytes[8..]);
        Self::from_raw_bounds(f64::from_le_bytes(lower), f64::from_le_bytes(upper))
    }

    /// Rebuilds an interval from raw bounds, mapping `(NaN, NaN)` to [`IntervalF64::EMPTY`].
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::InvalidIntervalBounds`] for every invalid pair other than the
    /// canonical empty `(NaN, NaN)` encoding.
    pub fn from_raw_bounds(lo: f64, hi: f64) -> Result<Self, VerifiedError> {
        if lo.is_nan() && hi.is_nan() {
            return Ok(Self::EMPTY);
        }
        Self::new(lo, hi)
    }

    /// Classifies the interval by the sign of its bounds.
    const fn sign_class(self) -> SignClass {
        if self.hi < 0.0 {
            SignClass::Negative
        } else if self.lo > 0.0 {
            SignClass::Positive
        } else {
            SignClass::Zero
        }
    }

    /// Returns the additive inverse; the empty interval is preserved.
    #[must_use]
    pub fn neg(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        Self {
            lo: normalise_bound(-self.hi),
            hi: normalise_bound(-self.lo),
        }
    }

    /// Returns the absolute value, clamped at zero on the negative side.
    #[must_use]
    pub fn abs(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        if self.hi < 0.0 {
            return Self {
                lo: -self.hi,
                hi: -self.lo,
            };
        }
        if self.lo > 0.0 {
            return self;
        }
        Self {
            lo: 0.0,
            hi: if -self.lo > self.hi {
                -self.lo
            } else {
                self.hi
            },
        }
    }

    /// Outward-rounded lower bound of `a + b` (`NaN` propagates).
    fn add_down(a: f64, b: f64) -> f64 {
        let (sum, error) = two_sum(a, b);
        if sum.is_nan() {
            return sum;
        }
        if sum.is_infinite() {
            // Overflow to `+inf` from finite operands still encloses a finite real value above
            // `f64::MAX`, so the tightest lower bound is `f64::MAX`. Negative overflow or a true
            // `-inf` operand keeps `-inf` as the lower bound.
            return if sum > 0.0 {
                f64::MAX
            } else {
                f64::NEG_INFINITY
            };
        }
        if error < 0.0 { next_down_f64(sum) } else { sum }
    }

    /// Outward-rounded upper bound of `a + b`.
    pub(crate) fn add_up(a: f64, b: f64) -> f64 {
        let (sum, error) = two_sum(a, b);
        if sum.is_nan() {
            return sum;
        }
        if sum.is_infinite() {
            return if sum > 0.0 { f64::INFINITY } else { -f64::MAX };
        }
        if error > 0.0 { next_up_f64(sum) } else { sum }
    }

    /// Returns the tightest `[down, up]` enclosure of `a * b`, preserving the set-based zero rule.
    ///
    /// Shares a single [`two_prod_exact`] call between both rounding directions.
    fn mul_directed(a: f64, b: f64) -> (f64, f64) {
        let product = a * b;
        if product.is_nan() {
            // Only `0 * ±inf` produces `NaN`; the set-based product of zero with any interval is
            // zero, so `mul` filters pure-zero operands before endpoint evaluation and this branch
            // only defends direct calls.
            return if a == 0.0 || b == 0.0 {
                (0.0, 0.0)
            } else {
                (product, product)
            };
        }
        if a == 0.0 || b == 0.0 {
            return (0.0, 0.0);
        }
        if a.is_infinite() || b.is_infinite() {
            return (product, product);
        }
        if product.is_infinite() {
            // Finite overflow: the true product is finite but exceeds the representable range.
            return if product > 0.0 {
                (f64::MAX, f64::INFINITY)
            } else {
                (f64::NEG_INFINITY, -f64::MAX)
            };
        }
        match two_prod_exact(a, b) {
            Some((head, tail)) => {
                if tail < 0.0 {
                    (next_down_f64(head), head)
                } else if tail > 0.0 {
                    (head, next_up_f64(head))
                } else {
                    (head, head)
                }
            }
            None => {
                if product == 0.0 {
                    // Underflow: the true product lies between zero and the smallest subnormal,
                    // and its sign is the sign of the operands.
                    if product.is_sign_negative() {
                        (-TINY_SUBNORMAL, 0.0)
                    } else {
                        (0.0, TINY_SUBNORMAL)
                    }
                } else {
                    (next_down_f64(product), next_up_f64(product))
                }
            }
        }
    }

    /// Outward-rounded lower bound of `a * b`, preserving the set-based zero rule.
    #[inline]
    fn mul_down(a: f64, b: f64) -> f64 {
        Self::mul_directed(a, b).0
    }

    /// Outward-rounded upper bound of `a * b`.
    #[inline]
    pub(crate) fn mul_up(a: f64, b: f64) -> f64 {
        Self::mul_directed(a, b).1
    }

    /// Outward-rounded interval addition.
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::EMPTY;
        }
        let lo = Self::add_down(self.lo, rhs.lo);
        let hi = Self::add_up(self.hi, rhs.hi);
        if lo.is_nan() || hi.is_nan() {
            // `[-inf, +inf]` plus `[-inf, +inf]` is the only NaN-producing case; the set is entire.
            return Self::ENTIRE;
        }
        Self { lo, hi }
    }

    /// Outward-rounded interval subtraction.
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::EMPTY;
        }
        let lo = Self::add_down(self.lo, -rhs.hi);
        let hi = Self::add_up(self.hi, -rhs.lo);
        if lo.is_nan() || hi.is_nan() {
            return Self::ENTIRE;
        }
        Self { lo, hi }
    }

    /// Outward-rounded interval product evaluated over the nine sign classes.
    ///
    /// Eight sign combinations require only two endpoint products; only `Zero × Zero` evaluates
    /// four cross products. The early zero filter and set-based `mul_directed` prevent `0 * ±inf`
    /// NaN artefacts, so `[0, 0] * ENTIRE == [0, 0]`.
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::EMPTY;
        }
        if self.is_zero_interval() || rhs.is_zero_interval() {
            return Self::ZERO;
        }

        let (a, b) = (self.lo, self.hi);
        let (c, d) = (rhs.lo, rhs.hi);
        let (lo, hi) = match (self.sign_class(), rhs.sign_class()) {
            (SignClass::Positive, SignClass::Positive) => {
                (Self::mul_down(a, c), Self::mul_up(b, d))
            }
            (SignClass::Negative, SignClass::Negative) => {
                (Self::mul_down(b, d), Self::mul_up(a, c))
            }
            (SignClass::Positive, SignClass::Negative) => {
                (Self::mul_down(b, c), Self::mul_up(a, d))
            }
            (SignClass::Negative, SignClass::Positive) => {
                (Self::mul_down(a, d), Self::mul_up(b, c))
            }
            (SignClass::Positive, SignClass::Zero) => (Self::mul_down(b, c), Self::mul_up(b, d)),
            (SignClass::Zero, SignClass::Positive) => (Self::mul_down(a, d), Self::mul_up(b, d)),
            (SignClass::Negative, SignClass::Zero) => (Self::mul_down(a, d), Self::mul_up(a, c)),
            (SignClass::Zero, SignClass::Negative) => (Self::mul_down(b, c), Self::mul_up(a, c)),
            (SignClass::Zero, SignClass::Zero) => {
                let lo1 = Self::mul_down(a, d);
                let lo2 = Self::mul_down(b, c);
                let hi1 = Self::mul_up(a, c);
                let hi2 = Self::mul_up(b, d);
                (
                    if lo1 < lo2 { lo1 } else { lo2 },
                    if hi1 > hi2 { hi1 } else { hi2 },
                )
            }
        };
        if lo.is_nan() || hi.is_nan() {
            return Self::ENTIRE;
        }
        Self {
            lo: normalise_bound(lo),
            hi: normalise_bound(hi),
        }
    }

    /// Reports whether the interval is exactly `[0, 0]`.
    #[inline]
    fn is_zero_interval(self) -> bool {
        self.lo == 0.0 && self.hi == 0.0
    }

    /// Returns the square, exploiting `x² ∈ [0, max(lo², hi²)]` on the sign classes.
    ///
    /// This is strictly tighter than `self.mul(self)`: `[-2, 3].sqr()` is `[0, 9]`, not `[-6, 9]`.
    #[must_use]
    pub fn sqr(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        match self.sign_class() {
            SignClass::Positive => Self {
                lo: Self::mul_down(self.lo, self.lo),
                hi: Self::mul_up(self.hi, self.hi),
            },
            SignClass::Negative => Self {
                lo: Self::mul_down(self.hi, self.hi),
                hi: Self::mul_up(self.lo, self.lo),
            },
            SignClass::Zero => {
                let lower = self.lo.abs();
                let upper = self.hi.abs();
                let magnitude = if lower > upper { lower } else { upper };
                Self {
                    lo: 0.0,
                    hi: Self::mul_up(magnitude, magnitude),
                }
            }
        }
    }

    /// Strict division, rejecting any divisor interval containing zero with
    /// [`VerifiedError::DivisionByZeroInterval`].
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::DivisionByZeroInterval`] whenever zero belongs to `rhs`. Empty
    /// operands are not an error and yield [`IntervalF64::EMPTY`].
    pub fn div_strict(self, rhs: Self) -> Result<Self, VerifiedError> {
        if self.is_empty() {
            return Ok(Self::EMPTY);
        }
        if rhs.is_empty() {
            return Ok(Self::EMPTY);
        }
        if rhs.contains_zero() {
            return Err(VerifiedError::DivisionByZeroInterval);
        }
        Ok(self.div_without_zero(rhs))
    }

    /// Division for a divisor that provably excludes zero.
    ///
    /// Handles all sign classes of `(self, rhs)` including unbounded endpoints without forming
    /// `±inf / ±inf`: for `rhs.lo > 0`, `x / y` is decreasing in `y` when `x > 0` and increasing
    /// in `y` when `x < 0`; negative divisors reduce to positive ones by the exact IEEE identity
    /// `a / b == (-a) / (-b)`.
    fn div_without_zero(self, rhs: Self) -> Self {
        match rhs.sign_class() {
            SignClass::Zero => Self::EMPTY,
            SignClass::Negative => self.neg().div_without_zero(rhs.neg()),
            SignClass::Positive => {
                // `0 < rhs.lo < +inf` and `rhs.lo <= rhs.hi <= +inf`.
                let (lo, hi) = if self.lo >= 0.0 {
                    let lo = if rhs.hi.is_infinite() {
                        0.0
                    } else {
                        Self::div_down(self.lo, rhs.hi)
                    };
                    let hi = Self::div_up(self.hi, rhs.lo);
                    (lo, hi)
                } else if self.hi <= 0.0 {
                    let lo = Self::div_down(self.lo, rhs.lo);
                    let hi = if rhs.hi.is_infinite() {
                        0.0
                    } else {
                        Self::div_up(self.hi, rhs.hi)
                    };
                    (lo, hi)
                } else {
                    (
                        Self::div_down(self.lo, rhs.lo),
                        Self::div_up(self.hi, rhs.lo),
                    )
                };
                Self {
                    lo: normalise_bound(lo),
                    hi: normalise_bound(hi),
                }
            }
        }
    }

    /// Outward-rounded lower bound of `a / b` for `b != 0`, derived from the exact residual.
    fn div_down(a: f64, b: f64) -> f64 {
        Self::divide_directed(a, b).0
    }

    /// Outward-rounded upper bound of `a / b` for `b != 0`.
    fn div_up(a: f64, b: f64) -> f64 {
        Self::divide_directed(a, b).1
    }

    /// Returns the tightest `[down, up]` enclosure of `a / b`.
    ///
    /// The quotient `q` is correctly rounded; the sign of the exact residual `a - q·b` tells which
    /// side of `q` the real quotient lies on, so the enclosure is `q` plus at most one `next` step.
    /// This is what gives `[1, 1] / [3, 3] = [0.3333333333333333, 0.33333333333333337]`.
    fn divide_directed(a: f64, b: f64) -> (f64, f64) {
        let quotient = a / b;
        if quotient.is_nan() {
            return (quotient, quotient);
        }
        if quotient.is_infinite() {
            return if quotient > 0.0 {
                (f64::MAX, f64::INFINITY)
            } else {
                (f64::NEG_INFINITY, -f64::MAX)
            };
        }
        if a == 0.0 {
            return (0.0, 0.0);
        }
        if quotient == 0.0 || b == 0.0 {
            return if quotient.is_sign_negative() {
                (-f64::from_bits(1), 0.0)
            } else {
                (0.0, f64::from_bits(1))
            };
        }
        let Some((product, product_error)) = two_prod_exact(quotient, b) else {
            return (next_down_f64(quotient), next_up_f64(quotient));
        };
        let (head, tail) = two_sum(a, -product);
        let residual = (head - product_error) + tail;
        if residual == 0.0 {
            return (quotient, quotient);
        }
        // The residual is the exact value of `a - q·b`; its sign relative to `b` says whether the
        // true quotient exceeds `q`.
        let quotient_exceeds = (residual > 0.0) == (b > 0.0);
        if quotient_exceeds {
            (quotient, next_up_f64(quotient))
        } else {
            (next_down_f64(quotient), quotient)
        }
    }

    /// Hull-rounded division: the whole real line when zero belongs to the divisor.
    ///
    /// Returns [`IntervalF64::EMPTY`] when the divisor is exactly `[0, 0]` (nothing divides by
    /// zero) and [`IntervalF64::ENTIRE`] for any other divisor containing zero.
    #[must_use]
    pub fn div_hull(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::EMPTY;
        }
        if rhs.is_zero_interval() {
            return Self::EMPTY;
        }
        if rhs.contains_zero() {
            return Self::ENTIRE;
        }
        self.div_without_zero(rhs)
    }

    /// Quotient component for a strictly positive divisor side `(0, c]`, `c > 0`.
    fn div_positive_side(self, c: f64) -> Self {
        if self.lo > 0.0 {
            Self {
                lo: Self::div_down(self.lo, c),
                hi: f64::INFINITY,
            }
        } else if self.hi < 0.0 {
            Self {
                lo: f64::NEG_INFINITY,
                hi: Self::div_up(self.hi, c),
            }
        } else if self.lo == 0.0 {
            Self {
                lo: 0.0,
                hi: f64::INFINITY,
            }
        } else if self.hi == 0.0 {
            Self {
                lo: f64::NEG_INFINITY,
                hi: 0.0,
            }
        } else {
            Self::ENTIRE
        }
    }

    /// Quotient component for a strictly negative divisor side `[b, 0)`, `b < 0`.
    fn div_negative_side(self, b: f64) -> Self {
        if self.lo > 0.0 {
            Self {
                lo: f64::NEG_INFINITY,
                hi: Self::div_up(self.lo, b),
            }
        } else if self.hi < 0.0 {
            Self {
                lo: Self::div_down(self.hi, b),
                hi: f64::INFINITY,
            }
        } else if self.lo == 0.0 {
            Self {
                lo: f64::NEG_INFINITY,
                hi: 0.0,
            }
        } else if self.hi == 0.0 {
            Self {
                lo: 0.0,
                hi: f64::INFINITY,
            }
        } else {
            Self::ENTIRE
        }
    }

    /// IEEE 1788-2015 extended division, splitting the quotient when zero lies inside the divisor.
    ///
    /// A divisor side touching zero produces a ray whose finite endpoint is outward-rounded; when
    /// both sides of zero are present the two rays keep their exact gap around zero, ordered so
    /// that `left.hi <= 0 <= right.lo` in [`ExtendedDiv::Split`].
    #[must_use]
    pub fn div_extended(self, rhs: Self) -> ExtendedDiv {
        if self.is_empty() || rhs.is_empty() {
            return ExtendedDiv::Empty;
        }
        if rhs.is_zero_interval() {
            return ExtendedDiv::Empty;
        }
        if self.is_zero_interval() {
            return ExtendedDiv::Single(Self::ZERO);
        }
        if !rhs.contains_zero() {
            return ExtendedDiv::Single(self.div_without_zero(rhs));
        }

        let negative_component = if rhs.lo < 0.0 {
            Some(self.div_negative_side(rhs.lo))
        } else {
            None
        };
        let positive_component = if rhs.hi > 0.0 {
            Some(self.div_positive_side(rhs.hi))
        } else {
            None
        };

        let (first, second) = match (negative_component, positive_component) {
            (None, None) => return ExtendedDiv::Empty,
            (Some(only), None) | (None, Some(only)) => return ExtendedDiv::Single(only),
            (Some(left), Some(right)) => (left, right),
        };
        if first == Self::ENTIRE || second == Self::ENTIRE {
            return ExtendedDiv::Single(Self::ENTIRE);
        }
        let (left, right) = if first.lo <= second.lo {
            (first, second)
        } else {
            (second, first)
        };
        if left.hi >= right.lo {
            // The rays meet (for example `[0, 1] / [-1, 1]`): the union is one interval.
            return ExtendedDiv::Single(left.hull(right));
        }
        ExtendedDiv::Split(left, right)
    }

    /// Integer power with outward rounding; `0^0` is `[1, 1]` and `0^-n` returns
    /// [`VerifiedError::DivisionByZeroInterval`].
    ///
    /// Uses a conservative certified error bound on top of `DD128` binary exponentiation for
    /// exponents `|exp| >= 3` (`|exp| == 2` delegates to exact-tight `sqr`).
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::DivisionByZeroInterval`] for a negative exponent when the base
    /// interval contains zero, because the reciprocal does not exist there.
    pub fn pown(self, exponent: i32) -> Result<Self, VerifiedError> {
        if self.is_empty() {
            return Ok(Self::EMPTY);
        }
        if exponent == 0 {
            return Ok(Self::ONE);
        }
        let magnitude = exponent.unsigned_abs();
        let positive = self.pown_positive(magnitude);
        if exponent > 0 {
            Ok(positive)
        } else {
            if self.contains_zero() {
                return Err(VerifiedError::DivisionByZeroInterval);
            }
            // Raising a tiny nonzero base to a large positive power can underflow the enclosure
            // against zero (`[0, tiny]` or `[-tiny, 0]`) while its true reciprocal escapes to ±inf.
            if positive.contains_zero() {
                return Ok(if positive.lo == 0.0 && positive.hi > 0.0 {
                    Self {
                        lo: Self::div_down(1.0, positive.hi),
                        hi: f64::INFINITY,
                    }
                } else if positive.hi == 0.0 && positive.lo < 0.0 {
                    Self {
                        lo: f64::NEG_INFINITY,
                        hi: Self::div_up(1.0, positive.lo),
                    }
                } else {
                    Self::ENTIRE
                });
            }
            Ok(Self::ONE.div_without_zero(positive))
        }
    }

    /// Positive integer power exploiting monotonicity of `x ↦ x^n`.
    ///
    /// Odd powers are strictly increasing, so the enclosure is the pair of outward-rounded
    /// endpoint powers. Even powers depend only on `|x|`, giving the tight hull
    /// `[mig^n, mag^n]` (in particular `pown([-2, 3], 3)` is `[-8, 27]` rather than the
    /// dependency-inflated `[-18, 27]` that repeated interval multiplication would produce).
    fn pown_positive(self, exponent: u32) -> Self {
        if exponent == 1 {
            return self;
        }
        if exponent == 2 {
            return self.sqr();
        }
        if exponent % 2 == 0 {
            let magnitude_low = self.mig();
            let magnitude_high = self.mag();
            Self {
                lo: normalise_bound(Self::power_endpoint(magnitude_low, exponent, false).max(0.0)),
                hi: normalise_bound(Self::power_endpoint(magnitude_high, exponent, true)),
            }
        } else {
            Self {
                lo: normalise_bound(Self::power_endpoint(self.lo, exponent, false)),
                hi: normalise_bound(Self::power_endpoint(self.hi, exponent, true)),
            }
        }
    }

    /// Widens a `DD128` result outward by conservative relative and absolute error bounds.
    ///
    /// If `v = hi + lo` satisfies `|v - y| <= abs_err + rel_err * |y|` for the true real `y`
    /// with `0 <= rel_err < 0.5`, then `|v - y| <= (abs_err + rel_err * |v|) / (1 - rel_err)`.
    /// All widening arithmetic is rounded outward.
    fn widen_dd128_enclosure(value: DD128, rel_err: f64, abs_err: f64) -> Self {
        if value.is_nan() {
            return Self::ENTIRE;
        }
        let base = value.to_interval_f64();
        if base.is_empty() {
            return Self::ENTIRE;
        }
        if rel_err == 0.0 && abs_err == 0.0 {
            return base;
        }
        if rel_err >= 0.5 {
            return Self::ENTIRE;
        }
        let safe_rel = rel_err.max(0.0);
        let safe_abs = abs_err.max(0.0);
        // For overflowed `[f64::MAX, +inf]` / `[-inf, -f64::MAX]`, measure magnitude from the
        // finite endpoint so widening never collapses the finite bound to `-inf` / `+inf`.
        let mag = if base.lo.is_finite() && base.hi.is_finite() {
            base.mag()
        } else if base.lo.is_finite() {
            base.lo.abs()
        } else if base.hi.is_finite() {
            base.hi.abs()
        } else {
            return Self::ENTIRE;
        };
        let numerator = Self::add_up(safe_abs, Self::mul_up(mag, safe_rel));
        let denominator = Self::add_down(1.0, -safe_rel);
        let delta = Self::div_up(numerator, denominator);
        let lo = if base.lo.is_infinite() {
            base.lo
        } else {
            Self::add_down(base.lo, -delta)
        };
        let hi = if base.hi.is_infinite() {
            base.hi
        } else {
            Self::add_up(base.hi, delta)
        };
        Self {
            lo: normalise_bound(lo),
            hi: normalise_bound(hi),
        }
    }

    /// Outward-rounded bound of the exact real power `base^exponent` (`exponent >= 3`).
    ///
    /// Evaluates `base^exponent` with [`DD128::pown_unsigned_bounded`] and widens the enclosure
    /// outward by the conservative accumulated relative error bound (plus subnormal rounding
    /// margin when the magnitude falls below `f64::MIN_POSITIVE`).
    fn power_endpoint(base: f64, exponent: u32, upper: bool) -> f64 {
        if base == 0.0 {
            return 0.0;
        }
        if base == 1.0 {
            return 1.0;
        }
        if base == -1.0 {
            return if exponent % 2 == 0 { 1.0 } else { -1.0 };
        }
        if base.is_infinite() {
            return if base < 0.0 && exponent % 2 == 1 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let (value, rel_err) = DD128::from_f64(base).pown_unsigned_bounded(exponent);
        if value.is_zero() {
            let negative = base < 0.0 && exponent % 2 == 1;
            return if negative {
                if upper { 0.0 } else { -TINY_SUBNORMAL }
            } else if upper {
                TINY_SUBNORMAL
            } else {
                0.0
            };
        }
        let abs_err = if value.hi().is_finite() && value.hi().abs() < f64::MIN_POSITIVE {
            32.0 * TINY_SUBNORMAL
        } else {
            0.0
        };
        let enclosure = Self::widen_dd128_enclosure(value, rel_err, abs_err);
        if enclosure.is_empty() {
            if upper {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            }
        } else if upper {
            enclosure.hi()
        } else {
            enclosure.lo()
        }
    }

    /// Set-based square root: the domain is clipped to `[0, +inf)` and the result is empty when the
    /// interval lies entirely below zero.
    #[must_use]
    pub fn sqrt_tight(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        if self.hi < 0.0 {
            return Self::EMPTY;
        }
        let lo = if self.lo > 0.0 { self.lo } else { 0.0 };
        Self::sqrt_bounds(lo, self.hi)
    }

    /// Strict square root, rejecting any interval with a negative lower bound.
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::DomainError`] with `op = "sqrt"` when `lo < 0`, because a negative
    /// point has no real root. The empty interval is accepted and stays empty.
    pub fn sqrt_strict(self) -> Result<Self, VerifiedError> {
        if self.is_empty() {
            return Ok(Self::EMPTY);
        }
        if self.lo < 0.0 {
            return Err(VerifiedError::DomainError { op: "sqrt" });
        }
        Ok(Self::sqrt_bounds(self.lo, self.hi))
    }

    /// Computes the outward-rounded root of `[lo, hi]` for `0 <= lo <= hi`.
    ///
    /// `sqrt_f64` returns the correctly rounded root `r`. When `r² < x` the true root lies in
    /// `(r, next_up(r))`, so `r` is the tight lower bound and `next_up(r)` the tight upper bound;
    /// when `r² > x` the roles of `r` and `next_down(r)` swap. A zero residual certifies an exact
    /// square and keeps the degenerate interval.
    fn sqrt_bounds(lo: f64, hi: f64) -> Self {
        let (mut lower, lower_sign) = sqrt_f64_with_residual_sign(lo);
        if lower_sign < 0 {
            // `lower² > lo`, so the rounded root overshoots and must step down.
            lower = next_down_f64(lower);
        }
        let (mut upper, upper_sign) = sqrt_f64_with_residual_sign(hi);
        if upper_sign > 0 {
            // `upper² < hi`, so the rounded root undershoots and must step up.
            upper = next_up_f64(upper);
        }
        Self {
            lo: normalise_bound(lower),
            hi: normalise_bound(upper),
        }
    }

    /// Certified `exp` over the whole real line using a conservative certified error bound.
    ///
    /// `exp` is strictly increasing, so the enclosure is the hull of outward-rounded endpoint
    /// evaluations widened by `DD_TRANS_REL_BOUND` (and a subnormal rounding margin when below
    /// `f64::MIN_POSITIVE`). Infinite and overflow/underflow endpoints saturate to the tightest
    /// representable bound: `exp(-inf) = 0`, `exp(+inf) = +inf`, finite overflow keeps
    /// `f64::MAX` as lower bound, and positive underflow keeps the smallest subnormal as upper
    /// bound.
    #[must_use]
    pub fn exp(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        let lower = if self.lo == f64::NEG_INFINITY {
            0.0
        } else if self.lo == 0.0 {
            1.0
        } else {
            let value = DD128::exp(DD128::from_f64(self.lo));
            if value.is_nan() || value.is_zero() {
                0.0
            } else {
                let abs_err = if value.hi().is_finite() && value.hi().abs() < f64::MIN_POSITIVE {
                    TINY_SUBNORMAL
                } else {
                    0.0
                };
                let enclosure = Self::widen_dd128_enclosure(value, DD_TRANS_REL_BOUND, abs_err);
                if enclosure.is_empty() {
                    0.0
                } else {
                    enclosure.lo().max(0.0)
                }
            }
        };
        let upper = if self.hi == f64::INFINITY {
            f64::INFINITY
        } else if self.hi == 0.0 {
            1.0
        } else {
            let value = DD128::exp(DD128::from_f64(self.hi));
            if value.is_nan() {
                f64::INFINITY
            } else if value.is_zero() {
                TINY_SUBNORMAL
            } else {
                let abs_err = if value.hi().is_finite() && value.hi().abs() < f64::MIN_POSITIVE {
                    TINY_SUBNORMAL
                } else {
                    0.0
                };
                let enclosure = Self::widen_dd128_enclosure(value, DD_TRANS_REL_BOUND, abs_err);
                if enclosure.is_empty() {
                    f64::INFINITY
                } else {
                    enclosure.hi()
                }
            }
        };
        Self {
            lo: normalise_bound(lower),
            hi: normalise_bound(upper),
        }
    }

    /// Certified natural logarithm clipped to the positive domain.
    ///
    /// When the lower bound is non-positive the clipped domain `(0, hi]` drives the logarithm to
    /// `-inf`, so `-inf` is the canonical lower bound rather than a finite approximation at the
    /// smallest positive float.
    #[must_use]
    pub fn log_tight(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        if self.hi <= 0.0 {
            return Self::EMPTY;
        }
        let lower = if self.lo > 0.0 {
            Self::certified_log_bound(self.lo, false)
        } else {
            f64::NEG_INFINITY
        };
        let upper = if self.hi == f64::INFINITY {
            f64::INFINITY
        } else {
            Self::certified_log_bound(self.hi, true)
        };
        Self {
            lo: normalise_bound(lower),
            hi: normalise_bound(upper),
        }
    }

    /// Strict natural logarithm, rejecting intervals containing non-positive values.
    ///
    /// # Errors
    ///
    /// Returns [`VerifiedError::DomainError`] with `op = "log"` when the lower bound is
    /// non-positive. The empty interval is accepted and stays empty.
    pub fn log_strict(self) -> Result<Self, VerifiedError> {
        if self.is_empty() {
            return Ok(Self::EMPTY);
        }
        if self.lo <= 0.0 {
            return Err(VerifiedError::DomainError { op: "log" });
        }
        Ok(Self::log_bounds(self.lo, self.hi))
    }

    /// Evaluates `log` at both endpoints of a strictly positive interval.
    fn log_bounds(lo: f64, hi: f64) -> Self {
        let lower = Self::certified_log_bound(lo, false);
        let upper = if hi == f64::INFINITY {
            f64::INFINITY
        } else {
            Self::certified_log_bound(hi, true)
        };
        Self {
            lo: normalise_bound(lower),
            hi: normalise_bound(upper),
        }
    }

    /// Returns the outward-rounded lower or upper bound of `log(x)` for finite `x > 0` using a
    /// conservative certified relative error bound.
    fn certified_log_bound(x: f64, upper: bool) -> f64 {
        if x == 1.0 {
            return 0.0;
        }
        let value = DD128::log(DD128::from_f64(x));
        if value.is_nan() {
            return if upper {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        let enclosure = Self::widen_dd128_enclosure(value, DD_TRANS_REL_BOUND, 0.0);
        if enclosure.is_empty() {
            return if upper {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        if upper {
            enclosure.hi()
        } else {
            enclosure.lo()
        }
    }

    /// Certified `sin`, including the extrema detection required for wide inputs.
    #[must_use]
    pub fn sin(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        Self::trig_enclosure(self, DD128::sin, true)
    }

    /// Certified `cos`, including the extrema detection required for wide inputs.
    #[must_use]
    pub fn cos(self) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        Self::trig_enclosure(self, DD128::cos, false)
    }

    /// Encloses a trigonometric function by testing both endpoints and every interior extremum.
    ///
    /// Any interval at least `2π` wide contains every extremum and therefore yields `[-1, 1]`.
    /// Otherwise the extrema of the turn inside the interval are detected on the outward-rounded
    /// representation of `x / (2π)`, which is monotone and exact enough to decide containment
    /// without false negatives.
    fn trig_enclosure(self, evaluate: fn(DD128) -> DD128, is_sine: bool) -> Self {
        if !self.is_bounded() {
            return Self { lo: -1.0, hi: 1.0 };
        }
        if self.wid() >= core::f64::consts::TAU {
            return Self { lo: -1.0, hi: 1.0 };
        }
        // Points beyond the range-reduction budget cannot be certified at all.
        if self.lo.abs() > 1.0e15 || self.hi.abs() > 1.0e15 {
            return Self { lo: -1.0, hi: 1.0 };
        }

        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for endpoint in [self.lo, self.hi] {
            if let Some(enclosure) = Self::certify_point(endpoint, evaluate, is_sine) {
                if enclosure.lo < low {
                    low = enclosure.lo;
                }
                if enclosure.hi > high {
                    high = enclosure.hi;
                }
            } else {
                // Endpoint evaluation could not be certified; fall back to the safe range.
                return Self { lo: -1.0, hi: 1.0 };
            }
        }

        // Extremum positions: `+1` at `π/2 + 2kπ` and `-1` at `3π/2 + 2kπ` for sine, swapped for
        // cosine. The evaluation window is widened by a conservative rounding margin so a true
        // extremum inside the interval can never be missed by the floating-point location of the
        // candidate; spurious inclusion only widens the enclosure to `[-1, 1]`, which stays sound.
        let period = core::f64::consts::TAU;
        let base_maximum = if is_sine {
            core::f64::consts::FRAC_PI_2
        } else {
            0.0
        };
        let magnitude = self.lo.abs().max(self.hi.abs()).max(1.0);
        let margin = magnitude * f64::EPSILON * 8.0 + 1.0e-12;
        let window_lo = self.lo - margin;
        let window_hi = self.hi + margin;
        let turns_low = floor_f64(window_lo / period) - 1.0;
        let turns_high = ceil_f64(window_hi / period) + 1.0;
        let mut turn = turns_low;
        let limit = 32.0;
        let mut scanned = 0.0;
        while turn <= turns_high && scanned < limit {
            let peak = base_maximum + turn * period;
            if peak >= window_lo && peak <= window_hi {
                high = 1.0;
            }
            let trough = peak + core::f64::consts::PI;
            if trough >= window_lo && trough <= window_hi {
                low = -1.0;
            }
            turn += 1.0;
            scanned += 1.0;
        }
        if low == f64::INFINITY || high == f64::NEG_INFINITY {
            return Self { lo: -1.0, hi: 1.0 };
        }
        Self {
            lo: low.max(-1.0),
            hi: high.min(1.0),
        }
    }

    /// Evaluates `sin` or `cos` at an `f64` point and widens the `DD128` result outward by a
    /// conservative certified error bound before clamping to `[-1, 1]`.
    fn certify_point(point: f64, evaluate: fn(DD128) -> DD128, is_sine: bool) -> Option<Self> {
        if point.is_nan() || point.is_infinite() {
            return None;
        }
        if point == 0.0 {
            return Some(if is_sine { Self::ZERO } else { Self::ONE });
        }
        let value = evaluate(DD128::from_f64(point));
        if value.is_nan() {
            return None;
        }
        // Small arguments (`|x| <= 0.5`) undergo no quadrant subtraction, so error is purely
        // relative; larger range-reduced arguments add an absolute margin to cover zeros.
        let abs_err = if point.abs() <= 0.5 {
            0.0
        } else {
            DD_TRIG_ABS_BOUND
        };
        let widened = Self::widen_dd128_enclosure(value, DD_TRANS_REL_BOUND, abs_err);
        Some(Self {
            lo: normalise_bound(widened.lo.max(-1.0)),
            hi: normalise_bound(widened.hi.min(1.0)),
        })
    }
}

impl PartialEq for IntervalF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return self.is_empty() && other.is_empty();
        }
        self.lo == other.lo && self.hi == other.hi
    }
}

impl Neg for IntervalF64 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self::neg(self)
    }
}

impl Add for IntervalF64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::add(self, rhs)
    }
}

impl Sub for IntervalF64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::sub(self, rhs)
    }
}

impl Mul for IntervalF64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self::mul(self, rhs)
    }
}

/// Division via [`IntervalF64::div_hull`].
///
/// The operator form cannot report [`VerifiedError::DivisionByZeroInterval`], so it returns the
/// hull enclosure (`ENTIRE` for a divisor containing zero, `EMPTY` for `[0, 0]`). Call
/// [`IntervalF64::div_strict`] when a zero divisor must be an error.
impl Div for IntervalF64 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        Self::div_hull(self, rhs)
    }
}

/// An `IntervalF64` paired with its IEEE 1788-2015 decoration.
#[derive(Copy, Clone, Debug)]
pub struct DecoratedInterval {
    /// The enclosed set.
    pub interval: IntervalF64,
    /// The strongest decoration that is guaranteed to hold.
    pub decoration: Decoration,
}

impl DecoratedInterval {
    /// Builds a decorated interval, demoting empty sets to `Trv` and capping `Com` at `Dac` for
    /// unbounded intervals per IEEE 1788-2015.
    #[must_use]
    pub fn new(interval: IntervalF64, decoration: Decoration) -> Self {
        let decoration = if interval.is_empty() {
            Decoration::Trv
        } else if interval.is_bounded() || decoration != Decoration::Com {
            decoration
        } else {
            Decoration::Dac
        };
        Self {
            interval,
            decoration,
        }
    }

    /// Builds a common decorated interval, reporting `Com` only for bounded non-empty sets.
    #[must_use]
    pub fn common(interval: IntervalF64) -> Self {
        let decoration = if interval.is_empty() {
            Decoration::Trv
        } else if interval.is_bounded() {
            Decoration::Com
        } else {
            Decoration::Dac
        };
        Self {
            interval,
            decoration,
        }
    }

    /// Addition keeps the weaker decoration of the operands.
    #[must_use]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            interval: self.interval.add(rhs.interval),
            decoration: self.decoration.min_decor(rhs.decoration),
        }
    }

    /// Subtraction keeps the weaker decoration of the operands.
    #[must_use]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            interval: self.interval.sub(rhs.interval),
            decoration: self.decoration.min_decor(rhs.decoration),
        }
    }

    /// Multiplication keeps the weaker decoration of the operands.
    #[must_use]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            interval: self.interval.mul(rhs.interval),
            decoration: self.decoration.min_decor(rhs.decoration),
        }
    }

    /// Hull division; a divisor containing zero demotes the result to `Trv`.
    #[must_use]
    pub fn div(self, rhs: Self) -> Self {
        let mut decoration = self.decoration.min_decor(rhs.decoration);
        if rhs.interval.contains_zero() {
            decoration = Decoration::Trv;
        }
        Self {
            interval: self.interval.div_hull(rhs.interval),
            decoration,
        }
    }

    /// Square root, demoting to `Trv` whenever the domain had to be clipped at zero.
    #[must_use]
    pub fn sqrt(self) -> Self {
        let mut decoration = self.decoration;
        if self.interval.lo() < 0.0 {
            decoration = decoration.min_decor(Decoration::Trv);
        }
        Self {
            interval: self.interval.sqrt_tight(),
            decoration,
        }
    }

    /// Square, demoting to `Trv` when the interval is unbounded (the result may overflow).
    #[must_use]
    pub fn sqr(self) -> Self {
        let mut decoration = self.decoration;
        if !self.interval.is_bounded() {
            decoration = decoration.min_decor(Decoration::Trv);
        }
        Self {
            interval: self.interval.sqr(),
            decoration,
        }
    }

    /// Natural logarithm, demoting to `Trv` whenever the domain had to be clipped.
    #[must_use]
    pub fn log(self) -> Self {
        let mut decoration = self.decoration;
        if self.interval.lo() <= 0.0 {
            decoration = decoration.min_decor(Decoration::Trv);
        }
        Self {
            interval: self.interval.log_tight(),
            decoration,
        }
    }

    /// Exponential; `exp` is entire and continuous, so the decoration is inherited unchanged.
    #[must_use]
    pub fn exp(self) -> Self {
        Self {
            interval: self.interval.exp(),
            decoration: self.decoration,
        }
    }
}
