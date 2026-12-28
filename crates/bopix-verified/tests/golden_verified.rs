//! Golden vectors `G-VF-01..30` and deterministic property tests for `bopix-verified`.
//!
//! The suite exercises the IEEE 754 bit primitives, Dekker/Knuth error-free transformations,
//! IEEE 1788-2015 set-based interval arithmetic, and software double-double arithmetic. All
//! randomness comes from a local `SplitMix64` generator so the tests are reproducible without any
//! external crate.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::indexing_slicing
)]

use core::cmp::Ordering;

use bopix_verified::{
    DD128, DecoratedInterval, Decoration, ExtendedDiv, IntervalF64, VELTKAMP_SPLITTER,
    next_down_f64, next_up_f64, quick_two_sum, sqrt_f64, sqrt_residual, two_prod_exact, two_sum,
    veltkamp_split, verify_eft_canary,
};

/// Bit pattern of the smallest positive subnormal, `2^-1074`.
const TINY_BITS: u64 = 1;
/// Bit pattern of `2^-53`.
const TWO_NEG_53_BITS: u64 = 0x3CA0_0000_0000_0000;
/// Bit pattern of `2^-52`.
const TWO_NEG_52_BITS: u64 = 0x3CB0_0000_0000_0000;
/// Bit pattern of `2^-104`.
const TWO_NEG_104_BITS: u64 = 0x3970_0000_0000_0000;
/// Bit pattern of the binary64 rounding of `π`.
const PI_BITS: u64 = 0x4009_21FB_5444_2D18;
/// Bit pattern of the binary64 rounding of `e`.
const E_BITS: u64 = 0x4005_BF0A_8B14_5769;
/// Bit pattern of the binary64 rounding of `exp(2.0)` (exact IEEE binary64, Miri-safe).
const EXP_2_BITS: u64 = 0x401D_8E64_B8D4_DDAE;
/// Bit pattern of the binary64 rounding of `ln(100.0)` (exact IEEE binary64, Miri-safe).
const LN_100_BITS: u64 = 0x4012_6BB1_BBB5_5516;
/// Bit pattern of the quiet NaN flag in IEEE 754 binary64.
const QUIET_NAN_BIT: u64 = 0x0008_0000_0000_0000;

fn interval(lo: f64, hi: f64) -> IntervalF64 {
    IntervalF64::new(lo, hi).unwrap()
}

fn point(x: f64) -> IntervalF64 {
    IntervalF64::point(x).unwrap()
}

fn tiny() -> f64 {
    f64::from_bits(TINY_BITS)
}

#[test]
fn g_vf_01_eft_canary() {
    assert_eq!(verify_eft_canary(), Ok(()));
}

#[test]
fn g_vf_02_next_up_down_bit_patterns() {
    let neg_max = -f64::MAX;
    let neg_tiny = -tiny();

    // next_up
    assert_eq!(next_up_f64(f64::NEG_INFINITY).to_bits(), neg_max.to_bits());
    assert_eq!(next_up_f64(neg_max).to_bits(), neg_max.to_bits() - 1);
    assert_eq!(next_up_f64(neg_tiny).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(next_up_f64(-0.0).to_bits(), TINY_BITS);
    assert_eq!(next_up_f64(0.0).to_bits(), TINY_BITS);
    assert_eq!(next_up_f64(tiny()).to_bits(), TINY_BITS + 1);
    assert_eq!(next_up_f64(1.0).to_bits(), 1.0_f64.to_bits() + 1);
    assert_eq!(next_up_f64(f64::MAX), f64::INFINITY);
    assert_eq!(next_up_f64(f64::INFINITY), f64::INFINITY);
    assert!(next_up_f64(f64::NAN).is_nan());

    // next_down
    assert_eq!(next_down_f64(f64::INFINITY), f64::MAX);
    assert_eq!(next_down_f64(f64::MAX).to_bits(), f64::MAX.to_bits() - 1);
    assert_eq!(next_down_f64(tiny()).to_bits(), 0);
    assert_eq!(next_down_f64(0.0).to_bits(), (-tiny()).to_bits());
    assert_eq!(next_down_f64(-0.0).to_bits(), (-tiny()).to_bits());
    assert_eq!(
        next_down_f64(neg_tiny).to_bits(),
        (-f64::from_bits(2)).to_bits()
    );
    assert_eq!(next_down_f64(1.0).to_bits(), 0x3FEF_FFFF_FFFF_FFFF);
    assert_eq!(next_down_f64(neg_max), f64::NEG_INFINITY);
    assert_eq!(next_down_f64(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert!(next_down_f64(f64::NAN).is_nan());

    // `next_down(x) == -next_up(-x)` bit-for-bit on the sign cases.
    for x in [
        f64::NEG_INFINITY,
        neg_max,
        neg_tiny,
        -0.0,
        0.0,
        tiny(),
        1.0,
        f64::MAX,
        f64::INFINITY,
    ] {
        assert_eq!(next_down_f64(x).to_bits(), (-next_up_f64(-x)).to_bits());
    }
}

#[test]
fn g_vf_03_sqrt_bit_identical_to_std() {
    let mut samples: Vec<f64> = Vec::new();
    for exponent in -1074_i32..=1023 {
        if exponent >= -1022 {
            let base = f64::from_bits(((exponent + 1023) as u64) << 52);
            samples.push(base);
            samples.push(base * 1.5);
            samples.push(base * 0.75);
        } else {
            let shift = -exponent - 1022;
            if shift < 53 {
                let base = f64::from_bits(1_u64 << (52 - shift));
                samples.push(base);
                samples.push(base * 1.5);
            }
        }
    }
    samples.push(f64::MAX);
    samples.push(f64::MIN_POSITIVE);
    samples.push(tiny());
    for prime in [2_u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47] {
        samples.push(prime as f64);
        samples.push(1.0 / prime as f64);
    }
    for value in samples {
        if value > 0.0 && value.is_finite() {
            assert_eq!(
                sqrt_f64(value).to_bits(),
                value.sqrt().to_bits(),
                "sqrt mismatch for {value:e}"
            );
        }
    }

    // Special values.
    assert_eq!(sqrt_f64(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(sqrt_f64(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert!(sqrt_f64(-1.0).is_nan());
    assert!(sqrt_f64(f64::NEG_INFINITY).is_nan());
    assert_eq!(sqrt_f64(f64::INFINITY), f64::INFINITY);
    assert!(sqrt_f64(f64::NAN).is_nan());
}

#[test]
fn g_vf_04_two_sum_exact() {
    let two_neg_53 = f64::from_bits(TWO_NEG_53_BITS);
    assert_eq!(two_sum(1.0, two_neg_53), (1.0, two_neg_53));
    assert_eq!(two_sum(1.0e20, 1.0), (1.0e20, 1.0));
    // quick_two_sum requires |a| >= |b|.
    assert_eq!(quick_two_sum(1.0e20, 1.0), (1.0e20, 1.0));
}

#[test]
fn g_vf_05_two_prod_exact_residual() {
    let a = 1.0 + f64::from_bits(TWO_NEG_52_BITS);
    let (product, error) = two_prod_exact(a, a).unwrap();
    assert_eq!(
        product.to_bits(),
        (1.0 + 2.0 * f64::from_bits(TWO_NEG_52_BITS)).to_bits()
    );
    assert_eq!(error.to_bits(), TWO_NEG_104_BITS);
    assert_eq!(error, f64::from_bits(TWO_NEG_104_BITS));
}

#[test]
fn g_vf_06_two_prod_extreme_exponents() {
    // Overflow and underflow are rejected cleanly instead of yielding NaN.
    assert!(two_prod_exact(1.0e200, 1.0e200).is_none());
    assert!(two_prod_exact(1.0e-300, 1.0e-20).is_none());

    // Extreme but representable products still produce a usable exact residual.
    let (product, error) = two_prod_exact(1.0e150, 1.0e-150).unwrap();
    assert_eq!(product, 1.0);
    assert!(product.is_finite() && error.is_finite());
    assert!(!product.is_nan() && !error.is_nan());

    let (large_product, large_error) = two_prod_exact(1.0e300, 1.0e-290).unwrap();
    assert_eq!(large_product, 1.0e300 * 1.0e-290);
    assert!(large_product > 1.0e10 && large_product < 1.0001e10);
    assert!(large_product.is_finite() && large_error.is_finite());
    assert!(!large_product.is_nan() && !large_error.is_nan());
}

#[test]
fn g_vf_07_invalid_interval_bounds() {
    for (lo, hi) in [
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
        (f64::INFINITY, 1.0),
        (1.0, f64::NEG_INFINITY),
    ] {
        let result = IntervalF64::new(lo, hi);
        assert!(matches!(
            result,
            Err(bopix_verified::VerifiedError::InvalidIntervalBounds { .. })
        ));
        if let Err(error) = result {
            assert_eq!(format!("{}", error.code()), "E0551");
        }
    }
    // Canonical constructors still accept the valid extremes.
    assert!(IntervalF64::new(f64::NEG_INFINITY, f64::INFINITY).is_ok());
}

#[test]
fn g_vf_08_exact_integer_arithmetic() {
    assert_eq!(
        interval(1.0, 1.0).add(interval(2.0, 2.0)),
        interval(3.0, 3.0)
    );
    assert_eq!(
        interval(3.0, 3.0).mul(interval(4.0, 4.0)),
        interval(12.0, 12.0)
    );
    assert_eq!(
        interval(6.0, 6.0).div_strict(interval(2.0, 2.0)).unwrap(),
        interval(3.0, 3.0)
    );
    assert_eq!(interval(3.0, 3.0).wid(), 0.0);
    assert_eq!(interval(12.0, 12.0).wid(), 0.0);
    assert_eq!(interval(3.0, 3.0).wid(), 0.0);
}

#[test]
fn g_vf_09_division_one_ulp_enclosure_n26() {
    let quotient = interval(1.0, 1.0).div_strict(interval(3.0, 3.0)).unwrap();
    assert_eq!(quotient.lo().to_bits(), 0x3FD5_5555_5555_5555);
    assert_eq!(quotient.hi().to_bits(), 0x3FD5_5555_5555_5556);
    assert_eq!(quotient.hi(), next_up_f64(quotient.lo()));
    // The exact rational 1/3 lies strictly between the two f64 endpoints: 3*lo < 1 < 3*hi.
    let three = DD128::from_f64(3.0);
    assert_eq!(
        DD128::from_f64(quotient.lo())
            .mul(three)
            .partial_cmp(&DD128::ONE),
        Some(Ordering::Less)
    );
    assert_eq!(
        DD128::from_f64(quotient.hi())
            .mul(three)
            .partial_cmp(&DD128::ONE),
        Some(Ordering::Greater)
    );
}

#[test]
fn g_vf_10_zero_times_entire_is_zero() {
    assert_eq!(
        IntervalF64::ZERO.mul(IntervalF64::ENTIRE),
        IntervalF64::ZERO
    );
    assert_eq!(
        IntervalF64::ENTIRE.mul(IntervalF64::ZERO),
        IntervalF64::ZERO
    );
    assert_eq!(
        interval(0.0, 0.0).mul(interval(-1.0, 1.0)),
        IntervalF64::ZERO
    );
}

#[test]
fn g_vf_11_nine_sign_classes_multiplication() {
    let negative = interval(-3.0, -2.0);
    let mixed = interval(-1.0, 2.0);
    let positive = interval(2.0, 3.0);

    assert_eq!(negative.mul(negative), interval(4.0, 9.0));
    assert_eq!(negative.mul(mixed), interval(-6.0, 3.0));
    assert_eq!(negative.mul(positive), interval(-9.0, -4.0));
    assert_eq!(mixed.mul(negative), interval(-6.0, 3.0));
    assert_eq!(mixed.mul(mixed), interval(-2.0, 4.0));
    assert_eq!(mixed.mul(positive), interval(-3.0, 6.0));
    assert_eq!(positive.mul(negative), interval(-9.0, -4.0));
    assert_eq!(positive.mul(mixed), interval(-3.0, 6.0));
    assert_eq!(positive.mul(positive), interval(4.0, 9.0));
}

#[test]
fn g_vf_12_square_tighter_than_mul() {
    let range = interval(-2.0, 3.0);
    assert_eq!(range.sqr(), interval(0.0, 9.0));
    assert_eq!(range.mul(range), interval(-6.0, 9.0));
    assert!(range.sqr().is_subset_of(range.mul(range)));
    assert!(range.sqr().wid() < range.mul(range).wid());
}

#[test]
fn g_vf_13_strict_division_through_zero() {
    let result = interval(1.0, 2.0).div_strict(interval(-1.0, 1.0));
    assert!(matches!(
        result,
        Err(bopix_verified::VerifiedError::DivisionByZeroInterval)
    ));
    if let Err(error) = result {
        assert_eq!(format!("{}", error.code()), "E0552");
    }
}

#[test]
fn g_vf_14_extended_division_split() {
    let result = interval(1.0, 1.0).div_extended(interval(-1.0, 2.0));
    assert_eq!(
        result,
        ExtendedDiv::Split(
            interval(f64::NEG_INFINITY, -1.0),
            interval(0.5, f64::INFINITY)
        )
    );
    if let ExtendedDiv::Split(left, right) = result {
        assert!(left.hi() <= 0.0);
        assert!(right.lo() >= 0.0);
    }
}

#[test]
fn g_vf_15_extended_division_one_sided_and_empty() {
    assert_eq!(
        interval(1.0, 1.0).div_extended(interval(0.0, 2.0)),
        ExtendedDiv::Single(interval(0.5, f64::INFINITY))
    );
    assert_eq!(
        interval(0.0, 0.0).div_extended(interval(0.0, 0.0)),
        ExtendedDiv::Empty
    );
    assert_eq!(
        interval(0.0, 0.0).div_extended(interval(0.0, 2.0)),
        ExtendedDiv::Single(IntervalF64::ZERO)
    );
    // Negative numerator flips the rays and keeps them ordered.
    assert_eq!(
        interval(-1.0, -1.0).div_extended(interval(-1.0, 2.0)),
        ExtendedDiv::Split(
            interval(f64::NEG_INFINITY, -0.5),
            interval(1.0, f64::INFINITY)
        )
    );
}

#[test]
fn g_vf_16_overflow_product() {
    let result = interval(1.0e200, 1.0e200).mul(interval(1.0e200, 1.0e200));
    assert_eq!(result, interval(f64::MAX, f64::INFINITY));
}

#[test]
fn g_vf_17_subnormal_underflow_product() {
    let result = interval(1.0e-200, 1.0e-200).mul(interval(1.0e-200, 1.0e-200));
    assert_eq!(result, interval(0.0, tiny()));
}

#[test]
fn g_vf_18_sqrt_domain() {
    assert_eq!(interval(-4.0, 9.0).sqrt_tight(), interval(0.0, 3.0));
    let strict = interval(-4.0, 9.0).sqrt_strict();
    assert!(matches!(
        strict,
        Err(bopix_verified::VerifiedError::DomainError { op: "sqrt" })
    ));
    if let Err(error) = strict {
        assert_eq!(format!("{}", error.code()), "E0553");
    }
    assert_eq!(point(9.0).sqrt_tight(), point(3.0));
    assert_eq!(point(2.25).sqrt_tight(), point(1.5));
    // Non-perfect square: exact 1-ULP enclosure around the real root.
    let root_two = point(2.0).sqrt_tight();
    let r = 2.0_f64.sqrt();
    assert!(root_two.lo() <= r && r <= root_two.hi());
    assert_eq!(root_two.hi(), next_up_f64(root_two.lo()));
    assert!(sqrt_residual(2.0, root_two.lo()).unwrap() > 0.0);
    assert!(sqrt_residual(2.0, root_two.hi()).unwrap() < 0.0);
}

#[test]
fn g_vf_19_pown() {
    assert_eq!(interval(-2.0, 3.0).pown(2).unwrap(), interval(0.0, 9.0));
    assert_eq!(interval(-2.0, 3.0).pown(3).unwrap(), interval(-8.0, 27.0));
    assert_eq!(point(2.0).pown(-1).unwrap(), point(0.5));
    assert_eq!(interval(-3.0, -2.0).pown(2).unwrap(), interval(4.0, 9.0));
    assert!(matches!(
        interval(-1.0, 1.0).pown(-2),
        Err(bopix_verified::VerifiedError::DivisionByZeroInterval)
    ));
    // `i32::MIN` must not overflow when taking the absolute exponent.
    let extreme = point(1.0).pown(i32::MIN).unwrap();
    assert_eq!(extreme, point(1.0));
}

#[test]
fn g_vf_20_decorated_interval_lattice() {
    assert!(Decoration::Com > Decoration::Dac);
    assert!(Decoration::Dac > Decoration::Def);
    assert!(Decoration::Def > Decoration::Trv);
    assert!(Decoration::Trv > Decoration::Ill);
    assert_eq!(Decoration::Com.min_decor(Decoration::Def), Decoration::Def);

    let common = DecoratedInterval::common(interval(1.0, 2.0));
    assert_eq!(common.decoration, Decoration::Com);
    let unbounded = DecoratedInterval::common(IntervalF64::ENTIRE);
    assert_eq!(unbounded.decoration, Decoration::Dac);

    // Multiplication propagates the weaker decoration (Com ⊓ Dac = Dac).
    let dac = DecoratedInterval {
        interval: interval(1.0, 2.0),
        decoration: Decoration::Dac,
    };
    assert_eq!(common.mul(dac).decoration, Decoration::Dac);

    // Division touching zero demotes to Trv.
    let zero_divisor = DecoratedInterval::common(interval(-1.0, 1.0));
    let divided = common.div(zero_divisor);
    assert_eq!(divided.decoration, Decoration::Trv);
    assert_eq!(divided.interval, IntervalF64::ENTIRE);

    // Domain clipping in sqrt demotes to Trv.
    let clipped = DecoratedInterval::common(interval(-4.0, 9.0));
    let root = clipped.sqrt();
    assert_eq!(root.decoration, Decoration::Trv);
    assert_eq!(root.interval, interval(0.0, 3.0));

    // log clipping below zero demotes to Trv.
    let logged = DecoratedInterval::common(interval(0.0, 1.0)).log();
    assert_eq!(logged.decoration, Decoration::Trv);
    assert_eq!(logged.interval, interval(f64::NEG_INFINITY, 0.0));

    // exp is entire, so the decoration is inherited unchanged.
    assert_eq!(common.exp().decoration, Decoration::Com);
}

#[test]
fn g_vf_21_certified_transcendentals() {
    let sin_wide = interval(0.0, 4.0).sin();
    assert!(sin_wide.contains(1.0));
    assert!(sin_wide.contains(0.0));
    assert!(sin_wide.lo() < 0.0);

    let cos_wide = interval(0.0, 4.0).cos();
    assert!(cos_wide.contains(-1.0));
    assert!(cos_wide.hi() <= 1.0);

    // Wide/infinite fallbacks are safe enclosures.
    assert_eq!(interval(0.0, 100.0).sin(), interval(-1.0, 1.0));
    assert_eq!(IntervalF64::ENTIRE.sin(), interval(-1.0, 1.0));
    assert_eq!(IntervalF64::ENTIRE.cos(), interval(-1.0, 1.0));

    // Self-consistency: every point interval contains the DD128 point evaluation.
    let points = [
        -3.0_f64, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 10.0, 100.0, 1000.0,
    ];
    for x in points {
        let xd = DD128::from_f64(x);
        for (interval_value, dd_value) in [
            (point(x).sin(), xd.sin()),
            (point(x).cos(), xd.cos()),
            (point(x).exp(), xd.exp()),
        ] {
            let dd_enclosure = dd_value.to_interval_f64();
            assert!(
                dd_enclosure.is_subset_of(interval_value),
                "DD128 enclosure escaped interval evaluation at x={x}"
            );
        }
        if x > 0.0 {
            let iv = point(x).log_tight();
            assert!(xd.log().to_interval_f64().is_subset_of(iv));
        }
    }

    // Monotone wide intervals.
    let exp_wide = interval(0.0, 2.0).exp();
    assert_eq!(exp_wide.lo(), 1.0);
    assert!(exp_wide.contains(core::f64::consts::E));
    assert!(exp_wide.hi() >= f64::from_bits(EXP_2_BITS));
    let exp_entire = IntervalF64::ENTIRE.exp();
    assert_eq!(exp_entire, interval(0.0, f64::INFINITY));
    let exp_neg_inf = interval(f64::NEG_INFINITY, -745.5).exp();
    assert_eq!(exp_neg_inf, interval(0.0, tiny()));

    let log_wide = interval(1.0, 100.0).log_tight();
    assert_eq!(log_wide.lo(), 0.0);
    assert!(log_wide.contains(f64::from_bits(LN_100_BITS)));
    let log_entire = interval(-5.0, f64::INFINITY).log_tight();
    assert_eq!(log_entire, IntervalF64::ENTIRE);
    assert_eq!(interval(-2.0, 0.0).log_tight(), IntervalF64::EMPTY);
    assert!(matches!(
        interval(-1.0, 2.0).log_strict(),
        Err(bopix_verified::VerifiedError::DomainError { op: "log" })
    ));

    // Fixed-point enclosure of a known value: `exp(0) == 1` exactly.
    assert_eq!(point(0.0).exp(), point(1.0));
    assert_eq!(point(1.0).log_tight(), point(0.0));
}

#[test]
fn g_vf_22_midpoint_no_overflow() {
    let mid = interval(-1.0e308, 1.0e308).mid();
    assert_eq!(mid, 0.0);
    assert_eq!(IntervalF64::ENTIRE.mid(), 0.0);
    assert_eq!(interval(f64::NEG_INFINITY, 5.0).mid(), 5.0);
    assert_eq!(interval(5.0, f64::INFINITY).mid(), 5.0);
    assert!(IntervalF64::EMPTY.mid().is_nan());
}

#[test]
fn g_vf_23_dd128_cancellation_n27() {
    let head = DD128::from_f64(1.0e20);
    let result = head.add(DD128::ONE).sub(head);
    assert_eq!(result, DD128::ONE);
    assert_eq!(result.hi(), 1.0);
    assert_eq!(result.lo(), 0.0);
    assert!(result.is_canonical());
}

#[test]
fn g_vf_24_dd128_integer_exactness() {
    let max_i64 = DD128::from_i64(i64::MAX);
    assert_eq!(max_i64.hi(), 9_223_372_036_854_775_808.0);
    assert_eq!(max_i64.lo(), -1.0);
    assert!(max_i64.is_canonical());

    let min_i64 = DD128::from_i64(i64::MIN);
    assert_eq!(min_i64.hi(), -9_223_372_036_854_775_808.0);
    assert_eq!(min_i64.lo(), 0.0);

    let max_u64 = DD128::from_u64(u64::MAX);
    assert_eq!(max_u64.hi(), 18_446_744_073_709_551_616.0);
    assert_eq!(max_u64.lo(), -1.0);
    assert!(max_u64.is_canonical());

    // Reconstruct through exact integer arithmetic for several values with > 53 bits.
    for value in [
        0_u64,
        1,
        (1_u64 << 53) + 1,
        0x1234_5678_9ABC_DEF0,
        u64::MAX,
        i64::MIN as u64,
    ] {
        let pair = DD128::from_u64(value);
        let reconstructed = (pair.hi() as i128) + (pair.lo() as i128);
        assert_eq!(reconstructed, i128::from(value));
    }
    for value in [
        i64::MIN,
        -1,
        0,
        (1_i64 << 53) + 1,
        -0x1234_5678_9ABC_DEF0,
        i64::MAX,
    ] {
        let pair = DD128::from_i64(value);
        let reconstructed = (pair.hi() as i128) + (pair.lo() as i128);
        assert_eq!(reconstructed, i128::from(value));
    }
}

#[test]
fn g_vf_25_dd128_third_times_three() {
    let three = DD128::from_f64(3.0);
    let error = DD128::ONE.div(three).mul(three).sub(DD128::ONE);
    assert!(error.hi().abs() < 1.0e-31);
    assert!(error.lo().abs() < 1.0e-31);
}

#[test]
fn g_vf_26_dd128_sqrt_two_squared() {
    let sqrt_two = DD128::from_f64(2.0).sqrt();
    let error = sqrt_two.mul(sqrt_two).sub(DD128::from_f64(2.0));
    assert!(error.hi().abs() < 1.0e-31);
    assert!(error.lo().abs() < 1.0e-31);
    assert_eq!(sqrt_two.hi().to_bits(), 2.0_f64.sqrt().to_bits());
}

#[test]
fn g_vf_27_dd128_trig_identity() {
    for x in [0.1_f64, 1.0, 10.0, 100.0, 1000.0] {
        let value = DD128::from_f64(x);
        let s = value.sin();
        let c = value.cos();
        let error = s.mul(s).add(c.mul(c)).sub(DD128::ONE);
        assert!(
            error.hi().abs() < 1.0e-30 && error.lo().abs() < 1.0e-30,
            "trig identity error for x={x}: hi={:e} lo={:e}",
            error.hi(),
            error.lo()
        );
    }
}

#[test]
fn g_vf_28_dd128_exp_log_round_trip() {
    for x in [0.01_f64, 2.0, 100.0, 1.0e10] {
        let value = DD128::from_f64(x);
        let result = value.log().exp();
        let error = result.sub(value);
        let tolerance = 1.0e-30 * x;
        assert!(
            error.hi().abs() < tolerance && error.lo().abs() < tolerance,
            "exp(log(x)) relative error for x={x}: hi={:e} lo={:e}",
            error.hi(),
            error.lo()
        );
    }
}

#[test]
fn g_vf_29_dd128_decimal_round_trip() {
    let text = DD128::PI.to_decimal_string(32);
    assert!(
        text.starts_with("3.1415926535897932384626433832795"),
        "unexpected PI rendering: {text}"
    );
    let parsed = DD128::from_decimal_str(&text).unwrap();
    // The 32-decimal rendering round-trips to within one double-double ulp of PI.
    let error = parsed.sub(DD128::PI);
    assert!(error.hi().abs() <= 1.0e-31);
    assert!(error.lo().abs() <= 1.0e-31);

    // Exact decimal round trips.
    for (literal, precision, expected) in [
        ("1.5", 1, "1.5"),
        ("-0.25", 2, "-0.25"),
        ("1000", 0, "1000"),
        ("0.6", 0, "1"),
        ("0.4", 0, "0"),
        ("0.06", 1, "0.1"),
        ("0.004", 2, "0.00"),
        ("9.995", 2, "10.00"),
        ("1.25e2", 1, "125.0"),
    ] {
        let value = DD128::from_decimal_str(literal).unwrap();
        assert_eq!(
            value.to_decimal_string(precision),
            expected,
            "literal {literal}"
        );
    }

    // Malformed literals are rejected with E0555, overflow with E0556.
    for bad in [
        "", ".", "e5", "1e", "1e+", "1..2", "1x", "1.2.3", "+", "1e5x",
    ] {
        let error = DD128::from_decimal_str(bad).unwrap_err();
        assert_eq!(format!("{}", error.code()), "E0555", "literal {bad:?}");
    }
    let overflow = DD128::from_decimal_str("1e999999").unwrap_err();
    assert_eq!(format!("{}", overflow.code()), "E0556");
}

#[test]
fn g_vf_30_layout_and_conversion() {
    assert_eq!(core::mem::size_of::<IntervalF64>(), 16);
    assert_eq!(core::mem::align_of::<IntervalF64>(), 8);
    assert_eq!(core::mem::size_of::<DD128>(), 16);
    assert_eq!(core::mem::align_of::<DD128>(), 8);

    // Little-endian wire layout [lo, hi] / [hi, lo].
    let iv = interval(-1.5, 2.5);
    let mut expected_iv = [0_u8; 16];
    expected_iv[..8].copy_from_slice(&(-1.5_f64).to_le_bytes());
    expected_iv[8..].copy_from_slice(&2.5_f64.to_le_bytes());
    assert_eq!(iv.to_le_bytes(), expected_iv);
    assert_eq!(IntervalF64::from_le_bytes(iv.to_le_bytes()).unwrap(), iv);

    let dd = DD128::from_f64(1.5).add(DD128::from_f64(2.5));
    let mut expected_dd = [0_u8; 16];
    expected_dd[..8].copy_from_slice(&dd.hi().to_le_bytes());
    expected_dd[8..].copy_from_slice(&dd.lo().to_le_bytes());
    assert_eq!(dd.to_le_bytes(), expected_dd);
    assert_eq!(DD128::from_le_bytes(dd.to_le_bytes()), dd);

    // to_interval_f64() produces an exact 0-ULP interval for representable values and a 1-ULP
    // enclosure for values with a nonzero tail.
    let exact = DD128::from_f64(3.0);
    assert_eq!(exact.to_interval_f64(), point(3.0));

    let tail = f64::from_bits(TWO_NEG_60_BITS);
    let value = DD128::from_f64(1.0).add(DD128::from_f64(tail));
    assert_eq!(value.hi(), 1.0);
    assert_eq!(value.lo(), tail);
    let enclosure = value.to_interval_f64();
    assert_eq!(enclosure.lo(), 1.0);
    assert_eq!(enclosure.hi(), next_up_f64(1.0));
    assert_eq!(enclosure.hi(), next_up_f64(enclosure.lo()));
    assert!(enclosure.contains(1.0 + tail));
    assert!(enclosure.contains(value.hi()));
    // The exact real `1 + 2^-60` lies strictly inside `(1, next_up(1))`.
    assert!(tail > 0.0 && tail < next_up_f64(1.0) - 1.0);
    assert!(1.0 + tail >= enclosure.lo() && 1.0 + tail < enclosure.hi());
}

/// Bit pattern of `2^-60` (used to create a nonzero double-double tail at `1.0`).
const TWO_NEG_60_BITS: u64 = 0x3C30_0000_0000_0000;

/// Local deterministic `SplitMix64` generator for the property tests.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Random finite nonzero `f64` with an exponent in the safe arithmetic window.
    fn next_moderate(&mut self) -> f64 {
        let raw = self.next_u64();
        let sign = raw & 0x8000_0000_0000_0000;
        // Biased exponent in 600..=1400 keeps products and residuals normal.
        let exponent = 600_u64 + (raw % 800);
        let fraction = self.next_u64() & 0x000F_FFFF_FFFF_FFFF;
        f64::from_bits(sign | (exponent << 52) | fraction)
    }

    /// Random finite nonzero `f64` spanning the full exponent range.
    fn next_full_range(&mut self) -> f64 {
        loop {
            let bits = self.next_u64();
            let exponent = (bits >> 52) & 0x7FF;
            if exponent != 0x7FF {
                let value = f64::from_bits(bits);
                if value != 0.0 {
                    return value;
                }
            }
        }
    }
}

#[test]
fn property_5000_cases() {
    let mut rng = SplitMix64::new(0x0123_4567_89AB_CDEF);
    let two_neg_53 = f64::from_bits(TWO_NEG_53_BITS);

    for _ in 0..5_000 {
        // 1. next_up / next_down consistency over the full exponent range.
        let full = rng.next_full_range();
        if full.is_finite() {
            let up = next_up_f64(full);
            assert!(up > full);
            assert_eq!(next_down_f64(up).to_bits(), full.to_bits());
            assert_eq!(next_up_f64(next_down_f64(full)).to_bits(), full.to_bits());
        }

        // 2. sqrt_f64 bit-exact against the hardware/std implementation.
        let raw = rng.next_u64();
        let magnitude = raw & 0x7FFF_FFFF_FFFF_FFFF;
        let exponent = magnitude >> 52;
        if exponent != 0x7FF && magnitude != 0 {
            let positive = f64::from_bits(magnitude);
            assert_eq!(sqrt_f64(positive).to_bits(), positive.sqrt().to_bits());
        }

        // 3. TwoSum exactness on full-range operands when the sum stays finite.
        let other_full = rng.next_full_range();
        let sum = full + other_full;
        if sum.is_finite() {
            let (head, tail) = two_sum(full, other_full);
            assert_eq!(head.to_bits(), sum.to_bits());
            assert!(tail.is_finite());
            let reconstructed = DD128::from_raw_pair(head, tail);
            let dd_sum = DD128::from_f64(full).add(DD128::from_f64(other_full));
            assert_eq!(reconstructed, dd_sum);
            assert!(reconstructed.is_canonical());
            // Knuth's small-addend law exercises the exact residual path.
            let scaled = full * two_neg_53;
            let (_, tiny_tail) = two_sum(full, scaled);
            assert!(tiny_tail.is_finite());
        }

        // 4. Moderate-range DD128 and interval arithmetic properties.
        let a = rng.next_moderate();
        let b = rng.next_moderate();
        let da = DD128::from_f64(a);
        let db = DD128::from_f64(b);

        let dd_sum = da.add(db);
        assert!(dd_sum.is_canonical());
        assert!(dd_sum.to_interval_f64().contains(a + b));

        let dd_product = da.mul(db);
        assert!(dd_product.is_canonical());
        let product = a * b;
        if product.is_finite() && product != 0.0 {
            let product_interval = dd_product.to_interval_f64();
            assert!(
                product_interval.contains(product),
                "DD128 product enclosure missed f64 product"
            );
            // `two_prod_exact` must certify moderate products and agree with the rounded head.
            let (head, tail) = two_prod_exact(a, b).unwrap();
            assert_eq!(head.to_bits(), product.to_bits());
            assert!(tail.is_finite());
            assert!(DD128::from_raw_pair(head, tail).is_canonical());
        }

        let dd_quotient = da.div(db);
        assert!(dd_quotient.is_canonical());
        let quotient = a / b;
        if quotient.is_finite() && quotient != 0.0 {
            assert!(dd_quotient.to_interval_f64().contains(quotient));
        }

        // Interval point operations enclose the correctly rounded f64 results.
        let ia = point(a);
        let ib = point(b);
        let sum_interval = ia.add(ib);
        assert!(sum_interval.contains(a + b));
        assert!(sum_interval.wid() <= 2.0 * f64::EPSILON * (a + b).abs() + tiny());
        let difference = ia.sub(ib);
        assert!(difference.contains(a - b));
        let product_interval = ia.mul(ib);
        if product.is_finite() && product != 0.0 {
            assert!(product_interval.contains(product));
        }
        if quotient.is_finite() && quotient != 0.0 {
            assert!(ia.div_strict(ib).unwrap().contains(quotient));
        }

        // Interval multiplication and square monotonicity on general random intervals.
        let c = rng.next_moderate();
        let d = rng.next_moderate();
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let (lo2, hi2) = if c <= d { (c, d) } else { (d, c) };
        let left = interval(lo, hi);
        let right = interval(lo2, hi2);
        let general_product = left.mul(right);
        assert!(general_product.lo() <= general_product.hi());
        let squared = left.sqr();
        assert!(squared.is_subset_of(left.mul(left)));
        assert!(squared.lo() >= 0.0);

        // Hull / intersection laws.
        assert!(left.is_subset_of(left.hull(right)));
        assert!(right.is_subset_of(left.hull(right)));
        let overlap = left.intersect(right);
        assert!(overlap.is_subset_of(left));
        assert!(overlap.is_subset_of(right));
        assert_eq!(left.overlaps(right), !overlap.is_empty());

        // sqrt_tight of a nonnegative interval contains the DD128 roots of both endpoints.
        let abs_lo = lo.abs();
        let abs_hi = hi.abs();
        let (nonneg_lo, nonneg_hi) = if abs_lo <= abs_hi {
            (abs_lo, abs_hi)
        } else {
            (abs_hi, abs_lo)
        };
        let nonneg = interval(nonneg_lo, nonneg_hi);
        let root = nonneg.sqrt_tight();
        assert!(
            DD128::from_f64(nonneg.lo())
                .sqrt()
                .to_interval_f64()
                .is_subset_of(root)
        );
        assert!(
            DD128::from_f64(nonneg.hi())
                .sqrt()
                .to_interval_f64()
                .is_subset_of(root)
        );
    }
}

#[test]
fn property_vs_corner_reference() {
    // 5,000 additional randomized interval multiplications checked against explicit corner
    // evaluation with exact double-double products, covering all sign-class transitions.
    let mut rng = SplitMix64::new(0xFEDC_BA98_7654_3210);
    for _ in 0..5_000 {
        let x1 = rng.next_moderate();
        let x2 = rng.next_moderate();
        let y1 = rng.next_moderate();
        let y2 = rng.next_moderate();
        let (xlo, xhi) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
        let (ylo, yhi) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
        let x = interval(xlo, xhi);
        let y = interval(ylo, yhi);
        let result = x.mul(y);
        for (xa, ya) in [(xlo, ylo), (xlo, yhi), (xhi, ylo), (xhi, yhi)] {
            let exact = DD128::from_f64(xa).mul(DD128::from_f64(ya));
            let enclosure = exact.to_interval_f64();
            assert!(
                enclosure.is_subset_of(result),
                "corner product escaped interval product"
            );
        }
        // Deterministic ordering must agree with total comparison.
        assert_eq!(
            x.lo().partial_cmp(&x.hi()),
            Some(Ordering::Less).or(Some(Ordering::Equal))
        );
    }
}

#[test]
fn edge_hardening_sqrt_midpoint_and_trig_extrema() {
    // A perfect subnormal square keeps a 0-ULP enclosure.
    let perfect = point(tiny()).sqrt_tight();
    assert!(perfect.is_singleton());
    assert_eq!(perfect.lo().to_bits(), (1023_u64 - 537) << 52);
    assert_eq!(perfect.lo() * perfect.lo(), tiny());

    // A non-square subnormal still yields an exact 1-ULP outward enclosure.
    for bits in [3_u64, 5, 0x000F_FFFF_FFFF_FFFF] {
        let value = f64::from_bits(bits);
        let root = point(value).sqrt_tight();
        let rounded = sqrt_f64(value);
        assert_eq!(root.hi(), next_up_f64(root.lo()));
        assert!(root.lo() <= rounded && rounded <= root.hi());
        assert!(root.lo() * root.lo() <= value || root.lo().abs() < 1.0);
        assert!(root.hi() * root.hi() >= value || root.hi().abs() > 1.0);
    }

    // Subnormal midpoints stay inside the interval and produce canonical bisections.
    let tiny_range = interval(tiny(), tiny());
    assert_eq!(tiny_range.mid(), tiny());
    let (left, right) = tiny_range.bisect();
    assert!(left.lo() <= left.hi());
    assert!(right.lo() <= right.hi());
    let subnormal_range = interval(tiny(), f64::from_bits(5));
    let mid = subnormal_range.mid();
    assert!(subnormal_range.contains(mid));

    // Self-consistency and real-range clamping near trigonometric extrema.
    let frac_pi_2 = core::f64::consts::FRAC_PI_2;
    let pi = core::f64::consts::PI;
    let extrema = [
        frac_pi_2,
        next_down_f64(frac_pi_2),
        next_up_f64(frac_pi_2),
        pi,
        next_down_f64(pi),
        next_up_f64(pi),
        1.5 * pi,
        core::f64::consts::TAU,
        -frac_pi_2,
        0.0,
    ];
    for x in extrema {
        let xd = DD128::from_f64(x);
        let sin_interval = point(x).sin();
        let cos_interval = point(x).cos();
        assert!(sin_interval.lo() >= -1.0 && sin_interval.hi() <= 1.0);
        assert!(cos_interval.lo() >= -1.0 && cos_interval.hi() <= 1.0);
        assert!(xd.sin().to_interval_f64().is_subset_of(sin_interval));
        assert!(xd.cos().to_interval_f64().is_subset_of(cos_interval));
    }

    // DD128 overflow saturates to canonical signed infinity and stays canonical.
    let huge = DD128::from_f64(f64::MAX);
    let sum = huge.add(huge);
    assert_eq!(sum.hi(), f64::INFINITY);
    assert_eq!(sum.lo(), 0.0);
    assert!(sum.is_canonical());
    let raw = DD128::from_raw_pair(f64::MAX, f64::MAX);
    assert_eq!(raw.hi(), f64::INFINITY);
    assert_eq!(raw.lo(), 0.0);
    assert!(raw.is_canonical());
}

#[test]
fn eft_split_and_canary_details() {
    // Veltkamp splitter is exactly 2^27 + 1 and reconstructs the operand bit-for-bit.
    assert_eq!(VELTKAMP_SPLITTER, 134_217_729.0);
    assert_eq!(
        VELTKAMP_SPLITTER.to_bits(),
        (1050_u64 << 52) | (1_u64 << 25)
    );
    for value in [
        1.0,
        1.0 + f64::from_bits(TWO_NEG_52_BITS),
        f64::from_bits(PI_BITS),
        f64::from_bits(E_BITS),
        -3.5,
    ] {
        let (hi, lo) = veltkamp_split(value);
        assert_eq!(hi + lo, value);
        let (sum, error) = quick_two_sum(hi, lo);
        assert_eq!(sum, value);
        assert_eq!(error, 0.0);
    }
}

#[test]
fn regression_def_f3_001_div_without_zero_all_sign_classes_and_infinities() {
    // Bounded sign-class cases previously producing tight-wrong or inverted results.
    assert_eq!(
        interval(2.0, 4.0).div_strict(interval(1.0, 2.0)).unwrap(),
        interval(1.0, 4.0)
    );
    assert_eq!(
        interval(-2.0, 4.0).div_strict(interval(1.0, 2.0)).unwrap(),
        interval(-2.0, 4.0)
    );
    assert_eq!(
        interval(-4.0, -2.0)
            .div_strict(interval(-2.0, -1.0))
            .unwrap(),
        interval(1.0, 4.0)
    );
    assert_eq!(
        interval(-2.0, 4.0)
            .div_strict(interval(-2.0, -1.0))
            .unwrap(),
        interval(-4.0, 2.0)
    );
    assert_eq!(
        interval(0.0, 2.0).div_strict(interval(1.0, 2.0)).unwrap(),
        interval(0.0, 2.0)
    );
    assert_eq!(
        interval(-2.0, 0.0)
            .div_strict(interval(-2.0, -1.0))
            .unwrap(),
        interval(0.0, 2.0)
    );
    assert_eq!(
        interval(-4.0, -2.0).div_strict(interval(1.0, 2.0)).unwrap(),
        interval(-4.0, -1.0)
    );
    assert_eq!(
        interval(2.0, 4.0).div_strict(interval(-2.0, -1.0)).unwrap(),
        interval(-4.0, -1.0)
    );
    assert_eq!(
        interval(-2.0, 0.0).div_strict(interval(1.0, 2.0)).unwrap(),
        interval(-2.0, 0.0)
    );
    assert_eq!(
        interval(0.0, 2.0).div_strict(interval(-2.0, -1.0)).unwrap(),
        interval(-2.0, 0.0)
    );
    assert_eq!(interval(2.0, 4.0).pown(-1).unwrap(), interval(0.25, 0.5));

    // Unbounded divisors and ±inf / ±inf limit cases (zero NaN, zero inversion).
    assert_eq!(
        interval(1.0, 2.0)
            .div_strict(interval(1.0, f64::INFINITY))
            .unwrap(),
        interval(0.0, 2.0)
    );
    assert_eq!(
        interval(1.0, f64::INFINITY)
            .div_strict(interval(1.0, f64::INFINITY))
            .unwrap(),
        interval(0.0, f64::INFINITY)
    );
    assert_eq!(
        interval(f64::NEG_INFINITY, -1.0)
            .div_strict(interval(f64::NEG_INFINITY, -1.0))
            .unwrap(),
        interval(0.0, f64::INFINITY)
    );
    assert_eq!(
        interval(1.0, f64::INFINITY)
            .div_strict(interval(f64::NEG_INFINITY, -1.0))
            .unwrap(),
        interval(f64::NEG_INFINITY, 0.0)
    );
    assert_eq!(
        interval(f64::NEG_INFINITY, -1.0)
            .div_strict(interval(1.0, f64::INFINITY))
            .unwrap(),
        interval(f64::NEG_INFINITY, 0.0)
    );
    assert_eq!(
        IntervalF64::ENTIRE
            .div_strict(interval(1.0, f64::INFINITY))
            .unwrap(),
        IntervalF64::ENTIRE
    );
}

#[test]
fn regression_def_f3_003_dd128_decimal_just_below_integer() {
    for (k, eps, expected) in [
        (10.0_f64, 1.0e-20_f64, "9.9999999999999999999900000"),
        (2.0_f64, 1.0e-20_f64, "1.9999999999999999999900000"),
        (9.0_f64, 1.0e-20_f64, "8.9999999999999999999900000"),
        (1.0_f64, 1.0e-20_f64, "0.9999999999999999999900000"),
        (5.0_f64, 1.0e-25_f64, "4.9999999999999999999999999"),
    ] {
        let value = DD128::from_f64(k).sub(DD128::from_f64(eps));
        assert_eq!(value.to_decimal_string(25), expected, "k={k} eps={eps:e}");
    }
}

#[test]
fn regression_def_f3_005_dd128_zero_mantissa_exponent_validation() {
    for bad in ["0e", "0e+", "0eINVALID", "0.0e++1", "0e1x"] {
        let error = DD128::from_decimal_str(bad).unwrap_err();
        assert_eq!(format!("{}", error.code()), "E0555", "literal {bad:?}");
    }
    let overflow = DD128::from_decimal_str("0e999999").unwrap_err();
    assert_eq!(format!("{}", overflow.code()), "E0556");
    // Valid zero with valid exponent remains accepted.
    assert_eq!(DD128::from_decimal_str("0e-5").unwrap(), DD128::ZERO);
    assert_eq!(
        DD128::from_decimal_str("-0e5").unwrap().hi().to_bits(),
        (-0.0_f64).to_bits()
    );
}

#[test]
fn regression_def_f3_006_widened_transcendentals_and_pown() {
    // `(1 + 2^-30)^(2^30)` exact 140-digit bracket: [0x4005BF0A8AE8D954, 0x4005BF0A8AE8D955].
    let base = 1.0_f64 + f64::from_bits(0x3E10_0000_0000_0000);
    let pow_iv = point(base).pown(1 << 30).unwrap();
    assert!(pow_iv.lo() <= f64::from_bits(0x4005_BF0A_8AE8_D954));
    assert!(pow_iv.hi() >= f64::from_bits(0x4005_BF0A_8AE8_D955));

    // Tiny base raised to a large negative power underflows positive -> `[1/hi, +inf]`.
    let recip_underflow = point(1.0e-100).pown(-10).unwrap();
    assert_eq!(recip_underflow.hi(), f64::INFINITY);
    assert!(recip_underflow.lo() > 0.0);

    // `log(2^-1074)` exact 140-digit bracket: [0xC0874385446D71C4, 0xC0874385446D71C3].
    let log_tiny = point(tiny()).log_tight();
    assert!(log_tiny.lo() <= f64::from_bits(0xC087_4385_446D_71C4));
    assert!(log_tiny.hi() >= f64::from_bits(0xC087_4385_446D_71C3));

    // Widened `exp`, `sin`, `cos` strictly enclose their DD128 outputs across scales.
    for x in [0.0_f64, 1.0e-300, 0.5, 2.0, -745.0, 1.0e14] {
        let xd = DD128::from_f64(x);
        if x.abs() <= 709.0 {
            assert!(xd.exp().to_interval_f64().is_subset_of(point(x).exp()));
        }
        assert!(xd.sin().to_interval_f64().is_subset_of(point(x).sin()));
        assert!(xd.cos().to_interval_f64().is_subset_of(point(x).cos()));
    }
}

#[test]
fn regression_def_f3_010_011_012_017_019() {
    // DEF-F3-010: exact 2^-104 EPS bits and signless NaN display.
    assert_eq!(DD128::EPS.hi().to_bits(), TWO_NEG_104_BITS);
    assert_eq!(DD128::EPS.lo().to_bits(), 0);
    assert_eq!(format!("{}", DD128::NAN.neg()), "NaN");

    // DEF-F3-011: signed zero preserved in DD128::div and DD128::sqrt.
    let neg_zero_bits = (-0.0_f64).to_bits();
    assert_eq!(
        DD128::from_f64(-1.0)
            .div(DD128::from_f64(f64::INFINITY))
            .hi()
            .to_bits(),
        neg_zero_bits
    );
    assert_eq!(
        DD128::ONE
            .div(DD128::from_f64(f64::NEG_INFINITY))
            .hi()
            .to_bits(),
        neg_zero_bits
    );
    assert_eq!(DD128::from_f64(-0.0).sqrt().hi().to_bits(), neg_zero_bits);

    // DEF-F3-012: unbounded DecoratedInterval::new caps Com at Dac.
    let unbounded = DecoratedInterval::new(IntervalF64::ENTIRE, Decoration::Com);
    assert_eq!(unbounded.decoration, Decoration::Dac);
    let half_line = DecoratedInterval::new(interval(0.0, f64::INFINITY), Decoration::Com);
    assert_eq!(half_line.decoration, Decoration::Dac);
    assert_eq!(
        DecoratedInterval::new(interval(0.0, 1.0), Decoration::Com).decoration,
        Decoration::Com
    );

    // DEF-F3-019: next_up_f64 / next_down_f64 quiet signaling NaNs.
    let snan = f64::from_bits(0x7FF0_0000_0000_0001);
    let up_snan = next_up_f64(snan);
    let down_snan = next_down_f64(snan);
    assert!(up_snan.is_nan() && (up_snan.to_bits() & QUIET_NAN_BIT) != 0);
    assert!(down_snan.is_nan() && (down_snan.to_bits() & QUIET_NAN_BIT) != 0);
}

fn naive_mul_directed(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    if product.is_nan() {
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
                if product.is_sign_negative() {
                    (-tiny(), 0.0)
                } else {
                    (0.0, tiny())
                }
            } else {
                (next_down_f64(product), next_up_f64(product))
            }
        }
    }
}

fn naive_four_corner_mul(lhs: IntervalF64, rhs: IntervalF64) -> IntervalF64 {
    if lhs.is_empty() || rhs.is_empty() {
        return IntervalF64::EMPTY;
    }
    if lhs == IntervalF64::ZERO || rhs == IntervalF64::ZERO {
        return IntervalF64::ZERO;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for a in [lhs.lo(), lhs.hi()] {
        for b in [rhs.lo(), rhs.hi()] {
            let (c_lo, c_hi) = naive_mul_directed(a, b);
            if c_lo < lo {
                lo = c_lo;
            }
            if c_hi > hi {
                hi = c_hi;
            }
        }
    }
    IntervalF64::new(lo, hi).unwrap()
}

#[test]
fn boost_interval_mul_nine_sign_classes_and_edges() {
    let one_plus = 1.0 + f64::from_bits(TWO_NEG_52_BITS);
    let two_minus = 2.0 - f64::from_bits(TWO_NEG_52_BITS);
    let pow_490 = f64::from_bits(0x5E90_0000_0000_0000);
    let pos_zero_bits = 0.0_f64.to_bits();

    // Representatives covering all 9 sign classes (PP, NN, PN, NP, PZ, ZP, NZ, ZN, ZZ),
    // including inexact mantissas, finite overflow, subnormals, zero-touching rays, and ENTIRE.
    let positives = [
        interval(1.5, 3.25),
        interval(one_plus, two_minus),
        interval(1.0, f64::INFINITY),
        interval(pow_490, f64::MAX),
        interval(tiny(), f64::MIN_POSITIVE),
    ];
    let negatives = [
        interval(-3.25, -1.5),
        interval(-two_minus, -one_plus),
        interval(f64::NEG_INFINITY, -1.0),
        interval(-f64::MAX, -pow_490),
        interval(-f64::MIN_POSITIVE, -tiny()),
    ];
    let zeros = [
        interval(-2.0, 3.0),
        interval(0.0, 2.5),
        interval(-2.5, 0.0),
        interval(0.0, f64::INFINITY),
        interval(f64::NEG_INFINITY, 0.0),
        IntervalF64::ENTIRE,
        interval(-tiny(), tiny()),
    ];

    let mut all: Vec<IntervalF64> = Vec::new();
    all.extend_from_slice(&positives);
    all.extend_from_slice(&negatives);
    all.extend_from_slice(&zeros);

    for &lhs in &all {
        for &rhs in &all {
            let got = lhs.mul(rhs);
            let expected = naive_four_corner_mul(lhs, rhs);
            assert_eq!(got, expected, "mul mismatch for {lhs:?} * {rhs:?}");
            assert_eq!(
                got.lo().to_bits(),
                expected.lo().to_bits(),
                "lo bits mismatch for {lhs:?} * {rhs:?}"
            );
            assert_eq!(
                got.hi().to_bits(),
                expected.hi().to_bits(),
                "hi bits mismatch for {lhs:?} * {rhs:?}"
            );
        }
    }

    // Explicit set-based zero * ENTIRE == [0, 0] with normalised +0.0 bounds.
    let ze = IntervalF64::ZERO.mul(IntervalF64::ENTIRE);
    let ez = IntervalF64::ENTIRE.mul(IntervalF64::ZERO);
    assert_eq!(ze, IntervalF64::ZERO);
    assert_eq!(ez, IntervalF64::ZERO);
    assert_eq!(ze.lo().to_bits(), pos_zero_bits);
    assert_eq!(ze.hi().to_bits(), pos_zero_bits);
    assert_eq!(
        interval(1.0, f64::INFINITY).mul(IntervalF64::ZERO),
        IntervalF64::ZERO
    );
    assert_eq!(
        interval(f64::NEG_INFINITY, -1.0).mul(IntervalF64::ZERO),
        IntervalF64::ZERO
    );

    // Finite overflow preserves tightest finite endpoint.
    assert_eq!(
        point(f64::MAX).mul(point(2.0)),
        interval(f64::MAX, f64::INFINITY)
    );
    assert_eq!(
        point(f64::MAX).mul(point(-2.0)),
        interval(f64::NEG_INFINITY, -f64::MAX)
    );
    assert_eq!(
        interval(-f64::MAX, f64::MAX).mul(point(2.0)),
        IntervalF64::ENTIRE
    );

    // Signed subnormal underflow yields [0, tiny] / [-tiny, 0] with +0.0 normalisation.
    let pos_under = point(tiny()).mul(point(0.5));
    assert_eq!(pos_under.lo().to_bits(), pos_zero_bits);
    assert_eq!(pos_under.hi().to_bits(), TINY_BITS);

    let neg_under = point(tiny()).mul(point(-0.5));
    assert_eq!(neg_under.lo().to_bits(), (-tiny()).to_bits());
    assert_eq!(neg_under.hi().to_bits(), pos_zero_bits);

    let neg_neg_under = point(-tiny()).mul(point(-0.5));
    assert_eq!(neg_neg_under.lo().to_bits(), pos_zero_bits);
    assert_eq!(neg_neg_under.hi().to_bits(), TINY_BITS);

    assert_eq!(
        point(f64::MIN_POSITIVE).mul(point(f64::MIN_POSITIVE)),
        interval(0.0, tiny())
    );
    assert_eq!(
        point(-f64::MIN_POSITIVE).mul(point(f64::MIN_POSITIVE)),
        interval(-tiny(), 0.0)
    );
    assert_eq!(
        interval(-0.5, 0.5).mul(point(tiny())),
        interval(-tiny(), tiny())
    );

    // EMPTY absorbs every operand; ENTIRE absorbs every non-zero, non-empty operand.
    for x in [
        IntervalF64::EMPTY,
        IntervalF64::ZERO,
        IntervalF64::ONE,
        IntervalF64::ENTIRE,
        interval(-3.0, -1.0),
        interval(1.0, f64::INFINITY),
        interval(f64::NEG_INFINITY, -1.0),
    ] {
        assert!(IntervalF64::EMPTY.mul(x).is_empty());
        assert!(x.mul(IntervalF64::EMPTY).is_empty());
        if !x.is_empty() && x != IntervalF64::ZERO {
            assert_eq!(IntervalF64::ENTIRE.mul(x), IntervalF64::ENTIRE);
            assert_eq!(x.mul(IntervalF64::ENTIRE), IntervalF64::ENTIRE);
        }
    }
}

#[test]
fn boost_two_prod_exact_fast_vs_scaled_boundaries() {
    let min_pos = f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
    let max_sub = f64::from_bits(0x000F_FFFF_FFFF_FFFF); // (2 - 2^-51) * 2^-1023
    let sub_one = f64::from_bits(TINY_BITS); // 2^-1074
    let m_neg_996 = f64::from_bits(0x01B0_0000_0000_0001); // (1 + 2^-52) * 2^-996
    let m_neg_995 = f64::from_bits(0x01C0_0000_0000_0001); // (1 + 2^-52) * 2^-995
    let m_neg_480 = f64::from_bits(0x21F0_0000_0000_0001); // (1 + 2^-52) * 2^-480
    let m_neg_460 = f64::from_bits(0x2330_0000_0000_0001); // (1 + 2^-52) * 2^-460
    let m_neg_459 = f64::from_bits(0x2340_0000_0000_0001); // (1 + 2^-52) * 2^-459
    let m_neg_458 = f64::from_bits(0x2350_0000_0000_0001); // (1 + 2^-52) * 2^-458
    let m_pos_490 = f64::from_bits(0x5E90_0000_0000_0001); // (1 + 2^-52) * 2^490
    let m_pos_491 = f64::from_bits(0x5EA0_0000_0000_0001); // (1 + 2^-52) * 2^491
    let m_pos_995 = f64::from_bits(0x7E20_0000_0000_0001); // (1 + 2^-52) * 2^995
    let m_pos_996 = f64::from_bits(0x7E30_0000_0000_0001); // (1 + 2^-52) * 2^996
    let p_pos_996 = f64::from_bits(0x7E30_0000_0000_0000); // 2^996

    // Exact (a, b, expected_head_bits, expected_tail_bits) pairs across fast/scaled boundaries.
    let exact_cases: &[(f64, f64, u64, u64)] = &[
        // Fast-path lower corner: ((1 + 2^-52) * 2^-459)^2 -> tail is exactly f64::MIN_POSITIVE.
        (
            m_neg_459,
            m_neg_459,
            0x0690_0000_0000_0002,
            0x0010_0000_0000_0000,
        ),
        // Just inside lower bound: e = -458 -> tail is 2^-1020.
        (
            m_neg_458,
            m_neg_458,
            0x06B0_0000_0000_0002,
            0x0030_0000_0000_0000,
        ),
        // Cross-boundary (scaled * fast): -460 * -458 -> tail is exactly f64::MIN_POSITIVE.
        (
            m_neg_460,
            m_neg_458,
            0x0690_0000_0000_0002,
            0x0010_0000_0000_0000,
        ),
        // Fast-path upper corner: e = 490 -> head exp 980, tail exp 876.
        (
            m_pos_490,
            m_pos_490,
            0x7D30_0000_0000_0002,
            0x76B0_0000_0000_0000,
        ),
        // Just outside upper bound (scaled path): e = 491 -> head exp 982, tail exp 878.
        (
            m_pos_491,
            m_pos_491,
            0x7D50_0000_0000_0002,
            0x76D0_0000_0000_0000,
        ),
        // Cross-boundary (scaled * fast): -480 * 490 -> head exp 10, tail exp -94.
        (
            m_neg_480,
            m_pos_490,
            0x4090_0000_0000_0002,
            0x3A10_0000_0000_0000,
        ),
        // Cross-boundary (fast * fast corner): -459 * 490 -> head exp 31, tail exp -73.
        (
            m_neg_459,
            m_pos_490,
            0x41E0_0000_0000_0002,
            0x3B60_0000_0000_0000,
        ),
        // Veltkamp split threshold edges 2^995 and 2^996 paired with reciprocals.
        (
            m_neg_995,
            m_pos_995,
            0x3FF0_0000_0000_0002,
            TWO_NEG_104_BITS,
        ),
        (
            m_neg_996,
            m_pos_996,
            0x3FF0_0000_0000_0002,
            TWO_NEG_104_BITS,
        ),
        // f64::MAX edges.
        (f64::MAX, 1.0, 0x7FEF_FFFF_FFFF_FFFF, 0),
        (f64::MAX, min_pos, 0x400F_FFFF_FFFF_FFFF, 0),
        (
            f64::MAX,
            m_neg_996,
            0x41B0_0000_0000_0000,
            0x3E5F_FFFF_FFFF_FFFE,
        ),
        // f64::MIN_POSITIVE and subnormals scaled into the normal range.
        (min_pos, m_pos_996, 0x3E50_0000_0000_0001, 0),
        (sub_one, m_pos_996, 0x3B10_0000_0000_0001, 0),
        (max_sub, p_pos_996, 0x3E4F_FFFF_FFFF_FFFE, 0),
        (
            max_sub,
            m_pos_996,
            0x3E50_0000_0000_0000,
            0xB7D0_0000_0000_0000,
        ),
    ];

    for &(a, b, exp_head, exp_tail) in exact_cases {
        let (head, tail) = two_prod_exact(a, b).unwrap();
        assert_eq!(head.to_bits(), exp_head, "head mismatch for {a:e} * {b:e}");
        assert_eq!(tail.to_bits(), exp_tail, "tail mismatch for {a:e} * {b:e}");
        // Commutativity and sign equivariance.
        let (sym_h, sym_t) = two_prod_exact(b, a).unwrap();
        assert_eq!(sym_h.to_bits(), exp_head);
        assert_eq!(sym_t.to_bits(), exp_tail);
        let (neg_h, neg_t) = two_prod_exact(-a, b).unwrap();
        assert_eq!(neg_h.to_bits(), (-head).to_bits());
        if tail != 0.0 {
            assert_eq!(neg_t.to_bits(), (-tail).to_bits());
        }
        // Consistency with DD128 multiplication.
        let dd = DD128::from_f64(a).mul(DD128::from_f64(b));
        assert_eq!(dd.hi().to_bits(), exp_head);
        assert_eq!(dd.lo().to_bits(), exp_tail);
    }

    // Cases whose product overflows or whose exact residual would be subnormal must return None.
    let rejected_cases: &[(f64, f64)] = &[
        (m_neg_480, m_neg_480),
        (m_neg_460, m_neg_459),
        (m_pos_995, m_pos_995),
        (m_pos_996, m_pos_996),
        (f64::MAX, 2.0),
        (min_pos, min_pos),
        (sub_one, 0.5),
        (max_sub, 0.5),
    ];
    for &(a, b) in rejected_cases {
        assert!(
            two_prod_exact(a, b).is_none(),
            "expected None for {a:e} * {b:e}"
        );
        assert!(
            two_prod_exact(b, a).is_none(),
            "expected symmetric None for {b:e} * {a:e}"
        );
    }
}
