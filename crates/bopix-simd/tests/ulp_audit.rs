//! ULP accuracy audit for the pure-Rust math core (`WP3-B`).
//!
//! Covers the Phase 3 golden cases `G-SM-10` through `G-SM-26` and `G-SM-34`:
//! trigonometric identities and Payne-Hanek huge arguments, exp/log family,
//! inverse trig and hyperbolic functions, rounding, error/gamma/Bessel special
//! functions, ML aggregates, and a 10,000-point `DD128` cross-check.
//! Reference vectors were generated offline with mpmath (60-450 decimal digits);
//! iteration counts shrink under `#[cfg(miri)]` to keep Miri fast.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use bopix_error::SimdError;
use bopix_simd::special as sp;
use bopix_simd::transcendental as tr;
use bopix_simd::{IeeeErrorPolicy, IeeeFlags, enter_ieee_policy};
use bopix_verified::DD128;

/// Maps an `f64` to the monotone integer ordering used for ULP distance.
fn ord_f64(x: f64) -> u64 {
    let b = x.to_bits();
    if (b >> 63) != 0 { !b } else { b | (1u64 << 63) }
}

/// ULP distance between two `f64` values (0 for identical or both-NaN).
fn ulp_f64(a: f64, b: f64) -> u64 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0
    } else if a.is_nan() || b.is_nan() {
        u64::MAX
    } else {
        ord_f64(a).abs_diff(ord_f64(b))
    }
}

/// Monotone integer ordering for `f32` ULP distance.
fn ord_f32(x: f32) -> u32 {
    let b = x.to_bits();
    if (b >> 31) != 0 { !b } else { b | (1u32 << 31) }
}

/// ULP distance between two `f32` values.
fn ulp_f32(a: f32, b: f32) -> u32 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0
    } else if a.is_nan() || b.is_nan() {
        u32::MAX
    } else {
        ord_f32(a).abs_diff(ord_f32(b))
    }
}

/// Asserts `got` is within `max_ulp` of the reference `exp`.
fn check_ulp(label: &str, x: f64, got: f64, exp: f64, max_ulp: u64) {
    let d = ulp_f64(got, exp);
    assert!(
        d <= max_ulp,
        "{label}({x}): got {got:e}, expected {exp:e}, {d} ULP > {max_ulp}"
    );
}

/// Asserts `got` is within `max_ulp` of `exp`, or within `abs_tol` in absolute
/// error when the function value lies near a zero (Bessel/trig zero crossings).
fn check_ulp_or_abs(label: &str, x: f64, got: f64, exp: f64, max_ulp: u64, abs_tol: f64) {
    let d = ulp_f64(got, exp);
    assert!(
        d <= max_ulp || (got - exp).abs() <= abs_tol,
        "{label}({x}): got {got:e}, expected {exp:e}, {d} ULP > {max_ulp}"
    );
}

const EXP_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc05f2ca0da6d13c8),
        f64::from_bits(0x34b1255eb1f49772),
    ),
    (
        f64::from_bits(0x4038920bfc0ac1e0),
        f64::from_bits(0x4225d282cf4e6db6),
    ),
    (
        f64::from_bits(0xc081ea4d66843727),
        f64::from_bits(0x0c3e49069ea446d3),
    ),
    (
        f64::from_bits(0xc02eb72dbac4bbc0),
        f64::from_bits(0x3e8cb572d10e3b81),
    ),
    (
        f64::from_bits(0xc0381567db3eaca0),
        f64::from_bits(0x3dc316d77c533fbc),
    ),
    (
        f64::from_bits(0x4081ce45282aab90),
        f64::from_bits(0x7350455586c84a04),
    ),
    (
        f64::from_bits(0xc07f13752e882863),
        f64::from_bits(0x13196f8d1874d659),
    ),
    (
        f64::from_bits(0x40740a1191d3f7a4),
        f64::from_bits(0x5cd7c1d0448bef7d),
    ),
    (
        f64::from_bits(0xc024000000000000),
        f64::from_bits(0x3f07cd79b5647c9b),
    ),
    (
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0x3fd78b56362cef38),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x4005bf0a8b145769),
    ),
    (
        f64::from_bits(0x4024000000000000),
        f64::from_bits(0x40d5829dcf950560),
    ),
];
#[test]
fn audit_exp_vec() {
    for &(x, y) in EXP_VEC {
        check_ulp("EXP_VEC", x, tr::exp_f64(x), y, 2);
    }
}

const EXPM1_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc026118e067c291a),
        f64::from_bits(0xbfefffde2791a410),
    ),
    (
        f64::from_bits(0xc00839a21755cd70),
        f64::from_bits(0xbfee73763e717e66),
    ),
    (
        f64::from_bits(0xc03223763bfef87c),
        f64::from_bits(0xbfeffffff8e1936e),
    ),
    (
        f64::from_bits(0x401432332c9f86ec),
        f64::from_bits(0x40635bd8555f1d97),
    ),
    (
        f64::from_bits(0xc022a7bbb53c7bf9),
        f64::from_bits(0xbfefff457d58a939),
    ),
    (
        f64::from_bits(0x402832aecdb51614),
        f64::from_bits(0x4105ef4a1dcf146f),
    ),
    (
        f64::from_bits(0xc024c015f68ede48),
        f64::from_bits(0xbfefffbe92e2af4a),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3d719799812df3bd),
    ),
    (
        f64::from_bits(0xbd719799812dea11),
        f64::from_bits(0xbd719799812de065),
    ),
    (
        f64::from_bits(0x3e45798ee2308c3a),
        f64::from_bits(0x3e45798ee3fdb764),
    ),
    (
        f64::from_bits(0x3fd999999999999a),
        f64::from_bits(0x3fdf7a0e4beeff80),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe4c2531c3c0d38),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ffb7e151628aed3),
    ),
];
#[test]
fn audit_expm1_vec() {
    for &(x, y) in EXPM1_VEC {
        check_ulp("EXPM1_VEC", x, tr::expm1_f64(x), y, 2);
    }
}

const EXP2_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc084e88bc267a290),
        f64::from_bits(0x161e8586c639932d),
    ),
    (
        f64::from_bits(0xc08a76b83432a249),
        f64::from_bits(0x0b01e09683f1184a),
    ),
    (
        f64::from_bits(0x4064c55bfb277168),
        f64::from_bits(0x4a51f830fc6981bc),
    ),
    (
        f64::from_bits(0xc07d7a3ffe49f8b5),
        f64::from_bits(0x227486a43b41fc32),
    ),
    (
        f64::from_bits(0xc07287383e8155b6),
        f64::from_bits(0x2d6767c73b0a093c),
    ),
    (
        f64::from_bits(0xc05bdb7089654b90),
        f64::from_bits(0x38f7c5e7e721907e),
    ),
    (
        f64::from_bits(0x407bfb029892e6c4),
        f64::from_bits(0x5be9c7778aa6894c),
    ),
    (
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0x3fe6a09e667f3bcd),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3ff6a09e667f3bcd),
    ),
    (
        f64::from_bits(0x3ff8000000000000),
        f64::from_bits(0x4006a09e667f3bcd),
    ),
    (
        f64::from_bits(0x402499999999999a),
        f64::from_bits(0x4093b2c47bff832c),
    ),
];
#[test]
fn audit_exp2_vec() {
    for &(x, y) in EXP2_VEC {
        check_ulp("EXP2_VEC", x, tr::exp2_f64(x), y, 2);
    }
}

const LOG_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x51f1e2a04ff2785b),
        f64::from_bits(0x4068f79bdca78902),
    ),
    (
        f64::from_bits(0x0b4efeb14044fe87),
        f64::from_bits(0xc0823d4b7283c1b0),
    ),
    (
        f64::from_bits(0x065d95571d04e09b),
        f64::from_bits(0xc083f3bc92f0a048),
    ),
    (
        f64::from_bits(0x11d12dac0760e59b),
        f64::from_bits(0xc07ff78b7d14d73a),
    ),
    (
        f64::from_bits(0x13bcb9f7eee0f645),
        f64::from_bits(0xc07ea29b8b481b2f),
    ),
    (
        f64::from_bits(0x0d66543789586be2),
        f64::from_bits(0xc0818361d6adbee3),
    ),
    (
        f64::from_bits(0x4795c601680304db),
        f64::from_bits(0x405537cfd0c8876a),
    ),
    (
        f64::from_bits(0x23b5931655e2b7c9),
        f64::from_bits(0xc073900ebe5cddd0),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3fe62e42fefa39ef),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0xbfe62e42fefa39ef),
    ),
    (
        f64::from_bits(0x3ff0000000001198),
        f64::from_bits(0x3d7197fffffff654),
    ),
    (
        f64::from_bits(0x3fefffffffffdcd1),
        f64::from_bits(0xbd719780000009ac),
    ),
];
#[test]
fn audit_log_vec() {
    for &(x, y) in LOG_VEC {
        check_ulp("LOG_VEC", x, tr::log_f64(x), y, 2);
    }
}

const LOG1P_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x3d9a552f717666db),
        f64::from_bits(0x3d9a552f7176102e),
    ),
    (
        f64::from_bits(0x405d0fbbc13b3ce7),
        f64::from_bits(0x40130e9d8cd92406),
    ),
    (
        f64::from_bits(0x3ff3592910573563),
        f64::from_bits(0x3fe95d7acbcd7ad3),
    ),
    (
        f64::from_bits(0x3e0692df3075783c),
        f64::from_bits(0x3e0692df30559f12),
    ),
    (
        f64::from_bits(0x40d7328551ee6568),
        f64::from_bits(0x402426aeba2b2dc8),
    ),
    (
        f64::from_bits(0x4070021e8136250f),
        f64::from_bits(0x401632c8109a3aa0),
    ),
    (
        f64::from_bits(0x3e6cd7387c38f57e),
        f64::from_bits(0x3e6cd7386f39d059),
    ),
    (
        f64::from_bits(0xbd719799812dea11),
        f64::from_bits(0xbd719799812df3bd),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3d719799812de065),
    ),
    (
        f64::from_bits(0xbfd999999999999a),
        f64::from_bits(0xbfe058aefa811452),
    ),
    (
        f64::from_bits(0x3fd999999999999a),
        f64::from_bits(0x3fd588c2d9133490),
    ),
    (
        f64::from_bits(0xbfeccccccccccccd),
        f64::from_bits(0xc0026bb1bbb55516),
    ),
    (
        f64::from_bits(0x40f86a0000000000),
        f64::from_bits(0x4027069f7a2d94f6),
    ),
];
#[test]
fn audit_log1p_vec() {
    for &(x, y) in LOG1P_VEC {
        check_ulp("LOG1P_VEC", x, tr::log1p_f64(x), y, 2);
    }
}

const LOG2_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x24488fc618d9d034),
        f64::from_bits(0xc07ba61b4e3854b9),
    ),
    (
        f64::from_bits(0x5a5b2ecdf7462e51),
        f64::from_bits(0x407a6c3be6232a91),
    ),
    (
        f64::from_bits(0x1d23e132551768a3),
        f64::from_bits(0xc081657e855a4146),
    ),
    (
        f64::from_bits(0x13a9762434b4e5d6),
        f64::from_bits(0xc08622a3569ee686),
    ),
    (
        f64::from_bits(0x2bdc9c4a13eb0b36),
        f64::from_bits(0xc07412959d41dff8),
    ),
    (
        f64::from_bits(0x4a479be80e084181),
        f64::from_bits(0x4064b1f5e35042fd),
    ),
    (
        f64::from_bits(0x22a90c7bbb714164),
        f64::from_bits(0xc07d45a74006ebf4),
    ),
    (
        f64::from_bits(0x1ff5331a7c50298c),
        f64::from_bits(0xc07ff9812910bdac),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x4020000000000000),
        f64::from_bits(0x4008000000000000),
    ),
    (
        f64::from_bits(0x4090000000000000),
        f64::from_bits(0x4024000000000000),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0xbff0000000000000),
    ),
];
#[test]
fn audit_log2_vec() {
    for &(x, y) in LOG2_VEC {
        check_ulp("LOG2_VEC", x, tr::log2_f64(x), y, 2);
    }
}

const LOG10_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x39cc534bf2c9fd73),
        f64::from_bits(0xc03d8dcd4c387340),
    ),
    (
        f64::from_bits(0x782beb9d7c0c98a4),
        f64::from_bits(0x4070ede25ffb3326),
    ),
    (
        f64::from_bits(0x13b5a0a848617a8d),
        f64::from_bits(0xc06a9ff27a160672),
    ),
    (
        f64::from_bits(0x3498d8f0bfcd20f0),
        f64::from_bits(0xc04b4c537cc08c80),
    ),
    (
        f64::from_bits(0x438ed9b87a82b2ff),
        f64::from_bits(0x403171a041afa9d0),
    ),
    (
        f64::from_bits(0x72e869e4cce99e66),
        f64::from_bits(0x406eb0bc14d52e04),
    ),
    (
        f64::from_bits(0x66398309dfadf816),
        f64::from_bits(0x40670ddaf821e8dc),
    ),
    (
        f64::from_bits(0x2a05722f2655444c),
        f64::from_bits(0xc05a6231fef82a22),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x4024000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x408f400000000000),
        f64::from_bits(0x4008000000000000),
    ),
    (
        f64::from_bits(0x3fb999999999999a),
        f64::from_bits(0xbff0000000000000),
    ),
];
#[test]
fn audit_log10_vec() {
    for &(x, y) in LOG10_VEC {
        check_ulp("LOG10_VEC", x, tr::log10_f64(x), y, 2);
    }
}

const SQRT_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x1a17cae7293c7b3b),
        f64::from_bits(0x2d0382d4c89c1ccf),
    ),
    (
        f64::from_bits(0x25608286974b8cb1),
        f64::from_bits(0x32a6fc30ca9356d0),
    ),
    (
        f64::from_bits(0x72c8134ed01c7a8b),
        f64::from_bits(0x595bc19e674ae6f2),
    ),
    (
        f64::from_bits(0x1ea117765330727b),
        f64::from_bits(0x2f4762f7d1f19eba),
    ),
    (
        f64::from_bits(0x35db9f5e46ce633d),
        f64::from_bits(0x3ae505d9f4f25ed4),
    ),
    (
        f64::from_bits(0x53a4dc06c27fd85a),
        f64::from_bits(0x49c9d609aeb5dd62),
    ),
    (
        f64::from_bits(0x4db200e9cff21dff),
        f64::from_bits(0x46d0f8e503d69236),
    ),
    (
        f64::from_bits(0x172969cfb3fb3ede),
        f64::from_bits(0x2b8c84624d99bf19),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3ff6a09e667f3bcd),
    ),
    (
        f64::from_bits(0x4010000000000000),
        f64::from_bits(0x4000000000000000),
    ),
    (
        f64::from_bits(0x01a56e1fc2f8f359),
        f64::from_bits(0x20ca2fe76a3f9475),
    ),
];
#[test]
fn audit_sqrt_vec() {
    for &(x, y) in SQRT_VEC {
        check_ulp("SQRT_VEC", x, tr::sqrt_f64(x), y, 1);
    }
}

const CBRT_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x20244a07a63da4f8),
        f64::from_bits(0x3555d1cad04fa316),
    ),
    (
        f64::from_bits(0x632ba04d78b2544e),
        f64::from_bits(0x4bae78573ad8db45),
    ),
    (
        f64::from_bits(0x6a430bab8ea73029),
        f64::from_bits(0x4e0aead3eefd69a0),
    ),
    (
        f64::from_bits(0x25999441372fad72),
        f64::from_bits(0x3727924697dca718),
    ),
    (
        f64::from_bits(0x17266b45edac8a30),
        f64::from_bits(0x32568ec83278e79d),
    ),
    (
        f64::from_bits(0x5a2b089e736c32ba),
        f64::from_bits(0x48ae402bcf64f4b0),
    ),
    (
        f64::from_bits(0x2945d00351706c9a),
        f64::from_bits(0x3861bdbd002d57db),
    ),
    (
        f64::from_bits(0x20c3a7d800e83488),
        f64::from_bits(0x358b33a13e0b6890),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x4020000000000000),
        f64::from_bits(0x4000000000000000),
    ),
    (
        f64::from_bits(0x403b000000000000),
        f64::from_bits(0x4008000000000000),
    ),
];
#[test]
fn audit_cbrt_vec() {
    for &(x, y) in CBRT_VEC {
        check_ulp("CBRT_VEC", x, tr::cbrt_f64(x), y, 2);
    }
}

const SIN_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc0cc60e2c2383598),
        f64::from_bits(0xbfb826078c02cdd0),
    ),
    (
        f64::from_bits(0xc0cb42d484957b40),
        f64::from_bits(0xbfdb0538250f69dc),
    ),
    (
        f64::from_bits(0x40f176c29fd6e3ea),
        f64::from_bits(0xbfee463cc2d0dbd9),
    ),
    (
        f64::from_bits(0x40e7a54d3c4da1bc),
        f64::from_bits(0x3fee3c3b429bbbcf),
    ),
    (
        f64::from_bits(0xc0f329ee276970a7),
        f64::from_bits(0x3fea04bcd05cac8e),
    ),
    (
        f64::from_bits(0xc0bb4f16a7e69bf0),
        f64::from_bits(0x3febacd34b08f4bd),
    ),
    (
        f64::from_bits(0xc0ed7f61c5cbd428),
        f64::from_bits(0x3fef5bd47c295949),
    ),
    (
        f64::from_bits(0xc0e812aaae8853a7),
        f64::from_bits(0x3fd426681a8df3e3),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x426d1a94a2000000),
        f64::from_bits(0xbfe38f4477984352),
    ),
    (
        f64::from_bits(0x54b249ad2594c37d),
        f64::from_bits(0xbfd85c5e5b929359),
    ),
    (
        f64::from_bits(0x7fe1ccf385ebc8a0),
        f64::from_bits(0x3fdd0472b6b4d936),
    ),
];
#[test]
fn audit_sin_vec() {
    for &(x, y) in SIN_VEC {
        check_ulp("SIN_VEC", x, tr::sin_f64(x), y, 2);
    }
}

const COS_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x40b5c9e5e6b8ce60),
        f64::from_bits(0x3f335af3830bcbd2),
    ),
    (
        f64::from_bits(0x40f018a6aea2b7f4),
        f64::from_bits(0x3fe28111d6176ff3),
    ),
    (
        f64::from_bits(0x40d8916c674bdb7c),
        f64::from_bits(0x3fef7b67b3373cb3),
    ),
    (
        f64::from_bits(0xc0f1d3244493e9fb),
        f64::from_bits(0x3fee190d154eb639),
    ),
    (
        f64::from_bits(0x40f8655e82464b00),
        f64::from_bits(0xbfd301a5b97e14ac),
    ),
    (
        f64::from_bits(0xc0e510e6ee280cc8),
        f64::from_bits(0xbfeecb6e3cb78baa),
    ),
    (
        f64::from_bits(0xc0dab38076379958),
        f64::from_bits(0xbfe7ec5c8087df36),
    ),
    (
        f64::from_bits(0x40f628675b5b0e02),
        f64::from_bits(0xbfe1915f85e447be),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x426d1a94a2000000),
        f64::from_bits(0x3fe9538731dff223),
    ),
    (
        f64::from_bits(0x54b249ad2594c37d),
        f64::from_bits(0x3fed9757496841f5),
    ),
    (
        f64::from_bits(0x7fe1ccf385ebc8a0),
        f64::from_bits(0xbfec859a523ff229),
    ),
];
#[test]
fn audit_cos_vec() {
    for &(x, y) in COS_VEC {
        check_ulp("COS_VEC", x, tr::cos_f64(x), y, 2);
    }
}

const TAN_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc0f0fadb6f773177),
        f64::from_bits(0xc0013ff475e9f27a),
    ),
    (
        f64::from_bits(0x40db50ecd1bb4348),
        f64::from_bits(0xbffb4cfe07d07aea),
    ),
    (
        f64::from_bits(0x40f1012a915b9bde),
        f64::from_bits(0x4049b7fcd913f31a),
    ),
    (
        f64::from_bits(0x40e81766bbb3f6d8),
        f64::from_bits(0x3fe163d02a10abe4),
    ),
    (
        f64::from_bits(0xc0f0fd42f0f90f14),
        f64::from_bits(0x4006ecae31c64349),
    ),
    (
        f64::from_bits(0x40f53182135cc66e),
        f64::from_bits(0xbfd7fa8273db36a4),
    ),
    (
        f64::from_bits(0x40f12b9bed987b70),
        f64::from_bits(0xbffe9dab2a61aa76),
    ),
    (
        f64::from_bits(0xc0e494b9722927e5),
        f64::from_bits(0x3ff689b6639726ad),
    ),
    (
        f64::from_bits(0x426d1a94a2000000),
        f64::from_bits(0xbfe8b6bb0174398f),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe17b4f5bf3474a),
    ),
];
#[test]
fn audit_tan_vec() {
    for &(x, y) in TAN_VEC {
        check_ulp("TAN_VEC", x, tr::tan_f64(x), y, 2);
    }
}

const ASIN_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xbfd1ef6bd3197dc4),
        f64::from_bits(0xbfd22dbf1f53bd94),
    ),
    (
        f64::from_bits(0xbfdfa696ede68bb8),
        f64::from_bits(0xbfe08dcb12ca76e4),
    ),
    (
        f64::from_bits(0x3fd40d52917e4f78),
        f64::from_bits(0x3fd465401f1da691),
    ),
    (
        f64::from_bits(0x3fd30e170a15a944),
        f64::from_bits(0x3fd3593273033168),
    ),
    (
        f64::from_bits(0xbfe3b24a97abc902),
        f64::from_bits(0xbfe5379ba697d85e),
    ),
    (
        f64::from_bits(0xbfeadfdd25d51f7e),
        f64::from_bits(0xbfefe72283686006),
    ),
    (
        f64::from_bits(0xbfd5957d4c48e9dc),
        f64::from_bits(0xbfd603fc69ba4878),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff921fb54442d18),
    ),
    (
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0xbff921fb54442d18),
    ),
    (
        f64::from_bits(0x3fefffffffffdcd1),
        f64::from_bits(0x3ff921f9d8a53c2f),
    ),
    (
        f64::from_bits(0xbfefffffffffdcd1),
        f64::from_bits(0xbff921f9d8a53c2f),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe0c152382d7366),
    ),
];
#[test]
fn audit_asin_vec() {
    for &(x, y) in ASIN_VEC {
        check_ulp("ASIN_VEC", x, tr::asin_f64(x), y, 2);
    }
}

const ACOS_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xbfd758da65c5b0d8),
        f64::from_bits(0x3fff1b7e6797e69b),
    ),
    (
        f64::from_bits(0xbfe4307ff2092a5c),
        f64::from_bits(0x4002073d7ed670ed),
    ),
    (
        f64::from_bits(0x3fd863ee1d10d72c),
        f64::from_bits(0x3ff2e081dbcd05fa),
    ),
    (
        f64::from_bits(0xbfa2f456f2ab5040),
        f64::from_bits(0x3ff9b9a6eb2e3b5c),
    ),
    (
        f64::from_bits(0x3fe25d92a7db963e),
        f64::from_bits(0x3feeb44b5f94b92a),
    ),
    (
        f64::from_bits(0xbf93023809f962c0),
        f64::from_bits(0x3ff96e0552a646a8),
    ),
    (
        f64::from_bits(0xbfe2c0aec286c690),
        f64::from_bits(0x40019352fdd52eba),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff921fb54442d18),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0x400921fb54442d18),
    ),
    (
        f64::from_bits(0x3fefffffffffdcd1),
        f64::from_bits(0x3eb7b9ef0e8f28a8),
    ),
    (
        f64::from_bits(0xbfefffffffffdcd1),
        f64::from_bits(0x400921fa9674b4a4),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3ff0c152382d7366),
    ),
];
#[test]
fn audit_acos_vec() {
    for &(x, y) in ACOS_VEC {
        check_ulp("ACOS_VEC", x, tr::acos_f64(x), y, 2);
    }
}

const ATAN_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x40dea68dc1b1ef60),
        f64::from_bits(0x3ff921d9eb9c98ad),
    ),
    (
        f64::from_bits(0x40e349c6ad9fb9a8),
        f64::from_bits(0x3ff921e0c8cfdcc1),
    ),
    (
        f64::from_bits(0xc0ee0c532e28e1b2),
        f64::from_bits(0xbff921ea4a332e41),
    ),
    (
        f64::from_bits(0xc0f579d193e1ff6c),
        f64::from_bits(0xbff921ef68a73275),
    ),
    (
        f64::from_bits(0x40e7d483162d303c),
        f64::from_bits(0x3ff921e5d800604f),
    ),
    (
        f64::from_bits(0x40f62f24cf040934),
        f64::from_bits(0x3ff921efca15f5cf),
    ),
    (
        f64::from_bits(0xc0f36854a34af963),
        f64::from_bits(0xbff921ee236f4711),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fe921fb54442d18),
    ),
    (
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0xbfe921fb54442d18),
    ),
    (
        f64::from_bits(0x3fd0000000000000),
        f64::from_bits(0x3fcf5b75f92c80dd),
    ),
    (
        f64::from_bits(0x4202a05f20000000),
        f64::from_bits(0x3ff921fb543d4de0),
    ),
];
#[test]
fn audit_atan_vec() {
    for &(x, y) in ATAN_VEC {
        check_ulp("ATAN_VEC", x, tr::atan_f64(x), y, 2);
    }
}

const SINH_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x407a56591575870c),
        f64::from_bits(0x65ded883535d69c8),
    ),
    (
        f64::from_bits(0x407658b629606834),
        f64::from_bits(0x601c657d189097ad),
    ),
    (
        f64::from_bits(0xc081c9008c13fe73),
        f64::from_bits(0xf330d82d40456300),
    ),
    (
        f64::from_bits(0x40053ec5e0991000),
        f64::from_bits(0x401c53f713e230fc),
    ),
    (
        f64::from_bits(0xc05b31aa1bcdd1e0),
        f64::from_bits(0xc9ae7f4b10ed377c),
    ),
    (
        f64::from_bits(0xc07499b420545d05),
        f64::from_bits(0xdd96f81d5c0d8bca),
    ),
    (
        f64::from_bits(0xc081c1b6ee28df2a),
        f64::from_bits(0xf31b1875918f52c8),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3d719799812dea11),
    ),
    (
        f64::from_bits(0xbd719799812dea11),
        f64::from_bits(0xbd719799812dea11),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff2cd9fc44eb982),
    ),
    (
        f64::from_bits(0x4034000000000000),
        f64::from_bits(0x41aceb088b68e804),
    ),
];
#[test]
fn audit_sinh_vec() {
    for &(x, y) in SINH_VEC {
        check_ulp("SINH_VEC", x, tr::sinh_f64(x), y, 2);
    }
}

const COSH_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x40417c8dc0714330),
        f64::from_bits(0x4305f09b70f5c69e),
    ),
    (
        f64::from_bits(0x4076dd1f3014e2ac),
        f64::from_bits(0x60db399f26fb5838),
    ),
    (
        f64::from_bits(0xc050454415394888),
        f64::from_bits(0x45bdbb117dc4d30f),
    ),
    (
        f64::from_bits(0xc0806fd4012cce5b),
        f64::from_bits(0x6f4c60418c50acc8),
    ),
    (
        f64::from_bits(0xc0812263558c7ee6),
        f64::from_bits(0x71504eea53a5b11a),
    ),
    (
        f64::from_bits(0xc07cae2e16237499),
        f64::from_bits(0x69405e8986c1fbdf),
    ),
    (
        f64::from_bits(0xc0836195fdbe66e1),
        f64::from_bits(0x77cb09c14823ac27),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff8b07551d9f550),
    ),
    (
        f64::from_bits(0x4034000000000000),
        f64::from_bits(0x41aceb088b68e804),
    ),
];
#[test]
fn audit_cosh_vec() {
    for &(x, y) in COSH_VEC {
        check_ulp("COSH_VEC", x, tr::cosh_f64(x), y, 2);
    }
}

const TANH_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc033d10732739230),
        f64::from_bits(0xbff0000000000000),
    ),
    (
        f64::from_bits(0x4026685f7f1829f2),
        f64::from_bits(0x3fefffffffccff37),
    ),
    (
        f64::from_bits(0x40338d3bd8ffe1b0),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x402f01fea8f8be1c),
        f64::from_bits(0x3feffffffffffd99),
    ),
    (
        f64::from_bits(0xc0301f09eaa8b849),
        f64::from_bits(0xbfefffffffffff4d),
    ),
    (
        f64::from_bits(0xc00b669592f97bb8),
        f64::from_bits(0xbfefeea9d250e82e),
    ),
    (
        f64::from_bits(0xc032a955b7ff5f6c),
        f64::from_bits(0xbfefffffffffffff),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3d719799812dea11),
    ),
    (
        f64::from_bits(0xbd719799812dea11),
        f64::from_bits(0xbd719799812dea11),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fe85efab514f394),
    ),
    (
        f64::from_bits(0x4059000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
];
#[test]
fn audit_tanh_vec() {
    for &(x, y) in TANH_VEC {
        check_ulp("TANH_VEC", x, tr::tanh_f64(x), y, 2);
    }
}

const ASINH_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc0ee220ab7e756d6),
        f64::from_bits(0xc027725fb0087c78),
    ),
    (
        f64::from_bits(0x40f59fd354ff8a00),
        f64::from_bits(0x40282b61fa28191b),
    ),
    (
        f64::from_bits(0xc0cbc565aea25938),
        f64::from_bits(0xc02482cc9566c32d),
    ),
    (
        f64::from_bits(0x40eaab1417cb8a80),
        f64::from_bits(0x402733d5d6c2a65c),
    ),
    (
        f64::from_bits(0xc0d6c75e27b7c080),
        f64::from_bits(0xc025803ac60a2714),
    ),
    (
        f64::from_bits(0x40b09ccfacbade90),
        f64::from_bits(0x402218d2b992cad8),
    ),
    (
        f64::from_bits(0x40f7d238cc3661ea),
        f64::from_bits(0x40285cec0c9ded4f),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3d719799812dea11),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fec34366179d427),
    ),
    (
        f64::from_bits(0x4202a05f20000000),
        f64::from_bits(0x4037b810429a7c2a),
    ),
];
#[test]
fn audit_asinh_vec() {
    for &(x, y) in ASINH_VEC {
        check_ulp("ASINH_VEC", x, tr::asinh_f64(x), y, 2);
    }
}

const ACOSH_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x3ff7dc4f0e1c5524),
        f64::from_bits(0x3fee8bfdd464afc0),
    ),
    (
        f64::from_bits(0x411b15d114528431),
        f64::from_bits(0x402b6473cbe7ac70),
    ),
    (
        f64::from_bits(0x40508ceaec49b969),
        f64::from_bits(0x40138b0eba3c7953),
    ),
    (
        f64::from_bits(0x4189e58626eaa270),
        f64::from_bits(0x403280db77d90dc4),
    ),
    (
        f64::from_bits(0x4153f5d7b6df322d),
        f64::from_bits(0x403029ddf21bf74d),
    ),
    (
        f64::from_bits(0x40dd377dc516f269),
        f64::from_bits(0x4025ffac52de24c8),
    ),
    (
        f64::from_bits(0x4058a6cf14b2b11e),
        f64::from_bits(0x4015231467b3ff8e),
    ),
    (
        f64::from_bits(0x41084fe8d99c3304),
        f64::from_bits(0x4029ca423d66b9a0),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3ff5124271980435),
    ),
];
#[test]
fn audit_acosh_vec() {
    for &(x, y) in ACOSH_VEC {
        check_ulp("ACOSH_VEC", x, tr::acosh_f64(x), y, 2);
    }
}

const ATANH_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x3fb7f6b6d4e66da8),
        f64::from_bits(0x3fb808ba3d30e0d8),
    ),
    (
        f64::from_bits(0xbfd2b0b5a6ce7fa4),
        f64::from_bits(0xbfd340251fc49a0b),
    ),
    (
        f64::from_bits(0x3fb86a38cfb01678),
        f64::from_bits(0x3fb87d469d364fb1),
    ),
    (
        f64::from_bits(0xbfd2be316be2720c),
        f64::from_bits(0xbfd34ee3b7998c8e),
    ),
    (
        f64::from_bits(0x3feff5405eb2e327),
        f64::from_bits(0x400d50852799bac4),
    ),
    (
        f64::from_bits(0xbfe9cdc09b6f5d43),
        f64::from_bits(0xbff1dd65a9000b3a),
    ),
    (
        f64::from_bits(0xbfdff1bb3f697639),
        f64::from_bits(0xbfe18a68b9118f22),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe193ea7aad030b),
    ),
    (
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0xbfe193ea7aad030b),
    ),
    (
        f64::from_bits(0x3feffffde7210be9),
        f64::from_bits(0x401d046eb8b86c1c),
    ),
];
#[test]
fn audit_atanh_vec() {
    for &(x, y) in ATANH_VEC {
        check_ulp("ATANH_VEC", x, tr::atanh_f64(x), y, 2);
    }
}

const ERF_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0xc00bfdd332bf8e68),
        f64::from_bits(0xbfeffffe6df649dc),
    ),
    (
        f64::from_bits(0xbfc5594c88cbdb80),
        f64::from_bits(0xbfc7de382bdfa2c7),
    ),
    (
        f64::from_bits(0x40036dc3429cd7b4),
        f64::from_bits(0x3feffb2344e35eec),
    ),
    (
        f64::from_bits(0x3ffd708cf0529668),
        f64::from_bits(0x3fefb41a1fbd25c0),
    ),
    (
        f64::from_bits(0x40106e7ae91b6a42),
        f64::from_bits(0x3feffffffca279ee),
    ),
    (
        f64::from_bits(0x400a5ff121444714),
        f64::from_bits(0x3feffff9726aa3c7),
    ),
    (
        f64::from_bits(0xc00ead613f245428),
        f64::from_bits(0xbfefffffe08a4495),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3d73d9c49b6a903e),
    ),
    (
        f64::from_bits(0xbd719799812dea11),
        f64::from_bits(0xbd73d9c49b6a903e),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe0a7ef5c18edd2),
    ),
    (
        f64::from_bits(0x4008000000000000),
        f64::from_bits(0x3fefffd1ac4135f9),
    ),
];
#[test]
fn audit_erf_vec() {
    for &(x, y) in ERF_VEC {
        check_ulp("ERF_VEC", x, sp::erf_f64(x), y, 2);
    }
}

const ERFC_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x3ffd21499a41f110),
        f64::from_bits(0x3f848b305955a4d8),
    ),
    (
        f64::from_bits(0xc008d844df4257f8),
        f64::from_bits(0x3ffffff438e060d8),
    ),
    (
        f64::from_bits(0xbff1535ff2445838),
        f64::from_bits(0x3ffdfd3de080bad8),
    ),
    (
        f64::from_bits(0xc006efdb0b2c177a),
        f64::from_bits(0x3fffffcb5dcd34cf),
    ),
    (
        f64::from_bits(0xc00be882766a3cd2),
        f64::from_bits(0x3fffffff27377cfc),
    ),
    (
        f64::from_bits(0x3fc5dc3d2b8e3e40),
        f64::from_bits(0x3fe9e48b8f1a5e6b),
    ),
    (
        f64::from_bits(0x3fd8e9af89444b70),
        f64::from_bits(0x3fe29f8b96862056),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x3d719799812dea11),
        f64::from_bits(0x3fefffffffffd84c),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fdeb02147ce245c),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fc4226162fbddd5),
    ),
    (
        f64::from_bits(0x3ff8000000000000),
        f64::from_bits(0x3fa15aaa8ec85205),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3f7328f5ec350e67),
    ),
    (
        f64::from_bits(0x4008000000000000),
        f64::from_bits(0x3ef729df6503422a),
    ),
    (
        f64::from_bits(0x4024000000000000),
        f64::from_bits(0x36a7d8a7f2a8a2d0),
    ),
    (
        f64::from_bits(0x4034000000000000),
        f64::from_bits(0x1b8b54f244df93df),
    ),
];
#[test]
fn audit_erfc_vec() {
    for &(x, y) in ERFC_VEC {
        check_ulp("ERFC_VEC", x, sp::erfc_f64(x), y, 2);
    }
}

const GAMMA_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x405275ee848e7dd8),
        f64::from_bits(0x55cfba64ebaba6ba),
    ),
    (
        f64::from_bits(0x4061f88a62fc7b7a),
        f64::from_bits(0x733bb8214d822541),
    ),
    (
        f64::from_bits(0x404ce7443927787a),
        f64::from_bits(0x4fc47ba50d2f2ad3),
    ),
    (
        f64::from_bits(0x4060ac778e33088a),
        f64::from_bits(0x6ea03abc60a158ad),
    ),
    (
        f64::from_bits(0x4064b55ba1055e8f),
        f64::from_bits(0x7d2f117c914d96b9),
    ),
    (
        f64::from_bits(0x406362d76beb7887),
        f64::from_bits(0x7856e0206ce84967),
    ),
    (
        f64::from_bits(0x40542a83d5aa353a),
        f64::from_bits(0x587a09c62c42fdd7),
    ),
    (
        f64::from_bits(0x3fe6f2fd44bd46a6),
        f64::from_bits(0x3ff458d0a1ca20c5),
    ),
    (
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0xc00c5bf891b4ef6b),
    ),
    (
        f64::from_bits(0xbff8000000000000),
        f64::from_bits(0x4002e7fb0bcdf4f2),
    ),
    (
        f64::from_bits(0xc004000000000000),
        f64::from_bits(0xbfee3ff812e32183),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3ffc5bf891b4ef6b),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x4014000000000000),
        f64::from_bits(0x4038000000000000),
    ),
    (
        f64::from_bits(0x4034000000000000),
        f64::from_bits(0x437b02b930689000),
    ),
];
#[test]
fn audit_gamma_vec() {
    for &(x, y) in GAMMA_VEC {
        check_ulp("GAMMA_VEC", x, sp::gamma_f64(x), y, 4);
    }
}

const LGAMMA_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x4029620b092e05d0),
        f64::from_bits(0x40333635c0158184),
    ),
    (
        f64::from_bits(0x4059b3a72e97c629),
        f64::from_bits(0x407741621b6bc79e),
    ),
    (
        f64::from_bits(0x4060d34c0861d125),
        f64::from_bits(0x40805ddee31d0612),
    ),
    (
        f64::from_bits(0x405def690f38dd30),
        f64::from_bits(0x407c3c90825ad121),
    ),
    (
        f64::from_bits(0x4038e2fc4de05207),
        f64::from_bits(0x404b3612f8d630f1),
    ),
    (
        f64::from_bits(0x40407266dd3922fa),
        f64::from_bits(0x40544c0d0d49a54b),
    ),
    (
        f64::from_bits(0x405699cbf4e97277),
        f64::from_bits(0x4073b771a6c6ca70),
    ),
    (
        f64::from_bits(0x4062f75ad33d4d14),
        f64::from_bits(0x4083057333367b81),
    ),
    (
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0x3ff43f89a3f0edd6),
    ),
    (
        f64::from_bits(0xbff8000000000000),
        f64::from_bits(0x3feb858151820f86),
    ),
    (
        f64::from_bits(0xc004000000000000),
        f64::from_bits(0xbfaccbf9f5ed0f16),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe250d048e7a1bd),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x4014000000000000),
        f64::from_bits(0x40096ca77c922cf9),
    ),
    (
        f64::from_bits(0x4034000000000000),
        f64::from_bits(0x4043ab8153363985),
    ),
];
#[test]
fn audit_lgamma_vec() {
    for &(x, y) in LGAMMA_VEC {
        check_ulp("LGAMMA_VEC", x, sp::lgamma_f64(x), y, 4);
    }
}

const DIGAMMA_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x4052c8afc5149883),
        f64::from_bits(0x401140213d84b466),
    ),
    (
        f64::from_bits(0x4051c2b4e4dad086),
        f64::from_bits(0x4011065ebd0d4fde),
    ),
    (
        f64::from_bits(0x40526ae8d4f2a94b),
        f64::from_bits(0x40112bd3a75c39c0),
    ),
    (
        f64::from_bits(0x404222208e491722),
        f64::from_bits(0x400c9dcb1f5b233e),
    ),
    (
        f64::from_bits(0x40172085cc785b8f),
        f64::from_bits(0x3ffaa6e303fce99f),
    ),
    (
        f64::from_bits(0x40415c124f491af8),
        f64::from_bits(0x400c433a17b4f405),
    ),
    (
        f64::from_bits(0x40154ce72e071da5),
        f64::from_bits(0x3ff935b0da20d5e0),
    ),
    (
        f64::from_bits(0x3ffb901fdd20ae9d),
        f64::from_bits(0x3fccfa583da616cf),
    ),
    (
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0x3fa2aed059bd608a),
    ),
    (
        f64::from_bits(0xbff8000000000000),
        f64::from_bits(0x3fe680425af12b5e),
    ),
    (
        f64::from_bits(0xc004000000000000),
        f64::from_bits(0x3ff1a68793defc15),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0xbfe2788cfc6fb619),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3fdb0ee6072093ce),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0xbfff6a897d3214fc),
    ),
];
#[test]
fn audit_digamma_vec() {
    for &(x, y) in DIGAMMA_VEC {
        check_ulp("DIGAMMA_VEC", x, sp::digamma_f64(x), y, 4);
    }
}

const J0_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x401d79e02b0515cf),
        f64::from_bits(0x3fd20a146606c32d),
    ),
    (
        f64::from_bits(0x4051e0341a73a0a7),
        f64::from_bits(0xbf6756ec9f48fb8d),
    ),
    (
        f64::from_bits(0x405002464a305a9e),
        f64::from_bits(0x3fb7582b17f38765),
    ),
    (
        f64::from_bits(0x4043ae5d538567d4),
        f64::from_bits(0x3fb4e121dd3c7562),
    ),
    (
        f64::from_bits(0x40589109cb72255d),
        f64::from_bits(0xbfb48579b17ae09e),
    ),
    (
        f64::from_bits(0x40516013761f5bff),
        f64::from_bits(0x3fb68e7f14a8cda5),
    ),
    (
        f64::from_bits(0x404f0332d100c534),
        f64::from_bits(0xbf637c7b7392b988),
    ),
    (
        f64::from_bits(0x404333b2aa747914),
        f64::from_bits(0x3fc06bebf5582bd2),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x3e45798ee2308c3a),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fe87c7fdbd7b8f0),
    ),
    (
        f64::from_bits(0x4020000000000000),
        f64::from_bits(0x3fc5f8a7557e7025),
    ),
    (
        f64::from_bits(0x4038000000000000),
        f64::from_bits(0xbfacca36e92efd07),
    ),
    (
        f64::from_bits(0x4039000000000000),
        f64::from_bits(0x3fb8a4f09ddc8214),
    ),
    (
        f64::from_bits(0x412e848000000000),
        f64::from_bits(0x3f35b1faeae6a806),
    ),
];
#[test]
fn audit_j0_vec() {
    for &(x, y) in J0_VEC {
        check_ulp_or_abs("J0_VEC", x, sp::j0_f64(x), y, 4, 1e-15);
    }
}

const J1_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x40554f161cc57d64),
        f64::from_bits(0x3f9fdc46587a01e4),
    ),
    (
        f64::from_bits(0x405419ebdde28a8a),
        f64::from_bits(0xbfb4237fdb94e977),
    ),
    (
        f64::from_bits(0x40342d7e6dbc5efe),
        f64::from_bits(0x3fb8375296751775),
    ),
    (
        f64::from_bits(0x4056e4b7111230a4),
        f64::from_bits(0x3f9a5b47754734d9),
    ),
    (
        f64::from_bits(0x40589cf387261740),
        f64::from_bits(0xbf96de0a505fce60),
    ),
    (
        f64::from_bits(0x404180b7c46d76ea),
        f64::from_bits(0x3fa627bbe53c5a02),
    ),
    (
        f64::from_bits(0x40482c49c2b21ead),
        f64::from_bits(0xbfa943b5c5f5871a),
    ),
    (
        f64::from_bits(0x4056d1febe383227),
        f64::from_bits(0x3fa85d99a1f77783),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3e45798ee2308c3a),
        f64::from_bits(0x3e35798ee2308c3a),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fdc29c9ee970c6c),
    ),
    (
        f64::from_bits(0x4020000000000000),
        f64::from_bits(0x3fce089056186183),
    ),
    (
        f64::from_bits(0x4038000000000000),
        f64::from_bits(0xbfc3b784f2267ac7),
    ),
    (
        f64::from_bits(0x4039000000000000),
        f64::from_bits(0xbfc00b7a1b3f1382),
    ),
    (
        f64::from_bits(0x412e848000000000),
        f64::from_bits(0xbf47c9dd2cdb69e0),
    ),
];
#[test]
fn audit_j1_vec() {
    for &(x, y) in J1_VEC {
        check_ulp_or_abs("J1_VEC", x, sp::j1_f64(x), y, 4, 1e-15);
    }
}

const Y0_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x402688cb85a2bf50),
        f64::from_bits(0xbfca515980cfef30),
    ),
    (
        f64::from_bits(0x404d244720eb0dc9),
        f64::from_bits(0x3fb5b81aee05cba4),
    ),
    (
        f64::from_bits(0x40572bb3b8d62c77),
        f64::from_bits(0xbfae23d670288254),
    ),
    (
        f64::from_bits(0x40447b91bcdcafb7),
        f64::from_bits(0x3fb3a92383cad65c),
    ),
    (
        f64::from_bits(0x3ff0f56e999da0c3),
        f64::from_bits(0x3fc117b3842ec063),
    ),
    (
        f64::from_bits(0x4057e5f064c99dac),
        f64::from_bits(0x3fa6226f0e33b1ad),
    ),
    (
        f64::from_bits(0x4044828c175066c0),
        f64::from_bits(0x3fb23fe678020ab3),
    ),
    (
        f64::from_bits(0x404d6e22aa0f3c18),
        f64::from_bits(0x3fba9828a305ebf7),
    ),
    (
        f64::from_bits(0x3e45798ee2308c3a),
        f64::from_bits(0xc02799ff089bf454),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0xbfdc72feb3b7b8a2),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fb6980226f358df),
    ),
    (
        f64::from_bits(0x4020000000000000),
        f64::from_bits(0x3fcc9c5a276fb82c),
    ),
    (
        f64::from_bits(0x4038000000000000),
        f64::from_bits(0xbfc39010c1b36660),
    ),
    (
        f64::from_bits(0x4039000000000000),
        f64::from_bits(0xbfc049b59b03489d),
    ),
    (
        f64::from_bits(0x412e848000000000),
        f64::from_bits(0xbf47c9dd87da7b61),
    ),
];
#[test]
fn audit_y0_vec() {
    for &(x, y) in Y0_VEC {
        check_ulp_or_abs("Y0_VEC", x, sp::y0_f64(x), y, 4, 1e-15);
    }
}

const Y1_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x40535c67617c0de2),
        f64::from_bits(0xbf9bf2dde867a698),
    ),
    (
        f64::from_bits(0x4053f9eb0e41c988),
        f64::from_bits(0x3fb30ee11d0b9f8a),
    ),
    (
        f64::from_bits(0x40470afcda6349ff),
        f64::from_bits(0xbf9d236503ebab0b),
    ),
    (
        f64::from_bits(0x4052278539d75637),
        f64::from_bits(0x3fb5e4b217d95616),
    ),
    (
        f64::from_bits(0x403c42c0f3c50d29),
        f64::from_bits(0x3fbb2ab19c59f9b7),
    ),
    (
        f64::from_bits(0x402a864e94cbc125),
        f64::from_bits(0xbfcc0567a07c6dbf),
    ),
    (
        f64::from_bits(0x404a90a2d5bb9ced),
        f64::from_bits(0x3fab9f8a7898cdcd),
    ),
    (
        f64::from_bits(0x4053dc7d52c71092),
        f64::from_bits(0x3fb6bd3feaece4e5),
    ),
    (
        f64::from_bits(0x3e45798ee2308c3a),
        f64::from_bits(0xc18e5b3cc9e4e17b),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0xbff78b26a2b7c4df),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0xbfe8ffb207d66b94),
    ),
    (
        f64::from_bits(0x4020000000000000),
        f64::from_bits(0xbfc43b5340f69336),
    ),
    (
        f64::from_bits(0x4038000000000000),
        f64::from_bits(0x3fab2aa6a658e801),
    ),
    (
        f64::from_bits(0x4039000000000000),
        f64::from_bits(0xbfb94cebaa9bdcb4),
    ),
    (
        f64::from_bits(0x412e848000000000),
        f64::from_bits(0xbf35b1fc7a01a789),
    ),
];
#[test]
fn audit_y1_vec() {
    for &(x, y) in Y1_VEC {
        check_ulp_or_abs("Y1_VEC", x, sp::y1_f64(x), y, 4, 1e-15);
    }
}

const EXPIT_VEC: &[(f64, f64)] = &[
    (
        f64::from_bits(0x4037a02ceadc6722),
        f64::from_bits(0x3feffffffff874b9),
    ),
    (
        f64::from_bits(0xc037657a6c6bfc7f),
        f64::from_bits(0x3dd2f9f235b442f7),
    ),
    (
        f64::from_bits(0xbffbebf31e279a90),
        f64::from_bits(0x3fc3077a16e9215b),
    ),
    (
        f64::from_bits(0x402240428b584a74),
        f64::from_bits(0x3fefff1bbe165e85),
    ),
    (
        f64::from_bits(0xc035334a7008a45b),
        f64::from_bits(0x3e0552beb710f4ba),
    ),
    (
        f64::from_bits(0x4031f943087d2c12),
        f64::from_bits(0x3feffffff79afb3a),
    ),
    (
        f64::from_bits(0xc03619a6c927e4c1),
        f64::from_bits(0x3df15766aa9a213d),
    ),
    (
        f64::from_bits(0xc013f735ec8b08f4),
        f64::from_bits(0x3f7ba60d2b4e8ae4),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3fe0000000000000),
    ),
    (
        f64::from_bits(0x408f400000000000),
        f64::from_bits(0x3ff0000000000000),
    ),
    (
        f64::from_bits(0xc08f400000000000),
        f64::from_bits(0x0000000000000000),
    ),
];
#[test]
fn audit_expit_vec() {
    for &(x, y) in EXPIT_VEC {
        check_ulp("EXPIT_VEC", x, sp::expit_f64(x), y, 2);
    }
}

const POW_VEC: &[(f64, f64, f64)] = &[
    (
        f64::from_bits(0x403368f91ba1382e),
        f64::from_bits(0x4011a19165785fd4),
        f64::from_bits(0x411d08ed10f63c73),
    ),
    (
        f64::from_bits(0x4040eb7b5ed1dc11),
        f64::from_bits(0x400e221b9af4d9b0),
        f64::from_bits(0x4121982156aa045c),
    ),
    (
        f64::from_bits(0x4018436b68bd8a14),
        f64::from_bits(0x402a2cf269dee830),
        f64::from_bits(0x42106bdf5b539159),
    ),
    (
        f64::from_bits(0x4033a79ab013b432),
        f64::from_bits(0xc0147c748f27ee32),
        f64::from_bits(0x3e8fdca4a76a328b),
    ),
    (
        f64::from_bits(0x403e20abcfadb598),
        f64::from_bits(0xc01ee3c929fe14a8),
        f64::from_bits(0x3d90ac77cc925814),
    ),
    (
        f64::from_bits(0x4055984a36770ee1),
        f64::from_bits(0x4004b33748e7f8b0),
        f64::from_bits(0x40f902a046293894),
    ),
    (
        f64::from_bits(0x404344aadb59a0ac),
        f64::from_bits(0x4025ef272e8d9ea0),
        f64::from_bits(0x438b6780fd5facb0),
    ),
    (
        f64::from_bits(0x405194a2624da237),
        f64::from_bits(0x402a5423d9884668),
        f64::from_bits(0x44fb6215036f7c89),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x4024000000000000),
        f64::from_bits(0x4090000000000000),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3ff6a09e667f3bcd),
    ),
    (
        f64::from_bits(0x4024000000000000),
        f64::from_bits(0xc008000000000000),
        f64::from_bits(0x3f50624dd2f1a9fc),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x4008000000000000),
        f64::from_bits(0x3fc0000000000000),
    ),
    (
        f64::from_bits(0x3ff00068db8bac71),
        f64::from_bits(0x40c3880000000000),
        f64::from_bits(0x4005bec34aabbfd3),
    ),
];
#[test]
fn audit_pow_vec() {
    for &(a, b, y) in POW_VEC {
        let got = tr::pow_f64(a, b);
        let d = ulp_f64(got, y);
        assert!(
            d <= 4,
            "POW_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const HYPOT_VEC: &[(f64, f64, f64)] = &[
    (
        f64::from_bits(0x54a2c0c65c0e7494),
        f64::from_bits(0x54a9cb93e5d0036e),
        f64::from_bits(0x54afe43b4b1c3578),
    ),
    (
        f64::from_bits(0xd492dcfc7446d814),
        f64::from_bits(0xd4a3cb00ac90a132),
        f64::from_bits(0x54a5ecde5439adf7),
    ),
    (
        f64::from_bits(0x54801e508f083380),
        f64::from_bits(0x54a3f23a84b7ffe6),
        f64::from_bits(0x54a459635e158b47),
    ),
    (
        f64::from_bits(0x54b0cb9ce59ebbb1),
        f64::from_bits(0x54b0b493c2780005),
        f64::from_bits(0x54b7b04dd4bbd14d),
    ),
    (
        f64::from_bits(0x5494b7f7ec9dcad4),
        f64::from_bits(0xd4a728b5022e7fed),
        f64::from_bits(0x54a95ecff7ddbd00),
    ),
    (
        f64::from_bits(0xd4aa8155423a9c56),
        f64::from_bits(0xd4a3cbb98da608b0),
        f64::from_bits(0x54b08a758f00656a),
    ),
    (
        f64::from_bits(0xd4a64711847b6d40),
        f64::from_bits(0xd4a5a05fdb95cd86),
        f64::from_bits(0x54af0c5c3cb55f58),
    ),
    (
        f64::from_bits(0x4008000000000000),
        f64::from_bits(0x4010000000000000),
        f64::from_bits(0x4014000000000000),
    ),
    (
        f64::from_bits(0x6974e718d7d7625a),
        f64::from_bits(0x6974e718d7d7625a),
        f64::from_bits(0x697d8f9811335b57),
    ),
    (
        f64::from_bits(0x16687e92154ef7ac),
        f64::from_bits(0x16687e92154ef7ac),
        f64::from_bits(0x167151f68876f410),
    ),
];
#[test]
fn audit_hypot_vec() {
    for &(a, b, y) in HYPOT_VEC {
        let got = tr::hypot_f64(a, b);
        let d = ulp_f64(got, y);
        assert!(
            d <= 2,
            "HYPOT_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ATAN2_VEC: &[(f64, f64, f64)] = &[
    (
        f64::from_bits(0xc0456bf63d609623),
        f64::from_bits(0xc03524a5d96c2354),
        f64::from_bits(0xc0003bdc4bfc6092),
    ),
    (
        f64::from_bits(0x405449763d6e227c),
        f64::from_bits(0x4055de9c8e9b6754),
        f64::from_bits(0x3fe7ee963c960f8c),
    ),
    (
        f64::from_bits(0xc0127239602f31a0),
        f64::from_bits(0xc0546620f838663e),
        f64::from_bits(0xc008ae5ba3311059),
    ),
    (
        f64::from_bits(0xc030635a2fa46660),
        f64::from_bits(0xc00fb5cebb22e500),
        f64::from_bits(0xbffcee0279625915),
    ),
    (
        f64::from_bits(0xc0543cfa27f31677),
        f64::from_bits(0xc0506a0ca48955a6),
        f64::from_bits(0xc0020496e448170a),
    ),
    (
        f64::from_bits(0xc0486c6c2b5b815f),
        f64::from_bits(0x401f5c161f5fc200),
        f64::from_bits(0xbff696228f824628),
    ),
    (
        f64::from_bits(0xc056a41e9fe74fa4),
        f64::from_bits(0xc0519d97ca45d8f1),
        f64::from_bits(0xc001db23306b4db5),
    ),
    (
        f64::from_bits(0x4021ea408aa42cf0),
        f64::from_bits(0xc0529067c31246d0),
        f64::from_bits(0x40082c1eb6445c99),
    ),
    (
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x0000000000000000),
        f64::from_bits(0x3ff921fb54442d18),
    ),
    (
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fe921fb54442d18),
    ),
    (
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0xc002d97c7f3321d2),
    ),
];
#[test]
fn audit_atan2_vec() {
    for &(a, b, y) in ATAN2_VEC {
        let got = tr::atan2_f64(a, b);
        let d = ulp_f64(got, y);
        assert!(
            d <= 2,
            "ATAN2_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const BETA_VEC: &[(f64, f64, f64)] = &[
    (
        f64::from_bits(0x4008e1f9b0f5b3f4),
        f64::from_bits(0x403353e307f645db),
        f64::from_bits(0x3f28b3591f5130cb),
    ),
    (
        f64::from_bits(0x4022f921e41de3b9),
        f64::from_bits(0x404799b9ea466c76),
        f64::from_bits(0x3d9e119373a7b584),
    ),
    (
        f64::from_bits(0x404675414c230c69),
        f64::from_bits(0x4047f7c96a94be3c),
        f64::from_bits(0x3a1370945bc21d9e),
    ),
    (
        f64::from_bits(0x402a6e93bea0ec7c),
        f64::from_bits(0x4022d14b2deffb10),
        f64::from_bits(0x3e8ef7cc592b24d2),
    ),
    (
        f64::from_bits(0x4048cfb73d1036ee),
        f64::from_bits(0x40437d177a237dc0),
        f64::from_bits(0x3a659097055a2533),
    ),
    (
        f64::from_bits(0x3fec070f6355e723),
        f64::from_bits(0x4021e2b94017ef1b),
        f64::from_bits(0x3fc494695e1f0a84),
    ),
    (
        f64::from_bits(0x403a055fc8eed3a8),
        f64::from_bits(0x4040555392f5a08b),
        f64::from_bits(0x3c432999ea3ddfee),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x4008000000000000),
        f64::from_bits(0x3fb5555555555555),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x400921fb54442d18),
    ),
    (
        f64::from_bits(0x4059000000000000),
        f64::from_bits(0x4069000000000000),
        f64::from_bits(0x2e9c07f28f3dae24),
    ),
];
#[test]
fn audit_beta_vec() {
    for &(a, b, y) in BETA_VEC {
        let got = sp::beta_f64(a, b);
        let d = ulp_f64(got, y);
        assert!(
            d <= 4,
            "BETA_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const BETALN_VEC: &[(f64, f64, f64)] = &[
    (
        f64::from_bits(0x4046aa26c5aef3a2),
        f64::from_bits(0x403a2517e1a670c4),
        f64::from_bits(0xc047b55ffc48b6f6),
    ),
    (
        f64::from_bits(0x403a01cc9d7afed5),
        f64::from_bits(0x403ecd0952bb838f),
        f64::from_bits(0xc043c9684382a1a5),
    ),
    (
        f64::from_bits(0x403430196c09f35f),
        f64::from_bits(0x4030777d32eda428),
        f64::from_bits(0xc03964fa469d4bcf),
    ),
    (
        f64::from_bits(0x401c9b2b66f13ee7),
        f64::from_bits(0x4000db1f5ad8211a),
        f64::from_bits(0xc010fe39bc47f269),
    ),
    (
        f64::from_bits(0x403865dc4df07477),
        f64::from_bits(0x4024dcf0db58d60b),
        f64::from_bits(0xc03553ee4e07c9be),
    ),
    (
        f64::from_bits(0x4006b46d92c9c6fb),
        f64::from_bits(0x40443f82dfa71b3c),
        f64::from_bits(0xc024098115ba7fd3),
    ),
    (
        f64::from_bits(0x4042ebe694f8c439),
        f64::from_bits(0x3ff78fa7a0372226),
        f64::from_bits(0xc015ec99a3c3191e),
    ),
    (
        f64::from_bits(0x4000000000000000),
        f64::from_bits(0x4008000000000000),
        f64::from_bits(0xc003e116bcd39e7d),
    ),
    (
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3fe0000000000000),
        f64::from_bits(0x3ff250d048e7a1bd),
    ),
    (
        f64::from_bits(0x4059000000000000),
        f64::from_bits(0x4069000000000000),
        f64::from_bits(0xc068044b4d990d22),
    ),
];
#[test]
fn audit_betaln_vec() {
    for &(a, b, y) in BETALN_VEC {
        let got = sp::betaln_f64(a, b);
        let d = ulp_f64(got, y);
        assert!(
            d <= 4,
            "BETALN_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const EXP_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x42437569), f32::from_bits(0x62b49e49)),
    (f32::from_bits(0xc287d8da), f32::from_bits(0x0e80a07b)),
    (f32::from_bits(0xc285a880), f32::from_bits(0x0f4022e7)),
    (f32::from_bits(0xc24783de), f32::from_bits(0x1b839c6b)),
    (f32::from_bits(0x429d35f3), f32::from_bits(0x782950f8)),
    (f32::from_bits(0x4221a336), f32::from_bits(0x5c9d69fe)),
    (f32::from_bits(0xbf800000), f32::from_bits(0x3ebc5ab2)),
    (f32::from_bits(0x00000000), f32::from_bits(0x3f800000)),
    (f32::from_bits(0x3f800000), f32::from_bits(0x402df854)),
];
#[test]
fn audit_exp_f32_vec() {
    for &(x, y) in EXP_F32_VEC {
        let got = tr::exp_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "EXP_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const LOG_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x23e7d9ae), f32::from_bits(0xc218e383)),
    (f32::from_bits(0x613729cb), f32::from_bits(0x423b3264)),
    (f32::from_bits(0x160167eb), f32::from_bits(0xc26614c7)),
    (f32::from_bits(0x495efda9), f32::from_bits(0x415b992e)),
    (f32::from_bits(0x424721d6), f32::from_bits(0x407a1756)),
    (f32::from_bits(0x49ff6ccf), f32::from_bits(0x4168dc8a)),
    (f32::from_bits(0x3f800000), f32::from_bits(0x00000000)),
    (f32::from_bits(0x40000000), f32::from_bits(0x3f317218)),
    (f32::from_bits(0x3f000000), f32::from_bits(0xbf317218)),
];
#[test]
fn audit_log_f32_vec() {
    for &(x, y) in LOG_F32_VEC {
        let got = tr::log_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "LOG_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const SIN_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc6165e4c), f32::from_bits(0x3f44a464)),
    (f32::from_bits(0xc60b6527), f32::from_bits(0x3f3dc7d2)),
    (f32::from_bits(0xc5e43fb7), f32::from_bits(0xbe71faa3)),
    (f32::from_bits(0xc56c8c1a), f32::from_bits(0xbf42797f)),
    (f32::from_bits(0xc587df4e), f32::from_bits(0x3d5167c0)),
    (f32::from_bits(0xc4c7aa8c), f32::from_bits(0xbf7c4c3d)),
    (f32::from_bits(0x00000000), f32::from_bits(0x00000000)),
    (f32::from_bits(0x4cbebc20), f32::from_bits(0x3f6e7fe5)),
    (f32::from_bits(0x60ad78ec), f32::from_bits(0x3f281569)),
];
#[test]
fn audit_sin_f32_vec() {
    for &(x, y) in SIN_F32_VEC {
        let got = tr::sin_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "SIN_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const COS_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x4617c7f1), f32::from_bits(0x3f7bd2fd)),
    (f32::from_bits(0xc5930ce4), f32::from_bits(0x3f615637)),
    (f32::from_bits(0xc4c0e8b1), f32::from_bits(0xbf3b6139)),
    (f32::from_bits(0xc591d93b), f32::from_bits(0x3ea00c33)),
    (f32::from_bits(0xc498cf5d), f32::from_bits(0xbf6bbc58)),
    (f32::from_bits(0xc5547839), f32::from_bits(0x3f73bed4)),
    (f32::from_bits(0x00000000), f32::from_bits(0x3f800000)),
    (f32::from_bits(0x4cbebc20), f32::from_bits(0xbeba0d9c)),
    (f32::from_bits(0x60ad78ec), f32::from_bits(0x3f411723)),
];
#[test]
fn audit_cos_f32_vec() {
    for &(x, y) in COS_F32_VEC {
        let got = tr::cos_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "COS_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const TAN_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x456ba123), f32::from_bits(0x3e251b2b)),
    (f32::from_bits(0xc4b90180), f32::from_bits(0xbebecfea)),
    (f32::from_bits(0x450b1ef4), f32::from_bits(0xc1091a52)),
    (f32::from_bits(0xc52c3a42), f32::from_bits(0xbf003a0f)),
    (f32::from_bits(0x4619d530), f32::from_bits(0xbefa2c42)),
    (f32::from_bits(0x45c03a66), f32::from_bits(0x3d7bc3f9)),
    (f32::from_bits(0x4cbebc20), f32::from_bits(0xc02414f4)),
];
#[test]
fn audit_tan_f32_vec() {
    for &(x, y) in TAN_F32_VEC {
        let got = tr::tan_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "TAN_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const EXPM1_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc06b3276), f32::from_bits(0xbf7982a0)),
    (f32::from_bits(0x411cca5a), f32::from_bits(0x468ccbf0)),
    (f32::from_bits(0xbe12f695), f32::from_bits(0xbe08e776)),
    (f32::from_bits(0x410e4cbe), f32::from_bits(0x45e3a983)),
    (f32::from_bits(0x40e6ec30), f32::from_bits(0x44aa0f87)),
    (f32::from_bits(0xc106e311), f32::from_bits(0xbf7ff1b4)),
    (f32::from_bits(0x358637bd), f32::from_bits(0x358637c1)),
];
#[test]
fn audit_expm1_f32_vec() {
    for &(x, y) in EXPM1_F32_VEC {
        let got = tr::expm1_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "EXPM1_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const LOG1P_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x3586a73d), f32::from_bits(0x3586a739)),
    (f32::from_bits(0x3d1617cf), f32::from_bits(0x3d13688d)),
    (f32::from_bits(0x38409561), f32::from_bits(0x3840943f)),
    (f32::from_bits(0x39366782), f32::from_bits(0x39366372)),
    (f32::from_bits(0x36916b23), f32::from_bits(0x36916b0e)),
    (f32::from_bits(0x39d99cf6), f32::from_bits(0x39d99167)),
    (f32::from_bits(0xbf000000), f32::from_bits(0xbf317218)),
    (f32::from_bits(0x3f000000), f32::from_bits(0x3ecf991f)),
];
#[test]
fn audit_log1p_f32_vec() {
    for &(x, y) in LOG1P_F32_VEC {
        let got = tr::log1p_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "LOG1P_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const CBRT_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x4054e4c7), f32::from_bits(0x3fbf133d)),
    (f32::from_bits(0x140c374f), f32::from_bits(0x3103f2ed)),
    (f32::from_bits(0x30df8b63), f32::from_bits(0x3a9a24fc)),
    (f32::from_bits(0x54339df9), f32::from_bits(0x46637ac9)),
    (f32::from_bits(0x21c8a6c4), f32::from_bits(0x3594b122)),
    (f32::from_bits(0x592870a6), f32::from_bits(0x480c4451)),
    (f32::from_bits(0x41d80000), f32::from_bits(0x40400000)),
];
#[test]
fn audit_cbrt_f32_vec() {
    for &(x, y) in CBRT_F32_VEC {
        let got = tr::cbrt_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "CBRT_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ASIN_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x3f4503a9), f32::from_bits(0x3f60d157)),
    (f32::from_bits(0x3e047102), f32::from_bits(0x3e04d041)),
    (f32::from_bits(0xbe931d8b), f32::from_bits(0xbe953808)),
    (f32::from_bits(0x3e86bd27), f32::from_bits(0x3e88583b)),
    (f32::from_bits(0x3ee15d2a), f32::from_bits(0x3ee95c28)),
    (f32::from_bits(0x3f59c7bc), f32::from_bits(0x3f8237a4)),
    (f32::from_bits(0x00000000), f32::from_bits(0x00000000)),
    (f32::from_bits(0x3f000000), f32::from_bits(0x3f060a92)),
    (f32::from_bits(0x3f7fbe77), f32::from_bits(0x3fc35650)),
];
#[test]
fn audit_asin_f32_vec() {
    for &(x, y) in ASIN_F32_VEC {
        let got = tr::asin_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ASIN_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ACOS_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xbeaef4d7), f32::from_bits(0x3ff5b34a)),
    (f32::from_bits(0x3ece0ef0), f32::from_bits(0x3f940b59)),
    (f32::from_bits(0xbe0784cb), f32::from_bits(0x3fda0d37)),
    (f32::from_bits(0x3f74b302), f32::from_bits(0x3e98b253)),
    (f32::from_bits(0xbf3d2b4c), f32::from_bits(0x4019bf33)),
    (f32::from_bits(0xbea62e4b), f32::from_bits(0x3ff35f9e)),
    (f32::from_bits(0x00000000), f32::from_bits(0x3fc90fdb)),
    (f32::from_bits(0x3f000000), f32::from_bits(0x3f860a92)),
    (f32::from_bits(0xbf7fbe77), f32::from_bits(0x40463315)),
];
#[test]
fn audit_acos_f32_vec() {
    for &(x, y) in ACOS_F32_VEC {
        let got = tr::acos_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ACOS_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ATAN_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x422b4ab7), f32::from_bits(0x3fc612cc)),
    (f32::from_bits(0x4109c908), f32::from_bits(0x3fba43b6)),
    (f32::from_bits(0x416a7cc7), f32::from_bits(0x3fc0576d)),
    (f32::from_bits(0xc0b9d658), f32::from_bits(0xbfb33c35)),
    (f32::from_bits(0x429f2ed8), f32::from_bits(0x3fc7742c)),
    (f32::from_bits(0x42594826), f32::from_bits(0x3fc6b4b0)),
    (f32::from_bits(0x00000000), f32::from_bits(0x00000000)),
    (f32::from_bits(0x3f800000), f32::from_bits(0x3f490fdb)),
];
#[test]
fn audit_atan_f32_vec() {
    for &(x, y) in ATAN_F32_VEC {
        let got = tr::atan_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ATAN_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const SINH_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc23a2af4), f32::from_bits(0xe08d9d91)),
    (f32::from_bits(0xc210fb82), f32::from_bits(0xd91ca570)),
    (f32::from_bits(0xc1cea8a4), f32::from_bits(0xd19a267f)),
    (f32::from_bits(0xc14c633b), f32::from_bits(0xc82c5d20)),
    (f32::from_bits(0x41c06487), f32::from_bits(0x504f49de)),
    (f32::from_bits(0xc200d431), f32::from_bits(0xd630b452)),
    (f32::from_bits(0x358637bd), f32::from_bits(0x358637bd)),
];
#[test]
fn audit_sinh_f32_vec() {
    for &(x, y) in SINH_F32_VEC {
        let got = tr::sinh_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "SINH_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const COSH_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc13d5ec9), f32::from_bits(0x4786d9cf)),
    (f32::from_bits(0x427f5859), f32::from_bits(0x6d08d570)),
    (f32::from_bits(0x4291e5a1), f32::from_bits(0x73976c04)),
    (f32::from_bits(0x418da5d2), f32::from_bits(0x4bbaaa58)),
    (f32::from_bits(0x428209c8), f32::from_bits(0x6ddf48d1)),
    (f32::from_bits(0xc29f7194), f32::from_bits(0x7881463b)),
    (f32::from_bits(0x358637bd), f32::from_bits(0x3f800000)),
];
#[test]
fn audit_cosh_f32_vec() {
    for &(x, y) in COSH_F32_VEC {
        let got = tr::cosh_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "COSH_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const TANH_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc0493e8c), f32::from_bits(0xbf7f0d13)),
    (f32::from_bits(0x404785ca), f32::from_bits(0x3f7effac)),
    (f32::from_bits(0x40c77bd5), f32::from_bits(0x3f7fff7f)),
    (f32::from_bits(0x4102a343), f32::from_bits(0x3f7ffffd)),
    (f32::from_bits(0xbfe50311), f32::from_bits(0xbf721786)),
    (f32::from_bits(0xc0fb5d34), f32::from_bits(0xbf7ffffb)),
    (f32::from_bits(0x358637bd), f32::from_bits(0x358637bd)),
    (f32::from_bits(0x42c80000), f32::from_bits(0x3f800000)),
];
#[test]
fn audit_tanh_f32_vec() {
    for &(x, y) in TANH_F32_VEC {
        let got = tr::tanh_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "TANH_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ERF_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x4033be88), f32::from_bits(0x3f7ffb53)),
    (f32::from_bits(0x404eb8f2), f32::from_bits(0x3f7fffad)),
    (f32::from_bits(0xc032e026), f32::from_bits(0xbf7ffaef)),
    (f32::from_bits(0x402d95a3), f32::from_bits(0x3f7ff7cb)),
    (f32::from_bits(0x3f96a4fb), f32::from_bits(0x3f676a70)),
    (f32::from_bits(0xc07a4bf6), f32::from_bits(0xbf7fffff)),
    (f32::from_bits(0x358637bd), f32::from_bits(0x359772d0)),
];
#[test]
fn audit_erf_f32_vec() {
    for &(x, y) in ERF_F32_VEC {
        let got = sp::erf_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ERF_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ERFC_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xbf539235), f32::from_bits(0x3fe0f5f7)),
    (f32::from_bits(0xc01d7750), f32::from_bits(0x3fffef8b)),
    (f32::from_bits(0xbf116b70), f32::from_bits(0x3fca0321)),
    (f32::from_bits(0x407ac756), f32::from_bits(0x3300d19e)),
    (f32::from_bits(0x3fce1524), f32::from_bits(0x3cbab528)),
    (f32::from_bits(0x3fc88988), f32::from_bits(0x3cdadb3e)),
    (f32::from_bits(0x41200000), f32::from_bits(0x00000001)),
    (f32::from_bits(0x41a00000), f32::from_bits(0x00000000)),
];
#[test]
fn audit_erfc_f32_vec() {
    for &(x, y) in ERFC_F32_VEC {
        let got = sp::erfc_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ERFC_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const GAMMA_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x40551723), f32::from_bits(0x403118fd)),
    (f32::from_bits(0x41de58d6), f32::from_bits(0x6d8e0691)),
    (f32::from_bits(0x4016645e), f32::from_bits(0x3f99fa9f)),
    (f32::from_bits(0x40c03d70), f32::from_bits(0x42f31784)),
    (f32::from_bits(0x409d787d), f32::from_bits(0x41aa91db)),
    (f32::from_bits(0x41d37d60), f32::from_bits(0x6a53961d)),
    (f32::from_bits(0xbf000000), f32::from_bits(0xc062dfc5)),
    (f32::from_bits(0x3f000000), f32::from_bits(0x3fe2dfc5)),
];
#[test]
fn audit_gamma_f32_vec() {
    for &(x, y) in GAMMA_F32_VEC {
        let got = sp::gamma_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4,
            "GAMMA_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const J0_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x3f2d1500), f32::from_bits(0x3f6391ec)),
    (f32::from_bits(0x420a0f98), f32::from_bits(0xbdbb6e8a)),
    (f32::from_bits(0x415dac91), f32::from_bits(0x3e413672)),
    (f32::from_bits(0x4157d79e), f32::from_bits(0x3e5c85c1)),
    (f32::from_bits(0x41b287b5), f32::from_bits(0xbe1a8082)),
    (f32::from_bits(0x4246d0e5), f32::from_bits(0x3ccb95e7)),
    (f32::from_bits(0x49742400), f32::from_bits(0x39ad8fd7)),
];
#[test]
fn audit_j0_f32_vec() {
    for &(x, y) in J0_F32_VEC {
        let got = sp::j0_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4 || (got - y).abs() <= 1e-7,
            "J0_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const Y0_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x422beb59), f32::from_bits(0xbdf33cab)),
    (f32::from_bits(0x409edf09), f32::from_bits(0xbe9b2ee4)),
    (f32::from_bits(0x41fc7e53), f32::from_bits(0xbdae87e2)),
    (f32::from_bits(0x421c43ea), f32::from_bits(0x3d8ef714)),
    (f32::from_bits(0x40e784c7), f32::from_bits(0x3d3478a5)),
    (f32::from_bits(0x420b7f39), f32::from_bits(0x3d7bbbbb)),
    (f32::from_bits(0x49742400), f32::from_bits(0xba3e4eec)),
];
#[test]
fn audit_y0_f32_vec() {
    for &(x, y) in Y0_F32_VEC {
        let got = sp::y0_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4 || (got - y).abs() <= 1e-7,
            "Y0_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

// ---------------------------------------------------------------------------
// Golden cases G-SM-10 .. G-SM-26 and G-SM-34
// ---------------------------------------------------------------------------

const SIN_1E12: f64 = f64::from_bits(0xbfe38f4477984352);
const COS_1E12: f64 = f64::from_bits(0x3fe9538731dff223);
const SIN_1E100: f64 = f64::from_bits(0xbfd85c5e5b929359);
const COS_1E100: f64 = f64::from_bits(0x3fed9757496841f5);
const SIN_1E308: f64 = f64::from_bits(0x3fdd0472b6b4d936);
const COS_1E308: f64 = f64::from_bits(0xbfec859a523ff229);
const TAN_1E12: f64 = f64::from_bits(0xbfe8b6bb0174398f);
const TAN_HALF_PI_M1E8: f64 = f64::from_bits(0x4197d783fffb5059);
const EXPM1_1E12: f64 = f64::from_bits(0x3d719799812df3bd);
const LOG1P_1E12: f64 = f64::from_bits(0x3d719799812de065);
const ERF_1E12: f64 = f64::from_bits(0x3d73d9c49b6a903e);
const ERF_0_5: f64 = f64::from_bits(0x3fe0a7ef5c18edd2);
const ERF_3: f64 = f64::from_bits(0x3fefffd1ac4135f9);
const ERFC_20: f64 = f64::from_bits(0x1b8b54f244df93df);
const GAMMA_HALF: f64 = f64::from_bits(0x3ffc5bf891b4ef6b);
const DIGAMMA_1: f64 = f64::from_bits(0xbfe2788cfc6fb619);
const DIGAMMA_HALF: f64 = f64::from_bits(0xbfff6a897d3214fc);
const DIGAMMA_NEG_HALF: f64 = f64::from_bits(0x3fa2aed059bd608a);
const BETALN_100_200: f64 = f64::from_bits(0xc068044b4d990d22);
const J0_1E6: f64 = f64::from_bits(0x3f35b1faeae6a806);
const Y0_1E6: f64 = f64::from_bits(0xbf47c9dd87da7b61);
const J0_1: f64 = f64::from_bits(0x3fe87c7fdbd7b8f0);
const J1_1: f64 = f64::from_bits(0x3fdc29c9ee970c6c);
const Y0_1: f64 = f64::from_bits(0x3fb6980226f358df);
const Y1_1: f64 = f64::from_bits(0xbfe8ffb207d66b94);
const HYPOT_1E200: f64 = f64::from_bits(0x697d8f9811335b57);

/// `G-SM-10`: Pythagorean identity `|sin²(x) + cos²(x) - 1| < 1e-14` over
/// `x ∈ [0, 1e5]` (`BUG-RS-012`).
#[test]
fn g_sm_10_pythagorean_identity() {
    let steps: i32 = if cfg!(miri) { 100 } else { 4_000 };
    for i in 0..steps {
        let x = f64::from(i) * (1.0e5 / f64::from(steps - 1));
        let s = tr::sin_f64(x);
        let c = tr::cos_f64(x);
        let err = (s * s + c * c - 1.0).abs();
        assert!(err < 1.0e-14, "sin^2+cos^2-1 = {err} at x={x}");
        let ns = tr::sin_f64(-x);
        let nc = tr::cos_f64(-x);
        let nerr = (ns * ns + nc * nc - 1.0).abs();
        assert!(nerr < 1.0e-14, "negative identity error {nerr} at x={x}");
    }
}

/// `G-SM-11`: huge-argument trig via the 1216-bit Payne-Hanek tier (`N24`).
#[test]
fn g_sm_11_payne_hanek_huge() {
    check_ulp("sin(1e12)", 1.0e12, tr::sin_f64(1.0e12), SIN_1E12, 2);
    check_ulp("cos(1e12)", 1.0e12, tr::cos_f64(1.0e12), COS_1E12, 2);
    check_ulp("sin(1e100)", 1.0e100, tr::sin_f64(1.0e100), SIN_1E100, 2);
    check_ulp("cos(1e100)", 1.0e100, tr::cos_f64(1.0e100), COS_1E100, 2);
    check_ulp("sin(1e308)", 1.0e308, tr::sin_f64(1.0e308), SIN_1E308, 2);
    check_ulp("cos(1e308)", 1.0e308, tr::cos_f64(1.0e308), COS_1E308, 2);
    // Non-finite inputs return NaN quietly.
    assert!(tr::sin_f64(f64::INFINITY).is_nan());
    assert!(tr::cos_f64(f64::NEG_INFINITY).is_nan());
}

/// `G-SM-12`: `tan(π/2 - 1e-8)` and `tan(1e12)` within 2 ULP.
#[test]
fn g_sm_12_tan_edges() {
    check_ulp("tan(1e12)", 1.0e12, tr::tan_f64(1.0e12), TAN_1E12, 2);
    let x = core::f64::consts::FRAC_PI_2 - 1.0e-8;
    check_ulp("tan(pi/2-1e-8)", x, tr::tan_f64(x), TAN_HALF_PI_M1E8, 2);
}

/// `G-SM-13`: exp family accuracy, overflow/underflow saturation, and IEEE
/// `OVERFLOW`/`UNDERFLOW` raising under `ErrAction::Raise`.
#[test]
fn g_sm_13_exp_family() {
    assert_eq!(tr::exp_f64(710.0), f64::INFINITY);
    assert_eq!(tr::exp_f64(-800.0), 0.0);
    check_ulp(
        "expm1(1e-12)",
        1.0e-12,
        tr::expm1_f64(1.0e-12),
        EXPM1_1E12,
        2,
    );
    assert_eq!(tr::exp_f64(0.0), 1.0);
    assert_eq!(tr::exp2_f64(10.0), 1024.0);
    assert_eq!(tr::exp2_f64(-2.0), 0.25);

    let guard = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
    assert_eq!(
        tr::exp_f64_checked(710.0),
        Err(SimdError::IeeeException {
            op: "exp",
            flags: IeeeFlags::OVERFLOW,
        })
    );
    assert_eq!(
        tr::exp_f64_checked(-800.0),
        Err(SimdError::IeeeException {
            op: "exp",
            flags: IeeeFlags::UNDERFLOW,
        })
    );
    drop(guard);
}

/// `G-SM-14`: log family accuracy, `log(0) = -inf`, `log(-1) = NaN`, and IEEE
/// `DIVIDE_BY_ZERO` / `INVALID` raising.
#[test]
fn g_sm_14_log_family() {
    assert_eq!(tr::log_f64(0.0), f64::NEG_INFINITY);
    assert!(tr::log_f64(-1.0).is_nan());
    check_ulp(
        "log1p(1e-12)",
        1.0e-12,
        tr::log1p_f64(1.0e-12),
        LOG1P_1E12,
        2,
    );
    assert_eq!(tr::log2_f64(1024.0), 10.0);
    assert_eq!(tr::log10_f64(1000.0), 3.0);
    assert_eq!(tr::log1p_f64(-1.0), f64::NEG_INFINITY);
    assert!(tr::log1p_f64(-2.0).is_nan());

    let guard = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
    assert_eq!(
        tr::log_f64_checked(0.0),
        Err(SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        })
    );
    assert_eq!(
        tr::log_f64_checked(-1.0),
        Err(SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::INVALID,
        })
    );
    drop(guard);
}

/// `G-SM-15`: inverse trig quadrants, signed-zero `atan2`, and infinities.
#[test]
fn g_sm_15_inverse_trig() {
    assert_eq!(tr::atan2_f64(0.0, 0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(tr::atan2_f64(-0.0, 0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(tr::atan2_f64(0.0, -0.0), core::f64::consts::PI);
    assert_eq!(tr::atan2_f64(-0.0, -0.0), -core::f64::consts::PI);
    assert_eq!(tr::atan2_f64(0.0, -1.0), core::f64::consts::PI);
    assert_eq!(tr::atan2_f64(-0.0, -1.0), -core::f64::consts::PI);
    assert_eq!(tr::atan2_f64(1.0, f64::INFINITY), 0.0);
    assert_eq!(tr::atan2_f64(1.0, f64::NEG_INFINITY), core::f64::consts::PI);
    assert_eq!(
        tr::atan2_f64(f64::INFINITY, f64::INFINITY),
        core::f64::consts::FRAC_PI_4
    );
    assert_eq!(
        tr::atan2_f64(f64::NEG_INFINITY, f64::NEG_INFINITY),
        -3.0 * core::f64::consts::FRAC_PI_4
    );
    assert_eq!(
        tr::atan2_f64(f64::INFINITY, f64::NEG_INFINITY),
        3.0 * core::f64::consts::FRAC_PI_4
    );
    assert_eq!(tr::asin_f64(1.0), core::f64::consts::FRAC_PI_2);
    assert_eq!(tr::asin_f64(-1.0), -core::f64::consts::FRAC_PI_2);
    assert_eq!(tr::acos_f64(1.0), 0.0);
    assert_eq!(tr::acos_f64(-1.0), core::f64::consts::PI);
    assert!(tr::asin_f64(1.5).is_nan());
    assert!(tr::acos_f64(-1.5).is_nan());
}

/// `G-SM-16`: hyperbolic saturation and domain edge cases.
#[test]
fn g_sm_16_hyperbolic_edges() {
    assert_eq!(tr::tanh_f64(100.0), 1.0);
    assert_eq!(tr::tanh_f64(-100.0), -1.0);
    assert!(tr::acosh_f64(0.5).is_nan());
    assert_eq!(tr::acosh_f64(1.0), 0.0);
    assert_eq!(tr::acosh_f64(f64::INFINITY), f64::INFINITY);
    assert_eq!(tr::atanh_f64(1.0), f64::INFINITY);
    assert_eq!(tr::atanh_f64(-1.0), f64::NEG_INFINITY);
    assert!(tr::atanh_f64(1.5).is_nan());
    assert_eq!(tr::sinh_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(tr::sinh_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert!(tr::cosh_f64(f64::INFINITY).is_infinite());
}

/// `G-SM-17`: `pow` special cases and exact integer powers.
#[test]
fn g_sm_17_pow_edges() {
    assert_eq!(tr::pow_f64(0.0, 0.0), 1.0);
    assert_eq!(tr::pow_f64(-2.0, 3.0), -8.0);
    assert!(tr::pow_f64(-2.0, 0.5).is_nan());
    assert_eq!(tr::pow_f64(2.0, 1024.0), f64::INFINITY);
    assert_eq!(tr::pow_f64(2.0, 10.0), 1024.0);
    assert_eq!(tr::pow_f64(-2.0, 2.0), 4.0);
    assert_eq!(tr::pow_f64(0.0, -1.0), f64::INFINITY);
    assert_eq!(tr::pow_f64(-0.0, -1.0), f64::NEG_INFINITY);
    assert_eq!(tr::pow_f64(-0.0, 2.0), 0.0);
    assert_eq!(tr::pow_f64(1.0, f64::NAN), 1.0);
}

/// `G-SM-18`: `cbrt` signed zero/negative inputs and overflow-free `hypot`.
#[test]
fn g_sm_18_cbrt_hypot() {
    assert_eq!(tr::cbrt_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert!((tr::cbrt_f64(-27.0) + 3.0).abs() <= 1.0e-14);
    let h = tr::hypot_f64(1.0e200, 1.0e200);
    assert!(h.is_finite());
    check_ulp("hypot(1e200, 1e200)", 1.0e200, h, HYPOT_1E200, 2);
    assert_eq!(tr::hypot_f64(f64::INFINITY, 1.0), f64::INFINITY);
    assert!(tr::hypot_f64(f64::NAN, f64::INFINITY).is_infinite());
}

/// `G-SM-19`: exact Banker's rounding, floor, ceil, trunc for `f32` and `f64`.
#[test]
fn g_sm_19_rounding() {
    assert_eq!(tr::round_rne_f64(0.5), 0.0);
    assert_eq!(tr::round_rne_f64(1.5), 2.0);
    assert_eq!(tr::round_rne_f64(2.5), 2.0);
    assert_eq!(tr::round_rne_f64(3.5), 4.0);
    assert_eq!(tr::round_rne_f64(-0.5).to_bits(), (-0.0f64).to_bits());
    assert_eq!(tr::round_rne_f64(-2.5), -2.0);
    assert_eq!(tr::floor_f64(-1.5), -2.0);
    assert_eq!(tr::ceil_f64(-1.5), -1.0);
    assert_eq!(tr::trunc_f64(-1.5), -1.0);
    assert_eq!(tr::trunc_f64(-0.5).to_bits(), (-0.0f64).to_bits());

    assert_eq!(tr::round_rne_f32(0.5), 0.0);
    assert_eq!(tr::round_rne_f32(1.5), 2.0);
    assert_eq!(tr::round_rne_f32(2.5), 2.0);
    assert_eq!(tr::round_rne_f32(3.5), 4.0);
    assert_eq!(tr::round_rne_f32(-0.5).to_bits(), (-0.0f32).to_bits());
    assert_eq!(tr::round_rne_f32(-2.5), -2.0);
    assert_eq!(tr::floor_f32(-1.5), -2.0);
    assert_eq!(tr::ceil_f32(-1.5), -1.0);
    assert_eq!(tr::trunc_f32(-1.5), -1.0);
}

/// `G-SM-20`: `erf`/`erfc` accuracy, small-argument relative precision, and the
/// accurate `erfc(20)` tail.
#[test]
fn g_sm_20_erf_erfc() {
    check_ulp("erf(1e-12)", 1.0e-12, sp::erf_f64(1.0e-12), ERF_1E12, 2);
    check_ulp("erf(0.5)", 0.5, sp::erf_f64(0.5), ERF_0_5, 2);
    check_ulp("erf(3.0)", 3.0, sp::erf_f64(3.0), ERF_3, 2);
    check_ulp("erfc(20.0)", 20.0, sp::erfc_f64(20.0), ERFC_20, 2);
    assert!(sp::erfc_f64(20.0) > 0.0);
    assert_eq!(sp::erf_f64(f64::INFINITY), 1.0);
    assert_eq!(sp::erf_f64(f64::NEG_INFINITY), -1.0);
    assert_eq!(sp::erfc_f64(f64::INFINITY), 0.0);
    assert_eq!(sp::erfc_f64(f64::NEG_INFINITY), 2.0);
    assert_eq!(sp::erf_f64(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(sp::erfc_f64(0.0), 1.0);
}

/// `G-SM-21`: gamma poles, `gamma(0.5) = √π`, and `lgamma(-1) = +inf`.
#[test]
fn g_sm_21_gamma() {
    assert_eq!(sp::gamma_f64(0.0), f64::INFINITY);
    assert_eq!(sp::gamma_f64(-0.0), f64::NEG_INFINITY);
    assert!(sp::gamma_f64(-1.0).is_nan());
    check_ulp("gamma(0.5)", 0.5, sp::gamma_f64(0.5), GAMMA_HALF, 4);
    check_ulp(
        "gamma(-0.5)",
        -0.5,
        sp::gamma_f64(-0.5),
        -2.0 * GAMMA_HALF,
        4,
    );
    assert_eq!(sp::lgamma_f64(-1.0), f64::INFINITY);
    assert_eq!(sp::lgamma_f64(0.0), f64::INFINITY);
    assert_eq!(sp::lgamma_f64(1.0), 0.0);
    assert_eq!(sp::lgamma_f64(2.0), 0.0);
    assert_eq!(sp::gamma_f64(f64::INFINITY), f64::INFINITY);
}

/// `G-SM-22`: digamma special values and reflection.
#[test]
fn g_sm_22_digamma() {
    check_ulp("digamma(1.0)", 1.0, sp::digamma_f64(1.0), DIGAMMA_1, 4);
    check_ulp("digamma(0.5)", 0.5, sp::digamma_f64(0.5), DIGAMMA_HALF, 4);
    check_ulp(
        "digamma(-0.5)",
        -0.5,
        sp::digamma_f64(-0.5),
        DIGAMMA_NEG_HALF,
        4,
    );
    assert!(sp::digamma_f64(-1.0).is_nan());
    assert_eq!(sp::digamma_f64(0.0), f64::NEG_INFINITY);
}

/// `G-SM-23`: beta and betaln accuracy and overflow freedom.
#[test]
fn g_sm_23_beta() {
    check_ulp("beta(2, 3)", 2.0, sp::beta_f64(2.0, 3.0), 1.0 / 12.0, 4);
    let bl = sp::betaln_f64(100.0, 200.0);
    assert!(bl.is_finite());
    check_ulp("betaln(100, 200)", 100.0, bl, BETALN_100_200, 4);
    assert!(sp::beta_f64(100.0, 200.0).is_finite());
}

/// `G-SM-24`: Bessel special values and asymptotic accuracy.
#[test]
fn g_sm_24_bessel() {
    assert_eq!(sp::j0_f64(0.0), 1.0);
    assert_eq!(sp::j1_f64(0.0), 0.0);
    check_ulp_or_abs("j0(1e6)", 1.0e6, sp::j0_f64(1.0e6), J0_1E6, 4, 1.0e-15);
    check_ulp_or_abs("y0(1e6)", 1.0e6, sp::y0_f64(1.0e6), Y0_1E6, 4, 1.0e-15);
    check_ulp("j0(1.0)", 1.0, sp::j0_f64(1.0), J0_1, 4);
    check_ulp("j1(1.0)", 1.0, sp::j1_f64(1.0), J1_1, 4);
    check_ulp("y0(1.0)", 1.0, sp::y0_f64(1.0), Y0_1, 4);
    check_ulp("y1(1.0)", 1.0, sp::y1_f64(1.0), Y1_1, 4);
    assert_eq!(sp::y0_f64(0.0), f64::NEG_INFINITY);
    assert_eq!(sp::y1_f64(0.0), f64::NEG_INFINITY);
    assert!(sp::y0_f64(-1.0).is_nan());
    assert!(sp::y1_f64(-1.0).is_nan());
}

/// `G-SM-25`: numerically stable `logsumexp` and `softmax`.
#[test]
fn g_sm_25_logsumexp_softmax() {
    let l = sp::logsumexp_f64(&[1000.0, 1001.0]);
    assert!(l.is_finite());
    let expected = 1001.0 + tr::log_f64(1.0 + tr::exp_f64(-1.0));
    check_ulp("logsumexp([1000,1001])", 1001.0, l, expected, 2);
    assert_eq!(
        sp::logsumexp_f64(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
        f64::NEG_INFINITY
    );
    assert_eq!(sp::logsumexp_f64(&[]), f64::NEG_INFINITY);
    assert_eq!(sp::logsumexp_f64(&[f64::INFINITY, 0.0]), f64::INFINITY);
    assert!(sp::logsumexp_f64(&[f64::NAN, 0.0]).is_nan());

    let mut dst = [0.0_f64; 2];
    assert!(sp::softmax_f64_slice(&[1000.0, 1000.0], &mut dst).is_ok());
    assert!((dst[0] - 0.5).abs() < 1.0e-15);
    assert!((dst[1] - 0.5).abs() < 1.0e-15);
    let mut empty: [f64; 0] = [];
    assert!(sp::softmax_f64_slice(&[], &mut empty).is_ok());
    let mut bad = [0.0_f64; 1];
    assert_eq!(
        sp::softmax_f64_slice(&[1.0, 2.0], &mut bad),
        Err(SimdError::InvalidBufferLength {
            op: "softmax",
            expected: 2,
            actual: 1,
        })
    );
    let mut nan_dst = [0.0_f64; 2];
    assert!(sp::softmax_f64_slice(&[f64::NAN, 1.0], &mut nan_dst).is_ok());
    assert!(nan_dst[0].is_nan() && nan_dst[1].is_nan());
}

/// `G-SM-26`: expit saturation at both tails and exact midpoint.
#[test]
fn g_sm_26_expit() {
    assert_eq!(sp::expit_f64(1000.0), 1.0);
    assert_eq!(sp::expit_f64(-1000.0), 0.0);
    assert_eq!(sp::expit_f64(0.0), 0.5);
    assert_eq!(sp::expit_f64(f64::INFINITY), 1.0);
    assert_eq!(sp::expit_f64(f64::NEG_INFINITY), 0.0);
}

/// Deterministic 64-bit LCG used by the `DD128` cross-check.
fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

/// `G-SM-34`: `f64` `exp`/`log`/`sin`/`cos` vs `bopix-verified::DD128` across
/// 10,000 pseudo-random inputs (reduced under Miri).
///
/// `exp` and `log` are checked strictly at `<= 2 ULP`. For `sin`/`cos`, values
/// close to a zero crossing also accept an absolute error `<= 1e-15`, matching
/// the Phase 3 contract for near-zero behaviour.
#[test]
fn g_sm_34_dd128_cross_check() {
    let count = if cfg!(miri) { 80 } else { 10_000 };
    let mut state = 0x1234_5678_9abc_def0_u64;
    let scale = 1.0 / ((1_u64 << 53) as f64);
    for _ in 0..count {
        let u = (lcg(&mut state) >> 11) as f64 * scale;
        let xe = (u * 2.0 - 1.0) * 700.0;
        let xl = 10.0_f64.powf((u * 2.0 - 1.0) * 300.0);
        let xt = (u * 2.0 - 1.0) * 1.0e15;

        let exp_ref = DD128::from_f64(xe).exp().to_f64();
        let got_exp = tr::exp_f64(xe);
        assert!(
            ulp_f64(got_exp, exp_ref) <= 2,
            "exp({xe}) = {got_exp:e}, DD128 = {exp_ref:e}"
        );

        let log_ref = DD128::from_f64(xl).log().to_f64();
        let got_log = tr::log_f64(xl);
        assert!(
            ulp_f64(got_log, log_ref) <= 2,
            "log({xl}) = {got_log:e}, DD128 = {log_ref:e}"
        );

        let sin_ref = DD128::from_f64(xt).sin().to_f64();
        let got_sin = tr::sin_f64(xt);
        let sin_ulp = ulp_f64(got_sin, sin_ref);
        assert!(
            sin_ulp <= 2 || (got_sin - sin_ref).abs() <= 1.0e-15,
            "sin({xt}) = {got_sin:e}, DD128 = {sin_ref:e}, {sin_ulp} ULP"
        );

        let cos_ref = DD128::from_f64(xt).cos().to_f64();
        let got_cos = tr::cos_f64(xt);
        let cos_ulp = ulp_f64(got_cos, cos_ref);
        assert!(
            cos_ulp <= 2 || (got_cos - cos_ref).abs() <= 1.0e-15,
            "cos({xt}) = {got_cos:e}, DD128 = {cos_ref:e}, {cos_ulp} ULP"
        );
    }
}

// ---------------------------------------------------------------------------
// Adversarial regression vectors (offline mpmath 120-450 decimal digits)
// ---------------------------------------------------------------------------

#[test]
fn audit_pow_adversarial_edges_f64_and_f32() {
    // f64
    assert_eq!(tr::pow_f64(-1.0, f64::INFINITY).to_bits(), 1.0f64.to_bits());
    assert_eq!(
        tr::pow_f64(-1.0, f64::NEG_INFINITY).to_bits(),
        1.0f64.to_bits()
    );
    assert_eq!(tr::pow_f64(-2.0, 1.0e16).to_bits(), f64::INFINITY.to_bits());
    assert_eq!(tr::pow_f64(-0.5, 1.0e16).to_bits(), 0.0f64.to_bits());
    assert_eq!(
        tr::pow_f64(-0.5, -1.0e16).to_bits(),
        f64::INFINITY.to_bits()
    );
    assert_eq!(tr::pow_f64(f64::NAN, 0.0).to_bits(), 1.0f64.to_bits());
    assert_eq!(tr::pow_f64(1.0, f64::NAN).to_bits(), 1.0f64.to_bits());

    // f32
    assert_eq!(tr::pow_f32(-1.0, f32::INFINITY).to_bits(), 1.0f32.to_bits());
    assert_eq!(
        tr::pow_f32(-1.0, f32::NEG_INFINITY).to_bits(),
        1.0f32.to_bits()
    );
    assert_eq!(tr::pow_f32(-2.0, 1.0e8).to_bits(), f32::INFINITY.to_bits());
    assert_eq!(tr::pow_f32(-0.5, 1.0e8).to_bits(), 0.0f32.to_bits());
    assert_eq!(tr::pow_f32(-0.5, -1.0e8).to_bits(), f32::INFINITY.to_bits());
    assert_eq!(tr::pow_f32(f32::NAN, 0.0).to_bits(), 1.0f32.to_bits());
    assert_eq!(tr::pow_f32(1.0, f32::NAN).to_bits(), 1.0f32.to_bits());
}

#[test]
fn audit_expit_f64_deep_negative_tails() {
    let cases: &[(f64, f64)] = &[
        (-40.1, f64::from_bits(0x3c51ba46d6527705)),
        (-100.0, f64::from_bits(0x36ea8c1f14e2af5d)),
        (-700.0, f64::from_bits(0x00d14f2b0fb9307f)),
        (-740.0, f64::from_bits(0x0000000000000055)), // subnormal
    ];
    for &(x, expected) in cases {
        check_ulp("expit_tail", x, sp::expit_f64(x), expected, 2);
    }
}

#[test]
fn audit_beta_f64_negative_non_integer_signs() {
    // beta(-0.5, 2.5) = -4.71238898038469... (negative!)
    let b1 = sp::beta_f64(-0.5, 2.5);
    assert!(b1 < 0.0, "beta(-0.5, 2.5) must be negative, got {b1}");
    check_ulp(
        "beta(-0.5, 2.5)",
        -0.5,
        b1,
        f64::from_bits(0xc012d97c7f3321d2),
        4,
    );
    // beta(-1.5, 2.5) = +pi (positive!)
    let b2 = sp::beta_f64(-1.5, 2.5);
    assert!(b2 > 0.0, "beta(-1.5, 2.5) must be positive, got {b2}");
    check_ulp(
        "beta(-1.5, 2.5)",
        -1.5,
        b2,
        f64::from_bits(0x400921fb54442d18),
        4,
    );
}

#[test]
fn audit_erfc_f64_panel_seam_above_8() {
    let cases: &[(f64, f64)] = &[
        (8.0, f64::from_bits(0x39ec74fc41217dfb)),
        (8.0001, f64::from_bits(0x39ec693fc479dfbd)),
        (8.001, f64::from_bits(0x39ec0076a0455614)),
        (8.01, f64::from_bits(0x39e83799f029139d)),
        (8.1, f64::from_bits(0x39c679ddb35d66d0)),
        (8.5, f64::from_bits(0x392caf8458ad2a12)),
    ];
    for &(x, expected) in cases {
        check_ulp("erfc_seam", x, sp::erfc_f64(x), expected, 2);
    }
}

#[test]
fn audit_negative_zero_signs_public_trig_and_special() {
    // Public `-0.0` sign contracts (`special::sin_pi` itself is module-private).
    assert_eq!(tr::sin_f64(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(sp::gamma_f64(-0.0).to_bits(), f64::NEG_INFINITY.to_bits());
    assert_eq!(sp::digamma_f64(-0.0).to_bits(), f64::INFINITY.to_bits());
}

#[test]
fn audit_payne_hanek_boundaries_and_specials() {
    use bopix_simd::range_reduce::reduce_payne_hanek_f64;

    // 0.0 and subnormals
    let r_zero = reduce_payne_hanek_f64(0.0);
    assert!(r_zero.r.is_finite() && r_zero.r == 0.0 && r_zero.quadrant == 0);
    for sub in [
        f64::from_bits(1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::MIN_POSITIVE,
    ] {
        let red = reduce_payne_hanek_f64(sub);
        assert!(red.r.is_finite(), "subnormal {sub:e} produced non-finite r");
        assert!(
            red.r.abs() <= core::f64::consts::FRAC_PI_4 + 1.0e-15,
            "subnormal {sub:e} out of range: {}",
            red.r
        );
        assert_eq!(red.quadrant, 0, "subnormal {sub:e} quadrant");
        assert!(
            (red.r - sub).abs() <= 1.0e-320 || ulp_f64(red.r, sub) <= 2,
            "subnormal {sub:e} remainder mismatch: {}",
            red.r
        );
    }

    // Non-finite inputs must yield NaN quietly.
    for nf in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(
            reduce_payne_hanek_f64(nf).r.is_nan(),
            "reduce_payne_hanek_f64({nf}) must yield NaN"
        );
    }

    // `frac` near `2^127 - 1` (including `FRAC_PI_4`, where `(frac as f64) * 2^-128 == 0.5`),
    // near `pi/2` multiples, `1e300`, and `f64::MAX`. References from mpmath (450 dps).
    let refs: &[(f64, u32, f64, f64, f64)] = &[
        (
            f64::from_bits(0x3fe921fb54442d18), // pi/4: frac/2^128 = 0.5 - 1.95e-17
            0,
            f64::from_bits(0x3fe921fb54442d18),
            f64::from_bits(0x3fe6a09e667f3bcc),
            f64::from_bits(0x3fe6a09e667f3bcd),
        ),
        (
            f64::from_bits(0x43356a4aa740a5a7), // frac/2^128 = 0.5 + 2.21e-17
            0,
            f64::from_bits(0xbfe921fb54442d18),
            f64::from_bits(0xbfe6a09e667f3bcc),
            f64::from_bits(0x3fe6a09e667f3bcd),
        ),
        (
            f64::from_bits(0x42d8577cec54ab80), // frac/2^128 = 0.5 - 8.26e-17
            2,
            f64::from_bits(0x3fe921fb54442d17),
            f64::from_bits(0xbfe6a09e667f3bcc),
            f64::from_bits(0xbfe6a09e667f3bcd),
        ),
        (
            f64::from_bits(0x432508ecb38f52f9), // frac/2^128 = 0.5 + 5.23e-17
            1,
            f64::from_bits(0xbfe921fb54442d18),
            f64::from_bits(0x3fe6a09e667f3bcd),
            f64::from_bits(0x3fe6a09e667f3bcc),
        ),
        (
            f64::from_bits(0x41a2b9b0a480257c), // near 100000001 * pi/2
            1,
            f64::from_bits(0xbe3830e2a9e054d3),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x3e3830e2a9e054d3),
        ),
        (
            f64::from_bits(0x3ff921fb54442d18), // pi/2
            1,
            f64::from_bits(0xbc91a62633145c07),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x3c91a62633145c07),
        ),
        (
            1.0e300,
            3,
            f64::from_bits(0xbfe39e51e3b9d3d4),
            f64::from_bits(0xbfea2c16b010e385),
            f64::from_bits(0xbfe2699022adc4c1),
        ),
        (
            f64::MAX,
            2,
            f64::from_bits(0xbf7453020ff06b39),
            f64::from_bits(0x3f7452fc98b34e97),
            f64::from_bits(0xbfefffe62ecfab75),
        ),
    ];
    for &(x, _want_q, _want_r, want_sin, want_cos) in refs {
        let red = reduce_payne_hanek_f64(x);
        assert!(red.r.is_finite());
        assert!(
            red.r.abs() <= core::f64::consts::FRAC_PI_4 + 1.0e-15,
            "r out of [-pi/4, pi/4] for {x:e}: {}",
            red.r
        );
        assert!(red.quadrant <= 3);
        let (sr, cr) = tr::sin_cos_xy(red.r);
        let (sin_rec, cos_rec) = match red.quadrant & 3 {
            0 => (sr, cr),
            1 => (cr, -sr),
            2 => (-sr, -cr),
            _ => (-cr, sr),
        };
        assert!(
            (sin_rec - want_sin).abs() <= 2.0e-15,
            "PH sin mismatch for x=0x{:016x} ({x:e}): q={} r={:e} -> {sin_rec:e} vs {want_sin:e}",
            x.to_bits(),
            red.quadrant,
            red.r
        );
        assert!(
            (cos_rec - want_cos).abs() <= 2.0e-15,
            "PH cos mismatch for x=0x{:016x} ({x:e}): q={} r={:e} -> {cos_rec:e} vs {want_cos:e}",
            x.to_bits(),
            red.quadrant,
            red.r
        );
        check_ulp("ph_sin", x, tr::sin_f64(x), want_sin, 2);
        check_ulp("ph_cos", x, tr::cos_f64(x), want_cos, 2);
    }
}

#[test]
fn audit_pi_over_2_fixed_point_constants_and_verify_tables() {
    // Exact 120-digit mpmath fixed-point encodings of pi/2:
    //   floor(pi/2 * 2^124) = 0x1921fb54442d1846_9898cc51701b839a
    //   floor(pi/2 * 2^252) = 0x1921fb54442d1846_9898cc51701b839a_252049c1114cf98e_804177d4c7627364
    assert_eq!(
        bopix_simd::coeffs::PI_OVER_2_128_HI,
        0x1921_fb54_442d_1846,
        "PI_OVER_2_128_HI mismatch"
    );
    assert_eq!(
        bopix_simd::coeffs::PI_OVER_2_128_LO,
        0x9898_cc51_701b_839a,
        "PI_OVER_2_128_LO mismatch"
    );
    assert_eq!(
        bopix_simd::coeffs::PI_OVER_2_256_LE,
        [
            0x8041_77d4_c762_7364,
            0x2520_49c1_114c_f98e,
            0x9898_cc51_701b_839a,
            0x1921_fb54_442d_1846,
        ],
        "PI_OVER_2_256_LE mismatch"
    );
    assert!(bopix_simd::coeffs::verify_coeff_tables().is_ok());
}

// ---------------------------------------------------------------------------
// Missing f32 ULP vectors (offline mpmath 120-digit references)
// ---------------------------------------------------------------------------

const EXP2_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc2fd0000), f32::from_bits(0x005a827a)), // -126.5
    (f32::from_bits(0xc1240000), f32::from_bits(0x3a5744fd)), // -10.25
    (f32::from_bits(0xbf000000), f32::from_bits(0x3f3504f3)), // -0.5
    (f32::from_bits(0x00000000), f32::from_bits(0x3f800000)), // 0.0
    (f32::from_bits(0x3f000000), f32::from_bits(0x3fb504f3)), // 0.5
    (f32::from_bits(0x3fc00000), f32::from_bits(0x403504f3)), // 1.5
    (f32::from_bits(0x412c0000), f32::from_bits(0x44d744fd)), // 10.75
    (f32::from_bits(0x42fe0000), f32::from_bits(0x7f000000)), // 127.0
];
#[test]
fn audit_exp2_f32_vec() {
    for &(x, y) in EXP2_F32_VEC {
        let got = tr::exp2_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "EXP2_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const LOG2_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x02081cea), f32::from_bits(0xc2f5d29b)), // 1e-37
    (f32::from_bits(0x3e000000), f32::from_bits(0xc0400000)), // 0.125
    (f32::from_bits(0x3f000000), f32::from_bits(0xbf800000)), // 0.5
    (f32::from_bits(0x3f800000), f32::from_bits(0x00000000)), // 1.0
    (f32::from_bits(0x3fc00000), f32::from_bits(0x3f15c01a)), // 1.5
    (f32::from_bits(0x40000000), f32::from_bits(0x3f800000)), // 2.0
    (f32::from_bits(0x41200000), f32::from_bits(0x40549a78)), // 10.0
    (f32::from_bits(0x60ad78ec), f32::from_bits(0x4284e08b)), // 1e+20
];
#[test]
fn audit_log2_f32_vec() {
    for &(x, y) in LOG2_F32_VEC {
        let got = tr::log2_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "LOG2_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const LOG10_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x02081cea), f32::from_bits(0xc2140000)), // 1e-37
    (f32::from_bits(0x3dcccccd), f32::from_bits(0xbf800000)), // 0.1
    (f32::from_bits(0x3f000000), f32::from_bits(0xbe9a209b)), // 0.5
    (f32::from_bits(0x3f800000), f32::from_bits(0x00000000)), // 1.0
    (f32::from_bits(0x40490fdb), f32::from_bits(0x3efe8a6e)), // 3.1415927
    (f32::from_bits(0x41200000), f32::from_bits(0x3f800000)), // 10.0
    (f32::from_bits(0x447a0000), f32::from_bits(0x40400000)), // 1000.0
    (f32::from_bits(0x7149f2ca), f32::from_bits(0x41f00000)), // 1e+30
];
#[test]
fn audit_log10_f32_vec() {
    for &(x, y) in LOG10_F32_VEC {
        let got = tr::log10_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "LOG10_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ASINH_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xd01502f9), f32::from_bits(0xc1bdc082)), // -1e10
    (f32::from_bits(0xc1280000), f32::from_bits(0xc042fe7b)), // -10.5
    (f32::from_bits(0xbf800000), f32::from_bits(0xbf61a1b3)), // -1.0
    (f32::from_bits(0xb727c5ac), f32::from_bits(0xb727c5ac)), // -1e-5
    (f32::from_bits(0x00000000), f32::from_bits(0x00000000)), // 0.0
    (f32::from_bits(0x3727c5ac), f32::from_bits(0x3727c5ac)), // 1e-5
    (f32::from_bits(0x3f800000), f32::from_bits(0x3f61a1b3)), // 1.0
    (f32::from_bits(0x41280000), f32::from_bits(0x4042fe7b)), // 10.5
    (f32::from_bits(0x501502f9), f32::from_bits(0x41bdc082)), // 1e10
];
#[test]
fn audit_asinh_f32_vec() {
    for &(x, y) in ASINH_F32_VEC {
        let got = tr::asinh_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ASINH_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ACOSH_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x3f800000), f32::from_bits(0x00000000)), // 1.0
    (f32::from_bits(0x3f800347), f32::from_bits(0x3c67b8d8)), // 1.0001
    (f32::from_bits(0x3fc00000), f32::from_bits(0x3f766165)), // 1.5
    (f32::from_bits(0x40000000), f32::from_bits(0x3fa89214)), // 2.0
    (f32::from_bits(0x41200000), f32::from_bits(0x403f90f7)), // 10.0
    (f32::from_bits(0x47c35000), f32::from_bits(0x41434c13)), // 1e5
    (f32::from_bits(0x501502f9), f32::from_bits(0x41bdc082)), // 1e10
];
#[test]
fn audit_acosh_f32_vec() {
    for &(x, y) in ACOSH_F32_VEC {
        let got = tr::acosh_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ACOSH_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ATANH_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xbf7fbe77), f32::from_bits(0xc073369a)), // -0.999
    (f32::from_bits(0xbf400000), f32::from_bits(0xbf791395)), // -0.75
    (f32::from_bits(0xbf000000), f32::from_bits(0xbf0c9f54)), // -0.5
    (f32::from_bits(0xb727c5ac), f32::from_bits(0xb727c5ac)), // -1e-5
    (f32::from_bits(0x00000000), f32::from_bits(0x00000000)), // 0.0
    (f32::from_bits(0x3727c5ac), f32::from_bits(0x3727c5ac)), // 1e-5
    (f32::from_bits(0x3f000000), f32::from_bits(0x3f0c9f54)), // 0.5
    (f32::from_bits(0x3f400000), f32::from_bits(0x3f791395)), // 0.75
    (f32::from_bits(0x3f7fbe77), f32::from_bits(0x4073369a)), // 0.999
];
#[test]
fn audit_atanh_f32_vec() {
    for &(x, y) in ATANH_F32_VEC {
        let got = tr::atanh_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ATANH_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const LGAMMA_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xbfc00000), f32::from_bits(0x3f5c2c0b)), // -1.5
    (f32::from_bits(0xbf000000), f32::from_bits(0x3fa1fc4d)), // -0.5
    (f32::from_bits(0x3f000000), f32::from_bits(0x3f128682)), // 0.5
    (f32::from_bits(0x3f800000), f32::from_bits(0x00000000)), // 1.0
    (f32::from_bits(0x40000000), f32::from_bits(0x00000000)), // 2.0
    (f32::from_bits(0x40600000), f32::from_bits(0x3f99b981)), // 3.5
    (f32::from_bits(0x41240000), f32::from_bits(0x4155e36d)), // 10.25
    (f32::from_bits(0x42480000), f32::from_bits(0x431090d5)), // 50.0
];
#[test]
fn audit_lgamma_f32_vec() {
    for &(x, y) in LGAMMA_F32_VEC {
        let got = sp::lgamma_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4,
            "LGAMMA_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const DIGAMMA_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xbfc00000), f32::from_bits(0x3f340213)), // -1.5
    (f32::from_bits(0xbf000000), f32::from_bits(0x3d157683)), // -0.5
    (f32::from_bits(0x3f000000), f32::from_bits(0xbffb544c)), // 0.5
    (f32::from_bits(0x3f800000), f32::from_bits(0xbf13c468)), // 1.0
    (f32::from_bits(0x40200000), f32::from_bits(0x3f340213)), // 2.5
    (f32::from_bits(0x41200000), f32::from_bits(0x40101cb7)), // 10.0
    (f32::from_bits(0x42480000), f32::from_bits(0x4079ba33)), // 50.0
];
#[test]
fn audit_digamma_f32_vec() {
    for &(x, y) in DIGAMMA_F32_VEC {
        let got = sp::digamma_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4,
            "DIGAMMA_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const J1_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc1200000), f32::from_bits(0xbd32107a)), // -10.0
    (f32::from_bits(0xbf800000), f32::from_bits(0xbee14e4f)), // -1.0
    (f32::from_bits(0x00000000), f32::from_bits(0x00000000)), // 0.0
    (f32::from_bits(0x3f000000), f32::from_bits(0x3e781539)), // 0.5
    (f32::from_bits(0x3f800000), f32::from_bits(0x3ee14e4f)), // 1.0
    (f32::from_bits(0x40600000), f32::from_bits(0x3e0cacb2)), // 3.5
    (f32::from_bits(0x41200000), f32::from_bits(0x3d32107a)), // 10.0
    (f32::from_bits(0x49742400), f32::from_bits(0xba3e4ee9)), // 1e6
];
#[test]
fn audit_j1_f32_vec() {
    for &(x, y) in J1_F32_VEC {
        let got = sp::j1_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4 || (got - y).abs() <= 1e-7,
            "J1_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const Y1_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0x3dcccccd), f32::from_bits(0xc0ceafba)), // 0.1
    (f32::from_bits(0x3f000000), f32::from_bits(0xbfbc5935)), // 0.5
    (f32::from_bits(0x3f800000), f32::from_bits(0xbf47fd90)), // 1.0
    (f32::from_bits(0x40200000), f32::from_bits(0x3e156b90)), // 2.5
    (f32::from_bits(0x41200000), f32::from_bits(0x3e7efde6)), // 10.0
    (f32::from_bits(0x41c80000), f32::from_bits(0xbdca675d)), // 25.0
    (f32::from_bits(0x49742400), f32::from_bits(0xb9ad8fe4)), // 1e6
];
#[test]
fn audit_y1_f32_vec() {
    for &(x, y) in Y1_F32_VEC {
        let got = sp::y1_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4 || (got - y).abs() <= 1e-7,
            "Y1_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const EXPIT_F32_VEC: &[(f32, f32)] = &[
    (f32::from_bits(0xc2c80000), f32::from_bits(0x0000001b)), // -100.0
    (f32::from_bits(0xc2206666), f32::from_bits(0x228dd245)), // -40.1
    (f32::from_bits(0xc1700000), f32::from_bits(0x34a43ae2)), // -15.0
    (f32::from_bits(0xc0200000), f32::from_bits(0x3d9b5b89)), // -2.5
    (f32::from_bits(0x00000000), f32::from_bits(0x3f000000)), // 0.0
    (f32::from_bits(0x40200000), f32::from_bits(0x3f6c948f)), // 2.5
    (f32::from_bits(0x41700000), f32::from_bits(0x3f7ffffb)), // 15.0
    (f32::from_bits(0x42200000), f32::from_bits(0x3f800000)), // 40.0
];
#[test]
fn audit_expit_f32_vec() {
    for &(x, y) in EXPIT_F32_VEC {
        let got = sp::expit_f32(x);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "EXPIT_F32_VEC({x}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const POW_F32_VEC: &[(f32, f32, f32)] = &[
    (
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
        f32::from_bits(0x3f800000),
    ), // (0.0, 0.0)
    (
        f32::from_bits(0x40000000),
        f32::from_bits(0x41200000),
        f32::from_bits(0x44800000),
    ), // (2.0, 10.0)
    (
        f32::from_bits(0x40000000),
        f32::from_bits(0x3f000000),
        f32::from_bits(0x3fb504f3),
    ), // (2.0, 0.5)
    (
        f32::from_bits(0xc0000000),
        f32::from_bits(0x40400000),
        f32::from_bits(0xc1000000),
    ), // (-2.0, 3.0)
    (
        f32::from_bits(0xc0000000),
        f32::from_bits(0x40800000),
        f32::from_bits(0x41800000),
    ), // (-2.0, 4.0)
    (
        f32::from_bits(0x3fc00000),
        f32::from_bits(0xc0500000),
        f32::from_bits(0x3e89146c),
    ), // (1.5, -3.25)
    (
        f32::from_bits(0x41200000),
        f32::from_bits(0xc0000000),
        f32::from_bits(0x3c23d70a),
    ), // (10.0, -2.0)
    (
        f32::from_bits(0x40490fdb),
        f32::from_bits(0x402df854),
        f32::from_bits(0x41b3ac5b),
    ), // (pi, e)
];
#[test]
fn audit_pow_f32_vec() {
    for &(a, b, y) in POW_F32_VEC {
        let got = tr::pow_f32(a, b);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "POW_F32_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const HYPOT_F32_VEC: &[(f32, f32, f32)] = &[
    (
        f32::from_bits(0x40400000),
        f32::from_bits(0x40800000),
        f32::from_bits(0x40a00000),
    ), // (3.0, 4.0)
    (
        f32::from_bits(0x60ad78ec),
        f32::from_bits(0x60ad78ec),
        f32::from_bits(0x60f553b3),
    ), // (1e20, 1e20)
    (
        f32::from_bits(0x1e3ce508),
        f32::from_bits(0x1e3ce508),
        f32::from_bits(0x1e859196),
    ), // (1e-20, 1e-20)
    (
        f32::from_bits(0xc0a00000),
        f32::from_bits(0x41400000),
        f32::from_bits(0x41500000),
    ), // (-5.0, 12.0)
    (
        f32::from_bits(0x00000000),
        f32::from_bits(0xc0f00000),
        f32::from_bits(0x40f00000),
    ), // (0.0, -7.5)
    (
        f32::from_bits(0x3fa00000),
        f32::from_bits(0x40300000),
        f32::from_bits(0x40415428),
    ), // (1.25, 2.75)
    (
        f32::from_bits(0x7dcca14b),
        f32::from_bits(0x7dcca14b),
        f32::from_bits(0x7e10b1ff),
    ), // (3.4e37, 3.4e37)
];
#[test]
fn audit_hypot_f32_vec() {
    for &(a, b, y) in HYPOT_F32_VEC {
        let got = tr::hypot_f32(a, b);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "HYPOT_F32_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const ATAN2_F32_VEC: &[(f32, f32, f32)] = &[
    (
        f32::from_bits(0x3f800000),
        f32::from_bits(0x3f800000),
        f32::from_bits(0x3f490fdb),
    ), // (1.0, 1.0)
    (
        f32::from_bits(0x3f800000),
        f32::from_bits(0xbf800000),
        f32::from_bits(0x4016cbe4),
    ), // (1.0, -1.0)
    (
        f32::from_bits(0xbf800000),
        f32::from_bits(0x3f800000),
        f32::from_bits(0xbf490fdb),
    ), // (-1.0, 1.0)
    (
        f32::from_bits(0xbf800000),
        f32::from_bits(0xbf800000),
        f32::from_bits(0xc016cbe4),
    ), // (-1.0, -1.0)
    (
        f32::from_bits(0x40400000),
        f32::from_bits(0x40800000),
        f32::from_bits(0x3f24bc7d),
    ), // (3.0, 4.0)
    (
        f32::from_bits(0x00000000),
        f32::from_bits(0xbf800000),
        f32::from_bits(0x40490fdb),
    ), // (0.0, -1.0)
    (
        f32::from_bits(0x80000000),
        f32::from_bits(0xbf800000),
        f32::from_bits(0xc0490fdb),
    ), // (-0.0, -1.0)
    (
        f32::from_bits(0x3f800000),
        f32::from_bits(0x00000000),
        f32::from_bits(0x3fc90fdb),
    ), // (1.0, 0.0)
    (
        f32::from_bits(0xbf800000),
        f32::from_bits(0x00000000),
        f32::from_bits(0xbfc90fdb),
    ), // (-1.0, 0.0)
];
#[test]
fn audit_atan2_f32_vec() {
    for &(a, b, y) in ATAN2_F32_VEC {
        let got = tr::atan2_f32(a, b);
        let d = ulp_f32(got, y);
        assert!(
            d <= 2,
            "ATAN2_F32_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 2"
        );
    }
}

const BETA_F32_VEC: &[(f32, f32, f32)] = &[
    (
        f32::from_bits(0x40000000),
        f32::from_bits(0x40400000),
        f32::from_bits(0x3daaaaab),
    ), // (2.0, 3.0)
    (
        f32::from_bits(0x3f000000),
        f32::from_bits(0x3f000000),
        f32::from_bits(0x40490fdb),
    ), // (0.5, 0.5)
    (
        f32::from_bits(0x3fc00000),
        f32::from_bits(0x40200000),
        f32::from_bits(0x3e490fdb),
    ), // (1.5, 2.5)
    (
        f32::from_bits(0xbf000000),
        f32::from_bits(0x40200000),
        f32::from_bits(0xc096cbe4),
    ), // (-0.5, 2.5)
    (
        f32::from_bits(0xbfc00000),
        f32::from_bits(0x40200000),
        f32::from_bits(0x40490fdb),
    ), // (-1.5, 2.5)
    (
        f32::from_bits(0x40a00000),
        f32::from_bits(0x41200000),
        f32::from_bits(0x38d18175),
    ), // (5.0, 10.0)
];
#[test]
fn audit_beta_f32_vec() {
    for &(a, b, y) in BETA_F32_VEC {
        let got = sp::beta_f32(a, b);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4,
            "BETA_F32_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}

const BETALN_F32_VEC: &[(f32, f32, f32)] = &[
    (
        f32::from_bits(0x40000000),
        f32::from_bits(0x40400000),
        f32::from_bits(0xc01f08b6),
    ), // (2.0, 3.0)
    (
        f32::from_bits(0x3f000000),
        f32::from_bits(0x3f000000),
        f32::from_bits(0x3f928682),
    ), // (0.5, 0.5)
    (
        f32::from_bits(0x3fc00000),
        f32::from_bits(0x40200000),
        f32::from_bits(0xbfd05dae),
    ), // (1.5, 2.5)
    (
        f32::from_bits(0x41200000),
        f32::from_bits(0x41a00000),
        f32::from_bits(0xc198ec31),
    ), // (10.0, 20.0)
    (
        f32::from_bits(0x42c80000),
        f32::from_bits(0x43480000),
        f32::from_bits(0xc340225a),
    ), // (100.0, 200.0)
];
#[test]
fn audit_betaln_f32_vec() {
    for &(a, b, y) in BETALN_F32_VEC {
        let got = sp::betaln_f32(a, b);
        let d = ulp_f32(got, y);
        assert!(
            d <= 4,
            "BETALN_F32_VEC({a}, {b}): got {got:e}, expected {y:e}, {d} ULP > 4"
        );
    }
}
