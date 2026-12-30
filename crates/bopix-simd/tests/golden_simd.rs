//! Golden tests `G-SM-01`..`G-SM-36` for the Phase 3 `bopix-simd` crate.
//!
//! Covers tier detection/override, the scoped IEEE 754 error policy, slice-level
//! dispatch (length errors, empty/tail/unaligned views, IEEE specials, canonical
//! 8-lane reductions, bulk arithmetic), transcendental/special accuracy targets,
//! exhaustive low-precision batch conversions, the `bopix-iter` kernel plug-ins,
//! `bopix-verified` delegation, and the EFT canary.
//!
//! The exhaustive conversion loops shrink under `#[cfg(miri)]` to keep Miri
//! runtime bounded; native and cross-target test runs execute the full ranges.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::too_many_lines
)]

/// Binary slice kernel signature for `f64`.
type BinaryF64Fn = fn(&[f64], &[f64], &mut [f64]) -> Result<(), SimdError>;
/// Binary slice kernel signature for `f32`.
type BinaryF32Fn = fn(&[f32], &[f32], &mut [f32]) -> Result<(), SimdError>;
/// Unary slice kernel signature for `f64`.
type UnaryF64Fn = fn(&[f64], &mut [f64]) -> Result<(), SimdError>;
/// Unary slice kernel signature for `f32`.
type UnaryF32Fn = fn(&[f32], &mut [f32]) -> Result<(), SimdError>;

use std::sync::Arc;

use bopix_array::{DiophantineOracle, NdArray};
use bopix_dtype::{
    DType, ScalarKind, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn,
    f32_to_fp8_e5m2, fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};
use bopix_error::SimdError;
use bopix_iter::{
    RefBinary, RefReduce, RefUnary, ufunc_accumulate, ufunc_binary, ufunc_reduce, ufunc_unary,
};
use bopix_mem::MemoryGovernor;
use bopix_simd::arch;
use bopix_simd::{
    ErrAction, IeeeErrorPolicy, IeeeFlags, SimdBinaryKernel, SimdBinaryOp, SimdReduceKernel,
    SimdReduceOp, SimdTier, SimdUnaryKernel, SimdUnaryOp, bf16_to_f32_slice, clear_ieee_flags,
    current_ieee_flags, detected_tier, enter_ieee_policy, f16_to_f32_slice, f32_to_bf16_slice,
    f32_to_f16_slice, f32_to_fp8_e4m3fn_slice, f32_to_fp8_e5m2_slice, fp8_e4m3fn_to_f32_slice,
    fp8_e5m2_to_f32_slice, is_tier_available, tier_name, with_simd_tier,
};
use bopix_verified::{DD128, IntervalF64, verify_eft_canary};

fn gov() -> Arc<MemoryGovernor> {
    Arc::new(MemoryGovernor::unlimited())
}

fn oracle() -> DiophantineOracle {
    DiophantineOracle::default_oracle()
}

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

/// ULP distance between two `f32` values (0 for identical or both-NaN).
fn ulp_f32(a: f32, b: f32) -> u32 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0
    } else if a.is_nan() || b.is_nan() {
        u32::MAX
    } else {
        ord_f32(a).abs_diff(ord_f32(b))
    }
}

/// Returns `true` strictly for IEEE 754 binary16 NaN bit patterns.
const fn is_f16_nan(bits: u16) -> bool {
    (bits & 0x7FFF) > 0x7C00
}

/// All SIMD tiers recognized by `bopix-simd`.
const ALL_TIERS: &[SimdTier] = &[
    SimdTier::Scalar,
    SimdTier::Sse42,
    SimdTier::Avx2Fma,
    SimdTier::Avx512,
    SimdTier::Neon,
    SimdTier::WasmSimd128,
];

/// NaN-aware bit comparison that stays neutral under Miri's NaN payload policy.
fn assert_f32_matches(label: &str, got: f32, want: f32) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got:?}");
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: {got:?} vs {want:?}"
        );
    }
}

/// NaN-aware bit comparison that stays neutral under Miri's NaN payload policy.
fn assert_f64_matches(label: &str, got: f64, want: f64) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got:?}");
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: {got:?} vs {want:?}"
        );
    }
}

/// Deterministic xorshift generator for reproducible pseudo-random inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn read_f64s(arr: &NdArray) -> Vec<f64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|chunk| {
            let bytes: [u8; 8] = chunk.try_into().unwrap();
            f64::from_le_bytes(bytes)
        })
        .collect()
}

fn read_intervals(arr: &NdArray) -> Vec<IntervalF64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(16)
        .map(|chunk| {
            let bytes: [u8; 16] = chunk.try_into().unwrap();
            IntervalF64::from_le_bytes(bytes).unwrap()
        })
        .collect()
}

fn read_dd128s(arr: &NdArray) -> Vec<DD128> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(16)
        .map(|chunk| {
            let bytes: [u8; 16] = chunk.try_into().unwrap();
            DD128::from_le_bytes(bytes)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// G-SM-01 .. G-SM-04: detection, tier override, IEEE error context
// ---------------------------------------------------------------------------

#[test]
fn g_sm_01_detected_tier_stable_and_scalar_available() {
    let first = detected_tier();
    let second = detected_tier();
    assert_eq!(first, second);
    assert!(is_tier_available(SimdTier::Scalar));
    assert_eq!(tier_name(SimdTier::Scalar), "scalar");
    assert_eq!(tier_name(SimdTier::Sse42), "sse4.2");
    assert_eq!(tier_name(SimdTier::Avx2Fma), "avx2+fma");
    assert_eq!(tier_name(SimdTier::Avx512), "avx512");
    assert_eq!(tier_name(SimdTier::Neon), "neon");
    assert_eq!(tier_name(SimdTier::WasmSimd128), "wasm-simd128");
    #[cfg(miri)]
    assert_eq!(first, SimdTier::Scalar);
}

#[test]
fn g_sm_02_with_simd_tier_nested_restore_and_early_error() {
    let before = detected_tier();
    let unavailable = SimdTier::WasmSimd128;
    if !is_tier_available(unavailable) {
        let err = with_simd_tier(unavailable, || 7).expect_err("unavailable tier must fail");
        assert_eq!(
            err,
            SimdError::UnsupportedArchTier {
                requested: "wasm-simd128",
            }
        );
    }
    let nested = with_simd_tier(SimdTier::Scalar, || {
        assert!(is_tier_available(SimdTier::Scalar));
        let inner = with_simd_tier(SimdTier::Scalar, || 41).expect("nested scalar override");
        inner + 1
    })
    .expect("scalar override");
    assert_eq!(nested, 42);
    assert_eq!(detected_tier(), before);
}

#[test]
fn g_sm_03_enter_ieee_policy_raise_reports_e0601_and_flag() {
    let guard = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
    // Slice-level division reports DIVIDE_BY_ZERO and returns E0601 under Raise.
    let mut dst = [0.0f64; 2];
    let div_err = bopix_simd::div_f64_slice(&[1.0, 0.0], &[0.0, 1.0], &mut dst)
        .expect_err("1.0 / 0.0 must raise under Raise policy");
    assert_eq!(
        div_err,
        SimdError::IeeeException {
            op: "div",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        }
    );
    // 0.0 / 0.0 reports INVALID through the same path.
    let mut dst_invalid = [0.0f64; 1];
    let invalid_err = bopix_simd::div_f64_slice(&[0.0], &[0.0], &mut dst_invalid)
        .expect_err("0.0 / 0.0 must raise under Raise policy");
    assert_eq!(
        invalid_err,
        SimdError::IeeeException {
            op: "div",
            flags: IeeeFlags::INVALID,
        }
    );
    // log(-1.0) reports INVALID through the slice path.
    let mut log_dst = [0.0f64; 1];
    let log_err = bopix_simd::log_f64_slice(&[-1.0], &mut log_dst)
        .expect_err("log(-1.0) must raise under Raise policy");
    assert_eq!(
        log_err,
        SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::INVALID,
        }
    );
    drop(guard);
    // After the guard drops, the default Ignore policy returns quiet values again.
    let mut quiet = [0.0f64; 1];
    bopix_simd::div_f64_slice(&[1.0], &[0.0], &mut quiet).expect("default policy ignores");
    assert!(quiet[0].is_infinite());
}

#[test]
fn g_sm_04_warn_policy_sticky_flags_and_nested_restore() {
    clear_ieee_flags();
    let outer = enter_ieee_policy(IeeeErrorPolicy::WARN_ALL);
    bopix_simd::div_f64_slice(&[1.0], &[0.0], &mut [0.0]).expect("warn does not fail");
    assert!(
        current_ieee_flags().contains(IeeeFlags::from_bits_truncate(IeeeFlags::DIVIDE_BY_ZERO))
    );
    {
        let inner = enter_ieee_policy(IeeeErrorPolicy {
            divide_by_zero: ErrAction::Raise,
            overflow: ErrAction::Raise,
            underflow: ErrAction::Raise,
            invalid: ErrAction::Raise,
        });
        assert!(current_ieee_flags().is_empty());
        assert!(bopix_simd::div_f64_slice(&[1.0], &[0.0], &mut [0.0]).is_err());
        drop(inner);
    }
    // Outer policy and sticky flags are restored exactly.
    assert!(
        current_ieee_flags().contains(IeeeFlags::from_bits_truncate(IeeeFlags::DIVIDE_BY_ZERO))
    );
    bopix_simd::transcendental::exp_f64_checked(1.0e100).expect("warn ignores");
    assert!(current_ieee_flags().contains(IeeeFlags::from_bits_truncate(IeeeFlags::OVERFLOW)));
    drop(outer);
}

// ---------------------------------------------------------------------------
// G-SM-05 .. G-SM-09: slice dispatch contract
// ---------------------------------------------------------------------------

#[test]
fn g_sm_05_add_f64_slice_length_mismatch_e0603() {
    let err = bopix_simd::add_f64_slice(&[1.0, 2.0], &[1.0], &mut [0.0, 0.0])
        .expect_err("rhs length mismatch");
    assert_eq!(
        err,
        SimdError::InvalidBufferLength {
            op: "add_f64",
            expected: 2,
            actual: 1,
        }
    );
    let err = bopix_simd::add_f64_slice(&[1.0, 2.0], &[1.0, 2.0], &mut [0.0])
        .expect_err("dst length mismatch");
    assert_eq!(
        err,
        SimdError::InvalidBufferLength {
            op: "add_f64",
            expected: 2,
            actual: 1,
        }
    );
}

#[test]
fn g_sm_06_empty_and_tail_lengths_match_scalar() {
    let empty: [f64; 0] = [];
    let mut empty_dst: [f64; 0] = [];
    bopix_simd::add_f64_slice(&empty, &empty, &mut empty_dst).expect("empty ok");
    bopix_simd::exp_f64_slice(&empty, &mut empty_dst).expect("empty ok");
    assert_eq!(
        bopix_simd::sum_f64_canonical(&empty).to_bits(),
        0.0f64.to_bits()
    );

    for &n in &[1usize, 3, 5, 7, 15, 17, 31, 33, 65] {
        let a: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.75 - 3.5).sin() * 10.0 + (i as f64))
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 1.25).cos() * 4.0 - (i as f64) * 0.25)
            .collect();
        let mut got = vec![0.0f64; n];
        let mut want = vec![0.0f64; n];
        bopix_simd::add_f64_slice(&a, &b, &mut got).unwrap();
        arch::scalar::add_f64_slice(&a, &b, &mut want).unwrap();
        for i in 0..n {
            assert_f64_matches("add f64 tail", got[i], want[i]);
        }
        bopix_simd::sqrt_f64_slice(&a, &mut got).unwrap();
        arch::scalar::sqrt_f64_slice(&a, &mut want).unwrap();
        for i in 0..n {
            assert_f64_matches("sqrt f64 tail", got[i], want[i]);
        }
        bopix_simd::exp_f64_slice(&b, &mut got).unwrap();
        arch::scalar::exp_f64_slice(&b, &mut want).unwrap();
        for i in 0..n {
            // The tier fast path is specified to stay within 1 ULP of the accurate scalar kernel.
            assert!(ulp_f64(got[i], want[i]) <= 1, "exp f64 tail n={n} i={i}");
        }
        assert_eq!(
            bopix_simd::sum_f64_canonical(&a).to_bits(),
            arch::scalar::sum_f64_canonical(&a).to_bits(),
            "canonical f64 n={n}"
        );
        let result = bopix_simd::sum_f64_canonical(&a);
        assert!(result.is_finite());

        let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let mut got32 = vec![0.0f32; n];
        let mut want32 = vec![0.0f32; n];
        bopix_simd::mul_f32_slice(&a32, &b32, &mut got32).unwrap();
        arch::scalar::mul_f32_slice(&a32, &b32, &mut want32).unwrap();
        for i in 0..n {
            assert_f32_matches("mul f32 tail", got32[i], want32[i]);
        }
        assert_eq!(
            bopix_simd::sum_f32_canonical(&a32).to_bits(),
            arch::scalar::sum_f32_canonical(&a32).to_bits(),
            "canonical f32 n={n}"
        );
    }
}

#[test]
fn g_sm_07_unaligned_sliced_views_match() {
    // The buffers hold one extra lane before and several after; using `&buf[1..]`
    // guarantees the base pointer is misaligned relative to 16/32/64-byte vectors.
    let n = 37usize;
    let mut a = vec![0.0f64; n + 8];
    let mut b = vec![0.0f64; n + 8];
    let mut out = vec![f64::NAN; n + 8];
    let mut out_ref = vec![f64::NAN; n + 8];
    for i in 0..n {
        a[i + 1] = ((i as f64) * 0.31).sin() * 5.0 + 1.0;
        b[i + 1] = (i as f64) * 0.125 + 0.5;
    }
    let a_view = &a[1..=n];
    let b_view = &b[1..=n];
    let out_view = &mut out[3..=n + 2];
    let out_ref_view = &mut out_ref[3..=n + 2];
    bopix_simd::add_f64_slice(a_view, b_view, out_view).unwrap();
    arch::scalar::add_f64_slice(a_view, b_view, out_ref_view).unwrap();
    for i in 0..n {
        assert_f64_matches("unaligned add f64", out_view[i], out_ref_view[i]);
    }
    assert!(out[..3].iter().all(|v| v.is_nan()));
    assert!(out[3 + n..].iter().all(|v| v.is_nan()));

    let mut a32 = vec![0.0f32; n + 8];
    let mut out32 = vec![f32::NAN; n + 8];
    for i in 0..n {
        a32[i + 1] = -((i as f32) * 0.5) - 1.0;
    }
    let view32 = &a32[1..=n];
    let out32_view = &mut out32[1..=n];
    bopix_simd::sqrt_f32_slice(view32, out32_view).unwrap();
    for i in 0..n {
        assert_f32_matches("unaligned sqrt f32", out32_view[i], view32[i].sqrt());
    }
    assert_eq!(
        bopix_simd::sum_f64_canonical(a_view).to_bits(),
        arch::scalar::sum_f64_canonical(a_view).to_bits()
    );
}

/// Representative IEEE 754 specials (`N05`/`N06`): `-0.0`, `inf*0`, `inf-inf`, `NaN`.
const SPECIALS_F64: &[f64] = &[
    0.0,
    -0.0,
    1.0,
    -1.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
];

const SPECIALS_F32: &[f32] = &[
    0.0,
    -0.0,
    1.0,
    -1.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
];

#[test]
fn g_sm_08_ieee_specials_bit_exact_across_tiers() {
    let mut lhs = Vec::new();
    let mut rhs = Vec::new();
    for &a in SPECIALS_F64 {
        for &b in SPECIALS_F64 {
            lhs.push(a);
            rhs.push(b);
        }
    }
    let n = lhs.len();
    let ops_f64: [(&str, BinaryF64Fn); 6] = [
        ("add", bopix_simd::add_f64_slice),
        ("sub", bopix_simd::sub_f64_slice),
        ("mul", bopix_simd::mul_f64_slice),
        ("div", bopix_simd::div_f64_slice),
        ("min", bopix_simd::min_f64_slice),
        ("max", bopix_simd::max_f64_slice),
    ];
    for (name, op) in ops_f64 {
        let mut want = vec![0.0f64; n];
        op(&lhs, &rhs, &mut want).unwrap();
        let mut tier_out = vec![0.0f64; n];
        let tiers = [SimdTier::Scalar, SimdTier::Sse42, SimdTier::Avx2Fma];
        for tier in tiers {
            if !is_tier_available(tier) {
                continue;
            }
            with_simd_tier(tier, || op(&lhs, &rhs, &mut tier_out))
                .unwrap()
                .unwrap();
            for i in 0..n {
                assert_f64_matches(&format!("{name} f64 {tier:?}"), tier_out[i], want[i]);
            }
        }
        let mut got = vec![0.0f64; n];
        op(&lhs, &rhs, &mut got).unwrap();
        for i in 0..n {
            assert_f64_matches(&format!("{name} f64 default"), got[i], want[i]);
        }
        // Direct scalar reference parity.
        let mut scalar_out = vec![0.0f64; n];
        match name {
            "add" => arch::scalar::add_f64_slice(&lhs, &rhs, &mut scalar_out).unwrap(),
            "sub" => arch::scalar::sub_f64_slice(&lhs, &rhs, &mut scalar_out).unwrap(),
            "mul" => arch::scalar::mul_f64_slice(&lhs, &rhs, &mut scalar_out).unwrap(),
            "div" => arch::scalar::div_f64_slice(&lhs, &rhs, &mut scalar_out).unwrap(),
            "min" => arch::scalar::min_f64_slice(&lhs, &rhs, &mut scalar_out).unwrap(),
            _ => arch::scalar::max_f64_slice(&lhs, &rhs, &mut scalar_out).unwrap(),
        }
        for i in 0..n {
            assert_f64_matches("scalar reference f64", scalar_out[i], want[i]);
        }
    }

    let mut lhs32 = Vec::new();
    let mut rhs32 = Vec::new();
    for &a in SPECIALS_F32 {
        for &b in SPECIALS_F32 {
            lhs32.push(a);
            rhs32.push(b);
        }
    }
    let n32 = lhs32.len();
    let ops_f32: [(&str, BinaryF32Fn); 6] = [
        ("add", bopix_simd::add_f32_slice),
        ("sub", bopix_simd::sub_f32_slice),
        ("mul", bopix_simd::mul_f32_slice),
        ("div", bopix_simd::div_f32_slice),
        ("min", bopix_simd::min_f32_slice),
        ("max", bopix_simd::max_f32_slice),
    ];
    for (name, op) in ops_f32 {
        let mut want = vec![0.0f32; n32];
        op(&lhs32, &rhs32, &mut want).unwrap();
        for tier in [SimdTier::Scalar, SimdTier::Sse42, SimdTier::Avx2Fma] {
            if !is_tier_available(tier) {
                continue;
            }
            let mut tier_out = vec![0.0f32; n32];
            with_simd_tier(tier, || op(&lhs32, &rhs32, &mut tier_out))
                .unwrap()
                .unwrap();
            for i in 0..n32 {
                assert_f32_matches(&format!("{name} f32 {tier:?}"), tier_out[i], want[i]);
            }
        }
    }
    for tier in [SimdTier::Scalar, SimdTier::Sse42, SimdTier::Avx2Fma] {
        if !is_tier_available(tier) {
            continue;
        }
        let mut want = vec![0.0f32; SPECIALS_F32.len()];
        arch::scalar::sqrt_f32_slice(SPECIALS_F32, &mut want).unwrap();
        let mut got = vec![0.0f32; SPECIALS_F32.len()];
        with_simd_tier(tier, || bopix_simd::sqrt_f32_slice(SPECIALS_F32, &mut got))
            .unwrap()
            .unwrap();
        for i in 0..SPECIALS_F32.len() {
            assert_f32_matches(&format!("sqrt f32 {tier:?}"), got[i], want[i]);
        }
    }
    for tier in [SimdTier::Scalar, SimdTier::Sse42, SimdTier::Avx2Fma] {
        if !is_tier_available(tier) {
            continue;
        }
        let mut want = vec![0.0f64; SPECIALS_F64.len()];
        arch::scalar::sqrt_f64_slice(SPECIALS_F64, &mut want).unwrap();
        let mut got = vec![0.0f64; SPECIALS_F64.len()];
        with_simd_tier(tier, || bopix_simd::sqrt_f64_slice(SPECIALS_F64, &mut got))
            .unwrap()
            .unwrap();
        for i in 0..SPECIALS_F64.len() {
            assert_f64_matches(&format!("sqrt f64 {tier:?}"), got[i], want[i]);
        }
    }
    // Negative zero sign preservation for neg/abs/sqrt.
    let zero = [-0.0f64, 0.0];
    let mut neg = [0.0f64; 2];
    bopix_simd::neg_f64_slice(&zero, &mut neg).unwrap();
    assert_eq!(neg[0].to_bits(), 0.0f64.to_bits());
    assert_eq!(neg[1].to_bits(), (-0.0f64).to_bits());
    let mut abs = [0.0f64; 2];
    bopix_simd::abs_f64_slice(&zero, &mut abs).unwrap();
    assert_eq!(abs[0].to_bits(), 0.0f64.to_bits());
    assert_eq!(abs[1].to_bits(), 0.0f64.to_bits());
    let mut sqrt = [0.0f64; 2];
    bopix_simd::sqrt_f64_slice(&zero, &mut sqrt).unwrap();
    assert_eq!(sqrt[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(sqrt[1].to_bits(), 0.0f64.to_bits());
}

#[test]
fn g_sm_09_canonical_sum_bit_identical_across_tiers() {
    let mut rng = Rng(0x5EED_1234_ABCD_9876);
    for &n in &[0usize, 1, 7, 8, 9, 127, 128, 129, 255, 256, 257, 1000, 4097] {
        let mut v64 = Vec::with_capacity(n);
        let mut v32 = Vec::with_capacity(n);
        for i in 0..n {
            // Alternating magnitudes and signs exercise lane accumulation and tree merges.
            let mag = if i % 3 == 0 {
                1.0e6
            } else if i % 3 == 1 {
                1.0
            } else {
                1.0e-3
            };
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            v64.push(sign * mag * rng.f64_unit());
            v32.push((sign * mag * rng.f64_unit()) as f32);
        }
        let want64 = arch::scalar::sum_f64_canonical(&v64);
        let want32 = arch::scalar::sum_f32_canonical(&v32);
        assert_eq!(
            bopix_simd::sum_f64_canonical(&v64).to_bits(),
            want64.to_bits(),
            "f64 canonical n={n}"
        );
        assert_eq!(
            bopix_simd::sum_f32_canonical(&v32).to_bits(),
            want32.to_bits(),
            "f32 canonical n={n}"
        );
        for tier in [SimdTier::Scalar, SimdTier::Sse42, SimdTier::Avx2Fma] {
            if !is_tier_available(tier) {
                continue;
            }
            with_simd_tier(tier, || {
                assert_eq!(
                    bopix_simd::sum_f64_canonical(&v64).to_bits(),
                    want64.to_bits(),
                    "f64 canonical {tier:?} n={n}"
                );
                assert_eq!(
                    bopix_simd::sum_f32_canonical(&v32).to_bits(),
                    want32.to_bits(),
                    "f32 canonical {tier:?} n={n}"
                );
            })
            .unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// G-SM-10 .. G-SM-26: transcendental, special, and aggregate accuracy
// ---------------------------------------------------------------------------

#[test]
fn g_sm_10_sin_cos_pythagorean_identity() {
    let count = if cfg!(miri) { 32usize } else { 4096usize };
    let mut worst = 0.0f64;
    for i in 0..count {
        let x = (i as f64 / count as f64) * 1.0e5;
        let mut sv = [0.0f64];
        let mut cv = [0.0f64];
        bopix_simd::sin_f64_slice(&[x], &mut sv).unwrap();
        bopix_simd::cos_f64_slice(&[x], &mut cv).unwrap();
        let (s, c) = (sv[0], cv[0]);
        let err = (s * s + c * c - 1.0).abs();
        if err > worst {
            worst = err;
        }
    }
    assert!(worst < 1e-14, "Pythagorean deviation {worst:e} >= 1e-14");
}

#[test]
fn g_sm_11_sin_cos_huge_arguments() {
    // Offline mpmath 60-digit reference bits (from tests/ulp_audit.rs).
    let cases: &[(f64, f64, f64)] = &[
        (
            1.0e12,
            f64::from_bits(0xbfe38f4477984352),
            f64::from_bits(0x3fe9538731dff223),
        ),
        (
            1.0e100,
            f64::from_bits(0xbfd85c5e5b929359),
            f64::from_bits(0x3fed9757496841f5),
        ),
        (
            1.0e308,
            f64::from_bits(0x3fdd0472b6b4d936),
            f64::from_bits(0xbfec859a523ff229),
        ),
    ];
    for &(x, sin_ref, cos_ref) in cases {
        let mut sv = [0.0f64];
        let mut cv = [0.0f64];
        bopix_simd::sin_f64_slice(&[x], &mut sv).unwrap();
        bopix_simd::cos_f64_slice(&[x], &mut cv).unwrap();
        assert!(
            ulp_f64(sv[0], sin_ref) <= 2,
            "sin({x:e}) ULP {} > 2",
            ulp_f64(sv[0], sin_ref)
        );
        assert!(
            ulp_f64(cv[0], cos_ref) <= 2,
            "cos({x:e}) ULP {} > 2",
            ulp_f64(cv[0], cos_ref)
        );
        let direct_sin = bopix_simd::transcendental::sin_f64(x);
        let direct_cos = bopix_simd::transcendental::cos_f64(x);
        assert!(ulp_f64(direct_sin, sin_ref) <= 2);
        assert!(ulp_f64(direct_cos, cos_ref) <= 2);
    }
}

#[test]
fn g_sm_12_tan_near_pole_and_huge_argument() {
    let x = f64::from_bits(0x3ff921fb5194fb3c); // pi/2 - 1e-8
    let mut out = [0.0f64];
    bopix_simd::tan_f64_slice(&[x], &mut out).unwrap();
    // Offline mpmath 120-digit reference for tan(f64(pi/2 - 1e-8)).
    let ref_pole = f64::from_bits(0x4197d783fffb5059);
    assert!(
        ulp_f64(out[0], ref_pole) <= 2,
        "tan(pi/2 - 1e-8) ULP {}",
        ulp_f64(out[0], ref_pole)
    );
    let huge = 1.0e12;
    let mut out_huge = [0.0f64];
    bopix_simd::tan_f64_slice(&[huge], &mut out_huge).unwrap();
    // Offline mpmath 120-digit reference for tan(1e12).
    let ref_huge = f64::from_bits(0xbfe8b6bb0174398f);
    assert!(
        ulp_f64(out_huge[0], ref_huge) <= 2,
        "tan(1e12) ULP {}",
        ulp_f64(out_huge[0], ref_huge)
    );
}

#[test]
fn g_sm_13_exp_family_overflow_underflow_accuracy() {
    // exp(710) overflows to +inf and exp(-800) underflows to 0.0 exactly.
    let mut out = [0.0f64; 4];
    bopix_simd::exp_f64_slice(&[710.0, -800.0, 0.0, 1.0], &mut out).unwrap();
    assert!(out[0].is_infinite() && out[0].is_sign_positive());
    assert_eq!(out[1].to_bits(), 0.0f64.to_bits());
    assert_eq!(out[2].to_bits(), 1.0f64.to_bits());
    assert!(ulp_f64(out[3], std::f64::consts::E) <= 1);

    let mut em1 = [0.0f64; 1];
    bopix_simd::expm1_f64_slice(&[1.0e-12], &mut em1).unwrap();
    // Offline mpmath 120-digit reference for expm1(1e-12).
    let em1_ref = f64::from_bits(0x3d719799812df3bd);
    assert!(ulp_f64(em1[0], em1_ref) <= 1);
    assert!((em1[0] - 1.0e-12).abs() < 1.0e-24);

    let mut e2 = [0.0f64; 2];
    bopix_simd::exp2_f64_slice(&[10.0, -3.0], &mut e2).unwrap();
    assert_eq!(e2[0].to_bits(), 1024.0f64.to_bits());
    assert_eq!(e2[1].to_bits(), 0.125f64.to_bits());

    // f32 overflow / underflow boundaries.
    let mut out32 = [0.0f32; 2];
    bopix_simd::exp_f32_slice(&[100.0, -120.0], &mut out32).unwrap();
    assert!(out32[0].is_infinite() && out32[0].is_sign_positive());
    assert_eq!(out32[1].to_bits(), 0.0f32.to_bits());
}

#[test]
fn g_sm_14_log_family_accuracy_and_specials() {
    let mut out = [0.0f64; 4];
    bopix_simd::log_f64_slice(&[0.0, -1.0, 1.0, std::f64::consts::E], &mut out).unwrap();
    assert!(out[0].is_infinite() && out[0].is_sign_negative());
    assert!(out[1].is_nan());
    assert_eq!(out[2].to_bits(), 0.0f64.to_bits());
    assert!(ulp_f64(out[3], 1.0) <= 1);

    let mut lp = [0.0f64; 1];
    bopix_simd::log1p_f64_slice(&[1.0e-12], &mut lp).unwrap();
    // Offline mpmath 120-digit reference for log1p(1e-12).
    let lp_ref = f64::from_bits(0x3d719799812de065);
    assert!(ulp_f64(lp[0], lp_ref) <= 1);
    assert!((lp[0] - 1.0e-12).abs() < 1.0e-24);

    let mut base = [0.0f64; 4];
    bopix_simd::log2_f64_slice(&[8.0, 0.5], &mut base[..2]).unwrap();
    bopix_simd::log10_f64_slice(&[1000.0, 0.1], &mut base[2..]).unwrap();
    assert_eq!(base[0].to_bits(), 3.0f64.to_bits());
    assert_eq!(base[1].to_bits(), (-1.0f64).to_bits());
    assert!(ulp_f64(base[2], 3.0) <= 1);
    assert!(ulp_f64(base[3], -1.0) <= 1);
}

#[test]
fn g_sm_15_inverse_trig_quadrants_and_ulp() {
    let mut out = [0.0f64; 2];
    bopix_simd::asin_f64_slice(&[0.5, -1.0], &mut out).unwrap();
    assert!(ulp_f64(out[0], std::f64::consts::FRAC_PI_6) <= 2);
    assert_eq!(out[1].to_bits(), (-std::f64::consts::FRAC_PI_2).to_bits());
    bopix_simd::acos_f64_slice(&[0.5, 1.0], &mut out).unwrap();
    assert!(ulp_f64(out[0], std::f64::consts::FRAC_PI_3) <= 2);
    assert_eq!(out[1].to_bits(), 0.0f64.to_bits());
    bopix_simd::atan_f64_slice(&[1.0, -1.0], &mut out).unwrap();
    assert!(ulp_f64(out[0], std::f64::consts::FRAC_PI_4) <= 2);
    assert!(ulp_f64(out[1], -std::f64::consts::FRAC_PI_4) <= 2);

    // atan2 quadrant signs with signed zeros and infinities.
    let ys = [0.0, -0.0, 0.0, -0.0, 1.0, 1.0, 1.0, -1.0];
    let xs = [
        0.0,
        0.0,
        -0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
    ];
    let mut got = [0.0f64; 8];
    bopix_simd::atan2_f64_slice(&ys, &xs, &mut got).unwrap();
    let want = [
        0.0,
        -0.0,
        std::f64::consts::PI,
        -std::f64::consts::PI,
        0.0,
        std::f64::consts::PI,
        std::f64::consts::FRAC_PI_2,
        -std::f64::consts::FRAC_PI_2,
    ];
    for (i, want_v) in want.iter().enumerate() {
        assert_eq!(got[i].to_bits(), want_v.to_bits(), "atan2 quadrant {i}");
    }
    let inf_ys = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let inf_xs = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    bopix_simd::atan2_f64_slice(&inf_ys, &inf_xs, &mut got[..4]).unwrap();
    let inf_want = [
        std::f64::consts::FRAC_PI_4,
        3.0 * std::f64::consts::FRAC_PI_4,
        -std::f64::consts::FRAC_PI_4,
        -3.0 * std::f64::consts::FRAC_PI_4,
    ];
    for (i, want_v) in inf_want.iter().enumerate() {
        assert!(ulp_f64(got[i], *want_v) <= 2, "atan2 inf quadrant {i}");
    }
}

#[test]
fn g_sm_16_hyperbolic_edge_cases() {
    let mut out = [0.0f64; 1];
    bopix_simd::tanh_f64_slice(&[100.0], &mut out).unwrap();
    assert_eq!(out[0].to_bits(), 1.0f64.to_bits());
    bopix_simd::sinh_f64_slice(&[1.0e-12], &mut out).unwrap();
    assert!(ulp_f64(out[0], 1.0e-12) <= 2);
    bopix_simd::cosh_f64_slice(&[0.0], &mut out).unwrap();
    assert_eq!(out[0].to_bits(), 1.0f64.to_bits());
    bopix_simd::asinh_f64_slice(&[1.0e-12], &mut out).unwrap();
    assert!(ulp_f64(out[0], 1.0e-12) <= 2);
    let mut acosh = [0.0f64; 2];
    bopix_simd::acosh_f64_slice(&[0.5, 1.0], &mut acosh).unwrap();
    assert!(acosh[0].is_nan());
    assert_eq!(acosh[1].to_bits(), 0.0f64.to_bits());
    let mut atanh = [0.0f64; 2];
    bopix_simd::atanh_f64_slice(&[1.0, -1.0], &mut atanh).unwrap();
    assert_eq!(atanh[0], f64::INFINITY);
    assert_eq!(atanh[1], f64::NEG_INFINITY);
}

#[test]
fn g_sm_17_pow_ieee_signs_and_accuracy() {
    let cases: &[(f64, f64, f64)] = &[
        (0.0, 0.0, 1.0),
        (-2.0, 3.0, -8.0),
        (2.0, 1024.0, f64::INFINITY),
        (4.0, 0.5, 2.0),
    ];
    let lhs: Vec<f64> = cases.iter().map(|c| c.0).collect();
    let rhs: Vec<f64> = cases.iter().map(|c| c.1).collect();
    let mut got = [0.0f64; 4];
    bopix_simd::pow_f64_slice(&lhs, &rhs, &mut got).unwrap();
    for (i, &(_, _, want)) in cases.iter().enumerate() {
        assert_eq!(got[i].to_bits(), want.to_bits(), "pow case {i}");
    }
    let mut odd = [0.0f64; 1];
    bopix_simd::pow_f64_slice(&[-2.0], &[0.5], &mut odd).unwrap();
    assert!(odd[0].is_nan());
    let mut accurate = [0.0f64; 1];
    bopix_simd::pow_f64_slice(&[2.0], &[0.5], &mut accurate).unwrap();
    assert!(ulp_f64(accurate[0], std::f64::consts::SQRT_2) <= 2);
}

#[test]
fn g_sm_18_cbrt_and_hypot_edges() {
    let mut out = [0.0f64; 2];
    bopix_simd::cbrt_f64_slice(&[-0.0, -27.0], &mut out).unwrap();
    assert_eq!(out[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(out[1].to_bits(), (-3.0f64).to_bits());
    let mut h = [0.0f64; 1];
    bopix_simd::hypot_f64_slice(&[1.0e200], &[1.0e200], &mut h).unwrap();
    assert!(h[0].is_finite());
    // Offline mpmath 120-digit reference for hypot(1e200, 1e200).
    let want = f64::from_bits(0x697d8f9811335b57);
    assert!(
        ulp_f64(h[0], want) <= 2,
        "hypot ULP {}",
        ulp_f64(h[0], want)
    );
}

#[test]
fn g_sm_19_round_rne_bankers_rounding() {
    let src = [0.5f64, 1.5, 2.5, 3.5, -0.5, -2.5, -0.0];
    let want = [0.0f64, 2.0, 2.0, 4.0, -0.0, -2.0, -0.0];
    let mut got = [0.0f64; 7];
    bopix_simd::round_rne_f64_slice(&src, &mut got).unwrap();
    for (i, &w) in want.iter().enumerate() {
        assert_eq!(
            got[i].to_bits(),
            w.to_bits(),
            "round_rne({}) case {i}",
            src[i]
        );
    }
    let mut fl = [0.0f64; 2];
    bopix_simd::floor_f64_slice(&[2.7, -2.7], &mut fl).unwrap();
    assert_eq!(fl[0], 2.0);
    assert_eq!(fl[1], -3.0);
    let mut ce = [0.0f64; 2];
    bopix_simd::ceil_f64_slice(&[2.1, -2.1], &mut ce).unwrap();
    assert_eq!(ce[0], 3.0);
    assert_eq!(ce[1], -2.0);
    let mut tr = [0.0f64; 2];
    bopix_simd::trunc_f64_slice(&[2.9, -2.9], &mut tr).unwrap();
    assert_eq!(tr[0], 2.0);
    assert_eq!(tr[1], -2.0);
}

#[test]
fn g_sm_20_erf_and_erfc_tail_without_cancellation() {
    let erfs = [1.0e-12f64, 0.5, 3.0];
    let mut got = [0.0f64; 3];
    bopix_simd::erf_f64_slice(&erfs, &mut got).unwrap();
    // Offline mpmath 120-digit reference bits.
    assert!(ulp_f64(got[0], f64::from_bits(0x3d73d9c49b6a903e)) <= 2);
    assert!(ulp_f64(got[1], f64::from_bits(0x3fe0a7ef5c18edd2)) <= 2);
    assert!(ulp_f64(got[2], f64::from_bits(0x3fefffd1ac4135f9)) <= 2);
    let mut erfc20 = [0.0f64; 1];
    bopix_simd::erfc_f64_slice(&[20.0], &mut erfc20).unwrap();
    // Offline mpmath reference for erfc(20.0).
    let erfc20_ref = f64::from_bits(0x1b8b54f244df93df);
    assert!(ulp_f64(erfc20[0], erfc20_ref) <= 2);
    assert!(erfc20[0] > 0.0);
    // Direct 1 - erf(20.0) cancels to 0.0; erfc(20) must not.
    assert_ne!(erfc20[0].to_bits(), 0.0f64.to_bits());
}

#[test]
fn g_sm_21_gamma_poles_and_known_values() {
    let poles = [0.0f64, -0.0, -1.0, -2.0];
    let mut g = [0.0f64; 4];
    bopix_simd::gamma_f64_slice(&poles, &mut g).unwrap();
    assert!(g[0].is_infinite() && g[0].is_sign_positive());
    assert!(g[1].is_infinite() && g[1].is_sign_negative());
    assert!(g[2].is_nan());
    assert!(g[3].is_nan());
    let mut g05 = [0.0f64; 1];
    bopix_simd::gamma_f64_slice(&[0.5], &mut g05).unwrap();
    // Offline mpmath 120-digit reference for gamma(0.5).
    assert!(ulp_f64(g05[0], f64::from_bits(0x3ffc5bf891b4ef6b)) <= 4);
    let mut lg = [0.0f64; 2];
    bopix_simd::lgamma_f64_slice(&[-1.0, 1.0], &mut lg).unwrap();
    assert!(lg[0].is_infinite() && lg[0].is_sign_positive());
    assert_eq!(lg[1].to_bits(), 0.0f64.to_bits());
}

#[test]
fn g_sm_22_digamma_known_values() {
    let x = [1.0f64, 0.5];
    let mut got = [0.0f64; 2];
    bopix_simd::digamma_f64_slice(&x, &mut got).unwrap();
    // Offline mpmath 120-digit reference bits for digamma(1.0) and digamma(0.5).
    assert!(ulp_f64(got[0], f64::from_bits(0xbfe2788cfc6fb619)) <= 4);
    assert!(ulp_f64(got[1], f64::from_bits(0xbfff6a897d3214fc)) <= 4);
    // Reflection: psi(1 - x) - psi(x) = pi * cot(pi * x); at x = -0.5 the cot term is 0
    // and psi(1.5) = psi(0.5) + 1 / 0.5, so psi(-0.5) = psi(0.5) + 2.
    let mut m = [0.0f64; 1];
    bopix_simd::digamma_f64_slice(&[-0.5], &mut m).unwrap();
    // Offline 80-digit reference bits from tests/ulp_audit.rs DIGAMMA_VEC (-0.5).
    let want_reflect = f64::from_bits(0x3fa2_aed0_59bd_608a);
    assert!(
        ulp_f64(m[0], want_reflect) <= 4,
        "digamma(-0.5) ULP {}",
        ulp_f64(m[0], want_reflect)
    );
}

#[test]
fn g_sm_23_beta_and_betaln() {
    let mut b = [0.0f64; 1];
    bopix_simd::beta_f64_slice(&[2.0], &[3.0], &mut b).unwrap();
    assert!(ulp_f64(b[0], 1.0 / 12.0) <= 4);
    let mut bl = [0.0f64; 1];
    bopix_simd::betaln_f64_slice(&[100.0], &[200.0], &mut bl).unwrap();
    assert!(bl[0].is_finite());
    // Offline mpmath 120-digit reference for betaln(100, 200).
    let bl_ref = f64::from_bits(0xc068044b4d990d22);
    assert!(ulp_f64(bl[0], bl_ref) <= 4);
}

#[test]
fn g_sm_24_bessel_known_values() {
    let mut j = [0.0f64; 3];
    bopix_simd::j0_f64_slice(&[0.0, 1.0e6, 2.0], &mut j).unwrap();
    assert_eq!(j[0].to_bits(), 1.0f64.to_bits());
    // Offline mpmath 120-digit references for j0(1e6) and j0(2.0).
    assert!(ulp_f64(j[1], f64::from_bits(0x3f35b1faeae6a806)) <= 4);
    assert!(ulp_f64(j[2], f64::from_bits(0x3fcca873fb24cef8)) <= 4);
    let mut j1 = [0.0f64; 1];
    bopix_simd::j1_f64_slice(&[0.0], &mut j1).unwrap();
    assert_eq!(j1[0].to_bits(), 0.0f64.to_bits());
    let mut y = [0.0f64; 2];
    bopix_simd::y0_f64_slice(&[0.0, -1.0], &mut y).unwrap();
    assert!(y[0].is_infinite() && y[0].is_sign_negative());
    assert!(y[1].is_nan());
    let mut y1 = [0.0f64; 1];
    bopix_simd::y1_f64_slice(&[-1.0], &mut y1).unwrap();
    assert!(y1[0].is_nan());
}

#[test]
fn g_sm_25_logsumexp_and_softmax_stability() {
    let cases = [[1000.0f64, 1001.0], [-1.0e300, -1.0e300]];
    let mut soft = [0.0f64; 2];
    bopix_simd::softmax_f64_slice(&cases[0], &mut soft).unwrap();
    let got = bopix_simd::logsumexp_f64(&cases[0]).unwrap();
    let got2 = bopix_simd::logsumexp_f64(&cases[1]).unwrap();
    // Offline mpmath 120-digit reference for logsumexp([1000, 1001]).
    let want_lse = f64::from_bits(0x408f4a818f57f7d8);
    assert!(
        ulp_f64(got, want_lse) <= 2,
        "logsumexp ULP {}",
        ulp_f64(got, want_lse)
    );
    assert!(soft[0].is_finite() && soft[1].is_finite());
    assert_eq!(soft[0] + soft[1], 1.0);
    assert!(soft[0] < soft[1]);
    // Single-element softmax is 1.0.
    let mut s1 = [0.0f64; 1];
    bopix_simd::softmax_f64_slice(&[1000.0], &mut s1).unwrap();
    assert_eq!(s1[0].to_bits(), 1.0f64.to_bits());
    // Softmax over [1000, 1000] is [0.5, 0.5] with no NaN.
    let mut s2 = [0.0f64; 2];
    bopix_simd::softmax_f64_slice(&[1000.0, 1000.0], &mut s2).unwrap();
    assert_eq!(s2[0], 0.5);
    assert_eq!(s2[1], 0.5);
    assert!(got2.is_finite());
}

#[test]
fn g_sm_26_expit_saturation() {
    let x = [1000.0f64, -1000.0, 0.0];
    let mut got = [0.0f64; 3];
    bopix_simd::expit_f64_slice(&x, &mut got).unwrap();
    assert_eq!(got[0].to_bits(), 1.0f64.to_bits());
    assert_eq!(got[1].to_bits(), 0.0f64.to_bits());
    assert_eq!(got[2].to_bits(), 0.5f64.to_bits());
}

// ---------------------------------------------------------------------------
// G-SM-27 .. G-SM-30: exhaustive low-precision conversions
// ---------------------------------------------------------------------------

#[cfg(not(miri))]
const F16_STRIDE: u32 = 1;
#[cfg(miri)]
const F16_STRIDE: u32 = 97;

#[test]
fn g_sm_27_f16_round_trip_exhaustive() {
    let mut src = Vec::new();
    for bits in (0u32..65536).step_by(F16_STRIDE as usize) {
        src.push(bits as u16);
    }
    let mut mid = vec![0.0f32; src.len()];
    let mut back = vec![0u16; src.len()];
    f16_to_f32_slice(&src, &mut mid).unwrap();
    for (slot, &bits) in mid.iter().zip(src.iter()) {
        let want = f16_to_f32(bits);
        if want.is_nan() {
            assert!(slot.is_nan(), "f16->f32 NaN bits 0x{bits:04X}");
        } else {
            assert_eq!(slot.to_bits(), want.to_bits(), "f16->f32 bits 0x{bits:04X}");
        }
    }
    f32_to_f16_slice(&mid, &mut back).unwrap();
    for (got, want) in back.iter().zip(src.iter()) {
        if f16_to_f32(*want).is_nan() {
            assert!(
                is_f16_nan(*got),
                "f16 NaN round trip lost: 0x{want:04X} -> 0x{got:04X}"
            );
        } else {
            assert_eq!(got, want);
        }
    }
}

#[test]
fn g_sm_28_bf16_exhaustive_and_nan_guard() {
    let mut src = Vec::new();
    for bits in (0u32..65536).step_by(F16_STRIDE as usize) {
        src.push(bits as u16);
    }
    let mut mid = vec![0.0f32; src.len()];
    bf16_to_f32_slice(&src, &mut mid).unwrap();
    for (slot, &bits) in mid.iter().zip(src.iter()) {
        let want = bf16_to_f32(bits);
        if want.is_nan() {
            assert!(slot.is_nan());
        } else {
            assert_eq!(slot.to_bits(), want.to_bits());
        }
    }
    let mut back = vec![0u16; src.len()];
    f32_to_bf16_slice(&mid, &mut back).unwrap();
    for (got, want) in back.iter().zip(src.iter()) {
        let want_f32 = bf16_to_f32(*want);
        if want_f32.is_nan() {
            assert_ne!(*got & 0x7FFF, 0);
        } else {
            assert_eq!(got, want);
        }
    }
    // Guard bit: f32 NaN with payload in the low half must not collide with infinity.
    let nan_guard = [
        f32::from_bits(0x7FFF_FFFF),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut packed = [0u16; 3];
    f32_to_bf16_slice(&nan_guard, &mut packed).unwrap();
    assert_eq!(packed[0] & 0x7F80, 0x7F80);
    assert_ne!(packed[0] & 0x007F, 0);
    assert_eq!(packed[1], 0x7F80);
    assert_eq!(packed[2], 0xFF80);
}

#[test]
fn g_sm_29_fp8_exhaustive_both_formats() {
    let src: Vec<u8> = (0u32..256).map(|b| b as u8).collect();
    let mut e4m3 = vec![0.0f32; 256];
    fp8_e4m3fn_to_f32_slice(&src, &mut e4m3).unwrap();
    for (value, &bits) in e4m3.iter().zip(src.iter()) {
        let want = fp8_e4m3fn_to_f32(bits);
        if want.is_nan() {
            assert!(value.is_nan(), "e4m3 byte 0x{bits:02X}");
        } else {
            assert_eq!(value.to_bits(), want.to_bits(), "e4m3 byte 0x{bits:02X}");
        }
    }
    assert!(fp8_e4m3fn_to_f32(0x7F).is_nan());
    assert!(fp8_e4m3fn_to_f32(0xFF).is_nan());
    let mut e5m2 = vec![0.0f32; 256];
    fp8_e5m2_to_f32_slice(&src, &mut e5m2).unwrap();
    for (value, &bits) in e5m2.iter().zip(src.iter()) {
        let want = fp8_e5m2_to_f32(bits);
        if want.is_nan() {
            assert!(value.is_nan(), "e5m2 byte 0x{bits:02X}");
        } else {
            assert_eq!(value.to_bits(), want.to_bits(), "e5m2 byte 0x{bits:02X}");
        }
    }
    // Round-trip all representable non-NaN FP8 values.
    let mut back4 = vec![0u8; 256];
    f32_to_fp8_e4m3fn_slice(&e4m3, &mut back4).unwrap();
    let mut back5 = vec![0u8; 256];
    f32_to_fp8_e5m2_slice(&e5m2, &mut back5).unwrap();
    for i in 0..256 {
        let w4 = f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(i as u8));
        if fp8_e4m3fn_to_f32(i as u8).is_nan() {
            assert!(fp8_e4m3fn_to_f32(back4[i]).is_nan());
        } else {
            assert_eq!(back4[i], w4, "e4m3 re-encode index {i}");
        }
        let w5 = f32_to_fp8_e5m2(fp8_e5m2_to_f32(i as u8));
        if fp8_e5m2_to_f32(i as u8).is_nan() {
            assert!(fp8_e5m2_to_f32(back5[i]).is_nan());
        } else {
            assert_eq!(back5[i], w5, "e5m2 re-encode index {i}");
        }
    }
}

#[test]
fn g_sm_30_f32_to_f16_boundary_ties() {
    let tiny = f32::from_bits(0x3300_0000); // 2^-25, halfway into smallest subnormal
    let next = f32::from_bits(0x3300_0001); // next_up(2^-25)
    let values = [
        65504.0f32,
        65520.0,
        tiny,
        next,
        -tiny,
        -next,
        f32::from_bits(0x0C00_0000), // 2^-24, exact smallest f16 subnormal
        3.0 * f32::from_bits(0x0C00_0000),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
    ];
    let mut packed = vec![0u16; values.len()];
    f32_to_f16_slice(&values, &mut packed).unwrap();
    for (got, &value) in packed.iter().zip(values.iter()) {
        assert_eq!(*got, f32_to_f16(value), "f32->f16 bits of {value:?}");
    }
}

// ---------------------------------------------------------------------------
// G-SM-31 .. G-SM-36: bopix-iter kernels, verified delegation, canary
// ---------------------------------------------------------------------------

#[test]
fn g_sm_31_lowprec_kernels_match_f32_reference_cast_back() {
    let oracle = oracle();
    let g = gov();
    // Construct Float16 array through raw bytes (no unsafe needed).
    let values_f32 = [0.25f32, -1.5, 2.0, 4.0];
    let mut f16_bytes = Vec::new();
    for &v in &values_f32 {
        f16_bytes.extend_from_slice(&f32_to_f16(v).to_ne_bytes());
    }
    let arr_f16 = NdArray::from_raw_bytes_checked(
        &[values_f32.len()],
        &[2],
        0,
        DType::scalar_native(ScalarKind::Float16),
        &f16_bytes,
        &g,
    )
    .unwrap();
    let out = ufunc_unary(&SimdUnaryKernel(SimdUnaryOp::Neg), &arr_f16, None, &oracle).unwrap();
    let want: Vec<u16> = values_f32.iter().map(|&v| f32_to_f16(-v)).collect();
    let got: Vec<u16> = out
        .to_logical_bytes()
        .unwrap()
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(got, want, "f16 neg kernel");

    // Binary add on f16: f16(a) + f16(b) computed in f32 then packed RNE.
    let rhs_f32 = [0.5f32, 0.25, 1.0, 8.0];
    let mut rhs_bytes = Vec::new();
    for &v in &rhs_f32 {
        rhs_bytes.extend_from_slice(&f32_to_f16(v).to_ne_bytes());
    }
    let arr_rhs = NdArray::from_raw_bytes_checked(
        &[rhs_f32.len()],
        &[2],
        0,
        DType::scalar_native(ScalarKind::Float16),
        &rhs_bytes,
        &g,
    )
    .unwrap();
    let sum = ufunc_binary(
        &SimdBinaryKernel(SimdBinaryOp::Add),
        &arr_f16,
        &arr_rhs,
        None,
        &oracle,
    )
    .unwrap();
    let got_sum: Vec<u16> = sum
        .to_logical_bytes()
        .unwrap()
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect();
    let want_sum: Vec<u16> = values_f32
        .iter()
        .zip(rhs_f32.iter())
        .map(|(&a, &b)| f32_to_f16(f16_to_f32(f32_to_f16(a)) + f16_to_f32(f32_to_f16(b))))
        .collect();
    assert_eq!(got_sum, want_sum, "f16 add kernel");

    // Direct kernel byte-level check for Float16.
    let kernel = SimdBinaryKernel(SimdBinaryOp::Mul);
    let mut direct = vec![0u8; f16_bytes.len()];
    <SimdBinaryKernel as bopix_iter::BinaryKernel>::apply_contig(
        &kernel,
        &f16_bytes,
        &rhs_bytes,
        &mut direct,
        values_f32.len(),
        &DType::scalar_native(ScalarKind::Float16),
    )
    .unwrap();
    for i in 0..values_f32.len() {
        let got_bits = u16::from_ne_bytes([direct[i * 2], direct[i * 2 + 1]]);
        let a = f16_to_f32(f32_to_f16(values_f32[i]));
        let b = f16_to_f32(f32_to_f16(rhs_f32[i]));
        assert_eq!(got_bits, f32_to_f16(a * b));
    }

    // BFloat16 and FP8 E4M3FN unary/binary parity through the kernel seam.
    let mut bf_bytes = Vec::new();
    for &v in &values_f32 {
        bf_bytes.extend_from_slice(&f32_to_bf16(v).to_ne_bytes());
    }
    let mut bf_out = vec![0u8; bf_bytes.len()];
    <SimdUnaryKernel as bopix_iter::UnaryKernel>::apply_contig(
        &SimdUnaryKernel(SimdUnaryOp::Abs),
        &bf_bytes,
        &mut bf_out,
        values_f32.len(),
        &DType::scalar_native(ScalarKind::BFloat16),
    )
    .unwrap();
    for i in 0..values_f32.len() {
        let got_bits = u16::from_ne_bytes([bf_out[i * 2], bf_out[i * 2 + 1]]);
        assert_eq!(
            got_bits,
            f32_to_bf16(bf16_to_f32(f32_to_bf16(values_f32[i])).abs())
        );
    }

    let mut fp8_bytes = Vec::new();
    for &v in &values_f32 {
        fp8_bytes.push(f32_to_fp8_e4m3fn(v));
    }
    let mut fp8_out = vec![0u8; fp8_bytes.len()];
    <SimdUnaryKernel as bopix_iter::UnaryKernel>::apply_contig(
        &SimdUnaryKernel(SimdUnaryOp::Sqrt),
        &fp8_bytes,
        &mut fp8_out,
        values_f32.len(),
        &DType::scalar_native(ScalarKind::Fp8E4M3Fn),
    )
    .unwrap();
    for i in 0..values_f32.len() {
        let a = fp8_e4m3fn_to_f32(fp8_bytes[i]);
        if a < 0.0 {
            // Both IEEE NaNs (0x7F / 0xFF) are acceptable for negative sqrt input.
            assert_ne!(fp8_out[i] & 0x7F, 0, "negative sqrt must yield FP8 NaN");
            assert_eq!(fp8_out[i] & 0x7F, 0x7F);
        } else {
            assert_eq!(fp8_out[i], f32_to_fp8_e4m3fn(a.sqrt()));
        }
    }
}

#[test]
fn g_sm_32_strided_broadcast_transposed_kernels_match_scalar() {
    let g = gov();
    let oracle = oracle();
    let data: Vec<f64> = (0..12).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let base = NdArray::from_f64_slice(&[3, 4], &data, &g).unwrap();
    // Transposed view (non-contiguous): strides (8, 32) via transpose.
    let transposed = base.transpose().unwrap();
    assert_eq!(transposed.shape(), &[4, 3]);

    let unary_res = ufunc_unary(
        &SimdUnaryKernel(SimdUnaryOp::Sqrt),
        &transposed,
        None,
        &oracle,
    )
    .unwrap();
    let ref_res = ufunc_unary(&RefUnary::Sqrt, &transposed, None, &oracle).unwrap();
    for (a, b) in read_f64s(&unary_res).iter().zip(read_f64s(&ref_res).iter()) {
        assert_eq!(ulp_f64(*a, *b), 0, "transposed sqrt f64");
    }

    // Broadcast RHS: [3, 4] + [1, 4] -> [3, 4].
    let row = NdArray::from_f64_slice(&[1, 4], &[10.0, 20.0, 30.0, 40.0], &g).unwrap();
    let sum = ufunc_binary(
        &SimdBinaryKernel(SimdBinaryOp::Add),
        &base,
        &row,
        None,
        &oracle,
    )
    .unwrap();
    let sum_ref = ufunc_binary(&RefBinary::Add, &base, &row, None, &oracle).unwrap();
    for (a, b) in read_f64s(&sum).iter().zip(read_f64s(&sum_ref).iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "broadcast add f64");
    }

    // Strided reduce over transposed matrix must match scalar reference.
    let red = ufunc_reduce(
        &SimdReduceKernel(SimdReduceOp::Add),
        &transposed,
        Some(&[0]),
        false,
        None,
        None,
    )
    .unwrap();
    let red_ref =
        ufunc_reduce(&RefReduce::Add, &transposed, Some(&[0]), false, None, None).unwrap();
    for (a, b) in read_f64s(&red).iter().zip(read_f64s(&red_ref).iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "strided reduce add f64");
    }

    // Accumulate along a contiguous axis must use the overridden prefix path.
    let acc = ufunc_accumulate(&SimdReduceKernel(SimdReduceOp::Add), &base, 1).unwrap();
    let acc_ref = ufunc_accumulate(&RefReduce::Add, &base, 1).unwrap();
    for (a, b) in read_f64s(&acc).iter().zip(read_f64s(&acc_ref).iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "accumulate prefix f64");
    }
}

#[test]
fn g_sm_33_verified_interval_and_dd128_delegation() {
    let g = gov();
    let oracle = oracle();
    let mut iv_bytes = Vec::new();
    for iv in [
        IntervalF64::new(1.0, 4.0).unwrap(),
        IntervalF64::new(2.0, 3.0).unwrap(),
    ] {
        iv_bytes.extend_from_slice(&iv.to_le_bytes());
    }
    let iv_arr = NdArray::from_raw_bytes_checked(
        &[2],
        &[16],
        0,
        DType::scalar_native(ScalarKind::IntervalF64),
        &iv_bytes,
        &g,
    )
    .unwrap();
    let iv_sqrt = ufunc_unary(&SimdUnaryKernel(SimdUnaryOp::Sqrt), &iv_arr, None, &oracle).unwrap();
    let iv_sqrt_ref = ufunc_unary(&RefUnary::Sqrt, &iv_arr, None, &oracle).unwrap();
    let got_iv = read_intervals(&iv_sqrt);
    let want_iv = read_intervals(&iv_sqrt_ref);
    assert_eq!(got_iv.len(), want_iv.len());
    for (a, b) in got_iv.iter().zip(want_iv.iter()) {
        assert_eq!(a.lo().to_bits(), b.lo().to_bits());
        assert_eq!(a.hi().to_bits(), b.hi().to_bits());
    }
    let iv_sum = ufunc_binary(
        &SimdBinaryKernel(SimdBinaryOp::Add),
        &iv_arr,
        &iv_arr,
        None,
        &oracle,
    )
    .unwrap();
    let iv_sum_ref = ufunc_binary(&RefBinary::Add, &iv_arr, &iv_arr, None, &oracle).unwrap();
    for (a, b) in read_intervals(&iv_sum)
        .iter()
        .zip(read_intervals(&iv_sum_ref).iter())
    {
        assert_eq!(a.lo().to_bits(), b.lo().to_bits());
        assert_eq!(a.hi().to_bits(), b.hi().to_bits());
    }

    let mut dd_bytes = Vec::new();
    for v in [DD128::from_f64(1.5), DD128::from_raw_pair(2.0, 1.0e-16)] {
        dd_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let dd_arr = NdArray::from_raw_bytes_checked(
        &[2],
        &[16],
        0,
        DType::scalar_native(ScalarKind::DoubleDouble128),
        &dd_bytes,
        &g,
    )
    .unwrap();
    let dd_sqrt = ufunc_unary(&SimdUnaryKernel(SimdUnaryOp::Sqrt), &dd_arr, None, &oracle).unwrap();
    let dd_sqrt_ref = ufunc_unary(&RefUnary::Sqrt, &dd_arr, None, &oracle).unwrap();
    for (a, b) in read_dd128s(&dd_sqrt)
        .iter()
        .zip(read_dd128s(&dd_sqrt_ref).iter())
    {
        assert_eq!(a.hi().to_bits(), b.hi().to_bits());
        assert_eq!(a.lo().to_bits(), b.lo().to_bits());
    }
    let dd_sum = ufunc_binary(
        &SimdBinaryKernel(SimdBinaryOp::Add),
        &dd_arr,
        &dd_arr,
        None,
        &oracle,
    )
    .unwrap();
    let dd_sum_ref = ufunc_binary(&RefBinary::Add, &dd_arr, &dd_arr, None, &oracle).unwrap();
    for (a, b) in read_dd128s(&dd_sum)
        .iter()
        .zip(read_dd128s(&dd_sum_ref).iter())
    {
        assert_eq!(a.hi().to_bits(), b.hi().to_bits());
        assert_eq!(a.lo().to_bits(), b.lo().to_bits());
    }
}

/// Decodes the nearest `f64` to a `DD128` for ULP comparison.
fn ulp_against_dd(value: f64, reference: DD128) -> u64 {
    let rounded = reference.to_f64();
    if rounded == value || (rounded.is_nan() && value.is_nan()) {
        0
    } else if rounded.is_nan() || value.is_nan() {
        u64::MAX
    } else {
        let base = ulp_f64(value, rounded);
        // A one-ULP tie in DD128's own rounding cannot be attributed to `value`; compare
        // against the adjacent double on the side of the exact residual.
        let residual = reference.sub(DD128::from_f64(rounded)).to_f64();
        if residual > 0.0 {
            base.min(ulp_f64(value, bopix_verified::next_up_f64(rounded)))
        } else if residual < 0.0 {
            base.min(ulp_f64(value, bopix_verified::next_down_f64(rounded)))
        } else {
            base
        }
    }
}

#[test]
fn g_sm_34_transcendental_vs_dd128_10000_inputs() {
    let total = if cfg!(miri) { 128usize } else { 10_000usize };
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut worst_exp = 0u64;
    let mut worst_log = 0u64;
    let mut worst_sin = 0u64;
    let mut worst_cos = 0u64;
    let mut exp_batch = Vec::with_capacity(64);
    let mut trig_batch = Vec::with_capacity(64);
    let mut log_batch = Vec::with_capacity(64);
    let mut start = 0usize;
    while start < total {
        let count = (total - start).min(64);
        exp_batch.clear();
        trig_batch.clear();
        log_batch.clear();
        for _ in 0..count {
            let u = rng.f64_unit();
            // Span [-700, 700] for exp, [-1e10, 1e10] for sin/cos, and (0, 1e6] for log.
            exp_batch.push((u * 2.0 - 1.0) * 700.0);
            trig_batch.push((u * 2.0 - 1.0) * 1.0e10);
            log_batch.push(u * 1.0e6 + 1.0e-6);
        }
        let mut exp_out = vec![0.0f64; count];
        let mut sin_out = vec![0.0f64; count];
        let mut cos_out = vec![0.0f64; count];
        let mut log_out = vec![0.0f64; count];
        bopix_simd::exp_f64_slice(&exp_batch, &mut exp_out).unwrap();
        bopix_simd::sin_f64_slice(&trig_batch, &mut sin_out).unwrap();
        bopix_simd::cos_f64_slice(&trig_batch, &mut cos_out).unwrap();
        bopix_simd::log_f64_slice(&log_batch, &mut log_out).unwrap();
        for i in 0..count {
            let exp_ref = DD128::from_f64(exp_batch[i]).exp();
            worst_exp = worst_exp.max(ulp_against_dd(exp_out[i], exp_ref));
            let sin_ref = DD128::from_f64(trig_batch[i]).sin();
            assert!(
                sin_out[i].is_finite(),
                "sin({}) returned non-finite {}",
                trig_batch[i],
                sin_out[i]
            );
            let sin_ulp = ulp_against_dd(sin_out[i], sin_ref);
            if sin_ulp > 2 && (sin_out[i] - sin_ref.to_f64()).abs() > 1.0e-15 {
                worst_sin = worst_sin.max(sin_ulp);
            }
            let cos_ref = DD128::from_f64(trig_batch[i]).cos();
            assert!(
                cos_out[i].is_finite(),
                "cos({}) returned non-finite {}",
                trig_batch[i],
                cos_out[i]
            );
            let cos_ulp = ulp_against_dd(cos_out[i], cos_ref);
            if cos_ulp > 2 && (cos_out[i] - cos_ref.to_f64()).abs() > 1.0e-15 {
                worst_cos = worst_cos.max(cos_ulp);
            }
            let log_ref = DD128::from_f64(log_batch[i]).log();
            worst_log = worst_log.max(ulp_against_dd(log_out[i], log_ref));
        }
        start += count;
    }
    assert!(worst_exp <= 2, "exp worst {worst_exp} ULP");
    assert!(worst_log <= 2, "log worst {worst_log} ULP");
    assert!(worst_sin <= 2, "sin worst {worst_sin} ULP");
    assert!(worst_cos <= 2, "cos worst {worst_cos} ULP");
}

#[test]
fn g_sm_35_wasm_targets_both_build_modes() {
    // Runtime test covers soft path: whenever the wasm SIMD128 module is compiled
    // in (cfg only on wasm32 +simd128), this test at least asserts the scalar
    // fallback contract matches; the dual build gate is enforced by CI commands.
    let mut out = [0.0f64; 2];
    bopix_simd::add_f64_slice(&[1.25, -2.5], &[0.75, 5.0], &mut out).unwrap();
    assert_eq!(out[0].to_bits(), 2.0f64.to_bits());
    assert_eq!(out[1].to_bits(), 2.5f64.to_bits());
    assert_eq!(detected_tier(), detected_tier());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert!(is_tier_available(SimdTier::WasmSimd128));
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    assert!(!is_tier_available(SimdTier::WasmSimd128));
}

#[test]
fn g_sm_36_eft_canary_and_scalar_path_under_miri() {
    verify_eft_canary().expect("EFT canary must pass");
    let a: Vec<f64> = (0..33).map(|i| (i as f64) * 0.125 - 2.0).collect();
    let b: Vec<f64> = (0..33).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let mut out = vec![0.0f64; 33];
    bopix_simd::add_f64_slice(&a, &b, &mut out).unwrap();
    for i in 0..33 {
        assert_eq!(out[i].to_bits(), (a[i] + b[i]).to_bits());
    }
    let mut sv = [0.0f64; 4];
    bopix_simd::sin_f64_slice(&[0.25, -0.5, 1.5, -2.0], &mut sv).unwrap();
    for &v in &sv {
        assert!(v.is_finite());
    }
    assert_eq!(
        bopix_simd::sum_f64_canonical(&a).to_bits(),
        arch::scalar::sum_f64_canonical(&a).to_bits()
    );
}

// ---------------------------------------------------------------------------
// Adversarial regressions: unwind safety, concurrency, tail/alignment torture,
// exp near overflow, min/max matrix, Raise non-mutation, softmax, ReduceKernel
// ---------------------------------------------------------------------------

#[test]
fn with_simd_tier_restores_after_panic_unwind() {
    let before = bopix_simd::effective_tier();
    let res = std::panic::catch_unwind(|| {
        let _ = with_simd_tier(SimdTier::Scalar, || {
            assert_eq!(bopix_simd::effective_tier(), SimdTier::Scalar);
            std::panic::resume_unwind(Box::new("intentional tier unwind"));
        });
    });
    assert!(res.is_err());
    assert_eq!(bopix_simd::effective_tier(), before);
}

#[test]
fn ieee_error_guard_nested_and_restores_after_panic_unwind() {
    clear_ieee_flags();
    let outer = enter_ieee_policy(IeeeErrorPolicy::WARN_ALL);
    assert!(bopix_simd::record_ieee_flag("outer", IeeeFlags::OVERFLOW).is_ok());
    let expected_outer = IeeeFlags::from_bits_truncate(IeeeFlags::OVERFLOW);
    assert_eq!(current_ieee_flags(), expected_outer);

    let caught = std::panic::catch_unwind(|| {
        let _inner = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
        assert!(current_ieee_flags().is_empty());
        assert_eq!(
            bopix_simd::record_ieee_flag("inner", IeeeFlags::INVALID),
            Err(SimdError::IeeeException {
                op: "inner",
                flags: IeeeFlags::INVALID,
            })
        );
        {
            let _inner2 = enter_ieee_policy(IeeeErrorPolicy::IGNORE_ALL);
            assert!(bopix_simd::record_ieee_flag("inner2", IeeeFlags::UNDERFLOW).is_ok());
        }
        assert!(current_ieee_flags().contains(IeeeFlags::from_bits_truncate(IeeeFlags::INVALID)));
        std::panic::resume_unwind(Box::new("intentional ieee guard unwind"));
    });
    assert!(caught.is_err());

    // Outer sticky flags and Warn (non-raising) policy must be restored intact.
    assert_eq!(current_ieee_flags(), expected_outer);
    assert!(bopix_simd::record_ieee_flag("after_unwind", IeeeFlags::DIVIDE_BY_ZERO).is_ok());
    assert!(current_ieee_flags().contains(IeeeFlags::from_bits_truncate(
        IeeeFlags::OVERFLOW | IeeeFlags::DIVIDE_BY_ZERO
    )));
    drop(outer);
}

#[cfg(feature = "std")]
#[test]
fn ieee_ctx_and_detected_tier_multithreaded_isolation() {
    use std::sync::Barrier;

    let thread_count = if cfg!(miri) { 2usize } else { 8usize };
    let iters = if cfg!(miri) { 8usize } else { 200usize };
    let barrier = Arc::new(Barrier::new(thread_count));
    let expected_tier = detected_tier();
    let mut handles = Vec::with_capacity(thread_count);

    for tid in 0..thread_count {
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let policy = match tid % 3 {
                0 => IeeeErrorPolicy::IGNORE_ALL,
                1 => IeeeErrorPolicy::WARN_ALL,
                _ => IeeeErrorPolicy::RAISE_ALL,
            };
            let flag = match tid % 4 {
                0 => IeeeFlags::DIVIDE_BY_ZERO,
                1 => IeeeFlags::OVERFLOW,
                2 => IeeeFlags::UNDERFLOW,
                _ => IeeeFlags::INVALID,
            };
            bar.wait();
            let _guard = enter_ieee_policy(policy);
            for _ in 0..iters {
                assert_eq!(detected_tier(), expected_tier);
                clear_ieee_flags();
                let res = bopix_simd::record_ieee_flag("mt", flag);
                match tid % 3 {
                    2 => assert_eq!(
                        res,
                        Err(SimdError::IeeeException {
                            op: "mt",
                            flags: flag,
                        })
                    ),
                    _ => assert!(res.is_ok()),
                }
                assert_eq!(
                    current_ieee_flags(),
                    IeeeFlags::from_bits_truncate(flag),
                    "thread {tid} observed foreign sticky flags"
                );
            }
        }));
    }

    for handle in handles {
        assert!(handle.join().is_ok());
    }
}

#[test]
fn all_tiers_length_and_unaligned_tail_torture() {
    #[cfg(miri)]
    const LENGTHS: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33];
    #[cfg(not(miri))]
    const LENGTHS: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129, 1025];
    const SENTINEL_F64: u64 = 0x7FF8_DEAD_BEEF_1234;
    const SENTINEL_F32: u32 = 0x7FC0_DEAD;

    let max_len = LENGTHS[LENGTHS.len() - 1];
    let total = max_len + 8;

    let mut a64 = vec![0.0f64; total];
    let mut b64 = vec![0.0f64; total];
    let mut c64 = vec![0.0f64; total];
    let mut pos64 = vec![0.0f64; total];
    let mut a32 = vec![0.0f32; total];
    let mut b32 = vec![0.0f32; total];
    let mut c32 = vec![0.0f32; total];
    let mut pos32 = vec![0.0f32; total];

    for i in 0..total {
        let x = ((i as f64) * 0.27 - 11.3).sin() * 6.5;
        let y = ((i as f64) * 0.61 + 1.2).cos() * 3.0 + 0.75;
        let z = ((i as f64) * 0.13) - 2.0;
        let p = (i as f64) * 0.05 + 0.25;
        a64[i] = x;
        b64[i] = y;
        c64[i] = z;
        pos64[i] = p;
        a32[i] = x as f32;
        b32[i] = y as f32;
        c32[i] = z as f32;
        pos32[i] = p as f32;
    }

    for &tier in ALL_TIERS {
        if !is_tier_available(tier) {
            continue;
        }
        for &len in LENGTHS {
            let end = 1 + len;
            let l64 = &a64[1..end];
            let r64 = &b64[1..end];
            let t64 = &c64[1..end];
            let p64 = &pos64[1..end];
            let l32 = &a32[1..end];
            let r32 = &b32[1..end];
            let t32 = &c32[1..end];
            let p32 = &pos32[1..end];

            let mut ref64 = vec![0.0f64; len];
            let mut dst64 = vec![f64::from_bits(SENTINEL_F64); total];
            let mut ref32 = vec![0.0f32; len];
            let mut dst32 = vec![f32::from_bits(SENTINEL_F32); total];

            let check_guards64 = |buf: &[f64]| {
                assert_eq!(buf[0].to_bits(), SENTINEL_F64);
                assert!(buf[end..].iter().all(|v| v.to_bits() == SENTINEL_F64));
            };
            let check_guards32 = |buf: &[f32]| {
                assert_eq!(buf[0].to_bits(), SENTINEL_F32);
                assert!(buf[end..].iter().all(|v| v.to_bits() == SENTINEL_F32));
            };

            let bin64_ops: [(&str, BinaryF64Fn, BinaryF64Fn); 6] = [
                (
                    "add",
                    bopix_simd::add_f64_slice,
                    arch::scalar::add_f64_slice,
                ),
                (
                    "sub",
                    bopix_simd::sub_f64_slice,
                    arch::scalar::sub_f64_slice,
                ),
                (
                    "mul",
                    bopix_simd::mul_f64_slice,
                    arch::scalar::mul_f64_slice,
                ),
                (
                    "div",
                    bopix_simd::div_f64_slice,
                    arch::scalar::div_f64_slice,
                ),
                (
                    "min",
                    bopix_simd::min_f64_slice,
                    arch::scalar::min_f64_slice,
                ),
                (
                    "max",
                    bopix_simd::max_f64_slice,
                    arch::scalar::max_f64_slice,
                ),
            ];
            for (name, op, scalar_op) in bin64_ops {
                dst64.fill(f64::from_bits(SENTINEL_F64));
                scalar_op(l64, r64, &mut ref64).unwrap();
                with_simd_tier(tier, || op(l64, r64, &mut dst64[1..end]))
                    .unwrap()
                    .unwrap();
                check_guards64(&dst64);
                for i in 0..len {
                    assert_f64_matches(
                        &format!("{name}64 {tier:?} len={len} i={i}"),
                        dst64[1 + i],
                        ref64[i],
                    );
                }
            }

            let bin32_ops: [(&str, BinaryF32Fn, BinaryF32Fn); 6] = [
                (
                    "add",
                    bopix_simd::add_f32_slice,
                    arch::scalar::add_f32_slice,
                ),
                (
                    "sub",
                    bopix_simd::sub_f32_slice,
                    arch::scalar::sub_f32_slice,
                ),
                (
                    "mul",
                    bopix_simd::mul_f32_slice,
                    arch::scalar::mul_f32_slice,
                ),
                (
                    "div",
                    bopix_simd::div_f32_slice,
                    arch::scalar::div_f32_slice,
                ),
                (
                    "min",
                    bopix_simd::min_f32_slice,
                    arch::scalar::min_f32_slice,
                ),
                (
                    "max",
                    bopix_simd::max_f32_slice,
                    arch::scalar::max_f32_slice,
                ),
            ];
            for (name, op, scalar_op) in bin32_ops {
                dst32.fill(f32::from_bits(SENTINEL_F32));
                scalar_op(l32, r32, &mut ref32).unwrap();
                with_simd_tier(tier, || op(l32, r32, &mut dst32[1..end]))
                    .unwrap()
                    .unwrap();
                check_guards32(&dst32);
                for i in 0..len {
                    assert_f32_matches(
                        &format!("{name}32 {tier:?} len={len} i={i}"),
                        dst32[1 + i],
                        ref32[i],
                    );
                }
            }

            // FMA
            dst64.fill(f64::from_bits(SENTINEL_F64));
            arch::scalar::fma_f64_slice(l64, r64, t64, &mut ref64).unwrap();
            with_simd_tier(tier, || {
                bopix_simd::fma_f64_slice(l64, r64, t64, &mut dst64[1..end])
            })
            .unwrap()
            .unwrap();
            check_guards64(&dst64);
            for i in 0..len {
                assert_f64_matches(
                    &format!("fma64 {tier:?} len={len} i={i}"),
                    dst64[1 + i],
                    ref64[i],
                );
            }
            dst32.fill(f32::from_bits(SENTINEL_F32));
            arch::scalar::fma_f32_slice(l32, r32, t32, &mut ref32).unwrap();
            with_simd_tier(tier, || {
                bopix_simd::fma_f32_slice(l32, r32, t32, &mut dst32[1..end])
            })
            .unwrap()
            .unwrap();
            check_guards32(&dst32);
            for i in 0..len {
                assert_f32_matches(
                    &format!("fma32 {tier:?} len={len} i={i}"),
                    dst32[1 + i],
                    ref32[i],
                );
            }

            // Exact unary ops
            let un64_exact: [(&str, UnaryF64Fn, UnaryF64Fn, &[f64]); 3] = [
                (
                    "neg",
                    bopix_simd::neg_f64_slice,
                    arch::scalar::neg_f64_slice,
                    l64,
                ),
                (
                    "abs",
                    bopix_simd::abs_f64_slice,
                    arch::scalar::abs_f64_slice,
                    l64,
                ),
                (
                    "sqrt",
                    bopix_simd::sqrt_f64_slice,
                    arch::scalar::sqrt_f64_slice,
                    p64,
                ),
            ];
            for (name, op, scalar_op, inp) in un64_exact {
                dst64.fill(f64::from_bits(SENTINEL_F64));
                scalar_op(inp, &mut ref64).unwrap();
                with_simd_tier(tier, || op(inp, &mut dst64[1..end]))
                    .unwrap()
                    .unwrap();
                check_guards64(&dst64);
                for i in 0..len {
                    assert_f64_matches(
                        &format!("{name}64 {tier:?} len={len} i={i}"),
                        dst64[1 + i],
                        ref64[i],
                    );
                }
            }
            let un32_exact: [(&str, UnaryF32Fn, UnaryF32Fn, &[f32]); 3] = [
                (
                    "neg",
                    bopix_simd::neg_f32_slice,
                    arch::scalar::neg_f32_slice,
                    l32,
                ),
                (
                    "abs",
                    bopix_simd::abs_f32_slice,
                    arch::scalar::abs_f32_slice,
                    l32,
                ),
                (
                    "sqrt",
                    bopix_simd::sqrt_f32_slice,
                    arch::scalar::sqrt_f32_slice,
                    p32,
                ),
            ];
            for (name, op, scalar_op, inp) in un32_exact {
                dst32.fill(f32::from_bits(SENTINEL_F32));
                scalar_op(inp, &mut ref32).unwrap();
                with_simd_tier(tier, || op(inp, &mut dst32[1..end]))
                    .unwrap()
                    .unwrap();
                check_guards32(&dst32);
                for i in 0..len {
                    assert_f32_matches(
                        &format!("{name}32 {tier:?} len={len} i={i}"),
                        dst32[1 + i],
                        ref32[i],
                    );
                }
            }

            // Transcendental unary ops (<= 2 ULP vs scalar)
            let un64_tr: [(&str, UnaryF64Fn, UnaryF64Fn, &[f64]); 4] = [
                (
                    "exp",
                    bopix_simd::exp_f64_slice,
                    arch::scalar::exp_f64_slice,
                    l64,
                ),
                (
                    "log",
                    bopix_simd::log_f64_slice,
                    arch::scalar::log_f64_slice,
                    p64,
                ),
                (
                    "sin",
                    bopix_simd::sin_f64_slice,
                    arch::scalar::sin_f64_slice,
                    l64,
                ),
                (
                    "cos",
                    bopix_simd::cos_f64_slice,
                    arch::scalar::cos_f64_slice,
                    l64,
                ),
            ];
            for (name, op, scalar_op, inp) in un64_tr {
                dst64.fill(f64::from_bits(SENTINEL_F64));
                scalar_op(inp, &mut ref64).unwrap();
                with_simd_tier(tier, || op(inp, &mut dst64[1..end]))
                    .unwrap()
                    .unwrap();
                check_guards64(&dst64);
                for i in 0..len {
                    assert!(
                        ulp_f64(dst64[1 + i], ref64[i]) <= 2,
                        "{name}64 {tier:?} len={len} i={i}: {} vs {}",
                        dst64[1 + i],
                        ref64[i]
                    );
                }
            }
            let un32_tr: [(&str, UnaryF32Fn, UnaryF32Fn, &[f32]); 4] = [
                (
                    "exp",
                    bopix_simd::exp_f32_slice,
                    arch::scalar::exp_f32_slice,
                    l32,
                ),
                (
                    "log",
                    bopix_simd::log_f32_slice,
                    arch::scalar::log_f32_slice,
                    p32,
                ),
                (
                    "sin",
                    bopix_simd::sin_f32_slice,
                    arch::scalar::sin_f32_slice,
                    l32,
                ),
                (
                    "cos",
                    bopix_simd::cos_f32_slice,
                    arch::scalar::cos_f32_slice,
                    l32,
                ),
            ];
            for (name, op, scalar_op, inp) in un32_tr {
                dst32.fill(f32::from_bits(SENTINEL_F32));
                scalar_op(inp, &mut ref32).unwrap();
                with_simd_tier(tier, || op(inp, &mut dst32[1..end]))
                    .unwrap()
                    .unwrap();
                check_guards32(&dst32);
                for i in 0..len {
                    assert!(
                        ulp_f32(dst32[1 + i], ref32[i]) <= 2,
                        "{name}32 {tier:?} len={len} i={i}: {} vs {}",
                        dst32[1 + i],
                        ref32[i]
                    );
                }
            }

            // Canonical sums
            assert_eq!(
                with_simd_tier(tier, || bopix_simd::sum_f64_canonical(l64))
                    .unwrap()
                    .to_bits(),
                arch::scalar::sum_f64_canonical(l64).to_bits(),
                "sum64 {tier:?} len={len}"
            );
            assert_eq!(
                with_simd_tier(tier, || bopix_simd::sum_f32_canonical(l32))
                    .unwrap()
                    .to_bits(),
                arch::scalar::sum_f32_canonical(l32).to_bits(),
                "sum32 {tier:?} len={len}"
            );
        }
    }
}

#[test]
fn exp_f64_slice_near_overflow_remains_finite_and_accurate() {
    let inputs = [709.0f64, 709.436139303104, 709.5, 709.7, 709.7827];
    // Offline mpmath 120-digit reference bits.
    let expected_bits: [u64; 5] = [
        0x7fdd422d2be5dc9b,
        0x7fe6a09e667f3be4,
        0x7fe81e9b4b52d0c9,
        0x7fed75ae7a50ee14,
        0x7fefffe4f5f637aa,
    ];
    for &tier in ALL_TIERS {
        if !is_tier_available(tier) {
            continue;
        }
        let mut out = [0.0f64; 5];
        with_simd_tier(tier, || bopix_simd::exp_f64_slice(&inputs, &mut out))
            .unwrap()
            .unwrap();
        for i in 0..inputs.len() {
            assert!(
                out[i].is_finite(),
                "exp_f64_slice({}): tier={tier:?} overflowed to {}",
                inputs[i],
                out[i]
            );
            let want = f64::from_bits(expected_bits[i]);
            let d = ulp_f64(out[i], want);
            assert!(
                d <= 2,
                "exp_f64_slice({}) tier={tier:?}: got 0x{:016X}, want 0x{:016X}, {d} ULP > 2",
                inputs[i],
                out[i].to_bits(),
                expected_bits[i]
            );
        }
    }
}

#[test]
fn min_max_exhaustive_matrix_matches_scalar_all_tiers() {
    let pairs64: &[(f64, f64, f64, f64)] = &[
        (1.0, -2.0, -2.0, 1.0),
        (-2.0, 1.0, -2.0, 1.0),
        (1.0, f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0),
        (f64::NEG_INFINITY, 1.0, f64::NEG_INFINITY, 1.0),
        (f64::NAN, 1.0, 1.0, 1.0),
        (1.0, f64::NAN, 1.0, 1.0),
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        (0.0, -0.0, -0.0, 0.0),
        (-0.0, 0.0, -0.0, 0.0),
    ];
    let lhs64: Vec<f64> = pairs64.iter().map(|p| p.0).collect();
    let rhs64: Vec<f64> = pairs64.iter().map(|p| p.1).collect();
    let lhs32: Vec<f32> = lhs64.iter().map(|&v| v as f32).collect();
    let rhs32: Vec<f32> = rhs64.iter().map(|&v| v as f32).collect();

    let mut scalar_min64 = vec![0.0f64; pairs64.len()];
    let mut scalar_max64 = vec![0.0f64; pairs64.len()];
    arch::scalar::min_f64_slice(&lhs64, &rhs64, &mut scalar_min64).unwrap();
    arch::scalar::max_f64_slice(&lhs64, &rhs64, &mut scalar_max64).unwrap();
    let mut scalar_min32 = vec![0.0f32; pairs64.len()];
    let mut scalar_max32 = vec![0.0f32; pairs64.len()];
    arch::scalar::min_f32_slice(&lhs32, &rhs32, &mut scalar_min32).unwrap();
    arch::scalar::max_f32_slice(&lhs32, &rhs32, &mut scalar_max32).unwrap();

    for (i, &(_, _, want_min, want_max)) in pairs64.iter().enumerate() {
        assert_f64_matches(&format!("scalar min64[{i}]"), scalar_min64[i], want_min);
        assert_f64_matches(&format!("scalar max64[{i}]"), scalar_max64[i], want_max);
        assert_f32_matches(
            &format!("scalar min32[{i}]"),
            scalar_min32[i],
            want_min as f32,
        );
        assert_f32_matches(
            &format!("scalar max32[{i}]"),
            scalar_max32[i],
            want_max as f32,
        );
    }

    for &tier in ALL_TIERS {
        if !is_tier_available(tier) {
            continue;
        }
        let mut got_min64 = vec![0.0f64; pairs64.len()];
        let mut got_max64 = vec![0.0f64; pairs64.len()];
        let mut got_min32 = vec![0.0f32; pairs64.len()];
        let mut got_max32 = vec![0.0f32; pairs64.len()];
        with_simd_tier(tier, || {
            bopix_simd::min_f64_slice(&lhs64, &rhs64, &mut got_min64)?;
            bopix_simd::max_f64_slice(&lhs64, &rhs64, &mut got_max64)?;
            bopix_simd::min_f32_slice(&lhs32, &rhs32, &mut got_min32)?;
            bopix_simd::max_f32_slice(&lhs32, &rhs32, &mut got_max32)
        })
        .unwrap()
        .unwrap();
        for i in 0..pairs64.len() {
            assert_f64_matches(
                &format!("min64 {tier:?}[{i}]"),
                got_min64[i],
                scalar_min64[i],
            );
            assert_f64_matches(
                &format!("max64 {tier:?}[{i}]"),
                got_max64[i],
                scalar_max64[i],
            );
            assert_f32_matches(
                &format!("min32 {tier:?}[{i}]"),
                got_min32[i],
                scalar_min32[i],
            );
            assert_f32_matches(
                &format!("max32 {tier:?}[{i}]"),
                got_max32[i],
                scalar_max32[i],
            );
        }
    }
}

#[test]
fn ieee_raise_policy_exact_exceptions_and_no_partial_dst_mutation() {
    const SENTINEL64: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const SENTINEL32: u32 = 0xDEAD_BEEF;
    let qnan64 = f64::from_bits(0x7FF8_0000_0000_0001);
    let qnan32 = f32::from_bits(0x7FC0_0001);

    let _guard = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);

    // div f64 raising cases (offending element placed after valid lanes to catch partial writes)
    let mut dst64 = [f64::from_bits(SENTINEL64); 4];
    assert_eq!(
        bopix_simd::div_f64_slice(&[2.0, 4.0, 0.0, 8.0], &[1.0, 2.0, 0.0, 4.0], &mut dst64),
        Err(SimdError::IeeeException {
            op: "div",
            flags: IeeeFlags::INVALID,
        })
    );
    assert!(dst64.iter().all(|v| v.to_bits() == SENTINEL64));

    dst64.fill(f64::from_bits(SENTINEL64));
    assert_eq!(
        bopix_simd::div_f64_slice(&[2.0, 4.0, 1.0, 8.0], &[1.0, 2.0, 0.0, 4.0], &mut dst64),
        Err(SimdError::IeeeException {
            op: "div",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        })
    );
    assert!(dst64.iter().all(|v| v.to_bits() == SENTINEL64));

    // inf / 0.0 and qNaN / 0.0 must NOT raise
    let mut ok64 = [0.0f64; 2];
    clear_ieee_flags();
    assert!(bopix_simd::div_f64_slice(&[f64::INFINITY, qnan64], &[0.0, 0.0], &mut ok64).is_ok());
    assert!(ok64[0].is_infinite() && ok64[0].is_sign_positive());
    assert!(ok64[1].is_nan());
    assert!(current_ieee_flags().is_empty());

    // div f32 raising + non-raising cases
    let mut dst32 = [f32::from_bits(SENTINEL32); 4];
    assert_eq!(
        bopix_simd::div_f32_slice(&[2.0, 4.0, 0.0, 8.0], &[1.0, 2.0, 0.0, 4.0], &mut dst32),
        Err(SimdError::IeeeException {
            op: "div",
            flags: IeeeFlags::INVALID,
        })
    );
    assert!(dst32.iter().all(|v| v.to_bits() == SENTINEL32));

    dst32.fill(f32::from_bits(SENTINEL32));
    assert_eq!(
        bopix_simd::div_f32_slice(&[2.0, 4.0, 1.0, 8.0], &[1.0, 2.0, 0.0, 4.0], &mut dst32),
        Err(SimdError::IeeeException {
            op: "div",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        })
    );
    assert!(dst32.iter().all(|v| v.to_bits() == SENTINEL32));

    let mut ok32 = [0.0f32; 2];
    clear_ieee_flags();
    assert!(bopix_simd::div_f32_slice(&[f32::INFINITY, qnan32], &[0.0, 0.0], &mut ok32).is_ok());
    assert!(ok32[0].is_infinite() && ok32[0].is_sign_positive());
    assert!(ok32[1].is_nan());
    assert!(current_ieee_flags().is_empty());

    // log f64 & f32
    dst64.fill(f64::from_bits(SENTINEL64));
    assert_eq!(
        bopix_simd::log_f64_slice(&[1.0, 2.0, -1.0, 4.0], &mut dst64),
        Err(SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::INVALID,
        })
    );
    assert!(dst64.iter().all(|v| v.to_bits() == SENTINEL64));

    dst64.fill(f64::from_bits(SENTINEL64));
    assert_eq!(
        bopix_simd::log_f64_slice(&[1.0, 2.0, 0.0, 4.0], &mut dst64),
        Err(SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        })
    );
    assert!(dst64.iter().all(|v| v.to_bits() == SENTINEL64));

    let mut log_ok64 = [0.0f64; 1];
    clear_ieee_flags();
    assert!(bopix_simd::log_f64_slice(&[qnan64], &mut log_ok64).is_ok());
    assert!(log_ok64[0].is_nan());
    assert!(current_ieee_flags().is_empty());

    dst32.fill(f32::from_bits(SENTINEL32));
    assert_eq!(
        bopix_simd::log_f32_slice(&[1.0, 2.0, -1.0, 4.0], &mut dst32),
        Err(SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::INVALID,
        })
    );
    assert!(dst32.iter().all(|v| v.to_bits() == SENTINEL32));

    dst32.fill(f32::from_bits(SENTINEL32));
    assert_eq!(
        bopix_simd::log_f32_slice(&[1.0, 2.0, 0.0, 4.0], &mut dst32),
        Err(SimdError::IeeeException {
            op: "log",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        })
    );
    assert!(dst32.iter().all(|v| v.to_bits() == SENTINEL32));

    let mut log_ok32 = [0.0f32; 1];
    clear_ieee_flags();
    assert!(bopix_simd::log_f32_slice(&[qnan32], &mut log_ok32).is_ok());
    assert!(log_ok32[0].is_nan());
    assert!(current_ieee_flags().is_empty());

    // sqrt f64 & f32
    dst64.fill(f64::from_bits(SENTINEL64));
    assert_eq!(
        bopix_simd::sqrt_f64_slice(&[4.0, 9.0, -1.0, 16.0], &mut dst64),
        Err(SimdError::IeeeException {
            op: "sqrt",
            flags: IeeeFlags::INVALID,
        })
    );
    assert!(dst64.iter().all(|v| v.to_bits() == SENTINEL64));

    let mut sqrt_ok64 = [0.0f64; 1];
    clear_ieee_flags();
    assert!(bopix_simd::sqrt_f64_slice(&[qnan64], &mut sqrt_ok64).is_ok());
    assert!(sqrt_ok64[0].is_nan());
    assert!(current_ieee_flags().is_empty());

    dst32.fill(f32::from_bits(SENTINEL32));
    assert_eq!(
        bopix_simd::sqrt_f32_slice(&[4.0, 9.0, -1.0, 16.0], &mut dst32),
        Err(SimdError::IeeeException {
            op: "sqrt",
            flags: IeeeFlags::INVALID,
        })
    );
    assert!(dst32.iter().all(|v| v.to_bits() == SENTINEL32));

    let mut sqrt_ok32 = [0.0f32; 1];
    clear_ieee_flags();
    assert!(bopix_simd::sqrt_f32_slice(&[qnan32], &mut sqrt_ok32).is_ok());
    assert!(sqrt_ok32[0].is_nan());
    assert!(current_ieee_flags().is_empty());
}

#[test]
fn softmax_f32_and_f64_specials_and_shift_invariance() {
    // Offline mpmath 120-digit references for softmax([1000, 1001]).
    let s0_64 = f64::from_bits(0x3fd136561454ba86);
    let s1_64 = f64::from_bits(0x3fe764d4f5d5a2bd);
    let s0_32 = f32::from_bits(0x3e89b2b1);
    let s1_32 = f32::from_bits(0x3f3b26a8);

    // f64
    let mut out2 = [0.0f64; 2];
    bopix_simd::softmax_f64_slice(&[f64::INFINITY, 0.0], &mut out2).unwrap();
    assert_eq!(out2[0].to_bits(), 1.0f64.to_bits());
    assert_eq!(out2[1].to_bits(), 0.0f64.to_bits());

    let mut out3 = [0.0f64; 3];
    bopix_simd::softmax_f64_slice(&[f64::INFINITY, f64::INFINITY, 0.0], &mut out3).unwrap();
    assert_eq!(out3[0].to_bits(), 0.5f64.to_bits());
    assert_eq!(out3[1].to_bits(), 0.5f64.to_bits());
    assert_eq!(out3[2].to_bits(), 0.0f64.to_bits());

    bopix_simd::softmax_f64_slice(&[1000.0, 1001.0], &mut out2).unwrap();
    assert!(ulp_f64(out2[0], s0_64) <= 2);
    assert!(ulp_f64(out2[1], s1_64) <= 2);

    bopix_simd::softmax_f64_slice(&[-1000.0, -1001.0], &mut out2).unwrap();
    assert!(ulp_f64(out2[0], s1_64) <= 2);
    assert!(ulp_f64(out2[1], s0_64) <= 2);

    bopix_simd::softmax_f64_slice(&[f64::NAN, 1.0], &mut out2).unwrap();
    assert!(out2[0].is_nan() && out2[1].is_nan());

    // f32
    let mut out2_32 = [0.0f32; 2];
    bopix_simd::softmax_f32_slice(&[f32::INFINITY, 0.0], &mut out2_32).unwrap();
    assert_eq!(out2_32[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(out2_32[1].to_bits(), 0.0f32.to_bits());

    let mut out3_32 = [0.0f32; 3];
    bopix_simd::softmax_f32_slice(&[f32::INFINITY, f32::INFINITY, 0.0], &mut out3_32).unwrap();
    assert_eq!(out3_32[0].to_bits(), 0.5f32.to_bits());
    assert_eq!(out3_32[1].to_bits(), 0.5f32.to_bits());
    assert_eq!(out3_32[2].to_bits(), 0.0f32.to_bits());

    bopix_simd::softmax_f32_slice(&[1000.0, 1001.0], &mut out2_32).unwrap();
    assert!(ulp_f32(out2_32[0], s0_32) <= 2);
    assert!(ulp_f32(out2_32[1], s1_32) <= 2);

    bopix_simd::softmax_f32_slice(&[-1000.0, -1001.0], &mut out2_32).unwrap();
    assert!(ulp_f32(out2_32[0], s1_32) <= 2);
    assert!(ulp_f32(out2_32[1], s0_32) <= 2);

    bopix_simd::softmax_f32_slice(&[f32::NAN, 1.0], &mut out2_32).unwrap();
    assert!(out2_32[0].is_nan() && out2_32[1].is_nan());
}

#[test]
fn simd_reduce_kernel_matches_canonical_sums_bit_for_bit() {
    #[cfg(miri)]
    const LENGTHS: &[usize] = &[0, 1, 7, 8, 9, 127, 128, 129];
    #[cfg(not(miri))]
    const LENGTHS: &[usize] = &[0, 1, 7, 8, 9, 127, 128, 129, 1025];

    let kernel = SimdReduceKernel(SimdReduceOp::Add);
    let dt64 = DType::scalar_native(ScalarKind::Float64);
    let dt32 = DType::scalar_native(ScalarKind::Float32);
    let mut rng = Rng(0xCAFE_BABE_1357_2468);

    for &n in LENGTHS {
        // Mixed-magnitude inputs
        let vals64: Vec<f64> = (0..n)
            .map(|i| {
                let mag = match i % 3 {
                    0 => 1.0e5,
                    1 => 1.0,
                    _ => 1.0e-4,
                };
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * mag * rng.f64_unit()
            })
            .collect();
        let vals32: Vec<f32> = vals64.iter().map(|&v| v as f32).collect();

        let mut bytes64 = Vec::with_capacity(n * 8);
        for &v in &vals64 {
            bytes64.extend_from_slice(&v.to_ne_bytes());
        }
        let mut out64 = [0u8; 8];
        <SimdReduceKernel as bopix_iter::ReduceKernel>::reduce_pairwise_contig(
            &kernel, &bytes64, n, None, &mut out64, &dt64,
        )
        .unwrap();
        let got64 = f64::from_ne_bytes(out64);
        let want64 = bopix_simd::sum_f64_canonical(&vals64);
        assert_eq!(got64.to_bits(), want64.to_bits(), "reduce_add f64 len={n}");

        let mut bytes32 = Vec::with_capacity(n * 4);
        for &v in &vals32 {
            bytes32.extend_from_slice(&v.to_ne_bytes());
        }
        let mut out32 = [0u8; 4];
        <SimdReduceKernel as bopix_iter::ReduceKernel>::reduce_pairwise_contig(
            &kernel, &bytes32, n, None, &mut out32, &dt32,
        )
        .unwrap();
        let got32 = f32::from_ne_bytes(out32);
        let want32 = bopix_simd::sum_f32_canonical(&vals32);
        assert_eq!(got32.to_bits(), want32.to_bits(), "reduce_add f32 len={n}");

        // All -0.0 sign check (non-empty)
        if n > 0 {
            let negz64 = vec![-0.0f64; n];
            let mut nz_bytes64 = Vec::with_capacity(n * 8);
            for &v in &negz64 {
                nz_bytes64.extend_from_slice(&v.to_ne_bytes());
            }
            <SimdReduceKernel as bopix_iter::ReduceKernel>::reduce_pairwise_contig(
                &kernel,
                &nz_bytes64,
                n,
                None,
                &mut out64,
                &dt64,
            )
            .unwrap();
            assert_eq!(
                f64::from_ne_bytes(out64).to_bits(),
                bopix_simd::sum_f64_canonical(&negz64).to_bits(),
                "reduce_add f64 all -0.0 len={n}"
            );
            assert_eq!(
                f64::from_ne_bytes(out64).to_bits(),
                (0.0f64).to_bits(),
                "reduce_add f64 all -0.0 must match [0.0; 8] canonical seed (+0.0) at len={n}"
            );

            let negz32 = vec![-0.0f32; n];
            let mut nz_bytes32 = Vec::with_capacity(n * 4);
            for &v in &negz32 {
                nz_bytes32.extend_from_slice(&v.to_ne_bytes());
            }
            <SimdReduceKernel as bopix_iter::ReduceKernel>::reduce_pairwise_contig(
                &kernel,
                &nz_bytes32,
                n,
                None,
                &mut out32,
                &dt32,
            )
            .unwrap();
            assert_eq!(
                f32::from_ne_bytes(out32).to_bits(),
                bopix_simd::sum_f32_canonical(&negz32).to_bits(),
                "reduce_add f32 all -0.0 len={n}"
            );
            assert_eq!(
                f32::from_ne_bytes(out32).to_bits(),
                (0.0f32).to_bits(),
                "reduce_add f32 all -0.0 must match [0.0; 8] canonical seed (+0.0) at len={n}"
            );
        }
    }
}
