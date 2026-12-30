//! Multi-ISA SIMD dispatch, IEEE 754 error context, and pure-Rust math kernels for `bopix`.
//!
//! The crate wires three layers per `specs/phase3/09_bopix_simd.md`: the tier-dispatched
//! slice kernels in [`arch`] / [`dispatch`] (safe public API with `E0603` length checks,
//! scalar under Miri), the accurate scalar transcendental/special kernels used as
//! fallback lanes, and the `bopix-iter` plug-in kernels in [`kernels`]. Detection and
//! scoped IEEE policy live in [`detect`] and [`ieee_ctx`]; branchless batch float
//! conversion lives in [`float_batch`].

#![no_std]
#![deny(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

/// Multi-ISA microkernels (Scalar/SSE4.2/AVX2+FMA/AVX-512 gated/NEON/Wasm128).
pub mod arch;
pub mod coeffs;
pub mod detect;
/// Slice-level public dispatch API (spec §2.3).
pub mod dispatch;
pub mod float_batch;
pub mod ieee_ctx;
/// `bopix-iter` plug-in kernels backed by SIMD dispatch (spec §2.4).
pub mod kernels;
pub mod range_reduce;
pub mod special;
pub mod transcendental;

pub use detect::{
    SimdTier, detected_tier, effective_tier, is_tier_available, tier_name, with_simd_tier,
};
pub use dispatch::{
    abs_f32_slice, abs_f64_slice, acos_f32_slice, acos_f64_slice, acosh_f32_slice, acosh_f64_slice,
    add_f32_slice, add_f64_slice, add_i32_slice, add_i64_slice, add_u32_slice, add_u64_slice,
    asin_f32_slice, asin_f64_slice, asinh_f32_slice, asinh_f64_slice, atan_f32_slice,
    atan_f64_slice, atan2_f32_slice, atan2_f64_slice, atanh_f32_slice, atanh_f64_slice,
    beta_f32_slice, beta_f64_slice, betaln_f32_slice, betaln_f64_slice, cbrt_f32_slice,
    cbrt_f64_slice, ceil_f32_slice, ceil_f64_slice, cos_f32_slice, cos_f64_slice, cosh_f32_slice,
    cosh_f64_slice, digamma_f32_slice, digamma_f64_slice, div_f32_slice, div_f64_slice,
    div_i32_slice, div_i64_slice, div_u32_slice, div_u64_slice, erf_f32_slice, erf_f64_slice,
    erfc_f32_slice, erfc_f64_slice, exp_f32_slice, exp_f64_slice, exp2_f32_slice, exp2_f64_slice,
    expit_f32_slice, expit_f64_slice, expm1_f32_slice, expm1_f64_slice, floor_f32_slice,
    floor_f64_slice, fma_f32_slice, fma_f64_slice, gamma_f32_slice, gamma_f64_slice,
    hypot_f32_slice, hypot_f64_slice, j0_f32_slice, j0_f64_slice, j1_f32_slice, j1_f64_slice,
    lgamma_f32_slice, lgamma_f64_slice, log_f32_slice, log_f64_slice, log1p_f32_slice,
    log1p_f64_slice, log2_f32_slice, log2_f64_slice, log10_f32_slice, log10_f64_slice,
    logsumexp_f32, logsumexp_f64, max_f32_slice, max_f64_slice, max_i32_slice, max_i64_slice,
    max_u32_slice, max_u64_slice, min_f32_slice, min_f64_slice, min_i32_slice, min_i64_slice,
    min_u32_slice, min_u64_slice, mul_f32_slice, mul_f64_slice, mul_i32_slice, mul_i64_slice,
    mul_u32_slice, mul_u64_slice, neg_f32_slice, neg_f64_slice, pow_f32_slice, pow_f64_slice,
    round_rne_f32_slice, round_rne_f64_slice, sin_f32_slice, sin_f64_slice, sinh_f32_slice,
    sinh_f64_slice, softmax_f32_slice, softmax_f64_slice, sqrt_f32_slice, sqrt_f64_slice,
    sub_f32_slice, sub_f64_slice, sub_i32_slice, sub_i64_slice, sub_u32_slice, sub_u64_slice,
    sum_f32_canonical, sum_f64_canonical, tan_f32_slice, tan_f64_slice, tanh_f32_slice,
    tanh_f64_slice, trunc_f32_slice, trunc_f64_slice, y0_f32_slice, y0_f64_slice, y1_f32_slice,
    y1_f64_slice,
};
pub use float_batch::{
    bf16_to_f32_slice, f16_to_f32_slice, f32_to_bf16_slice, f32_to_f16_slice,
    f32_to_fp8_e4m3fn_slice, f32_to_fp8_e5m2_slice, fp8_e4m3fn_to_f32_slice, fp8_e5m2_to_f32_slice,
};
pub use ieee_ctx::{
    ErrAction, IeeeErrorGuard, IeeeErrorPolicy, IeeeFlags, clear_ieee_flags, current_ieee_flags,
    enter_ieee_policy, record_ieee_flag,
};
pub use kernels::{
    SimdBinaryKernel, SimdBinaryOp, SimdReduceKernel, SimdReduceOp, SimdUnaryKernel, SimdUnaryOp,
};
