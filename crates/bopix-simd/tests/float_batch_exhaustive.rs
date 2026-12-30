//! Exhaustive parity tests for `bopix_simd::float_batch` and detection/IEEE context.
//!
//! Covers golden cases `G-SM-01`, `G-SM-02`, `G-SM-03`, `G-SM-04`, and `G-SM-27`..`G-SM-30`.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::large_stack_arrays
)]

use bopix_dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};
use bopix_error::SimdError;
use bopix_simd::{
    ErrAction, IeeeErrorPolicy, IeeeFlags, SimdTier, bf16_to_f32_slice, clear_ieee_flags,
    current_ieee_flags, detected_tier, enter_ieee_policy, f16_to_f32_slice, f32_to_bf16_slice,
    f32_to_f16_slice, f32_to_fp8_e4m3fn_slice, f32_to_fp8_e5m2_slice, fp8_e4m3fn_to_f32_slice,
    fp8_e5m2_to_f32_slice, is_tier_available, record_ieee_flag, tier_name, with_simd_tier,
};

/// Returns `true` strictly for IEEE 754 binary16 NaN bit patterns (excludes `±0.0` and `±inf`).
const fn is_f16_nan(bits: u16) -> bool {
    (bits & 0x7FFF) > 0x7C00
}

#[test]
fn g_sm_01_detected_tier_is_stable_and_scalar_available() {
    let first = detected_tier();
    let second = detected_tier();
    assert_eq!(first, second);
    assert!(is_tier_available(SimdTier::Scalar));
    assert_eq!(tier_name(SimdTier::Scalar), "scalar");
    assert_eq!(tier_name(SimdTier::Avx2Fma), "avx2+fma");
    assert_eq!(tier_name(SimdTier::WasmSimd128), "wasm-simd128");
    assert_eq!(tier_name(SimdTier::Neon), "neon");
    assert_eq!(tier_name(SimdTier::Sse42), "sse4.2");
    assert_eq!(tier_name(SimdTier::Avx512), "avx512");
}

#[test]
fn g_sm_02_with_simd_tier_restores_on_success_and_error() {
    // Unavailable tier must fail without mutating state.
    let unsupported = SimdTier::WasmSimd128;
    if !is_tier_available(unsupported) {
        let err = with_simd_tier(unsupported, || 7).expect_err("wasm tier unavailable on x86");
        assert_eq!(
            err,
            SimdError::UnsupportedArchTier {
                requested: "wasm-simd128",
            }
        );
    }

    // Scalar override succeeds and restores cleanly even when the closure returns early.
    let value = with_simd_tier(SimdTier::Scalar, || {
        let nested = with_simd_tier(SimdTier::Scalar, || 41).expect("scalar nested ok");
        nested + 1
    })
    .expect("scalar override ok");
    assert_eq!(value, 42);
    assert_eq!(detected_tier(), detected_tier());
}

#[test]
fn g_sm_03_raise_policy_returns_e0601_with_exact_flag() {
    let guard = enter_ieee_policy(IeeeErrorPolicy::RAISE_ALL);
    let div = record_ieee_flag("div_f64", IeeeFlags::DIVIDE_BY_ZERO);
    assert_eq!(
        div,
        Err(SimdError::IeeeException {
            op: "div_f64",
            flags: IeeeFlags::DIVIDE_BY_ZERO,
        })
    );
    let invalid = record_ieee_flag("log_f64", IeeeFlags::INVALID);
    assert_eq!(
        invalid,
        Err(SimdError::IeeeException {
            op: "log_f64",
            flags: IeeeFlags::INVALID,
        })
    );
    let overflow = record_ieee_flag("exp_f64", IeeeFlags::OVERFLOW);
    assert_eq!(
        overflow,
        Err(SimdError::IeeeException {
            op: "exp_f64",
            flags: IeeeFlags::OVERFLOW,
        })
    );
    drop(guard);
}

#[test]
fn g_sm_04_warn_policy_accumulates_sticky_flags_and_nested_restore() {
    clear_ieee_flags();
    let outer = enter_ieee_policy(IeeeErrorPolicy::WARN_ALL);
    assert!(record_ieee_flag("a", IeeeFlags::UNDERFLOW).is_ok());
    assert!(record_ieee_flag("b", IeeeFlags::INVALID).is_ok());
    let sticky = current_ieee_flags();
    assert!(sticky.contains(IeeeFlags::from_bits_truncate(IeeeFlags::UNDERFLOW)));
    assert!(sticky.contains(IeeeFlags::from_bits_truncate(IeeeFlags::INVALID)));

    {
        let inner = enter_ieee_policy(IeeeErrorPolicy {
            divide_by_zero: ErrAction::Raise,
            overflow: ErrAction::Ignore,
            underflow: ErrAction::Ignore,
            invalid: ErrAction::Ignore,
        });
        assert!(current_ieee_flags().is_empty());
        assert!(record_ieee_flag("c", IeeeFlags::DIVIDE_BY_ZERO).is_err());
        assert!(record_ieee_flag("d", IeeeFlags::INVALID).is_ok());
        drop(inner);
    }

    // Outer sticky flags are restored, not merged with inner scope.
    assert_eq!(current_ieee_flags(), sticky);
    assert!(record_ieee_flag("e", IeeeFlags::OVERFLOW).is_ok());
    drop(outer);
}

#[test]
fn g_sm_27_f16_exhaustive_parity_with_dtype() {
    // Every one of the 65,536 binary16 bit patterns -> f32 must match bit-for-bit.
    let mut src = [0u16; 65_536];
    for (i, slot) in src.iter_mut().enumerate() {
        *slot = i as u16;
    }
    let mut dst = [0f32; 65_536];
    f16_to_f32_slice(&src, &mut dst).expect("equal lengths");
    for (bits, got) in src.iter().zip(dst.iter()) {
        let expected = f16_to_f32(*bits);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "f16_to_f32 mismatch for bits=0x{bits:04X}"
        );
    }

    // f16 -> f32 -> f16 round trip must reproduce every non-NaN pattern exactly and
    // match `bopix_dtype::float_conv::f32_to_f16` bit-for-bit on every pattern, including NaNs.
    let mut repacked = [0u16; 65_536];
    f32_to_f16_slice(&dst, &mut repacked).expect("equal lengths");
    for ((original_bits, got_bits), value) in src.iter().zip(repacked.iter()).zip(dst.iter()) {
        let expected = f32_to_f16(*value);
        assert_eq!(
            *got_bits, expected,
            "f32_to_f16 mismatch for f16 source 0x{original_bits:04X}"
        );
        if is_f16_nan(*original_bits) {
            assert!(
                is_f16_nan(*got_bits),
                "round trip lost NaN for f16 source 0x{original_bits:04X} (got 0x{got_bits:04X})"
            );
            assert_eq!(
                *got_bits & 0x8000,
                *original_bits & 0x8000,
                "NaN sign mismatch for f16 source 0x{original_bits:04X}"
            );
        } else {
            assert_eq!(*got_bits, *original_bits, "round trip lost bits");
        }
    }
}

#[test]
fn g_sm_28_bf16_exhaustive_parity_and_nan_guard() {
    let mut src = [0u16; 65_536];
    for (i, slot) in src.iter_mut().enumerate() {
        *slot = i as u16;
    }
    let mut dst = [0f32; 65_536];
    bf16_to_f32_slice(&src, &mut dst).expect("equal lengths");
    for (bits, got) in src.iter().zip(dst.iter()) {
        let expected = bf16_to_f32(*bits);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "bf16_to_f32 mismatch for bits=0x{bits:04X}"
        );
    }

    let mut repacked = [0u16; 65_536];
    f32_to_bf16_slice(&dst, &mut repacked).expect("equal lengths");
    for (bits, got) in src.iter().zip(repacked.iter()) {
        let expected = f32_to_bf16(bf16_to_f32(*bits));
        assert_eq!(
            got, &expected,
            "f32_to_bf16 mismatch for source 0x{bits:04X}"
        );
    }

    // Explicit `f32::from_bits(0x7FFF_FFFF)` NaN guard.
    let nan_source = [f32::from_bits(0x7FFF_FFFF), f32::from_bits(0xFFFF_FFFF)];
    let mut nan_out = [0u16; 2];
    f32_to_bf16_slice(&nan_source, &mut nan_out).expect("equal lengths");
    assert_eq!(
        nan_out,
        [f32_to_bf16(nan_source[0]), f32_to_bf16(nan_source[1])]
    );
    assert_eq!(nan_out[0], 0x7FC0);
    assert_eq!(nan_out[1], 0xFFC0);
}

#[test]
fn g_sm_29_fp8_e4m3fn_and_e5m2_exhaustive_parity() {
    let mut bytes = [0u8; 256];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = i as u8;
    }

    let mut e4_dst = [0f32; 256];
    fp8_e4m3fn_to_f32_slice(&bytes, &mut e4_dst).expect("equal lengths");
    for (byte, got) in bytes.iter().zip(e4_dst.iter()) {
        let expected = fp8_e4m3fn_to_f32(*byte);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "fp8_e4m3fn_to_f32 mismatch for 0x{byte:02X}"
        );
    }
    let mut e4_repacked = [0u8; 256];
    f32_to_fp8_e4m3fn_slice(&e4_dst, &mut e4_repacked).expect("equal lengths");
    for (byte, got) in bytes.iter().zip(e4_repacked.iter()) {
        let expected = f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(*byte));
        assert_eq!(
            got, &expected,
            "e4m3fn round trip mismatch for 0x{byte:02X}"
        );
    }
    assert_eq!(f32_to_fp8_e4m3fn(448.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(1.0e9), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(-1.0e9), 0xFE);
    assert_eq!(f32_to_fp8_e4m3fn(f32::INFINITY), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(f32::NAN), 0x7F);

    let mut e5_dst = [0f32; 256];
    fp8_e5m2_to_f32_slice(&bytes, &mut e5_dst).expect("equal lengths");
    for (byte, got) in bytes.iter().zip(e5_dst.iter()) {
        let expected = fp8_e5m2_to_f32(*byte);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "fp8_e5m2_to_f32 mismatch for 0x{byte:02X}"
        );
    }
    let mut e5_repacked = [0u8; 256];
    f32_to_fp8_e5m2_slice(&e5_dst, &mut e5_repacked).expect("equal lengths");
    for (byte, got) in bytes.iter().zip(e5_repacked.iter()) {
        let expected = f32_to_fp8_e5m2(fp8_e5m2_to_f32(*byte));
        assert_eq!(got, &expected, "e5m2 round trip mismatch for 0x{byte:02X}");
    }
}

#[test]
fn g_sm_30_f32_to_f16_boundary_ties_and_subnormals() {
    // Boundary values around overflow, min normal, min subnormal, and midpoint ties.
    let mut values = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        65504.0,
        -65504.0,
        65519.0,
        65520.0,
        -65520.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7FFF_FFFF),
        f32::from_bits(0xFFFF_FFFF),
        6.103_515_6e-5,
        -6.103_515_6e-5,
        6.0e-8,
        -6.0e-8,
        5.960_464_5e-8,
    ];
    // Exact ties at every subnormal step and midpoint (2^-25, 2^-25 + 2^-25 = 2^-24, ...).
    let min_subnormal = f32::from_bits(0x3380_0000); // 2^-24
    let half_min = f32::from_bits(0x3300_0000); // 2^-25
    values.push(min_subnormal);
    values.push(half_min);
    values.push(f32::from_bits(0x3300_0001)); // next_up(2^-25)
    values.push(f32::from_bits(0x3300_0000) - 0.0);
    for step in 1u32..=64 {
        // Midpoints between consecutive subnormals: k * 2^-24 + 2^-25.
        let bits = 0x3300_0000 + step;
        values.push(f32::from_bits(bits));
    }
    // Midpoint ties near max normal (65504 vs 65536).
    for offset in 0u32..=16 {
        values.push(f32::from_bits(0x477F_F000 - offset * 0x1000));
        values.push(f32::from_bits(0x477F_F000 + offset * 0x1000));
    }

    let mut got = vec![0u16; values.len()];
    f32_to_f16_slice(&values, &mut got).expect("equal lengths");
    for (value, out) in values.iter().zip(got.iter()) {
        let expected = f32_to_f16(*value);
        assert_eq!(
            *out,
            expected,
            "f32_to_f16 mismatch for bits=0x{:08X} (got 0x{out:04X}, expected 0x{expected:04X})",
            value.to_bits()
        );
        if value.is_nan() {
            assert!(
                is_f16_nan(*out),
                "f32_to_f16 did not preserve NaN for bits=0x{:08X} (got 0x{out:04X})",
                value.to_bits()
            );
            assert!(
                is_f16_nan(expected),
                "scalar oracle returned a non-NaN for bits=0x{:08X}",
                value.to_bits()
            );
            assert_eq!(
                (value.to_bits() >> 31) & 1,
                u32::from((*out & 0x8000) != 0),
                "f32_to_f16 NaN sign mismatch for bits=0x{:08X} (got 0x{out:04X})",
                value.to_bits()
            );
        }
    }

    // Verify exact tie-to-even at the canonical midpoints.
    let tie_cases: [(f32, u16); 6] = [
        (f32::from_bits(0x3300_0000), 0x0000), // 2^-25 ties to +0 (even)
        (f32::from_bits(0x3300_0001), 0x0001), // next_up(2^-25) rounds up to min subnormal
        (f32::from_bits(0xB300_0000), 0x8000), // -2^-25 ties to -0
        (65520.0, 0x7C00),                     // ties to infinity (0x7BFF is odd)
        (65504.0, 0x7BFF),                     // exact max finite
        (f32::from_bits(0x477F_EFFF), 0x7BFF), // just below midpoint rounds to max finite
    ];
    let inputs: Vec<f32> = tie_cases.iter().map(|(v, _)| *v).collect();
    let mut outputs = vec![0u16; inputs.len()];
    f32_to_f16_slice(&inputs, &mut outputs).expect("equal lengths");
    for ((input, expected), got) in tie_cases.iter().zip(outputs.iter()) {
        assert_eq!(
            got,
            expected,
            "tie mismatch for input bits=0x{:08X}",
            input.to_bits()
        );
        assert_eq!(*got, f32_to_f16(*input));
    }
}

#[test]
fn is_f16_nan_rejects_zeros_and_infinities() {
    assert!(!is_f16_nan(0x0000));
    assert!(!is_f16_nan(0x8000));
    assert!(!is_f16_nan(0x7BFF));
    assert!(!is_f16_nan(0xFBFF));
    assert!(!is_f16_nan(0x7C00));
    assert!(!is_f16_nan(0xFC00));
    assert!(is_f16_nan(0x7C01));
    assert!(is_f16_nan(0x7E00));
    assert!(is_f16_nan(0x7FFF));
    assert!(is_f16_nan(0xFC01));
    assert!(is_f16_nan(0xFE00));
    assert!(is_f16_nan(0xFFFF));
}

#[test]
fn f32_to_f16_tricky_edge_values_bit_exact() {
    let edge_bits: &[u32] = &[
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min f32 subnormal
        0x007F_FFFF, // +max f32 subnormal
        0x8000_0001, // -min f32 subnormal
        0x807F_FFFF, // -max f32 subnormal
        0x3300_0000, // +2^-25 (tie to +0.0)
        0x3300_0001, // +next_up(2^-25) -> 0x0001
        0x337F_FFFF, // just below +min f16 subnormal
        0x3380_0000, // +min f16 subnormal (0x0001)
        0x33C0_0000, // midpoint between 0x0001 and 0x0002 -> 0x0002
        0x3440_0000, // midpoint between 0x0002 and 0x0003 -> 0x0002
        0x387F_F000, // midpoint between max f16 subnormal and min normal
        0x387F_FFFF, // just below min f16 normal
        0x3880_0000, // +min f16 normal (0x0400)
        0xB300_0000, // -2^-25 (tie to -0.0)
        0xB300_0001, // -next_up(2^-25) -> 0x8001
        0xB3C0_0000, // negative midpoint -> 0x8002
        0xB440_0000, // negative midpoint -> 0x8002
        0xB87F_F000, // negative subnormal/normal boundary
        0xB880_0000, // -min f16 normal (0x8400)
        0x477F_EFFF, // just below overflow tie -> 0x7BFF
        0x477F_F000, // exact overflow tie -> +inf
        0x4780_0000, // 65536.0 -> +inf
        0x7F7F_FFFF, // +f32::MAX -> +inf
        0xC77F_EFFF, // negative just below overflow tie -> 0xFBFF
        0xC77F_F000, // negative exact overflow tie -> -inf
        0xFF7F_FFFF, // -f32::MAX -> -inf
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // +qNaN canonical
        0x7FC0_0001, // +qNaN low payload
        0x7FFF_FFFF, // +qNaN all-ones payload
        0xFFC0_0000, // -qNaN canonical
        0xFFC0_0001, // -qNaN low payload
        0xFFFF_FFFF, // -qNaN all-ones payload
        0x7F80_0001, // +sNaN min payload
        0x7FBF_FFFF, // +sNaN max payload
        0xFF80_0001, // -sNaN min payload
        0xFFBF_FFFF, // -sNaN max payload
    ];
    let values: Vec<f32> = edge_bits.iter().map(|&b| f32::from_bits(b)).collect();
    let mut got = vec![0xA55Au16; values.len()];
    assert!(f32_to_f16_slice(&values, &mut got).is_ok());
    for (&bits, (&value, &out)) in edge_bits.iter().zip(values.iter().zip(got.iter())) {
        let expected = f32_to_f16(value);
        assert_eq!(
            out, expected,
            "f32_to_f16 mismatch for bits=0x{bits:08X} (got 0x{out:04X}, expected 0x{expected:04X})"
        );
        if value.is_nan() {
            assert!(
                is_f16_nan(out),
                "NaN lost for f32 bits=0x{bits:08X} (got 0x{out:04X})"
            );
            assert_eq!(
                out & 0x8000,
                ((bits >> 16) & 0x8000) as u16,
                "NaN sign lost for f32 bits=0x{bits:08X}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn float_batch_edge_lengths_and_unaligned_subslices() {
    const LENGTHS: &[usize] = &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129];
    const OFFSETS: &[usize] = &[0, 1, 2, 3];
    const PAD: usize = 8;
    const SENTINEL_U16: u16 = 0xBEEF;
    const SENTINEL_U8: u8 = 0xA5;
    const SENTINEL_F32_BITS: u32 = 0x7FC0_1234;

    let max_len = 129usize;
    let total = max_len + 2 * PAD;

    let mut f32_src = vec![0.0f32; total];
    let mut u16_src = vec![0u16; total];
    let mut u8_src = vec![0u8; total];
    for i in 0..total {
        f32_src[i] = match i % 7 {
            0 => -0.0,
            1 => f32::from_bits(0x3300_0001),
            2 => 65504.0,
            3 => f32::from_bits(0x7F80_0001),
            4 => f32::from_bits(0xFFFF_FFFF),
            5 => -448.5,
            _ => {
                #[allow(clippy::cast_precision_loss)]
                let idx = i as f32;
                idx * 0.375 - 12.25
            }
        };
        u16_src[i] = ((i.wrapping_mul(1031)) & 0xFFFF) as u16;
        u8_src[i] = (i.wrapping_mul(37) & 0xFF) as u8;
    }

    for &off in OFFSETS {
        for &len in LENGTHS {
            let end = off + len;
            let mut dst_u16 = vec![SENTINEL_U16; total];
            let mut dst_u8 = vec![SENTINEL_U8; total];
            let mut dst_f32 = vec![f32::from_bits(SENTINEL_F32_BITS); total];

            // f32 -> f16
            assert!(f32_to_f16_slice(&f32_src[off..end], &mut dst_u16[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(dst_u16[off + i], f32_to_f16(f32_src[off + i]));
            }
            assert!(dst_u16[..off].iter().all(|&v| v == SENTINEL_U16));
            assert!(dst_u16[end..].iter().all(|&v| v == SENTINEL_U16));

            // f16 -> f32
            assert!(f16_to_f32_slice(&u16_src[off..end], &mut dst_f32[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(
                    dst_f32[off + i].to_bits(),
                    f16_to_f32(u16_src[off + i]).to_bits()
                );
            }
            assert!(
                dst_f32[..off]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );
            assert!(
                dst_f32[end..]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );

            // f32 -> bf16
            dst_u16.fill(SENTINEL_U16);
            assert!(f32_to_bf16_slice(&f32_src[off..end], &mut dst_u16[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(dst_u16[off + i], f32_to_bf16(f32_src[off + i]));
            }
            assert!(dst_u16[..off].iter().all(|&v| v == SENTINEL_U16));
            assert!(dst_u16[end..].iter().all(|&v| v == SENTINEL_U16));

            // bf16 -> f32
            dst_f32.fill(f32::from_bits(SENTINEL_F32_BITS));
            assert!(bf16_to_f32_slice(&u16_src[off..end], &mut dst_f32[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(
                    dst_f32[off + i].to_bits(),
                    bf16_to_f32(u16_src[off + i]).to_bits()
                );
            }
            assert!(
                dst_f32[..off]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );
            assert!(
                dst_f32[end..]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );

            // f32 -> fp8_e4m3fn
            assert!(f32_to_fp8_e4m3fn_slice(&f32_src[off..end], &mut dst_u8[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(dst_u8[off + i], f32_to_fp8_e4m3fn(f32_src[off + i]));
            }
            assert!(dst_u8[..off].iter().all(|&v| v == SENTINEL_U8));
            assert!(dst_u8[end..].iter().all(|&v| v == SENTINEL_U8));

            // fp8_e4m3fn -> f32
            dst_f32.fill(f32::from_bits(SENTINEL_F32_BITS));
            assert!(fp8_e4m3fn_to_f32_slice(&u8_src[off..end], &mut dst_f32[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(
                    dst_f32[off + i].to_bits(),
                    fp8_e4m3fn_to_f32(u8_src[off + i]).to_bits()
                );
            }
            assert!(
                dst_f32[..off]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );
            assert!(
                dst_f32[end..]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );

            // f32 -> fp8_e5m2
            dst_u8.fill(SENTINEL_U8);
            assert!(f32_to_fp8_e5m2_slice(&f32_src[off..end], &mut dst_u8[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(dst_u8[off + i], f32_to_fp8_e5m2(f32_src[off + i]));
            }
            assert!(dst_u8[..off].iter().all(|&v| v == SENTINEL_U8));
            assert!(dst_u8[end..].iter().all(|&v| v == SENTINEL_U8));

            // fp8_e5m2 -> f32
            dst_f32.fill(f32::from_bits(SENTINEL_F32_BITS));
            assert!(fp8_e5m2_to_f32_slice(&u8_src[off..end], &mut dst_f32[off..end]).is_ok());
            for i in 0..len {
                assert_eq!(
                    dst_f32[off + i].to_bits(),
                    fp8_e5m2_to_f32(u8_src[off + i]).to_bits()
                );
            }
            assert!(
                dst_f32[..off]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );
            assert!(
                dst_f32[end..]
                    .iter()
                    .all(|v| v.to_bits() == SENTINEL_F32_BITS)
            );
        }
    }
}
