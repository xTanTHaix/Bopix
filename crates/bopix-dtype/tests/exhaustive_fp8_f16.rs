//! Exhaustive sweeps over all 65,536 `f16`/`bf16` and all 256 `fp8` (`E4M3FN`/`E5M2`) encodings.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use bopix_dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};

#[test]
fn exhaustive_f16_round_trip_and_rne_ties() {
    for bits in 0u16..=u16::MAX {
        let f = f16_to_f32(bits);
        let back = f32_to_f16(f);
        if f.is_nan() {
            assert!(f16_to_f32(back).is_nan());
            assert_eq!(back & 0x8000, bits & 0x8000);
        } else {
            assert_eq!(back, bits, "f16 mismatch at 0x{bits:04X} (f32={f})");
        }
    }
    // Exact RNE ties:
    assert_eq!(f32_to_f16(65_520.0), 0x7C00); // midpoint to +inf
    assert_eq!(f32_to_f16(f32::from_bits(0x477F_EFFF)), 0x7BFF); // < 65520 -> max finite 65504
    assert_eq!(f32_to_f16(f32::from_bits(0x3300_0000)), 0x0000); // 2^-25 -> +0.0
    assert_eq!(f32_to_f16(f32::from_bits(0x3300_0001)), 0x0001); // > 2^-25 -> 2^-24
    assert_eq!(f32_to_f16(-0.0).to_ne_bytes(), 0x8000u16.to_ne_bytes());
    assert!(f16_to_f32(f32_to_f16(f32::from_bits(0x7F80_0001))).is_nan());
}

#[test]
fn exhaustive_bf16_round_trip_and_nan_guard() {
    for bits in 0u16..=u16::MAX {
        let f = bf16_to_f32(bits);
        let back = f32_to_bf16(f);
        if f.is_nan() {
            assert!(bf16_to_f32(back).is_nan());
        } else {
            assert_eq!(back, bits, "bf16 mismatch at 0x{bits:04X}");
        }
    }
    // Naive bias addition wraps 0x7FFF_FFFF into 0x8000 (-0.0); must stay qNaN!
    let q = f32_to_bf16(f32::from_bits(0x7FFF_FFFF));
    assert!(bf16_to_f32(q).is_nan());
    let sn = f32_to_bf16(f32::from_bits(0x7F80_0001));
    assert!(bf16_to_f32(sn).is_nan());
    assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
    assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xFF80);
}

#[test]
fn exhaustive_fp8_e4m3fn_and_e5m2() {
    for b in 0u8..=u8::MAX {
        let f = fp8_e4m3fn_to_f32(b);
        let back = f32_to_fp8_e4m3fn(f);
        if f.is_nan() {
            assert_eq!(b & 0x7F, 0x7F);
            assert_eq!(back & 0x7F, 0x7F);
        } else {
            assert!(!f.is_infinite(), "E4M3FN must have no infinity");
            assert_eq!(back, b, "E4M3FN mismatch at 0x{b:02X} (f32={f})");
        }
    }
    assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
    assert_eq!(f32_to_fp8_e4m3fn(1000.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(f32::INFINITY), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(f32::NEG_INFINITY), 0xFE);

    for b in 0u8..=u8::MAX {
        let f = fp8_e5m2_to_f32(b);
        let back = f32_to_fp8_e5m2(f);
        if f.is_nan() {
            assert!(fp8_e5m2_to_f32(back).is_nan());
        } else {
            assert_eq!(back, b, "E5M2 mismatch at 0x{b:02X} (f32={f})");
        }
    }
    assert_eq!(fp8_e5m2_to_f32(0x7B), 57_344.0);
    assert_eq!(fp8_e5m2_to_f32(0x7C), f32::INFINITY);
    assert_eq!(fp8_e5m2_to_f32(0xFC), f32::NEG_INFINITY);
}
