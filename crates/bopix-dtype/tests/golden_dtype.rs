//! Golden tests `G-DT-01`..`G-DT-30` covering wire IDs, NEP 50, casts, endian, struct, and SSO.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use bopix_dtype::{
    ByteOrder, CastingKind, DType, OverflowPolicy, ScalarKind, ScalarValue, StringSlot,
    StringSlotDecoded, StructLayout, WeakKind, cast_f64_to_i8, cast_f64_to_i64, cast_f64_to_u32,
    cast_f64_to_u64, casting_kind, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn,
    f32_to_fp8_e5m2, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3fn, f64_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32, is_safe_scalar_cast, promote_dtypes, promote_scalar_kinds,
    promote_with_weak, swap_element_bytes, swap_slice_bytes, validate_bool_byte,
    validate_bool_slice,
};
use bopix_error::{DTypeError, ErrorCode};

#[test]
fn g_dt_01_02_bijective_wire_ids_and_dlpack() {
    for &kind in &ScalarKind::ALL {
        let id = kind.to_wire_id();
        assert_eq!(ScalarKind::from_wire_id(id).unwrap(), kind);
    }
    for i in 0..ScalarKind::ALL.len() {
        for j in (i + 1)..ScalarKind::ALL.len() {
            assert_ne!(
                ScalarKind::ALL[i].to_wire_id(),
                ScalarKind::ALL[j].to_wire_id()
            );
        }
    }
    assert_eq!(
        ScalarKind::from_wire_id(9999).unwrap_err().code(),
        ErrorCode::DTypeUnknownWireId
    );
    // Verify DLPack codes per BUG-RS-010.
    let f64_dl = ScalarKind::Float64.to_dlpack().unwrap();
    assert_eq!((f64_dl.code, f64_dl.bits, f64_dl.lanes), (2, 64, 1));
    let bool_dl = ScalarKind::Bool.to_dlpack().unwrap();
    assert_eq!((bool_dl.code, bool_dl.bits, bool_dl.lanes), (6, 8, 1));
}

#[test]
fn g_dt_08_to_14_nep50_and_strict_promotion() {
    assert_eq!(
        promote_with_weak(&DType::I8, WeakKind::Int).unwrap(),
        DType::I8
    );
    assert_eq!(
        promote_with_weak(&DType::F32, WeakKind::Int).unwrap(),
        DType::F32
    );
    assert_eq!(
        promote_with_weak(&DType::F16, WeakKind::Float).unwrap(),
        DType::F16
    );
    assert_eq!(
        promote_with_weak(&DType::I16, WeakKind::Float).unwrap(),
        DType::F64
    );
    assert_eq!(
        promote_with_weak(&DType::F32, WeakKind::Complex).unwrap(),
        DType::C64
    );
    assert_eq!(
        promote_dtypes(&DType::I32, &DType::U32).unwrap(),
        DType::I64
    );
    assert_eq!(
        promote_dtypes(&DType::F16, &DType::BF16).unwrap(),
        DType::F32
    );
    assert_eq!(
        promote_dtypes(&DType::F32, &DType::I64).unwrap(),
        DType::F64
    );
    // Array API strict: i64 + u64 rejected rather than silently degrading to f64.
    assert_eq!(
        promote_dtypes(&DType::I64, &DType::U64).unwrap_err().code(),
        ErrorCode::DTypeIncompatiblePromotion
    );
    assert_eq!(
        promote_dtypes(
            &DType::scalar_native(ScalarKind::IntervalF64),
            &DType::scalar_native(ScalarKind::DoubleDouble128),
        )
        .unwrap_err()
        .code(),
        ErrorCode::DTypeIncompatiblePromotion
    );
}

#[test]
fn g_dt_15_to_22_overflow_policy_and_saturating_casts() {
    // Trap N07: i8(120) + 20 = 140 overflow policy is deterministic.
    let mut out = [0u8; 1];
    ScalarValue::Int(140)
        .encode_le(ScalarKind::Int8, &mut out, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(i8::from_le_bytes(out), -116);
    ScalarValue::Int(140)
        .encode_le(ScalarKind::Int8, &mut out, OverflowPolicy::Saturate)
        .unwrap();
    assert_eq!(i8::from_le_bytes(out), i8::MAX);
    assert_eq!(
        ScalarValue::Int(140)
            .encode_le(ScalarKind::Int8, &mut out, OverflowPolicy::Checked)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeScalarOutOfRange
    );

    // Trap N08: architecture-independent saturating casts.
    assert_eq!(cast_f64_to_u32(f64::NAN), 0);
    assert_eq!(cast_f64_to_u32(f64::INFINITY), u32::MAX);
    assert_eq!(cast_f64_to_u32(f64::NEG_INFINITY), 0);
    assert_eq!(cast_f64_to_i8(f64::NAN), 0);
    assert_eq!(cast_f64_to_i8(999.0), i8::MAX);
    assert_eq!(cast_f64_to_i64(9_223_372_036_854_775_808.0), i64::MAX);
    // In IEEE binary64 below 2^63, ULP is 1024: `next_down(2^63) = 9_223_372_036_854_774_784.0`.
    assert_eq!(
        cast_f64_to_i64(9_223_372_036_854_774_784.0),
        9_223_372_036_854_774_784
    );
    assert_eq!(
        cast_f64_to_i64(f64::from_bits(
            9_223_372_036_854_775_808.0_f64.to_bits() - 1
        )),
        9_223_372_036_854_774_784
    );
    assert_eq!(cast_f64_to_u64(18_446_744_073_709_551_616.0), u64::MAX);
    assert_eq!(cast_f64_to_u64(-1.0), 0);

    // Casting hierarchy checks.
    assert_eq!(casting_kind(&DType::F32, &DType::F32), CastingKind::NoCast);
    assert_eq!(
        casting_kind(
            &DType::scalar_with_order(ScalarKind::Float32, ByteOrder::Little),
            &DType::scalar_with_order(ScalarKind::Float32, ByteOrder::Big),
        ),
        CastingKind::Equiv
    );
    assert_eq!(casting_kind(&DType::F16, &DType::F32), CastingKind::Safe);
    assert_eq!(
        casting_kind(&DType::F16, &DType::BF16),
        CastingKind::SameKind
    );
    assert_eq!(casting_kind(&DType::I64, &DType::F64), CastingKind::Unsafe);
    assert_eq!(casting_kind(&DType::C64, &DType::F32), CastingKind::Unsafe);
}

#[test]
fn g_dt_23_to_28_bool_endian_and_struct_layout() {
    assert!(!validate_bool_byte(0).unwrap());
    assert!(validate_bool_byte(1).unwrap());
    assert_eq!(
        validate_bool_byte(2).unwrap_err().code(),
        ErrorCode::DTypeInvalidBoolByte
    );
    assert!(validate_bool_slice(&[0, 1, 0, 1]).is_ok());

    // Complex64 swaps each 4-byte lane independently.
    let mut c_bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
    swap_element_bytes(&mut c_bytes, &DType::C64);
    assert_eq!(c_bytes, [4, 3, 2, 1, 8, 7, 6, 5]);

    // Structured per-field endian swap preserves padding and swaps multi-byte fields individually.
    let swap_layout = DType::structured(
        StructLayout::from_fields(
            vec![
                (String::from("tag"), DType::U8),
                (String::from("count"), DType::U16),
                (String::from("val"), DType::F32),
            ],
            false,
        )
        .unwrap(),
    );
    let mut s_bytes = [0xAA, 0x00, 0x11, 0x22, 0x01, 0x02, 0x03, 0x04];
    swap_element_bytes(&mut s_bytes, &swap_layout);
    assert_eq!(s_bytes, [0xAA, 0x00, 0x22, 0x11, 0x04, 0x03, 0x02, 0x01]);

    // Nested StringUtf8 inside StructLayout is explicitly rejected in Phase 1.
    assert_eq!(
        StructLayout::from_fields(vec![(String::from("s"), DType::StringUtf8)], false)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeNonScalarDType
    );

    // C-aligned vs packed structured layout.
    let aligned = StructLayout::from_fields(
        vec![
            (String::from("tag"), DType::U8),
            (String::from("val"), DType::F64),
        ],
        false,
    )
    .unwrap();
    assert_eq!(aligned.field("tag").unwrap().offset, 0);
    assert_eq!(aligned.field("val").unwrap().offset, 8);
    assert_eq!(aligned.item_size(), 16);
    assert_eq!(aligned.align(), 8);

    let packed = StructLayout::from_fields(
        vec![
            (String::from("tag"), DType::U8),
            (String::from("val"), DType::F64),
        ],
        true,
    )
    .unwrap();
    assert_eq!(packed.field("val").unwrap().offset, 1);
    assert_eq!(packed.item_size(), 9);

    assert_eq!(
        StructLayout::from_fields(vec![], false).unwrap_err().code(),
        ErrorCode::DTypeEmptyStructLayout
    );
    assert_eq!(
        StructLayout::from_fields(
            vec![
                (String::from("x"), DType::F32),
                (String::from("x"), DType::F32),
            ],
            false,
        )
        .unwrap_err()
        .code(),
        ErrorCode::DTypeDuplicateStructField
    );

    // Depth > 16 rejected cleanly.
    let mut cur = DType::U8;
    for _ in 0..16 {
        cur = DType::structured(
            StructLayout::from_fields(vec![(String::from("inner"), cur)], true).unwrap(),
        );
    }
    assert_eq!(
        StructLayout::from_fields(vec![(String::from("too_deep"), cur)], true)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeNestedStructTooDeep
    );
}

#[test]
fn g_dt_29_30_string_slot_sso_and_utf8_thai() {
    let empty = StringSlot::empty();
    assert_eq!(empty.resolve(&[], 0).unwrap(), Some(""));

    let null = StringSlot::null();
    assert_eq!(null.resolve(&[], 0).unwrap(), None);

    // 14 ASCII bytes fit inline.
    let inline = StringSlot::try_inline("12345678901234").unwrap();
    assert_eq!(
        inline.decode(0).unwrap(),
        StringSlotDecoded::Inline("12345678901234")
    );
    // Thai UTF-8 (12 bytes = 4 Thai chars) fits inline too.
    let thai = StringSlot::try_inline("สวัส").unwrap();
    assert_eq!(thai.resolve(&[], 0).unwrap(), Some("สวัส"));
    assert!(StringSlot::try_inline("123456789012345").is_none());

    // Arena ref round-trip.
    let arena = "สวัสดีโลกของ bopix 🚀".as_bytes();
    let slot = StringSlot::arena_ref(0, arena.len() as u64).unwrap();
    assert_eq!(slot.resolve(arena, 7).unwrap(), Some("สวัสดีโลกของ bopix 🚀"));

    // Invalid tag byte rejected.
    let mut bad = [0u8; 16];
    bad[15] = 0x50;
    assert_eq!(
        StringSlot::from_bytes(bad).decode(3).unwrap_err().code(),
        ErrorCode::ArrayInvalidStringSlot
    );
}

#[test]
fn regression_def_f1_005_bf16_int8_monotonicity() {
    use ScalarKind as S;

    assert_eq!(
        promote_scalar_kinds(S::BFloat16, S::Int8).unwrap(),
        S::BFloat16
    );
    assert_eq!(
        promote_scalar_kinds(S::Int8, S::BFloat16).unwrap(),
        S::BFloat16
    );
    assert_eq!(
        promote_scalar_kinds(S::BFloat16, S::UInt8).unwrap(),
        S::BFloat16
    );
    assert_eq!(
        promote_scalar_kinds(S::UInt8, S::BFloat16).unwrap(),
        S::BFloat16
    );
    assert_eq!(
        promote_scalar_kinds(S::BFloat16, S::Int16).unwrap(),
        S::Float32
    );
    assert_eq!(
        promote_scalar_kinds(S::BFloat16, S::UInt16).unwrap(),
        S::Float32
    );
    assert_eq!(
        promote_scalar_kinds(S::BFloat16, S::Int32).unwrap(),
        S::Float64
    );
    assert!(is_safe_scalar_cast(S::Int8, S::BFloat16));
    assert!(is_safe_scalar_cast(S::UInt8, S::BFloat16));
}

#[test]
fn regression_def_f1_006_promotion_guards_and_fp8_weak_complex() {
    use ScalarKind as S;

    let rejected_pairs = [
        (S::Bool, S::Structured),
        (S::Structured, S::Bool),
        (S::Bool, S::StringUtf8),
        (S::StringUtf8, S::Bool),
        (S::Bool, S::Int2),
        (S::Int4, S::Bool),
        (S::UInt4, S::Bool),
        (S::Structured, S::Structured),
        (S::StringUtf8, S::StringUtf8),
        (S::Int2, S::Int2),
    ];
    for (lhs, rhs) in rejected_pairs {
        assert_eq!(
            promote_scalar_kinds(lhs, rhs).unwrap_err().code(),
            ErrorCode::DTypeIncompatiblePromotion,
            "expected rejection for ({lhs:?}, {rhs:?})"
        );
    }

    let non_promotable = [
        DType::StringUtf8,
        DType::scalar_native(S::StringUtf8),
        DType::scalar_native(S::Structured),
        DType::scalar_native(S::Int2),
        DType::scalar_native(S::Int4),
        DType::scalar_native(S::UInt4),
    ];
    let weaks = [
        WeakKind::Bool,
        WeakKind::Int,
        WeakKind::Float,
        WeakKind::Complex,
    ];
    for dt in &non_promotable {
        for &w in &weaks {
            assert_eq!(
                promote_with_weak(dt, w).unwrap_err().code(),
                ErrorCode::DTypeIncompatiblePromotion,
                "expected weak rejection for ({dt}, {w:?})"
            );
        }
    }

    assert_eq!(
        promote_with_weak(&DType::scalar_native(S::Fp8E4M3Fn), WeakKind::Complex).unwrap(),
        DType::C64
    );
    assert_eq!(
        promote_with_weak(&DType::scalar_native(S::Fp8E5M2), WeakKind::Complex).unwrap(),
        DType::C64
    );
}

#[test]
fn regression_def_f1_007_encode_le_short_slices() {
    use ScalarKind as S;

    let mut empty = [];
    for kind in [
        S::Bool,
        S::Int8,
        S::Int64,
        S::Complex128,
        S::IntervalF64,
        S::DoubleDouble128,
    ] {
        assert_eq!(
            ScalarValue::Int(1)
                .encode_le(kind, &mut empty, OverflowPolicy::Wrap)
                .unwrap_err()
                .code(),
            ErrorCode::DTypeInvalidFieldOffset
        );
    }
    let mut b2 = [0u8; 2];
    assert_eq!(
        ScalarValue::Int(1)
            .encode_le(S::Int64, &mut b2, OverflowPolicy::Wrap)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeInvalidFieldOffset
    );
    let mut b7 = [0u8; 7];
    assert_eq!(
        ScalarValue::Complex(1.0, 2.0)
            .encode_le(S::Complex64, &mut b7, OverflowPolicy::Wrap)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeInvalidFieldOffset
    );
    let mut b15 = [0u8; 15];
    for kind in [S::Complex128, S::IntervalF64, S::DoubleDouble128] {
        assert_eq!(
            ScalarValue::Float(1.0)
                .encode_le(kind, &mut b15, OverflowPolicy::Wrap)
                .unwrap_err()
                .code(),
            ErrorCode::DTypeInvalidFieldOffset
        );
    }
    for kind in [S::Int2, S::Int4, S::UInt4, S::Structured, S::StringUtf8] {
        assert_eq!(
            ScalarValue::Int(1)
                .encode_le(kind, &mut empty, OverflowPolicy::Wrap)
                .unwrap_err()
                .code(),
            ErrorCode::DTypeNonScalarDType
        );
    }
}

#[test]
fn regression_def_f1_008_encode_le_float_complex_overflow_policies() {
    let mut b1 = [0u8; 1];
    for val in [
        ScalarValue::Float(999.0),
        ScalarValue::Float(127.5),
        ScalarValue::Float(-128.5),
        ScalarValue::Float(f64::NAN),
        ScalarValue::Float(f64::INFINITY),
        ScalarValue::Float(f64::NEG_INFINITY),
        ScalarValue::Complex(999.0, 0.0),
        ScalarValue::Complex(f64::NAN, 1.0),
    ] {
        assert_eq!(
            val.encode_le(ScalarKind::Int8, &mut b1, OverflowPolicy::Checked)
                .unwrap_err()
                .code(),
            ErrorCode::DTypeScalarOutOfRange
        );
    }

    let mut b8 = [0u8; 8];
    assert_eq!(
        ScalarValue::Float(9_223_372_036_854_775_808.0)
            .encode_le(ScalarKind::Int64, &mut b8, OverflowPolicy::Checked)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeScalarOutOfRange
    );
    ScalarValue::Float(9_223_372_036_854_774_784.0)
        .encode_le(ScalarKind::Int64, &mut b8, OverflowPolicy::Checked)
        .unwrap();
    assert_eq!(i64::from_le_bytes(b8), 9_223_372_036_854_774_784);
    ScalarValue::Float(-9_223_372_036_854_775_808.0)
        .encode_le(ScalarKind::Int64, &mut b8, OverflowPolicy::Checked)
        .unwrap();
    assert_eq!(i64::from_le_bytes(b8), i64::MIN);

    assert_eq!(
        ScalarValue::Float(18_446_744_073_709_551_616.0)
            .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Checked)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeScalarOutOfRange
    );
    assert_eq!(
        ScalarValue::Float(-0.1)
            .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Checked)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeScalarOutOfRange
    );
    ScalarValue::Float(-0.0)
        .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Checked)
        .unwrap();
    assert_eq!(u64::from_le_bytes(b8), 0);

    // Wrap policy: deterministic trunc-toward-zero modulo 2^W (NaN/Inf -> 0).
    ScalarValue::Float(140.0)
        .encode_le(ScalarKind::Int8, &mut b1, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(i8::from_le_bytes(b1), -116);
    ScalarValue::Float(-1.9)
        .encode_le(ScalarKind::UInt8, &mut b1, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(b1[0], 255);
    ScalarValue::Float(-1.9)
        .encode_le(ScalarKind::Int8, &mut b1, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(i8::from_le_bytes(b1), -1);
    for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        ScalarValue::Float(special)
            .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Wrap)
            .unwrap();
        assert_eq!(u64::from_le_bytes(b8), 0);
    }
    ScalarValue::Float(18_446_744_073_709_555_712.0) // 2^64 + 4096
        .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(u64::from_le_bytes(b8), 4096);
    // Exact IEEE binary64 bits avoid Miri powi nondeterminism: 2^115 + 2^63 and 2^116.
    ScalarValue::Float(f64::from_bits(0x4720_0000_0000_0001))
        .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(u64::from_le_bytes(b8), 1u64 << 63);
    ScalarValue::Float(f64::from_bits(0x4730_0000_0000_0000))
        .encode_le(ScalarKind::UInt64, &mut b8, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(u64::from_le_bytes(b8), 0);

    // Saturate policy preserved.
    ScalarValue::Float(999.0)
        .encode_le(ScalarKind::Int8, &mut b1, OverflowPolicy::Saturate)
        .unwrap();
    assert_eq!(i8::from_le_bytes(b1), i8::MAX);
}

#[test]
fn regression_def_f1_009_direct_f64_to_narrow_no_double_rounding() {
    assert_eq!(f64_to_f16(65_519.999_999_999_99), 0x7BFF);
    assert_eq!(f64_to_f16(65_520.0), 0x7C00);
    assert_eq!(f64_to_f16(1.001_464_843_749_999_8), 0x3C01);
    assert_eq!(f64_to_fp8_e5m2(61_439.999_999_999_99), 0x7B);
    assert_eq!(f64_to_fp8_e5m2(61_440.0), 0x7C);
    assert_eq!(f64_to_bf16(1.011_718_749_999_999_8), 0x3F81);
    assert_eq!(f64_to_fp8_e4m3fn(1.187_499_999_999_999_8), 0x39);

    let mut b2 = [0u8; 2];
    ScalarValue::Float(65_519.999_999_999_99)
        .encode_le(ScalarKind::Float16, &mut b2, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(u16::from_le_bytes(b2), 0x7BFF);
    ScalarValue::Float(1.001_464_843_749_999_8)
        .encode_le(ScalarKind::Float16, &mut b2, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(u16::from_le_bytes(b2), 0x3C01);
    ScalarValue::Float(1.011_718_749_999_999_8)
        .encode_le(ScalarKind::BFloat16, &mut b2, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(u16::from_le_bytes(b2), 0x3F81);

    let mut b1 = [0u8; 1];
    ScalarValue::Float(61_439.999_999_999_99)
        .encode_le(ScalarKind::Fp8E5M2, &mut b1, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(b1[0], 0x7B);
    ScalarValue::Float(1.187_499_999_999_999_8)
        .encode_le(ScalarKind::Fp8E4M3Fn, &mut b1, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(b1[0], 0x39);

    // Subnormal exact tie (2^-25 = 0x3E60_0000_0000_0000), E4M3FN saturation, and canonical NaNs.
    let half_min_sub = f64::from_bits(0x3E60_0000_0000_0000);
    assert_eq!(f64_to_f16(half_min_sub), 0x0000);
    assert_eq!(
        f64_to_f16(f64::from_bits(half_min_sub.to_bits() + 1)),
        0x0001
    );
    assert_eq!(f64_to_fp8_e4m3fn(448.0), 0x7E);
    assert_eq!(f64_to_fp8_e4m3fn(480.0), 0x7E);
    assert_eq!(f64_to_fp8_e4m3fn(f64::INFINITY), 0x7E);
    assert_eq!(f64_to_fp8_e4m3fn(f64::NEG_INFINITY), 0xFE);
    assert_eq!(f64_to_bf16(f64::from_bits(0x7FF8_1234_5678_9ABC)), 0x7FC0);
    assert_eq!(f64_to_f16(f64::from_bits(0x7FF8_1234_5678_9ABC)), 0x7E00);
    assert_eq!(f64_to_fp8_e4m3fn(f64::NAN), 0x7F);
    assert_eq!(f64_to_fp8_e5m2(f64::NAN), 0x7F);
}

#[test]
fn regression_def_f3_004_encode_le_dd128_and_interval() {
    let mut b16 = [0u8; 16];

    let read_pair = |buf: &[u8; 16]| -> (u64, u64) {
        let mut lo = [0u8; 8];
        let mut hi = [0u8; 8];
        lo.copy_from_slice(&buf[..8]);
        hi.copy_from_slice(&buf[8..16]);
        (u64::from_le_bytes(lo), u64::from_le_bytes(hi))
    };

    ScalarValue::Int(i64::MAX)
        .encode_le(ScalarKind::DoubleDouble128, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (hi, lo) = read_pair(&b16);
    assert_eq!(hi, 9_223_372_036_854_775_808.0_f64.to_bits());
    assert_eq!(lo, (-1.0_f64).to_bits());

    ScalarValue::UInt(u64::MAX)
        .encode_le(ScalarKind::DoubleDouble128, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (hi, lo) = read_pair(&b16);
    assert_eq!(hi, 18_446_744_073_709_551_616.0_f64.to_bits());
    assert_eq!(lo, (-1.0_f64).to_bits());

    ScalarValue::Int(i64::MAX)
        .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (lo, hi) = read_pair(&b16);
    assert_eq!(lo, 9_223_372_036_854_774_784.0_f64.to_bits());
    assert_eq!(hi, 9_223_372_036_854_775_808.0_f64.to_bits());

    ScalarValue::UInt(u64::MAX)
        .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (lo, hi) = read_pair(&b16);
    assert_eq!(lo, 18_446_744_073_709_549_568.0_f64.to_bits());
    assert_eq!(hi, 18_446_744_073_709_551_616.0_f64.to_bits());

    ScalarValue::Int((1i64 << 53) + 1)
        .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (lo, hi) = read_pair(&b16);
    assert_eq!(lo, 9_007_199_254_740_992.0_f64.to_bits());
    assert_eq!(hi, 9_007_199_254_740_994.0_f64.to_bits());

    ScalarValue::Float(f64::INFINITY)
        .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (lo, hi) = read_pair(&b16);
    assert_eq!(lo, f64::MAX.to_bits());
    assert_eq!(hi, f64::INFINITY.to_bits());

    ScalarValue::Float(f64::NEG_INFINITY)
        .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (lo, hi) = read_pair(&b16);
    assert_eq!(lo, f64::NEG_INFINITY.to_bits());
    assert_eq!(hi, (-f64::MAX).to_bits());

    ScalarValue::Float(-0.0)
        .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
        .unwrap();
    let (lo, hi) = read_pair(&b16);
    assert_eq!(lo, 0.0_f64.to_bits());
    assert_eq!(hi, 0.0_f64.to_bits());

    assert_eq!(
        ScalarValue::Float(f64::NAN)
            .encode_le(ScalarKind::IntervalF64, &mut b16, OverflowPolicy::Wrap)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeScalarOutOfRange
    );
}

#[test]
fn regression_def_f1_021_string_slot_dirty_padding() {
    let dirty_null = [0xDE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF];
    assert_eq!(
        StringSlot::from_bytes(dirty_null)
            .decode(0)
            .unwrap_err()
            .code(),
        ErrorCode::ArrayInvalidStringSlot
    );

    let dirty_inline = [b'a', 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    assert_eq!(
        StringSlot::from_bytes(dirty_inline)
            .decode(1)
            .unwrap_err()
            .code(),
        ErrorCode::ArrayInvalidStringSlot
    );

    let dirty_empty = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        StringSlot::from_bytes(dirty_empty)
            .decode(2)
            .unwrap_err()
            .code(),
        ErrorCode::ArrayInvalidStringSlot
    );

    let dirty_max_inline = [b'x'; 15];
    let mut raw14 = [0u8; 16];
    raw14[..15].copy_from_slice(&dirty_max_inline);
    raw14[15] = 14;
    assert_eq!(
        StringSlot::from_bytes(raw14).decode(3).unwrap_err().code(),
        ErrorCode::ArrayInvalidStringSlot
    );
}

#[test]
fn regression_def_f1_022_casting_fp8_bf16_verified_and_bool() {
    use ScalarKind as S;

    assert!(is_safe_scalar_cast(S::Fp8E4M3Fn, S::BFloat16));
    assert!(is_safe_scalar_cast(S::Fp8E5M2, S::BFloat16));
    assert_eq!(
        casting_kind(&DType::scalar_native(S::Fp8E4M3Fn), &DType::BF16),
        CastingKind::Safe
    );
    assert_eq!(
        casting_kind(&DType::scalar_native(S::Fp8E5M2), &DType::BF16),
        CastingKind::Safe
    );
    assert_eq!(
        casting_kind(
            &DType::scalar_native(S::IntervalF64),
            &DType::scalar_native(S::DoubleDouble128),
        ),
        CastingKind::Unsafe
    );
    assert_eq!(
        casting_kind(
            &DType::scalar_native(S::DoubleDouble128),
            &DType::scalar_native(S::IntervalF64),
        ),
        CastingKind::Unsafe
    );
    assert!(is_safe_scalar_cast(S::Bool, S::Bool));
    assert!(is_safe_scalar_cast(S::Bool, S::Fp8E4M3Fn));
    assert!(is_safe_scalar_cast(S::Bool, S::Fp8E5M2));
}

#[test]
fn regression_def_f1_023_struct_with_byte_order_and_nan_canon() {
    let inner = DType::structured(
        StructLayout::from_fields(
            vec![
                (String::from("u"), DType::U16),
                (String::from("d"), DType::F64),
            ],
            false,
        )
        .unwrap(),
    );
    let outer = DType::structured(
        StructLayout::from_fields(
            vec![
                (String::from("tag"), DType::U8),
                (String::from("val"), DType::F32),
                (String::from("nested"), inner),
            ],
            false,
        )
        .unwrap(),
    );
    let be = outer.with_byte_order(ByteOrder::Big);
    let (DType::Structured(orig_layout), DType::Structured(be_layout)) = (&outer, &be) else {
        panic!("expected structured dtype");
    };
    assert_eq!(be_layout.item_size(), orig_layout.item_size());
    assert_eq!(be_layout.align(), orig_layout.align());
    assert_eq!(be_layout.is_packed(), orig_layout.is_packed());
    assert_eq!(be_layout.depth(), orig_layout.depth());
    assert_eq!(
        be_layout.field("tag").unwrap().dtype.byte_order(),
        ByteOrder::Little
    );
    assert_eq!(
        be_layout.field("val").unwrap().dtype.byte_order(),
        ByteOrder::Big
    );
    assert_eq!(
        be_layout.field("val").unwrap().offset,
        orig_layout.field("val").unwrap().offset
    );
    let DType::Structured(nested_be) = &be_layout.field("nested").unwrap().dtype else {
        panic!("expected nested structured dtype");
    };
    assert_eq!(
        nested_be.field("u").unwrap().dtype.byte_order(),
        ByteOrder::Big
    );
    assert_eq!(
        nested_be.field("d").unwrap().dtype.byte_order(),
        ByteOrder::Big
    );

    assert_eq!(f32_to_bf16(f32::from_bits(0x7FC1_2345)), 0x7FC0);
    assert_eq!(f32_to_bf16(f32::from_bits(0x7F80_0001)), 0x7FC0);
    assert_eq!(f32_to_bf16(f32::from_bits(0xFFC1_2345)), 0xFFC0);
    assert_eq!(fp8_e5m2_to_f32(0x7D).to_bits(), 0x7FC0_0000);
    assert_eq!(fp8_e5m2_to_f32(0xFD).to_bits(), 0xFFC0_0000);
}

#[test]
fn boost_swap_slice_bytes_parity_across_all_kinds_and_structured() {
    let assert_parity = |dtype: &DType, len: usize| {
        let mut actual = vec![0u8; len];
        for (idx, b) in actual.iter_mut().enumerate() {
            *b = u8::try_from((idx * 37 + 13) % 251).unwrap();
        }
        let mut expected = actual.clone();
        if let Some(item_size) = dtype.item_size() {
            if item_size > 0 {
                for elem in expected.chunks_exact_mut(item_size) {
                    swap_element_bytes(elem, dtype);
                }
            }
        }
        swap_slice_bytes(&mut actual, dtype);
        assert_eq!(
            actual, expected,
            "swap parity mismatch for {dtype} len={len}"
        );
    };

    for &kind in &ScalarKind::ALL {
        let dt = DType::scalar_with_order(kind, ByteOrder::Big);
        assert_parity(&dt, 0);
        if let Some(sz) = dt.item_size() {
            assert_parity(&dt, sz);
            assert_parity(&dt, sz * 5);
            assert_parity(&dt, sz * 2 + 1);
            if sz >= 8 {
                assert_parity(&dt, sz * 2 + (sz / 2));
            }
        } else {
            assert_parity(&dt, 13);
        }
    }

    assert_parity(&DType::StringUtf8, 0);
    assert_parity(&DType::StringUtf8, 32);
    assert_parity(&DType::StringUtf8, 20);

    let nested = DType::structured(
        StructLayout::from_fields(
            vec![
                (String::from("tag"), DType::U8),
                (String::from("pair"), DType::C64),
            ],
            false,
        )
        .unwrap(),
    );
    let outer = DType::structured(
        StructLayout::from_fields(
            vec![
                (String::from("id"), DType::U16),
                (String::from("nested"), nested),
                (String::from("val"), DType::F64),
            ],
            false,
        )
        .unwrap(),
    );
    let outer_sz = outer.item_size().unwrap();
    assert_parity(&outer, 0);
    assert_parity(&outer, outer_sz);
    assert_parity(&outer, outer_sz * 4);
    assert_parity(&outer, outer_sz * 2 + 5);
}

#[test]
fn boost_validate_bool_slice_chunk_boundaries() {
    assert!(validate_bool_slice(&[]).is_ok());

    let mut buf = vec![0u8; 135];
    for (idx, b) in buf.iter_mut().enumerate() {
        *b = u8::try_from(idx & 1).unwrap();
    }
    assert!(validate_bool_slice(&buf).is_ok());

    let cases = [
        (0usize, 2u8),
        (63, 3),
        (64, 4),
        (127, 5),
        (128, 6),
        (130, 7),
    ];
    for (bad_idx, marker) in cases {
        let mut bad = buf.clone();
        bad[bad_idx] = marker;
        assert_eq!(
            validate_bool_slice(&bad),
            Err(DTypeError::InvalidBoolByte { byte: marker }),
            "unexpected error for bad_idx={bad_idx}"
        );
    }

    // Multiple invalid bytes in the same chunk must report the first offending byte.
    let mut same_chunk = buf.clone();
    same_chunk[10] = 9;
    same_chunk[20] = 11;
    assert_eq!(
        validate_bool_slice(&same_chunk),
        Err(DTypeError::InvalidBoolByte { byte: 9 })
    );

    // Multiple invalid bytes across chunk boundary must report the earlier chunk's byte.
    let mut cross_chunk = buf;
    cross_chunk[63] = 8;
    cross_chunk[64] = 12;
    assert_eq!(
        validate_bool_slice(&cross_chunk),
        Err(DTypeError::InvalidBoolByte { byte: 8 })
    );
}

#[cfg(target_endian = "little")]
#[test]
fn boost_encode_ne_parity_on_little_endian() {
    let values = [
        ScalarValue::Bool(true),
        ScalarValue::Int(-123_456),
        ScalarValue::UInt(42_000_000),
        ScalarValue::Float(12.345_678_9),
        ScalarValue::Complex(-3.5, 7.25),
    ];
    for &kind in &ScalarKind::ALL {
        for &val in &values {
            let mut le = [0xAAu8; 16];
            let mut ne = [0xAAu8; 16];
            let le_res = val.encode_le(kind, &mut le, OverflowPolicy::Wrap);
            let ne_res = val.encode_ne(kind, &mut ne, OverflowPolicy::Wrap);
            assert_eq!(ne_res, le_res, "result mismatch for {kind:?} {val:?}");
            assert_eq!(ne, le, "byte mismatch for {kind:?} {val:?}");
        }
    }
}

#[test]
fn boost_branchless_float_conv_boundaries_and_luts() {
    // E4M3FN saturation and midpoint boundaries (must never spill into 0x7F NaN).
    assert_eq!(f32_to_fp8_e4m3fn(431.999_97), 0x7D);
    assert_eq!(f32_to_fp8_e4m3fn(432.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(448.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(463.999_97), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(464.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(480.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(-448.0), 0xFE);
    assert_eq!(f32_to_fp8_e4m3fn(f32::INFINITY), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(f32::NEG_INFINITY), 0xFE);
    assert_eq!(f32_to_fp8_e4m3fn(0.0), 0x00);
    assert_eq!(f32_to_fp8_e4m3fn(-0.0), 0x80);
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0x7FC0_0000)), 0x7F);
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0xFFC0_0000)), 0xFF);
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0x7F80_0001)), 0x7F);
    // E4M3FN subnormal ties: 2^-10 -> 0 (even), > 2^-10 -> 2^-9 (0x01), 7.5*2^-9 -> 0x08.
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0x3A80_0000)), 0x00);
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0x3A80_0001)), 0x01);
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0x3C70_0000)), 0x08);
    assert_eq!(f32_to_fp8_e4m3fn(f32::from_bits(0x3C6F_FFFF)), 0x07);

    // E5M2 overflow and midpoint boundaries.
    assert_eq!(f32_to_fp8_e5m2(57_344.0), 0x7B);
    assert_eq!(f32_to_fp8_e5m2(61_439.996), 0x7B);
    assert_eq!(f32_to_fp8_e5m2(61_440.0), 0x7C);
    assert_eq!(f32_to_fp8_e5m2(f32::INFINITY), 0x7C);
    assert_eq!(f32_to_fp8_e5m2(f32::NEG_INFINITY), 0xFC);
    assert_eq!(f32_to_fp8_e5m2(0.0), 0x00);
    assert_eq!(f32_to_fp8_e5m2(-0.0), 0x80);
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0x7FC0_0000)), 0x7F);
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0xFFC0_0000)), 0xFF);
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0x7F80_0001)), 0x7F);
    // E5M2 subnormal ties: 2^-17 -> 0 (even), > 2^-17 -> 2^-16 (0x01), 3.5*2^-16 -> 0x04.
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0x3700_0000)), 0x00);
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0x3700_0001)), 0x01);
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0x3860_0000)), 0x04);
    assert_eq!(f32_to_fp8_e5m2(f32::from_bits(0x385F_FFFF)), 0x03);

    // Binary16 overflow, subnormal carry, and special-value boundaries.
    assert_eq!(f32_to_f16(65_504.0), 0x7BFF);
    assert_eq!(f32_to_f16(65_519.996), 0x7BFF);
    assert_eq!(f32_to_f16(65_520.0), 0x7C00);
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f32_to_f16(f32::from_bits(0x7FC0_0000)), 0x7E00);
    assert_eq!(f32_to_f16(f32::from_bits(0xFFC0_0000)), 0xFE00);
    assert_eq!(f32_to_f16(f32::from_bits(0x7F80_0001)), 0x7E00);
    assert_eq!(f32_to_f16(f32::from_bits(0x3300_0000)), 0x0000);
    assert_eq!(f32_to_f16(f32::from_bits(0x3300_0001)), 0x0001);
    assert_eq!(f32_to_f16(f32::from_bits(0x387F_E000)), 0x0400);
    assert_eq!(f32_to_f16(f32::from_bits(0x387F_DFFF)), 0x03FF);

    // Spot-check LUT decoders including signed zeros, subnormals, max finite, inf, and qNaN.
    assert_eq!(fp8_e4m3fn_to_f32(0x00).to_bits(), 0x0000_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0x80).to_bits(), 0x8000_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0x01).to_bits(), 0x3B00_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0x07).to_bits(), 0x3C60_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0x08).to_bits(), 0x3C80_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0x7E).to_bits(), 0x43E0_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0xFE).to_bits(), 0xC3E0_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0x7F).to_bits(), 0x7FC0_0000);
    assert_eq!(fp8_e4m3fn_to_f32(0xFF).to_bits(), 0xFFC0_0000);

    assert_eq!(fp8_e5m2_to_f32(0x00).to_bits(), 0x0000_0000);
    assert_eq!(fp8_e5m2_to_f32(0x80).to_bits(), 0x8000_0000);
    assert_eq!(fp8_e5m2_to_f32(0x01).to_bits(), 0x3780_0000);
    assert_eq!(fp8_e5m2_to_f32(0x03).to_bits(), 0x3840_0000);
    assert_eq!(fp8_e5m2_to_f32(0x04).to_bits(), 0x3880_0000);
    assert_eq!(fp8_e5m2_to_f32(0x7B).to_bits(), 0x4760_0000);
    assert_eq!(fp8_e5m2_to_f32(0x7C).to_bits(), 0x7F80_0000);
    assert_eq!(fp8_e5m2_to_f32(0xFC).to_bits(), 0xFF80_0000);
    assert_eq!(fp8_e5m2_to_f32(0x7F).to_bits(), 0x7FC0_0000);
    assert_eq!(fp8_e5m2_to_f32(0xFF).to_bits(), 0xFFC0_0000);

    // Spot-check f16 lzcnt subnormal decoder and NaN payload preservation.
    assert_eq!(f16_to_f32(0x0001).to_bits(), 0x3380_0000);
    assert_eq!(f16_to_f32(0x03FF).to_bits(), 0x387F_C000);
    assert_eq!(f16_to_f32(0x0400).to_bits(), 0x3880_0000);
    assert_eq!(f16_to_f32(0x7E00).to_bits(), 0x7FC0_0000);
    assert_eq!(f16_to_f32(0x7C01).to_bits(), 0x7FC0_2000);
}
