//! Golden tests `G-QT-01`..`G-QT-24` covering LSB-first packing, guards, and panel round-trips.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use bopix_error::{ErrorCode, QuantError};
use bopix_mem::{MemoryGovernor, SharedBuffer};
use bopix_quant::{
    PackedPanelLayout, QuantFormat, QuantGranularity, QuantMeta, QuantTensor, ScaleDType,
    ZeroPointMode, dequantize_f32, pack_codes, pack_panel_nibble_interleaved, packed_byte_len,
    quantize_f32, unpack_codes, unpack_panel_nibble_interleaved, validate_tail_padding,
};

#[test]
fn g_qt_01_to_06_lsb_packing_and_tail_padding() {
    // int2: 4 values/byte LSB-first.
    let i2 = [-2i8, -1, 0, 1, -1];
    let mut p2 = vec![0u8; packed_byte_len(i2.len(), QuantFormat::Int2)];
    assert_eq!(p2.len(), 2);
    pack_codes(&i2, QuantFormat::Int2, &mut p2).unwrap();
    let mut u2 = vec![0i8; i2.len()];
    unpack_codes(&p2, i2.len(), QuantFormat::Int2, &mut u2).unwrap();
    assert_eq!(u2, i2);
    assert_eq!(p2[1] & 0b1111_1100, 0);

    // int4: 2 values/byte LSB-first.
    let i4 = [-8i8, 7, -3, 4, 5];
    let mut p4 = vec![0u8; packed_byte_len(i4.len(), QuantFormat::Int4)];
    pack_codes(&i4, QuantFormat::Int4, &mut p4).unwrap();
    let mut u4 = vec![0i8; i4.len()];
    unpack_codes(&p4, i4.len(), QuantFormat::Int4, &mut u4).unwrap();
    assert_eq!(u4, i4);
    assert_eq!(p4[2], 0x05);

    // Non-zero stray tail padding rejected cleanly.
    p4[2] = 0xF5;
    assert_eq!(
        validate_tail_padding(&p4, i4.len(), QuantFormat::Int4)
            .unwrap_err()
            .code(),
        ErrorCode::QuantNonZeroTailPadding
    );

    // uint4 round-trip.
    let ui4 = [0i8, 15, 7, 9, 13];
    let mut pu = vec![0u8; packed_byte_len(ui4.len(), QuantFormat::UInt4)];
    pack_codes(&ui4, QuantFormat::UInt4, &mut pu).unwrap();
    let mut uu = vec![0i8; ui4.len()];
    unpack_codes(&pu, ui4.len(), QuantFormat::UInt4, &mut uu).unwrap();
    assert_eq!(uu, ui4);
}

#[test]
fn g_qt_07_to_14_zero_const_and_scheme_guards() {
    let gov = Arc::new(MemoryGovernor::unlimited());

    // All-zero block: scale = 1.0, zero NaN.
    let zeros = vec![0.0_f32; 32];
    let qz = quantize_f32(
        &zeros,
        vec![32],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::BlockWise { group_size: 32 },
        &gov,
    )
    .unwrap();
    assert_eq!(dequantize_f32(&qz).unwrap(), zeros);

    // Constant non-zero block (asymmetric).
    let consts = vec![5.0_f32; 32];
    let qc = quantize_f32(
        &consts,
        vec![32],
        QuantFormat::UInt4,
        ZeroPointMode::Asymmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    for v in dequantize_f32(&qc).unwrap() {
        assert!((v - 5.0).abs() < 1e-4, "expected ~5.0 got {v}");
    }

    // NaN / Inf input rejected.
    let mut bad = vec![1.0_f32; 4];
    bad[2] = f32::NAN;
    assert_eq!(
        quantize_f32(
            &bad,
            vec![4],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F16,
            QuantGranularity::PerTensor,
            &gov,
        )
        .err()
        .unwrap()
        .code(),
        ErrorCode::QuantNonFiniteInput
    );

    // uint4 symmetric rejected.
    assert_eq!(
        quantize_f32(
            &zeros,
            vec![32],
            QuantFormat::UInt4,
            ZeroPointMode::Symmetric,
            ScaleDType::F32,
            QuantGranularity::PerTensor,
            &gov,
        )
        .err()
        .unwrap()
        .code(),
        ErrorCode::QuantUnsupportedScheme
    );

    // group_size = 0 rejected.
    assert_eq!(
        quantize_f32(
            &zeros,
            vec![32],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F32,
            QuantGranularity::BlockWise { group_size: 0 },
            &gov,
        )
        .err()
        .unwrap()
        .code(),
        ErrorCode::QuantInvalidGroupSize
    );
}

#[test]
fn g_qt_15_to_18_blockwise_tail_and_fp8() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    // Group-wise partial tail row (cols = 50, group_size = 32 -> 2 groups/row).
    let data: Vec<f32> = (0i16..100).map(|i| (f32::from(i) - 50.0) * 0.1).collect();
    let qb = quantize_f32(
        &data,
        vec![2, 50],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F16,
        QuantGranularity::BlockWise { group_size: 32 },
        &gov,
    )
    .unwrap();
    let back = dequantize_f32(&qb).unwrap();
    assert_eq!(back.len(), 100);
    for (orig, rec) in data.iter().zip(back.iter()) {
        assert!((orig - rec).abs() < 0.6, "orig={orig}, rec={rec}");
    }

    // FP8 E4M3FN block quant round-trip.
    let fp8_q = quantize_f32(
        &data,
        vec![2, 50],
        QuantFormat::Fp8E4M3Fn,
        ZeroPointMode::Symmetric,
        ScaleDType::Bf16,
        QuantGranularity::BlockWise { group_size: 32 },
        &gov,
    )
    .unwrap();
    let fp8_back = dequantize_f32(&fp8_q).unwrap();
    for (orig, rec) in data.iter().zip(fp8_back.iter()) {
        assert!((orig - rec).abs() < 0.25, "fp8 orig={orig}, rec={rec}");
    }
}

#[test]
fn g_qt_19_to_24_panel_interleave_round_trip_and_invariants() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let data: Vec<f32> = (0i16..11 * 17)
        .map(|i| (f32::from(i % 13) - 6.0) * 0.5)
        .collect();
    let qt = quantize_f32(
        &data,
        vec![11, 17],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let orig_bytes = qt.packed.try_begin_read().unwrap().to_vec();
    let inter = pack_panel_nibble_interleaved(&qt, 8, 4, &gov).unwrap();
    let restored = unpack_panel_nibble_interleaved(&inter, &gov).unwrap();
    assert_eq!(*restored.packed.try_begin_read().unwrap(), orig_bytes);

    // Corrupted short packed buffer rejected.
    let bad = QuantTensor {
        packed: bopix_mem::SharedBuffer::empty(),
        ..qt
    };
    assert_eq!(
        bad.validate_invariants().unwrap_err().code(),
        ErrorCode::QuantPackedBufferTooSmall
    );

    // usize::MAX div_ceil must never overflow.
    assert!(packed_byte_len(usize::MAX, QuantFormat::Int4) > 0);
    assert!(packed_byte_len(usize::MAX, QuantFormat::Int2) > 0);

    // Int2 symmetric/asymmetric, PerChannel axis=0, and FP8 E5M2 panel interleave round-trip.
    let i2_data: Vec<f32> = (0i16..48)
        .map(|i| (f32::from(i % 9) - 4.0) * 0.25)
        .collect();
    let qi2_sym = quantize_f32(
        &i2_data,
        vec![6, 8],
        QuantFormat::Int2,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerChannel { axis: 0 },
        &gov,
    )
    .unwrap();
    assert_eq!(dequantize_f32(&qi2_sym).unwrap().len(), 48);
    let asym_i2 = quantize_f32(
        &i2_data,
        vec![6, 8],
        QuantFormat::Int2,
        ZeroPointMode::Asymmetric,
        ScaleDType::F16,
        QuantGranularity::BlockWise { group_size: 8 },
        &gov,
    )
    .unwrap();
    assert!(asym_i2.zero_points.is_some());
    assert_eq!(dequantize_f32(&asym_i2).unwrap().len(), 48);

    let fp8_e5 = quantize_f32(
        &i2_data,
        vec![6, 8],
        QuantFormat::Fp8E5M2,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let orig_e5 = fp8_e5.packed.try_begin_read().unwrap().to_vec();
    let inter_e5 = pack_panel_nibble_interleaved(&fp8_e5, 4, 4, &gov).unwrap();
    let back_e5 = unpack_panel_nibble_interleaved(&inter_e5, &gov).unwrap();
    assert_eq!(*back_e5.packed.try_begin_read().unwrap(), orig_e5);
}

#[test]
fn regression_def_f1_010_011_asymmetric_zero_inclusion_and_neg_const() {
    let gov = Arc::new(MemoryGovernor::unlimited());

    // DEF-F1-010: constant negative block under UInt4 + Asymmetric.
    let neg_const = vec![-5.0_f32; 32];
    let qn = quantize_f32(
        &neg_const,
        vec![32],
        QuantFormat::UInt4,
        ZeroPointMode::Asymmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let scale_bytes = qn.scales.try_begin_read().unwrap();
    let scale = f32::from_le_bytes(scale_bytes[..4].try_into().unwrap());
    assert!(scale.is_finite() && scale > 0.0);
    let zp = qn.zero_points.as_ref().unwrap().try_begin_read().unwrap()[0];
    assert_eq!(zp, 15);
    for v in dequantize_f32(&qn).unwrap() {
        assert!((v + 5.0).abs() < 1e-4, "expected ~-5.0 got {v}");
    }

    // DEF-F1-011: positive non-zero-straddling block [100.0, 110.0] under UInt4 + Asymmetric.
    let pos_off = [100.0_f32, 110.0_f32];
    let qp = quantize_f32(
        &pos_off,
        vec![2],
        QuantFormat::UInt4,
        ZeroPointMode::Asymmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let rp = dequantize_f32(&qp).unwrap();
    assert!((rp[0] - 100.0).abs() < 4.0, "got {}", rp[0]);
    assert!((rp[1] - 110.0).abs() < 1e-3, "got {}", rp[1]);
    assert!(rp[0] < rp[1], "ordering lost: {rp:?}");

    // Negative non-zero-straddling block [-100.0, -90.0] under UInt4 + Asymmetric.
    let neg_off = [-100.0_f32, -90.0_f32];
    let qno = quantize_f32(
        &neg_off,
        vec![2],
        QuantFormat::UInt4,
        ZeroPointMode::Asymmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let rno = dequantize_f32(&qno).unwrap();
    assert!((rno[0] + 100.0).abs() < 1e-3, "got {}", rno[0]);
    assert!((rno[1] + 90.0).abs() < 4.0, "got {}", rno[1]);
    assert!(rno[0] < rno[1], "ordering lost: {rno:?}");

    // All-zero asymmetric block keeps safe scale = 1.0, zp = 0.
    let zeros = vec![0.0_f32; 8];
    let qz = quantize_f32(
        &zeros,
        vec![8],
        QuantFormat::UInt4,
        ZeroPointMode::Asymmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let zs_bytes = qz.scales.try_begin_read().unwrap();
    let zs = f32::from_le_bytes(zs_bytes[..4].try_into().unwrap());
    assert_eq!(zs, 1.0);
    assert_eq!(
        qz.zero_points.as_ref().unwrap().try_begin_read().unwrap()[0],
        0
    );
    assert_eq!(dequantize_f32(&qz).unwrap(), zeros);
}

#[test]
fn regression_def_f1_012_subnormal_fp8_f16_scale_and_f32_max() {
    let gov = Arc::new(MemoryGovernor::unlimited());

    // Subnormal f32 scale under FP8 E4M3FN must not yield NaN for 0.0.
    let tiny = [1e-37_f32, 0.0_f32];
    let qt = quantize_f32(
        &tiny,
        vec![2],
        QuantFormat::Fp8E4M3Fn,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let rec_tiny = dequantize_f32(&qt).unwrap();
    assert!(rec_tiny[0].is_finite() && rec_tiny[0] > 0.0);
    assert_eq!(rec_tiny[1], 0.0);

    // Subnormal f32 scale under Int4 must distinguish 1e-41 from 1e-40.
    let sub_i4 = [1e-41_f32, 1e-40_f32];
    let qs = quantize_f32(
        &sub_i4,
        vec![2],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let rec_sub = dequantize_f32(&qs).unwrap();
    assert!(rec_sub[0] < rec_sub[1], "subnormal collapse: {rec_sub:?}");

    // F16 scale overflow and underflow must fail immediately in quantize_f32.
    assert_eq!(
        quantize_f32(
            &[1e6_f32, 0.0],
            vec![2],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F16,
            QuantGranularity::PerTensor,
            &gov,
        )
        .err()
        .unwrap()
        .code(),
        ErrorCode::QuantInvalidScaleValue
    );
    assert_eq!(
        quantize_f32(
            &[1e-8_f32, 0.0],
            vec![2],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F16,
            QuantGranularity::PerTensor,
            &gov,
        )
        .err()
        .unwrap()
        .code(),
        ErrorCode::QuantInvalidScaleValue
    );

    // [-f32::MAX, f32::MAX] under Int4 + Asymmetric + F32 must not overflow span to 1.0 or ±Inf.
    let extreme = [-f32::MAX, f32::MAX];
    let qe = quantize_f32(
        &extreme,
        vec![2],
        QuantFormat::Int4,
        ZeroPointMode::Asymmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let se_bytes = qe.scales.try_begin_read().unwrap();
    let se = f32::from_le_bytes(se_bytes[..4].try_into().unwrap());
    assert!(se.is_finite() && se > 1e37, "unexpected scale {se}");
    let rec_ext = dequantize_f32(&qe).unwrap();
    assert!(rec_ext[0].is_finite() && rec_ext[0] < -1e38);
    assert!(rec_ext[1].is_finite() && rec_ext[1] > 1e38);
}

#[test]
fn regression_def_f1_013_panel_overflow_and_governor_budget() {
    let unlimited = Arc::new(MemoryGovernor::unlimited());
    let data = vec![1.0_f32; 100];
    let qt = quantize_f32(
        &data,
        vec![10, 10],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &unlimited,
    )
    .unwrap();

    // Overflowing panel spec must return InvalidPanelSpec rather than panicking.
    assert_eq!(
        pack_panel_nibble_interleaved(&qt, usize::MAX, 1, &unlimited)
            .err()
            .unwrap()
            .code(),
        ErrorCode::QuantInvalidPanelSpec
    );

    // Tight governor must reject panel allocation and quantize allocation cleanly.
    let tight = Arc::new(MemoryGovernor::new(32));
    assert_eq!(
        pack_panel_nibble_interleaved(&qt, 4, 4, &tight)
            .err()
            .unwrap()
            .code(),
        ErrorCode::MemBudgetExceeded
    );
    assert_eq!(tight.stats().used_bytes, 0);

    let big = vec![1.0_f32; 256];
    assert_eq!(
        quantize_f32(
            &big,
            vec![16, 16],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F32,
            QuantGranularity::PerTensor,
            &tight,
        )
        .err()
        .unwrap()
        .code(),
        ErrorCode::MemBudgetExceeded
    );
    assert_eq!(tight.stats().used_bytes, 0);
}

#[test]
fn regression_def_f1_014_015_016_scheme_invariants_and_packing() {
    let gov = Arc::new(MemoryGovernor::unlimited());

    // DEF-F1-014: FP8 + Asymmetric rejected.
    for fmt in [QuantFormat::Fp8E4M3Fn, QuantFormat::Fp8E5M2] {
        assert_eq!(
            fmt.validate_mode(ZeroPointMode::Asymmetric)
                .unwrap_err()
                .code(),
            ErrorCode::QuantUnsupportedScheme
        );
        assert_eq!(
            quantize_f32(
                &[1.0_f32, 2.0],
                vec![2],
                fmt,
                ZeroPointMode::Asymmetric,
                ScaleDType::F32,
                QuantGranularity::PerTensor,
                &gov,
            )
            .err()
            .unwrap()
            .code(),
            ErrorCode::QuantUnsupportedScheme
        );
    }

    // DEF-F1-015: NibbleInterleaved dirty tail padding rejected by validate_invariants.
    let dirty_inter = QuantTensor {
        meta: QuantMeta {
            shape: vec![1, 1],
            format: QuantFormat::Int4,
            zero_mode: ZeroPointMode::Symmetric,
            scale_dtype: ScaleDType::F32,
            granularity: QuantGranularity::PerTensor,
            panel_layout: PackedPanelLayout::NibbleInterleaved { nr: 1, k_pack: 1 },
        },
        packed: SharedBuffer::from_bytes(&[0xF1], &gov).unwrap(),
        scales: SharedBuffer::from_bytes(&1.0_f32.to_le_bytes(), &gov).unwrap(),
        zero_points: None,
    };
    assert_eq!(
        dirty_inter.validate_invariants().unwrap_err().code(),
        ErrorCode::QuantNonZeroTailPadding
    );

    // DEF-F1-015: NaN, 0.0, and negative scales rejected by validate_invariants.
    for bad_scale in [f32::NAN, 0.0_f32, -1.0_f32, f32::INFINITY] {
        let bad_qt = QuantTensor {
            meta: QuantMeta {
                shape: vec![2],
                format: QuantFormat::Int4,
                zero_mode: ZeroPointMode::Symmetric,
                scale_dtype: ScaleDType::F32,
                granularity: QuantGranularity::PerTensor,
                panel_layout: PackedPanelLayout::LinearRowMajor,
            },
            packed: SharedBuffer::from_bytes(&[0x00], &gov).unwrap(),
            scales: SharedBuffer::from_bytes(&bad_scale.to_le_bytes(), &gov).unwrap(),
            zero_points: None,
        };
        assert_eq!(
            bad_qt.validate_invariants().unwrap_err().code(),
            ErrorCode::QuantInvalidScaleValue
        );
    }

    // DEF-F1-016: FP8 format check precedes buffer-length check on empty buffers.
    for fmt in [QuantFormat::Fp8E4M3Fn, QuantFormat::Fp8E5M2] {
        assert_eq!(
            pack_codes(&[0i8; 4], fmt, &mut []).unwrap_err().code(),
            ErrorCode::QuantUnsupportedScheme
        );
        assert_eq!(
            unpack_codes(&[], 4, fmt, &mut []).unwrap_err().code(),
            ErrorCode::QuantUnsupportedScheme
        );
    }

    // DEF-F1-016: out-of-range integer codes rejected without silent masking.
    for (codes, fmt) in [
        (&[-3i8][..], QuantFormat::Int2),
        (&[2i8][..], QuantFormat::Int2),
        (&[-9i8][..], QuantFormat::Int4),
        (&[8i8][..], QuantFormat::Int4),
        (&[-1i8][..], QuantFormat::UInt4),
        (&[16i8][..], QuantFormat::UInt4),
    ] {
        let mut out = [0xAAu8; 1];
        assert_eq!(
            pack_codes(codes, fmt, &mut out).unwrap_err().code(),
            ErrorCode::DTypeScalarOutOfRange
        );
        assert_eq!(out, [0xAA], "caller buffer must not be mutated on error");
    }
}

#[test]
fn regression_def_f1_024_input_length_error_and_rounded_scale_zp() {
    let gov = Arc::new(MemoryGovernor::unlimited());

    // Input length mismatch returns QuantError::InputLengthMismatch (mapped to E0403).
    let err = quantize_f32(
        &[1.0_f32; 10],
        vec![4],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .err()
    .unwrap();
    assert_eq!(err.code(), ErrorCode::QuantPackedBufferTooSmall);
    assert_eq!(
        err,
        QuantError::InputLengthMismatch {
            expected: 4,
            actual: 10
        }
    );
    assert!(
        err.to_string().contains("input tensor length mismatch"),
        "unexpected message: {err}"
    );

    // Asymmetric zp uses rounded Bf16 scale (14.75 -> zp=13), not raw scale (14.7333 -> zp=14).
    let qt = quantize_f32(
        &[-199.0_f32, 22.0_f32],
        vec![2],
        QuantFormat::UInt4,
        ZeroPointMode::Asymmetric,
        ScaleDType::Bf16,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    let zp = qt.zero_points.as_ref().unwrap().try_begin_read().unwrap()[0];
    assert_eq!(zp, 13);
}

fn reference_pack_lsb(codes: &[i8], format: QuantFormat) -> Vec<u8> {
    let mut out = vec![0u8; packed_byte_len(codes.len(), format)];
    match format {
        QuantFormat::Int2 => {
            for (idx, &code) in codes.iter().enumerate() {
                let raw = code.to_ne_bytes()[0] & 0x03;
                out[idx >> 2] |= raw << ((idx & 3) * 2);
            }
        }
        QuantFormat::Int4 | QuantFormat::UInt4 => {
            for (idx, &code) in codes.iter().enumerate() {
                let raw = code.to_ne_bytes()[0] & 0x0F;
                out[idx >> 1] |= raw << ((idx & 1) * 4);
            }
        }
        QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
            for (idx, &code) in codes.iter().enumerate() {
                out[idx] = code.to_ne_bytes()[0];
            }
        }
    }
    out
}

fn reference_pack_panel(
    linear: &[u8],
    rows: usize,
    cols: usize,
    nr: usize,
    k_pack: usize,
    format: QuantFormat,
) -> Vec<u8> {
    let k_tiles = rows.div_ceil(k_pack);
    let n_tiles = cols.div_ceil(nr);
    let padded_elems = k_tiles * n_tiles * k_pack * nr;
    let mut out = vec![0u8; packed_byte_len(padded_elems, format)];
    for r in 0..rows {
        for c in 0..cols {
            let src_idx = r * cols + c;
            let kt = r / k_pack;
            let kr = r % k_pack;
            let nt = c / nr;
            let nc = c % nr;
            let dst_idx = ((kt * n_tiles + nt) * k_pack + kr) * nr + nc;
            match format {
                QuantFormat::Int2 => {
                    let raw = (linear[src_idx >> 2] >> ((src_idx & 3) * 2)) & 0x03;
                    out[dst_idx >> 2] |= raw << ((dst_idx & 3) * 2);
                }
                QuantFormat::Int4 | QuantFormat::UInt4 => {
                    let raw = (linear[src_idx >> 1] >> ((src_idx & 1) * 4)) & 0x0F;
                    out[dst_idx >> 1] |= raw << ((dst_idx & 1) * 4);
                }
                QuantFormat::Fp8E4M3Fn | QuantFormat::Fp8E5M2 => {
                    out[dst_idx] = linear[src_idx];
                }
            }
        }
    }
    out
}

#[test]
fn swar_pack_unpack_codes_parity_across_lengths() {
    let lengths = [
        0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 67, 100,
    ];
    let palettes: &[(QuantFormat, &[i8])] = &[
        (QuantFormat::Int2, &[-2, -1, 0, 1]),
        (
            QuantFormat::Int4,
            &[-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
        ),
        (
            QuantFormat::UInt4,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        ),
    ];

    for &(format, palette) in palettes {
        for &len in &lengths {
            let codes: Vec<i8> = (0..len)
                .map(|i| palette[(i * 7 + 3) % palette.len()])
                .collect();
            let expected_packed = reference_pack_lsb(&codes, format);

            let mut actual_packed = vec![0xFFu8; expected_packed.len()];
            pack_codes(&codes, format, &mut actual_packed).unwrap();
            assert_eq!(
                actual_packed, expected_packed,
                "pack mismatch for {format:?} len={len}"
            );
            validate_tail_padding(&actual_packed, len, format).unwrap();

            let mut unpacked = vec![i8::MIN; len];
            unpack_codes(&actual_packed, len, format, &mut unpacked).unwrap();
            assert_eq!(unpacked, codes, "unpack mismatch for {format:?} len={len}");
        }
    }
}

#[test]
fn panel_pack_unpack_parity_non_multiple_shapes() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let shapes = [
        (1usize, 1usize, 4usize, 8usize),
        (5, 7, 4, 2),
        (17, 19, 8, 4),
    ];
    let formats = [
        (QuantFormat::Int2, ZeroPointMode::Symmetric),
        (QuantFormat::Int4, ZeroPointMode::Symmetric),
        (QuantFormat::UInt4, ZeroPointMode::Asymmetric),
        (QuantFormat::Fp8E4M3Fn, ZeroPointMode::Symmetric),
    ];

    for &(rows, cols, nr, k_pack) in &shapes {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let centered = i32::try_from((i * 13 + 5) % 29).unwrap() - 14;
                f32::from(i16::try_from(centered).unwrap()) * 0.25
            })
            .collect();
        for &(format, zero_mode) in &formats {
            let qt = quantize_f32(
                &data,
                vec![rows, cols],
                format,
                zero_mode,
                ScaleDType::F32,
                QuantGranularity::PerTensor,
                &gov,
            )
            .unwrap();
            let orig_bytes = qt.packed.try_begin_read().unwrap().to_vec();
            let expected_panel = reference_pack_panel(&orig_bytes, rows, cols, nr, k_pack, format);

            let panel = pack_panel_nibble_interleaved(&qt, nr, k_pack, &gov).unwrap();
            assert_eq!(
                *panel.packed.try_begin_read().unwrap(),
                expected_panel,
                "panel pack mismatch for {format:?} shape=({rows},{cols}) tile=({nr},{k_pack})"
            );

            let restored = unpack_panel_nibble_interleaved(&panel, &gov).unwrap();
            assert_eq!(
                *restored.packed.try_begin_read().unwrap(),
                orig_bytes,
                "panel unpack mismatch for {format:?} shape=({rows},{cols}) tile=({nr},{k_pack})"
            );
        }
    }
}

#[test]
fn fused_quantize_reports_exact_first_non_finite_index_and_rne_ties() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let bad_vals = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    for &bad in &bad_vals {
        for &idx in &[0usize, 5, 11] {
            let mut input: Vec<f32> = (0u8..12).map(|i| f32::from(i) * 0.5).collect();
            input[idx] = bad;
            for (shape, granularity) in [
                (vec![12], QuantGranularity::PerTensor),
                (vec![3, 4], QuantGranularity::BlockWise { group_size: 4 }),
                (vec![3, 4], QuantGranularity::PerChannel { axis: 1 }),
            ] {
                let err = quantize_f32(
                    &input,
                    shape,
                    QuantFormat::Int4,
                    ZeroPointMode::Symmetric,
                    ScaleDType::F32,
                    granularity,
                    &gov,
                )
                .err()
                .unwrap();
                assert_eq!(
                    err,
                    QuantError::NonFiniteInput { element_index: idx },
                    "expected index {idx} for bad={bad} granularity={granularity:?}"
                );
            }
        }
    }

    // PerChannel axis=1 visits column 0 across rows before column 1: ensure index 1 beats 4.
    let mut pc_input = vec![1.0_f32; 8];
    pc_input[4] = f32::INFINITY; // group 0, row 1
    pc_input[1] = f32::NAN; // group 1, row 0 (earlier linear index!)
    assert_eq!(
        quantize_f32(
            &pc_input,
            vec![2, 4],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F32,
            QuantGranularity::PerChannel { axis: 1 },
            &gov,
        )
        .err()
        .unwrap(),
        QuantError::NonFiniteInput { element_index: 1 }
    );

    // NonFiniteInput in a later group must still take precedence over F16 scale overflow in
    // group 0.
    let overflow_then_nan = [1e6_f32, 0.0, 1.0, f32::NAN];
    assert_eq!(
        quantize_f32(
            &overflow_then_nan,
            vec![2, 2],
            QuantFormat::Int4,
            ZeroPointMode::Symmetric,
            ScaleDType::F16,
            QuantGranularity::BlockWise { group_size: 2 },
            &gov,
        )
        .err()
        .unwrap(),
        QuantError::NonFiniteInput { element_index: 3 }
    );

    // Verify branchless magic-bias IEEE RNE half-to-even ties at scale == 1.0.
    let ties = [-7.0_f32, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 7.0];
    let qt = quantize_f32(
        &ties,
        vec![8],
        QuantFormat::Int4,
        ZeroPointMode::Symmetric,
        ScaleDType::F32,
        QuantGranularity::PerTensor,
        &gov,
    )
    .unwrap();
    assert_eq!(
        dequantize_f32(&qt).unwrap(),
        vec![-7.0, -2.0, -2.0, 0.0, 0.0, 2.0, 2.0, 7.0]
    );
}
