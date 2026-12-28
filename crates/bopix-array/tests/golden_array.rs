//! Golden tests `G-AR-01`..`G-AR-32` covering Phase 1 `NdArray` invariants, traps, and APIs.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use bopix_array::{
    BitOrder, MeshIndexing, NdArray, OverlapStatus, PadMode, SliceArg, broadcast_shapes,
    check_overlap_l1_l2,
};
use bopix_dtype::{ByteOrder, CastingKind, DType, OverflowPolicy, ScalarValue, StructLayout};
use bopix_error::ErrorCode;
use bopix_mem::MemoryGovernor;

fn gov() -> Arc<MemoryGovernor> {
    Arc::new(MemoryGovernor::unlimited())
}

fn read_f64s(arr: &NdArray) -> Vec<f64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i64s(arr: &NdArray) -> Vec<i64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn g_ar_01_to_05_scalar_empty_inline_flags_and_alignment() {
    let g = gov();
    // G-AR-01: 0-D scalar
    let sc = NdArray::scalar(ScalarValue::Float(3.5), DType::F64, &g).unwrap();
    assert_eq!(sc.ndim(), 0);
    assert!(sc.flags().is_c_contiguous());
    assert!(sc.flags().is_f_contiguous());
    assert!(sc.flags().is_simd_aligned_64());
    assert_eq!(read_f64s(&sc), vec![3.5]);

    // G-AR-02 (Trap N09): empty array
    let empty = NdArray::empty(&[0, 10], DType::F64, &g).unwrap();
    assert_eq!(empty.numel().unwrap(), 0);
    assert!(empty.flags().is_c_contiguous());
    assert!(empty.flags().is_f_contiguous());
    assert_eq!(empty.to_logical_bytes().unwrap(), [] as [u8; 0]);

    // G-AR-03: rank 8 inline vs rank 9 heap spill + squeeze back to inline
    let r8 = NdArray::zeros(&[1; 8], DType::U8, &g).unwrap();
    assert!(r8.is_inline_layout());
    let r9 = r8.expand_dims(0).unwrap();
    assert!(!r9.is_inline_layout());
    let back = r9.squeeze(Some(&[0])).unwrap();
    assert!(back.is_inline_layout());

    // G-AR-04: size-1 axis arbitrary stride remains C & F contiguous
    let unit = NdArray::from_raw_bytes_checked(
        &[1, 3, 1],
        &[9999, 8, -777],
        0,
        DType::F64,
        &[0u8; 24],
        &g,
    )
    .unwrap();
    assert!(unit.flags().is_c_contiguous());
    assert!(unit.flags().is_f_contiguous());
    assert!(!unit.flags().has_zero_stride());

    // G-AR-05: offset=8 keeps ALIGNED=true but SIMD_ALIGNED_64=false
    let off8 = NdArray::from_raw_bytes_checked(&[2], &[8], 8, DType::F64, &[0u8; 24], &g).unwrap();
    assert!(off8.flags().is_aligned());
    assert!(!off8.flags().is_simd_aligned_64());
}

#[test]
fn g_ar_06_07_broadcast_n10_and_ascii_diag_n31() {
    let g = gov();
    // Trap N10: (1, 0) + (3, 1) -> (3, 0)
    assert_eq!(
        broadcast_shapes(&[1, 0], &[3, 1], "add").unwrap(),
        vec![3, 0]
    );
    let a = NdArray::zeros(&[1, 0], DType::F32, &g).unwrap();
    let b = a.broadcast_to(&[3, 0]).unwrap();
    assert_eq!(b.shape(), &[3, 0]);
    assert_eq!(b.numel().unwrap(), 0);

    // Non-empty broadcast marks read-only zero-stride
    let v = NdArray::from_i64_slice(&[1, 3], &[1, 2, 3], &g).unwrap();
    let bv = v.broadcast_to(&[2, 3]).unwrap();
    assert!(bv.flags().has_zero_stride());
    assert!(!bv.flags().is_writable());
    assert_eq!(
        bv.broadcast_to(&[2, 4]).unwrap_err().code(),
        ErrorCode::ArrayBroadcastMismatch
    );

    // Trap N31: exact caret diagnostic formatting
    let err = broadcast_shapes(&[64, 1, 512, 128], &[64, 16, 256, 128], "add").unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("[E0204]"));
    assert!(msg.contains("^^^ mismatch at axis 2 (512 != 256"));
}

#[test]
fn g_ar_08_to_14_slicing_and_advanced_indexing() {
    let g = gov();
    let arr = NdArray::from_i64_slice(&[6], &[0, 10, 20, 30, 40, 50], &g).unwrap();

    // Reverse slice [::-1] and [5:1:-2]
    let rev = arr
        .slice(&[SliceArg::Range {
            start: None,
            stop: None,
            step: -1,
        }])
        .unwrap();
    assert!(rev.flags().has_neg_stride());
    assert_eq!(read_i64s(&rev), vec![50, 40, 30, 20, 10, 0]);

    let sub = arr
        .slice(&[SliceArg::Range {
            start: Some(5),
            stop: Some(1),
            step: -2,
        }])
        .unwrap();
    assert_eq!(read_i64s(&sub), vec![50, 30]);

    // step = isize::MIN must not overflow
    let extreme = arr
        .slice(&[SliceArg::Range {
            start: None,
            stop: None,
            step: isize::MIN,
        }])
        .unwrap();
    assert_eq!(read_i64s(&extreme), vec![50]);

    // step = 0 rejected cleanly
    assert_eq!(
        arr.slice(&[SliceArg::Range {
            start: None,
            stop: None,
            step: 0,
        }])
        .unwrap_err()
        .code(),
        ErrorCode::ArrayZeroSliceStep
    );

    // Advanced integer indexing (subspace placement & negative wrap)
    let m = NdArray::from_i64_slice(&[2, 3, 2], &(0..12).collect::<Vec<i64>>(), &g).unwrap();
    let i0 = NdArray::from_i64_slice(&[2], &[0, -1], &g).unwrap();
    let i2 = NdArray::from_i64_slice(&[2], &[1, 0], &g).unwrap();
    // Non-adjacent axes [0, 2] push broadcast shape (2,) to axis 0 -> (2, 3)
    let picked = m.advanced_take(&[0, 2], &[&i0, &i2]).unwrap();
    assert_eq!(picked.shape(), &[2, 3]);
    assert_eq!(read_i64s(&picked), vec![1, 3, 5, 6, 8, 10]);

    // Boolean mask indexing + mismatch error
    let mask =
        NdArray::from_bool_slice(&[6], &[false, true, false, false, true, false], &g).unwrap();
    assert_eq!(read_i64s(&arr.boolean_index(&mask).unwrap()), vec![10, 40]);
    let bad_mask = NdArray::from_bool_slice(&[2], &[true, false], &g).unwrap();
    assert_eq!(
        arr.boolean_index(&bad_mask).unwrap_err().code(),
        ErrorCode::ArrayBooleanMaskShapeMismatch
    );
}

#[test]
fn g_ar_15_to_24_reshape_factories_and_manip() {
    let mem = gov();
    // Zero-copy reshape & -1 inference
    let arr3 = NdArray::from_i64_slice(&[2, 3, 4], &(0..24).collect::<Vec<i64>>(), &mem).unwrap();
    let reshaped = arr3.reshape(&[4, -1]).unwrap();
    assert_eq!(reshaped.shape(), &[4, 6]);
    assert!(arr3.raw_buffer().ptr_eq(reshaped.raw_buffer()));

    // Ambiguous (0, 6) -> (-1, 0)
    let empty_mat = NdArray::zeros(&[0, 6], DType::I64, &mem).unwrap();
    assert_eq!(
        empty_mat.reshape(&[-1, 0]).unwrap_err().code(),
        ErrorCode::ArrayAmbiguousReshape
    );

    // Linspace exact endpoint & arange
    let ls = NdArray::linspace(0.0, 1.0, 5, true, &mem).unwrap();
    assert_eq!(read_f64s(&ls).last().copied().unwrap(), 1.0);
    let ar = NdArray::arange(0.0, 2.0, 0.5, &mem).unwrap();
    assert_eq!(read_f64s(&ar), vec![0.0, 0.5, 1.0, 1.5]);

    // Eye, diag zero-copy, meshgrid
    let eye = NdArray::eye(3, 3, 0, DType::I64, &mem).unwrap();
    assert_eq!(read_i64s(&eye.diag(0).unwrap()), vec![1, 1, 1]);
    let gx = NdArray::from_i64_slice(&[2], &[10, 20], &mem).unwrap();
    let gy = NdArray::from_i64_slice(&[3], &[1, 2, 3], &mem).unwrap();
    let mg = NdArray::meshgrid(&[&gx, &gy], MeshIndexing::Xy).unwrap();
    assert_eq!(mg[0].shape(), &[3, 2]);
    assert_eq!(mg[1].shape(), &[3, 2]);

    // Transpose, swapaxes, concat, stack, split, array_split, flip, rot90
    let mat2 = NdArray::from_i64_slice(&[2, 3], &[1, 2, 3, 4, 5, 6], &mem).unwrap();
    assert_eq!(mat2.transpose().unwrap().shape(), &[3, 2]);
    assert_eq!(
        read_i64s(&mat2.rot90(1, (0, 1)).unwrap()),
        vec![3, 6, 2, 5, 1, 4]
    );
    let parts = mat2.split(3, 1).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(mat2.array_split(2, 1).unwrap()[0].shape(), &[2, 2]);
    let joined = NdArray::concatenate(&[&mat2, &mat2], Some(0)).unwrap();
    assert_eq!(joined.shape(), &[4, 3]);
    assert_eq!(
        NdArray::stack(&[&mat2, &mat2], 0).unwrap().shape(),
        &[2, 2, 3]
    );

    // Pad reflect on dim=1 (no divide by zero!), tile, repeat, roll, sliding window
    let one = NdArray::from_i64_slice(&[1], &[7], &mem).unwrap();
    assert_eq!(
        read_i64s(&one.pad(&[(2, 2)], PadMode::Reflect).unwrap()),
        vec![7; 5]
    );
    assert_eq!(read_i64s(&one.tile(&[3]).unwrap()), vec![7, 7, 7]);
    let r2 = NdArray::from_i64_slice(&[3], &[1, 2, 3], &mem).unwrap();
    assert_eq!(
        read_i64s(&r2.repeat(2, Some(0)).unwrap()),
        vec![1, 1, 2, 2, 3, 3]
    );
    assert_eq!(read_i64s(&r2.roll(-1, 0).unwrap()), vec![2, 3, 1]);
    let win = r2.sliding_window_view(2, 0).unwrap();
    assert_eq!(win.shape(), &[2, 2]);
    assert!(!win.flags().is_writable());
    assert_eq!(read_i64s(&win), vec![1, 2, 2, 3]);
    assert_eq!(
        r2.sliding_window_view(5, 0).unwrap_err().code(),
        ErrorCode::ArrayWindowTooLarge
    );
}

#[test]
fn g_ar_25_to_30_setops_bitwise_and_overlap() {
    let mem = gov();
    // G-AR-25..27: unique (-0.0 == +0.0, NaN grouped at end), isin, intersect1d
    let fs =
        NdArray::from_f64_slice(&[6], &[f64::NAN, -0.0, 2.0, 0.0, f64::NAN, 1.0], &mem).unwrap();
    let uniq = fs.unique(true, true, true).unwrap();
    let vals = read_f64s(&uniq.values);
    assert_eq!(vals.len(), 4);
    assert_eq!(vals[0], 0.0);
    assert_eq!(vals[1], 1.0);
    assert_eq!(vals[2], 2.0);
    assert!(vals[3].is_nan());
    assert_eq!(read_i64s(&uniq.return_counts.unwrap()), vec![2, 1, 1, 2]);

    let query = NdArray::from_f64_slice(&[2], &[2.0, 99.0], &mem).unwrap();
    assert_eq!(
        uniq.values
            .isin(&query)
            .unwrap()
            .to_logical_bytes()
            .unwrap(),
        vec![0, 0, 1, 0]
    );
    assert_eq!(read_f64s(&fs.intersect1d(&query).unwrap()), vec![2.0]);

    // G-AR-28..29: packbits/unpackbits + deterministic shift >= bit_width
    let bits = NdArray::from_bool_slice(&[5], &[true, false, true, false, true], &mem).unwrap();
    let packed = bits.packbits(Some(0), BitOrder::Big).unwrap();
    assert_eq!(packed.to_logical_bytes().unwrap(), vec![0b1010_1000]);
    let unpacked = packed.unpackbits(Some(0), Some(5), BitOrder::Big).unwrap();
    assert_eq!(unpacked.to_logical_bytes().unwrap(), vec![1, 0, 1, 0, 1]);
    let sh = NdArray::from_i64_slice(&[2], &[-5, 5], &mem).unwrap();
    assert_eq!(read_i64s(&sh.shl(64).unwrap()), vec![0, 0]);
    assert_eq!(read_i64s(&sh.shr(64).unwrap()), vec![-1, 0]);

    // G-AR-30: Overlap L1/L2
    let base = NdArray::from_i64_slice(&[6], &[0, 1, 2, 3, 4, 5], &mem).unwrap();
    let left = base
        .slice(&[SliceArg::Range {
            start: Some(0),
            stop: Some(3),
            step: 1,
        }])
        .unwrap();
    let right = base
        .slice(&[SliceArg::Range {
            start: Some(3),
            stop: Some(6),
            step: 1,
        }])
        .unwrap();
    let mid = base
        .slice(&[SliceArg::Range {
            start: Some(1),
            stop: Some(5),
            step: 1,
        }])
        .unwrap();
    assert_eq!(check_overlap_l1_l2(&left, &right), OverlapStatus::Disjoint);
    assert_eq!(
        check_overlap_l1_l2(&left, &left),
        OverlapStatus::ExactIdentical
    );
    assert_eq!(
        check_overlap_l1_l2(&left, &mid),
        OverlapStatus::MaybeOverlap
    );
}

#[test]
fn g_ar_31_32_struct_field_view_and_strings() {
    let mem = gov();
    // G-AR-31: Structured field zero-copy view + endian cast
    let layout = StructLayout::from_fields(
        vec![
            (String::from("id"), DType::U8),
            (String::from("score"), DType::F64),
        ],
        false,
    )
    .unwrap();
    let mut rec = Vec::new();
    for (id, sc) in [(1u8, 2.5_f64), (2u8, 7.5_f64)] {
        rec.push(id);
        rec.extend_from_slice(&[0u8; 7]);
        rec.extend_from_slice(&sc.to_ne_bytes());
    }
    let records =
        NdArray::from_raw_bytes_checked(&[2], &[16], 0, DType::structured(layout), &rec, &mem)
            .unwrap();
    let scores = records.field("score").unwrap();
    assert!(!scores.flags().is_c_contiguous());
    assert_eq!(read_f64s(&scores), vec![2.5, 7.5]);
    let be = scores.as_endian(ByteOrder::Big).unwrap();
    let rt = be
        .astype(&DType::F64, CastingKind::Equiv, OverflowPolicy::Wrap)
        .unwrap();
    assert_eq!(read_f64s(&rt), vec![2.5, 7.5]);

    // G-AR-32: StringArena COW + compact + Thai UTF-8 + emoji
    let texts = NdArray::from_str_slice(
        &[3],
        &[
            Some("สวัส"),
            Some("ข้อความยาวภาษาไทยสำหรับทดสอบอารีน่า 🚀"),
            None,
        ],
        &mem,
    )
    .unwrap();
    let sliced = texts
        .slice(&[SliceArg::Range {
            start: Some(0),
            stop: Some(1),
            step: 1,
        }])
        .unwrap();
    let compacted = sliced.compact_strings().unwrap();
    assert_eq!(
        compacted.to_strings().unwrap(),
        vec![Some(String::from("สวัส"))]
    );
    assert_eq!(compacted.string_arena().unwrap().used_bytes(), 0);
}

#[test]
fn g_ar_regression_nested_bool_struct_and_remaining_manip_ops() {
    let mem = gov();
    // Nested Bool validation inside Structured records.
    let bool_struct = DType::structured(
        StructLayout::from_fields(
            vec![
                (String::from("flag"), DType::BOOL),
                (String::from("x"), DType::U8),
            ],
            true,
        )
        .unwrap(),
    );
    assert_eq!(
        NdArray::from_raw_bytes_checked(&[1], &[2], 0, bool_struct, &[0x02, 0x05], &mem)
            .unwrap_err()
            .code(),
        ErrorCode::DTypeInvalidBoolByte
    );

    // Empty flip regression (caught by property_torture on shape [3, 0, 2]).
    let empty3 = NdArray::zeros(&[3, 0, 2], DType::I64, &mem).unwrap();
    let flipped_empty = empty3.flip(0).unwrap();
    flipped_empty.validate_invariants().unwrap();
    assert_eq!(flipped_empty.shape(), &[3, 0, 2]);

    // swapaxes, moveaxis, hstack, vstack, dstack, pad(Constant/Edge/Wrap).
    let base = NdArray::from_i64_slice(&[2, 2, 1], &[1, 2, 3, 4], &mem).unwrap();
    assert_eq!(base.swapaxes(0, 2).unwrap().shape(), &[1, 2, 2]);
    assert_eq!(base.moveaxis(0, -1).unwrap().shape(), &[2, 1, 2]);
    let row = NdArray::from_i64_slice(&[2], &[10, 20], &mem).unwrap();
    assert_eq!(NdArray::hstack(&[&row, &row]).unwrap().shape(), &[4]);
    assert_eq!(NdArray::vstack(&[&row, &row]).unwrap().shape(), &[2, 2]);
    assert_eq!(NdArray::dstack(&[&row, &row]).unwrap().shape(), &[1, 2, 2]);

    let vec3 = NdArray::from_i64_slice(&[3], &[1, 2, 3], &mem).unwrap();
    assert_eq!(
        read_i64s(
            &vec3
                .pad(&[(1, 1)], PadMode::Constant(ScalarValue::Int(9)))
                .unwrap()
        ),
        vec![9, 1, 2, 3, 9]
    );
    assert_eq!(
        read_i64s(&vec3.pad(&[(1, 2)], PadMode::Edge).unwrap()),
        vec![1, 1, 2, 3, 3, 3]
    );
    assert_eq!(
        read_i64s(&vec3.pad(&[(2, 2)], PadMode::Wrap).unwrap()),
        vec![2, 3, 1, 2, 3, 1, 2]
    );

    // Generic `from_slice<T: ScalarElement>`, `t()` shorthand, `(0,) -> (3, 0)` broadcast,
    // contiguous `advanced_take`, and `unique` index/inverse reconstruction.
    let fs_gen = NdArray::from_slice(&[2, 2], &[1.0_f32, 2.0, 3.0, 4.0], &mem).unwrap();
    assert_eq!(fs_gen.t().unwrap().shape(), &[2, 2]);
    let u8_gen = NdArray::from_slice(&[3], &[7u8, 8, 9], &mem).unwrap();
    assert_eq!(u8_gen.to_logical_bytes().unwrap(), vec![7, 8, 9]);
    let empty_1d = NdArray::zeros(&[0], DType::F32, &mem).unwrap();
    assert_eq!(empty_1d.broadcast_to(&[3, 0]).unwrap().shape(), &[3, 0]);
    assert_eq!(
        empty_1d.broadcast_to(&[3]).unwrap_err().code(),
        ErrorCode::ArrayBroadcastMismatch
    );
    let src3 = NdArray::from_i64_slice(&[2, 3, 2], &(0..12).collect::<Vec<i64>>(), &mem).unwrap();
    let idx_a = NdArray::from_i64_slice(&[2], &[0, 2], &mem).unwrap();
    let idx_b = NdArray::from_i64_slice(&[2], &[1, 0], &mem).unwrap();
    // Contiguous axes [1, 2] keep broadcast shape (2,) in place -> (2, 2).
    let adj = src3.advanced_take(&[1, 2], &[&idx_a, &idx_b]).unwrap();
    assert_eq!(adj.shape(), &[2, 2]);
    assert_eq!(read_i64s(&adj), vec![1, 4, 7, 10]);

    let raw_vals = NdArray::from_i64_slice(&[5], &[30, 10, 30, 20, 10], &mem).unwrap();
    let ures = raw_vals.unique(true, true, true).unwrap();
    let uvals = read_i64s(&ures.values);
    let uidx = read_i64s(&ures.return_index.unwrap());
    let uinv = read_i64s(&ures.return_inverse.unwrap());
    assert_eq!(uvals, vec![10, 20, 30]);
    assert_eq!(uidx, vec![1, 3, 0]);
    let rebuilt: Vec<i64> = uinv
        .iter()
        .map(|&p| uvals[usize::try_from(p).unwrap()])
        .collect();
    assert_eq!(rebuilt, vec![30, 10, 30, 20, 10]);

    // Empty and 0-D StringUtf8 arrays.
    let s_empty = NdArray::from_str_slice(&[0], &[], &mem).unwrap();
    assert_eq!(s_empty.to_strings().unwrap(), Vec::<Option<String>>::new());
    let s_scalar = NdArray::from_str_slice(&[], &[Some("ไท")], &mem).unwrap();
    assert_eq!(
        s_scalar.to_strings().unwrap(),
        vec![Some(String::from("ไท"))]
    );
}

#[test]
fn def_f2_string_and_cast_regressions() {
    use bopix_array::{DiophantineOracle, assign_inplace_strict, assign_with_overlap_guard};
    use bopix_dtype::ScalarKind;

    let mem = gov();

    // DEF-F2-001: Cross-arena StringUtf8 assign (long Thai UTF-8, inline, and None).
    let mut dst_str = NdArray::from_str_slice(
        &[3],
        &[
            Some("dddddddddddddddddddddddddddddddddd"),
            Some("เก่า"),
            Some("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"),
        ],
        &mem,
    )
    .unwrap();
    let src_str = NdArray::from_str_slice(
        &[3],
        &[
            Some("ข้อความยาวภาษาไทยสำหรับทดสอบข้ามแอรีน่า 🚀"),
            Some("สวัส"),
            None,
        ],
        &mem,
    )
    .unwrap();
    let oracle = DiophantineOracle::default_oracle();
    let strict_err = assign_inplace_strict(&mut dst_str, &src_str, &oracle).unwrap_err();
    assert_eq!(strict_err.code(), ErrorCode::ArrayUnsupportedDTypeForOp);
    assign_with_overlap_guard(&mut dst_str, &src_str, &oracle).unwrap();
    assert_eq!(
        dst_str.to_strings().unwrap(),
        vec![
            Some(String::from("ข้อความยาวภาษาไทยสำหรับทดสอบข้ามแอรีน่า 🚀")),
            Some(String::from("สวัส")),
            None,
        ]
    );

    // DEF-F2-002: 1-D diag re-interns StringUtf8 into out's arena.
    let s1d = NdArray::from_str_slice(
        &[3],
        &[Some("ข้อความยาวภาษาไทยสำหรับทดสอบอารีน่า"), None, Some("ok")],
        &mem,
    )
    .unwrap();
    let mat = s1d.diag(0).unwrap();
    assert_eq!(mat.shape(), &[3, 3]);
    let decoded = mat.to_strings().unwrap();
    assert_eq!(
        decoded[0],
        Some(String::from("ข้อความยาวภาษาไทยสำหรับทดสอบอารีน่า"))
    );
    assert_eq!(decoded[4], None);
    assert_eq!(decoded[8], Some(String::from("ok")));
    assert_eq!(decoded[1], Some(String::new()));
    let shifted = s1d.diag(1).unwrap();
    assert_eq!(shifted.shape(), &[4, 4]);
    assert_eq!(
        shifted.to_strings().unwrap()[1],
        Some(String::from("ข้อความยาวภาษาไทยสำหรับทดสอบอารีน่า"))
    );

    // DEF-F2-003: astype rejects IntervalF64/DD128 -> F64 (incl. empty), allows same-dtype copy.
    for kind in [ScalarKind::IntervalF64, ScalarKind::DoubleDouble128] {
        let mut raw = Vec::new();
        raw.extend_from_slice(&2.0_f64.to_ne_bytes());
        raw.extend_from_slice(&3.0_f64.to_ne_bytes());
        let dt = DType::scalar_native(kind);
        let arr = NdArray::from_raw_bytes_checked(&[1], &[16], 0, dt.clone(), &raw, &mem).unwrap();
        let err = arr
            .astype(&DType::F64, CastingKind::Unsafe, OverflowPolicy::Wrap)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ArrayUnsupportedDTypeForOp);
        let same = arr
            .astype(&dt, CastingKind::NoCast, OverflowPolicy::Wrap)
            .unwrap();
        assert_eq!(same.to_logical_bytes().unwrap(), raw);

        let empty_v = NdArray::zeros(&[0], dt, &mem).unwrap();
        let empty_err = empty_v
            .astype(&DType::F64, CastingKind::Unsafe, OverflowPolicy::Wrap)
            .unwrap_err();
        assert_eq!(empty_err.code(), ErrorCode::ArrayUnsupportedDTypeForOp);
    }
}

#[test]
fn def_f2_layout_and_mem_regressions() {
    use bopix_error::ArrayError;
    use bopix_mem::SharedBuffer;

    let mem = gov();

    // DEF-F2-004: numel overflow before zero axis must return Err(InvalidShape) identically.
    let overflow_empty = NdArray::from_parts(
        SharedBuffer::empty(),
        0,
        &[usize::MAX, 2, 0],
        &[1, 1, 1],
        DType::U8,
        true,
        None,
        Arc::clone(&mem),
    );
    assert!(matches!(
        overflow_empty,
        Err(ArrayError::InvalidShape { .. })
    ));
    let zero_first = NdArray::from_parts(
        SharedBuffer::empty(),
        0,
        &[0, usize::MAX, 2],
        &[1, 1, 1],
        DType::U8,
        true,
        None,
        Arc::clone(&mem),
    )
    .unwrap();
    zero_first.validate_invariants().unwrap();
    assert_eq!(zero_first.numel().unwrap(), 0);

    // DEF-F2-005: Checked/governed sizing on stride=0 views in from_raw_bytes_checked & to_logical_bytes.
    let struct_f64 = DType::structured(
        StructLayout::from_fields(vec![(String::from("x"), DType::F64)], true).unwrap(),
    );
    let err_struct =
        NdArray::from_raw_bytes_checked(&[usize::MAX / 4], &[0], 0, struct_f64, &[0u8; 8], &mem)
            .unwrap_err();
    assert_eq!(err_struct.code(), ErrorCode::MemSizeOverflow);
    let err_str = NdArray::from_raw_bytes_checked(
        &[usize::MAX / 4],
        &[0],
        0,
        DType::StringUtf8,
        &[0u8; 16],
        &mem,
    )
    .unwrap_err();
    assert_eq!(err_str.code(), ErrorCode::MemSizeOverflow);
    let bcast_huge = NdArray::zeros(&[1], DType::F64, &mem)
        .unwrap()
        .broadcast_to(&[usize::MAX / 4])
        .unwrap();
    let err_log = bcast_huge.to_logical_bytes().unwrap_err();
    assert_eq!(err_log.code(), ErrorCode::MemSizeOverflow);
}

#[test]
fn def_f2_endian_frozen_range_slice_hstack_regressions() {
    use bopix_dtype::ScalarKind;
    use bopix_error::ArrayError;

    let mem = gov();

    // DEF-F2-009: as_endian recursively swaps Structured fields (both directions and mixed).
    let mixed_layout = StructLayout::from_fields(
        vec![
            (String::from("tag"), DType::U8),
            (
                String::from("le_val"),
                DType::scalar_with_order(ScalarKind::Float64, ByteOrder::Little),
            ),
            (
                String::from("be_val"),
                DType::scalar_with_order(ScalarKind::Float64, ByteOrder::Big),
            ),
        ],
        false,
    )
    .unwrap();
    let mut mixed_bytes = Vec::new();
    mixed_bytes.push(7u8);
    mixed_bytes.extend_from_slice(&[0u8; 7]);
    mixed_bytes.extend_from_slice(&12.5_f64.to_le_bytes());
    mixed_bytes.extend_from_slice(&(-3.25_f64).to_be_bytes());
    let mixed = NdArray::from_raw_bytes_checked(
        &[1],
        &[24],
        0,
        DType::structured(mixed_layout),
        &mixed_bytes,
        &mem,
    )
    .unwrap();
    let all_be = mixed.as_endian(ByteOrder::Big).unwrap();
    let all_be_raw = all_be.to_logical_bytes().unwrap();
    assert_eq!(
        f64::from_be_bytes(all_be_raw[8..16].try_into().unwrap()),
        12.5
    );
    assert_eq!(
        f64::from_be_bytes(all_be_raw[16..24].try_into().unwrap()),
        -3.25
    );
    let back_le = all_be.as_endian(ByteOrder::Little).unwrap();
    let back_le_raw = back_le.to_logical_bytes().unwrap();
    assert_eq!(
        f64::from_le_bytes(back_le_raw[8..16].try_into().unwrap()),
        12.5
    );
    assert_eq!(
        f64::from_le_bytes(back_le_raw[16..24].try_into().unwrap()),
        -3.25
    );

    // DEF-F2-011: set_element_bytes rejects freeze_readonly() with E0106.
    let mut frozen = NdArray::from_i64_slice(&[2], &[1, 2], &mem).unwrap();
    frozen.raw_buffer().freeze_readonly();
    let err_frozen = frozen
        .set_element_bytes(&[0], &9i64.to_ne_bytes())
        .unwrap_err();
    assert_eq!(err_frozen.code(), ErrorCode::MemBufferExported);

    // DEF-F2-012: arange rejects overflowed spans (not silently empty).
    for (start, stop, step) in [
        (0.0, 1.0, 1e-308),
        (0.0, 2.0, 1e-308),
        (-1e308, 1e308, 1e308),
    ] {
        assert!(matches!(
            NdArray::arange(start, stop, step, &mem),
            Err(ArrayError::InvalidRangeParams { .. })
        ));
    }
    assert_eq!(
        NdArray::arange(5.0, 1.0, 1.0, &mem)
            .unwrap()
            .numel()
            .unwrap(),
        0
    );

    // DEF-F2-014: isize::MIN step on i64 produces explicit size-1 stride 0.
    let i64_arr = NdArray::from_i64_slice(&[4], &[10, 20, 30, 40], &mem).unwrap();
    let extreme = i64_arr
        .slice(&[SliceArg::Range {
            start: None,
            stop: None,
            step: isize::MIN,
        }])
        .unwrap();
    assert_eq!(extreme.shape(), &[1]);
    assert_eq!(extreme.strides(), &[0]);
    assert_eq!(read_i64s(&extreme), vec![40]);

    // DEF-F2-015: hstack promotes 0-D scalars to 1-D and concatenates on axis 0.
    let s1 = NdArray::scalar(ScalarValue::Int(11), DType::I64, &mem).unwrap();
    let s2 = NdArray::scalar(ScalarValue::Int(22), DType::I64, &mem).unwrap();
    let hs = NdArray::hstack(&[&s1, &s2]).unwrap();
    assert_eq!(hs.shape(), &[2]);
    assert_eq!(read_i64s(&hs), vec![11, 22]);
    let v1d = NdArray::from_i64_slice(&[2], &[33, 44], &mem).unwrap();
    let mixed_hs = NdArray::hstack(&[&s1, &v1d]).unwrap();
    assert_eq!(mixed_hs.shape(), &[3]);
    assert_eq!(read_i64s(&mixed_hs), vec![11, 33, 44]);
}

#[test]
fn b1_export_contig_leases_and_governed_arange() {
    let mem = gov();
    let mut arr = NdArray::from_i64_slice(&[2, 3], &[1, 2, 3, 4, 5, 6], &mem).unwrap();

    // Contiguous read/write byte borrows expose exact initialized range.
    {
        let (ro, range) = arr.try_as_contig_bytes().unwrap().unwrap();
        assert_eq!(range, 0..48);
        assert_eq!(
            i64::from_ne_bytes(ro[range.start..range.start + 8].try_into().unwrap()),
            1
        );
    }
    {
        let (mut rw, range) = arr.try_as_contig_bytes_mut().unwrap().unwrap();
        rw[range.start..range.start + 8].copy_from_slice(&42_i64.to_ne_bytes());
    }
    assert_eq!(read_i64s(&arr)[0], 42);

    // Non-contiguous transposed view yields Ok(None) for both contiguous accessors.
    let mut tr = arr.transpose().unwrap();
    assert!(tr.try_as_contig_bytes().unwrap().is_none());
    assert!(tr.try_as_contig_bytes_mut().unwrap().is_none());
    drop(tr);

    // Exclusive writable export lease blocks reads, writes, and duplicate exports until drop.
    let lease = arr.begin_export_rw().unwrap();
    assert!(lease.is_writable());
    assert_eq!(
        arr.try_as_contig_bytes().err().unwrap().code(),
        ErrorCode::MemBufferExported
    );
    assert_eq!(
        arr.try_as_contig_bytes_mut().err().unwrap().code(),
        ErrorCode::MemBufferExported
    );
    assert_eq!(
        arr.begin_export_rw().err().unwrap().code(),
        ErrorCode::MemBufferExported
    );
    drop(lease);
    assert_eq!(read_i64s(&arr)[0], 42);

    // Read-only view rejects writable export and contig_bytes_mut with ArrayReadOnlyView.
    let mut ro_view = arr
        .view_with_layout(0, arr.shape(), arr.strides(), false)
        .unwrap();
    assert!(ro_view.try_as_contig_bytes().unwrap().is_some());
    assert_eq!(
        ro_view.try_as_contig_bytes_mut().err().unwrap().code(),
        ErrorCode::ArrayReadOnlyView
    );
    assert_eq!(
        ro_view.begin_export_rw().err().unwrap().code(),
        ErrorCode::ArrayReadOnlyView
    );

    // Frozen buffer rejects begin_export_rw and try_as_contig_bytes_mut with MemBufferExported.
    arr.raw_buffer().freeze_readonly();
    assert_eq!(
        arr.begin_export_rw().err().unwrap().code(),
        ErrorCode::MemBufferExported
    );
    assert_eq!(
        arr.try_as_contig_bytes_mut().err().unwrap().code(),
        ErrorCode::MemBufferExported
    );

    // arange enforces tight MemoryGovernor ceiling directly (E0105) without double reservation.
    let tight = Arc::new(MemoryGovernor::new(64));
    assert_eq!(
        NdArray::arange(0.0, 16.0, 1.0, &tight).unwrap_err().code(),
        ErrorCode::MemBudgetExceeded
    );
    let ok = NdArray::arange(0.0, 4.0, 1.0, &tight).unwrap();
    let (ok_bytes, ok_range) = ok.try_as_contig_bytes().unwrap().unwrap();
    let ok_vals: Vec<f64> = ok_bytes[ok_range]
        .chunks_exact(8)
        .map(|chunk| f64::from_ne_bytes(chunk.try_into().unwrap()))
        .collect();
    assert_eq!(ok_vals, vec![0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn b1_concat_matching_dtype_and_boost_parity() {
    let mem = gov();

    // Matching-dtype concatenate (axis Some and None, including strided transpose view).
    let lhs = NdArray::from_i64_slice(&[2, 2], &[1, 2, 3, 4], &mem).unwrap();
    let rhs = NdArray::from_i64_slice(&[2, 2], &[5, 6, 7, 8], &mem).unwrap();
    let rhs_t = rhs.transpose().unwrap();
    assert_eq!(
        read_i64s(&NdArray::concatenate(&[&lhs, &rhs], Some(0)).unwrap()),
        vec![1, 2, 3, 4, 5, 6, 7, 8]
    );
    assert_eq!(
        read_i64s(&NdArray::concatenate(&[&lhs, &rhs_t], Some(1)).unwrap()),
        vec![1, 2, 5, 7, 3, 4, 6, 8]
    );
    assert_eq!(
        read_i64s(&NdArray::concatenate(&[&lhs, &rhs_t], None).unwrap()),
        vec![1, 2, 3, 4, 5, 7, 6, 8]
    );

    // Matching StringUtf8 concatenate and mixed numeric promotion.
    let s1 = NdArray::from_str_slice(&[2], &[Some("alpha"), None], &mem).unwrap();
    let s2 = NdArray::from_str_slice(&[1], &[Some("ไทย")], &mem).unwrap();
    assert_eq!(
        NdArray::concatenate(&[&s1, &s2], Some(0))
            .unwrap()
            .to_strings()
            .unwrap(),
        vec![Some(String::from("alpha")), None, Some(String::from("ไทย"))]
    );
    let flt = NdArray::from_f64_slice(&[2], &[0.5, 1.5], &mem).unwrap();
    let int_arr = NdArray::from_i64_slice(&[2], &[2, 3], &mem).unwrap();
    let promoted = NdArray::concatenate(&[&int_arr, &flt], Some(0)).unwrap();
    assert_eq!(*promoted.dtype(), DType::F64);
    assert_eq!(read_f64s(&promoted), vec![2.0, 3.0, 0.5, 1.5]);

    // Eye & 1-D diag single-lease paths + uniform structured as_endian fast path.
    let eye = NdArray::eye(3, 3, 1, DType::I64, &mem).unwrap();
    assert_eq!(read_i64s(&eye), vec![0, 1, 0, 0, 0, 1, 0, 0, 0]);
    let diag_src = NdArray::from_i64_slice(&[2], &[10, 20], &mem).unwrap();
    let dm = diag_src.diag(-1).unwrap();
    assert_eq!(dm.shape(), &[3, 3]);
    assert_eq!(read_i64s(&dm), vec![0, 0, 0, 10, 0, 0, 0, 20, 0]);
    let u_layout = StructLayout::from_fields(
        vec![
            (String::from("x"), DType::F64),
            (String::from("y"), DType::I64),
        ],
        false,
    )
    .unwrap();
    let mut rec = Vec::new();
    rec.extend_from_slice(&3.5_f64.to_le_bytes());
    rec.extend_from_slice(&9_i64.to_le_bytes());
    let st =
        NdArray::from_raw_bytes_checked(&[1], &[16], 0, DType::structured(u_layout), &rec, &mem)
            .unwrap();
    let st_be = st
        .as_endian(ByteOrder::Big)
        .unwrap()
        .to_logical_bytes()
        .unwrap();
    assert_eq!(f64::from_be_bytes(st_be[0..8].try_into().unwrap()), 3.5);
    assert_eq!(i64::from_be_bytes(st_be[8..16].try_into().unwrap()), 9);

    // boolean_index on flipped 2-D matrix and empty trailing dim preserves mask count.
    let mat = NdArray::from_i64_slice(&[2, 2], &[1, 2, 3, 4], &mem)
        .unwrap()
        .flip(0)
        .unwrap()
        .flip(1)
        .unwrap();
    let m1 = NdArray::from_bool_slice(&[2], &[true, false], &mem).unwrap();
    assert_eq!(read_i64s(&mat.boolean_index(&m1).unwrap()), vec![4, 3]);
    let empty_trail = NdArray::zeros(&[2, 0], DType::I64, &mem).unwrap();
    assert_eq!(empty_trail.boolean_index(&m1).unwrap().shape(), &[1, 0]);

    // setops string intersection & isin via unique_with_keys.
    let sa = NdArray::from_str_slice(&[3], &[Some("b"), Some("a"), None], &mem).unwrap();
    let sb = NdArray::from_str_slice(&[2], &[Some("a"), Some("c")], &mem).unwrap();
    assert_eq!(
        sa.intersect1d(&sb).unwrap().to_strings().unwrap(),
        vec![Some(String::from("a"))]
    );
    assert_eq!(
        sa.isin(&sb).unwrap().to_logical_bytes().unwrap(),
        vec![0, 1, 0]
    );
}
