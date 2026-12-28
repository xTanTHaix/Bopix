//! Golden tests `G-IT-01`..`G-IT-31` covering `bopix-iter` Phase 2 contracts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::assert_is_empty,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::assign_op_pattern,
    clippy::useless_vec
)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bopix_array::{DiophantineOracle, NdArray, PadMode, SliceArg, broadcast_shapes};
use bopix_dtype::{ByteOrder, DType, ScalarKind, ScalarValue};
use bopix_error::{ErrorCode, IterError};
use bopix_iter::{
    BinaryKernel, CoalescedPlan, InnerDispatch, RefBinary, RefReduce, RefUnary, StencilRegion,
    UnaryKernel, conv_nd_ref_f64, for_each_stencil_site, ieee_div_f64, ieee_mul_f64, ieee_sub_f64,
    matmul_ref_dd128, matmul_ref_f64, partition_halo_domain, resolve_halo_index, ufunc_accumulate,
    ufunc_at, ufunc_at_bool, ufunc_binary, ufunc_outer, ufunc_reduce, ufunc_reduceat, ufunc_unary,
};
use bopix_mem::MemoryGovernor;
use bopix_verified::{DD128, IntervalF64};

fn gov() -> Arc<MemoryGovernor> {
    Arc::new(MemoryGovernor::unlimited())
}

fn oracle() -> DiophantineOracle {
    DiophantineOracle::default_oracle()
}

fn read_f64s(arr: &NdArray) -> Vec<f64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|chunk| f64::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn read_f32s(arr: &NdArray) -> Vec<f32> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn raw_f32(
    shape: &[usize],
    strides: &[isize],
    offset: usize,
    len: usize,
    g: &Arc<MemoryGovernor>,
) -> NdArray {
    NdArray::from_raw_bytes_checked(shape, strides, offset, DType::F32, &vec![0u8; len], g).unwrap()
}

#[test]
fn g_it_01_02_03_04_coalesce_positive_negative_mixed_multi_operand() {
    let g = gov();

    // G-IT-01: positive contiguous (4,5) stride (20,4) f32 -> single axis (20,) stride (4,).
    let a = raw_f32(&[4, 5], &[20, 4], 0, 80, &g);
    let plan = CoalescedPlan::build(&[&a], false, None).unwrap();
    assert_eq!(plan.shape, vec![20]);
    assert_eq!(plan.strides_per_op[0], vec![4]);
    assert_eq!(plan.dispatch, InnerDispatch::ContiguousFastPath);
    assert_eq!(plan.total_numel, 20);

    // G-IT-02: negative contiguous (4,5) stride (-20,-4) -> single axis stride (-4,) L1.
    let b = raw_f32(&[4, 5], &[-20, -4], 76, 80, &g);
    let plan = CoalescedPlan::build(&[&b], false, None).unwrap();
    assert_eq!(plan.shape, vec![20]);
    assert_eq!(plan.strides_per_op[0], vec![-4]);
    assert!(matches!(
        plan.dispatch,
        InnerDispatch::L1BufferedGatherScatter { .. }
    ));

    // G-IT-03: mixed signs (4,5) stride (-20,4) must NOT coalesce.
    let c = raw_f32(&[4, 5], &[-20, 4], 60, 80, &g);
    let plan = CoalescedPlan::build(&[&c], false, None).unwrap();
    assert_eq!(plan.shape.len(), 2);
    assert_eq!(plan.shape, vec![4, 5]);

    // G-IT-04: multi-operand where A is C-contiguous and B is transposed must NOT coalesce.
    let a = raw_f32(&[4, 5], &[20, 4], 0, 80, &g);
    let b = raw_f32(&[4, 5], &[4, 16], 0, 80, &g);
    let plan = CoalescedPlan::build(&[&a, &b], false, None).unwrap();
    assert_eq!(plan.shape, vec![4, 5]);
    assert!(matches!(
        plan.dispatch,
        InnerDispatch::L1BufferedGatherScatter { .. }
    ));
}

#[test]
fn g_it_05_broadcast_splat_and_tile_validation() {
    let g = gov();
    let lhs = raw_f32(&[3, 4], &[16, 4], 0, 48, &g);
    let rhs = raw_f32(&[3, 4], &[0, 0], 0, 4, &g);
    let out = raw_f32(&[3, 4], &[16, 4], 0, 48, &g);
    let plan = CoalescedPlan::build(&[&lhs, &rhs, &out], true, None).unwrap();
    assert_eq!(plan.shape, vec![12]);
    assert_eq!(plan.strides_per_op[0], vec![4]);
    assert_eq!(plan.strides_per_op[1], vec![0]);
    assert_eq!(plan.strides_per_op[2], vec![4]);
    assert_eq!(plan.dispatch, InnerDispatch::BroadcastSplat);

    assert_eq!(CoalescedPlan::default_tile_elems(&[4]), 1024);
    assert_eq!(CoalescedPlan::default_tile_elems(&[8]), 1024);
    assert_eq!(CoalescedPlan::default_tile_elems(&[16]), 1024);
    assert_eq!(CoalescedPlan::default_tile_elems(&[64]), 512);
    // DEF-F3-008: combined operand bytes stay within L1_TILE_BYTES (32 KiB).
    assert_eq!(CoalescedPlan::default_tile_elems(&[16, 16, 16]), 682);
    assert!(CoalescedPlan::default_tile_elems(&[16, 16, 16]) * 48 <= bopix_iter::L1_TILE_BYTES);
    assert_eq!(CoalescedPlan::default_tile_elems(&[1024]), 32);
    assert!(CoalescedPlan::default_tile_elems(&[1024]) * 1024 <= bopix_iter::L1_TILE_BYTES);

    let err = CoalescedPlan::build(&[&lhs], false, Some(0)).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterInvalidTileSize);
    let err = CoalescedPlan::build(&[&lhs], false, Some(2048)).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterInvalidTileSize);
    let iv_dtype = DType::scalar_native(ScalarKind::IntervalF64);
    let iv_a = NdArray::zeros(&[4], iv_dtype.clone(), &g).unwrap();
    let iv_b = NdArray::zeros(&[4], iv_dtype.clone(), &g).unwrap();
    let iv_out = NdArray::zeros(&[4], iv_dtype, &g).unwrap();
    let err = CoalescedPlan::build(&[&iv_a, &iv_b, &iv_out], true, Some(1024)).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterInvalidTileSize);
}

struct CountingUnary {
    inner: RefUnary,
    calls: AtomicUsize,
}

impl UnaryKernel for CountingUnary {
    fn op_name(&self) -> &'static str {
        self.inner.op_name()
    }

    fn supports(&self, dtype: &DType) -> bool {
        self.inner.supports(dtype)
    }

    fn apply_contig(
        &self,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
        dtype: &DType,
    ) -> Result<(), IterError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.apply_contig(src, dst, len, dtype)
    }
}

#[test]
fn g_it_06_07_empty_and_scalar_dispatch() {
    let g = gov();
    // G-IT-06: empty arrays select Empty and never invoke the kernel.
    let a = NdArray::zeros(&[0, 5], DType::F32, &g).unwrap();
    let b = NdArray::zeros(&[3, 0], DType::F32, &g).unwrap();
    let pa = CoalescedPlan::build(&[&a], false, None).unwrap();
    let pb = CoalescedPlan::build(&[&b], false, None).unwrap();
    assert_eq!(pa.dispatch, InnerDispatch::Empty);
    assert_eq!(pa.total_numel, 0);
    assert_eq!(pb.dispatch, InnerDispatch::Empty);
    assert_eq!(pb.total_numel, 0);

    let counter = CountingUnary {
        inner: RefUnary::Neg,
        calls: AtomicUsize::new(0),
    };
    let res = ufunc_unary(&counter, &a, None, &oracle()).unwrap();
    assert_eq!(res.shape(), &[0, 5]);
    assert_eq!(counter.calls.load(Ordering::SeqCst), 0);

    // G-IT-07: 0-D scalar dispatch.
    let x = NdArray::scalar(ScalarValue::Float(2.5), DType::F64, &g).unwrap();
    let plan = CoalescedPlan::build(&[&x], false, None).unwrap();
    assert_eq!(plan.dispatch, InnerDispatch::Scalar);
    assert_eq!(plan.total_numel, 1);
    assert!(plan.shape.is_empty());
    let y = ufunc_unary(&RefUnary::Neg, &x, None, &oracle()).unwrap();
    assert!(y.shape().is_empty());
    assert_eq!(read_f64s(&y), vec![-2.5]);
}

#[test]
fn g_it_08_big_endian_swap_path() {
    let g = gov();
    let le = NdArray::from_slice(&[2, 3], &[1.0f32, -2.0, 3.5, 0.0, 4.0, -5.5], &g).unwrap();
    let be = le.as_endian(ByteOrder::Big).unwrap();
    assert!(be.dtype().needs_endian_swap());
    let plan = CoalescedPlan::build(&[&be], false, None).unwrap();
    assert!(matches!(
        plan.dispatch,
        InnerDispatch::L1BufferedGatherScatter { .. }
    ));

    let y_be = ufunc_unary(&RefUnary::Abs, &be, None, &oracle()).unwrap();
    let y_le = ufunc_unary(&RefUnary::Abs, &le, None, &oracle()).unwrap();
    assert_eq!(y_be.shape(), &[2, 3]);
    assert_eq!(
        y_be.to_logical_bytes().unwrap(),
        y_le.to_logical_bytes().unwrap()
    );
    assert_eq!(read_f32s(&y_be), vec![1.0, 2.0, 3.5, 0.0, 4.0, 5.5]);
}

#[test]
fn g_it_09_10_11_12_binary_ufunc_edge_cases() {
    let g = gov();
    // G-IT-09 (N10): (1,0) + (3,1) -> shape (3,0), no error.
    let a = NdArray::zeros(&[1, 0], DType::F64, &g).unwrap();
    let b = NdArray::zeros(&[3, 1], DType::F64, &g).unwrap();
    assert_eq!(
        broadcast_shapes(&[1, 0], &[3, 1], "add").unwrap(),
        vec![3, 0]
    );
    let res = ufunc_binary(&RefBinary::Add, &a, &b, None, &oracle()).unwrap();
    assert_eq!(res.shape(), &[3, 0]);
    assert_eq!(res.numel().unwrap(), 0);

    // G-IT-10 (N02): out=a on a + a.T.
    let a_orig =
        NdArray::from_f64_slice(&[3, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &g)
            .unwrap();
    let lhs = a_orig.clone();
    let rhs = a_orig.transpose().unwrap();
    let expected = ufunc_binary(&RefBinary::Add, &lhs, &rhs, None, &oracle()).unwrap();
    let mut a = a_orig.clone();
    let returned = ufunc_binary(&RefBinary::Add, &lhs, &rhs, Some(&mut a), &oracle()).unwrap();
    assert_eq!(read_f64s(&a), read_f64s(&expected));
    assert_eq!(read_f64s(&returned), read_f64s(&expected));

    // G-IT-11 (N01): out=view on a[:-1] = a[1:] + 1.
    let base = NdArray::from_f64_slice(&[5], &[1.0, 2.0, 3.0, 4.0, 5.0], &g).unwrap();
    let tail = base
        .slice(&[SliceArg::Range {
            start: Some(1),
            stop: Some(5),
            step: 1,
        }])
        .unwrap();
    let ones = NdArray::full(&[4], ScalarValue::Float(1.0), DType::F64, &g).unwrap();
    let staged = ufunc_binary(&RefBinary::Add, &tail, &ones, None, &oracle()).unwrap();
    let mut out_view = base
        .slice(&[SliceArg::Range {
            start: Some(0),
            stop: Some(4),
            step: 1,
        }])
        .unwrap();
    let res = ufunc_binary(
        &RefBinary::Add,
        &tail,
        &ones,
        Some(&mut out_view),
        &oracle(),
    )
    .unwrap();
    assert_eq!(read_f64s(&res), vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!(read_f64s(&out_view), vec![3.0, 4.0, 5.0, 6.0]);
    assert_eq!(read_f64s(&staged), read_f64s(&res));

    // G-IT-12: wrong out shape / dtype.
    let x = NdArray::from_f64_slice(&[4], &[1.0, 2.0, 3.0, 4.0], &g).unwrap();
    let y = NdArray::from_f64_slice(&[4], &[4.0, 3.0, 2.0, 1.0], &g).unwrap();
    let mut wrong_shape = NdArray::zeros(&[2, 2], DType::F64, &g).unwrap();
    let err = ufunc_binary(&RefBinary::Add, &x, &y, Some(&mut wrong_shape), &oracle()).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterOutputShapeMismatch);
    let mut wrong_dtype = NdArray::zeros(&[4], DType::F32, &g).unwrap();
    let err = ufunc_binary(&RefBinary::Add, &x, &y, Some(&mut wrong_dtype), &oracle()).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterOutputDTypeMismatch);
}

#[test]
fn g_it_13_to_18_reduce_semantics() {
    let g = gov();
    // G-IT-13: reduce(Add) on empty uses identity 0.0.
    let empty = NdArray::zeros(&[0], DType::F64, &g).unwrap();
    let res = ufunc_reduce(&RefReduce::Add, &empty, None, false, None, None).unwrap();
    assert!(res.shape().is_empty());
    assert_eq!(read_f64s(&res), vec![0.0]);

    // G-IT-14: reduce(Min) on empty without initial -> E0502.
    let err = ufunc_reduce(&RefReduce::Min, &empty, None, false, None, None).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterNoReductionIdentity);

    // G-IT-15: reduce(Add, [0,2], keepdims=true).
    let x = NdArray::full(&[2, 3, 4], ScalarValue::Float(1.0), DType::F64, &g).unwrap();
    let res = ufunc_reduce(&RefReduce::Add, &x, Some(&[0, 2]), true, None, None).unwrap();
    assert_eq!(res.shape(), &[1, 3, 1]);
    assert_eq!(read_f64s(&res), vec![8.0, 8.0, 8.0]);

    // G-IT-16: where_mask partial and all-false lanes.
    let x = NdArray::from_f64_slice(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &g).unwrap();
    let mask =
        NdArray::from_bool_slice(&[2, 3], &[true, false, false, true, false, false], &g).unwrap();
    let res = ufunc_reduce(&RefReduce::Add, &x, Some(&[0]), false, None, Some(&mask)).unwrap();
    assert_eq!(res.shape(), &[3]);
    assert_eq!(read_f64s(&res), vec![5.0, 0.0, 0.0]);
    let res_min = ufunc_reduce(
        &RefReduce::Min,
        &x,
        Some(&[0]),
        false,
        Some(ScalarValue::Float(100.0)),
        Some(&mask),
    )
    .unwrap();
    assert_eq!(read_f64s(&res_min), vec![1.0, 100.0, 100.0]);
    let err = ufunc_reduce(&RefReduce::Min, &x, Some(&[0]), false, None, Some(&mask)).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterNoReductionIdentity);
    let bad_mask = NdArray::from_bool_slice(&[2, 2], &[true, false, true, false], &g).unwrap();
    let err = ufunc_reduce(
        &RefReduce::Add,
        &x,
        Some(&[0]),
        false,
        None,
        Some(&bad_mask),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterWhereMaskShapeMismatch);

    // G-IT-17: duplicate axes [1, -2] on rank 3 -> E0208.
    let x3 = NdArray::zeros(&[2, 3, 4], DType::F64, &g).unwrap();
    let err = ufunc_reduce(&RefReduce::Add, &x3, Some(&[1, -2]), false, None, None).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayDuplicateAxis);

    // G-IT-18: pairwise bit-determinism on repeated calls.
    let n = 1000usize;
    let data: Vec<f64> = (0..n).map(|i| 1.0 / ((i + 1) as f64)).collect();
    let x = NdArray::from_f64_slice(&[n], &data, &g).unwrap();
    let r1 = ufunc_reduce(&RefReduce::Add, &x, None, false, None, None).unwrap();
    let r2 = ufunc_reduce(&RefReduce::Add, &x, None, false, None, None).unwrap();
    assert_eq!(
        r1.to_logical_bytes().unwrap(),
        r2.to_logical_bytes().unwrap()
    );
}

#[test]
fn g_it_19_to_22_accumulate_reduceat_outer() {
    let g = gov();
    // G-IT-19: accumulate(Add) on 2D non-contiguous view + empty axis.
    let base = NdArray::from_f64_slice(
        &[3, 4],
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &g,
    )
    .unwrap();
    let view = base.transpose().unwrap();
    assert_eq!(view.shape(), &[4, 3]);
    let acc = ufunc_accumulate(&RefReduce::Add, &view, 0).unwrap();
    assert_eq!(acc.shape(), &[4, 3]);
    let view_vals = read_f64s(&view);
    let mut expected = vec![0.0f64; 12];
    for i in 0..4 {
        for j in 0..3 {
            let mut sum = 0.0f64;
            for k in 0..=i {
                sum += view_vals[k * 3 + j];
            }
            expected[i * 3 + j] = sum;
        }
    }
    assert_eq!(
        read_f64s(&acc)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let empty = NdArray::zeros(&[3, 0], DType::F64, &g).unwrap();
    let acc_empty = ufunc_accumulate(&RefReduce::Add, &empty, 1).unwrap();
    assert_eq!(acc_empty.shape(), &[3, 0]);
    assert_eq!(acc_empty.numel().unwrap(), 0);
    assert_eq!(acc_empty.dtype(), &DType::F64);

    // G-IT-20: reduceat [0,4,2,7] axis 0 on len 10 (NumPy non-increasing rule).
    let data: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let x = NdArray::from_f64_slice(&[10], &data, &g).unwrap();
    let res = ufunc_reduceat(&RefReduce::Add, &x, &[0, 4, 2, 7], 0).unwrap();
    assert_eq!(res.shape(), &[4]);
    assert_eq!(read_f64s(&res), vec![6.0, 4.0, 20.0, 24.0]);

    // G-IT-21: negative index wrap, empty indices, OOB.
    let res_neg = ufunc_reduceat(&RefReduce::Add, &x, &[-3, -1], 0).unwrap();
    assert_eq!(read_f64s(&res_neg), vec![15.0, 9.0]);
    let base2 = NdArray::zeros(&[5, 2], DType::F64, &g).unwrap();
    let res_empty = ufunc_reduceat(&RefReduce::Add, &base2, &[], 0).unwrap();
    assert_eq!(res_empty.shape(), &[0, 2]);
    assert_eq!(res_empty.numel().unwrap(), 0);
    let err = ufunc_reduceat(&RefReduce::Add, &x, &[10], 0).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayIndexOutOfBounds);
    let err = ufunc_reduceat(&RefReduce::Add, &x, &[-11], 0).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayIndexOutOfBounds);

    // G-IT-22: outer(Mul) and 0-D scalar outer.
    let a = NdArray::from_f64_slice(&[3], &[1.0, 2.0, 3.0], &g).unwrap();
    let b = NdArray::from_f64_slice(&[2], &[10.0, 20.0], &g).unwrap();
    let out = ufunc_outer(&RefBinary::Mul, &a, &b).unwrap();
    assert_eq!(out.shape(), &[3, 2]);
    assert_eq!(read_f64s(&out), vec![10.0, 20.0, 20.0, 40.0, 30.0, 60.0]);
    let s = NdArray::scalar(ScalarValue::Float(2.0), DType::F64, &g).unwrap();
    let out_s = ufunc_outer(&RefBinary::Mul, &s, &b).unwrap();
    assert_eq!(out_s.shape(), &[2]);
    assert_eq!(read_f64s(&out_s), vec![20.0, 40.0]);
    let s2 = NdArray::scalar(ScalarValue::Float(3.0), DType::F64, &g).unwrap();
    let out_ss = ufunc_outer(&RefBinary::Mul, &s, &s2).unwrap();
    assert!(out_ss.shape().is_empty());
    assert_eq!(read_f64s(&out_ss), vec![6.0]);
}

#[test]
fn g_it_23_to_25_at_scatter_n17() {
    let g = gov();
    // G-IT-23: duplicate indices accumulate sequentially.
    let mut a = NdArray::zeros(&[3], DType::F64, &g).unwrap();
    let idx = NdArray::from_i64_slice(&[3], &[0, 0, 1], &g).unwrap();
    let vals = NdArray::from_f64_slice(&[3], &[1.0, 2.0, 3.0], &g).unwrap();
    ufunc_at(&RefBinary::Add, &mut a, &[&idx], &vals, &oracle()).unwrap();
    assert_eq!(read_f64s(&a), vec![3.0, 3.0, 0.0]);

    // G-IT-24: aliased RHS is staged before scattering.
    let mut a = NdArray::from_f64_slice(&[3], &[1.0, 2.0, 3.0], &g).unwrap();
    let idx = NdArray::from_i64_slice(&[2], &[1, 2], &g).unwrap();
    let vals = a
        .slice(&[SliceArg::Range {
            start: Some(0),
            stop: Some(2),
            step: 1,
        }])
        .unwrap();
    ufunc_at(&RefBinary::Add, &mut a, &[&idx], &vals, &oracle()).unwrap();
    assert_eq!(read_f64s(&a), vec![1.0, 3.0, 5.0]);

    // G-IT-25: broadcast values, negative indices, bool mask, exported buffer.
    let mut t = NdArray::zeros(&[3], DType::F64, &g).unwrap();
    let idx = NdArray::from_i64_slice(&[2], &[0, 1], &g).unwrap();
    let v1 = NdArray::from_f64_slice(&[1], &[5.0], &g).unwrap();
    ufunc_at(&RefBinary::Add, &mut t, &[&idx], &v1, &oracle()).unwrap();
    assert_eq!(read_f64s(&t), vec![5.0, 5.0, 0.0]);
    let idx_neg = NdArray::from_i64_slice(&[2], &[-1, -3], &g).unwrap();
    let v2 = NdArray::from_f64_slice(&[2], &[10.0, 20.0], &g).unwrap();
    ufunc_at(&RefBinary::Add, &mut t, &[&idx_neg], &v2, &oracle()).unwrap();
    assert_eq!(read_f64s(&t), vec![25.0, 5.0, 10.0]);

    let mut tb = NdArray::from_f64_slice(&[4], &[1.0, 2.0, 3.0, 4.0], &g).unwrap();
    let mask = NdArray::from_bool_slice(&[4], &[true, false, true, false], &g).unwrap();
    let v3 = NdArray::from_f64_slice(&[2], &[10.0, 20.0], &g).unwrap();
    ufunc_at_bool(&RefBinary::Add, &mut tb, &mask, &v3, &oracle()).unwrap();
    assert_eq!(read_f64s(&tb), vec![11.0, 2.0, 23.0, 4.0]);

    let lease = t.raw_buffer().begin_export_ro().unwrap();
    let idx_ok = NdArray::from_i64_slice(&[1], &[0], &g).unwrap();
    let v_ok = NdArray::from_f64_slice(&[1], &[1.0], &g).unwrap();
    let err = ufunc_at(&RefBinary::Add, &mut t, &[&idx_ok], &v_ok, &oracle()).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBufferExported);
    drop(lease);
}

fn domain_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc *= shape[axis];
    }
    strides
}

fn check_partition(shape: &[usize], radii: &[(usize, usize)]) {
    let partition = partition_halo_domain(shape, radii).unwrap();
    assert!(partition.boundary_slabs.len() <= 2 * shape.len());
    let total: usize = shape.iter().product();
    let strides = domain_strides(shape);
    let mut counts = vec![0u32; total];
    let mut volume = 0usize;
    let mut boxes = Vec::new();
    if let Some(interior) = &partition.interior {
        boxes.push(interior.clone());
    }
    boxes.extend(partition.boundary_slabs.iter().cloned());
    for box_ in &boxes {
        let mut box_volume = 1usize;
        for axis in 0..shape.len() {
            assert!(box_.start[axis] <= box_.end[axis]);
            assert!(box_.end[axis] <= shape[axis]);
            box_volume *= box_.end[axis] - box_.start[axis];
        }
        volume += box_volume;
        if shape.is_empty() {
            counts[0] += 1;
            continue;
        }
        let mut coords = box_.start.clone();
        loop {
            let mut linear = 0usize;
            for axis in 0..shape.len() {
                linear += coords[axis] * strides[axis];
            }
            counts[linear] += 1;
            let mut advanced = false;
            for axis in (0..shape.len()).rev() {
                coords[axis] += 1;
                if coords[axis] < box_.end[axis] {
                    advanced = true;
                    break;
                }
                coords[axis] = box_.start[axis];
            }
            if !advanced {
                break;
            }
        }
    }
    assert_eq!(volume, total);
    assert!(counts.iter().all(|&count| count == 1));
}

#[test]
fn g_it_26_27_halo_partition_coverage_and_tiny_domain() {
    check_partition(&[5], &[(2, 1)]);
    check_partition(&[4, 5], &[(1, 2), (2, 1)]);
    check_partition(&[3, 4, 2], &[(1, 0), (0, 2), (1, 1)]);
    check_partition(&[2, 3, 2, 3], &[(1, 1), (1, 1), (0, 1), (1, 0)]);
    check_partition(&[2, 2], &[(2, 2), (2, 2)]);
    check_partition(&[0, 3], &[(1, 1), (1, 1)]);
    check_partition(&[], &[]);

    // G-IT-27: tiny [2, 2] with radius (2, 2) has no interior and one full boundary box.
    let part = partition_halo_domain(&[2, 2], &[(2, 2), (2, 2)]).unwrap();
    assert!(part.interior.is_none());
    assert_eq!(part.boundary_slabs.len(), 1);
    let box_ = &part.boundary_slabs[0];
    assert_eq!(box_.start, vec![0, 0]);
    assert_eq!(box_.end, vec![2, 2]);
    assert_eq!(box_.region, StencilRegion::Boundary);

    let err = partition_halo_domain(&[2, 2], &[(1, 1)]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterStencilRadiusMismatch);
}

#[test]
fn g_it_28_resolve_halo_index_reflect_and_modes() {
    let g = gov();
    for pos in -10..10 {
        assert_eq!(resolve_halo_index(pos, 1, PadMode::Reflect), Some(0));
    }
    let arr = NdArray::from_f64_slice(&[3], &[10.0, 20.0, 30.0], &g).unwrap();
    let before = 4usize;
    let after = 4usize;
    for mode in [
        PadMode::Reflect,
        PadMode::Edge,
        PadMode::Wrap,
        PadMode::Constant(ScalarValue::Float(-1.0)),
    ] {
        let padded = arr.pad(&[(before, after)], mode).unwrap();
        let pvals = read_f64s(&padded);
        for (idx, pval) in pvals.iter().enumerate() {
            let pos = idx as i128 - before as i128;
            let expected = match resolve_halo_index(pos, 3, mode) {
                Some(src) => [10.0, 20.0, 30.0][src],
                None => -1.0,
            };
            assert_eq!(*pval, expected, "pos {pos} mode {mode:?}");
        }
    }
    let zero_err =
        for_each_stencil_site(&[0], &[(1, 1)], PadMode::Reflect, |_coords, _region| Ok(()))
            .unwrap_err();
    assert_eq!(zero_err.code(), ErrorCode::IterInvalidStencilBoundary);
}

#[test]
fn g_it_29_stencil_conv_matches_conv_nd_ref() {
    let g = gov();
    let input_data: Vec<f64> = (1..=30).map(|value| value as f64).collect();
    let input = NdArray::from_f64_slice(&[5, 6], &input_data, &g).unwrap();
    let kernel = NdArray::from_f64_slice(
        &[4, 4],
        &[
            0.5, -0.25, 0.125, 0.0, -0.5, 0.75, -0.125, 0.25, 0.25, 0.0, -0.75, 0.5, 0.125, -0.5,
            0.25, -0.125,
        ],
        &g,
    )
    .unwrap();
    let mode = PadMode::Reflect;
    let radii = [(1usize, 2usize), (1usize, 2usize)];
    let golden = conv_nd_ref_f64(&input, &kernel, mode).unwrap();
    let input_vals = read_f64s(&input);
    let kernel_vals = read_f64s(&kernel);
    let in_shape = input.shape().to_vec();
    let k_shape = kernel.shape().to_vec();
    let mut out = vec![0.0f64; input_vals.len()];
    let mut saw_interior = false;
    let mut saw_boundary = false;
    for_each_stencil_site(&in_shape, &radii, mode, |site, region| {
        match region {
            StencilRegion::Interior => saw_interior = true,
            StencilRegion::Boundary => saw_boundary = true,
        }
        let mut acc = 0.0f64;
        for ki in 0..k_shape[0] {
            let si = resolve_halo_index(
                site[0] as i128 + ki as i128 - radii[0].0 as i128,
                in_shape[0],
                mode,
            )
            .unwrap();
            for kj in 0..k_shape[1] {
                let sj = resolve_halo_index(
                    site[1] as i128 + kj as i128 - radii[1].0 as i128,
                    in_shape[1],
                    mode,
                )
                .unwrap();
                let iv = input_vals[si * in_shape[1] + sj];
                let kv = kernel_vals[ki * k_shape[1] + kj];
                acc = acc + iv * kv;
            }
        }
        out[site[0] * in_shape[1] + site[1]] = acc;
        Ok(())
    })
    .unwrap();
    assert!(saw_interior);
    assert!(saw_boundary);
    let golden_bits: Vec<u64> = read_f64s(&golden).iter().map(|v| v.to_bits()).collect();
    let out_bits: Vec<u64> = out.iter().map(|v| v.to_bits()).collect();
    assert_eq!(golden_bits, out_bits);
}

fn bin_f64(op: RefBinary, a: f64, b: f64) -> f64 {
    let lhs = a.to_ne_bytes();
    let rhs = b.to_ne_bytes();
    let mut out = [0u8; 8];
    op.apply_contig(&lhs, &rhs, &mut out, 1, &DType::F64)
        .unwrap();
    f64::from_ne_bytes(out)
}

#[test]
fn g_it_30_scalar_ref_ieee_and_verified_kernels() {
    let g = gov();
    let pos_inf = bin_f64(RefBinary::Div, 1.0, 0.0);
    assert!(pos_inf.is_infinite() && pos_inf.is_sign_positive());
    assert_eq!(pos_inf.to_bits(), f64::INFINITY.to_bits());
    let neg_inf = bin_f64(RefBinary::Div, -1.0, 0.0);
    assert_eq!(neg_inf.to_bits(), f64::NEG_INFINITY.to_bits());
    assert!(bin_f64(RefBinary::Div, 0.0, 0.0).is_nan());
    assert_eq!(
        bin_f64(RefBinary::Div, 1.0, -0.0).to_bits(),
        f64::NEG_INFINITY.to_bits()
    );
    assert_eq!(
        bin_f64(RefBinary::Mul, -0.0, 1.0).to_bits(),
        (-0.0f64).to_bits()
    );
    assert!(bin_f64(RefBinary::Mul, f64::INFINITY, 0.0).is_nan());
    assert!(bin_f64(RefBinary::Sub, f64::INFINITY, f64::INFINITY).is_nan());
    assert!(bin_f64(RefBinary::Sub, f64::NAN, f64::NAN).is_nan());
    let payload_nan = f64::from_bits(0x7FF8_0000_0000_1234);
    assert!(bin_f64(RefBinary::Add, payload_nan, 1.0).is_nan());

    assert_eq!(ieee_div_f64(1.0, 0.0).to_bits(), f64::INFINITY.to_bits());
    assert_eq!(ieee_mul_f64(-0.0, 1.0).to_bits(), (-0.0f64).to_bits());
    assert!(ieee_sub_f64(f64::INFINITY, f64::INFINITY).is_nan());

    // IntervalF64 delegation through bopix-verified.
    let mut interval_bytes = Vec::new();
    for iv in [
        IntervalF64::new(1.0, 2.0).unwrap(),
        IntervalF64::new(3.0, 4.0).unwrap(),
    ] {
        interval_bytes.extend_from_slice(&iv.to_le_bytes());
    }
    let iarr = NdArray::from_raw_bytes_checked(
        &[2],
        &[16],
        0,
        DType::scalar_native(ScalarKind::IntervalF64),
        &interval_bytes,
        &g,
    )
    .unwrap();
    let ires = ufunc_binary(&RefBinary::Add, &iarr, &iarr, None, &oracle()).unwrap();
    let ibytes = ires.to_logical_bytes().unwrap();
    let first = IntervalF64::from_le_bytes(ibytes[0..16].try_into().unwrap()).unwrap();
    let second = IntervalF64::from_le_bytes(ibytes[16..32].try_into().unwrap()).unwrap();
    assert_eq!(first, IntervalF64::new(2.0, 4.0).unwrap());
    assert_eq!(second, IntervalF64::new(6.0, 8.0).unwrap());

    // DD128 delegation through bopix-verified.
    let d1 = DD128::from_f64(1.5);
    let d2 = DD128::from_f64(2.25);
    let mut dd_bytes = Vec::new();
    dd_bytes.extend_from_slice(&d1.to_le_bytes());
    dd_bytes.extend_from_slice(&d2.to_le_bytes());
    let darr = NdArray::from_raw_bytes_checked(
        &[2],
        &[16],
        0,
        DType::scalar_native(ScalarKind::DoubleDouble128),
        &dd_bytes,
        &g,
    )
    .unwrap();
    let dres = ufunc_binary(&RefBinary::Mul, &darr, &darr, None, &oracle()).unwrap();
    let dbytes = dres.to_logical_bytes().unwrap();
    let dfirst = DD128::from_le_bytes(dbytes[0..16].try_into().unwrap());
    let dsecond = DD128::from_le_bytes(dbytes[16..32].try_into().unwrap());
    assert_eq!(dfirst, d1.mul(d1));
    assert_eq!(dsecond, d2.mul(d2));
}

#[test]
fn g_it_31_matmul_dd128_vs_f64_hilbert() {
    let g = gov();
    let n = 8usize;
    let mut data = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            data[i * n + j] = 1.0 / ((i + j + 1) as f64);
        }
    }
    let h = NdArray::from_f64_slice(&[n, n], &data, &g).unwrap();
    let f64_res = matmul_ref_f64(&h, &h).unwrap();
    let dd_res = matmul_ref_dd128(&h, &h).unwrap();
    assert_eq!(dd_res.shape(), &[n, n]);
    assert_eq!(dd_res.dtype().scalar_kind(), ScalarKind::DoubleDouble128);
    let dd_bytes = dd_res.to_logical_bytes().unwrap();
    let mut dd_vals = Vec::with_capacity(n * n);
    for chunk in dd_bytes.chunks_exact(16) {
        let bytes: [u8; 16] = chunk.try_into().unwrap();
        dd_vals.push(DD128::from_le_bytes(bytes));
    }
    // Independent k-i-j DD128 accumulation to bound DD128 order sensitivity.
    let mut alt = vec![DD128::ZERO; n * n];
    for k in 0..n {
        for i in 0..n {
            let aik = DD128::from_f64(data[i * n + k]);
            for j in 0..n {
                let bkj = DD128::from_f64(data[k * n + j]);
                alt[i * n + j] = alt[i * n + j].add(aik.mul(bkj));
            }
        }
    }
    let f_vals = read_f64s(&f64_res);
    let mut max_dd_order_diff = 0.0f64;
    let mut max_f64_err = 0.0f64;
    for idx in 0..n * n {
        let order_diff = dd_vals[idx].sub(alt[idx]).to_f64().abs();
        if order_diff > max_dd_order_diff {
            max_dd_order_diff = order_diff;
        }
        let err = dd_vals[idx]
            .sub(DD128::from_f64(f_vals[idx]))
            .to_f64()
            .abs();
        if err > max_f64_err {
            max_f64_err = err;
        }
    }
    assert!(max_f64_err > 0.0);
    assert!(
        max_dd_order_diff < max_f64_err * 1e-9,
        "dd order diff {max_dd_order_diff:e} vs f64 err {max_f64_err:e}"
    );
}

fn make_interval_array(vals: &[IntervalF64], g: &Arc<MemoryGovernor>) -> NdArray {
    let mut raw = Vec::with_capacity(vals.len() * 16);
    for iv in vals {
        raw.extend_from_slice(&iv.to_le_bytes());
    }
    NdArray::from_raw_bytes_checked(
        &[vals.len()],
        &[16],
        0,
        DType::scalar_native(ScalarKind::IntervalF64),
        &raw,
        g,
    )
    .unwrap()
}

fn read_intervals(arr: &NdArray) -> Vec<IntervalF64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(16)
        .map(|chunk| IntervalF64::from_le_bytes(chunk.try_into().unwrap()).unwrap())
        .collect()
}

fn make_dd128_array(vals: &[DD128], g: &Arc<MemoryGovernor>) -> NdArray {
    let mut raw = Vec::with_capacity(vals.len() * 16);
    for v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    NdArray::from_raw_bytes_checked(
        &[vals.len()],
        &[16],
        0,
        DType::scalar_native(ScalarKind::DoubleDouble128),
        &raw,
        g,
    )
    .unwrap()
}

fn read_dd128s(arr: &NdArray) -> Vec<DD128> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(16)
        .map(|chunk| DD128::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn def_f3_002_interval_min_max_set_based() {
    let g = gov();
    let lhs = make_interval_array(
        &[
            IntervalF64::new(0.0, 10.0).unwrap(),
            IntervalF64::new(2.0, 3.0).unwrap(),
            IntervalF64::EMPTY,
            IntervalF64::new(1.0, 2.0).unwrap(),
        ],
        &g,
    );
    let rhs = make_interval_array(
        &[
            IntervalF64::new(1.0, 2.0).unwrap(),
            IntervalF64::new(0.0, 10.0).unwrap(),
            IntervalF64::new(1.0, 2.0).unwrap(),
            IntervalF64::EMPTY,
        ],
        &g,
    );
    let max_res =
        read_intervals(&ufunc_binary(&RefBinary::Max, &lhs, &rhs, None, &oracle()).unwrap());
    assert_eq!(max_res[0].lo().to_bits(), 1.0_f64.to_bits());
    assert_eq!(max_res[0].hi().to_bits(), 10.0_f64.to_bits());
    assert_eq!(max_res[1].lo().to_bits(), 2.0_f64.to_bits());
    assert_eq!(max_res[1].hi().to_bits(), 10.0_f64.to_bits());
    assert!(max_res[2].is_empty());
    assert!(max_res[3].is_empty());

    let min_res =
        read_intervals(&ufunc_binary(&RefBinary::Min, &lhs, &rhs, None, &oracle()).unwrap());
    assert_eq!(min_res[0].lo().to_bits(), 0.0_f64.to_bits());
    assert_eq!(min_res[0].hi().to_bits(), 2.0_f64.to_bits());
    assert_eq!(min_res[1].lo().to_bits(), 0.0_f64.to_bits());
    assert_eq!(min_res[1].hi().to_bits(), 3.0_f64.to_bits());
    assert!(min_res[2].is_empty());
    assert!(min_res[3].is_empty());
}

#[test]
fn def_f3_004_mixed_promotion_into_verified_types() {
    let g = gov();
    let i_max = NdArray::from_i64_slice(&[1], &[i64::MAX], &g).unwrap();
    let dd_zero = make_dd128_array(&[DD128::ZERO], &g);
    let dd_sum =
        read_dd128s(&ufunc_binary(&RefBinary::Add, &i_max, &dd_zero, None, &oracle()).unwrap());
    assert_eq!(
        dd_sum[0].hi().to_bits(),
        9_223_372_036_854_775_808.0_f64.to_bits()
    );
    assert_eq!(dd_sum[0].lo().to_bits(), (-1.0_f64).to_bits());

    let iv_zero = make_interval_array(&[IntervalF64::ZERO], &g);
    let iv_sum =
        read_intervals(&ufunc_binary(&RefBinary::Add, &i_max, &iv_zero, None, &oracle()).unwrap());
    assert_eq!(
        iv_sum[0].lo().to_bits(),
        9_223_372_036_854_774_784.0_f64.to_bits()
    );
    assert_eq!(
        iv_sum[0].hi().to_bits(),
        9_223_372_036_854_775_808.0_f64.to_bits()
    );

    let f_special =
        NdArray::from_f64_slice(&[3], &[f64::INFINITY, f64::NEG_INFINITY, -0.0], &g).unwrap();
    let iv_zeros = make_interval_array(&[IntervalF64::ZERO; 3], &g);
    let special_sum = read_intervals(
        &ufunc_binary(&RefBinary::Add, &f_special, &iv_zeros, None, &oracle()).unwrap(),
    );
    assert_eq!(special_sum[0].lo().to_bits(), f64::MAX.to_bits());
    assert_eq!(special_sum[0].hi().to_bits(), f64::INFINITY.to_bits());
    assert_eq!(special_sum[1].lo().to_bits(), f64::NEG_INFINITY.to_bits());
    assert_eq!(special_sum[1].hi().to_bits(), (-f64::MAX).to_bits());
    assert_eq!(special_sum[2].lo().to_bits(), 0.0_f64.to_bits());
    assert_eq!(special_sum[2].hi().to_bits(), 0.0_f64.to_bits());

    let f_nan = NdArray::from_f64_slice(&[1], &[f64::NAN], &g).unwrap();
    let nan_err = ufunc_binary(&RefBinary::Add, &f_nan, &iv_zero, None, &oracle()).unwrap_err();
    assert_eq!(nan_err.code(), ErrorCode::DTypeScalarOutOfRange);

    // ufunc_at / ufunc_at_bool promotion & cross-verified cast rejection.
    let idx0 = NdArray::from_i64_slice(&[1], &[0], &g).unwrap();
    let mut iv_target = make_interval_array(&[IntervalF64::ZERO], &g);
    ufunc_at(&RefBinary::Add, &mut iv_target, &[&idx0], &i_max, &oracle()).unwrap();
    let iv_at = read_intervals(&iv_target);
    assert_eq!(
        iv_at[0].lo().to_bits(),
        9_223_372_036_854_774_784.0_f64.to_bits()
    );
    assert_eq!(
        iv_at[0].hi().to_bits(),
        9_223_372_036_854_775_808.0_f64.to_bits()
    );

    let mut dd_target = make_dd128_array(&[DD128::ZERO], &g);
    ufunc_at(&RefBinary::Add, &mut dd_target, &[&idx0], &i_max, &oracle()).unwrap();
    let dd_at = read_dd128s(&dd_target);
    assert_eq!(
        dd_at[0].hi().to_bits(),
        9_223_372_036_854_775_808.0_f64.to_bits()
    );
    assert_eq!(dd_at[0].lo().to_bits(), (-1.0_f64).to_bits());

    let cross_err = ufunc_at(
        &RefBinary::Add,
        &mut dd_target,
        &[&idx0],
        &iv_zero,
        &oracle(),
    )
    .unwrap_err();
    assert_eq!(cross_err.code(), ErrorCode::ArrayUnsupportedDTypeForOp);

    let mut iv_bool_target = make_interval_array(&[IntervalF64::ZERO; 2], &g);
    let mask = NdArray::from_bool_slice(&[2], &[true, true], &g).unwrap();
    let vals = NdArray::from_f64_slice(&[2], &[-0.0, f64::INFINITY], &g).unwrap();
    ufunc_at_bool(
        &RefBinary::Add,
        &mut iv_bool_target,
        &mask,
        &vals,
        &oracle(),
    )
    .unwrap();
    let iv_bool = read_intervals(&iv_bool_target);
    assert_eq!(iv_bool[0].lo().to_bits(), 0.0_f64.to_bits());
    assert_eq!(iv_bool[0].hi().to_bits(), 0.0_f64.to_bits());
    assert_eq!(iv_bool[1].lo().to_bits(), f64::MAX.to_bits());
    assert_eq!(iv_bool[1].hi().to_bits(), f64::INFINITY.to_bits());
}

#[test]
fn def_f3_007_reduce_empty_axes_mask_and_endian() {
    let g = gov();
    let le = NdArray::from_f64_slice(&[2, 2], &[1.0, -2.5, 3.25, 4.0], &g).unwrap();
    let bad_shape = NdArray::from_bool_slice(&[3], &[true, false, true], &g).unwrap();
    let err = ufunc_reduce(
        &RefReduce::Add,
        &le,
        Some(&[]),
        false,
        None,
        Some(&bad_shape),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterWhereMaskShapeMismatch);

    let non_bool = NdArray::from_i64_slice(&[2, 2], &[1, 0, 1, 0], &g).unwrap();
    let err = ufunc_reduce(
        &RefReduce::Add,
        &le,
        Some(&[]),
        false,
        None,
        Some(&non_bool),
    )
    .unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterWhereMaskShapeMismatch);

    let be = le.as_endian(ByteOrder::Big).unwrap();
    assert!(be.dtype().needs_endian_swap());
    let reduced = ufunc_reduce(&RefReduce::Add, &be, Some(&[]), false, None, None).unwrap();
    assert!(!reduced.dtype().needs_endian_swap());
    assert_eq!(reduced.shape(), &[2, 2]);
    assert_eq!(
        reduced.to_logical_bytes().unwrap(),
        le.to_logical_bytes().unwrap()
    );
}

#[test]
fn def_f3_013_coalesce_out_shape_and_lhs_splat() {
    let g = gov();
    let lhs = raw_f32(&[3, 4], &[16, 4], 0, 48, &g);
    let rhs = raw_f32(&[3, 4], &[16, 4], 0, 48, &g);
    let undersized_out = raw_f32(&[3, 1], &[4, 4], 0, 12, &g);
    let err = CoalescedPlan::build(&[&lhs, &rhs, &undersized_out], true, None).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IterOutputShapeMismatch);

    // Without explicit output, BroadcastSplat triggers when lhs has stride 0 and rhs is contiguous.
    let splat_lhs = raw_f32(&[3, 4], &[0, 0], 0, 4, &g);
    let plan = CoalescedPlan::build(&[&splat_lhs, &rhs], false, None).unwrap();
    assert_eq!(plan.dispatch, InnerDispatch::BroadcastSplat);
}

#[test]
fn def_f3_018_matmul_n_lt_p_exact_and_mismatch() {
    let g = gov();
    let a = NdArray::from_f64_slice(
        &[2, 5],
        &[1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 0.5, 2.0, -3.0, 4.0],
        &g,
    )
    .unwrap();
    let b = NdArray::from_f64_slice(&[5, 1], &[2.0, -1.0, 0.5, 3.0, -2.0], &g).unwrap();
    let out = matmul_ref_f64(&a, &b).unwrap();
    assert_eq!(out.shape(), &[2, 1]);
    // Row 0: 2 - 2 + 1.5 + 12 - 10 = 3.5; Row 1: -2 - 0.5 + 1 - 9 - 8 = -18.5.
    assert_eq!(read_f64s(&out), vec![3.5, -18.5]);

    let out_dd = matmul_ref_dd128(&a, &b).unwrap();
    let dd_vals = read_dd128s(&out_dd);
    assert_eq!(dd_vals[0].to_f64(), 3.5);
    assert_eq!(dd_vals[1].to_f64(), -18.5);

    let bad_b = NdArray::from_f64_slice(&[4, 1], &[1.0, 2.0, 3.0, 4.0], &g).unwrap();
    let err = matmul_ref_f64(&a, &bad_b).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayInvalidShape);
}

#[test]
fn boost_coalesce_build_for_fresh_out_and_simd_aligned_64() {
    let g = gov();

    // Contiguous aligned operands -> exact parity with build(), simd_aligned_64 == true.
    let lhs = raw_f32(&[3, 4], &[16, 4], 0, 48, &g);
    let rhs = raw_f32(&[3, 4], &[0, 0], 0, 4, &g);
    let fresh = NdArray::zeros(&[3, 4], DType::F32, &g).unwrap();
    let p_build = CoalescedPlan::build(&[&lhs, &rhs, &fresh], true, None).unwrap();
    let p_fresh =
        CoalescedPlan::build_for_fresh_out(&[&lhs, &rhs], &[3, 4], 4, true, None).unwrap();
    assert_eq!(p_fresh, p_build);
    assert!(p_fresh.simd_aligned_64);
    assert_eq!(p_fresh.dispatch, InnerDispatch::BroadcastSplat);

    // Unaligned byte offset (offset = 8) -> simd_aligned_64 == false.
    let unaligned = raw_f32(&[4], &[4], 8, 24, &g);
    let p_unaligned =
        CoalescedPlan::build_for_fresh_out(&[&unaligned], &[4], 4, true, None).unwrap();
    assert!(!p_unaligned.simd_aligned_64);
    assert_eq!(p_unaligned.dispatch, InnerDispatch::ContiguousFastPath);

    // Empty and scalar parity.
    let empty = NdArray::zeros(&[0, 3], DType::F32, &g).unwrap();
    let fresh_empty = NdArray::zeros(&[0, 3], DType::F32, &g).unwrap();
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[&empty], &[0, 3], 4, true, None).unwrap(),
        CoalescedPlan::build(&[&empty, &fresh_empty], true, None).unwrap()
    );
    let scalar = NdArray::scalar(ScalarValue::Float(1.5), DType::F64, &g).unwrap();
    let fresh_scalar = NdArray::zeros(&[], DType::F64, &g).unwrap();
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[&scalar], &[], 8, true, None).unwrap(),
        CoalescedPlan::build(&[&scalar, &fresh_scalar], true, None).unwrap()
    );

    // Transposed non-contiguous parity.
    let t = raw_f32(&[4, 5], &[4, 16], 0, 80, &g);
    let fresh_t = NdArray::zeros(&[4, 5], DType::F32, &g).unwrap();
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[&lhs, &t], &[3, 4], 4, true, None)
            .unwrap_err()
            .code(),
        ErrorCode::ArrayBroadcastMismatch
    );
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[&t], &[4, 5], 4, true, None).unwrap(),
        CoalescedPlan::build(&[&t, &fresh_t], true, None).unwrap()
    );

    // Error guards.
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[], &[4], 4, true, None)
            .unwrap_err()
            .code(),
        ErrorCode::IterEmptyOperandList
    );
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[&lhs], &[3, 4], 0, true, None)
            .unwrap_err()
            .code(),
        ErrorCode::IterUnsupportedOpDType
    );
    assert_eq!(
        CoalescedPlan::build_for_fresh_out(&[&lhs], &[2, 6], 4, true, None)
            .unwrap_err()
            .code(),
        ErrorCode::IterOutputShapeMismatch
    );
}

#[test]
fn boost_ufunc_out_rejects_frozen_exported_shared_and_fast_path() {
    let g = gov();
    let x = NdArray::from_f64_slice(&[4], &[1.0, -2.0, 3.5, -4.25], &g).unwrap();
    let y = NdArray::from_f64_slice(&[4], &[10.0, 20.0, 30.0, 40.0], &g).unwrap();

    // Disjoint, unique, C-contiguous, native-endian -> direct WriteLease fast path.
    let mut dst_u = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let ret_u = ufunc_unary(&RefUnary::Abs, &x, Some(&mut dst_u), &oracle()).unwrap();
    assert_eq!(read_f64s(&dst_u), vec![1.0, 2.0, 3.5, 4.25]);
    assert_eq!(read_f64s(&ret_u), vec![1.0, 2.0, 3.5, 4.25]);

    let mut dst_b = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let ret_b = ufunc_binary(&RefBinary::Add, &x, &y, Some(&mut dst_b), &oracle()).unwrap();
    assert_eq!(read_f64s(&dst_b), vec![11.0, 18.0, 33.5, 35.75]);
    assert_eq!(read_f64s(&ret_b), vec![11.0, 18.0, 33.5, 35.75]);

    // Non-contiguous input with disjoint unique C-contiguous dst -> direct WriteLease plan path.
    let x_t = NdArray::from_f64_slice(&[2, 2], &[1.0, 2.0, 3.0, 4.0], &g)
        .unwrap()
        .transpose()
        .unwrap();
    let mut dst_t = NdArray::zeros(&[2, 2], DType::F64, &g).unwrap();
    ufunc_unary(&RefUnary::Neg, &x_t, Some(&mut dst_t), &oracle()).unwrap();
    assert_eq!(read_f64s(&dst_t), vec![-1.0, -3.0, -2.0, -4.0]);

    // Frozen target -> E0106 (MemBufferExported).
    let mut frozen_u = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    frozen_u.raw_buffer().freeze_readonly();
    assert_eq!(
        ufunc_unary(&RefUnary::Neg, &x, Some(&mut frozen_u), &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );
    let mut frozen_b = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    frozen_b.raw_buffer().freeze_readonly();
    assert_eq!(
        ufunc_binary(&RefBinary::Add, &x, &y, Some(&mut frozen_b), &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );

    // Exported target -> E0106.
    let mut exp_u = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let lease_u = exp_u.raw_buffer().begin_export_ro().unwrap();
    assert_eq!(
        ufunc_unary(&RefUnary::Neg, &x, Some(&mut exp_u), &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );
    drop(lease_u);
    let mut exp_b = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let lease_b = exp_b.raw_buffer().begin_export_ro().unwrap();
    assert_eq!(
        ufunc_binary(&RefBinary::Add, &x, &y, Some(&mut exp_b), &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );
    drop(lease_b);

    // Shared (strong_count > 1) non-aliasing target -> E0106 (no silent COW detach).
    let mut shared_u = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let _keep_u = shared_u.clone();
    assert_eq!(
        ufunc_unary(&RefUnary::Neg, &x, Some(&mut shared_u), &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );
    let mut shared_b = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let _keep_b = shared_b.clone();
    assert_eq!(
        ufunc_binary(&RefBinary::Add, &x, &y, Some(&mut shared_b), &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );

    // Big-endian out target falls back to staged copy and swaps correctly.
    let mut be_out = NdArray::zeros(&[4], DType::F64, &g)
        .unwrap()
        .as_endian(ByteOrder::Big)
        .unwrap();
    ufunc_unary(&RefUnary::Abs, &x, Some(&mut be_out), &oracle()).unwrap();
    let le_roundtrip = be_out.as_endian(ByteOrder::Little).unwrap();
    assert_eq!(read_f64s(&le_roundtrip), vec![1.0, 2.0, 3.5, 4.25]);
}

#[test]
fn boost_ufunc_reduce_contig_fast_path_and_canon_8_lane() {
    let g = gov();
    // Exact IEEE 754 bit patterns exercising rounding across 8 canonical lanes.
    let vals: Vec<f64> = (0..150)
        .map(|i| {
            let base = if i % 2 == 0 {
                f64::from_bits(0x3FF0_0000_0000_0000) // 1.0
            } else {
                f64::from_bits(0x3C90_0000_0000_0000) // 2^-54
            };
            if i % 7 == 0 {
                base + f64::from_bits(0x3FE0_0000_0000_0000) // +0.5
            } else {
                base
            }
        })
        .collect();

    for len in [1usize, 7, 8, 9, 128, 129, 150] {
        let slice = &vals[..len];
        let contig = NdArray::from_f64_slice(&[len], slice, &g).unwrap();
        // Build strided view with identical logical order (step = 2 over interleaved buffer).
        let mut interleaved = Vec::with_capacity(len * 2);
        for &v in slice {
            interleaved.push(v);
            interleaved.push(f64::from_bits(0x7FF8_0000_0000_0000)); // NaN sentinel in gaps
        }
        let full = NdArray::from_f64_slice(&[len * 2], &interleaved, &g).unwrap();
        let strided = full
            .slice(&[SliceArg::Range {
                start: Some(0),
                stop: None,
                step: 2,
            }])
            .unwrap();
        assert!(!strided.flags().is_c_contiguous() || len == 1);

        for op in [
            RefReduce::Add,
            RefReduce::Mul,
            RefReduce::Min,
            RefReduce::Max,
        ] {
            let r_fast = ufunc_reduce(&op, &contig, None, false, None, None).unwrap();
            let r_slow = ufunc_reduce(&op, &strided, None, false, None, None).unwrap();
            assert_eq!(
                read_f64s(&r_fast)[0].to_bits(),
                read_f64s(&r_slow)[0].to_bits(),
                "len={len} op={op:?}"
            );
        }
    }

    // 2-D trailing-axis contiguous reduction matches non-contiguous transposed reduction bit-exact.
    let rows = 3usize;
    let cols = 135usize;
    let mut mat = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let bits = 0x3FF0_0000_0000_0000u64 ^ (((r * cols + c) as u64) << 20);
            mat.push(f64::from_bits(bits));
        }
    }
    let m = NdArray::from_f64_slice(&[rows, cols], &mat, &g).unwrap();
    let m_t = m.transpose().unwrap();
    let fast_2d = ufunc_reduce(&RefReduce::Add, &m, Some(&[1]), false, None, None).unwrap();
    let slow_2d = ufunc_reduce(&RefReduce::Add, &m_t, Some(&[0]), false, None, None).unwrap();
    assert_eq!(fast_2d.shape(), &[rows]);
    assert_eq!(
        read_f64s(&fast_2d)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        read_f64s(&slow_2d)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // Verify 8-lane canonical accumulation matches explicit 8-lane formula for len = 100.
    let c100_vals: Vec<f64> = (0..100)
        .map(|i| {
            if i == 0 {
                f64::from_bits(0x4340_0000_0000_0000) // 2^53
            } else {
                f64::from_bits(0x3FF0_0000_0000_0000) // 1.0
            }
        })
        .collect();
    let mut lanes = [0.0f64; 8];
    for (i, lane) in lanes.iter_mut().enumerate() {
        *lane = c100_vals[i];
    }
    for (i, &v) in c100_vals.iter().enumerate().skip(8) {
        lanes[i & 7] = lanes[i & 7] + v;
    }
    let expected_8 = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    let c100 = NdArray::from_f64_slice(&[100], &c100_vals, &g).unwrap();
    let r100 = ufunc_reduce(&RefReduce::Add, &c100, None, false, None, None).unwrap();
    assert_eq!(read_f64s(&r100)[0].to_bits(), expected_8.to_bits());
}

#[test]
fn boost_ufunc_at_single_lease_duplicates_and_aliased() {
    let g = gov();
    // Single-lease path on unique C-contiguous target with duplicate & negative indices (N17).
    let mut t = NdArray::from_f64_slice(&[4], &[10.0, 20.0, 30.0, 40.0], &g).unwrap();
    let idx = NdArray::from_i64_slice(&[4], &[0, 0, -1, 2], &g).unwrap();
    let vals = NdArray::from_f64_slice(&[4], &[1.0, 2.0, 3.0, 4.0], &g).unwrap();
    ufunc_at(&RefBinary::Add, &mut t, &[&idx], &vals, &oracle()).unwrap();
    assert_eq!(read_f64s(&t), vec![13.0, 20.0, 34.0, 43.0]);

    // Single-lease path on ufunc_at_bool.
    let mask = NdArray::from_bool_slice(&[4], &[false, true, false, true], &g).unwrap();
    let bvals = NdArray::from_f64_slice(&[2], &[2.0, 3.0], &g).unwrap();
    ufunc_at_bool(&RefBinary::Mul, &mut t, &mask, &bvals, &oracle()).unwrap();
    assert_eq!(read_f64s(&t), vec![13.0, 40.0, 34.0, 129.0]);

    // Big-endian unique C-contiguous target works through single-lease swap.
    let mut be = NdArray::from_f64_slice(&[3], &[1.0, 2.0, 3.0], &g)
        .unwrap()
        .as_endian(ByteOrder::Big)
        .unwrap();
    let idx_be = NdArray::from_i64_slice(&[2], &[1, 1], &g).unwrap();
    let v_be = NdArray::from_f64_slice(&[2], &[5.0, 7.0], &g).unwrap();
    ufunc_at(&RefBinary::Add, &mut be, &[&idx_be], &v_be, &oracle()).unwrap();
    assert_eq!(
        read_f64s(&be.as_endian(ByteOrder::Little).unwrap()),
        vec![1.0, 14.0, 3.0]
    );

    // Non-aliasing shared target is rejected with E0106 (no silent COW detach).
    let mut shared = NdArray::zeros(&[4], DType::F64, &g).unwrap();
    let _keep = shared.clone();
    assert_eq!(
        ufunc_at(&RefBinary::Add, &mut shared, &[&idx], &vals, &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );
    assert_eq!(
        ufunc_at_bool(&RefBinary::Add, &mut shared, &mask, &bvals, &oracle())
            .unwrap_err()
            .code(),
        ErrorCode::MemBufferExported
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn boost_scalar_ref_hoisted_parity_all_dtypes() {
    let g = gov();
    // f64 signed zero min/max + NaN propagation + splat lhs/rhs.
    let lhs_f64 = [f64::from_bits(0x8000_0000_0000_0000), 0.0, f64::NAN, 3.0];
    let rhs_f64 = [0.0, f64::from_bits(0x8000_0000_0000_0000), 2.0, f64::NAN];
    let lhs_b: Vec<u8> = lhs_f64.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let rhs_b: Vec<u8> = rhs_f64.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut out_b = [0u8; 32];
    RefBinary::Min
        .apply_contig(&lhs_b, &rhs_b, &mut out_b, 4, &DType::F64)
        .unwrap();
    let mins: Vec<u64> = out_b
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()).to_bits())
        .collect();
    assert_eq!(
        mins,
        vec![
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0000,
            2.0_f64.to_bits(),
            3.0_f64.to_bits(),
        ]
    );
    RefBinary::Max
        .apply_contig(&lhs_b, &rhs_b, &mut out_b, 4, &DType::F64)
        .unwrap();
    let maxs: Vec<u64> = out_b
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()).to_bits())
        .collect();
    assert_eq!(
        maxs,
        vec![
            0.0_f64.to_bits(),
            0.0_f64.to_bits(),
            2.0_f64.to_bits(),
            3.0_f64.to_bits(),
        ]
    );

    // f32 hoisted unary + splat lhs/rhs.
    let f32_in: Vec<u8> = [-4.0f32, 0.0, 9.0, 16.0]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let mut f32_out = [0u8; 16];
    RefUnary::Abs
        .apply_contig(&f32_in, &mut f32_out, 4, &DType::F32)
        .unwrap();
    let mut f32_sqrt = [0u8; 16];
    RefUnary::Sqrt
        .apply_contig(&f32_out, &mut f32_sqrt, 4, &DType::F32)
        .unwrap();
    let roots: Vec<f32> = f32_sqrt
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(roots, vec![2.0, 0.0, 3.0, 4.0]);

    let two_f32 = 2.0f32.to_ne_bytes();
    let mut splat_out = [0u8; 16];
    RefBinary::Sub
        .apply_splat_lhs(&two_f32, &f32_sqrt, &mut splat_out, 4, &DType::F32)
        .unwrap();
    let s_lhs: Vec<f32> = splat_out
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(s_lhs, vec![0.0, 2.0, -1.0, -2.0]);
    RefBinary::Sub
        .apply_splat_rhs(&f32_sqrt, &two_f32, &mut splat_out, 4, &DType::F32)
        .unwrap();
    let s_rhs: Vec<f32> = splat_out
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(s_rhs, vec![0.0, -2.0, 1.0, 2.0]);

    // i32 & i64 hoisted ops including safe div-by-zero and wrapping neg.
    let i32_in = NdArray::from_slice(&[3], &[9i32, -4, i32::MIN], &g).unwrap();
    let i32_abs = ufunc_unary(&RefUnary::Sqrt, &i32_in, None, &oracle()).unwrap();
    let i32_vals: Vec<i32> = i32_abs
        .to_logical_bytes()
        .unwrap()
        .chunks_exact(4)
        .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(i32_vals, vec![3, 0, 0]);
    let i64_a = NdArray::from_i64_slice(&[2], &[10, 10], &g).unwrap();
    let i64_b = NdArray::from_i64_slice(&[2], &[2, 0], &g).unwrap();
    let i64_d = ufunc_binary(&RefBinary::Div, &i64_a, &i64_b, None, &oracle()).unwrap();
    let i64_vals: Vec<i64> = i64_d
        .to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(i64_vals, vec![5, 0]);

    // IntervalF64 hoisted Min/Max set-based DEF-F3-002 + splat.
    let iv_a = make_interval_array(
        &[IntervalF64::new(1.0, 5.0).unwrap(), IntervalF64::EMPTY],
        &g,
    );
    let iv_s = make_interval_array(&[IntervalF64::new(2.0, 4.0).unwrap()], &g);
    let iv_min =
        read_intervals(&ufunc_binary(&RefBinary::Min, &iv_a, &iv_s, None, &oracle()).unwrap());
    assert_eq!(iv_min[0].lo().to_bits(), 1.0_f64.to_bits());
    assert_eq!(iv_min[0].hi().to_bits(), 4.0_f64.to_bits());
    assert!(iv_min[1].is_empty());

    // resolve_halo_index fast isize path + wide i128 fallback.
    assert_eq!(resolve_halo_index(-1, 5, PadMode::Reflect), Some(1));
    assert_eq!(resolve_halo_index(5, 5, PadMode::Reflect), Some(3));
    assert_eq!(resolve_halo_index(-1, 5, PadMode::Wrap), Some(4));
    assert_eq!(resolve_halo_index(i128::MAX, 5, PadMode::Edge), Some(4));
    assert_eq!(
        resolve_halo_index(i128::MIN, 5, PadMode::Constant(ScalarValue::Float(0.0))),
        None
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn accumulate_contig_prefix_matches_default_and_scalar_fold() {
    use bopix_iter::ReduceKernel;
    struct DefaultWrap(RefReduce);
    impl ReduceKernel for DefaultWrap {
        fn op_name(&self) -> &'static str {
            self.0.op_name()
        }
        fn identity(&self, dtype: &DType) -> Option<ScalarValue> {
            self.0.identity(dtype)
        }
        fn combine_pair(
            &self,
            acc: &[u8],
            elem: &[u8],
            out: &mut [u8],
            dtype: &DType,
        ) -> Result<(), bopix_iter::IterError> {
            self.0.combine_pair(acc, elem, out, dtype)
        }
        fn accumulate_slice(
            &self,
            acc: &mut [u8],
            src: &[u8],
            len: usize,
            dtype: &DType,
        ) -> Result<(), bopix_iter::IterError> {
            self.0.accumulate_slice(acc, src, len, dtype)
        }
        fn reduce_pairwise_contig(
            &self,
            src: &[u8],
            len: usize,
            init: Option<&[u8]>,
            out: &mut [u8],
            dtype: &DType,
        ) -> Result<(), bopix_iter::IterError> {
            self.0.reduce_pairwise_contig(src, len, init, out, dtype)
        }
    }

    let g = gov();
    // Contiguous 2D axis-1 scan (hits fast fiber path) with -0.0, NaN, and Inf.
    let vals_f64 = [
        -0.0_f64,
        -0.0,
        0.0,
        1.5,
        2.25,
        f64::NAN,
        3.0,
        f64::INFINITY,
        -1.0,
        4.0,
        -2.5,
        0.0,
    ];
    let assert_f64_eq = |fast: &[u8], slow: &[u8]| {
        assert_eq!(fast.len(), slow.len());
        for (a, b) in fast.chunks_exact(8).zip(slow.chunks_exact(8)) {
            let fa = f64::from_ne_bytes(a.try_into().unwrap());
            let fb = f64::from_ne_bytes(b.try_into().unwrap());
            if fa.is_nan() || fb.is_nan() {
                assert!(fa.is_nan() && fb.is_nan());
                #[cfg(not(miri))]
                assert_eq!(fa.to_bits(), fb.to_bits());
            } else {
                assert_eq!(fa.to_bits(), fb.to_bits());
            }
        }
    };
    let assert_f32_eq = |fast: &[u8], slow: &[u8]| {
        assert_eq!(fast.len(), slow.len());
        for (a, b) in fast.chunks_exact(4).zip(slow.chunks_exact(4)) {
            let fa = f32::from_ne_bytes(a.try_into().unwrap());
            let fb = f32::from_ne_bytes(b.try_into().unwrap());
            if fa.is_nan() || fb.is_nan() {
                assert!(fa.is_nan() && fb.is_nan());
                #[cfg(not(miri))]
                assert_eq!(fa.to_bits(), fb.to_bits());
            } else {
                assert_eq!(fa.to_bits(), fb.to_bits());
            }
        }
    };

    let x_f64 = NdArray::from_f64_slice(&[2, 6], &vals_f64, &g).unwrap();
    for op in [
        RefReduce::Add,
        RefReduce::Mul,
        RefReduce::Min,
        RefReduce::Max,
    ] {
        let fast = ufunc_accumulate(&op, &x_f64, 1).unwrap();
        let slow = ufunc_accumulate(&DefaultWrap(op), &x_f64, 1).unwrap();
        assert_f64_eq(
            &fast.to_logical_bytes().unwrap(),
            &slow.to_logical_bytes().unwrap(),
        );
    }

    // F32, I32, I64 wrapping/signed-zero parity.
    let x_f32 = NdArray::from_slice(
        &[2, 4],
        &[-0.0_f32, 0.0, 2.5, -1.0, 3.0, f32::NAN, 1.0, 4.0],
        &g,
    )
    .unwrap();
    let x_i32 = NdArray::from_slice(&[2, 3], &[i32::MAX, 1, -5, 2, -3, 4], &g).unwrap();
    let x_i64 = NdArray::from_i64_slice(&[2, 3], &[i64::MAX, 1, -5, 2, -3, 4], &g).unwrap();
    for op in [
        RefReduce::Add,
        RefReduce::Mul,
        RefReduce::Min,
        RefReduce::Max,
    ] {
        assert_f32_eq(
            &ufunc_accumulate(&op, &x_f32, 1)
                .unwrap()
                .to_logical_bytes()
                .unwrap(),
            &ufunc_accumulate(&DefaultWrap(op), &x_f32, 1)
                .unwrap()
                .to_logical_bytes()
                .unwrap(),
        );
        assert_eq!(
            ufunc_accumulate(&op, &x_i32, 1)
                .unwrap()
                .to_logical_bytes()
                .unwrap(),
            ufunc_accumulate(&DefaultWrap(op), &x_i32, 1)
                .unwrap()
                .to_logical_bytes()
                .unwrap()
        );
        assert_eq!(
            ufunc_accumulate(&op, &x_i64, 1)
                .unwrap()
                .to_logical_bytes()
                .unwrap(),
            ufunc_accumulate(&DefaultWrap(op), &x_i64, 1)
                .unwrap()
                .to_logical_bytes()
                .unwrap()
        );
    }

    // IntervalF64 EMPTY propagation parity.
    let iv = make_interval_array(
        &[
            IntervalF64::new(1.0, 2.0).unwrap(),
            IntervalF64::new(-1.0, 3.0).unwrap(),
            IntervalF64::EMPTY,
            IntervalF64::new(4.0, 5.0).unwrap(),
        ],
        &g,
    );
    for op in [
        RefReduce::Add,
        RefReduce::Mul,
        RefReduce::Min,
        RefReduce::Max,
    ] {
        assert_eq!(
            ufunc_accumulate(&op, &iv, 0)
                .unwrap()
                .to_logical_bytes()
                .unwrap(),
            ufunc_accumulate(&DefaultWrap(op), &iv, 0)
                .unwrap()
                .to_logical_bytes()
                .unwrap()
        );
    }
}
