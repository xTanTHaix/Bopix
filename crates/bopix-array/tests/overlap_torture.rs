//! Golden vectors `G-OV-01`..`G-OV-26` and adversarial property torture for Layer-3 overlap
//! solving, directional safe-copy assignment, and `IntervalOverlapIndex`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::similar_names,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use bopix_array::{
    DiophantineConfig, DiophantineOracle, IntervalOverlapIndex, NdArray, OpAccessPattern,
    OverlapDecision, OverlapOracle, OverlapStatus, OverlapVerdict, SliceArg, assign_inplace_strict,
    assign_with_overlap_guard, check_overlap,
};
use bopix_dtype::{ByteOrder, DType, ScalarKind};
use bopix_error::ErrorCode;
use bopix_mem::MemoryGovernor;

use common::SplitMix64;

fn gov() -> Arc<MemoryGovernor> {
    Arc::new(MemoryGovernor::unlimited())
}

fn oracle() -> DiophantineOracle {
    DiophantineOracle::default_oracle()
}

fn range(start: Option<isize>, stop: Option<isize>, step: isize) -> SliceArg {
    SliceArg::Range { start, stop, step }
}

fn read_i64s(arr: &NdArray) -> Vec<i64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f64s(arr: &NdArray) -> Vec<f64> {
    arr.to_logical_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

fn stride_view(arr: &NdArray, shape: &[usize], strides: &[isize], offset_bits: usize) -> NdArray {
    // Helper for tests that need arbitrary stride/offset combinations validated by `from_parts`.
    NdArray::from_parts(
        arr.raw_buffer().clone(),
        offset_bits,
        shape,
        strides,
        arr.dtype().clone(),
        arr.flags().is_writable(),
        None,
        Arc::clone(arr.governor()),
    )
    .unwrap()
}

fn cross_dtype_view(
    raw: &NdArray,
    offset: usize,
    shape: &[usize],
    strides: &[isize],
    dtype: DType,
) -> NdArray {
    NdArray::from_parts(
        raw.raw_buffer().clone(),
        offset,
        shape,
        strides,
        dtype,
        false,
        None,
        Arc::clone(raw.governor()),
    )
    .unwrap()
}

#[test]
fn g_ov_01_to_06_basic_verdicts_and_patterns() {
    let g = gov();
    let a = NdArray::from_i64_slice(&[10], &(0..10i64).collect::<Vec<_>>(), &g).unwrap();
    let other = NdArray::from_i64_slice(&[10], &(0..10i64).collect::<Vec<_>>(), &g).unwrap();
    let o = oracle();

    // G-OV-01: distinct allocations -> Disjoint (L1a)
    assert_eq!(o.analyze(&a, &other), OverlapVerdict::Disjoint);
    assert_eq!(check_overlap(&a, &other), OverlapStatus::Disjoint);

    // G-OV-02: same buffer, disjoint slices a[0..5] vs a[5..10] -> Disjoint (L1b)
    let left = a.slice(&[range(Some(0), Some(5), 1)]).unwrap();
    let right = a.slice(&[range(Some(5), Some(10), 1)]).unwrap();
    assert_eq!(o.analyze(&left, &right), OverlapVerdict::Disjoint);

    // G-OV-03: empty slices at overlapping offset -> Disjoint
    let e1 = a.slice(&[range(Some(2), Some(2), 1)]).unwrap();
    let e2 = a.slice(&[range(Some(2), Some(4), 1)]).unwrap();
    assert_eq!(o.analyze(&e1, &e2), OverlapVerdict::Disjoint);

    // G-OV-04: identical view with Elementwise -> ExactIdentical
    assert_eq!(o.analyze(&a, &a), OverlapVerdict::ExactIdentical);
    assert_eq!(
        o.decide_copy(&a, &a, OpAccessPattern::Elementwise),
        OverlapDecision::ExactIdentical
    );

    // G-OV-05: identical view with NonElementwise (N12) -> MustStage
    assert_eq!(
        o.decide_copy(&a, &a, OpAccessPattern::NonElementwise),
        OverlapDecision::MustStage
    );

    // G-OV-06: broadcast view (stride == 0) vs self -> NOT ExactIdentical, ProvenOverlap
    let bcast = NdArray::from_i64_slice(&[1], &[7], &g)
        .unwrap()
        .broadcast_to(&[4])
        .unwrap();
    assert!(bcast.flags().has_zero_stride());
    let verdict = o.analyze(&bcast, &bcast);
    assert!(matches!(verdict, OverlapVerdict::ProvenOverlap { .. }));
    assert_ne!(verdict, OverlapVerdict::ExactIdentical);
}

#[test]
fn g_ov_07_to_14_diophantine_strides_and_cross_dtype() {
    let g = gov();
    let o = oracle();
    let data: Vec<i64> = (0..60i64).collect();
    let a = NdArray::from_i64_slice(&[60], &data, &g).unwrap();

    // G-OV-07: a[::2] vs a[1::2] (stride 16 bytes, item 8; gcd(16,16) = 16 does not divide 8)
    let even = a.slice(&[range(None, None, 2)]).unwrap();
    let odd = a.slice(&[range(Some(1), None, 2)]).unwrap();
    assert_eq!(o.analyze(&even, &odd), OverlapVerdict::Disjoint);

    // G-OV-08: a[::3] vs a[1::3] and a[2::3]
    let m0 = a.slice(&[range(None, None, 3)]).unwrap();
    let m1 = a.slice(&[range(Some(1), None, 3)]).unwrap();
    let m2 = a.slice(&[range(Some(2), None, 3)]).unwrap();
    assert_eq!(o.analyze(&m0, &m1), OverlapVerdict::Disjoint);
    assert_eq!(o.analyze(&m0, &m2), OverlapVerdict::Disjoint);

    // G-01..: a[::2] vs a[::3] (len=10 each) -> ProvenOverlap at byte 0
    let b = NdArray::from_i64_slice(&[10], &(0..10i64).collect::<Vec<_>>(), &g).unwrap();
    let s2 = b.slice(&[range(None, None, 2)]).unwrap();
    let s3 = b.slice(&[range(None, None, 3)]).unwrap();
    match o.analyze(&s2, &s3) {
        OverlapVerdict::ProvenOverlap { byte_a, byte_b } => {
            assert_eq!(byte_a, 0);
            assert_eq!(byte_b, 0);
        }
        other => panic!("expected ProvenOverlap, got {other:?}"),
    }

    // G-OV-10: a[::6] (stride 48) vs a[1::4] (offset 8, stride 32) -> even vs offset 8?
    // Byte sets: A multiples of 48 starting 0; B = 8 + multiples of 32 -> gcd(48,32)=16, diff=8 not div by 16.
    let g10_a = a.slice(&[range(None, None, 6)]).unwrap();
    let g10_b = a.slice(&[range(Some(1), None, 4)]).unwrap();
    assert_eq!(o.analyze(&g10_a, &g10_b), OverlapVerdict::Disjoint);

    // G-OV-11: a[2::6] vs a[0::4] (len 10): byte sets A = 16 + 48i, B = 32j; hit at byte 64 (i=1, j=2)
    let g11_a = a.slice(&[range(Some(2), Some(10), 6)]).unwrap();
    let g11_b = a.slice(&[range(Some(0), Some(10), 4)]).unwrap();
    match o.analyze(&g11_a, &g11_b) {
        OverlapVerdict::ProvenOverlap { byte_a, byte_b } => {
            assert_eq!(byte_a % 8, 0);
            assert_eq!(byte_b % 8, 0);
            assert_eq!(byte_a, 64, "witness byte_a");
            assert_eq!(byte_b, 64, "witness byte_b");
        }
        other => panic!("expected ProvenOverlap, got {other:?}"),
    }

    // G-OV-12: cross-dtype f64 offset 0 stride 16 vs u8 offset 4 stride 16 -> ProvenOverlap
    let raw = NdArray::zeros(&[128], DType::U8, &g).unwrap();
    let f64_view = cross_dtype_view(&raw, 0, &[4], &[16], DType::F64);
    let u8_off4 = cross_dtype_view(&raw, 4, &[4], &[16], DType::U8);
    let u8_off8 = cross_dtype_view(&raw, 8, &[4], &[16], DType::U8);
    match o.analyze(&f64_view, &u8_off4) {
        OverlapVerdict::ProvenOverlap { byte_a, byte_b } => {
            assert_eq!(byte_a % 16, 0);
            assert_eq!(byte_b, 4);
        }
        other => panic!("expected ProvenOverlap for G-OV-12, got {other:?}"),
    }

    // G-OV-13: f64 offset 0 stride 16 vs u8 offset 8 stride 16 -> Disjoint (gap between f64 elements)
    assert_eq!(o.analyze(&f64_view, &u8_off8), OverlapVerdict::Disjoint);

    // G-OV-14: negative stride a[::-2] vs a[1::2]
    // Odd length 9: a[::-2] = [8,6,4,2,0] (even indices), a[1::2] = [1,3,5,7] (odd) -> Disjoint.
    let odd_arr = NdArray::from_i64_slice(&[9], &(0..9i64).collect::<Vec<_>>(), &g).unwrap();
    let neg_odd = odd_arr.slice(&[range(None, None, -2)]).unwrap();
    let pos_odd = odd_arr.slice(&[range(Some(1), None, 2)]).unwrap();
    assert_eq!(o.analyze(&neg_odd, &pos_odd), OverlapVerdict::Disjoint);
    // Even length 10: a[::-2] = [9,7,5,3,1] matches a[1::2] = [1,3,5,7,9] -> ProvenOverlap.
    let even_arr = NdArray::from_i64_slice(&[10], &(0..10i64).collect::<Vec<_>>(), &g).unwrap();
    let neg_even = even_arr.slice(&[range(None, None, -2)]).unwrap();
    let pos_even = even_arr.slice(&[range(Some(1), None, 2)]).unwrap();
    assert!(matches!(
        o.analyze(&neg_even, &pos_even),
        OverlapVerdict::ProvenOverlap { .. }
    ));
}

#[test]
fn g_ov_15_to_21_2d_stencils_and_n01_n02() {
    let g = gov();
    let o = oracle();
    let rows = NdArray::from_i64_slice(&[4, 6], &(0..24i64).collect::<Vec<_>>(), &g).unwrap();

    // G-OV-15: a[:, ::2] vs a[:, 1::2] -> Disjoint
    let cols_even = rows.slice(&[SliceArg::FULL, range(None, None, 2)]).unwrap();
    let cols_odd = rows
        .slice(&[SliceArg::FULL, range(Some(1), None, 2)])
        .unwrap();
    assert_eq!(o.analyze(&cols_even, &cols_odd), OverlapVerdict::Disjoint);

    // G-OV-16: 2D checkerboard rows[::2, ::2] vs rows[1::2, 1::2] -> Disjoint
    let black = rows
        .slice(&[range(None, None, 2), range(None, None, 2)])
        .unwrap();
    let white = rows
        .slice(&[range(Some(1), None, 2), range(Some(1), None, 2)])
        .unwrap();
    assert_eq!(o.analyze(&black, &white), OverlapVerdict::Disjoint);

    // G-OV-17: a[:-1] vs a[1:] (N01) -> ProvenOverlap, ForwardSafe, assign_subview matches copy
    let mut v = NdArray::from_i64_slice(&[6], &[10, 20, 30, 40, 50, 60], &g).unwrap();
    let expected: Vec<i64> = {
        let vals = read_i64s(&v);
        let mut out = vals.clone();
        out[..5].copy_from_slice(&vals[1..6]);
        out
    };
    {
        let dst = v.slice(&[range(None, Some(-1), 1)]).unwrap();
        let src = v.slice(&[range(Some(1), None, 1)]).unwrap();
        assert!(matches!(
            o.analyze(&dst, &src),
            OverlapVerdict::ProvenOverlap { .. }
        ));
        assert_eq!(
            o.decide_copy(&dst, &src, OpAccessPattern::Elementwise),
            OverlapDecision::ForwardSafe
        );
    }
    v.assign_subview(&[range(None, Some(-1), 1)], &[range(Some(1), None, 1)])
        .unwrap();
    assert_eq!(read_i64s(&v), expected);

    // G-OV-18: a[1:] vs a[:-1] (N01) -> ProvenOverlap, BackwardSafe, assign_subview matches copy
    let mut v = NdArray::from_i64_slice(&[6], &[10, 20, 30, 40, 50, 60], &g).unwrap();
    let expected: Vec<i64> = {
        let vals = read_i64s(&v);
        let mut out = vals.clone();
        out[1..6].copy_from_slice(&vals[0..5]);
        out
    };
    {
        let dst = v.slice(&[range(Some(1), None, 1)]).unwrap();
        let src = v.slice(&[range(None, Some(-1), 1)]).unwrap();
        assert!(matches!(
            o.analyze(&dst, &src),
            OverlapVerdict::ProvenOverlap { .. }
        ));
        assert_eq!(
            o.decide_copy(&dst, &src, OpAccessPattern::Elementwise),
            OverlapDecision::BackwardSafe
        );
    }
    v.assign_subview(&[range(Some(1), None, 1)], &[range(None, Some(-1), 1)])
        .unwrap();
    assert_eq!(read_i64s(&v), expected);

    // G-OV-19: a vs a.T square matrix (N02) -> ProvenOverlap, MustStage
    let mat = NdArray::from_i64_slice(&[3, 3], &(1..=9i64).collect::<Vec<_>>(), &g).unwrap();
    let trans = mat.t().unwrap();
    assert!(matches!(
        o.analyze(&mat, &trans),
        OverlapVerdict::ProvenOverlap { .. }
    ));
    assert_eq!(
        o.decide_copy(&mat, &trans, OpAccessPattern::Elementwise),
        OverlapDecision::MustStage
    );
    // Staged assign_subview(a2 -> a) with transpose source: full-square identical layout is
    // translated through maps; verify staged op via dst = src.T on a fresh copy.
    {
        let mut m = NdArray::from_i64_slice(&[3, 3], &(1..=9i64).collect::<Vec<_>>(), &g).unwrap();
        let t_vals: Vec<i64> = {
            let src = m.t().unwrap();
            read_i64s(&src)
        };
        // Cannot alias two live handles through assign_with_overlap_guard; emulate staged op.
        let staged = m.t().unwrap().to_owned_contiguous().unwrap();
        assert_eq!(read_i64s(&staged), t_vals);
        // Level 3 verdict confirmed MustStage above; validate a + a.T semantics via staged copy.
        let orig: Vec<i64> = read_i64s(&m);
        let sum: Vec<i64> = orig.iter().zip(t_vals.iter()).map(|(x, y)| x + y).collect();
        assert_eq!(sum, vec![2, 6, 10, 6, 10, 14, 10, 14, 18]);
        // Confirm assign_with_overlap_guard refuses same-buffer two-handle aliasing (no detach).
        let alias = m.t().unwrap();
        let err_guard = assign_with_overlap_guard(&mut m, &alias, &o).unwrap_err();
        assert_eq!(err_guard.code(), ErrorCode::MemBufferExported);
    }

    // G-OV-20: a vs a.T on 1x1 matrix -> ExactIdentical (L1b bounding box / L2 equality)
    let one = NdArray::from_i64_slice(&[1, 1], &[42], &g).unwrap();
    let one_t = one.t().unwrap();
    assert_eq!(o.analyze(&one, &one_t), OverlapVerdict::ExactIdentical);

    // G-OV-21: sliding_window_view(3) overlapping windows w[0] vs w[1] -> ProvenOverlap
    let base = NdArray::from_i64_slice(&[8], &(0..8i64).collect::<Vec<_>>(), &g).unwrap();
    let win = base.sliding_window_view(3, 0).unwrap(); // shape [6, 3]
    let w0 = win.slice(&[SliceArg::Index(0)]).unwrap();
    let w1 = win.slice(&[SliceArg::Index(1)]).unwrap();
    assert!(matches!(
        o.analyze(&w0, &w1),
        OverlapVerdict::ProvenOverlap { .. }
    ));
}

#[test]
fn g_ov_22_to_24_budget_exhaustion_strict_and_errors() {
    let g = gov();

    // G-OV-22: max_nodes = 1 on adversarial high-rank coprime strides -> UnknownBudgetExhausted
    let n = 512usize;
    let arr = NdArray::zeros(&[n], DType::U8, &g).unwrap();
    // shape [4,4,4,4] with odd coprime strides (3, 11, 23, 47) -> no coalescing, M = 8 terms
    let a = stride_view(&arr, &[4, 4, 4, 4], &[3, 11, 23, 47], 0);
    let b = stride_view(&arr, &[4, 4, 4, 4], &[5, 13, 29, 53], 7);
    let strict_oracle = DiophantineOracle::with_config(DiophantineConfig { max_nodes: 1 });
    let verdict = strict_oracle.analyze(&a, &b);
    let _ = &verdict;
    assert!(
        matches!(verdict, OverlapVerdict::UnknownBudgetExhausted { .. }),
        "expected UnknownBudgetExhausted, got {verdict:?}"
    );
    assert_eq!(
        strict_oracle.check_overlap(&a, &b),
        OverlapStatus::MaybeOverlap
    );

    // Strict in-place refuses with E0226 when the budget is exhausted.
    let mut dst_buf = NdArray::from_i64_slice(&[4, 4, 4, 4], &vec![0i64; 256], &g).unwrap();
    let src_view = {
        let _ = (&a, &b);
        // 8-byte elements with 4-D coprime strides sharing dst_buf's buffer via from_parts.
        let raw_dst = dst_buf.raw_buffer().clone();
        NdArray::from_parts(
            raw_dst,
            8,
            &[4, 4, 4, 4],
            &[3 * 8, 11 * 8, 23 * 8, 47 * 8],
            DType::I64,
            true,
            None,
            Arc::clone(&g),
        )
        .unwrap()
    };
    let err = assign_inplace_strict(&mut dst_buf, &src_view, &strict_oracle).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayOverlapSolverExhausted);

    // G-OV-23: assign_inplace_strict on a vs a.T returns E0215
    let mat = NdArray::from_i64_slice(&[3, 3], &(1..=9i64).collect::<Vec<_>>(), &g).unwrap();
    let mut dst = NdArray::zeros(&[3, 3], DType::I64, &g).unwrap();
    // Make dst and src share layout semantics but distinct buffer to reach the overlap check:
    // Instead test same-buffer refusal via direct matrix view on dst where possible.
    // Build a shared-buffer square matrix where dst=dst (full) and src=dst.T.
    let mut shared = NdArray::from_i64_slice(&[3, 3], &(1..=9i64).collect::<Vec<_>>(), &g).unwrap();
    let shared_t = shared.t().unwrap();
    let err23 = assign_inplace_strict(&mut shared, &shared_t, &oracle()).unwrap_err();
    // Exact-identical false, proven overlap, no directional safe copy -> E0215 before export check
    assert_eq!(err23.code(), ErrorCode::ArrayOverlappingInPlace);
    let _ = (&mut dst, &mat);

    // G-OV-24: assign_subview on read-only view / externally exported buffer
    let ro = NdArray::from_i64_slice(&[4], &[1, 2, 3, 4], &g)
        .unwrap()
        .slice(&[SliceArg::FULL])
        .unwrap();
    let mut ro_mut = ro
        .view_with_layout(ro.byte_offset(), ro.shape(), ro.strides(), false)
        .unwrap();
    let err24 = ro_mut
        .assign_subview(&[range(Some(0), Some(2), 1)], &[range(Some(2), Some(4), 1)])
        .unwrap_err();
    assert_eq!(err24.code(), ErrorCode::ArrayReadOnlyView);

    let mut exported = NdArray::from_i64_slice(&[4], &[1, 2, 3, 4], &g).unwrap();
    let lease = exported.raw_buffer().begin_export_ro().unwrap();
    let err24b = exported
        .assign_subview(&[range(Some(0), Some(2), 1)], &[range(Some(2), Some(4), 1)])
        .unwrap_err();
    assert_eq!(err24b.code(), ErrorCode::MemBufferExported);
    drop(lease);
}

#[test]
fn g_ov_25_interval_overlap_index_matches_naive() {
    let g = gov();
    let o = oracle();
    // 4 buffers, 32 arrays with a mix of slices and overlaps.
    let bufs: Vec<NdArray> = (0..4)
        .map(|_| NdArray::from_i64_slice(&[32], &(0..32i64).collect::<Vec<_>>(), &g).unwrap())
        .collect();
    let mut arrays: Vec<NdArray> = Vec::new();
    for (bi, buf) in bufs.iter().enumerate() {
        for k in 0..8usize {
            let start = (k * 3 + bi) % 24;
            let end = (start + 4).min(32);
            let view = buf
                .slice(&[range(Some(start as isize), Some(end as isize), 1)])
                .unwrap();
            arrays.push(view);
        }
    }
    let refs: Vec<&NdArray> = arrays.iter().collect();
    let index = IntervalOverlapIndex::from_arrays(&refs).unwrap();
    let target = refs[0];
    let bbox = index.query_bbox_overlaps(target);
    let exact = index.query_exact_overlaps(target, &refs, &o);

    // Naive pairwise reference.
    let mut naive_bbox = Vec::new();
    for (i, arr) in refs.iter().enumerate() {
        if arr.raw_buffer().ptr_eq(target.raw_buffer())
            && o.analyze(target, arr) != OverlapVerdict::Disjoint
        {
            naive_bbox.push(i);
        }
    }
    assert_eq!(exact, naive_bbox);
    // Every exact overlap must also be a bbox candidate.
    for &i in &exact {
        assert!(bbox.contains(&i));
    }
    // Self-target is included.
    assert!(exact.contains(&0));
}

// ---------------------------------------------------------------------------
// G-OV-26: BruteForceByteSet property torture (2,000 random view pairs)
// ---------------------------------------------------------------------------

/// Computes the exact set of byte addresses touched by a strided view.
fn brute_force_byte_set(
    buf_len: usize,
    offset: usize,
    shape: &[usize],
    strides: &[isize],
    item_size: usize,
) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    if shape.contains(&0) {
        return out;
    }
    if shape.is_empty() {
        for b in 0..item_size {
            out.insert(offset + b);
        }
        return out;
    }
    let mut coords = vec![0usize; shape.len()];
    loop {
        let mut acc = offset as i128;
        for (&c, &s) in coords.iter().zip(strides.iter()) {
            acc += (c as i128) * (s as i128);
        }
        let base = usize::try_from(acc).unwrap();
        for b in 0..item_size {
            if base + b < buf_len {
                out.insert(base + b);
            }
        }
        // advance
        let mut done = false;
        for i in (0..shape.len()).rev() {
            coords[i] += 1;
            if coords[i] < shape[i] {
                done = true;
                break;
            }
            coords[i] = 0;
        }
        if !done {
            break;
        }
    }
    out
}

/// Builds a random valid view (shape, strides, offset) inside a buffer of `buf_len` bytes.
fn gen_random_view(
    rng: &mut SplitMix64,
    buf_len: usize,
    item_size: usize,
) -> (Vec<usize>, Vec<isize>, usize) {
    let rank = rng.gen_range(6); // 0..=5
    let mut shape = Vec::with_capacity(rank);
    let mut strides = Vec::with_capacity(rank);
    for _ in 0..rank {
        let dim = rng.gen_range(7); // 0..=6
        shape.push(dim);
    }
    // Choose strides from a small set of multiples of item_size so they fit the buffer.
    let max_stride = (buf_len / item_size.max(1)).max(1);
    for _ in 0..rank {
        let choice = rng.gen_range(7);
        let mag = match choice {
            0 => 0isize,
            1 => item_size as isize,
            2 => 2 * item_size as isize,
            3 => 3 * item_size as isize,
            4 => 4 * item_size as isize,
            5 => (2 * item_size) as isize,
            _ => ((1 + rng.gen_range(max_stride.max(1))) * item_size) as isize,
        };
        let signed = if rng.gen_range(2) == 0 { mag } else { -mag };
        strides.push(signed);
    }
    // Pick offset inside buffer and ensure min >= 0, max_excl <= buf_len.
    let mut min_rel: i128 = 0;
    let mut max_rel: i128 = 0;
    for (&dim, &st) in shape.iter().zip(strides.iter()) {
        if dim == 0 {
            return (shape, strides, rng.gen_range(buf_len + 1));
        }
        if dim == 1 || st == 0 {
            continue;
        }
        let delta = (dim as i128 - 1) * (st as i128);
        if delta >= 0 {
            max_rel += delta;
        } else {
            min_rel += delta;
        }
    }
    let needed = max_rel - min_rel + item_size as i128;
    if needed > buf_len as i128 {
        // Fallback: broadcast-style zero strides always fit any buffer and keep the oracle
        // exercised on multi-term zero-stride inputs.
        let n = shape.len();
        let _ = n;
        return (shape, vec![0isize; strides.len()], 0);
    }
    let lo = (-min_rel).max(0);
    let hi = (buf_len as i128 - max_rel - item_size as i128).max(lo);
    let span = (hi - lo + 1).max(1) as usize;
    let off = lo as usize + rng.gen_range(span);
    (shape, strides, off.min(buf_len))
}

#[test]
fn g_ov_26_brute_force_byte_set_soundness_2000() {
    let g = gov();
    let o = oracle();
    let mut rng = SplitMix64::from_env();
    let buf_len = 128usize;
    let raw = NdArray::zeros(&[buf_len], DType::U8, &g).unwrap();

    let widths = [1usize, 2, 4, 8];
    let dtypes = [DType::U8, DType::U16, DType::U32, DType::F64];

    #[cfg(miri)]
    let cases = 60usize;
    #[cfg(not(miri))]
    let cases = 2_000usize;

    let mut checked_overlap = 0usize;

    for case in 0..cases {
        let wa_idx = rng.gen_range(widths.len());
        let wb_idx = rng.gen_range(widths.len());
        let wa = widths[wa_idx];
        let wb = widths[wb_idx];
        let (shape_a, strides_a, off_a) = gen_random_view(&mut rng, buf_len, wa);
        let (shape_b, strides_b, off_b) = gen_random_view(&mut rng, buf_len, wb);
        let view_a = cross_dtype_view(&raw, off_a, &shape_a, &strides_a, dtypes[wa_idx].clone());
        let view_b = cross_dtype_view(&raw, off_b, &shape_b, &strides_b, dtypes[wb_idx].clone());

        let set_a = brute_force_byte_set(buf_len, off_a, &shape_a, &strides_a, wa);
        let set_b = brute_force_byte_set(buf_len, off_b, &shape_b, &strides_b, wb);
        let brute_overlap = !set_a.is_disjoint(&set_b);

        let verdict = o.analyze(&view_a, &view_b);
        match verdict {
            OverlapVerdict::Disjoint => {
                assert!(
                    !brute_overlap,
                    "case {case}: FALSE DISJOINT! shape_a={shape_a:?} strides_a={strides_a:?} off_a={off_a} w_a={wa}; shape_b={shape_b:?} strides_b={strides_b:?} off_b={off_b} w_b={wb}"
                );
            }
            OverlapVerdict::ProvenOverlap { byte_a, byte_b } => {
                checked_overlap += 1;
                // Witness must be a genuine overlapping byte pair.
                let a_touches: Vec<usize> = (byte_a..byte_a + wa).collect();
                let b_touches: Vec<usize> = (byte_b..byte_b + wb).collect();
                let real_a: BTreeSet<usize> = a_touches
                    .iter()
                    .copied()
                    .filter(|b| set_a.contains(b))
                    .collect();
                let real_b: BTreeSet<usize> = b_touches
                    .iter()
                    .copied()
                    .filter(|b| set_b.contains(b))
                    .collect();
                assert!(
                    real_a.iter().any(|b| real_b.contains(b)),
                    "case {case}: invalid witness byte_a={byte_a} byte_b={byte_b} shape_a={shape_a:?} strides_a={strides_a:?} off_a={off_a} w_a={wa} shape_b={shape_b:?} strides_b={strides_b:?} off_b={off_b} w_b={wb}"
                );
            }
            OverlapVerdict::ExactIdentical => {
                checked_overlap += 1;
                assert!(brute_overlap);
            }
            OverlapVerdict::UnknownBudgetExhausted { .. } => {
                // Sound conservative fallback; never counted as a false `Disjoint`.
            }
        }
    }
    #[cfg(miri)]
    let min_overlap = 5usize;
    #[cfg(not(miri))]
    let min_overlap = 50usize;
    assert!(
        checked_overlap >= min_overlap,
        "expected substantial overlap coverage, got {checked_overlap}"
    );
}

#[test]
fn n01_aliased_shifts_match_logical_copy() {
    let g = gov();
    let base: Vec<i64> = (0..12).collect();

    // Forward shift: a[:-1] = a[1:]
    let mut fwd = NdArray::from_i64_slice(&[12], &base, &g).unwrap();
    fwd.assign_subview(&[range(None, Some(-1), 1)], &[range(Some(1), None, 1)])
        .unwrap();
    let mut expected_fwd = base.clone();
    expected_fwd[..11].copy_from_slice(&base[1..]);
    assert_eq!(read_i64s(&fwd), expected_fwd);

    // Backward shift: a[1:] = a[:-1]
    let mut bwd = NdArray::from_i64_slice(&[12], &base, &g).unwrap();
    bwd.assign_subview(&[range(Some(1), None, 1)], &[range(None, Some(-1), 1)])
        .unwrap();
    let mut expected_bwd = base.clone();
    expected_bwd[1..].copy_from_slice(&base[..11]);
    assert_eq!(read_i64s(&bwd), expected_bwd);

    // Stepped shift: a[2:] = a[:-2][step 2]? Use a[::2] <- a[1::2] (disjoint) then compare.
    let mut stepped = NdArray::from_i64_slice(&[10], &(0..10i64).collect::<Vec<_>>(), &g).unwrap();
    stepped
        .assign_subview(&[range(None, None, 2)], &[range(Some(1), None, 2)])
        .unwrap();
    let mut expected_stepped: Vec<i64> = (0..10).collect();
    let src_vals: Vec<i64> = (1..10).step_by(2).collect();
    for (i, v) in src_vals.into_iter().enumerate() {
        expected_stepped[i * 2] = v;
    }
    assert_eq!(read_i64s(&stepped), expected_stepped);
}

#[test]
fn n02_transpose_staged_equals_elementwise_sum() {
    let g = gov();
    let vals: Vec<i64> = (1..=9).collect();
    let mat = NdArray::from_i64_slice(&[3, 3], &vals, &g).unwrap();
    let trans = mat.t().unwrap();
    let o = oracle();
    assert_eq!(
        o.decide_copy(&mat, &trans, OpAccessPattern::Elementwise),
        OverlapDecision::MustStage
    );
    let staged_t = trans.to_owned_contiguous().unwrap();
    let base = read_i64s(&mat);
    let tv = read_i64s(&staged_t);
    let sum: Vec<i64> = base.iter().zip(tv.iter()).map(|(a, b)| a + b).collect();
    assert_eq!(sum, vec![2, 6, 10, 6, 10, 14, 10, 14, 18]);
}

#[test]
fn assign_with_overlap_guard_distinct_buffers_and_exports() {
    let g = gov();
    let o = oracle();
    let src = NdArray::from_f64_slice(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &g).unwrap();
    let mut dst = NdArray::zeros(&[2, 3], DType::F64, &g).unwrap();
    assign_with_overlap_guard(&mut dst, &src, &o).unwrap();
    assert_eq!(read_f64s(&dst), read_f64s(&src));

    // Non-elementwise exact identical is refused via exposed API? `assign_with_overlap_guard`
    // uses Elementwise, so identical view between distinct handles is fine; test frozen refusal.
    let mut frozen = NdArray::zeros(&[2, 3], DType::F64, &g).unwrap();
    frozen.raw_buffer().freeze_readonly();
    let err = assign_with_overlap_guard(&mut frozen, &src, &o).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBufferExported);

    // Exported destination refused with E0106.
    let mut exported = NdArray::zeros(&[2, 3], DType::F64, &g).unwrap();
    let lease = exported.raw_buffer().begin_export_ro().unwrap();
    let err = assign_with_overlap_guard(&mut exported, &src, &o).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBufferExported);
    drop(lease);

    // Dtype mismatch rejected.
    let src_u8 = NdArray::zeros(&[2, 3], DType::U8, &g).unwrap();
    let err = assign_with_overlap_guard(&mut dst, &src_u8, &o).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayUnsupportedDTypeForOp);

    // Shape mismatch rejected.
    let src_bad = NdArray::zeros(&[3, 2], DType::F64, &g).unwrap();
    let err = assign_with_overlap_guard(&mut dst, &src_bad, &o).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayBroadcastMismatch);

    // Endianness mismatch rejected (f4 native vs big-endian f4).
    let be_dtype = DType::scalar_with_order(ScalarKind::Float32, ByteOrder::Big);
    let src_be = NdArray::zeros(&[2, 3], be_dtype, &g).unwrap();
    let mut dst_native = NdArray::zeros(&[2, 3], DType::F32, &g).unwrap();
    let err = assign_with_overlap_guard(&mut dst_native, &src_be, &o).unwrap_err();
    assert_eq!(err.code(), ErrorCode::ArrayUnsupportedDTypeForOp);

    // Empty arrays succeed immediately.
    let mut empty_dst = NdArray::zeros(&[0], DType::F64, &g).unwrap();
    let empty_src = NdArray::zeros(&[0], DType::F64, &g).unwrap();
    assign_with_overlap_guard(&mut empty_dst, &empty_src, &o).unwrap();
}

#[test]
fn n12_non_elementwise_same_view_requires_staging() {
    let g = gov();
    let a = NdArray::from_f64_slice(&[2, 2], &[1.0, 2.0, 3.0, 4.0], &g).unwrap();
    let o = oracle();
    assert_eq!(
        o.decide_copy(&a, &a, OpAccessPattern::NonElementwise),
        OverlapDecision::MustStage
    );
    // Elementwise identical view is a no-op.
    let mut dst = a.clone();
    let before = read_f64s(&dst);
    assign_inplace_strict(&mut dst, &a, &o).unwrap();
    assert_eq!(read_f64s(&dst), before);
    assign_with_overlap_guard(&mut dst, &a, &o).unwrap();
    assert_eq!(read_f64s(&dst), before);
}

#[test]
fn strict_inplace_disjoint_and_directional_paths() {
    let g = gov();
    let o = oracle();
    let src = NdArray::from_i64_slice(&[4], &[1, 2, 3, 4], &g).unwrap();
    let mut dst = NdArray::zeros(&[4], DType::I64, &g).unwrap();
    assign_inplace_strict(&mut dst, &src, &o).unwrap();
    assert_eq!(read_i64s(&dst), vec![1, 2, 3, 4]);

    // Directional safe copy through assign_inplace_strict: two live handles sharing a
    // buffer are refused with E0106 even when ForwardSafe (use assign_subview for in-place).
    let arr = NdArray::from_i64_slice(&[8], &(0..8i64).collect::<Vec<_>>(), &g).unwrap();
    let d = arr.slice(&[range(None, Some(-1), 1)]).unwrap();
    let s = arr.slice(&[range(Some(1), None, 1)]).unwrap();
    assert_eq!(
        o.decide_copy(&d, &s, OpAccessPattern::Elementwise),
        OverlapDecision::ForwardSafe
    );
    let mut dst_handle = arr.slice(&[range(Some(0), Some(7), 1)]).unwrap();
    let err = assign_inplace_strict(&mut dst_handle, &s, &o).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBufferExported);
}

#[test]
fn assign_subview_negative_stride_normalizes_source_and_dest() {
    let g = gov();
    // Reversing self in place via a[::-1] = a copy is self-identical; instead use shift on
    // reversed views: a[1:] = a[:-1] then verify reversed destination semantics.
    let base: Vec<i64> = (0..8).collect();
    let mut arr = NdArray::from_i64_slice(&[8], &base, &g).unwrap();
    // Destination a[7::-1] (indices 7..0, 7 elements) <- source a[6::-1] (indices 6..0)
    // Logical mapping: dst[k] = a[7-k], src[k] = a[6-k]; after copy a[7-k] = a[6-k].
    arr.assign_subview(&[range(Some(7), Some(0), -1)], &[range(Some(6), None, -1)])
        .unwrap();
    let out = read_i64s(&arr);
    let mut expected = base.clone();
    for k in 0..7 {
        let d = 7 - k;
        let s = 6 - k;
        expected[d] = base[s];
    }
    assert_eq!(out, expected);
}

#[test]
fn def_f2_006_two_term_euclidean_exact_and_range() {
    let g = gov();
    let o = oracle();

    // Small coprime sanity check (always runs including Miri).
    let small_buf = NdArray::zeros(&[157 * 20], DType::U8, &g).unwrap();
    let a_sm = stride_view(&small_buf, &[20], &[150], 0);
    let b_sm = stride_view(&small_buf, &[20], &[157], 1);
    assert_eq!(o.analyze(&a_sm, &b_sm), OverlapVerdict::Disjoint);

    // Full DEF-F2-006 repros: 15000/15007 overlaps at (i=12863, j=12857); 19999/20003 is disjoint.
    #[cfg(not(miri))]
    {
        {
            let buf_ov = NdArray::zeros(&[225_090_000], DType::U8, &g).unwrap();
            let a = stride_view(&buf_ov, &[15_000], &[15_000], 0);
            let b = stride_view(&buf_ov, &[15_000], &[15_007], 1);
            match o.analyze(&a, &b) {
                OverlapVerdict::ProvenOverlap { byte_a, byte_b } => {
                    assert_eq!(byte_a, 15_000 * 12_863);
                    assert_eq!(byte_b, 1 + 15_007 * 12_857);
                    assert_eq!(byte_a, byte_b);
                }
                other => panic!("expected ProvenOverlap for 15000/15007, got {other:?}"),
            }
        }
        {
            let buf_dis = NdArray::zeros(&[300_050_000], DType::U8, &g).unwrap();
            let a = stride_view(&buf_dis, &[15_000], &[19_999], 0);
            let b = stride_view(&buf_dis, &[15_000], &[20_003], 1);
            assert_eq!(o.analyze(&a, &b), OverlapVerdict::Disjoint);
        }
    }

    // Randomized 2-term byte-width-aware brute-force verification (w = 1, 4, 8, 16).
    let mut rng = SplitMix64::from_env();
    let buf_len = 2048usize;
    let raw = NdArray::zeros(&[buf_len], DType::U8, &g).unwrap();
    let widths = [1usize, 4, 8, 16];
    let dtypes = [
        DType::U8,
        DType::U32,
        DType::F64,
        DType::scalar_native(ScalarKind::Complex128),
    ];
    #[cfg(miri)]
    let cases = 40usize;
    #[cfg(not(miri))]
    let cases = 500usize;

    for case in 0..cases {
        let wi = rng.gen_range(widths.len());
        let wj = rng.gen_range(widths.len());
        let wa = widths[wi];
        let wb = widths[wj];
        let n0 = 1 + rng.gen_range(24);
        let n1 = 1 + rng.gen_range(24);
        let c0 = 1 + rng.gen_range(60);
        let c1 = 1 + rng.gen_range(60);
        if (n0 - 1) * c0 + wa > buf_len || (n1 - 1) * c1 + wb > buf_len {
            continue;
        }
        let max_off_a = buf_len - ((n0 - 1) * c0 + wa);
        let max_off_b = buf_len - ((n1 - 1) * c1 + wb);
        let off_a = rng.gen_range(max_off_a + 1);
        let off_b = rng.gen_range(max_off_b + 1);
        let va = cross_dtype_view(&raw, off_a, &[n0], &[c0 as isize], dtypes[wi].clone());
        let vb = cross_dtype_view(&raw, off_b, &[n1], &[c1 as isize], dtypes[wj].clone());
        let set_a = brute_force_byte_set(buf_len, off_a, &[n0], &[c0 as isize], wa);
        let set_b = brute_force_byte_set(buf_len, off_b, &[n1], &[c1 as isize], wb);
        let expected_overlap = !set_a.is_disjoint(&set_b);
        match o.analyze(&va, &vb) {
            OverlapVerdict::Disjoint => {
                assert!(
                    !expected_overlap,
                    "2-term case {case}: false Disjoint c0={c0} c1={c1} n0={n0} n1={n1} off_a={off_a} off_b={off_b} wa={wa} wb={wb}"
                );
            }
            OverlapVerdict::ProvenOverlap { byte_a, byte_b } => {
                assert!(expected_overlap, "2-term case {case}: false overlap");
                let hit = (byte_a..byte_a + wa).any(|ba| ba >= byte_b && ba < byte_b + wb);
                assert!(hit, "2-term case {case}: invalid witness {byte_a}/{byte_b}");
                assert!(set_a.contains(&byte_a) && set_b.contains(&byte_b));
            }
            OverlapVerdict::ExactIdentical => assert!(expected_overlap),
            OverlapVerdict::UnknownBudgetExhausted { nodes_visited } => {
                panic!("2-term case {case}: unexpectedly exhausted ({nodes_visited} nodes)");
            }
        }
    }
}

#[test]
fn def_f2_007_011_013_governed_stage_shared_subview_and_empty_index() {
    // DEF-F2-007: MustStage staging buffer is governed by MemoryGovernor (E0105).
    let tight = Arc::new(MemoryGovernor::new(1024));
    let mut mat =
        NdArray::from_i64_slice(&[8, 8], &(0..64i64).collect::<Vec<_>>(), &tight).unwrap();
    // Used: 512 B (8x8x8 B). Overlapping 7x7 subview staging needs 392 B (448 B aligned) -> fits.
    // Tighten limit to 576 B so staging 448 B fails with E0105.
    tight.set_limit(576);
    let err_stage = mat
        .assign_subview(
            &[range(Some(0), Some(7), 1), range(Some(0), Some(7), 1)],
            &[range(Some(1), Some(8), 1), range(Some(1), Some(8), 1)],
        )
        .unwrap_err();
    assert_eq!(err_stage.code(), ErrorCode::MemBudgetExceeded);

    // DEF-F2-011: assign_subview rejects shared handles (strong_count > 1) instead of COW-detaching.
    let g = gov();
    let parent = NdArray::from_i64_slice(&[6], &[0, 1, 2, 3, 4, 5], &g).unwrap();
    let mut sub = parent.slice(&[SliceArg::FULL]).unwrap();
    let err_shared = sub
        .assign_subview(&[range(Some(0), Some(2), 1)], &[range(Some(2), Some(4), 1)])
        .unwrap_err();
    assert_eq!(err_shared.code(), ErrorCode::MemBufferExported);
    assert_eq!(read_i64s(&parent), vec![0, 1, 2, 3, 4, 5]);

    // DEF-F2-013: IntervalOverlapIndex skips empty arrays and matches naive with early-exit index.
    let base = NdArray::from_i64_slice(&[32], &(0..32i64).collect::<Vec<_>>(), &g).unwrap();
    let empty = base.slice(&[range(Some(4), Some(4), 1)]).unwrap();
    let v0 = base.slice(&[range(Some(0), Some(4), 1)]).unwrap();
    let v1 = base.slice(&[range(Some(2), Some(10), 1)]).unwrap();
    let v2 = base.slice(&[range(Some(20), Some(24), 1)]).unwrap();
    let refs = [&empty, &v0, &v1, &v2];
    let index = IntervalOverlapIndex::from_arrays(&refs).unwrap();
    assert_eq!(index.query_bbox_overlaps(&empty), Vec::<usize>::new());
    assert_eq!(index.query_bbox_overlaps(&v0), vec![1, 2]);
    assert_eq!(index.query_bbox_overlaps(&v2), vec![3]);
    assert_eq!(
        index.query_exact_overlaps(&v1, &refs, &oracle()),
        vec![1, 2]
    );
}
