//! Deterministic property-based torture tests across ranks `0..=10`, empty dims, and strides.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::sync::Arc;

use bopix_array::{NdArray, OverlapStatus, SliceArg, check_overlap_l1_l2};
use bopix_dtype::DType;
use bopix_mem::MemoryGovernor;

use common::SplitMix64;

#[test]
fn property_layout_invariants_ranks_0_to_10() {
    let mut rng = SplitMix64::from_env();
    let gov = Arc::new(MemoryGovernor::unlimited());

    #[cfg(miri)]
    let cases = 24usize;
    #[cfg(not(miri))]
    let cases = 300usize;

    for _ in 0..cases {
        let shape = rng.gen_shape(10, true);
        let arr = NdArray::zeros(&shape, DType::I64, &gov).unwrap();
        arr.validate_invariants().unwrap();
        assert_eq!(arr.is_inline_layout(), shape.len() <= 8);

        let rev = arr.transpose().unwrap();
        rev.validate_invariants().unwrap();
        let back = rev.transpose().unwrap();
        assert_eq!(back.shape(), shape.as_slice());

        if !shape.is_empty() {
            let flipped = arr.flip(0).unwrap();
            flipped.validate_invariants().unwrap();
            assert_eq!(flipped.flip(0).unwrap().shape(), shape.as_slice());
        }

        let flat = arr.flatten().unwrap();
        flat.validate_invariants().unwrap();
        assert_eq!(flat.ndim(), 1);
        assert_eq!(flat.shape()[0], arr.numel().unwrap());

        assert!(matches!(
            check_overlap_l1_l2(&arr, &rev),
            OverlapStatus::Disjoint | OverlapStatus::ExactIdentical | OverlapStatus::MaybeOverlap
        ));
    }
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn property_slice_reverse_roundtrip_and_reshape() {
    let mut rng = SplitMix64::from_env();
    let gov = Arc::new(MemoryGovernor::unlimited());

    #[cfg(miri)]
    let cases = 20usize;
    #[cfg(not(miri))]
    let cases = 200usize;

    for _ in 0..cases {
        let shape = rng.gen_shape(4, false);
        let numel: usize = shape.iter().product();
        let data: Vec<i64> = (0..numel).map(|i| i64::try_from(i).unwrap()).collect();
        let arr = NdArray::from_i64_slice(&shape, &data, &gov).unwrap();

        if !shape.is_empty() {
            let rev_args = vec![SliceArg::Range {
                start: None,
                stop: None,
                step: -1,
            }];
            let r1 = arr.slice(&rev_args).unwrap();
            let r2 = r1.slice(&rev_args).unwrap();
            assert_eq!(
                r2.to_logical_bytes().unwrap(),
                arr.to_logical_bytes().unwrap()
            );
        }

        let flat = arr.ravel().unwrap();
        assert_eq!(
            flat.to_logical_bytes().unwrap(),
            arr.to_logical_bytes().unwrap()
        );
        let signed: Vec<isize> = shape.iter().map(|&d| isize::try_from(d).unwrap()).collect();
        let restored = flat.reshape(&signed).unwrap();
        assert_eq!(restored.shape(), shape.as_slice());
        assert_eq!(
            restored.to_logical_bytes().unwrap(),
            arr.to_logical_bytes().unwrap()
        );
    }
    assert_eq!(gov.stats().used_bytes, 0);
}
