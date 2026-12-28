//! G-IT-32 property test: 500 random strided/broadcast/transposed views across the three-speed
//! dispatch compared bit-for-bit against the scalar reference kernels.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop
)]

mod common;

use std::sync::Arc;

use bopix_array::{DiophantineOracle, NdArray, SliceArg, broadcast_shapes};
use bopix_dtype::DType;
use bopix_iter::{BinaryKernel, CoalescedPlan, InnerDispatch, RefBinary, ufunc_binary};
use bopix_mem::MemoryGovernor;

use common::SplitMix64;

const CASES: usize = 500;

fn gen_shape(rng: &mut SplitMix64, rank: usize) -> Vec<usize> {
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        let pick = rng.gen_range(6);
        let dim = match pick {
            0 | 4 => 1,
            1 | 5 => 2,
            2 => 3,
            _ => 4,
        };
        shape.push(dim);
    }
    shape
}

fn random_view(rng: &mut SplitMix64, g: &Arc<MemoryGovernor>, is_int: bool) -> Option<NdArray> {
    let rank = rng.gen_range(4);
    let shape = gen_shape(rng, rank);
    let numel: usize = shape.iter().product();
    let mut arr = if is_int {
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            let raw = i64::try_from(rng.gen_range(17)).unwrap_or(0) - 8;
            data.push(raw);
        }
        NdArray::from_i64_slice(&shape, &data, g).ok()?
    } else {
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            let bits = rng.next_u64();
            let frac = ((bits >> 11) as f64) / ((1u64 << 53) as f64);
            let mut value = (frac * 16.0 - 8.0).round();
            if value == 0.0 {
                value = 1.0;
            }
            data.push(value);
        }
        NdArray::from_f64_slice(&shape, &data, g).ok()?
    };

    let op_count = rng.gen_range(4);
    for _ in 0..op_count {
        match rng.gen_range(5) {
            0 => {
                if arr.ndim() > 0 {
                    let axis = rng.gen_range(arr.ndim()) as isize;
                    arr = arr.flip(axis).ok()?;
                }
            }
            1 => {
                arr = arr.transpose().ok()?;
            }
            2 => {
                let axis = rng.gen_range(arr.ndim() + 1) as isize;
                arr = arr.expand_dims(axis).ok()?;
            }
            3 => {
                let mut target = arr.shape().to_vec();
                let mut changed = false;
                for axis in 0..target.len() {
                    if target[axis] == 1 && rng.gen_range(2) == 0 {
                        target[axis] = 2 + rng.gen_range(3);
                        changed = true;
                    }
                }
                if changed {
                    arr = arr.broadcast_to(&target).ok()?;
                }
            }
            _ => {
                if arr.ndim() > 0 {
                    let axis = rng.gen_range(arr.ndim());
                    let dim = arr.shape()[axis];
                    if dim >= 2 {
                        let step = if rng.gen_range(2) == 0 {
                            2isize
                        } else {
                            -1isize
                        };
                        let mut args = vec![SliceArg::FULL; arr.ndim()];
                        args[axis] = SliceArg::Range {
                            start: None,
                            stop: None,
                            step,
                        };
                        arr = arr.slice(&args).ok()?;
                    }
                }
            }
        }
    }
    Some(arr)
}

#[test]
fn g_it_32_property_500_cases_three_speed_vs_scalar_ref() {
    let g = Arc::new(MemoryGovernor::unlimited());
    let oracle = DiophantineOracle::default_oracle();
    let mut rng = SplitMix64::new(common::DEFAULT_SEED);
    let ops = [
        RefBinary::Add,
        RefBinary::Sub,
        RefBinary::Mul,
        RefBinary::Div,
        RefBinary::Min,
        RefBinary::Max,
    ];
    let mut contiguous = 0usize;
    let mut splat = 0usize;
    let mut l1 = 0usize;
    let mut completed = 0usize;

    while completed < CASES {
        let is_int = completed % 2 == 1;
        let Some(lhs) = random_view(&mut rng, &g, is_int) else {
            continue;
        };
        let Some(rhs) = random_view(&mut rng, &g, is_int) else {
            continue;
        };
        let Ok(target_shape) = broadcast_shapes(lhs.shape(), rhs.shape(), "property_iter") else {
            continue;
        };
        let op = ops[completed % ops.len()];
        let dtype = if is_int { DType::I64 } else { DType::F64 };

        let template = NdArray::zeros(&target_shape, dtype.clone(), &g).unwrap();
        let plan = CoalescedPlan::build(&[&lhs, &rhs, &template], true, None).unwrap();
        match plan.dispatch {
            InnerDispatch::ContiguousFastPath => contiguous += 1,
            InnerDispatch::BroadcastSplat => splat += 1,
            InnerDispatch::L1BufferedGatherScatter { .. } => l1 += 1,
            InnerDispatch::Empty | InnerDispatch::Scalar => {}
        }

        let lhs_b = lhs.broadcast_to(&target_shape).unwrap();
        let rhs_b = rhs.broadcast_to(&target_shape).unwrap();
        let lhs_bytes = lhs_b.to_logical_bytes().unwrap();
        let rhs_bytes = rhs_b.to_logical_bytes().unwrap();
        let item_size = dtype.item_size().unwrap();
        let numel = lhs_b.numel().unwrap();
        assert_eq!(numel * item_size, lhs_bytes.len());
        let mut expected = vec![0u8; numel * item_size];
        for idx in 0..numel {
            let start = idx * item_size;
            let end = start + item_size;
            op.apply_contig(
                &lhs_bytes[start..end],
                &rhs_bytes[start..end],
                &mut expected[start..end],
                1,
                &dtype,
            )
            .unwrap();
        }

        let result = ufunc_binary(&op, &lhs, &rhs, None, &oracle).unwrap();
        assert_eq!(result.shape(), target_shape.as_slice());
        assert_eq!(result.to_logical_bytes().unwrap(), expected);
        completed += 1;
    }

    assert!(contiguous > 0, "ContiguousFastPath was never exercised");
    assert!(splat > 0, "BroadcastSplat was never exercised");
    assert!(l1 > 0, "L1BufferedGatherScatter was never exercised");
}
