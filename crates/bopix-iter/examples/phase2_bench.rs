//! Zero-dependency Phase 2 micro-benchmark harness for `bopix-iter`.
//!
//! Run with: `cargo run --release -p bopix-iter --example phase2_bench`

#![allow(
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::uninlined_format_args,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::trivially_copy_pass_by_ref,
    clippy::bool_to_int_with_if,
    clippy::map_unwrap_or,
    clippy::redundant_closure_for_method_calls
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bopix_array::{DiophantineOracle, NdArray, PadMode};
use bopix_dtype::{DType, ScalarValue};
use bopix_iter::{
    CoalescedPlan, InnerDispatch, RefBinary, RefReduce, RefUnary, conv_nd_ref_f64,
    for_each_stencil_site, matmul_ref_f64, ufunc_accumulate, ufunc_at, ufunc_binary, ufunc_reduce,
    ufunc_unary,
};
use bopix_mem::MemoryGovernor;

const WARMUP_ROUNDS: usize = 3;

fn percentile_ns(samples: &mut [u128], p_num: usize, p_den: usize) -> u128 {
    samples.sort_unstable();
    let idx = ((samples.len() - 1) * p_num) / p_den;
    samples[idx]
}

fn rfc3339_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn build_f64_data(n: usize) -> Vec<f64> {
    let mut state: u64 = 0xB091_2026_1227_0042;
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let frac = ((z >> 11) as f64) / ((1u64 << 53) as f64);
        data.push(frac * 16.0 - 8.0);
    }
    data
}

fn touch_first_byte(arr: &NdArray) -> u64 {
    let lease = arr.raw_buffer().try_begin_read().unwrap();
    u64::from(lease.first().copied().unwrap_or(0))
}

fn bench_unary_contiguous(g: &Arc<MemoryGovernor>, oracle: &DiophantineOracle) {
    let n = 1_000_000usize;
    let data = build_f64_data(n);
    let x = NdArray::from_f64_slice(&[n], &data, g).unwrap();
    let mut sink = 0u64;
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(ufunc_unary(&RefUnary::Neg, black_box(&x), None, oracle).unwrap());
        sink ^= touch_first_byte(&result);
    }
    let rounds = 15usize;
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(ufunc_unary(&RefUnary::Neg, black_box(&x), None, oracle).unwrap());
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    black_box(sink);
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    let melem = (n as f64) / (med.max(1) as f64 / 1e3);
    let gb = (n as f64 * 16.0) / med.max(1) as f64;
    println!(
        "  unary_contig_neg_f64  n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M elem/s | {:.2} GB/s (r+w)",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        melem,
        gb
    );
}

fn bench_binary_speeds(g: &Arc<MemoryGovernor>, oracle: &DiophantineOracle) {
    let n = 1_048_576usize;
    let data = build_f64_data(n);
    let x = NdArray::from_f64_slice(&[1024, 1024], &data, g).unwrap();
    let y = NdArray::from_f64_slice(&[1024, 1024], &data, g).unwrap();
    let rounds = 12usize;
    let mut sink = 0u64;
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(
            ufunc_binary(&RefBinary::Add, black_box(&x), black_box(&y), None, oracle).unwrap(),
        );
        sink ^= touch_first_byte(&result);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(
            ufunc_binary(&RefBinary::Add, black_box(&x), black_box(&y), None, oracle).unwrap(),
        );
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    let gb = (n as f64 * 24.0) / med.max(1) as f64;
    println!(
        "  binary_contig_add_f64 n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M elem/s | {:.2} GB/s (2r+1w)",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        (n as f64) / (med.max(1) as f64 / 1e3),
        gb
    );

    // BroadcastSplat: lhs (1024, 1024) contiguous, rhs (1024, 1) broadcast to (1024, 1024).
    let rhs_base = NdArray::from_f64_slice(&[1024, 1], &data[..1024], g).unwrap();
    let rhs = rhs_base.broadcast_to(&[1024, 1024]).unwrap();
    let template = NdArray::zeros(&[1024, 1024], DType::F64, g).unwrap();
    let plan = CoalescedPlan::build(&[&x, &rhs, &template], true, None).unwrap();
    assert_eq!(plan.dispatch, InnerDispatch::BroadcastSplat);
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(
            ufunc_binary(
                &RefBinary::Add,
                black_box(&x),
                black_box(&rhs),
                None,
                oracle,
            )
            .unwrap(),
        );
        sink ^= touch_first_byte(&result);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(
            ufunc_binary(
                &RefBinary::Add,
                black_box(&x),
                black_box(&rhs),
                None,
                oracle,
            )
            .unwrap(),
        );
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  binary_splat_add_f64  n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M elem/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        (n as f64) / (med.max(1) as f64 / 1e3)
    );

    // L1BufferedGatherScatter: transposed 1024x1024 inputs.
    let xt = x.transpose().unwrap();
    let yt = y.transpose().unwrap();
    let plan = CoalescedPlan::build(&[&xt, &yt, &template], true, None).unwrap();
    assert!(matches!(
        plan.dispatch,
        InnerDispatch::L1BufferedGatherScatter { .. }
    ));
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(
            ufunc_binary(
                &RefBinary::Add,
                black_box(&xt),
                black_box(&yt),
                None,
                oracle,
            )
            .unwrap(),
        );
        sink ^= touch_first_byte(&result);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(
            ufunc_binary(
                &RefBinary::Add,
                black_box(&xt),
                black_box(&yt),
                None,
                oracle,
            )
            .unwrap(),
        );
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    black_box(sink);
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  binary_l1_transposed  n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M elem/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        (n as f64) / (med.max(1) as f64 / 1e3)
    );
}

fn bench_reduce_accumulate(g: &Arc<MemoryGovernor>) {
    let n = 1_048_576usize;
    let data = build_f64_data(n);
    let x = NdArray::from_f64_slice(&[n], &data, g).unwrap();
    let rounds = 12usize;
    let mut sink = 0u64;
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(
            ufunc_reduce(&RefReduce::Add, black_box(&x), None, false, None, None).unwrap(),
        );
        sink ^= touch_first_byte(&result);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(
            ufunc_reduce(&RefReduce::Add, black_box(&x), None, false, None, None).unwrap(),
        );
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  reduce_pairwise_add   n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M elem/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        (n as f64) / (med.max(1) as f64 / 1e3)
    );

    let x2 = NdArray::from_f64_slice(&[1024, 1024], &data, g).unwrap();
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(ufunc_accumulate(&RefReduce::Add, black_box(&x2), 1).unwrap());
        sink ^= touch_first_byte(&result);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(ufunc_accumulate(&RefReduce::Add, black_box(&x2), 1).unwrap());
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    black_box(sink);
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  accumulate_add_axis1  n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M elem/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        (n as f64) / (med.max(1) as f64 / 1e3)
    );
}

fn bench_at_scatter(g: &Arc<MemoryGovernor>, oracle: &DiophantineOracle) {
    let n = 100_000usize;
    let mut state: u64 = 0xB091_2026_1227_0043;
    let mut indices = Vec::with_capacity(n);
    for _ in 0..n {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        indices.push(i64::try_from(z % 1_048_576).unwrap_or(0));
    }
    let idx = NdArray::from_i64_slice(&[n], &indices, g).unwrap();
    let data = build_f64_data(n);
    let values = NdArray::from_f64_slice(&[n], &data, g).unwrap();
    let mut sink = 0u64;
    for _ in 0..WARMUP_ROUNDS {
        let mut target = NdArray::zeros(&[1_048_576], DType::F64, g).unwrap();
        ufunc_at(&RefBinary::Add, &mut target, &[&idx], &values, oracle).unwrap();
        black_box(&target);
        sink ^= touch_first_byte(&target);
    }
    let rounds = 10usize;
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        // Allocate a fresh zeroed target outside the timed window so every sample runs identically.
        let mut target = NdArray::zeros(&[1_048_576], DType::F64, g).unwrap();
        let start = Instant::now();
        ufunc_at(&RefBinary::Add, &mut target, &[&idx], &values, oracle).unwrap();
        samples.push(start.elapsed().as_nanos());
        black_box(&target);
        sink ^= touch_first_byte(&target);
    }
    black_box(sink);
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  at_scatter_add_f64    n={n:<8} | med={:.2} ms p95={:.2} ms | {:.1} M scatter/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        (n as f64) / (med.max(1) as f64 / 1e3)
    );
}

fn bench_matmul_and_stencil(g: &Arc<MemoryGovernor>) {
    let n = 64usize;
    let data = build_f64_data(n * n);
    let a = NdArray::from_f64_slice(&[n, n], &data, g).unwrap();
    let b = NdArray::from_f64_slice(&[n, n], &data, g).unwrap();
    let mut sink = 0u64;
    for _ in 0..WARMUP_ROUNDS {
        let result = black_box(matmul_ref_f64(black_box(&a), black_box(&b)).unwrap());
        sink ^= touch_first_byte(&result);
    }
    let rounds = 10usize;
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let result = black_box(matmul_ref_f64(black_box(&a), black_box(&b)).unwrap());
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&result);
    }
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    let flops = 2.0 * (n * n * n) as f64;
    println!(
        "  matmul_ref_f64        n={n:<8} | med={:.2} ms p95={:.2} ms | {:.2} GFLOP/s (naive i-k-j)",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        flops / med.max(1) as f64
    );

    let side = 128usize;
    let conv_data = build_f64_data(side * side);
    let input = NdArray::from_f64_slice(&[side, side], &conv_data, g).unwrap();
    let kernel = NdArray::full(&[3, 3], ScalarValue::Float(1.0 / 9.0), DType::F64, g).unwrap();
    for _ in 0..WARMUP_ROUNDS {
        let conv = black_box(
            conv_nd_ref_f64(black_box(&input), black_box(&kernel), PadMode::Reflect).unwrap(),
        );
        sink ^= touch_first_byte(&conv);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        let conv = black_box(
            conv_nd_ref_f64(black_box(&input), black_box(&kernel), PadMode::Reflect).unwrap(),
        );
        samples.push(start.elapsed().as_nanos());
        sink ^= touch_first_byte(&conv);
    }
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  conv_nd_ref_f64       shape={side}x{side} k=3x3 | med={:.2} ms p95={:.2} ms | {:.1} M out/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        ((side * side) as f64) / (med.max(1) as f64 / 1e3)
    );

    let mut visit_sink = 0usize;
    for _ in 0..WARMUP_ROUNDS {
        for_each_stencil_site(
            &[side, side],
            &[(1, 1), (1, 1)],
            PadMode::Reflect,
            |coords, region| {
                let is_boundary = if region == bopix_iter::StencilRegion::Boundary {
                    1usize
                } else {
                    0usize
                };
                visit_sink ^= coords[0] ^ coords[1] ^ is_boundary;
                Ok(())
            },
        )
        .unwrap();
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let start = Instant::now();
        for_each_stencil_site(
            &[side, side],
            &[(1, 1), (1, 1)],
            PadMode::Reflect,
            |coords, region| {
                let is_boundary = if region == bopix_iter::StencilRegion::Boundary {
                    1usize
                } else {
                    0usize
                };
                visit_sink ^= coords[0] ^ coords[1] ^ is_boundary;
                Ok(())
            },
        )
        .unwrap();
        samples.push(start.elapsed().as_nanos());
    }
    black_box(sink ^ visit_sink as u64);
    let med = percentile_ns(&mut samples, 50, 100);
    let p95 = percentile_ns(&mut samples, 95, 100);
    println!(
        "  stencil_site_visit    shape={side}x{side} | med={:.3} ms p95={:.3} ms | {:.1} M sites/s",
        med as f64 / 1e6,
        p95 as f64 / 1e6,
        ((side * side) as f64) / (med.max(1) as f64 / 1e3)
    );
}

fn main() {
    let unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let threads = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!("=== bopix Phase 2 bopix-iter Micro-Benchmark ===");
    println!("timestamp={} (RFC 3339 UTC)", rfc3339_utc(unix_s));
    println!(
        "target={} | os={} | ptr_bits={} | threads={} | profile={profile}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        usize::BITS,
        threads
    );
    let g = Arc::new(MemoryGovernor::unlimited());
    let oracle = DiophantineOracle::default_oracle();
    bench_unary_contiguous(&g, &oracle);
    bench_binary_speeds(&g, &oracle);
    bench_reduce_accumulate(&g);
    bench_at_scatter(&g, &oracle);
    bench_matmul_and_stencil(&g);
}
