//! Zero-dependency Phase 1 micro-benchmark harness (Section 9.5).
//!
//! Run with: `cargo run --release -p bopix-array --example phase1_bench`

#![allow(
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bopix_array::{NdArray, SliceArg};
use bopix_dtype::{
    DType, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};
use bopix_mem::{MemoryGovernor, PoolConfig, PoolCore, SharedBuffer};

const PAGE_BYTES: usize = 4096;

struct LatencyStats {
    min: f64,
    med: f64,
    p95: f64,
    p99: f64,
    max: f64,
}

fn summarize_f64(samples: &mut [f64]) -> LatencyStats {
    samples.sort_by(f64::total_cmp);
    let last = samples.len() - 1;
    LatencyStats {
        min: samples[0],
        med: samples[(last * 50) / 100],
        p95: samples[(last * 95) / 100],
        p99: samples[(last * 99) / 100],
        max: samples[last],
    }
}

/// Converts Unix epoch seconds into an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
fn format_iso8601_utc(unix_s: u64) -> String {
    let days = i64::try_from(unix_s / 86_400).unwrap_or(0);
    let secs_of_day = unix_s % 86_400;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm (exact across Gregorian leap years).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn touch_every_page(buf: &mut [u8], tag: u8) {
    let mut off = 0usize;
    while off < buf.len() {
        buf[off] = black_box(tag.wrapping_add((off >> 12) as u8));
        off += PAGE_BYTES;
    }
    if let Some(last) = buf.last_mut() {
        *last = black_box(tag.wrapping_add(1));
    }
}

fn bench_pool_vs_global(sizes: &[usize]) {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
    let warmups = 16usize;
    let rounds = 400usize;
    let mut t_global = Vec::with_capacity(rounds);
    let mut t_pool = Vec::with_capacity(rounds);

    println!("\n[1] PoolAllocator Hit vs Global Aligned Alloc (alloc_zeroed + page-touch + drop):");
    for &sz in sizes {
        t_global.clear();
        t_pool.clear();

        // Warm both global allocator and pool bin identically before measuring.
        for w in 0..warmups {
            let tag = w as u8;
            let mut gb = SharedBuffer::alloc_zeroed(sz, &gov).unwrap();
            {
                let mut slice = gb.try_begin_write_in_place("bench_warm").unwrap();
                touch_every_page(&mut slice, tag);
            }
            drop(gb);

            let mut pb = SharedBuffer::alloc_pooled_zeroed(sz, &pool).unwrap();
            {
                let mut slice = pb.try_begin_write_in_place("bench_warm").unwrap();
                touch_every_page(&mut slice, tag);
            }
            drop(pb);
        }

        for r in 0..rounds {
            let tag = (r & 0xFF) as u8;
            let s0 = Instant::now();
            let mut gb = SharedBuffer::alloc_zeroed(sz, &gov).unwrap();
            {
                let mut slice = gb.try_begin_write_in_place("bench").unwrap();
                touch_every_page(&mut slice, tag);
            }
            black_box(gb.as_ptr());
            drop(gb);
            t_global.push(s0.elapsed().as_nanos() as f64);

            let s1 = Instant::now();
            let mut pb = SharedBuffer::alloc_pooled_zeroed(sz, &pool).unwrap();
            {
                let mut slice = pb.try_begin_write_in_place("bench").unwrap();
                touch_every_page(&mut slice, tag);
            }
            black_box(pb.as_ptr());
            drop(pb);
            t_pool.push(s1.elapsed().as_nanos() as f64);
        }

        let g = summarize_f64(&mut t_global);
        let p = summarize_f64(&mut t_pool);
        let ratio = g.med / p.med.max(1.0);
        println!(
            "  size={sz:>9} B | global min={:.0} med={:.0} p95={:.0} p99={:.0} max={:.0} ns | pool min={:.0} med={:.0} p95={:.0} p99={:.0} max={:.0} ns | speedup={ratio:.2}x",
            g.min, g.med, g.p95, g.p99, g.max, p.min, p.med, p.p95, p.p99, p.max
        );
    }
    let _ = pool.clear();
}

fn bench_layout_views() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let arr8 = NdArray::zeros(&[2, 2, 2, 2, 2, 2, 2, 2], DType::F32, &gov).unwrap();
    let arr9 = NdArray::zeros(&[2, 2, 2, 2, 2, 2, 2, 2, 1], DType::F32, &gov).unwrap();
    let warmups = 8usize;
    let batch = 1000usize;
    let rounds = 60usize;
    let slice_spec = [SliceArg::Range {
        start: Some(0),
        stop: Some(1),
        step: 1,
    }];

    println!("\n[2] Inline Rank-8 vs Heap-Spill Rank-9 View (transpose + slice):");
    for (label, src) in [("rank8_inline", &arr8), ("rank9_heap  ", &arr9)] {
        for _ in 0..warmups {
            for _ in 0..batch {
                let v = src.transpose().unwrap().slice(&slice_spec).unwrap();
                black_box(v.strides());
            }
        }
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let start = Instant::now();
            for _ in 0..batch {
                let v = src.transpose().unwrap().slice(&slice_spec).unwrap();
                black_box(v.strides());
            }
            samples.push((start.elapsed().as_nanos() as f64) / (batch as f64));
        }
        let s = summarize_f64(&mut samples);
        println!(
            "  {label} | min={:.2} med={:.2} p95={:.2} p99={:.2} max={:.2} ns/op",
            s.min, s.med, s.p95, s.p99, s.max
        );
    }
}

fn build_float_inputs(n: usize) -> Vec<f32> {
    let specials = [
        0.0_f32,
        -0.0_f32,
        f32::MIN_POSITIVE * 0.5,
        f32::from_bits(1),
        448.0_f32,
        500.0_f32,
        65_504.0_f32,
        70_000.0_f32,
        -70_000.0_f32,
        1.0e38_f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut state: u64 = 0xB091_2026_1227_0001;
    let mut inputs = Vec::with_capacity(n);
    for i in 0..n {
        if i % 16 == 0 {
            inputs.push(specials[(i / 16) % specials.len()]);
            continue;
        }
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let scaled = (((z >> 40) as f32) / 16_777_216.0 - 0.5) * 200.0;
        let val = if i % 16 == 1 {
            scaled * 1000.0
        } else if i % 16 == 2 {
            scaled * 1.0e-40
        } else {
            scaled
        };
        inputs.push(val);
    }
    inputs
}

fn bench_scalar_float_conversions() {
    type BenchCase = (&'static str, fn(&[f32]) -> u32);
    let n = 1_000_000usize;
    let inputs = build_float_inputs(n);

    println!(
        "\n[3] Scalar Float Round-Trip Throughput (N = {n} mixed normal/overflow/subnormal/NaN/Inf):"
    );
    let warmups = 3usize;
    let rounds = 15usize;
    let cases: [BenchCase; 4] = [
        ("f32->f16->f32", |xs| {
            let mut acc = 0u32;
            for &x in xs {
                acc = acc.wrapping_add(f16_to_f32(f32_to_f16(x)).to_bits());
            }
            acc
        }),
        ("f32->bf16->f32", |xs| {
            let mut acc = 0u32;
            for &x in xs {
                acc = acc.wrapping_add(bf16_to_f32(f32_to_bf16(x)).to_bits());
            }
            acc
        }),
        ("f32->fp8_e4m3fn->f32", |xs| {
            let mut acc = 0u32;
            for &x in xs {
                acc = acc.wrapping_add(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(x)).to_bits());
            }
            acc
        }),
        ("f32->fp8_e5m2->f32", |xs| {
            let mut acc = 0u32;
            for &x in xs {
                acc = acc.wrapping_add(fp8_e5m2_to_f32(f32_to_fp8_e5m2(x)).to_bits());
            }
            acc
        }),
    ];

    for (name, func) in cases {
        let mut sink = 0u32;
        for _ in 0..warmups {
            sink ^= func(black_box(&inputs));
        }
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let start = Instant::now();
            sink ^= func(black_box(&inputs));
            samples.push(start.elapsed().as_nanos() as f64);
        }
        black_box(sink);
        let s = summarize_f64(&mut samples);
        let m_elem_s = (n as f64) / (s.med.max(1.0) / 1e3);
        let mb_s = ((n * 4) as f64) / (s.med.max(1.0) / 1e3);
        println!(
            "  {name:<22} | min={:.2} med={:.2} p95={:.2} p99={:.2} max={:.2} ms | {m_elem_s:.1} M elem/s | {mb_s:.1} MB/s (f32 in)",
            s.min / 1e6,
            s.med / 1e6,
            s.p95 / 1e6,
            s.p99 / 1e6,
            s.max / 1e6,
        );
    }
}

fn main() {
    let unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let iso_utc = format_iso8601_utc(unix_s);
    let threads = std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!("=== bopix Phase 1 Micro-Benchmark (utc={iso_utc}, unix_epoch_s={unix_s}) ===");
    println!(
        "target={} | os={} | ptr_bits={} | threads={} | profile={profile}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        usize::BITS,
        threads
    );
    bench_pool_vs_global(&[4096, 65_536, 1_048_576]);
    bench_layout_views();
    bench_scalar_float_conversions();
}
