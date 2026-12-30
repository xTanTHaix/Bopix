//! Phase 3 `bopix-simd` microbenchmark: scalar tier vs detected SIMD tier and
//! `float_batch` slice conversions against per-element scalar reference loops.
//!
//! Every row reports median and minimum wall-clock time across warmup +
//! measured repetitions on Gaussian (Box-Muller) input data, effective memory
//! bandwidth, and scalar-vs-accelerated parity. The header records a live
//! RFC 3339 UTC timestamp and host metadata.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::uninlined_format_args,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::manual_is_multiple_of,
    clippy::print_literal,
    clippy::too_many_arguments
)]

/// Unary slice kernel signature for `f32`.
type UnaryF32Fn = fn(&[f32], &mut [f32]) -> Result<(), SimdError>;
/// Unary slice kernel signature for `f64`.
type UnaryF64Fn = fn(&[f64], &mut [f64]) -> Result<(), SimdError>;
/// Binary slice kernel signature for `f32`.
type BinaryF32Fn = fn(&[f32], &[f32], &mut [f32]) -> Result<(), SimdError>;
/// Binary slice kernel signature for `f64`.
type BinaryF64Fn = fn(&[f64], &[f64], &mut [f64]) -> Result<(), SimdError>;

use std::hint::black_box;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bopix_dtype::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};
use bopix_error::SimdError;
use bopix_simd::{
    SimdTier, bf16_to_f32_slice, detected_tier, f16_to_f32_slice, f32_to_bf16_slice,
    f32_to_f16_slice, f32_to_fp8_e4m3fn_slice, f32_to_fp8_e5m2_slice, fp8_e4m3fn_to_f32_slice,
    fp8_e5m2_to_f32_slice, is_tier_available, tier_name, with_simd_tier,
};

const WARMUP: usize = 3;
const REPS: usize = 11;
const N_F32: usize = 1 << 19;
const N_F64: usize = 1 << 18;

/// Deterministic xorshift64 generator; seeds Box-Muller Gaussian pairs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform value in `(0, 1)` avoiding `ln(0)`.
    fn open_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Standard normal via the Box-Muller cosine transform.
    fn gaussian(&mut self) -> f64 {
        let u1 = self.open_unit();
        let u2 = self.open_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }
}

/// Builds a Gaussian `f64` vector with the requested scale and bias.
fn gaussian_f64(n: usize, seed: u64, scale: f64, bias: f64) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.gaussian() * scale + bias).collect()
}

/// Builds a Gaussian `f32` vector with the requested scale and bias.
fn gaussian_f32(n: usize, seed: u64, scale: f64, bias: f64) -> Vec<f32> {
    gaussian_f64(n, seed, scale, bias)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

/// Converts days since 1970-01-01 to proleptic Gregorian `(year, month, day)`.
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { y + 1 } else { y };
    (year, month, day)
}

/// Formats the live system clock as RFC 3339 UTC with nanosecond precision.
fn rfc3339_now() -> String {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX);
    let nanos = elapsed.subsec_nanos();
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{nanos:09}Z")
}

/// Timing summary for one measured kernel.
#[derive(Clone, Copy)]
struct Timing {
    median_s: f64,
    min_s: f64,
}

/// Computes median and minimum wall-clock seconds across `samples`.
fn summarize_timings(samples: &mut [f64]) -> Timing {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let median_s = samples[samples.len() / 2];
    let mut min_s = f64::INFINITY;
    for &sample in samples.iter() {
        if sample < min_s {
            min_s = sample;
        }
    }
    Timing { median_s, min_s }
}

/// Runs `op` writing into `buf` for `WARMUP` warmup and `REPS` measured iterations.
///
/// The checksum runs strictly *outside* the `Instant::now()` measurement window so
/// reported timings reflect only the kernel itself while still preventing dead-store
/// elimination.
fn measure_buf<T, F, C>(buf: &mut [T], mut op: F, post: C) -> Result<(Timing, u64), SimdError>
where
    F: FnMut(&mut [T]) -> Result<(), SimdError>,
    C: Fn(&[T]) -> u64,
{
    let mut checksum = 0u64;
    for _ in 0..WARMUP {
        op(black_box(&mut *buf))?;
        checksum = black_box(post(buf));
    }
    let mut samples = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let start = Instant::now();
        op(black_box(&mut *buf))?;
        let elapsed = start.elapsed().as_secs_f64();
        checksum = black_box(post(buf));
        samples.push(elapsed);
    }
    Ok((summarize_timings(&mut samples), checksum))
}

/// Runs a scalar-returning kernel `op` for `WARMUP` warmup and `REPS` measured iterations.
fn measure_val<F: FnMut() -> u64>(mut op: F) -> (Timing, u64) {
    let mut checksum = 0u64;
    for _ in 0..WARMUP {
        checksum = black_box(op());
    }
    let mut samples = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let start = Instant::now();
        let val = black_box(op());
        let elapsed = start.elapsed().as_secs_f64();
        checksum = black_box(val);
        samples.push(elapsed);
    }
    (summarize_timings(&mut samples), checksum)
}

/// Order-preserving bit key for ULP arithmetic on `f64`.
fn ord_f64(x: f64) -> u64 {
    let bits = x.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits | (1u64 << 63)
    }
}

/// Order-preserving bit key for ULP arithmetic on `f32`.
fn ord_f32(x: f32) -> u32 {
    let bits = x.to_bits();
    if (bits >> 31) != 0 {
        !bits
    } else {
        bits | (1u32 << 31)
    }
}

/// ULP distance between two `f64` values (0 when both are NaN).
fn ulp_f64(a: f64, b: f64) -> u64 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0
    } else if a.is_nan() || b.is_nan() {
        u64::MAX
    } else {
        ord_f64(a).abs_diff(ord_f64(b))
    }
}

/// ULP distance between two `f32` values (0 when both are NaN).
fn ulp_f32(a: f32, b: f32) -> u32 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0
    } else if a.is_nan() || b.is_nan() {
        u32::MAX
    } else {
        ord_f32(a).abs_diff(ord_f32(b))
    }
}

/// Worst-case ULP distance between two equal-length `f64` slices.
fn max_ulp_f64(a: &[f64], b: &[f64]) -> u64 {
    let mut worst = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = ulp_f64(x, y);
        if d > worst {
            worst = d;
        }
    }
    worst
}

/// Worst-case ULP distance between two equal-length `f32` slices.
fn max_ulp_f32(a: &[f32], b: &[f32]) -> u32 {
    let mut worst = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = ulp_f32(x, y);
        if d > worst {
            worst = d;
        }
    }
    worst
}

/// Formats the parity note for an `f64` verification pass.
fn parity_f64(worst: u64) -> String {
    if worst == 0 {
        "bit-exact".to_string()
    } else {
        format!("max_ulp={worst}")
    }
}

/// Formats the parity note for an `f32` verification pass.
fn parity_f32(worst: u32) -> String {
    if worst == 0 {
        "bit-exact".to_string()
    } else {
        format!("max_ulp={worst}")
    }
}

/// Order-independent checksum touching every `f64` lane.
fn checksum_f64(values: &[f64]) -> u64 {
    let mut acc = 0x9E37_79B9_7F4A_7C15u64;
    for &v in values {
        acc ^= v.to_bits().rotate_left(17);
        acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    acc
}

/// Order-independent checksum touching every `f32` lane.
fn checksum_f32(values: &[f32]) -> u64 {
    let mut acc = 0x9E37_79B9_7F4A_7C15u64;
    for &v in values {
        acc ^= u64::from(v.to_bits()).rotate_left(17);
        acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    acc
}

/// Checksum for low-precision converted buffers (words hashed without allocation).
fn checksum_u16(words: &[u16]) -> u64 {
    let mut acc = 0x9E37_79B9_7F4A_7C15u64;
    for &w in words {
        acc ^= u64::from(w).rotate_left(17);
        acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    acc
}

/// Checksum for byte-valued FP8 buffers.
fn checksum_u8(bytes: &[u8]) -> u64 {
    let mut acc = 0x9E37_79B9_7F4A_7C15u64;
    for &b in bytes {
        acc ^= u64::from(b);
        acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    acc
}

/// Parses a `SimdTier` from a canonical tier name for the CLI override.
fn parse_tier(name: &str) -> Option<SimdTier> {
    match name {
        "scalar" => Some(SimdTier::Scalar),
        "sse4.2" => Some(SimdTier::Sse42),
        "avx2+fma" => Some(SimdTier::Avx2Fma),
        "avx512" => Some(SimdTier::Avx512),
        "neon" => Some(SimdTier::Neon),
        "wasm128" | "wasm-simd128" => Some(SimdTier::WasmSimd128),
        _ => None,
    }
}

/// Runs `f` under `tier`, propagating unsupported-tier errors.
fn with_tier<T>(tier: SimdTier, f: impl FnOnce() -> T) -> Result<T, SimdError> {
    with_simd_tier(tier, f)
}

/// Prints one benchmark row.
fn print_row(
    label: &str,
    elems: usize,
    bytes_moved: usize,
    scalar: &Timing,
    accel: &Timing,
    parity: &str,
) {
    let scalar_ns = scalar.median_s * 1.0e9 / elems as f64;
    let accel_ns = accel.median_s * 1.0e9 / elems as f64;
    let scalar_gbs = bytes_moved as f64 / scalar.median_s / 1.0e9;
    let accel_gbs = bytes_moved as f64 / accel.median_s / 1.0e9;
    let speedup = scalar.median_s / accel.median_s;
    println!(
        "{label:<27} {elems:>9} {scalar_ns:>9.4} {accel_ns:>9.4} {scalar_gbs:>9.2} {accel_gbs:>9.2} {speedup:>7.2}x  {parity}  (min_ms={:.4}/{:.4})",
        scalar.min_s * 1.0e3,
        accel.min_s * 1.0e3
    );
}

/// Benchmark metadata shared across helpers.
struct Ctx {
    scalar_tier: SimdTier,
    accel_tier: SimdTier,
}

/// Runs and prints a unary `f32` benchmark row.
fn bench_unary_f32(
    ctx: &Ctx,
    label: &str,
    src: &[f32],
    dst: &mut [f32],
    op: UnaryF32Fn,
    scratch_s: &mut [f32],
    scratch_v: &mut [f32],
) -> Result<(), SimdError> {
    let (scalar_timing, _) = with_tier(ctx.scalar_tier, || {
        measure_buf(dst, |out| op(black_box(src), out), checksum_f32)
    })??;
    let (accel_timing, _) = with_tier(ctx.accel_tier, || {
        measure_buf(dst, |out| op(black_box(src), out), checksum_f32)
    })??;
    with_tier(ctx.scalar_tier, || op(src, scratch_s))??;
    with_tier(ctx.accel_tier, || op(src, scratch_v))??;
    let worst = max_ulp_f32(scratch_s, scratch_v);
    print_row(
        label,
        src.len(),
        src.len() * 8,
        &scalar_timing,
        &accel_timing,
        &parity_f32(worst),
    );
    Ok(())
}

/// Runs and prints a unary `f64` benchmark row.
fn bench_unary_f64(
    ctx: &Ctx,
    label: &str,
    src: &[f64],
    dst: &mut [f64],
    op: UnaryF64Fn,
    scratch_s: &mut [f64],
    scratch_v: &mut [f64],
) -> Result<(), SimdError> {
    let (scalar_timing, _) = with_tier(ctx.scalar_tier, || {
        measure_buf(dst, |out| op(black_box(src), out), checksum_f64)
    })??;
    let (accel_timing, _) = with_tier(ctx.accel_tier, || {
        measure_buf(dst, |out| op(black_box(src), out), checksum_f64)
    })??;
    with_tier(ctx.scalar_tier, || op(src, scratch_s))??;
    with_tier(ctx.accel_tier, || op(src, scratch_v))??;
    let worst = max_ulp_f64(scratch_s, scratch_v);
    print_row(
        label,
        src.len(),
        src.len() * 16,
        &scalar_timing,
        &accel_timing,
        &parity_f64(worst),
    );
    Ok(())
}

/// Runs and prints a binary `f32` benchmark row.
fn bench_binary_f32(
    ctx: &Ctx,
    label: &str,
    lhs: &[f32],
    rhs: &[f32],
    dst: &mut [f32],
    op: BinaryF32Fn,
    scratch_s: &mut [f32],
    scratch_v: &mut [f32],
) -> Result<(), SimdError> {
    let (scalar_timing, _) = with_tier(ctx.scalar_tier, || {
        measure_buf(
            dst,
            |out| op(black_box(lhs), black_box(rhs), out),
            checksum_f32,
        )
    })??;
    let (accel_timing, _) = with_tier(ctx.accel_tier, || {
        measure_buf(
            dst,
            |out| op(black_box(lhs), black_box(rhs), out),
            checksum_f32,
        )
    })??;
    with_tier(ctx.scalar_tier, || op(lhs, rhs, scratch_s))??;
    with_tier(ctx.accel_tier, || op(lhs, rhs, scratch_v))??;
    let worst = max_ulp_f32(scratch_s, scratch_v);
    print_row(
        label,
        lhs.len(),
        lhs.len() * 12,
        &scalar_timing,
        &accel_timing,
        &parity_f32(worst),
    );
    Ok(())
}

/// Runs and prints a binary `f64` benchmark row.
fn bench_binary_f64(
    ctx: &Ctx,
    label: &str,
    lhs: &[f64],
    rhs: &[f64],
    dst: &mut [f64],
    op: BinaryF64Fn,
    scratch_s: &mut [f64],
    scratch_v: &mut [f64],
) -> Result<(), SimdError> {
    let (scalar_timing, _) = with_tier(ctx.scalar_tier, || {
        measure_buf(
            dst,
            |out| op(black_box(lhs), black_box(rhs), out),
            checksum_f64,
        )
    })??;
    let (accel_timing, _) = with_tier(ctx.accel_tier, || {
        measure_buf(
            dst,
            |out| op(black_box(lhs), black_box(rhs), out),
            checksum_f64,
        )
    })??;
    with_tier(ctx.scalar_tier, || op(lhs, rhs, scratch_s))??;
    with_tier(ctx.accel_tier, || op(lhs, rhs, scratch_v))??;
    let worst = max_ulp_f64(scratch_s, scratch_v);
    print_row(
        label,
        lhs.len(),
        lhs.len() * 24,
        &scalar_timing,
        &accel_timing,
        &parity_f64(worst),
    );
    Ok(())
}

/// Benchmarks the FMA ternary op for rust types via separate wrappers.
fn bench_fma_f32(
    ctx: &Ctx,
    lhs: &[f32],
    rhs: &[f32],
    addend: &[f32],
    dst: &mut [f32],
    scratch_s: &mut [f32],
    scratch_v: &mut [f32],
) -> Result<(), SimdError> {
    let (scalar_timing, _) = with_tier(ctx.scalar_tier, || {
        measure_buf(
            dst,
            |out| bopix_simd::fma_f32_slice(black_box(lhs), black_box(rhs), black_box(addend), out),
            checksum_f32,
        )
    })??;
    let (accel_timing, _) = with_tier(ctx.accel_tier, || {
        measure_buf(
            dst,
            |out| bopix_simd::fma_f32_slice(black_box(lhs), black_box(rhs), black_box(addend), out),
            checksum_f32,
        )
    })??;
    with_tier(ctx.scalar_tier, || {
        bopix_simd::fma_f32_slice(lhs, rhs, addend, scratch_s)
    })??;
    with_tier(ctx.accel_tier, || {
        bopix_simd::fma_f32_slice(lhs, rhs, addend, scratch_v)
    })??;
    let worst = max_ulp_f32(scratch_s, scratch_v);
    print_row(
        "fma_f32_slice",
        lhs.len(),
        lhs.len() * 16,
        &scalar_timing,
        &accel_timing,
        &parity_f32(worst),
    );
    Ok(())
}

/// Benchmarks the `f64` fused multiply-add.
fn bench_fma_f64(
    ctx: &Ctx,
    lhs: &[f64],
    rhs: &[f64],
    addend: &[f64],
    dst: &mut [f64],
    scratch_s: &mut [f64],
    scratch_v: &mut [f64],
) -> Result<(), SimdError> {
    let (scalar_timing, _) = with_tier(ctx.scalar_tier, || {
        measure_buf(
            dst,
            |out| bopix_simd::fma_f64_slice(black_box(lhs), black_box(rhs), black_box(addend), out),
            checksum_f64,
        )
    })??;
    let (accel_timing, _) = with_tier(ctx.accel_tier, || {
        measure_buf(
            dst,
            |out| bopix_simd::fma_f64_slice(black_box(lhs), black_box(rhs), black_box(addend), out),
            checksum_f64,
        )
    })??;
    with_tier(ctx.scalar_tier, || {
        bopix_simd::fma_f64_slice(lhs, rhs, addend, scratch_s)
    })??;
    with_tier(ctx.accel_tier, || {
        bopix_simd::fma_f64_slice(lhs, rhs, addend, scratch_v)
    })??;
    let worst = max_ulp_f64(scratch_s, scratch_v);
    print_row(
        "fma_f64_slice",
        lhs.len(),
        lhs.len() * 32,
        &scalar_timing,
        &accel_timing,
        &parity_f64(worst),
    );
    Ok(())
}

/// Benchmarks canonical sums for both precisions.
fn bench_canonical_sums(ctx: &Ctx, a32: &[f32], a64: &[f64]) -> Result<(), SimdError> {
    let (ts32, cs32) = with_tier(ctx.scalar_tier, || {
        measure_val(|| u64::from(bopix_simd::sum_f32_canonical(black_box(a32)).to_bits()))
    })?;
    let (ta32, ca32) = with_tier(ctx.accel_tier, || {
        measure_val(|| u64::from(bopix_simd::sum_f32_canonical(black_box(a32)).to_bits()))
    })?;
    let parity32 = if cs32 == ca32 {
        "bit-exact".to_string()
    } else {
        "MISMATCH".to_string()
    };
    print_row(
        "sum_f32_canonical",
        a32.len(),
        a32.len() * 4,
        &ts32,
        &ta32,
        &parity32,
    );
    let (ts64, cs64) = with_tier(ctx.scalar_tier, || {
        measure_val(|| bopix_simd::sum_f64_canonical(black_box(a64)).to_bits())
    })?;
    let (ta64, ca64) = with_tier(ctx.accel_tier, || {
        measure_val(|| bopix_simd::sum_f64_canonical(black_box(a64)).to_bits())
    })?;
    let parity64 = if cs64 == ca64 {
        "bit-exact".to_string()
    } else {
        "MISMATCH".to_string()
    };
    print_row(
        "sum_f64_canonical",
        a64.len(),
        a64.len() * 8,
        &ts64,
        &ta64,
        &parity64,
    );
    Ok(())
}

/// Benchmarks `float_batch` slice conversions against per-element scalar reference loops.
fn bench_float_batch(a32: &[f32]) -> Result<(), SimdError> {
    println!("\n--- float_batch conversions (scalar per-element loop vs slice API) ---");
    println!(
        "{:<27} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8}  {}  (min_ms=ref/batch)",
        "conversion", "elems", "ref_ns", "batch_ns", "ref_GBs", "batch_GBs", "speedup", "parity"
    );
    let n = a32.len();
    let mut f16_buf = vec![0u16; n];
    let mut bf16_buf = vec![0u16; n];
    let mut e4_buf = vec![0u8; n];
    let mut e5_buf = vec![0u8; n];
    let mut back_f32 = vec![0.0f32; n];

    // f32 -> f16
    let (ts, _) = measure_buf(
        &mut f16_buf,
        |out| {
            for (slot, &v) in out.iter_mut().zip(black_box(a32).iter()) {
                *slot = f32_to_f16(v);
            }
            Ok(())
        },
        checksum_u16,
    )?;
    let (ta, _) = measure_buf(
        &mut f16_buf,
        |out| f32_to_f16_slice(black_box(a32), out),
        checksum_u16,
    )?;
    let exact = f16_buf
        .iter()
        .zip(a32.iter())
        .all(|(&g, &v)| g == f32_to_f16(v));
    print_row(
        "f32 -> f16",
        n,
        n * 6,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // f32 -> bf16
    let (ts, _) = measure_buf(
        &mut bf16_buf,
        |out| {
            for (slot, &v) in out.iter_mut().zip(black_box(a32).iter()) {
                *slot = f32_to_bf16(v);
            }
            Ok(())
        },
        checksum_u16,
    )?;
    let (ta, _) = measure_buf(
        &mut bf16_buf,
        |out| f32_to_bf16_slice(black_box(a32), out),
        checksum_u16,
    )?;
    let exact = bf16_buf
        .iter()
        .zip(a32.iter())
        .all(|(&g, &v)| g == f32_to_bf16(v));
    print_row(
        "f32 -> bf16",
        n,
        n * 6,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // f32 -> fp8 e4m3fn
    let (ts, _) = measure_buf(
        &mut e4_buf,
        |out| {
            for (slot, &v) in out.iter_mut().zip(black_box(a32).iter()) {
                *slot = f32_to_fp8_e4m3fn(v);
            }
            Ok(())
        },
        checksum_u8,
    )?;
    let (ta, _) = measure_buf(
        &mut e4_buf,
        |out| f32_to_fp8_e4m3fn_slice(black_box(a32), out),
        checksum_u8,
    )?;
    let exact = e4_buf
        .iter()
        .zip(a32.iter())
        .all(|(&g, &v)| g == f32_to_fp8_e4m3fn(v));
    print_row(
        "f32 -> fp8_e4m3fn",
        n,
        n * 5,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // f32 -> fp8 e5m2
    let (ts, _) = measure_buf(
        &mut e5_buf,
        |out| {
            for (slot, &v) in out.iter_mut().zip(black_box(a32).iter()) {
                *slot = f32_to_fp8_e5m2(v);
            }
            Ok(())
        },
        checksum_u8,
    )?;
    let (ta, _) = measure_buf(
        &mut e5_buf,
        |out| f32_to_fp8_e5m2_slice(black_box(a32), out),
        checksum_u8,
    )?;
    let exact = e5_buf
        .iter()
        .zip(a32.iter())
        .all(|(&g, &v)| g == f32_to_fp8_e5m2(v));
    print_row(
        "f32 -> fp8_e5m2",
        n,
        n * 5,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // f16 -> f32
    let (ts, _) = measure_buf(
        &mut back_f32,
        |out| {
            for (slot, &bits) in out.iter_mut().zip(black_box(&f16_buf).iter()) {
                *slot = f16_to_f32(bits);
            }
            Ok(())
        },
        checksum_f32,
    )?;
    let (ta, _) = measure_buf(
        &mut back_f32,
        |out| f16_to_f32_slice(black_box(&f16_buf), out),
        checksum_f32,
    )?;
    let exact = back_f32
        .iter()
        .zip(f16_buf.iter())
        .all(|(&g, &b)| g.to_bits() == f16_to_f32(b).to_bits());
    print_row(
        "f16 -> f32",
        n,
        n * 6,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // bf16 -> f32
    let (ts, _) = measure_buf(
        &mut back_f32,
        |out| {
            for (slot, &bits) in out.iter_mut().zip(black_box(&bf16_buf).iter()) {
                *slot = bf16_to_f32(bits);
            }
            Ok(())
        },
        checksum_f32,
    )?;
    let (ta, _) = measure_buf(
        &mut back_f32,
        |out| bf16_to_f32_slice(black_box(&bf16_buf), out),
        checksum_f32,
    )?;
    let exact = back_f32
        .iter()
        .zip(bf16_buf.iter())
        .all(|(&g, &b)| g.to_bits() == bf16_to_f32(b).to_bits());
    print_row(
        "bf16 -> f32",
        n,
        n * 6,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // fp8 e4m3fn -> f32
    let (ts, _) = measure_buf(
        &mut back_f32,
        |out| {
            for (slot, &bits) in out.iter_mut().zip(black_box(&e4_buf).iter()) {
                *slot = fp8_e4m3fn_to_f32(bits);
            }
            Ok(())
        },
        checksum_f32,
    )?;
    let (ta, _) = measure_buf(
        &mut back_f32,
        |out| fp8_e4m3fn_to_f32_slice(black_box(&e4_buf), out),
        checksum_f32,
    )?;
    let exact = back_f32
        .iter()
        .zip(e4_buf.iter())
        .all(|(&g, &b)| g.to_bits() == fp8_e4m3fn_to_f32(b).to_bits());
    print_row(
        "fp8_e4m3fn -> f32",
        n,
        n * 5,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    // fp8 e5m2 -> f32
    let (ts, _) = measure_buf(
        &mut back_f32,
        |out| {
            for (slot, &bits) in out.iter_mut().zip(black_box(&e5_buf).iter()) {
                *slot = fp8_e5m2_to_f32(bits);
            }
            Ok(())
        },
        checksum_f32,
    )?;
    let (ta, _) = measure_buf(
        &mut back_f32,
        |out| fp8_e5m2_to_f32_slice(black_box(&e5_buf), out),
        checksum_f32,
    )?;
    let exact = back_f32
        .iter()
        .zip(e5_buf.iter())
        .all(|(&g, &b)| g.to_bits() == fp8_e5m2_to_f32(b).to_bits());
    print_row(
        "fp8_e5m2 -> f32",
        n,
        n * 5,
        &ts,
        &ta,
        if exact { "bit-exact" } else { "MISMATCH" },
    );

    Ok(())
}

/// Runs the full benchmark suite.
fn run() -> Result<(), SimdError> {
    println!("=== bopix-simd phase3 benchmark ===");
    println!("timestamp_utc: {}", rfc3339_now());
    let cpu = std::env::var("PROCESSOR_IDENTIFIER")
        .or_else(|_| std::env::var("PROCESSOR_ARCHITECTURE"))
        .unwrap_or_else(|_| "unknown".to_string());
    println!(
        "host: os={} arch={} cpu={}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        cpu
    );
    let detected = detected_tier();
    println!(
        "detected_tier: name={} label={} available: scalar={} sse4.2={} avx2+fma={} avx512={} neon={} wasm-simd128={}",
        detected.name(),
        tier_name(detected),
        is_tier_available(SimdTier::Scalar),
        is_tier_available(SimdTier::Sse42),
        is_tier_available(SimdTier::Avx2Fma),
        is_tier_available(SimdTier::Avx512),
        is_tier_available(SimdTier::Neon),
        is_tier_available(SimdTier::WasmSimd128)
    );
    println!(
        "build_features: std={} avx512={} f16c={} profile={}",
        cfg!(feature = "std"),
        cfg!(feature = "avx512"),
        cfg!(feature = "f16c"),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    let accel_tier = if detected == SimdTier::Scalar {
        SimdTier::Scalar
    } else {
        detected
    };
    let mut accel_label = tier_name(accel_tier);
    let mut accel_tier = accel_tier;
    if let Ok(forced) = std::env::var("BOPIX_BENCH_TIER") {
        if let Some(parsed) = parse_tier(&forced) {
            if is_tier_available(parsed) {
                accel_tier = parsed;
                accel_label = tier_name(parsed);
            } else {
                eprintln!("ignoring unavailable BOPIX_BENCH_TIER={forced}");
            }
        } else {
            eprintln!("ignoring unknown BOPIX_BENCH_TIER={forced}");
        }
    }
    let ctx = Ctx {
        scalar_tier: SimdTier::Scalar,
        accel_tier,
    };
    println!(
        "comparison: scalar vs {} (override BOPIX_BENCH_TIER to change accelerated tier)",
        accel_label
    );
    println!(
        "workload: warmup={WARMUP} reps={REPS} n_f32={N_F32} n_f64={N_F64} entropy=Box-Muller Gaussian, fixed seeds"
    );

    // Gaussian inputs with distinct deterministic seeds per vector.
    let a32 = gaussian_f32(N_F32, 0x1111_2222_3333_4444, 1.0, 0.0);
    let b32 = gaussian_f32(N_F32, 0x9999_AAAA_BBBB_CCCC, 0.25, 1.5);
    let c32 = gaussian_f32(N_F32, 0xDDDD_EEEE_FFFF_0001, 0.5, 0.0);
    let trig32 = gaussian_f32(N_F32, 0x1234_5678_9ABC_DEF0, 1000.0, 0.0);
    let exp32 = gaussian_f32(N_F32, 0x0FED_CBA9_8765_4321, 4.0, 0.0);
    let pos32: Vec<f32> = gaussian_f32(N_F32, 0x5555_6666_7777_8888, 1.0, 0.0)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();

    let a64 = gaussian_f64(N_F64, 0x2222_3333_4444_5555, 1.0, 0.0);
    let b64 = gaussian_f64(N_F64, 0xAAAA_BBBB_CCCC_DDDD, 0.25, 1.5);
    let c64 = gaussian_f64(N_F64, 0xEEEE_FFFF_0001_0002, 0.5, 0.0);
    let trig64 = gaussian_f64(N_F64, 0x1357_9BDF_2468_ACE0, 1000.0, 0.0);
    let trig64_payne_hanek = gaussian_f64(N_F64, 0x2468_ACE0_1357_9BDF, 1.0e8, 0.0);
    let exp64 = gaussian_f64(N_F64, 0x0BAD_F00D_CAFE_BABE, 4.0, 0.0);
    let pos64: Vec<f64> = gaussian_f64(N_F64, 0x6666_7777_8888_9999, 1.0, 0.0)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();

    let mut dst32 = vec![0.0f32; N_F32];
    let mut scratch_s32 = vec![0.0f32; N_F32];
    let mut scratch_v32 = vec![0.0f32; N_F32];
    let mut dst64 = vec![0.0f64; N_F64];
    let mut scratch_s64 = vec![0.0f64; N_F64];
    let mut scratch_v64 = vec![0.0f64; N_F64];

    println!(
        "{:<27} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8}  {}",
        "kernel",
        "elems",
        "scalar_ns",
        "simd_ns",
        "scalar_GBs",
        "simd_GBs",
        "speedup",
        "parity (min_ms)"
    );

    // ---- f32 unary ----
    bench_unary_f32(
        &ctx,
        "neg_f32_slice",
        &a32,
        &mut dst32,
        bopix_simd::neg_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_unary_f32(
        &ctx,
        "abs_f32_slice",
        &a32,
        &mut dst32,
        bopix_simd::abs_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_unary_f32(
        &ctx,
        "sqrt_f32_slice",
        &pos32,
        &mut dst32,
        bopix_simd::sqrt_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_unary_f32(
        &ctx,
        "exp_f32_slice",
        &exp32,
        &mut dst32,
        bopix_simd::exp_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_unary_f32(
        &ctx,
        "log_f32_slice",
        &pos32,
        &mut dst32,
        bopix_simd::log_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_unary_f32(
        &ctx,
        "sin_f32_slice",
        &trig32,
        &mut dst32,
        bopix_simd::sin_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_unary_f32(
        &ctx,
        "cos_f32_slice",
        &trig32,
        &mut dst32,
        bopix_simd::cos_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;

    // ---- f32 binary ----
    bench_binary_f32(
        &ctx,
        "add_f32_slice",
        &a32,
        &b32,
        &mut dst32,
        bopix_simd::add_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_binary_f32(
        &ctx,
        "sub_f32_slice",
        &a32,
        &b32,
        &mut dst32,
        bopix_simd::sub_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_binary_f32(
        &ctx,
        "mul_f32_slice",
        &a32,
        &b32,
        &mut dst32,
        bopix_simd::mul_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_binary_f32(
        &ctx,
        "div_f32_slice",
        &a32,
        &b32,
        &mut dst32,
        bopix_simd::div_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_binary_f32(
        &ctx,
        "min_f32_slice",
        &a32,
        &b32,
        &mut dst32,
        bopix_simd::min_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_binary_f32(
        &ctx,
        "max_f32_slice",
        &a32,
        &b32,
        &mut dst32,
        bopix_simd::max_f32_slice,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;
    bench_fma_f32(
        &ctx,
        &a32,
        &b32,
        &c32,
        &mut dst32,
        &mut scratch_s32,
        &mut scratch_v32,
    )?;

    // ---- f64 unary ----
    bench_unary_f64(
        &ctx,
        "neg_f64_slice",
        &a64,
        &mut dst64,
        bopix_simd::neg_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "abs_f64_slice",
        &a64,
        &mut dst64,
        bopix_simd::abs_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "sqrt_f64_slice",
        &pos64,
        &mut dst64,
        bopix_simd::sqrt_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "exp_f64_slice",
        &exp64,
        &mut dst64,
        bopix_simd::exp_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "log_f64_slice",
        &pos64,
        &mut dst64,
        bopix_simd::log_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "sin_f64_slice",
        &trig64,
        &mut dst64,
        bopix_simd::sin_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "cos_f64_slice",
        &trig64,
        &mut dst64,
        bopix_simd::cos_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "sin_f64_payne_hanek",
        &trig64_payne_hanek,
        &mut dst64,
        bopix_simd::sin_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_unary_f64(
        &ctx,
        "cos_f64_payne_hanek",
        &trig64_payne_hanek,
        &mut dst64,
        bopix_simd::cos_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;

    // ---- f64 binary ----
    bench_binary_f64(
        &ctx,
        "add_f64_slice",
        &a64,
        &b64,
        &mut dst64,
        bopix_simd::add_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_binary_f64(
        &ctx,
        "sub_f64_slice",
        &a64,
        &b64,
        &mut dst64,
        bopix_simd::sub_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_binary_f64(
        &ctx,
        "mul_f64_slice",
        &a64,
        &b64,
        &mut dst64,
        bopix_simd::mul_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_binary_f64(
        &ctx,
        "div_f64_slice",
        &a64,
        &b64,
        &mut dst64,
        bopix_simd::div_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_binary_f64(
        &ctx,
        "min_f64_slice",
        &a64,
        &b64,
        &mut dst64,
        bopix_simd::min_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_binary_f64(
        &ctx,
        "max_f64_slice",
        &a64,
        &b64,
        &mut dst64,
        bopix_simd::max_f64_slice,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;
    bench_fma_f64(
        &ctx,
        &a64,
        &b64,
        &c64,
        &mut dst64,
        &mut scratch_s64,
        &mut scratch_v64,
    )?;

    // ---- canonical sums ----
    bench_canonical_sums(&ctx, &a32, &a64)?;

    // ---- float_batch conversions ----
    bench_float_batch(&a32)?;

    println!("timestamp_utc_end: {}", rfc3339_now());
    Ok(())
}

/// Entry point; exits non-zero only when a tier override or dispatch fails.
fn main() {
    if let Err(err) = run() {
        eprintln!("phase3_bench failed: {err:?}");
        std::process::exit(1);
    }
}
