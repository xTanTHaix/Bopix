//! Scalar safe-Rust symmetric/asymmetric quantizers and dequantizers with finite/zero guards.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;

use bopix_dtype::{
    bf16_to_f32, f16_to_f32, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3fn, f64_to_fp8_e5m2,
    fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
};
use bopix_error::{MemError, QuantError};
use bopix_mem::{MemoryGovernor, SharedBuffer};

use crate::packing::{encode_subbyte_raw, packed_byte_len, sext2, sext4, write_subbyte_raw};
use crate::scheme::{PackedPanelLayout, QuantFormat, QuantGranularity, ScaleDType, ZeroPointMode};
use crate::tensor::{
    QuantMeta, QuantTensor, decode_scale_bf16, decode_scale_f16, decode_scale_f32,
};

#[inline]
const fn is_non_finite_f32(v: f32) -> bool {
    (v.to_bits() & 0x7F80_0000) == 0x7F80_0000
}

fn find_first_non_finite(input: &[f32]) -> Option<usize> {
    for (idx, &v) in input.iter().enumerate() {
        if is_non_finite_f32(v) {
            return Some(idx);
        }
    }
    None
}

struct DequantBuffers<'a> {
    packed: &'a [u8],
    scales: &'a [u8],
    zero_points: Option<&'a [u8]>,
}

struct GroupLayout {
    granularity: QuantGranularity,
    numel: usize,
    outer: usize,
    axis_len: usize,
    inner: usize,
    cols: usize,
    groups_per_row: usize,
}

impl GroupLayout {
    fn new(
        shape: &[usize],
        granularity: QuantGranularity,
        numel: usize,
    ) -> Result<Self, QuantError> {
        let mut outer = 0usize;
        let mut axis_len = 0usize;
        let mut inner = 0usize;
        let mut cols = 0usize;
        let mut groups_per_row = 0usize;

        match granularity {
            QuantGranularity::PerTensor => {}
            QuantGranularity::PerChannel { axis } => {
                if axis >= shape.len() {
                    return Err(QuantError::AxisOutOfRange {
                        axis: isize::try_from(axis).unwrap_or(isize::MAX),
                        ndim: shape.len(),
                    });
                }
                axis_len = shape[axis];
                if numel > 0 {
                    // Safe: `numel > 0` guarantees every dimension product is bounded by `numel`.
                    outer = shape[..axis].iter().product();
                    inner = shape[axis + 1..].iter().product();
                }
            }
            QuantGranularity::BlockWise { group_size } => {
                if group_size == 0 {
                    return Err(QuantError::InvalidGroupSize {
                        group_size,
                        reason: "group_size must be positive",
                    });
                }
                cols = shape.last().copied().unwrap_or(1);
                groups_per_row = cols.div_ceil(group_size);
            }
        }

        Ok(Self {
            granularity,
            numel,
            outer,
            axis_len,
            inner,
            cols,
            groups_per_row,
        })
    }

    fn visit_ranges(&self, group_index: usize, mut f: impl FnMut(Range<usize>)) {
        match self.granularity {
            QuantGranularity::PerTensor => {
                if self.numel > 0 {
                    f(0..self.numel);
                }
            }
            QuantGranularity::PerChannel { .. } => {
                if self.inner > 0 {
                    for o in 0..self.outer {
                        let base = (o * self.axis_len + group_index) * self.inner;
                        f(base..base + self.inner);
                    }
                }
            }
            QuantGranularity::BlockWise { group_size } => {
                if self.groups_per_row > 0 && self.cols > 0 {
                    let row = group_index / self.groups_per_row;
                    let gc = group_index % self.groups_per_row;
                    let col_start = gc * group_size;
                    let col_end = col_start.saturating_add(group_size).min(self.cols);
                    let row_base = row * self.cols;
                    f((row_base + col_start)..(row_base + col_end));
                }
            }
        }
    }
}

#[derive(Copy, Clone)]
struct GroupQuantParams {
    scale_q: f32,
    zp: i8,
    format: QuantFormat,
    zero_mode: ZeroPointMode,
}

/// Quantizes an `f32` row-major slice into a validated [`QuantTensor`].
///
/// # Errors
///
/// Returns [`QuantError`] on invalid scheme, non-finite inputs (`NaN`/`±Inf`), input length
/// mismatch, unrepresentable rounded scale (`0.0`/`±Inf`), or governor/allocation failure.
pub fn quantize_f32(
    input: &[f32],
    shape: Vec<usize>,
    format: QuantFormat,
    zero_mode: ZeroPointMode,
    scale_dtype: ScaleDType,
    granularity: QuantGranularity,
    gov: &Arc<MemoryGovernor>,
) -> Result<QuantTensor, QuantError> {
    format.validate_mode(zero_mode)?;
    let meta = QuantMeta {
        shape,
        format,
        zero_mode,
        scale_dtype,
        granularity,
        panel_layout: PackedPanelLayout::LinearRowMajor,
    };
    let numel = meta.numel()?;
    if input.len() != numel {
        return Err(QuantError::InputLengthMismatch {
            expected: numel,
            actual: input.len(),
        });
    }

    let groups = meta.group_count()?;
    let layout = GroupLayout::new(&meta.shape, granularity, numel)?;
    let needs_zp = format.int_range(zero_mode).is_some() && zero_mode == ZeroPointMode::Asymmetric;

    let packed_bytes_len = MemoryGovernor::checked_byte_size(packed_byte_len(numel, format), 1)?;
    let scale_bytes_len = MemoryGovernor::checked_byte_size(groups, scale_dtype.byte_size())?;
    let zp_bytes_len = if needs_zp {
        MemoryGovernor::checked_byte_size(groups, 1)?
    } else {
        0
    };

    // Allocate all output buffers directly under `gov` with zero ungoverned scratch `Vec`s.
    // Zero-initialization guarantees unused trailing sub-byte padding bits remain strictly zero.
    let mut packed_buf = SharedBuffer::alloc_zeroed(packed_bytes_len, gov)?;
    let mut scales_buf = SharedBuffer::alloc_zeroed(scale_bytes_len, gov)?;
    let mut zp_buf = if needs_zp {
        Some(SharedBuffer::alloc_zeroed(zp_bytes_len, gov)?)
    } else {
        None
    };

    {
        let mut packed_write = packed_buf.try_begin_write_in_place("quantize_packed")?;
        let mut scales_write = scales_buf.try_begin_write_in_place("quantize_scales")?;
        let mut zp_write = match zp_buf.as_mut() {
            Some(buf) => Some(buf.try_begin_write_in_place("quantize_zero_points")?),
            None => None,
        };

        for g in 0..groups {
            let (scale_raw, domain_min, is_all_zero) =
                compute_group_scale(input, &layout, g, format, zero_mode)?;
            let scale_q = match encode_and_round_scale(scale_raw, scale_dtype, g, &mut scales_write)
            {
                Ok(scale) => scale,
                Err(err) => {
                    // Preserve `NonFiniteInput` precedence over scale overflow/underflow without
                    // paying a second pass on the finite happy path.
                    if let Some(bad_idx) = find_first_non_finite(input) {
                        return Err(QuantError::NonFiniteInput {
                            element_index: bad_idx,
                        });
                    }
                    return Err(err);
                }
            };
            let zp = if needs_zp && !is_all_zero {
                let (qmin, qmax) =
                    format
                        .int_range(zero_mode)
                        .ok_or(QuantError::UnsupportedScheme {
                            reason: "asymmetric zero-point requested for unsupported format",
                        })?;
                // Derive zero-point against the stored rounded `scale_q` rather than `scale_raw`.
                let raw_zp = f64::from(qmin) - (domain_min / f64::from(scale_q));
                clamp_round_i8(raw_zp, qmin, qmax)
            } else {
                0
            };
            if let Some(zw) = &mut zp_write {
                zw[g] = zp.to_ne_bytes()[0];
            }
            let params = GroupQuantParams {
                scale_q,
                zp,
                format,
                zero_mode,
            };
            apply_group_quant(input, &layout, g, params, &mut packed_write)?;
        }
    }

    let qt = QuantTensor {
        meta,
        packed: packed_buf,
        scales: scales_buf,
        zero_points: zp_buf,
    };
    qt.validate_invariants()?;
    Ok(qt)
}

/// Dequantizes a [`QuantTensor`] (in `LinearRowMajor` layout) back into `f32` values.
///
/// # Errors
///
/// Returns [`QuantError`] if invariants fail, layout is interleaved, or output allocation fails.
pub fn dequantize_f32(qt: &QuantTensor) -> Result<Vec<f32>, QuantError> {
    let scale_read = qt.scales.try_begin_read()?;
    let packed_read = qt.packed.try_begin_read()?;
    qt.validate_invariants_with_bytes(&packed_read, &scale_read)?;
    if !matches!(qt.meta.panel_layout, PackedPanelLayout::LinearRowMajor) {
        return Err(QuantError::InvalidPanelSpec {
            reason: "unpack interleaved panel before calling dequantize_f32",
        });
    }
    let numel = qt.meta.numel()?;
    let groups = qt.meta.group_count()?;
    let layout = GroupLayout::new(&qt.meta.shape, qt.meta.granularity, numel)?;

    let out_bytes = MemoryGovernor::checked_byte_size(numel, core::mem::size_of::<f32>())?;
    let mut out = Vec::new();
    out.try_reserve_exact(numel)
        .map_err(|_| MemError::OutOfMemory {
            requested: out_bytes,
        })?;
    out.resize(numel, 0.0_f32);

    let zp_read = match &qt.zero_points {
        Some(buf) => Some(buf.try_begin_read()?),
        None => None,
    };
    let bufs = DequantBuffers {
        packed: &packed_read,
        scales: &scale_read,
        zero_points: zp_read.as_deref(),
    };

    // Hoist both scale-dtype and element-format dispatch outside the group loop.
    match qt.meta.scale_dtype {
        ScaleDType::F32 => dequantize_by_scale(
            &layout,
            groups,
            &bufs,
            qt.meta.format,
            &mut out,
            decode_scale_f32,
        )?,
        ScaleDType::F16 => dequantize_by_scale(
            &layout,
            groups,
            &bufs,
            qt.meta.format,
            &mut out,
            decode_scale_f16,
        )?,
        ScaleDType::Bf16 => dequantize_by_scale(
            &layout,
            groups,
            &bufs,
            qt.meta.format,
            &mut out,
            decode_scale_bf16,
        )?,
    }
    Ok(out)
}

fn dequantize_by_scale<S>(
    layout: &GroupLayout,
    groups: usize,
    bufs: &DequantBuffers<'_>,
    format: QuantFormat,
    out: &mut [f32],
    decode_scale: S,
) -> Result<(), QuantError>
where
    S: Fn(&[u8], usize) -> Result<f32, QuantError>,
{
    match format {
        QuantFormat::Int2 => {
            for g in 0..groups {
                let scale = decode_scale(bufs.scales, g)?;
                let zp = bufs
                    .zero_points
                    .map_or(0i16, |z| i16::from(i8::from_ne_bytes([z[g]])));
                layout.visit_ranges(g, |range| {
                    for i in range {
                        let raw = (bufs.packed[i >> 2] >> ((i & 3) * 2)) & 0x03;
                        let code = sext2(raw);
                        out[i] = f32::from(i16::from(code) - zp) * scale;
                    }
                });
            }
        }
        QuantFormat::Int4 => {
            for g in 0..groups {
                let scale = decode_scale(bufs.scales, g)?;
                let zp = bufs
                    .zero_points
                    .map_or(0i16, |z| i16::from(i8::from_ne_bytes([z[g]])));
                layout.visit_ranges(g, |range| {
                    for i in range {
                        let raw = (bufs.packed[i >> 1] >> ((i & 1) * 4)) & 0x0F;
                        let code = sext4(raw);
                        out[i] = f32::from(i16::from(code) - zp) * scale;
                    }
                });
            }
        }
        QuantFormat::UInt4 => {
            for g in 0..groups {
                let scale = decode_scale(bufs.scales, g)?;
                let zp = bufs
                    .zero_points
                    .map_or(0i16, |z| i16::from(i8::from_ne_bytes([z[g]])));
                layout.visit_ranges(g, |range| {
                    for i in range {
                        let raw = (bufs.packed[i >> 1] >> ((i & 1) * 4)) & 0x0F;
                        out[i] = f32::from(i16::from(raw) - zp) * scale;
                    }
                });
            }
        }
        QuantFormat::Fp8E4M3Fn => {
            for g in 0..groups {
                let scale = decode_scale(bufs.scales, g)?;
                layout.visit_ranges(g, |range| {
                    for i in range {
                        out[i] = fp8_e4m3fn_to_f32(bufs.packed[i]) * scale;
                    }
                });
            }
        }
        QuantFormat::Fp8E5M2 => {
            for g in 0..groups {
                let scale = decode_scale(bufs.scales, g)?;
                layout.visit_ranges(g, |range| {
                    for i in range {
                        out[i] = fp8_e5m2_to_f32(bufs.packed[i]) * scale;
                    }
                });
            }
        }
    }
    Ok(())
}

fn compute_group_scale(
    input: &[f32],
    layout: &GroupLayout,
    group_index: usize,
    format: QuantFormat,
    zero_mode: ZeroPointMode,
) -> Result<(f64, f64, bool), QuantError> {
    let mut has_elems = false;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut abs_max = 0.0_f32;
    let mut first_bad: Option<usize> = None;
    layout.visit_ranges(group_index, |range| {
        if first_bad.is_some() {
            return;
        }
        let start = range.start;
        for (offset, &v) in input[range].iter().enumerate() {
            if is_non_finite_f32(v) {
                first_bad = Some(start + offset);
                return;
            }
            has_elems = true;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            let a = v.abs();
            if a > abs_max {
                abs_max = a;
            }
        }
    });
    if let Some(bad_idx) = first_bad {
        // `PerChannel` visits non-contiguous slices across groups, so check earlier elements on
        // the error path to report the exact first offending index.
        let exact_idx = if matches!(layout.granularity, QuantGranularity::PerChannel { .. }) {
            find_first_non_finite(&input[..bad_idx]).unwrap_or(bad_idx)
        } else {
            bad_idx
        };
        return Err(QuantError::NonFiniteInput {
            element_index: exact_idx,
        });
    }
    if !has_elems || abs_max == 0.0 {
        return Ok((1.0, 0.0, true));
    }
    if let Some(fp8_max) = format.fp8_max_finite() {
        return Ok((f64::from(abs_max) / f64::from(fp8_max), 0.0, false));
    }
    let (qmin, qmax) = format
        .int_range(zero_mode)
        .ok_or(QuantError::UnsupportedScheme {
            reason: "unsupported format and zero-point mode combination",
        })?;
    if zero_mode == ZeroPointMode::Symmetric {
        return Ok((f64::from(abs_max) / f64::from(qmax), 0.0, false));
    }
    // Always include 0.0 in asymmetric ranges so constant negative and offset blocks preserve
    // exact zero-point representability, and compute the span in `f64` to prevent `f32` overflow.
    let domain_min = f64::from(min_v).min(0.0);
    let domain_max = f64::from(max_v).max(0.0);
    let span_val = domain_max - domain_min;
    let code_span = f64::from(i16::from(qmax) - i16::from(qmin));
    Ok((span_val / code_span, domain_min, false))
}

fn apply_group_quant(
    input: &[f32],
    layout: &GroupLayout,
    group_index: usize,
    params: GroupQuantParams,
    packed_write: &mut [u8],
) -> Result<(), QuantError> {
    let scale_f64 = f64::from(params.scale_q);
    if params.format.fp8_max_finite().is_some() {
        layout.visit_ranges(group_index, |range| {
            for idx in range {
                // Dividing directly in `f64` avoids `1.0 / subnormal_f32 == +Inf` and `0.0 * Inf`.
                let scaled = f64::from(input[idx]) / scale_f64;
                let byte = match params.format {
                    QuantFormat::Fp8E4M3Fn => f64_to_fp8_e4m3fn(scaled),
                    QuantFormat::Fp8E5M2 => f64_to_fp8_e5m2(scaled),
                    _ => 0,
                };
                packed_write[idx] = byte;
            }
        });
        return Ok(());
    }

    let (qmin, qmax) =
        params
            .format
            .int_range(params.zero_mode)
            .ok_or(QuantError::UnsupportedScheme {
                reason: "unsupported format and zero-point mode combination",
            })?;
    let zp_f64 = f64::from(params.zp);
    layout.visit_ranges(group_index, |range| {
        for idx in range {
            let q = f64::from(input[idx]) / scale_f64 + zp_f64;
            let mut code = clamp_round_i8(q, qmin, qmax);
            // Step toward `zp` if `(code - zp) * scale_q` overflows `f32` (e.g.
            // `[-f32::MAX, f32::MAX]` in asymmetric `Int4` where `round(-7.5) == -8`).
            while code != params.zp {
                let diff = f32::from(i16::from(code) - i16::from(params.zp));
                if (diff * params.scale_q).is_finite() {
                    break;
                }
                if code < params.zp {
                    code += 1;
                } else {
                    code -= 1;
                }
            }
            let raw = encode_subbyte_raw(code, params.format);
            write_subbyte_raw(packed_write, idx, raw, params.format);
        }
    });
    Ok(())
}

fn encode_and_round_scale(
    raw: f64,
    scale_dtype: ScaleDType,
    group_index: usize,
    out: &mut [u8],
) -> Result<f32, QuantError> {
    if !raw.is_finite() || raw <= 0.0 {
        return Err(QuantError::InvalidScaleValue { group_index });
    }
    let step = scale_dtype.byte_size();
    let off = group_index
        .checked_mul(step)
        .ok_or(QuantError::ScaleBufferMismatch {
            expected: usize::MAX,
            actual: out.len(),
        })?;
    let end = off
        .checked_add(step)
        .ok_or(QuantError::ScaleBufferMismatch {
            expected: usize::MAX,
            actual: out.len(),
        })?;
    let actual_len = out.len();
    let slice = out
        .get_mut(off..end)
        .ok_or(QuantError::ScaleBufferMismatch {
            expected: end,
            actual: actual_len,
        })?;

    let decoded = match scale_dtype {
        ScaleDType::F32 => {
            #[allow(clippy::cast_possible_truncation)]
            let val = raw as f32;
            slice.copy_from_slice(&val.to_le_bytes());
            val
        }
        ScaleDType::F16 => {
            let bits = f64_to_f16(raw);
            slice.copy_from_slice(&bits.to_le_bytes());
            f16_to_f32(bits)
        }
        ScaleDType::Bf16 => {
            let bits = f64_to_bf16(raw);
            slice.copy_from_slice(&bits.to_le_bytes());
            bf16_to_f32(bits)
        }
    };
    if !decoded.is_finite() || decoded <= 0.0 {
        return Err(QuantError::InvalidScaleValue { group_index });
    }
    Ok(decoded)
}

#[allow(clippy::cast_possible_truncation)]
fn clamp_round_i8(x: f64, qmin: i8, qmax: i8) -> i8 {
    const MAGIC_F64: f64 = 4_503_599_627_370_496.0; // 2^52
    let lo = f64::from(qmin);
    let hi = f64::from(qmax);
    if !x.is_finite() {
        return if x.is_sign_positive() { qmax } else { qmin };
    }
    if x <= lo {
        return qmin;
    }
    if x >= hi {
        return qmax;
    }
    // `x` is strictly within `(lo, hi) ⊆ (-128.0, 127.0)`. Adding and subtracting `±2^52` shifts
    // the ULP to exactly `1.0`, performing exact IEEE-754 round-half-to-even without branches in
    // pure `core` (`#![no_std]`).
    let magic = f64::from_bits(MAGIC_F64.to_bits() | (x.to_bits() & (1u64 << 63)));
    let rounded = (x + magic) - magic;
    rounded as i8
}
