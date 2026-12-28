//! Joint multi-operand axis coalescing and stride sorter.
//!
//! The plan builder broadcasts every input operand to a common shape (validating an explicit `out`
//! operand matches that shape without broadcasting it), drops size-1 axes, orders the surviving
//! axes from outer to inner, merges adjacent axes that are contiguous for *every* operand, and
//! finally classifies the inner loop into one of the three dispatch speeds.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use bopix_array::{NdArray, broadcast_shapes, checked_numel, compute_c_strides};
use bopix_error::IterError;

/// Target L1 data cache working-set budget per tile (bytes).
pub const L1_TILE_BYTES: usize = 32 * 1024;
/// Minimum elements per strided gather/scatter tile when the L1 byte budget permits.
pub const MIN_TILE_ELEMS: usize = 256;
/// Maximum elements per strided gather/scatter tile.
pub const MAX_TILE_ELEMS: usize = 1024;

/// Selected inner-loop strategy for a coalesced iteration plan.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum InnerDispatch {
    /// Zero total elements (no kernel call).
    Empty,
    /// Single element (0-D or all unit axes).
    Scalar,
    /// All non-broadcast operands and output advance by `+item_size` on the innermost axis.
    ContiguousFastPath,
    /// At least one input has `stride == 0` while output (or at least one operand when
    /// `has_output == false`) advances contiguously.
    BroadcastSplat,
    /// General strided / negative-stride operands gathered/scattered in L1 tiles.
    L1BufferedGatherScatter {
        /// Number of elements processed per L1-resident tile.
        tile_elems: usize,
    },
}

/// Coalesced joint axis descriptor across `N` operands.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct CoalescedPlan {
    /// Surviving joint iteration shape from outermost to innermost axis.
    pub shape: Vec<usize>,
    /// Row-major `strides_per_op[op_idx][axis_idx]` in bytes (outer -> inner).
    pub strides_per_op: Vec<Vec<isize>>,
    /// Element byte size for each operand.
    pub item_sizes: Vec<usize>,
    /// Selected inner-loop execution strategy.
    pub dispatch: InnerDispatch,
    /// Total number of logical output elements.
    pub total_numel: usize,
    /// `true` iff every operand's backing buffer is 64-byte aligned and starts at a 64-byte
    /// aligned byte offset (Phase 3 `bopix-simd` seam).
    pub simd_aligned_64: bool,
}

struct AxisInfo {
    axis: usize,
    out_abs: Option<i128>,
    min_input_abs: Option<i128>,
    has_input_zero: bool,
}

impl AxisInfo {
    fn primary_key(&self) -> i128 {
        match self.out_abs {
            Some(value) => value,
            None => self.min_input_abs.unwrap_or(i128::MAX),
        }
    }
}

impl CoalescedPlan {
    /// Builds a joint plan for broadcasted operand views (last operand may be `out`).
    ///
    /// When `has_output` is `true` and multiple operands are given, the inputs are broadcasted
    /// first and the final `out` operand must already match that exact shape rather than being
    /// broadcast silently.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::EmptyOperandList`] when `operands` is empty,
    /// [`IterError::UnsupportedOpDType`] for sub-byte dtypes, [`IterError::InvalidTileSize`] when
    /// `tile_override` is zero, exceeds [`MAX_TILE_ELEMS`], or exceeds [`L1_TILE_BYTES`] summed
    /// across all operands, [`IterError::OutputShapeMismatch`] when `has_output` is `true` and
    /// `out`'s shape differs from the broadcasted input shape, or wrapped broadcast/shape errors.
    pub fn build(
        operands: &[&NdArray],
        has_output: bool,
        tile_override: Option<usize>,
    ) -> Result<Self, IterError> {
        if operands.is_empty() {
            return Err(IterError::EmptyOperandList {
                op: "CoalescedPlan::build",
            });
        }

        let item_sizes = collect_item_sizes(operands, "CoalescedPlan::build")?;
        validate_tile_override(tile_override, &item_sizes)?;
        let target_shape = resolve_target_shape(operands, has_output)?;
        let expanded_strides: Vec<Vec<isize>> = operands
            .iter()
            .map(|arr| expand_strides(arr, &target_shape))
            .collect();
        let all_native = operands.iter().all(|arr| !arr.dtype().needs_endian_swap());
        let simd_aligned_64 = operands.iter().copied().all(is_operand_simd_aligned_64);

        finish_plan(
            target_shape,
            expanded_strides,
            item_sizes,
            has_output,
            all_native,
            simd_aligned_64,
            tile_override,
        )
    }

    /// Builds a joint plan for `inputs` writing into a freshly allocated C-contiguous output of
    /// `out_shape` and `out_item_size`, avoiding dummy template [`NdArray`] construction.
    ///
    /// Freshly allocated outputs are backed by 64-byte aligned buffers at offset `0`, so
    /// [`Self::simd_aligned_64`] depends solely on `inputs`.
    ///
    /// # Errors
    ///
    /// Returns [`IterError::EmptyOperandList`] when `inputs` is empty,
    /// [`IterError::UnsupportedOpDType`] for sub-byte input dtypes or `out_item_size == 0`,
    /// [`IterError::InvalidTileSize`] for an invalid `tile_override`,
    /// [`IterError::OutputShapeMismatch`] when `out_shape` disagrees with the broadcasted input
    /// shape, or wrapped broadcast/shape errors.
    pub fn build_for_fresh_out(
        inputs: &[&NdArray],
        out_shape: &[usize],
        out_item_size: usize,
        out_native: bool,
        tile_override: Option<usize>,
    ) -> Result<Self, IterError> {
        const OP: &str = "CoalescedPlan::build_for_fresh_out";
        if inputs.is_empty() {
            return Err(IterError::EmptyOperandList { op: OP });
        }
        if out_item_size == 0 {
            return Err(IterError::UnsupportedOpDType {
                op: OP,
                dtype: format!("item_size={out_item_size}"),
            });
        }

        let mut item_sizes = collect_item_sizes(inputs, OP)?;
        item_sizes.push(out_item_size);
        validate_tile_override(tile_override, &item_sizes)?;

        let mut bcast_shape = inputs[0].shape().to_vec();
        for arr in &inputs[1..] {
            bcast_shape = broadcast_shapes(&bcast_shape, arr.shape(), OP)?;
        }
        if out_shape != bcast_shape.as_slice() {
            return Err(IterError::OutputShapeMismatch {
                expected: bcast_shape,
                actual: out_shape.to_vec(),
            });
        }

        let mut expanded_strides: Vec<Vec<isize>> = Vec::with_capacity(inputs.len() + 1);
        for arr in inputs {
            expanded_strides.push(expand_strides(arr, out_shape));
        }
        let mut out_strides = compute_c_strides(out_shape, out_item_size)?;
        for (slot, &dim) in out_strides.iter_mut().zip(out_shape.iter()) {
            if dim <= 1 {
                *slot = 0;
            }
        }
        expanded_strides.push(out_strides);

        let all_native = out_native && inputs.iter().all(|arr| !arr.dtype().needs_endian_swap());
        let simd_aligned_64 = inputs.iter().copied().all(is_operand_simd_aligned_64);

        finish_plan(
            bcast_shape,
            expanded_strides,
            item_sizes,
            true,
            all_native,
            simd_aligned_64,
            tile_override,
        )
    }

    /// Computes a deterministic tile size keeping the combined byte footprint across all operands
    /// within [`L1_TILE_BYTES`] (capped at [`MAX_TILE_ELEMS`] and clamped at least to `1`).
    ///
    /// When the summed element byte size exceeds `L1_TILE_BYTES / MIN_TILE_ELEMS` (`128 B/elem`),
    /// the L1 budget takes precedence over [`MIN_TILE_ELEMS`].
    #[must_use]
    pub fn default_tile_elems(item_sizes: &[usize]) -> usize {
        let total_item_bytes = item_sizes
            .iter()
            .copied()
            .fold(0usize, usize::saturating_add)
            .max(1);
        (L1_TILE_BYTES / total_item_bytes).clamp(1, MAX_TILE_ELEMS)
    }
}

#[inline]
fn is_operand_simd_aligned_64(arr: &NdArray) -> bool {
    arr.raw_buffer().is_aligned_to_pow2(64) && arr.byte_offset().trailing_zeros() >= 6
}

fn finish_plan(
    target_shape: Vec<usize>,
    expanded_strides: Vec<Vec<isize>>,
    item_sizes: Vec<usize>,
    has_output: bool,
    all_native: bool,
    simd_aligned_64: bool,
    tile_override: Option<usize>,
) -> Result<CoalescedPlan, IterError> {
    let op_count = expanded_strides.len();
    let total_numel = checked_numel(&target_shape)?;

    if target_shape.contains(&0) {
        return Ok(CoalescedPlan {
            shape: target_shape,
            strides_per_op: expanded_strides,
            item_sizes,
            dispatch: InnerDispatch::Empty,
            total_numel: 0,
            simd_aligned_64,
        });
    }
    if total_numel == 1 {
        return Ok(CoalescedPlan {
            shape: Vec::new(),
            strides_per_op: vec![Vec::new(); op_count],
            item_sizes,
            dispatch: InnerDispatch::Scalar,
            total_numel: 1,
            simd_aligned_64,
        });
    }

    let axes = collect_sorted_axes(&target_shape, &expanded_strides, has_output);
    let (shape, strides_per_op) = coalesce_axes(&axes, &target_shape, &expanded_strides, op_count);
    let dispatch = classify_dispatch(
        &shape,
        &strides_per_op,
        &item_sizes,
        has_output,
        all_native,
        tile_override,
    );

    Ok(CoalescedPlan {
        shape,
        strides_per_op,
        item_sizes,
        dispatch,
        total_numel,
        simd_aligned_64,
    })
}

fn collect_item_sizes(operands: &[&NdArray], op: &'static str) -> Result<Vec<usize>, IterError> {
    let mut item_sizes = Vec::with_capacity(operands.len());
    for arr in operands {
        let Some(item_size) = arr.dtype().item_size() else {
            return Err(IterError::UnsupportedOpDType {
                op,
                dtype: format!("{}", arr.dtype()),
            });
        };
        item_sizes.push(item_size);
    }
    Ok(item_sizes)
}

fn validate_tile_override(
    tile_override: Option<usize>,
    item_sizes: &[usize],
) -> Result<(), IterError> {
    let Some(requested) = tile_override else {
        return Ok(());
    };
    let total_item_bytes = item_sizes
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add)
        .max(1);
    let fits = requested != 0
        && requested <= MAX_TILE_ELEMS
        && requested
            .checked_mul(total_item_bytes)
            .is_some_and(|bytes| bytes <= L1_TILE_BYTES);
    if !fits {
        return Err(IterError::InvalidTileSize {
            tile_elems: requested,
        });
    }
    Ok(())
}

fn resolve_target_shape(operands: &[&NdArray], has_output: bool) -> Result<Vec<usize>, IterError> {
    let input_end = if has_output && operands.len() > 1 {
        operands.len() - 1
    } else {
        operands.len()
    };
    let mut target_shape = operands[0].shape().to_vec();
    for arr in &operands[1..input_end] {
        target_shape = broadcast_shapes(&target_shape, arr.shape(), "CoalescedPlan::build")?;
    }
    if has_output && operands.len() > 1 {
        let out_shape = operands[operands.len() - 1].shape();
        if out_shape != target_shape.as_slice() {
            return Err(IterError::OutputShapeMismatch {
                expected: target_shape,
                actual: out_shape.to_vec(),
            });
        }
    }
    Ok(target_shape)
}

fn collect_sorted_axes(
    target_shape: &[usize],
    expanded_strides: &[Vec<isize>],
    has_output: bool,
) -> Vec<AxisInfo> {
    let op_count = expanded_strides.len();
    let input_end = if has_output {
        op_count.saturating_sub(1)
    } else {
        op_count
    };
    let mut axes: Vec<AxisInfo> = Vec::with_capacity(target_shape.len());
    for (axis, &dim) in target_shape.iter().enumerate() {
        if dim <= 1 {
            continue;
        }
        let out_abs = if has_output {
            let stride = expanded_strides[op_count - 1][axis];
            if stride != 0 {
                Some(abs_i128(stride))
            } else {
                None
            }
        } else {
            None
        };
        let mut min_input_abs: Option<i128> = None;
        let mut has_input_zero = false;
        for strides in &expanded_strides[..input_end] {
            let stride = strides[axis];
            if stride == 0 {
                has_input_zero = true;
            } else {
                let magnitude = abs_i128(stride);
                min_input_abs = Some(match min_input_abs {
                    Some(current) => current.min(magnitude),
                    None => magnitude,
                });
            }
        }
        axes.push(AxisInfo {
            axis,
            out_abs,
            min_input_abs,
            has_input_zero,
        });
    }
    axes.sort_by(|left, right| {
        right
            .primary_key()
            .cmp(&left.primary_key())
            .then_with(|| right.has_input_zero.cmp(&left.has_input_zero))
            .then_with(|| left.axis.cmp(&right.axis))
    });
    axes
}

fn coalesce_axes(
    axes: &[AxisInfo],
    target_shape: &[usize],
    expanded_strides: &[Vec<isize>],
    op_count: usize,
) -> (Vec<usize>, Vec<Vec<isize>>) {
    let mut shape: Vec<usize> = Vec::with_capacity(axes.len());
    let mut strides_per_op: Vec<Vec<isize>> = vec![Vec::new(); op_count];

    for info in axes {
        let dim = target_shape[info.axis];
        let last = shape.len().saturating_sub(1);
        let can_merge = !shape.is_empty()
            && isize::try_from(dim).is_ok_and(|dim_isize| {
                strides_per_op.iter().zip(expanded_strides.iter()).all(
                    |(op_strides, exp_strides)| {
                        let outer_stride = op_strides[last];
                        let inner_stride = exp_strides[info.axis];
                        inner_stride
                            .checked_mul(dim_isize)
                            .is_some_and(|expected| outer_stride == expected)
                    },
                )
            });
        if can_merge {
            if let Some(merged) = shape[last].checked_mul(dim) {
                shape[last] = merged;
                for (strides, exp_strides) in strides_per_op.iter_mut().zip(expanded_strides.iter())
                {
                    if let Some(slot) = strides.last_mut() {
                        *slot = exp_strides[info.axis];
                    }
                }
                continue;
            }
        }
        shape.push(dim);
        for (strides, exp_strides) in strides_per_op.iter_mut().zip(expanded_strides.iter()) {
            strides.push(exp_strides[info.axis]);
        }
    }
    (shape, strides_per_op)
}

fn classify_dispatch(
    shape: &[usize],
    strides_per_op: &[Vec<isize>],
    item_sizes: &[usize],
    has_output: bool,
    all_native: bool,
    tile_override: Option<usize>,
) -> InnerDispatch {
    let inner = shape.len().saturating_sub(1);
    let all_contiguous = all_native
        && strides_per_op
            .iter()
            .zip(item_sizes.iter())
            .all(|(op_strides, &item_size)| {
                op_strides[inner] == isize::try_from(item_size).unwrap_or(isize::MAX)
            });
    if all_contiguous {
        return InnerDispatch::ContiguousFastPath;
    }

    let is_splat = all_native
        && if has_output {
            let out_idx = strides_per_op.len() - 1;
            let out_item = isize::try_from(item_sizes[out_idx]).unwrap_or(isize::MAX);
            if strides_per_op[out_idx][inner] == out_item {
                let mut any_zero = false;
                let mut all_valid = true;
                for (op_strides, &item_size) in strides_per_op[..out_idx]
                    .iter()
                    .zip(item_sizes[..out_idx].iter())
                {
                    let stride = op_strides[inner];
                    let item_isize = isize::try_from(item_size).unwrap_or(isize::MAX);
                    if stride == 0 {
                        any_zero = true;
                    } else if stride != item_isize {
                        all_valid = false;
                        break;
                    }
                }
                all_valid && any_zero
            } else {
                false
            }
        } else {
            // Without an explicit output, accept BroadcastSplat whenever at least one operand
            // advances contiguously and every remaining operand is contiguous or broadcast (0).
            let mut any_contig = false;
            let mut any_zero = false;
            let mut all_valid = true;
            for (op_strides, &item_size) in strides_per_op.iter().zip(item_sizes.iter()) {
                let stride = op_strides[inner];
                let item_isize = isize::try_from(item_size).unwrap_or(isize::MAX);
                if stride == item_isize {
                    any_contig = true;
                } else if stride == 0 {
                    any_zero = true;
                } else {
                    all_valid = false;
                    break;
                }
            }
            all_valid && any_contig && any_zero
        };

    if is_splat {
        InnerDispatch::BroadcastSplat
    } else {
        let tile_elems = match tile_override {
            Some(requested) => requested,
            None => CoalescedPlan::default_tile_elems(item_sizes),
        };
        InnerDispatch::L1BufferedGatherScatter { tile_elems }
    }
}

fn abs_i128(value: isize) -> i128 {
    let wide = value as i128;
    if wide < 0 { -wide } else { wide }
}

fn expand_strides(arr: &NdArray, target_shape: &[usize]) -> Vec<isize> {
    let target_rank = target_shape.len();
    let src_rank = arr.ndim();
    let pad = target_rank.saturating_sub(src_rank);
    let mut out = vec![0isize; target_rank];
    for (axis, (slot, &target_dim)) in out.iter_mut().zip(target_shape.iter()).enumerate() {
        if target_dim <= 1 || axis < pad {
            *slot = 0;
            continue;
        }
        let src_axis = axis - pad;
        if src_axis >= src_rank || arr.shape()[src_axis] == 1 {
            *slot = 0;
        } else {
            *slot = arr.strides()[src_axis];
        }
    }
    out
}
