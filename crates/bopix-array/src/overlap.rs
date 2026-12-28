//! Layer-1 (`O(1)` bounding-box) & Layer-2 (`O(ndim)` exact identity) memory overlap guard,
//! plus the [`OverlapOracle`] trait seam for Phase 2's Bounded Diophantine GCD solver.

use crate::ndarray::NdArray;
use crate::span::{ByteSpan, compute_byte_span};

/// Aliasing relationship between two array views.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum OverlapStatus {
    /// Mathematically proven disjoint (zero staging copy needed).
    Disjoint,
    /// Identical buffer, offset, item size, shape, and non-broadcast strides.
    ExactIdentical,
    /// Bounding boxes intersect; conservatively stage unless Layer-3 proves safe.
    MaybeOverlap,
}

/// Extension seam implemented by Phase 2's Layer-3 Bounded Diophantine GCD solver.
pub trait OverlapOracle: Send + Sync {
    /// Determines aliasing status between `a` and `b`.
    fn check_overlap(&self, a: &NdArray, b: &NdArray) -> OverlapStatus;
}

/// Executes Phase 1 Layer-1 and Layer-2 overlap detection.
#[must_use]
pub fn check_overlap_l1_l2(a: &NdArray, b: &NdArray) -> OverlapStatus {
    check_overlap_l1_l2_with_spans(a, b).0
}

/// Executes Layer-1 and Layer-2 overlap detection and returns precomputed [`ByteSpan`]s on
/// [`OverlapStatus::MaybeOverlap`] so Layer-3 avoids recomputing bounding boxes.
pub(crate) fn check_overlap_l1_l2_with_spans(
    a: &NdArray,
    b: &NdArray,
) -> (OverlapStatus, Option<(ByteSpan, ByteSpan)>) {
    // Layer 1a: distinct backing allocations cannot alias.
    if !a.raw_buffer().ptr_eq(b.raw_buffer()) {
        return (OverlapStatus::Disjoint, None);
    }
    let Some(item_a) = a.dtype().item_size() else {
        return (OverlapStatus::MaybeOverlap, None);
    };
    let Some(item_b) = b.dtype().item_size() else {
        return (OverlapStatus::MaybeOverlap, None);
    };
    let Ok(span_a) = compute_byte_span(
        a.byte_offset(),
        a.shape(),
        a.strides(),
        item_a,
        a.raw_buffer().len(),
    ) else {
        return (OverlapStatus::MaybeOverlap, None);
    };
    let Ok(span_b) = compute_byte_span(
        b.byte_offset(),
        b.shape(),
        b.strides(),
        item_b,
        b.raw_buffer().len(),
    ) else {
        return (OverlapStatus::MaybeOverlap, None);
    };

    // Layer 1b: empty arrays or non-overlapping byte bounding boxes are disjoint.
    let (Some(sa), Some(sb)) = (span_a, span_b) else {
        return (OverlapStatus::Disjoint, None);
    };
    if sa.max_byte_excl <= sb.min_byte || sb.max_byte_excl <= sa.min_byte {
        return (OverlapStatus::Disjoint, None);
    }

    // Layer 2: exact elementwise identity without broadcast zero-strides.
    if a.byte_offset() == b.byte_offset()
        && item_a == item_b
        && a.shape() == b.shape()
        && a.strides() == b.strides()
        && !a.flags().has_zero_stride()
    {
        return (OverlapStatus::ExactIdentical, Some((sa, sb)));
    }

    (OverlapStatus::MaybeOverlap, Some((sa, sb)))
}
