//! Compiler-grade ASCII diagnostic renderers usable in `#![no_std]` contexts.

use alloc::vec::Vec;
use core::fmt;

use crate::codes::ErrorCode;
use crate::types::BroadcastMismatch;

/// Computes base-10 digit count of a `usize` without heap allocation.
#[inline]
const fn digit_width(mut value: usize) -> usize {
    let mut digits = 1;
    while value >= 10 {
        value /= 10;
        digits += 1;
    }
    digits
}

/// Renders a right-aligned axis diagram pinpointing a broadcast mismatch.
///
/// # Errors
///
/// Propagates formatting errors from `f`.
pub fn format_broadcast_mismatch(f: &mut impl fmt::Write, err: &BroadcastMismatch) -> fmt::Result {
    const PREFIX_LEN: usize = 15; // "  RHS shape : (".len()
    const INLINE_RANK_LIMIT: usize = 8;

    let max_rank = err.lhs_shape.len().max(err.rhs_shape.len());
    let lhs_pad = max_rank - err.lhs_shape.len();
    let rhs_pad = max_rank - err.rhs_shape.len();

    // Avoid heap allocation for common <= 8D tensors; spill to Vec only above INLINE_RANK_LIMIT.
    let mut stack_widths = [0_usize; INLINE_RANK_LIMIT];
    let mut heap_widths = Vec::new();
    let col_widths: &[usize] = if max_rank <= INLINE_RANK_LIMIT {
        fill_col_widths(&mut stack_widths[..max_rank], err, lhs_pad, rhs_pad);
        &stack_widths[..max_rank]
    } else {
        heap_widths.resize(max_rank, 0);
        fill_col_widths(&mut heap_widths, err, lhs_pad, rhs_pad);
        &heap_widths
    };

    writeln!(
        f,
        "bopix::ShapeError [{}]: Cannot broadcast arrays for op `{}`",
        ErrorCode::ArrayBroadcastMismatch,
        err.op
    )?;

    write_padded_shape_line(f, "  LHS shape : (", &err.lhs_shape, lhs_pad, col_widths)?;
    write_padded_shape_line(f, "  RHS shape : (", &err.rhs_shape, rhs_pad, col_widths)?;

    if max_rank == 0 {
        writeln!(
            f,
            "  Mismatch  : axis {} ({} != {}; neither dimension is 1)",
            err.mismatch_axis, err.lhs_dim, err.rhs_dim
        )?;
    } else {
        // Align caret line directly beneath the mismatching column in the shape tuple lines.
        let mut caret_offset = PREFIX_LEN;
        let target_col = err.mismatch_axis.min(max_rank - 1);
        for width in col_widths.iter().take(target_col) {
            caret_offset += *width + 2; // ", "
        }
        let caret_len = col_widths.get(target_col).copied().unwrap_or(1);

        for _ in 0..caret_offset {
            f.write_char(' ')?;
        }
        for _ in 0..caret_len {
            f.write_char('^')?;
        }
        writeln!(
            f,
            " mismatch at axis {} ({} != {}; neither dimension is 1)",
            err.mismatch_axis, err.lhs_dim, err.rhs_dim
        )?;
    }
    write!(f, "  Hint      : {}", err.hint)
}

fn fill_col_widths(
    col_widths: &mut [usize],
    err: &BroadcastMismatch,
    lhs_pad: usize,
    rhs_pad: usize,
) {
    for (col, slot) in col_widths.iter_mut().enumerate() {
        let lw = col
            .checked_sub(lhs_pad)
            .map_or(1, |i| digit_width(err.lhs_shape[i]));
        let rw = col
            .checked_sub(rhs_pad)
            .map_or(1, |i| digit_width(err.rhs_shape[i]));
        *slot = lw.max(rw);
    }
}

fn write_padded_shape_line(
    f: &mut impl fmt::Write,
    prefix: &str,
    shape: &[usize],
    leading_pad: usize,
    col_widths: &[usize],
) -> fmt::Result {
    f.write_str(prefix)?;
    for (col, &width) in col_widths.iter().enumerate() {
        if col > 0 {
            if col <= leading_pad {
                f.write_str("  ")?;
            } else {
                f.write_str(", ")?;
            }
        }
        if let Some(idx) = col.checked_sub(leading_pad) {
            write!(f, "{:>width$}", shape[idx], width = width)?;
        } else {
            for _ in 0..width {
                f.write_char(' ')?;
            }
        }
    }
    writeln!(f, ")")
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;

    use super::*;

    #[test]
    fn renders_exact_caret_alignment_same_rank() {
        let err = BroadcastMismatch {
            op: "add",
            lhs_shape: vec![64, 1, 512, 128],
            rhs_shape: vec![64, 16, 256, 128],
            mismatch_axis: 2,
            lhs_dim: 512,
            rhs_dim: 256,
            hint: "Use `.reshape(...)` or `.slice(...)` along axis 2 before broadcasting.",
        };
        let mut out = String::new();
        format_broadcast_mismatch(&mut out, &err).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 5);
        assert!(lines[0].contains("[E0204]"));
        let rhs_pos = lines[2].find("256").unwrap();
        let caret_pos = lines[3].find("^^^").unwrap();
        assert_eq!(rhs_pos, caret_pos);
    }

    #[test]
    fn renders_exact_caret_alignment_different_rank_and_zero_dim() {
        let err = BroadcastMismatch {
            op: "mul",
            lhs_shape: vec![0, 128],
            rhs_shape: vec![64, 16, 2, 128],
            mismatch_axis: 2,
            lhs_dim: 0,
            rhs_dim: 2,
            hint: "Check axis 2 extent.",
        };
        let mut out = String::new();
        format_broadcast_mismatch(&mut out, &err).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        let rhs_col = lines[2].find(" 2,").unwrap() + 1;
        let caret_col = lines[3].find('^').unwrap();
        assert_eq!(rhs_col, caret_col);
        assert!(lines[3].contains("(0 != 2; neither dimension is 1)"));
    }

    #[test]
    fn renders_wide_dimensions_accurately() {
        let err = BroadcastMismatch {
            op: "sub",
            lhs_shape: vec![1_000_000],
            rhs_shape: vec![999_999],
            mismatch_axis: 0,
            lhs_dim: 1_000_000,
            rhs_dim: 999_999,
            hint: "Align extents.",
        };
        let mut out = String::new();
        format_broadcast_mismatch(&mut out, &err).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        let lhs_col = lines[1].find("1000000").unwrap();
        let caret_col = lines[3].find("^^^^^^^").unwrap();
        assert_eq!(lhs_col, caret_col);
    }

    #[test]
    fn renders_scalar_zero_rank_without_stray_caret() {
        let err = BroadcastMismatch {
            op: "scalar_op",
            lhs_shape: vec![],
            rhs_shape: vec![],
            mismatch_axis: 0,
            lhs_dim: 1,
            rhs_dim: 2,
            hint: "Scalar shapes have no axes to broadcast.",
        };
        let mut out = String::new();
        format_broadcast_mismatch(&mut out, &err).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 5);
        assert!(lines[0].contains("[E0204]"));
        assert_eq!(lines[1], "  LHS shape : ()");
        assert_eq!(lines[2], "  RHS shape : ()");
        assert!(!lines[3].contains('^'));
        assert!(lines[3].contains("axis 0 (1 != 2; neither dimension is 1)"));
        assert!(lines[4].contains("Scalar shapes"));
    }

    #[test]
    fn renders_exact_caret_alignment_rank_8_inline_and_rank_10_spill() {
        let err8 = BroadcastMismatch {
            op: "add8",
            lhs_shape: vec![2, 3, 4, 5, 1, 7, 8, 9],
            rhs_shape: vec![2, 3, 4, 5, 6, 7, 8, 9],
            mismatch_axis: 4,
            lhs_dim: 1,
            rhs_dim: 6,
            hint: "Align axis 4.",
        };
        let mut out8 = String::new();
        format_broadcast_mismatch(&mut out8, &err8).unwrap();
        let lines8: Vec<&str> = out8.lines().collect();
        assert_eq!(lines8.len(), 5);
        let rhs8_col = lines8[2].find("6,").unwrap();
        let caret8_col = lines8[3].find('^').unwrap();
        assert_eq!(rhs8_col, caret8_col);

        let err10 = BroadcastMismatch {
            op: "add10",
            lhs_shape: vec![1, 2, 3, 4, 5, 6, 7, 8, 12, 10],
            rhs_shape: vec![1, 2, 3, 4, 5, 6, 7, 8, 34, 10],
            mismatch_axis: 8,
            lhs_dim: 12,
            rhs_dim: 34,
            hint: "Align axis 8.",
        };
        let mut out10 = String::new();
        format_broadcast_mismatch(&mut out10, &err10).unwrap();
        let lines10: Vec<&str> = out10.lines().collect();
        assert_eq!(lines10.len(), 5);
        let rhs10_col = lines10[2].find("34").unwrap();
        let caret10_col = lines10[3].find("^^").unwrap();
        assert_eq!(rhs10_col, caret10_col);
    }
}
