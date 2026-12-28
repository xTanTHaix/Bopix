---
title: "crates/bopix-error/src/diagnostic.rs"
crate: bopix-error
source: crates/bopix-error/src/diagnostic.rs
source_sha256: 1e1eaca8a3d1
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Provides `format_broadcast_mismatch`, a `#![no_std]` compiler-grade ASCII diagnostic renderer that aligns two incompatible array shapes side by side under right-aligned broadcasting rules. It places a caret span directly underneath the mismatching column and avoids heap allocation for tensors up to rank 8.

## Inputs & Outputs

- `pub fn format_broadcast_mismatch(f: &mut impl fmt::Write, err: &BroadcastMismatch) -> fmt::Result`
  - **Inputs:** A mutable `core::fmt::Write` sink `f` and a reference to `BroadcastMismatch` (defined in [types.md](./types.md)).
  - **Output:** Five-line formatted diagnostic written to `f`:
    1. Header: `bopix::ShapeError [E0204]: Cannot broadcast arrays for op \`<op>\``
    2. LHS shape line: `  LHS shape : (<right-aligned, space-padded dims>)`
    3. RHS shape line: `  RHS shape : (<right-aligned, space-padded dims>)`
    4. Caret line (or plain mismatch line when `max_rank == 0`): spaces aligned to `PREFIX_LEN` (15 bytes) plus preceding column widths and `", "` separators, followed by `^` repeated `col_widths[target_col]` times and ` mismatch at axis <axis> (<lhs_dim> != <rhs_dim>; neither dimension is 1)`.
    5. Hint line (without trailing newline): `  Hint      : <hint>`
  - **Errors:** Propagates any `core::fmt::Error` returned by `f`.
- Private helpers:
  - `const fn digit_width(mut value: usize) -> usize`: base-10 digit count without heap allocation (`0` returns `1`).
  - `fn fill_col_widths(col_widths: &mut [usize], err: &BroadcastMismatch, lhs_pad: usize, rhs_pad: usize)`: computes per-column max digit width across LHS and RHS (using width `1` for virtually padded missing leading axes).
  - `fn write_padded_shape_line(f, prefix, shape, leading_pad, col_widths) -> fmt::Result`: emits a tuple line with `"  "` separators while inside leading blank padding and `", "` once real axes begin.

## Algorithm & Dataflow

```mermaid
flowchart LR
    in_err["BroadcastMismatch"]
    rank["Compute max_rank, lhs_pad, rhs_pad"]
    buf{"max_rank <= 8?"}
    stack["stack_widths: [usize; 8] (no heap)"]
    heap["heap_widths: Vec<usize>"]
    widths["fill_col_widths"]
    hdr["Write header with ErrorCode::ArrayBroadcastMismatch"]
    lines["write_padded_shape_line for LHS and RHS"]
    caret{"max_rank == 0?"}
    no_caret["Write mismatch summary without caret"]
    draw_caret["Sum PREFIX_LEN + (width + 2) up to target_col, emit carets"]
    hint["Write Hint line"]

    in_err --> rank --> buf
    buf -- yes --> stack --> widths
    buf -- no --> heap --> widths
    widths --> hdr --> lines --> caret
    caret -- yes --> no_caret --> hint
    caret -- no --> draw_caret --> hint
```

1. Compute `max_rank = err.lhs_shape.len().max(err.rhs_shape.len())`, `lhs_pad = max_rank - err.lhs_shape.len()`, and `rhs_pad = max_rank - err.rhs_shape.len()`.
2. Choose stack storage `[0_usize; 8]` (`INLINE_RANK_LIMIT = 8`) when `max_rank <= 8`; otherwise resize a `Vec<usize>` to `max_rank`.
3. For each column `col` in `0..max_rank`, compute `lw` (1 if `col < lhs_pad`, else `digit_width(lhs_shape[col - lhs_pad])`) and `rw` analogously, storing `lw.max(rw)`.
4. Write the header with `ErrorCode::ArrayBroadcastMismatch` (`E0204`), then render LHS and RHS lines using exact prefix `"  LHS shape : ("` and `"  RHS shape : ("` (both length 15).
5. When `col > 0` in `write_padded_shape_line`, emit `"  "` if `col <= leading_pad` (suppressing commas before the first real dimension) and `", "` otherwise; emit right-aligned digits `{:>width$}` or `width` spaces for leading padding.
6. If `max_rank == 0`, omit carets and write `  Mismatch  : axis ...`. Otherwise clamp `target_col = err.mismatch_axis.min(max_rank - 1)`, accumulate `caret_offset = PREFIX_LEN + sum_{i < target_col} (col_widths[i] + 2)`, emit `caret_offset` spaces and `col_widths[target_col]` `^` characters, then write the mismatch summary.
7. Emit `  Hint      : <hint>` with no trailing newline.

- **Time & Space Complexity:** Let $r = \max(|\text{lhs\_shape}|, |\text{rhs\_shape}|)$. Time is $O(r + \sum w_i)$ where $w_i$ is the digit width of column $i$ (bounded by 20 digits on 64-bit targets). Extra space is $O(1)$ stack for $r \le 8$ and $O(r)$ heap (`Vec<usize>`) for $r > 8$.

## Invariants & Edge Cases

- `#![no_std]` compatible (uses `alloc::vec::Vec` only when `max_rank > 8`).
- **Prefix parity:** `PREFIX_LEN` (15) must equal the byte/char length of both `"  LHS shape : ("` and `"  RHS shape : ("` so carets align directly under the formatted digits.
- **Zero-rank scalars:** When both shapes are empty (`max_rank == 0`), avoids underflow in `max_rank - 1` and emits no stray `^` character.
- **Out-of-range `mismatch_axis`:** Clamped via `err.mismatch_axis.min(max_rank - 1)` so indexing `col_widths` never panics or miscomputes offset.
- **Zero-length and wide dimensions:** `digit_width(0)` returns `1`; multi-million extents (for example, `1_000_000`) widen the column and caret span identically.
- **Comma suppression:** For different-rank shapes, leading blank slots use `"  "` (2 spaces, matching `", "`), so the comma appears only between actual elements of that shape.
- **No `unsafe`:** Inherits `#![forbid(unsafe_code)]` from [lib.md](./lib.md).

## Connections

- Source: [diagnostic.rs](../../../crates/bopix-error/src/diagnostic.rs)
- Calls / uses: [codes.md](./codes.md) (`ErrorCode::ArrayBroadcastMismatch`), [types.md](./types.md) (`BroadcastMismatch`)
- Used by: [types.md](./types.md) (`ArrayError::fmt`), [lib.md](./lib.md) (re-export)
