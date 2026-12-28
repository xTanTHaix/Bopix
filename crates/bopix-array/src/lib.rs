//! Strided N-D array core with inline 8-axis stack metadata, broadcasting, basic/advanced
//! indexing, chunk-coalescing zero-copy reshape, full manipulation suite, set/bitwise ops,
//! `StringDType` UTF-8 arena, structured field views, and Layer-1/2 overlap guards.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;

mod assign;
mod bitwise;
mod broadcast;
mod dims;
mod element;
mod factories;
mod flags;
mod indexing;
mod manip;
mod ndarray;
mod overlap;
mod overlap_l3;
mod reshape;
mod setops;
mod span;
mod stepper;
mod string_arena;

pub use assign::{assign_inplace_strict, assign_with_overlap_guard};
pub use bitwise::BitOrder;
pub use broadcast::{broadcast_arrays, broadcast_shapes};
pub use dims::{INLINE_RANK, LayoutDims, SmallDims, SmallStrides, checked_numel};
pub use element::ScalarElement;
pub use factories::MeshIndexing;
pub use flags::{ArrayFlags, compute_flags};
pub use indexing::SliceArg;
pub use manip::PadMode;
pub use ndarray::NdArray;
pub use overlap::{OverlapOracle, OverlapStatus, check_overlap_l1_l2};
pub use overlap_l3::{
    BufferRegion, DEFAULT_SOLVER_MAX_NODES, DiophantineConfig, DiophantineOracle,
    IntervalOverlapIndex, OpAccessPattern, OverlapDecision, OverlapVerdict, check_overlap,
};
pub use setops::UniqueResult;
pub use span::{ByteSpan, compute_byte_span, compute_c_strides, compute_f_strides};
pub use string_arena::StringArena;
