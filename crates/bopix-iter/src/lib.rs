//! Array iterators with chunk coalescing, three-speed dispatch, ufunc reduction
//! methods, halo stencils, and `ScalarRef` extraction.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;

pub mod coalesce;
pub mod dispatch;
pub mod scalar_ref;
pub mod stencil;
pub mod ufunc;
mod util;

/// Re-export of the iterator error domain (`E0501..=E0511`).
pub use bopix_error::IterError;
pub use coalesce::{CoalescedPlan, InnerDispatch, L1_TILE_BYTES, MAX_TILE_ELEMS, MIN_TILE_ELEMS};
pub use scalar_ref::{
    RefBinary, RefReduce, RefUnary, conv_nd_ref_f64, ieee_div_f64, ieee_mul_f64, ieee_sub_f64,
    matmul_ref_dd128, matmul_ref_f64,
};
pub use stencil::{
    DomainBox, HaloPartition, StencilRegion, for_each_stencil_site, partition_halo_domain,
    resolve_halo_index,
};
pub use ufunc::{
    BinaryKernel, ReduceKernel, UnaryKernel, ufunc_accumulate, ufunc_at, ufunc_at_bool,
    ufunc_binary, ufunc_outer, ufunc_reduce, ufunc_reduceat, ufunc_unary,
};
