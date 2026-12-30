//! Stable error codes, domain error types, and `no_std` ASCII diagnostic renderers for `bopix`.
//!
//! This crate defines an empty `std` feature strictly for feature-unification compatibility
//! across downstream crates; behavior is identical with and without `std`.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;

mod codes;
mod diagnostic;
mod types;

pub use codes::ErrorCode;
pub use diagnostic::format_broadcast_mismatch;
pub use types::{
    ArrayError, BroadcastMismatch, DTypeError, EngineError, IterError, MemError, QuantError,
    SimdError, VerifiedError,
};
