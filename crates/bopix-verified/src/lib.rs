//! Verified interval arithmetic (IEEE 1788-2015 `Interval<f64>`) and exact double-double `DD128`
//! floating-point primitives.
//!
//! The crate is a pure math leaf: it depends only on `bopix-error`, contains zero `unsafe` code,
//! allocates nothing for arithmetic, and performs every rounding direction change through
//! Error-Free Transformations instead of processor rounding-mode switches. That keeps the results
//! bit-identical on `wasm32`, where rounding-mode control does not exist.
//!
//! # Accuracy contract
//!
//! - `IntervalF64` basic operations (`add`, `sub`, `mul`, `div_*`, `sqr`, `sqrt_*`) return the
//!   tightest representable enclosure: exact when the real result is representable, otherwise
//!   widened by one unit in the last place on the side the true value lies. Transcendentals
//!   (`exp`, `log_*`, `sin`, `cos`) and `pown` (`|exp| >= 3`) apply conservative certified error
//!   bounds on top of `DD128` evaluations.
//! - `DD128` carries about 106 significand bits (~31.9 decimal digits) and preserves all 64 bits
//!   of `i64` / `u64` conversions exactly.
//!
//! # Fast-math defence
//!
//! [`verify_eft_canary`] proves at runtime that the compiler emitted strict IEEE 754 operations.
//! Call it once during start-up (and in tests) so that an accidentally enabled
//! `-C llvm-args=-fp-contract=fast` becomes a loud [`VerifiedError`] instead of a silent
//! correctness regression.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;

#[cfg(test)]
extern crate std;

/// Re-export of the verified arithmetic error domain (`E0551..=E0558`).
pub use bopix_error::VerifiedError;

mod dd128;
pub mod eft;
mod ieee_bits;
mod interval;

pub use dd128::DD128;
pub use eft::{
    VELTKAMP_SPLITTER, quick_two_sum, sqrt_residual, two_prod_exact, two_sum, veltkamp_split,
    verify_eft_canary,
};
pub use ieee_bits::{next_down_f64, next_up_f64, sqrt_f64};
pub use interval::{DecoratedInterval, Decoration, ExtendedDiv, IntervalF64};
