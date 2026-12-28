//! Native sub-byte (`int2`, `int4`, `uint4`) and OCP FP8 (`E4M3FN`/`E5M2`) quantization,
//! LSB-first bit packing, and Phase 5 BLIS panel-interleaving contracts.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;

mod packing;
mod panel;
mod quantize;
mod scheme;
mod tensor;

pub use packing::{pack_codes, packed_byte_len, unpack_codes, validate_tail_padding};
pub use panel::{pack_panel_nibble_interleaved, unpack_panel_nibble_interleaved};
pub use quantize::{dequantize_f32, quantize_f32};
pub use scheme::{PackedPanelLayout, QuantFormat, QuantGranularity, ScaleDType, ZeroPointMode};
pub use tensor::{QuantMeta, QuantTensor};
