//! Data type descriptors, bijective wire IDs, exact IEEE/OCP float conversions, NEP 50
//! promotion, saturating casts, endian swapping, structured layouts, and 16-byte SSO string slots.

#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;

mod byte_order;
mod casting;
mod dtype;
mod endian;
mod float_conv;
mod promote;
mod scalar_kind;
mod scalar_value;
mod string_slot;
mod structured;

pub use byte_order::ByteOrder;
pub use casting::{
    CastingKind, OverflowPolicy, cast_f32_to_i8, cast_f32_to_i16, cast_f32_to_i32, cast_f32_to_i64,
    cast_f32_to_u8, cast_f32_to_u16, cast_f32_to_u32, cast_f32_to_u64, cast_f64_to_i8,
    cast_f64_to_i16, cast_f64_to_i32, cast_f64_to_i64, cast_f64_to_u8, cast_f64_to_u16,
    cast_f64_to_u32, cast_f64_to_u64, casting_kind, is_safe_scalar_cast,
};
pub use dtype::{DType, validate_bool_byte, validate_bool_slice};
pub use endian::{swap_element_bytes, swap_slice_bytes};
pub use float_conv::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3fn, f32_to_fp8_e5m2,
    f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3fn, f64_to_fp8_e5m2, fp8_e4m3fn_to_f32,
    fp8_e5m2_to_f32,
};
pub use promote::{WeakKind, promote_dtypes, promote_scalar_kinds, promote_with_weak};
pub use scalar_kind::{DLDataType, KindClass, ScalarKind};
pub use scalar_value::ScalarValue;
pub use string_slot::{MAX_INLINE_STR_LEN, STRING_SLOT_SIZE, StringSlot, StringSlotDecoded};
pub use structured::{MAX_STRUCT_DEPTH, StructField, StructLayout};
