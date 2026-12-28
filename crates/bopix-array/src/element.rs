//! Sealed scalar element trait enabling generic [`crate::NdArray::from_slice`].

use bopix_dtype::{DType, ScalarKind};

mod private {
    pub trait Sealed {}
}

/// Primitive Rust scalar types safely encodable into native-endian `NdArray` bytes.
pub trait ScalarElement: Copy + private::Sealed {
    /// Corresponding [`ScalarKind`] discriminant.
    const KIND: ScalarKind;

    /// Appends the native-endian byte representation of `self` to `out`.
    fn write_ne_bytes(self, out: &mut alloc::vec::Vec<u8>);

    /// Returns the matching native [`DType`].
    #[inline]
    #[must_use]
    fn dtype() -> DType {
        DType::scalar_native(Self::KIND)
    }
}

macro_rules! impl_scalar_element {
    ($ty:ty, $kind:expr) => {
        impl private::Sealed for $ty {}
        impl ScalarElement for $ty {
            const KIND: ScalarKind = $kind;
            #[inline]
            fn write_ne_bytes(self, out: &mut alloc::vec::Vec<u8>) {
                out.extend_from_slice(&self.to_ne_bytes());
            }
        }
    };
}

impl private::Sealed for bool {}
impl ScalarElement for bool {
    const KIND: ScalarKind = ScalarKind::Bool;
    #[inline]
    fn write_ne_bytes(self, out: &mut alloc::vec::Vec<u8>) {
        out.push(u8::from(self));
    }
}

impl_scalar_element!(i8, ScalarKind::Int8);
impl_scalar_element!(i16, ScalarKind::Int16);
impl_scalar_element!(i32, ScalarKind::Int32);
impl_scalar_element!(i64, ScalarKind::Int64);
impl_scalar_element!(u8, ScalarKind::UInt8);
impl_scalar_element!(u16, ScalarKind::UInt16);
impl_scalar_element!(u32, ScalarKind::UInt32);
impl_scalar_element!(u64, ScalarKind::UInt64);
impl_scalar_element!(f32, ScalarKind::Float32);
impl_scalar_element!(f64, ScalarKind::Float64);
