//! Structured / record dtype descriptors supporting C-aligned and packed layouts.

use alloc::string::String;
use alloc::vec::Vec;

use bopix_error::DTypeError;

use crate::dtype::DType;

/// Recursion depth ceiling preventing stack overflow on nested structured dtypes.
pub const MAX_STRUCT_DEPTH: usize = 16;

/// Single named field inside a [`StructLayout`].
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct StructField {
    /// Unique field identifier within the parent record.
    pub name: String,
    /// Byte offset from the start of the record.
    pub offset: usize,
    /// Field dtype descriptor.
    pub dtype: DType,
}

/// Immutable layout descriptor shared across arrays via `Arc<StructLayout>`.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct StructLayout {
    fields: Vec<StructField>,
    item_size: usize,
    align: usize,
    packed: bool,
    depth: usize,
}

impl StructLayout {
    /// Builds a structured layout computing field offsets automatically.
    ///
    /// When `packed == false`, fields are aligned to their natural alignment and tail padding is
    /// added so `item_size` is a multiple of `max_align`.
    ///
    /// # Errors
    ///
    /// Returns [`DTypeError`] on empty field list, duplicates, nesting depth > 16, or overflow.
    pub fn from_fields(fields: Vec<(String, DType)>, packed: bool) -> Result<Self, DTypeError> {
        if fields.is_empty() {
            return Err(DTypeError::EmptyStructLayout);
        }
        let mut built = Vec::with_capacity(fields.len());
        let mut cursor = 0usize;
        let mut max_align = 1usize;
        let mut max_child_depth = 0usize;

        for (name, dtype) in fields {
            if built.iter().any(|f: &StructField| f.name == name) {
                return Err(DTypeError::DuplicateStructField { name });
            }
            if matches!(dtype, DType::StringUtf8) {
                return Err(DTypeError::NonScalarDType {
                    dtype: alloc::format!(
                        "{dtype} (nested string fields are unsupported in Phase 1)"
                    ),
                });
            }
            let Some(size) = dtype.item_size() else {
                return Err(DTypeError::NonScalarDType {
                    dtype: alloc::format!("{dtype}"),
                });
            };
            let align = dtype.align();
            if align == 0 || !align.is_power_of_two() {
                return Err(DTypeError::InvalidStructAlignment { field: name, align });
            }
            if let DType::Structured(child) = &dtype {
                max_child_depth = max_child_depth.max(child.depth);
            }
            let offset = if packed {
                cursor
            } else {
                align_up(cursor, align)?
            };
            cursor = offset
                .checked_add(size)
                .ok_or(DTypeError::StructSizeOverflow)?;
            if !packed {
                max_align = max_align.max(align);
            }
            built.push(StructField {
                name,
                offset,
                dtype,
            });
        }

        let depth = max_child_depth + 1;
        if depth > MAX_STRUCT_DEPTH {
            return Err(DTypeError::NestedStructTooDeep {
                depth,
                max_depth: MAX_STRUCT_DEPTH,
            });
        }

        let item_size = if packed {
            cursor
        } else {
            align_up(cursor, max_align)?
        };
        Ok(Self {
            fields: built,
            item_size,
            align: max_align,
            packed,
            depth,
        })
    }

    /// Returns the ordered list of fields.
    #[inline]
    #[must_use]
    pub fn fields(&self) -> &[StructField] {
        &self.fields
    }

    /// Looks up a field by name.
    #[inline]
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&StructField> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Returns total record size in bytes including tail padding.
    #[inline]
    #[must_use]
    pub const fn item_size(&self) -> usize {
        self.item_size
    }

    /// Returns required record alignment in bytes.
    #[inline]
    #[must_use]
    pub const fn align(&self) -> usize {
        self.align
    }

    /// Returns `true` if constructed without inter-field alignment padding.
    #[inline]
    #[must_use]
    pub const fn is_packed(&self) -> bool {
        self.packed
    }

    /// Returns nesting depth (`1` for flat records).
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Returns a copy with every field dtype updated recursively to `order`.
    ///
    /// Preserves explicit field offsets, record byte size, alignment, packing flag, and depth.
    #[must_use]
    pub(crate) fn with_byte_order(&self, order: crate::byte_order::ByteOrder) -> Self {
        let fields = self
            .fields
            .iter()
            .map(|f| StructField {
                name: f.name.clone(),
                offset: f.offset,
                dtype: f.dtype.with_byte_order(order),
            })
            .collect();
        Self {
            fields,
            item_size: self.item_size,
            align: self.align,
            packed: self.packed,
            depth: self.depth,
        }
    }
}

#[inline]
fn align_up(offset: usize, align: usize) -> Result<usize, DTypeError> {
    let rem = offset % align;
    if rem == 0 {
        return Ok(offset);
    }
    offset
        .checked_add(align - rem)
        .ok_or(DTypeError::StructSizeOverflow)
}
