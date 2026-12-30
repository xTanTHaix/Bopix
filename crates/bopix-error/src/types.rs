//! Domain-specific error enumerations and unified `EngineError` wrapper.
//!
//! `bopix-error` defines an empty `std` feature purely for feature-unification compatibility
//! across downstream crates; there is no behavioral difference between `no_std` and `std`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use crate::codes::ErrorCode;
use crate::diagnostic::format_broadcast_mismatch;

#[inline]
fn write_diag(
    f: &mut fmt::Formatter<'_>,
    code: ErrorCode,
    args: fmt::Arguments<'_>,
) -> fmt::Result {
    write!(f, "bopix::{} [{}]: {args}", code.category(), code)
}

/// Failures produced by `bopix-mem`.
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum MemError {
    /// Byte size calculation overflowed `usize`.
    SizeOverflow {
        /// Element count requested.
        count: usize,
        /// Per-element byte size.
        item_size: usize,
    },
    /// Byte size exceeds `isize::MAX` aligned ceiling.
    ExceedsIsizeMax {
        /// Requested byte count.
        requested: usize,
        /// Maximum permitted byte count.
        max: usize,
    },
    /// Requested alignment is zero or not a power of two.
    InvalidAlignment {
        /// Alignment value supplied.
        align: usize,
    },
    /// System allocator returned null.
    OutOfMemory {
        /// Requested byte count.
        requested: usize,
    },
    /// `MemoryGovernor` budget ceiling would be exceeded.
    BudgetExceeded {
        /// Requested additional bytes.
        requested: usize,
        /// Currently reserved bytes.
        used: usize,
        /// Active governor ceiling.
        limit: usize,
    },
    /// Mutation rejected because buffer has live external exports or is frozen read-only.
    BufferExported {
        /// Number of active external exports.
        export_count: usize,
        /// Operation attempting mutation.
        operation: &'static str,
    },
    /// Export counter reached maximum representable count without wrapping.
    ExportCountOverflow,
    /// Byte slice offset/length lies outside buffer bounds.
    InvalidRange {
        /// Start byte offset.
        offset: usize,
        /// Slice length in bytes.
        len: usize,
        /// Backing buffer byte length.
        capacity: usize,
    },
    /// Mutex guarding internal pool state was poisoned.
    LockPoisoned,
    /// Pointer/offset does not satisfy required alignment.
    AlignmentMismatch {
        /// Offset or address value.
        offset: usize,
        /// Required byte alignment.
        required: usize,
    },
}

impl MemError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::SizeOverflow { .. } => ErrorCode::MemSizeOverflow,
            Self::ExceedsIsizeMax { .. } => ErrorCode::MemExceedsIsizeMax,
            Self::InvalidAlignment { .. } => ErrorCode::MemInvalidAlignment,
            Self::OutOfMemory { .. } => ErrorCode::MemOutOfMemory,
            Self::BudgetExceeded { .. } => ErrorCode::MemBudgetExceeded,
            Self::BufferExported { .. } => ErrorCode::MemBufferExported,
            Self::ExportCountOverflow => ErrorCode::MemExportCountOverflow,
            Self::InvalidRange { .. } => ErrorCode::MemInvalidRange,
            Self::LockPoisoned => ErrorCode::MemLockPoisoned,
            Self::AlignmentMismatch { .. } => ErrorCode::MemAlignmentMismatch,
        }
    }
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bopix::{} [{}]: ", self.code().category(), self.code())?;
        match self {
            Self::SizeOverflow { count, item_size } => {
                write!(f, "byte size overflow ({count} * {item_size})")
            }
            Self::ExceedsIsizeMax { requested, max } => {
                write!(f, "requested {requested} bytes exceeds maximum {max} bytes")
            }
            Self::InvalidAlignment { align } => {
                write!(
                    f,
                    "invalid alignment {align} (must be non-zero power of two)"
                )
            }
            Self::OutOfMemory { requested } => {
                write!(f, "allocator returned null for {requested} bytes")
            }
            Self::BudgetExceeded {
                requested,
                used,
                limit,
            } => write!(
                f,
                "memory budget exceeded: requested {requested} bytes (used {used} / limit {limit})"
            ),
            Self::BufferExported {
                export_count,
                operation,
            } => {
                if *export_count > 0 {
                    write!(
                        f,
                        "cannot perform `{operation}` while buffer is exported ({export_count} active)"
                    )
                } else {
                    write!(
                        f,
                        "cannot perform `{operation}` while buffer is frozen read-only or shared (strong_count > 1)"
                    )
                }
            }
            Self::ExportCountOverflow => write!(f, "export reference counter reached capacity"),
            Self::InvalidRange {
                offset,
                len,
                capacity,
            } => write!(
                f,
                "byte range [{offset}..{offset}+{len}] exceeds buffer capacity {capacity}"
            ),
            Self::LockPoisoned => write!(f, "internal synchronization lock was poisoned"),
            Self::AlignmentMismatch { offset, required } => {
                write!(f, "offset {offset} is not aligned to {required} bytes")
            }
        }
    }
}

impl Error for MemError {}

/// Failures produced by `bopix-dtype`.
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum DTypeError {
    /// Serialized wire ID does not match any known `ScalarKind`.
    UnknownWireId {
        /// Unrecognized identifier.
        wire_id: u16,
    },
    /// No valid promoted type exists between `lhs` and `rhs`.
    IncompatiblePromotion {
        /// Left-hand dtype label.
        lhs: &'static str,
        /// Right-hand dtype label.
        rhs: &'static str,
    },
    /// Cast violates requested `CastingKind` ceiling.
    DisallowedCast {
        /// Source dtype display string.
        from: String,
        /// Target dtype display string.
        to: String,
        /// Minimum casting level required.
        required: &'static str,
        /// Maximum casting level permitted by caller.
        allowed: &'static str,
    },
    /// Integer arithmetic or narrowing overflowed under `OverflowPolicy::Checked`.
    IntegerOverflow {
        /// Operation name.
        op: &'static str,
        /// Target integer dtype label.
        dtype: &'static str,
    },
    /// Canonical `Bool` byte invariant violated (must be `0x00` or `0x01`).
    InvalidBoolByte {
        /// Offending raw byte value.
        byte: u8,
    },
    /// Structured dtype contains two fields with the same name.
    DuplicateStructField {
        /// Repeated field name.
        name: String,
    },
    /// Structured dtype was constructed with zero fields.
    EmptyStructLayout,
    /// Structured field offset or total size overflowed `usize`.
    StructSizeOverflow,
    /// Structured field alignment is invalid.
    InvalidStructAlignment {
        /// Offending field name.
        field: String,
        /// Alignment supplied.
        align: usize,
    },
    /// Explicit field offset overlaps prior field or exceeds total record size.
    InvalidFieldOffset {
        /// Field name.
        field: String,
        /// Field start offset.
        offset: usize,
        /// Field byte size.
        size: usize,
        /// Declared record byte size.
        total: usize,
    },
    /// Scalar literal cannot be represented in target dtype range.
    ScalarOutOfRange {
        /// Formatted scalar value.
        scalar: String,
        /// Target dtype label.
        target: &'static str,
    },
    /// Caller expected a scalar dtype rather than string or structured.
    NonScalarDType {
        /// Actual dtype display string.
        dtype: String,
    },
    /// Nested structured dtype exceeded recursion guard depth.
    NestedStructTooDeep {
        /// Observed depth.
        depth: usize,
        /// Maximum permitted depth.
        max_depth: usize,
    },
}

impl DTypeError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::UnknownWireId { .. } => ErrorCode::DTypeUnknownWireId,
            Self::IncompatiblePromotion { .. } => ErrorCode::DTypeIncompatiblePromotion,
            Self::DisallowedCast { .. } => ErrorCode::DTypeDisallowedCast,
            Self::IntegerOverflow { .. } => ErrorCode::DTypeIntegerOverflow,
            Self::InvalidBoolByte { .. } => ErrorCode::DTypeInvalidBoolByte,
            Self::DuplicateStructField { .. } => ErrorCode::DTypeDuplicateStructField,
            Self::EmptyStructLayout => ErrorCode::DTypeEmptyStructLayout,
            Self::StructSizeOverflow => ErrorCode::DTypeStructSizeOverflow,
            Self::InvalidStructAlignment { .. } => ErrorCode::DTypeInvalidStructAlignment,
            Self::InvalidFieldOffset { .. } => ErrorCode::DTypeInvalidFieldOffset,
            Self::ScalarOutOfRange { .. } => ErrorCode::DTypeScalarOutOfRange,
            Self::NonScalarDType { .. } => ErrorCode::DTypeNonScalarDType,
            Self::NestedStructTooDeep { .. } => ErrorCode::DTypeNestedStructTooDeep,
        }
    }
}

impl fmt::Display for DTypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bopix::{} [{}]: ", self.code().category(), self.code())?;
        match self {
            Self::UnknownWireId { wire_id } => write!(f, "unknown dtype wire ID {wire_id}"),
            Self::IncompatiblePromotion { lhs, rhs } => {
                write!(f, "cannot promote dtypes `{lhs}` and `{rhs}`")
            }
            Self::DisallowedCast {
                from,
                to,
                required,
                allowed,
            } => write!(
                f,
                "cannot cast `{from}` to `{to}` (requires `{required}`, allowed `{allowed}`)"
            ),
            Self::IntegerOverflow { op, dtype } => {
                write!(f, "integer overflow in `{op}` for dtype `{dtype}`")
            }
            Self::InvalidBoolByte { byte } => {
                write!(f, "invalid bool byte 0x{byte:02X} (expected 0x00 or 0x01)")
            }
            Self::DuplicateStructField { name } => {
                write!(f, "duplicate structured field name `{name}`")
            }
            Self::EmptyStructLayout => {
                write!(f, "structured dtype must contain at least one field")
            }
            Self::StructSizeOverflow => write!(f, "structured dtype size overflowed usize"),
            Self::InvalidStructAlignment { field, align } => {
                write!(f, "field `{field}` has invalid alignment {align}")
            }
            Self::InvalidFieldOffset {
                field,
                offset,
                size,
                total,
            } => write!(
                f,
                "field `{field}` range [{offset}..{offset}+{size}] invalid for struct size {total}"
            ),
            Self::ScalarOutOfRange { scalar, target } => {
                write!(f, "scalar {scalar} out of range for dtype `{target}`")
            }
            Self::NonScalarDType { dtype } => {
                write!(f, "expected scalar dtype, got `{dtype}`")
            }
            Self::NestedStructTooDeep { depth, max_depth } => {
                write!(
                    f,
                    "structured nesting depth {depth} exceeds limit {max_depth}"
                )
            }
        }
    }
}

impl Error for DTypeError {}

/// Failures produced by `bopix-quant`.
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum QuantError {
    /// Requested quantization combination is unsupported.
    UnsupportedScheme {
        /// Explanation of unsupported combination.
        reason: &'static str,
    },
    /// Block quantization group size is zero or incompatible with layout.
    InvalidGroupSize {
        /// Supplied group size.
        group_size: usize,
        /// Explanation.
        reason: &'static str,
    },
    /// Packed buffer does not contain enough bytes for element count.
    PackedBufferTooSmall {
        /// Required byte length.
        expected: usize,
        /// Provided byte length.
        actual: usize,
    },
    /// Input tensor element count does not match the declared shape product.
    InputLengthMismatch {
        /// Expected element count from the declared shape.
        expected: usize,
        /// Provided input slice length in elements.
        actual: usize,
    },
    /// Scale buffer length does not match expected group/channel count.
    ScaleBufferMismatch {
        /// Required byte length.
        expected: usize,
        /// Provided byte length.
        actual: usize,
    },
    /// Zero-point buffer presence or length mismatches scheme.
    ZeroPointMismatch {
        /// Required byte length (`0` if forbidden).
        expected: usize,
        /// Provided byte length.
        actual: usize,
    },
    /// Input floating-point tensor contains `NaN` or `±Inf`.
    NonFiniteInput {
        /// Flat element index of first non-finite value.
        element_index: usize,
    },
    /// Scale value is non-finite or non-positive.
    InvalidScaleValue {
        /// Offending group index.
        group_index: usize,
    },
    /// Trailing unused sub-byte padding bits were non-zero.
    NonZeroTailPadding {
        /// Byte index in packed buffer.
        byte_index: usize,
        /// Offending byte value.
        byte_value: u8,
    },
    /// Panel interleaving dimensions are invalid.
    InvalidPanelSpec {
        /// Explanation.
        reason: &'static str,
    },
    /// Per-channel axis falls outside tensor rank.
    AxisOutOfRange {
        /// Requested axis.
        axis: isize,
        /// Tensor rank.
        ndim: usize,
    },
    /// Wrapped memory allocation error.
    Mem(MemError),
    /// Wrapped dtype conversion error.
    DType(DTypeError),
}

impl QuantError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::UnsupportedScheme { .. } => ErrorCode::QuantUnsupportedScheme,
            Self::InvalidGroupSize { .. } => ErrorCode::QuantInvalidGroupSize,
            Self::PackedBufferTooSmall { .. } | Self::InputLengthMismatch { .. } => {
                ErrorCode::QuantPackedBufferTooSmall
            }
            Self::ScaleBufferMismatch { .. } => ErrorCode::QuantScaleBufferMismatch,
            Self::ZeroPointMismatch { .. } => ErrorCode::QuantZeroPointMismatch,
            Self::NonFiniteInput { .. } => ErrorCode::QuantNonFiniteInput,
            Self::InvalidScaleValue { .. } => ErrorCode::QuantInvalidScaleValue,
            Self::NonZeroTailPadding { .. } => ErrorCode::QuantNonZeroTailPadding,
            Self::InvalidPanelSpec { .. } => ErrorCode::QuantInvalidPanelSpec,
            Self::AxisOutOfRange { .. } => ErrorCode::QuantAxisOutOfRange,
            Self::Mem(err) => err.code(),
            Self::DType(err) => err.code(),
        }
    }
}

impl From<MemError> for QuantError {
    #[inline]
    fn from(err: MemError) -> Self {
        Self::Mem(err)
    }
}

impl From<DTypeError> for QuantError {
    #[inline]
    fn from(err: DTypeError) -> Self {
        Self::DType(err)
    }
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mem(err) => fmt::Display::fmt(err, f),
            Self::DType(err) => fmt::Display::fmt(err, f),
            Self::UnsupportedScheme { reason } => {
                write_diag(f, self.code(), format_args!("{reason}"))
            }
            Self::InvalidGroupSize { group_size, reason } => write_diag(
                f,
                self.code(),
                format_args!("invalid group_size {group_size}: {reason}"),
            ),
            Self::PackedBufferTooSmall { expected, actual } => write_diag(
                f,
                self.code(),
                format_args!("packed buffer too small: need {expected} bytes, got {actual}"),
            ),
            Self::InputLengthMismatch { expected, actual } => write_diag(
                f,
                self.code(),
                format_args!(
                    "input tensor length mismatch: expected {expected} elements, got {actual}"
                ),
            ),
            Self::ScaleBufferMismatch { expected, actual } => write_diag(
                f,
                self.code(),
                format_args!("scale buffer mismatch: need {expected} bytes, got {actual}"),
            ),
            Self::ZeroPointMismatch { expected, actual } => write_diag(
                f,
                self.code(),
                format_args!("zero-point buffer mismatch: need {expected} bytes, got {actual}"),
            ),
            Self::NonFiniteInput { element_index } => write_diag(
                f,
                self.code(),
                format_args!("non-finite input value at element index {element_index}"),
            ),
            Self::InvalidScaleValue { group_index } => write_diag(
                f,
                self.code(),
                format_args!("invalid non-positive or non-finite scale at group {group_index}"),
            ),
            Self::NonZeroTailPadding {
                byte_index,
                byte_value,
            } => write_diag(
                f,
                self.code(),
                format_args!(
                    "non-zero trailing padding bits at byte {byte_index} (0x{byte_value:02X})"
                ),
            ),
            Self::InvalidPanelSpec { reason } => {
                write_diag(f, self.code(), format_args!("invalid panel spec: {reason}"))
            }
            Self::AxisOutOfRange { axis, ndim } => write_diag(
                f,
                self.code(),
                format_args!("axis {axis} out of bounds for rank {ndim}"),
            ),
        }
    }
}

impl Error for QuantError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mem(err) => Some(err),
            Self::DType(err) => Some(err),
            _ => None,
        }
    }
}

/// Detailed payload for compiler-grade ASCII broadcast mismatch diagnostics.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct BroadcastMismatch {
    /// Operation name triggering broadcast.
    pub op: &'static str,
    /// Left-hand input shape.
    pub lhs_shape: Vec<usize>,
    /// Right-hand input shape.
    pub rhs_shape: Vec<usize>,
    /// Axis index in the padded (right-aligned) output shape where mismatch occurred.
    pub mismatch_axis: usize,
    /// Left-hand dimension at `mismatch_axis` (after virtual leading-1 padding).
    pub lhs_dim: usize,
    /// Right-hand dimension at `mismatch_axis` (after virtual leading-1 padding).
    pub rhs_dim: usize,
    /// Actionable suggestion displayed below the axis diagram.
    pub hint: &'static str,
}

/// Failures produced by `bopix-array`.
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum ArrayError {
    /// Shape definition violates structural rules.
    InvalidShape {
        /// Explanation.
        reason: &'static str,
    },
    /// Shape and stride lengths differ.
    ShapeStrideLenMismatch {
        /// Length of shape vector.
        shape_len: usize,
        /// Length of stride vector.
        stride_len: usize,
    },
    /// Computed strided byte span falls outside backing buffer capacity.
    OffsetOutOfBounds {
        /// Minimum byte offset touched (inclusive).
        min_byte: i128,
        /// Maximum byte offset touched (exclusive).
        max_byte: i128,
        /// Backing buffer byte length.
        capacity: usize,
    },
    /// Broadcast mismatch payload (boxed to keep `Result` small on stack).
    BroadcastMismatch(Box<BroadcastMismatch>),
    /// Reshape target element count disagrees with source element count.
    ReshapeSizeMismatch {
        /// Source shape.
        from_shape: Vec<usize>,
        /// Target shape (may contain `-1`).
        to_shape: Vec<isize>,
        /// Total source elements.
        from_numel: usize,
    },
    /// Reshape has multiple `-1` dimensions or zero-product ambiguity.
    AmbiguousReshape {
        /// Explanation.
        reason: &'static str,
    },
    /// Axis index falls outside `[-ndim, ndim)` (or valid expansion range).
    InvalidAxis {
        /// Supplied axis.
        axis: isize,
        /// Array rank.
        ndim: usize,
    },
    /// Axis index was duplicated.
    DuplicateAxis {
        /// Normalized duplicate axis.
        axis: usize,
        /// Array rank.
        ndim: usize,
    },
    /// Index falls outside `[-dim, dim)`.
    IndexOutOfBounds {
        /// Axis index.
        axis: usize,
        /// Requested element index.
        index: isize,
        /// Axis length.
        dim: usize,
    },
    /// Slice step was zero.
    ZeroSliceStep {
        /// Axis index.
        axis: usize,
    },
    /// Boolean mask shape does not match indexed prefix.
    BooleanMaskShapeMismatch {
        /// Boolean mask shape.
        mask_shape: Vec<usize>,
        /// Target prefix shape.
        target_prefix: Vec<usize>,
    },
    /// Concatenation or stacking shape mismatch.
    ConcatShapeMismatch {
        /// Join axis.
        axis: usize,
        /// First array shape.
        lhs_shape: Vec<usize>,
        /// Offending array shape.
        rhs_shape: Vec<usize>,
        /// First disagreeing axis.
        mismatch_axis: usize,
    },
    /// Empty slice of arrays passed to concat/stack/broadcast.
    EmptyInputList {
        /// Operation name.
        op: &'static str,
    },
    /// In-place mutation attempted on a read-only view.
    ReadOnlyView {
        /// Operation name.
        operation: &'static str,
    },
    /// In-place mutation rejected due to potential aliasing.
    OverlappingInPlace {
        /// Operation name.
        operation: &'static str,
    },
    /// Sliding window extent exceeds axis extent.
    WindowTooLarge {
        /// Axis index.
        axis: usize,
        /// Requested window size.
        window: usize,
        /// Axis length.
        dim: usize,
    },
    /// Invalid padding width or mode parameter.
    InvalidPadWidth {
        /// Axis index.
        axis: usize,
        /// Explanation.
        reason: &'static str,
    },
    /// Invalid split count or index sequence.
    InvalidSplit {
        /// Axis index.
        axis: usize,
        /// Axis length.
        dim: usize,
        /// Explanation.
        reason: &'static str,
    },
    /// Invalid `arange` or `linspace` arguments.
    InvalidRangeParams {
        /// Explanation.
        reason: &'static str,
    },
    /// Operation requires a contiguous array.
    NonContiguousViewRequired {
        /// Operation name.
        op: &'static str,
    },
    /// `StringSlot` tag or arena range failed validation.
    InvalidStringSlot {
        /// Flat element index.
        element_index: usize,
        /// Encoded arena offset.
        offset: u64,
        /// Encoded byte length.
        len: u64,
        /// Current arena byte length.
        arena_len: usize,
    },
    /// String payload bytes are not valid UTF-8.
    InvalidUtf8 {
        /// Flat element index.
        element_index: usize,
    },
    /// Requested structured field does not exist.
    FieldNotFound {
        /// Missing field name.
        name: String,
    },
    /// Unsupported bit-order specifier.
    InvalidBitOrder,
    /// Operation does not support the provided dtype.
    UnsupportedDTypeForOp {
        /// Operation name.
        op: &'static str,
        /// Formatted dtype string.
        dtype: String,
    },
    /// Strict zero-copy in-place call refused after the Layer-3 overlap solver hit its step budget.
    OverlapSolverExhausted {
        /// Operation name.
        operation: &'static str,
        /// Deterministic step budget that was exhausted.
        max_nodes: usize,
    },
    /// Wrapped memory error.
    Mem(MemError),
    /// Wrapped dtype error.
    DType(DTypeError),
    /// Wrapped quantization error.
    Quant(QuantError),
}

impl ArrayError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::InvalidShape { .. } => ErrorCode::ArrayInvalidShape,
            Self::ShapeStrideLenMismatch { .. } => ErrorCode::ArrayShapeStrideLenMismatch,
            Self::OffsetOutOfBounds { .. } => ErrorCode::ArrayOffsetOutOfBounds,
            Self::BroadcastMismatch(_) => ErrorCode::ArrayBroadcastMismatch,
            Self::ReshapeSizeMismatch { .. } => ErrorCode::ArrayReshapeSizeMismatch,
            Self::AmbiguousReshape { .. } => ErrorCode::ArrayAmbiguousReshape,
            Self::InvalidAxis { .. } => ErrorCode::ArrayInvalidAxis,
            Self::DuplicateAxis { .. } => ErrorCode::ArrayDuplicateAxis,
            Self::IndexOutOfBounds { .. } => ErrorCode::ArrayIndexOutOfBounds,
            Self::ZeroSliceStep { .. } => ErrorCode::ArrayZeroSliceStep,
            Self::BooleanMaskShapeMismatch { .. } => ErrorCode::ArrayBooleanMaskShapeMismatch,
            Self::ConcatShapeMismatch { .. } => ErrorCode::ArrayConcatShapeMismatch,
            Self::EmptyInputList { .. } => ErrorCode::ArrayEmptyInputList,
            Self::ReadOnlyView { .. } => ErrorCode::ArrayReadOnlyView,
            Self::OverlappingInPlace { .. } => ErrorCode::ArrayOverlappingInPlace,
            Self::WindowTooLarge { .. } => ErrorCode::ArrayWindowTooLarge,
            Self::InvalidPadWidth { .. } => ErrorCode::ArrayInvalidPadWidth,
            Self::InvalidSplit { .. } => ErrorCode::ArrayInvalidSplit,
            Self::InvalidRangeParams { .. } => ErrorCode::ArrayInvalidRangeParams,
            Self::NonContiguousViewRequired { .. } => ErrorCode::ArrayNonContiguousViewRequired,
            Self::InvalidStringSlot { .. } => ErrorCode::ArrayInvalidStringSlot,
            Self::InvalidUtf8 { .. } => ErrorCode::ArrayInvalidUtf8,
            Self::FieldNotFound { .. } => ErrorCode::ArrayFieldNotFound,
            Self::InvalidBitOrder => ErrorCode::ArrayInvalidBitOrder,
            Self::UnsupportedDTypeForOp { .. } => ErrorCode::ArrayUnsupportedDTypeForOp,
            Self::OverlapSolverExhausted { .. } => ErrorCode::ArrayOverlapSolverExhausted,
            Self::Mem(err) => err.code(),
            Self::DType(err) => err.code(),
            Self::Quant(err) => err.code(),
        }
    }
}

impl From<MemError> for ArrayError {
    #[inline]
    fn from(err: MemError) -> Self {
        Self::Mem(err)
    }
}

impl From<DTypeError> for ArrayError {
    #[inline]
    fn from(err: DTypeError) -> Self {
        Self::DType(err)
    }
}

impl From<QuantError> for ArrayError {
    #[inline]
    fn from(err: QuantError) -> Self {
        Self::Quant(err)
    }
}

impl fmt::Display for ArrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        macro_rules! d {
            ($($arg:tt)*) => {
                write_diag(f, self.code(), format_args!($($arg)*))
            };
        }
        match self {
            Self::BroadcastMismatch(info) => format_broadcast_mismatch(f, info),
            Self::Mem(err) => fmt::Display::fmt(err, f),
            Self::DType(err) => fmt::Display::fmt(err, f),
            Self::Quant(err) => fmt::Display::fmt(err, f),
            Self::InvalidShape { reason } => d!("{reason}"),
            Self::ShapeStrideLenMismatch {
                shape_len,
                stride_len,
            } => {
                d!("shape length {shape_len} does not match stride length {stride_len}")
            }
            Self::OffsetOutOfBounds {
                min_byte,
                max_byte,
                capacity,
            } => {
                d!("strided byte span [{min_byte}..{max_byte}) outside buffer length {capacity}")
            }
            Self::ReshapeSizeMismatch {
                from_shape,
                to_shape,
                from_numel,
            } => {
                d!("cannot reshape {from_shape:?} ({from_numel} elements) into {to_shape:?}")
            }
            Self::AmbiguousReshape { reason } => d!("ambiguous reshape: {reason}"),
            Self::InvalidAxis { axis, ndim } => {
                d!("axis {axis} is out of bounds for array of rank {ndim}")
            }
            Self::DuplicateAxis { axis, ndim } => {
                d!("duplicate axis {axis} for array of rank {ndim}")
            }
            Self::IndexOutOfBounds { axis, index, dim } => {
                d!("index {index} is out of bounds for axis {axis} with size {dim}")
            }
            Self::ZeroSliceStep { axis } => d!("slice step cannot be zero on axis {axis}"),
            Self::BooleanMaskShapeMismatch {
                mask_shape,
                target_prefix,
            } => d!(
                "boolean mask shape {mask_shape:?} does not match target shape prefix {target_prefix:?}"
            ),
            Self::ConcatShapeMismatch {
                axis,
                lhs_shape,
                rhs_shape,
                mismatch_axis,
            } => d!(
                "cannot concatenate shapes {lhs_shape:?} and {rhs_shape:?} along axis {axis} (mismatch at axis {mismatch_axis})"
            ),
            Self::EmptyInputList { op } => d!("operation `{op}` requires at least one array"),
            Self::ReadOnlyView { operation } => {
                d!("cannot execute `{operation}` on a read-only view")
            }
            Self::OverlappingInPlace { operation } => {
                d!("in-place `{operation}` rejected due to overlapping memory")
            }
            Self::WindowTooLarge { axis, window, dim } => {
                d!("sliding window size {window} exceeds extent {dim} on axis {axis}")
            }
            Self::InvalidPadWidth { axis, reason } => {
                d!("invalid pad width on axis {axis}: {reason}")
            }
            Self::InvalidSplit { axis, dim, reason } => {
                d!("invalid split on axis {axis} (size {dim}): {reason}")
            }
            Self::InvalidRangeParams { reason } => d!("invalid range parameters: {reason}"),
            Self::NonContiguousViewRequired { op } => {
                d!("operation `{op}` requires a contiguous layout")
            }
            Self::InvalidStringSlot {
                element_index,
                offset,
                len,
                arena_len,
            } => d!(
                "invalid string slot at index {element_index}: [{offset}..{offset}+{len}] vs arena len {arena_len}"
            ),
            Self::InvalidUtf8 { element_index } => {
                d!("invalid UTF-8 bytes in string element {element_index}")
            }
            Self::FieldNotFound { name } => d!("field `{name}` not found in structured dtype"),
            Self::InvalidBitOrder => d!("invalid bit order"),
            Self::UnsupportedDTypeForOp { op, dtype } => {
                d!("operation `{op}` does not support dtype `{dtype}`")
            }
            Self::OverlapSolverExhausted {
                operation,
                max_nodes,
            } => d!(
                "in-place `{operation}` overlap solver exhausted its budget of {max_nodes} nodes"
            ),
        }
    }
}

impl Error for ArrayError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mem(err) => Some(err),
            Self::DType(err) => Some(err),
            Self::Quant(err) => Some(err),
            _ => None,
        }
    }
}

/// Failures produced by `bopix-verified` (interval and double-double arithmetic).
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum VerifiedError {
    /// Interval constructor received unordered bounds, a lone `NaN`, or identical infinities.
    InvalidIntervalBounds {
        /// Bit pattern of the lower bound.
        lo_bits: u64,
        /// Bit pattern of the upper bound.
        hi_bits: u64,
    },
    /// Strict division where zero belongs to the divisor interval.
    DivisionByZeroInterval,
    /// Strict interval function called outside its real domain.
    DomainError {
        /// Operation name.
        op: &'static str,
    },
    /// Strict extraction attempted on the empty interval.
    EmptyIntervalResult {
        /// Operation name.
        op: &'static str,
    },
    /// `DD128::from_decimal_str` rejected malformed decimal syntax.
    InvalidDecimalFormat {
        /// Explanation of the syntax violation.
        reason: &'static str,
    },
    /// Exact conversion or decimal parsing overflowed the representable range.
    Overflow,
    /// Caller demanded a finite value from `NaN` or `±Inf`.
    NonFiniteValue {
        /// Operation name.
        op: &'static str,
    },
    /// Fast-math canary detected a broken IEEE rounding or EFT invariant.
    EftInvariantViolated {
        /// Identifier of the violated check.
        check: &'static str,
    },
}

impl VerifiedError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::InvalidIntervalBounds { .. } => ErrorCode::VerifiedInvalidIntervalBounds,
            Self::DivisionByZeroInterval => ErrorCode::VerifiedDivisionByZeroInterval,
            Self::DomainError { .. } => ErrorCode::VerifiedDomainError,
            Self::EmptyIntervalResult { .. } => ErrorCode::VerifiedEmptyIntervalResult,
            Self::InvalidDecimalFormat { .. } => ErrorCode::VerifiedInvalidDecimalFormat,
            Self::Overflow => ErrorCode::VerifiedOverflow,
            Self::NonFiniteValue { .. } => ErrorCode::VerifiedNonFiniteValue,
            Self::EftInvariantViolated { .. } => ErrorCode::VerifiedEftInvariantViolated,
        }
    }
}

impl fmt::Display for VerifiedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bopix::{} [{}]: ", self.code().category(), self.code())?;
        match self {
            Self::InvalidIntervalBounds { lo_bits, hi_bits } => write!(
                f,
                "invalid interval bounds [0x{lo_bits:016X}, 0x{hi_bits:016X}]"
            ),
            Self::DivisionByZeroInterval => {
                write!(f, "interval division by an interval containing zero")
            }
            Self::DomainError { op } => {
                write!(f, "operation `{op}` input lies outside its real domain")
            }
            Self::EmptyIntervalResult { op } => {
                write!(f, "operation `{op}` requires a non-empty interval")
            }
            Self::InvalidDecimalFormat { reason } => {
                write!(f, "invalid decimal format: {reason}")
            }
            Self::Overflow => write!(f, "verified conversion overflowed representable range"),
            Self::NonFiniteValue { op } => {
                write!(f, "operation `{op}` requires a finite value")
            }
            Self::EftInvariantViolated { check } => {
                write!(
                    f,
                    "IEEE error-free transformation invariant `{check}` violated"
                )
            }
        }
    }
}

impl Error for VerifiedError {}

/// Failures produced by `bopix-iter` (coalescing, reductions, stencils, and ufunc methods).
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum IterError {
    /// Iterator built with zero input operands.
    EmptyOperandList {
        /// Operation name.
        op: &'static str,
    },
    /// Empty reduction without an identity value and with `initial = None`.
    NoReductionIdentity {
        /// Operation name.
        op: &'static str,
        /// Formatted dtype string.
        dtype: String,
    },
    /// Requested tile size is zero or overflows the L1 scratch ceiling.
    InvalidTileSize {
        /// Requested tile element count.
        tile_elems: usize,
    },
    /// Halo radius slice length differs from array rank.
    StencilRadiusMismatch {
        /// Array rank.
        ndim: usize,
        /// Supplied radius slice length.
        radii_len: usize,
    },
    /// Invalid halo boundary mode for the given axis.
    InvalidStencilBoundary {
        /// Axis index.
        axis: usize,
        /// Explanation of why the boundary mode is invalid.
        reason: &'static str,
    },
    /// Caller demanded non-empty `reduceat` indices where none were supplied.
    ReduceAtEmptyIndex,
    /// Scatter indices or values cannot broadcast onto the indexed target.
    ScatterShapeMismatch {
        /// Operation name.
        op: &'static str,
        /// Explanation of the shape conflict.
        reason: &'static str,
    },
    /// Explicit output buffer shape does not match the broadcasted/reduced output shape.
    OutputShapeMismatch {
        /// Expected output shape.
        expected: Vec<usize>,
        /// Supplied output shape.
        actual: Vec<usize>,
    },
    /// Explicit output dtype is incompatible with the operation result dtype.
    OutputDTypeMismatch {
        /// Expected dtype display string.
        expected: String,
        /// Supplied dtype display string.
        actual: String,
    },
    /// Kernel does not support the requested dtype.
    UnsupportedOpDType {
        /// Operation name.
        op: &'static str,
        /// Formatted dtype string.
        dtype: String,
    },
    /// `where` mask shape does not match the iteration domain.
    WhereMaskShapeMismatch {
        /// Supplied mask shape.
        mask_shape: Vec<usize>,
        /// Expected iteration domain shape.
        expected_shape: Vec<usize>,
    },
    /// Wrapped memory error.
    Mem(MemError),
    /// Wrapped dtype error.
    DType(DTypeError),
    /// Wrapped array error.
    Array(ArrayError),
    /// Wrapped verified arithmetic error.
    Verified(VerifiedError),
}

impl IterError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::EmptyOperandList { .. } => ErrorCode::IterEmptyOperandList,
            Self::NoReductionIdentity { .. } => ErrorCode::IterNoReductionIdentity,
            Self::InvalidTileSize { .. } => ErrorCode::IterInvalidTileSize,
            Self::StencilRadiusMismatch { .. } => ErrorCode::IterStencilRadiusMismatch,
            Self::InvalidStencilBoundary { .. } => ErrorCode::IterInvalidStencilBoundary,
            Self::ReduceAtEmptyIndex => ErrorCode::IterReduceAtEmptyIndex,
            Self::ScatterShapeMismatch { .. } => ErrorCode::IterScatterShapeMismatch,
            Self::OutputShapeMismatch { .. } => ErrorCode::IterOutputShapeMismatch,
            Self::OutputDTypeMismatch { .. } => ErrorCode::IterOutputDTypeMismatch,
            Self::UnsupportedOpDType { .. } => ErrorCode::IterUnsupportedOpDType,
            Self::WhereMaskShapeMismatch { .. } => ErrorCode::IterWhereMaskShapeMismatch,
            Self::Mem(err) => err.code(),
            Self::DType(err) => err.code(),
            Self::Array(err) => err.code(),
            Self::Verified(err) => err.code(),
        }
    }
}

impl From<MemError> for IterError {
    #[inline]
    fn from(err: MemError) -> Self {
        Self::Mem(err)
    }
}

impl From<DTypeError> for IterError {
    #[inline]
    fn from(err: DTypeError) -> Self {
        Self::DType(err)
    }
}

impl From<ArrayError> for IterError {
    #[inline]
    fn from(err: ArrayError) -> Self {
        Self::Array(err)
    }
}

impl From<VerifiedError> for IterError {
    #[inline]
    fn from(err: VerifiedError) -> Self {
        Self::Verified(err)
    }
}

impl fmt::Display for IterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mem(err) => fmt::Display::fmt(err, f),
            Self::DType(err) => fmt::Display::fmt(err, f),
            Self::Array(err) => fmt::Display::fmt(err, f),
            Self::Verified(err) => fmt::Display::fmt(err, f),
            Self::EmptyOperandList { op } => write_diag(
                f,
                self.code(),
                format_args!("operation `{op}` requires at least one input operand"),
            ),
            Self::NoReductionIdentity { op, dtype } => write_diag(
                f,
                self.code(),
                format_args!("empty reduction `{op}` for dtype `{dtype}` has no identity value"),
            ),
            Self::InvalidTileSize { tile_elems } => write_diag(
                f,
                self.code(),
                format_args!("invalid tile size {tile_elems} elements"),
            ),
            Self::StencilRadiusMismatch { ndim, radii_len } => write_diag(
                f,
                self.code(),
                format_args!("stencil radius length {radii_len} does not match array rank {ndim}"),
            ),
            Self::InvalidStencilBoundary { axis, reason } => write_diag(
                f,
                self.code(),
                format_args!("invalid stencil boundary on axis {axis}: {reason}"),
            ),
            Self::ReduceAtEmptyIndex => write_diag(
                f,
                self.code(),
                format_args!("reduceat indices must be non-empty"),
            ),
            Self::ScatterShapeMismatch { op, reason } => write_diag(
                f,
                self.code(),
                format_args!("scatter shape mismatch in `{op}`: {reason}"),
            ),
            Self::OutputShapeMismatch { expected, actual } => write_diag(
                f,
                self.code(),
                format_args!("output shape mismatch: expected {expected:?}, got {actual:?}"),
            ),
            Self::OutputDTypeMismatch { expected, actual } => write_diag(
                f,
                self.code(),
                format_args!("output dtype mismatch: expected `{expected}`, got `{actual}`"),
            ),
            Self::UnsupportedOpDType { op, dtype } => write_diag(
                f,
                self.code(),
                format_args!("operation `{op}` does not support dtype `{dtype}`"),
            ),
            Self::WhereMaskShapeMismatch {
                mask_shape,
                expected_shape,
            } => write_diag(
                f,
                self.code(),
                format_args!(
                    "where mask shape {mask_shape:?} does not match iteration domain {expected_shape:?}"
                ),
            ),
        }
    }
}

impl Error for IterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mem(err) => Some(err),
            Self::DType(err) => Some(err),
            Self::Array(err) => Some(err),
            Self::Verified(err) => Some(err),
            _ => None,
        }
    }
}

/// Failures produced by `bopix-simd` (multi-ISA dispatch, IEEE error context, and math kernels).
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum SimdError {
    /// Floating-point exception raised when thread-local `ErrAction::Raise` is active.
    IeeeException {
        /// Operation that raised the exception.
        op: &'static str,
        /// Bitmask of `IeeeFlags` bits captured at raise time.
        flags: u8,
    },
    /// Caller explicitly requested a `SimdTier` unsupported by the current CPU or build.
    UnsupportedArchTier {
        /// Human-readable tier label that was requested.
        requested: &'static str,
    },
    /// Slice kernel invoked with mismatched `lhs` / `rhs` / `dst` lengths.
    InvalidBufferLength {
        /// Operation that observed the mismatch.
        op: &'static str,
        /// Required uniform element count.
        expected: usize,
        /// Offending slice element count.
        actual: usize,
    },
    /// Strict special-function call rejected an invalid domain value.
    NonFiniteSpecialDomain {
        /// Operation that rejected the domain.
        op: &'static str,
    },
    /// Kernel does not support the provided element dtype.
    UnsupportedDType {
        /// Operation that rejected the dtype.
        op: &'static str,
        /// Formatted dtype string.
        dtype: String,
    },
    /// Explicitly aligned kernel called with an unaligned slice.
    AlignmentError {
        /// Required byte alignment.
        required: usize,
        /// Actual byte offset of the offending slice.
        actual_offset: usize,
    },
    /// Internal self-check detected a malformed polynomial constant table.
    CoeffValidationFailed {
        /// Identifier of the constant table that failed validation.
        table: &'static str,
    },
    /// Invalid parameter passed to a batch float converter.
    InvalidFloatFormatParam {
        /// Explanation of the invalid parameter.
        reason: &'static str,
    },
    /// Wrapped memory error.
    Mem(MemError),
    /// Wrapped dtype error.
    DType(DTypeError),
    /// Wrapped array error.
    Array(ArrayError),
    /// Wrapped iterator error.
    Iter(IterError),
}

impl SimdError {
    /// Returns the stable diagnostic code for this error.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::IeeeException { .. } => ErrorCode::SimdIeeeException,
            Self::UnsupportedArchTier { .. } => ErrorCode::SimdUnsupportedArchTier,
            Self::InvalidBufferLength { .. } => ErrorCode::SimdInvalidBufferLength,
            Self::NonFiniteSpecialDomain { .. } => ErrorCode::SimdNonFiniteSpecialDomain,
            Self::UnsupportedDType { .. } => ErrorCode::SimdUnsupportedDType,
            Self::AlignmentError { .. } => ErrorCode::SimdAlignmentError,
            Self::CoeffValidationFailed { .. } => ErrorCode::SimdCoeffValidationFailed,
            Self::InvalidFloatFormatParam { .. } => ErrorCode::SimdInvalidFloatFormatParam,
            Self::Mem(err) => err.code(),
            Self::DType(err) => err.code(),
            Self::Array(err) => err.code(),
            Self::Iter(err) => err.code(),
        }
    }
}

impl From<MemError> for SimdError {
    #[inline]
    fn from(err: MemError) -> Self {
        Self::Mem(err)
    }
}

impl From<DTypeError> for SimdError {
    #[inline]
    fn from(err: DTypeError) -> Self {
        Self::DType(err)
    }
}

impl From<ArrayError> for SimdError {
    #[inline]
    fn from(err: ArrayError) -> Self {
        Self::Array(err)
    }
}

impl From<IterError> for SimdError {
    #[inline]
    fn from(err: IterError) -> Self {
        Self::Iter(err)
    }
}

impl fmt::Display for SimdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mem(err) => fmt::Display::fmt(err, f),
            Self::DType(err) => fmt::Display::fmt(err, f),
            Self::Array(err) => fmt::Display::fmt(err, f),
            Self::Iter(err) => fmt::Display::fmt(err, f),
            Self::IeeeException { op, flags } => write_diag(
                f,
                self.code(),
                format_args!("floating-point exception in `{op}` (flags: 0x{flags:02X})"),
            ),
            Self::UnsupportedArchTier { requested } => write_diag(
                f,
                self.code(),
                format_args!("SIMD tier `{requested}` is not supported by this CPU or build"),
            ),
            Self::InvalidBufferLength {
                op,
                expected,
                actual,
            } => write_diag(
                f,
                self.code(),
                format_args!(
                    "slice length mismatch in `{op}`: expected {expected} elements, got {actual}"
                ),
            ),
            Self::NonFiniteSpecialDomain { op } => write_diag(
                f,
                self.code(),
                format_args!("operation `{op}` received a value outside its strict domain"),
            ),
            Self::UnsupportedDType { op, dtype } => write_diag(
                f,
                self.code(),
                format_args!("operation `{op}` does not support dtype `{dtype}`"),
            ),
            Self::AlignmentError {
                required,
                actual_offset,
            } => write_diag(
                f,
                self.code(),
                format_args!(
                    "aligned kernel requires {required}-byte alignment, slice offset is {actual_offset}"
                ),
            ),
            Self::CoeffValidationFailed { table } => write_diag(
                f,
                self.code(),
                format_args!("polynomial constant table `{table}` failed validation"),
            ),
            Self::InvalidFloatFormatParam { reason } => write_diag(
                f,
                self.code(),
                format_args!("invalid float format parameter: {reason}"),
            ),
        }
    }
}

impl Error for SimdError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mem(err) => Some(err),
            Self::DType(err) => Some(err),
            Self::Array(err) => Some(err),
            Self::Iter(err) => Some(err),
            _ => None,
        }
    }
}

/// Unified top-level error type spanning all `bopix` crates.
#[derive(Clone, Eq, PartialEq, Debug)]
#[non_exhaustive]
pub enum EngineError {
    /// Memory subsystem error.
    Mem(MemError),
    /// Data type / promotion / casting error.
    DType(DTypeError),
    /// Quantization subsystem error.
    Quant(QuantError),
    /// Array layout / indexing / manipulation error.
    Array(ArrayError),
    /// Iterator / reduction / stencil dispatch error.
    Iter(IterError),
    /// Verified interval / double-double arithmetic error.
    Verified(VerifiedError),
    /// SIMD dispatch / kernel error.
    Simd(SimdError),
}

impl EngineError {
    /// Returns the stable machine-readable diagnostic code.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::Mem(err) => err.code(),
            Self::DType(err) => err.code(),
            Self::Quant(err) => err.code(),
            Self::Array(err) => err.code(),
            Self::Iter(err) => err.code(),
            Self::Verified(err) => err.code(),
            Self::Simd(err) => err.code(),
        }
    }
}

impl From<MemError> for EngineError {
    #[inline]
    fn from(err: MemError) -> Self {
        Self::Mem(err)
    }
}

impl From<DTypeError> for EngineError {
    #[inline]
    fn from(err: DTypeError) -> Self {
        Self::DType(err)
    }
}

impl From<QuantError> for EngineError {
    #[inline]
    fn from(err: QuantError) -> Self {
        Self::Quant(err)
    }
}

impl From<ArrayError> for EngineError {
    #[inline]
    fn from(err: ArrayError) -> Self {
        Self::Array(err)
    }
}

impl From<IterError> for EngineError {
    #[inline]
    fn from(err: IterError) -> Self {
        Self::Iter(err)
    }
}

impl From<VerifiedError> for EngineError {
    #[inline]
    fn from(err: VerifiedError) -> Self {
        Self::Verified(err)
    }
}

impl From<SimdError> for EngineError {
    #[inline]
    fn from(err: SimdError) -> Self {
        Self::Simd(err)
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mem(err) => fmt::Display::fmt(err, f),
            Self::DType(err) => fmt::Display::fmt(err, f),
            Self::Quant(err) => fmt::Display::fmt(err, f),
            Self::Array(err) => fmt::Display::fmt(err, f),
            Self::Iter(err) => fmt::Display::fmt(err, f),
            Self::Verified(err) => fmt::Display::fmt(err, f),
            Self::Simd(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl Error for EngineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mem(err) => Some(err),
            Self::DType(err) => Some(err),
            Self::Quant(err) => Some(err),
            Self::Array(err) => Some(err),
            Self::Iter(err) => Some(err),
            Self::Verified(err) => Some(err),
            Self::Simd(err) => Some(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::string::ToString;
    use alloc::vec;

    use super::*;

    #[test]
    fn additive_categories_and_engine_wrapping() {
        assert_eq!(
            ErrorCode::ArrayOverlapSolverExhausted.category(),
            "ShapeError"
        );
        assert_eq!(ErrorCode::IterEmptyOperandList.category(), "IterError");
        assert_eq!(ErrorCode::IterReduceAtEmptyIndex.category(), "IterError");
        assert_eq!(ErrorCode::VerifiedOverflow.category(), "VerifiedError");

        let verified = VerifiedError::InvalidIntervalBounds {
            lo_bits: 2,
            hi_bits: 1,
        };
        assert_eq!(verified.code(), ErrorCode::VerifiedInvalidIntervalBounds);
        assert!(verified.to_string().contains("[E0551]"));

        let iter = IterError::OutputShapeMismatch {
            expected: vec![2, 3],
            actual: vec![3, 2],
        };
        assert_eq!(iter.code(), ErrorCode::IterOutputShapeMismatch);
        assert!(iter.to_string().contains("[E0508]"));

        let wrapped = IterError::from(verified.clone());
        assert_eq!(wrapped.code(), ErrorCode::VerifiedInvalidIntervalBounds);
        assert!(wrapped.to_string().contains("[E0551]"));

        let engine: EngineError = wrapped.into();
        assert_eq!(engine.code(), ErrorCode::VerifiedInvalidIntervalBounds);

        let engine_iter: EngineError = IterError::InvalidTileSize { tile_elems: 0 }.into();
        assert_eq!(engine_iter.code(), ErrorCode::IterInvalidTileSize);

        let engine_verified: EngineError = VerifiedError::Overflow.into();
        assert_eq!(engine_verified.code(), ErrorCode::VerifiedOverflow);
        assert!(engine_verified.to_string().contains("[E0556]"));
    }

    #[test]
    fn array_overlap_solver_exhausted_displays_budget() {
        let err = ArrayError::OverlapSolverExhausted {
            operation: "assign",
            max_nodes: 10_000,
        };
        assert_eq!(err.code(), ErrorCode::ArrayOverlapSolverExhausted);
        let rendered = err.to_string();
        assert!(rendered.contains("[E0226]"));
        assert!(rendered.contains("assign"));
        assert!(rendered.contains("10000"));
        assert!(err.source().is_none());
    }

    #[test]
    fn mem_error_display_codes_and_source() {
        let cases = [
            (
                MemError::SizeOverflow {
                    count: 8,
                    item_size: usize::MAX,
                },
                ErrorCode::MemSizeOverflow,
                "byte size overflow (8 *",
            ),
            (
                MemError::ExceedsIsizeMax {
                    requested: 20,
                    max: 10,
                },
                ErrorCode::MemExceedsIsizeMax,
                "requested 20 bytes exceeds maximum 10 bytes",
            ),
            (
                MemError::InvalidAlignment { align: 3 },
                ErrorCode::MemInvalidAlignment,
                "invalid alignment 3",
            ),
            (
                MemError::OutOfMemory { requested: 4096 },
                ErrorCode::MemOutOfMemory,
                "allocator returned null for 4096 bytes",
            ),
            (
                MemError::BudgetExceeded {
                    requested: 100,
                    used: 900,
                    limit: 950,
                },
                ErrorCode::MemBudgetExceeded,
                "requested 100 bytes (used 900 / limit 950)",
            ),
            (
                MemError::ExportCountOverflow,
                ErrorCode::MemExportCountOverflow,
                "reached capacity",
            ),
            (
                MemError::InvalidRange {
                    offset: 4,
                    len: 8,
                    capacity: 10,
                },
                ErrorCode::MemInvalidRange,
                "byte range [4..4+8] exceeds buffer capacity 10",
            ),
            (
                MemError::LockPoisoned,
                ErrorCode::MemLockPoisoned,
                "was poisoned",
            ),
            (
                MemError::AlignmentMismatch {
                    offset: 3,
                    required: 64,
                },
                ErrorCode::MemAlignmentMismatch,
                "offset 3 is not aligned to 64 bytes",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }

        let exported = MemError::BufferExported {
            export_count: 2,
            operation: "write",
        };
        assert_eq!(exported.code(), ErrorCode::MemBufferExported);
        assert_eq!(
            exported.to_string(),
            "bopix::MemError [E0106]: cannot perform `write` while buffer is exported (2 active)"
        );
        assert!(exported.source().is_none());

        let frozen_or_shared = MemError::BufferExported {
            export_count: 0,
            operation: "write",
        };
        assert_eq!(frozen_or_shared.code(), ErrorCode::MemBufferExported);
        assert_eq!(
            frozen_or_shared.to_string(),
            "bopix::MemError [E0106]: cannot perform `write` while buffer is frozen read-only or shared (strong_count > 1)"
        );
        assert!(frozen_or_shared.source().is_none());
    }

    #[test]
    fn dtype_error_display_codes_and_source() {
        let cases = [
            (
                DTypeError::UnknownWireId { wire_id: 999 },
                ErrorCode::DTypeUnknownWireId,
                "unknown dtype wire ID 999",
            ),
            (
                DTypeError::IncompatiblePromotion {
                    lhs: "bool",
                    rhs: "str",
                },
                ErrorCode::DTypeIncompatiblePromotion,
                "cannot promote dtypes `bool` and `str`",
            ),
            (
                DTypeError::DisallowedCast {
                    from: String::from("f64"),
                    to: String::from("i8"),
                    required: "unsafe",
                    allowed: "safe",
                },
                ErrorCode::DTypeDisallowedCast,
                "cannot cast `f64` to `i8` (requires `unsafe`, allowed `safe`)",
            ),
            (
                DTypeError::IntegerOverflow {
                    op: "add",
                    dtype: "i8",
                },
                ErrorCode::DTypeIntegerOverflow,
                "integer overflow in `add` for dtype `i8`",
            ),
            (
                DTypeError::InvalidBoolByte { byte: 0x02 },
                ErrorCode::DTypeInvalidBoolByte,
                "invalid bool byte 0x02",
            ),
            (
                DTypeError::DuplicateStructField {
                    name: String::from("x"),
                },
                ErrorCode::DTypeDuplicateStructField,
                "duplicate structured field name `x`",
            ),
            (
                DTypeError::EmptyStructLayout,
                ErrorCode::DTypeEmptyStructLayout,
                "at least one field",
            ),
            (
                DTypeError::StructSizeOverflow,
                ErrorCode::DTypeStructSizeOverflow,
                "overflowed usize",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn dtype_error_struct_and_scalar_display_and_source() {
        let cases = [
            (
                DTypeError::InvalidStructAlignment {
                    field: String::from("f"),
                    align: 3,
                },
                ErrorCode::DTypeInvalidStructAlignment,
                "field `f` has invalid alignment 3",
            ),
            (
                DTypeError::InvalidFieldOffset {
                    field: String::from("f"),
                    offset: 4,
                    size: 8,
                    total: 10,
                },
                ErrorCode::DTypeInvalidFieldOffset,
                "field `f` range [4..4+8] invalid for struct size 10",
            ),
            (
                DTypeError::ScalarOutOfRange {
                    scalar: String::from("999"),
                    target: "i8",
                },
                ErrorCode::DTypeScalarOutOfRange,
                "scalar 999 out of range for dtype `i8`",
            ),
            (
                DTypeError::NonScalarDType {
                    dtype: String::from("str"),
                },
                ErrorCode::DTypeNonScalarDType,
                "expected scalar dtype, got `str`",
            ),
            (
                DTypeError::NestedStructTooDeep {
                    depth: 17,
                    max_depth: 16,
                },
                ErrorCode::DTypeNestedStructTooDeep,
                "structured nesting depth 17 exceeds limit 16",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn quant_error_display_codes_and_source() {
        let cases = [
            (
                QuantError::UnsupportedScheme {
                    reason: "fp8 asymmetric",
                },
                ErrorCode::QuantUnsupportedScheme,
                "fp8 asymmetric",
            ),
            (
                QuantError::InvalidGroupSize {
                    group_size: 0,
                    reason: "must be positive",
                },
                ErrorCode::QuantInvalidGroupSize,
                "invalid group_size 0: must be positive",
            ),
            (
                QuantError::PackedBufferTooSmall {
                    expected: 8,
                    actual: 4,
                },
                ErrorCode::QuantPackedBufferTooSmall,
                "packed buffer too small: need 8 bytes, got 4",
            ),
            (
                QuantError::InputLengthMismatch {
                    expected: 4,
                    actual: 10,
                },
                ErrorCode::QuantPackedBufferTooSmall,
                "input tensor length mismatch: expected 4 elements, got 10",
            ),
            (
                QuantError::ScaleBufferMismatch {
                    expected: 16,
                    actual: 8,
                },
                ErrorCode::QuantScaleBufferMismatch,
                "scale buffer mismatch: need 16 bytes, got 8",
            ),
            (
                QuantError::ZeroPointMismatch {
                    expected: 0,
                    actual: 4,
                },
                ErrorCode::QuantZeroPointMismatch,
                "zero-point buffer mismatch: need 0 bytes, got 4",
            ),
            (
                QuantError::NonFiniteInput { element_index: 3 },
                ErrorCode::QuantNonFiniteInput,
                "non-finite input value at element index 3",
            ),
            (
                QuantError::InvalidScaleValue { group_index: 1 },
                ErrorCode::QuantInvalidScaleValue,
                "invalid non-positive or non-finite scale at group 1",
            ),
            (
                QuantError::NonZeroTailPadding {
                    byte_index: 2,
                    byte_value: 0xF0,
                },
                ErrorCode::QuantNonZeroTailPadding,
                "non-zero trailing padding bits at byte 2 (0xF0)",
            ),
            (
                QuantError::InvalidPanelSpec { reason: "zero nr" },
                ErrorCode::QuantInvalidPanelSpec,
                "invalid panel spec: zero nr",
            ),
            (
                QuantError::AxisOutOfRange { axis: 3, ndim: 2 },
                ErrorCode::QuantAxisOutOfRange,
                "axis 3 out of bounds for rank 2",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            if matches!(err, QuantError::InputLengthMismatch { .. }) {
                assert!(!rendered.contains("bytes"));
            }
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn quant_error_wrapping_and_source() {
        let mem_err = MemError::OutOfMemory { requested: 512 };
        let wrapped_mem = QuantError::from(mem_err.clone());
        assert_eq!(wrapped_mem.code(), ErrorCode::MemOutOfMemory);
        assert_eq!(wrapped_mem.to_string(), mem_err.to_string());
        assert_eq!(
            wrapped_mem.source().unwrap().downcast_ref::<MemError>(),
            Some(&mem_err)
        );

        let dtype_err = DTypeError::EmptyStructLayout;
        let wrapped_dtype = QuantError::from(dtype_err.clone());
        assert_eq!(wrapped_dtype.code(), ErrorCode::DTypeEmptyStructLayout);
        assert_eq!(wrapped_dtype.to_string(), dtype_err.to_string());
        assert_eq!(
            wrapped_dtype.source().unwrap().downcast_ref::<DTypeError>(),
            Some(&dtype_err)
        );
    }

    #[test]
    fn array_error_shape_and_broadcast_display() {
        let cases = [
            (
                ArrayError::InvalidShape {
                    reason: "zero rank",
                },
                ErrorCode::ArrayInvalidShape,
                "zero rank",
            ),
            (
                ArrayError::ShapeStrideLenMismatch {
                    shape_len: 2,
                    stride_len: 3,
                },
                ErrorCode::ArrayShapeStrideLenMismatch,
                "shape length 2 does not match stride length 3",
            ),
            (
                ArrayError::OffsetOutOfBounds {
                    min_byte: 0,
                    max_byte: 16,
                    capacity: 8,
                },
                ErrorCode::ArrayOffsetOutOfBounds,
                "strided byte span [0..16) outside buffer length 8",
            ),
            (
                ArrayError::BroadcastMismatch(Box::new(BroadcastMismatch {
                    op: "add",
                    lhs_shape: vec![2, 3],
                    rhs_shape: vec![2, 4],
                    mismatch_axis: 1,
                    lhs_dim: 3,
                    rhs_dim: 4,
                    hint: "Align axis 1.",
                })),
                ErrorCode::ArrayBroadcastMismatch,
                "Cannot broadcast arrays for op `add`",
            ),
            (
                ArrayError::ReshapeSizeMismatch {
                    from_shape: vec![2, 3],
                    to_shape: vec![4],
                    from_numel: 6,
                },
                ErrorCode::ArrayReshapeSizeMismatch,
                "cannot reshape [2, 3] (6 elements) into [4]",
            ),
            (
                ArrayError::AmbiguousReshape {
                    reason: "multiple -1",
                },
                ErrorCode::ArrayAmbiguousReshape,
                "ambiguous reshape: multiple -1",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn array_error_axis_and_mask_display() {
        let cases = [
            (
                ArrayError::InvalidAxis { axis: 3, ndim: 2 },
                ErrorCode::ArrayInvalidAxis,
                "axis 3 is out of bounds for array of rank 2",
            ),
            (
                ArrayError::DuplicateAxis { axis: 1, ndim: 2 },
                ErrorCode::ArrayDuplicateAxis,
                "duplicate axis 1 for array of rank 2",
            ),
            (
                ArrayError::IndexOutOfBounds {
                    axis: 0,
                    index: 5,
                    dim: 3,
                },
                ErrorCode::ArrayIndexOutOfBounds,
                "index 5 is out of bounds for axis 0 with size 3",
            ),
            (
                ArrayError::ZeroSliceStep { axis: 1 },
                ErrorCode::ArrayZeroSliceStep,
                "slice step cannot be zero on axis 1",
            ),
            (
                ArrayError::BooleanMaskShapeMismatch {
                    mask_shape: vec![2],
                    target_prefix: vec![3],
                },
                ErrorCode::ArrayBooleanMaskShapeMismatch,
                "boolean mask shape [2] does not match target shape prefix [3]",
            ),
            (
                ArrayError::ConcatShapeMismatch {
                    axis: 0,
                    lhs_shape: vec![2, 3],
                    rhs_shape: vec![2, 4],
                    mismatch_axis: 1,
                },
                ErrorCode::ArrayConcatShapeMismatch,
                "mismatch at axis 1",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn array_error_data_display_and_source() {
        let cases = [
            (
                ArrayError::EmptyInputList { op: "concat" },
                ErrorCode::ArrayEmptyInputList,
                "operation `concat` requires at least one array",
            ),
            (
                ArrayError::ReadOnlyView { operation: "fill" },
                ErrorCode::ArrayReadOnlyView,
                "cannot execute `fill` on a read-only view",
            ),
            (
                ArrayError::OverlappingInPlace { operation: "copy" },
                ErrorCode::ArrayOverlappingInPlace,
                "in-place `copy` rejected due to overlapping memory",
            ),
            (
                ArrayError::WindowTooLarge {
                    axis: 0,
                    window: 5,
                    dim: 3,
                },
                ErrorCode::ArrayWindowTooLarge,
                "sliding window size 5 exceeds extent 3 on axis 0",
            ),
            (
                ArrayError::InvalidPadWidth {
                    axis: 1,
                    reason: "negative",
                },
                ErrorCode::ArrayInvalidPadWidth,
                "invalid pad width on axis 1: negative",
            ),
            (
                ArrayError::InvalidSplit {
                    axis: 0,
                    dim: 5,
                    reason: "uneven",
                },
                ErrorCode::ArrayInvalidSplit,
                "invalid split on axis 0 (size 5): uneven",
            ),
            (
                ArrayError::InvalidRangeParams {
                    reason: "zero step",
                },
                ErrorCode::ArrayInvalidRangeParams,
                "invalid range parameters: zero step",
            ),
            (
                ArrayError::NonContiguousViewRequired { op: "reshape" },
                ErrorCode::ArrayNonContiguousViewRequired,
                "operation `reshape` requires a contiguous layout",
            ),
            (
                ArrayError::InvalidStringSlot {
                    element_index: 1,
                    offset: 4,
                    len: 8,
                    arena_len: 10,
                },
                ErrorCode::ArrayInvalidStringSlot,
                "invalid string slot at index 1: [4..4+8] vs arena len 10",
            ),
            (
                ArrayError::InvalidUtf8 { element_index: 2 },
                ErrorCode::ArrayInvalidUtf8,
                "invalid UTF-8 bytes in string element 2",
            ),
            (
                ArrayError::FieldNotFound {
                    name: String::from("age"),
                },
                ErrorCode::ArrayFieldNotFound,
                "field `age` not found",
            ),
            (
                ArrayError::InvalidBitOrder,
                ErrorCode::ArrayInvalidBitOrder,
                "invalid bit order",
            ),
            (
                ArrayError::UnsupportedDTypeForOp {
                    op: "sum",
                    dtype: String::from("str"),
                },
                ErrorCode::ArrayUnsupportedDTypeForOp,
                "operation `sum` does not support dtype `str`",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn array_error_wrapping_and_source() {
        let mem_err = MemError::LockPoisoned;
        let wrapped_mem = ArrayError::from(mem_err.clone());
        assert_eq!(
            wrapped_mem.source().unwrap().downcast_ref::<MemError>(),
            Some(&mem_err)
        );

        let dtype_err = DTypeError::StructSizeOverflow;
        let wrapped_dtype = ArrayError::from(dtype_err.clone());
        assert_eq!(
            wrapped_dtype.source().unwrap().downcast_ref::<DTypeError>(),
            Some(&dtype_err)
        );

        let quant_err = QuantError::from(mem_err.clone());
        let wrapped_quant = ArrayError::from(quant_err.clone());
        assert_eq!(wrapped_quant.code(), ErrorCode::MemLockPoisoned);
        let src_quant = wrapped_quant.source().unwrap();
        assert_eq!(src_quant.downcast_ref::<QuantError>(), Some(&quant_err));
        assert_eq!(
            src_quant.source().unwrap().downcast_ref::<MemError>(),
            Some(&mem_err)
        );
    }

    #[test]
    fn verified_error_display_codes_and_source() {
        let cases = [
            (
                VerifiedError::InvalidIntervalBounds {
                    lo_bits: 0x1234,
                    hi_bits: 0x0001,
                },
                ErrorCode::VerifiedInvalidIntervalBounds,
                "[0x0000000000001234, 0x0000000000000001]",
            ),
            (
                VerifiedError::DivisionByZeroInterval,
                ErrorCode::VerifiedDivisionByZeroInterval,
                "containing zero",
            ),
            (
                VerifiedError::DomainError { op: "sqrt" },
                ErrorCode::VerifiedDomainError,
                "operation `sqrt` input lies outside its real domain",
            ),
            (
                VerifiedError::EmptyIntervalResult { op: "midpoint" },
                ErrorCode::VerifiedEmptyIntervalResult,
                "operation `midpoint` requires a non-empty interval",
            ),
            (
                VerifiedError::InvalidDecimalFormat { reason: "bad exp" },
                ErrorCode::VerifiedInvalidDecimalFormat,
                "invalid decimal format: bad exp",
            ),
            (
                VerifiedError::Overflow,
                ErrorCode::VerifiedOverflow,
                "overflowed representable range",
            ),
            (
                VerifiedError::NonFiniteValue { op: "exp" },
                ErrorCode::VerifiedNonFiniteValue,
                "operation `exp` requires a finite value",
            ),
            (
                VerifiedError::EftInvariantViolated { check: "two_prod" },
                ErrorCode::VerifiedEftInvariantViolated,
                "`two_prod` violated",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn iter_error_display_codes_and_source() {
        let cases = [
            (
                IterError::EmptyOperandList { op: "add" },
                ErrorCode::IterEmptyOperandList,
                "operation `add` requires at least one input operand",
            ),
            (
                IterError::NoReductionIdentity {
                    op: "min",
                    dtype: String::from("f64"),
                },
                ErrorCode::IterNoReductionIdentity,
                "empty reduction `min` for dtype `f64`",
            ),
            (
                IterError::InvalidTileSize { tile_elems: 0 },
                ErrorCode::IterInvalidTileSize,
                "invalid tile size 0 elements",
            ),
            (
                IterError::StencilRadiusMismatch {
                    ndim: 2,
                    radii_len: 3,
                },
                ErrorCode::IterStencilRadiusMismatch,
                "stencil radius length 3 does not match array rank 2",
            ),
            (
                IterError::InvalidStencilBoundary {
                    axis: 0,
                    reason: "empty axis",
                },
                ErrorCode::IterInvalidStencilBoundary,
                "invalid stencil boundary on axis 0: empty axis",
            ),
            (
                IterError::ReduceAtEmptyIndex,
                ErrorCode::IterReduceAtEmptyIndex,
                "reduceat indices must be non-empty",
            ),
            (
                IterError::ScatterShapeMismatch {
                    op: "add_at",
                    reason: "bad rank",
                },
                ErrorCode::IterScatterShapeMismatch,
                "scatter shape mismatch in `add_at`: bad rank",
            ),
            (
                IterError::OutputShapeMismatch {
                    expected: vec![2, 3],
                    actual: vec![3, 2],
                },
                ErrorCode::IterOutputShapeMismatch,
                "expected [2, 3], got [3, 2]",
            ),
            (
                IterError::OutputDTypeMismatch {
                    expected: String::from("f64"),
                    actual: String::from("i32"),
                },
                ErrorCode::IterOutputDTypeMismatch,
                "expected `f64`, got `i32`",
            ),
            (
                IterError::UnsupportedOpDType {
                    op: "sqrt",
                    dtype: String::from("bool"),
                },
                ErrorCode::IterUnsupportedOpDType,
                "operation `sqrt` does not support dtype `bool`",
            ),
            (
                IterError::WhereMaskShapeMismatch {
                    mask_shape: vec![4],
                    expected_shape: vec![2, 2],
                },
                ErrorCode::IterWhereMaskShapeMismatch,
                "where mask shape [4] does not match iteration domain [2, 2]",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            assert!(rendered.contains(&format!("[{expected_code}]")));
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn iter_error_wrapping_and_source() {
        let mem_err = MemError::InvalidAlignment { align: 5 };
        assert_eq!(
            IterError::from(mem_err.clone())
                .source()
                .unwrap()
                .downcast_ref::<MemError>(),
            Some(&mem_err)
        );
        let dtype_err = DTypeError::UnknownWireId { wire_id: 77 };
        assert_eq!(
            IterError::from(dtype_err.clone())
                .source()
                .unwrap()
                .downcast_ref::<DTypeError>(),
            Some(&dtype_err)
        );
        let array_err = ArrayError::InvalidBitOrder;
        assert_eq!(
            IterError::from(array_err.clone())
                .source()
                .unwrap()
                .downcast_ref::<ArrayError>(),
            Some(&array_err)
        );
        let verified_err = VerifiedError::Overflow;
        assert_eq!(
            IterError::from(verified_err.clone())
                .source()
                .unwrap()
                .downcast_ref::<VerifiedError>(),
            Some(&verified_err)
        );
    }

    #[test]
    fn engine_error_wrapping_and_source_chain() {
        let mem_err = MemError::OutOfMemory { requested: 1024 };
        let from_mem = EngineError::from(mem_err.clone());
        assert_eq!(from_mem.code(), ErrorCode::MemOutOfMemory);
        assert_eq!(from_mem.to_string(), mem_err.to_string());
        assert_eq!(
            from_mem.source().unwrap().downcast_ref::<MemError>(),
            Some(&mem_err)
        );

        let dtype_err = DTypeError::InvalidBoolByte { byte: 2 };
        let from_dtype = EngineError::from(dtype_err.clone());
        assert_eq!(
            from_dtype.source().unwrap().downcast_ref::<DTypeError>(),
            Some(&dtype_err)
        );

        let quant_err = QuantError::InputLengthMismatch {
            expected: 4,
            actual: 8,
        };
        let from_quant = EngineError::from(quant_err.clone());
        assert_eq!(
            from_quant.source().unwrap().downcast_ref::<QuantError>(),
            Some(&quant_err)
        );

        let array_err = ArrayError::InvalidBitOrder;
        let from_array = EngineError::from(array_err.clone());
        assert_eq!(
            from_array.source().unwrap().downcast_ref::<ArrayError>(),
            Some(&array_err)
        );

        let iter_err = IterError::ReduceAtEmptyIndex;
        let from_iter = EngineError::from(iter_err.clone());
        assert_eq!(
            from_iter.source().unwrap().downcast_ref::<IterError>(),
            Some(&iter_err)
        );

        let verified_err = VerifiedError::DivisionByZeroInterval;
        let from_verified = EngineError::from(verified_err.clone());
        assert_eq!(
            from_verified
                .source()
                .unwrap()
                .downcast_ref::<VerifiedError>(),
            Some(&verified_err)
        );

        let chain = EngineError::from(IterError::from(ArrayError::from(QuantError::from(
            mem_err.clone(),
        ))));
        let hop_iter = chain.source().unwrap();
        assert!(hop_iter.downcast_ref::<IterError>().is_some());
        let hop_array = hop_iter.source().unwrap();
        assert!(hop_array.downcast_ref::<ArrayError>().is_some());
        let hop_quant = hop_array.source().unwrap();
        assert!(hop_quant.downcast_ref::<QuantError>().is_some());
        let hop_mem = hop_quant.source().unwrap();
        assert_eq!(hop_mem.downcast_ref::<MemError>(), Some(&mem_err));
        assert!(hop_mem.source().is_none());
    }

    #[test]
    fn simd_error_display_codes_and_source() {
        let cases = [
            (
                SimdError::IeeeException {
                    op: "div",
                    flags: 0b0000_1010,
                },
                ErrorCode::SimdIeeeException,
                "floating-point exception in `div` (flags: 0x0A)",
            ),
            (
                SimdError::UnsupportedArchTier {
                    requested: "avx512",
                },
                ErrorCode::SimdUnsupportedArchTier,
                "SIMD tier `avx512` is not supported",
            ),
            (
                SimdError::InvalidBufferLength {
                    op: "add_f64_slice",
                    expected: 16,
                    actual: 8,
                },
                ErrorCode::SimdInvalidBufferLength,
                "slice length mismatch in `add_f64_slice`: expected 16 elements, got 8",
            ),
            (
                SimdError::NonFiniteSpecialDomain { op: "y0" },
                ErrorCode::SimdNonFiniteSpecialDomain,
                "operation `y0` received a value outside its strict domain",
            ),
            (
                SimdError::UnsupportedDType {
                    op: "sin_f64_slice",
                    dtype: String::from("str"),
                },
                ErrorCode::SimdUnsupportedDType,
                "operation `sin_f64_slice` does not support dtype `str`",
            ),
            (
                SimdError::AlignmentError {
                    required: 64,
                    actual_offset: 4,
                },
                ErrorCode::SimdAlignmentError,
                "aligned kernel requires 64-byte alignment, slice offset is 4",
            ),
            (
                SimdError::CoeffValidationFailed { table: "sin_coeff" },
                ErrorCode::SimdCoeffValidationFailed,
                "polynomial constant table `sin_coeff` failed validation",
            ),
            (
                SimdError::InvalidFloatFormatParam { reason: "zero dst" },
                ErrorCode::SimdInvalidFloatFormatParam,
                "invalid float format parameter: zero dst",
            ),
        ];
        for (err, expected_code, needle) in cases {
            assert_eq!(err.code(), expected_code);
            let rendered = err.to_string();
            let prefix = format!("bopix::SimdError [{expected_code}]: ");
            assert!(
                rendered.starts_with(&prefix),
                "expected prefix `{prefix}` in `{rendered}`"
            );
            assert!(rendered.contains(needle));
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn simd_error_wrapping_and_engine_source() {
        let mem_err = MemError::OutOfMemory { requested: 256 };
        let wrapped_mem = SimdError::from(mem_err.clone());
        assert_eq!(wrapped_mem.code(), ErrorCode::MemOutOfMemory);
        assert_eq!(wrapped_mem.to_string(), mem_err.to_string());
        assert_eq!(
            wrapped_mem
                .source()
                .and_then(|s| s.downcast_ref::<MemError>()),
            Some(&mem_err)
        );

        let dtype_err = DTypeError::UnknownWireId { wire_id: 99 };
        let wrapped_dtype = SimdError::from(dtype_err.clone());
        assert_eq!(wrapped_dtype.code(), ErrorCode::DTypeUnknownWireId);
        assert_eq!(wrapped_dtype.to_string(), dtype_err.to_string());
        assert_eq!(
            wrapped_dtype
                .source()
                .and_then(|s| s.downcast_ref::<DTypeError>()),
            Some(&dtype_err)
        );

        let array_err = ArrayError::InvalidBitOrder;
        let wrapped_array = SimdError::from(array_err.clone());
        assert_eq!(wrapped_array.code(), ErrorCode::ArrayInvalidBitOrder);
        assert_eq!(wrapped_array.to_string(), array_err.to_string());
        assert_eq!(
            wrapped_array
                .source()
                .and_then(|s| s.downcast_ref::<ArrayError>()),
            Some(&array_err)
        );

        let iter_err = IterError::ReduceAtEmptyIndex;
        let wrapped_iter = SimdError::from(iter_err.clone());
        assert_eq!(wrapped_iter.code(), ErrorCode::IterReduceAtEmptyIndex);
        assert_eq!(wrapped_iter.to_string(), iter_err.to_string());
        assert_eq!(
            wrapped_iter
                .source()
                .and_then(|s| s.downcast_ref::<IterError>()),
            Some(&iter_err)
        );

        let engine: EngineError = wrapped_array.clone().into();
        assert_eq!(engine.code(), ErrorCode::ArrayInvalidBitOrder);
        assert!(engine.to_string().contains("[E0224]"));
        assert_eq!(
            engine.source().and_then(|s| s.downcast_ref::<SimdError>()),
            Some(&wrapped_array)
        );
        assert_eq!(
            engine
                .source()
                .and_then(Error::source)
                .and_then(|s| s.downcast_ref::<ArrayError>()),
            Some(&array_err)
        );

        let simd_direct = SimdError::NonFiniteSpecialDomain { op: "y1" };
        let direct: EngineError = simd_direct.clone().into();
        assert_eq!(direct.code(), ErrorCode::SimdNonFiniteSpecialDomain);
        assert!(direct.to_string().starts_with("bopix::SimdError [E0604]: "));
        assert_eq!(
            direct.source().and_then(|s| s.downcast_ref::<SimdError>()),
            Some(&simd_direct)
        );
    }

    #[test]
    fn simd_and_engine_errors_are_send_sync_static() {
        fn assert_send_sync_static<T: Send + Sync + 'static>() {}
        assert_send_sync_static::<SimdError>();
        assert_send_sync_static::<EngineError>();
    }
}
