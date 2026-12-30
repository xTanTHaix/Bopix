//! Stable machine-readable diagnostic codes preserved across Rust, Python, and WebAssembly.

use core::fmt;

/// Unique numeric identifier for every `bopix` failure condition.
///
/// Code ranges are permanently reserved by domain:
/// - `101..=199`: Memory (`bopix-mem`)
/// - `201..=299`: Array layout, indexing, and manipulation (`bopix-array`)
/// - `301..=399`: `DType`, promotion, casting, and structured/string types (`bopix-dtype`)
/// - `401..=499`: Sub-byte / FP8 quantization (`bopix-quant`)
/// - `501..=549`: Iterator, reduction, and stencil dispatch (`bopix-iter`)
/// - `551..=599`: Verified interval and double-double arithmetic (`bopix-verified`)
/// - `601..=699`: Multi-ISA SIMD dispatch, IEEE error context, and math kernels (`bopix-simd`)
/// - `701..=1599`: Reserved for Phases 4 through 9
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[non_exhaustive]
#[repr(u16)]
pub enum ErrorCode {
    /// Checked byte-size multiplication or addition overflowed `usize`.
    MemSizeOverflow = 101,
    /// Allocation exceeds `isize::MAX` (violates `Layout` / slice invariants).
    MemExceedsIsizeMax = 102,
    /// Alignment parameter is zero or not a power of two.
    MemInvalidAlignment = 103,
    /// Underlying allocator returned null.
    MemOutOfMemory = 104,
    /// Allocation would exceed the `MemoryGovernor` byte ceiling.
    MemBudgetExceeded = 105,
    /// In-place mutation attempted while buffer is externally exported or frozen.
    MemBufferExported = 106,
    /// Atomic export counter reached maximum representable count.
    MemExportCountOverflow = 107,
    /// Requested byte slice range falls outside buffer bounds.
    MemInvalidRange = 108,
    /// Synchronization lock was poisoned by a panicked holder.
    MemLockPoisoned = 109,
    /// Offset does not satisfy required byte alignment.
    MemAlignmentMismatch = 110,

    /// Shape specification violates structural invariants.
    ArrayInvalidShape = 201,
    /// Shape and stride slice lengths differ.
    ArrayShapeStrideLenMismatch = 202,
    /// Computed strided byte span falls outside backing buffer bounds.
    ArrayOffsetOutOfBounds = 203,
    /// Shapes cannot be broadcast together under right-aligned rules.
    ArrayBroadcastMismatch = 204,
    /// Reshape element count does not match source element count.
    ArrayReshapeSizeMismatch = 205,
    /// Reshape contains multiple `-1` dimensions or `0 * x = 0` ambiguity.
    ArrayAmbiguousReshape = 206,
    /// Axis index is outside `[-ndim, ndim)`.
    ArrayInvalidAxis = 207,
    /// Axis index appears more than once in permutation or reduction.
    ArrayDuplicateAxis = 208,
    /// Element index is outside `[-dim, dim)`.
    ArrayIndexOutOfBounds = 209,
    /// Slice step must be non-zero.
    ArrayZeroSliceStep = 210,
    /// Boolean mask shape does not match indexed target prefix.
    ArrayBooleanMaskShapeMismatch = 211,
    /// Concatenated or stacked arrays have incompatible shapes.
    ArrayConcatShapeMismatch = 212,
    /// Operation requires at least one input array.
    ArrayEmptyInputList = 213,
    /// In-place mutation attempted on a read-only view.
    ArrayReadOnlyView = 214,
    /// In-place operation rejected due to potential memory aliasing.
    ArrayOverlappingInPlace = 215,
    /// Sliding window size exceeds axis extent.
    ArrayWindowTooLarge = 216,
    /// Padding width or mode parameters are invalid.
    ArrayInvalidPadWidth = 217,
    /// Split sections or indices are invalid for axis extent.
    ArrayInvalidSplit = 218,
    /// `arange` or `linspace` arguments are non-finite or zero-step.
    ArrayInvalidRangeParams = 219,
    /// Operation requires a contiguous array view.
    ArrayNonContiguousViewRequired = 220,
    /// Encoded `StringSlot` tag or arena offset/length is invalid.
    ArrayInvalidStringSlot = 221,
    /// String byte sequence is not valid UTF-8.
    ArrayInvalidUtf8 = 222,
    /// Named field does not exist in structured dtype layout.
    ArrayFieldNotFound = 223,
    /// Invalid bit order specification.
    ArrayInvalidBitOrder = 224,
    /// Operation does not support the array's dtype.
    ArrayUnsupportedDTypeForOp = 225,
    /// Strict zero-copy in-place call refused after the Layer-3 overlap solver hit its step budget.
    ArrayOverlapSolverExhausted = 226,

    /// Serialized dtype wire identifier is unrecognized.
    DTypeUnknownWireId = 301,
    /// Two dtypes have no valid common promotion under Array API / NEP 50.
    DTypeIncompatiblePromotion = 302,
    /// Requested cast exceeds allowed `CastingKind`.
    DTypeDisallowedCast = 303,
    /// Integer arithmetic or cast overflowed under `OverflowPolicy::Checked`.
    DTypeIntegerOverflow = 304,
    /// Raw byte for `Bool` dtype is neither `0x00` nor `0x01`.
    DTypeInvalidBoolByte = 305,
    /// Duplicate field name inside structured dtype definition.
    DTypeDuplicateStructField = 306,
    /// Structured dtype requires at least one field.
    DTypeEmptyStructLayout = 307,
    /// Structured dtype offset or total byte size overflowed `usize`.
    DTypeStructSizeOverflow = 308,
    /// Structured field alignment is invalid.
    DTypeInvalidStructAlignment = 309,
    /// Explicit structured field offset overlaps or exceeds record size.
    DTypeInvalidFieldOffset = 310,
    /// Scalar value cannot fit inside target dtype range.
    DTypeScalarOutOfRange = 311,
    /// Operation expects a scalar dtype rather than composite/string.
    DTypeNonScalarDType = 312,
    /// Structured dtype nesting depth exceeds safety ceiling.
    DTypeNestedStructTooDeep = 313,

    /// Quantization scheme combination is unsupported.
    QuantUnsupportedScheme = 401,
    /// Block quantization group size is zero or incompatible.
    QuantInvalidGroupSize = 402,
    /// Packed byte buffer is smaller than required element count.
    QuantPackedBufferTooSmall = 403,
    /// Scale buffer length does not match required group/channel count.
    QuantScaleBufferMismatch = 404,
    /// Zero-point buffer is missing when required or has wrong length.
    QuantZeroPointMismatch = 405,
    /// Quantization input contains `NaN` or `±Inf`.
    QuantNonFiniteInput = 406,
    /// Scale factor is non-finite or non-positive.
    QuantInvalidScaleValue = 407,
    /// Unused trailing sub-byte padding bits are non-zero.
    QuantNonZeroTailPadding = 408,
    /// Interleaved panel tile dimensions are zero or invalid.
    QuantInvalidPanelSpec = 409,
    /// Per-channel quantization axis is out of bounds.
    QuantAxisOutOfRange = 410,

    /// Iterator built with zero input operands.
    IterEmptyOperandList = 501,
    /// Empty reduction without an identity value and with `initial = None`.
    IterNoReductionIdentity = 502,
    /// Requested tile size is zero or overflows the L1 scratch ceiling.
    IterInvalidTileSize = 503,
    /// Halo radius slice length differs from array rank.
    IterStencilRadiusMismatch = 504,
    /// Invalid halo boundary mode (for example on a zero-length axis).
    IterInvalidStencilBoundary = 505,
    /// Caller demanded non-empty `reduceat` indices where none were supplied.
    IterReduceAtEmptyIndex = 506,
    /// Scatter indices or values cannot broadcast onto the indexed target.
    IterScatterShapeMismatch = 507,
    /// Explicit output buffer shape does not match the broadcasted/reduced output shape.
    IterOutputShapeMismatch = 508,
    /// Explicit output dtype is incompatible with the operation result dtype.
    IterOutputDTypeMismatch = 509,
    /// Kernel does not support the requested dtype.
    IterUnsupportedOpDType = 510,
    /// `where` mask shape does not match the iteration domain.
    IterWhereMaskShapeMismatch = 511,

    /// Interval bounds are unordered, a lone `NaN`, or identical infinities.
    VerifiedInvalidIntervalBounds = 551,
    /// Strict interval division where zero belongs to the divisor interval.
    VerifiedDivisionByZeroInterval = 552,
    /// Strict interval function called outside its real domain.
    VerifiedDomainError = 553,
    /// Strict extraction attempted on the empty interval.
    VerifiedEmptyIntervalResult = 554,
    /// `DD128::from_decimal_str` rejected malformed decimal syntax.
    VerifiedInvalidDecimalFormat = 555,
    /// Exact conversion or decimal parsing overflowed the representable range.
    VerifiedOverflow = 556,
    /// Caller demanded a finite value from `NaN` or `±Inf`.
    VerifiedNonFiniteValue = 557,
    /// Fast-math canary detected a broken IEEE rounding or EFT invariant.
    VerifiedEftInvariantViolated = 558,

    /// Floating-point exception raised under `ErrAction::Raise` policy.
    SimdIeeeException = 601,
    /// Caller requested a `SimdTier` unsupported by the current CPU or build.
    SimdUnsupportedArchTier = 602,
    /// Slice kernel invoked with mismatched `lhs` / `rhs` / `dst` lengths.
    SimdInvalidBufferLength = 603,
    /// Strict special-function call rejected an invalid domain value.
    SimdNonFiniteSpecialDomain = 604,
    /// Kernel does not support the provided element dtype.
    SimdUnsupportedDType = 605,
    /// Explicitly aligned kernel called with an unaligned slice.
    SimdAlignmentError = 606,
    /// Internal self-check detected a malformed polynomial constant table.
    SimdCoeffValidationFailed = 607,
    /// Invalid parameter passed to a batch float converter.
    SimdInvalidFloatFormatParam = 608,
}

impl ErrorCode {
    /// Returns the numeric `u16` value of this code.
    #[inline]
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Converts a numeric `u16` value back into its [`ErrorCode`], or `None` if unassigned.
    #[inline]
    #[must_use]
    pub const fn from_u16(code: u16) -> Option<Self> {
        match code {
            101 => Some(Self::MemSizeOverflow),
            102 => Some(Self::MemExceedsIsizeMax),
            103 => Some(Self::MemInvalidAlignment),
            104 => Some(Self::MemOutOfMemory),
            105 => Some(Self::MemBudgetExceeded),
            106 => Some(Self::MemBufferExported),
            107 => Some(Self::MemExportCountOverflow),
            108 => Some(Self::MemInvalidRange),
            109 => Some(Self::MemLockPoisoned),
            110 => Some(Self::MemAlignmentMismatch),

            201 => Some(Self::ArrayInvalidShape),
            202 => Some(Self::ArrayShapeStrideLenMismatch),
            203 => Some(Self::ArrayOffsetOutOfBounds),
            204 => Some(Self::ArrayBroadcastMismatch),
            205 => Some(Self::ArrayReshapeSizeMismatch),
            206 => Some(Self::ArrayAmbiguousReshape),
            207 => Some(Self::ArrayInvalidAxis),
            208 => Some(Self::ArrayDuplicateAxis),
            209 => Some(Self::ArrayIndexOutOfBounds),
            210 => Some(Self::ArrayZeroSliceStep),
            211 => Some(Self::ArrayBooleanMaskShapeMismatch),
            212 => Some(Self::ArrayConcatShapeMismatch),
            213 => Some(Self::ArrayEmptyInputList),
            214 => Some(Self::ArrayReadOnlyView),
            215 => Some(Self::ArrayOverlappingInPlace),
            216 => Some(Self::ArrayWindowTooLarge),
            217 => Some(Self::ArrayInvalidPadWidth),
            218 => Some(Self::ArrayInvalidSplit),
            219 => Some(Self::ArrayInvalidRangeParams),
            220 => Some(Self::ArrayNonContiguousViewRequired),
            221 => Some(Self::ArrayInvalidStringSlot),
            222 => Some(Self::ArrayInvalidUtf8),
            223 => Some(Self::ArrayFieldNotFound),
            224 => Some(Self::ArrayInvalidBitOrder),
            225 => Some(Self::ArrayUnsupportedDTypeForOp),
            226 => Some(Self::ArrayOverlapSolverExhausted),

            301 => Some(Self::DTypeUnknownWireId),
            302 => Some(Self::DTypeIncompatiblePromotion),
            303 => Some(Self::DTypeDisallowedCast),
            304 => Some(Self::DTypeIntegerOverflow),
            305 => Some(Self::DTypeInvalidBoolByte),
            306 => Some(Self::DTypeDuplicateStructField),
            307 => Some(Self::DTypeEmptyStructLayout),
            308 => Some(Self::DTypeStructSizeOverflow),
            309 => Some(Self::DTypeInvalidStructAlignment),
            310 => Some(Self::DTypeInvalidFieldOffset),
            311 => Some(Self::DTypeScalarOutOfRange),
            312 => Some(Self::DTypeNonScalarDType),
            313 => Some(Self::DTypeNestedStructTooDeep),

            401 => Some(Self::QuantUnsupportedScheme),
            402 => Some(Self::QuantInvalidGroupSize),
            403 => Some(Self::QuantPackedBufferTooSmall),
            404 => Some(Self::QuantScaleBufferMismatch),
            405 => Some(Self::QuantZeroPointMismatch),
            406 => Some(Self::QuantNonFiniteInput),
            407 => Some(Self::QuantInvalidScaleValue),
            408 => Some(Self::QuantNonZeroTailPadding),
            409 => Some(Self::QuantInvalidPanelSpec),
            410 => Some(Self::QuantAxisOutOfRange),

            501 => Some(Self::IterEmptyOperandList),
            502 => Some(Self::IterNoReductionIdentity),
            503 => Some(Self::IterInvalidTileSize),
            504 => Some(Self::IterStencilRadiusMismatch),
            505 => Some(Self::IterInvalidStencilBoundary),
            506 => Some(Self::IterReduceAtEmptyIndex),
            507 => Some(Self::IterScatterShapeMismatch),
            508 => Some(Self::IterOutputShapeMismatch),
            509 => Some(Self::IterOutputDTypeMismatch),
            510 => Some(Self::IterUnsupportedOpDType),
            511 => Some(Self::IterWhereMaskShapeMismatch),

            551 => Some(Self::VerifiedInvalidIntervalBounds),
            552 => Some(Self::VerifiedDivisionByZeroInterval),
            553 => Some(Self::VerifiedDomainError),
            554 => Some(Self::VerifiedEmptyIntervalResult),
            555 => Some(Self::VerifiedInvalidDecimalFormat),
            556 => Some(Self::VerifiedOverflow),
            557 => Some(Self::VerifiedNonFiniteValue),
            558 => Some(Self::VerifiedEftInvariantViolated),

            601 => Some(Self::SimdIeeeException),
            602 => Some(Self::SimdUnsupportedArchTier),
            603 => Some(Self::SimdInvalidBufferLength),
            604 => Some(Self::SimdNonFiniteSpecialDomain),
            605 => Some(Self::SimdUnsupportedDType),
            606 => Some(Self::SimdAlignmentError),
            607 => Some(Self::SimdCoeffValidationFailed),
            608 => Some(Self::SimdInvalidFloatFormatParam),

            _ => None,
        }
    }

    /// Returns the short category label used in formatted diagnostics.
    #[inline]
    #[must_use]
    pub const fn category(self) -> &'static str {
        match self.as_u16() {
            101..=199 => "MemError",
            201..=299 => "ShapeError",
            301..=399 => "DTypeError",
            401..=499 => "QuantError",
            501..=549 => "IterError",
            551..=599 => "VerifiedError",
            601..=699 => "SimdError",
            _ => "EngineError",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "E{:04}", self.as_u16())
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    const ALL_CODES: &[ErrorCode] = &[
        ErrorCode::MemSizeOverflow,
        ErrorCode::MemExceedsIsizeMax,
        ErrorCode::MemInvalidAlignment,
        ErrorCode::MemOutOfMemory,
        ErrorCode::MemBudgetExceeded,
        ErrorCode::MemBufferExported,
        ErrorCode::MemExportCountOverflow,
        ErrorCode::MemInvalidRange,
        ErrorCode::MemLockPoisoned,
        ErrorCode::MemAlignmentMismatch,
        ErrorCode::ArrayInvalidShape,
        ErrorCode::ArrayShapeStrideLenMismatch,
        ErrorCode::ArrayOffsetOutOfBounds,
        ErrorCode::ArrayBroadcastMismatch,
        ErrorCode::ArrayReshapeSizeMismatch,
        ErrorCode::ArrayAmbiguousReshape,
        ErrorCode::ArrayInvalidAxis,
        ErrorCode::ArrayDuplicateAxis,
        ErrorCode::ArrayIndexOutOfBounds,
        ErrorCode::ArrayZeroSliceStep,
        ErrorCode::ArrayBooleanMaskShapeMismatch,
        ErrorCode::ArrayConcatShapeMismatch,
        ErrorCode::ArrayEmptyInputList,
        ErrorCode::ArrayReadOnlyView,
        ErrorCode::ArrayOverlappingInPlace,
        ErrorCode::ArrayWindowTooLarge,
        ErrorCode::ArrayInvalidPadWidth,
        ErrorCode::ArrayInvalidSplit,
        ErrorCode::ArrayInvalidRangeParams,
        ErrorCode::ArrayNonContiguousViewRequired,
        ErrorCode::ArrayInvalidStringSlot,
        ErrorCode::ArrayInvalidUtf8,
        ErrorCode::ArrayFieldNotFound,
        ErrorCode::ArrayInvalidBitOrder,
        ErrorCode::ArrayUnsupportedDTypeForOp,
        ErrorCode::ArrayOverlapSolverExhausted,
        ErrorCode::DTypeUnknownWireId,
        ErrorCode::DTypeIncompatiblePromotion,
        ErrorCode::DTypeDisallowedCast,
        ErrorCode::DTypeIntegerOverflow,
        ErrorCode::DTypeInvalidBoolByte,
        ErrorCode::DTypeDuplicateStructField,
        ErrorCode::DTypeEmptyStructLayout,
        ErrorCode::DTypeStructSizeOverflow,
        ErrorCode::DTypeInvalidStructAlignment,
        ErrorCode::DTypeInvalidFieldOffset,
        ErrorCode::DTypeScalarOutOfRange,
        ErrorCode::DTypeNonScalarDType,
        ErrorCode::DTypeNestedStructTooDeep,
        ErrorCode::QuantUnsupportedScheme,
        ErrorCode::QuantInvalidGroupSize,
        ErrorCode::QuantPackedBufferTooSmall,
        ErrorCode::QuantScaleBufferMismatch,
        ErrorCode::QuantZeroPointMismatch,
        ErrorCode::QuantNonFiniteInput,
        ErrorCode::QuantInvalidScaleValue,
        ErrorCode::QuantNonZeroTailPadding,
        ErrorCode::QuantInvalidPanelSpec,
        ErrorCode::QuantAxisOutOfRange,
        ErrorCode::IterEmptyOperandList,
        ErrorCode::IterNoReductionIdentity,
        ErrorCode::IterInvalidTileSize,
        ErrorCode::IterStencilRadiusMismatch,
        ErrorCode::IterInvalidStencilBoundary,
        ErrorCode::IterReduceAtEmptyIndex,
        ErrorCode::IterScatterShapeMismatch,
        ErrorCode::IterOutputShapeMismatch,
        ErrorCode::IterOutputDTypeMismatch,
        ErrorCode::IterUnsupportedOpDType,
        ErrorCode::IterWhereMaskShapeMismatch,
        ErrorCode::VerifiedInvalidIntervalBounds,
        ErrorCode::VerifiedDivisionByZeroInterval,
        ErrorCode::VerifiedDomainError,
        ErrorCode::VerifiedEmptyIntervalResult,
        ErrorCode::VerifiedInvalidDecimalFormat,
        ErrorCode::VerifiedOverflow,
        ErrorCode::VerifiedNonFiniteValue,
        ErrorCode::VerifiedEftInvariantViolated,
        ErrorCode::SimdIeeeException,
        ErrorCode::SimdUnsupportedArchTier,
        ErrorCode::SimdInvalidBufferLength,
        ErrorCode::SimdNonFiniteSpecialDomain,
        ErrorCode::SimdUnsupportedDType,
        ErrorCode::SimdAlignmentError,
        ErrorCode::SimdCoeffValidationFailed,
        ErrorCode::SimdInvalidFloatFormatParam,
    ];

    #[test]
    fn all_error_codes_unique_bijective_and_formatted() {
        assert_eq!(ALL_CODES.len(), 86);
        for (i, &code) in ALL_CODES.iter().enumerate() {
            assert_eq!(ErrorCode::from_u16(code.as_u16()), Some(code));
            for &other in &ALL_CODES[(i + 1)..] {
                assert_ne!(code.as_u16(), other.as_u16());
            }
        }
        for unknown in [
            0, 100, 111, 200, 227, 300, 314, 400, 411, 500, 512, 550, 559, 600, 609, 699, 700, 9999,
        ] {
            assert_eq!(ErrorCode::from_u16(unknown), None);
        }
        for raw in 0..=1000_u16 {
            let found = ErrorCode::from_u16(raw);
            let expected = ALL_CODES.iter().copied().find(|c| c.as_u16() == raw);
            assert_eq!(found, expected);
        }
        assert_eq!(ErrorCode::ArrayBroadcastMismatch.to_string(), "E0204");
        assert_eq!(ErrorCode::ArrayOverlapSolverExhausted.to_string(), "E0226");
        assert_eq!(ErrorCode::IterEmptyOperandList.to_string(), "E0501");
        assert_eq!(ErrorCode::IterWhereMaskShapeMismatch.to_string(), "E0511");
        assert_eq!(
            ErrorCode::VerifiedInvalidIntervalBounds.to_string(),
            "E0551"
        );
        assert_eq!(ErrorCode::VerifiedEftInvariantViolated.to_string(), "E0558");
        assert_eq!(ErrorCode::SimdIeeeException.to_string(), "E0601");
        assert_eq!(ErrorCode::SimdInvalidFloatFormatParam.to_string(), "E0608");
        assert_eq!(ErrorCode::MemBudgetExceeded.category(), "MemError");
        assert_eq!(ErrorCode::DTypeInvalidBoolByte.category(), "DTypeError");
        assert_eq!(ErrorCode::QuantNonFiniteInput.category(), "QuantError");
        assert_eq!(ErrorCode::SimdUnsupportedDType.category(), "SimdError");
        assert_eq!(ErrorCode::SimdAlignmentError.category(), "SimdError");
    }
}
