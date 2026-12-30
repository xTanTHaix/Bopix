---
title: "crates/bopix-error/src/codes.rs"
crate: bopix-error
source: crates/bopix-error/src/codes.rs
source_sha256: 06fc203105c2
status: active
phase: P1
last_updated: 2026-12-31
---

> **Lead Paragraph:** Defines `pub enum ErrorCode`, the permanent `#[repr(u16)]` machine-readable diagnostic registry shared across Rust, Python, and WebAssembly boundaries. Every failure condition in `bopix` maps to a unique numeric code partitioned by domain range, with `const` bidirectional conversion and formatted `E{:04}` rendering.

## Inputs & Outputs

- `pub enum ErrorCode` (`#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]`, `#[non_exhaustive]`, `#[repr(u16)]`) with 86 assigned variants across seven active domain ranges:
  - **Memory (`101..=199`, 10 variants):** `MemSizeOverflow = 101`, `MemExceedsIsizeMax = 102`, `MemInvalidAlignment = 103`, `MemOutOfMemory = 104`, `MemBudgetExceeded = 105`, `MemBufferExported = 106`, `MemExportCountOverflow = 107`, `MemInvalidRange = 108`, `MemLockPoisoned = 109`, `MemAlignmentMismatch = 110`.
  - **Array (`201..=299`, 26 variants):** `ArrayInvalidShape = 201`, `ArrayShapeStrideLenMismatch = 202`, `ArrayOffsetOutOfBounds = 203`, `ArrayBroadcastMismatch = 204`, `ArrayReshapeSizeMismatch = 205`, `ArrayAmbiguousReshape = 206`, `ArrayInvalidAxis = 207`, `ArrayDuplicateAxis = 208`, `ArrayIndexOutOfBounds = 209`, `ArrayZeroSliceStep = 210`, `ArrayBooleanMaskShapeMismatch = 211`, `ArrayConcatShapeMismatch = 212`, `ArrayEmptyInputList = 213`, `ArrayReadOnlyView = 214`, `ArrayOverlappingInPlace = 215`, `ArrayWindowTooLarge = 216`, `ArrayInvalidPadWidth = 217`, `ArrayInvalidSplit = 218`, `ArrayInvalidRangeParams = 219`, `ArrayNonContiguousViewRequired = 220`, `ArrayInvalidStringSlot = 221`, `ArrayInvalidUtf8 = 222`, `ArrayFieldNotFound = 223`, `ArrayInvalidBitOrder = 224`, `ArrayUnsupportedDTypeForOp = 225`, `ArrayOverlapSolverExhausted = 226`.
  - **DType (`301..=399`, 13 variants):** `DTypeUnknownWireId = 301`, `DTypeIncompatiblePromotion = 302`, `DTypeDisallowedCast = 303`, `DTypeIntegerOverflow = 304`, `DTypeInvalidBoolByte = 305`, `DTypeDuplicateStructField = 306`, `DTypeEmptyStructLayout = 307`, `DTypeStructSizeOverflow = 308`, `DTypeInvalidStructAlignment = 309`, `DTypeInvalidFieldOffset = 310`, `DTypeScalarOutOfRange = 311`, `DTypeNonScalarDType = 312`, `DTypeNestedStructTooDeep = 313`.
  - **Quant (`401..=499`, 10 variants):** `QuantUnsupportedScheme = 401`, `QuantInvalidGroupSize = 402`, `QuantPackedBufferTooSmall = 403`, `QuantScaleBufferMismatch = 404`, `QuantZeroPointMismatch = 405`, `QuantNonFiniteInput = 406`, `QuantInvalidScaleValue = 407`, `QuantNonZeroTailPadding = 408`, `QuantInvalidPanelSpec = 409`, `QuantAxisOutOfRange = 410`.
  - **Iter (`501..=549`, 11 variants):** `IterEmptyOperandList = 501`, `IterNoReductionIdentity = 502`, `IterInvalidTileSize = 503`, `IterStencilRadiusMismatch = 504`, `IterInvalidStencilBoundary = 505`, `IterReduceAtEmptyIndex = 506`, `IterScatterShapeMismatch = 507`, `IterOutputShapeMismatch = 508`, `IterOutputDTypeMismatch = 509`, `IterUnsupportedOpDType = 510`, `IterWhereMaskShapeMismatch = 511`.
  - **Verified (`551..=599`, 8 variants):** `VerifiedInvalidIntervalBounds = 551`, `VerifiedDivisionByZeroInterval = 552`, `VerifiedDomainError = 553`, `VerifiedEmptyIntervalResult = 554`, `VerifiedInvalidDecimalFormat = 555`, `VerifiedOverflow = 556`, `VerifiedNonFiniteValue = 557`, `VerifiedEftInvariantViolated = 558`.
  - **Simd (`601..=699`, 8 variants):** `SimdIeeeException = 601`, `SimdUnsupportedArchTier = 602`, `SimdInvalidBufferLength = 603`, `SimdNonFiniteSpecialDomain = 604`, `SimdUnsupportedDType = 605`, `SimdAlignmentError = 606`, `SimdCoeffValidationFailed = 607`, `SimdInvalidFloatFormatParam = 608`.
  - Range `701..=1599` is reserved for future phases (note: the rustdoc header comment on `ErrorCode` in `codes.rs` still mentions `601..=1599` as reserved, though `601..=608` are assigned and `category()` maps `601..=699 => "SimdError"`).
- `pub const fn as_u16(self) -> u16`: casts the enum discriminant to `u16`.
- `pub const fn from_u16(code: u16) -> Option<Self>`: exhaustive match returning `Some(variant)` for the 86 assigned numbers and `None` otherwise.
- `pub const fn category(self) -> &'static str`: maps numeric ranges to `"MemError"` (`101..=199`), `"ShapeError"` (`201..=299`), `"DTypeError"` (`301..=399`), `"QuantError"` (`401..=499`), `"IterError"` (`501..=549`), `"VerifiedError"` (`551..=599`), `"SimdError"` (`601..=699`), and fallback `"EngineError"`.
- `impl core::fmt::Display for ErrorCode`: formats as zero-padded four-digit code `E{:04}` (for example, `E0204`).

## Algorithm & Dataflow

- `ErrorCode::as_u16` is a zero-cost `self as u16` cast.
- `ErrorCode::from_u16` and `ErrorCode::category` are `const fn` pure matches over `u16` discriminants/ranges, enabling compile-time evaluation and branch/jump-table lowering.
- **Complexity & Layout:** O(1) time and O(1) stack space for every method; `size_of::<ErrorCode>() == 2` (`#[repr(u16)]`), `Copy`, and zero heap allocation.

## Invariants & Edge Cases

- `#![no_std]` compatible (imports only `core::fmt`; tests additionally import `alloc::string::ToString`).
- **Bijectivity:** Unit test `all_error_codes_unique_bijective_and_formatted` verifies all 86 variants have pairwise distinct `u16` values, round-trip through `from_u16(code.as_u16()) == Some(code)`, and return `None` for every unassigned value in `0..=1000` plus boundary probes such as `600`, `609`, `699`, `700`, and `9999`. It also verifies `SimdIeeeException` formats as `"E0601"`, `SimdInvalidFloatFormatParam` as `"E0608"`, and `SimdUnsupportedDType` / `SimdAlignmentError` report category `"SimdError"`.
- **Category naming note:** Array codes (`201..=299`) intentionally report category `"ShapeError"` (matching `format_broadcast_mismatch` in [diagnostic.md](./diagnostic.md)), not `"ArrayError"`.
- **`#[non_exhaustive]`:** Downstream callers cannot exhaustively match `ErrorCode` without a wildcard arm, preserving additive code-range expansion.
- **No `unsafe`:** Inherits `#![forbid(unsafe_code)]` from [lib.md](./lib.md).

## Connections

- Source: [codes.rs](../../../crates/bopix-error/src/codes.rs)
- Calls / uses: `core::fmt` only (no intra-crate dependencies)
- Used by: [lib.md](./lib.md), [diagnostic.md](./diagnostic.md), [types.md](./types.md), and unit tests in [export_guard.md](../bopix-mem/export_guard.md)
