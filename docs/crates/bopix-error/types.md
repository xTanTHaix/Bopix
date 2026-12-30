---
title: "crates/bopix-error/src/types.rs"
crate: bopix-error
source: crates/bopix-error/src/types.rs
source_sha256: 2966a36b7a3c
status: active
phase: P1
last_updated: 2026-12-31
---

> **Lead Paragraph:** Defines the seven domain-specific error enumerations (`MemError`, `DTypeError`, `QuantError`, `ArrayError`, `VerifiedError`, `IterError`, `SimdError`), the `BroadcastMismatch` payload struct, and the unified top-level `EngineError` wrapper. Every enum derives `Clone, Eq, PartialEq, Debug`, is marked `#[non_exhaustive]`, exposes `const fn code(&self) -> ErrorCode`, and implements `Display` plus `core::error::Error` with explicit `source()` chaining.

## Inputs & Outputs

All domain error enums live in this file and share the contract `pub const fn code(&self) -> ErrorCode`, `impl fmt::Display`, and `impl core::error::Error`. Private helper `write_diag(f, code, args)` formats lines as `bopix::<code.category()> [<code>]: <args>`.

### `MemError` (codes `101..=110`, no wrapped children)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `SizeOverflow` | `count: usize`, `item_size: usize` | `MemSizeOverflow` (`101`) |
| `ExceedsIsizeMax` | `requested: usize`, `max: usize` | `MemExceedsIsizeMax` (`102`) |
| `InvalidAlignment` | `align: usize` | `MemInvalidAlignment` (`103`) |
| `OutOfMemory` | `requested: usize` | `MemOutOfMemory` (`104`) |
| `BudgetExceeded` | `requested: usize`, `used: usize`, `limit: usize` | `MemBudgetExceeded` (`105`) |
| `BufferExported` | `export_count: usize`, `operation: &'static str` | `MemBufferExported` (`106`) |
| `ExportCountOverflow` | unit | `MemExportCountOverflow` (`107`) |
| `InvalidRange` | `offset: usize`, `len: usize`, `capacity: usize` | `MemInvalidRange` (`108`) |
| `LockPoisoned` | unit | `MemLockPoisoned` (`109`) |
| `AlignmentMismatch` | `offset: usize`, `required: usize` | `MemAlignmentMismatch` (`110`) |

In `Display`, `MemError::BufferExported` distinguishes `export_count > 0` (active export count message) from `export_count == 0` (frozen read-only or shared `strong_count > 1` message).

### `DTypeError` (codes `301..=313`, no wrapped children)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `UnknownWireId` | `wire_id: u16` | `DTypeUnknownWireId` (`301`) |
| `IncompatiblePromotion` | `lhs: &'static str`, `rhs: &'static str` | `DTypeIncompatiblePromotion` (`302`) |
| `DisallowedCast` | `from: String`, `to: String`, `required: &'static str`, `allowed: &'static str` | `DTypeDisallowedCast` (`303`) |
| `IntegerOverflow` | `op: &'static str`, `dtype: &'static str` | `DTypeIntegerOverflow` (`304`) |
| `InvalidBoolByte` | `byte: u8` | `DTypeInvalidBoolByte` (`305`) |
| `DuplicateStructField` | `name: String` | `DTypeDuplicateStructField` (`306`) |
| `EmptyStructLayout` | unit | `DTypeEmptyStructLayout` (`307`) |
| `StructSizeOverflow` | unit | `DTypeStructSizeOverflow` (`308`) |
| `InvalidStructAlignment` | `field: String`, `align: usize` | `DTypeInvalidStructAlignment` (`309`) |
| `InvalidFieldOffset` | `field: String`, `offset: usize`, `size: usize`, `total: usize` | `DTypeInvalidFieldOffset` (`310`) |
| `ScalarOutOfRange` | `scalar: String`, `target: &'static str` | `DTypeScalarOutOfRange` (`311`) |
| `NonScalarDType` | `dtype: String` | `DTypeNonScalarDType` (`312`) |
| `NestedStructTooDeep` | `depth: usize`, `max_depth: usize` | `DTypeNestedStructTooDeep` (`313`) |

### `QuantError` (codes `401..=410`, wraps `MemError`, `DTypeError`)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `UnsupportedScheme` | `reason: &'static str` | `QuantUnsupportedScheme` (`401`) |
| `InvalidGroupSize` | `group_size: usize`, `reason: &'static str` | `QuantInvalidGroupSize` (`402`) |
| `PackedBufferTooSmall` | `expected: usize`, `actual: usize` | `QuantPackedBufferTooSmall` (`403`) |
| `InputLengthMismatch` | `expected: usize`, `actual: usize` | `QuantPackedBufferTooSmall` (`403`) |
| `ScaleBufferMismatch` | `expected: usize`, `actual: usize` | `QuantScaleBufferMismatch` (`404`) |
| `ZeroPointMismatch` | `expected: usize`, `actual: usize` | `QuantZeroPointMismatch` (`405`) |
| `NonFiniteInput` | `element_index: usize` | `QuantNonFiniteInput` (`406`) |
| `InvalidScaleValue` | `group_index: usize` | `QuantInvalidScaleValue` (`407`) |
| `NonZeroTailPadding` | `byte_index: usize`, `byte_value: u8` | `QuantNonZeroTailPadding` (`408`) |
| `InvalidPanelSpec` | `reason: &'static str` | `QuantInvalidPanelSpec` (`409`) |
| `AxisOutOfRange` | `axis: isize`, `ndim: usize` | `QuantAxisOutOfRange` (`410`) |
| `Mem(MemError)` | wrapped | delegates to inner `code()` |
| `DType(DTypeError)` | wrapped | delegates to inner `code()` |

Note that both `QuantError::PackedBufferTooSmall` and `QuantError::InputLengthMismatch` share `ErrorCode::QuantPackedBufferTooSmall` (`403`), while their `Display` strings distinguish bytes from element counts.

### `BroadcastMismatch` (struct)

Public fields: `op: &'static str`, `lhs_shape: Vec<usize>`, `rhs_shape: Vec<usize>`, `mismatch_axis: usize`, `lhs_dim: usize`, `rhs_dim: usize`, `hint: &'static str`. Derives `Clone, Eq, PartialEq, Debug`.

### `ArrayError` (codes `201..=226`, wraps `MemError`, `DTypeError`, `QuantError`)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `InvalidShape` | `reason: &'static str` | `ArrayInvalidShape` (`201`) |
| `ShapeStrideLenMismatch` | `shape_len: usize`, `stride_len: usize` | `ArrayShapeStrideLenMismatch` (`202`) |
| `OffsetOutOfBounds` | `min_byte: i128`, `max_byte: i128`, `capacity: usize` | `ArrayOffsetOutOfBounds` (`203`) |
| `BroadcastMismatch(Box<BroadcastMismatch>)` | boxed payload | `ArrayBroadcastMismatch` (`204`) |
| `ReshapeSizeMismatch` | `from_shape: Vec<usize>`, `to_shape: Vec<isize>`, `from_numel: usize` | `ArrayReshapeSizeMismatch` (`205`) |
| `AmbiguousReshape` | `reason: &'static str` | `ArrayAmbiguousReshape` (`206`) |
| `InvalidAxis` | `axis: isize`, `ndim: usize` | `ArrayInvalidAxis` (`207`) |
| `DuplicateAxis` | `axis: usize`, `ndim: usize` | `ArrayDuplicateAxis` (`208`) |
| `IndexOutOfBounds` | `axis: usize`, `index: isize`, `dim: usize` | `ArrayIndexOutOfBounds` (`209`) |
| `ZeroSliceStep` | `axis: usize` | `ArrayZeroSliceStep` (`210`) |
| `BooleanMaskShapeMismatch` | `mask_shape: Vec<usize>`, `target_prefix: Vec<usize>` | `ArrayBooleanMaskShapeMismatch` (`211`) |
| `ConcatShapeMismatch` | `axis: usize`, `lhs_shape: Vec<usize>`, `rhs_shape: Vec<usize>`, `mismatch_axis: usize` | `ArrayConcatShapeMismatch` (`212`) |
| `EmptyInputList` | `op: &'static str` | `ArrayEmptyInputList` (`213`) |
| `ReadOnlyView` | `operation: &'static str` | `ArrayReadOnlyView` (`214`) |
| `OverlappingInPlace` | `operation: &'static str` | `ArrayOverlappingInPlace` (`215`) |
| `WindowTooLarge` | `axis: usize`, `window: usize`, `dim: usize` | `ArrayWindowTooLarge` (`216`) |
| `InvalidPadWidth` | `axis: usize`, `reason: &'static str` | `ArrayInvalidPadWidth` (`217`) |
| `InvalidSplit` | `axis: usize`, `dim: usize`, `reason: &'static str` | `ArrayInvalidSplit` (`218`) |
| `InvalidRangeParams` | `reason: &'static str` | `ArrayInvalidRangeParams` (`219`) |
| `NonContiguousViewRequired` | `op: &'static str` | `ArrayNonContiguousViewRequired` (`220`) |
| `InvalidStringSlot` | `element_index: usize`, `offset: u64`, `len: u64`, `arena_len: usize` | `ArrayInvalidStringSlot` (`221`) |
| `InvalidUtf8` | `element_index: usize` | `ArrayInvalidUtf8` (`222`) |
| `FieldNotFound` | `name: String` | `ArrayFieldNotFound` (`223`) |
| `InvalidBitOrder` | unit | `ArrayInvalidBitOrder` (`224`) |
| `UnsupportedDTypeForOp` | `op: &'static str`, `dtype: String` | `ArrayUnsupportedDTypeForOp` (`225`) |
| `OverlapSolverExhausted` | `operation: &'static str`, `max_nodes: usize` | `ArrayOverlapSolverExhausted` (`226`) |
| `Mem(MemError)` | wrapped | delegates to inner `code()` |
| `DType(DTypeError)` | wrapped | delegates to inner `code()` |
| `Quant(QuantError)` | wrapped | delegates to inner `code()` |

### `VerifiedError` (codes `551..=558`, no wrapped children)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `InvalidIntervalBounds` | `lo_bits: u64`, `hi_bits: u64` | `VerifiedInvalidIntervalBounds` (`551`) |
| `DivisionByZeroInterval` | unit | `VerifiedDivisionByZeroInterval` (`552`) |
| `DomainError` | `op: &'static str` | `VerifiedDomainError` (`553`) |
| `EmptyIntervalResult` | `op: &'static str` | `VerifiedEmptyIntervalResult` (`554`) |
| `InvalidDecimalFormat` | `reason: &'static str` | `VerifiedInvalidDecimalFormat` (`555`) |
| `Overflow` | unit | `VerifiedOverflow` (`556`) |
| `NonFiniteValue` | `op: &'static str` | `VerifiedNonFiniteValue` (`557`) |
| `EftInvariantViolated` | `check: &'static str` | `VerifiedEftInvariantViolated` (`558`) |

### `IterError` (codes `501..=511`, wraps `MemError`, `DTypeError`, `ArrayError`, `VerifiedError`)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `EmptyOperandList` | `op: &'static str` | `IterEmptyOperandList` (`501`) |
| `NoReductionIdentity` | `op: &'static str`, `dtype: String` | `IterNoReductionIdentity` (`502`) |
| `InvalidTileSize` | `tile_elems: usize` | `IterInvalidTileSize` (`503`) |
| `StencilRadiusMismatch` | `ndim: usize`, `radii_len: usize` | `IterStencilRadiusMismatch` (`504`) |
| `InvalidStencilBoundary` | `axis: usize`, `reason: &'static str` | `IterInvalidStencilBoundary` (`505`) |
| `ReduceAtEmptyIndex` | unit | `IterReduceAtEmptyIndex` (`506`) |
| `ScatterShapeMismatch` | `op: &'static str`, `reason: &'static str` | `IterScatterShapeMismatch` (`507`) |
| `OutputShapeMismatch` | `expected: Vec<usize>`, `actual: Vec<usize>` | `IterOutputShapeMismatch` (`508`) |
| `OutputDTypeMismatch` | `expected: String`, `actual: String` | `IterOutputDTypeMismatch` (`509`) |
| `UnsupportedOpDType` | `op: &'static str`, `dtype: String` | `IterUnsupportedOpDType` (`510`) |
| `WhereMaskShapeMismatch` | `mask_shape: Vec<usize>`, `expected_shape: Vec<usize>` | `IterWhereMaskShapeMismatch` (`511`) |
| `Mem(MemError)` | wrapped | delegates to inner `code()` |
| `DType(DTypeError)` | wrapped | delegates to inner `code()` |
| `Array(ArrayError)` | wrapped | delegates to inner `code()` |
| `Verified(VerifiedError)` | wrapped | delegates to inner `code()` |

### `SimdError` (codes `601..=608`, wraps `MemError`, `DTypeError`, `ArrayError`, `IterError`)

| Variant | Fields | `ErrorCode` |
| --- | --- | --- |
| `IeeeException` | `op: &'static str`, `flags: u8` | `SimdIeeeException` (`601`) |
| `UnsupportedArchTier` | `requested: &'static str` | `SimdUnsupportedArchTier` (`602`) |
| `InvalidBufferLength` | `op: &'static str`, `expected: usize`, `actual: usize` | `SimdInvalidBufferLength` (`603`) |
| `NonFiniteSpecialDomain` | `op: &'static str` | `SimdNonFiniteSpecialDomain` (`604`) |
| `UnsupportedDType` | `op: &'static str`, `dtype: String` | `SimdUnsupportedDType` (`605`) |
| `AlignmentError` | `required: usize`, `actual_offset: usize` | `SimdAlignmentError` (`606`) |
| `CoeffValidationFailed` | `table: &'static str` | `SimdCoeffValidationFailed` (`607`) |
| `InvalidFloatFormatParam` | `reason: &'static str` | `SimdInvalidFloatFormatParam` (`608`) |
| `Mem(MemError)` | wrapped | delegates to inner `code()` |
| `DType(DTypeError)` | wrapped | delegates to inner `code()` |
| `Array(ArrayError)` | wrapped | delegates to inner `code()` |
| `Iter(IterError)` | wrapped | delegates to inner `code()` |

Implements `From<T>` for `MemError`, `DTypeError`, `ArrayError`, and `IterError`. In `Display`, domain variants format via `write_diag` as `bopix::SimdError [E06XX]: ...` (with `IeeeException` rendering `flags` as `0x{flags:02X}`), while wrapped variants delegate directly to the inner error's `Display`. `Error::source()` returns `Some(err)` for the four wrapped variants and `None` for the eight domain variants.

### `EngineError` (top-level wrapper)

Variants: `Mem(MemError)`, `DType(DTypeError)`, `Quant(QuantError)`, `Array(ArrayError)`, `Iter(IterError)`, `Verified(VerifiedError)`, `Simd(SimdError)`. Implements `From<T>` for all seven domain enums, delegates `code()`, `Display`, and `Error::source()` directly to the wrapped variant.

## Algorithm & Dataflow

Error wrapping forms an acyclic hierarchy terminating in leaf errors (`MemError`, `DTypeError`, `VerifiedError`). `From<Inner>` conversions allow `?` propagation across crate layers without losing the original `ErrorCode` or formatted message.

```mermaid
flowchart LR
    mem["MemError (leaf)"]
    dtype["DTypeError (leaf)"]
    verified["VerifiedError (leaf)"]
    quant["QuantError"]
    array["ArrayError"]
    iter["IterError"]
    simd["SimdError"]
    engine["EngineError"]

    mem --> quant
    dtype --> quant
    mem --> array
    dtype --> array
    quant --> array
    mem --> iter
    dtype --> iter
    array --> iter
    verified --> iter
    mem --> simd
    dtype --> simd
    array --> simd
    iter --> simd
    mem --> engine
    dtype --> engine
    quant --> engine
    array --> engine
    iter --> engine
    verified --> engine
    simd --> engine
```

- **Complexity & Layout:** `code()`, `From`, and `source()` are O(1) match/tag operations. `ArrayError::BroadcastMismatch` boxes its payload (`Box<BroadcastMismatch>`) so `BroadcastMismatch`'s two `Vec<usize>` fields and metadata do not bloat every `Result<T, ArrayError>` on the stack.
- Wrapped variants delegate `Display` directly to the inner error rather than adding a second `bopix::... [E....]:` prefix.

## Invariants & Edge Cases

- `#![no_std]` compatible (imports `alloc::{boxed::Box, string::String, vec::Vec}`, `core::{error::Error, fmt}`). Uses `core::error::Error` directly (available without `std`).
- **`#[non_exhaustive]`:** All eight error enums forbid exhaustive downstream matching without a wildcard arm.
- **Formatting invariants:** `DTypeError::InvalidBoolByte` formats bytes as `0x{byte:02X}`; `SimdError::IeeeException` formats `flags` as `0x{flags:02X}`; `VerifiedError::InvalidIntervalBounds` formats IEEE 754 bit patterns as `0x{lo_bits:016X}` / `0x{hi_bits:016X}` (avoiding lossy float formatting for NaN payloads). `ArrayError::OffsetOutOfBounds` uses `i128` bounds so negative strides and large capacities cannot overflow during diagnostic reporting.
- **Source chain integrity:** Deep nesting such as `EngineError -> IterError -> ArrayError -> QuantError -> MemError` and `EngineError -> SimdError -> ArrayError` preserves every intermediate node through `core::error::Error::source()` down to the leaf error whose `source()` returns `None`. Unit tests also assert `SimdError` and `EngineError` implement `Send + Sync + 'static`.
- **No `unsafe`:** Inherits `#![forbid(unsafe_code)]` from [lib.md](./lib.md).

## Connections

- Source: [types.rs](../../../crates/bopix-error/src/types.rs)
- Calls / uses: [codes.md](./codes.md) (`ErrorCode`), [diagnostic.md](./diagnostic.md) (`format_broadcast_mismatch`)
- Used by: [lib.md](./lib.md), [diagnostic.md](./diagnostic.md) (`BroadcastMismatch`), `bopix-mem` ([aligned_alloc.md](../bopix-mem/aligned_alloc.md), [export_guard.md](../bopix-mem/export_guard.md), [governor.md](../bopix-mem/governor.md), [pool.md](../bopix-mem/pool.md), [raw_buffer.md](../bopix-mem/raw_buffer.md), [shared_buffer.md](../bopix-mem/shared_buffer.md), [sync.md](../bopix-mem/sync.md)), and [`bopix-simd`](../bopix-simd/README.md)
