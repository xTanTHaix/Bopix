# `bopix-error`

Zero-dependency `#![no_std]` crate (with `extern crate alloc`) providing stable machine-readable diagnostic codes, domain error enumerations, a unified `EngineError` wrapper, and compiler-grade ASCII diagnostic renderers for `bopix`.

## Crate Contract

- **Attributes:** `#![no_std]` and `#![forbid(unsafe_code)]` in [lib.rs](../../../crates/bopix-error/src/lib.rs).
- **Dependencies:** None beyond `core` and `alloc` (declared in [Cargo.toml](../../../crates/bopix-error/Cargo.toml)).
- **Feature flags:** `default = []`, `std = []` (an empty feature kept strictly for downstream feature-unification compatibility; runtime behavior is identical with and without `std`).
- **Wire stability:** Every variant of `ErrorCode` carries an explicit `#[repr(u16)]` numeric discriminant preserved across Rust, Python, and WebAssembly boundaries. All public enums (`ErrorCode` and the domain error types) are marked `#[non_exhaustive]`.
- **Error chaining:** Domain enums implement `core::error::Error` and expose `source()` chains when wrapping lower-layer errors (`MemError`, `DTypeError`, `QuantError`, `ArrayError`, `VerifiedError`, `IterError`). Every domain error renders with the prefix `bopix::<Category> [E<XXXX>]: ...` (except `ArrayError::BroadcastMismatch`, which delegates to `format_broadcast_mismatch`).

## Module Dependency & Dataflow

```mermaid
flowchart LR
    lib["lib.rs (public re-exports)"]
    codes["codes.rs (ErrorCode)"]
    diag["diagnostic.rs (format_broadcast_mismatch)"]
    types["types.rs (domain enums and EngineError)"]

    lib --> codes
    lib --> diag
    lib --> types
    diag --> codes
    diag --> types
    types --> codes
    types --> diag
```

`types.rs` wraps `BroadcastMismatch` (boxed inside `ArrayError::BroadcastMismatch`) and delegates its `Display` output to `format_broadcast_mismatch` in `diagnostic.rs`, while `diagnostic.rs` reads `BroadcastMismatch` fields and `ErrorCode::ArrayBroadcastMismatch`.

## Error Code Ranges

| Range | Domain Enum | Category Label | Assigned Count |
| --- | --- | --- | --- |
| `101..=110` (reserved `101..=199`) | `MemError` | `MemError` | 10 |
| `201..=226` (reserved `201..=299`) | `ArrayError` | `ShapeError` | 26 |
| `301..=313` (reserved `301..=399`) | `DTypeError` | `DTypeError` | 13 |
| `401..=410` (reserved `401..=499`) | `QuantError` | `QuantError` | 10 |
| `501..=511` (reserved `501..=549`) | `IterError` | `IterError` | 11 |
| `551..=558` (reserved `551..=599`) | `VerifiedError` | `VerifiedError` | 8 |
| `601..=608` (reserved `601..=699`) | `SimdError` | `SimdError` | 8 |
| `701..=1599` | Reserved | `EngineError` (fallback) | 0 |

Total assigned discriminants: 86 (`ErrorCode::from_u16` is bijective across these 86 values and returns `None` for every unassigned `u16`).

## Files

| Page | Source | Role |
| --- | --- | --- |
| [lib.md](./lib.md) | [lib.rs](../../../crates/bopix-error/src/lib.rs) | Crate root, `#![no_std]` / `#![forbid(unsafe_code)]`, public re-exports |
| [codes.md](./codes.md) | [codes.rs](../../../crates/bopix-error/src/codes.rs) | `ErrorCode` `#[repr(u16)]` enum, `as_u16`, `from_u16`, `category`, `Display` |
| [diagnostic.md](./diagnostic.md) | [diagnostic.rs](../../../crates/bopix-error/src/diagnostic.rs) | `format_broadcast_mismatch` right-aligned ASCII caret diagram renderer |
| [types.md](./types.md) | [types.rs](../../../crates/bopix-error/src/types.rs) | Domain error enums, `BroadcastMismatch`, `EngineError`, `From` & `Error` impls |

## Downstream Consumers

- [`bopix-mem`](../bopix-mem/README.md) consumes `MemError` (and `ErrorCode` in tests).
- [`bopix-simd`](../bopix-simd/README.md) consumes `SimdError`, `ArrayError`, and `IterError`.
