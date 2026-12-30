---
title: "crates/bopix-error/src/lib.rs"
crate: bopix-error
source: crates/bopix-error/src/lib.rs
source_sha256: acc3e92cda8b
status: active
phase: P1
last_updated: 2026-12-31
---

> **Lead Paragraph:** Crate root for `bopix-error`, enforcing `#![no_std]` and `#![forbid(unsafe_code)]` while linking `alloc` to support heap-backed diagnostic payloads. It declares the three private submodules and re-exports the crate's complete public API surface without adding runtime logic.

## Inputs & Outputs

Re-exported public symbols:

- From [codes.md](./codes.md): `ErrorCode`
- From [diagnostic.md](./diagnostic.md): `format_broadcast_mismatch`
- From [types.md](./types.md): `ArrayError`, `BroadcastMismatch`, `DTypeError`, `EngineError`, `IterError`, `MemError`, `QuantError`, `SimdError`, `VerifiedError`

No public functions, traits, or types are defined directly in `lib.rs`.

## Algorithm & Dataflow

`lib.rs` performs compile-time module assembly and flat re-exporting only (O(1) zero runtime overhead).

```mermaid
flowchart LR
    root["bopix_error (lib.rs)"]
    codes["mod codes"]
    diag["mod diagnostic"]
    types["mod types"]
    pub_api["Public API: ErrorCode, format_broadcast_mismatch, 8 error enums, BroadcastMismatch"]

    root --> codes
    root --> diag
    root --> types
    codes --> pub_api
    diag --> pub_api
    types --> pub_api
```

## Invariants & Edge Cases

- `#![no_std]` with `extern crate alloc`: compiles without `std`. The crate's empty `std` feature exists purely for downstream Cargo feature unification; behavior is identical regardless of whether `std` is enabled.
- `#![forbid(unsafe_code)]`: prohibits `unsafe` anywhere in `bopix-error`, including tests and submodules (cannot be overridden with `#[allow(unsafe_code)]`).
- `#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]`: restricts test-only unwrap/expect/panic allowances strictly to `#[cfg(test)]` builds while keeping production code clean under workspace Clippy lints.
- All submodules (`codes`, `diagnostic`, `types`) are private, so downstream crates interact exclusively through the flat re-exports.

## Connections

- Source: [lib.rs](../../../crates/bopix-error/src/lib.rs)
- Calls / uses: [codes.md](./codes.md), [diagnostic.md](./diagnostic.md), [types.md](./types.md)
- Used by: Crate overview [README.md](./README.md) and downstream crates including [`bopix-mem`](../bopix-mem/README.md) and [`bopix-simd`](../bopix-simd/README.md)
