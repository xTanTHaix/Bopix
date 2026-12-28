---
title: "crates/bopix-mem/src/lib.rs"
crate: bopix-mem
source: crates/bopix-mem/src/lib.rs
source_sha256: 5e043cde2471
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Crate root for `bopix-mem`, establishing `#![no_std]` and `#![deny(unsafe_code)]` while linking `alloc` (and `std` only when `feature = "std"` is enabled). It declares all seven internal modules and exports the flat public memory-management API without re-exporting internal synchronization primitives.

## Inputs & Outputs

Public re-exports:

- From [aligned_alloc.md](./aligned_alloc.md): `BUFFER_ALIGN`, `MAX_ALLOC_BYTES`, `align_up_64`, `dangling_aligned_ptr`
- From [export_guard.md](./export_guard.md): `AtomicExportState`, `ExportStateSnapshot`
- From [governor.md](./governor.md): `EvictionPolicy`, `MemoryGovernor`, `MemoryStats`, `ReservationGuard`
- From [pool.md](./pool.md): `DEFAULT_MAX_POOL_BYTES`, `NUM_BINS`, `PoolConfig`, `PoolCore`, `PoolStats`, `size_to_bin`
- From [raw_buffer.md](./raw_buffer.md): `BufferBacking`, `ExternalBufferOwner`, `RawBuffer`
- From [shared_buffer.md](./shared_buffer.md): `ExportLease`, `ReadLease`, `SharedBuffer`, `WriteLease`

`sync` ([sync.md](./sync.md)) is declared privately and exports no symbols outside the crate.

## Algorithm & Dataflow

Compile-time module assembly and flat re-exporting only (zero runtime overhead).

```mermaid
flowchart LR
    root["bopix_mem (lib.rs)"]
    aligned["aligned_alloc"]
    guard["export_guard"]
    gov["governor"]
    pool["pool"]
    raw["raw_buffer"]
    shared["shared_buffer"]
    sync["sync (internal only)"]

    root --> aligned
    root --> guard
    root --> gov
    root --> pool
    root --> raw
    root --> shared
    root --> sync
```

## Invariants & Edge Cases

- `#![no_std]` with `extern crate alloc`; `#[cfg(feature = "std")] extern crate std;` enables OS mutexes inside [sync.md](./sync.md).
- `#![deny(unsafe_code)]`: blocks `unsafe` crate-wide unless explicitly opted in by one of the four quarantined modules (`aligned_alloc.rs`, `raw_buffer.rs`, `shared_buffer.rs`, `sync.rs`).
- `#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]`: restricts test-only panic helpers to `#[cfg(test)]`.
- All internal submodules are private; crate consumers use the flat re-exports.

## Connections

- Source: [lib.rs](../../../crates/bopix-mem/src/lib.rs)
- Calls / uses: [aligned_alloc.md](./aligned_alloc.md), [export_guard.md](./export_guard.md), [governor.md](./governor.md), [pool.md](./pool.md), [raw_buffer.md](./raw_buffer.md), [shared_buffer.md](./shared_buffer.md), [sync.md](./sync.md)
- Used by: Crate overview [README.md](./README.md)
