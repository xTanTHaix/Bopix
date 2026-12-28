# `bopix-mem`

64-byte-aligned memory allocation, TLSF-8 sub-binned buffer pooling, atomic budget accounting with RAII rollback, and lock-free export-guarded copy-on-write (`Arc<RawBuffer>`) buffers for `bopix`.

## Crate Contract

- **Attributes:** `#![no_std]` and `#![deny(unsafe_code)]` in [lib.rs](../../../crates/bopix-mem/src/lib.rs).
- **Dependencies:** `bopix-error` only (declared in [Cargo.toml](../../../crates/bopix-mem/Cargo.toml)), plus `extern crate alloc` (and `extern crate std` under `feature = "std"`).
- **Feature flags:** `default = ["std"]`, `std = ["bopix-error/std"]`. Disabling `std` switches `SyncLock<T>` from `std::sync::Mutex` to a bounded-backoff TTAS spin mutex in [sync.md](./sync.md).
- **Alignment & size bound:** All owned allocations are 64-byte aligned (`BUFFER_ALIGN = 64`) and capped at `MAX_ALLOC_BYTES = (isize::MAX as usize) & !63`. Zero-byte buffers use a strict-provenance dangling sentinel pointer that is never passed to `dealloc`.

## `unsafe` Quarantine

The crate root enforces `#![deny(unsafe_code)]`. Exactly four files in `bopix-mem` opt into `unsafe`, and the remaining three implementation modules (`export_guard.rs`, `governor.rs`, `pool.rs`) contain zero `unsafe` code:

| File | Scope of `allow(unsafe_code)` | Justification |
| --- | --- | --- |
| [aligned_alloc.md](./aligned_alloc.md) (`aligned_alloc.rs`) | Module-level (`#![allow(unsafe_code)]`) | `alloc`/`alloc_zeroed`/`dealloc` with validated 64-byte `Layout`, dangling `NonNull::new_unchecked`, raw initialization (`write_bytes`/`copy_nonoverlapping`), intrusive `FreeNode` pointer read/write, `Send`/`Sync` for `OwnedBlock`, `Send` for `IntrusiveFreeStack` |
| [raw_buffer.md](./raw_buffer.md) (`raw_buffer.rs`) | Module-level (`#![allow(unsafe_code)]`) | `Send`/`Sync` for `RawBuffer`, `pub unsafe fn new_external`, unchecked slice projection helpers gated by `AtomicExportState`, `OwnedBlock::from_raw_parts` reconstruction on `Drop` |
| [shared_buffer.md](./shared_buffer.md) (`shared_buffer.rs`) | Item/expression-level (`#[allow(unsafe_code)]`) | `pub unsafe fn from_external` forwarding, plus slice projections after `AtomicExportState` lease acquisition in `ExportLease`, `try_begin_read`, `try_begin_write_in_place`, and `make_unique_write` |
| [sync.md](./sync.md) (`sync.rs`) | Item-level under `#[cfg(not(feature = "std"))]` | `Send`/`Sync` for the `no_std` TTAS spin mutex `Lock<T>` and `UnsafeCell` dereference inside `Guard` |

## Buffer Lifecycle & Export-Guard State Machine

```mermaid
stateDiagram-v2
    [*] --> Idle: "alloc / empty / from_external(rw)"
    [*] --> Frozen: "from_external(readonly=true)"
    Idle --> Writing: "try_begin_write (CAS 0 -> 0b01)"
    Writing --> Idle: "Drop WriteLease (fetch_and !0b01)"
    Idle --> ExportedRO: "try_begin_export_ro (+4)"
    ExportedRO --> ExportedRO: "try_begin_export_ro (+4)"
    ExportedRO --> Idle: "Drop ReadLease / RO ExportLease (-4)"
    Idle --> ExportedRW: "try_begin_export_rw (CAS 0 -> 0b101)"
    ExportedRW --> Idle: "Drop RW ExportLease (fetch_and !0b101)"
    Idle --> Frozen: "freeze_readonly (fetch_or 0b10)"
    ExportedRO --> Frozen: "freeze_readonly (fetch_or 0b10)"
    Frozen --> FrozenRO: "try_begin_export_ro (+4)"
    FrozenRO --> Frozen: "Drop ReadLease / RO ExportLease (-4)"
    Idle --> [*]: "Final Arc drop -> PoolCore::release or dealloc + gov.release"
    Frozen --> [*]: "Final Arc drop -> PoolCore::release or dealloc + gov.release"
```

Note: Calling `SharedBuffer::make_unique_write` on a shared (`strong_count > 1`), exported, or frozen buffer leaves the original state untouched and clones into a fresh writable `RawBuffer` (except external buffers, where `deep_copy` fails with `MemError::BufferExported`).

## Architecture & Module Map

```mermaid
flowchart LR
    err["bopix-error (MemError, ErrorCode)"]
    lib["lib.rs (public API)"]
    aligned["aligned_alloc.rs (unsafe)"]
    sync["sync.rs (unsafe in no_std)"]
    guard["export_guard.rs"]
    gov["governor.rs"]
    pool["pool.rs"]
    raw["raw_buffer.rs (unsafe)"]
    shared["shared_buffer.rs (targeted unsafe)"]

    lib --> aligned
    lib --> guard
    lib --> gov
    lib --> pool
    lib --> raw
    lib --> shared
    lib --> sync

    aligned --> err
    sync --> err
    guard --> err
    gov --> aligned
    gov --> sync
    gov --> err
    pool --> aligned
    pool --> gov
    pool --> sync
    pool --> err
    raw --> aligned
    raw --> guard
    raw --> gov
    raw --> pool
    raw --> err
    shared --> raw
    shared --> gov
    shared --> pool
    shared --> err
```

## Files

| Page | Source | Role | `unsafe` |
| --- | --- | --- | --- |
| [lib.md](./lib.md) | [lib.rs](../../../crates/bopix-mem/src/lib.rs) | Crate root, `#![no_std]` / `#![deny(unsafe_code)]`, public re-exports | No |
| [aligned_alloc.md](./aligned_alloc.md) | [aligned_alloc.rs](../../../crates/bopix-mem/src/aligned_alloc.rs) | 64-byte aligned `OwnedBlock`, `dangling_aligned_ptr`, `align_up_64`, `IntrusiveFreeStack` | Yes (module) |
| [export_guard.md](./export_guard.md) | [export_guard.rs](../../../crates/bopix-mem/src/export_guard.rs) | Single-word `AtomicExportState` & `ExportStateSnapshot` | No |
| [governor.md](./governor.md) | [governor.rs](../../../crates/bopix-mem/src/governor.md) | `MemoryGovernor`, `ReservationGuard`, `EvictionPolicy`, `MemoryStats` | No |
| [pool.md](./pool.md) | [pool.rs](../../../crates/bopix-mem/src/pool.rs) | TLSF-8 `PoolCore`, `PoolConfig`, `PoolStats`, `size_to_bin` | No |
| [raw_buffer.md](./raw_buffer.md) | [raw_buffer.rs](../../../crates/bopix-mem/src/raw_buffer.rs) | `RawBuffer`, `BufferBacking`, `ExternalBufferOwner` | Yes (module) |
| [shared_buffer.md](./shared_buffer.md) | [shared_buffer.rs](../../../crates/bopix-mem/src/shared_buffer.rs) | `SharedBuffer`, `ReadLease`, `WriteLease`, `ExportLease` | Yes (targeted) |
| [sync.md](./sync.md) | [sync.rs](../../../crates/bopix-mem/src/sync.rs) | `SyncLock`, `SyncGuard`, `CacheAligned`, `StatCounter` | Yes (`no_std` only) |
