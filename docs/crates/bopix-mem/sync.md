---
title: "crates/bopix-mem/src/sync.rs"
crate: bopix-mem
source: crates/bopix-mem/src/sync.rs
source_sha256: 000b177277e8
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Crate-private synchronization primitives abstracting mutual exclusion (`SyncLock<T>`), cache-line padding (`CacheAligned<T>`), and portable monotonic telemetry counters (`StatCounter`) across both `std` and `#![no_std]` targets. Under `#[cfg(not(feature = "std"))]` it is one of four files in `bopix-mem` containing targeted `unsafe` code (implementing a bounded-backoff TTAS spin mutex).

## Inputs & Outputs

All items are `pub(crate)` (none are re-exported by [lib.md](./lib.md)):

- `pub(crate) struct SyncLock<T>(imp::Lock<T>)`:
  - `const fn new(value: T) -> Self`
  - `fn lock(&self) -> Result<SyncGuard<'_, T>, MemError>`: returns `Err(MemError::LockPoisoned)` (`E0109`) on poisoned `std::sync::Mutex`; always returns `Ok` under `no_std`.
  - `fn lock_recover(&self) -> SyncGuard<'_, T>`: unwraps poisoned `std::sync::Mutex` via `PoisonError::into_inner`; acquires the spinlock under `no_std`.
- `pub(crate) struct SyncGuard<'a, T>(imp::Guard<'a, T>)`: implements `Deref<Target = T>` and `DerefMut`.
- `#[repr(align(64))] pub(crate) struct CacheAligned<T>(pub(crate) T)`: aligns `T` to a 64-byte cache line boundary to prevent false sharing.
- `pub(crate) struct StatCounter`: wraps `AtomicU64` when `#[cfg(target_has_atomic = "64")]`, or `AtomicU32` otherwise.
  - `const fn new() -> Self`
  - `fn fetch_add(&self, delta: u64, order: core::sync::atomic::Ordering)` (casts `delta as u32` when 64-bit atomics are unavailable)
  - `fn load(&self, order: core::sync::atomic::Ordering) -> u64` (zero-extends via `u64::from` on 32-bit atomic targets)

## Algorithm & Dataflow

```mermaid
flowchart LR
    call["SyncLock::lock / lock_recover"]
    feat{"feature = std?"}
    std_m["std::sync::Mutex (OS blocking, PoisonError mapping)"]
    ttas["TTAS spin loop: Relaxed load while locked"]
    backoff["spin_backoff: spin_loop x spins, double up to 64"]
    cas["CAS false -> true (Acquire / Relaxed)"]
    guard["SyncGuard (Drop stores false with Release)"]

    call --> feat
    feat -- yes --> std_m --> guard
    feat -- no --> ttas
    ttas -- "locked == true" --> backoff --> ttas
    ttas -- "locked == false" --> cas
    cas -- Ok --> guard
    cas -- Err --> backoff
```

- **TTAS design (`no_std`):** Spins on read-only `Relaxed` loads while `locked` is `true`, avoiding MESI Read-For-Ownership cache-line storms caused by naive CAS loops. Exponential backoff starts at `spins = 1` and doubles via `spins <<= 1` up to a ceiling of `64` `core::hint::spin_loop()` calls.
- **Complexity & Layout:** O(1) uncontended acquire/release. `CacheAligned<T>` pads `T` to a multiple of 64 bytes. `StatCounter` is 8 bytes on 64-bit-atomic targets and 4 bytes otherwise.

## Invariants & Edge Cases

- `#![no_std]` compatible when `feature = "std"` is disabled.
- **Targeted `unsafe` audit (only under `#[cfg(not(feature = "std"))]`):**
  - `unsafe impl<T: Send> Send for Lock<T>` and `unsafe impl<T: Send> Sync for Lock<T>`: serialized exclusively by the atomic `locked` flag.
  - `Deref` and `DerefMut` on `Guard`: dereference `UnsafeCell<T>` only while holding `Guard` (proving `locked == true` exclusivity).
  - Under `feature = "std"`, this file contains **zero `unsafe` code**.
- **Critical-section discipline:** Callers in `bopix-mem` (such as `PoolCore::release` and `PoolCore::shrink_by`) never perform heap allocation, physical `dealloc`, or blocking I/O while holding `SyncLock`, bounding spin duration under `no_std`.
- **32-bit atomic fallback:** On targets without 64-bit atomics, `StatCounter` wraps `AtomicU32` and truncates `delta as u32`; telemetry values wrap at `2^32` on those platforms.
- **Poison semantics:** `std` builds propagate `MemError::LockPoisoned` from `lock()` and recover via `PoisonError::into_inner` in `lock_recover()`, whereas `no_std` spinlocks have no poisoning flag and `lock()` always returns `Ok`.

## Connections

- Source: [sync.rs](../../../crates/bopix-mem/src/sync.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`)
- Used by: [lib.md](./lib.md) (private module), [governor.md](./governor.md), [pool.md](./pool.md)
