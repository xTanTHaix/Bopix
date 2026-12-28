---
title: "crates/bopix-mem/src/governor.rs"
crate: bopix-mem
source: crates/bopix-mem/src/governor.rs
source_sha256: 367d4a4e3c3e
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Provides `MemoryGovernor`, an atomic memory-budget tracker covering both live allocations and idle pooled cache, with RAII rollback via `ReservationGuard` and an `EvictionPolicy` callback seam for pool shrinking and out-of-core eviction. It contains zero `unsafe` code and cache-line-isolates its hot atomic fields to reduce false sharing.

## Inputs & Outputs

- `pub struct MemoryStats` (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`):
  - `used_bytes: usize`, `peak_bytes: usize`, `limit_bytes: usize` (`usize::MAX` means unlimited), `total_alloc_count: u64`, `total_free_count: u64`, `oom_reject_count: u64`.
- `pub trait EvictionPolicy: Send + Sync`:
  - `fn try_reclaim(&self, needed_bytes: usize) -> usize`: attempts to free at least `needed_bytes`, returning bytes actually reclaimed.
- `pub struct MemoryGovernor`:
  - `pub const fn new(limit_bytes: usize) -> Self`
  - `pub const fn unlimited() -> Self` (passes `usize::MAX`)
  - `pub fn checked_byte_size(count: usize, item_size: usize) -> Result<usize, MemError>`: `checked_mul` bounded by `MAX_ALLOC_BYTES`; returns `MemError::SizeOverflow` (`E0101`) or `MemError::ExceedsIsizeMax` (`E0102`).
  - `pub fn set_limit(&self, limit_bytes: usize)`: `Release` store.
  - `pub fn register_evictor(&self, policy: Arc<dyn EvictionPolicy>)`: stores `Arc::downgrade(&policy)` inside `SyncLock` and drops any displaced `Weak` outside the lock.
  - `pub fn clear_evictor(&self)`: clears the registered `Weak` and drops it outside the lock.
  - `pub fn try_reserve(&self, bytes: usize) -> Result<ReservationGuard<'_>, MemError>`: aligns up to 64 B, tries `cas_reserve`, and on `BudgetExceeded` invokes the registered default evictor once (single-flight via `evicting: AtomicBool`). Errors: `MemError::SizeOverflow` (`E0101`), `MemError::ExceedsIsizeMax` (`E0102`), `MemError::BudgetExceeded` (`E0105`).
  - `pub fn try_reserve_with_evict(&self, bytes: usize, evictor: Option<&dyn EvictionPolicy>) -> Result<ReservationGuard<'_>, MemError>`: aligns up to 64 B, tries `cas_reserve`, and on `BudgetExceeded` calls `evictor.try_reclaim(aligned)` once; if `reclaimed > 0`, retries `cas_reserve` once.
  - `pub fn release(&self, bytes: usize)`: no-op for `0`; subtracts `bytes` (`AcqRel`, `debug_assert!(prev >= bytes)`) and increments `total_free_count` (`Relaxed`).
  - `pub fn stats(&self) -> MemoryStats`: best-effort snapshot across atomics.
- `pub struct ReservationGuard<'a>`:
  - `pub const fn bytes(&self) -> usize`: aligned byte count reserved.
  - `pub fn commit(mut self) -> usize`: marks reservation committed so `Drop` will not refund it, returning `bytes`.
  - `impl Drop`: if `!self.committed && self.bytes > 0`, subtracts `self.bytes` from `used_bytes` (`AcqRel`) and increments `total_free_count` (`Relaxed`).

## Algorithm & Dataflow

```mermaid
flowchart LR
    req["try_reserve(bytes)"]
    align["align_up_64(bytes)"]
    zero["Ok(ReservationGuard { bytes: 0, committed: true })"]
    cas["cas_reserve(aligned)"]
    ok["update_peak, total_alloc_count++, return guard"]
    ev_flag{"CAS evicting: false -> true?"}
    upgrade["lock_recover evictor, Weak::upgrade, drop lock"]
    ev_call["try_reserve_with_evict(bytes, Some(evictor))"]
    reclaim["policy.try_reclaim(aligned) > 0?"]
    retry["retry cas_reserve(aligned)"]
    reject["oom_reject_count++, Err(BudgetExceeded)"]

    req --> align
    align -- "Err" --> reject
    align -- "0" --> zero
    align -- "> 0" --> cas
    cas -- "Ok" --> ok
    cas -- "BudgetExceeded" --> ev_flag
    ev_flag -- "yes & Some" --> upgrade --> ev_call --> reclaim
    reclaim -- "yes" --> retry
    retry -- "Ok" --> ok
    retry -- "Err" --> reject
    reclaim -- "no" --> reject
    ev_flag -- "no or None" --> reject
```

- **Memory layout:** Hot fields are separated onto distinct 64-byte cache lines via `CacheAligned<T>` ([sync.md](./sync.md)):
  - Line 1: `limit_bytes: CacheAligned<AtomicUsize>`
  - Line 2: `usage: CacheAligned<UsedAndPeak>` (`used_bytes`, `peak_bytes`)
  - Line 3: `telemetry: CacheAligned<GovTelemetry>` (`total_alloc_count`, `total_free_count`, `oom_reject_count`)
  - Followed by `evicting: AtomicBool` and `evictor: SyncLock<Option<Weak<dyn EvictionPolicy>>>`.
- **Complexity:** O(1) uncontended fast path (zero heap allocation, zero mutex acquisition). Lock-free CAS loops on `used_bytes` and `peak_bytes`; `evictor` lock is only touched on budget exhaustion or registration changes.

## Invariants & Edge Cases

- `#![no_std]` compatible (uses `alloc::sync::{Arc, Weak}`, `core::sync::atomic`). Contains **zero `unsafe` code**.
- **Cycle prevention:** `register_evictor` stores a `Weak<dyn EvictionPolicy>` so policies holding an `Arc<MemoryGovernor>` (such as `PoolCore`) never form reference cycles. Displaced `Weak` values are dropped outside the lock to prevent re-entrant deadlocks.
- **Eviction lock safety:** `try_reserve` upgrades the `Weak` and releases the `evictor` lock before calling `try_reclaim`, avoiding deadlock if eviction re-enters the governor or allocator. Private RAII `EvictGuard` resets `evicting` to `false` (`Release`) even on unwind.
- **Single-flight vs explicit eviction:** `try_reserve` gates automatic default eviction with `evicting: AtomicBool`, so concurrent threads encountering pressure while an eviction runs immediately receive `BudgetExceeded` rather than piling up on eviction. By contrast, `try_reserve_with_evict` invokes the caller-supplied `evictor` directly without checking `evicting`.
- **Double-check on eviction path:** After acquiring `evicting`, `try_reserve` calls `try_reserve_with_evict`, which runs `cas_reserve` again before invoking `try_reclaim`—catching space freed concurrently without unnecessary eviction.
- **RAII rollback & telemetry:** Uncommitted `ReservationGuard` values refund `used_bytes` and increment `total_free_count` on `Drop`, keeping `total_alloc_count` and `total_free_count` balanced when allocation fails after reservation.
- **Best-effort `stats()`:** Loads each counter independently without a global lock, so `stats()` can reflect slightly skewed instantaneous combinations under heavy concurrency (`peak_bytes` may briefly lag `used_bytes` before `update_peak` completes).
- **Zero-byte requests:** Return a pre-committed 0-byte `ReservationGuard` without bumping `total_alloc_count` or `total_free_count`.
- **Overflow:** `cas_reserve` uses `cur.checked_add(aligned)` and returns `MemError::SizeOverflow` if addition wraps.

## Connections

- Source: [governor.rs](../../../crates/bopix-mem/src/governor.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`), [aligned_alloc.md](./aligned_alloc.md) (`MAX_ALLOC_BYTES`, `align_up_64`), [sync.md](./sync.md) (`CacheAligned`, `StatCounter`, `SyncLock`)
- Used by: [lib.md](./lib.md), [pool.md](./pool.md), [raw_buffer.md](./raw_buffer.md), [shared_buffer.md](./shared_buffer.md)
