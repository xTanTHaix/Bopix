---
title: "crates/bopix-mem/src/pool.rs"
crate: bopix-mem
source: crates/bopix-mem/src/pool.rs
source_sha256: f36a7cdb0739
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Implements `PoolCore`, a thread-safe TLSF-8 sub-binned buffer pool (`SUB_BITS = 3`) backed by a `MemoryGovernor` and zero-allocation intrusive freelists. For requests above 4 KiB up to 64 MiB, splitting each power-of-two octave into 8 sub-bins bounds relative internal size-class waste strictly below 12.5%.

## Inputs & Outputs

- Constants:
  - `pub const DEFAULT_MAX_POOL_BYTES: usize = 64 * 1024 * 1024` (64 MiB)
  - `pub const NUM_BINS: usize = 119` (`7` power-of-two bins for `64..=4096` + `14 * 8` TLSF-8 sub-bins for `4097..=64 MiB`)
  - Private constants: `SMALL_LIMIT = 4096`, `SUB_BITS = 3`, `SHRINK_BATCH = 16`.
- `pub struct PoolConfig` (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`, implements `Default`):
  - `max_pool_bytes: usize` (default `DEFAULT_MAX_POOL_BYTES`, 64 MiB)
  - `max_cached_bytes: usize` (default `256 * 1024 * 1024`, 256 MiB)
  - `max_blocks_per_bin: usize` (default `16`)
  - `zero_on_recycle: bool` (default `false`)
- `pub struct PoolStats` (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`):
  - `cached_bytes: usize`, `cached_blocks: usize`, `hits: u64`, `misses: u64`, `recycled: u64`, `evicted: u64`, `bypassed: u64`.
- `pub fn size_to_bin(requested: usize, max_pool_bytes: usize) -> Option<(usize, usize)>`: maps `requested` to `(bin_index, bin_capacity_bytes)` in O(1), or `None` if `requested == 0` or the rounded capacity exceeds `max_pool_bytes.min(DEFAULT_MAX_POOL_BYTES)`.
- `pub struct PoolCore` (implements `EvictionPolicy` and `Drop`):
  - `pub fn new(gov: Arc<MemoryGovernor>, config: PoolConfig) -> Arc<Self>`
  - `pub fn governor(&self) -> &Arc<MemoryGovernor>`
  - `pub const fn config(&self) -> PoolConfig`
  - `pub(crate) fn acquire(&self, requested: usize, zeroed: bool) -> Result<OwnedBlock, MemError>`
  - `pub(crate) fn release(&self, block: OwnedBlock)`
  - `pub fn shrink_by(&self, target_reclaim: usize) -> usize`
  - `pub fn clear(&self) -> usize` (calls `shrink_by(usize::MAX)`)
  - `pub fn stats(&self) -> PoolStats`
  - `EvictionPolicy::try_reclaim(&self, needed_bytes: usize) -> usize` (delegates to `shrink_by`)

## Algorithm & Dataflow

### TLSF-8 Bin Mapping (`size_to_bin` & `bin_capacity`)

- Let `capped_max = max_pool_bytes.min(DEFAULT_MAX_POOL_BYTES)`. Return `None` if `requested == 0 || requested > capped_max`.
- **Small range (`1..=4096`):** `cap = requested.max(64).next_power_of_two()`. Reject if `cap > capped_max`. `bin = cap.trailing_zeros() - 6` (`0..=6` covering `64, 128, 256, 512, 1024, 2048, 4096`).
- **Large range (`4097..=64 MiB`):**
  - `k = (usize::BITS - 1) - requested.leading_zeros()` (floor $\log_2(\text{requested})$)
  - `shift = k - 3`, `sub_step = 1 << shift`, `base = 1 << k`
  - `sub_idx = ((requested - base) + (sub_step - 1)) >> shift` (ceiling division into 8 sub-bins)
  - `exact_cap = base + (sub_idx << shift)`. Reject if `exact_cap > capped_max`.
  - `octave_base = 7 + ((k - 12) << 3)`, `bin = octave_base + sub_idx - 1` (exact powers of two $\ge 8192$ have `sub_idx == 0` and map to the top sub-bin of octave `k - 1`).
- Inverse `bin_capacity(bin)` computes `64 << bin` for `bin < 7`, and `(1 << k) + (sub << (k - 3))` for `bin >= 7` where `rel = bin - 7`, `k = 12 + (rel >> 3)`, `sub = (rel & 7) + 1`.

### Acquire / Release / Shrink Flow

```mermaid
flowchart LR
    acq["acquire(requested, zeroed)"]
    zero{"requested == 0?"}
    ret_empty["OwnedBlock::empty()"]
    map["size_to_bin"]
    bypass["bypassed++, gov.try_reserve_with_evict, allocate_exact"]
    pop["lock state, bins[bin].pop(cap, zero_header=true)"]
    hit["hits++, optional zero_prefix(requested) if zeroed && !zero_on_recycle"]
    miss["misses++, gov.try_reserve_with_evict, allocate_exact"]

    acq --> zero
    zero -- yes --> ret_empty
    zero -- no --> map
    map -- None --> bypass
    map -- Some --> pop
    pop -- Some --> hit
    pop -- None --> miss
```

- **`release`:** Drops 0-byte blocks; frees physically (`free_physical`) if `size_to_bin` returns `None` or `exact_cap != cap`. When `zero_on_recycle` is `true`, calls `block.zero_prefix(cap)` **outside** the mutex. Under the lock, pushes onto `bins[bin]` if both `bins[bin].len() < max_blocks_per_bin` and `cached_bytes.checked_add(cap) <= max_cached_bytes`; otherwise frees physically outside the lock (also frees physically if `lock()` fails due to poison).
- **`shrink_by`:** Iterates bins in reverse order (largest first) under `lock_recover()`, popping up to `SHRINK_BATCH` (16) blocks into a stack-allocated `[Option<OwnedBlock>; 16]` array, then drops the mutex and performs physical `dealloc` + `gov.release(cap)` strictly outside the lock. Repeats until `reclaimed_bytes >= target_reclaim` or the pool is empty.
- **Complexity & Layout:** `size_to_bin`, `bin_capacity`, `acquire` (hit), and `release` (recycle) are O(1) with zero auxiliary heap allocations. `shrink_by` is O(reclaimed blocks) with O(1) stack batching (16 slots). `state` and `telemetry` sit on separate `CacheAligned` 64-byte lines.

## Invariants & Edge Cases

- `#![no_std]` compatible (imports `alloc::sync::Arc`, `core::sync::atomic::Ordering`). Contains **zero `unsafe` code**.
- **Embedded pointer scrubbing:** `acquire` always calls `IntrusiveFreeStack::pop(cap, true)`, wiping bytes `[0..size_of::<FreeNode>()]` even when `zero_on_recycle == false` and `zeroed == false`, so internal freelist pointers are never exposed to callers.
- **Full tail wiping:** When `zero_on_recycle == true`, `release` wipes `[0..cap]` (including unused tail padding) outside the lock, and `acquire` wipes the freelist header on pop, skipping redundant `zero_prefix(requested)` on cache hits.
- **Lock-order & deallocation safety:** Physical deallocation (`dealloc`) and `MemoryGovernor::release` always run outside `PoolCore::state`'s mutex, minimizing critical-section length (critical for the `no_std` spinlock in [sync.md](./sync.md)).
- **Poison recovery:** `release` frees returned blocks physically when `lock()` returns `Err(LockPoisoned)` instead of leaking them. `stats()`, `shrink_by()`, and `Drop` use `lock_recover()` so telemetry remains consistent and every idle block is freed and refunded to the governor on drop.
- **Bypass accounting:** `acquire` calls `gov.try_reserve_with_evict(requested_or_cap, Some(self))` on both bypasses and cache misses, allowing the pool to shrink its own idle bins to satisfy a new allocation under budget pressure.
- **Lifetime guarantee:** Pooled `RawBuffer` instances hold `Arc<PoolCore>`, ensuring the pool outlives every buffer derived from it.
- **Overflow safety:** In `size_to_bin`, `requested <= 64 MiB` ensures `(requested - base) + (sub_step - 1) < 2^27`, which cannot overflow `usize` even on 32-bit targets. In `release`, `cached_bytes.checked_add(cap)` guards against overflow.

## Connections

- Source: [pool.rs](../../../crates/bopix-mem/src/pool.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`), [aligned_alloc.md](./aligned_alloc.md) (`IntrusiveFreeStack`, `OwnedBlock`), [governor.md](./governor.md) (`EvictionPolicy`, `MemoryGovernor`), [sync.md](./sync.md) (`CacheAligned`, `StatCounter`, `SyncLock`)
- Used by: [lib.md](./lib.md), [raw_buffer.md](./raw_buffer.md), [shared_buffer.md](./shared_buffer.md)
