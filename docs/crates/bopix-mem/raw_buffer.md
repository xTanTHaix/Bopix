---
title: "crates/bopix-mem/src/raw_buffer.rs"
crate: bopix-mem
source: crates/bopix-mem/src/raw_buffer.rs
source_sha256: 542fecb655d0
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Defines `RawBuffer`, the heap-shared backing record combining a 64-byte-aligned pointer, logical length, physical capacity, an `AtomicExportState` word, and a `BufferBacking` deallocation strategy (`Empty`, `Global`, `Pooled`, or `External`). It is one of four files in `bopix-mem` permitted to contain `unsafe` code.

## Inputs & Outputs

- `pub trait ExternalBufferOwner: Send + Sync + 'static {}`: marker trait keeping foreign owners (such as `mmap` or `DLPack`) alive until the final `Arc<RawBuffer>` drops.
- `pub enum BufferBacking`:
  - `Empty`: zero-byte sentinel (no allocation or release).
  - `Global { gov: Arc<MemoryGovernor> }`: direct 64-byte-aligned global allocation.
  - `Pooled { pool: Arc<PoolCore> }`: returned to `pool` on final drop.
  - `External(Arc<dyn ExternalBufferOwner>)`: foreign memory; never passed to `dealloc`.
- `pub struct RawBuffer` (implements `Send`, `Sync`, `Drop`):
  - `pub const fn empty() -> Self`
  - `pub fn new_global_zeroed(len: usize, gov: &Arc<MemoryGovernor>) -> Result<Self, MemError>`: returns `empty()` for `0`, else reserves via `gov`, allocates zeroed `OwnedBlock`, commits reservation.
  - `pub unsafe fn new_external(ptr: NonNull<u8>, len: usize, capacity: usize, readonly: bool, owner: Arc<dyn ExternalBufferOwner>) -> Result<Self, MemError>`: validates `len <= capacity` (`MemError::InvalidRange`, `E0108`) and `capacity <= MAX_ALLOC_BYTES` (`MemError::ExceedsIsizeMax`, `E0102`); replaces `ptr` with `dangling_aligned_ptr()` when `capacity == 0`; freezes `export_state` if `readonly == true`.
  - `pub(crate) fn new_pooled(len: usize, pool: &Arc<PoolCore>, zeroed: bool) -> Result<Self, MemError>` (restricted to `pub(crate)` so external callers cannot obtain uninitialized bytes via `zeroed = false`).
  - `pub(crate) fn new_pooled_filled_with(len: usize, pool: &Arc<PoolCore>, fill_byte: u8) -> Result<Self, MemError>`
  - `pub(crate) fn new_pooled_from_bytes(bytes: &[u8], pool: &Arc<PoolCore>) -> Result<Self, MemError>`
  - Accessors: `len() -> usize`, `is_empty() -> bool`, `capacity() -> usize`, `as_ptr() -> *const u8`, `is_aligned_to_pow2(&self, align: usize) -> bool`, `export_state(&self) -> &AtomicExportState`, `backing(&self) -> &BufferBacking`.
  - Unchecked slice projections (crate-internal):
    - `pub(crate) unsafe fn read_slice_unchecked(&self) -> &[u8]`
    - `pub(crate) unsafe fn write_slice_unchecked(&self) -> &mut [u8]`

## Algorithm & Dataflow

```mermaid
flowchart LR
    empty_ctor["RawBuffer::empty"]
    glob_ctor["RawBuffer::new_global_zeroed"]
    pool_ctor["RawBuffer::new_pooled*"]
    ext_ctor["RawBuffer::new_external (unsafe)"]
    buf["RawBuffer { ptr, len, capacity, export_state, backing }"]
    drop_check{"export_count_relaxed > 0?"}
    quarantine["Return early (quarantine to prevent FFI UAF)"]
    b_match{"backing"}
    noop["Empty / External: drop owner only"]
    free_glob["Global: OwnedBlock::from_raw_parts -> drop -> gov.release(cap)"]
    free_pool["Pooled: OwnedBlock::from_raw_parts -> pool.release(block)"]

    empty_ctor --> buf
    glob_ctor --> buf
    pool_ctor --> buf
    ext_ctor --> buf
    buf -- "final Arc Drop" --> drop_check
    drop_check -- yes --> quarantine
    drop_check -- no --> b_match
    b_match -- "Empty | External" --> noop
    b_match -- Global --> free_glob
    b_match -- Pooled --> free_pool
```

- **Complexity & Layout:** All constructors (aside from underlying allocation/initialization) and accessors are O(1). `new_pooled_filled_with` and `new_pooled_from_bytes` are O(`len`) using raw-pointer `write_bytes` / `copy_nonoverlapping` before exposing `RawBuffer`, avoiding UB over uninitialized pooled memory.

## Invariants & Edge Cases

- `#![allow(unsafe_code)]` (quarantined module). `#![no_std]` compatible.
- **Logical vs physical size:** `len <= capacity` always; for owned buffers, `capacity` is a multiple of `BUFFER_ALIGN` (64) and `ptr` is 64-byte aligned (`debug_assert!` in `from_block`). For `External` buffers, `ptr` need not be 64-byte aligned; alignment checks must use `is_aligned_to_pow2`.
- **Zero-byte external buffer:** `new_external` substitutes `dangling_aligned_ptr()` when `capacity == 0`, preventing invalid slice base pointers.
- **Active-export quarantine on drop:** `Drop` checks `self.export_state.export_count_relaxed()`; in debug builds it fires `debug_assert_eq!(active_exports, 0)`, and in release builds it leaks/quarantines the backing allocation rather than risking use-after-free across FFI boundaries.
- **`unsafe` safety invariants:**
  - `Send` and `Sync`: `&[u8]` is only exposed when `export_state` guarantees `WRITING_BIT == 0`; `&mut [u8]` is only exposed under exclusive `WRITING_BIT`.
  - `new_external`: caller guarantees `ptr` is valid for reads (and writes when `!readonly`) for `capacity` contiguous bytes until `owner` drops, with no conflicting external mutations/reads.
  - `read_slice_unchecked` / `write_slice_unchecked`: caller holds the corresponding `AtomicExportState` lease; `capacity <= MAX_ALLOC_BYTES <= isize::MAX` guarantees `slice::from_raw_parts{,_mut}` validity.
  - `Drop`: reconstructs `OwnedBlock::from_raw_parts(self.ptr, self.capacity)` only for `Global` and `Pooled`, where `self.ptr` and `self.capacity` originated from `OwnedBlock::into_raw_parts` and have not been freed.
- **Debug-asserted alignment input:** `is_aligned_to_pow2` asserts `align.is_power_of_two()` in debug builds (unlike `SharedBuffer::is_aligned_to`, which returns `false` on non-power-of-two inputs).

## Connections

- Source: [raw_buffer.rs](../../../crates/bopix-mem/src/raw_buffer.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`), [aligned_alloc.md](./aligned_alloc.md) (`BUFFER_ALIGN`, `MAX_ALLOC_BYTES`, `OwnedBlock`, `dangling_aligned_ptr`), [export_guard.md](./export_guard.md) (`AtomicExportState`), [governor.md](./governor.md) (`MemoryGovernor`), [pool.md](./pool.md) (`PoolCore`)
- Used by: [lib.md](./lib.md), [shared_buffer.md](./shared_buffer.md)
