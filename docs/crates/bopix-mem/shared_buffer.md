---
title: "crates/bopix-mem/src/shared_buffer.rs"
crate: bopix-mem
source: crates/bopix-mem/src/shared_buffer.rs
source_sha256: 86dd6203d88e
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Exposes `SharedBuffer`, a cheaply cloneable `Arc<RawBuffer>` copy-on-write handle, alongside RAII borrow guards (`ReadLease`, `WriteLease`) and an owned `'static + Send + Sync` `ExportLease` for FFI and cross-runtime boundaries. It is one of four files in `bopix-mem` containing `unsafe`, applying targeted item/expression-level `#[allow(unsafe_code)]` strictly to lease-guarded slice projections and `from_external`.

## Inputs & Outputs

### Lease Guards

- `pub struct ReadLease<'a>`: implements `Deref<Target = [u8]>` and `Drop` (calls `end_export_ro()`).
- `pub struct WriteLease<'a>`: implements `Deref<Target = [u8]>`, `DerefMut`, and `Drop` (calls `end_write()`).
- `pub struct ExportLease` (owned, `'static + Send + Sync`):
  - `as_ptr(&self) -> *const u8`, `len(&self) -> usize`, `is_empty(&self) -> bool`, `is_writable(&self) -> bool`
  - `as_bytes(&self) -> Option<&[u8]>`: returns `None` when `self.writable` is `true`.
  - `as_bytes_mut(&mut self) -> Option<&mut [u8]>`: returns `None` when `self.writable` is `false`.
  - `Drop`: calls `end_export_rw()` if `writable`, else `end_export_ro()`.

### `SharedBuffer(Arc<RawBuffer>)` (`#[derive(Clone)]`, custom `Debug`)

- Constructors:
  - `empty() -> Self` (zero-byte sentinel wrapped in `Arc`)
  - `alloc_zeroed(len, gov) -> Result<Self, MemError>`
  - `alloc_pooled_zeroed(len, pool) -> Result<Self, MemError>`
  - `alloc_pooled_filled_with(len, pool, fill_byte) -> Result<Self, MemError>`
  - `from_bytes(bytes, gov) -> Result<Self, MemError>`
  - `from_bytes_pooled(bytes, pool) -> Result<Self, MemError>`
  - `unsafe fn from_external(ptr, len, capacity, readonly, owner) -> Result<Self, MemError>` (errors: `MemError::InvalidRange` `E0108`, `MemError::ExceedsIsizeMax` `E0102`)
- Metadata & state:
  - `governor(&self) -> Option<&Arc<MemoryGovernor>>` (`None` for `Empty` and `External`)
  - `len()`, `is_empty()`, `capacity()`, `as_ptr()`
  - `is_aligned_to(&self, offset: usize, align: usize) -> bool`: returns `false` if `align == 0`, non-power-of-two, or `addr.checked_add(offset)` overflows.
  - `is_aligned_to_pow2(&self, align: usize) -> bool`
  - `ptr_eq(&self, other: &Self) -> bool`, `strong_count(&self) -> usize`, `export_count(&self) -> usize`, `is_frozen(&self) -> bool`, `freeze_readonly(&self)`
- Access & COW operations:
  - `try_begin_read(&self) -> Result<ReadLease<'_>, MemError>` (`MemError::BufferExported` `E0106`, `MemError::ExportCountOverflow` `E0107`)
  - `try_begin_write_in_place(&mut self, operation: &'static str) -> Result<WriteLease<'_>, MemError>` (requires `strong_count == 1` and atomic `0 -> WRITING_BIT`; else `MemError::BufferExported` `E0106`)
  - `make_unique_write(&mut self) -> Result<WriteLease<'_>, MemError>` (in-place when unique & idle; else `deep_copy(None)` + replace `*self` + `try_begin_write_in_place`)
  - `begin_export_ro(&self) -> Result<ExportLease, MemError>` (`MemError::BufferExported` `E0106`, `MemError::ExportCountOverflow` `E0107`)
  - `begin_export_rw(&mut self) -> Result<ExportLease, MemError>` (requires `strong_count == 1` and atomic `0 -> EXPORT_STEP | WRITING_BIT`; else `MemError::BufferExported` `E0106`)
  - `deep_copy(&self, pool_override: Option<&Arc<PoolCore>>) -> Result<Self, MemError>`

## Algorithm & Dataflow

```mermaid
flowchart LR
    call["make_unique_write(&mut self)"]
    check{"strong_count == 1 && try_begin_write OK?"}
    inplace["WriteLease on existing RawBuffer (O(1))"]
    copy["deep_copy(None): try_begin_read + copy bytes"]
    replace["*self = cloned"]
    new_lease["try_begin_write_in_place on fresh buffer"]
    err["Err(MemError) (original buffer unchanged)"]

    call --> check
    check -- yes --> inplace
    check -- no --> copy
    copy -- Ok --> replace --> new_lease
    copy -- Err --> err
```

- **`deep_copy` backing dispatch:**
  - Empty buffers return `Self::empty()` without acquiring a lease.
  - Acquires a `ReadLease` first (fails if an exclusive writer/RW export holds the buffer).
  - If `pool_override` is `Some(pool)`, allocates from `pool`.
  - Otherwise dispatches on `self.0.backing()`: `Pooled` copies within the same pool, `Global` copies under the same governor, `Empty` returns `empty()`, and `External(_)` returns `Err(MemError::BufferExported { export_count, operation: "deep_copy_external" })`.
- **Complexity & Layout:** `SharedBuffer` is a single `Arc<RawBuffer>` pointer (1 machine word). Clone, metadata, `try_begin_read`, `try_begin_write_in_place`, `begin_export_ro`, and `begin_export_rw` are O(1). `from_bytes`, `from_bytes_pooled`, `deep_copy`, and the COW slow path of `make_unique_write` are O(`len`).

## Invariants & Edge Cases

- `#![no_std]` compatible (imports `alloc::sync::Arc`, `core::ops::{Deref, DerefMut}`, `core::ptr::NonNull`).
- **Targeted `unsafe` audit:** Only six sites carry `#[allow(unsafe_code)]`:
  1. `ExportLease::as_bytes` (non-writable lease holds `export_count >= 1` with `WRITING_BIT == 0`).
  2. `ExportLease::as_bytes_mut` (writable lease uniquely holds `WRITING_BIT | EXPORT_STEP`).
  3. `SharedBuffer::from_external` (forwards caller preconditions to `RawBuffer::new_external`).
  4. `SharedBuffer::try_begin_read` (after `try_begin_export_ro()` succeeds).
  5. `SharedBuffer::try_begin_write_in_place` (after `strong_count == 1` and `try_begin_write()` succeeds).
  6. `SharedBuffer::make_unique_write` (after `strong_count == 1` and `try_begin_write()` succeeds).
- **COW on frozen/exported buffers:** `make_unique_write` succeeds by cloning into a fresh mutable buffer even when the prior buffer is frozen or externally exported, leaving existing clones and export leases completely unaffected.
- **External buffer `deep_copy`:** Calling `deep_copy(None)` (or `make_unique_write` when shared/frozen) on an `External` buffer fails with `MemError::BufferExported` because no backing allocator/governor is attached; callers must pass `pool_override: Some(&pool)` to copy out of an external buffer.
- **Shared-handle error count:** When `try_begin_write_in_place` or `begin_export_rw` fails due to `strong_count != 1`, it returns `MemError::BufferExported` with the current `export_count()` (which may be `0`, triggering `MemError`'s shared/frozen message).
- **Overflow-safe alignment check:** `is_aligned_to` guards `addr.checked_add(offset)` and returns `false` for `align == 0` or non-power-of-two `align`.

## Connections

- Source: [shared_buffer.rs](../../../crates/bopix-mem/src/shared_buffer.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`), [raw_buffer.md](./raw_buffer.md) (`RawBuffer`, `BufferBacking`, `ExternalBufferOwner`), [governor.md](./governor.md) (`MemoryGovernor`), [pool.md](./pool.md) (`PoolCore`), and transitively [export_guard.md](./export_guard.md) (via `RawBuffer::export_state()`)
- Used by: [lib.md](./lib.md)
