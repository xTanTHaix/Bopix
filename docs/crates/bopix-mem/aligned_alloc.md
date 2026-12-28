---
title: "crates/bopix-mem/src/aligned_alloc.rs"
crate: bopix-mem
source: crates/bopix-mem/src/aligned_alloc.rs
source_sha256: 1a8999c357a7
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Quarantined 64-byte-aligned allocator module providing strict-provenance zero-byte sentinels, overflow-checked alignment rounding, the uniquely owned `OwnedBlock` heap wrapper, and the zero-allocation `IntrusiveFreeStack` used by the buffer pool. It is one of four files in `bopix-mem` permitted to contain `unsafe` code.

## Inputs & Outputs

### Public API (re-exported by [lib.md](./lib.md))

- `pub const BUFFER_ALIGN: usize = 64`: cache-line and AVX-512 alignment mandate.
- `pub const MAX_ALLOC_BYTES: usize = (isize::MAX as usize) & !(BUFFER_ALIGN - 1)`: largest 64-byte-aligned allocation size that satisfies Rust's `isize::MAX` `Layout` and slice object-size invariant.
- `pub const fn dangling_aligned_ptr() -> NonNull<u8>`: returns `core::ptr::without_provenance_mut::<u8>(BUFFER_ALIGN)` wrapped in `NonNull::new_unchecked`. Must never be passed to `dealloc`.
- `pub fn align_up_64(bytes: usize) -> Result<usize, MemError>`: returns `Ok(0)` for `0`, otherwise rounds up to the next multiple of `64`. Returns `MemError::SizeOverflow` (`E0101`) on `usize` overflow or `MemError::ExceedsIsizeMax` (`E0102`) when the rounded size exceeds `MAX_ALLOC_BYTES`.

### Crate-Internal API

- Private helper `fn aligned_layout(capacity: usize) -> Result<Layout, MemError>`: rejects `capacity == 0` or misaligned `capacity` with `MemError::InvalidAlignment` (`E0103`), rejects `capacity > MAX_ALLOC_BYTES` with `MemError::ExceedsIsizeMax` (`E0102`), and builds `Layout::from_size_align(capacity, BUFFER_ALIGN)`.
- `pub(crate) struct OwnedBlock { ptr: NonNull<u8>, capacity: usize }` (implements `Send`, `Sync`, `Drop`):
  - `empty() -> Self`
  - `allocate(requested_bytes: usize, zeroed: bool) -> Result<Self, MemError>`: rounds via `align_up_64`, returns `empty()` for `0`, else calls `allocate_exact`.
  - `allocate_exact(capacity: usize, zeroed: bool) -> Result<Self, MemError>`: calls `alloc_zeroed` or `alloc`; returns `MemError::OutOfMemory` (`E0104`) on null pointer.
  - `as_ptr(&self) -> *const u8`, `capacity(&self) -> usize`
  - `into_raw_parts(self) -> (NonNull<u8>, usize)` (uses `ManuallyDrop` to skip `Drop`)
  - `unsafe fn from_raw_parts(ptr: NonNull<u8>, capacity: usize) -> Self`
  - `fill_prefix(&mut self, len: usize, fill_byte: u8)`, `copy_from_prefix(&mut self, bytes: &[u8])`, `zero_prefix(&mut self, len: usize)`
  - `#[cfg(test)] as_slice(&self, len: usize) -> &[u8]`
- `pub(crate) struct IntrusiveFreeStack { head: Option<NonNull<FreeNode>>, len: usize }` (implements `Send`, `Drop`):
  - `new() -> Self`, `len(&self) -> usize`
  - `push(&mut self, block: OwnedBlock)`
  - `pop(&mut self, capacity: usize, zero_header: bool) -> Option<OwnedBlock>`
- Private `#[repr(C)] struct FreeNode { next: Option<NonNull<FreeNode>> }`: embedded at byte offset `0` of idle `>= 64 B` blocks.

## Algorithm & Dataflow

```mermaid
flowchart LR
    req["requested_bytes"]
    align["align_up_64"]
    empty["OwnedBlock::empty (dangling sentinel)"]
    alloc["alloc / alloc_zeroed (64 B Layout)"]
    owned["OwnedBlock"]
    push["IntrusiveFreeStack::push (writes FreeNode at offset 0)"]
    pop["IntrusiveFreeStack::pop (reads FreeNode, optional zero_header)"]
    drop_blk["Drop: dealloc(ptr, aligned_layout(capacity))"]

    req --> align
    align -- "0" --> empty
    align -- "> 0" --> alloc --> owned
    owned -- "into_raw_parts" --> push
    push --> pop
    pop -- "from_raw_parts" --> owned
    owned -- "capacity > 0" --> drop_blk
```

- **Raw initialization:** `fill_prefix` uses `core::ptr::write_bytes` and `copy_from_prefix` uses `core::ptr::copy_nonoverlapping` so uninitialized memory returned by `alloc` is never materialized as `&mut [u8]`.
- **Intrusive freelist:** `push` decomposes `OwnedBlock` via `into_raw_parts`, casts `ptr` to `NonNull<FreeNode>`, and writes `{ next: prev_head }` directly into bytes `[0..size_of::<FreeNode>()]`. `pop` reads `FreeNode`, advances `head`, reconstructs `OwnedBlock` with the caller-supplied bin `capacity`, and optionally zeroes the header bytes (`zero_header == true`) so internal heap pointers never leak.
- **Complexity & Layout:** `align_up_64`, `dangling_aligned_ptr`, `push`, and `pop` are O(1) time and O(1) extra space with zero secondary heap allocation. `OwnedBlock` and `IntrusiveFreeStack` are each 2 words (`size_of == 2 * size_of::<usize>()`).

## Invariants & Edge Cases

- `#![allow(unsafe_code)]` (quarantined module).
- **Strict provenance:** `dangling_aligned_ptr` uses `core::ptr::without_provenance_mut(64)`. `IntrusiveFreeStack` stores `Option<NonNull<FreeNode>>` pointers directly inside idle blocks instead of casting pointers to `usize`, preserving provenance under Miri.
- **Zero-byte guard:** `OwnedBlock::drop` returns early when `capacity == 0`, preventing `dealloc` on the dangling sentinel. After deallocation, it resets `capacity = 0` and `ptr = dangling_aligned_ptr()`.
- **Precondition panics:** `fill_prefix` and `copy_from_prefix` assert `len <= self.capacity`. `IntrusiveFreeStack::push` asserts `cap >= BUFFER_ALIGN && cap >= size_of::<FreeNode>()`. `IntrusiveFreeStack::drop` runs `debug_assert_eq!(self.len, 0)` so callers (namely `PoolCore::drop`) must drain all blocks before dropping the stack.
- **`unsafe` safety invariants:**
  - `OwnedBlock` uniquely owns its allocation (`Send`, `Sync`).
  - `from_raw_parts` requires `ptr` to come from `OwnedBlock` with identical `capacity` (or `dangling_aligned_ptr()` when `capacity == 0`) with no aliasing or prior free.
  - `aligned_layout` guarantees matching `(size, 64)` `Layout` between allocation and `dealloc`.
  - `IntrusiveFreeStack` assumes all pushed blocks share the bin's fixed `capacity` passed back to `pop`.
  - `as_slice` (test-only) assumes `[0..len]` is initialized and `len <= self.capacity <= MAX_ALLOC_BYTES <= isize::MAX`.
- **Overflow protection:** `align_up_64` uses `checked_add(BUFFER_ALIGN - 1)` and checks `rounded > MAX_ALLOC_BYTES` before returning.

## Connections

- Source: [aligned_alloc.rs](../../../crates/bopix-mem/src/aligned_alloc.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`)
- Used by: [lib.md](./lib.md), [governor.md](./governor.md), [pool.md](./pool.md), [raw_buffer.md](./raw_buffer.md)
