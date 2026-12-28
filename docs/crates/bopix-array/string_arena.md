---
title: string_arena.rs — Append-Only COW UTF-8 String Arena
crate: bopix-array
source: crates/bopix-array/src/string_arena.rs
source_sha256: f4213a1f3137
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [string_arena.rs](../../../crates/bopix-array/src/string_arena.rs) implements `StringArena`, an append-only, copy-on-write UTF-8 backing store built on `bopix-mem::SharedBuffer`. It pairs with fixed 16-byte `bopix-dtype::StringSlot` descriptors (storing strings `<= 14 bytes` inline via SSO and longer strings as `(offset, len)` arena references) and supports bounds-checked resolution, validation, and garbage-collecting compaction.

## Inputs & Outputs

- **`StringArena`** (`#[derive(Clone)]`, custom `Debug` showing `used` and `capacity`):
  - Fields: `buf: SharedBuffer`, `used: usize`, `gov: Arc<MemoryGovernor>`.
  - `new(gov: Arc<MemoryGovernor>) -> Self`
  - `used_bytes(&self) -> usize`
  - `ptr_eq(&self, other: &Self) -> bool` — compares both `buf.ptr_eq` and `used`.
  - `intern(&mut self, value: &str) -> Result<StringSlot, ArrayError>`
  - `resolve_owned(&self, slot: &StringSlot, element_index: usize) -> Result<Option<String>, ArrayError>`
  - `validate_slot_bytes(&self, slot_bytes: &[u8], element_index: usize) -> Result<(), ArrayError>`
  - `compact(&self, slots: &[StringSlot]) -> Result<(Self, Vec<StringSlot>), ArrayError>`
  - `governor(&self) -> &Arc<MemoryGovernor>`

## Algorithm & Dataflow

1. **`intern`:**
   - Calls `StringSlot::try_inline(value)` first; strings up to 14 UTF-8 bytes return an inline SSO slot without touching the backing buffer or `MemoryGovernor`.
   - For longer strings, computes `needed = self.used + value.len()` with checked `usize` math, grows `buf` via `ensure_capacity` (doubling capacity from a minimum of 64 bytes), acquires `buf.make_unique_write()` (COW clone if shared), copies UTF-8 bytes into `w[start..needed]`, advances `self.used`, and constructs `StringSlot::arena_ref(start, len)`.
2. **`resolve_owned` / `validate_slot_bytes`:**
   - Acquires a `ReadLease`, slices `active = &lease[..self.used.min(lease.len())]`, and delegates bounds and UTF-8 checking to `StringSlot::resolve`.
3. **`compact`:**
   - Creates a fresh empty `StringArena`, resolves every slot in `slots` against `self`, re-interns non-null strings into the fresh arena (dropping dead/unreferenced payloads), and returns `(fresh_arena, remapped_slots)`.
- **Complexity:**
  - `intern`: `O(value.len())` amortized (`O(used + value.len())` on buffer doubling or COW clone).
  - `resolve_owned` / `validate_slot_bytes`: `O(len)` for UTF-8 validation.
  - `compact`: `O(total_live_bytes + slots.len())`.

## Invariants & Edge Cases

- **Active Prefix Slice:** Resolution always restricts the buffer view to `self.used.min(lease.len())`, ensuring uninitialized/unused tail capacity cannot be referenced by forged slots.
- **No Deduplication:** `intern` is strictly append-only (no hash table); repeated long strings append new copies until `compact` is invoked (and `compact` also preserves append order without deduplicating).
- **`ptr_eq` Checks Both Pointer and Length:** Two views sharing the same buffer after one appends new strings return `ptr_eq == false` if their `used` byte counts differ.
- **Invalid Slot Bytes:** `validate_slot_bytes` rejects any slice whose length differs from `STRING_SLOT_SIZE` (`16`).
- **Governor Accounting:** Growth allocates via `SharedBuffer::alloc_zeroed(grown, &self.gov)`, enforcing the configured memory budget.

## Connections

- Owned optionally by [ndarray.md](./ndarray.md) (`NdArray.string_arena`, `to_strings`, `compact_strings`, `from_raw_bytes_checked`).
- Constructed by [factories.md](./factories.md) (`zeros`, `from_str_slice`, `diag`), [manip.md](./manip.md) (`concat_strings`), and re-interned cross-arena by [assign.md](./assign.md) (`copy_strings_cross_arena`).
- Read by [setops.md](./setops.md) (`extract_sort_keys`) for string sorting/comparison.
- Re-exported in [lib.md](./lib.md).
