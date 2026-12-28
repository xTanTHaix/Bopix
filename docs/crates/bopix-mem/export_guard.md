---
title: "crates/bopix-mem/src/export_guard.rs"
crate: bopix-mem
source: crates/bopix-mem/src/export_guard.rs
source_sha256: 404d71973eab
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** Implements `AtomicExportState`, a lock-free single-word `AtomicUsize` state machine that prevents concurrent write/export aliasing and TOCTOU races on backing buffers. It packs write exclusivity, permanent read-only freezing, and an active export/read reference count into one atomic word with zero `unsafe` code.

## Inputs & Outputs

- `pub struct ExportStateSnapshot` (`#[derive(Copy, Clone, Eq, PartialEq, Debug)]`):
  - `pub writing: bool` (bit 0)
  - `pub frozen: bool` (bit 1)
  - `pub export_count: usize` (bits `2..`)
- `pub struct AtomicExportState(AtomicUsize)` (implements `Default` calling `new()`):
  - `pub const fn new() -> Self`: initializes state word to `0` (idle, unfrozen, 0 exports).
  - `pub fn snapshot(&self) -> ExportStateSnapshot`: single `Acquire` load decoding all three fields consistently.
  - `pub fn export_count(&self) -> usize`: `Acquire` load shifted right by 2.
  - `pub(crate) fn export_count_relaxed(&self) -> usize`: `Relaxed` load shifted right by 2 (for exclusive `Drop` paths).
  - `pub fn is_frozen(&self) -> bool`, `pub fn is_writing(&self) -> bool`: `Acquire` bit tests.
  - `pub fn freeze_readonly(&self)`: `fetch_or(FROZEN_BIT, AcqRel)` — permanent monotonic transition.
  - `pub fn try_begin_write(&self, operation: &'static str) -> Result<(), MemError>`: CAS `0 -> 0b01` (`AcqRel` / `Acquire`); returns `MemError::BufferExported` (`E0106`) on any non-zero state.
  - `pub fn end_write(&self)`: `fetch_and(!WRITING_BIT, Release)` with `debug_assert_ne!` that `WRITING_BIT` was set.
  - `pub fn try_begin_export_ro(&self) -> Result<(), MemError>`: CAS loop incrementing by `EXPORT_STEP` (4) while `WRITING_BIT == 0`; returns `MemError::BufferExported` (`E0106`) if writing or `MemError::ExportCountOverflow` (`E0107`) if `export_count >= MAX_EXPORTS`.
  - `pub fn end_export_ro(&self)`: `fetch_sub(EXPORT_STEP, AcqRel)` with `debug_assert!` against underflow.
  - `pub fn try_begin_export_rw(&self, operation: &'static str) -> Result<(), MemError>`: CAS `0 -> EXPORT_STEP | WRITING_BIT` (`0b101`, `AcqRel` / `Acquire`); returns `MemError::BufferExported` (`E0106`) otherwise.
  - `pub fn end_export_rw(&self)`: `fetch_and(!(EXPORT_STEP | WRITING_BIT), Release)` with `debug_assert_eq!`.
  - `#[cfg(test)] pub(crate) fn set_max_exports_for_test(&self)`: stores `MAX_EXPORTS << 2` (`SeqCst`).

## Algorithm & Dataflow

Bit layout of `AtomicExportState(AtomicUsize)`:

- Bit `0` (`WRITING_BIT = 0b01`): exclusive Rust writer or mutable external export is active.
- Bit `1` (`FROZEN_BIT = 0b10`): buffer is permanently frozen read-only.
- Bits `2..` (`EXPORT_STEP = 1 << 2`, `COUNT_MASK = !0b11`, `MAX_EXPORTS = usize::MAX >> 2`): count of active read/export leases (an RW export sets both `WRITING_BIT` and count `1`).

```mermaid
stateDiagram-v2
    [*] --> Idle: "0b00"
    Idle --> Writing: "try_begin_write (CAS 0 -> 0b01)"
    Writing --> Idle: "end_write (fetch_and !0b01)"
    Idle --> ExportedRW: "try_begin_export_rw (CAS 0 -> 0b101)"
    ExportedRW --> Idle: "end_export_rw (fetch_and !0b101)"
    Idle --> ExportedRO: "try_begin_export_ro (+4)"
    ExportedRO --> ExportedRO: "try_begin_export_ro (+4)"
    ExportedRO --> Idle: "end_export_ro (-4)"
    Idle --> Frozen: "freeze_readonly (fetch_or 0b10)"
    ExportedRO --> Frozen: "freeze_readonly (fetch_or 0b10)"
    Frozen --> FrozenRO: "try_begin_export_ro (+4)"
    FrozenRO --> Frozen: "end_export_ro (-4)"
```

- **Complexity & Layout:** Single `AtomicUsize` (1 machine word, zero heap allocation). Wait-free O(1) for `snapshot`, `freeze_readonly`, `try_begin_write`, `end_write`, `end_export_ro`, `try_begin_export_rw`, and `end_export_rw`. Lock-free CAS loop for `try_begin_export_ro`.

## Invariants & Edge Cases

- `#![no_std]` compatible (imports only `core::sync::atomic`). Contains **zero `unsafe` code**.
- **Mutual exclusion:** `try_begin_write` and `try_begin_export_rw` require the entire state word to be `0`, so they fail whenever `writing`, `frozen`, or `export_count > 0` holds. Conversely, `try_begin_export_ro` succeeds even when `frozen` is set, as long as `WRITING_BIT == 0`.
- **No wrap-around overflow:** `try_begin_export_ro` guards against both `(cur >> 2) >= MAX_EXPORTS` and `cur.checked_add(EXPORT_STEP)` returning `None`, ensuring `export_count` never wraps into `0` or corrupts flag bits.
- **Monotonic freeze:** No method clears `FROZEN_BIT`. Calling `freeze_readonly` while a writer holds `WRITING_BIT` sets `FROZEN_BIT` concurrently; once `end_write` clears `WRITING_BIT`, the buffer remains permanently frozen.
- **Atomic orderings:** Acquire/Release pairs (`AcqRel` / `Acquire` on state acquisition and `Release` / `AcqRel` on release) establish happens-before edges between writers and subsequent readers/writers. `export_count_relaxed` is used solely inside `RawBuffer::drop`, where final `Arc` drop already establishes happens-before.
- **Debug assertions:** `end_write`, `end_export_ro`, and `end_export_rw` assert valid prior state bits in debug builds.

## Connections

- Source: [export_guard.rs](../../../crates/bopix-mem/src/export_guard.rs)
- Calls / uses: [types.md](../bopix-error/types.md) (`MemError`), and in tests [codes.md](../bopix-error/codes.md) (`ErrorCode::MemExportCountOverflow`)
- Used by: [lib.md](./lib.md), [raw_buffer.md](./raw_buffer.md), and transitively [shared_buffer.md](./shared_buffer.md) (via `RawBuffer::export_state()`)
