---
title: byte_order.rs — Endianness Tag
crate: bopix-dtype
source: crates/bopix-dtype/src/byte_order.rs
source_sha256: ec181fa202d3
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [byte_order.rs](../../../crates/bopix-dtype/src/byte_order.rs) defines `ByteOrder`, a 1-byte `#[repr(u8)]` enum representing little-endian (`<`) and big-endian (`>`) byte ordering following NumPy prefix conventions, along with a compile-time `NATIVE` constant.

## Inputs & Outputs

- **`ByteOrder`** (`#[repr(u8)]`):
  - `ByteOrder::Little = 0` — least-significant byte first (`'<'`).
  - `ByteOrder::Big = 1` — most-significant byte first (`'>'`).
- **Associated constant**: `ByteOrder::NATIVE` — resolved at compile time via `#[cfg(target_endian = "little")]` or `#[cfg(target_endian = "big")]`.
- **Methods & traits**:
  - `ByteOrder::as_char(self) -> char` (`const`) — returns `'<'` or `'>'`.
  - `ByteOrder::is_native(self) -> bool` (`const`) — returns `true` iff `self` equals `Self::NATIVE`.
  - `Default` — returns `Self::NATIVE`.
  - `core::fmt::Display` — writes the single prefix character (`<` or `>`).

## Algorithm & Dataflow

All operations compile to constant-folded comparisons or immediate returns:

- `ByteOrder::is_native` uses an explicit `matches!((self, Self::NATIVE), ...)` pair in `const fn` context (because `PartialEq::eq` is not `const`).
- No heap allocation, branching tables, or runtime endian probes are emitted.
- **Complexity**: Time `O(1)`, space `O(1)` (`size_of::<ByteOrder>() == 1`).

## Invariants & Edge Cases

- Discriminants are fixed (`Little = 0`, `Big = 1`) for deterministic serialization and hashing.
- Targets with neither `little` nor `big` `target_endian` fail compilation because `ByteOrder::NATIVE` has no fallback arm (preventing silent miscompilation on hypothetical mixed-endian targets).
- Single-byte and sub-byte `ScalarKind` values normalize their `ByteOrder` to `Little` inside `DType`, not inside `ByteOrder` itself.

## Connections

- Consumed by [dtype.md](./dtype.md) (`DType::Scalar`), [promote.md](./promote.md) (`promote_with_weak`), and [structured.md](./structured.md) (`StructLayout::with_byte_order`).
- Paired with runtime swapping routines in [endian.md](./endian.md).
