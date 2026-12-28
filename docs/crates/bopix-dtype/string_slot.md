---
title: string_slot.rs — 16-Byte POD SSO String Slot
crate: bopix-dtype
source: crates/bopix-dtype/src/string_slot.rs
source_sha256: 61f3adef93a9
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [string_slot.rs](../../../crates/bopix-dtype/src/string_slot.rs) defines `StringSlot`, a fixed 16-byte little-endian POD (`#[repr(transparent)]`) wrapper enabling strided `StringDType` arrays with inline small-string optimization (`<= 14` UTF-8 bytes), 56-bit arena references, and canonical null sentinels.

## Inputs & Outputs

- **Constants**:
  - `STRING_SLOT_SIZE: usize = 16`.
  - `MAX_INLINE_STR_LEN: usize = 14`.
- **`StringSlot([u8; 16])`**: `Copy + Clone + Eq + PartialEq + Hash + Debug`, `#[repr(transparent)]`.
- **`StringSlotDecoded<'a>`**: `Null`, `Inline(&'a str)`, or `ArenaRef { offset: u64, len: u64 }`.
- **Methods**:
  - `empty() -> Self` (`const`), `null() -> Self` (`const`), `from_bytes([u8; 16]) -> Self` (`const`), `to_bytes(self) -> [u8; 16]` (`const`).
  - `try_inline(s: &str) -> Option<Self>` — returns `None` when `s.len() > 14`.
  - `arena_ref(offset: u64, len: u64) -> Option<Self>` — returns `None` when `len >= (1u64 << 56)`.
  - `decode(&self, element_index: usize) -> Result<StringSlotDecoded<'_>, ArrayError>`.
  - `resolve<'a>(&'a self, arena_bytes: &'a [u8], element_index: usize) -> Result<Option<&'a str>, ArrayError>`.

## Algorithm & Dataflow

### 16-Byte Wire Layout

| Variant | Bytes `0..=7` | Bytes `8..=14` | Tag Byte `[15]` |
| --- | --- | --- | --- |
| **Inline (`len` in `0..=14`)** | UTF-8 payload `[0..len]` | Remainder zero-padded `[len..15]` | `len` (`0x00..=0x0E`) |
| **Arena Reference** | `offset: u64` (LE) | 56-bit `len` (low 7 bytes of `u64` LE) | `0xFE` (`ARENA_TAG`) |
| **Null / Missing (`NA`)** | `0x00` | `0x00` | `0xFF` (`NULL_TAG`) |

```mermaid
flowchart LR
    T{"slot[15] (tag)"} -->|"0x00..=0x0E"| INL["Check slot[len..15] == 0, validate UTF-8 -> Inline(&str)"]
    T -->|"0xFE"| AR["Decode u64 offset + 56-bit len LE -> ArenaRef"]
    T -->|"0xFF"| NL["Check slot[0..15] == 0 -> Null"]
    T -->|"0x0F..=0xFD"| BAD["Err(ArrayError::InvalidStringSlot)"]
    AR --> RES["resolve: checked_add, slice arena, validate UTF-8"]
```

- **Complexity**: `O(1)` time and `O(1)` space for encode and `decode` (bounded by 16 bytes); `resolve` is `O(len)` for UTF-8 validation of an arena slice.

## Invariants & Edge Cases

- **Canonical zeroed padding**: Both `Inline` (`bytes[len..15]`) and `Null` (`bytes[0..15]`) require all unused bytes to be strictly `0x00` so equal slots always compare and hash identically. Violations return `ArrayError::InvalidStringSlot`.
- **Reserved tag range**: Tag bytes `0x0F..=0xFD` are rejected with `ArrayError::InvalidStringSlot`.
- **56-bit arena length cap**: `arena_ref` rejects `len >= 2^56` (returning `None`).
- **Bounds & overflow safety**: `resolve` converts `offset` and `len` with `usize::try_from`, computes `start.checked_add(byte_len)`, and slices with `arena_bytes.get(start..end)` before validating UTF-8.
- **Endian-invariant wire slot**: Always little-endian; `endian.rs` never swaps `StringUtf8` slots.

## Connections

- `STRING_SLOT_SIZE` is imported by [dtype.md](./dtype.md) for `DType::StringUtf8::item_size()`.
- Upstream error type: `bopix_error::ArrayError`.
