---
title: structured.rs — C-Aligned & Packed Record Layouts
crate: bopix-dtype
source: crates/bopix-dtype/src/structured.rs
source_sha256: d252154c1248
status: active
phase: P1
last_updated: 2026-12-28
---

> **Lead Paragraph:** [structured.rs](../../../crates/bopix-dtype/src/structured.rs) builds immutable `StructLayout` descriptors for composite record dtypes, supporting both natural C-style alignment with tail padding and packed zero-padding layouts up to a nesting ceiling of `MAX_STRUCT_DEPTH = 16`.

## Inputs & Outputs

- **Constant**: `MAX_STRUCT_DEPTH: usize = 16`.
- **`StructField`**: `{ name: String, offset: usize, dtype: DType }`.
- **`StructLayout`**: Immutable record descriptor shared via `Arc<StructLayout>` inside `DType::Structured`.
- **Methods**:
  - `StructLayout::from_fields(fields: Vec<(String, DType)>, packed: bool) -> Result<Self, DTypeError>`.
  - `fields(&self) -> &[StructField]`, `field(&self, name: &str) -> Option<&StructField>`.
  - `item_size(&self) -> usize`, `align(&self) -> usize`, `is_packed(&self) -> bool`, `depth(&self) -> usize`.
  - `pub(crate) with_byte_order(&self, order: ByteOrder) -> Self`.

## Algorithm & Dataflow

```mermaid
flowchart TD
    IN["fields: Vec<(String, DType)>, packed: bool"] --> EMP{"fields.is_empty()?"}
    EMP -- "Yes" --> E1["Err(EmptyStructLayout)"]
    EMP -- "No" --> LOOP["For each (name, dtype)"]
    LOOP --> DUP{"Duplicate name?"}
    DUP -- "Yes" --> E2["Err(DuplicateStructField)"]
    DUP -- "No" --> STR{"StringUtf8 or item_size() == None?"}
    STR -- "Yes" --> E3["Err(NonScalarDType)"]
    STR -- "No" --> ALN{"align == 0 or !is_power_of_two()?"}
    ALN -- "Yes" --> E4["Err(InvalidStructAlignment)"]
    ALN -- "No" --> OFF["offset = packed ? cursor : align_up(cursor, align)"]
    OFF --> ADV["cursor = offset.checked_add(size); update max_align & max_child_depth"]
    ADV --> DEP{"max_child_depth + 1 > 16?"}
    DEP -- "Yes" --> E5["Err(NestedStructTooDeep)"]
    DEP -- "No" --> TAIL["item_size = packed ? cursor : align_up(cursor, max_align)"]
    TAIL --> OK["Ok(StructLayout)"]
```

- `align_up(offset, align)` computes `rem = offset % align` and returns `offset.checked_add(align - rem)` when `rem != 0`, avoiding overflow near `usize::MAX`.
- `with_byte_order` clones field metadata and rewrites each field's `DType` recursively while preserving exact field `offset`, `item_size`, `align`, `packed`, and `depth`.
- **Complexity**:
  - `from_fields`: `O(F^2)` time for duplicate-name checking (linear scan over `built`), `O(F)` space for `F` fields in the record.
  - `field(name)`: `O(F)` linear lookup.
  - `item_size`, `align`, `is_packed`, `depth`: `O(1)`.

## Invariants & Edge Cases

- Empty field lists return `DTypeError::EmptyStructLayout`.
- Duplicate field names return `DTypeError::DuplicateStructField`.
- Nested `DType::StringUtf8` fields are explicitly rejected in Phase 1 with `DTypeError::NonScalarDType`.
- Sub-byte fields (`item_size() == None`) are rejected with `DTypeError::NonScalarDType`.
- Power-of-two alignment is verified per field; invalid values return `DTypeError::InvalidStructAlignment`.
- Nesting depth is `1` for flat records and capped at `MAX_STRUCT_DEPTH = 16` to prevent recursive stack overflow during `Display`, `with_byte_order`, or `swap_element_bytes`.
- Packed layouts keep `align == 1` and omit inter-field and tail padding.

## Connections

- Uses [byte_order.md](./byte_order.md) and [dtype.md](./dtype.md).
- Wrapped in `Arc<StructLayout>` by [dtype.md](./dtype.md) (`DType::Structured`) and traversed recursively by [endian.md](./endian.md).
