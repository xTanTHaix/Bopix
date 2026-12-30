---
title: "crates/bopix-simd/src/ieee_ctx.rs"
crate: bopix-simd
source: crates/bopix-simd/src/ieee_ctx.rs
source_sha256: b43049ddc639
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Provides scoped IEEE 754 floating-point exception policies (`Ignore`, `Warn`, `Raise`) and sticky exception flags packed into a single 16-bit word (`policy | (flags << 8)`). State is thread-local under `std` and process-wide atomic under `no_std`, and `IeeeErrorGuard` restores both policy and prior sticky flags on drop to prevent inner-scope leakage (trap `N31`).

## Inputs & Outputs

- `pub struct IeeeFlags(u8)` (`Copy, Clone, Eq, PartialEq, Hash, Debug, Default`):
  - Constants: `NONE = 0`, `DIVIDE_BY_ZERO = 1 << 0`, `OVERFLOW = 1 << 1`, `UNDERFLOW = 1 << 2`, `INVALID = 1 << 3`, `ALL = 0x0F`.
  - `const` methods: `from_bits_truncate(u8) -> Self`, `from_bits(u8) -> Option<Self>`, `bits(self) -> u8`, `is_empty(self) -> bool`, `contains(self, Self) -> bool`, `intersects(self, Self) -> bool`, `union(self, Self) -> Self`.
- `pub enum ErrAction` (`#[repr(u8)]`, default `Ignore`): `Ignore = 0`, `Warn = 1`, `Raise = 2`.
- `pub struct IeeeErrorPolicy` (`Copy, Clone, Eq, PartialEq, Debug, Default`): public fields `divide_by_zero`, `overflow`, `underflow`, `invalid` (each `ErrAction`). Presets: `IGNORE_ALL`, `WARN_ALL`, `RAISE_ALL`.
- `pub struct IeeeErrorGuard` (`#[derive(Debug)]`): RAII guard storing `previous_policy` and `previous_flags`; restores both in `Drop`.
- `pub fn enter_ieee_policy(policy: IeeeErrorPolicy) -> IeeeErrorGuard`: atomically clears sticky flags and installs `policy`, returning a guard that restores prior `(policy, flags)`.
- `pub fn current_ieee_flags() -> IeeeFlags`: reads the current sticky flag byte.
- `pub fn clear_ieee_flags()`: clears only the high flag byte (`& 0x00FF`) while preserving the policy byte.
- `pub fn record_ieee_flag(op: &'static str, flag: u8) -> Result<(), SimdError>`: sets the sticky bit and returns `Err(SimdError::IeeeException { op, flags: flag })` (`E0601`) if the active action for `flag` is `ErrAction::Raise`. Rejects invalid masks with `SimdError::InvalidFloatFormatParam` (`E0608`).
- `pub(crate) fn policy_records_flags() -> bool`: returns `true` when any of the four exception classes is not `ErrAction::Ignore`.

## Algorithm & Dataflow

- **Packed word layout (`u16` little-endian `[policy_byte, flag_byte]`):**
  - Low byte (`policy_byte`): 2 bits per class (`divide_by_zero` at bits `0..2`, `overflow` at `2..4`, `underflow` at `4..6`, `invalid` at `6..8`). Unrecognized 2-bit pattern `0b11` decodes to `ErrAction::Ignore`.
  - High byte (`flag_byte`): 4 sticky flag bits masked with `IeeeFlags::ALL` (`0x0F`).
- **Storage backend:**
  - `std`: `std::thread_local!` `core::cell::Cell<u16>` initialized to `0`.
  - `no_std`: `static IEEE_STATE: AtomicU16 = AtomicU16::new(0)` using `Acquire` loads, `AcqRel` `swap` in `enter_ieee_policy`/drop, `fetch_and(0x00FF, AcqRel)` in `clear_ieee_flags`, and `fetch_or(flag_mask, AcqRel)` in `record_ieee_flag`.
- **Single-bit validation in `record_ieee_flag`:** checks `flag == 0 || (flag & !IeeeFlags::ALL) != 0 || (flag & (flag - 1)) != 0` before touching `IEEE_STATE`.
- **Complexity:** O(1) time and O(1) stack space; zero allocation.

```mermaid
flowchart LR
    enter["enter_ieee_policy(policy)"]
    rec["record_ieee_flag(op, flag)"]
    valid{"Single defined bit?"}
    state["IEEE_STATE (u16: policy | flags << 8)"]
    action{"policy.action_for(flag)"}
    ok["Ok(()) (sticky bit recorded)"]
    err_raise["Err(IeeeException E0601)"]
    err_arg["Err(InvalidFloatFormatParam E0608)"]
    drop_g["IeeeErrorGuard::drop()"]

    enter -- "swap(policy, NONE)" --> state
    rec --> valid
    valid -- "no" --> err_arg
    valid -- "yes" --> state
    state --> action
    action -- "Ignore / Warn" --> ok
    action -- "Raise" --> err_raise
    drop_g -- "swap(prev_policy, prev_flags)" --> state
```

## Invariants & Edge Cases

- **Trap `N31` isolation:** `enter_ieee_policy` clears sticky flags on entry so the inner scope starts clean; `IeeeErrorGuard::drop` restores both `previous_policy` and `previous_flags` atomically, so inner exceptions never leak into the outer scope even during stack unwinding.
- **Error-code separation:** Invalid `flag` masks (`0`, undefined bits like `0x10`, or multi-bit masks like `0x03`) return `SimdError::InvalidFloatFormatParam` (`E0608`) rather than `IeeeException` (`E0601`) to avoid conflating API misuse with arithmetic exceptions.
- **Dispatch interaction:** `policy_records_flags()` checks whether *any* class is `Warn` or `Raise` (not only `Raise`), causing [dispatch.md](./dispatch.md) to run pre-check passes and scalar lanes on `div`/`sqrt`/`exp`/`log` and checked scalar transcendentals.
- **Atomic `clear_ieee_flags`:** Masks with `0x00FF` so clearing sticky flags under `no_std` cannot clobber concurrent policy updates.
- **`no_std` concurrency limit:** Under `no_std`, `IEEE_STATE` is process-wide; nested `IeeeErrorGuard` scopes assume single-threaded nesting.
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).
- **Unit tests (4):** `raise_returns_exact_flag_bit`, `nested_guard_restores_policy_and_sticky_flags`, `policy_encoding_round_trips_all_actions`, and `invalid_flag_masks_are_rejected`.

## Connections

- Source: [ieee_ctx.rs](../../../crates/bopix-simd/src/ieee_ctx.rs)
- Calls / uses: `bopix_error::SimdError` ([types.md](../bopix-error/types.md)), `core::sync::atomic::{AtomicU16, Ordering}` (`no_std`)
- Used by: [lib.md](./lib.md) (re-exports 8 public items), [dispatch.md](./dispatch.md) (`IeeeFlags`, `policy_records_flags`, `record_ieee_flag`), [transcendental.md](./transcendental.md) (`IeeeFlags`, `record_ieee_flag`)
