---
title: "crates/bopix-simd/src/detect.rs"
crate: bopix-simd
source: crates/bopix-simd/src/detect.rs
source_sha256: 3fe9161e1d26
status: active
phase: P3
last_updated: 2026-12-31
---

> **Lead Paragraph:** Implements one-time CPU SIMD capability detection with atomic caching, compile-time fallback for `no_std` targets, Miri pinning to `SimdTier::Scalar`, and an RAII-scoped tier override (`with_simd_tier`) used by callers and tests to force specific backends safely.

## Inputs & Outputs

- `pub enum SimdTier` (`#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]`, `#[repr(u8)]`):
  - `Scalar = 1` (`"scalar"`)
  - `Sse42 = 2` (`"sse4.2"`)
  - `Avx2Fma = 3` (`"avx2+fma"`)
  - `Avx512 = 4` (`"avx512"`)
  - `Neon = 5` (`"neon"`)
  - `WasmSimd128 = 6` (`"wasm-simd128"`)
  - Method `pub const fn name(self) -> &'static str`.
- `pub fn detected_tier() -> SimdTier`: returns the cached highest usable tier (computed lazily via `detect_tier_uncached` and stored in `static CACHED_TIER: AtomicU8`).
- `pub const fn tier_name(tier: SimdTier) -> &'static str`: delegates to `tier.name()`.
- `pub fn is_tier_available(tier: SimdTier) -> bool`: validates whether `tier` can run on the current CPU and compiled feature set.
- `pub fn with_simd_tier<T, F: FnOnce() -> T>(tier: SimdTier, f: F) -> Result<T, SimdError>`: installs `tier` as the active override for the duration of `f` and restores the prior slot via `OverrideGuard::drop`. Returns `SimdError::UnsupportedArchTier { requested }` (`E0602`) without modifying state when `!is_tier_available(tier)`.
- `pub fn effective_tier() -> SimdTier`: returns the active override if non-zero and valid, otherwise `detected_tier()`.

## Algorithm & Dataflow

- **Cache slot:** `CACHED_TIER` starts at `0` ("not yet computed"). `detected_tier()` performs an `Acquire` load; on miss it computes `detect_tier_uncached()` and installs it with `compare_exchange(0, tier as u8, AcqRel, Acquire)`, returning the winning thread's value if beaten (with `.unwrap_or(SimdTier::Scalar)` on an unexpected byte).
- **Detection order (`detect_tier_uncached`):**
  - `cfg(miri)`: always `SimdTier::Scalar`.
  - `x86_64` with `std`: checks `avx512_supported()` -> `avx2 && fma` -> `sse4.2` -> `Scalar` using `std::is_x86_feature_detected!`.
  - `x86_64` without `std`: checks compile-time `target_feature` flags in the same order.
  - `aarch64`: always `SimdTier::Neon` (baseline on Rust `aarch64`).
  - `wasm32`: `SimdTier::WasmSimd128` if `cfg!(target_feature = "simd128")`, else `Scalar`.
  - Other architectures: `SimdTier::Scalar`.
- **`avx512_supported()`:** Requires `cfg!(feature = "avx512")` AND all five features: `avx512f`, `avx512bw`, `avx512vl`, `avx512dq`, and `avx2` (runtime CPUID under `std`, compile-time `target_feature` under `no_std`, `false` under Miri or non-`x86_64`).
- **Override slot (`TIER_OVERRIDE`):** `std::thread_local!` `Cell<u8>` under `std`; process-wide `AtomicU8` swapped with `AcqRel` under `no_std`. `OverrideGuard` restores `previous` in `Drop` (including unwind).
- **Complexity:** O(1) time and O(1) space; steady-state `effective_tier()` performs one `Cell::get` (or `Acquire` load) and one `Acquire` load from `CACHED_TIER`.

```mermaid
flowchart LR
    req["effective_tier()"]
    ov["load_override() (TLS Cell or AtomicU8)"]
    check{"raw != 0 and valid SimdTier?"}
    cache["CACHED_TIER (AtomicU8)"]
    probe["detect_tier_uncached() (CPUID / cfg / Scalar under Miri)"]
    out["SimdTier"]

    req --> ov --> check
    check -- "yes" --> out
    check -- "no" --> cache
    cache -- "hit" --> out
    cache -- "miss (0)" --> probe --> cache
```

## Invariants & Edge Cases

- **Unwind safety:** `OverrideGuard::drop` restores the previous override even if `f()` panics inside `with_simd_tier`.
- **Fail-fast validation:** `with_simd_tier` checks `is_tier_available(tier)` before touching `TIER_OVERRIDE`; unavailable tiers return `E0602` (`SimdError::UnsupportedArchTier`) leaving any outer override intact.
- **`Ord` caveat:** `SimdTier` derives `Ord` by discriminant (`Scalar < Sse42 < Avx2Fma < Avx512 < Neon < WasmSimd128`). In `is_tier_available`, `detected_tier() >= SimdTier::Avx2Fma` and `>= SimdTier::Sse42` are explicitly gated by `target_arch = "x86_64"`, where `Neon` and `WasmSimd128` are never returned.
- **`no_std` concurrency limit:** Without `std`, `TIER_OVERRIDE` is process-wide; nested `with_simd_tier` calls assume single-threaded scoping (unlike `std`, where overrides are per thread).
- **Miri safety:** Both `detect_tier_uncached()` and `is_tier_available()` pin execution to `SimdTier::Scalar` under `cfg(miri)`.
- **No `unsafe`:** Contains zero `unsafe` blocks; inherits `#![deny(unsafe_code)]` from [lib.md](./lib.md).

## Connections

- Source: [detect.rs](../../../crates/bopix-simd/src/detect.rs)
- Calls / uses: `core::sync::atomic::{AtomicU8, Ordering}`, `bopix_error::SimdError` ([types.md](../bopix-error/types.md))
- Used by: [lib.md](./lib.md) (re-exports all 6 public items), [arch/mod.md](./arch/mod.md) (`effective_tier`, `SimdTier`)
