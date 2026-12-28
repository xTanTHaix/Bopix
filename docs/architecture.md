---
title: "Bopix v0.1.0 Architecture Overview"
crate: workspace
status: active
phase: P1+P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** `bopix` v0.1.0 is a pure-Rust N-D array, quantized storage, and numerical computing engine built around a `#![no_std] + alloc`, zero-external-crate core (Edition 2024, MSRV `1.85.0`, strict IEEE 754-2019 / IEEE 1788-2015, zero fast-math, `overflow-checks = true` in both `dev` and `release`). Phases 1 and 2 are implemented across seven workspace crates (`59` source files), with `unsafe` quarantined strictly to four files in `bopix-mem`.

## 1. Crate Dependency Topology

Every core crate enforces zero external dependencies (including `[dev-dependencies]`), checked automatically by `scripts/check_invariants.py`. Note that `bopix-array` intentionally has no dependency on `bopix-quant`, and both `bopix-error` and `bopix-verified` sit cleanly at the leaf boundary.

```mermaid
flowchart TD
    ERR["bopix-error (P1)<br/>E0101..E0558, ASCII diagnostics<br/>#![no_std], #![forbid(unsafe_code)]"]
    MEM["bopix-mem (P1)<br/>64 B align, TLSF-8 pool, COW, ExportLease<br/>unsafe quarantined: 4 files"]
    DT["bopix-dtype (P1)<br/>24 ScalarKinds, FP8 LUTs, f16 lzcnt, Struct/SSO<br/>#![no_std], #![forbid(unsafe_code)]"]
    QT["bopix-quant (P1)<br/>SWAR int2/int4/uint4/fp8, NibbleInterleaved<br/>#![no_std], #![forbid(unsafe_code)]"]
    AR["bopix-array (P1+P2)<br/>NdArray, INLINE_RANK=8, Overlap L1-L3, assign<br/>#![no_std], #![forbid(unsafe_code)]"]
    VF["bopix-verified (P2)<br/>EFT, IEEE 1788 IntervalF64, DD128<br/>#![no_std], #![forbid(unsafe_code)]"]
    IT["bopix-iter (P2)<br/>CoalescedPlan, 3-speed dispatch, ufunc, stencil<br/>#![no_std], #![forbid(unsafe_code)]"]

    MEM --> ERR
    DT --> ERR
    VF --> ERR
    QT --> ERR
    QT --> MEM
    QT --> DT
    AR --> ERR
    AR --> MEM
    AR --> DT
    IT --> ERR
    IT --> MEM
    IT --> DT
    IT --> AR
    IT --> VF
```

## 2. Workspace Invariants & Safety Firewall

| Invariant | Enforcement Mechanism |
| :--- | :--- |
| Rust Edition / MSRV | Edition `2024`, `rust-version = "1.85"` verified on real `rustc 1.85.0` locally and in CI |
| Zero External Core Crates | `scripts/check_invariants.py` + `deny.toml` (`crates/bopix-py` in Phase 8 is the sole planned binding exception) |
| `#![no_std]` + `alloc` | `--no-default-features --target wasm32-unknown-unknown` check on `1.85.0` and `stable` |
| `unsafe` Quarantine | Strictly 4 files in `bopix-mem/src/`: `aligned_alloc.rs`, `raw_buffer.rs`, `shared_buffer.rs`, `sync.rs`; all other 6 crates declare `#![forbid(unsafe_code)]` |
| Overflow & Panic Hygiene | `overflow-checks = true` in `[profile.dev]` and `[profile.release]`; `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `print_stdout`, `print_stderr` denied via workspace Clippy lints |
| Floating-Point Determinism | Strict IEEE 754-2019 / IEEE 1788-2015, zero fast-math, no `-fp-contract=fast`, portable pure-Rust EFT / `isqrt_u128` fallbacks when `core` lacks `mul_add`/`sqrt` |

## 3. End-to-End Dataflow (Allocation → Execution → Export)

```mermaid
flowchart LR
    G["MemoryGovernor<br/>(budget + Weak evictor)"] --> P["PoolCore<br/>(TLSF-8 + IntrusiveFreeStack)"]
    P --> R["RawBuffer<br/>(64 B aligned, zero-init opt)"]
    R --> S["SharedBuffer<br/>(COW + AtomicExportState)"]
    S --> A["NdArray<br/>(INLINE_RANK=8 LayoutDims + Flags)"]
    D["DType / ScalarKind<br/>(wire IDs, DLPack, endian)"] --> A
    A --> O["Overlap L1-L3<br/>(Span / Stein GCD / IntervalTree)"]
    O --> I["bopix-iter<br/>(0-alloc contig / WriteLease / L1 tile)"]
    V["bopix-verified<br/>(IntervalF64 / DD128)"] --> I
    I --> OUT["Result NdArray or<br/>in-place exclusive WriteLease"]
    S --> E["ExportLease<br/>(frozen / rw export guard)"]
```

## 4. Crate Directory & Key Entry Modules

| Crate | Phase | Safety | Wiki Entry | Core Responsibility |
| :--- | :---: | :---: | :--- | :--- |
| `bopix-error` | P1 | `forbid(unsafe)` | [bopix-error/README.md](./crates/bopix-error/README.md) | Frozen `#[repr(u16)]` `ErrorCode` registry (`E0101`–`E0558`, `78` variants), domain error enums, ASCII caret diagnostics |
| `bopix-mem` | P1 | `4` `unsafe` files | [bopix-mem/README.md](./crates/bopix-mem/README.md) | `64 B` allocator, `IntrusiveFreeStack` TLSF-8 pool, `MemoryGovernor` (`Weak` evictor), `AtomicExportState`, COW `SharedBuffer`, `ExportLease`, TTAS `SpinMutex` |
| `bopix-dtype` | P1 | `forbid(unsafe)` | [bopix-dtype/README.md](./crates/bopix-dtype/README.md) | `24` `ScalarKind` wire IDs & DLPack mapping, `1 KiB` FP8 LUTs & `lzcnt` `f16` RNE, byte-order swap, NEP 50 promotion, casting, `16 B` SSO `StringSlot`, structured layouts |
| `bopix-quant` | P1 | `forbid(unsafe)` | [bopix-quant/README.md](./crates/bopix-quant/README.md) | Sub-byte `int2`/`int4`/`uint4`/`fp8` SWAR `u64` packing, zero-div/mod `NibbleInterleaved` GEMM panels, fused magic-bias RNE quantization |
| `bopix-array` | P1+P2 | `forbid(unsafe)` | [bopix-array/README.md](./crates/bopix-array/README.md) | `NdArray`, `INLINE_RANK = 8` `LayoutDims`, broadcasting, slicing/indexing, manipulation, setops, bitwise, `StringArena`, L1–L3 Diophantine overlap & directional safe `assign_subview` |
| `bopix-verified` | P2 | `forbid(unsafe)` | [bopix-verified/README.md](./crates/bopix-verified/README.md) | Bit-level IEEE utilities (`next_up`/`next_down`, `sqrt_residual`), unscaled Dekker EFT, 9 sign-class `IntervalF64` (IEEE 1788-2015), `DD128` (`hi + lo`) |
| `bopix-iter` | P2 | `forbid(unsafe)` | [bopix-iter/README.md](./crates/bopix-iter/README.md) | `CoalescedPlan`, 3-speed dispatch, zero-alloc contiguous & `WriteLease` ufunc fast paths, 8 canonical reduction lanes, `accumulate_contig_prefix` fiber scan, halo stencils |

## 5. ErrorCode Allocation Ranges (`#[repr(u16)]`, `E{:04}`)

| Range | Crate | Status |
| :--- | :--- | :--- |
| `101..=199` | `bopix-mem` (`MemError`) | Active (`E0101`–`E0110`) |
| `201..=299` | `bopix-array` (`ArrayError`) | Active (`E0201`–`E0226`) |
| `301..=399` | `bopix-dtype` (`DTypeError`) | Active (`E0301`–`E0313`) |
| `401..=499` | `bopix-quant` (`QuantError`) | Active (`E0401`–`E0410`) |
| `501..=549` | `bopix-iter` (`IterError`) | Active (`E0501`–`E0511`) |
| `551..=599` | `bopix-verified` (`VerifiedError`) | Active (`E0551`–`E0558`) |

Detailed variant mappings live in [codes.md](./crates/bopix-error/codes.md) and [types.md](./crates/bopix-error/types.md).

## 6. Maintenance Protocol (Keeping `docs/` Drift-Free)

- Every source file under `crates/*/src/**/*.rs` maps 1-to-1 to a Markdown page under `docs/crates/<crate>/<module>.md` and is registered in [index.md](./index.md).
- Cite functions, structs, traits, and enums by **symbol name** plus relative source link rather than brittle line numbers.
- Each module page records `source_sha256` (first 12 hex characters of the source file's SHA-256) in YAML frontmatter. Run `python scripts/check_docs.py --warn-stale` to verify zero broken links, full file coverage, zero raw wikilinks, and identify any edited `.rs` files needing doc refreshes.
- Detailed API signatures and docstrings remain single-source-of-truth inside `rustdoc` (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`).
