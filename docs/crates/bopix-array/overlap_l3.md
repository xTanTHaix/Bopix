---
title: overlap_l3.rs — Layer-3 Bounded Diophantine Solver & Interval Index
crate: bopix-array
source: crates/bopix-array/src/overlap_l3.rs
source_sha256: 1842ad8a8010
status: active
phase: P2
last_updated: 2026-12-28
---

> **Lead Paragraph:** [overlap_l3.rs](../../../crates/bopix-array/src/overlap_l3.rs) extends the Phase 1 overlap guard with a deterministic, pure-`i128`, byte-width-aware positive linear Diophantine inequality solver (`DiophantineOracle`), stack-resident coalesced term storage (`StackVec<CoalescedTerm, 16>`, inline `[CoalescedTerm; 16]`), branch-free-modulo Stein binary GCD (`gcd_nonneg`), an `O(log min(c0, c1))` two-term solver, directional safe-copy classification (`directional_safe_copy`), and a strict-provenance per-buffer `IntervalOverlapIndex`.

## Inputs & Outputs

- **Constants & Config:**
  - `DEFAULT_SOLVER_MAX_NODES: usize = 10_000`
  - `STACK_TERMS: usize = 16` (covers two rank-8 arrays `8 + 8 = 16` on stack with zero heap allocations)
  - `DiophantineConfig { pub max_nodes: usize }`
- **Enums:**
  - `OpAccessPattern`: `Elementwise`, `NonElementwise`
  - `OverlapVerdict`: `Disjoint`, `ExactIdentical`, `ProvenOverlap { byte_a: usize, byte_b: usize }`, `UnknownBudgetExhausted { nodes_visited: usize }`
  - `OverlapDecision`: `Disjoint`, `ExactIdentical`, `ForwardSafe`, `BackwardSafe`, `MustStage`
- **Oracle & Free Function:**
  - `DiophantineOracle`: `with_config(DiophantineConfig)`, `default_oracle()`, `max_nodes()`, `analyze(&self, a, b) -> OverlapVerdict`, `decide_copy(&self, dst, src, pattern) -> OverlapDecision`; implements `Default` and `OverlapOracle`.
  - `check_overlap(a: &NdArray, b: &NdArray) -> OverlapStatus`
  - `directional_safe_copy(dst: &NdArray, src: &NdArray, pattern: OpAccessPattern) -> OverlapDecision` (`pub(crate)`)
- **Multi-Operand Interval Index:**
  - `BufferRegion { pub operand_id: usize, pub min_byte: usize, pub max_byte_excl: usize }`
  - `IntervalOverlapIndex`: `from_arrays(arrays: &[&NdArray]) -> Result<Self, ArrayError>`, `query_bbox_overlaps(&self, target) -> Vec<usize>`, `query_exact_overlaps(&self, target, arrays, oracle) -> Vec<usize>`.

## Algorithm & Dataflow

```mermaid
flowchart TD
    Start["DiophantineOracle::analyze(a, b)"] --> L12["check_overlap_l1_l2_with_spans(a, b)"]
    L12 -- Disjoint --> OutD["OverlapVerdict::Disjoint"]
    L12 -- ExactIdentical --> OutE["OverlapVerdict::ExactIdentical"]
    L12 -- MaybeOverlap --> Norm["normalize_terms -> StackVec&lt;Term, 16&gt;<br/>shift negative strides to min_off,<br/>substitute j' = (v-1) - j for B"]
    Norm --> Empty{"terms.is_empty()?"}
    Empty -- Yes --> Const["check lower <= 0 <= upper"]
    Empty -- No --> Coal["sort & coalesce_same_origin<br/>-> CoalescedSet (StackVec&lt;CoalescedTerm, 16&gt;)"]
    Coal --> Filter["prefix suffix_max & Stein binary GCD<br/>gcd_nonneg filter"]
    Filter -- Infeasible --> OutD
    Filter -- "m == 1" --> S1["solve_one_term: O(1)"]
    Filter -- "m == 2" --> S2["solve_two_terms: O(log min(c0, c1))<br/>exact eq (EEA) or range (min_t_mod_range)"]
    Filter -- "m >= 3" --> BnB["search_bnb bounded by max_nodes<br/>with range & GCD pruning"]
    S1 --> Witness["witness_bytes -> ProvenOverlap { byte_a, byte_b }"]
    S2 --> Witness
    BnB --> Witness
```

1. **Positive Normalization & Mixed-Radix Coalescing:**
   - `normalize_terms` converts negative strides to positive coefficients by shifting `min_off` down by `(dim - 1) * stride`, drops `dim <= 1` and `stride == 0` axes (a repeated single address has no free variation), and transforms array `B`'s coordinates via `j' = (bound - 1) - j` so the byte-overlap inequality becomes `lower <= sum(c_k * z_k) <= upper` with strictly positive `c_k`.
   - `coalesce_same_origin` merges same-origin terms satisfying `next.coeff == first.coeff * acc_bound` into a single `CoalescedTerm` stored inside `CoalescedSet::terms: StackVec<CoalescedTerm, 16>` (inline `[CoalescedTerm; 16]`, spilling to `Vec` only past 16 terms), storing `(radix, bound, stride)` triples in `CoalescedSet::chains` so `witness_bytes` recovers exact physical byte witnesses.
2. **Stein Binary GCD (`gcd_nonneg`):**
   - Computes `gcd(|a|, |b|)` on `u128` using `trailing_zeros()`, bit shifts, and subtraction — zero `__modti3` 128-bit division calls.
3. **Exact Solver Dispatch (`solve_inequality`):**
   - Precomputes `suffix_max` and `suffix_gcd` in `StackVec<i128, 16>` and rejects infeasible intervals (`upper < 0`, `lower > max`, or no multiple of `g` in `[lower, upper]`).
   - `m == 1`: closed-form ceiling/floor interval test (`solve_one_term`, `O(1)`).
   - `m == 2`: exact `O(log min(c0, c1))` solver (`solve_two_terms`):
     - `lo_g == hi_g`: `solve_two_terms_exact_eq` via iterative Extended Euclidean modular inverse (`mod_inv_coprime` with overflow-safe `mul_mod_pos`).
     - `lo_g < hi_g`: `solve_two_terms_range` checks box edges (`check_two_term_edges`), tightens to the interior, and finds the minimal `t >= 0` with `lo <= (a * t) % m <= hi` via `min_t_mod_range` (symmetry flip halves `m` each step, capped at a fixed `[_; 128]` frame stack).
   - `m >= 3`: deterministic branch-and-bound (`search_bnb`) bounded by `max_nodes`, pruning every node via `suffix_max` and `suffix_gcd`.
4. **Directional Safe Copy (`directional_safe_copy`):**
   - Requires `OpAccessPattern::Elementwise`, matching dtype/shape, and zero-free strides.
   - `coalesce_1d_run` collapses C-order uniform linear runs into `(len, signed_stride, offset)`.
   - Returns `ForwardSafe` when `dst_offset < src_offset` (positive stride) or `dst_offset > src_offset` (negative stride); `BackwardSafe` in the opposite case; `MustStage` otherwise.
5. **`IntervalOverlapIndex`:**
   - Groups non-empty arrays per distinct `SharedBuffer` using `ptr_eq` (strict provenance; no integer pointer casts).
   - Sorts `regions` by `(min_byte, max_byte_excl, operand_id)` and builds `prefix_max_excl` for early-exit backward scans after `partition_point(|r| r.min_byte < span.max_byte_excl)`.
   - `query_exact_overlaps` filters bbox candidates through `oracle.analyze(...) != OverlapVerdict::Disjoint`.
- **Complexity:**
  - `analyze`: `O(ndim log ndim)` normalization/coalescing + `O(1)` (`m = 1`), `O(log min(c0, c1))` (`m = 2`), or `O(max_nodes)` worst case (`m >= 3`). Zero heap allocations for `<= 16` combined active axes.
  - `IntervalOverlapIndex::from_arrays`: `O(N * G + N log N)` where `G` is the number of distinct backing buffers.
  - `query_bbox_overlaps`: `O(G + log R + K)` where `K` is the number of candidates visited before `prefix_max_excl <= span.min_byte`.

## Invariants & Edge Cases

- **Determinism:** Pure `i128` integer arithmetic, zero floating-point, zero wall-clock timers; `max_nodes` guarantees identical verdicts across CPUs, OSes, and thread counts.
- **Byte-Width Awareness:** Uses `width_a` and `width_b` from `dtype.item_size()`, catching partial overlaps between differently typed views (e.g. `f32` vs `f64` overlapping mid-element).
- **Non-Elementwise Safety:** `decide_copy` downgrades `ExactIdentical` to `MustStage` when `pattern == OpAccessPattern::NonElementwise` (e.g. `matmul`, `transpose`, `conv`).
- **Node Budget `max_nodes == 0`:** Disables `search_bnb` and two-term search while still applying L1/L2, `suffix_max`, and Stein GCD pruning.
- **Overflow Conservatism:** Any checked `i128` overflow returns `OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 }` (conservatively treated as overlapping / `MustStage`).
- **`BufferGroup` Strong Reference:** `BufferGroup` currently holds a strong `SharedBuffer` clone (commented in source as awaiting `SharedBuffer::downgrade()` or a monotonic `buffer_id` seam).
- **Zero-Allocation Inline Stack:** `StackVec<CoalescedTerm, 16>` avoids heap allocation whenever two views together have at most 16 active axes (`INLINE_RANK = 8` each).

## Connections

- Builds directly on [overlap.md](./overlap.md) (`check_overlap_l1_l2_with_spans`, `OverlapOracle`, `OverlapStatus`) and [span.md](./span.md) (`compute_byte_span`).
- Consumed by [assign.md](./assign.md) (`assign_with_overlap_guard`, `assign_inplace_strict`, `NdArray::assign_subview`, `directional_safe_copy`).
- Re-exported in [lib.md](./lib.md).
