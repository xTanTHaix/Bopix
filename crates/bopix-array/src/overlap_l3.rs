//! Layer-3 Bounded Diophantine Overlap Solver (`bopix-array`, Phase 2 Spec 06).
//!
//! Extends the frozen Phase 1 Layer-1/Layer-2 guard in [`crate::overlap`] with an exact
//! byte-width-aware positive linear Diophantine inequality solver, directional safe-copy
//! classification for 1-D shifted slices, and a strict-provenance multi-operand interval index.
//!
//! All arithmetic is pure `i128`; no floating-point operations and no wall-clock timers are used.
//! The solver is deterministic: `max_nodes` bounds recursive branch-and-bound visits, so the
//! verdict is identical on every CPU, OS, and thread count.

use alloc::vec;
use alloc::vec::Vec;

use bopix_error::ArrayError;

use crate::ndarray::NdArray;
use crate::overlap::{OverlapOracle, OverlapStatus, check_overlap_l1_l2_with_spans};
use crate::span::compute_byte_span;

/// Stack capacity covering two rank-8 arrays (`8 + 8 = 16` axes) with zero heap allocations.
const STACK_TERMS: usize = 16;

enum StackVec<T: Copy, const N: usize> {
    Inline { len: usize, buf: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> StackVec<T, N> {
    #[inline]
    const fn new(pad: T) -> Self {
        Self::Inline {
            len: 0,
            buf: [pad; N],
        }
    }

    #[inline]
    fn filled(pad: T, len: usize) -> Self {
        if len <= N {
            Self::Inline { len, buf: [pad; N] }
        } else {
            Self::Heap(vec![pad; len])
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Inline { len, buf } if *len < N => {
                buf[*len] = value;
                *len += 1;
            }
            Self::Inline { len, buf } => {
                let mut v = Vec::with_capacity(*len + 4);
                v.extend_from_slice(&buf[..*len]);
                v.push(value);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, buf } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

impl<T: Copy + core::fmt::Debug, const N: usize> core::fmt::Debug for StackVec<T, N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: Copy + Clone, const N: usize> Clone for StackVec<T, N> {
    fn clone(&self) -> Self {
        match self {
            Self::Inline { len, buf } => Self::Inline {
                len: *len,
                buf: *buf,
            },
            Self::Heap(v) => Self::Heap(v.clone()),
        }
    }
}

/// Default deterministic branch-and-bound node ceiling.
pub const DEFAULT_SOLVER_MAX_NODES: usize = 10_000;

/// Operation memory-access semantics governing whether `ExactIdentical` is safe in-place.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum OpAccessPattern {
    /// Element `k` of output depends only on element `k` of input (e.g., `assign`, `add`, `sin`).
    Elementwise,
    /// Element `k` of output may read arbitrary elements of input (e.g., `matmul`, `transpose`, `conv`).
    NonElementwise,
}

/// Detailed proof outcome emitted by the Layer-3 solver.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum OverlapVerdict {
    /// Mathematically proven zero shared bytes between `a` and `b`.
    Disjoint,
    /// Identical buffer, offset, item size, shape, strides, and `!has_zero_stride`.
    ExactIdentical,
    /// Concrete overlapping byte range found (`[byte_a, byte_a + w_a)` intersects `[byte_b, byte_b + w_b)`).
    ProvenOverlap {
        /// Witness starting byte offset in `a`.
        byte_a: usize,
        /// Witness starting byte offset in `b`.
        byte_b: usize,
    },
    /// Deterministic step budget reached without proof; treat conservatively as overlapping.
    UnknownBudgetExhausted {
        /// Nodes visited before stopping.
        nodes_visited: usize,
    },
}

/// Safe execution strategy for `dst = op(src)`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum OverlapDecision {
    /// Direct write, zero staging copy.
    Disjoint,
    /// Direct elementwise in-place write (only when `OpAccessPattern::Elementwise`).
    ExactIdentical,
    /// Overlapping same-layout 1-D positive-stride copy where iterating `0..len` reads before overwrite.
    ForwardSafe,
    /// Overlapping same-layout 1-D positive-stride copy where iterating `(0..len).rev()` reads before overwrite.
    BackwardSafe,
    /// Must stage source or write into fresh temporary buffer before committing to `dst`.
    MustStage,
}

/// Configuration for [`DiophantineOracle`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct DiophantineConfig {
    /// Maximum recursive branch-and-bound nodes visited before conservative fallback.
    pub max_nodes: usize,
}

/// Layer-3 Bounded Diophantine GCD overlap oracle implementing Phase 1 [`OverlapOracle`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct DiophantineOracle {
    config: DiophantineConfig,
}

impl DiophantineOracle {
    /// Creates an oracle with an explicit deterministic node budget (`max_nodes == 0` disables
    /// Layer-3 search, keeping L1/L2 plus the multi-term GCD filter only).
    #[must_use]
    pub const fn with_config(config: DiophantineConfig) -> Self {
        Self { config }
    }

    /// Creates the default oracle using [`DEFAULT_SOLVER_MAX_NODES`].
    #[must_use]
    pub const fn default_oracle() -> Self {
        Self {
            config: DiophantineConfig {
                max_nodes: DEFAULT_SOLVER_MAX_NODES,
            },
        }
    }

    /// Returns the configured deterministic node budget.
    #[must_use]
    pub const fn max_nodes(&self) -> usize {
        self.config.max_nodes
    }

    /// Runs Layer-1 -> Layer-2 -> Layer-3 and returns the full [`OverlapVerdict`].
    #[must_use]
    pub fn analyze(&self, a: &NdArray, b: &NdArray) -> OverlapVerdict {
        let (status, spans) = check_overlap_l1_l2_with_spans(a, b);
        match status {
            OverlapStatus::Disjoint => return OverlapVerdict::Disjoint,
            OverlapStatus::ExactIdentical => return OverlapVerdict::ExactIdentical,
            OverlapStatus::MaybeOverlap => {}
        }
        let Some((span_a, span_b)) = spans else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        if span_a.max_byte_excl <= span_b.min_byte || span_b.max_byte_excl <= span_a.min_byte {
            return OverlapVerdict::Disjoint;
        }
        let (Some(w_a), Some(w_b)) = (a.dtype().item_size(), b.dtype().item_size()) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };

        let mut terms = StackVec::<Term, STACK_TERMS>::new(Term {
            coeff: 0,
            bound: 0,
            origin: Origin::A,
        });
        let Some(min_a) = normalize_terms(a, Origin::A, &mut terms) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        let Some(min_b) = normalize_terms(b, Origin::B, &mut terms) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };

        let width_a = w_a as i128;
        let width_b = w_b as i128;
        let Some(delta) = min_b.checked_sub(min_a) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        let mut s_b: i128 = 0;
        for term in terms.as_slice() {
            if term.origin == Origin::B {
                let Some(extent) = term.bound.checked_sub(1) else {
                    return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
                };
                let Some(span) = term.coeff.checked_mul(extent) else {
                    return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
                };
                let Some(sum) = s_b.checked_add(span) else {
                    return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
                };
                s_b = sum;
            }
        }
        let Some(lower) = delta
            .checked_sub(width_a - 1)
            .and_then(|v| v.checked_add(s_b))
        else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        let Some(upper) = delta
            .checked_add(width_b - 1)
            .and_then(|v| v.checked_add(s_b))
        else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };

        if terms.is_empty() {
            if lower <= 0 && 0 <= upper {
                return OverlapVerdict::ProvenOverlap {
                    byte_a: usize::try_from(min_a).unwrap_or(0),
                    byte_b: usize::try_from(min_b).unwrap_or(0),
                };
            }
            return OverlapVerdict::Disjoint;
        }

        terms
            .as_mut_slice()
            .sort_unstable_by(|l, r| l.coeff.cmp(&r.coeff).then(r.bound.cmp(&l.bound)));
        let coalesced = coalesce_same_origin(terms.as_slice());
        solve_inequality(
            &coalesced,
            lower,
            upper,
            min_a,
            min_b,
            s_b,
            self.config.max_nodes,
        )
    }

    /// Classifies the safe execution strategy for writing `dst` while reading `src`.
    #[must_use]
    pub fn decide_copy(
        &self,
        dst: &NdArray,
        src: &NdArray,
        pattern: OpAccessPattern,
    ) -> OverlapDecision {
        match self.analyze(dst, src) {
            OverlapVerdict::Disjoint => OverlapDecision::Disjoint,
            OverlapVerdict::ExactIdentical => match pattern {
                OpAccessPattern::Elementwise => OverlapDecision::ExactIdentical,
                OpAccessPattern::NonElementwise => OverlapDecision::MustStage,
            },
            OverlapVerdict::ProvenOverlap { .. } => directional_safe_copy(dst, src, pattern),
            OverlapVerdict::UnknownBudgetExhausted { .. } => OverlapDecision::MustStage,
        }
    }
}

impl Default for DiophantineOracle {
    fn default() -> Self {
        Self::default_oracle()
    }
}

impl OverlapOracle for DiophantineOracle {
    fn check_overlap(&self, a: &NdArray, b: &NdArray) -> OverlapStatus {
        match self.analyze(a, b) {
            OverlapVerdict::Disjoint => OverlapStatus::Disjoint,
            OverlapVerdict::ExactIdentical => OverlapStatus::ExactIdentical,
            OverlapVerdict::ProvenOverlap { .. }
            | OverlapVerdict::UnknownBudgetExhausted { .. } => OverlapStatus::MaybeOverlap,
        }
    }
}

/// Convenience L1 -> L2 -> L3 overlap check using the default deterministic budget.
#[must_use]
pub fn check_overlap(a: &NdArray, b: &NdArray) -> OverlapStatus {
    DiophantineOracle::default_oracle().check_overlap(a, b)
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum Origin {
    A,
    B,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct Term {
    coeff: i128,
    bound: i128,
    origin: Origin,
}

/// One coalesced same-origin mixed-radix chain.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct CoalescedTerm {
    /// Base coefficient of the merged chain (stride of its lowest-stride original axis).
    coeff: i128,
    /// Index into [`CoalescedSet::chains`] of the first `(radix, bound, stride)` triple.
    chain_start: usize,
    /// Number of `(radix, bound, stride)` triples in this chain.
    chain_len: usize,
    /// Effective digit upper bound minus one (`n_eff - 1`).
    max_z: i128,
    /// Origin array shared by every term inside this chain.
    origin: Origin,
}

#[derive(Clone, Debug)]
struct CoalescedSet {
    terms: StackVec<CoalescedTerm, STACK_TERMS>,
    /// `(radix, bound, stride)` triples ordered from the lowest-stride term outward.
    /// For a merged digit `z`, the digit at position `k` is `(z / radix) % bound`.
    chains: StackVec<(i128, i128, i128), STACK_TERMS>,
}

/// Normalizes one array view into positive-coefficient terms and returns its minimum byte offset.
fn normalize_terms(
    arr: &NdArray,
    origin: Origin,
    out: &mut StackVec<Term, STACK_TERMS>,
) -> Option<i128> {
    let mut min_off = i128::try_from(arr.byte_offset()).ok()?;
    for (&dim, &stride) in arr.shape().iter().zip(arr.strides().iter()) {
        if dim <= 1 {
            continue;
        }
        let dim_i = i128::try_from(dim).ok()?;
        let stride_i = stride as i128;
        if stride_i == 0 {
            // A broadcast axis holds its origin value fixed but (dim - 1) copies would still
            // multiply by zero coefficient; represent as coeff 0? The coordinate j spans
            // [0, dim-1] but contributes 0, so omit only when dim == 1; here dim > 1 with
            // stride == 0 means the view repeats one address, so it is a *single* offset with
            // no free variation. Emitting a zero-coefficient term would break c_r > 0 invariant;
            // instead collapse the zero-stride axis by ignoring it (single address repeated).
            continue;
        }
        if stride_i > 0 {
            out.push(Term {
                coeff: stride_i,
                bound: dim_i,
                origin,
            });
        } else {
            let positive = stride_i.checked_neg()?;
            let extent = dim_i.checked_sub(1)?;
            let delta = extent.checked_mul(stride_i)?;
            min_off = min_off.checked_add(delta)?;
            out.push(Term {
                coeff: positive,
                bound: dim_i,
                origin,
            });
        }
    }
    Some(min_off)
}

/// Merges same-origin terms that satisfy `coeff_next == base_coeff * acc_bound`.
///
/// The surviving mixed-radix digit `z` encodes `sum_k digit_k * stride_k` with
/// `digit_k = (z / radix_k) % bound_k`. Merging is only performed when the mixed-radix
/// mapping is a bijection onto the original axis product.
fn coalesce_same_origin(terms: &[Term]) -> CoalescedSet {
    let mut result_terms = StackVec::<CoalescedTerm, STACK_TERMS>::new(CoalescedTerm {
        coeff: 0,
        chain_start: 0,
        chain_len: 0,
        max_z: 0,
        origin: Origin::A,
    });
    let mut chains = StackVec::<(i128, i128, i128), STACK_TERMS>::new((0, 0, 0));
    let mut i = 0usize;
    while i < terms.len() {
        let first = terms[i];
        let origin = first.origin;
        let chain_start = chains.len();
        chains.push((1, first.bound, first.coeff));
        let mut chain_len = 1usize;
        let mut acc_bound = first.bound;
        let mut radix = first.bound;
        i += 1;
        while i < terms.len() {
            let next = terms[i];
            if next.origin != origin {
                break;
            }
            let Some(expected) = first.coeff.checked_mul(acc_bound) else {
                break;
            };
            if next.coeff != expected {
                break;
            }
            let Some(next_bound) = acc_bound.checked_mul(next.bound) else {
                break;
            };
            let Some(next_radix) = radix.checked_mul(next.bound) else {
                break;
            };
            chains.push((radix, next.bound, next.coeff));
            chain_len += 1;
            acc_bound = next_bound;
            radix = next_radix;
            i += 1;
        }
        result_terms.push(CoalescedTerm {
            coeff: first.coeff,
            chain_start,
            chain_len,
            max_z: acc_bound - 1,
            origin,
        });
    }
    CoalescedSet {
        terms: result_terms,
        chains,
    }
}

/// Byte-width-aware positive linear Diophantine inequality solver.
#[allow(clippy::too_many_arguments)]
fn solve_inequality(
    set: &CoalescedSet,
    lower: i128,
    upper: i128,
    min_a: i128,
    min_b: i128,
    s_b: i128,
    max_nodes: usize,
) -> OverlapVerdict {
    let terms = set.terms.as_slice();
    let m = terms.len();
    let mut suffix_max = StackVec::<i128, STACK_TERMS>::filled(0i128, m);
    let mut suffix_gcd = StackVec::<i128, STACK_TERMS>::filled(0i128, m);
    let mut acc_max: i128 = 0;
    let mut acc_gcd: i128 = 0;
    for (idx, term) in terms.iter().enumerate() {
        let Some(span) = term.coeff.checked_mul(term.max_z) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        let Some(next_max) = acc_max.checked_add(span) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        acc_max = next_max;
        suffix_max.as_mut_slice()[idx] = acc_max;
        if acc_gcd != 1 {
            acc_gcd = gcd_nonneg(acc_gcd, term.coeff);
        }
        suffix_gcd.as_mut_slice()[idx] = acc_gcd;
    }

    if upper < 0 || lower > suffix_max.as_slice()[m - 1] {
        return OverlapVerdict::Disjoint;
    }
    let g = suffix_gcd.as_slice()[m - 1];
    if g > 0 {
        let Some(ceil_lo) = ceil_div_pos(lower, g) else {
            return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
        };
        if ceil_lo
            .checked_mul(g)
            .is_none_or(|smallest| smallest > upper)
        {
            return OverlapVerdict::Disjoint;
        }
    }

    if m == 1 {
        return solve_one_term(&terms[0], lower, upper, set, min_a, min_b, s_b);
    }
    if m == 2 {
        let mut z = [0i128; 2];
        let (outcome, nodes) =
            solve_two_terms(&terms[0], &terms[1], lower, upper, max_nodes, &mut z);
        return outcome.into_verdict(set, &z, min_a, min_b, s_b, nodes);
    }

    let mut z = StackVec::<i128, STACK_TERMS>::filled(0i128, m);
    let mut nodes = 0usize;
    let outcome = search_bnb(
        set,
        suffix_max.as_slice(),
        suffix_gcd.as_slice(),
        m - 1,
        lower,
        upper,
        max_nodes,
        &mut nodes,
        z.as_mut_slice(),
    );
    outcome.into_verdict(set, z.as_slice(), min_a, min_b, s_b, nodes)
}

#[allow(clippy::too_many_arguments)]
fn solve_one_term(
    term: &CoalescedTerm,
    lower: i128,
    upper: i128,
    set: &CoalescedSet,
    min_a: i128,
    min_b: i128,
    s_b: i128,
) -> OverlapVerdict {
    let Some(ceil_lo) = ceil_div_pos(lower, term.coeff) else {
        return OverlapVerdict::UnknownBudgetExhausted { nodes_visited: 0 };
    };
    let z_lo = ceil_lo.max(0);
    let z_hi = term.max_z.min(upper.div_euclid(term.coeff));
    if z_lo > z_hi {
        return OverlapVerdict::Disjoint;
    }
    let z = [z_lo];
    let (byte_a, byte_b) = witness_bytes(set, &z, min_a, min_b, s_b);
    OverlapVerdict::ProvenOverlap { byte_a, byte_b }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum SearchOutcome {
    Found,
    NoSolution,
    Exhausted,
}

impl SearchOutcome {
    fn into_verdict(
        self,
        set: &CoalescedSet,
        z: &[i128],
        min_a: i128,
        min_b: i128,
        s_b: i128,
        nodes: usize,
    ) -> OverlapVerdict {
        match self {
            Self::Found => {
                let (byte_a, byte_b) = witness_bytes(set, z, min_a, min_b, s_b);
                OverlapVerdict::ProvenOverlap { byte_a, byte_b }
            }
            Self::NoSolution => OverlapVerdict::Disjoint,
            Self::Exhausted => OverlapVerdict::UnknownBudgetExhausted {
                nodes_visited: nodes,
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search_bnb(
    set: &CoalescedSet,
    suffix_max: &[i128],
    suffix_gcd: &[i128],
    r: usize,
    lo: i128,
    hi: i128,
    max_nodes: usize,
    nodes: &mut usize,
    z: &mut [i128],
) -> SearchOutcome {
    *nodes += 1;
    if *nodes > max_nodes {
        return SearchOutcome::Exhausted;
    }
    if lo <= 0 && 0 <= hi {
        for slot in &mut z[..=r] {
            *slot = 0;
        }
        return SearchOutcome::Found;
    }
    if hi < 0 || lo > suffix_max[r] {
        return SearchOutcome::NoSolution;
    }
    let g = suffix_gcd[r];
    if g > 0 {
        let Some(ceil_lo) = ceil_div_pos(lo, g) else {
            return SearchOutcome::Exhausted;
        };
        if ceil_lo.checked_mul(g).is_none_or(|smallest| smallest > hi) {
            return SearchOutcome::NoSolution;
        }
    }
    if r == 0 {
        let term = &set.terms.as_slice()[0];
        let Some(ceil_lo) = ceil_div_pos(lo, term.coeff) else {
            return SearchOutcome::Exhausted;
        };
        let z_lo = ceil_lo.max(0);
        let z_hi = term.max_z.min(hi.div_euclid(term.coeff));
        if z_lo > z_hi {
            return SearchOutcome::NoSolution;
        }
        z[0] = z_lo;
        return SearchOutcome::Found;
    }
    let term = &set.terms.as_slice()[r];
    let prev_max = suffix_max[r - 1];
    // Because `prev_max >= 0`, `lo - prev_max < i128::MIN` means the lower bound on `c_r * z_r`
    // is strictly negative, so clamping `z_lo` to 0 is mathematically exact.
    let z_lo = match lo.checked_sub(prev_max) {
        None => 0,
        Some(shifted_lo) => {
            let Some(ceil_lo) = ceil_div_pos(shifted_lo, term.coeff) else {
                return SearchOutcome::Exhausted;
            };
            ceil_lo.max(0)
        }
    };
    let z_hi = term.max_z.min(hi.div_euclid(term.coeff));
    if z_lo > z_hi {
        return SearchOutcome::NoSolution;
    }
    let mut any_exhausted = false;
    let mut z_r = z_lo;
    loop {
        let Some(prod) = term.coeff.checked_mul(z_r) else {
            return SearchOutcome::Exhausted;
        };
        let Some(next_lo) = lo.checked_sub(prod) else {
            return SearchOutcome::Exhausted;
        };
        let Some(next_hi) = hi.checked_sub(prod) else {
            return SearchOutcome::Exhausted;
        };
        z[r] = z_r;
        match search_bnb(
            set,
            suffix_max,
            suffix_gcd,
            r - 1,
            next_lo,
            next_hi,
            max_nodes,
            nodes,
            z,
        ) {
            SearchOutcome::Found => return SearchOutcome::Found,
            SearchOutcome::Exhausted => any_exhausted = true,
            SearchOutcome::NoSolution => {}
        }
        if z_r == z_hi {
            break;
        }
        z_r += 1;
    }
    if any_exhausted {
        SearchOutcome::Exhausted
    } else {
        SearchOutcome::NoSolution
    }
}

/// Exact `O(log(min(c0, c1)))` two-term bounded linear Diophantine inequality solver.
///
/// Uses checked `i128` arithmetic with zero heap allocation:
/// - Exact equations (`L == U`) reduce via the iterative Extended Euclidean Algorithm.
/// - Interval inequalities (`L < U`) check boundary hits and solve the interior bounded modular
///   range via an iterative halving Euclidean reduction (at most 127 steps for `i128`).
fn solve_two_terms(
    t0: &CoalescedTerm,
    t1: &CoalescedTerm,
    lower: i128,
    upper: i128,
    max_nodes: usize,
    z: &mut [i128; 2],
) -> (SearchOutcome, usize) {
    if max_nodes == 0 {
        return (SearchOutcome::Exhausted, 0);
    }
    let c0 = t0.coeff;
    let c1 = t1.coeff;
    let u0 = t0.max_z;
    let u1 = t1.max_z;
    if upper < 0 || c0 <= 0 || c1 <= 0 || u0 < 0 || u1 < 0 {
        return (SearchOutcome::NoSolution, 0);
    }
    let Some(max_sum) = c0
        .checked_mul(u0)
        .and_then(|v| c1.checked_mul(u1).and_then(|w| v.checked_add(w)))
    else {
        return (SearchOutcome::Exhausted, 0);
    };
    if lower > max_sum {
        return (SearchOutcome::NoSolution, 0);
    }
    let lo_clamped = lower.max(0);
    let hi_clamped = upper.min(max_sum);
    if lo_clamped == 0 {
        z[0] = 0;
        z[1] = 0;
        return (SearchOutcome::Found, 1);
    }
    let g = gcd_nonneg(c0, c1);
    let Some(lo_g) = ceil_div_pos(lo_clamped, g) else {
        return (SearchOutcome::Exhausted, 0);
    };
    let hi_g = hi_clamped.div_euclid(g);
    if lo_g > hi_g {
        return (SearchOutcome::NoSolution, 1);
    }
    let a = c0 / g;
    let b = c1 / g;
    let mut steps = 0usize;
    if lo_g == hi_g {
        return solve_two_terms_exact_eq(a, b, lo_g, u0, u1, max_nodes, &mut steps, z);
    }
    solve_two_terms_range(a, b, lo_g, hi_g, u0, u1, max_nodes, &mut steps, z)
}

/// Computes `(x * y) % m` for `0 <= x, y < m` and `m > 0` without `i128` overflow.
fn mul_mod_pos(mut x: i128, mut y: i128, m: i128) -> i128 {
    if let Some(prod) = x.checked_mul(y) {
        return prod.rem_euclid(m);
    }
    let mut res = 0i128;
    x = x.rem_euclid(m);
    y = y.rem_euclid(m);
    while y > 0 {
        if (y & 1) != 0 {
            res = if res >= m - x { res - (m - x) } else { res + x };
        }
        y >>= 1;
        if y > 0 {
            x = if x >= m - x { x - (m - x) } else { x + x };
        }
    }
    res
}

/// Returns `inv in 0..b` such that `(a * inv) % b == 1` for coprime `a, b > 0`.
/// Returns `Ok(None)` if not coprime and `Err(())` if `steps` exceeds `max_nodes`.
fn mod_inv_coprime(
    a: i128,
    b: i128,
    max_nodes: usize,
    steps: &mut usize,
) -> Result<Option<i128>, ()> {
    if b == 1 {
        return Ok(Some(0));
    }
    let (mut r0, mut r1) = (a.rem_euclid(b), b);
    let (mut t0, mut t1) = (1i128, 0i128);
    while r1 != 0 {
        *steps += 1;
        if *steps > max_nodes {
            return Err(());
        }
        let q = r0 / r1;
        let r2 = r0 - q * r1;
        r0 = r1;
        r1 = r2;
        let qt = mul_mod_pos(q.rem_euclid(b), t1, b);
        let t2 = if t0 >= qt { t0 - qt } else { t0 + (b - qt) };
        t0 = t1;
        t1 = t2;
    }
    if r0 != 1 {
        return Ok(None);
    }
    Ok(Some(t0.rem_euclid(b)))
}

/// Solves `a * x + b * y = target` with `gcd(a, b) == 1`, `a, b > 0`, `0 <= x <= u0`, `0 <= y <= u1`.
#[allow(clippy::too_many_arguments)]
fn solve_two_terms_exact_eq(
    coeff_a: i128,
    coeff_b: i128,
    target: i128,
    bound_a: i128,
    bound_b: i128,
    max_nodes: usize,
    steps: &mut usize,
    witness: &mut [i128; 2],
) -> (SearchOutcome, usize) {
    let inv = match mod_inv_coprime(coeff_a, coeff_b, max_nodes, steps) {
        Ok(Some(val)) => val,
        Ok(None) => return (SearchOutcome::NoSolution, *steps),
        Err(()) => return (SearchOutcome::Exhausted, *steps),
    };
    let x0 = if coeff_b == 1 {
        0
    } else {
        mul_mod_pos(target.rem_euclid(coeff_b), inv, coeff_b)
    };
    if x0 > bound_a {
        return (SearchOutcome::NoSolution, *steps);
    }
    let Some(y0) = coeff_a
        .checked_mul(x0)
        .and_then(|ax0| target.checked_sub(ax0))
        .map(|rem| rem / coeff_b)
    else {
        return (SearchOutcome::Exhausted, *steps);
    };
    let k_lo = match y0.checked_sub(bound_b) {
        None => 0,
        Some(diff) if diff <= 0 => 0,
        Some(diff) => {
            let Some(val) = ceil_div_pos(diff, coeff_a) else {
                return (SearchOutcome::Exhausted, *steps);
            };
            val
        }
    };
    let k_hi = (bound_a - x0)
        .div_euclid(coeff_b)
        .min(y0.div_euclid(coeff_a));
    if k_lo > k_hi {
        return (SearchOutcome::NoSolution, *steps);
    }
    let Some(sol_x) = k_lo
        .checked_mul(coeff_b)
        .and_then(|delta| x0.checked_add(delta))
    else {
        return (SearchOutcome::Exhausted, *steps);
    };
    let Some(sol_y) = k_lo
        .checked_mul(coeff_a)
        .and_then(|delta| y0.checked_sub(delta))
    else {
        return (SearchOutcome::Exhausted, *steps);
    };
    witness[0] = sol_x;
    witness[1] = sol_y;
    (SearchOutcome::Found, *steps)
}

/// Checks if a fixed `sol_x` admits an integer `sol_y in [0, bound_b]` with
/// `rhs_lo <= coeff_a * sol_x + coeff_b * sol_y <= rhs_hi`.
fn check_y_for_x(
    coeff_a: i128,
    coeff_b: i128,
    rhs_lo: i128,
    rhs_hi: i128,
    bound_b: i128,
    sol_x: i128,
) -> Result<Option<i128>, ()> {
    let ax = coeff_a.checked_mul(sol_x).ok_or(())?;
    let lo_rem = rhs_lo.checked_sub(ax).ok_or(())?;
    let hi_rem = rhs_hi.checked_sub(ax).ok_or(())?;
    let sol_y = if lo_rem <= 0 {
        0
    } else {
        ceil_div_pos(lo_rem, coeff_b).ok_or(())?
    };
    if sol_y <= bound_b && coeff_b.checked_mul(sol_y).ok_or(())? <= hi_rem {
        Ok(Some(sol_y))
    } else {
        Ok(None)
    }
}

/// Returns the smallest `t >= 0` satisfying `lo <= (a * t) % m <= hi` (with `0 <= lo <= hi < m`).
///
/// Uses the symmetry flip `a > m - a => (m - a, m - hi, m - lo)` so `m` strictly halves each
/// iteration, guaranteeing at most 127 iterations for all positive `i128` inputs.
fn min_t_mod_range(
    a_in: i128,
    m_in: i128,
    lo_in: i128,
    hi_in: i128,
    max_nodes: usize,
    steps: &mut usize,
) -> Result<Option<i128>, ()> {
    let mut frames = [(0i128, 0i128, 0i128); 128];
    let mut depth = 0usize;
    let mut a = a_in.rem_euclid(m_in);
    let mut m = m_in;
    let mut lo = lo_in;
    let mut hi = hi_in;

    let base_t = loop {
        *steps += 1;
        if *steps > max_nodes {
            return Err(());
        }
        if lo == 0 {
            break 0;
        }
        if a == 0 {
            return Ok(None);
        }
        if a > m - a {
            a = m - a;
            let new_lo = m - hi;
            let new_hi = m - lo;
            lo = new_lo;
            hi = new_hi;
        }
        let k = ceil_div_pos(lo, a).ok_or(())?;
        if k <= hi.div_euclid(a) {
            break k;
        }
        if depth >= frames.len() {
            return Err(());
        }
        let lo2 = lo.rem_euclid(a);
        let hi2 = hi.rem_euclid(a);
        let next_a = (a - (m % a)) % a;
        frames[depth] = (m, a, lo);
        depth += 1;
        m = a;
        a = next_a;
        lo = lo2;
        hi = hi2;
    };

    let mut t = base_t;
    while depth > 0 {
        depth -= 1;
        let (fm, fa, flo) = frames[depth];
        let num = fm
            .checked_mul(t)
            .and_then(|v| v.checked_add(flo))
            .ok_or(())?;
        t = ceil_div_pos(num, fa).ok_or(())?;
    }
    Ok(Some(t))
}

/// Checks box edges (`x = x_lo`, `x = x_hi`, `y = 0`, `y = bound_b`) for a 2-term range inequality.
#[allow(clippy::too_many_arguments)]
fn check_two_term_edges(
    coeff_a: i128,
    coeff_b: i128,
    rhs_lo: i128,
    rhs_hi: i128,
    bound_b: i128,
    bu1: i128,
    x_lo: i128,
    x_hi: i128,
    witness: &mut [i128; 2],
) -> Result<bool, ()> {
    for x_edge in [x_lo, x_hi] {
        if let Some(sol_y) = check_y_for_x(coeff_a, coeff_b, rhs_lo, rhs_hi, bound_b, x_edge)? {
            witness[0] = x_edge;
            witness[1] = sol_y;
            return Ok(true);
        }
    }
    let x_y0_lo = ceil_div_pos(rhs_lo, coeff_a).ok_or(())?;
    let x_y0 = x_lo.max(x_y0_lo);
    if x_y0 <= x_hi && coeff_a.checked_mul(x_y0).is_some_and(|val| val <= rhs_hi) {
        witness[0] = x_y0;
        witness[1] = 0;
        return Ok(true);
    }
    if let Some(hi_minus_bu1) = rhs_hi.checked_sub(bu1) {
        if hi_minus_bu1 >= 0 && x_lo <= hi_minus_bu1.div_euclid(coeff_a) {
            witness[0] = x_lo;
            witness[1] = bound_b;
            return Ok(true);
        }
    }
    Ok(false)
}

/// Solves `rhs_lo <= coeff_a * sol_x + coeff_b * sol_y <= rhs_hi` (`rhs_lo < rhs_hi`,
/// `gcd(coeff_a, coeff_b) == 1`, `coeff_a, coeff_b > 0`, `0 <= sol_x <= bound_a`,
/// `0 <= sol_y <= bound_b`) in `O(log(min(coeff_a, coeff_b)))` time and `O(1)` stack space.
#[allow(clippy::too_many_arguments)]
fn solve_two_terms_range(
    coeff_a: i128,
    coeff_b: i128,
    rhs_lo: i128,
    rhs_hi: i128,
    bound_a: i128,
    bound_b: i128,
    max_nodes: usize,
    steps: &mut usize,
    witness: &mut [i128; 2],
) -> (SearchOutcome, usize) {
    let Some(bu1) = coeff_b.checked_mul(bound_b) else {
        return (SearchOutcome::Exhausted, *steps);
    };
    let x_lo = match rhs_lo.checked_sub(bu1) {
        None => 0,
        Some(diff) if diff <= 0 => 0,
        Some(diff) => {
            let Some(val) = ceil_div_pos(diff, coeff_a) else {
                return (SearchOutcome::Exhausted, *steps);
            };
            val
        }
    };
    let x_hi = bound_a.min(rhs_hi.div_euclid(coeff_a));
    if x_lo > x_hi {
        return (SearchOutcome::NoSolution, *steps);
    }
    match check_two_term_edges(
        coeff_a, coeff_b, rhs_lo, rhs_hi, bound_b, bu1, x_lo, x_hi, witness,
    ) {
        Ok(true) => return (SearchOutcome::Found, (*steps).max(1)),
        Ok(false) => {}
        Err(()) => return (SearchOutcome::Exhausted, *steps),
    }

    // Tighten to the strict interior where every multiple of `coeff_b` maps to `1..=bound_b - 1`.
    let x_hi_in = x_hi.min((rhs_lo - 1).div_euclid(coeff_a));
    let x_lo_in = match rhs_hi.checked_sub(bu1).and_then(|val| val.checked_add(1)) {
        None => x_lo,
        Some(diff) if diff <= 0 => x_lo,
        Some(diff) => {
            let Some(val) = ceil_div_pos(diff, coeff_a) else {
                return (SearchOutcome::Exhausted, *steps);
            };
            x_lo.max(val)
        }
    };
    if x_lo_in > x_hi_in {
        return (SearchOutcome::NoSolution, (*steps).max(1));
    }
    if rhs_hi.checked_sub(rhs_lo).is_some_and(|w| w >= coeff_b - 1) {
        return match check_y_for_x(coeff_a, coeff_b, rhs_lo, rhs_hi, bound_b, x_lo_in) {
            Ok(Some(sol_y)) => {
                witness[0] = x_lo_in;
                witness[1] = sol_y;
                (SearchOutcome::Found, (*steps).max(1))
            }
            Ok(None) | Err(()) => (SearchOutcome::Exhausted, *steps),
        };
    }

    let Some(l_prime) = coeff_a
        .checked_mul(x_lo_in)
        .and_then(|val| rhs_lo.checked_sub(val))
    else {
        return (SearchOutcome::Exhausted, *steps);
    };
    let Some(u_prime) = coeff_a
        .checked_mul(x_lo_in)
        .and_then(|val| rhs_hi.checked_sub(val))
    else {
        return (SearchOutcome::Exhausted, *steps);
    };
    let lo_m = l_prime.rem_euclid(coeff_b);
    let hi_m = u_prime.rem_euclid(coeff_b);
    let a_mod = coeff_a.rem_euclid(coeff_b);
    let span_x = x_hi_in - x_lo_in;

    let step_opt = if lo_m <= hi_m {
        let Ok(hit) = min_t_mod_range(a_mod, coeff_b, lo_m, hi_m, max_nodes, steps) else {
            return (SearchOutcome::Exhausted, *steps);
        };
        hit
    } else {
        let Ok(first) = min_t_mod_range(a_mod, coeff_b, lo_m, coeff_b - 1, max_nodes, steps) else {
            return (SearchOutcome::Exhausted, *steps);
        };
        let Ok(second) = min_t_mod_range(a_mod, coeff_b, 0, hi_m, max_nodes, steps) else {
            return (SearchOutcome::Exhausted, *steps);
        };
        match (first, second) {
            (Some(t1), Some(t2)) => Some(t1.min(t2)),
            (Some(t1), None) => Some(t1),
            (None, Some(t2)) => Some(t2),
            (None, None) => None,
        }
    };

    let Some(step_t) = step_opt else {
        return (SearchOutcome::NoSolution, *steps);
    };
    if step_t > span_x {
        return (SearchOutcome::NoSolution, *steps);
    }
    let sol_x = x_lo_in + step_t;
    match check_y_for_x(coeff_a, coeff_b, rhs_lo, rhs_hi, bound_b, sol_x) {
        Ok(Some(sol_y)) => {
            witness[0] = sol_x;
            witness[1] = sol_y;
            (SearchOutcome::Found, *steps)
        }
        Ok(None) | Err(()) => (SearchOutcome::Exhausted, *steps),
    }
}

/// Un-coalesces mixed-radix chains into exact witness byte offsets in `a` and `b`.
///
/// After the `j' = (v - 1) - j` substitution, `sum_b_sub = sum_m b_m j'_m`, so the physical
/// offset in `b` is `min_b + S_b - sum_b_sub`.
fn witness_bytes(
    set: &CoalescedSet,
    z: &[i128],
    min_a: i128,
    min_b: i128,
    s_b: i128,
) -> (usize, usize) {
    let chains = set.chains.as_slice();
    let mut sum_a: i128 = 0;
    let mut sum_b_sub: i128 = 0;
    for (term, &value) in set.terms.as_slice().iter().zip(z.iter()) {
        let chain = &chains[term.chain_start..term.chain_start + term.chain_len];
        let mut contrib: i128 = 0;
        for &(radix, bound, stride) in chain {
            let digit = if radix <= 0 {
                0
            } else {
                (value / radix) % bound
            };
            contrib += digit * stride;
        }
        match term.origin {
            Origin::A => sum_a += contrib,
            Origin::B => sum_b_sub += contrib,
        }
    }
    // For B, `z` encodes substituted `j' = (v - 1) - j`, so physical offset = min_b + S_b - sum_b_sub.
    let raw_a = (min_a + sum_a).max(0);
    let raw_b = (min_b + s_b - sum_b_sub).max(0);
    let byte_a = usize::try_from(raw_a).unwrap_or(usize::MAX);
    let byte_b = usize::try_from(raw_b).unwrap_or(usize::MAX);
    (byte_a, byte_b)
}

/// Binary Stein's GCD using shifts and subtraction (`trailing_zeros`) — zero `__modti3` calls.
fn gcd_nonneg(a: i128, b: i128) -> i128 {
    let mut u = a.unsigned_abs();
    let mut v = b.unsigned_abs();
    if u == 0 {
        return i128::try_from(v).unwrap_or(i128::MAX);
    }
    if v == 0 {
        return i128::try_from(u).unwrap_or(i128::MAX);
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    if u == 1 {
        return i128::try_from(1u128 << shift).unwrap_or(i128::MAX);
    }
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            core::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            break;
        }
    }
    i128::try_from(u << shift).unwrap_or(i128::MAX)
}

/// Returns `ceil(x / g)` for `g > 0`, returning `None` on `i128` overflow.
fn ceil_div_pos(x: i128, g: i128) -> Option<i128> {
    let q = x.div_euclid(g);
    let r = x.rem_euclid(g);
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

/// Classifies directional safe-copy eligibility for a proven overlapping pair.
pub(crate) fn directional_safe_copy(
    dst: &NdArray,
    src: &NdArray,
    pattern: OpAccessPattern,
) -> OverlapDecision {
    if pattern != OpAccessPattern::Elementwise {
        return OverlapDecision::MustStage;
    }
    if dst.dtype() != src.dtype()
        || dst.shape() != src.shape()
        || dst.flags().has_zero_stride()
        || src.flags().has_zero_stride()
    {
        return OverlapDecision::MustStage;
    }
    let Some(dst_run) = coalesce_1d_run(dst) else {
        return OverlapDecision::MustStage;
    };
    let Some(src_run) = coalesce_1d_run(src) else {
        return OverlapDecision::MustStage;
    };
    let (dst_len, dst_stride, dst_offset) = dst_run;
    let (src_len, src_stride, src_offset) = src_run;
    if dst_len != src_len || dst_stride != src_stride || dst_stride == 0 {
        return OverlapDecision::MustStage;
    }
    if dst_offset == src_offset {
        return OverlapDecision::ExactIdentical;
    }
    let forward = if dst_stride > 0 {
        dst_offset < src_offset
    } else {
        dst_offset > src_offset
    };
    if forward {
        OverlapDecision::ForwardSafe
    } else {
        OverlapDecision::BackwardSafe
    }
}

/// Collapses a C-order unit-stride view into `(len, signed_stride, logical_offset)` when every
/// active axis forms a single linear run. Returns `None` for non-uniform strides, zero strides,
/// or non-contiguous combinations (e.g. transposed matrices).
fn coalesce_1d_run(arr: &NdArray) -> Option<(usize, isize, usize)> {
    let dims = arr.shape();
    let strides = arr.strides();
    let mut run_stride: Option<isize> = None;
    let mut total_len: usize = 1;
    let mut expected: Option<isize> = None;
    for idx in (0..dims.len()).rev() {
        let dim = dims[idx];
        let st = strides[idx];
        if dim <= 1 {
            continue;
        }
        if st == 0 {
            return None;
        }
        match (run_stride, expected) {
            (None, _) => {
                run_stride = Some(st);
                let step = isize::try_from(dim).ok()?.checked_mul(st)?;
                expected = Some(step);
                total_len = dim;
            }
            (Some(base), Some(exp)) => {
                // All axes must share the same sign and continue the linear progression.
                if st != exp || (st > 0) != (base > 0) {
                    return None;
                }
                total_len = total_len.checked_mul(dim)?;
                let step = isize::try_from(dim).ok()?.checked_mul(st)?;
                expected = Some(step);
            }
            _ => return None,
        }
    }
    let signed_stride = run_stride.unwrap_or(0);
    Some((total_len, signed_stride, arr.byte_offset()))
}

/// Entry stored inside [`IntervalOverlapIndex`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct BufferRegion {
    /// Caller-chosen operand identifier (e.g., a DSSI IR node ID).
    pub operand_id: usize,
    /// Lowest byte offset accessed (inclusive).
    pub min_byte: usize,
    /// Exclusive upper byte bound.
    pub max_byte_excl: usize,
}

struct BufferGroup {
    // Kept as strong `SharedBuffer` until `bopix-mem` exposes `SharedBuffer::downgrade()` or
    // a monotonic `buffer_id` seam (planned for Phase 4 graph lifetime hygiene).
    raw: bopix_mem::SharedBuffer,
    regions: Vec<BufferRegion>,
    /// Running prefix maximum of `max_byte_excl` across sorted `regions` for early exit.
    prefix_max_excl: Vec<usize>,
}

/// Multi-operand sweep-line / interval index grouped per backing allocation.
pub struct IntervalOverlapIndex {
    groups: Vec<BufferGroup>,
}

impl IntervalOverlapIndex {
    /// Builds sorted groups per distinct [`bopix_mem::SharedBuffer`] using `ptr_eq` (strict
    /// provenance safe; no integer pointer casts). Empty arrays touch zero bytes and are skipped.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError`] when an array has sub-byte dtype or an out-of-bounds layout.
    pub fn from_arrays(arrays: &[&NdArray]) -> Result<Self, ArrayError> {
        let mut groups: Vec<BufferGroup> = Vec::new();
        for (index, arr) in arrays.iter().enumerate() {
            let Some(item_size) = arr.dtype().item_size() else {
                return Err(ArrayError::UnsupportedDTypeForOp {
                    op: "IntervalOverlapIndex::from_arrays",
                    dtype: alloc::format!("{}", arr.dtype()),
                });
            };
            let Some(span) = compute_byte_span(
                arr.byte_offset(),
                arr.shape(),
                arr.strides(),
                item_size,
                arr.raw_buffer().len(),
            )?
            else {
                continue;
            };
            let region = BufferRegion {
                operand_id: index,
                min_byte: span.min_byte,
                max_byte_excl: span.max_byte_excl,
            };
            let mut found = None;
            for (group_index, group) in groups.iter().enumerate() {
                if group.raw.ptr_eq(arr.raw_buffer()) {
                    found = Some(group_index);
                    break;
                }
            }
            match found {
                Some(group_index) => {
                    if let Some(group) = groups.get_mut(group_index) {
                        group.regions.push(region);
                    }
                }
                None => groups.push(BufferGroup {
                    raw: arr.raw_buffer().clone(),
                    regions: vec![region],
                    prefix_max_excl: Vec::new(),
                }),
            }
        }
        for group in &mut groups {
            group
                .regions
                .sort_unstable_by_key(|r| (r.min_byte, r.max_byte_excl, r.operand_id));
            let mut prefix_max_excl = Vec::with_capacity(group.regions.len());
            let mut running = 0usize;
            for region in &group.regions {
                running = running.max(region.max_byte_excl);
                prefix_max_excl.push(running);
            }
            group.prefix_max_excl = prefix_max_excl;
        }
        Ok(Self { groups })
    }

    /// Returns indices of arrays whose bounding boxes intersect `target` (sorted ascending).
    #[must_use]
    pub fn query_bbox_overlaps(&self, target: &NdArray) -> Vec<usize> {
        let Some(item_size) = target.dtype().item_size() else {
            return Vec::new();
        };
        let Ok(span) = compute_byte_span(
            target.byte_offset(),
            target.shape(),
            target.strides(),
            item_size,
            target.raw_buffer().len(),
        ) else {
            return Vec::new();
        };
        let Some(span) = span else {
            return Vec::new();
        };
        let Some(group) = self
            .groups
            .iter()
            .find(|g| g.raw.ptr_eq(target.raw_buffer()))
        else {
            return Vec::new();
        };
        let end = group
            .regions
            .partition_point(|r| r.min_byte < span.max_byte_excl);
        let mut hits = Vec::new();
        let mut idx = end;
        while idx > 0 {
            idx -= 1;
            if group.prefix_max_excl[idx] <= span.min_byte {
                break;
            }
            let r = group.regions[idx];
            if r.max_byte_excl > span.min_byte {
                hits.push(r.operand_id);
            }
        }
        hits.sort_unstable();
        hits
    }

    /// Filters bbox candidates through `oracle`, returning indices not proven `Disjoint`.
    #[must_use]
    pub fn query_exact_overlaps(
        &self,
        target: &NdArray,
        arrays: &[&NdArray],
        oracle: &DiophantineOracle,
    ) -> Vec<usize> {
        let mut result: Vec<usize> = self
            .query_bbox_overlaps(target)
            .into_iter()
            .filter(|&idx| {
                arrays.get(idx).is_some_and(|candidate| {
                    oracle.analyze(target, candidate) != OverlapVerdict::Disjoint
                })
            })
            .collect();
        result.sort_unstable();
        result
    }
}
