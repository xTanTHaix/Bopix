//! TLSF-8 sub-binned buffer pool (`SUB_BITS = 3`, waste strictly `< 12.5%` above 4 KiB).

use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use bopix_error::MemError;

use crate::aligned_alloc::{IntrusiveFreeStack, OwnedBlock};
use crate::governor::{EvictionPolicy, MemoryGovernor};
use crate::sync::{CacheAligned, StatCounter, SyncLock};

/// Default maximum single block size retained by the pool (64 MiB).
pub const DEFAULT_MAX_POOL_BYTES: usize = 64 * 1024 * 1024;
/// Total number of bins covering `1..=64 MiB` (`7` power-of-two + `14 * 8` TLSF-8 sub-bins).
pub const NUM_BINS: usize = 119;
const SMALL_LIMIT: usize = 4096;
const SUB_BITS: u32 = 3;
const SHRINK_BATCH: usize = 16;

/// Configuration bounds preventing unbounded memory retention inside [`PoolCore`].
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct PoolConfig {
    /// Blocks larger than this bypass the pool and return directly to the global allocator.
    pub max_pool_bytes: usize,
    /// Total idle bytes allowed across all pool bins combined.
    pub max_cached_bytes: usize,
    /// Maximum idle blocks kept in any single size-class bin.
    pub max_blocks_per_bin: usize,
    /// When `true`, recycled blocks are wiped to zero before reuse even for raw requests.
    pub zero_on_recycle: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            max_pool_bytes: DEFAULT_MAX_POOL_BYTES,
            max_cached_bytes: 256 * 1024 * 1024,
            max_blocks_per_bin: 16,
            zero_on_recycle: false,
        }
    }
}

/// Snapshot of pool cache efficiency counters.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct PoolStats {
    /// Idle bytes currently retained inside pool bins.
    pub cached_bytes: usize,
    /// Idle blocks currently retained inside pool bins.
    pub cached_blocks: usize,
    /// Requests served from idle freelist.
    pub hits: u64,
    /// Requests that allocated a new block.
    pub misses: u64,
    /// Returned blocks retained in freelist.
    pub recycled: u64,
    /// Returned or shrunk blocks physically freed.
    pub evicted: u64,
    /// Requests exceeding `max_pool_bytes` that bypassed the pool.
    pub bypassed: u64,
}

/// Maps `requested` bytes to `(bin_index, bin_capacity_bytes)` in O(1) integer math.
///
/// For `requested <= 4096`, bins are exact powers of two from `64` to `4096` (`0..=6`).
/// For `4097..=max_pool_bytes`, each octave `[2^k, 2^(k+1))` is split into 8 sub-bins
/// (`step = 2^(k-3)`), bounding relative internal waste strictly below `12.5%`.
///
/// Returns `None` if `requested == 0` or its rounded bin capacity exceeds
/// `max_pool_bytes.min(DEFAULT_MAX_POOL_BYTES)`.
#[inline]
#[must_use]
pub fn size_to_bin(requested: usize, max_pool_bytes: usize) -> Option<(usize, usize)> {
    let capped_max = max_pool_bytes.min(DEFAULT_MAX_POOL_BYTES);
    if requested == 0 || requested > capped_max {
        return None;
    }
    if requested <= SMALL_LIMIT {
        let cap = requested.max(64).next_power_of_two();
        if cap > capped_max {
            return None;
        }
        let bin = (cap.trailing_zeros() - 6) as usize;
        return Some((bin, cap));
    }
    let k = (usize::BITS - 1) - requested.leading_zeros();
    let shift = k - SUB_BITS;
    let sub_step = 1usize << shift;
    let base = 1usize << k;
    // `requested <= 64 MiB`, so `(requested - base) + (sub_step - 1) < 2^27` cannot overflow.
    let sub_idx = ((requested - base) + (sub_step - 1)) >> shift;
    let exact_cap = base + (sub_idx << shift);
    if exact_cap > capped_max {
        return None;
    }
    let octave_base = 7 + ((k as usize - 12) << SUB_BITS);
    // For exact powers of two >= 8192, `sub_idx == 0` maps cleanly to the top sub-bin of `k - 1`.
    let bin = octave_base + sub_idx - 1;
    debug_assert!(bin < NUM_BINS);
    debug_assert!(exact_cap >= requested);
    debug_assert_eq!(exact_cap & 63, 0);
    Some((bin, exact_cap))
}

/// Returns the fixed block capacity (bytes) stored in `bin` (`0..NUM_BINS`).
fn bin_capacity(bin: usize) -> usize {
    if bin < 7 {
        64usize << bin
    } else {
        let rel = bin - 7;
        let sub_bits = SUB_BITS as usize;
        let k = 12 + (rel >> SUB_BITS);
        let sub = (rel & ((1usize << SUB_BITS) - 1)) + 1;
        (1usize << k) + (sub << (k - sub_bits))
    }
}

struct PoolState {
    bins: [IntrusiveFreeStack; NUM_BINS],
    cached_bytes: usize,
    cached_blocks: usize,
}

impl PoolState {
    const fn new() -> Self {
        Self {
            bins: [const { IntrusiveFreeStack::new() }; NUM_BINS],
            cached_bytes: 0,
            cached_blocks: 0,
        }
    }
}

struct PoolTelemetry {
    hits: StatCounter,
    misses: StatCounter,
    recycled: StatCounter,
    evicted: StatCounter,
    bypassed: StatCounter,
}

/// Thread-safe, reference-counted buffer pool backed by a [`MemoryGovernor`].
///
/// Storing `Arc<PoolCore>` inside each pooled `RawBuffer` guarantees the pool always outlives
/// every live buffer derived from it.
pub struct PoolCore {
    gov: Arc<MemoryGovernor>,
    config: PoolConfig,
    state: CacheAligned<SyncLock<PoolState>>,
    telemetry: CacheAligned<PoolTelemetry>,
}

impl PoolCore {
    /// Creates a new buffer pool linked to `gov`.
    #[must_use]
    pub fn new(gov: Arc<MemoryGovernor>, config: PoolConfig) -> Arc<Self> {
        Arc::new(Self {
            gov,
            config,
            state: CacheAligned(SyncLock::new(PoolState::new())),
            telemetry: CacheAligned(PoolTelemetry {
                hits: StatCounter::new(),
                misses: StatCounter::new(),
                recycled: StatCounter::new(),
                evicted: StatCounter::new(),
                bypassed: StatCounter::new(),
            }),
        })
    }

    /// Returns the governing [`MemoryGovernor`].
    #[inline]
    #[must_use]
    pub fn governor(&self) -> &Arc<MemoryGovernor> {
        &self.gov
    }

    /// Returns pool configuration parameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PoolConfig {
        self.config
    }

    /// Acquires a 64-byte-aligned block of at least `requested` bytes.
    ///
    /// # Errors
    ///
    /// Propagates [`MemError`] on overflow, budget exhaustion, lock poison, or OOM.
    pub(crate) fn acquire(&self, requested: usize, zeroed: bool) -> Result<OwnedBlock, MemError> {
        if requested == 0 {
            return Ok(OwnedBlock::empty());
        }
        let Some((bin, cap)) = size_to_bin(requested, self.config.max_pool_bytes) else {
            self.telemetry.0.bypassed.fetch_add(1, Ordering::Relaxed);
            let guard = self.gov.try_reserve_with_evict(requested, Some(self))?;
            let block = OwnedBlock::allocate_exact(guard.bytes(), zeroed)?;
            let _ = guard.commit();
            return Ok(block);
        };

        let popped = {
            let mut st = self.state.0.lock()?;
            // Always wipe the embedded freelist node header so internal heap pointers never leak.
            let blk = st.bins[bin].pop(cap, true);
            if let Some(ref b) = blk {
                st.cached_bytes -= b.capacity();
                st.cached_blocks -= 1;
            }
            blk
        };

        if let Some(mut block) = popped {
            self.telemetry.0.hits.fetch_add(1, Ordering::Relaxed);
            // When `zero_on_recycle` is enabled, `release` wiped `[0..capacity]` and `pop` wiped
            // the embedded freelist link header `[0..size_of::<FreeNode>()]`.
            if zeroed && !self.config.zero_on_recycle {
                block.zero_prefix(requested);
            }
            return Ok(block);
        }

        self.telemetry.0.misses.fetch_add(1, Ordering::Relaxed);
        let guard = self.gov.try_reserve_with_evict(cap, Some(self))?;
        let block = OwnedBlock::allocate_exact(guard.bytes(), zeroed)?;
        let _ = guard.commit();
        Ok(block)
    }

    /// Returns a block to the pool or frees it if caps are exceeded or lock is unavailable.
    pub(crate) fn release(&self, mut block: OwnedBlock) {
        let cap = block.capacity();
        if cap == 0 {
            return;
        }
        let Some((bin, exact_cap)) = size_to_bin(cap, self.config.max_pool_bytes) else {
            self.free_physical(block);
            return;
        };
        if exact_cap != cap {
            self.free_physical(block);
            return;
        }
        if self.config.zero_on_recycle {
            // Wipe the full block outside the mutex so stale tail bytes never linger in freelists.
            block.zero_prefix(cap);
        }

        let rejected = match self.state.0.lock() {
            Ok(mut st) => {
                let within_bin = st.bins[bin].len() < self.config.max_blocks_per_bin;
                let within_total = st
                    .cached_bytes
                    .checked_add(cap)
                    .is_some_and(|n| n <= self.config.max_cached_bytes);
                if within_bin && within_total {
                    st.cached_bytes += cap;
                    st.cached_blocks += 1;
                    st.bins[bin].push(block);
                    self.telemetry.0.recycled.fetch_add(1, Ordering::Relaxed);
                    None
                } else {
                    Some(block)
                }
            }
            Err(_) => Some(block),
        };

        if let Some(blk) = rejected {
            self.free_physical(blk);
        }
    }

    /// Releases idle cached blocks until at least `target_reclaim` bytes are freed (or pool empty).
    pub fn shrink_by(&self, target_reclaim: usize) -> usize {
        if target_reclaim == 0 {
            return 0;
        }
        let mut reclaimed_bytes = 0usize;
        let mut batch: [Option<OwnedBlock>; SHRINK_BATCH] = [const { None }; SHRINK_BATCH];
        loop {
            let mut count = 0usize;
            let mut done = false;
            {
                let mut st = self.state.0.lock_recover();
                let state = &mut *st;
                // Free largest bins first to satisfy budget pressure with minimal lock churn.
                for (bin_idx, stack) in state.bins.iter_mut().enumerate().rev() {
                    let cap = bin_capacity(bin_idx);
                    while let Some(block) = stack.pop(cap, false) {
                        state.cached_bytes -= cap;
                        state.cached_blocks -= 1;
                        reclaimed_bytes += cap;
                        batch[count] = Some(block);
                        count += 1;
                        if reclaimed_bytes >= target_reclaim {
                            done = true;
                            break;
                        }
                        if count == SHRINK_BATCH {
                            break;
                        }
                    }
                    if done || count == SHRINK_BATCH {
                        break;
                    }
                }
                if count == 0 {
                    done = true;
                }
            }
            // Physical deallocation runs strictly outside the mutex.
            for slot in &mut batch[..count] {
                if let Some(blk) = slot.take() {
                    self.free_physical(blk);
                }
            }
            if done {
                break;
            }
        }
        reclaimed_bytes
    }

    /// Evicts every idle block cached inside this pool.
    pub fn clear(&self) -> usize {
        self.shrink_by(usize::MAX)
    }

    /// Returns a snapshot of pool telemetry.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        let (cached_bytes, cached_blocks) = {
            let st = self.state.0.lock_recover();
            (st.cached_bytes, st.cached_blocks)
        };
        PoolStats {
            cached_bytes,
            cached_blocks,
            hits: self.telemetry.0.hits.load(Ordering::Relaxed),
            misses: self.telemetry.0.misses.load(Ordering::Relaxed),
            recycled: self.telemetry.0.recycled.load(Ordering::Relaxed),
            evicted: self.telemetry.0.evicted.load(Ordering::Relaxed),
            bypassed: self.telemetry.0.bypassed.load(Ordering::Relaxed),
        }
    }

    fn free_physical(&self, block: OwnedBlock) {
        let cap = block.capacity();
        drop(block);
        self.gov.release(cap);
        self.telemetry.0.evicted.fetch_add(1, Ordering::Relaxed);
    }
}

impl EvictionPolicy for PoolCore {
    fn try_reclaim(&self, needed_bytes: usize) -> usize {
        self.shrink_by(needed_bytes)
    }
}

impl Drop for PoolCore {
    fn drop(&mut self) {
        // Recover from mutex poisoning so idle blocks are always freed and governor bytes released.
        let mut st = self.state.0.lock_recover();
        let mut freed = 0usize;
        for (bin_idx, stack) in st.bins.iter_mut().enumerate() {
            let cap = bin_capacity(bin_idx);
            while let Some(block) = stack.pop(cap, false) {
                freed += block.capacity();
                drop(block);
                self.telemetry.0.evicted.fetch_add(1, Ordering::Relaxed);
            }
        }
        st.cached_bytes = 0;
        st.cached_blocks = 0;
        drop(st);
        if freed > 0 {
            self.gov.release(freed);
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn bin_capacity_matches_size_to_bin_across_all_bins() {
        for bin in 0..NUM_BINS {
            let cap = bin_capacity(bin);
            assert_eq!(size_to_bin(cap, DEFAULT_MAX_POOL_BYTES), Some((bin, cap)));
        }
    }

    #[test]
    fn zero_on_recycle_wipes_full_capacity_including_tail() {
        let gov = Arc::new(MemoryGovernor::unlimited());
        let cfg = PoolConfig {
            zero_on_recycle: true,
            ..PoolConfig::default()
        };
        let pool = PoolCore::new(Arc::clone(&gov), cfg);
        let mut block = pool.acquire(4096, false).unwrap();
        assert_eq!(block.capacity(), 4096);
        block.fill_prefix(4096, 0xAB);
        pool.release(block);

        let reused = pool.acquire(2049, false).unwrap();
        assert_eq!(reused.capacity(), 4096);
        assert!(reused.as_slice(4096).iter().all(|&b| b == 0));
        pool.release(reused);
        assert_eq!(pool.clear(), 4096);
        assert_eq!(gov.stats().used_bytes, 0);
    }

    #[test]
    fn intrusive_freelist_wipes_header_and_tail_over_64_blocks() {
        let gov = Arc::new(MemoryGovernor::unlimited());
        let cfg = PoolConfig {
            max_pool_bytes: 1024 * 1024,
            max_cached_bytes: 16 * 1024 * 1024,
            max_blocks_per_bin: 128,
            zero_on_recycle: true,
        };
        let pool = PoolCore::new(Arc::clone(&gov), cfg);
        let count = 80usize;
        let mut blocks = Vec::with_capacity(count);
        for _ in 0..count {
            let mut blk = pool.acquire(128, false).unwrap();
            assert_eq!(blk.capacity(), 128);
            blk.fill_prefix(128, 0xCD);
            blocks.push(blk);
        }
        for blk in blocks {
            pool.release(blk);
        }
        assert_eq!(pool.stats().cached_blocks, count);
        assert_eq!(pool.stats().cached_bytes, count * 128);

        let mut reused = Vec::with_capacity(count);
        for _ in 0..count {
            let blk = pool.acquire(96, false).unwrap();
            assert_eq!(blk.capacity(), 128);
            let full = blk.as_slice(128);
            // Both embedded freelist link header `[0..8]` and tail `[96..128]` must be zeroed.
            assert!(full[..8].iter().all(|&b| b == 0));
            assert!(full[96..128].iter().all(|&b| b == 0));
            assert!(full.iter().all(|&b| b == 0));
            reused.push(blk);
        }
        for blk in reused {
            pool.release(blk);
        }
        assert_eq!(pool.clear(), count * 128);
        assert_eq!(gov.stats().used_bytes, 0);

        // Even with `zero_on_recycle = false`, popping must still clear the `FreeNode` header.
        let cfg_no_zero = PoolConfig {
            zero_on_recycle: false,
            ..cfg
        };
        let pool2 = PoolCore::new(Arc::clone(&gov), cfg_no_zero);
        let mut b1 = pool2.acquire(64, false).unwrap();
        let mut b2 = pool2.acquire(64, false).unwrap();
        b1.fill_prefix(64, 0xEE);
        b2.fill_prefix(64, 0xEE);
        pool2.release(b1);
        pool2.release(b2);
        let r = pool2.acquire(4, true).unwrap();
        let header = &r.as_slice(64)[..core::mem::size_of::<usize>()];
        assert!(header.iter().all(|&b| b == 0));
        pool2.release(r);
        assert_eq!(pool2.clear(), 128);
        assert_eq!(gov.stats().used_bytes, 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn poisoned_mutex_stats_consistent_release_frees_and_drop_releases_gov() {
        let gov = Arc::new(MemoryGovernor::unlimited());
        let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
        let blk = pool.acquire(4096, true).unwrap();
        pool.release(blk);
        assert_eq!(pool.stats().cached_bytes, 4096);
        assert_eq!(pool.stats().cached_blocks, 1);

        let pool_for_panic = Arc::clone(&pool);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = pool_for_panic.state.0.lock().unwrap();
            panic!("intentional mutex poison");
        }));
        assert!(res.is_err());

        let st = pool.stats();
        assert_eq!(st.cached_bytes, 4096);
        assert_eq!(st.cached_blocks, 1);

        // Returning another block while poisoned must free it physically instead of leaking.
        let extra = OwnedBlock::allocate_exact(4096, true).unwrap();
        let _ = gov.try_reserve(4096).unwrap().commit();
        assert_eq!(gov.stats().used_bytes, 8192);
        pool.release(extra);
        assert_eq!(gov.stats().used_bytes, 4096);

        // Dropping the pool must drain the remaining idle block and release governor accounting.
        drop(pool);
        assert_eq!(gov.stats().used_bytes, 0);
    }
}
