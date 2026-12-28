//! Atomic memory budget accounting with RAII rollback and Phase 9 eviction hook seam.

use alloc::sync::{Arc, Weak};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bopix_error::MemError;

use crate::aligned_alloc::{MAX_ALLOC_BYTES, align_up_64};
use crate::sync::{CacheAligned, StatCounter, SyncLock};

/// Snapshot of [`MemoryGovernor`] telemetry counters.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct MemoryStats {
    /// Currently reserved bytes (includes live allocations and idle pooled cache).
    pub used_bytes: usize,
    /// Maximum reserved bytes observed since governor creation.
    pub peak_bytes: usize,
    /// Configured hard ceiling (`usize::MAX` means unlimited).
    pub limit_bytes: usize,
    /// Cumulative successful reservation count.
    pub total_alloc_count: u64,
    /// Cumulative physical release count.
    pub total_free_count: u64,
    /// Cumulative reservation rejections (budget or overflow).
    pub oom_reject_count: u64,
}

/// Extension seam implemented by pool shrinkers and Phase 9 out-of-core eviction schedulers.
pub trait EvictionPolicy: Send + Sync {
    /// Attempts to free at least `needed_bytes`, returning the bytes actually reclaimed.
    fn try_reclaim(&self, needed_bytes: usize) -> usize;
}

struct UsedAndPeak {
    used_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

#[allow(clippy::struct_field_names)] // Mirrors public `GovernorStats` field names verbatim.
struct GovTelemetry {
    total_alloc_count: StatCounter,
    total_free_count: StatCounter,
    oom_reject_count: StatCounter,
}

struct EvictGuard<'a>(&'a AtomicBool);

impl Drop for EvictGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Tracks total reserved bytes across global allocations and pooled blocks atomically.
pub struct MemoryGovernor {
    limit_bytes: CacheAligned<AtomicUsize>,
    usage: CacheAligned<UsedAndPeak>,
    telemetry: CacheAligned<GovTelemetry>,
    evicting: AtomicBool,
    evictor: SyncLock<Option<Weak<dyn EvictionPolicy>>>,
}

impl MemoryGovernor {
    /// Creates a governor enforcing a hard ceiling of `limit_bytes`.
    #[inline]
    #[must_use]
    pub const fn new(limit_bytes: usize) -> Self {
        Self {
            limit_bytes: CacheAligned(AtomicUsize::new(limit_bytes)),
            usage: CacheAligned(UsedAndPeak {
                used_bytes: AtomicUsize::new(0),
                peak_bytes: AtomicUsize::new(0),
            }),
            telemetry: CacheAligned(GovTelemetry {
                total_alloc_count: StatCounter::new(),
                total_free_count: StatCounter::new(),
                oom_reject_count: StatCounter::new(),
            }),
            evicting: AtomicBool::new(false),
            evictor: SyncLock::new(None),
        }
    }

    /// Creates a governor with no budget cap beyond [`MAX_ALLOC_BYTES`] per allocation.
    #[inline]
    #[must_use]
    pub const fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    /// Computes overflow-safe byte size bounded by [`MAX_ALLOC_BYTES`] (`BUG-RS-013`).
    ///
    /// # Errors
    ///
    /// Returns [`MemError::SizeOverflow`] or [`MemError::ExceedsIsizeMax`].
    #[inline]
    pub fn checked_byte_size(count: usize, item_size: usize) -> Result<usize, MemError> {
        let total = count
            .checked_mul(item_size)
            .ok_or(MemError::SizeOverflow { count, item_size })?;
        if total > MAX_ALLOC_BYTES {
            return Err(MemError::ExceedsIsizeMax {
                requested: total,
                max: MAX_ALLOC_BYTES,
            });
        }
        Ok(total)
    }

    /// Updates the configured ceiling for subsequent reservations.
    #[inline]
    pub fn set_limit(&self, limit_bytes: usize) {
        self.limit_bytes.0.store(limit_bytes, Ordering::Release);
    }

    /// Registers a default [`EvictionPolicy`] as a weak reference invoked automatically when
    /// [`Self::try_reserve`] hits the configured budget ceiling.
    ///
    /// Storing a [`Weak`] reference prevents `Arc` cycles when the policy (such as `PoolCore`)
    /// also retains a strong handle to this governor.
    pub fn register_evictor(&self, policy: Arc<dyn EvictionPolicy>) {
        // Drop any displaced handle outside the lock to prevent re-entrant deadlocks.
        let prev = { self.evictor.lock_recover().replace(Arc::downgrade(&policy)) };
        drop(prev);
        drop(policy);
    }

    /// Clears any default [`EvictionPolicy`] previously registered on this governor.
    pub fn clear_evictor(&self) {
        let prev = { self.evictor.lock_recover().take() };
        drop(prev);
    }

    /// Reserves `bytes` (aligned up to 64 B) atomically, returning an RAII rollback guard.
    ///
    /// When a default evictor is registered via [`Self::register_evictor`], it is invoked once
    /// outside the evictor lock before failing with [`MemError::BudgetExceeded`].
    ///
    /// # Errors
    ///
    /// Returns [`MemError::SizeOverflow`], [`MemError::ExceedsIsizeMax`], or
    /// [`MemError::BudgetExceeded`].
    pub fn try_reserve(&self, bytes: usize) -> Result<ReservationGuard<'_>, MemError> {
        let aligned = match align_up_64(bytes) {
            Ok(val) => val,
            Err(err) => {
                self.telemetry
                    .0
                    .oom_reject_count
                    .fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        };
        if aligned == 0 {
            return Ok(ReservationGuard {
                gov: self,
                bytes: 0,
                committed: true,
            });
        }

        match self.cas_reserve(aligned) {
            Ok(guard) => Ok(guard),
            Err(MemError::BudgetExceeded { .. }) => {
                if self
                    .evicting
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let _evict_guard = EvictGuard(&self.evicting);
                    // Upgrade out of the lock before calling `try_reclaim` so eviction never runs
                    // while holding the evictor mutex.
                    let default_evictor =
                        self.evictor.lock_recover().as_ref().and_then(Weak::upgrade);
                    if let Some(evictor) = default_evictor {
                        return self.try_reserve_with_evict(bytes, Some(evictor.as_ref()));
                    }
                }
                self.telemetry
                    .0
                    .oom_reject_count
                    .fetch_add(1, Ordering::Relaxed);
                let used = self.usage.0.used_bytes.load(Ordering::Acquire);
                let limit = self.limit_bytes.0.load(Ordering::Acquire);
                Err(MemError::BudgetExceeded {
                    requested: aligned,
                    used,
                    limit,
                })
            }
            Err(err) => {
                self.telemetry
                    .0
                    .oom_reject_count
                    .fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Reserves `bytes`, invoking `evictor` once before failing with [`MemError::BudgetExceeded`].
    ///
    /// # Errors
    ///
    /// Returns [`MemError::SizeOverflow`], [`MemError::ExceedsIsizeMax`], or
    /// [`MemError::BudgetExceeded`].
    pub fn try_reserve_with_evict(
        &self,
        bytes: usize,
        evictor: Option<&dyn EvictionPolicy>,
    ) -> Result<ReservationGuard<'_>, MemError> {
        let aligned = match align_up_64(bytes) {
            Ok(val) => val,
            Err(err) => {
                self.telemetry
                    .0
                    .oom_reject_count
                    .fetch_add(1, Ordering::Relaxed);
                return Err(err);
            }
        };
        if aligned == 0 {
            return Ok(ReservationGuard {
                gov: self,
                bytes: 0,
                committed: true,
            });
        }

        match self.cas_reserve(aligned) {
            Ok(guard) => Ok(guard),
            Err(MemError::BudgetExceeded { .. }) => {
                if let Some(policy) = evictor {
                    let reclaimed = policy.try_reclaim(aligned);
                    if reclaimed > 0 {
                        return self.cas_reserve(aligned).inspect_err(|_| {
                            self.telemetry
                                .0
                                .oom_reject_count
                                .fetch_add(1, Ordering::Relaxed);
                        });
                    }
                }
                self.telemetry
                    .0
                    .oom_reject_count
                    .fetch_add(1, Ordering::Relaxed);
                let used = self.usage.0.used_bytes.load(Ordering::Acquire);
                let limit = self.limit_bytes.0.load(Ordering::Acquire);
                Err(MemError::BudgetExceeded {
                    requested: aligned,
                    used,
                    limit,
                })
            }
            Err(err) => {
                self.telemetry
                    .0
                    .oom_reject_count
                    .fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    fn cas_reserve(&self, aligned: usize) -> Result<ReservationGuard<'_>, MemError> {
        let mut cur = self.usage.0.used_bytes.load(Ordering::Relaxed);
        loop {
            let limit = self.limit_bytes.0.load(Ordering::Acquire);
            let Some(next) = cur.checked_add(aligned) else {
                return Err(MemError::SizeOverflow {
                    count: aligned,
                    item_size: 1,
                });
            };
            if next > limit {
                return Err(MemError::BudgetExceeded {
                    requested: aligned,
                    used: cur,
                    limit,
                });
            }
            match self.usage.0.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.update_peak(next);
                    self.telemetry
                        .0
                        .total_alloc_count
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(ReservationGuard {
                        gov: self,
                        bytes: aligned,
                        committed: false,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Physically releases `bytes` previously committed via [`Self::try_reserve`].
    #[inline]
    pub fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let prev = self.usage.0.used_bytes.fetch_sub(bytes, Ordering::AcqRel);
        debug_assert!(prev >= bytes, "memory governor underflow");
        self.telemetry
            .0
            .total_free_count
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Returns a best-effort snapshot of governor telemetry.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> MemoryStats {
        MemoryStats {
            used_bytes: self.usage.0.used_bytes.load(Ordering::Acquire),
            peak_bytes: self.usage.0.peak_bytes.load(Ordering::Acquire),
            limit_bytes: self.limit_bytes.0.load(Ordering::Acquire),
            total_alloc_count: self.telemetry.0.total_alloc_count.load(Ordering::Relaxed),
            total_free_count: self.telemetry.0.total_free_count.load(Ordering::Relaxed),
            oom_reject_count: self.telemetry.0.oom_reject_count.load(Ordering::Relaxed),
        }
    }

    fn update_peak(&self, candidate: usize) {
        let mut peak = self.usage.0.peak_bytes.load(Ordering::Relaxed);
        while candidate > peak {
            match self.usage.0.peak_bytes.compare_exchange_weak(
                peak,
                candidate,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
    }
}

/// RAII reservation guard that automatically refunds reserved bytes if allocation fails.
pub struct ReservationGuard<'a> {
    gov: &'a MemoryGovernor,
    bytes: usize,
    committed: bool,
}

impl ReservationGuard<'_> {
    /// Returns the exact 64-byte-aligned byte count reserved.
    #[inline]
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Transfers ownership of the reserved byte count to a live buffer.
    #[inline]
    #[must_use]
    pub fn commit(mut self) -> usize {
        self.committed = true;
        self.bytes
    }
}

impl Drop for ReservationGuard<'_> {
    fn drop(&mut self) {
        if !self.committed && self.bytes > 0 {
            self.gov
                .usage
                .0
                .used_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
            self.gov
                .telemetry
                .0
                .total_free_count
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}
