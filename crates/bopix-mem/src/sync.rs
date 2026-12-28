//! Lightweight mutex abstraction supporting both `no_std` (spinlock) and `std` (OS mutex).

use core::ops::{Deref, DerefMut};

use bopix_error::MemError;

#[cfg(feature = "std")]
mod imp {
    use core::ops::{Deref, DerefMut};
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use bopix_error::MemError;

    pub(crate) struct Lock<T>(Mutex<T>);

    pub(crate) struct Guard<'a, T>(MutexGuard<'a, T>);

    impl<T> Lock<T> {
        #[inline]
        pub(crate) const fn new(value: T) -> Self {
            Self(Mutex::new(value))
        }

        #[inline]
        pub(crate) fn lock(&self) -> Result<Guard<'_, T>, MemError> {
            self.0.lock().map(Guard).map_err(|_| MemError::LockPoisoned)
        }

        #[inline]
        pub(crate) fn lock_recover(&self) -> Guard<'_, T> {
            Guard(self.0.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }

    impl<T> Deref for Guard<'_, T> {
        type Target = T;
        #[inline]
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl<T> DerefMut for Guard<'_, T> {
        #[inline]
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.0
        }
    }
}

#[cfg(not(feature = "std"))]
mod imp {
    use core::cell::UnsafeCell;
    use core::ops::{Deref, DerefMut};
    use core::sync::atomic::{AtomicBool, Ordering};

    use bopix_error::MemError;

    /// Bounded-backoff TTAS spin mutex for `#![no_std]` environments where OS blocking is
    /// unavailable.
    ///
    /// Critical sections inside `bopix-mem` never call physical block deallocation (`dealloc`) or
    /// blocking I/O while holding this lock. `PoolCore::shrink_by` pops into a stack-allocated
    /// batch array with zero heap allocation under the lock, and `PoolCore::release` pushes onto
    /// an intrusive freelist with zero heap allocation regardless of `max_blocks_per_bin`.
    pub(crate) struct Lock<T> {
        locked: AtomicBool,
        value: UnsafeCell<T>,
    }

    #[inline]
    fn spin_backoff(spins: &mut u32) {
        for _ in 0..*spins {
            core::hint::spin_loop();
        }
        if *spins < 64 {
            *spins <<= 1;
        }
    }

    // SAFETY: Access to `value` is strictly serialized by the atomic `locked` flag.
    #[allow(unsafe_code)]
    unsafe impl<T: Send> Send for Lock<T> {}
    // SAFETY: Mutual exclusion guarantees at most one `&mut T` or concurrent lock-holders.
    #[allow(unsafe_code)]
    unsafe impl<T: Send> Sync for Lock<T> {}

    pub(crate) struct Guard<'a, T>(&'a Lock<T>);

    impl<T> Lock<T> {
        #[inline]
        pub(crate) const fn new(value: T) -> Self {
            Self {
                locked: AtomicBool::new(false),
                value: UnsafeCell::new(value),
            }
        }

        #[inline]
        #[allow(clippy::unnecessary_wraps)] // Matches `std::sync::Mutex` poisoning signature.
        pub(crate) fn lock(&self) -> Result<Guard<'_, T>, MemError> {
            Ok(self.lock_recover())
        }

        #[inline]
        pub(crate) fn lock_recover(&self) -> Guard<'_, T> {
            let mut spins: u32 = 1;
            loop {
                // TTAS: spin on shared read-only loads to avoid MESI RFO cache-line storms.
                while self.locked.load(Ordering::Relaxed) {
                    spin_backoff(&mut spins);
                }
                if self
                    .locked
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return Guard(self);
                }
                spin_backoff(&mut spins);
            }
        }
    }

    impl<T> Deref for Guard<'_, T> {
        type Target = T;
        #[inline]
        fn deref(&self) -> &Self::Target {
            // SAFETY: Holding `Guard` proves exclusive ownership of `locked == true`.
            #[allow(unsafe_code)]
            unsafe {
                &*self.0.value.get()
            }
        }
    }

    impl<T> DerefMut for Guard<'_, T> {
        #[inline]
        fn deref_mut(&mut self) -> &mut Self::Target {
            // SAFETY: Holding `Guard` proves exclusive mutable ownership of `locked == true`.
            #[allow(unsafe_code)]
            unsafe {
                &mut *self.0.value.get()
            }
        }
    }

    impl<T> Drop for Guard<'_, T> {
        #[inline]
        fn drop(&mut self) {
            self.0.locked.store(false, Ordering::Release);
        }
    }
}

pub(crate) struct SyncLock<T>(imp::Lock<T>);

pub(crate) struct SyncGuard<'a, T>(imp::Guard<'a, T>);

impl<T> SyncLock<T> {
    #[inline]
    pub(crate) const fn new(value: T) -> Self {
        Self(imp::Lock::new(value))
    }

    #[inline]
    pub(crate) fn lock(&self) -> Result<SyncGuard<'_, T>, MemError> {
        self.0.lock().map(SyncGuard)
    }

    #[inline]
    pub(crate) fn lock_recover(&self) -> SyncGuard<'_, T> {
        SyncGuard(self.0.lock_recover())
    }
}

impl<T> Deref for SyncGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for SyncGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Pads `T` to a 64-byte cache line to prevent false sharing across contended atomics and locks.
#[repr(align(64))]
pub(crate) struct CacheAligned<T>(pub(crate) T);

/// Monotonic telemetry counter backed by `AtomicU64` when available and `AtomicU32` otherwise.
pub(crate) struct StatCounter {
    #[cfg(target_has_atomic = "64")]
    inner: core::sync::atomic::AtomicU64,
    #[cfg(not(target_has_atomic = "64"))]
    inner: core::sync::atomic::AtomicU32,
}

impl StatCounter {
    #[inline]
    pub(crate) const fn new() -> Self {
        #[cfg(target_has_atomic = "64")]
        {
            Self {
                inner: core::sync::atomic::AtomicU64::new(0),
            }
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            Self {
                inner: core::sync::atomic::AtomicU32::new(0),
            }
        }
    }

    #[inline]
    pub(crate) fn fetch_add(&self, delta: u64, order: core::sync::atomic::Ordering) {
        #[cfg(target_has_atomic = "64")]
        {
            self.inner.fetch_add(delta, order);
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            #[allow(clippy::cast_possible_truncation)]
            self.inner.fetch_add(delta as u32, order);
        }
    }

    #[inline]
    pub(crate) fn load(&self, order: core::sync::atomic::Ordering) -> u64 {
        #[cfg(target_has_atomic = "64")]
        {
            self.inner.load(order)
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            u64::from(self.inner.load(order))
        }
    }
}
