//! Golden tests `G-MEM-01`..`G-MEM-24` covering alignment, governor, TLSF-8 pool, and export guard.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bopix_error::{ErrorCode, MemError};
use bopix_mem::{
    AtomicExportState, BUFFER_ALIGN, EvictionPolicy, ExportStateSnapshot, ExternalBufferOwner,
    MAX_ALLOC_BYTES, MemoryGovernor, PoolConfig, PoolCore, SharedBuffer, align_up_64,
    dangling_aligned_ptr, size_to_bin,
};

#[test]
fn g_mem_01_alignment_multiple_sizes() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    for &sz in &[1, 7, 63, 64, 65, 4096, 4097, 1024 * 1024] {
        let buf = SharedBuffer::alloc_zeroed(sz, &gov).unwrap();
        assert_eq!(buf.as_ptr().addr() % BUFFER_ALIGN, 0);
        assert_eq!(buf.capacity() % BUFFER_ALIGN, 0);
        assert!(buf.capacity() >= sz);
        assert_eq!(buf.len(), sz);
    }
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn g_mem_02_zero_byte_sentinel() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let ptr = dangling_aligned_ptr();
    assert_eq!(ptr.as_ptr().addr() % BUFFER_ALIGN, 0);
    let b1 = SharedBuffer::alloc_zeroed(0, &gov).unwrap();
    let b2 = SharedBuffer::empty();
    assert!(b1.is_empty());
    assert_eq!(b1.capacity(), 0);
    assert_eq!(b1.as_ptr().addr() % BUFFER_ALIGN, 0);
    assert_eq!(b2.try_begin_read().unwrap().len(), 0);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn g_mem_03_checked_mul_overflow() {
    let err = MemoryGovernor::checked_byte_size(usize::MAX, 2).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemSizeOverflow);
}

#[test]
fn g_mem_04_isize_max_rejected() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let too_big = (isize::MAX as usize) + 1;
    let err = gov.try_reserve(too_big).err().unwrap();
    assert!(matches!(
        err,
        MemError::ExceedsIsizeMax { .. } | MemError::SizeOverflow { .. }
    ));
    let exact_over = MAX_ALLOC_BYTES + 1;
    assert_eq!(
        align_up_64(exact_over).unwrap_err().code(),
        ErrorCode::MemExceedsIsizeMax
    );
}

#[test]
fn g_mem_05_budget_exact_fit_and_reject() {
    let gov = Arc::new(MemoryGovernor::new(128));
    let _b1 = SharedBuffer::alloc_zeroed(64, &gov).unwrap();
    let _b2 = SharedBuffer::alloc_zeroed(64, &gov).unwrap();
    let err = SharedBuffer::alloc_zeroed(1, &gov).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBudgetExceeded);
    assert_eq!(gov.stats().used_bytes, 128);
    assert_eq!(gov.stats().peak_bytes, 128);
}

#[test]
fn g_mem_06_reservation_guard_rollback() {
    let gov = MemoryGovernor::new(1024);
    {
        let _guard = gov.try_reserve(256).unwrap();
        assert_eq!(gov.stats().used_bytes, 256);
    }
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn g_mem_07_to_10_tlsf8_bijection_and_waste() {
    let max_p = 64 * 1024 * 1024;
    assert_eq!(size_to_bin(0, max_p), None);
    assert_eq!(size_to_bin(max_p + 1, max_p), None);
    assert_eq!(size_to_bin(1, max_p), Some((0, 64)));
    assert_eq!(size_to_bin(4096, max_p), Some((6, 4096)));
    assert_eq!(size_to_bin(4097, max_p), Some((7, 4608)));
    assert_eq!(size_to_bin(8192, max_p), Some((14, 8192)));
    assert_eq!(size_to_bin(8193, max_p), Some((15, 9216)));
    assert_eq!(size_to_bin(max_p, max_p), Some((118, max_p)));
    assert_eq!(size_to_bin(max_p - 1, max_p), Some((118, max_p)));

    for req in 1..=65536 {
        let (bin, cap) = size_to_bin(req, max_p).unwrap();
        assert!(cap >= req);
        assert_eq!(cap % 64, 0);
        // Bijective idempotence on bin capacity.
        assert_eq!(size_to_bin(cap, max_p), Some((bin, cap)));
        if req > 4096 {
            assert!(
                (cap - req) * 8 < req,
                "waste >= 12.5% at req={req}, cap={cap}"
            );
        }
    }
}

#[test]
fn g_mem_11_pool_dropped_before_live_buffer() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let live = {
        let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
        SharedBuffer::from_bytes_pooled(b"bopix-pool-lifetime", &pool).unwrap()
    };
    assert_eq!(&*live.try_begin_read().unwrap(), b"bopix-pool-lifetime");
    assert!(gov.stats().used_bytes > 0);
    drop(live);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn g_mem_12_pool_cap_eviction_and_reuse() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let cfg = PoolConfig {
        max_pool_bytes: 16384,
        max_cached_bytes: 8192,
        max_blocks_per_bin: 2,
        zero_on_recycle: true,
    };
    let pool = PoolCore::new(Arc::clone(&gov), cfg);
    let b1 = SharedBuffer::alloc_pooled_filled_with(4096, &pool, 0xAB).unwrap();
    drop(b1);
    assert_eq!(pool.stats().recycled, 1);
    assert_eq!(pool.stats().cached_bytes, 4096);

    // Zero-on-recycle clears stale bytes on reuse.
    let b2 = SharedBuffer::alloc_pooled_filled_with(4096, &pool, 0).unwrap();
    assert_eq!(pool.stats().hits, 1);
    assert!(b2.try_begin_read().unwrap().iter().all(|&x| x == 0));

    // Cache cap evicts overflow blocks physically.
    let c1 = SharedBuffer::alloc_pooled_zeroed(4096, &pool).unwrap();
    let c2 = SharedBuffer::alloc_pooled_zeroed(4096, &pool).unwrap();
    drop((b2, c1, c2));
    assert!(pool.stats().cached_bytes <= 8192);
    assert!(pool.stats().evicted >= 1);
    let before_clear = pool.stats().cached_bytes;
    assert_eq!(pool.clear(), before_clear);
    assert_eq!(pool.stats().cached_bytes, 0);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn g_mem_13_to_16_export_guards_and_cow_n32() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let mut buf = SharedBuffer::from_bytes(b"original!", &gov).unwrap();
    let lease = buf.begin_export_ro().unwrap();
    assert_eq!(buf.export_count(), 1);
    assert_eq!(
        buf.try_begin_write_in_place("mutate").err().unwrap().code(),
        ErrorCode::MemBufferExported
    );

    // Trap N32: COW allocates a fresh buffer leaving exported bytes intact.
    {
        let mut w = buf.make_unique_write().unwrap();
        w.copy_from_slice(b"modified!");
    }
    assert_eq!(lease.as_bytes().unwrap(), b"original!");
    assert_eq!(&*buf.try_begin_read().unwrap(), b"modified!");
    drop(lease);

    // RW export excludes both reads and additional exports.
    let mut rw = buf.begin_export_rw().unwrap();
    assert!(buf.try_begin_read().is_err());
    assert!(buf.begin_export_ro().is_err());
    rw.as_bytes_mut().unwrap().copy_from_slice(b"external!");
    drop(rw);
    assert_eq!(&*buf.try_begin_read().unwrap(), b"external!");

    // Freeze permanently blocks in-place write.
    buf.freeze_readonly();
    assert!(buf.is_frozen());
    assert!(buf.try_begin_write_in_place("write_frozen").is_err());
    assert!(buf.begin_export_rw().is_err());
    let ro = buf.begin_export_ro().unwrap();
    assert_eq!(ro.as_bytes().unwrap(), b"external!");
}

#[test]
fn g_mem_17_to_24_pool_budget_eviction_and_deep_copy() {
    let gov = Arc::new(MemoryGovernor::new(16384));
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
    let a = SharedBuffer::alloc_pooled_zeroed(8192, &pool).unwrap();
    drop(a); // Cached idle inside pool (still counted by governor = 8192).
    // Requesting 16384 forces governor to evict the idle 8192 block first.
    let b = SharedBuffer::alloc_pooled_zeroed(16384, &pool).unwrap();
    assert_eq!(gov.stats().used_bytes, 16384);
    assert!(pool.stats().evicted >= 1);

    let copy = b.deep_copy(None).err().unwrap();
    assert_eq!(copy.code(), ErrorCode::MemBudgetExceeded);
    drop(b);
    // Idle pooled block remains accounted by governor until explicitly cleared or pool dropped.
    assert_eq!(pool.stats().cached_bytes, 16384);
    assert_eq!(gov.stats().used_bytes, 16384);
    assert_eq!(pool.clear(), 16384);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn g_mem_24_concurrent_read_leases_block_writer_until_drop() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let mut buf = SharedBuffer::from_bytes(b"shared-read", &gov).unwrap();
    {
        let r1 = buf.try_begin_read().unwrap();
        let r2 = buf.try_begin_read().unwrap();
        assert_eq!(&*r1, b"shared-read");
        assert_eq!(&*r2, b"shared-read");
        assert_eq!(buf.export_count(), 2);
        drop((r1, r2));
    }
    assert_eq!(buf.export_count(), 0);
    let mut w = buf.try_begin_write_in_place("after_readers").unwrap();
    w[0] = b'S';
    drop(w);
    assert_eq!(&*buf.try_begin_read().unwrap(), b"Shared-read");
}

#[test]
fn def_f1_001_pooled_fill_and_from_bytes_on_empty_pool_miss() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());

    let filled = SharedBuffer::alloc_pooled_filled_with(4097, &pool, 0x5A).unwrap();
    assert_eq!(pool.stats().misses, 1);
    assert_eq!(filled.len(), 4097);
    assert!(filled.try_begin_read().unwrap().iter().all(|&b| b == 0x5A));

    let src: Vec<u8> = (0u8..=255).cycle().take(500).collect();
    let copied = SharedBuffer::from_bytes_pooled(&src, &pool).unwrap();
    assert_eq!(pool.stats().misses, 2);
    assert_eq!(&*copied.try_begin_read().unwrap(), src.as_slice());

    drop((filled, copied));
    let _ = pool.clear();
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn def_f1_002_non_bin_boundary_max_pool_bytes() {
    assert_eq!(size_to_bin(4700, 5000), None);
    assert_eq!(size_to_bin(65, 100), None);
    assert_eq!(size_to_bin(4500, 5000), Some((7, 4608)));
    assert_eq!(size_to_bin(64, 100), Some((0, 64)));
    assert_eq!(size_to_bin(1, 63), None);

    let gov = Arc::new(MemoryGovernor::unlimited());
    let cfg_5000 = PoolConfig {
        max_pool_bytes: 5000,
        ..PoolConfig::default()
    };
    let pool_5000 = PoolCore::new(Arc::clone(&gov), cfg_5000);
    let big = SharedBuffer::alloc_pooled_zeroed(4700, &pool_5000).unwrap();
    drop(big);
    assert_eq!(pool_5000.stats().bypassed, 1);
    assert_eq!(pool_5000.stats().recycled, 0);
    assert_eq!(pool_5000.stats().cached_bytes, 0);
    assert_eq!(gov.stats().used_bytes, 0);

    let fit = SharedBuffer::alloc_pooled_zeroed(4500, &pool_5000).unwrap();
    drop(fit);
    assert_eq!(pool_5000.stats().recycled, 1);
    assert_eq!(pool_5000.stats().cached_bytes, 4608);
    assert_eq!(pool_5000.clear(), 4608);

    let cfg_100 = PoolConfig {
        max_pool_bytes: 100,
        ..PoolConfig::default()
    };
    let pool_100 = PoolCore::new(Arc::clone(&gov), cfg_100);
    let over = SharedBuffer::alloc_pooled_zeroed(65, &pool_100).unwrap();
    drop(over);
    assert_eq!(pool_100.stats().bypassed, 1);
    assert_eq!(pool_100.stats().recycled, 0);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn def_f1_003_shrink_by_zero_preserves_cached_blocks() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
    let b1 = SharedBuffer::alloc_pooled_zeroed(4096, &pool).unwrap();
    let b2 = SharedBuffer::alloc_pooled_zeroed(8192, &pool).unwrap();
    drop((b1, b2));
    assert_eq!(pool.stats().cached_blocks, 2);
    assert_eq!(pool.stats().cached_bytes, 12288);

    assert_eq!(pool.shrink_by(0), 0);
    assert_eq!(pool.stats().cached_blocks, 2);
    assert_eq!(pool.stats().cached_bytes, 12288);
    assert_eq!(pool.clear(), 12288);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn def_f1_004_oom_reject_count_exact_once_semantics() {
    // (a) Eviction-assisted success must record 0 rejections.
    let gov_a = Arc::new(MemoryGovernor::new(16384));
    let pool_a = PoolCore::new(Arc::clone(&gov_a), PoolConfig::default());
    let cached = SharedBuffer::alloc_pooled_zeroed(8192, &pool_a).unwrap();
    drop(cached);
    let full = SharedBuffer::alloc_pooled_zeroed(16384, &pool_a).unwrap();
    assert_eq!(gov_a.stats().oom_reject_count, 0);
    drop(full);
    assert_eq!(pool_a.clear(), 16384);

    // (b) Eviction reclaiming > 0 bytes followed by retry failure must record 1 rejection.
    let gov_b = Arc::new(MemoryGovernor::new(16384));
    let pool_b = PoolCore::new(Arc::clone(&gov_b), PoolConfig::default());
    let live = SharedBuffer::alloc_pooled_zeroed(12288, &pool_b).unwrap();
    let idle = SharedBuffer::alloc_pooled_zeroed(4096, &pool_b).unwrap();
    drop(idle);
    let err = SharedBuffer::alloc_pooled_zeroed(8192, &pool_b).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBudgetExceeded);
    assert_eq!(gov_b.stats().oom_reject_count, 1);
    assert_eq!(pool_b.stats().cached_bytes, 0);
    drop(live);
    let _ = pool_b.clear();

    // (c) Overflow beyond MAX_ALLOC_BYTES must record exactly 1 rejection.
    let gov_c = Arc::new(MemoryGovernor::unlimited());
    let err_over = gov_c.try_reserve(MAX_ALLOC_BYTES + 1).err().unwrap();
    assert_eq!(err_over.code(), ErrorCode::MemExceedsIsizeMax);
    assert_eq!(gov_c.stats().oom_reject_count, 1);
    let err_max = gov_c.try_reserve(usize::MAX).err().unwrap();
    assert_eq!(err_max.code(), ErrorCode::MemSizeOverflow);
    assert_eq!(gov_c.stats().oom_reject_count, 2);
}

#[test]
fn def_f1_018_zero_on_recycle_smaller_reuse_is_zeroed() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let cfg = PoolConfig {
        zero_on_recycle: true,
        ..PoolConfig::default()
    };
    let pool = PoolCore::new(Arc::clone(&gov), cfg);
    let b1 = SharedBuffer::alloc_pooled_filled_with(4096, &pool, 0xAB).unwrap();
    drop(b1);
    let b2 = SharedBuffer::alloc_pooled_zeroed(2049, &pool).unwrap();
    assert_eq!(pool.stats().hits, 1);
    assert!(b2.try_begin_read().unwrap().iter().all(|&b| b == 0));
    drop(b2);
    assert_eq!(pool.clear(), 4096);
    assert_eq!(gov.stats().used_bytes, 0);
}

struct DropCounterOwner {
    drops: Arc<AtomicUsize>,
    // `Vec<u8>` avoids `Box` `Unique` retags when moved into the owner under Miri Stacked Borrows.
    _backing: Vec<u8>,
}

impl ExternalBufferOwner for DropCounterOwner {}

impl Drop for DropCounterOwner {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn boost_external_buffer_readonly_and_writable_owner_lifetime() {
    let drops_ro = Arc::new(AtomicUsize::new(0));
    let mut ro_backing = vec![0x33u8; 128];
    let ro_ptr = std::ptr::NonNull::new(ro_backing.as_mut_ptr()).unwrap();
    let ro_owner: Arc<dyn ExternalBufferOwner> = Arc::new(DropCounterOwner {
        drops: Arc::clone(&drops_ro),
        _backing: ro_backing,
    });
    // SAFETY: `ro_ptr` points to the heap slice owned by `ro_owner` and stays live until drop.
    let mut ro_buf =
        unsafe { SharedBuffer::from_external(ro_ptr, 128, 128, true, ro_owner) }.unwrap();
    assert!(ro_buf.is_frozen());
    assert!(ro_buf.governor().is_none());
    assert_eq!(
        ro_buf
            .try_begin_write_in_place("mut_ro_ext")
            .err()
            .unwrap()
            .code(),
        ErrorCode::MemBufferExported
    );
    assert_eq!(
        ro_buf.make_unique_write().err().unwrap().code(),
        ErrorCode::MemBufferExported
    );
    let ro_clone = ro_buf.clone();
    let ro_export = ro_buf.begin_export_ro().unwrap();
    assert!(ro_export.as_bytes().unwrap().iter().all(|&b| b == 0x33));
    drop(ro_buf);
    assert_eq!(drops_ro.load(Ordering::SeqCst), 0);
    drop(ro_clone);
    assert_eq!(drops_ro.load(Ordering::SeqCst), 0);
    drop(ro_export);
    assert_eq!(drops_ro.load(Ordering::SeqCst), 1);

    // Writable external buffer allows in-place mutation and drops owner once.
    let mut_drops = Arc::new(AtomicUsize::new(0));
    let mut mut_backing = vec![0x11u8; 96];
    let mut_ptr = std::ptr::NonNull::new(mut_backing.as_mut_ptr()).unwrap();
    let mut_owner: Arc<dyn ExternalBufferOwner> = Arc::new(DropCounterOwner {
        drops: Arc::clone(&mut_drops),
        _backing: mut_backing,
    });
    // SAFETY: `mut_ptr` points to the heap slice owned by `mut_owner` with exclusive ownership.
    let mut mut_buf =
        unsafe { SharedBuffer::from_external(mut_ptr, 64, 96, false, mut_owner) }.unwrap();
    assert!(!mut_buf.is_frozen());
    {
        let mut w = mut_buf.try_begin_write_in_place("mut_rw_ext").unwrap();
        w.fill(0x77);
    }
    {
        let mut w2 = mut_buf.make_unique_write().unwrap();
        w2[0] = 0x99;
    }
    let read = mut_buf.try_begin_read().unwrap();
    assert_eq!(read[0], 0x99);
    assert!(read[1..].iter().all(|&b| b == 0x77));
    drop(read);
    drop(mut_buf);
    assert_eq!(mut_drops.load(Ordering::SeqCst), 1);

    // Validation bounds and zero-capacity sentinel owner retention.
    let drops_err = Arc::new(AtomicUsize::new(0));
    let err_owner: Arc<dyn ExternalBufferOwner> = Arc::new(DropCounterOwner {
        drops: Arc::clone(&drops_err),
        _backing: Vec::new(),
    });
    // SAFETY: Validation fails before dereferencing the dangling pointer.
    let err_range = unsafe {
        SharedBuffer::from_external(dangling_aligned_ptr(), 10, 8, true, Arc::clone(&err_owner))
    };
    assert_eq!(err_range.unwrap_err().code(), ErrorCode::MemInvalidRange);
    // SAFETY: Validation fails before dereferencing the dangling pointer.
    let err_max = unsafe {
        SharedBuffer::from_external(
            dangling_aligned_ptr(),
            0,
            MAX_ALLOC_BYTES + 1,
            true,
            Arc::clone(&err_owner),
        )
    };
    assert_eq!(err_max.unwrap_err().code(), ErrorCode::MemExceedsIsizeMax);
    // SAFETY: Zero capacity never dereferences `ptr` and normalizes to dangling sentinel.
    let empty_ext =
        unsafe { SharedBuffer::from_external(dangling_aligned_ptr(), 0, 0, true, err_owner) }
            .unwrap();
    assert!(empty_ext.is_empty());
    assert_eq!(empty_ext.capacity(), 0);
    assert_eq!(empty_ext.as_ptr().addr() % BUFFER_ALIGN, 0);
    assert_eq!(drops_err.load(Ordering::SeqCst), 0);
    drop(empty_ext);
    assert_eq!(drops_err.load(Ordering::SeqCst), 1);
}

struct ReentrantEvictor {
    gov: Arc<MemoryGovernor>,
    calls: AtomicUsize,
}

impl EvictionPolicy for ReentrantEvictor {
    fn try_reclaim(&self, needed_bytes: usize) -> usize {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // Re-entering `try_reserve` while already evicting must fail cleanly without recursion.
        let nested = self.gov.try_reserve(needed_bytes);
        assert!(nested.is_err());
        0
    }
}

#[test]
fn boost_governor_default_evictor_and_recursion_guard() {
    let gov = Arc::new(MemoryGovernor::new(16384));
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
    gov.register_evictor(Arc::clone(&pool) as Arc<dyn EvictionPolicy>);

    let cached = SharedBuffer::alloc_pooled_zeroed(8192, &pool).unwrap();
    drop(cached);
    assert_eq!(pool.stats().cached_bytes, 8192);

    // `alloc_zeroed` uses `gov.try_reserve`, which must auto-evict the registered pool.
    let global = SharedBuffer::alloc_zeroed(16384, &gov).unwrap();
    assert_eq!(gov.stats().used_bytes, 16384);
    assert_eq!(gov.stats().oom_reject_count, 0);
    assert_eq!(pool.stats().cached_bytes, 0);
    drop(global);
    assert_eq!(gov.stats().used_bytes, 0);

    // Recursive evictor must not deadlock or stack-overflow.
    let re_gov = Arc::new(MemoryGovernor::new(128));
    let re_evictor = Arc::new(ReentrantEvictor {
        gov: Arc::clone(&re_gov),
        calls: AtomicUsize::new(0),
    });
    re_gov.register_evictor(Arc::clone(&re_evictor) as Arc<dyn EvictionPolicy>);
    let err = SharedBuffer::alloc_zeroed(256, &re_gov).unwrap_err();
    assert_eq!(err.code(), ErrorCode::MemBudgetExceeded);
    assert_eq!(re_evictor.calls.load(Ordering::SeqCst), 1);

    // Clearing removes the hook so subsequent failures do not invoke it.
    re_gov.clear_evictor();
    let err2 = SharedBuffer::alloc_zeroed(256, &re_gov).unwrap_err();
    assert_eq!(err2.code(), ErrorCode::MemBudgetExceeded);
    assert_eq!(re_evictor.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn boost_export_state_snapshot_consistency() {
    let st = AtomicExportState::new();
    assert_eq!(
        st.snapshot(),
        ExportStateSnapshot {
            writing: false,
            frozen: false,
            export_count: 0,
        }
    );

    st.try_begin_export_ro().unwrap();
    st.try_begin_export_ro().unwrap();
    assert_eq!(
        st.snapshot(),
        ExportStateSnapshot {
            writing: false,
            frozen: false,
            export_count: 2,
        }
    );
    st.end_export_ro();
    st.end_export_ro();

    st.try_begin_write("w").unwrap();
    assert_eq!(
        st.snapshot(),
        ExportStateSnapshot {
            writing: true,
            frozen: false,
            export_count: 0,
        }
    );
    st.end_write();

    st.try_begin_export_rw("rw").unwrap();
    assert_eq!(
        st.snapshot(),
        ExportStateSnapshot {
            writing: true,
            frozen: false,
            export_count: 1,
        }
    );
    st.end_export_rw();

    st.freeze_readonly();
    assert_eq!(
        st.snapshot(),
        ExportStateSnapshot {
            writing: false,
            frozen: true,
            export_count: 0,
        }
    );
}

#[test]
fn boost_alignment_bitmask_and_governor_accessor() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
    let empty = SharedBuffer::empty();
    let global = SharedBuffer::alloc_zeroed(128, &gov).unwrap();
    let pooled = SharedBuffer::alloc_pooled_zeroed(128, &pool).unwrap();

    assert!(empty.governor().is_none());
    assert!(Arc::ptr_eq(global.governor().unwrap(), &gov));
    assert!(Arc::ptr_eq(pooled.governor().unwrap(), &gov));

    assert!(global.is_aligned_to_pow2(64));
    assert!(global.is_aligned_to_pow2(16));
    assert!(global.is_aligned_to_pow2(1));
    assert!(global.is_aligned_to(0, 64));
    assert!(!global.is_aligned_to(1, 64));
    assert!(global.is_aligned_to(8, 8));
    assert!(!global.is_aligned_to(4, 8));
    assert!(!global.is_aligned_to(0, 0));
    assert!(!global.is_aligned_to(0, 3));
    assert!(!global.is_aligned_to(usize::MAX, 64));
    drop((global, pooled));
    let _ = pool.clear();
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn boost_pool_intrusive_freelist_stress_and_zero_pointer_leak() {
    let gov = Arc::new(MemoryGovernor::unlimited());
    let cfg = PoolConfig {
        max_pool_bytes: 1024 * 1024,
        max_cached_bytes: 16 * 1024 * 1024,
        max_blocks_per_bin: 128,
        zero_on_recycle: true,
    };
    let pool = PoolCore::new(Arc::clone(&gov), cfg);

    let count = 80usize;
    let mut live = Vec::with_capacity(count);
    for _ in 0..count {
        live.push(SharedBuffer::alloc_pooled_filled_with(128, &pool, 0xDE).unwrap());
    }
    drop(live);
    assert_eq!(pool.stats().cached_blocks, count);
    assert_eq!(pool.stats().cached_bytes, count * 128);

    // Re-acquire all blocks with a smaller request size and confirm both the embedded freelist
    // link header `[0..8]` and tail bytes are strictly zeroed.
    let mut reused = Vec::with_capacity(count);
    for _ in 0..count {
        let buf = SharedBuffer::alloc_pooled_zeroed(96, &pool).unwrap();
        assert_eq!(buf.capacity(), 128);
        let bytes = buf.try_begin_read().unwrap();
        assert!(bytes.iter().all(|&b| b == 0));
        drop(bytes);
        reused.push(buf);
    }
    assert_eq!(pool.stats().hits, u64::try_from(count).unwrap());
    drop(reused);
    assert_eq!(pool.clear(), count * 128);
    assert_eq!(gov.stats().used_bytes, 0);

    // Even with `zero_on_recycle = false`, a smaller zeroed acquire must not leak freelist bytes
    // in `[requested..size_of::<FreeNode>()]`.
    let cfg_no_zero = PoolConfig {
        zero_on_recycle: false,
        ..cfg
    };
    let pool2 = PoolCore::new(Arc::clone(&gov), cfg_no_zero);
    let b1 = SharedBuffer::alloc_pooled_filled_with(64, &pool2, 0xFF).unwrap();
    let b2 = SharedBuffer::alloc_pooled_filled_with(64, &pool2, 0xFF).unwrap();
    drop((b1, b2));
    let r = SharedBuffer::alloc_pooled_zeroed(4, &pool2).unwrap();
    assert!(r.try_begin_read().unwrap().iter().all(|&b| b == 0));
    drop(r);
    assert_eq!(pool2.clear(), 128);
    assert_eq!(gov.stats().used_bytes, 0);
}

#[test]
fn boost_size_to_bin_bitshift_matches_div_ceil() {
    let max_p = 64 * 1024 * 1024;
    for req in 4097..=65536usize {
        let k = (usize::BITS - 1) - req.leading_zeros();
        let shift = k - 3;
        let sub_step = 1usize << shift;
        let base = 1usize << k;
        let expected_sub = (req - base).div_ceil(sub_step);
        let expected_cap = base + expected_sub * sub_step;
        let expected_bin = 7 + ((k as usize - 12) << 3) + expected_sub - 1;
        assert_eq!(size_to_bin(req, max_p), Some((expected_bin, expected_cap)));
    }
}
