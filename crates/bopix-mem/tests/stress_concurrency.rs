//! Multi-threaded stress tests covering COW, export leases, pool recycling, and budget CAS.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, Barrier};
use std::thread;

use bopix_mem::{MemoryGovernor, PoolConfig, PoolCore, SharedBuffer};

#[test]
fn stress_concurrent_cow_exports_and_pool() {
    let gov = Arc::new(MemoryGovernor::new(64 * 1024 * 1024));
    let pool = PoolCore::new(Arc::clone(&gov), PoolConfig::default());
    let seed = SharedBuffer::from_bytes_pooled(&[42u8; 4096], &pool).unwrap();

    #[cfg(miri)]
    let (threads, iters) = (4usize, 40usize);
    #[cfg(not(miri))]
    let (threads, iters) = (8usize, 4000usize);

    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let mut local = seed.clone();
        let bar = Arc::clone(&barrier);
        let p = Arc::clone(&pool);
        handles.push(thread::spawn(move || {
            bar.wait();
            for i in 0..iters {
                let ro = local.begin_export_ro().unwrap();
                let bytes = ro.as_bytes().unwrap();
                assert_eq!(bytes.len(), 4096);
                let first = bytes[0];
                assert!(bytes.iter().all(|&b| b == first));
                if i % 8 == 0 {
                    let t_byte = u8::try_from(tid & 0xFF).unwrap();
                    let i_byte = u8::try_from(i & 0xFF).unwrap();
                    let val = t_byte.wrapping_mul(17).wrapping_add(i_byte);
                    let mut w = local.make_unique_write().unwrap();
                    w.fill(val);
                    drop(w);
                    // Previously exported view must still hold the old uniform byte value.
                    assert!(ro.as_bytes().unwrap().iter().all(|&b| b == first));
                }
                drop(ro);
                let tmp = SharedBuffer::alloc_pooled_zeroed(1024 + (i % 512), &p).unwrap();
                assert_eq!(tmp.as_ptr().addr() % 64, 0);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    drop(seed);
    let _ = pool.clear();
    assert_eq!(gov.stats().used_bytes, 0);
}
