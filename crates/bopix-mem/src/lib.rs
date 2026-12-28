//! 64-byte aligned memory, TLSF-8 buffer pool, atomic budget governor, and export-guarded COW buffers.

#![no_std]
#![deny(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod aligned_alloc;
mod export_guard;
mod governor;
mod pool;
mod raw_buffer;
mod shared_buffer;
mod sync;

pub use aligned_alloc::{BUFFER_ALIGN, MAX_ALLOC_BYTES, align_up_64, dangling_aligned_ptr};
pub use export_guard::{AtomicExportState, ExportStateSnapshot};
pub use governor::{EvictionPolicy, MemoryGovernor, MemoryStats, ReservationGuard};
pub use pool::{DEFAULT_MAX_POOL_BYTES, NUM_BINS, PoolConfig, PoolCore, PoolStats, size_to_bin};
pub use raw_buffer::{BufferBacking, ExternalBufferOwner, RawBuffer};
pub use shared_buffer::{ExportLease, ReadLease, SharedBuffer, WriteLease};
