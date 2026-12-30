//! One-time CPU SIMD tier detection with cached results and scoped override.
//!
//! Runtime detection is `std`-only (`x86_64` CPUID). Compilation targets without `std`
//! fall back to compile-time tier selection, and Miri always reports [`SimdTier::Scalar`]
//! so its interpreter never executes target-specific intrinsics.

use core::sync::atomic::{AtomicU8, Ordering};

use bopix_error::SimdError;

/// Ordered SIMD capability tiers supported by `bopix-simd`.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
#[repr(u8)]
pub enum SimdTier {
    /// Portable scalar fallback.
    Scalar = 1,
    /// x86-64 SSE4.2 baseline vector path.
    Sse42 = 2,
    /// x86-64 AVX2 with FMA.
    Avx2Fma = 3,
    /// x86-64 AVX-512 (requires the opt-in `avx512` feature and `rustc >= 1.89`).
    Avx512 = 4,
    /// `AArch64` NEON baseline.
    Neon = 5,
    /// WebAssembly 128-bit SIMD.
    WasmSimd128 = 6,
}

impl SimdTier {
    /// Decodes a `u8` discriminant back into a tier.
    #[must_use]
    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Scalar),
            2 => Some(Self::Sse42),
            3 => Some(Self::Avx2Fma),
            4 => Some(Self::Avx512),
            5 => Some(Self::Neon),
            6 => Some(Self::WasmSimd128),
            _ => None,
        }
    }

    /// Returns the human-readable label for this tier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Sse42 => "sse4.2",
            Self::Avx2Fma => "avx2+fma",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
            Self::WasmSimd128 => "wasm-simd128",
        }
    }
}

/// Cache slot for the highest usable tier; `0` means "not yet computed".
static CACHED_TIER: AtomicU8 = AtomicU8::new(0);

/// Override slot used only on `no_std` targets; `0` means "no override active".
#[cfg(not(feature = "std"))]
static TIER_OVERRIDE: AtomicU8 = AtomicU8::new(0);

#[cfg(feature = "std")]
std::thread_local! {
    /// Per-thread override slot; `0` means "no override active".
    static TIER_OVERRIDE: core::cell::Cell<u8> = const { core::cell::Cell::new(0) };
}

/// Reads the active override for the current thread, or `0` when none is installed.
#[must_use]
fn load_override() -> u8 {
    #[cfg(feature = "std")]
    {
        TIER_OVERRIDE.with(core::cell::Cell::get)
    }
    #[cfg(not(feature = "std"))]
    {
        TIER_OVERRIDE.load(Ordering::Acquire)
    }
}

/// Installs `raw` as the active override, returning the previous raw value.
fn store_override(raw: u8) -> u8 {
    #[cfg(feature = "std")]
    {
        TIER_OVERRIDE.with(|slot| slot.replace(raw))
    }
    #[cfg(not(feature = "std"))]
    {
        TIER_OVERRIDE.swap(raw, Ordering::AcqRel)
    }
}

/// Restores the previous override when dropped, including during unwinding.
struct OverrideGuard {
    previous: u8,
}

impl Drop for OverrideGuard {
    fn drop(&mut self) {
        let _ = store_override(self.previous);
    }
}

/// Returns `true` when the `avx512` feature is enabled and all five required x86-64
/// AVX-512 / AVX2 extensions are available on the current CPU (runtime CPUID under `std`,
/// compile-time target features under `no_std`).
#[cfg(all(not(miri), feature = "std", target_arch = "x86_64"))]
#[must_use]
fn avx512_supported() -> bool {
    cfg!(feature = "avx512")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx2")
}

#[cfg(all(not(miri), not(feature = "std"), target_arch = "x86_64"))]
#[must_use]
const fn avx512_supported() -> bool {
    cfg!(all(
        feature = "avx512",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512dq",
        target_feature = "avx2"
    ))
}

#[cfg(any(miri, not(target_arch = "x86_64")))]
#[must_use]
const fn avx512_supported() -> bool {
    false
}

/// Detects the highest tier this CPU can execute for this build, ignoring the cache.
#[cfg(miri)]
#[must_use]
fn detect_tier_uncached() -> SimdTier {
    // Miri's interpreter cannot execute CPUID or vendor intrinsics; the scalar path is the
    // only one guaranteed to stay within supported shims.
    SimdTier::Scalar
}

#[cfg(not(miri))]
#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[must_use]
fn detect_tier_uncached() -> SimdTier {
    if avx512_supported() {
        return SimdTier::Avx512;
    }
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return SimdTier::Avx2Fma;
    }
    if std::is_x86_feature_detected!("sse4.2") {
        return SimdTier::Sse42;
    }
    SimdTier::Scalar
}

#[cfg(not(miri))]
#[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
#[must_use]
fn detect_tier_uncached() -> SimdTier {
    // Without `std` there is no runtime CPUID probe, so only statically enabled target
    // features can be trusted.
    if avx512_supported() {
        SimdTier::Avx512
    } else if cfg!(all(target_feature = "avx2", target_feature = "fma")) {
        SimdTier::Avx2Fma
    } else if cfg!(target_feature = "sse4.2") {
        SimdTier::Sse42
    } else {
        SimdTier::Scalar
    }
}

#[cfg(not(miri))]
#[cfg(target_arch = "aarch64")]
#[must_use]
fn detect_tier_uncached() -> SimdTier {
    // NEON is baseline on aarch64 (Rust requires it), so compile-time knowledge suffices.
    SimdTier::Neon
}

#[cfg(not(miri))]
#[cfg(target_arch = "wasm32")]
#[must_use]
fn detect_tier_uncached() -> SimdTier {
    if cfg!(target_feature = "simd128") {
        SimdTier::WasmSimd128
    } else {
        SimdTier::Scalar
    }
}

#[cfg(not(miri))]
#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
)))]
#[must_use]
fn detect_tier_uncached() -> SimdTier {
    SimdTier::Scalar
}

/// Returns the cached highest tier usable on the current CPU and build.
#[must_use]
pub fn detected_tier() -> SimdTier {
    let cached = CACHED_TIER.load(Ordering::Acquire);
    if cached != 0 {
        if let Some(tier) = SimdTier::from_u8(cached) {
            return tier;
        }
    }
    let tier = detect_tier_uncached();
    match CACHED_TIER.compare_exchange(0, tier as u8, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => tier,
        Err(winner) => SimdTier::from_u8(winner).unwrap_or(SimdTier::Scalar),
    }
}

/// Returns the human-readable tier label (e.g., `"avx2+fma"`, `"wasm-simd128"`, `"scalar"`).
#[must_use]
pub const fn tier_name(tier: SimdTier) -> &'static str {
    tier.name()
}

/// Validates whether `tier` is usable on the current CPU and compiled feature set.
#[must_use]
pub fn is_tier_available(tier: SimdTier) -> bool {
    if cfg!(miri) {
        return matches!(tier, SimdTier::Scalar);
    }
    match tier {
        SimdTier::Scalar => true,
        SimdTier::Avx512 => avx512_supported(),
        SimdTier::Avx2Fma => {
            cfg!(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )) || (cfg!(all(feature = "std", target_arch = "x86_64"))
                && detected_tier() >= SimdTier::Avx2Fma)
        }
        SimdTier::Sse42 => {
            cfg!(all(target_arch = "x86_64", target_feature = "sse4.2"))
                || (cfg!(all(feature = "std", target_arch = "x86_64"))
                    && detected_tier() >= SimdTier::Sse42)
        }
        SimdTier::Neon => cfg!(target_arch = "aarch64"),
        SimdTier::WasmSimd128 => {
            cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
        }
    }
}

/// Temporarily forces `tier` inside `f`, restoring the previous setting on exit or unwind.
///
/// Under `std`, overrides are stored per thread via `thread_local!`. Under `no_std`, a
/// single process-wide `AtomicU8` is swapped atomically; nested overrides are supported
/// only under a single-threaded execution contract.
///
/// # Errors
///
/// Returns [`SimdError::UnsupportedArchTier`] when `tier` is unavailable on this CPU/build;
/// the override is never installed in that case.
pub fn with_simd_tier<T, F: FnOnce() -> T>(tier: SimdTier, f: F) -> Result<T, SimdError> {
    if !is_tier_available(tier) {
        return Err(SimdError::UnsupportedArchTier {
            requested: tier_name(tier),
        });
    }
    let previous = store_override(tier as u8);
    let _guard = OverrideGuard { previous };
    Ok(f())
}

/// Returns the tier the dispatcher should use, honoring an active override.
#[must_use]
pub fn effective_tier() -> SimdTier {
    let raw = load_override();
    if raw != 0 {
        if let Some(tier) = SimdTier::from_u8(raw) {
            return tier;
        }
    }
    detected_tier()
}
