//! Zero-dependency deterministic `SplitMix64` PRNG for reproducible property testing.

#![allow(dead_code, unreachable_pub)]

/// Default seed recorded in failure diagnostics for bit-identical replay.
pub const DEFAULT_SEED: u64 = 0xB091_0002_2026_1227;

/// Deterministic PRNG supporting `no_std`-style reproducible tests.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
    initial_seed: u64,
}

impl SplitMix64 {
    /// Creates a generator from an explicit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            initial_seed: seed,
        }
    }

    /// Returns the seed used to initialize this generator.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.initial_seed
    }

    /// Advances state and returns the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a value uniformly mapped into `0..upper`.
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        usize::try_from(self.next_u64() % (upper as u64)).unwrap_or(0)
    }
}
