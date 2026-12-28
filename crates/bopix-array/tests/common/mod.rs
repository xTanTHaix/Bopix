//! Zero-dependency deterministic `SplitMix64` PRNG for reproducible property testing.

#![allow(dead_code, unreachable_pub)]

/// Default seed recorded in failure diagnostics for bit-identical replay.
pub const DEFAULT_SEED: u64 = 0xB091_0001_2026_1227;

/// Deterministic PRNG supporting `no_std` and Miri execution.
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

    /// Returns the seed used to initialize this generator (`REPRO_SEED` replay tag).
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.initial_seed
    }

    /// Shrinks a failing shape toward a minimal reproducible counterexample while `pred` fails.
    pub fn shrink_shape<F>(shape: &[usize], mut still_fails: F) -> Vec<usize>
    where
        F: FnMut(&[usize]) -> bool,
    {
        let mut best = shape.to_vec();
        let mut changed = true;
        while changed {
            changed = false;
            // Try removing each axis first.
            for idx in 0..best.len() {
                let mut cand = best.clone();
                cand.remove(idx);
                if still_fails(&cand) {
                    best = cand;
                    changed = true;
                    break;
                }
            }
            if changed {
                continue;
            }
            // Try reducing individual extents toward 0 or 1.
            for idx in 0..best.len() {
                if best[idx] > 1 {
                    let mut cand = best.clone();
                    cand[idx] /= 2;
                    if still_fails(&cand) {
                        best = cand;
                        changed = true;
                        break;
                    }
                }
            }
        }
        best
    }

    /// Reads optional `BOPIX_PROP_SEED` hex/decimal env override when available.
    #[must_use]
    pub fn from_env() -> Self {
        let seed = std::env::var("BOPIX_PROP_SEED")
            .ok()
            .and_then(|s| {
                s.strip_prefix("0x").map_or_else(
                    || s.parse::<u64>().ok(),
                    |hex| u64::from_str_radix(hex, 16).ok(),
                )
            })
            .unwrap_or(DEFAULT_SEED);
        Self::new(seed)
    }

    /// Advances state and returns next 64-bit output.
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

    /// Generates a random small shape covering ranks `0..=max_rank` with bias toward edge dims.
    pub fn gen_shape(&mut self, max_rank: usize, allow_zero: bool) -> Vec<usize> {
        let rank = self.gen_range(max_rank + 1);
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let pick = self.gen_range(10);
            let dim = if allow_zero && pick == 0 {
                0
            } else if pick <= 2 {
                1
            } else if rank >= 7 {
                1 + self.gen_range(2) // Keep high-rank product small for fast Miri runs.
            } else {
                2 + self.gen_range(3)
            };
            shape.push(dim);
        }
        shape
    }
}
