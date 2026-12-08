// Design: "Multilevel partitioning on the host", section 33; ADR-0086.
//! Deterministic `SplitMix64` generator passed through every phase of a `Multilevel` partition.

/// Deterministic 64-bit `SplitMix64` generator.
///
/// One instance is seeded from `Multilevel::seed` and passed by `&mut SplitMix64` through every
/// phase of a partition call so the output depends only on the graph, part count and seed on
/// every platform.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Seeds a generator from a `u32` seed.
    pub(crate) fn new(seed: u32) -> Self {
        Self {
            state: u64::from(seed),
        }
    }

    /// Advances the generator and returns the next `u64`.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniformly distributed integer in `0..bound` using `u64` arithmetic only.
    ///
    /// # Panics
    ///
    /// Panics if `bound == 0`.
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "SplitMix64::below requires bound > 0");
        let bound = u64::try_from(bound).expect("bound fits u64");
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return (x % bound) as usize;
            }
        }
    }

    /// Fisher–Yates shuffle of `slice` in place.
    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.below(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn reference_sequence_and_determinism() {
        let (mut a, mut b) = (SplitMix64::new(0), SplitMix64::new(0));
        // Reference SplitMix64(0) outputs (Sebastiano Vigna).
        let expected = [
            0xe220_a839_7b1d_cdaf,
            0x6e78_9e6a_a1b9_65f4,
            0x06c4_5d18_8009_454f,
        ];
        assert_eq!([a.next_u64(), a.next_u64(), a.next_u64()], expected);
        assert_eq!([b.next_u64(), b.next_u64(), b.next_u64()], expected);
        assert_eq!(a, b);
        assert_ne!(SplitMix64::new(0).next_u64(), SplitMix64::new(1).next_u64());
    }

    #[test]
    fn below_range_coverage_and_shuffle() {
        // Golden values for SplitMix64::new(0) pin unbiased rejection and shuffle direction.
        let mut g = SplitMix64::new(0);
        assert_eq!([g.below(10), g.below(10), g.below(10)], [5, 0, 9]);
        let mut perm: Vec<u32> = (0..8).collect();
        SplitMix64::new(0).shuffle(&mut perm);
        assert_eq!(perm, [2, 5, 0, 3, 4, 6, 1, 7]);

        let mut rng = SplitMix64::new(7);
        assert!((0..16).all(|_| rng.below(1) == 0));
        let mut seen = [false; 8];
        for _ in 0..256 {
            let v = rng.below(8);
            assert!(v < 8);
            seen[v] = true;
        }
        assert!(seen.into_iter().all(|x| x));

        // Exercise the rejection branch of `below`: bound = 3 * 2^62 rejects ~1/4 of draws.
        #[cfg(target_pointer_width = "64")]
        {
            let big = 3_usize << 62;
            let mut r = SplitMix64::new(0);
            for _ in 0..64 {
                assert!(r.below(big) < big);
            }
        }

        let mut empty: [u32; 0] = [];
        SplitMix64::new(0).shuffle(&mut empty);
        let mut single = [42_u32];
        SplitMix64::new(0).shuffle(&mut single);
        assert_eq!(single, [42]);

        let (mut a, mut b): (Vec<u32>, Vec<u32>) = ((0..64).collect(), (0..64).collect());
        SplitMix64::new(123).shuffle(&mut a);
        SplitMix64::new(123).shuffle(&mut b);
        assert_eq!(a, b);
        assert_ne!(a, (0..64).collect::<Vec<_>>());
        a.sort_unstable();
        assert_eq!(a, (0..64).collect::<Vec<_>>());
    }

    #[test]
    #[should_panic(expected = "bound > 0")]
    fn below_zero_panics() {
        let _ = SplitMix64::new(0).below(0);
    }
}
