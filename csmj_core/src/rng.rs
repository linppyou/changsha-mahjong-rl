//! Deterministic, fast, zero-dependency PRNG (Xoshiro256++ seeded via SplitMix64).

#[derive(Clone, Debug)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut next_sm64 = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let s = [next_sm64(), next_sm64(), next_sm64(), next_sm64()];
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        // Rejection-free Lemire-like fast range for small bounds (upper <= 108)
        ((self.next_u64() as u128 * upper as u128) >> 64) as usize
    }

    /// Roll a single fair 6-sided die in 1..=6.
    #[inline]
    pub fn roll_d6(&mut self) -> u8 {
        (self.gen_range(6) as u8) + 1
    }

    /// Fisher-Yates in-place shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}
