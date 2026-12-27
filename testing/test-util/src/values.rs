//! Deterministic value sequences for tests and benchmarks.

use core::num::{NonZeroU32, NonZeroU64};

/// 2^64 divided by the golden ratio, a conventional seed with well-spread bits.
pub const GOLDEN_RATIO_SEED: NonZeroU64 = NonZeroU64::new(0x9e37_79b9_7f4a_7c15).unwrap();

/// Marsaglia's 32-bit xorshift generator with shifts 13, 17 and 5.
///
/// Each item is the state after one step, so a seed always yields the same sequence.
#[derive(Clone, Debug)]
pub struct Xorshift32(u32);

impl Xorshift32 {
    /// Starts the sequence at `seed`. Zero is excluded because it never leaves zero.
    pub const fn new(seed: NonZeroU32) -> Self {
        Self(seed.get())
    }

    /// Advances one step and returns the new state.
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

impl Iterator for Xorshift32 {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        Some(self.next_u32())
    }
}

/// Marsaglia's 64-bit xorshift generator with shifts 13, 7 and 17.
///
/// Each item is the state after one step, so a seed always yields the same sequence.
#[derive(Clone, Debug)]
pub struct Xorshift64(u64);

impl Xorshift64 {
    /// Starts the sequence at `seed`. Zero is excluded because it never leaves zero.
    pub const fn new(seed: NonZeroU64) -> Self {
        Self(seed.get())
    }

    /// Advances one step and returns the new state.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Advances one step and returns a value in `[0, 1)` from the top 53 bits.
    pub fn next_unit_interval_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

impl Iterator for Xorshift64 {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        Some(self.next_u64())
    }
}

/// Returns `len` samples of a sine wave with noise below 1: compressible, like sensor data.
pub fn noisy_sine_f64(len: usize) -> Vec<f64> {
    let mut noise = Xorshift64::new(GOLDEN_RATIO_SEED);
    (0..len)
        .map(|index| (index as f64 / 64.0).sin() * 1000.0 + noise.next_unit_interval_f64())
        .collect()
}

/// Returns `len` uniformly distributed values in `[-1000, 1000)`: incompressible.
pub fn uniform_random_f64(len: usize) -> Vec<f64> {
    let mut values = Xorshift64::new(GOLDEN_RATIO_SEED);
    (0..len)
        .map(|_| values.next_unit_interval_f64().mul_add(2000.0, -1000.0))
        .collect()
}
