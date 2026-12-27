use core::num::{NonZeroU32, NonZeroU64};

use test_util::values::{self, GOLDEN_RATIO_SEED, Xorshift32, Xorshift64};

const SEED: NonZeroU32 = NonZeroU32::new(0x1234_5678).unwrap();

#[test]
fn xorshift32_yields_the_state_after_each_step() {
    let mut stepped = Xorshift32::new(SEED);
    let first: Vec<_> = (0..3).map(|_| stepped.next_u32()).collect();
    assert_eq!(first, [0x8798_5aa5, 0x155b_24a3, 0x4820_f4c4]);
    assert_eq!(Xorshift32::new(SEED).take(3).collect::<Vec<_>>(), first);
}

#[test]
fn xorshift64_yields_the_state_after_each_step() {
    let mut stepped = Xorshift64::new(GOLDEN_RATIO_SEED);
    let first: Vec<_> = (0..2).map(|_| stepped.next_u64()).collect();
    assert_eq!(first, [0xdc1b_77ae_0bf3_4dad, 0x64f0_eeb9_026e_6076]);
    assert_eq!(
        Xorshift64::new(GOLDEN_RATIO_SEED)
            .take(2)
            .collect::<Vec<_>>(),
        first
    );
}

#[test]
fn unit_interval_values_stay_below_one() {
    let mut rng = Xorshift64::new(NonZeroU64::MIN);
    assert!(
        (0..10_000)
            .map(|_| rng.next_unit_interval_f64())
            .all(|unit| (0.0..1.0).contains(&unit))
    );
}

#[test]
fn value_sets_are_deterministic_and_in_range() {
    assert_eq!(values::noisy_sine_f64(1_000), values::noisy_sine_f64(1_000));
    assert_eq!(
        values::uniform_random_f64(1_000),
        values::uniform_random_f64(1_000)
    );
    assert!(
        values::uniform_random_f64(10_000)
            .iter()
            .all(|value| (-1000.0..1000.0).contains(value))
    );
    assert!(
        values::noisy_sine_f64(10_000)
            .iter()
            .all(|value| (-1000.0..1001.0).contains(value))
    );
}
