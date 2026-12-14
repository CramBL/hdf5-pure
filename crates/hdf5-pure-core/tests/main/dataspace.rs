use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use std::hash::DefaultHasher;

use hdf5_pure_core::{FormatError, MaxExtent};
use rstest::rstest;

#[test]
fn max_extent_has_eight_byte_representation() {
    const {
        assert!(size_of::<MaxExtent>() == 8);
    }
    assert_eq!(size_of::<MaxExtent>(), 8);
}

#[test]
fn max_extent_constructors_and_queries_evaluate_in_const() {
    const ZERO_RESULT: Result<MaxExtent, FormatError> = MaxExtent::fixed(0);
    const LARGEST_FINITE_RESULT: Result<MaxExtent, FormatError> = MaxExtent::fixed(u64::MAX - 1);
    const INVALID_RESULT: Result<MaxExtent, FormatError> = MaxExtent::fixed(u64::MAX);
    const UNLIMITED: MaxExtent = MaxExtent::unlimited();
    const UNLIMITED_SIZE: Option<u64> = UNLIMITED.size();
    const UNLIMITED_FLAG: bool = UNLIMITED.is_unlimited();

    const {
        assert!(UNLIMITED_SIZE.is_none());
        assert!(UNLIMITED_FLAG);
    }

    let zero = ZERO_RESULT.unwrap();
    let largest_finite = LARGEST_FINITE_RESULT.unwrap();
    assert_eq!(zero.size(), Some(0));
    assert!(!zero.is_unlimited());
    assert_eq!(largest_finite.size(), Some(u64::MAX - 1));
    assert!(!largest_finite.is_unlimited());
    assert_eq!(UNLIMITED.size(), None);
    assert!(UNLIMITED.is_unlimited());
    assert_eq!(INVALID_RESULT, Err(FormatError::InvalidMaxExtent));
    assert_eq!(
        FormatError::InvalidMaxExtent.to_string(),
        "finite maximum extent equals the unlimited marker"
    );
}

#[rstest]
#[case::zero(0)]
#[case::one(1)]
#[case::u16_max(u64::from(u16::MAX))]
#[case::u32_max(u64::from(u32::MAX))]
#[case::largest_finite(u64::MAX - 1)]
fn max_extent_fixed_accepts_every_finite_size(#[case] size: u64) {
    let extent = MaxExtent::fixed(size).unwrap();
    assert_eq!(extent.size(), Some(size));
    assert!(!extent.is_unlimited());
    assert_eq!(extent.cmp(&MaxExtent::unlimited()), Ordering::Less);
}

#[test]
fn max_extent_orders_every_finite_value_before_unlimited() {
    let ordered = [
        MaxExtent::fixed(0).unwrap(),
        MaxExtent::fixed(1).unwrap(),
        MaxExtent::fixed(10).unwrap(),
        MaxExtent::fixed(u64::MAX - 2).unwrap(),
        MaxExtent::fixed(u64::MAX - 1).unwrap(),
        MaxExtent::unlimited(),
    ];

    for pair in ordered.windows(2) {
        assert_eq!(pair[0].cmp(&pair[1]), Ordering::Less);
        assert_eq!(pair[1].cmp(&pair[0]), Ordering::Greater);
        assert_eq!(pair[0].cmp(&pair[0]), Ordering::Equal);
    }
    assert_eq!(
        MaxExtent::unlimited().cmp(&MaxExtent::unlimited()),
        Ordering::Equal
    );
}

#[test]
fn max_extent_hash_matches_equality() {
    let values = [
        MaxExtent::fixed(0).unwrap(),
        MaxExtent::fixed(7).unwrap(),
        MaxExtent::fixed(u64::MAX - 1).unwrap(),
        MaxExtent::unlimited(),
    ];

    for value in values {
        assert_eq!(value, value);
        assert_eq!(hash_of(value), hash_of(value));
    }
    assert_eq!(
        hash_of(MaxExtent::fixed(7).unwrap()),
        hash_of(MaxExtent::fixed(7).unwrap())
    );
    assert_eq!(
        hash_of(MaxExtent::unlimited()),
        hash_of(MaxExtent::unlimited())
    );
}

fn hash_of<T: Hash>(value: T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}
