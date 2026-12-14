use core::hash::{Hash, Hasher};
use std::hash::DefaultHasher;

use hdf5_pure_core::{
    AddressRange, BaseAddress, DecodedRelativeAddress, FormatError, LengthWidth, OffsetWidth,
    PhysicalAddress, RelativeAddress,
};

#[test]
fn public_addresses_keep_their_coordinate_types() {
    let stored: RelativeAddress = RelativeAddress::undefined(OffsetWidth::Eight);
    assert_eq!(stored.get(), u64::MAX);
    assert_eq!(
        DecodedRelativeAddress::Undefined
            .to_relative(OffsetWidth::Eight)
            .unwrap(),
        stored,
    );
    let physical: PhysicalAddress = PhysicalAddress::new(512).checked_add(32).unwrap();
    assert_eq!(physical.get(), 544);
    assert_eq!(
        PhysicalAddress::new(u64::MAX).checked_add(1).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1
        }
    );
}

#[rstest::rstest]
#[case::zero(0, 0, Ok(0), Some(0))]
#[case::ordinary(512, 96, Ok(608), Some(416))]
#[case::maximum_zero(u64::MAX, 0, Ok(u64::MAX), Some(u64::MAX))]
#[case::maximum_addition(u64::MAX - 1, 1, Ok(u64::MAX), Some(u64::MAX - 2))]
#[case::maximum_subtraction(u64::MAX, u64::MAX, Err(FormatError::OffsetOverflow { offset: u64::MAX, length: u64::MAX }), Some(0))]
#[case::overflow(u64::MAX, 1, Err(FormatError::OffsetOverflow { offset: u64::MAX, length: 1 }), Some(u64::MAX - 1))]
#[case::underflow(0, 1, Ok(1), None)]
#[case::underflow_many(96, 512, Ok(608), None)]
fn physical_address_displacements_are_checked(
    #[case] address: u64,
    #[case] length: u64,
    #[case] advanced: Result<u64, FormatError>,
    #[case] retreated: Option<u64>,
) {
    let address = PhysicalAddress::new(address);
    assert_eq!(
        address.checked_add(length).map(PhysicalAddress::get),
        advanced
    );
    assert_eq!(
        address.checked_sub(length).map(PhysicalAddress::get),
        retreated
    );
}

#[rstest::rstest]
#[case::zero(0, 0, Ok(0), Some(0))]
#[case::ordinary(512, 96, Ok(608), Some(416))]
#[case::maximum_zero(u64::MAX, 0, Ok(u64::MAX), Some(u64::MAX))]
#[case::maximum_addition(u64::MAX - 1, 1, Ok(u64::MAX), Some(u64::MAX - 2))]
#[case::maximum_subtraction(u64::MAX, u64::MAX, Err(FormatError::OffsetOverflow { offset: u64::MAX, length: u64::MAX }), Some(0))]
#[case::overflow(u64::MAX, 1, Err(FormatError::OffsetOverflow { offset: u64::MAX, length: 1 }), Some(u64::MAX - 1))]
#[case::underflow(0, 1, Ok(1), None)]
#[case::underflow_many(96, 512, Ok(608), None)]
fn stored_address_displacements_are_checked(
    #[case] address: u64,
    #[case] length: u64,
    #[case] advanced: Result<u64, FormatError>,
    #[case] retreated: Option<u64>,
) {
    let address = stored(address);
    assert_eq!(
        address.checked_add(length).map(RelativeAddress::get),
        advanced
    );
    assert_eq!(
        address.checked_sub(length).map(RelativeAddress::get),
        retreated
    );
}

#[rstest::rstest]
#[case::zero(0, 0, Some(0))]
#[case::equal(512, 512, Some(0))]
#[case::forward(608, 512, Some(96))]
#[case::reversed(512, 608, None)]
#[case::maximum(u64::MAX, 0, Some(u64::MAX))]
#[case::maximum_equal(u64::MAX, u64::MAX, Some(0))]
#[case::maximum_reversed(0, u64::MAX, None)]
fn physical_address_distances_require_ordered_endpoints(
    #[case] end: u64,
    #[case] start: u64,
    #[case] expected: Option<u64>,
) {
    assert_eq!(
        PhysicalAddress::new(end).checked_distance_from(PhysicalAddress::new(start)),
        expected
    );
    assert_eq!(
        PhysicalAddress::new(end).cmp(&PhysicalAddress::new(start)),
        end.cmp(&start)
    );
}

#[rstest::rstest]
#[case::zero(0, 0, Some(0))]
#[case::equal(512, 512, Some(0))]
#[case::forward(608, 512, Some(96))]
#[case::reversed(512, 608, None)]
#[case::maximum(u64::MAX, 0, Some(u64::MAX))]
#[case::maximum_equal(u64::MAX, u64::MAX, Some(0))]
#[case::maximum_reversed(0, u64::MAX, None)]
fn stored_address_distances_require_ordered_endpoints(
    #[case] end: u64,
    #[case] start: u64,
    #[case] expected: Option<u64>,
) {
    assert_eq!(stored(end).checked_distance_from(stored(start)), expected);
    assert_eq!(stored(end).cmp(&stored(start)), end.cmp(&start));
}

fn stored(value: u64) -> RelativeAddress {
    use hdf5_pure_core::__private::RelativeAddressExt;

    RelativeAddress::new(value)
}

fn base(value: u64) -> BaseAddress {
    use hdf5_pure_core::__private::BaseAddressExt;

    BaseAddress::new(value)
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn assert_hash_matches_eq<T: Eq + Hash>(left: T, right: T) {
    assert!(left == right);
    assert_eq!(hash_of(&left), hash_of(&right));
}

#[test]
fn core_address_and_width_primitives_hash_consistently_with_equality() {
    assert_hash_matches_eq(PhysicalAddress::new(0), PhysicalAddress::new(0));
    assert_hash_matches_eq(PhysicalAddress::new(512), PhysicalAddress::new(512));
    assert_hash_matches_eq(stored(0), stored(0));
    assert_hash_matches_eq(stored(512), stored(512));
    assert_hash_matches_eq(base(0), base(0));
    assert_hash_matches_eq(base(512), base(512));
    assert_hash_matches_eq(
        DecodedRelativeAddress::Undefined,
        DecodedRelativeAddress::Undefined,
    );
    assert_hash_matches_eq(
        DecodedRelativeAddress::Defined(stored(512)),
        DecodedRelativeAddress::Defined(stored(512)),
    );
    assert_hash_matches_eq(
        AddressRange::new(PhysicalAddress::new(512), 96).unwrap(),
        AddressRange::new(PhysicalAddress::new(512), 96).unwrap(),
    );
    assert_hash_matches_eq(
        AddressRange::new(stored(512), 96).unwrap(),
        AddressRange::new(stored(512), 96).unwrap(),
    );
    for width in [OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight] {
        assert_hash_matches_eq(width, width);
    }
    for width in [LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight] {
        assert_hash_matches_eq(width, width);
    }
}

#[rstest::rstest]
#[case::zero_equal(0, 0)]
#[case::zero_before_userblock(0, 512)]
#[case::userblock_after_zero(512, 0)]
#[case::equal_userblock(512, 512)]
#[case::below_maximum(512, u64::MAX)]
#[case::above_userblock(u64::MAX, 512)]
fn base_address_ordering_matches_numeric_order(#[case] left: u64, #[case] right: u64) {
    assert_eq!(base(left).cmp(&base(right)), left.cmp(&right));
    assert_eq!(
        base(left).partial_cmp(&base(right)),
        left.partial_cmp(&right)
    );
}
