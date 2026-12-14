use core::hash::{Hash, Hasher};
use std::hash::DefaultHasher;

use hdf5_pure_core::__private::{
    SuperblockExt, SuperblockFields, SuperblockStatus, SuperblockStatusFlagsExt,
};
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, RelativeAddress, Superblock,
    SuperblockStatusFlag, SuperblockStatusFlags, SuperblockVersion,
};
use rstest::rstest;

#[test]
fn superblock_version_and_status_flag_hash_consistently_with_equality() {
    for version in [
        SuperblockVersion::Zero,
        SuperblockVersion::One,
        SuperblockVersion::Two,
        SuperblockVersion::Three,
    ] {
        assert_hash_matches_eq(version, version);
    }
    for flag in [
        SuperblockStatusFlag::WriteAccess,
        SuperblockStatusFlag::SwmrWriteAccess,
    ] {
        assert_hash_matches_eq(flag, flag);
    }
}

#[rstest]
#[case::empty(SuperblockStatusFlags::new(), 0x00, false, false)]
#[case::write_marked(SuperblockStatusFlags::write_marked(), 0x01, true, false)]
#[case::swmr_write_marked(SuperblockStatusFlags::swmr_write_marked(), 0x05, true, true)]
fn status_flag_constructors_set_expected_bits(
    #[case] flags: SuperblockStatusFlags,
    #[case] bits: u8,
    #[case] write: bool,
    #[case] swmr: bool,
) {
    assert_eq!(flags.bits(), u32::from(bits));
    assert_eq!(u8::try_from(flags).unwrap(), bits);
    assert_eq!(flags.contains(SuperblockStatusFlag::WriteAccess), write);
    assert_eq!(flags.contains(SuperblockStatusFlag::SwmrWriteAccess), swmr);
    assert!(!flags.is_inconsistent());
    assert_eq!(flags.unknown_bits(), 0);
}

#[rstest]
#[case::version_zero_all_flags(SuperblockStatus::Zero(u32::MAX), SuperblockVersion::Zero, u32::MAX)]
#[case::version_one_high_flags(
    SuperblockStatus::One(0x8000_0004),
    SuperblockVersion::One,
    0x8000_0004
)]
#[case::version_two_unknown_flags(SuperblockStatus::Two(0x84), SuperblockVersion::Two, 0x84)]
#[case::version_three_swmr_only(SuperblockStatus::Three(0x04), SuperblockVersion::Three, 0x04)]
fn superblock_status_preserves_version_and_observed_bits(
    #[case] status: SuperblockStatus,
    #[case] version: SuperblockVersion,
    #[case] bits: u32,
) {
    assert_eq!(status.version(), version);
    assert_eq!(status.flags().bits(), bits);
    assert_eq!(
        SuperblockStatus::new(version, status.flags()).unwrap(),
        status
    );
}

#[rstest]
#[case::first_bit_above_byte(0x100)]
#[case::high_bit_and_swmr(0x8000_0004)]
#[case::all_bits(u32::MAX)]
fn superblock_ext_updates_reject_narrowing_without_changing_state(
    #[case] bits: u32,
    #[values(SuperblockVersion::Two, SuperblockVersion::Three)] version: SuperblockVersion,
) {
    let mut superblock = sample_superblock(SuperblockStatus::One(bits));
    let before = superblock.clone();
    assert_eq!(
        superblock.set_version(version).unwrap_err(),
        FormatError::SuperblockStatusFlagsTooWide { bits }
    );
    assert_eq!(superblock, before);
    superblock
        .set_consistency_flags(SuperblockStatusFlags::new())
        .unwrap();
    superblock.set_version(version).unwrap();
    let before = superblock.clone();
    assert_eq!(
        superblock
            .set_consistency_flags(SuperblockStatus::One(bits).flags())
            .unwrap_err(),
        FormatError::SuperblockStatusFlagsTooWide { bits }
    );
    assert_eq!(superblock, before);
    assert_eq!(superblock.version(), version);
    assert_eq!(superblock.consistency_flags().bits(), 0);
}

fn sample_superblock(status: SuperblockStatus) -> Superblock {
    SuperblockFields {
        status,
        offset_size: OffsetWidth::Eight,
        length_size: LengthWidth::Eight,
        base_address: BaseAddress::new(512),
        eof_address: 4096,
        root_group_address: RelativeAddress::new(96),
        group_leaf_node_k: Some(4),
        group_internal_node_k: Some(16),
        indexed_storage_internal_node_k: Some(32),
        free_space_address: Some(RelativeAddress::new(128)),
        driver_info_address: Some(RelativeAddress::new(256)),
        superblock_extension_address: Some(RelativeAddress::new(384)),
        checksum: Some(0x1234_5678),
    }
    .build()
}

fn assert_hash_matches_eq<T: Eq + Hash>(left: T, right: T) {
    assert!(left == right);
    assert_eq!(hash_of(&left), hash_of(&right));
}

fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}
