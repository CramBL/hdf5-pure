use ::test_util;
use hdf5_pure_core::DecodedRelativeAddress;
use rstest::rstest;
use test_util::file_space_info;
use test_util::object_header;
use test_util::widths::Widths;

use super::super::*;
use crate::FileBuilder;
use crate::source::BytesSource;

#[rstest]
#[case::plain(0, 0)]
#[case::userblock(512, 512)]
#[case::jammed(0, 512)]
#[case::unjammed(512, 0)]
fn version_zero_file_space_eoa_is_invariant_under_relocation(
    #[case] stored_base: usize,
    #[case] signature_offset: usize,
    #[values(false, true)] source_backed: bool,
) {
    let mut builder = FileBuilder::new();
    builder
        .with_userblock(UserblockSize::try_from(stored_base as u64).unwrap())
        .with_file_space_settings(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(64),
        );
    builder.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
    let mut original = builder.finish().unwrap();
    let canonical = File::from_bytes(original.clone()).unwrap();
    let extension_at = canonical
        .address_map()
        .to_physical(
            canonical
                .superblock()
                .superblock_extension_address()
                .unwrap(),
        )
        .unwrap()
        .get();
    let body = file_space_info::version_0(
        Widths::EIGHT,
        file_space_info::ALL_PERSIST,
        64,
        &[u64::MAX; file_space_info::VERSION_0_MANAGERS],
    );
    object_header::v2::replace_message(
        &mut original,
        usize::try_from(extension_at).unwrap(),
        object_header::MessageType::FILE_SPACE_INFO,
        &body,
    );
    let mut relocated = vec![0; signature_offset];
    relocated.extend_from_slice(&original[stored_base..]);
    let file = if source_backed {
        File::from_source(BytesSource::new(relocated)).unwrap()
    } else {
        File::from_bytes(relocated).unwrap()
    };
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(
        file.file_space_settings().unwrap(),
        Some(
            FileSpaceSettings::fsm_aggr()
                .with_persistence(true)
                .with_threshold(64)
                .build()
        )
    );
    assert_eq!(info.page_size(), None);
    assert_eq!(info.page_end_meta_threshold(), None);
    assert_eq!(info.eoa_pre_fsm(), None);
    assert_eq!(info.strategy(), FileSpaceStrategy::FsmAggr);
    assert!(info.persist());
    assert_eq!(info.threshold(), 64);
    assert_eq!(
        info.manager_addrs().len(),
        file_space_info::VERSION_0_MANAGERS
    );
    assert!(
        info.manager_addrs()
            .iter()
            .all(|&a| a == DecodedRelativeAddress::Undefined)
    );
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
}
