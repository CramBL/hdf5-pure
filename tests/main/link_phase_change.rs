use core::num::NonZeroU16;
use std::io::Cursor;

use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::UserblockSize;
use hdf5_pure::{
    CompactReversion, Error, File, FileBuilder, FormatError, LinkPhaseChange, LinkThresholds,
    ReadSeekSource,
};
use rstest::rstest;
use test_util::group_info as group_info_bytes;
use test_util::group_info::{HeaderVersion, Userblock};
use test_util::object_header::{Message, MessageType};
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::session;
use test_util_io::{FailRule, FailingSource, SharedSource};

const THRESHOLDS: LinkPhaseChange = LinkPhaseChange::from_constants::<12, 8>();
const ONE_WAY: LinkPhaseChange = LinkPhaseChange::from_constants::<12, 0>();
const EQUAL: LinkPhaseChange = LinkPhaseChange::from_constants::<1, 1>();
const MAXIMUM: LinkPhaseChange = LinkPhaseChange::from_constants::<65_535, 65_535>();

#[rstest]
#[case::default(LinkPhaseChange::default(), 8, 6)]
#[case::thresholds(THRESHOLDS, 12, 8)]
#[case::one_way(ONE_WAY, 12, 0)]
#[case::always_dense(LinkPhaseChange::AlwaysDense, 0, 0)]
#[case::equal(EQUAL, 1, 1)]
#[case::maximum(MAXIMUM, 65_535, 65_535)]
fn completed_policies_have_effective_thresholds(
    #[case] policy: LinkPhaseChange,
    #[case] max_compact: u16,
    #[case] min_dense: u16,
) {
    assert_eq!(
        (policy.max_compact(), policy.min_dense()),
        (max_compact, min_dense)
    );
    match policy {
        LinkPhaseChange::AlwaysDense => assert_eq!((max_compact, min_dense), (0, 0)),
        LinkPhaseChange::Thresholds(thresholds) => {
            assert_eq!(
                thresholds.max_compact(),
                NonZeroU16::new(max_compact).unwrap()
            );
            assert_eq!(
                thresholds.compact_reversion(),
                match NonZeroU16::new(min_dense) {
                    Some(min_dense) => CompactReversion::Below(min_dense),
                    None => CompactReversion::Disabled,
                }
            );
        }
    }
}

#[rstest]
#[case::always_dense(LinkPhaseChange::from_constants::<0, 0>(), 0, 0)]
#[case::minimum_one_way(LinkPhaseChange::from_constants::<1, 0>(), 1, 0)]
#[case::minimum_equal(LinkPhaseChange::from_constants::<1, 1>(), 1, 1)]
#[case::one_way(LinkPhaseChange::from_constants::<12, 0>(), 12, 0)]
#[case::thresholds(LinkPhaseChange::from_constants::<12, 8>(), 12, 8)]
#[case::equal(LinkPhaseChange::from_constants::<12, 12>(), 12, 12)]
#[case::maximum_one_way(LinkPhaseChange::from_constants::<{ u16::MAX }, 0>(), u16::MAX, 0)]
#[case::maximum_equal(LinkPhaseChange::from_constants::<{ u16::MAX }, { u16::MAX }>(), u16::MAX, u16::MAX)]
fn link_phase_change_and_thresholds_constructors_produce_consistent_policies(
    #[case] constant: LinkPhaseChange,
    #[case] max_compact: u16,
    #[case] min_dense: u16,
) {
    let runtime = LinkPhaseChange::new(max_compact, min_dense).unwrap();
    assert_eq!(runtime, constant);
    assert_eq!(
        (runtime.max_compact(), runtime.min_dense()),
        (max_compact, min_dense)
    );
    match NonZeroU16::new(max_compact) {
        None => assert_eq!(runtime, LinkPhaseChange::AlwaysDense),
        Some(max_compact_nonzero) => {
            let expected_reversion = match NonZeroU16::new(min_dense) {
                Some(min_dense_nonzero) => CompactReversion::Below(min_dense_nonzero),
                None => CompactReversion::Disabled,
            };
            let thresholds = LinkThresholds::new(max_compact_nonzero, expected_reversion).unwrap();
            assert_eq!(thresholds.max_compact(), max_compact_nonzero);
            assert_eq!(thresholds.compact_reversion(), expected_reversion);
            assert_eq!(runtime, LinkPhaseChange::Thresholds(thresholds));
        }
    }
}

#[rstest]
#[case::zero_maximum(0, 1)]
#[case::inverted(8, 9)]
#[case::near_maximum(u16::MAX - 1, u16::MAX)]
fn link_phase_change_new_rejects_min_dense_exceeding_max_compact(
    #[case] max_compact: u16,
    #[case] min_dense: u16,
) {
    assert_eq!(
        LinkPhaseChange::new(max_compact, min_dense).unwrap_err(),
        FormatError::InvalidGroupInfoThresholds {
            max_compact,
            min_dense,
        }
    );
}

#[rstest]
#[case::inverted(8, 9)]
#[case::near_maximum(u16::MAX - 1, u16::MAX)]
fn link_thresholds_new_rejects_min_dense_exceeding_max_compact(
    #[case] max_compact: u16,
    #[case] min_dense: u16,
) {
    let max_compact_nonzero = NonZeroU16::new(max_compact).unwrap();
    let min_dense_nonzero = NonZeroU16::new(min_dense).unwrap();
    assert_eq!(
        LinkThresholds::new(
            max_compact_nonzero,
            CompactReversion::Below(min_dense_nonzero),
        )
        .unwrap_err(),
        FormatError::InvalidGroupInfoThresholds {
            max_compact,
            min_dense,
        }
    );
}

#[test]
fn link_phase_change_and_thresholds_constructors_evaluate_in_const_context() {
    const ALWAYS_DENSE_CONST: LinkPhaseChange = LinkPhaseChange::from_constants::<0, 0>();
    const ALWAYS_DENSE_RUNTIME: Result<LinkPhaseChange, FormatError> = LinkPhaseChange::new(0, 0);
    const THRESHOLDS_RUNTIME: Result<LinkPhaseChange, FormatError> = LinkPhaseChange::new(12, 8);
    const LINK_THRESHOLDS_RUNTIME: Result<LinkThresholds, FormatError> = LinkThresholds::new(
        NonZeroU16::new(12).unwrap(),
        CompactReversion::Below(NonZeroU16::new(8).unwrap()),
    );
    assert_eq!(ALWAYS_DENSE_CONST, LinkPhaseChange::AlwaysDense);
    assert_eq!(ALWAYS_DENSE_RUNTIME.unwrap(), LinkPhaseChange::AlwaysDense);
    assert_eq!(THRESHOLDS_RUNTIME.unwrap(), THRESHOLDS);
    assert_eq!(
        LinkPhaseChange::Thresholds(LINK_THRESHOLDS_RUNTIME.unwrap()),
        THRESHOLDS
    );
}

#[rstest]
#[case::absent_v1(
    None,
    LinkPhaseChange::default(),
    HeaderVersion::V1,
    Userblock::Absent,
    ReadBackend::Buffered
)]
#[case::absent_v2(
    None,
    LinkPhaseChange::default(),
    HeaderVersion::V2,
    Userblock::Bytes512,
    ReadBackend::Bytes
)]
#[case::default_v1(Some([0, 0].as_slice()), LinkPhaseChange::default(), HeaderVersion::V1, Userblock::Bytes512, ReadBackend::Buffered)]
#[case::default_v2(Some([0, 0].as_slice()), LinkPhaseChange::default(), HeaderVersion::V2, Userblock::Absent, ReadBackend::Bytes)]
#[case::thresholds_v1(Some([0, 1, 12, 0, 8, 0].as_slice()), THRESHOLDS, HeaderVersion::V1, Userblock::Absent, ReadBackend::Bytes)]
#[case::thresholds_v2(Some([0, 1, 12, 0, 8, 0].as_slice()), THRESHOLDS, HeaderVersion::V2, Userblock::Bytes512, ReadBackend::Source)]
#[case::one_way_v1(Some([0, 1, 12, 0, 0, 0].as_slice()), ONE_WAY, HeaderVersion::V1, Userblock::Bytes512, ReadBackend::Bytes)]
#[case::one_way_v2(Some([0, 1, 12, 0, 0, 0].as_slice()), ONE_WAY, HeaderVersion::V2, Userblock::Absent, ReadBackend::Source)]
#[case::always_dense_v1(Some([0, 1, 0, 0, 0, 0].as_slice()), LinkPhaseChange::AlwaysDense, HeaderVersion::V1, Userblock::Absent, ReadBackend::Source)]
#[case::always_dense_v2(Some([0, 1, 0, 0, 0, 0].as_slice()), LinkPhaseChange::AlwaysDense, HeaderVersion::V2, Userblock::Bytes512, ReadBackend::Streaming)]
#[case::estimates_v1(Some([0, 2, 7, 0, 20, 0].as_slice()), LinkPhaseChange::default(), HeaderVersion::V1, Userblock::Bytes512, ReadBackend::Source)]
#[case::estimates_v2(Some([0, 2, 7, 0, 20, 0].as_slice()), LinkPhaseChange::default(), HeaderVersion::V2, Userblock::Absent, ReadBackend::Streaming)]
#[case::both_v1(Some([0, 3, 12, 0, 8, 0, 7, 0, 20, 0].as_slice()), THRESHOLDS, HeaderVersion::V1, Userblock::Absent, ReadBackend::Streaming)]
#[case::both_v2(Some([0, 3, 12, 0, 8, 0, 7, 0, 20, 0].as_slice()), THRESHOLDS, HeaderVersion::V2, Userblock::Bytes512, ReadBackend::Buffered)]
#[case::maximum_v1(Some([0, 1, 255, 255, 255, 255].as_slice()), MAXIMUM, HeaderVersion::V1, Userblock::Bytes512, ReadBackend::Streaming)]
#[case::maximum_v2(Some([0, 1, 255, 255, 255, 255].as_slice()), MAXIMUM, HeaderVersion::V2, Userblock::Absent, ReadBackend::Buffered)]
fn group_inspection_reads_effective_policy(
    #[case] body: Option<&[u8]>,
    #[case] expected: LinkPhaseChange,
    #[case] version: HeaderVersion,
    #[case] userblock: Userblock,
    #[case] backend: ReadBackend,
) {
    let messages = body
        .map(|body| Message::new(MessageType::GROUP_INFO, body))
        .into_iter()
        .collect::<Vec<_>>();
    let file = backend
        .open_image(group_info_bytes::file(&messages, version, userblock))
        .unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), expected);
    assert_eq!(
        file.group("child").unwrap().link_phase_change().unwrap(),
        expected
    );
    file.close().unwrap();
}

#[rstest]
#[case::missing_prefix(&[], FormatError::InvalidGroupInfoLength { expected: 2, actual: 0 })]
#[case::version(&[1, 0], FormatError::InvalidGroupInfoVersion(1))]
#[case::flags(&[0, 0x80], FormatError::InvalidGroupInfoFlags(0x80))]
#[case::short_thresholds(&[0, 1, 12, 0], FormatError::InvalidGroupInfoLength { expected: 6, actual: 4 })]
#[case::short_estimates(&[0, 2, 7, 0], FormatError::InvalidGroupInfoLength { expected: 6, actual: 4 })]
#[case::extra_byte(&[0, 0, 0], FormatError::InvalidGroupInfoLength { expected: 2, actual: 3 })]
#[case::inverted(&[0, 1, 3, 0, 4, 0], FormatError::InvalidGroupInfoThresholds { max_compact: 3, min_dense: 4 })]
#[case::zero_maximum(&[0, 1, 0, 0, 1, 0], FormatError::InvalidGroupInfoThresholds { max_compact: 0, min_dense: 1 })]
fn malformed_group_info_reports_its_format_error(
    #[case] body: &[u8],
    #[case] expected: FormatError,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
) {
    let file = backend
        .open_image(group_info_bytes::file(
            &[Message::new(MessageType::GROUP_INFO, body)],
            HeaderVersion::V2,
            Userblock::Absent,
        ))
        .unwrap();
    let error = file.root().link_phase_change().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, expected);
    let error = file
        .group("child")
        .unwrap()
        .link_phase_change()
        .unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, expected);
    file.close().unwrap();
}

#[rstest]
#[case::legacy(HeaderVersion::V1)]
#[case::modern(HeaderVersion::V2)]
fn duplicate_group_info_is_rejected(#[case] version: HeaderVersion) {
    let message = Message::new(MessageType::GROUP_INFO, &[0, 0]);
    let file = File::from_bytes(group_info_bytes::file(
        &[message.clone(), message],
        version,
        Userblock::Absent,
    ))
    .unwrap();
    let error = file.root().link_phase_change().unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::DuplicateGroupInfo)),
        "{error:?}"
    );
}

#[rstest]
#[case::source(FormatError::Source("policy source failed".into()))]
#[case::short_source(FormatError::UnexpectedSourceEof { expected: 512, available: 128 })]
#[case::resource_limit(FormatError::ResourceLimit { limit: 4, required: 6 })]
fn policy_inspection_preserves_source_errors(#[case] expected: FormatError) {
    let source = SharedSource::new(FailingSource::new(
        ReadSeekSource::new(Cursor::new(group_info_bytes::file(
            &[],
            HeaderVersion::V2,
            Userblock::Absent,
        )))
        .unwrap(),
        FailRule::Always,
        expected.clone(),
    ));
    source.set_failing(false);
    let file = File::from_source(source.clone()).unwrap();
    source.set_failing(true);
    let error = file.root().link_phase_change().unwrap_err();
    let Error::Format(actual) = error else {
        panic!("expected Format, got {error:?}");
    };
    assert_eq!(actual, expected);
}

#[test]
fn staged_group_policy_is_unavailable_until_commit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("staged-policy.h5");
    FileBuilder::new().write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let group = file.root().create_group("pending").unwrap();
    let error = group.link_phase_change().unwrap_err();
    let Error::NotCommitted(path) = error else {
        panic!("expected NotCommitted, got {error:?}");
    };
    assert_eq!(path, "pending");
    file.commit().unwrap();
    assert_eq!(
        group.link_phase_change().unwrap(),
        LinkPhaseChange::default()
    );
    drop(group);
    file.close().unwrap();
    directory.close().unwrap();
}

#[test]
fn policy_inspection_rejects_a_root_without_group_messages() {
    let mut bytes = group_info_bytes::file(&[], HeaderVersion::V2, Userblock::Absent);
    let root = usize::try_from(test_util::superblock::root_header_address(&bytes, 0)).unwrap();
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK_INFO,
        Message::nil(0),
    );
    test_util::object_header::v2::replace_record(
        &mut bytes,
        root,
        MessageType::LINK,
        Message::nil(0),
    );
    let file = File::from_bytes(bytes).unwrap();
    let error = file.root().link_phase_change().unwrap_err();
    let Error::NotAGroup(path) = error else {
        panic!("expected NotAGroup, got {error:?}");
    };
    assert_eq!(path, "");
}

#[test]
fn root_creation_policy_is_const_and_replacing_properties_restores_defaults() {
    const PROPERTIES: FileCreateProperties =
        FileCreateProperties::new().with_root_group_link_phase_change(THRESHOLDS);
    assert_eq!(PROPERTIES.root_group_link_phase_change(), THRESHOLDS);
    let mut builder = FileBuilder::new();
    builder.with_create_properties(PROPERTIES);
    builder.with_create_properties(FileCreateProperties::new());
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.root().link_phase_change().unwrap(),
        LinkPhaseChange::default()
    );
}

#[test]
fn detached_and_callback_groups_keep_independent_creation_policies() {
    let mut builder = FileBuilder::new();
    let mut parent = builder.create_group("parent");
    parent.with_link_phase_change(ONE_WAY);
    let mut child = parent.create_group("detached");
    child.with_link_phase_change(LinkPhaseChange::AlwaysDense);
    child.with_link_phase_change(THRESHOLDS);
    parent.add_group(child.finish());
    parent
        .create_group_with("callback", |group| {
            group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
            Ok(())
        })
        .unwrap();
    builder.add_group(parent.finish());
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.root().link_phase_change().unwrap(),
        LinkPhaseChange::default()
    );
    assert_eq!(
        file.group("parent").unwrap().link_phase_change().unwrap(),
        ONE_WAY
    );
    assert_eq!(
        file.group("parent/detached")
            .unwrap()
            .link_phase_change()
            .unwrap(),
        THRESHOLDS
    );
    assert_eq!(
        file.group("parent/callback")
            .unwrap()
            .link_phase_change()
            .unwrap(),
        LinkPhaseChange::AlwaysDense
    );
}

#[test]
fn owned_file_creation_keeps_the_root_policy_after_commit_and_reopen() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("root-policy.h5");
    let file = File::create_with_options(
        &path,
        FileCreateProperties::new().with_root_group_link_phase_change(THRESHOLDS),
        FileAccessProperties::new(),
    )
    .unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), THRESHOLDS);
    let child = file.root().create_group("child").unwrap();
    drop(child);
    file.commit().unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), THRESHOLDS);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().link_phase_change().unwrap(), THRESHOLDS);
    file.close().unwrap();
    directory.close().unwrap();
}

#[rstest]
#[case::default(LinkPhaseChange::default())]
#[case::thresholds(THRESHOLDS)]
#[case::one_way(ONE_WAY)]
#[case::always_dense(LinkPhaseChange::AlwaysDense)]
fn configured_group_headers_match_between_buffered_and_streaming_output(
    #[case] policy: LinkPhaseChange,
    #[values(false, true)] paged: bool,
) {
    let build = || {
        let mut properties = FileCreateProperties::new()
            .with_userblock(UserblockSize::try_from(4096).unwrap())
            .with_root_group_link_phase_change(policy);
        if paged {
            properties = properties
                .with_file_space_settings(FileSpaceSettings::page().with_persistence(true).build());
        }
        let mut builder = FileBuilder::new();
        builder.with_create_properties(properties);
        for index in 0..13 {
            builder
                .create_dataset(&format!("root_{index}"))
                .with_data::<i32>(&[index]);
        }
        builder
            .create_group_with("nested", |group| {
                group.with_link_phase_change(policy);
                for index in 0..13 {
                    group
                        .create_dataset(&format!("child_{index}"))
                        .with_data::<i32>(&[index]);
                }
                Ok(())
            })
            .unwrap();
        builder
    };
    let buffered = build().finish().unwrap();
    let mut streamed = Vec::new();
    build().finish_to(&mut streamed).unwrap();
    assert_eq!(streamed, buffered);
}
