use core::iter::FusedIterator;
use std::fs;

use hdf5_pure::{
    BaseAddress, CharacterSet, CreationOrder, Error, File, FileAccessProperties, FileBuilder,
    FileCreateProperties, FormatError, IterationOrder, LibVer, Link, LinkPhaseChange, LinkTarget,
    Links, MaxExtent, MessageType as CoreMessageType, Object, OffsetWidth, RelativeAddress,
    UserLinkKind,
};
use hdf5_pure_format::__private::{
    AccessMode, BTreeV2Header, DenseLinkPlan, FormatWidths, GroupLinkStorage,
    LinkCreationOrderIndex, LinkInfoMessage, MessageFilter, OwnedLink, OwnedLinkTarget,
};
use hdf5_pure_metadata::__private::{AddressMap, object_header as metadata_header, superblock};
use rstest::rstest;
use test_util::btree::v1::{self as btree_v1, NodeType};
use test_util::btree::v2 as btree_v2;
use test_util::data_layout;
use test_util::dataspace::{self, Flags as DataspaceFlags};
use test_util::datatype;
use test_util::image::Image;
use test_util::link_info::{Body as LinkInfoBody, CreationIndex, Width as LinkInfoWidth};
use test_util::link_message::{
    self, CharacterSet as WireCharacterSet, HardLink, SymbolicLink,
    UserDefinedLink as WireUserDefined,
};
use test_util::local_heap::Segment;
use test_util::object_header::v1::Header as V1ObjectHeader;
use test_util::object_header::v2::Header as V2ObjectHeader;
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v0::Superblock as V0Superblock;
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::symbol_table::{self, Entry};
use test_util::widths::Widths;
use test_util_hdf5::reader::ReadBackend;
use test_util_io::{CountingSource, MemorySource, SharedSource};

#[rstest]
#[case::compact_v2(RawLayout::CompactV2)]
#[case::dense_v2(RawLayout::DenseV2)]
#[case::symbol_table_v1(RawLayout::SymbolTableV1)]
fn group_link_and_links_cover_all_link_kinds_non_utf8_and_unreadable_targets(
    #[case] layout: RawLayout,
    #[values(ReadBackend::Bytes, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let bytes = build_mixed_links_file(layout);
    let file = backend.open_image(bytes).unwrap();
    let root = file.root();

    let hard = root.link("hard_corrupt").unwrap().unwrap();
    assert_eq!(hard.name().as_str(), Ok("hard_corrupt"));
    assert_eq!(hard.target(), &LinkTarget::Hard);

    let soft = root.link("soft_link").unwrap().unwrap();
    assert_eq!(soft.name().as_str(), Ok("soft_link"));
    let LinkTarget::Soft(soft_target) = soft.target() else {
        panic!("expected soft link, got {:?}", soft.target());
    };
    assert_eq!(soft_target.as_bytes(), b"/dir/\xff/leaf");

    let replacement_char = root.link("\u{FFFD}").unwrap();
    assert_eq!(replacement_char, None);

    let utf8_link = root.link("utf8_λ").unwrap().unwrap();
    assert_eq!(utf8_link.name().as_str(), Ok("utf8_λ"));
    assert_eq!(utf8_link.target(), &LinkTarget::Hard);

    assert_eq!(root.link("absent_link").unwrap(), None);

    if !matches!(layout, RawLayout::SymbolTableV1) {
        let external = root.link("external_link").unwrap().unwrap();
        let LinkTarget::External(external_target) = external.target() else {
            panic!("expected external link, got {:?}", external.target());
        };
        assert_eq!(external_target.filename_bytes(), b"other_\xfe.h5");
        assert_eq!(external_target.object_path_bytes(), b"/obj/\xff");
    }

    if matches!(layout, RawLayout::CompactV2) {
        let user_defined = root.link("ud_link").unwrap().unwrap();
        let LinkTarget::UserDefined(ud) = user_defined.target() else {
            panic!(
                "expected user-defined link, got {:?}",
                user_defined.target()
            );
        };
        assert_eq!(ud.kind(), UserLinkKind::new(65).unwrap());
        assert_eq!(ud.as_bytes(), b"\x01\x02\x00\xff");
    }

    let links: Vec<Link> = root.links().unwrap().collect::<Result<_, _>>().unwrap();
    let raw_non_utf8 = links
        .iter()
        .find(|link| link.name().as_bytes() == b"\xff")
        .expect("raw non-UTF-8 link present");
    let utf8_err = raw_non_utf8.name().as_str().unwrap_err();
    assert_eq!(utf8_err.valid_up_to(), 0);
    assert_eq!(raw_non_utf8.target(), &LinkTarget::Hard);

    drop(root);
    file.close().unwrap();

    if matches!(layout, RawLayout::DenseV2) {
        let dense_ud_file = backend
            .open_image(build_dense_user_defined_link_file())
            .unwrap();
        let ud_root = dense_ud_file.root();
        let ud = ud_root.link("ud_link").unwrap().unwrap();
        let LinkTarget::UserDefined(target) = ud.target() else {
            panic!("expected user-defined link, got {:?}", ud.target());
        };
        assert_eq!(target.kind(), UserLinkKind::new(65).unwrap());
        assert_eq!(target.as_bytes(), b"\x01\x02\x00\xff");
        let ud_all: Vec<Link> = ud_root.links().unwrap().collect::<Result<_, _>>().unwrap();
        assert_eq!(ud_all, vec![ud]);
        drop(ud_root);
        dense_ud_file.close().unwrap();
    }

    let literal_file = backend
        .open_image(build_literal_replacement_char_file(layout))
        .unwrap();
    let literal_link = literal_file.root().link("\u{FFFD}").unwrap().unwrap();
    assert_eq!(literal_link.name().as_bytes(), "\u{FFFD}".as_bytes());
    let literal_all: Vec<Link> = literal_file
        .root()
        .links()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(literal_all.len(), 2);
    literal_file.close().unwrap();
}

#[rstest]
#[case::empty("")]
#[case::dot(".")]
#[case::slash("a/b")]
#[case::leading_slash("/a")]
#[case::nul("a\0b")]
fn group_link_rejects_invalid_single_component_names(#[case] invalid: &str) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("a").with_data(&[1i32]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let err = file.root().link(invalid).unwrap_err();
    let Error::Format(FormatError::InvalidLinkName(actual)) = err else {
        panic!("expected InvalidLinkName, got {err:?}");
    };
    assert_eq!(actual, invalid);
    file.close().unwrap();
}

#[test]
fn group_link_and_links_reject_corrupt_non_group_root_header() {
    let superblock_len = V2Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let data_addr = u64::try_from(image.append(&42.0_f64.to_le_bytes())).unwrap();
    let root_header = V2ObjectHeader::new()
        .messages([
            Message::new(
                MessageType::DATASPACE,
                &dataspace::v1(1, DataspaceFlags::NONE, &[1], None),
            ),
            Message::new(MessageType::DATATYPE, &datatype::f64_le()),
            Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::contiguous(data_addr, 8),
            ),
        ])
        .build();
    let root_addr = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    let file = File::from_bytes(image.build()).unwrap();

    let link_err = file.root().link("anything").unwrap_err();
    let Error::NotAGroup(link_path) = link_err else {
        panic!("expected NotAGroup, got {link_err:?}");
    };
    assert_eq!(link_path, "");

    let links_err = file.root().links().unwrap_err();
    let Error::NotAGroup(links_path) = links_err else {
        panic!("expected NotAGroup, got {links_err:?}");
    };
    assert_eq!(links_path, "");
    file.close().unwrap();
}

#[rstest]
#[case::compact_untracked(LinkPhaseChange::default(), CreationOrder::Untracked)]
#[case::compact_tracked(LinkPhaseChange::default(), CreationOrder::Tracked)]
#[case::compact_indexed(LinkPhaseChange::default(), CreationOrder::Indexed)]
#[case::dense_untracked(LinkPhaseChange::AlwaysDense, CreationOrder::Untracked)]
#[case::dense_tracked(LinkPhaseChange::AlwaysDense, CreationOrder::Tracked)]
#[case::dense_indexed(LinkPhaseChange::AlwaysDense, CreationOrder::Indexed)]
fn group_links_in_order_handles_v2_policies_and_orders(
    #[case] phase_change: LinkPhaseChange,
    #[case] policy: CreationOrder,
    #[values(ReadBackend::Bytes, ReadBackend::Streaming)] backend: ReadBackend,
) {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<Links>();

    let insertion_names = [
        "zeta", "alpha", "mu", "beta", "omega", "gamma", "delta", "epsilon", "eta", "theta",
    ];
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_root_group_link_phase_change(phase_change)
            .with_root_group_link_creation_order(policy),
    );
    let link_count = if phase_change == LinkPhaseChange::AlwaysDense {
        insertion_names.len()
    } else {
        6
    };
    for (index, name) in insertion_names.iter().take(link_count).enumerate() {
        builder
            .create_dataset(name)
            .with_data(&[i32::try_from(index).unwrap()]);
    }
    let file = backend.open_image(builder.finish().unwrap()).unwrap();
    let root = file.root();

    let mut expected_sorted: Vec<&str> = insertion_names[..link_count].to_vec();
    expected_sorted.sort_unstable();

    let native_iter = root.links().unwrap();
    assert!(format!("{native_iter:?}").starts_with("Links"));
    let native_links: Vec<Link> = native_iter.collect::<Result<_, _>>().unwrap();
    let mut native_names: Vec<&str> = native_links
        .iter()
        .map(|link| link.name().as_str().unwrap())
        .collect();
    native_names.sort_unstable();
    assert_eq!(native_names, expected_sorted);

    let by_name: Vec<String> = root
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|link| link.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(by_name, expected_sorted);

    match policy {
        CreationOrder::Untracked => {
            let err = root
                .links_in_order(IterationOrder::CreationOrder)
                .unwrap_err();
            let Error::CreationOrderNotTracked(reported) = err else {
                panic!("expected CreationOrderNotTracked, got {err:?}");
            };
            assert_eq!(reported, "");
        }
        CreationOrder::Tracked | CreationOrder::Indexed => {
            let ordered: Vec<Link> = root
                .links_in_order(IterationOrder::CreationOrder)
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            let ordered_names: Vec<&str> = ordered
                .iter()
                .map(|link| link.name().as_str().unwrap())
                .collect();
            assert_eq!(ordered_names, &insertion_names[..link_count]);
            let indices: Vec<Option<u64>> = ordered.iter().map(Link::creation_order).collect();
            let expected_indices: Vec<Option<u64>> = (0..link_count as u64).map(Some).collect();
            assert_eq!(indices, expected_indices);
        }
    }

    drop(root);
    file.close().unwrap();
}

#[test]
fn v1_symbol_table_links_support_native_and_name_and_reject_creation_order() {
    let bytes = build_v1_group_file(32);
    let file = File::from_bytes(bytes).unwrap();
    let root = file.root();
    let expected: Vec<String> = (0..32).map(|index| format!("item_{index:03}")).collect();

    let native: Vec<String> = root
        .links()
        .unwrap()
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(native, expected);

    let by_name: Vec<String> = root
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(by_name, expected);

    let err = root
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    let Error::CreationOrderNotTracked(reported) = err else {
        panic!("expected CreationOrderNotTracked, got {err:?}");
    };
    assert_eq!(reported, "");

    drop(root);
    file.close().unwrap();
}

#[test]
fn group_links_in_order_rejects_malformed_link_info_and_missing_creation_orders() {
    let dup_bytes = build_compact_root_with_messages(vec![
        Message::new(
            MessageType::LINK_INFO,
            &LinkInfoBody::new(
                LinkInfoWidth::Eight,
                None,
                None,
                None,
                CreationIndex::Absent,
            )
            .unwrap()
            .build(),
        ),
        Message::new(
            MessageType::LINK_INFO,
            &LinkInfoBody::new(
                LinkInfoWidth::Eight,
                None,
                None,
                None,
                CreationIndex::Absent,
            )
            .unwrap()
            .build(),
        ),
    ]);
    let dup_file = File::from_bytes(dup_bytes).unwrap();
    let dup_err = dup_file.root().links().unwrap_err();
    assert!(
        matches!(dup_err, Error::Format(FormatError::DuplicateLinkInfo)),
        "{dup_err:?}"
    );
    dup_file.close().unwrap();

    let indexed_without_tracked_bytes = build_compact_root_with_messages(vec![Message::new(
        MessageType::LINK_INFO,
        &LinkInfoBody::new(
            LinkInfoWidth::Eight,
            None,
            None,
            None,
            CreationIndex::Undefined,
        )
        .unwrap()
        .build(),
    )]);
    let indexed_err = File::from_bytes(indexed_without_tracked_bytes)
        .unwrap()
        .root()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    assert!(
        matches!(
            indexed_err,
            Error::Format(FormatError::LinkCreationOrderIndexedWithoutTracking)
        ),
        "{indexed_err:?}"
    );

    let missing_compact_order_bytes = build_compact_root_with_messages(vec![
        Message::new(
            MessageType::LINK_INFO,
            &LinkInfoBody::new(
                LinkInfoWidth::Eight,
                Some(1),
                None,
                None,
                CreationIndex::Absent,
            )
            .unwrap()
            .build(),
        ),
        Message::new(
            MessageType::LINK,
            &HardLink::new("without_order", 0x1000).build(Widths::EIGHT),
        ),
    ]);
    let compact_err = File::from_bytes(missing_compact_order_bytes)
        .unwrap()
        .root()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    assert!(
        matches!(
            compact_err,
            Error::Format(FormatError::MissingLinkCreationOrder)
        ),
        "{compact_err:?}"
    );

    let dense_missing_index_bytes = build_dense_root_with_missing_creation_index();
    let missing_index_err = File::from_bytes(dense_missing_index_bytes)
        .unwrap()
        .root()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    assert!(
        matches!(
            missing_index_err,
            Error::Format(FormatError::MissingDenseLinkCreationOrderIndex)
        ),
        "{missing_index_err:?}"
    );

    let dense_missing_order_bytes = build_dense_tracked_root_missing_link_creation_order();
    let dense_tracked_err = File::from_bytes(dense_missing_order_bytes)
        .unwrap()
        .root()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    assert!(
        matches!(
            dense_tracked_err,
            Error::Format(FormatError::MissingLinkCreationOrder)
        ),
        "{dense_tracked_err:?}"
    );
}

#[test]
fn compact_links_in_name_order_rejects_malformed_link_message_prefix() {
    let single_bad_version_bytes =
        build_compact_root_with_messages(vec![Message::new(MessageType::LINK, &[0x02, 0x00])]);
    let version_file = File::from_bytes(single_bad_version_bytes).unwrap();
    let version_err = version_file
        .root()
        .links_in_order(IterationOrder::Name)
        .unwrap_err();
    assert!(
        matches!(
            version_err,
            Error::Format(FormatError::InvalidLinkVersion(2))
        ),
        "{version_err:?}"
    );
    version_file.close().unwrap();

    let truncated_second_bytes = build_compact_root_with_messages(vec![
        Message::new(
            MessageType::LINK,
            &HardLink::new("valid", 0x1000).build(Widths::EIGHT),
        ),
        Message::new(MessageType::LINK, &[0x01, 0x00]),
    ]);
    let eof_file = File::from_bytes(truncated_second_bytes).unwrap();
    let eof_err = eof_file
        .root()
        .links_in_order(IterationOrder::Name)
        .unwrap_err();
    assert!(
        matches!(
            eof_err,
            Error::Format(FormatError::UnexpectedEof {
                expected: 3,
                available: 2,
            })
        ),
        "{eof_err:?}"
    );
    eof_file.close().unwrap();
}

#[rstest]
#[case::dense_native(EarlyExitCase::DenseNative)]
#[case::dense_indexed_creation_order(EarlyExitCase::DenseIndexedCreationOrder)]
#[case::v1_native(EarlyExitCase::V1Native)]
#[case::v1_name(EarlyExitCase::V1Name)]
fn group_links_early_exit_avoids_scanning_full_group(#[case] case: EarlyExitCase) {
    let (bytes, order) = match case {
        EarlyExitCase::DenseNative => (
            build_dense_group_file(512, CreationOrder::Indexed),
            IterationOrder::Native,
        ),
        EarlyExitCase::DenseIndexedCreationOrder => (
            build_dense_group_file(512, CreationOrder::Indexed),
            IterationOrder::CreationOrder,
        ),
        EarlyExitCase::V1Native => (build_v1_group_file(128), IterationOrder::Native),
        EarlyExitCase::V1Name => (build_v1_group_file(128), IterationOrder::Name),
    };

    let full_source = SharedSource::new(CountingSource::new(MemorySource::new(bytes.clone())));
    let full_file = File::from_source(full_source.clone()).unwrap();
    full_source.reset();
    let full_links: Vec<Link> = full_file
        .root()
        .links_in_order(order)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let full_reads = full_source.read_count();
    let full_bytes = full_source.bytes_read();
    full_file.close().unwrap();

    let early_source = SharedSource::new(CountingSource::new(MemorySource::new(bytes)));
    let early_file = File::from_source(early_source.clone()).unwrap();
    early_source.reset();
    let mut links = early_file.root().links_in_order(order).unwrap();
    let first = links.next().unwrap().unwrap();
    let early_reads = early_source.read_count();
    let early_bytes = early_source.bytes_read();
    assert_eq!(first, full_links[0]);
    assert!(
        early_reads < full_reads,
        "expected early_reads ({early_reads}) < full_reads ({full_reads})"
    );
    assert!(
        early_bytes < full_bytes,
        "expected early_bytes ({early_bytes}) < full_bytes ({full_bytes})"
    );
    drop(links);
    early_file.close().unwrap();
}

#[derive(Clone, Copy)]
enum EarlyExitCase {
    DenseIndexedCreationOrder,
    DenseNative,
    V1Name,
    V1Native,
}

#[test]
fn group_links_size_hint_follows_storage_contract_and_ignores_corrupt_total_records() {
    let dir = tempfile::tempdir().unwrap();

    let compact_path = dir.path().join("compact_hint.h5");
    let mut compact_builder = FileBuilder::new();
    for name in ["a", "b", "c"] {
        compact_builder.create_dataset(name).with_data(&[1i32]);
    }
    compact_builder.write(&compact_path).unwrap();
    let compact_file = File::open_rw(&compact_path).unwrap();
    let mut compact_links = compact_file.root().links().unwrap();
    assert_eq!(compact_links.size_hint(), (3, Some(3)));
    let first_compact = compact_links.next().unwrap().unwrap();
    assert_eq!(first_compact.target(), &LinkTarget::Hard);
    assert_eq!(compact_links.size_hint(), (2, Some(2)));
    drop(compact_links);

    compact_file.root().delete("b").unwrap();
    compact_file
        .root()
        .create_dataset("b", |b| {
            b.with_data(&[2i32]);
        })
        .unwrap();
    let mut compact_replaced = compact_file.root().links().unwrap();
    assert_eq!(compact_replaced.size_hint(), (0, Some(4)));
    let collected: Vec<Link> = compact_replaced.by_ref().collect::<Result<_, _>>().unwrap();
    assert_eq!(collected.len(), 3);
    assert_eq!(compact_replaced.size_hint(), (0, Some(0)));
    assert!(compact_replaced.next().is_none());
    drop(compact_replaced);
    compact_file.close().unwrap();

    let dense_bytes = build_dense_group_file(120, CreationOrder::Indexed);
    let dense_file = File::from_bytes(dense_bytes.clone()).unwrap();
    let mut dense_links = dense_file.root().links().unwrap();
    assert_eq!(dense_links.size_hint(), (0, None));
    let first_dense = dense_links.next().unwrap().unwrap();
    assert_eq!(first_dense.target(), &LinkTarget::Hard);
    let (lower, upper) = dense_links.size_hint();
    assert!(lower > 0 && lower < 120, "unexpected lower bound {lower}");
    assert_eq!(upper, None);
    drop(dense_links);
    dense_file.close().unwrap();

    let v1_bytes = build_v1_group_file(32);
    let v1_file = File::from_bytes(v1_bytes).unwrap();
    let mut v1_links = v1_file.root().links().unwrap();
    assert_eq!(v1_links.size_hint(), (0, None));
    let first_v1 = v1_links.next().unwrap().unwrap();
    assert_eq!(first_v1.target(), &LinkTarget::Hard);
    let (v1_lower, v1_upper) = v1_links.size_hint();
    assert!(
        v1_lower > 0 && v1_lower < 32,
        "unexpected lower bound {v1_lower}"
    );
    assert_eq!(v1_upper, None);
    drop(v1_links);
    v1_file.close().unwrap();

    let corrupt_dense_bytes = corrupt_dense_btree_total_records(dense_bytes);
    let corrupt_file = File::from_bytes(corrupt_dense_bytes).unwrap();
    for order in [IterationOrder::Native, IterationOrder::CreationOrder] {
        let mut links = corrupt_file.root().links_in_order(order).unwrap();
        assert_eq!(links.size_hint(), (0, None));
        let first = links.next().unwrap().unwrap();
        let (corrupt_lower, corrupt_upper) = links.size_hint();
        assert!(corrupt_lower < 120);
        assert_eq!(corrupt_upper, None);
        let mut rest: Vec<Link> = links.collect::<Result<_, _>>().unwrap();
        rest.insert(0, first);
        assert_eq!(rest.len(), 120);
    }
    corrupt_file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn staged_overlays_uncommitted_groups_discarded_and_reference_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged_links.h5");
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new().with_root_group_link_creation_order(CreationOrder::Tracked),
    );
    builder.create_dataset("alpha").with_data(&[1i32]);
    builder.create_dataset("beta").with_data(&[2i32]);
    builder.create_group_with("target", |group| {
        group.create_dataset("existing").with_data(&[10i32]);
    });
    builder
        .create_dataset("refs")
        .with_path_references(&["target"]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();

    root.delete("alpha").unwrap();
    let still_visible = root.link("alpha").unwrap().unwrap();
    assert_eq!(still_visible.name().as_str(), Ok("alpha"));
    assert_eq!(still_visible.creation_order(), Some(0));

    root.delete("beta").unwrap();
    root.create_dataset("beta", |b| {
        b.with_data(&[20i32]);
    })
    .unwrap();
    let replaced = root.link("beta").unwrap().unwrap();
    assert_eq!(replaced.name().as_str(), Ok("beta"));
    assert_eq!(replaced.target(), &LinkTarget::Hard);
    assert_eq!(replaced.creation_order(), None);
    assert_eq!(replaced.charset(), CharacterSet::Ascii);

    let uncommitted = root.create_group("staged_group").unwrap();
    uncommitted
        .create_dataset("zeta", |b| {
            b.with_data(&[1i32]);
        })
        .unwrap();
    uncommitted.create_group("aardvark").unwrap();

    let staged_child = uncommitted.link("zeta").unwrap().unwrap();
    assert_eq!(staged_child.target(), &LinkTarget::Hard);
    assert_eq!(staged_child.creation_order(), None);
    assert_eq!(staged_child.charset(), CharacterSet::Ascii);
    assert_eq!(uncommitted.link("alpha").unwrap(), None);

    let uncommitted_native: Vec<String> = uncommitted
        .links()
        .unwrap()
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(uncommitted_native, vec!["aardvark", "zeta"]);

    let uncommitted_by_name: Vec<String> = uncommitted
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(uncommitted_by_name, vec!["aardvark", "zeta"]);

    let uncommitted_order_err = uncommitted
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    let Error::NotCommitted(uncommitted_path) = uncommitted_order_err else {
        panic!("expected NotCommitted, got {uncommitted_order_err:?}");
    };
    assert_eq!(uncommitted_path, "staged_group");

    let root_creation: Vec<(String, Option<u64>)> = root
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .map(|entry| {
            let link = entry.unwrap();
            (
                link.name().as_str().unwrap().to_owned(),
                link.creation_order(),
            )
        })
        .collect();
    assert_eq!(
        root_creation,
        vec![
            ("alpha".into(), Some(0)),
            ("target".into(), Some(2)),
            ("refs".into(), Some(3)),
            ("staged_group".into(), None),
            ("beta".into(), None),
        ]
    );

    let root_by_name: Vec<String> = root
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        root_by_name,
        vec!["alpha", "beta", "refs", "staged_group", "target"]
    );

    root.delete("staged_group").unwrap();
    let recreated = root.create_group("staged_group").unwrap();
    recreated
        .create_dataset("zeta", |b| {
            b.with_data(&[99i32]);
        })
        .unwrap();
    let discarded_link_err = uncommitted.link("zeta").unwrap_err();
    assert!(
        matches!(discarded_link_err, Error::CreationDiscarded(ref p) if p == "staged_group"),
        "{discarded_link_err:?}"
    );
    let discarded_links_err = uncommitted.links().unwrap_err();
    assert!(
        matches!(discarded_links_err, Error::CreationDiscarded(ref p) if p == "staged_group"),
        "{discarded_links_err:?}"
    );
    let recreated_link = recreated.link("zeta").unwrap().unwrap();
    assert_eq!(recreated_link.name().as_str(), Ok("zeta"));
    assert_eq!(recreated_link.target(), &LinkTarget::Hard);

    file.group("target")
        .unwrap()
        .create_dataset("staged_under_target", |b| {
            b.with_data(&[11i32]);
        })
        .unwrap();
    let refs = file.dataset("refs").unwrap();
    let Object::Group(ref_group) = refs.dereference().unwrap().into_iter().next().unwrap() else {
        panic!("expected Object::Group");
    };
    let ref_staged_link = ref_group.link("staged_under_target").unwrap().unwrap();
    assert_eq!(ref_staged_link.name().as_str(), Ok("staged_under_target"));
    assert_eq!(ref_staged_link.target(), &LinkTarget::Hard);
    let ref_names: Vec<String> = ref_group
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ref_names, vec!["existing", "staged_under_target"]);

    file.commit().unwrap();
    let stale_link_err = ref_group.link("existing").unwrap_err();
    assert!(
        matches!(stale_link_err, Error::StaleHandle),
        "{stale_link_err:?}"
    );
    let stale_links_err = ref_group.links().unwrap_err();
    assert!(
        matches!(stale_links_err, Error::StaleHandle),
        "{stale_links_err:?}"
    );

    drop(ref_group);
    drop(refs);
    drop(recreated);
    drop(uncommitted);
    drop(root);
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn v1_and_dense_staged_overlays_merge_and_replace_cleanly() {
    let dir = tempfile::tempdir().unwrap();

    let v1_path = dir.path().join("v1_overlay.h5");
    fs::write(&v1_path, build_v1_group_file(12)).unwrap();
    let v1_file = File::open_rw(&v1_path).unwrap();
    let v1_root = v1_file.root();
    v1_root.delete("item_005").unwrap();
    v1_root
        .create_dataset("item_005", |b| {
            b.with_data(&[500i32]);
        })
        .unwrap();
    v1_root.create_group("aaa_first").unwrap();
    v1_root.create_group("item_003_mid").unwrap();
    v1_root.create_group("zzz_last").unwrap();

    let v1_by_name = v1_root.links_in_order(IterationOrder::Name).unwrap();
    assert_eq!(v1_by_name.size_hint(), (0, None));
    let v1_names: Vec<String> = v1_by_name
        .map(|entry| entry.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    let mut expected_v1: Vec<String> = (0..12).map(|index| format!("item_{index:03}")).collect();
    expected_v1.extend(["aaa_first".into(), "item_003_mid".into(), "zzz_last".into()]);
    expected_v1.sort();
    assert_eq!(v1_names, expected_v1);
    drop(v1_root);
    v1_file.close().unwrap();

    let dense_path = dir.path().join("dense_overlay.h5");
    fs::write(
        &dense_path,
        build_dense_group_file(32, CreationOrder::Indexed),
    )
    .unwrap();
    let dense_file = File::open_rw(&dense_path).unwrap();
    let dense_root = dense_file.root();
    dense_root.delete("item_001").unwrap();
    dense_root
        .create_dataset("item_001", |b| {
            b.with_data(&[100i32]);
        })
        .unwrap();
    dense_root.create_group("added_tail").unwrap();

    let dense_native = dense_root.links().unwrap();
    assert_eq!(dense_native.size_hint(), (0, None));
    let dense_native_links: Vec<Link> = dense_native.collect::<Result<_, _>>().unwrap();
    assert_eq!(dense_native_links.len(), 33);
    assert_eq!(
        dense_native_links
            .iter()
            .filter(|link| link.name().as_str() == Ok("item_001"))
            .count(),
        1
    );
    let dense_ordered: Vec<Link> = dense_root
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(dense_ordered.len(), 33);
    assert_eq!(dense_ordered[31].name().as_str(), Ok("added_tail"));
    assert_eq!(dense_ordered[31].creation_order(), None);
    assert_eq!(dense_ordered[32].name().as_str(), Ok("item_001"));
    assert_eq!(dense_ordered[32].creation_order(), None);
    drop(dense_root);
    dense_file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::compact(LinkPhaseChange::default(), 5)]
#[case::dense(LinkPhaseChange::AlwaysDense, 32)]
fn links_invalidation_fusion_and_immediate_append_compatibility(
    #[case] phase_change: LinkPhaseChange,
    #[case] count: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalidation.h5");
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V110);
    builder.with_create_properties(
        FileCreateProperties::new().with_root_group_link_phase_change(phase_change),
    );
    builder
        .create_dataset("log")
        .with_data::<i32>(&[1, 2])
        .with_shape(&[2])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    for index in 0..count {
        builder
            .create_dataset(&format!("item_{index:03}"))
            .with_data(&[i32::try_from(index).unwrap()]);
    }
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();

    let mut append_links = root.links().unwrap();
    let mut seen = Vec::new();
    seen.push(append_links.next().unwrap().unwrap());
    file.dataset("log").unwrap().append(&[3i32, 4]).unwrap();
    file.sync().unwrap();
    file.discard_staged_edits().unwrap();
    for entry in append_links.by_ref() {
        seen.push(entry.unwrap());
    }
    assert_eq!(seen.len(), count + 1);
    assert!(append_links.next().is_none());
    assert!(append_links.next().is_none());
    assert_eq!(
        file.dataset("log").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3, 4]
    );
    drop(append_links);

    let mut staged_links = root.links().unwrap();
    assert_eq!(
        staged_links.next().unwrap().unwrap().target(),
        &LinkTarget::Hard
    );
    root.create_group("staged_interrupt").unwrap();
    assert_links_invalidated_and_fused(&mut staged_links);
    drop(staged_links);

    let mut staged_append_links = root.links().unwrap();
    let mut staged_seen = vec![staged_append_links.next().unwrap().unwrap()];
    file.dataset("log").unwrap().append(&[5i32]).unwrap();
    for entry in staged_append_links.by_ref() {
        staged_seen.push(entry.unwrap());
    }
    assert_eq!(staged_seen.len(), count + 2);
    drop(staged_append_links);

    let mut discard_links = root.links().unwrap();
    assert_eq!(
        discard_links.next().unwrap().unwrap().target(),
        &LinkTarget::Hard
    );
    file.discard_staged_edits().unwrap();
    assert_links_invalidated_and_fused(&mut discard_links);
    drop(discard_links);

    root.create_group("staged_restage").unwrap();
    let mut restaged_links = root.links().unwrap();
    assert_eq!(
        restaged_links.next().unwrap().unwrap().target(),
        &LinkTarget::Hard
    );
    file.discard_staged_edits().unwrap();
    root.create_group("staged_after_discard").unwrap();
    assert_links_invalidated_and_fused(&mut restaged_links);
    drop(restaged_links);
    file.discard_staged_edits().unwrap();

    let mut commit_links = root.links().unwrap();
    assert_eq!(
        commit_links.next().unwrap().unwrap().target(),
        &LinkTarget::Hard
    );
    file.commit().unwrap();
    assert_links_invalidated_and_fused(&mut commit_links);
    drop(commit_links);

    let mut close_links = root.links().unwrap();
    assert_eq!(
        close_links.next().unwrap().unwrap().target(),
        &LinkTarget::Hard
    );
    drop(root);
    file.close().unwrap();
    let closed_next = close_links.next();
    assert!(
        matches!(closed_next, Some(Err(Error::FileClosed))),
        "{closed_next:?}"
    );
    assert!(close_links.next().is_none());
    assert!(close_links.next().is_none());
    assert_eq!(close_links.size_hint(), (0, Some(0)));
    drop(close_links);

    let ro = File::open(&path).unwrap();
    let mut weak_links = ro.root().links().unwrap();
    assert_eq!(
        weak_links.next().unwrap().unwrap().target(),
        &LinkTarget::Hard
    );
    ro.close_weak().unwrap();
    let remaining: Vec<Link> = weak_links.collect::<Result<_, _>>().unwrap();
    assert_eq!(remaining.len(), count);

    let mut swmr = File::open_swmr_with_options(&path, FileAccessProperties::new()).unwrap();
    let swmr_links = swmr.root().links().unwrap();
    let refresh_err = swmr.refresh().unwrap_err();
    assert!(
        matches!(refresh_err, Error::HandlesOutstanding),
        "{refresh_err:?}"
    );
    drop(swmr_links);
    swmr.close().unwrap();
    dir.close().unwrap();
}

#[derive(Clone, Copy)]
enum RawLayout {
    CompactV2,
    DenseV2,
    SymbolTableV1,
}

fn assert_links_invalidated_and_fused(links: &mut Links) {
    fn require_fused<I: FusedIterator>(_: &I) {}
    require_fused(links);
    let next = links.next();
    assert!(
        matches!(next, Some(Err(Error::IteratorInvalidated))),
        "{next:?}"
    );
    assert!(links.next().is_none());
    assert!(links.next().is_none());
    assert_eq!(links.size_hint(), (0, Some(0)));
}

fn build_mixed_links_file(layout: RawLayout) -> Vec<u8> {
    let invalid_target_address = 0x00ff_ffff_0000u64;
    match layout {
        RawLayout::CompactV2 => build_compact_root_with_messages(vec![
            Message::new(
                MessageType::LINK,
                &HardLink::new("hard_corrupt", invalid_target_address).build(Widths::EIGHT),
            ),
            Message::new(
                MessageType::LINK,
                &HardLink::from_bytes(b"\xff", invalid_target_address).build(Widths::EIGHT),
            ),
            Message::new(
                MessageType::LINK,
                &HardLink::new("utf8_λ", invalid_target_address)
                    .character_set(WireCharacterSet::UTF8)
                    .build(Widths::EIGHT),
            ),
            Message::new(
                MessageType::LINK,
                &SymbolicLink::soft_bytes("soft_link", b"/dir/\xff/leaf").build(),
            ),
            Message::new(
                MessageType::LINK,
                &SymbolicLink::external_bytes("external_link", b"other_\xfe.h5", b"/obj/\xff")
                    .build(),
            ),
            Message::new(
                MessageType::LINK,
                &WireUserDefined::new(b"ud_link", 65, b"\x01\x02\x00\xff")
                    .unwrap()
                    .build(),
            ),
        ]),
        RawLayout::DenseV2 => {
            let owned = vec![
                OwnedLink::new(
                    b"hard_corrupt".to_vec(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::Hard {
                        object_header_address: RelativeAddress::new(invalid_target_address),
                    },
                    None,
                )
                .unwrap(),
                OwnedLink::new(
                    b"\xff".to_vec(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::Hard {
                        object_header_address: RelativeAddress::new(invalid_target_address),
                    },
                    None,
                )
                .unwrap(),
                OwnedLink::new(
                    "utf8_λ".as_bytes().to_vec(),
                    CharacterSet::Utf8,
                    OwnedLinkTarget::Hard {
                        object_header_address: RelativeAddress::new(invalid_target_address),
                    },
                    None,
                )
                .unwrap(),
                OwnedLink::new(
                    b"soft_link".to_vec(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::soft(b"/dir/\xff/leaf".to_vec()),
                    None,
                )
                .unwrap(),
                OwnedLink::new(
                    b"external_link".to_vec(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::external(b"other_\xfe.h5".to_vec(), b"/obj/\xff".to_vec()),
                    None,
                )
                .unwrap(),
            ];
            build_dense_root_from_owned_links(
                LinkInfoMessage::compact(OffsetWidth::Eight, None, false),
                owned,
            )
        }
        RawLayout::SymbolTableV1 => build_v1_mixed_links_file(invalid_target_address),
    }
}

fn build_dense_user_defined_link_file() -> Vec<u8> {
    let widths = Widths::EIGHT;
    let body = WireUserDefined::new(b"ud_link", 65, b"\x01\x02\x00\xff")
        .unwrap()
        .build();
    let superblock_len = V2Superblock::new(widths).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let dense_at = u64::try_from(image.as_bytes().len()).unwrap();
    let (dense_bytes, info_body) = link_message::dense_storage_at(dense_at, b"ud_link", &body);
    image.append(&dense_bytes);
    let root_header = V2ObjectHeader::new()
        .message(Message::new(MessageType::LINK_INFO, &info_body))
        .build();
    let root_addr = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(widths)
        .root_header_address(root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn build_literal_replacement_char_file(layout: RawLayout) -> Vec<u8> {
    let invalid_target_address = 0x00ff_ffff_0000u64;
    match layout {
        RawLayout::CompactV2 => build_compact_root_with_messages(vec![
            Message::new(
                MessageType::LINK,
                &HardLink::from_bytes(b"\xff", invalid_target_address).build(Widths::EIGHT),
            ),
            Message::new(
                MessageType::LINK,
                &HardLink::new("\u{FFFD}", invalid_target_address)
                    .character_set(WireCharacterSet::UTF8)
                    .build(Widths::EIGHT),
            ),
        ]),
        RawLayout::DenseV2 => build_dense_root_from_owned_links(
            LinkInfoMessage::compact(OffsetWidth::Eight, None, false),
            vec![
                OwnedLink::new(
                    b"\xff".to_vec(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::Hard {
                        object_header_address: RelativeAddress::new(invalid_target_address),
                    },
                    None,
                )
                .unwrap(),
                OwnedLink::new(
                    "\u{FFFD}".as_bytes().to_vec(),
                    CharacterSet::Utf8,
                    OwnedLinkTarget::Hard {
                        object_header_address: RelativeAddress::new(invalid_target_address),
                    },
                    None,
                )
                .unwrap(),
            ],
        ),
        RawLayout::SymbolTableV1 => {
            let superblock_len = V0Superblock::new(Widths::EIGHT).build().len();
            let mut image = Image::starting_with(&vec![0u8; superblock_len]);
            let mut segment = Segment::of_byte_names(0, &[b"", "\u{FFFD}".as_bytes(), b"\xff"]);
            segment
                .bytes
                .resize(segment.bytes.len().next_multiple_of(8), 0);
            segment.at = u64::try_from(image.append_aligned(&segment.bytes, 8)).unwrap();
            let heap_addr =
                u64::try_from(image.append_aligned(&segment.header(Widths::EIGHT), 8)).unwrap();
            let replacement_offset = segment.offset_of(1);
            let non_utf8_offset = segment.offset_of(2);
            let entries = [
                Entry::new(replacement_offset, invalid_target_address),
                Entry::new(non_utf8_offset, invalid_target_address),
            ];
            let mut snod = symbol_table::node(&entries, Widths::EIGHT);
            snod.resize(
                symbol_table::NODE_PREFIX + 8 * Entry::encoded_len(Widths::EIGHT),
                0,
            );
            let snod_addr = u64::try_from(image.append_aligned(&snod, 8)).unwrap();
            let keys = [
                btree_v1::group_key(0, Widths::EIGHT),
                btree_v1::group_key(non_utf8_offset, Widths::EIGHT),
            ];
            let btree = btree_v1::node(NodeType::GROUP, 0, &keys, &[snod_addr], Widths::EIGHT);
            let btree_addr = u64::try_from(image.append_aligned(&btree, 8)).unwrap();
            let mut sym = Vec::with_capacity(16);
            sym.extend_from_slice(&btree_addr.to_le_bytes());
            sym.extend_from_slice(&heap_addr.to_le_bytes());
            let root_addr = u64::try_from(
                image.append_aligned(
                    &V1ObjectHeader::new()
                        .message(Message::new(MessageType::SYMBOL_TABLE, &sym))
                        .build(),
                    8,
                ),
            )
            .unwrap();
            let superblock = V0Superblock::new(Widths::EIGHT)
                .root_group(0, root_addr)
                .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
                .build();
            image.place(0, &superblock);
            image.build()
        }
    }
}

fn build_v1_mixed_links_file(invalid_target_address: u64) -> Vec<u8> {
    let superblock_len = V0Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let mut segment = Segment::of_byte_names(
        0,
        &[
            b"",
            b"hard_corrupt",
            b"soft_link",
            b"/dir/\xff/leaf",
            "utf8_λ".as_bytes(),
            b"\xff",
        ],
    );
    segment
        .bytes
        .resize(segment.bytes.len().next_multiple_of(8), 0);
    segment.at = u64::try_from(image.append_aligned(&segment.bytes, 8)).unwrap();
    let heap_addr = u64::try_from(image.append_aligned(&segment.header(Widths::EIGHT), 8)).unwrap();

    let hard_offset = segment.offset_of(1);
    let soft_name_offset = segment.offset_of(2);
    let soft_target_offset = segment.offset_of(3);
    let utf8_offset = segment.offset_of(4);
    let non_utf8_offset = segment.offset_of(5);

    let mut soft_scratch = [0u8; symbol_table::SCRATCH_PAD];
    soft_scratch[..4].copy_from_slice(&u32::try_from(soft_target_offset).unwrap().to_le_bytes());
    let soft_entry = Entry {
        link_name_offset: soft_name_offset,
        header_address: u64::MAX,
        cache_type: symbol_table::SYMBOLIC_LINK,
        scratch_pad: soft_scratch,
    };
    let entries = [
        Entry::new(hard_offset, invalid_target_address),
        soft_entry,
        Entry::new(utf8_offset, invalid_target_address),
        Entry::new(non_utf8_offset, invalid_target_address),
    ];
    let mut snod = symbol_table::node(&entries, Widths::EIGHT);
    snod.resize(
        symbol_table::NODE_PREFIX + 8 * Entry::encoded_len(Widths::EIGHT),
        0,
    );
    let snod_addr = u64::try_from(image.append_aligned(&snod, 8)).unwrap();
    let keys = [
        btree_v1::group_key(0, Widths::EIGHT),
        btree_v1::group_key(non_utf8_offset, Widths::EIGHT),
    ];
    let btree = btree_v1::node(NodeType::GROUP, 0, &keys, &[snod_addr], Widths::EIGHT);
    let btree_addr = u64::try_from(image.append_aligned(&btree, 8)).unwrap();

    let mut sym = Vec::with_capacity(16);
    sym.extend_from_slice(&btree_addr.to_le_bytes());
    sym.extend_from_slice(&heap_addr.to_le_bytes());
    let root_addr = u64::try_from(
        image.append_aligned(
            &V1ObjectHeader::new()
                .message(Message::new(MessageType::SYMBOL_TABLE, &sym))
                .build(),
            8,
        ),
    )
    .unwrap();
    let superblock = V0Superblock::new(Widths::EIGHT)
        .root_group(0, root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn build_compact_root_with_messages(messages: Vec<Message>) -> Vec<u8> {
    let superblock_len = V2Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let root_header = V2ObjectHeader::new().messages(messages).build();
    let root_addr = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn build_dense_root_from_owned_links(info: LinkInfoMessage, owned: Vec<OwnedLink>) -> Vec<u8> {
    let storage = GroupLinkStorage::new(&info, owned).unwrap();
    let plan = DenseLinkPlan::new(&storage, FormatWidths::EIGHT.lengths).unwrap();
    let superblock_len = V2Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let heap_address = RelativeAddress::new(u64::try_from(image.as_bytes().len()).unwrap());
    let dense = plan.serialize(heap_address).unwrap();
    image.append(&dense.bytes);
    let info_body = LinkInfoBody::new(
        LinkInfoWidth::Eight,
        dense.info.max_creation_order(),
        dense.info.fractal_heap_address().map(RelativeAddress::get),
        dense
            .info
            .btree_name_index_address()
            .map(RelativeAddress::get),
        match dense.info.creation_order_index() {
            LinkCreationOrderIndex::Absent => CreationIndex::Absent,
            LinkCreationOrderIndex::Undefined => CreationIndex::Undefined,
            LinkCreationOrderIndex::Defined(addr) => CreationIndex::Defined(addr.get()),
        },
    )
    .unwrap()
    .build();
    let root_header = V2ObjectHeader::new()
        .message(Message::new(MessageType::LINK_INFO, &info_body))
        .build();
    let root_addr = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn build_dense_root_with_missing_creation_index() -> Vec<u8> {
    let owned = vec![
        OwnedLink::new(
            b"a".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x1000),
            },
            Some(0),
        )
        .unwrap(),
    ];
    let storage = GroupLinkStorage::new(
        &LinkInfoMessage::compact(OffsetWidth::Eight, Some(1), false),
        owned,
    )
    .unwrap();
    let plan = DenseLinkPlan::new(&storage, FormatWidths::EIGHT.lengths).unwrap();
    let superblock_len = V2Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let heap_address = RelativeAddress::new(u64::try_from(image.as_bytes().len()).unwrap());
    let dense = plan.serialize(heap_address).unwrap();
    image.append(&dense.bytes);
    let info_body = LinkInfoBody::new(
        LinkInfoWidth::Eight,
        Some(1),
        dense.info.fractal_heap_address().map(RelativeAddress::get),
        dense
            .info
            .btree_name_index_address()
            .map(RelativeAddress::get),
        CreationIndex::Undefined,
    )
    .unwrap()
    .build();
    let root_header = V2ObjectHeader::new()
        .message(Message::new(MessageType::LINK_INFO, &info_body))
        .build();
    let root_addr = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn build_dense_tracked_root_missing_link_creation_order() -> Vec<u8> {
    let owned = vec![
        OwnedLink::new(
            b"a".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x1000),
            },
            None,
        )
        .unwrap(),
    ];
    let storage = GroupLinkStorage::new(
        &LinkInfoMessage::compact(OffsetWidth::Eight, None, false),
        owned,
    )
    .unwrap();
    let plan = DenseLinkPlan::new(&storage, FormatWidths::EIGHT.lengths).unwrap();
    let superblock_len = V2Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let heap_address = RelativeAddress::new(u64::try_from(image.as_bytes().len()).unwrap());
    let dense = plan.serialize(heap_address).unwrap();
    image.append(&dense.bytes);
    let info_body = LinkInfoBody::new(
        LinkInfoWidth::Eight,
        Some(1),
        dense.info.fractal_heap_address().map(RelativeAddress::get),
        dense
            .info
            .btree_name_index_address()
            .map(RelativeAddress::get),
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let root_header = V2ObjectHeader::new()
        .message(Message::new(MessageType::LINK_INFO, &info_body))
        .build();
    let root_addr = u64::try_from(image.append(&root_header)).unwrap();
    let superblock = V2Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn build_dense_group_file(count: usize, order: CreationOrder) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_root_group_link_phase_change(LinkPhaseChange::AlwaysDense)
            .with_root_group_link_creation_order(order),
    );
    for index in 0..count {
        builder
            .create_dataset(&format!("item_{index:03}"))
            .with_data(&[i32::try_from(index).unwrap()]);
    }
    builder.finish().unwrap()
}

fn build_v1_group_file(count: usize) -> Vec<u8> {
    let superblock_len = V0Superblock::new(Widths::EIGHT).build().len();
    let mut image = Image::starting_with(&vec![0u8; superblock_len]);
    let links: Vec<(String, u64)> = (0..count)
        .map(|index| {
            let value = (index as f64).to_le_bytes();
            let data_addr = u64::try_from(image.append_aligned(&value, 8)).unwrap();
            let mut dtype_body = datatype::f64_le();
            dtype_body.resize(dtype_body.len().next_multiple_of(8), 0);
            let mut layout_body = data_layout::contiguous(data_addr, 8);
            layout_body.resize(layout_body.len().next_multiple_of(8), 0);
            let header = V1ObjectHeader::new()
                .messages([
                    Message::new(
                        MessageType::DATASPACE,
                        &dataspace::v1(1, DataspaceFlags::NONE, &[1], None),
                    ),
                    Message::new(MessageType::DATATYPE, &dtype_body),
                    Message::new(MessageType::DATA_LAYOUT, &layout_body),
                ])
                .build();
            let addr = u64::try_from(image.append_aligned(&header, 8)).unwrap();
            (format!("item_{index:03}"), addr)
        })
        .collect();

    let heap_names: Vec<&str> = core::iter::once("")
        .chain(links.iter().map(|(name, _)| name.as_str()))
        .collect();
    let mut segment = Segment::of_names(0, &heap_names);
    segment
        .bytes
        .resize(segment.bytes.len().next_multiple_of(8), 0);
    segment.at = u64::try_from(image.append_aligned(&segment.bytes, 8)).unwrap();
    let heap_addr = u64::try_from(image.append_aligned(&segment.header(Widths::EIGHT), 8)).unwrap();

    let entries: Vec<Entry> = links
        .iter()
        .enumerate()
        .map(|(index, (_, addr))| Entry::new(segment.offset_of(index + 1), *addr))
        .collect();
    let snod_capacity = 8usize;
    let snod_size = symbol_table::NODE_PREFIX + snod_capacity * Entry::encoded_len(Widths::EIGHT);
    let snods: Vec<(u64, u64, u64)> = entries
        .chunks(snod_capacity)
        .enumerate()
        .map(|(chunk_idx, slice)| {
            let mut node = symbol_table::node(slice, Widths::EIGHT);
            node.resize(snod_size, 0);
            let addr = u64::try_from(image.append_aligned(&node, 8)).unwrap();
            let left_key = if chunk_idx == 0 {
                0
            } else {
                entries[chunk_idx * snod_capacity - 1].link_name_offset
            };
            let right_key = slice.last().unwrap().link_name_offset;
            (left_key, right_key, addr)
        })
        .collect();
    let keys: Vec<Vec<u8>> = core::iter::once(snods[0].0)
        .chain(snods.iter().map(|(_, right, _)| *right))
        .map(|offset| btree_v1::group_key(offset, Widths::EIGHT))
        .collect();
    let children: Vec<u64> = snods.iter().map(|(_, _, addr)| *addr).collect();
    let btree = btree_v1::node(NodeType::GROUP, 0, &keys, &children, Widths::EIGHT);
    let btree_addr = u64::try_from(image.append_aligned(&btree, 8)).unwrap();

    let mut sym = Vec::with_capacity(16);
    sym.extend_from_slice(&btree_addr.to_le_bytes());
    sym.extend_from_slice(&heap_addr.to_le_bytes());
    let root_addr = u64::try_from(
        image.append_aligned(
            &V1ObjectHeader::new()
                .message(Message::new(MessageType::SYMBOL_TABLE, &sym))
                .build(),
            8,
        ),
    )
    .unwrap();
    let superblock = V0Superblock::new(Widths::EIGHT)
        .root_group(0, root_addr)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    image.place(0, &superblock);
    image.build()
}

fn corrupt_dense_btree_total_records(mut bytes: Vec<u8>) -> Vec<u8> {
    let sb = superblock::read(bytes.as_slice()).unwrap();
    let base = BaseAddress::new(sb.address.get());
    let root_phys = sb
        .address
        .get()
        .checked_add(sb.superblock.root_group_address().get())
        .unwrap();
    let header = metadata_header::parse_filtered(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(root_phys).unwrap(),
        sb.widths,
        base,
        MessageFilter::All,
    )
    .unwrap();
    let link_info = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == CoreMessageType::LINK_INFO)
        .unwrap()
        .1
        .decode::<LinkInfoMessage>(sb.widths.offsets)
        .unwrap()
        .into_value();
    let addresses = AddressMap::from_effective_base(base);
    for btree_addr in [
        link_info.btree_name_index_address().unwrap(),
        link_info.creation_order_index().defined_address().unwrap(),
    ] {
        let phys = usize::try_from(addresses.to_physical(btree_addr).unwrap().get()).unwrap();
        btree_v2::set_header_total_records(&mut bytes, phys, Widths::EIGHT, u64::MAX);
        assert_eq!(
            BTreeV2Header::parse_at(&bytes, phys, sb.widths)
                .unwrap()
                .total_records,
            u64::MAX
        );
    }
    bytes
}
