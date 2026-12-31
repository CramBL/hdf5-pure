#![cfg(feature = "libhdf5")]

use alloc::collections::BTreeMap;
use std::path::Path;

use hdf5_pure::{AttrValue, CharacterSet, CreationOrder, File, MessageType};
use hdf5_pure_format::__private::{
    AccessMode, FormatWidths, GroupLinkStorage, LinkCreationCounter, LinkCreationPolicy,
    LinkInfoMessage, LinkMessageV1, OffsetWidth, OwnedLink, OwnedLinkTarget,
    ParsedObjectHeaderPrefix,
};
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::{Sizeof, SizeofInfo};
use libhdf5::plist::group_create::LinkCreationOrder;
use libhdf5::plist::link_create::CharEncoding;
#[cfg(feature = "__libhdf5-1.14")]
use libhdf5::{MajorErrorCode, MinorErrorCode};
use rstest::rstest;
use test_util_hdf5::session;

#[rstest]
#[case::untracked(LinkCreationOrder::Untracked)]
#[case::tracked(LinkCreationOrder::Tracked)]
#[case::indexed(LinkCreationOrder::Indexed)]
fn libhdf5_link_messages_preserve_targets_encodings_and_creation_policy(
    #[case] order: LinkCreationOrder,
    #[values(Sizeof::Bytes2, Sizeof::Bytes4, Sizeof::Bytes8)] address_size: Sizeof,
    #[values(false, true)] deleted: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("links.h5");
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::V18, LibraryVersion::latest())
        })
        .with_fcpl(|properties| {
            properties.sizes(SizeofInfo {
                sizeof_addr: address_size,
                sizeof_size: address_size,
            });
            properties.link_creation_order(order)
        })
        .create(&path)
        .unwrap();
    file.create_group("hard").unwrap();
    file.link_soft("/hard", "soft").unwrap();
    file.link_external("外部.h5", "/目标", "external").unwrap();
    file.link_hard("/hard", "别名").unwrap();
    file.create_group_builder()
        .char_encoding(CharEncoding::Utf8)
        .create("utf8_链")
        .unwrap();
    if deleted {
        file.link_soft("/hard", "deleted").unwrap();
        file.unlink("deleted").unwrap();
    }
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    let superblock = file.superblock();
    let width = superblock.offset_size();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(superblock.root_group_address().get()).unwrap(),
        FormatWidths {
            offsets: width,
            lengths: superblock.length_size(),
        },
    )
    .unwrap();
    drop(file);
    let (message, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::LINK_INFO)
        .unwrap();
    let info = body.decode::<LinkInfoMessage>(width).unwrap().into_value();
    let links = header
        .messages
        .iter()
        .filter(|message| message.msg_type == MessageType::LINK)
        .map(|message| {
            let wire = LinkMessageV1::parse(&message.data, width).unwrap();
            assert_eq!(wire.serialize(width).unwrap(), message.data);
            let link = OwnedLink::parse(&message.data, width).unwrap();
            assert_eq!(link.serialize(width).unwrap(), message.data);
            link
        })
        .collect::<Vec<_>>();
    let mut storage = GroupLinkStorage::parse(&message.data, links, width).unwrap();
    assert_eq!(storage.info(), info);
    assert_eq!(info.fractal_heap_address(), None);
    assert_eq!(info.btree_name_index_address(), None);
    let tracked = order != LinkCreationOrder::Untracked;
    let expected_next = 5 + u64::from(deleted);
    let policy = match order {
        LinkCreationOrder::Untracked => LinkCreationPolicy::Untracked,
        LinkCreationOrder::Tracked => LinkCreationPolicy::Tracked {
            next: LinkCreationCounter::new(expected_next).unwrap(),
        },
        LinkCreationOrder::Indexed => LinkCreationPolicy::Indexed {
            next: LinkCreationCounter::new(expected_next).unwrap(),
        },
    };
    assert_eq!(storage.creation_order(), policy);
    assert_eq!(info.indexes_creation_order(), policy.is_indexed());
    assert_eq!(info.creation_order_index().defined_address(), None);
    let links = storage
        .links()
        .iter()
        .map(|link| (link.name().to_vec(), link))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(
        links.keys().cloned().collect::<Vec<_>>(),
        [
            b"external".to_vec(),
            b"hard".to_vec(),
            b"soft".to_vec(),
            "utf8_链".as_bytes().to_vec(),
            "别名".as_bytes().to_vec()
        ]
    );
    assert_eq!(
        links[b"hard".as_slice()].target(),
        links["别名".as_bytes()].target()
    );
    assert!(matches!(
        links[b"hard".as_slice()].target(),
        OwnedLinkTarget::Hard { .. }
    ));
    assert_eq!(
        links[b"soft".as_slice()].target(),
        &OwnedLinkTarget::soft(b"/hard".to_vec())
    );
    assert_eq!(
        links[b"external".as_slice()].target(),
        &OwnedLinkTarget::external("外部.h5".as_bytes().to_vec(), "/目标".as_bytes().to_vec())
    );
    assert_eq!(links["别名".as_bytes()].charset(), CharacterSet::Ascii);
    assert_eq!(links["utf8_链".as_bytes()].charset(), CharacterSet::Utf8);
    assert_eq!(
        links["utf8_链".as_bytes()].creation_order(),
        tracked.then_some(4)
    );
    assert_eq!(
        links[b"hard".as_slice()].creation_order(),
        tracked.then_some(0)
    );
    assert_eq!(
        links[b"soft".as_slice()].creation_order(),
        tracked.then_some(1)
    );
    assert_eq!(
        links[b"external".as_slice()].creation_order(),
        tracked.then_some(2)
    );
    assert_eq!(
        links["别名".as_bytes()].creation_order(),
        tracked.then_some(3)
    );
    let target = links[b"hard".as_slice()].target().clone();
    storage
        .insert(OwnedLink::new(b"added".to_vec(), CharacterSet::Ascii, target, None).unwrap())
        .unwrap();
    assert_eq!(
        storage.links().last().unwrap().creation_order(),
        tracked.then_some(expected_next)
    );
    assert_eq!(
        storage.info().max_creation_order(),
        tracked.then_some(expected_next + 1)
    );
    assert_eq!(
        width,
        OffsetWidth::try_from(u8::try_from(usize::from(address_size)).unwrap()).unwrap()
    );
}

#[rstest]
#[case::tracked(LinkCreationOrder::Tracked)]
#[case::indexed(LinkCreationOrder::Indexed)]
fn libhdf5_counter_boundaries_are_rejected_during_edit_preflight(
    #[case] order: LinkCreationOrder,
    #[values(0, 1)] remaining: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counter.h5");
    write_counter_fixture(&path, order, MAX_COUNTER - remaining - 1);
    let reference = libhdf5::File::open_rw(&path).unwrap();
    reference.create_group("last").unwrap();
    assert_eq!(
        reference.info().unwrap().max_corder,
        i64::try_from(MAX_COUNTER - remaining).unwrap()
    );
    reference.close().unwrap();
    let before = std::fs::read(&path).unwrap();
    let error = {
        let file = session::open_rw(&path).unwrap();
        for index in 0..=remaining {
            file.root()
                .create_group(&format!("overflow{index}"))
                .unwrap();
        }
        file.commit().unwrap_err()
    };
    test_util_hdf5::assertion::edit_unsupported(
        &error,
        "a group has assigned every link creation index its link-info message can record",
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let reference = libhdf5::File::open(&path).unwrap();
    assert_eq!(reference.member_names().unwrap(), ["existing", "last"]);
    assert_eq!(
        reference.info().unwrap().max_corder,
        i64::try_from(MAX_COUNTER - remaining).unwrap()
    );
}

#[rstest]
#[case::exhausted_but_valid(MAX_COUNTER, true)]
#[case::outside_domain(MAX_COUNTER + 1, false)]
fn attribute_edits_preserve_link_counters_and_link_edits_reject_unreproducible_counters(
    #[case] counter: u64,
    #[case] supported: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counter.h5");
    write_counter_fixture(&path, LinkCreationOrder::Tracked, counter);
    {
        let file = session::open_rw(&path).unwrap();
        file.root().set_attr("note", AttrValue::I64(7)).unwrap();
        file.commit().unwrap();
    }
    let after_attr = std::fs::read(&path).unwrap();
    let reference = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        reference
            .attr("note")
            .unwrap()
            .read_scalar::<i64>()
            .unwrap(),
        7
    );
    if supported {
        assert_eq!(reference.info().unwrap().max_corder, i64::MAX);
    }
    reference.close().unwrap();

    if !supported {
        let error = {
            let file = session::open_rw(&path).unwrap();
            file.root().create_group("extra").unwrap();
            file.commit().unwrap_err()
        };
        test_util_hdf5::assertion::edit_unsupported(
            &error,
            "a group's link creation-order policy cannot be reproduced",
        );
        assert_eq!(std::fs::read(&path).unwrap(), after_attr);
    }
}

#[cfg(feature = "__libhdf5-1.14")]
#[rstest]
#[case::sign_bit(MAX_COUNTER + 1)]
#[case::unsigned_last(u64::MAX - 1)]
#[case::unsigned_max(u64::MAX)]
fn libhdf5_rejects_counters_outside_the_nonnegative_signed_domain(#[case] counter: u64) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("counter.h5");
    write_counter_fixture(&path, LinkCreationOrder::Tracked, counter);
    let error = libhdf5::File::open(&path)
        .and_then(|file| file.member_names())
        .unwrap_err();
    assert!(
        error.contains_major(MajorErrorCode::ObjectHeader),
        "{error:?}"
    );
    assert!(error.contains_minor(MinorErrorCode::BadValue), "{error:?}");
}

#[rstest]
#[case::earliest_v1(
    LibraryVersion::Earliest,
    LinkCreationOrder::Untracked,
    CreationOrder::Untracked,
    2
)]
#[case::compact_untracked(
    LibraryVersion::V18,
    LinkCreationOrder::Untracked,
    CreationOrder::Untracked,
    2
)]
#[case::compact_tracked(
    LibraryVersion::V18,
    LinkCreationOrder::Tracked,
    CreationOrder::Tracked,
    2
)]
#[case::compact_indexed(
    LibraryVersion::V18,
    LinkCreationOrder::Indexed,
    CreationOrder::Indexed,
    2
)]
#[case::dense_untracked(
    LibraryVersion::V18,
    LinkCreationOrder::Untracked,
    CreationOrder::Untracked,
    10
)]
#[case::dense_tracked(
    LibraryVersion::V18,
    LinkCreationOrder::Tracked,
    CreationOrder::Tracked,
    10
)]
#[case::dense_indexed(
    LibraryVersion::V18,
    LinkCreationOrder::Indexed,
    CreationOrder::Indexed,
    10
)]
fn libhdf5_group_link_creation_order_matches_group_properties(
    #[case] low: LibraryVersion,
    #[case] native_order: LinkCreationOrder,
    #[case] expected: CreationOrder,
    #[case] child_count: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group-corder.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|properties| properties.libver_bounds(low, LibraryVersion::latest()))
            .with_fcpl(|properties| {
                if low != LibraryVersion::Earliest {
                    properties.link_creation_order(native_order);
                }
                properties
            })
            .create(&path)
            .unwrap();
        let nested = if low == LibraryVersion::Earliest {
            file.create_group("nested").unwrap()
        } else {
            file.create_group_builder()
                .with_gcpl(|properties| properties.link_creation_order(native_order))
                .create("nested")
                .unwrap()
        };
        for index in 0..child_count {
            nested
                .new_dataset::<i32>()
                .shape([1])
                .create(format!("d{index}").as_str())
                .unwrap()
                .write(&[i32::try_from(index).unwrap()])
                .unwrap();
        }
        file.close().unwrap();
    }
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().link_creation_order().unwrap(), expected);
    assert_eq!(
        file.group("nested").unwrap().link_creation_order().unwrap(),
        expected
    );
    file.close().unwrap();
    dir.close().unwrap();
}

/// Writes a libhdf5 group and patches its Link Info counter with a recomputed header checksum.
fn write_counter_fixture(path: &Path, order: LinkCreationOrder, counter: u64) {
    let reference = libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::V18, LibraryVersion::latest())
        })
        .with_fcpl(|properties| properties.link_creation_order(order))
        .create(path)
        .unwrap();
    reference.create_group("existing").unwrap();
    reference.close().unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let root_at = usize::try_from(file.superblock().root_group_address().get()).unwrap();
    drop(file);
    let prefix = ParsedObjectHeaderPrefix::parse_prefix(&bytes[root_at..]).unwrap();
    let end = root_at + prefix.consumed() + usize::try_from(prefix.chunk0_size()).unwrap();
    let layout = prefix.prefix().layout;
    let record = core::iter::successors(
        layout
            .next_message(&bytes[..end], root_at + prefix.consumed())
            .unwrap(),
        |record| {
            layout
                .next_message(&bytes[..end], record.body_range().end)
                .unwrap()
        },
    )
    .find(|record| record.msg_type() == MessageType::LINK_INFO)
    .unwrap();
    let counter_at = record.body_range().start + LINK_INFO_COUNTER_OFFSET;
    test_util::bytes::set_uint_at(&mut bytes, counter_at, CREATION_COUNTER_LEN, counter);
    test_util::checksum::restamp(
        &mut bytes,
        root_at,
        end - root_at + test_util::checksum::CHECKSUM,
    );
    std::fs::write(path, bytes).unwrap();
}

/// The largest counter accepted by `H5O__linfo_decode` in `H5Olinfo.c` (HDF5 1.14.6 and 2.2.0).
const MAX_COUNTER: u64 = 0x7fff_ffff_ffff_ffff;
/// The counter offset after the version and flags of a Link Info message.
///
/// Defined in "The Link Info Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
const LINK_INFO_COUNTER_OFFSET: usize = 2;
/// The eight-byte Maximum Creation Index field from the same table as [`LINK_INFO_COUNTER_OFFSET`].
const CREATION_COUNTER_LEN: usize = 8;
