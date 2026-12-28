#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure_format::__private::{MessageRecordEntry, ObjectHeaderRootChunk};
use hdf5_pure_format::MessageType;
use rstest::rstest;
use test_util::bytes;
use test_util::checksum;
use test_util::group_info::GroupInfo;
use test_util::link_info::{self, CreationIndex};
use test_util::object_header::v2::{self, HeaderFlags};
use test_util::object_header::{Message, MessageType as FixtureType};
use test_util_hdf5::__private::c_object;
use test_util_hdf5::native::file;

#[rstest]
#[case::without_flags(HeaderFlags::default(), &[0x0C, 0xFF, 0xFF])]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER, &[0x01, 0x00, 0x00, 0x00, 0xA5])]
fn libhdf5_and_hdf5_pure_read_a_version_2_chunk_ending_in_a_nonzero_gap(
    #[case] layout: HeaderFlags,
    #[case] gap: &[u8],
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("gap.h5");
    let native = file::libhdf5_create_v18(&path);
    native.create_group("g").unwrap();
    native.close().unwrap();
    let native = file::libhdf5_open(&path);
    let at = usize::try_from(c_object::header_address(&native, "g")).unwrap();
    native.close().unwrap();
    let mut image = std::fs::read(&path).unwrap();
    let header = gap_header(&image, at, layout, gap);
    bytes::set_slice_at(&mut image, at, &header);
    std::fs::write(&path, &image).unwrap();

    let native = file::libhdf5_open(&path);
    let group = native.group("g").unwrap();
    assert_eq!(group.comment().as_deref(), Some(COMMENT));
    assert_eq!(group.len(), 0);
    drop(group);
    native.close().unwrap();

    let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&image[at..]).unwrap();
    assert_eq!(consumed, header.len());
    let entries = root
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let types = entries
        .iter()
        .filter_map(|entry| entry.record().map(|record| record.msg_type()))
        .collect::<Vec<_>>();
    assert_eq!(
        types,
        [
            MessageType::LINK_INFO,
            MessageType::GROUP_INFO,
            MessageType::from_u16(FixtureType::OBJECT_COMMENT.0)
        ]
    );
    let Some(MessageRecordEntry::Gap(retained)) = entries.last() else {
        panic!("expected the chunk to end in a gap, got {entries:?}");
    };
    let checksum_at = header.len() - checksum::CHECKSUM;
    assert_eq!(retained.range(), checksum_at - gap.len()..checksum_at);
    assert_eq!(retained.bytes(), gap);
}

/// Builds a header to replace the group header at `at` in `image`, with the same chunk size,
/// whose records end in `gap`.
///
/// The header keeps the native flags except creation-order tracking, which `layout` sets, and
/// pads the comment to fill the chunk.
fn gap_header(image: &[u8], at: usize, layout: HeaderFlags, gap: &[u8]) -> Vec<u8> {
    let native_flags = HeaderFlags(bytes::u8_at(image, at + v2::SIGNATURE.len() + 1));
    let flags = HeaderFlags(
        native_flags.0 & !HeaderFlags::TRACKS_CREATION_ORDER.0
            | layout.0 & HeaderFlags::TRACKS_CREATION_ORDER.0,
    );
    let width = native_flags.chunk_size_width();
    let records_at = v2::first_record_at(image, at);
    let chunk_size = usize::try_from(bytes::uint_at(image, records_at - width, width)).unwrap();
    let link_info = link_info::Body::new(
        link_info::Width::Eight,
        None,
        None,
        None,
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let group_info = GroupInfo {
        phase_change: None,
        estimates: None,
    }
    .build();
    let mut messages = vec![
        Message::new(FixtureType::LINK_INFO, &link_info),
        Message::new(FixtureType::GROUP_INFO, &group_info),
        Message::new(FixtureType::OBJECT_COMMENT, &[]),
    ];
    let used = v2::message_records(&messages, flags).len() + gap.len();
    let mut comment = COMMENT.as_bytes().to_vec();
    comment.resize(chunk_size - used, 0);
    messages[2].data = comment;
    let header = v2::Header::new()
        .flags(flags)
        .messages(messages)
        .build_with_record_tail(gap);
    assert_eq!(
        header.len(),
        records_at - at + chunk_size + checksum::CHECKSUM
    );
    header
}

const COMMENT: &str = "gap";
