//! Native read-write access to version 2 headers with owned padding.

#![cfg(feature = "libhdf5")]

use std::fs;

use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::{
    FormatWidths, MessageRecordLayout, ObjectHeaderAllocation, ObjectHeaderAllocationGeometry,
    ObjectHeaderPrefix, ParsedObjectHeaderPrefix,
};
use libhdf5::plist::group_create::AttrCreationOrder;
use rstest::rstest;
use test_util::object_header::v2::{self as header, HeaderFlags};
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;

#[rstest]
#[case::without_flags(HeaderFlags::default())]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER)]
fn owned_padding_survives_native_read_write_flush(
    #[case] flags: HeaderFlags,
    #[values(
        0, 1, 2, 3, 4, 5, 17, 65_539, 65_540, 65_541, 65_542, 65_543, 65_544, 65_545, 131_123,
        1_048_576
    )]
    extra: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("padded.h5");
    let mut link_info = vec![LINK_INFO_VERSION, NO_FLAGS];
    link_info.extend_from_slice(&u64::MAX.to_le_bytes());
    link_info.extend_from_slice(&u64::MAX.to_le_bytes());
    let records = header::message_records(
        &[
            Message::new(MessageType::GROUP_INFO, &GROUP_INFO_DEFAULT),
            Message::new(MessageType::LINK_INFO, &link_info),
        ],
        flags,
    );
    let original = header::Header::new()
        .flags(flags)
        .message(Message::new(MessageType::GROUP_INFO, &GROUP_INFO_DEFAULT))
        .message(Message::new(MessageType::LINK_INFO, &link_info))
        .build();
    let allocation = u64::try_from(original.len() + extra).unwrap();
    let plan = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(flags.0)),
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(ROOT_ADDRESS),
        allocation,
        &records,
    )
    .unwrap();
    let mut bytes = Superblock::new(Widths::EIGHT)
        .root_header_address(ROOT_ADDRESS)
        .eof_address(ROOT_ADDRESS + allocation)
        .build();
    bytes.resize(usize::try_from(ROOT_ADDRESS).unwrap(), 0);
    bytes.extend(plan.encode().unwrap());
    assert_eq!(
        u64::try_from(bytes.len()).unwrap(),
        ROOT_ADDRESS + allocation
    );
    fs::write(&path, bytes).unwrap();
    let native = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(native.member_names().unwrap(), Vec::<String>::new());
    assert_eq!(native.attr_names().unwrap(), Vec::<String>::new());
    native
        .new_attr::<u32>()
        .shape(())
        .create("audit_counter")
        .unwrap()
        .write_scalar(&7)
        .unwrap();
    native.flush().unwrap();
    native.close().unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native
            .attr("audit_counter")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        7
    );
    native.close().unwrap();
    let pure = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.root().attrs().unwrap()).get("audit_counter"),
        Some(&AttrValue::U32(7))
    );
    assert_eq!(pure.root().groups().unwrap(), Vec::<String>::new());
    pure.close().unwrap();
}

const ROOT_ADDRESS: u64 = 128;
/// The version and flags of a Group Info message with default settings, defined in "The Group
/// Info Message" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_groupinfo
const GROUP_INFO_DEFAULT: [u8; 2] = [0, 0];

#[rstest]
#[case::automatic(NativeChunkGeometry::Automatic)]
#[case::page_chunks(NativeChunkGeometry::Pages)]
#[case::short_gaps(NativeChunkGeometry::ShortGaps)]
#[case::separated(NativeChunkGeometry::Separated)]
#[case::backward(NativeChunkGeometry::Backward)]
fn a_native_header_preserves_its_records_in_a_bounded_allocation(
    #[case] chunks: NativeChunkGeometry,
    #[values(false, true)] tracked: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("native.h5");
    let output = directory.path().join("padded.h5");
    let native = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_latest())
        .with_fcpl(|properties| {
            if tracked {
                properties.attr_creation_order(AttrCreationOrder::Indexed)
            } else {
                properties
            }
        })
        .create(&source)
        .unwrap();
    native
        .new_attr::<u32>()
        .shape(())
        .create("source_counter")
        .unwrap()
        .write_scalar(&11)
        .unwrap();
    native.close().unwrap();
    let pure = File::open(&source).unwrap();
    let root = usize::try_from(pure.superblock().root_group_address().get()).unwrap();
    let widths = FormatWidths {
        offsets: pure.superblock().offset_size(),
        lengths: pure.superblock().length_size(),
    };
    pure.close().unwrap();
    let source_bytes = fs::read(&source).unwrap();
    let parsed = ParsedObjectHeaderPrefix::parse_prefix(&source_bytes[root..]).unwrap();
    assert_eq!(
        parsed.prefix().layout.prefix_len(),
        if tracked { 6 } else { 4 }
    );
    let messages = &source_bytes[root + parsed.consumed()
        ..root + parsed.consumed() + usize::try_from(parsed.chunk0_size()).unwrap()];
    let geometry = ObjectHeaderAllocationGeometry::new(parsed.prefix(), widths, messages).unwrap();
    let lengths = match chunks {
        NativeChunkGeometry::Automatic => Vec::new(),
        NativeChunkGeometry::Pages => vec![3_968, 4_096, 4_096, 128],
        NativeChunkGeometry::ShortGaps
        | NativeChunkGeometry::Separated
        | NativeChunkGeometry::Backward => vec![
            geometry.root_chunk_lengths(true).next().unwrap().start() + 1,
            geometry.continuation_chunk_lengths(true).start() + 1,
            *geometry.continuation_chunk_lengths(false).start(),
        ],
    };
    let allocation = if lengths.is_empty() {
        131_123
    } else {
        lengths.iter().sum()
    };
    let addresses = match chunks {
        NativeChunkGeometry::Separated => [ROOT_ADDRESS, 4_096, 8_192],
        NativeChunkGeometry::Backward => [ROOT_ADDRESS, 8_192, 4_096],
        NativeChunkGeometry::Automatic
        | NativeChunkGeometry::Pages
        | NativeChunkGeometry::ShortGaps => [0; 3],
    };
    let plan = if matches!(
        chunks,
        NativeChunkGeometry::Separated | NativeChunkGeometry::Backward
    ) {
        geometry.into_placed_allocation(addresses.into_iter().zip(lengths.iter().copied()).map(
            |(address, length)| AddressRange::new(RelativeAddress::new(address), length).unwrap(),
        ))
    } else if lengths.is_empty() {
        geometry.into_allocation(RelativeAddress::new(ROOT_ADDRESS), allocation)
    } else {
        geometry.into_chunked_allocation(RelativeAddress::new(ROOT_ADDRESS), allocation, &lengths)
    }
    .unwrap();
    if matches!(chunks, NativeChunkGeometry::Pages) {
        assert!(plan.chunks().all(|(address, len)| {
            if len >= 4_096 {
                address.get() % 4_096 == 0
            } else {
                address.get() / 4_096 == (address.get() + len - 1) / 4_096
            }
        }));
    }
    let end = plan
        .chunks()
        .map(|(address, len)| address.get() + len)
        .max()
        .unwrap();
    let mut bytes = Superblock::new(Widths::EIGHT)
        .root_header_address(ROOT_ADDRESS)
        .eof_address(end)
        .build();
    bytes.resize(usize::try_from(end).unwrap(), 0);
    for (address, chunk) in plan.encode_chunks() {
        let start = usize::try_from(address.get()).unwrap();
        bytes[start..start + chunk.len()].copy_from_slice(&chunk);
    }
    fs::write(&output, bytes).unwrap();
    let native = libhdf5::File::open_rw(&output).unwrap();
    assert_eq!(
        native
            .attr("source_counter")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        11
    );
    native
        .new_attr::<u32>()
        .shape(())
        .create("audit_counter")
        .unwrap()
        .write_scalar(&7)
        .unwrap();
    native.flush().unwrap();
    native.close().unwrap();
    let pure = File::open(&output).unwrap();
    let attrs = test_util_hdf5::attr::attrs_map(pure.root().attrs().unwrap());
    assert_eq!(attrs.len(), 2);
    assert_eq!(attrs.get("source_counter"), Some(&AttrValue::U32(11)));
    assert_eq!(attrs.get("audit_counter"), Some(&AttrValue::U32(7)));
    pure.close().unwrap();
}

/// Version 0 of Link Info messages, defined in "The Link Info Message" of the
/// [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
const LINK_INFO_VERSION: u8 = 0;
const NO_FLAGS: u8 = 0;

#[rstest]
#[case::without_flags_empty(HeaderFlags::default(), &[])]
#[case::without_flags_nil_only(HeaderFlags::default(), &[17, 1])]
#[case::tracked_empty(HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER, &[])]
#[case::tracked_nil_only(HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER, &[17, 1])]
fn empty_extension_chunks_survive_native_read_write_flush(
    #[case] flags: HeaderFlags,
    #[case] nil_bodies: &[usize],
    #[values(11, 12, 14, 17)] capacity: u64,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("empty-extension.h5");
    let native = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_latest())
        .create(&path)
        .unwrap();
    native
        .new_attr::<u32>()
        .shape(())
        .create("audit_counter")
        .unwrap()
        .write_scalar(&7)
        .unwrap();
    native.close().unwrap();
    let pure = File::open(&path).unwrap();
    let root = pure.superblock().root_group_address().get();
    let widths = FormatWidths {
        offsets: pure.superblock().offset_size(),
        lengths: pure.superblock().length_size(),
    };
    assert_eq!(pure.superblock().base_address().get(), 0);
    pure.close().unwrap();
    let mut bytes = fs::read(&path).unwrap();
    let address = u64::try_from(bytes.len()).unwrap();
    let records = header::message_records(
        &nil_bodies
            .iter()
            .map(|&len| Message::nil(len))
            .collect::<Vec<_>>(),
        flags,
    );
    let plan = ObjectHeaderAllocation::new(
        ObjectHeaderPrefix::with_layout(MessageRecordLayout::from_header_flags(flags.0)),
        widths,
        RelativeAddress::new(address),
        capacity,
        &records,
    )
    .unwrap();
    bytes.extend(plan.encode().unwrap());
    let superblock = Superblock::new(Widths::new(
        usize::from(widths.offsets.get()),
        usize::from(widths.lengths.get()),
    ))
    .root_header_address(root)
    .extension_address(address)
    .eof_address(address + capacity)
    .build();
    bytes[..superblock.len()].copy_from_slice(&superblock);
    fs::write(&path, bytes).unwrap();
    let native = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(
        native
            .attr("audit_counter")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        7
    );
    native
        .attr("audit_counter")
        .unwrap()
        .write_scalar(&8_u32)
        .unwrap();
    native.flush().unwrap();
    native.close().unwrap();
    let pure = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.root().attrs().unwrap()).get("audit_counter"),
        Some(&AttrValue::U32(8))
    );
    pure.close().unwrap();
}

#[derive(Clone, Copy)]
enum NativeChunkGeometry {
    Automatic,
    Backward,
    Pages,
    Separated,
    ShortGaps,
}
