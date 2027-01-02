#![cfg(feature = "libhdf5")]

use std::fs;

use hdf5_pure::{AttrValue, File};
use hdf5_pure_core::{CharacterSet, Dataspace, Datatype, FillTime, RelativeAddress};
use hdf5_pure_format::__private::write::{self, HeaderMessage};
use hdf5_pure_format::__private::{
    AttributeMessage, DatatypeLocation, Encode as _, FormatWidths, GroupInfo, LayoutVersion,
    LinkInfoMessage, MessageFlags, MessageRecordLayout, ObjectHeaderContinuation,
    ObjectHeaderContinuationChunk, ObjectHeaderContinuedChunkZero, ObjectHeaderPrefix,
    ObjectHeaderRootChunk, ObjectTimes,
};
use rstest::rstest;
use test_util::object_header::v2::HeaderFlags;
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;

#[rstest]
#[case::widths_2(2, 2)]
#[case::widths_4(4, 4)]
#[case::widths_8(8, 8)]
#[case::mixed_4_8(4, 8)]
fn libhdf5_reads_and_edits_continued_chunk_zero_group_and_dataset_across_widths_and_times(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[values(None, Some(INITIAL_TIMES))] times: Option<ObjectTimes>,
    #[values(0, 2, 16)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        times,
        attribute_phase_change: None,
    };
    let image = build_continued_chunk_zero_file(widths, prefix, slack, false);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("continued_chunk_zero_only.h5");
    fs::write(&path, &image.bytes).unwrap();

    let pure = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.root().attrs().unwrap()).get("root_initial"),
        Some(&AttrValue::U32(11))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.group("sub").unwrap().attrs().unwrap())
            .get("group_initial"),
        Some(&AttrValue::U32(22))
    );
    let pure_dataset = pure.dataset("data").unwrap();
    assert_eq!(pure_dataset.read::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("dataset_initial"),
        Some(&AttrValue::U32(33))
    );
    drop(pure_dataset);
    pure.close().unwrap();

    let native = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(
        native
            .attr("root_initial")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        11
    );
    native
        .new_attr::<u32>()
        .shape(())
        .create("root_added")
        .unwrap()
        .write_scalar(&101_u32)
        .unwrap();

    let native_group = native.group("sub").unwrap();
    assert_eq!(
        native_group
            .attr("group_initial")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        22
    );
    native_group
        .new_attr::<u32>()
        .shape(())
        .create("group_added")
        .unwrap()
        .write_scalar(&202_u32)
        .unwrap();
    drop(native_group);

    let native_dataset = native.dataset("data").unwrap();
    assert_eq!(native_dataset.read_raw::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        native_dataset
            .attr("dataset_initial")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        33
    );
    native_dataset
        .new_attr::<u32>()
        .shape(())
        .create("dataset_added")
        .unwrap()
        .write_scalar(&303_u32)
        .unwrap();
    drop(native_dataset);
    native.flush().unwrap();
    native.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native
            .attr("root_added")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        101
    );
    assert_eq!(
        native
            .group("sub")
            .unwrap()
            .attr("group_added")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        202
    );
    let native_dataset = native.dataset("data").unwrap();
    assert_eq!(native_dataset.read_raw::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        native_dataset
            .attr("dataset_added")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        303
    );
    drop(native_dataset);
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.root().attrs().unwrap()).get("root_added"),
        Some(&AttrValue::U32(101))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.group("sub").unwrap().attrs().unwrap())
            .get("group_added"),
        Some(&AttrValue::U32(202))
    );
    let pure_dataset = pure.dataset("data").unwrap();
    assert_eq!(pure_dataset.read::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("dataset_initial"),
        Some(&AttrValue::U32(33))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("dataset_added"),
        Some(&AttrValue::U32(303))
    );
    drop(pure_dataset);
    pure.close().unwrap();
}

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED)]
#[case::tracked(TRACKED_LAYOUT)]
fn libhdf5_reads_and_edits_continued_chunk_zero_with_kept_dataspace_and_creation_order(
    #[case] layout: MessageRecordLayout,
    #[values(None, Some(INITIAL_TIMES))] times: Option<ObjectTimes>,
) {
    let widths = FormatWidths::EIGHT;
    let prefix = ObjectHeaderPrefix {
        layout,
        times,
        attribute_phase_change: None,
    };
    let image = build_continued_chunk_zero_file(widths, prefix, 12, true);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("chunk_zero_dataspace.h5");
    fs::write(&path, &image.bytes).unwrap();

    let native = libhdf5::File::open_rw(&path).unwrap();
    let native_dataset = native.dataset("data").unwrap();
    assert_eq!(native_dataset.read_raw::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        native_dataset
            .attr("dataset_initial")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        33
    );
    native_dataset
        .new_attr::<u32>()
        .shape(())
        .create("dataset_added")
        .unwrap()
        .write_scalar(&404_u32)
        .unwrap();
    drop(native_dataset);
    native.flush().unwrap();
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    let pure_dataset = pure.dataset("data").unwrap();
    assert_eq!(pure_dataset.read::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("dataset_initial"),
        Some(&AttrValue::U32(33))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("dataset_added"),
        Some(&AttrValue::U32(404))
    );
    drop(pure_dataset);
    pure.close().unwrap();
}

#[rstest]
#[case::continuation_only(false)]
#[case::with_updated_times(true)]
fn libhdf5_reads_and_edits_continued_chunk_zero_after_targeted_switch_range_patch(
    #[case] update_times: bool,
) {
    let widths = FormatWidths::EIGHT;
    let initial_prefix = ObjectHeaderPrefix {
        layout: MessageRecordLayout::CREATION_ORDER_UNTRACKED,
        times: update_times.then_some(INITIAL_TIMES),
        attribute_phase_change: None,
    };
    let mut image = build_continued_chunk_zero_file(widths, initial_prefix, 16, false);

    let new_continuation_records = dataset_records(
        initial_prefix.layout,
        widths,
        image.dataset_raw_addr,
        "switched",
        777,
        true,
    );
    let new_continuation = ObjectHeaderContinuationChunk::new(
        initial_prefix.layout,
        widths,
        &new_continuation_records,
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let new_continuation_addr = u64::try_from(image.bytes.len()).unwrap();
    image.bytes.extend_from_slice(&new_continuation);

    let dataset_addr = usize::try_from(image.dataset_chunk_zero_addr).unwrap();
    let (previous, previous_len) =
        ObjectHeaderRootChunk::parse_prefix(&image.bytes[dataset_addr..]).unwrap();
    let updated_prefix = ObjectHeaderPrefix {
        times: initial_prefix
            .times
            .map(|times| times.with_modification(999).with_change(999)),
        ..initial_prefix
    };
    let updated_chunk_zero = ObjectHeaderContinuedChunkZero::new(
        updated_prefix,
        widths,
        previous.prefix().size_width(),
        u64::try_from(previous_len).unwrap(),
        &[],
        ObjectHeaderContinuation::new(
            RelativeAddress::new(new_continuation_addr),
            u64::try_from(new_continuation.len()).unwrap(),
            widths,
        )
        .unwrap(),
    )
    .unwrap();
    let mut updated_chunk_zero_bytes = vec![0u8; updated_chunk_zero.encoded_len()];
    let switch = updated_chunk_zero
        .encode_switch_into(previous, &mut updated_chunk_zero_bytes)
        .unwrap();
    image.bytes[dataset_addr + switch.start..dataset_addr + switch.end]
        .copy_from_slice(&updated_chunk_zero_bytes[switch]);

    let eof = u64::try_from(image.bytes.len()).unwrap();
    let superblock = Superblock::new(Widths::EIGHT)
        .root_header_address(image.root_chunk_zero_addr)
        .eof_address(eof)
        .build();
    image.bytes[..superblock.len()].copy_from_slice(&superblock);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("chunk_zero_switched.h5");
    fs::write(&path, &image.bytes).unwrap();

    let native = libhdf5::File::open_rw(&path).unwrap();
    let native_dataset = native.dataset("data").unwrap();
    assert_eq!(native_dataset.read_raw::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        native_dataset
            .attr("switched")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        777
    );
    native_dataset
        .new_attr::<u32>()
        .shape(())
        .create("after_switch")
        .unwrap()
        .write_scalar(&888_u32)
        .unwrap();
    drop(native_dataset);
    native.flush().unwrap();
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    let pure_dataset = pure.dataset("data").unwrap();
    assert_eq!(pure_dataset.read::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("switched"),
        Some(&AttrValue::U32(777))
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure_dataset.attrs().unwrap()).get("after_switch"),
        Some(&AttrValue::U32(888))
    );
    drop(pure_dataset);
    pure.close().unwrap();
}

struct ContinuedChunkZeroFixtureImage {
    bytes: Vec<u8>,
    root_chunk_zero_addr: u64,
    dataset_chunk_zero_addr: u64,
    dataset_raw_addr: RelativeAddress,
}

fn build_continued_chunk_zero_file(
    widths: FormatWidths,
    prefix: ObjectHeaderPrefix,
    slack: usize,
    keep_dataspace_in_chunk_zero: bool,
) -> ContinuedChunkZeroFixtureImage {
    let layout = prefix.layout;
    let raw_widths = Widths::new(
        usize::from(widths.offsets.get()),
        usize::from(widths.lengths.get()),
    );
    let superblock_len = Superblock::new(raw_widths).build().len();
    let mut cursor = u64::try_from(superblock_len).unwrap();

    let raw_data = DATASET_VALUES
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let dataset_raw_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(raw_data.len()).unwrap();

    let sub_continuation = group_records(layout, widths, &[], "group_initial", 22);
    let sub_continuation_bytes =
        ObjectHeaderContinuationChunk::new(layout, widths, &sub_continuation)
            .unwrap()
            .to_bytes()
            .unwrap();
    let sub_continuation_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(sub_continuation_bytes.len()).unwrap();

    let sub_chunk_zero_len = u64::try_from(
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, 0).unwrap() + slack,
    )
    .unwrap();
    let sub_chunk_zero_bytes = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        sub_chunk_zero_len,
        &[],
        ObjectHeaderContinuation::new(
            sub_continuation_addr,
            u64::try_from(sub_continuation_bytes.len()).unwrap(),
            widths,
        )
        .unwrap(),
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let sub_chunk_zero_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(sub_chunk_zero_bytes.len()).unwrap();

    let kept_dataspace = if keep_dataspace_in_chunk_zero {
        dataspace_record(layout, widths)
    } else {
        Vec::new()
    };
    let dataset_continuation = dataset_records(
        layout,
        widths,
        dataset_raw_addr,
        "dataset_initial",
        33,
        !keep_dataspace_in_chunk_zero,
    );
    let dataset_continuation_bytes =
        ObjectHeaderContinuationChunk::new(layout, widths, &dataset_continuation)
            .unwrap()
            .to_bytes()
            .unwrap();
    let dataset_continuation_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(dataset_continuation_bytes.len()).unwrap();

    let dataset_chunk_zero_len = u64::try_from(
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, kept_dataspace.len())
            .unwrap()
            + slack,
    )
    .unwrap();
    let dataset_chunk_zero_bytes = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        dataset_chunk_zero_len,
        &kept_dataspace,
        ObjectHeaderContinuation::new(
            dataset_continuation_addr,
            u64::try_from(dataset_continuation_bytes.len()).unwrap(),
            widths,
        )
        .unwrap(),
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let dataset_chunk_zero_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(dataset_chunk_zero_bytes.len()).unwrap();

    let root_continuation = group_records(
        layout,
        widths,
        &[
            ("sub", sub_chunk_zero_addr),
            ("data", dataset_chunk_zero_addr),
        ],
        "root_initial",
        11,
    );
    let root_continuation_bytes =
        ObjectHeaderContinuationChunk::new(layout, widths, &root_continuation)
            .unwrap()
            .to_bytes()
            .unwrap();
    let root_continuation_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(root_continuation_bytes.len()).unwrap();

    let root_chunk_zero_len = u64::try_from(
        ObjectHeaderContinuedChunkZero::minimum_chunk_len(prefix, widths, 0).unwrap() + slack,
    )
    .unwrap();
    let root_chunk_zero_bytes = ObjectHeaderContinuedChunkZero::with_smallest_size_width(
        prefix,
        widths,
        root_chunk_zero_len,
        &[],
        ObjectHeaderContinuation::new(
            root_continuation_addr,
            u64::try_from(root_continuation_bytes.len()).unwrap(),
            widths,
        )
        .unwrap(),
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let root_chunk_zero_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(root_chunk_zero_bytes.len()).unwrap();

    let superblock = Superblock::new(raw_widths)
        .root_header_address(root_chunk_zero_addr.get())
        .eof_address(cursor)
        .build();
    let mut bytes = Vec::with_capacity(usize::try_from(cursor).unwrap());
    bytes.extend_from_slice(&superblock);
    bytes.extend_from_slice(&raw_data);
    bytes.extend_from_slice(&sub_continuation_bytes);
    bytes.extend_from_slice(&sub_chunk_zero_bytes);
    bytes.extend_from_slice(&dataset_continuation_bytes);
    bytes.extend_from_slice(&dataset_chunk_zero_bytes);
    bytes.extend_from_slice(&root_continuation_bytes);
    bytes.extend_from_slice(&root_chunk_zero_bytes);
    assert_eq!(u64::try_from(bytes.len()).unwrap(), cursor);

    ContinuedChunkZeroFixtureImage {
        bytes,
        root_chunk_zero_addr: root_chunk_zero_addr.get(),
        dataset_chunk_zero_addr: dataset_chunk_zero_addr.get(),
        dataset_raw_addr,
    }
}

fn group_records(
    layout: MessageRecordLayout,
    widths: FormatWidths,
    links: &[(&str, RelativeAddress)],
    attr_name: &str,
    attr_value: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    let link_info = LinkInfoMessage::compact(widths.offsets, None, false);
    HeaderMessage::new(layout, MessageFlags::NONE, 0, &link_info)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    HeaderMessage::new(layout, MessageFlags::NONE, 0, &GroupInfo::DEFAULT)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    for &(link_name, target) in links {
        let link = write::Link::hard(widths.offsets, link_name, target, None, CharacterSet::Ascii)
            .unwrap();
        HeaderMessage::new(layout, MessageFlags::NONE, 0, &link)
            .unwrap()
            .append_to(&mut out)
            .unwrap();
    }
    append_u32_attr(layout, widths, attr_name, attr_value, &mut out);
    out
}

fn dataspace_record(layout: MessageRecordLayout, widths: FormatWidths) -> Vec<u8> {
    let space =
        Dataspace::simple(vec![u64::try_from(DATASET_VALUES.len()).unwrap()], None).unwrap();
    let encoded = write::Dataspace::new(&space, widths.lengths).unwrap();
    HeaderMessage::new(layout, MessageFlags::NONE, 0, &encoded)
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn dataset_records(
    layout: MessageRecordLayout,
    widths: FormatWidths,
    raw_addr: RelativeAddress,
    attr_name: &str,
    attr_value: u32,
    include_dataspace: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    if include_dataspace {
        out.extend_from_slice(&dataspace_record(layout, widths));
    }
    let datatype = Datatype::u32();
    let encoded_type = write::Datatype::new(&datatype, widths.offsets).unwrap();
    HeaderMessage::new(layout, MessageFlags::CONSTANT, 0, &encoded_type)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    let fill_value = write::FillValue::new(FillTime::IfSet, None).unwrap();
    HeaderMessage::new(layout, MessageFlags::CONSTANT, 0, &fill_value)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    let data_layout = write::DataLayout::contiguous(
        LayoutVersion::Three,
        Some(raw_addr),
        u64::try_from(DATASET_VALUES.len() * size_of::<u32>()).unwrap(),
        widths,
    )
    .unwrap();
    HeaderMessage::new(layout, MessageFlags::NONE, 0, &data_layout)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    append_u32_attr(layout, widths, attr_name, attr_value, &mut out);
    out
}

fn append_u32_attr(
    layout: MessageRecordLayout,
    widths: FormatWidths,
    attr_name: &str,
    attr_value: u32,
    out: &mut Vec<u8>,
) {
    let message = AttributeMessage {
        name: attr_name.into(),
        datatype: Datatype::u32(),
        dataspace: Dataspace::scalar(),
        raw_data: attr_value.to_le_bytes().to_vec(),
        datatype_location: DatatypeLocation::Inline,
    };
    let body = write::AttributeBody::new(&message, widths).unwrap();
    HeaderMessage::new(layout, MessageFlags::NONE, 0, &body)
        .unwrap()
        .append_to(out)
        .unwrap();
}

const DATASET_VALUES: [u32; 4] = [10, 20, 30, 40];

const INITIAL_TIMES: ObjectTimes = ObjectTimes::at(1_700_000_000)
    .with_modification(1_700_000_100)
    .with_change(1_700_000_200);

const TRACKED_LAYOUT: MessageRecordLayout = MessageRecordLayout::from_header_flags(
    HeaderFlags::TRACKS_CREATION_ORDER.0 | HeaderFlags::INDEXES_CREATION_ORDER.0,
);
