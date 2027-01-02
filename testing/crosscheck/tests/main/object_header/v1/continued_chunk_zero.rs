#![cfg(feature = "libhdf5")]

use std::fs;

use hdf5_pure::{AttrValue, File};
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{
    CharacterSet, Dataspace, Datatype, FillTime, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::write::{self, HeaderMessageV1};
use hdf5_pure_format::__private::{
    AttributeMessage, DatatypeLocation, DecodeFrame as _, Encode as _, FormatWidths, GroupInfo,
    LayoutVersion, LinkInfoMessage, MessageFlags, ObjectHeaderContinuation,
    ObjectHeaderV1ContinuationChunk, ObjectHeaderV1ContinuedChunkZero,
    ObjectHeaderV1ReferenceCountPatch, ObjectHeaderV1RootBlock, ObjectHeaderV1RootChunk,
};
use rstest::rstest;
use test_util::superblock::v0::Superblock;
use test_util::widths::Widths;

#[rstest]
#[case::widths_2_2(2, 2)]
#[case::widths_2_4(2, 4)]
#[case::widths_2_8(2, 8)]
#[case::widths_4_2(4, 2)]
#[case::widths_4_4(4, 4)]
#[case::widths_4_8(4, 8)]
#[case::widths_8_2(8, 2)]
#[case::widths_8_4(8, 4)]
#[case::widths_8_8(8, 8)]
fn libhdf5_reads_and_edits_v1_continued_chunk_zero_group_and_dataset_across_all_widths(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[values(0, 8, 16)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let image = build_v1_continued_chunk_zero_file(widths, slack, DatasetRootKind::ContinuedOnly);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("v1_continued_chunk_zero_only.h5");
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
fn libhdf5_reads_and_edits_v1_continued_chunk_zero_with_retained_dataspace(
    #[values(0, 8, 24)] slack: usize,
) {
    let widths = FormatWidths::EIGHT;
    let image =
        build_v1_continued_chunk_zero_file(widths, slack, DatasetRootKind::ContinuedWithDataspace);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("v1_chunk_zero_dataspace.h5");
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

#[derive(Clone, Copy, Debug)]
enum SwitchCase {
    ContinuationOnly,
    MessageCountUpdated,
    FirstSplitFromRootBlock,
}

#[rstest]
#[case::continuation_only(SwitchCase::ContinuationOnly)]
#[case::message_count_updated(SwitchCase::MessageCountUpdated)]
#[case::first_split_from_root_block(SwitchCase::FirstSplitFromRootBlock)]
fn libhdf5_reads_and_edits_v1_continued_chunk_zero_after_targeted_switch_range_patch(
    #[case] case: SwitchCase,
) {
    let widths = FormatWidths::EIGHT;
    let initial_kind = match case {
        SwitchCase::ContinuationOnly | SwitchCase::MessageCountUpdated => {
            DatasetRootKind::ContinuedOnly
        }
        SwitchCase::FirstSplitFromRootBlock => DatasetRootKind::SingleBlock,
    };
    let mut image = build_v1_continued_chunk_zero_file(widths, 16, initial_kind);

    let (retained, new_continuation_records) = match case {
        SwitchCase::ContinuationOnly => (
            Vec::new(),
            dataset_records(widths, image.dataset_raw_addr, &[("switched", 777)], true),
        ),
        SwitchCase::MessageCountUpdated => (
            Vec::new(),
            dataset_records(
                widths,
                image.dataset_raw_addr,
                &[("switched", 777), ("extra", 778)],
                true,
            ),
        ),
        SwitchCase::FirstSplitFromRootBlock => (
            dataspace_record(widths),
            dataset_records(
                widths,
                image.dataset_raw_addr,
                &[("switched", 777), ("extra", 778)],
                false,
            ),
        ),
    };
    let new_continuation_chunk =
        ObjectHeaderV1ContinuationChunk::new(widths, &new_continuation_records).unwrap();
    let new_continuation_bytes = new_continuation_chunk.to_bytes().unwrap();
    let new_continuation_addr = u64::try_from(image.bytes.len()).unwrap();
    image.bytes.extend_from_slice(&new_continuation_bytes);

    let dataset_addr = usize::try_from(image.dataset_root_addr).unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(
        &image.bytes[dataset_addr..dataset_addr + image.dataset_root_len],
        (),
    )
    .unwrap();
    let continuation = ObjectHeaderContinuation::new(
        RelativeAddress::new(new_continuation_addr),
        u64::try_from(new_continuation_bytes.len()).unwrap(),
        widths,
    )
    .unwrap();
    let updated_chunk_zero = match case {
        SwitchCase::FirstSplitFromRootBlock => ObjectHeaderV1ContinuedChunkZero::with_minimum_len(
            1,
            widths,
            &retained,
            continuation,
            new_continuation_chunk.message_count(),
        )
        .unwrap(),
        SwitchCase::ContinuationOnly | SwitchCase::MessageCountUpdated => {
            ObjectHeaderV1ContinuedChunkZero::new(
                1,
                widths,
                u64::try_from(image.dataset_root_len).unwrap(),
                &retained,
                continuation,
                new_continuation_chunk.message_count(),
            )
            .unwrap()
        }
    };

    let mut updated_chunk_zero_bytes = vec![0u8; updated_chunk_zero.encoded_len()];
    let switch = updated_chunk_zero
        .encode_switch_into(previous, &mut updated_chunk_zero_bytes)
        .unwrap();
    match case {
        SwitchCase::ContinuationOnly => {
            let body_range = updated_chunk_zero.continuation_body_range();
            assert!(switch.start >= body_range.start);
            assert!(switch.end <= body_range.end);
        }
        SwitchCase::MessageCountUpdated => {
            assert_eq!(switch.start, 2);
            assert!(switch.end <= updated_chunk_zero.continuation_body_range().end);
        }
        SwitchCase::FirstSplitFromRootBlock => {
            assert!(!switch.is_empty());
        }
    }
    image.bytes[dataset_addr + switch.start..dataset_addr + switch.end]
        .copy_from_slice(&updated_chunk_zero_bytes[switch]);

    let eof = u64::try_from(image.bytes.len()).unwrap();
    let superblock = Superblock::new(Widths::EIGHT)
        .root_group(0, image.root_chunk_zero_addr)
        .eof_address(eof)
        .build();
    image.bytes[..superblock.len()].copy_from_slice(&superblock);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("v1_chunk_zero_switched.h5");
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
    if !matches!(case, SwitchCase::ContinuationOnly) {
        assert_eq!(
            native_dataset
                .attr("extra")
                .unwrap()
                .read_scalar::<u32>()
                .unwrap(),
            778
        );
    }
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

#[test]
fn libhdf5_reads_and_edits_v1_option_a_rewrite_and_reference_count_patch() {
    let widths = FormatWidths::EIGHT;
    let mut image = build_v1_continued_chunk_zero_file(widths, 128, DatasetRootKind::SingleBlock);

    let dataset_addr = usize::try_from(image.dataset_root_addr).unwrap();
    let dataset_len = u64::try_from(image.dataset_root_len).unwrap();
    let previous = ObjectHeaderV1RootChunk::decode_frame(
        &image.bytes[dataset_addr..dataset_addr + image.dataset_root_len],
        (),
    )
    .unwrap();
    let updated_records = dataset_records(
        widths,
        image.dataset_raw_addr,
        &[("dataset_initial", 33), ("option_a", 55)],
        true,
    );
    let rewritten = ObjectHeaderV1RootBlock::new(1, dataset_len, &updated_records).unwrap();
    let mut rewritten_bytes = vec![0u8; rewritten.encoded_len()];
    let diff = rewritten
        .encode_switch_into(previous, &mut rewritten_bytes)
        .unwrap();
    assert!(!diff.is_empty());
    image.bytes[dataset_addr + diff.start..dataset_addr + diff.end]
        .copy_from_slice(&rewritten_bytes[diff]);

    let patch = ObjectHeaderV1ReferenceCountPatch::for_chunk(
        FileRange::new(PhysicalAddress::new(image.dataset_root_addr), dataset_len).unwrap(),
        2,
    )
    .unwrap();
    let patch_start = usize::try_from(patch.range().start().get()).unwrap();
    let patch_end = patch_start + patch.bytes().len();
    image.bytes[patch_start..patch_end].copy_from_slice(patch.bytes());

    let updated_root_records = group_records(
        widths,
        &[
            ("sub", RelativeAddress::new(image.sub_chunk_zero_addr)),
            ("data", RelativeAddress::new(image.dataset_root_addr)),
            ("data_alias", RelativeAddress::new(image.dataset_root_addr)),
        ],
        "root_initial",
        11,
    );
    let updated_root_continuation =
        ObjectHeaderV1ContinuationChunk::new(widths, &updated_root_records).unwrap();
    let updated_root_continuation_bytes = updated_root_continuation.to_bytes().unwrap();
    let updated_root_continuation_addr = u64::try_from(image.bytes.len()).unwrap();
    image
        .bytes
        .extend_from_slice(&updated_root_continuation_bytes);

    let root_addr = usize::try_from(image.root_chunk_zero_addr).unwrap();
    let previous_root = ObjectHeaderV1RootChunk::decode_frame(
        &image.bytes[root_addr..root_addr + image.root_chunk_zero_len],
        (),
    )
    .unwrap();
    let updated_root_chunk_zero = ObjectHeaderV1ContinuedChunkZero::new(
        1,
        widths,
        u64::try_from(image.root_chunk_zero_len).unwrap(),
        &[],
        ObjectHeaderContinuation::new(
            RelativeAddress::new(updated_root_continuation_addr),
            u64::try_from(updated_root_continuation_bytes.len()).unwrap(),
            widths,
        )
        .unwrap(),
        updated_root_continuation.message_count(),
    )
    .unwrap();
    let mut root_buf = vec![0u8; updated_root_chunk_zero.encoded_len()];
    let root_switch = updated_root_chunk_zero
        .encode_switch_into(previous_root, &mut root_buf)
        .unwrap();
    image.bytes[root_addr + root_switch.start..root_addr + root_switch.end]
        .copy_from_slice(&root_buf[root_switch]);

    let eof = u64::try_from(image.bytes.len()).unwrap();
    let superblock = Superblock::new(Widths::EIGHT)
        .root_group(0, image.root_chunk_zero_addr)
        .eof_address(eof)
        .build();
    image.bytes[..superblock.len()].copy_from_slice(&superblock);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("v1_option_a_refcount.h5");
    fs::write(&path, &image.bytes).unwrap();

    let native = libhdf5::File::open_rw(&path).unwrap();
    let native_alias = native.dataset("data_alias").unwrap();
    assert_eq!(native_alias.loc_info().unwrap().num_links, 2);
    assert_eq!(native_alias.read_raw::<u32>().unwrap(), DATASET_VALUES);
    assert_eq!(
        native_alias
            .attr("option_a")
            .unwrap()
            .read_scalar::<u32>()
            .unwrap(),
        55
    );
    native_alias
        .new_attr::<u32>()
        .shape(())
        .create("from_alias")
        .unwrap()
        .write_scalar(&66_u32)
        .unwrap();
    drop(native_alias);
    native.flush().unwrap();
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    for name in ["data", "data_alias"] {
        let dataset = pure.dataset(name).unwrap();
        assert_eq!(dataset.read::<u32>().unwrap(), DATASET_VALUES);
        assert_eq!(
            test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap()).get("dataset_initial"),
            Some(&AttrValue::U32(33))
        );
        assert_eq!(
            test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap()).get("option_a"),
            Some(&AttrValue::U32(55))
        );
        assert_eq!(
            test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap()).get("from_alias"),
            Some(&AttrValue::U32(66))
        );
    }
    pure.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum DatasetRootKind {
    ContinuedOnly,
    ContinuedWithDataspace,
    SingleBlock,
}

struct V1ContinuedChunkZeroFixtureImage {
    bytes: Vec<u8>,
    root_chunk_zero_addr: u64,
    root_chunk_zero_len: usize,
    sub_chunk_zero_addr: u64,
    dataset_root_addr: u64,
    dataset_root_len: usize,
    dataset_raw_addr: RelativeAddress,
}

fn build_v1_continued_chunk_zero_file(
    widths: FormatWidths,
    slack: usize,
    dataset_kind: DatasetRootKind,
) -> V1ContinuedChunkZeroFixtureImage {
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

    let sub_continuation = group_records(widths, &[], "group_initial", 22);
    let sub_continuation_chunk =
        ObjectHeaderV1ContinuationChunk::new(widths, &sub_continuation).unwrap();
    let sub_continuation_bytes = sub_continuation_chunk.to_bytes().unwrap();
    let sub_continuation_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(sub_continuation_bytes.len()).unwrap();

    let sub_chunk_zero_len = u64::try_from(
        ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0).unwrap() + slack,
    )
    .unwrap();
    let sub_chunk_zero_bytes = ObjectHeaderV1ContinuedChunkZero::new(
        1,
        widths,
        sub_chunk_zero_len,
        &[],
        ObjectHeaderContinuation::new(
            sub_continuation_addr,
            u64::try_from(sub_continuation_bytes.len()).unwrap(),
            widths,
        )
        .unwrap(),
        sub_continuation_chunk.message_count(),
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let sub_chunk_zero_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(sub_chunk_zero_bytes.len()).unwrap();

    let (dataset_continuation_bytes, dataset_root_bytes) = match dataset_kind {
        DatasetRootKind::SingleBlock => {
            let records =
                dataset_records(widths, dataset_raw_addr, &[("dataset_initial", 33)], true);
            let min_root = ObjectHeaderV1RootBlock::with_minimum_len(1, &records).unwrap();
            let block_len = u64::try_from(min_root.encoded_len() + slack).unwrap();
            let root = ObjectHeaderV1RootBlock::new(1, block_len, &records)
                .unwrap()
                .to_bytes()
                .unwrap();
            (Vec::new(), root)
        }
        DatasetRootKind::ContinuedOnly | DatasetRootKind::ContinuedWithDataspace => {
            let keep_dataspace = matches!(dataset_kind, DatasetRootKind::ContinuedWithDataspace);
            let kept = if keep_dataspace {
                dataspace_record(widths)
            } else {
                Vec::new()
            };
            let continuation_messages = dataset_records(
                widths,
                dataset_raw_addr,
                &[("dataset_initial", 33)],
                !keep_dataspace,
            );
            let continuation_chunk =
                ObjectHeaderV1ContinuationChunk::new(widths, &continuation_messages).unwrap();
            let continuation_bytes = continuation_chunk.to_bytes().unwrap();
            let continuation_addr = RelativeAddress::new(cursor);
            let chunk_zero_len = u64::try_from(
                ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, kept.len()).unwrap()
                    + slack,
            )
            .unwrap();
            let chunk_zero_bytes = ObjectHeaderV1ContinuedChunkZero::new(
                1,
                widths,
                chunk_zero_len,
                &kept,
                ObjectHeaderContinuation::new(
                    continuation_addr,
                    u64::try_from(continuation_bytes.len()).unwrap(),
                    widths,
                )
                .unwrap(),
                continuation_chunk.message_count(),
            )
            .unwrap()
            .to_bytes()
            .unwrap();
            (continuation_bytes, chunk_zero_bytes)
        }
    };
    cursor += u64::try_from(dataset_continuation_bytes.len()).unwrap();
    let dataset_root_addr = RelativeAddress::new(cursor);
    let dataset_root_len = dataset_root_bytes.len();
    cursor += u64::try_from(dataset_root_len).unwrap();

    let root_continuation = group_records(
        widths,
        &[("sub", sub_chunk_zero_addr), ("data", dataset_root_addr)],
        "root_initial",
        11,
    );
    let root_continuation_chunk =
        ObjectHeaderV1ContinuationChunk::new(widths, &root_continuation).unwrap();
    let root_continuation_bytes = root_continuation_chunk.to_bytes().unwrap();
    let root_continuation_addr = RelativeAddress::new(cursor);
    cursor += u64::try_from(root_continuation_bytes.len()).unwrap();

    let root_chunk_zero_len = u64::try_from(
        ObjectHeaderV1ContinuedChunkZero::minimum_chunk_len(widths, 0).unwrap() + slack,
    )
    .unwrap();
    let root_chunk_zero_bytes = ObjectHeaderV1ContinuedChunkZero::new(
        1,
        widths,
        root_chunk_zero_len,
        &[],
        ObjectHeaderContinuation::new(
            root_continuation_addr,
            u64::try_from(root_continuation_bytes.len()).unwrap(),
            widths,
        )
        .unwrap(),
        root_continuation_chunk.message_count(),
    )
    .unwrap()
    .to_bytes()
    .unwrap();
    let root_chunk_zero_addr = RelativeAddress::new(cursor);
    let root_chunk_zero_len = root_chunk_zero_bytes.len();
    cursor += u64::try_from(root_chunk_zero_len).unwrap();

    let superblock = Superblock::new(raw_widths)
        .root_group(0, root_chunk_zero_addr.get())
        .eof_address(cursor)
        .build();
    let mut bytes = Vec::with_capacity(usize::try_from(cursor).unwrap());
    bytes.extend_from_slice(&superblock);
    bytes.extend_from_slice(&raw_data);
    bytes.extend_from_slice(&sub_continuation_bytes);
    bytes.extend_from_slice(&sub_chunk_zero_bytes);
    bytes.extend_from_slice(&dataset_continuation_bytes);
    bytes.extend_from_slice(&dataset_root_bytes);
    bytes.extend_from_slice(&root_continuation_bytes);
    bytes.extend_from_slice(&root_chunk_zero_bytes);
    assert_eq!(u64::try_from(bytes.len()).unwrap(), cursor);

    V1ContinuedChunkZeroFixtureImage {
        bytes,
        root_chunk_zero_addr: root_chunk_zero_addr.get(),
        root_chunk_zero_len,
        sub_chunk_zero_addr: sub_chunk_zero_addr.get(),
        dataset_root_addr: dataset_root_addr.get(),
        dataset_root_len,
        dataset_raw_addr,
    }
}

fn group_records(
    widths: FormatWidths,
    links: &[(&str, RelativeAddress)],
    attr_name: &str,
    attr_value: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    let link_info = LinkInfoMessage::compact(widths.offsets, None, false);
    HeaderMessageV1::new(MessageFlags::NONE, &link_info)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    HeaderMessageV1::new(MessageFlags::NONE, &GroupInfo::DEFAULT)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    for &(link_name, target) in links {
        let link = write::Link::hard(widths.offsets, link_name, target, None, CharacterSet::Ascii)
            .unwrap();
        HeaderMessageV1::new(MessageFlags::NONE, &link)
            .unwrap()
            .append_to(&mut out)
            .unwrap();
    }
    append_u32_attr(widths, attr_name, attr_value, &mut out);
    out
}

fn dataspace_record(widths: FormatWidths) -> Vec<u8> {
    let space =
        Dataspace::simple(vec![u64::try_from(DATASET_VALUES.len()).unwrap()], None).unwrap();
    let encoded = write::Dataspace::new(&space, widths.lengths).unwrap();
    HeaderMessageV1::new(MessageFlags::NONE, &encoded)
        .unwrap()
        .to_bytes()
        .unwrap()
}

fn dataset_records(
    widths: FormatWidths,
    raw_addr: RelativeAddress,
    attrs: &[(&str, u32)],
    include_dataspace: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    if include_dataspace {
        out.extend_from_slice(&dataspace_record(widths));
    }
    let datatype = Datatype::u32();
    let encoded_type = write::Datatype::new(&datatype, widths.offsets).unwrap();
    HeaderMessageV1::new(MessageFlags::CONSTANT, &encoded_type)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    let fill_value = write::FillValue::new(FillTime::IfSet, None).unwrap();
    HeaderMessageV1::new(MessageFlags::CONSTANT, &fill_value)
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
    HeaderMessageV1::new(MessageFlags::NONE, &data_layout)
        .unwrap()
        .append_to(&mut out)
        .unwrap();
    for &(attr_name, attr_value) in attrs {
        append_u32_attr(widths, attr_name, attr_value, &mut out);
    }
    out
}

fn append_u32_attr(widths: FormatWidths, attr_name: &str, attr_value: u32, out: &mut Vec<u8>) {
    let message = AttributeMessage {
        name: attr_name.into(),
        datatype: Datatype::u32(),
        dataspace: Dataspace::scalar(),
        raw_data: attr_value.to_le_bytes().to_vec(),
        datatype_location: DatatypeLocation::Inline,
    };
    let body = write::AttributeBody::new(&message, widths).unwrap();
    HeaderMessageV1::new(MessageFlags::NONE, &body)
        .unwrap()
        .append_to(out)
        .unwrap();
}

const DATASET_VALUES: [u32; 4] = [10, 20, 30, 40];
