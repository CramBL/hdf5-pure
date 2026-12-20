use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AttributePhaseChange;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::MessageRecordEntry;
use hdf5_pure_format::__private::MessageRecordLayout;
use hdf5_pure_format::__private::ObjectHeaderChunkFrame;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::ObjectTimes;
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageFlags as RecordFlags, MessageType as RecordType};
use test_util::widths::Widths;

use super::{
    BatchInPlaceOutcome, InPlaceDecline, InPlaceOutcome, InPlaceRewriteBatch, TimestampUpdate,
    V2HeaderBlock,
};
use crate::edit::object_header::{self, OhChunkKind, OhRegion};
use crate::error::Error;
use crate::error::FormatError;
use crate::source::BytesSource;

const SAMPLE_TIMES: ObjectTimes = ObjectTimes {
    access: 100,
    modification: 200,
    change: 300,
    birth: 400,
};

const SAMPLE_PHASE: AttributePhaseChange = AttributePhaseChange {
    max_compact: 12,
    min_dense: 5,
};

const TRACKED: MessageRecordLayout =
    MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0);

fn flags_for_layout(layout: MessageRecordLayout) -> HeaderFlags {
    if layout.tracks_creation_order() {
        HeaderFlags::TRACKS_CREATION_ORDER
    } else {
        HeaderFlags::default()
    }
}

fn build_header_image(
    base: u64,
    relative_addr: u64,
    header_bytes: &[u8],
    extra: &[(u64, &[u8])],
) -> (Vec<u8>, AddressMap, PhysicalAddress) {
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let root_phys = addresses
        .to_physical(RelativeAddress::new(relative_addr))
        .unwrap();
    let mut total_len = usize::try_from(root_phys.get()).unwrap() + header_bytes.len();
    for &(rel, bytes) in extra {
        let phys = addresses.to_physical(RelativeAddress::new(rel)).unwrap();
        total_len = total_len.max(usize::try_from(phys.get()).unwrap() + bytes.len());
    }
    let mut image = vec![0u8; total_len];
    let start = usize::try_from(root_phys.get()).unwrap();
    image[start..start + header_bytes.len()].copy_from_slice(header_bytes);
    for &(rel, bytes) in extra {
        let phys = usize::try_from(
            addresses
                .to_physical(RelativeAddress::new(rel))
                .unwrap()
                .get(),
        )
        .unwrap();
        image[phys..phys + bytes.len()].copy_from_slice(bytes);
    }
    (image, addresses, root_phys)
}

#[rstest]
#[case::untracked_zero_base(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 0, 64, 8, 8)]
#[case::tracked_zero_base(TRACKED, 0, 64, 8, 8)]
#[case::untracked_aligned_userblock(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 512, 64, 4, 4)]
#[case::untracked_unaligned_base(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 100, 412, 2, 2)]
#[case::mixed_widths_2_8(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 512, 32, 2, 8)]
#[case::mixed_widths_4_2(MessageRecordLayout::CREATION_ORDER_UNTRACKED, 0, 128, 4, 2)]
fn single_sector_root_block_rewrites_with_gap_nil_timestamps_and_widths(
    #[case] layout: MessageRecordLayout,
    #[case] base: u64,
    #[case] relative_addr: u64,
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[values(None, Some(SAMPLE_TIMES))] times: Option<ObjectTimes>,
    #[values(0, 1, 2, 3, 4, 5, 6, 15)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let flags = flags_for_layout(layout);
    let initial_body = vec![0x11; 8 + slack];
    let updated_body = vec![0x22; 8];
    let mut builder = independent::Header::new()
        .flags(flags)
        .message(
            Message::new(RecordType::DATATYPE, &initial_body)
                .with_flags(RecordFlags::CONSTANT)
                .with_creation_order(3),
        )
        .phase_change(SAMPLE_PHASE.max_compact, SAMPLE_PHASE.min_dense);
    if let Some(times) = times {
        builder = builder.timestamps(Timestamps {
            access: times.access,
            modification: times.modification,
            change: times.change,
            birth: times.birth,
        });
    }
    let header_bytes = builder.build();
    let (mut image, addresses, root_phys) =
        build_header_image(base, relative_addr, &header_bytes, &[]);

    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].kind(), OhChunkKind::Root);
    assert!(chunks[0].span.within_single_physical_sector());

    let mut block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert!(block.is_root());
    assert_eq!(block.kind(), OhChunkKind::Root);
    assert_eq!(block.widths(), widths);
    assert_eq!(block.continuation(), None);

    let mut updated = OhRegion::empty(widths, block.prefix());
    updated
        .push_raw_record(
            MessageType::DATATYPE,
            MessageFlags::CONSTANT,
            3,
            &updated_body,
        )
        .unwrap();
    block.replace_records(updated).unwrap();
    block
        .apply_timestamp_update(TimestampUpdate::Touch(999))
        .unwrap();

    let InPlaceOutcome::Encoded(write) = block.encode_in_place().unwrap() else {
        panic!("expected Option A encoding for single-sector root chunk");
    };
    assert_eq!(write.range(), chunks[0].span);
    assert!(write.range().within_single_physical_sector());
    assert_eq!(write.bytes().len(), header_bytes.len());

    let start = usize::try_from(write.range().start().get()).unwrap();
    image[start..start + write.bytes().len()].copy_from_slice(write.bytes());

    let (parsed, consumed) = ObjectHeaderRootChunk::parse_prefix(write.bytes()).unwrap();
    assert_eq!(consumed, header_bytes.len());
    assert_eq!(parsed.prefix().prefix().layout, layout);
    assert_eq!(
        parsed.prefix().prefix().attribute_phase_change,
        Some(SAMPLE_PHASE)
    );
    assert_eq!(
        parsed.prefix().prefix().times,
        times.map(|t| t.touched(999))
    );

    let entries = parsed
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let MessageRecordEntry::Record(datatype) = entries[0] else {
        panic!("expected datatype record, got {entries:?}");
    };
    assert_eq!(datatype.msg_type(), MessageType::DATATYPE);
    assert_eq!(datatype.flags(), MessageFlags::CONSTANT);
    assert_eq!(datatype.body(), updated_body.as_slice());
    if slack == 0 {
        assert_eq!(entries.len(), 1);
    } else if slack < layout.prefix_len() {
        assert_eq!(entries.len(), 2);
        let MessageRecordEntry::Gap(gap) = entries[1] else {
            panic!("expected {slack}-byte gap, got {entries:?}");
        };
        assert_eq!(gap.bytes(), vec![0u8; slack]);
    } else {
        assert_eq!(entries.len(), 2);
        let MessageRecordEntry::Record(nil) = entries[1] else {
            panic!("expected NIL record for {slack}-byte slack, got {entries:?}");
        };
        assert_eq!(nil.msg_type(), MessageType::NIL);
        assert_eq!(nil.body(), vec![0u8; slack - layout.prefix_len()]);
    }

    let reread =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(reread.len(), 1);
    assert_eq!(reread[0].span, chunks[0].span);
}

#[rstest]
#[case::preserve(TimestampUpdate::Preserve, SAMPLE_TIMES)]
#[case::touch(TimestampUpdate::Touch(777), SAMPLE_TIMES.touched(777))]
fn root_block_timestamp_update_preserves_or_touches_times(
    #[case] update: TimestampUpdate,
    #[case] expected: ObjectTimes,
) {
    let widths = FormatWidths::EIGHT;
    let header_bytes = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access,
            modification: SAMPLE_TIMES.modification,
            change: SAMPLE_TIMES.change,
            birth: SAMPLE_TIMES.birth,
        })
        .message(Message::new(RecordType::DATATYPE, &[1, 2, 3, 4]))
        .build();
    let (image, addresses, root_phys) = build_header_image(0, 64, &header_bytes, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();

    let mut block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    block.apply_timestamp_update(update).unwrap();
    let InPlaceOutcome::Encoded(write) = block.encode_in_place().unwrap() else {
        panic!("expected Option A encoding");
    };
    let (parsed, _) = ObjectHeaderRootChunk::parse_prefix(write.bytes()).unwrap();
    assert_eq!(parsed.prefix().prefix().times, Some(expected));
}

#[test]
fn root_block_current_time_updates_modification_and_change_without_altering_access_or_birth() {
    let widths = FormatWidths::EIGHT;
    let header_bytes = independent::Header::new()
        .timestamps(Timestamps {
            access: 11,
            modification: 12,
            change: 13,
            birth: 14,
        })
        .message(Message::new(RecordType::DATATYPE, &[1, 2, 3, 4]))
        .build();
    let (image, addresses, root_phys) = build_header_image(0, 64, &header_bytes, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();

    let mut block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    block
        .apply_timestamp_update(TimestampUpdate::CurrentTime)
        .unwrap();
    let InPlaceOutcome::Encoded(write) = block.encode_in_place().unwrap() else {
        panic!("expected Option A encoding");
    };
    let (parsed, _) = ObjectHeaderRootChunk::parse_prefix(write.bytes()).unwrap();
    let times = parsed.prefix().prefix().times.unwrap();
    assert_eq!((times.access, times.birth), (11, 14));
    assert!(times.modification >= 12);
    assert!(times.change >= 13);
}

#[rstest]
#[case::widths_2_2(2, 2, 0)]
#[case::widths_4_4(4, 4, 512)]
#[case::widths_8_8(8, 8, 100)]
fn single_sector_continued_root_and_ochk_blocks_preserve_continuation_links(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] base: u64,
    #[values(0, 2, 3, 4, 9)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let raw_widths = Widths::new(usize::from(offset_width), usize::from(length_width));

    let chunk2_rel = 1_536u64;
    let chunk2_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::FILL_VALUE, &[0x55, 0x66])],
        HeaderFlags::default(),
    );

    let chunk1_rel = 1_024u64;
    let chunk1_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::ATTRIBUTE, &vec![0x33; 10 + slack]),
            Message::continuation(chunk2_rel, chunk2_bytes.len() as u64, raw_widths),
        ],
        HeaderFlags::default(),
    );

    let root_rel = 512u64 - (base % 512);
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATASPACE, &vec![0x11; 8 + slack]))
        .message(Message::continuation(
            chunk1_rel,
            chunk1_bytes.len() as u64,
            raw_widths,
        ))
        .build();

    let (mut image, addresses, root_phys) = build_header_image(
        base,
        root_rel,
        &root_bytes,
        &[(chunk1_rel, &chunk1_bytes), (chunk2_rel, &chunk2_bytes)],
    );

    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].kind(), OhChunkKind::Root);
    assert_eq!(chunks[1].kind(), OhChunkKind::Continuation);
    assert_eq!(chunks[2].kind(), OhChunkKind::Continuation);

    let mut root_block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert_eq!(
        root_block.continuation(),
        Some(
            ObjectHeaderContinuation::new(
                RelativeAddress::new(chunk1_rel),
                chunk1_bytes.len() as u64,
                widths,
            )
            .unwrap()
        )
    );
    let mut new_root_records = OhRegion::empty(widths, root_block.prefix());
    new_root_records
        .push_raw_record(MessageType::DATASPACE, MessageFlags::NONE, 0, &[0x44; 8])
        .unwrap();
    root_block.replace_records(new_root_records).unwrap();
    let InPlaceOutcome::Encoded(root_write) = root_block.encode_in_place().unwrap() else {
        panic!("expected Option A encoding for continued root chunk");
    };
    assert_eq!(root_write.range(), chunks[0].span);

    let mut cont_block = V2HeaderBlock::from_chunk(&chunks[1], widths).unwrap();
    assert_eq!(cont_block.kind(), OhChunkKind::Continuation);
    assert_eq!(
        cont_block.continuation(),
        Some(
            ObjectHeaderContinuation::new(
                RelativeAddress::new(chunk2_rel),
                chunk2_bytes.len() as u64,
                widths,
            )
            .unwrap()
        )
    );
    let mut new_cont_records = OhRegion::empty(widths, cont_block.prefix());
    new_cont_records
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[0x77; 10])
        .unwrap();
    cont_block.replace_records(new_cont_records).unwrap();
    let InPlaceOutcome::Encoded(cont_write) = cont_block.encode_in_place().unwrap() else {
        panic!("expected Option A encoding for intermediate OCHK chunk");
    };
    assert_eq!(cont_write.range(), chunks[1].span);

    for write in [&root_write, &cont_write] {
        let start = usize::try_from(write.range().start().get()).unwrap();
        image[start..start + write.bytes().len()].copy_from_slice(write.bytes());
    }

    let reread =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(reread.len(), 3);
    let (r0_bytes, r0_start) = reread[0].message_region();
    let first_msg = reread[0]
        .layout()
        .next_message(r0_bytes, r0_start)
        .unwrap()
        .unwrap();
    assert_eq!(first_msg.msg_type(), MessageType::DATASPACE);
    assert_eq!(first_msg.body(), &[0x44; 8]);

    let frame1 = ObjectHeaderChunkFrame::parse_continuation(
        cont_write.bytes(),
        MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    )
    .unwrap();
    let types1: Vec<_> = frame1
        .records()
        .filter_map(|entry| entry.unwrap().record().map(|r| r.msg_type()))
        .collect();
    assert!(types1.contains(&MessageType::ATTRIBUTE));
    assert!(types1.contains(&MessageType::OBJECT_HEADER_CONTINUATION));
    assert_eq!(reread[2].span, chunks[2].span);
}

#[test]
fn batch_merges_multiple_edits_to_same_block_including_intermediate_overflow_into_one_write() {
    let widths = FormatWidths::EIGHT;
    let header_bytes = independent::Header::new()
        .timestamps(Timestamps {
            access: 10,
            modification: 20,
            change: 30,
            birth: 40,
        })
        .message(Message::new(RecordType::ATTRIBUTE, &[0xAA; 24]))
        .message(Message::new(RecordType::DATATYPE, &[0x11; 8]))
        .build();
    let (mut image, addresses, root_phys) = build_header_image(0, 64, &header_bytes, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let chunk = &chunks[0];

    let mut batch = InPlaceRewriteBatch::new();
    assert!(batch.is_empty());

    batch
        .edit_chunk(chunk, widths, |block| {
            block.records_mut().push_raw_record(
                MessageType::ATTRIBUTE,
                MessageFlags::NONE,
                0,
                &[0xBB; 16],
            )?;
            block.apply_timestamp_update(TimestampUpdate::Touch(500))?;
            Ok(())
        })
        .unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(
        batch.encode_all().unwrap(),
        BatchInPlaceOutcome::Declined {
            span: chunk.span,
            reason: InPlaceDecline::ExceedsBlockLength,
        }
    );

    batch
        .edit_chunk(chunk, widths, |block| {
            let mut filtered = OhRegion::empty(widths, block.prefix());
            let mut pos = 0;
            while let Some(record) = block.records().next_record(pos)? {
                let range = record.range();
                pos = range.end;
                if record.msg_type() == MessageType::ATTRIBUTE && record.body() == [0xAA; 24] {
                    continue;
                }
                filtered.push_bytes(&block.records()[range]);
            }
            block.replace_records(filtered)?;
            block.apply_timestamp_update(TimestampUpdate::Touch(600))?;
            Ok(())
        })
        .unwrap();
    assert_eq!(batch.len(), 1);

    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("merged edits should fit in exact block length");
    };
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].range(), chunk.span);

    let start = usize::try_from(writes[0].range().start().get()).unwrap();
    image[start..start + writes[0].bytes().len()].copy_from_slice(writes[0].bytes());
    let (parsed, _) = ObjectHeaderRootChunk::parse_prefix(writes[0].bytes()).unwrap();
    assert_eq!(
        parsed.prefix().prefix().times,
        Some(ObjectTimes {
            access: 10,
            modification: 600,
            change: 600,
            birth: 40,
        })
    );
    let non_nil: Vec<_> = parsed
        .frame()
        .records()
        .filter_map(|entry| entry.unwrap().record())
        .filter(|record| record.msg_type() != MessageType::NIL)
        .collect();
    assert_eq!(non_nil.len(), 2);
    assert_eq!(non_nil[0].msg_type(), MessageType::DATATYPE);
    assert_eq!(non_nil[1].msg_type(), MessageType::ATTRIBUTE);
    assert_eq!(non_nil[1].body(), &[0xBB; 16]);
}

#[test]
fn batch_merges_multiple_edits_to_same_ochk_block_and_orders_distinct_blocks() {
    let widths = FormatWidths::EIGHT;
    let raw_widths = Widths::EIGHT;
    let ochk_rel = 1_024u64;
    let ochk_bytes = independent::continuation_chunk(
        &[
            Message::new(RecordType::ATTRIBUTE, &[1; 8]),
            Message::nil(32),
        ],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[9; 8]))
        .message(Message::continuation(
            ochk_rel,
            ochk_bytes.len() as u64,
            raw_widths,
        ))
        .build();
    let (image, addresses, root_phys) =
        build_header_image(0, 64, &root_bytes, &[(ochk_rel, &ochk_bytes)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(chunks.len(), 2);

    let mut batch = InPlaceRewriteBatch::new();
    batch
        .edit_chunk(&chunks[1], widths, |block| {
            block.records_mut().push_raw_record(
                MessageType::ATTRIBUTE,
                MessageFlags::NONE,
                0,
                &[2; 6],
            )?;
            Ok(())
        })
        .unwrap();
    batch
        .edit_chunk(&chunks[0], widths, |block| {
            let mut replaced = OhRegion::empty(widths, block.prefix());
            replaced.push_raw_record(MessageType::DATATYPE, MessageFlags::NONE, 0, &[8; 8])?;
            block.replace_records(replaced)?;
            Ok(())
        })
        .unwrap();
    batch
        .edit_chunk(&chunks[1], widths, |block| {
            block.records_mut().push_raw_record(
                MessageType::ATTRIBUTE,
                MessageFlags::NONE,
                0,
                &[3; 6],
            )?;
            Ok(())
        })
        .unwrap();

    assert_eq!(batch.len(), 2);
    let BatchInPlaceOutcome::Encoded(writes) = batch.encode_all().unwrap() else {
        panic!("expected both blocks to encode in place");
    };
    assert_eq!(writes.len(), 2);
    assert_eq!(writes[0].range(), chunks[0].span);
    assert_eq!(writes[1].range(), chunks[1].span);

    let frame = ObjectHeaderChunkFrame::parse_continuation(
        writes[1].bytes(),
        MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    )
    .unwrap();
    let attr_bodies: Vec<_> = frame
        .records()
        .filter_map(|entry| entry.unwrap().record())
        .filter(|record| record.msg_type() == MessageType::ATTRIBUTE)
        .map(|record| record.body().to_vec())
        .collect();
    assert_eq!(attr_bodies, vec![vec![1; 8], vec![2; 6], vec![3; 6]]);
}

#[rstest]
#[case::root_straddles_at_zero_base(0, 496)]
#[case::root_straddles_due_to_nonzero_base(200, 300)]
fn straddling_root_block_is_declined_for_option_a(#[case] base: u64, #[case] relative_addr: u64) {
    let widths = FormatWidths::EIGHT;
    let header_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[0x11; 20]))
        .build();
    assert!(header_bytes.len() > 20);
    let (image, addresses, root_phys) = build_header_image(base, relative_addr, &header_bytes, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert!(!chunks[0].span.within_single_physical_sector());

    let block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert_eq!(
        block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::StraddlesPhysicalSector)
    );
}

#[rstest]
#[case::ochk_straddles_at_zero_base(0, 500)]
#[case::ochk_straddles_due_to_nonzero_base(200, 300)]
fn straddling_ochk_block_is_declined_for_option_a(#[case] base: u64, #[case] ochk_rel: u64) {
    let widths = FormatWidths::EIGHT;
    let ochk_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[0x44; 20])],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .message(Message::continuation(
            ochk_rel,
            ochk_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let (image, addresses, root_phys) =
        build_header_image(base, 64, &root_bytes, &[(ochk_rel, &ochk_bytes)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(chunks.len(), 2);
    assert!(!chunks[1].span.within_single_physical_sector());

    let block = V2HeaderBlock::from_chunk(&chunks[1], widths).unwrap();
    assert_eq!(
        block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::StraddlesPhysicalSector)
    );
}

#[test]
fn block_larger_than_one_sector_is_declined_for_option_a() {
    let widths = FormatWidths::EIGHT;
    let header_bytes = independent::Header::new()
        .flags(HeaderFlags(1))
        .message(Message::new(RecordType::ATTRIBUTE, &[0x55; 512]))
        .build();
    assert!(header_bytes.len() > 512);
    let (image, addresses, root_phys) = build_header_image(0, 0, &header_bytes, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert_eq!(
        block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::StraddlesPhysicalSector)
    );
}

#[test]
fn updated_messages_exceeding_block_length_are_declined_for_root_and_ochk() {
    let widths = FormatWidths::EIGHT;
    let ochk_rel = 1_024u64;
    let ochk_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[1; 8])],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[2; 8]))
        .message(Message::continuation(
            ochk_rel,
            ochk_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let (image, addresses, root_phys) =
        build_header_image(0, 64, &root_bytes, &[(ochk_rel, &ochk_bytes)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();

    let mut root_block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    root_block
        .records_mut()
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[3; 1])
        .unwrap();
    assert_eq!(
        root_block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::ExceedsBlockLength)
    );

    let mut ochk_block = V2HeaderBlock::from_chunk(&chunks[1], widths).unwrap();
    ochk_block
        .records_mut()
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[4; 1])
        .unwrap();
    assert_eq!(
        ochk_block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::ExceedsBlockLength)
    );
}

#[test]
fn empty_chunk_with_valid_or_unrepresentable_padding_is_classified_accurately() {
    let widths = FormatWidths::EIGHT;
    let empty_11 = independent::Header::new().build();
    assert_eq!(empty_11.len(), 11);
    let (image, addresses, root_phys) = build_header_image(0, 64, &empty_11, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    let InPlaceOutcome::Encoded(write) = block.encode_in_place().unwrap() else {
        panic!("11-byte empty header should encode in place");
    };
    assert_eq!(write.bytes().len(), 11);

    let gap_only_root =
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.encode_header(&[0x00, 0x00]);
    assert_eq!(gap_only_root.len(), 13);
    let (image, addresses, root_phys) = build_header_image(0, 64, &gap_only_root, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert_eq!(
        block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::UnrepresentablePadding)
    );

    let mut gap_only_ochk = b"OCHK\x00\x00".to_vec();
    test_util::checksum::append(&mut gap_only_ochk);
    assert_eq!(gap_only_ochk.len(), 10);
    let root_to_gap = independent::Header::new()
        .message(Message::continuation(
            1_024,
            gap_only_ochk.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let (image, addresses, root_phys) =
        build_header_image(0, 64, &root_to_gap, &[(1_024, &gap_only_ochk)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let ochk_block = V2HeaderBlock::from_chunk(&chunks[1], widths).unwrap();
    assert_eq!(
        ochk_block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::UnrepresentablePadding)
    );
}

#[test]
fn block_with_multiple_or_non_canonical_continuations_is_declined() {
    let widths = FormatWidths::EIGHT;
    let raw_widths = Widths::EIGHT;
    let cont1 = independent::continuation_chunk(
        &[Message::new(RecordType::DATATYPE, &[1, 2])],
        HeaderFlags::default(),
    );
    let cont2 = independent::continuation_chunk(
        &[Message::new(RecordType::DATASPACE, &[3, 4])],
        HeaderFlags::default(),
    );

    let two_conts = independent::Header::new()
        .message(Message::continuation(1_024, cont1.len() as u64, raw_widths))
        .message(Message::continuation(1_536, cont2.len() as u64, raw_widths))
        .build();
    let (image, addresses, root_phys) =
        build_header_image(0, 64, &two_conts, &[(1_024, &cont1), (1_536, &cont2)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert_eq!(block.continuation(), None);
    assert_eq!(
        block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::UnsupportedContinuation)
    );

    let flagged_cont = independent::Header::new()
        .message(
            Message::continuation(1_024, cont1.len() as u64, raw_widths)
                .with_flags(RecordFlags::CONSTANT),
        )
        .build();
    let (image, addresses, root_phys) =
        build_header_image(0, 64, &flagged_cont, &[(1_024, &cont1)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let block = V2HeaderBlock::from_chunk(&chunks[0], widths).unwrap();
    assert_eq!(
        block.encode_in_place().unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::UnsupportedContinuation)
    );
}

#[test]
fn continuation_timestamp_update_mismatched_records_and_overlapping_blocks_fail_with_internal_error()
 {
    let widths = FormatWidths::EIGHT;
    let ochk_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &[1; 8])],
        HeaderFlags::default(),
    );
    let root_bytes = independent::Header::new()
        .message(Message::continuation(
            1_024,
            ochk_bytes.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let (image, addresses, root_phys) =
        build_header_image(0, 64, &root_bytes, &[(1_024, &ochk_bytes)]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();

    let mut cont_block = V2HeaderBlock::from_chunk(&chunks[1], widths).unwrap();
    assert_eq!(
        cont_block.apply_timestamp_update(TimestampUpdate::Preserve),
        Ok(())
    );
    let err = cont_block
        .apply_timestamp_update(TimestampUpdate::Touch(42))
        .unwrap_err();
    assert!(
        matches!(err, FormatError::Internal(ref msg) if msg == "only chunk 0 stores object header timestamps"),
        "{err:?}"
    );

    let mismatched = OhRegion::empty(
        FormatWidths::from_sizes(4, 4).unwrap(),
        ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
    );
    let err = cont_block.replace_records(mismatched).unwrap_err();
    assert!(
        matches!(err, FormatError::Internal(ref msg) if msg == "replacement records do not match the object header block layout"),
        "{err:?}"
    );

    let mut batch = InPlaceRewriteBatch::new();
    batch.edit_chunk(&chunks[0], widths, |_| Ok(())).unwrap();
    let err = batch
        .edit_chunk(&chunks[0], FormatWidths::from_sizes(4, 4).unwrap(), |_| {
            Ok(())
        })
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::Internal(ref msg))
                if msg == "conflicting metadata for the same object header block"
        ),
        "{err:?}"
    );

    let (after_image, addresses, after_phys) =
        build_header_image(0, 68, &root_bytes, &[(1_024, &ochk_bytes)]);
    let after_chunks = object_header::read_oh_chunks(
        &BytesSource::new(&after_image),
        after_phys,
        addresses,
        widths,
    )
    .unwrap();
    let err = batch
        .edit_chunk(&after_chunks[0], widths, |_| Ok(()))
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::Internal(ref msg))
                if msg == "in-place object header blocks overlap"
        ),
        "{err:?}"
    );

    let (before_image, addresses, before_phys) =
        build_header_image(0, 60, &root_bytes, &[(1_024, &ochk_bytes)]);
    let before_chunks = object_header::read_oh_chunks(
        &BytesSource::new(&before_image),
        before_phys,
        addresses,
        widths,
    )
    .unwrap();
    let err = batch
        .edit_chunk(&before_chunks[0], widths, |_| Ok(()))
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::Internal(ref msg))
                if msg == "in-place object header blocks overlap"
        ),
        "{err:?}"
    );
}
