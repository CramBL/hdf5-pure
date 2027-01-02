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
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use hdf5_pure_format::__private::ObjectTimes;
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
use test_util::object_header::v2::{self as independent, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageFlags as RecordFlags, MessageType as RecordType};
use test_util::widths::Widths;

use super::{InPlaceDecline, InPlaceOutcome};
use crate::edit::object_header::fixed_v2::{
    ChunkZeroRetention, PreparedV2HeaderUpdate, V2HeaderUpdatePlan,
};
use crate::edit::object_header::{self, OhChunkKind, OhRegion, TimestampUpdate};
use crate::source::BytesSource;

const SAMPLE_TIMES: ObjectTimes = ObjectTimes::at(100)
    .with_modification(200)
    .with_change(300)
    .with_birth(400);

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
            access: times.access(),
            modification: times.modification(),
            change: times.change(),
            birth: times.birth(),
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

    let mut updated = OhRegion::empty(widths, chunks[0].props());
    updated
        .push_raw_record(
            MessageType::DATATYPE,
            MessageFlags::CONSTANT,
            3,
            &updated_body,
        )
        .unwrap();
    let updated_prefix = TimestampUpdate::Touch(999).update_prefix(chunks[0].props());

    let InPlaceOutcome::Encoded(write) = super::encode_uncontinued_block_in_place(
        chunks[0].span,
        OhChunkKind::Root,
        updated_prefix,
        widths,
        &updated,
    )
    .unwrap() else {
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
        times.map(|t| t.with_modification(999).with_change(999))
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
#[case::touch(
    TimestampUpdate::Touch(777),
    SAMPLE_TIMES.with_modification(777).with_change(777)
)]
fn root_block_timestamp_update_preserves_or_touches_times(
    #[case] update: TimestampUpdate,
    #[case] expected: ObjectTimes,
) {
    let widths = FormatWidths::EIGHT;
    let header_bytes = independent::Header::new()
        .timestamps(Timestamps {
            access: SAMPLE_TIMES.access(),
            modification: SAMPLE_TIMES.modification(),
            change: SAMPLE_TIMES.change(),
            birth: SAMPLE_TIMES.birth(),
        })
        .message(Message::new(RecordType::DATATYPE, &[1, 2, 3, 4]))
        .build();
    let (image, addresses, root_phys) = build_header_image(0, 64, &header_bytes, &[]);
    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();

    let updated = OhRegion::from_chunks(&chunks, widths).unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::InPlace(write)) =
        V2HeaderUpdatePlan::plan(&chunks, &updated, ChunkZeroRetention::None, update).unwrap()
    else {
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

    let updated = OhRegion::from_chunks(&chunks, widths).unwrap();
    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::InPlace(write)) =
        V2HeaderUpdatePlan::plan(
            &chunks,
            &updated,
            ChunkZeroRetention::None,
            TimestampUpdate::CurrentTime,
        )
        .unwrap()
    else {
        panic!("expected Option A encoding");
    };
    let (parsed, _) = ObjectHeaderRootChunk::parse_prefix(write.bytes()).unwrap();
    let times = parsed.prefix().prefix().times.unwrap();
    assert_eq!((times.access(), times.birth()), (11, 14));
    assert!(times.modification() >= 12);
    assert!(times.change() >= 13);
}

#[rstest]
#[case::widths_2_2(2, 2, 0)]
#[case::widths_4_4(4, 4, 512)]
#[case::widths_8_8(8, 8, 100)]
fn single_sector_uncontinued_ochk_block_rewrites_with_gap_nil_and_widths(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] base: u64,
    #[values(0, 2, 3, 4, 9)] slack: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let raw_widths = Widths::new(usize::from(offset_width), usize::from(length_width));

    let chunk1_rel = 1_024u64;
    let chunk1_bytes = independent::continuation_chunk(
        &[Message::new(RecordType::ATTRIBUTE, &vec![0x33; 10 + slack])],
        HeaderFlags::default(),
    );

    let root_rel = 512u64 - (base % 512);
    let root_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATASPACE, &[0x11; 8]))
        .message(Message::continuation(
            chunk1_rel,
            chunk1_bytes.len() as u64,
            raw_widths,
        ))
        .build();

    let (mut image, addresses, root_phys) =
        build_header_image(base, root_rel, &root_bytes, &[(chunk1_rel, &chunk1_bytes)]);

    let chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].kind(), OhChunkKind::Root);
    assert_eq!(chunks[1].kind(), OhChunkKind::Continuation);

    let mut new_cont_records = OhRegion::empty(widths, chunks[1].props());
    new_cont_records
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[0x77; 10])
        .unwrap();
    let InPlaceOutcome::Encoded(cont_write) = super::encode_uncontinued_block_in_place(
        chunks[1].span,
        OhChunkKind::Continuation,
        chunks[1].props(),
        widths,
        &new_cont_records,
    )
    .unwrap() else {
        panic!("expected Option A encoding for uncontinued OCHK chunk");
    };
    assert_eq!(cont_write.range(), chunks[1].span);

    let start = usize::try_from(cont_write.range().start().get()).unwrap();
    image[start..start + cont_write.bytes().len()].copy_from_slice(cont_write.bytes());

    let reread =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    assert_eq!(reread.len(), 2);
    assert_eq!(reread[1].span, chunks[1].span);

    let frame1 = ObjectHeaderChunkFrame::parse_continuation(
        cont_write.bytes(),
        MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    )
    .unwrap();
    let entries: Vec<_> = frame1.records().collect::<Result<Vec<_>, _>>().unwrap();
    let MessageRecordEntry::Record(attr) = entries[0] else {
        panic!("expected attribute record, got {entries:?}");
    };
    assert_eq!(attr.msg_type(), MessageType::ATTRIBUTE);
    assert_eq!(attr.body(), &[0x77; 10]);
    let layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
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

    let mut records = OhRegion::from_chunks(&chunks, widths).unwrap();
    records
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[0xBB; 16])
        .unwrap();
    let touched_500 = TimestampUpdate::Touch(500).update_prefix(chunk.props());
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunk.span,
            OhChunkKind::Root,
            touched_500,
            widths,
            &records,
        )
        .unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::ExceedsBlockLength)
    );

    let mut filtered = OhRegion::empty(widths, chunk.props());
    let mut pos = 0;
    while let Some(record) = records.next_record(pos).unwrap() {
        let range = record.range();
        pos = range.end;
        if record.msg_type() == MessageType::ATTRIBUTE && record.body() == [0xAA; 24] {
            continue;
        }
        filtered.push_bytes(&records[range]);
    }
    let touched_600 = TimestampUpdate::Touch(600).update_prefix(chunk.props());

    let InPlaceOutcome::Encoded(write) = super::encode_uncontinued_block_in_place(
        chunk.span,
        OhChunkKind::Root,
        touched_600,
        widths,
        &filtered,
    )
    .unwrap() else {
        panic!("merged edits should fit in exact block length");
    };
    assert_eq!(write.range(), chunk.span);

    let start = usize::try_from(write.range().start().get()).unwrap();
    image[start..start + write.bytes().len()].copy_from_slice(write.bytes());
    let (parsed, _) = ObjectHeaderRootChunk::parse_prefix(write.bytes()).unwrap();
    assert_eq!(
        parsed.prefix().prefix().times,
        Some(
            ObjectTimes::at(10)
                .with_modification(600)
                .with_change(600)
                .with_birth(40)
        )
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
fn multiple_edits_to_same_ochk_block_encode_into_one_in_place_write() {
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

    let mut updated = OhRegion::from_chunks(&chunks, widths).unwrap();
    updated
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[2; 6])
        .unwrap();
    updated
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[3; 6])
        .unwrap();

    let V2HeaderUpdatePlan::Ready(PreparedV2HeaderUpdate::InPlace(cont_write)) =
        V2HeaderUpdatePlan::plan(
            &chunks,
            &updated,
            ChunkZeroRetention::None,
            TimestampUpdate::Preserve,
        )
        .unwrap()
    else {
        panic!("expected continuation block to encode in place");
    };
    assert_eq!(cont_write.range(), chunks[1].span);

    let frame = ObjectHeaderChunkFrame::parse_continuation(
        cont_write.bytes(),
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

    let records = OhRegion::from_chunks(&chunks, widths).unwrap();
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunks[0].span,
            OhChunkKind::Root,
            chunks[0].props(),
            widths,
            &records,
        )
        .unwrap(),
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

    let records = OhRegion::from_chunks(&chunks[1..], widths).unwrap();
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunks[1].span,
            OhChunkKind::Continuation,
            chunks[1].props(),
            widths,
            &records,
        )
        .unwrap(),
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
    let records = OhRegion::from_chunks(&chunks, widths).unwrap();
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunks[0].span,
            OhChunkKind::Root,
            chunks[0].props(),
            widths,
            &records,
        )
        .unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::StraddlesPhysicalSector)
    );
}

#[test]
fn updated_messages_exceeding_block_length_are_declined_for_root_and_ochk() {
    let widths = FormatWidths::EIGHT;
    let root_only_bytes = independent::Header::new()
        .message(Message::new(RecordType::DATATYPE, &[2; 8]))
        .build();
    let (image, addresses, root_phys) = build_header_image(0, 64, &root_only_bytes, &[]);
    let root_chunks =
        object_header::read_oh_chunks(&BytesSource::new(&image), root_phys, addresses, widths)
            .unwrap();
    let mut root_records = OhRegion::from_chunks(&root_chunks, widths).unwrap();
    root_records
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[3; 1])
        .unwrap();
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            root_chunks[0].span,
            OhChunkKind::Root,
            root_chunks[0].props(),
            widths,
            &root_records,
        )
        .unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::ExceedsBlockLength)
    );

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

    let mut ochk_records = OhRegion::from_chunks(&chunks[1..], widths).unwrap();
    ochk_records
        .push_raw_record(MessageType::ATTRIBUTE, MessageFlags::NONE, 0, &[4; 1])
        .unwrap();
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunks[1].span,
            OhChunkKind::Continuation,
            chunks[1].props(),
            widths,
            &ochk_records,
        )
        .unwrap(),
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
    let InPlaceOutcome::Encoded(write) = super::encode_uncontinued_block_in_place(
        chunks[0].span,
        OhChunkKind::Root,
        chunks[0].props(),
        widths,
        &[],
    )
    .unwrap() else {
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
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunks[0].span,
            OhChunkKind::Root,
            chunks[0].props(),
            widths,
            &[],
        )
        .unwrap(),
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
    assert_eq!(
        super::encode_uncontinued_block_in_place(
            chunks[1].span,
            OhChunkKind::Continuation,
            chunks[1].props(),
            widths,
            &[],
        )
        .unwrap(),
        InPlaceOutcome::Declined(InPlaceDecline::UnrepresentablePadding)
    );
}
