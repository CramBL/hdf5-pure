use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::{AddressRange, FormatError, RelativeAddress};
use hdf5_pure_format::__private::{
    self, AttributePhaseChange, DecodeFrame, DecodePrefix, Encode, FormatWidths, MessageFlags,
    MessageRecordEntry, MessageRecordLayout, ObjectHeaderAllocation,
    ObjectHeaderAllocationGeometry, ObjectHeaderChunkFrame, ObjectHeaderPrefix,
    ObjectHeaderRootChunk, ObjectTimes, ParsedObjectHeaderPrefix,
};
use hdf5_pure_format::MessageType;
use rstest::rstest;
use test_util::object_header::v2::{self, HeaderFlags};
use test_util::object_header::{Message, MessageFlags as FixtureFlags, MessageType as FixtureType};

#[rstest]
#[case::untracked(MessageRecordLayout::CREATION_ORDER_UNTRACKED)]
#[case::tracked(MessageRecordLayout::from_header_flags(
    (HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER).0
))]
fn chosen_page_chunks_preserve_prefix_properties(#[case] layout: MessageRecordLayout) {
    let prefix = ObjectHeaderPrefix {
        times: Some(ObjectTimes {
            access: 1,
            modification: 2,
            change: 3,
            birth: 4,
        }),
        attribute_phase_change: Some(AttributePhaseChange {
            max_compact: 8,
            min_dense: 6,
        }),
        layout,
    };
    let flags = if layout.tracks_creation_order() {
        HeaderFlags::TRACKS_CREATION_ORDER
    } else {
        HeaderFlags::default()
    };
    let records = v2::message_record(
        &Message::new(FixtureType::DATATYPE, &[5, 6])
            .with_flags(FixtureFlags::CONSTANT)
            .with_creation_order(17),
        flags,
    );
    let geometry = ObjectHeaderAllocationGeometry::new(
        prefix,
        FormatWidths::from_sizes(8, 8).unwrap(),
        &records,
    )
    .unwrap();
    let plan = geometry
        .into_chunked_allocation(
            RelativeAddress::new(128),
            12_288,
            &[3_968, 4_096, 4_096, 128],
        )
        .unwrap();
    assert_eq!(
        plan.chunks().collect::<Vec<_>>(),
        [
            (RelativeAddress::new(128), 3_968),
            (RelativeAddress::new(4_096), 4_096),
            (RelativeAddress::new(8_192), 4_096),
            (RelativeAddress::new(12_288), 128),
        ]
    );
    let bytes = plan.encode().unwrap();
    assert_eq!(
        ParsedObjectHeaderPrefix::parse_prefix(&bytes)
            .unwrap()
            .prefix(),
        prefix
    );
    let mut image = vec![0; 128];
    image.extend(bytes);
    let parsed = crate::object_header_support::decode_v2_chain(&image, 128, FormatWidths::EIGHT);
    assert_eq!(parsed.messages.len(), 1);
    assert_eq!(parsed.messages[0].data, [5, 6]);
    assert_eq!(parsed.messages[0].flags, MessageFlags::CONSTANT);
}

#[rstest]
#[case::untracked_gap(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    HeaderFlags::default(),
    3,
    false
)]
#[case::untracked_nil(
    MessageRecordLayout::CREATION_ORDER_UNTRACKED,
    HeaderFlags::default(),
    4,
    true
)]
#[case::tracked_gap(
    MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0),
    HeaderFlags::TRACKS_CREATION_ORDER,
    5,
    false
)]
#[case::tracked_nil(
    MessageRecordLayout::from_header_flags(HeaderFlags::TRACKS_CREATION_ORDER.0),
    HeaderFlags::TRACKS_CREATION_ORDER,
    6,
    true
)]
fn chunk_encodings_write_root_and_continuation_frames_with_gap_and_nil_layouts(
    #[case] layout: MessageRecordLayout,
    #[case] flags: HeaderFlags,
    #[case] padding: usize,
    #[case] expects_nil: bool,
) {
    let prefix = ObjectHeaderPrefix::with_layout(layout);
    let message = Message::new(FixtureType::DATATYPE, &[5, 6])
        .with_flags(FixtureFlags::CONSTANT)
        .with_creation_order(17);
    let records = v2::message_record(&message, flags);
    let widths = FormatWidths::from_sizes(4, 4).unwrap();
    let continuation_len = layout.prefix_len() + 8;
    let root_len = (11 + records.len() + continuation_len + padding) as u64;
    let mid_len = (8 + continuation_len + padding) as u64;
    let tail_len = (8 + layout.prefix_len() + 2) as u64;
    let allocations = [
        AddressRange::new(RelativeAddress::new(128), root_len).unwrap(),
        AddressRange::new(RelativeAddress::new(4_096), mid_len).unwrap(),
        AddressRange::new(RelativeAddress::new(1_024), tail_len).unwrap(),
    ];
    let plan = ObjectHeaderAllocationGeometry::new(prefix, widths, &records)
        .unwrap()
        .into_placed_allocation(allocations.into_iter())
        .unwrap();

    let encoded_chunks = plan.encode_chunks().collect::<Vec<_>>();
    let concatenated = plan.encode().unwrap();
    let mut from_encoders = Vec::new();

    for (index, ((address, encoding), (chunk_address, chunk_bytes))) in
        plan.chunk_encodings().zip(&encoded_chunks).enumerate()
    {
        assert_eq!(address, *chunk_address);
        let len = encoding.encoded_len();
        assert_eq!(len, chunk_bytes.len());

        for short_len in [0, len - 1] {
            let mut short = vec![0xa5; short_len];
            let err = FormatError::from(encoding.encode_into(&mut short).unwrap_err());
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: len,
                    available: short_len,
                }
            );
            assert!(short.iter().all(|&byte| byte == 0xa5));
        }

        let mut oversized = vec![0xa5; len + 7];
        assert_eq!(encoding.encode_into(&mut oversized).unwrap(), len);
        assert_eq!(&oversized[..len], chunk_bytes.as_slice());
        assert!(oversized[len..].iter().all(|&byte| byte == 0xa5));

        let (body, stored_checksum) = oversized[..len].split_at(len - 4);
        assert_eq!(
            stored_checksum,
            __private::jenkins_lookup3(body).to_le_bytes()
        );

        let frame = if index == 0 {
            let parsed = ObjectHeaderRootChunk::decode_prefix(&oversized, ()).unwrap();
            assert_eq!(parsed.consumed(), len);
            parsed.into_value().frame()
        } else {
            ObjectHeaderChunkFrame::decode_frame(&oversized[..len], layout).unwrap()
        };
        let entries = frame.records().collect::<Result<Vec<_>, _>>().unwrap();
        if index < 2 {
            let has_nil = entries.iter().any(|entry| {
                matches!(entry, MessageRecordEntry::Record(record) if record.msg_type() == MessageType::NIL)
            });
            let has_gap = entries
                .iter()
                .any(|entry| matches!(entry, MessageRecordEntry::Gap(gap) if gap.bytes().len() == padding));
            assert_eq!(has_nil, expects_nil);
            assert_eq!(has_gap, !expects_nil);
        }

        from_encoders.extend_from_slice(&oversized[..len]);
    }

    assert_eq!(from_encoders, concatenated);
}

#[rstest]
#[case::gap(2, false)]
#[case::nil(4, true)]
fn single_chunk_allocation_distinguishes_terminal_gap_from_nil_record(
    #[case] extra: usize,
    #[case] expects_nil: bool,
) {
    let prefix = ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS;
    let records = v2::message_record(
        &Message::new(FixtureType::DATATYPE, &[5, 6]),
        HeaderFlags::default(),
    );
    let base_len = prefix.encode_header(&records).len() as u64;
    let plan = ObjectHeaderAllocation::new(
        prefix,
        FormatWidths::from_sizes(8, 8).unwrap(),
        RelativeAddress::new(128),
        base_len + extra as u64,
        &records,
    )
    .unwrap();
    let [(address, encoding)] = plan
        .chunk_encodings()
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert_eq!(address, RelativeAddress::new(128));
    let len = encoding.encoded_len();
    let mut output = vec![0x5a; len + 3];
    assert_eq!(encoding.encode_into(&mut output).unwrap(), len);
    assert_eq!(&output[..len], plan.encode().unwrap().as_slice());
    assert_eq!(&output[len..], [0x5a; 3]);

    let root = ObjectHeaderRootChunk::decode_prefix(&output[..len], ())
        .unwrap()
        .into_value();
    let entries = root
        .frame()
        .records()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(entries.len(), 2);
    if expects_nil {
        let MessageRecordEntry::Record(nil) = &entries[1] else {
            panic!("expected NIL record, got {:?}", entries[1]);
        };
        assert_eq!(nil.msg_type(), MessageType::NIL);
    } else {
        let MessageRecordEntry::Gap(gap) = &entries[1] else {
            panic!("expected short gap, got {:?}", entries[1]);
        };
        assert_eq!(gap.bytes().len(), extra);
        assert!(gap.bytes().iter().all(|&byte| byte == 0));
    }
}
