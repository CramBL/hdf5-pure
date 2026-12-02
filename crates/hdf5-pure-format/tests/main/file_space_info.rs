use hdf5_pure_core::__private::{FileSpaceInfoFields, StoredAddressExt};
use hdf5_pure_core::{
    DecodedStoredAddress, FileSpaceInfo, FileSpacePageSize, FileSpaceStrategy, FormatError,
    LengthWidth, OffsetWidth, StoredAddress,
};
use hdf5_pure_format::MessageType;
use hdf5_pure_format::__private::{
    AccessMode, BodyOrigin, BorrowedBody, DecodeFrame, DecodePrefix, FormatWidths,
    NUM_FILE_FSM_MANAGERS, ObjectHeader, ObjectHeaderVersion, parse_file_space_info,
};
use rstest::rstest;
use test_util::bytes as fixture_bytes;
use test_util::file_space_info::{
    ALL, ALL_PERSIST, PAGE, VERSION_0_MANAGERS, VERSION_1_PERSIST_FLAG_OFFSET,
    non_persistent_version_1, version_0,
};
use test_util::object_header::Message;
use test_util::object_header::MessageType as FixtureMessageType;
use test_util::object_header::v1;
use test_util::object_header::v2;
use test_util::widths::Widths;

#[derive(Clone, Copy, Debug)]
enum MessageVersion {
    Zero,
    One,
}

#[rstest]
#[case::v0_non_persistent(MessageVersion::Zero, false)]
#[case::v0_persistent(MessageVersion::Zero, true)]
#[case::v1_non_persistent(MessageVersion::One, false)]
#[case::v1_persistent(MessageVersion::One, true)]
fn decode_prefix_reports_exact_consumed_count_and_leaves_trailing_bytes(
    #[case] version: MessageVersion,
    #[case] persist: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (encoded, expected) = encoded_message(version, persist, widths);
    let input = [encoded.as_slice(), &[0x00, 0xa5, 0x5a]].concat();

    let parsed = FileSpaceInfo::decode_prefix(&input, widths).unwrap();
    assert_eq!(parsed.consumed(), encoded.len());
    assert_eq!(parsed.into_value(), expected);
    assert_eq!(parse_file_space_info(widths, &input), Ok(expected));
}

#[rstest]
#[case::v0_non_persistent(MessageVersion::Zero, false)]
#[case::v0_persistent(MessageVersion::Zero, true)]
#[case::v1_non_persistent(MessageVersion::One, false)]
#[case::v1_persistent(MessageVersion::One, true)]
fn decode_frame_accepts_exact_frames_and_rejects_trailing_bytes(
    #[case] version: MessageVersion,
    #[case] persist: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (encoded, expected) = encoded_message(version, persist, widths);

    assert_eq!(FileSpaceInfo::decode_frame(&encoded, widths), Ok(expected));

    for tail in [&[0x00u8][..], &[0x00, 0x00][..], &[0xa5][..]] {
        let with_tail = [encoded.as_slice(), tail].concat();
        assert_eq!(
            FileSpaceInfo::decode_frame(&with_tail, widths),
            Err(FormatError::TrailingMetadataBytes {
                consumed: encoded.len(),
                frame_len: with_tail.len(),
            })
        );
    }
}

#[rstest]
#[case::v0_non_persistent(MessageVersion::Zero, false)]
#[case::v0_persistent(MessageVersion::Zero, true)]
#[case::v1_non_persistent(MessageVersion::One, false)]
#[case::v1_persistent(MessageVersion::One, true)]
fn borrowed_body_decode_retains_allocated_tail_for_object_header_records(
    #[case] message_version: MessageVersion,
    #[case] persist: bool,
    #[values(ObjectHeaderVersion::One, ObjectHeaderVersion::Two)] version: ObjectHeaderVersion,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    let lengths = LengthWidth::Eight;
    let widths = FormatWidths { offsets, lengths };
    let (encoded, expected) = encoded_message(message_version, persist, widths);
    let tail: &[u8] = match version {
        ObjectHeaderVersion::One => {
            let padding = (v1::MESSAGE_ALIGNMENT - (encoded.len() % v1::MESSAGE_ALIGNMENT))
                % v1::MESSAGE_ALIGNMENT;
            &[0u8; v1::MESSAGE_ALIGNMENT][..padding]
        }
        ObjectHeaderVersion::Two => &[0x00, 0x5a],
    };
    let allocated = [encoded.as_slice(), tail].concat();
    let header_bytes = match version {
        ObjectHeaderVersion::One => v1::Header::new()
            .message(Message::new(FixtureMessageType::FILE_SPACE_INFO, &allocated))
            .build(),
        ObjectHeaderVersion::Two => v2::Header::new()
            .message(Message::new(FixtureMessageType::FILE_SPACE_INFO, &allocated))
            .build(),
    };

    let header = ObjectHeader::parse(
        &header_bytes,
        AccessMode::ReadOnly,
        0,
        offsets.get(),
        lengths.get(),
    )
    .unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::FILE_SPACE_INFO)
        .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let decoded = body.decode::<FileSpaceInfo>(widths).unwrap();
    assert_eq!(*decoded.value(), expected);
    assert_eq!(decoded.consumed(), encoded.len());
    assert_eq!(decoded.tail(), tail);
    assert_eq!(decoded.tail_range(), encoded.len()..allocated.len());
}

#[rstest]
#[case::v0_non_persistent(MessageVersion::Zero, false)]
#[case::v0_persistent(MessageVersion::Zero, true)]
#[case::v1_non_persistent(MessageVersion::One, false)]
#[case::v1_persistent(MessageVersion::One, true)]
fn borrowed_body_decode_enforces_exact_framing_for_exact_object(
    #[case] version: MessageVersion,
    #[case] persist: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (encoded, expected) = encoded_message(version, persist, widths);

    let exact = BorrowedBody::exact_object(&encoded)
        .decode::<FileSpaceInfo>(widths)
        .unwrap();
    assert_eq!(*exact.value(), expected);
    assert_eq!(exact.consumed(), encoded.len());
    assert_eq!(exact.tail(), &[]);

    for tail in [&[0x00u8][..], &[0xa5][..]] {
        let with_tail = [encoded.as_slice(), tail].concat();
        assert_eq!(
            BorrowedBody::exact_object(&with_tail).decode::<FileSpaceInfo>(widths),
            Err(FormatError::TrailingMetadataBytes {
                consumed: encoded.len(),
                frame_len: with_tail.len(),
            })
        );
    }
}

fn encoded_message(
    version: MessageVersion,
    persist: bool,
    FormatWidths { offsets, lengths }: FormatWidths,
) -> (Vec<u8>, FileSpaceInfo) {
    let offset_size = usize::from(offsets.get());
    let length_size = usize::from(lengths.get());
    let fixture_widths = Widths::new(offset_size, length_size);
    let undefined = match offsets {
        OffsetWidth::Two => u64::from(u16::MAX),
        OffsetWidth::Four => u64::from(u32::MAX),
        OffsetWidth::Eight => u64::MAX,
    };
    match (version, persist) {
        (MessageVersion::Zero, false) => {
            let encoded = version_0(fixture_widths, ALL, 64, &[]);
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::FsmAggr,
                persist: false,
                threshold: 64,
                page_size: FileSpacePageSize::DEFAULT,
                page_end_meta_threshold: 0,
                eoa_pre_fsm: None,
                manager_addrs: Vec::new(),
            }
            .build();
            (encoded, info)
        }
        (MessageVersion::Zero, true) => {
            let raw_addrs = [0x0841, undefined, 0x1020, undefined, undefined, undefined];
            assert_eq!(raw_addrs.len(), VERSION_0_MANAGERS);
            let encoded = version_0(fixture_widths, ALL_PERSIST, 64, &raw_addrs);
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::FsmAggr,
                persist: true,
                threshold: 64,
                page_size: FileSpacePageSize::DEFAULT,
                page_end_meta_threshold: 0,
                eoa_pre_fsm: None,
                manager_addrs: vec![
                    DecodedStoredAddress::Defined(StoredAddress::new(0x0841)),
                    DecodedStoredAddress::Undefined,
                    DecodedStoredAddress::Defined(StoredAddress::new(0x1020)),
                    DecodedStoredAddress::Undefined,
                    DecodedStoredAddress::Undefined,
                    DecodedStoredAddress::Undefined,
                ],
            }
            .build();
            (encoded, info)
        }
        (MessageVersion::One, false) => {
            let encoded = non_persistent_version_1(fixture_widths, PAGE, 16, 512);
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::Page,
                persist: false,
                threshold: 16,
                page_size: FileSpacePageSize::try_from(512).unwrap(),
                page_end_meta_threshold: 0,
                eoa_pre_fsm: Some(DecodedStoredAddress::Undefined),
                manager_addrs: Vec::new(),
            }
            .build();
            (encoded, info)
        }
        (MessageVersion::One, true) => {
            let mut encoded = non_persistent_version_1(fixture_widths, PAGE, 16, 512);
            encoded[VERSION_1_PERSIST_FLAG_OFFSET] = 1;
            let mut managers = vec![DecodedStoredAddress::Undefined; NUM_FILE_FSM_MANAGERS];
            managers[0] = DecodedStoredAddress::Defined(StoredAddress::new(0x0841));
            managers[11] = DecodedStoredAddress::Defined(StoredAddress::new(0x1806));
            for &address in &managers {
                let raw = match address {
                    DecodedStoredAddress::Defined(addr) => Some(addr.get()),
                    DecodedStoredAddress::Undefined => None,
                };
                fixture_bytes::push_address(&mut encoded, raw, offset_size);
            }
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::Page,
                persist: true,
                threshold: 16,
                page_size: FileSpacePageSize::try_from(512).unwrap(),
                page_end_meta_threshold: 0,
                eoa_pre_fsm: Some(DecodedStoredAddress::Undefined),
                manager_addrs: managers,
            }
            .build();
            (encoded, info)
        }
    }
}
