use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::__private::FileSpaceInfoVersion1Fields;
use hdf5_pure_core::{
    DecodedRelativeAddress, FileSpaceInfo, FileSpacePageSize, FileSpaceStrategy, FormatError,
    LengthWidth, OffsetWidth, RelativeAddress,
};
use hdf5_pure_format::__private::{
    self as format, BodyOrigin, BorrowedBody, DecodeFrame as _, DecodePrefix as _, Encode as _,
    FormatWidths, MessageFlags, MessageRecordLayout, NUM_FILE_FSM_MANAGERS, ObjectHeaderVersion,
    write,
};
use hdf5_pure_format::MessageType;
use rstest::rstest;
use test_util::bytes as fixture_bytes;
use test_util::file_space_info::{
    self as fixture_fsinfo, ALL, ALL_PERSIST, PAGE, VERSION_0_MANAGERS,
    VERSION_1_PERSIST_FLAG_OFFSET,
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
            .message(Message::new(
                FixtureMessageType::FILE_SPACE_INFO,
                &allocated,
            ))
            .build(),
        ObjectHeaderVersion::Two => v2::Header::new()
            .message(Message::new(
                FixtureMessageType::FILE_SPACE_INFO,
                &allocated,
            ))
            .build(),
    };

    let header = crate::object_header_support::decode_single_chunk(&header_bytes);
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

#[rstest]
#[case::v1_non_persistent(false)]
#[case::v1_persistent(true)]
fn write_file_space_info_encodes_exact_bytes_and_round_trips(
    #[case] persist: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (expected_bytes, info) = encoded_message(MessageVersion::One, persist, widths);

    let body = write::FileSpaceInfo::new(widths, &info).unwrap();
    assert_eq!(body.encoded_len(), expected_bytes.len());
    assert_eq!(body.to_bytes().unwrap(), expected_bytes);

    let mut output = vec![0x5a; expected_bytes.len() + 2];
    assert_eq!(body.encode_into(&mut output), Ok(expected_bytes.len()));
    assert_eq!(&output[..expected_bytes.len()], expected_bytes.as_slice());
    assert_eq!(&output[expected_bytes.len()..], &[0x5a, 0x5a]);

    assert_eq!(
        FileSpaceInfo::decode_frame(&output[..expected_bytes.len()], widths),
        Ok(info)
    );
}

#[rstest]
#[case::v1_non_persistent(false)]
#[case::v1_persistent(true)]
fn write_file_space_info_leaves_short_output_untouched(
    #[case] persist: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (_, info) = encoded_message(MessageVersion::One, persist, widths);
    let body = write::FileSpaceInfo::new(widths, &info).unwrap();
    let expected = body.encoded_len();

    let mut short = vec![0xa5; expected - 1];
    let error = body.encode_into(&mut short).unwrap_err();
    assert_eq!(
        FormatError::from(error),
        FormatError::UnexpectedEof {
            expected,
            available: expected - 1,
        }
    );
    assert!(short.iter().all(|&byte| byte == 0xa5));
}

#[rstest]
#[case::version_0(
    |fields: &mut FileSpaceInfoFields| fields.version_1 = None,
    FormatError::UnsupportedFileSpaceInfoVersion(0),
)]
#[case::too_few_managers(
    |fields: &mut FileSpaceInfoFields| fields.manager_addrs.truncate(6),
    FormatError::InvalidFreeSpaceManager(
        "a persisting version 1 message requires 12 manager addresses, but 6 were provided".into()
    ),
)]
#[case::too_many_managers(
    |fields: &mut FileSpaceInfoFields| fields.manager_addrs.push(DecodedRelativeAddress::Undefined),
    FormatError::InvalidFreeSpaceManager(
        "a persisting version 1 message requires 12 manager addresses, but 13 were provided".into()
    ),
)]
#[case::threshold_exceeds_width(
    |fields: &mut FileSpaceInfoFields| fields.threshold = 0x1_0000,
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 },
)]
#[case::page_size_exceeds_width(
    |fields: &mut FileSpaceInfoFields| fields.version_1.as_mut().unwrap().page_size = FileSpacePageSize::try_from(0x1_0000).unwrap(),
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 },
)]
#[case::eoa_exceeds_width(
    |fields: &mut FileSpaceInfoFields| {
        fields.version_1.as_mut().unwrap().eoa_pre_fsm = DecodedRelativeAddress::Defined(RelativeAddress::new(0x1_0000_0000));
    },
    FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 },
)]
#[case::eoa_matches_undefined_sentinel(
    |fields: &mut FileSpaceInfoFields| {
        fields.version_1.as_mut().unwrap().eoa_pre_fsm = DecodedRelativeAddress::Defined(RelativeAddress::new(0xffff_ffff));
    },
    FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 },
)]
#[case::manager_address_exceeds_width(
    |fields: &mut FileSpaceInfoFields| {
        fields.manager_addrs[3] = DecodedRelativeAddress::Defined(RelativeAddress::new(0x1_0000_0000));
    },
    FormatError::AddressTooLarge { address: 0x1_0000_0000, offset_size: 4 },
)]
#[case::manager_address_matches_undefined_sentinel(
    |fields: &mut FileSpaceInfoFields| {
        fields.manager_addrs[3] = DecodedRelativeAddress::Defined(RelativeAddress::new(0xffff_ffff));
    },
    FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 },
)]
fn write_file_space_info_rejects_invalid_inputs_at_construction(
    #[case] mutate: fn(&mut FileSpaceInfoFields),
    #[case] expected: FormatError,
) {
    let mut fields = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::Page,
        persist: true,
        threshold: 1,
        version_1: Some(FileSpaceInfoVersion1Fields {
            page_size: FileSpacePageSize::DEFAULT,
            page_end_meta_threshold: 0,
            eoa_pre_fsm: DecodedRelativeAddress::Defined(RelativeAddress::new(0x2000)),
        }),
        manager_addrs: vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS],
    };
    mutate(&mut fields);
    let info = fields.build();

    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    assert_eq!(write::FileSpaceInfo::new(widths, &info), Err(expected));
}

#[rstest]
#[case::v0_non_persistent(false)]
#[case::v0_persistent(true)]
fn write_file_space_info_requires_explicit_v0_normalization(#[case] persist: bool) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let (_, v0_info) = encoded_message(MessageVersion::Zero, persist, widths);

    assert_eq!(
        write::FileSpaceInfo::new(widths, &v0_info),
        Err(FormatError::UnsupportedFileSpaceInfoVersion(0))
    );

    let normalized =
        format::normalize_file_space_info_to_v1(&v0_info, RelativeAddress::new(0x4000));
    let body = write::FileSpaceInfo::new(widths, &normalized).unwrap();
    let encoded = body.to_bytes().unwrap();
    assert_eq!(
        FileSpaceInfo::decode_frame(&encoded, widths),
        Ok(normalized)
    );
}

#[rstest]
#[case::v1_non_persistent(false)]
#[case::v1_persistent(true)]
fn header_message_composes_write_file_space_info_as_file_space_info_type(
    #[case] persist: bool,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (expected_bytes, info) = encoded_message(MessageVersion::One, persist, widths);
    let body = write::FileSpaceInfo::new(widths, &info).unwrap();
    let record_layout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;

    let by_ref =
        write::HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, &body).unwrap();
    let expected_len = record_layout.prefix_len() + body.encoded_len();
    assert_eq!(by_ref.encoded_size(), expected_len);

    let mut short = vec![0xa5; expected_len - 1];
    assert_eq!(
        by_ref.write_into(&mut short),
        Err(FormatError::UnexpectedEof {
            expected: expected_len,
            available: expected_len - 1,
        })
    );
    assert!(short.iter().all(|&byte| byte == 0xa5));

    let mut output = vec![0x5a; expected_len + 1];
    assert_eq!(by_ref.write_into(&mut output), Ok(expected_len));
    assert_eq!(output[expected_len], 0x5a);

    let record = record_layout
        .next_message(&output[..expected_len], 0)
        .unwrap()
        .unwrap();
    assert_eq!(record.msg_type(), MessageType::FILE_SPACE_INFO);
    assert_eq!(record.flags(), MessageFlags::CONSTANT);
    assert_eq!(record.body(), expected_bytes.as_slice());
    assert_eq!(
        FileSpaceInfo::decode_frame(record.body(), widths).unwrap(),
        info
    );

    let by_value =
        write::HeaderMessage::new(record_layout, MessageFlags::CONSTANT, 0, body).unwrap();
    assert_eq!(by_value.to_bytes().unwrap(), &output[..expected_len]);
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
            let encoded = fixture_fsinfo::version_0(fixture_widths, ALL, 64, &[]);
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::FsmAggr,
                persist: false,
                threshold: 64,
                version_1: None,
                manager_addrs: Vec::new(),
            }
            .build();
            (encoded, info)
        }
        (MessageVersion::Zero, true) => {
            let raw_addrs = [0x0841, undefined, 0x1020, undefined, undefined, undefined];
            assert_eq!(raw_addrs.len(), VERSION_0_MANAGERS);
            let encoded = fixture_fsinfo::version_0(fixture_widths, ALL_PERSIST, 64, &raw_addrs);
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::FsmAggr,
                persist: true,
                threshold: 64,
                version_1: None,
                manager_addrs: vec![
                    DecodedRelativeAddress::Defined(RelativeAddress::new(0x0841)),
                    DecodedRelativeAddress::Undefined,
                    DecodedRelativeAddress::Defined(RelativeAddress::new(0x1020)),
                    DecodedRelativeAddress::Undefined,
                    DecodedRelativeAddress::Undefined,
                    DecodedRelativeAddress::Undefined,
                ],
            }
            .build();
            (encoded, info)
        }
        (MessageVersion::One, false) => {
            let encoded = fixture_fsinfo::non_persistent_version_1(fixture_widths, PAGE, 16, 512);
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::Page,
                persist: false,
                threshold: 16,
                version_1: Some(FileSpaceInfoVersion1Fields {
                    page_size: FileSpacePageSize::try_from(512).unwrap(),
                    page_end_meta_threshold: 0,
                    eoa_pre_fsm: DecodedRelativeAddress::Undefined,
                }),
                manager_addrs: Vec::new(),
            }
            .build();
            (encoded, info)
        }
        (MessageVersion::One, true) => {
            let mut encoded =
                fixture_fsinfo::non_persistent_version_1(fixture_widths, PAGE, 16, 512);
            encoded[VERSION_1_PERSIST_FLAG_OFFSET] = 1;
            let mut managers = vec![DecodedRelativeAddress::Undefined; NUM_FILE_FSM_MANAGERS];
            managers[0] = DecodedRelativeAddress::Defined(RelativeAddress::new(0x0841));
            managers[11] = DecodedRelativeAddress::Defined(RelativeAddress::new(0x1806));
            for &address in &managers {
                let raw = match address {
                    DecodedRelativeAddress::Defined(addr) => Some(addr.get()),
                    DecodedRelativeAddress::Undefined => None,
                };
                fixture_bytes::push_address(&mut encoded, raw, offset_size);
            }
            let info = FileSpaceInfoFields {
                strategy: FileSpaceStrategy::Page,
                persist: true,
                threshold: 16,
                version_1: Some(FileSpaceInfoVersion1Fields {
                    page_size: FileSpacePageSize::try_from(512).unwrap(),
                    page_end_meta_threshold: 0,
                    eoa_pre_fsm: DecodedRelativeAddress::Undefined,
                }),
                manager_addrs: managers,
            }
            .build();
            (encoded, info)
        }
    }
}
