use hdf5_pure_core::__private::{
    BaseAddressExt, FileRange, FileRegion, StoredAddressExt, SuperblockFields,
};
use hdf5_pure_core::{
    BaseAddress, LengthWidth, OffsetWidth, PhysicalAddress, StoredAddress, Superblock,
    SuperblockStatus, SuperblockVersion,
};
use hdf5_pure_format::__private::write;
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, Encode, FormatWidths, HDF5_SIGNATURE, ModernSuperblockLayout,
    SuperblockCandidate, SuperblockCandidateRead, SuperblockLocator,
};
use hdf5_pure_format::FormatError;
use rstest::rstest;
use test_util::superblock::{VERSION_0, VERSION_1, VERSION_2, VERSION_3, v0, v2};
use test_util::widths::Widths;

#[rstest]
#[case::version_two(SuperblockStatus::Two(FLAGS), VERSION_2)]
#[case::version_three(SuperblockStatus::Three(FLAGS), VERSION_3)]
fn writer_encodes_independent_address_and_length_widths(
    #[case] status: SuperblockStatus,
    #[case] version: u8,
    #[values(2, 4, 8)] offsets: u8,
    #[values(2, 4, 8)] lengths: u8,
) {
    let expected = ADDRESSES.fixture(offsets, lengths, version, FLAGS).build();
    let widths = FormatWidths::from_sizes(offsets, lengths).unwrap();
    let layout = ModernSuperblockLayout::new(widths);
    let encoder = write::Superblock::from_fields(
        layout,
        status,
        BaseAddress::new(ADDRESSES.base),
        ADDRESSES.extension.map(StoredAddress::new),
        PhysicalAddress::new(ADDRESSES.eof),
        StoredAddress::new(ADDRESSES.root),
    )
    .unwrap();

    assert_eq!(layout.encoded_size(), expected.len());
    assert_eq!(encoder.encoded_size(), expected.len());
    assert_eq!(encoder.to_bytes().unwrap(), expected);
    let mut output = [0xa5; write::Superblock::MAX_ENCODED_SIZE];
    let written = encoder.write_into(&mut output).unwrap();
    assert_eq!(written, expected.len());
    assert_eq!(&output[..written], expected);
    assert_eq!(&output[written..], vec![0xa5; output.len() - written]);

    let mut decoded = ADDRESSES.superblock(widths, status);
    decoded.checksum = Some(stored_checksum(&expected));
    assert_eq!(parse(&output[..written]).unwrap(), decoded);
}

#[rstest]
#[case::absent(|_marker| None)]
#[case::selected_width_marker(Some)]
#[case::all_bits_set(|_marker| Some(u64::MAX))]
fn writer_encodes_each_undefined_extension_form(
    #[case] extension: fn(u64) -> Option<u64>,
    #[values(2, 4, 8)] offsets: u8,
) {
    let addresses = Addresses {
        extension: None,
        ..ADDRESSES
    };
    let expected = addresses.fixture(offsets, 4, VERSION_2, FLAGS).build();
    let widths = FormatWidths::from_sizes(offsets, 4).unwrap();
    let mut superblock = addresses.superblock(widths, SuperblockStatus::Two(FLAGS));
    let marker = undefined_marker(offsets);
    superblock.superblock_extension_address = extension(marker).map(StoredAddress::new);

    let mut output = [0; write::Superblock::MAX_ENCODED_SIZE];
    let encoder = write::Superblock::new(&superblock).unwrap();
    let written = encoder.write_into(&mut output).unwrap();
    assert_eq!(written, expected.len());
    assert_eq!(&output[..written], expected);
    superblock.superblock_extension_address = Some(StoredAddress::new(marker));
    superblock.checksum = Some(stored_checksum(&expected));
    assert_eq!(parse(&output[..written]).unwrap(), superblock);
}

#[rstest]
#[case::zero(|_marker| 0)]
#[case::largest_defined(|marker| marker - 1)]
fn writer_encodes_defined_address_boundaries(
    #[case] address: fn(u64) -> u64,
    #[values(2, 4, 8)] offsets: u8,
) {
    let value = address(undefined_marker(offsets));
    let addresses = Addresses {
        base: value,
        extension: Some(value),
        eof: value,
        root: value,
    };
    let expected = addresses.fixture(offsets, 8, VERSION_3, FLAGS).build();
    let widths = FormatWidths::from_sizes(offsets, 8).unwrap();
    let mut superblock = addresses.superblock(widths, SuperblockStatus::Three(FLAGS));
    let mut output = [0; write::Superblock::MAX_ENCODED_SIZE];

    let written = write::Superblock::new(&superblock)
        .unwrap()
        .write_into(&mut output)
        .unwrap();
    assert_eq!(written, expected.len());
    assert_eq!(&output[..written], expected);
    superblock.checksum = Some(stored_checksum(&expected));
    assert_eq!(parse(&output[..written]).unwrap(), superblock);
}

#[rstest]
#[case::legacy_zero(SuperblockStatus::Zero(u32::MAX), VERSION_0)]
#[case::legacy_one(SuperblockStatus::One(u32::MAX), VERSION_1)]
fn superblock_encoder_checks_the_version_before_addresses(
    #[case] status: SuperblockStatus,
    #[case] version: u8,
) {
    let mut superblock = ADDRESSES.superblock(FormatWidths::from_sizes(2, 2).unwrap(), status);
    superblock.base_address = BaseAddress::new(u64::MAX);
    assert_eq!(
        write::Superblock::new(&superblock).unwrap_err(),
        FormatError::UnsupportedVersion(version)
    );
}

#[rstest]
#[case::base(|sb: &mut Superblock, address| sb.base_address = BaseAddress::new(address))]
#[case::end_of_file(|sb: &mut Superblock, address| sb.eof_address = address)]
#[case::root(|sb: &mut Superblock, address| sb.root_group_address = StoredAddress::new(address))]
fn superblock_encoder_rejects_undefined_required_addresses(
    #[case] set_address: fn(&mut Superblock, u64),
    #[values(2, 4, 8)] offsets: u8,
) {
    let mut superblock = ADDRESSES.superblock(
        FormatWidths::from_sizes(offsets, 2).unwrap(),
        SuperblockStatus::Two(FLAGS),
    );
    let marker = undefined_marker(offsets);
    set_address(&mut superblock, marker);
    assert_eq!(
        write::Superblock::new(&superblock).unwrap_err(),
        FormatError::DefinedAddressIsUndefined {
            address: marker,
            offset_size: offsets
        }
    );
}

#[rstest]
#[case::base(|sb: &mut Superblock, address| sb.base_address = BaseAddress::new(address))]
#[case::extension(|sb: &mut Superblock, address| sb.superblock_extension_address = Some(StoredAddress::new(address)))]
#[case::end_of_file(|sb: &mut Superblock, address| sb.eof_address = address)]
#[case::root(|sb: &mut Superblock, address| sb.root_group_address = StoredAddress::new(address))]
fn superblock_encoder_rejects_addresses_too_large_for_their_width(
    #[case] set_address: fn(&mut Superblock, u64),
    #[values(2, 4)] offsets: u8,
) {
    let mut superblock = ADDRESSES.superblock(
        FormatWidths::from_sizes(offsets, 8).unwrap(),
        SuperblockStatus::Three(FLAGS),
    );
    let address = undefined_marker(offsets) + 1;
    set_address(&mut superblock, address);
    assert_eq!(
        write::Superblock::new(&superblock).unwrap_err(),
        FormatError::AddressTooLarge {
            address,
            offset_size: offsets
        }
    );
}

#[rstest]
#[case::base(
    Some(u64::MAX),
    Some(0x1_0100),
    Some(0x1_0200),
    Some(0x1_0300),
    u64::MAX
)]
#[case::extension(None, Some(0x1_0100), Some(0x1_0200), Some(0x1_0300), 0x1_0100)]
#[case::end_of_file(None, None, Some(0x1_0200), Some(0x1_0300), 0x1_0200)]
fn superblock_encoder_reports_the_first_invalid_address_in_wire_order(
    #[case] base: Option<u64>,
    #[case] extension: Option<u64>,
    #[case] eof: Option<u64>,
    #[case] root: Option<u64>,
    #[case] address: u64,
) {
    let widths = FormatWidths::from_sizes(2, 8).unwrap();
    let superblock = Addresses {
        base: base.unwrap_or(ADDRESSES.base),
        extension: extension.or(ADDRESSES.extension),
        eof: eof.unwrap_or(ADDRESSES.eof),
        root: root.unwrap_or(ADDRESSES.root),
    }
    .superblock(widths, SuperblockStatus::Two(FLAGS));
    assert_eq!(
        write::Superblock::new(&superblock).unwrap_err(),
        FormatError::AddressTooLarge {
            address,
            offset_size: 2
        }
    );
}

#[rstest]
#[case::two_byte_offsets(2)]
#[case::four_byte_offsets(4)]
#[case::eight_byte_offsets(8)]
fn writer_preserves_every_short_destination_and_guards_on_retry(#[case] offsets: u8) {
    let expected = ADDRESSES.fixture(offsets, 4, VERSION_3, FLAGS).build();
    let widths = FormatWidths::from_sizes(offsets, 4).unwrap();
    let superblock = ADDRESSES.superblock(widths, SuperblockStatus::Three(FLAGS));
    let encoder = write::Superblock::new(&superblock).unwrap();
    let required = expected.len();
    let original = [0xa5; write::Superblock::MAX_ENCODED_SIZE + 2];
    let mut output = original;
    for available in 0..required {
        assert_eq!(
            encoder.write_into(&mut output[1..1 + available]),
            Err(FormatError::UnexpectedEof {
                expected: required,
                available
            }),
            "destination length {available}"
        );
        assert_eq!(output, original);
    }
    assert_eq!(encoder.write_into(&mut output[1..]).unwrap(), required);
    assert_eq!(output[0], 0xa5);
    assert_eq!(&output[1..1 + required], expected);
    assert_eq!(output[1 + required..], original[1 + required..]);
}

#[rstest]
#[case::version_two(VERSION_2, SuperblockStatus::Two(FLAGS))]
#[case::version_three(VERSION_3, SuperblockStatus::Three(FLAGS))]
fn parser_applies_the_configured_checksum_verification(
    #[case] version: u8,
    #[case] status: SuperblockStatus,
) {
    let mut fixture = ADDRESSES.fixture(4, 2, version, FLAGS).build();
    let computed = stored_checksum(&fixture);
    *fixture.last_mut().unwrap() ^= 0xff;
    let stored = computed ^ 0xff00_0000;

    #[cfg(feature = "checksum")]
    {
        let _ = status;
        assert_eq!(
            parse(&fixture),
            Err(FormatError::ChecksumMismatch {
                expected: stored,
                computed
            })
        );
    }
    #[cfg(not(feature = "checksum"))]
    {
        let mut expected = ADDRESSES.superblock(FormatWidths::from_sizes(4, 2).unwrap(), status);
        expected.checksum = Some(stored);
        assert_eq!(parse(&fixture).unwrap(), expected);
    }
}

#[rstest]
#[case::version_0(SuperblockVersion::Zero)]
#[case::version_1(SuperblockVersion::One)]
#[case::version_2(SuperblockVersion::Two)]
#[case::version_3(SuperblockVersion::Three)]
fn decode_prefix_and_frame_decode_every_version_and_independent_widths(
    #[case] version: SuperblockVersion,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let (encoded, expected) = encoded_superblock(version, widths);

    let parsed = Superblock::decode_prefix(&encoded, ()).unwrap();
    assert_eq!(parsed.consumed(), encoded.len());
    assert_eq!(parsed.into_value(), expected);
    assert_eq!(Superblock::decode_frame(&encoded, ()), Ok(expected));
}

#[rstest]
#[case::version_0(SuperblockVersion::Zero)]
#[case::version_1(SuperblockVersion::One)]
#[case::version_2(SuperblockVersion::Two)]
#[case::version_3(SuperblockVersion::Three)]
fn decode_prefix_ignores_trailing_bytes_and_decode_frame_rejects_them(
    #[case] version: SuperblockVersion,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let (encoded, expected) = encoded_superblock(version, widths);
    let with_tail = [encoded.as_slice(), &[0xde, 0xad, 0xbe, 0xef]].concat();

    let parsed = Superblock::decode_prefix(&with_tail, ()).unwrap();
    assert_eq!(parsed.consumed(), encoded.len());
    assert_eq!(parsed.into_value(), expected);

    assert_eq!(
        Superblock::decode_frame(&with_tail, ()),
        Err(FormatError::TrailingMetadataBytes {
            consumed: encoded.len(),
            frame_len: with_tail.len(),
        })
    );
}

#[rstest]
#[case::empty(0, 8)]
#[case::mid_signature(7, 8)]
#[case::missing_version(8, 9)]
fn decode_prefix_and_frame_reject_truncated_signature_and_version(
    #[case] available: usize,
    #[case] expected: usize,
) {
    let (encoded, _) = encoded_superblock(
        SuperblockVersion::Three,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    );
    let truncated = &encoded[..available];
    let err = FormatError::UnexpectedEof {
        expected,
        available,
    };
    assert_eq!(Superblock::decode_prefix(truncated, ()), Err(err.clone()));
    assert_eq!(Superblock::decode_frame(truncated, ()), Err(err));
}

#[rstest]
#[case::v0_version_fields(SuperblockVersion::Zero, 10, 13)]
#[case::v0_offset_width(SuperblockVersion::Zero, 13, 14)]
#[case::v0_length_width(SuperblockVersion::Zero, 14, 15)]
#[case::v0_body(SuperblockVersion::Zero, 20, 66)]
#[case::v0_root_entry(SuperblockVersion::Zero, 65, 66)]
#[case::v1_version_fields(SuperblockVersion::One, 12, 13)]
#[case::v1_offset_width(SuperblockVersion::One, 13, 14)]
#[case::v1_length_width(SuperblockVersion::One, 14, 15)]
#[case::v1_body(SuperblockVersion::One, 24, 70)]
#[case::v1_root_entry(SuperblockVersion::One, 69, 70)]
#[case::v2_offset_width(SuperblockVersion::Two, 9, 10)]
#[case::v2_length_width(SuperblockVersion::Two, 10, 11)]
#[case::v2_body(SuperblockVersion::Two, 15, 24)]
#[case::v2_missing_checksum(SuperblockVersion::Two, 20, 24)]
#[case::v2_partial_checksum(SuperblockVersion::Two, 23, 24)]
#[case::v3_offset_width(SuperblockVersion::Three, 9, 10)]
#[case::v3_length_width(SuperblockVersion::Three, 10, 11)]
#[case::v3_body(SuperblockVersion::Three, 15, 24)]
#[case::v3_missing_checksum(SuperblockVersion::Three, 20, 24)]
#[case::v3_partial_checksum(SuperblockVersion::Three, 23, 24)]
fn decode_prefix_and_frame_reject_truncated_widths_body_and_checksum(
    #[case] version: SuperblockVersion,
    #[case] available: usize,
    #[case] expected: usize,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Two,
        lengths: LengthWidth::Eight,
    };
    let (encoded, _) = encoded_superblock(version, widths);
    let truncated = &encoded[..available];
    let err = FormatError::UnexpectedEof {
        expected,
        available,
    };
    assert_eq!(Superblock::decode_prefix(truncated, ()), Err(err.clone()));
    assert_eq!(Superblock::decode_frame(truncated, ()), Err(err));
}

#[rstest]
#[case::version_4(4)]
#[case::version_255(255)]
fn decode_prefix_and_frame_check_version_before_remaining_bytes(#[case] version: u8) {
    let mut input = [0u8; 9];
    input[..HDF5_SIGNATURE.len()].copy_from_slice(&HDF5_SIGNATURE);
    input[HDF5_SIGNATURE.len()] = version;

    assert_eq!(
        Superblock::decode_prefix(&input, ()),
        Err(FormatError::UnsupportedVersion(version))
    );
    assert_eq!(
        Superblock::decode_frame(&input, ()),
        Err(FormatError::UnsupportedVersion(version))
    );
}

#[test]
fn decode_prefix_and_frame_check_signature_before_version() {
    let mut input = [0u8; 9];
    input[HDF5_SIGNATURE.len()] = 99;

    assert_eq!(
        Superblock::decode_prefix(&input, ()),
        Err(FormatError::SignatureNotFound)
    );
    assert_eq!(
        Superblock::decode_frame(&input, ()),
        Err(FormatError::SignatureNotFound)
    );
}

#[rstest]
#[case::v0_invalid_offset(SuperblockVersion::Zero, 13, 3, 15, FormatError::InvalidOffsetSize(3))]
#[case::v0_invalid_length(
    SuperblockVersion::Zero,
    14,
    16,
    15,
    FormatError::InvalidLengthSize(16)
)]
#[case::v1_invalid_offset(SuperblockVersion::One, 13, 0, 15, FormatError::InvalidOffsetSize(0))]
#[case::v1_invalid_length(SuperblockVersion::One, 14, 5, 15, FormatError::InvalidLengthSize(5))]
#[case::v2_invalid_offset(SuperblockVersion::Two, 9, 3, 11, FormatError::InvalidOffsetSize(3))]
#[case::v2_invalid_length(SuperblockVersion::Two, 10, 0, 11, FormatError::InvalidLengthSize(0))]
#[case::v3_invalid_offset(
    SuperblockVersion::Three,
    9,
    16,
    11,
    FormatError::InvalidOffsetSize(16)
)]
#[case::v3_invalid_length(SuperblockVersion::Three, 10, 5, 11, FormatError::InvalidLengthSize(5))]
fn decode_prefix_and_frame_check_widths_before_body_bytes(
    #[case] version: SuperblockVersion,
    #[case] width_at: usize,
    #[case] width: u8,
    #[case] prefix_len: usize,
    #[case] expected: FormatError,
) {
    let (mut encoded, _) = encoded_superblock(
        version,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
    );
    encoded[width_at] = width;
    let truncated = &encoded[..prefix_len];

    assert_eq!(
        Superblock::decode_prefix(truncated, ()),
        Err(expected.clone())
    );
    assert_eq!(Superblock::decode_frame(truncated, ()), Err(expected));
}

#[rstest]
#[case::version_0(SuperblockVersion::Zero)]
#[case::version_1(SuperblockVersion::One)]
fn decode_prefix_and_frame_reject_zero_group_leaf_node_k(#[case] version: SuperblockVersion) {
    let builder = v0::Superblock::new(Widths::EIGHT).group_leaf_node_k(0);
    let encoded = match version {
        SuperblockVersion::One => builder.version_1(),
        _ => builder,
    }
    .build();

    assert_eq!(
        Superblock::decode_prefix(&encoded, ()),
        Err(FormatError::InvalidGroupLeafNodeK)
    );
    assert_eq!(
        Superblock::decode_frame(&encoded, ()),
        Err(FormatError::InvalidGroupLeafNodeK)
    );
    assert_eq!(
        Superblock::decode_prefix(&encoded[..20], ()),
        Err(FormatError::UnexpectedEof {
            expected: encoded.len(),
            available: 20,
        })
    );
}

#[rstest]
#[case::version_2(SuperblockVersion::Two)]
#[case::version_3(SuperblockVersion::Three)]
fn decode_prefix_and_frame_apply_configured_checksum_handling(#[case] version: SuperblockVersion) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    let (mut encoded, mut expected) = encoded_superblock(version, widths);
    let computed = stored_checksum(&encoded);
    *encoded.last_mut().unwrap() ^= 0xff;
    let stored = computed ^ 0xff00_0000;
    let with_tail = [encoded.as_slice(), &[0x55, 0xaa]].concat();

    #[cfg(feature = "checksum")]
    {
        let _ = &mut expected;
        let err = FormatError::ChecksumMismatch {
            expected: stored,
            computed,
        };
        assert_eq!(Superblock::decode_prefix(&encoded, ()), Err(err.clone()));
        assert_eq!(Superblock::decode_prefix(&with_tail, ()), Err(err.clone()));
        assert_eq!(Superblock::decode_frame(&encoded, ()), Err(err));
    }
    #[cfg(not(feature = "checksum"))]
    {
        expected.checksum = Some(stored);
        let parsed = Superblock::decode_prefix(&with_tail, ()).unwrap();
        assert_eq!(parsed.consumed(), encoded.len());
        assert_eq!(parsed.into_value(), expected);
        assert_eq!(Superblock::decode_frame(&encoded, ()), Ok(expected));
    }
}

#[test]
fn superblock_ref_preserves_physical_insufficient_region_diagnostics() {
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let (v0_encoded, v0_expected) = encoded_superblock(SuperblockVersion::Zero, widths);
    let base_offset = 512u64;
    let full_range =
        FileRange::new(PhysicalAddress::new(base_offset), v0_encoded.len() as u64).unwrap();
    let full_region = FileRegion::new(full_range, &v0_encoded).unwrap();
    let locator = SuperblockLocator::new();
    let first_range = locator.parse_range().unwrap();
    let SuperblockCandidate::Absent(at_512) = locator
        .parse(SuperblockCandidateRead::Bytes(
            FileRegion::new(first_range, &[0; SuperblockLocator::CANDIDATE_LEN]).unwrap(),
        ))
        .unwrap()
    else {
        panic!("expected candidate at 0 to be absent");
    };
    let SuperblockCandidate::Present(signature) = at_512
        .parse(SuperblockCandidateRead::Bytes(full_region))
        .unwrap()
    else {
        panic!("expected signature at {base_offset}");
    };
    let superblock_ref = signature.parse(full_region).unwrap();
    assert_eq!(superblock_ref.parse_range(), full_range);
    assert_eq!(superblock_ref.parse(full_region), Ok((v0_expected, widths)));

    let short_len = v0_encoded.len() - 1;
    let short_region = FileRegion::new(
        FileRange::new(PhysicalAddress::new(base_offset), short_len as u64).unwrap(),
        &v0_encoded[..short_len],
    )
    .unwrap();
    assert_eq!(
        superblock_ref.parse(short_region),
        Err(FormatError::InsufficientRegion {
            required_start: base_offset,
            required_length: v0_encoded.len() as u64,
            provided_start: base_offset,
            provided_length: short_len as u64,
        })
    );

    let mut mutated_to_v1 = v0_encoded.clone();
    mutated_to_v1[HDF5_SIGNATURE.len()] = VERSION_1;
    let mutated_region = FileRegion::new(full_range, &mutated_to_v1).unwrap();
    assert_eq!(
        Superblock::decode_prefix(&mutated_to_v1, ()),
        Err(FormatError::UnexpectedEof {
            expected: v0_encoded.len() + 4,
            available: v0_encoded.len(),
        })
    );
    assert_eq!(
        superblock_ref.parse(mutated_region),
        Err(FormatError::InsufficientRegion {
            required_start: base_offset,
            required_length: (v0_encoded.len() + 4) as u64,
            provided_start: base_offset,
            provided_length: v0_encoded.len() as u64,
        })
    );
}

fn encoded_superblock(version: SuperblockVersion, widths: FormatWidths) -> (Vec<u8>, Superblock) {
    let fixture_widths = Widths::new(
        usize::from(widths.offsets.get()),
        usize::from(widths.lengths.get()),
    );
    let undefined = StoredAddress::new(undefined_marker(widths.offsets.get()));
    match version {
        SuperblockVersion::Zero | SuperblockVersion::One => {
            let builder = v0::Superblock::new(fixture_widths)
                .consistency_flags(u32::from(FLAGS))
                .indexed_storage_internal_node_k(64)
                .base_address(ADDRESSES.base)
                .eof_address(ADDRESSES.eof)
                .root_group(0, ADDRESSES.root);
            let encoded = match version {
                SuperblockVersion::One => builder.version_1(),
                _ => builder,
            }
            .build();
            let status = match version {
                SuperblockVersion::Zero => SuperblockStatus::Zero(u32::from(FLAGS)),
                _ => SuperblockStatus::One(u32::from(FLAGS)),
            };
            let expected = SuperblockFields {
                status,
                offset_size: widths.offsets,
                length_size: widths.lengths,
                base_address: BaseAddress::new(ADDRESSES.base),
                eof_address: ADDRESSES.eof,
                root_group_address: StoredAddress::new(ADDRESSES.root),
                group_leaf_node_k: Some(4),
                group_internal_node_k: Some(16),
                indexed_storage_internal_node_k: (version == SuperblockVersion::One).then_some(64),
                free_space_address: Some(undefined),
                driver_info_address: Some(undefined),
                superblock_extension_address: None,
                checksum: None,
            }
            .build();
            (encoded, expected)
        }
        SuperblockVersion::Two | SuperblockVersion::Three => {
            let encoded = ADDRESSES
                .fixture(
                    widths.offsets.get(),
                    widths.lengths.get(),
                    version.get(),
                    FLAGS,
                )
                .build();
            let status = match version {
                SuperblockVersion::Two => SuperblockStatus::Two(FLAGS),
                _ => SuperblockStatus::Three(FLAGS),
            };
            let mut expected = ADDRESSES.superblock(widths, status);
            expected.checksum = Some(stored_checksum(&encoded));
            (encoded, expected)
        }
    }
}

fn parse(bytes: &[u8]) -> Result<Superblock, FormatError> {
    let range = FileRange::new(PhysicalAddress::new(0), bytes.len() as u64)?;
    let region = FileRegion::new(range, bytes)?;
    let candidate = SuperblockLocator::new().parse(SuperblockCandidateRead::Bytes(region))?;
    let SuperblockCandidate::Present(signature) = candidate else {
        return Err(FormatError::SignatureNotFound);
    };
    signature
        .parse(region)?
        .parse(region)
        .map(|(superblock, _)| superblock)
}

fn stored_checksum(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(*bytes.last_chunk().unwrap())
}

fn undefined_marker(width: u8) -> u64 {
    u64::MAX >> (u64::BITS - 8 * u32::from(width))
}

#[derive(Clone, Copy)]
struct Addresses {
    base: u64,
    extension: Option<u64>,
    eof: u64,
    root: u64,
}

impl Addresses {
    fn fixture(self, offsets: u8, lengths: u8, version: u8, flags: u8) -> v2::Superblock {
        let fixture = v2::Superblock::new(Widths::new(usize::from(offsets), usize::from(lengths)))
            .version(version)
            .consistency_flags(flags)
            .base_address(self.base)
            .eof_address(self.eof)
            .root_header_address(self.root);
        match self.extension {
            Some(extension) => fixture.extension_address(extension),
            None => fixture,
        }
    }

    fn superblock(self, widths: FormatWidths, status: SuperblockStatus) -> Superblock {
        SuperblockFields {
            status,
            offset_size: widths.offsets,
            length_size: widths.lengths,
            base_address: BaseAddress::new(self.base),
            superblock_extension_address: self.extension.map(StoredAddress::new),
            eof_address: self.eof,
            root_group_address: StoredAddress::new(self.root),
            group_leaf_node_k: None,
            group_internal_node_k: None,
            indexed_storage_internal_node_k: None,
            free_space_address: None,
            driver_info_address: None,
            checksum: None,
        }
        .build()
    }
}

const FLAGS: u8 = 0xa5;
const ADDRESSES: Addresses = Addresses {
    base: 512,
    extension: Some(64),
    eof: 4096,
    root: 96,
};
