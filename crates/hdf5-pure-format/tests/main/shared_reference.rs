use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::{LengthWidth, OffsetWidth, StoredAddress};
use hdf5_pure_format::__private::{
    DecodePrefix, Encode, FormatWidths, MessageFlags, MessageRecordLayout, PreparedSharedReference,
    ShareableMessageType, SharedLocation, SharedMessageRef,
};
use hdf5_pure_format::FormatError;
use rstest::rstest;
use test_util::object_header::v2::{self, HeaderFlags};
use test_util::object_header::{Message, MessageFlags as FixtureFlags, MessageType as FixtureType};
use test_util::shared_message::Reference;
use test_util::widths::Widths;

#[rstest]
fn a_version_1_reference_consumes_its_reserved_bytes_and_both_addresses(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let reference = Reference::SymbolTableEntry {
        type_byte: 0xa5,
        local_heap_address: 0x1111,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    let (decoded, consumed) = decode_before_tail(&reference, widths);
    assert_eq!(
        consumed,
        8 + usize::from(lengths.get()) + usize::from(offsets.get())
    );
    assert_eq!(consumed, reference.len());
    assert_eq!(
        decoded,
        SharedMessageRef {
            version: 1,
            ref_type: COMMITTED,
            location: SharedLocation::ObjectHeader(StoredAddress::new(ADDRESS)),
        }
    );
}

#[rstest]
#[case::version_2_type_0(2, 0)]
#[case::version_2_committed(2, COMMITTED)]
#[case::version_3_committed(3, COMMITTED)]
#[case::version_3_type_3(3, 3)]
fn an_address_reference_consumes_its_header_and_address(
    #[case] version: u8,
    #[case] ref_type: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let reference = Reference::ObjectHeader {
        version,
        ref_type,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    let (decoded, consumed) = decode_before_tail(&reference, widths);
    assert_eq!(consumed, 2 + usize::from(offsets.get()));
    assert_eq!(consumed, reference.len());
    assert_eq!(
        decoded,
        SharedMessageRef {
            version,
            ref_type,
            location: SharedLocation::ObjectHeader(StoredAddress::new(ADDRESS)),
        }
    );
}

#[rstest]
#[case::version_2(2)]
#[case::version_3(3)]
fn a_heap_reference_consumes_its_header_and_heap_id(
    #[case] version: u8,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let reference = Reference::Heap {
        version,
        ref_type: HEAP,
        heap_id: HEAP_ID,
    }
    .build(fixture_widths(widths));
    let (decoded, consumed) = decode_before_tail(&reference, widths);
    assert_eq!(consumed, 10);
    assert_eq!(consumed, reference.len());
    assert_eq!(
        decoded,
        SharedMessageRef {
            version,
            ref_type: HEAP,
            location: SharedLocation::SohmHeap(HEAP_ID),
        }
    );
}

#[rstest]
#[case::in_the_reserved_bytes(5)]
#[case::in_the_address(13)]
fn a_truncated_version_1_reference_reports_its_whole_extent(#[case] available: usize) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Two,
    };
    let reference = Reference::SymbolTableEntry {
        type_byte: 0,
        local_heap_address: 0x1111,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    assert_eq!(
        SharedMessageRef::decode_prefix(&reference[..available], widths).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: reference.len(),
            available,
        }
    );
}

#[rstest]
fn a_prepared_version_1_reference_matches_independent_bytes(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let name_offset = u64::MAX >> (64 - 8 * u32::from(lengths.get()));
    let prepared = PreparedSharedReference::symbol_table_entry(
        widths,
        name_offset,
        StoredAddress::new(ADDRESS),
    )
    .unwrap();
    let expected = Reference::SymbolTableEntry {
        type_byte: 0,
        local_heap_address: name_offset,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    assert_prepared_reference(
        &prepared,
        &expected,
        widths,
        &SharedMessageRef {
            version: 1,
            ref_type: COMMITTED,
            location: SharedLocation::ObjectHeader(StoredAddress::new(ADDRESS)),
        },
    );
}

#[rstest]
#[case::two_bytes(OffsetWidth::Two, 0xfffe)]
#[case::four_bytes(OffsetWidth::Four, 0xffff_fffe)]
#[case::eight_bytes(OffsetWidth::Eight, u64::MAX - 1)]
fn a_prepared_version_2_reference_matches_independent_bytes(
    #[case] offsets: OffsetWidth,
    #[case] address: u64,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Four,
    };
    let prepared =
        PreparedSharedReference::object_header(offsets, StoredAddress::new(address)).unwrap();
    let expected = Reference::ObjectHeader {
        version: 2,
        ref_type: COMMITTED,
        address,
    }
    .build(fixture_widths(widths));
    assert_prepared_reference(
        &prepared,
        &expected,
        widths,
        &SharedMessageRef {
            version: 2,
            ref_type: COMMITTED,
            location: SharedLocation::ObjectHeader(StoredAddress::new(address)),
        },
    );
}

#[rstest]
fn a_prepared_version_3_reference_matches_independent_bytes(
    #[values(OffsetWidth::Two, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    let widths = FormatWidths {
        offsets,
        lengths: LengthWidth::Two,
    };
    let expected = Reference::Heap {
        version: 3,
        ref_type: HEAP,
        heap_id: HEAP_ID,
    }
    .build(fixture_widths(widths));
    assert_prepared_reference(
        &PreparedSharedReference::heap(HEAP_ID),
        &expected,
        widths,
        &SharedMessageRef {
            version: 3,
            ref_type: HEAP,
            location: SharedLocation::SohmHeap(HEAP_ID),
        },
    );
}

#[rstest]
#[case::two_byte_address(
    PreparedSharedReference::object_header(OffsetWidth::Two, StoredAddress::new(0x1_0000)),
    FormatError::AddressTooLarge { address: 0x1_0000, offset_size: 2 }
)]
#[case::four_byte_undefined_address(
    PreparedSharedReference::object_header(OffsetWidth::Four, StoredAddress::new(0xffff_ffff)),
    FormatError::DefinedAddressIsUndefined { address: 0xffff_ffff, offset_size: 4 }
)]
#[case::two_byte_name_offset(
    PreparedSharedReference::symbol_table_entry(
        FormatWidths { offsets: OffsetWidth::Eight, lengths: LengthWidth::Two },
        0x1_0000,
        StoredAddress::new(ADDRESS),
    ),
    FormatError::LengthTooLarge { length: 0x1_0000, length_size: 2 }
)]
#[case::version_1_undefined_address(
    PreparedSharedReference::symbol_table_entry(
        FormatWidths { offsets: OffsetWidth::Two, lengths: LengthWidth::Eight },
        0,
        StoredAddress::new(0xffff),
    ),
    FormatError::DefinedAddressIsUndefined { address: 0xffff, offset_size: 2 }
)]
fn reference_preparation_rejects_out_of_range_and_undefined_values(
    #[case] prepared: Result<PreparedSharedReference, FormatError>,
    #[case] expected: FormatError,
) {
    assert_eq!(prepared.unwrap_err(), expected);
}

#[rstest]
#[case::dataspace(
    ShareableMessageType::Dataspace,
    FixtureType::DATASPACE,
    HeaderFlags::TRACKS_CREATION_ORDER
)]
#[case::datatype(
    ShareableMessageType::Datatype,
    FixtureType::DATATYPE,
    HeaderFlags::default()
)]
#[case::fill_value_old(
    ShareableMessageType::FillValueOld,
    FixtureType::FILL_VALUE_OLD,
    HeaderFlags::default()
)]
#[case::fill_value(
    ShareableMessageType::FillValue,
    FixtureType::FILL_VALUE,
    HeaderFlags::default()
)]
#[case::filter_pipeline(
    ShareableMessageType::FilterPipeline,
    FixtureType::FILTER_PIPELINE,
    HeaderFlags::default()
)]
#[case::attribute(
    ShareableMessageType::Attribute,
    FixtureType::ATTRIBUTE,
    HeaderFlags::TRACKS_CREATION_ORDER
)]
fn a_placed_reference_keeps_its_message_type_and_shared_flag(
    #[case] message_type: ShareableMessageType,
    #[case] fixture_type: FixtureType,
    #[case] header_flags: HeaderFlags,
) {
    let widths = FormatWidths {
        offsets: OffsetWidth::Four,
        lengths: LengthWidth::Eight,
    };
    let reference =
        PreparedSharedReference::object_header(widths.offsets, StoredAddress::new(ADDRESS))
            .unwrap();
    let creation_index = 0x0102;
    let record = MessageRecordLayout::from_header_flags(header_flags.0)
        .prepare_shared_record(
            message_type,
            MessageFlags::CONSTANT,
            creation_index,
            reference,
        )
        .unwrap();
    let body = Reference::ObjectHeader {
        version: 2,
        ref_type: COMMITTED,
        address: ADDRESS,
    }
    .build(fixture_widths(widths));
    let expected = v2::message_record(
        &Message::new(fixture_type, &body)
            .with_flags(FixtureFlags::CONSTANT | FixtureFlags::SHARED)
            .with_creation_order(creation_index),
        header_flags,
    );
    assert_eq!(record.encoded_size(), expected.len());
    assert_eq!(record.to_bytes().unwrap(), expected);
}

#[test]
fn shared_record_preparation_rejects_flags_that_forbid_sharing() {
    let Err(error) = MessageRecordLayout::PLAIN.prepare_shared_record(
        ShareableMessageType::Datatype,
        MessageFlags::CONSTANT | MessageFlags::FORBID_SHARING,
        0,
        PreparedSharedReference::heap(HEAP_ID),
    ) else {
        panic!("expected the flags to forbid sharing");
    };
    assert_eq!(
        error,
        FormatError::SharedMessageForbidsSharing {
            message_type: 0x0003,
            flags: 0x05
        }
    );
}

fn assert_prepared_reference(
    prepared: &PreparedSharedReference,
    expected: &[u8],
    widths: FormatWidths,
    decoded: &SharedMessageRef,
) {
    let len = expected.len();
    assert_eq!(prepared.encoded_len(), len);
    assert_eq!(prepared.to_bytes(), expected);
    let mut output = vec![0xa5; len + 2];
    for available in [0, len - 1] {
        assert_eq!(
            prepared
                .encode_into(&mut output[1..1 + available])
                .map_err(FormatError::from),
            Err(FormatError::UnexpectedEof {
                expected: len,
                available
            }),
        );
        assert_eq!(output, vec![0xa5; len + 2]);
    }
    assert_eq!(prepared.encode_into(&mut output[1..]).unwrap(), len);
    assert_eq!(output[0], 0xa5);
    assert_eq!(&output[1..=len], expected);
    assert_eq!(output[len + 1], 0xa5);
    assert_eq!(
        decode_before_tail(&prepared.to_bytes(), widths),
        (decoded.clone(), prepared.encoded_len())
    );
}

fn decode_before_tail(reference: &[u8], widths: FormatWidths) -> (SharedMessageRef, usize) {
    let input = [reference, TAIL.as_slice()].concat();
    SharedMessageRef::decode_prefix(&input, widths)
        .unwrap()
        .into_parts()
}

fn fixture_widths(FormatWidths { offsets, lengths }: FormatWidths) -> Widths {
    Widths::new(usize::from(offsets.get()), usize::from(lengths.get()))
}

const ADDRESS: u64 = 0x1234;
const HEAP_ID: [u8; 8] = [0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44];
const TAIL: [u8; 5] = [0xa5, 0x5a, 0x00, 0x7e, 0xff];
// Section `subsec_fmt4_dataobject_hdr_msg`, version 4.0, assigns type 1 to the shared-message heap
// and type 2 to another object header.
const HEAP: u8 = 1;
const COMMITTED: u8 = 2;
