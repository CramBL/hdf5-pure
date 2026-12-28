use core::num::NonZeroU16;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{FormatError, LengthWidth, PhysicalAddress};
use hdf5_pure_format::__private::{
    DecodeFrame as _, DecodePrefix as _, GlobalHeapCollection, GlobalHeapCollectionLocator,
    GlobalHeapMemberHeader, GlobalHeapMemberHeaderContext,
};
use rstest::rstest;
use test_util::conformance::FrameSpec;

use crate::conformance;

#[rstest]
#[case::two_byte_lengths(LengthWidth::Two, 4096)]
#[case::four_byte_lengths(LengthWidth::Four, 8192)]
#[case::eight_byte_lengths(LengthWidth::Eight, 16_384)]
fn collection_header_decodes_padded_span_and_checks_trailing_bytes(
    #[case] lengths: LengthWidth,
    #[case] size: u64,
) {
    let address = PhysicalAddress::new(512);
    let locator = GlobalHeapCollectionLocator::new(address, lengths);
    let header = collection_header_bytes(lengths, size);

    let collection = GlobalHeapCollection::decode_frame(&header, locator).unwrap();
    assert_eq!(collection.range(), FileRange::new(address, size).unwrap());
    assert_eq!(collection.lengths(), lengths);
    assert_eq!(
        collection.members_start(),
        PhysicalAddress::new(512 + HEADER_LEN as u64)
    );

    conformance::assert_decode_prefix_roundtrip(
        &header,
        locator,
        &[0xde, 0xad, 0xbe, 0xef],
        &collection,
    );
    conformance::assert_decode_frame_roundtrip(
        &header,
        locator,
        &[0xde, 0xad, 0xbe, 0xef],
        &collection,
    );
}

#[rstest]
#[case::two_byte_lengths(LengthWidth::Two)]
#[case::four_byte_lengths(LengthWidth::Four)]
#[case::eight_byte_lengths(LengthWidth::Eight)]
fn collection_header_rejects_truncated_input(#[case] lengths: LengthWidth) {
    let locator = GlobalHeapCollectionLocator::new(PhysicalAddress::new(64), lengths);
    let header = collection_header_bytes(lengths, 4096);
    let frame = FrameSpec::new(&header);

    conformance::assert_decode_prefix_truncated::<GlobalHeapCollection, _, _>(
        &frame,
        locator,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: HEADER_LEN,
                    available,
                }
            );
        },
    );
    conformance::assert_decode_frame_truncated::<GlobalHeapCollection, _, _>(
        &frame,
        locator,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: HEADER_LEN,
                    available,
                }
            );
        },
    );
}

#[test]
fn collection_header_rejects_invalid_signature_and_version() {
    let locator = GlobalHeapCollectionLocator::new(PhysicalAddress::new(64), LengthWidth::Eight);
    let header = collection_header_bytes(LengthWidth::Eight, 4096);
    let frame = FrameSpec::new(&header);

    frame.check_bad_signature(0, b"X", |mutated| {
        assert_eq!(
            GlobalHeapCollection::decode_prefix(mutated, locator).unwrap_err(),
            FormatError::InvalidGlobalHeapSignature
        );
        assert_eq!(
            GlobalHeapCollection::decode_frame(mutated, locator).unwrap_err(),
            FormatError::InvalidGlobalHeapSignature
        );
    });
    frame.check_bad_versions(4, [0, 2, 255], |version, mutated| {
        assert_eq!(
            GlobalHeapCollection::decode_prefix(mutated, locator).unwrap_err(),
            FormatError::InvalidGlobalHeapVersion(version)
        );
        assert_eq!(
            GlobalHeapCollection::decode_frame(mutated, locator).unwrap_err(),
            FormatError::InvalidGlobalHeapVersion(version)
        );
    });
}

#[rstest]
#[case::two_byte_undersized(
    LengthWidth::Two,
    4088,
    FormatError::GlobalHeapCollectionTooSmall { collection_address: 128, size: 4088 }
)]
#[case::four_byte_undersized(
    LengthWidth::Four,
    4095,
    FormatError::GlobalHeapCollectionTooSmall { collection_address: 128, size: 4095 }
)]
#[case::eight_byte_undersized(
    LengthWidth::Eight,
    0,
    FormatError::GlobalHeapCollectionTooSmall { collection_address: 128, size: 0 }
)]
#[case::two_byte_unaligned(
    LengthWidth::Two,
    4100,
    FormatError::UnalignedGlobalHeapCollection { collection_address: 128, size: 4100 }
)]
#[case::four_byte_unaligned(
    LengthWidth::Four,
    4097,
    FormatError::UnalignedGlobalHeapCollection { collection_address: 128, size: 4097 }
)]
#[case::eight_byte_unaligned(
    LengthWidth::Eight,
    4102,
    FormatError::UnalignedGlobalHeapCollection { collection_address: 128, size: 4102 }
)]
fn collection_header_rejects_undersized_and_unaligned_collection_sizes(
    #[case] lengths: LengthWidth,
    #[case] size: u64,
    #[case] expected: FormatError,
) {
    let locator = GlobalHeapCollectionLocator::new(PhysicalAddress::new(128), lengths);
    let header = collection_header_bytes(lengths, size);
    assert_eq!(
        GlobalHeapCollection::decode_prefix(&header, locator).unwrap_err(),
        expected
    );
    assert_eq!(
        GlobalHeapCollection::decode_frame(&header, locator).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::two_byte_lengths(LengthWidth::Two)]
#[case::four_byte_lengths(LengthWidth::Four)]
#[case::eight_byte_lengths(LengthWidth::Eight)]
fn member_header_decodes_live_object_without_payload(#[case] lengths: LengthWidth) {
    let collection = decoded_collection(512, lengths, 4096);
    let member_address = collection.members_start();
    let context = GlobalHeapMemberHeaderContext::new(collection, member_address).unwrap();
    let header = member_header_bytes(lengths, 3, 7, 13);

    let decoded = GlobalHeapMemberHeader::decode_frame(&header, context).unwrap();
    let GlobalHeapMemberHeader::Object(object) = decoded else {
        panic!("expected live member object, got {decoded:?}");
    };
    assert_eq!(object.index(), NonZeroU16::new(3).unwrap());
    assert_eq!(object.reference_count(), 7);
    assert_eq!(
        object.range(),
        FileRange::new(member_address, HEADER_LEN as u64 + 16).unwrap()
    );
    assert_eq!(
        object.payload().range(),
        FileRange::new(
            PhysicalAddress::new(member_address.get() + HEADER_LEN as u64),
            13
        )
        .unwrap()
    );
    assert_eq!(decoded.range(), object.range());

    conformance::assert_decode_prefix_roundtrip(&header, context, &[0xaa, 0xbb, 0xcc], &decoded);
    conformance::assert_decode_frame_roundtrip(&header, context, &[0xaa, 0xbb, 0xcc], &decoded);
}

#[rstest]
#[case::two_byte_lengths(LengthWidth::Two)]
#[case::four_byte_lengths(LengthWidth::Four)]
#[case::eight_byte_lengths(LengthWidth::Eight)]
fn member_header_decodes_index_zero_explicit_free_tail(#[case] lengths: LengthWidth) {
    let collection = decoded_collection(256, lengths, 4096);
    let free_start = PhysicalAddress::new(256 + HEADER_LEN as u64 + 32);
    let remaining = 4096 - HEADER_LEN as u64 - 32;
    let context = GlobalHeapMemberHeaderContext::new(collection, free_start).unwrap();
    let header = member_header_bytes(lengths, 0, 0, remaining);

    let decoded = GlobalHeapMemberHeader::decode_frame(&header, context).unwrap();
    let expected_range = FileRange::new(free_start, remaining).unwrap();
    assert_eq!(decoded, GlobalHeapMemberHeader::FreeSpace(expected_range));
    assert_eq!(decoded.range(), expected_range);

    conformance::assert_decode_prefix_roundtrip(&header, context, &[0x01, 0x02], &decoded);
    conformance::assert_decode_frame_roundtrip(&header, context, &[0x01, 0x02], &decoded);
}

#[rstest]
#[case::two_byte_lengths(LengthWidth::Two)]
#[case::four_byte_lengths(LengthWidth::Four)]
#[case::eight_byte_lengths(LengthWidth::Eight)]
fn member_header_rejects_truncated_input(#[case] lengths: LengthWidth) {
    let collection = decoded_collection(256, lengths, 4096);
    let context =
        GlobalHeapMemberHeaderContext::new(collection, collection.members_start()).unwrap();
    let header = member_header_bytes(lengths, 1, 1, 8);
    let frame = FrameSpec::new(&header);

    conformance::assert_decode_prefix_truncated::<GlobalHeapMemberHeader, _, _>(
        &frame,
        context,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: HEADER_LEN,
                    available,
                }
            );
        },
    );
    conformance::assert_decode_frame_truncated::<GlobalHeapMemberHeader, _, _>(
        &frame,
        context,
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: HEADER_LEN,
                    available,
                }
            );
        },
    );
}

#[rstest]
#[case::padded_extent_exceeds_collection(
    LengthWidth::Eight,
    1,
    4096 - HEADER_LEN as u64 - HEADER_LEN as u64 + 1,
    FormatError::GlobalHeapObjectOutsideCollection {
        address: 256 + HEADER_LEN as u64,
        index: 1,
        collection_end: 256 + 4096,
    }
)]
#[case::misplaced_free_tail_shorter_than_remaining(
    LengthWidth::Eight,
    0,
    4096 - HEADER_LEN as u64 - 8,
    FormatError::MisplacedGlobalHeapFreeSpace {
        address: 256 + HEADER_LEN as u64,
        size: 4096 - HEADER_LEN as u64 - 8,
        collection_end: 256 + 4096,
    }
)]
#[case::misplaced_free_tail_longer_than_remaining(
    LengthWidth::Two,
    0,
    4096,
    FormatError::MisplacedGlobalHeapFreeSpace {
        address: 256 + HEADER_LEN as u64,
        size: 4096,
        collection_end: 256 + 4096,
    }
)]
fn member_header_rejects_out_of_bounds_and_misplaced_free_space(
    #[case] lengths: LengthWidth,
    #[case] index: u16,
    #[case] size: u64,
    #[case] expected: FormatError,
) {
    let collection = decoded_collection(256, lengths, 4096);
    let context =
        GlobalHeapMemberHeaderContext::new(collection, collection.members_start()).unwrap();
    let header = member_header_bytes(lengths, index, 1, size);
    assert_eq!(
        GlobalHeapMemberHeader::decode_prefix(&header, context).unwrap_err(),
        expected
    );
    assert_eq!(
        GlobalHeapMemberHeader::decode_frame(&header, context).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::before_collection(200)]
#[case::inside_collection_header(256)]
#[case::undersized_terminal_remainder(256 + 4096 - 8)]
#[case::at_collection_end(256 + 4096)]
#[case::past_collection_end(256 + 4096 + 16)]
fn member_header_context_rejects_positions_without_header_space(#[case] address: u64) {
    let collection = decoded_collection(256, LengthWidth::Eight, 4096);
    assert_eq!(
        GlobalHeapMemberHeaderContext::new(collection, PhysicalAddress::new(address)).unwrap_err(),
        FormatError::GlobalHeapObjectOutsideCollection {
            address,
            index: 0,
            collection_end: 256 + 4096,
        }
    );
}

fn decoded_collection(address: u64, lengths: LengthWidth, size: u64) -> GlobalHeapCollection {
    let locator = GlobalHeapCollectionLocator::new(PhysicalAddress::new(address), lengths);
    let header = collection_header_bytes(lengths, size);
    GlobalHeapCollection::decode_frame(&header, locator).unwrap()
}

fn collection_header_bytes(lengths: LengthWidth, size: u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_LEN);
    bytes.extend_from_slice(b"GCOL");
    bytes.push(1);
    bytes.extend_from_slice(&[0xaa, 0xbb, 0xcc]);
    bytes.extend_from_slice(&encode_length(lengths, size));
    bytes.resize(HEADER_LEN, 0xdd);
    bytes
}

fn member_header_bytes(
    lengths: LengthWidth,
    index: u16,
    reference_count: u16,
    size: u64,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_LEN);
    bytes.extend_from_slice(&index.to_le_bytes());
    bytes.extend_from_slice(&reference_count.to_le_bytes());
    bytes.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    bytes.extend_from_slice(&encode_length(lengths, size));
    bytes.resize(HEADER_LEN, 0xee);
    bytes
}

fn encode_length(lengths: LengthWidth, value: u64) -> Vec<u8> {
    match lengths {
        LengthWidth::Two => u16::try_from(value).unwrap().to_le_bytes().to_vec(),
        LengthWidth::Four => u32::try_from(value).unwrap().to_le_bytes().to_vec(),
        LengthWidth::Eight => value.to_le_bytes().to_vec(),
    }
}

const HEADER_LEN: usize = 16;
