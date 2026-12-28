use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::{FormatError, LengthWidth, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    self as format, BTreeV2Header, DecodeFrame as _, DecodePrefix as _, FormatWidths,
};
use rstest::rstest;
use test_util::btree::v2 as btree_v2;
use test_util::checksum;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame, FrameSpec};
use test_util::widths::Widths;
use test_util_io::ObservedReadAt;

use crate::conformance;

#[rstest]
#[case::valid(HeaderMutation::Valid)]
#[case::invalid_signature(HeaderMutation::BadSignature)]
#[case::invalid_version(HeaderMutation::BadVersion)]
fn rejects_every_truncation_before_interpreting_the_header(
    #[case] mutation: HeaderMutation,
    #[values(0, PREFIX_LEN)] offset: usize,
    #[values(Parser::Buffered, Parser::Source)] parser: Parser,
) {
    let mut file = vec![0xA5; offset];
    file.extend_from_slice(&header_bytes());
    let expected = offset + HEADER_LEN;
    let check = |input: &[u8]| {
        FrameSpec::new(input).check_truncated_prefixes(
            |prefix| parser.parse(prefix, offset),
            |available, err| {
                let expected_error = match parser {
                    Parser::Buffered => FormatError::UnexpectedEof {
                        expected,
                        available,
                    },
                    Parser::Source => FormatError::UnexpectedSourceEof {
                        expected: u64::try_from(expected).unwrap(),
                        available: u64::try_from(available).unwrap(),
                    },
                };
                assert_eq!(err, expected_error, "prefix length {available}");
            },
        );
    };

    let frame = ChecksummedFrame::subframe(&file, offset..file.len());
    match mutation {
        HeaderMutation::Valid => check(&file),
        HeaderMutation::BadSignature => {
            frame.check_bad_signature(0, b"X", ChecksumUpdate::Preserve, check);
        }
        HeaderMutation::BadVersion => {
            frame.check_bad_versions(4, [1], ChecksumUpdate::Preserve, |_, mutated| {
                check(mutated);
            });
        }
    }
}

#[rstest]
fn rejects_invalid_signature_or_version_in_a_complete_header(
    #[values(Parser::Buffered, Parser::Source)] parser: Parser,
) {
    let file = file_with_header();
    let frame = ChecksummedFrame::subframe(&file, PREFIX_LEN..PREFIX_LEN + HEADER_LEN);
    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_signature(0, b"X", update, |mutated| {
            assert_eq!(
                parser.parse(mutated, PREFIX_LEN).unwrap_err(),
                FormatError::InvalidBTreeV2Signature,
            );
        });
        frame.check_bad_versions(4, [1, 2, 255], update, |version, mutated| {
            assert_eq!(
                parser.parse(mutated, PREFIX_LEN).unwrap_err(),
                FormatError::InvalidBTreeV2Version(version),
            );
        });
    }
}

#[rstest]
fn parses_retained_header_fields_with_unequal_widths(
    #[values(Parser::Buffered, Parser::Source)] parser: Parser,
) {
    let file = file_with_header();
    FrameSpec::new(&file).check_trailing_bytes(&[0xA5; 64], |extended| {
        assert_eq!(
            parser.parse(extended, PREFIX_LEN).unwrap(),
            expected_header()
        );
    });
}

#[rstest]
fn rejects_a_mismatched_header_checksum(
    #[values(Parser::Buffered, Parser::Source)] parser: Parser,
) {
    let file = file_with_header();
    ChecksummedFrame::subframe(&file, PREFIX_LEN..PREFIX_LEN + HEADER_LEN).check_bad_checksum(
        |mutated, corrupted| {
            assert_eq!(
                parser.parse(mutated, PREFIX_LEN),
                Err(FormatError::ChecksumMismatch {
                    expected: corrupted.stored,
                    computed: corrupted.computed,
                })
            );
        },
    );
}

#[test]
fn reads_only_the_header_from_the_source() {
    let mut file = file_with_header();
    file.extend_from_slice(&[0xA5; 64]);
    let source = ObservedReadAt::new(file.as_slice())
        .reject_read_into("unexpected read into a caller buffer")
        .reject_metadata_bytes("unexpected vector read");
    let address = u64::try_from(PREFIX_LEN).unwrap();
    let header =
        BTreeV2Header::parse_from_source(&source, PhysicalAddress::new(address), widths()).unwrap();
    assert_eq!(header, expected_header());
    assert_eq!(source.into_reads(), [(address, HEADER_LEN)]);
}

#[test]
fn rejects_an_overflowing_source_extent_before_reading() {
    let source = ObservedReadAt::new([].as_slice())
        .reject_read_into("unexpected read into a caller buffer")
        .reject_metadata_bytes("unexpected vector read");
    let length = u64::try_from(HEADER_LEN).unwrap();
    let address = u64::MAX - length + 1;
    assert_eq!(
        BTreeV2Header::parse_from_source(&source, PhysicalAddress::new(address), widths())
            .unwrap_err(),
        FormatError::OffsetOverflow {
            offset: address,
            length,
        }
    );
    assert_eq!(source.into_reads(), []);
}

#[rstest]
fn decode_prefix_and_frame_read_header_across_independent_widths(
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let wire_widths = Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let format_widths = FormatWidths { offsets, lengths };
    let root_address = match offsets {
        OffsetWidth::Two => 0x4321,
        OffsetWidth::Four => 0x5423_6712,
        OffsetWidth::Eight => 0x1020_3040_5060_7080,
    };
    let total_records = match lengths {
        LengthWidth::Two => 0x1234,
        LengthWidth::Four => 0x1234_5678,
        LengthWidth::Eight => 0x0000_0001_9876_5432,
    };
    let bytes = btree_v2::Header::new(5, 0x0115, root_address, 7)
        .node_size(0x1123)
        .depth(10)
        .total_records(total_records)
        .build(wire_widths);
    let expected_len = format::btree_v2_header_size(offsets, lengths);
    assert_eq!(bytes.len(), expected_len);
    let expected = BTreeV2Header {
        tree_type: 5,
        node_size: 0x1123,
        record_size: 0x0115,
        depth: 10,
        root_node_address: RelativeAddress::new(root_address),
        num_records_in_root: 7,
        total_records,
    };

    conformance::assert_decode_prefix_roundtrip(
        &bytes,
        format_widths,
        &[0xde, 0xad, 0xbe, 0xef],
        &expected,
    );
    conformance::assert_decode_frame_roundtrip(
        &bytes,
        format_widths,
        &[0xde, 0xad, 0xbe, 0xef],
        &expected,
    );
}

#[rstest]
#[case::valid(HeaderMutation::Valid)]
#[case::invalid_signature(HeaderMutation::BadSignature)]
#[case::invalid_version(HeaderMutation::BadVersion)]
fn decode_prefix_and_frame_reject_truncated_headers(
    #[case] mutation: HeaderMutation,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let wire_widths = Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
    let format_widths = FormatWidths { offsets, lengths };
    let bytes = btree_v2::Header::new(5, 11, 0x100, 1).build(wire_widths);
    let expected_len = format::btree_v2_header_size(offsets, lengths);
    assert_eq!(bytes.len(), expected_len);

    let check = |input: &[u8]| {
        let frame = FrameSpec::new(input);
        conformance::assert_decode_prefix_truncated::<BTreeV2Header, _, _>(
            &frame,
            format_widths,
            |available, err| {
                assert_eq!(
                    err,
                    FormatError::UnexpectedEof {
                        expected: expected_len,
                        available,
                    },
                    "prefix length {available}"
                );
            },
        );
        conformance::assert_decode_frame_truncated::<BTreeV2Header, _, _>(
            &frame,
            format_widths,
            |available, err| {
                assert_eq!(
                    err,
                    FormatError::UnexpectedEof {
                        expected: expected_len,
                        available,
                    },
                    "prefix length {available}"
                );
            },
        );
    };

    let frame = ChecksummedFrame::new(&bytes);
    match mutation {
        HeaderMutation::Valid => check(&bytes),
        HeaderMutation::BadSignature => {
            frame.check_bad_signature(0, b"X", ChecksumUpdate::Preserve, check);
        }
        HeaderMutation::BadVersion => {
            frame.check_bad_versions(4, [1], ChecksumUpdate::Preserve, |_, mutated| {
                check(mutated);
            });
        }
    }
}

#[test]
fn decode_prefix_and_frame_reject_invalid_signature_or_version() {
    let bytes = header_bytes();
    let frame = ChecksummedFrame::new(&bytes);
    for update in [ChecksumUpdate::Preserve, ChecksumUpdate::Restamp] {
        frame.check_bad_signature(0, b"X", update, |mutated| {
            assert_eq!(
                BTreeV2Header::decode_prefix(mutated, widths()).unwrap_err(),
                FormatError::InvalidBTreeV2Signature,
            );
            assert_eq!(
                BTreeV2Header::decode_frame(mutated, widths()).unwrap_err(),
                FormatError::InvalidBTreeV2Signature,
            );
        });
        frame.check_bad_versions(4, [1, 2, 255], update, |version, mutated| {
            assert_eq!(
                BTreeV2Header::decode_prefix(mutated, widths()).unwrap_err(),
                FormatError::InvalidBTreeV2Version(version),
            );
            assert_eq!(
                BTreeV2Header::decode_frame(mutated, widths()).unwrap_err(),
                FormatError::InvalidBTreeV2Version(version),
            );
        });
    }
}

#[test]
fn decode_prefix_and_frame_reject_a_mismatched_header_checksum() {
    let bytes = header_bytes();
    ChecksummedFrame::new(&bytes).check_bad_checksum(|mutated, corrupted| {
        let expected = FormatError::ChecksumMismatch {
            expected: corrupted.stored,
            computed: corrupted.computed,
        };
        FrameSpec::new(mutated).check_trailing_bytes(&[0xde, 0xad, 0xbe, 0xef], |with_trailing| {
            assert_eq!(
                BTreeV2Header::decode_prefix(with_trailing, widths()).unwrap_err(),
                expected
            );
        });
        assert_eq!(
            BTreeV2Header::decode_frame(mutated, widths()).unwrap_err(),
            expected
        );
    });
}

#[derive(Clone, Copy)]
enum HeaderMutation {
    BadSignature,
    BadVersion,
    Valid,
}

#[derive(Clone, Copy)]
enum Parser {
    Buffered,
    Source,
}

impl Parser {
    fn parse(self, file: &[u8], offset: usize) -> Result<BTreeV2Header, FormatError> {
        match self {
            Self::Buffered => BTreeV2Header::parse_at(file, offset, widths()),
            Self::Source => BTreeV2Header::parse_from_source(
                file,
                PhysicalAddress::new(u64::try_from(offset).unwrap()),
                widths(),
            ),
        }
    }
}

fn widths() -> FormatWidths {
    FormatWidths::from_sizes(OFFSET_SIZE, LENGTH_SIZE).unwrap()
}

fn file_with_header() -> Vec<u8> {
    let mut file = vec![0xA5; PREFIX_LEN];
    file.extend_from_slice(&header_bytes());
    file
}

fn header_bytes() -> Vec<u8> {
    let mut header = HEADER_BODY.to_vec();
    checksum::append(&mut header);
    assert_eq!(header.len(), HEADER_LEN);
    header
}

fn expected_header() -> BTreeV2Header {
    BTreeV2Header {
        tree_type: 5,
        node_size: 0x1123,
        record_size: 0x0115,
        depth: 10,
        root_node_address: RelativeAddress::new(0x5423_6712),
        num_records_in_root: 7,
        total_records: 0x0000_0001_9876_5432,
    }
}

const OFFSET_SIZE: u8 = 4;
const LENGTH_SIZE: u8 = 8;
const PREFIX_LEN: usize = 19;
const HEADER_LEN: usize = 34;
const HEADER_BODY: &[u8] = b"BTHD\x00\x05\x23\x11\x00\x00\x15\x01\x0A\x00\x64\x28\
    \x12\x67\x23\x54\x07\x00\x32\x54\x76\x98\x01\x00\x00\x00";
