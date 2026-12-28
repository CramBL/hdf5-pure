use core::ops::Range;

use hdf5_pure_format::__private::{
    MessageRecordEntry, MessageRecordLayout, MessageRecords, ObjectHeaderChunkFrame,
    ObjectHeaderRootChunk,
};
use hdf5_pure_format::{FormatError, MessageType};
use rstest::rstest;
use test_util::checksum;
use test_util::conformance::{ChecksumUpdate, ChecksummedFrame};
use test_util::object_header::v2::{self, HeaderFlags};
use test_util::object_header::{Message, MessageType as FixtureType};

#[rstest]
#[case::without_flags_or_a_gap(HeaderFlags::default(), &[])]
#[case::without_flags_gap_that_starts_like_a_record(HeaderFlags::default(), &[0x0C, 0xFF, 0xFF])]
#[case::tracked_gap_that_holds_an_untracked_record_prefix(
    HeaderFlags::TRACKS_CREATION_ORDER,
    &[0x01, 0x00, 0x00, 0x00, 0xA5]
)]
fn a_chunk_frame_accounts_for_every_byte_of_its_extent(
    #[case] flags: HeaderFlags,
    #[case] gap: &[u8],
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let bytes = chunk.build(flags, gap);
    let records_start = chunk.records_start(&bytes);
    let checksum_at = bytes.len() - checksum::CHECKSUM;
    let record_end = records_start + layout(flags).prefix_len() + GROUP_INFO_BODY.len();

    let frame = chunk.decode(&bytes, layout(flags)).unwrap();

    assert_eq!(frame.layout(), layout(flags));
    assert_eq!(frame.records_range(), records_start..checksum_at);
    assert_eq!(
        frame.checksum(),
        u32::from_le_bytes(bytes[checksum_at..].try_into().unwrap())
    );
    let mut expected = vec![Ok(Entry::Record {
        msg_type: MessageType::GROUP_INFO,
        creation_index: flags.tracks_creation_order().then_some(CREATION_INDEX),
        range: records_start..record_end,
        body_range: record_end - GROUP_INFO_BODY.len()..record_end,
        body: GROUP_INFO_BODY.to_vec(),
    })];
    if !gap.is_empty() {
        expected.push(Ok(Entry::Gap {
            range: record_end..checksum_at,
            bytes: gap.to_vec(),
        }));
    }
    assert_eq!(entries(frame.records()), expected);
}

#[test]
fn a_root_chunk_consumes_its_declared_extent() {
    let bytes = Chunk::Root.build(HeaderFlags::default(), &[0x0C, 0xFF, 0xFF]);
    let len = bytes.len();
    let records_start = v2::first_record_at(&bytes, 0);

    ChecksummedFrame::new(&bytes).check_trailing_bytes(&[0xA5; 8], |extended| {
        let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(extended).unwrap();

        assert_eq!(consumed, len);
        assert_eq!(root.prefix().consumed(), records_start);
        assert_eq!(
            root.frame().records_range(),
            records_start..len - checksum::CHECKSUM
        );
    });
}

#[test]
fn a_truncated_root_chunk_is_rejected() {
    let bytes = Chunk::Root.build(HeaderFlags::default(), &[0x0C, 0xFF, 0xFF]);
    assert_eq!(bytes.len(), 20);

    ChecksummedFrame::new(&bytes).check_truncated_prefixes(
        ObjectHeaderRootChunk::parse_prefix,
        |available, err| {
            let expected = match available {
                0..6 => 6,
                6 => 7,
                7..20 => 20,
                _ => panic!("prefix length {available} outside 0..20"),
            };
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected,
                    available,
                }
            );
        },
    );
}

#[test]
fn a_continuation_block_shorter_than_its_signature_and_checksum_is_unexpected_eof() {
    let block = Chunk::Continuation.build(HeaderFlags::default(), &[]);
    ChecksummedFrame::new(&block).check_truncated_prefixes_in(
        0..8,
        |prefix| {
            ObjectHeaderChunkFrame::parse_continuation(
                prefix,
                MessageRecordLayout::CREATION_ORDER_UNTRACKED,
            )
        },
        |available, err| {
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected: 8,
                    available,
                }
            );
        },
    );
    assert_eq!(
        ObjectHeaderChunkFrame::parse_continuation(
            b"OHDRcks",
            MessageRecordLayout::CREATION_ORDER_UNTRACKED
        )
        .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 8,
            available: 7,
        }
    );
}

#[test]
fn a_continuation_signature_is_checked_before_its_checksum() {
    let block = Chunk::Continuation.build(HeaderFlags::default(), &[]);

    ChecksummedFrame::new(&block).check_bad_signature(
        0,
        b"OHDR",
        ChecksumUpdate::Preserve,
        |mutated| {
            assert_eq!(
                ObjectHeaderChunkFrame::parse_continuation(
                    mutated,
                    MessageRecordLayout::CREATION_ORDER_UNTRACKED
                )
                .unwrap_err(),
                FormatError::InvalidObjectHeaderSignature
            );
        },
    );
}

#[rstest]
fn a_corrupted_chunk_checksum_is_rejected(
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let bytes = chunk.build(HeaderFlags::default(), &GAP);

    ChecksummedFrame::new(&bytes).check_bad_checksum(|mutated, corrupted| {
        assert_eq!(
            chunk
                .decode(mutated, MessageRecordLayout::CREATION_ORDER_UNTRACKED)
                .unwrap_err(),
            FormatError::ChecksumMismatch {
                expected: corrupted.stored,
                computed: corrupted.computed,
            }
        );
    });
}

#[rstest]
fn a_damaged_chunk_gap_is_rejected_with_checksum_mismatch(
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let mut bytes = chunk.build(HeaderFlags::default(), &GAP);
    let checksum_at = bytes.len() - checksum::CHECKSUM;
    bytes[checksum_at - 1] ^= 0x5A;

    assert_eq!(
        chunk
            .decode(&bytes, MessageRecordLayout::CREATION_ORDER_UNTRACKED)
            .unwrap_err(),
        FormatError::ChecksumMismatch {
            expected: u32::from_le_bytes(bytes[checksum_at..].try_into().unwrap()),
            computed: checksum::lookup3(&bytes[..checksum_at]),
        }
    );
}

// Each case ends the chunk in a Datatype record that declares a 2-byte body and has 1 byte of it.
#[rstest]
#[case::without_flags(HeaderFlags::default(), &[0x03, 2, 0, 0, 0x43])]
#[case::tracked(HeaderFlags::TRACKS_CREATION_ORDER, &[0x03, 2, 0, 0, 2, 0, 0x43])]
fn the_iterator_reports_a_record_body_running_into_the_checksum(
    #[case] flags: HeaderFlags,
    #[case] record: &[u8],
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let bytes = chunk.build(flags, record);
    let available = bytes.len() - checksum::CHECKSUM;

    let frame = chunk.decode(&bytes, layout(flags)).unwrap();
    let mut records = frame.records();

    let Some(Ok(MessageRecordEntry::Record(first))) = records.next() else {
        panic!("expected the Group Info record");
    };
    assert_eq!(first.msg_type(), MessageType::GROUP_INFO);
    assert_eq!(
        records.next(),
        Some(Err(FormatError::UnexpectedEof {
            expected: available + 1,
            available,
        }))
    );
    assert_eq!(records.next(), None);
}

#[derive(Clone, Copy, Debug)]
enum Chunk {
    Continuation,
    Root,
}

impl Chunk {
    fn build(self, flags: HeaderFlags, tail: &[u8]) -> Vec<u8> {
        let message = Message::new(FixtureType::GROUP_INFO, &GROUP_INFO_BODY)
            .with_creation_order(CREATION_INDEX);
        match self {
            Self::Continuation => v2::continuation_chunk_with_record_tail(&[message], flags, tail),
            Self::Root => v2::Header::new()
                .flags(flags)
                .message(message)
                .build_with_record_tail(tail),
        }
    }

    fn decode(
        self,
        bytes: &[u8],
        layout: MessageRecordLayout,
    ) -> Result<ObjectHeaderChunkFrame<'_>, FormatError> {
        match self {
            Self::Continuation => ObjectHeaderChunkFrame::parse_continuation(bytes, layout),
            Self::Root => ObjectHeaderRootChunk::parse_prefix(bytes).map(|(root, _)| root.frame()),
        }
    }

    fn records_start(self, bytes: &[u8]) -> usize {
        match self {
            Self::Continuation => v2::CONTINUATION_SIGNATURE.len(),
            Self::Root => v2::first_record_at(bytes, 0),
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Entry {
    Gap {
        range: Range<usize>,
        bytes: Vec<u8>,
    },
    Record {
        msg_type: MessageType,
        creation_index: Option<u16>,
        range: Range<usize>,
        body_range: Range<usize>,
        body: Vec<u8>,
    },
}

fn entries(records: MessageRecords<'_>) -> Vec<Result<Entry, FormatError>> {
    records
        .map(|entry| {
            entry.map(|entry| match entry {
                MessageRecordEntry::Gap(gap) => Entry::Gap {
                    range: gap.range(),
                    bytes: gap.bytes().to_vec(),
                },
                MessageRecordEntry::Record(record) => Entry::Record {
                    msg_type: record.msg_type(),
                    creation_index: record.creation_index(),
                    range: record.range(),
                    body_range: record.body_range(),
                    body: record.body().to_vec(),
                },
            })
        })
        .collect()
}

fn layout(flags: HeaderFlags) -> MessageRecordLayout {
    MessageRecordLayout::from_header_flags(flags.0)
}

const CREATION_INDEX: u16 = 1;

const GAP: [u8; 3] = [0x0C, 0xFF, 0xFF];

const GROUP_INFO_BODY: [u8; 2] = [0, 0];
