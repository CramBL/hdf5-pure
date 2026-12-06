use std::ops::Range;

use hdf5_pure_format::__private::{
    MessageRecordEntry, MessageRecordLayout, MessageRecords, ObjectHeaderChunkFrame,
    ObjectHeaderRootChunk,
};
use hdf5_pure_format::{FormatError, MessageType};
use rstest::rstest;
use test_util::checksum;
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
    let mut bytes = Chunk::Root.build(HeaderFlags::default(), &[0x0C, 0xFF, 0xFF]);
    let len = bytes.len();
    bytes.extend_from_slice(&[0xA5; 8]);

    let records_start = v2::first_record_at(&bytes, 0);

    let (root, consumed) = ObjectHeaderRootChunk::parse_prefix(&bytes).unwrap();

    assert_eq!(consumed, len);
    assert_eq!(root.prefix().consumed(), records_start);
    assert_eq!(
        root.frame().records_range(),
        records_start..len - checksum::CHECKSUM
    );
}

#[rstest]
#[case::inside_the_signature(2, FormatError::UnexpectedEof { expected: 6, available: 2 })]
#[case::before_the_chunk_size(6, FormatError::UnexpectedEof { expected: 7, available: 6 })]
#[case::at_the_records(7, FormatError::UnexpectedEof { expected: 20, available: 7 })]
#[case::at_the_gap(13, FormatError::UnexpectedEof { expected: 20, available: 13 })]
#[case::at_the_checksum(16, FormatError::UnexpectedEof { expected: 20, available: 16 })]
#[case::inside_the_checksum(19, FormatError::UnexpectedEof { expected: 20, available: 19 })]
fn a_truncated_root_chunk_is_rejected(#[case] len: usize, #[case] expected: FormatError) {
    // A 7-byte prefix with a 1-byte chunk size, a 6-byte record, the 3-byte gap, and the checksum.
    let bytes = Chunk::Root.build(HeaderFlags::default(), &[0x0C, 0xFF, 0xFF]);
    assert_eq!(bytes.len(), 20);

    assert_eq!(
        ObjectHeaderRootChunk::parse_prefix(&bytes[..len]).unwrap_err(),
        expected
    );
}

#[rstest]
#[case::empty(b"")]
#[case::inside_the_signature(b"OCH")]
#[case::without_a_checksum(b"OCHK")]
#[case::inside_the_checksum(b"OCHKcks")]
#[case::another_signature_inside_the_checksum(b"OHDRcks")]
fn a_continuation_block_shorter_than_its_signature_and_checksum_is_unexpected_eof(
    #[case] block: &[u8],
) {
    assert_eq!(
        ObjectHeaderChunkFrame::parse_continuation(
            block,
            MessageRecordLayout::CREATION_ORDER_UNTRACKED
        )
        .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 8,
            available: block.len(),
        }
    );
}

#[test]
fn a_continuation_signature_is_checked_before_its_checksum() {
    let mut block = Chunk::Continuation.build(HeaderFlags::default(), &[]);
    block[..4].copy_from_slice(b"OHDR");

    assert_eq!(
        ObjectHeaderChunkFrame::parse_continuation(
            &block,
            MessageRecordLayout::CREATION_ORDER_UNTRACKED
        )
        .unwrap_err(),
        FormatError::InvalidObjectHeaderSignature
    );
}

#[cfg(feature = "checksum")]
#[rstest]
#[case::gap_byte(Damage::Gap)]
#[case::stored_checksum(Damage::Checksum)]
fn a_damaged_chunk_is_rejected_when_checksums_are_verified(
    #[case] damage: Damage,
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let bytes = damage.apply(chunk.build(HeaderFlags::default(), &GAP));
    let checksum_at = bytes.len() - checksum::CHECKSUM;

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

#[cfg(not(feature = "checksum"))]
#[rstest]
#[case::gap_byte(Damage::Gap)]
#[case::stored_checksum(Damage::Checksum)]
fn a_damaged_chunk_keeps_its_stored_checksum_and_gap_when_checksums_are_not_verified(
    #[case] damage: Damage,
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let bytes = damage.apply(chunk.build(HeaderFlags::default(), &GAP));
    let checksum_at = bytes.len() - checksum::CHECKSUM;
    let records_start = chunk.records_start(&bytes);
    let record_end = records_start
        + MessageRecordLayout::CREATION_ORDER_UNTRACKED.prefix_len()
        + GROUP_INFO_BODY.len();

    let frame = chunk
        .decode(&bytes, MessageRecordLayout::CREATION_ORDER_UNTRACKED)
        .unwrap();

    assert_eq!(
        frame.checksum(),
        u32::from_le_bytes(bytes[checksum_at..].try_into().unwrap())
    );
    assert_eq!(frame.records_range(), records_start..checksum_at);
    assert_eq!(
        entries(frame.records()),
        [
            Ok(Entry::Record {
                msg_type: MessageType::GROUP_INFO,
                creation_index: None,
                range: records_start..record_end,
                body_range: record_end - GROUP_INFO_BODY.len()..record_end,
                body: GROUP_INFO_BODY.to_vec(),
            }),
            Ok(Entry::Gap {
                range: record_end..checksum_at,
                bytes: bytes[record_end..checksum_at].to_vec(),
            }),
        ]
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

#[derive(Clone, Copy, Debug)]
enum Damage {
    Checksum,
    Gap,
}

impl Damage {
    fn apply(self, mut bytes: Vec<u8>) -> Vec<u8> {
        let checksum_at = bytes.len() - checksum::CHECKSUM;
        let at = match self {
            Self::Checksum => checksum_at,
            Self::Gap => checksum_at - 1,
        };
        bytes[at] ^= 0x5A;
        bytes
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
