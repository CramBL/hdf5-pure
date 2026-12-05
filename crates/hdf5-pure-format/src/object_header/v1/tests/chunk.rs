use rstest::rstest;
use test_util::object_header::v1 as v1_bytes;
use test_util::object_header::{Message, MessageType as FixtureType};

use super::*;

#[test]
fn a_root_chunk_consumes_its_prefix_and_declared_records() {
    let mut bytes = v1_bytes::Header::new()
        .message(Message::new(FixtureType::DATATYPE, &[0x42; 8]))
        .build();
    let len = bytes.len();
    bytes.extend_from_slice(&[0xA5; 8]);

    let (root, consumed) = ObjectHeaderV1RootChunk::decode_prefix(&bytes, ())
        .unwrap()
        .into_parts();

    assert_eq!(consumed, len);
    assert_eq!(root.frame().records_start(), v1_bytes::PREFIX);
    assert_eq!(root.frame().records_region(), &bytes[v1_bytes::PREFIX..len]);
    let records = root.frame().records().collect::<Vec<_>>();
    assert_eq!(
        records,
        [Ok(ObjectHeaderV1MessageRecord {
            msg_type: MessageType::DATATYPE,
            flags: MessageFlags::NONE,
            body: &[0x42; 8],
        })]
    );
    let exact = ObjectHeaderV1RootChunk::decode_frame(&bytes[..len], ()).unwrap();
    assert_eq!(
        exact.frame().records_region(),
        &bytes[v1_bytes::PREFIX..len]
    );
    assert_eq!(
        ObjectHeaderV1RootChunk::decode_frame(&bytes, ()).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: len,
            frame_len: bytes.len(),
        }
    );
}

#[test]
fn a_root_chunk_shorter_than_its_declared_records_is_rejected() {
    let bytes = v1_bytes::Header::new()
        .message(Message::new(FixtureType::DATATYPE, &[0x42; 8]))
        .build();

    assert_eq!(
        ObjectHeaderV1RootChunk::decode_prefix(&bytes[..bytes.len() - 1], ()).unwrap_err(),
        FormatError::UnexpectedEof {
            expected: bytes.len(),
            available: bytes.len() - 1,
        }
    );
}

#[rstest]
#[case::one(1)]
#[case::seven(7)]
#[case::nine(9)]
#[case::fifteen(15)]
fn a_record_body_length_that_is_not_a_multiple_of_eight_is_rejected(#[case] declared: u16) {
    let mut record = v1_bytes::message_record(&Message::new(FixtureType::DATATYPE, &[]));
    record[2..4].copy_from_slice(&declared.to_le_bytes());

    assert_eq!(
        ObjectHeaderV1MessageRecord::decode_prefix(&record, ()).unwrap_err(),
        FormatError::InvalidObjectHeaderMessageSize(declared)
    );
}

#[test]
fn a_record_consumes_its_prefix_and_aligned_body() {
    let mut record = v1_bytes::message_record(&Message::new(FixtureType::DATATYPE, &[7; 16]));
    let len = record.len();
    record.extend_from_slice(&[0xA5; 8]);

    let (parsed, consumed) = ObjectHeaderV1MessageRecord::decode_prefix(&record, ())
        .unwrap()
        .into_parts();

    assert_eq!(consumed, len);
    assert_eq!(parsed.body(), &[7; 16]);
}

#[rstest]
#[case::one_byte(1)]
#[case::half_a_prefix(4)]
#[case::one_byte_short_of_a_prefix(7)]
fn a_partial_record_prefix_after_the_last_record_is_unexpected_eof(
    #[case] remnant: usize,
    #[values(Chunk::Root, Chunk::Continuation)] chunk: Chunk,
) {
    let message = Message::new(FixtureType::DATATYPE, &[0x42; 8]);
    let mut records = v1_bytes::message_record(&message);
    records.extend_from_slice(&[0xA5; 7][..remnant]);
    let bytes = chunk.build(message, &records);
    let records_end = bytes.len() - remnant;

    let mut records = chunk.frame(&bytes).records();

    assert_eq!(records.next().unwrap().unwrap().body(), &[0x42; 8]);
    assert_eq!(
        records.next(),
        Some(Err(FormatError::UnexpectedEof {
            expected: records_end + OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN,
            available: bytes.len(),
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
    fn build(self, message: Message, records: &[u8]) -> Vec<u8> {
        match self {
            Self::Continuation => records.to_vec(),
            Self::Root => {
                let mut header = v1_bytes::Header::new()
                    .message(message)
                    .declared_data_size(u32::try_from(records.len()).unwrap())
                    .build();
                header.truncate(v1_bytes::PREFIX);
                header.extend_from_slice(records);
                header
            }
        }
    }

    fn frame(self, bytes: &[u8]) -> ObjectHeaderV1ChunkFrame<'_> {
        match self {
            Self::Continuation => ObjectHeaderV1ChunkFrame::decode_frame(bytes, ()).unwrap(),
            Self::Root => ObjectHeaderV1RootChunk::decode_prefix(bytes, ())
                .unwrap()
                .into_value()
                .frame(),
        }
    }
}
