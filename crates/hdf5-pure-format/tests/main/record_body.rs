use hdf5_pure_format::__private::{
    AccessMode, BodyOrigin, BorrowedBody, Dataspace, DataspaceRecord, DataspaceType, FormatWidths,
    ObjectHeader, ObjectHeaderRootChunk, ObjectHeaderVersion, OwnedBody,
};
use hdf5_pure_format::{FormatError, LengthWidth, MaxExtent, MessageType};
use rstest::rstest;
use test_util::dataspace;
use test_util::object_header::{Message, MessageType as RecordType, v1, v2};

#[rstest]
#[case::version_1_without_tail(ObjectHeaderVersion::One, &[])]
#[case::version_1_zero_eight(ObjectHeaderVersion::One, &[0; 8])]
#[case::version_1_nonzero_sixteen(ObjectHeaderVersion::One, &NONZERO_TAIL[..16])]
#[case::version_1_nonzero_twenty_four(ObjectHeaderVersion::One, &NONZERO_TAIL)]
#[case::version_2_without_tail(ObjectHeaderVersion::Two, &[])]
#[case::version_2_nonzero_three(ObjectHeaderVersion::Two, &NONZERO_TAIL[..3])]
#[case::version_2_zero_twelve(ObjectHeaderVersion::Two, &[0; 12])]
#[case::version_2_nonzero_nine(ObjectHeaderVersion::Two, &NONZERO_TAIL[..9])]
#[case::version_2_nonzero_twenty_three(ObjectHeaderVersion::Two, &NONZERO_TAIL[..23])]
fn a_record_body_retains_its_allocated_tail_after_the_typed_message(
    #[case] version: ObjectHeaderVersion,
    #[case] tail: &[u8],
) {
    let description = description();
    let allocated = [description.as_slice(), tail].concat();
    let header = ObjectHeader::parse(
        &header(version, Message::new(RecordType::DATASPACE, &allocated)),
        AccessMode::ReadOnly,
        0,
        FormatWidths::EIGHT,
    )
    .unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::DATASPACE)
        .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let record = DataspaceRecord::decode(body, LengthWidth::Eight).unwrap();
    assert_eq!(record.shape(), &shape());
    let projection = record.body();
    assert_eq!(projection.body(), allocated);
    assert_eq!(projection.consumed(), description.len());
    assert_eq!(projection.tail(), tail);
    assert_eq!(projection.tail_range(), description.len()..allocated.len());
}

#[test]
fn a_version_2_message_record_returns_its_body_with_a_version_2_origin() {
    let allocated = [description().as_slice(), &NONZERO_TAIL[..9]].concat();
    let header = v2::Header::new()
        .message(Message::new(RecordType::DATASPACE, &allocated))
        .build();
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&header).unwrap();
    let record = root
        .frame()
        .records()
        .next()
        .unwrap()
        .unwrap()
        .record()
        .unwrap();
    let body = record.body_with_origin();
    assert_eq!(body.bytes(), record.body());
    assert_eq!(
        body.origin(),
        BodyOrigin::ObjectHeaderRecord {
            version: ObjectHeaderVersion::Two
        }
    );
}

#[test]
fn an_exact_object_rejects_bytes_after_the_typed_message() {
    let description = description();
    let allocated = [description.as_slice(), &NONZERO_TAIL[..9]].concat();
    let body = BorrowedBody::exact_object(&allocated);
    assert_eq!(body.origin(), BodyOrigin::ExactObject);
    assert_eq!(
        DataspaceRecord::decode(body, LengthWidth::Eight).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: description.len(),
            frame_len: allocated.len()
        }
    );

    let record =
        DataspaceRecord::decode(BorrowedBody::exact_object(&description), LengthWidth::Eight)
            .unwrap();
    assert_eq!(record.shape(), &shape());
    assert_eq!(record.body().consumed(), description.len());
    assert!(record.body().tail().is_empty());
}

#[test]
fn the_typed_frame_rejects_a_record_tail_that_the_projection_retains() {
    let description = description();
    let allocated = [description.as_slice(), &NONZERO_TAIL[..9]].concat();
    assert_eq!(
        Dataspace::parse(&allocated, LengthWidth::Eight).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: description.len(),
            frame_len: allocated.len()
        }
    );

    let header = v2::Header::new()
        .message(Message::new(RecordType::DATASPACE, &allocated))
        .build();
    let (root, _) = ObjectHeaderRootChunk::parse_prefix(&header).unwrap();
    let record = root
        .frame()
        .records()
        .next()
        .unwrap()
        .unwrap()
        .record()
        .unwrap();
    let record = DataspaceRecord::decode(record.body_with_origin(), LengthWidth::Eight).unwrap();
    assert_eq!(record.body().tail(), &NONZERO_TAIL[..9]);
}

#[rstest]
#[case::version_1(ObjectHeaderVersion::One, &NONZERO_TAIL[..16])]
#[case::version_2(ObjectHeaderVersion::Two, &NONZERO_TAIL[..23])]
fn an_owned_body_keeps_the_origin_and_its_tail_range_indexes_its_bytes(
    #[case] version: ObjectHeaderVersion,
    #[case] tail: &[u8],
) {
    let description = description();
    let allocated = [description.as_slice(), tail].concat();
    let header = ObjectHeader::parse(
        &header(version, Message::new(RecordType::DATASPACE, &allocated)),
        AccessMode::ReadOnly,
        0,
        FormatWidths::EIGHT,
    )
    .unwrap();
    let (_, borrowed) = header.message_bodies().next().unwrap();
    let owned = borrowed.to_owned_body();
    drop(header);
    assert_eq!(owned.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let record = DataspaceRecord::decode(owned.as_body(), LengthWidth::Eight).unwrap();
    let range = record.body().tail_range();
    assert_eq!(range, description.len()..allocated.len());
    assert_eq!(&owned.as_body().bytes()[range], tail);
    assert_eq!(owned.into_bytes(), allocated);
}

#[test]
fn an_owned_exact_object_ends_its_projection_at_the_end_of_its_bytes() {
    let owned = OwnedBody::exact_object(description());
    assert_eq!(owned.origin(), BodyOrigin::ExactObject);
    let record = DataspaceRecord::decode(owned.as_body(), LengthWidth::Eight).unwrap();
    let end = owned.as_body().bytes().len();
    assert_eq!(record.body().tail_range(), end..end);
}

fn header(version: ObjectHeaderVersion, message: Message) -> Vec<u8> {
    match version {
        ObjectHeaderVersion::One => v1::Header::new().message(message).build(),
        ObjectHeaderVersion::Two => v2::Header::new().message(message).build(),
    }
}

fn description() -> Vec<u8> {
    dataspace::v1(
        2,
        dataspace::Flags::MAX_DIMS,
        &[10, 10],
        Some(&[u64::MAX, u64::MAX]),
    )
}

fn shape() -> Dataspace {
    Dataspace::new(
        DataspaceType::Simple,
        vec![10, 10],
        Some(vec![MaxExtent::Unlimited, MaxExtent::Unlimited]),
    )
    .unwrap()
}

const NONZERO_TAIL: [u8; 24] = [
    0x01, 0x02, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xa5, 0x5a, 0x00, 0x7e,
];
