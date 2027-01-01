use core::cell::Cell;

use hdf5_pure_core::{CharacterSet, Dataspace, Datatype};
use rstest::rstest;

use super::*;
use crate::address::RelativeAddress;
use crate::attribute_message::AttributeMessage;
use crate::attribute_message::write::AttributeBody;
use crate::codec::DecodePrefix as _;
use crate::error::OBJECT_HEADER_MESSAGE_MAX;
use crate::group_info::GroupInfo;
use crate::link::write::Link;
use crate::link::{LinkMessage, LinkTarget};
use crate::object_header::ObjectReferenceCountMessage;
use crate::object_header::v1::chunk::ObjectHeaderV1MessageRecord;
use crate::shared_message::DatatypeLocation;
use crate::shared_message::write::SharedReference;
use crate::width::OffsetWidth;

#[rstest]
#[case::empty(0, 0)]
#[case::one_byte(1, 8)]
#[case::seven_bytes(7, 8)]
#[case::eight_bytes(8, 8)]
#[case::nine_bytes(9, 16)]
#[case::max_aligned(OBJECT_HEADER_V1_MESSAGE_BODY_MAX, OBJECT_HEADER_V1_MESSAGE_BODY_MAX)]
fn raw_v1_message_zero_pads_body_to_eight_byte_boundary_and_parses_back(
    #[case] payload_len: usize,
    #[case] expected_aligned: usize,
) {
    let payload = vec![0x5Au8; payload_len];
    let message = HeaderMessageV1::raw(
        MessageFlags::CONSTANT,
        MessageType::from_u16(0x0123),
        &payload,
    )
    .unwrap();
    assert_eq!(
        message.aligned_body_len(),
        u16::try_from(expected_aligned).unwrap()
    );
    assert_eq!(
        message.encoded_size(),
        OBJECT_HEADER_V1_MESSAGE_PREFIX_LEN + expected_aligned
    );

    let mut buffer = vec![0xA5u8; message.encoded_size() + 3];
    let written = message.write_into(&mut buffer).unwrap();
    assert_eq!(written, message.encoded_size());
    assert_eq!(&buffer[written..], &[0xA5; 3]);
    assert_eq!(&buffer[5..8], &[0, 0, 0]);
    assert_eq!(&buffer[8..8 + payload_len], payload.as_slice());
    assert!(
        buffer[8 + payload_len..written]
            .iter()
            .all(|&byte| byte == 0)
    );

    let (parsed, consumed) = ObjectHeaderV1MessageRecord::decode_prefix(&buffer[..written], ())
        .unwrap()
        .into_parts();
    assert_eq!(consumed, written);
    assert_eq!(parsed.msg_type(), MessageType::from_u16(0x0123));
    assert_eq!(parsed.flags(), MessageFlags::CONSTANT);
    assert_eq!(parsed.body().len(), expected_aligned);
    assert_eq!(&parsed.body()[..payload_len], payload.as_slice());
}

#[rstest]
#[case::one_past_max_aligned(OBJECT_HEADER_V1_MESSAGE_BODY_MAX + 1, 65_536)]
#[case::u16_max(OBJECT_HEADER_MESSAGE_MAX, 65_536)]
#[case::past_u16_max(OBJECT_HEADER_MESSAGE_MAX + 1, 65_536)]
#[case::past_u16_max_unaligned(OBJECT_HEADER_MESSAGE_MAX + 2, 65_544)]
fn raw_v1_message_rejects_payload_whose_aligned_length_exceeds_limit(
    #[case] payload_len: usize,
    #[case] expected_aligned: usize,
) {
    let payload = vec![0u8; payload_len];
    assert_eq!(
        HeaderMessageV1::raw(MessageFlags::NONE, MessageType::DATATYPE, &payload).unwrap_err(),
        FormatError::ObjectHeaderMessageTooLarge {
            message_type: MessageType::DATATYPE.to_u16(),
            size: expected_aligned,
        }
    );
}

#[test]
fn typed_v1_message_pads_inline_body_and_appends_cleanly() {
    let record = HeaderMessageV1::new(MessageFlags::CONSTANT, GroupInfo::DEFAULT).unwrap();
    assert_eq!(record.aligned_body_len(), 8);
    assert_eq!(record.encoded_size(), 16);

    let mut out = vec![0xEE];
    record.append_to(&mut out).unwrap();
    assert_eq!(
        out,
        [
            0xEE, 0x0A, 0x00, 8, 0, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        ]
    );
}

#[test]
fn typed_v1_message_rejects_shared_flag_and_v2_only_reference_count() {
    assert_eq!(
        HeaderMessageV1::new(MessageFlags::SHARED, GroupInfo::DEFAULT).unwrap_err(),
        FormatError::SharedFlagForInlineMessage {
            message_type: MessageType::GROUP_INFO.to_u16(),
            flags: MessageFlags::SHARED.get(),
        }
    );
    assert_eq!(
        HeaderMessageV1::new(MessageFlags::NONE, ObjectReferenceCountMessage::new(2)).unwrap_err(),
        FormatError::UnsupportedMessage(MessageType::OBJECT_REFERENCE_COUNT.to_u16())
    );
}

#[test]
fn shared_v1_message_sets_shared_flag_pads_to_eight_bytes_and_rejects_forbid_sharing() {
    let reference =
        SharedReference::object_header(OffsetWidth::Two, RelativeAddress::new(0x1234)).unwrap();
    let record = HeaderMessageV1::shared(
        MessageFlags::CONSTANT,
        ShareableMessageType::Datatype,
        reference,
    )
    .unwrap();
    assert_eq!(record.encoded_size(), 16);
    assert_eq!(
        record.to_bytes().unwrap(),
        [
            0x03, 0x00, 8, 0, 0x03, 0, 0, 0, 2, 2, 0x34, 0x12, 0, 0, 0, 0
        ]
    );

    assert_eq!(
        HeaderMessageV1::shared(
            MessageFlags::FORBID_SHARING,
            ShareableMessageType::Datatype,
            reference,
        )
        .unwrap_err(),
        FormatError::SharedMessageForbidsSharing {
            message_type: MessageType::DATATYPE.to_u16(),
            flags: MessageFlags::FORBID_SHARING.get(),
        }
    );
}

#[rstest]
#[case::widths_2_2(2, 2, 8, 16)]
#[case::widths_2_4(2, 4, 8, 16)]
#[case::widths_2_8(2, 8, 16, 24)]
#[case::widths_4_2(4, 2, 8, 16)]
#[case::widths_4_4(4, 4, 8, 16)]
#[case::widths_4_8(4, 8, 16, 24)]
#[case::widths_8_2(8, 2, 16, 24)]
#[case::widths_8_4(8, 4, 16, 24)]
#[case::widths_8_8(8, 8, 16, 24)]
fn continuation_message_encodes_and_decodes_across_all_supported_widths(
    #[case] offset_width: u8,
    #[case] length_width: u8,
    #[case] expected_body_len: usize,
    #[case] expected_record_len: usize,
) {
    let widths = FormatWidths::from_sizes(offset_width, length_width).unwrap();
    let continuation =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x1230), 0x0040, widths).unwrap();
    let message = ObjectHeaderV1ContinuationMessage::new(widths, continuation).unwrap();
    assert_eq!(
        ObjectHeaderV1ContinuationMessage::aligned_body_len(widths),
        expected_body_len
    );
    assert_eq!(
        ObjectHeaderV1ContinuationMessage::record_len(widths),
        expected_record_len
    );
    assert_eq!(message.encoded_len(), expected_record_len);

    let mut buffer = vec![0xA5u8; expected_record_len];
    assert_eq!(
        message.encode_into(&mut buffer).unwrap(),
        expected_record_len
    );

    let (record, consumed) = ObjectHeaderV1MessageRecord::decode_prefix(&buffer, ())
        .unwrap()
        .into_parts();
    assert_eq!(consumed, expected_record_len);
    assert_eq!(record.msg_type(), MessageType::OBJECT_HEADER_CONTINUATION);
    assert_eq!(record.flags(), MessageFlags::NONE);
    assert_eq!(record.body().len(), expected_body_len);

    let decoded = ObjectHeaderContinuation::decode(record.body_with_origin(), widths).unwrap();
    assert_eq!(decoded.value(), &continuation);
    assert_eq!(
        decoded.tail().len(),
        expected_body_len - ObjectHeaderContinuation::body_len(widths)
    );
    assert!(decoded.tail().iter().all(|&byte| byte == 0));
}

#[rstest]
#[case::zero(0)]
#[case::one(1)]
#[case::seven(7)]
#[case::twelve(12)]
#[case::fifteen(15)]
fn continuation_message_rejects_zero_or_unaligned_target_length(#[case] length: u64) {
    let widths = FormatWidths::EIGHT;
    let continuation =
        ObjectHeaderContinuation::new(RelativeAddress::new(0x1000), length, widths).unwrap();
    assert_eq!(
        ObjectHeaderV1ContinuationMessage::new(widths, continuation).unwrap_err(),
        FormatError::InvalidObjectHeaderChunkLength { index: 1, length }
    );
}

#[test]
fn link_and_attribute_v1_messages_project_payload_ranges_past_eight_byte_prefix() {
    let target = RelativeAddress::new(0x1122_3344);
    let hard = Link::hard(
        OffsetWidth::Four,
        "child",
        target,
        None,
        CharacterSet::Ascii,
    )
    .unwrap();
    let hard_message = HeaderMessageV1::new(MessageFlags::NONE, hard).unwrap();
    let hard_bytes = hard_message.to_bytes().unwrap();
    let address_range = hard_message.hard_link_address_range().unwrap();
    assert_eq!(&hard_bytes[address_range], &0x1122_3344u32.to_le_bytes());

    let soft_msg = LinkMessage {
        name: "alias".into(),
        link_target: LinkTarget::soft("/target".into()),
        creation_order: None,
        charset: CharacterSet::Ascii,
    };
    let soft = soft_msg.encoding(OffsetWidth::Four).unwrap();
    let soft_message = HeaderMessageV1::new(MessageFlags::NONE, soft).unwrap();
    assert_eq!(soft_message.hard_link_address_range(), None);

    let attr = AttributeMessage {
        name: "count".into(),
        datatype: Datatype::u32(),
        dataspace: Dataspace::scalar(),
        raw_data: 0xDEAD_BEEFu32.to_le_bytes().to_vec(),
        datatype_location: DatatypeLocation::Inline,
    };
    let attr_body = AttributeBody::new(&attr, FormatWidths::EIGHT).unwrap();
    let attr_message = HeaderMessageV1::new(MessageFlags::NONE, attr_body).unwrap();
    let attr_bytes = attr_message.to_bytes().unwrap();
    assert_eq!(
        &attr_bytes[attr_message.value_range()],
        &0xDEAD_BEEFu32.to_le_bytes()
    );
    let expected_inline_dt =
        crate::datatype::write::Datatype::new(&attr.datatype, OffsetWidth::Eight)
            .unwrap()
            .to_bytes();
    assert_eq!(
        &attr_bytes[attr_message.datatype_range()],
        expected_inline_dt
    );

    let committed_addr = RelativeAddress::new(0x1234_5678);
    let committed_attr = AttributeMessage {
        name: "shared".into(),
        datatype: Datatype::u32(),
        dataspace: Dataspace::scalar(),
        raw_data: 0xCAFE_BABEu32.to_le_bytes().to_vec(),
        datatype_location: DatatypeLocation::Committed(committed_addr),
    };
    let widths = FormatWidths::from_sizes(4, 4).unwrap();
    let committed_body = AttributeBody::new(&committed_attr, widths).unwrap();
    let committed_message = HeaderMessageV1::new(MessageFlags::NONE, committed_body).unwrap();
    let committed_bytes = committed_message.to_bytes().unwrap();
    let expected_ref = SharedReference::object_header(widths.offsets, committed_addr)
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(
        &committed_bytes[committed_message.datatype_range()],
        expected_ref
    );
    assert_eq!(
        &committed_bytes[committed_message.value_range()],
        &0xCAFE_BABEu32.to_le_bytes()
    );
}

#[test]
fn short_destination_and_body_errors_leave_write_and_append_targets_unchanged() {
    let seen_len = Cell::new(None);
    let record = HeaderMessageV1::new(MessageFlags::CONSTANT, FailingBody(&seen_len)).unwrap();
    assert_eq!(record.encoded_size(), 16);

    let mut short = [0x5Au8; 15];
    assert_eq!(
        record.write_into(&mut short),
        Err(FormatError::UnexpectedEof {
            expected: 16,
            available: 15,
        })
    );
    assert_eq!(seen_len.get(), None);
    assert_eq!(short, [0x5A; 15]);

    let mut exact = [0x5Au8; 18];
    assert_eq!(record.write_into(&mut exact[1..]), Err(INJECTED_ERROR));
    assert_eq!(seen_len.get(), Some(3));
    assert_eq!(exact, [0x5A; 18]);

    seen_len.set(None);
    let mut appended = vec![0x5A, 0x4B, 0x3C];
    assert_eq!(record.append_to(&mut appended), Err(INJECTED_ERROR));
    assert_eq!(seen_len.get(), Some(3));
    assert_eq!(appended, [0x5A, 0x4B, 0x3C]);
}

struct FailingBody<'a>(&'a Cell<Option<usize>>);

impl MessageBody for FailingBody<'_> {
    const MESSAGE_TYPE: MessageType = MessageType::GROUP_INFO;
}

impl Encode for FailingBody<'_> {
    type Error = FormatError;

    fn encoded_len(&self) -> usize {
        3
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        self.0.set(Some(output.len()));
        Err(INJECTED_ERROR)
    }
}

impl Sealed for FailingBody<'_> {}

const INJECTED_ERROR: FormatError = FormatError::InvalidGroupInfoVersion(u8::MAX);
