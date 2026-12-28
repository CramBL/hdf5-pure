use test_util::object_header::Message;
use test_util::object_header::v2::{self as independent, HeaderFlags};

use crate::codec::{DecodeFrame as _, DecodePrefix as _};
use crate::message_type::MessageType;
use crate::object_header::{
    HeaderMessage, MessageRecordLayout, ObjectHeader, ObjectHeaderChunkFrame,
    ObjectHeaderContinuation, ObjectHeaderRootChunk,
};
use crate::width::FormatWidths;

pub(super) fn decode_v2_chain(image: &[u8], start: usize, widths: FormatWidths) -> ObjectHeader {
    let root = ObjectHeaderRootChunk::decode_prefix(&image[start..], ())
        .unwrap()
        .into_value();
    let layout = root.prefix().prefix().layout;
    let mut messages = Vec::new();
    let mut pending = Vec::new();
    collect_v2_chunk(root.frame(), widths, &mut messages, &mut pending);
    let mut cursor = 0;
    while let Some(&continuation) = pending.get(cursor) {
        cursor += 1;
        let offset = usize::try_from(continuation.address().get()).unwrap();
        let len = usize::try_from(continuation.length()).unwrap();
        let frame =
            ObjectHeaderChunkFrame::decode_frame(&image[offset..offset + len], layout).unwrap();
        collect_v2_chunk(frame, widths, &mut messages, &mut pending);
    }
    root.prefix().object_header(messages)
}

fn collect_v2_chunk(
    frame: ObjectHeaderChunkFrame<'_>,
    widths: FormatWidths,
    messages: &mut Vec<HeaderMessage>,
    pending: &mut Vec<ObjectHeaderContinuation>,
) {
    for entry in frame.records() {
        let Some(record) = entry.unwrap().record() else {
            continue;
        };
        match record.msg_type() {
            MessageType::NIL => {}
            MessageType::OBJECT_HEADER_CONTINUATION => {
                let continuation =
                    ObjectHeaderContinuation::decode(record.body_with_origin(), widths)
                        .unwrap()
                        .into_value();
                pending.push(continuation);
            }
            _ => {
                messages.push(HeaderMessage {
                    msg_type: record.msg_type(),
                    size: record.body().len(),
                    flags: record.flags(),
                    creation_order: record.creation_index(),
                    data: record.body().to_vec(),
                });
            }
        }
    }
}

/// Selects a four-byte Size of Chunk #0 field, as defined in "Version 2 Data Object Header Prefix"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
pub(super) const FOUR_BYTE_CHUNK_SIZE: HeaderFlags = HeaderFlags(0x02);

#[derive(Clone, Copy)]
pub(super) enum EmptyRecords {
    Empty,
    NilOnly,
}

impl EmptyRecords {
    pub(super) fn records(self, flags: HeaderFlags) -> Vec<u8> {
        match self {
            Self::Empty => Vec::new(),
            Self::NilOnly => {
                independent::message_records(&[Message::nil(17), Message::nil(1)], flags)
            }
        }
    }
}

pub(super) const TRACKED_FLAGS: HeaderFlags =
    HeaderFlags(HeaderFlags::TRACKS_CREATION_ORDER.0 | HeaderFlags::INDEXES_CREATION_ORDER.0);
pub(super) const TRACKED: MessageRecordLayout =
    MessageRecordLayout::from_header_flags(TRACKED_FLAGS.0);
pub(super) const UNTRACKED: MessageRecordLayout = MessageRecordLayout::CREATION_ORDER_UNTRACKED;
/// Selects a two-byte Size of Chunk #0 field, as defined in "Version 2 Data Object Header Prefix"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
pub(super) const TWO_BYTE_CHUNK_SIZE: HeaderFlags = HeaderFlags(0x01);
