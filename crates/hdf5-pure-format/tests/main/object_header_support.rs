use hdf5_pure_format::__private::{
    DecodeFrame as _, DecodePrefix as _, FormatWidths, HeaderMessage, OHDR_SIGNATURE, ObjectHeader,
    ObjectHeaderChunkFrame, ObjectHeaderContinuation, ObjectHeaderRootChunk,
    ObjectHeaderV1RootChunk, ObjectHeaderVersion,
};
use hdf5_pure_format::MessageType;

pub(crate) fn decode_single_chunk(bytes: &[u8]) -> ObjectHeader {
    if bytes.starts_with(&OHDR_SIGNATURE) {
        let root = ObjectHeaderRootChunk::decode_prefix(bytes, ())
            .unwrap()
            .into_value();
        let mut messages = Vec::new();
        for entry in root.frame().records() {
            let Some(record) = entry.unwrap().record() else {
                continue;
            };
            if record.msg_type() == MessageType::NIL {
                continue;
            }
            messages.push(HeaderMessage {
                msg_type: record.msg_type(),
                size: record.body().len(),
                flags: record.flags(),
                creation_order: record.creation_index(),
                data: record.body().to_vec(),
            });
        }
        root.prefix().object_header(messages)
    } else {
        let root = ObjectHeaderV1RootChunk::decode_frame(bytes, ()).unwrap();
        let mut messages = Vec::new();
        for record in root
            .frame()
            .records()
            .take(usize::from(root.prefix().message_count()))
        {
            let record = record.unwrap();
            if record.msg_type() == MessageType::NIL {
                continue;
            }
            messages.push(HeaderMessage {
                msg_type: record.msg_type(),
                size: record.body().len(),
                flags: record.flags(),
                creation_order: None,
                data: record.body().to_vec(),
            });
        }
        ObjectHeader {
            version: ObjectHeaderVersion::One,
            prefix: None,
            messages,
            reference_count: Some(root.prefix().reference_count()),
            flags: 0,
            access_time: None,
            modification_time: None,
            change_time: None,
            birth_time: None,
        }
    }
}

pub(crate) fn decode_v2_chain(image: &[u8], start: usize, widths: FormatWidths) -> ObjectHeader {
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
