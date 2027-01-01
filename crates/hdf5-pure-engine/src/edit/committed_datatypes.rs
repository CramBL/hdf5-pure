use hdf5_pure_core::MessageType;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::SharedMessageRef;

use crate::error::FormatError;

pub(in crate::edit) enum RecordCommittedDatatypeRef {
    None,
    Referenced(RelativeAddress),
    SharedNonDatatypeObjectHeader,
    UndefinedTarget(RelativeAddress),
    UninspectableShared,
    UnknownNonShared,
}

pub(in crate::edit) fn inspect_record_committed_datatype(
    msg_type: MessageType,
    flags: MessageFlags,
    body: &[u8],
    widths: FormatWidths,
) -> Result<RecordCommittedDatatypeRef, FormatError> {
    if !msg_type.is_known() {
        return Ok(if flags.is_shared() {
            RecordCommittedDatatypeRef::UninspectableShared
        } else {
            RecordCommittedDatatypeRef::UnknownNonShared
        });
    }
    match msg_type {
        MessageType::DATATYPE if flags.is_shared() => Ok(classify_shared_datatype_ref(
            SharedMessageRef::decode_prefix(body, widths)?.into_value(),
            widths,
        )),
        MessageType::ATTRIBUTE if flags.is_shared() => {
            Ok(RecordCommittedDatatypeRef::UninspectableShared)
        }
        MessageType::ATTRIBUTE => Ok(
            match AttributeMessage::shared_datatype_reference(body, widths)? {
                Some(reference) => classify_shared_datatype_ref(reference, widths),
                None => RecordCommittedDatatypeRef::None,
            },
        ),
        _ if flags.is_shared() => Ok(
            match SharedMessageRef::decode_prefix(body, widths)?
                .into_value()
                .object_header_address()
            {
                Some(address) if address.is_undefined(widths.offsets) => {
                    RecordCommittedDatatypeRef::UndefinedTarget(address)
                }
                Some(_) => RecordCommittedDatatypeRef::SharedNonDatatypeObjectHeader,
                None => RecordCommittedDatatypeRef::None,
            },
        ),
        _ => Ok(RecordCommittedDatatypeRef::None),
    }
}

fn classify_shared_datatype_ref(
    reference: SharedMessageRef,
    widths: FormatWidths,
) -> RecordCommittedDatatypeRef {
    match reference.object_header_address() {
        Some(address) if address.is_undefined(widths.offsets) => {
            RecordCommittedDatatypeRef::UndefinedTarget(address)
        }
        Some(address) => RecordCommittedDatatypeRef::Referenced(address),
        None => RecordCommittedDatatypeRef::None,
    }
}
