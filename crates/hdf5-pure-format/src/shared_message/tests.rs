use super::reference::*;
use super::write;
use crate::address::{RelativeAddress, RelativeAddressExt};
use crate::codec::{DecodePrefix, Encode};
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

/// Version 2 is version + type + address, with no reserved bytes. This is the
/// encoding libhdf5 writes for every committed datatype, so reading the
/// address anywhere else lands in whatever follows the field.
#[test]
fn parse_v2_committed_ref() {
    let mut data = vec![2, REF_TYPE_COMMITTED];
    data.extend_from_slice(&0x320u64.to_le_bytes());

    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_8)
        .unwrap()
        .into_value();
    assert_eq!(shared.version, 2);
    assert_eq!(shared.ref_type, REF_TYPE_COMMITTED);
    assert_eq!(
        shared.location,
        SharedLocation::ObjectHeader(RelativeAddress::new(0x320))
    );
}

/// The exact 10-byte field h5py 3.14 / libhdf5 1.14.6 wrote for an attribute
/// whose datatype is `f["mytype"]`, address and all. A layout change that
/// still parses would move the address, so the value is the assertion.
#[test]
fn parse_v2_ref_as_libhdf5_writes_it() {
    let data = [0x02, 0x02, 0x20, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_8)
        .unwrap()
        .into_value();
    assert_eq!(
        shared.location,
        SharedLocation::ObjectHeader(RelativeAddress::new(800))
    );
}

/// Version 1 stores a symbol-table entry: the object-header address follows a
/// local-heap address of `length_size` bytes, not the reserved bytes alone.
#[test]
fn parse_v1_ref_skips_the_local_heap_address() {
    let mut data = vec![1, 0];
    data.extend_from_slice(&[0u8; 6]); // reserved
    data.extend_from_slice(&0x1111u64.to_le_bytes()); // local heap address
    data.extend_from_slice(&0x5678u64.to_le_bytes()); // object header address

    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_8)
        .unwrap()
        .into_value();
    assert_eq!(shared.version, 1);
    assert_eq!(
        shared.location,
        SharedLocation::ObjectHeader(RelativeAddress::new(0x5678))
    );
}

/// A version 1 reference in a file with 4-byte lengths puts the address four
/// bytes earlier, so the skip is the file's length size and not a constant.
#[test]
fn parse_v1_ref_uses_the_files_length_size() {
    let mut data = vec![1, 0];
    data.extend_from_slice(&[0u8; 6]);
    data.extend_from_slice(&0x1111u32.to_le_bytes()); // local heap address
    data.extend_from_slice(&0x5678u32.to_le_bytes()); // object header address

    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_4)
        .unwrap()
        .into_value();
    assert_eq!(
        shared.location,
        SharedLocation::ObjectHeader(RelativeAddress::new(0x5678))
    );
}

#[test]
fn parse_v3_committed_ref() {
    let mut data = vec![3, REF_TYPE_COMMITTED];
    data.extend_from_slice(&0xABCDu64.to_le_bytes());

    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_8)
        .unwrap()
        .into_value();
    assert_eq!(shared.version, 3);
    assert_eq!(
        shared.location,
        SharedLocation::ObjectHeader(RelativeAddress::new(0xABCD))
    );
}

/// Type 1 is the SOHM heap, not an object header. Reading its 8-byte heap id
/// as an address is how a fractal-heap id becomes a plausible file offset.
#[test]
fn parse_v3_sohm_ref() {
    let mut data = vec![3, REF_TYPE_SOHM];
    data.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);

    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_8)
        .unwrap()
        .into_value();
    assert_eq!(shared.ref_type, REF_TYPE_SOHM);
    assert_eq!(
        shared.location,
        SharedLocation::SohmHeap([0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44])
    );
}

/// A heap reference re-encoded from a parse is the same eight bytes at the
/// same offset, under version 3, the only version that defines a heap ID.
#[test]
fn a_heap_reference_round_trips_through_its_encoding() {
    let id = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
    let encoded = write::SharedReference::heap(id).to_bytes().unwrap();
    assert_eq!(encoded[0], 3);
    assert_eq!(
        SharedMessageRef::decode_prefix(&encoded, WIDTHS_8)
            .unwrap()
            .into_value()
            .location,
        SharedLocation::SohmHeap(id)
    );
}

#[test]
fn parse_v3_sohm_too_short() {
    let data = vec![3, REF_TYPE_SOHM, 0xAA, 0xBB];
    let err = SharedMessageRef::decode_prefix(&data, WIDTHS_8).unwrap_err();
    assert_eq!(
        err,
        FormatError::UnexpectedEof {
            expected: 10,
            available: 4
        }
    );
}

#[test]
fn invalid_version() {
    let data = vec![99, 0];
    let err = SharedMessageRef::decode_prefix(&data, WIDTHS_8).unwrap_err();
    assert_eq!(err, FormatError::InvalidSharedMessageVersion(99));
}

#[test]
fn truncated_data() {
    let data = vec![3u8]; // too short
    let err = SharedMessageRef::decode_prefix(&data, WIDTHS_8).unwrap_err();
    assert_eq!(
        err,
        FormatError::UnexpectedEof {
            expected: 2,
            available: 1
        }
    );
}

#[test]
fn parse_four_byte_offsets() {
    let mut data = vec![3, REF_TYPE_COMMITTED];
    data.extend_from_slice(&0x1000u32.to_le_bytes());

    let shared = SharedMessageRef::decode_prefix(&data, WIDTHS_4)
        .unwrap()
        .into_value();
    assert_eq!(
        shared.location,
        SharedLocation::ObjectHeader(RelativeAddress::new(0x1000))
    );
}

/// A heap reference identifies no object header, and says so with `None`, not
/// an error: the message it stands for is one anonymous copy, not a
/// committed object every user shares by name.
#[test]
fn a_sohm_reference_names_no_committed_object() {
    let mut reference = vec![3, REF_TYPE_SOHM];
    reference.extend_from_slice(&[0xFF; 8]);
    assert_eq!(
        SharedMessageRef::decode_prefix(&reference, WIDTHS_8)
            .unwrap()
            .into_value()
            .object_header_address(),
        None
    );
}

/// Nothing resolves without the file the reference addresses.
#[test]
fn the_unresolvable_resolver_rejects_a_reference() {
    let reference =
        SharedMessageRef::decode_prefix(&[2, REF_TYPE_COMMITTED, 0, 0, 0, 0, 0, 0, 0, 0], WIDTHS_8)
            .unwrap()
            .into_value();
    let err = Unresolvable
        .resolve(&reference, MessageType::DATATYPE)
        .unwrap_err();
    assert_eq!(
        err,
        FormatError::UnresolvedSharedMessage(MessageType::DATATYPE.to_u16())
    );
}

#[test]
fn encoded_references_parse_back_to_their_locations() {
    let address = RelativeAddress::new(800);
    let committed = write::SharedReference::object_header(OffsetWidth::Eight, address)
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(
        SharedMessageRef::decode_prefix(&committed, WIDTHS_8)
            .map(|parsed| parsed.into_value().location),
        Ok(SharedLocation::ObjectHeader(address))
    );
    assert_eq!(
        SharedMessageRef::decode_prefix(&committed, WIDTHS_8)
            .map(|parsed| parsed.into_value().object_header_address()),
        Ok(Some(address))
    );

    let heap_id = [7; FHEAP_ID_LEN];
    let heap = SharedMessageRef::decode_prefix(
        &write::SharedReference::heap(heap_id).to_bytes().unwrap(),
        WIDTHS_8,
    )
    .unwrap()
    .into_value();
    assert_eq!(heap.object_header_address(), None);
    assert_eq!(
        Unresolvable.resolve(&heap, MessageType::DATASPACE),
        Err(FormatError::UnresolvedSharedMessage(
            MessageType::DATASPACE.to_u16()
        ))
    );
}

const WIDTHS_4: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Four,
    lengths: LengthWidth::Four,
};

const WIDTHS_8: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
