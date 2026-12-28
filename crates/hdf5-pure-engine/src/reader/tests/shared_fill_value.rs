use std::path::Path;

use ::test_util;
use test_util::object_header::{self, Message, MessageType as WireType, v2};
use test_util::shared_message::{self, Reference};
use test_util::temp;
use test_util::widths::Widths;

use super::super::*;
use super::swmr_refresh;
use crate::FileBuilder;

#[test]
fn a_dataset_with_allocated_storage_reads_when_its_shared_fill_value_is_damaged() {
    let path = temp::temp_path("damaged-shared-fill-value.h5");
    write_shared_fill_value(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    let dataset = File::from_bytes(bytes.clone())
        .unwrap()
        .dataset("values")
        .unwrap();
    assert_eq!(dataset.fill_value::<i32>().unwrap(), Some(7));

    let checksum_at = swmr_refresh::dataset_object_header_checksum_offset(&path, "defaults");
    let checksum_at = usize::try_from(checksum_at).unwrap();
    let stored = checksum_at..checksum_at + 4;
    let computed = u32::from_le_bytes(bytes[stored.clone()].try_into().unwrap());
    bytes[checksum_at] ^= 0xff;
    let expected = u32::from_le_bytes(bytes[stored].try_into().unwrap());
    let dataset = File::from_bytes(bytes).unwrap().dataset("values").unwrap();
    let error = dataset.fill_value::<i32>().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected ChecksumMismatch, got {error:?}");
    };
    assert_eq!(error, FormatError::ChecksumMismatch { expected, computed });
    assert_eq!(dataset.read::<i32>().unwrap(), [1, 2, 3, 4]);
}

pub(super) fn write_shared_fill_value(path: &Path) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[1i32, 2, 3, 4])
        .with_fill_value(5i32);
    builder
        .create_dataset("defaults")
        .with_data(&[1i32])
        .with_fill_value(7i32);
    let mut bytes = builder.finish().unwrap();
    share_message(&mut bytes, WireType::FILL_VALUE, "values", "defaults");
    std::fs::write(path, bytes).unwrap();
}

pub(super) fn share_message(
    bytes: &mut [u8],
    message_type: WireType,
    dataset_name: &str,
    owner_name: &str,
) {
    let file = File::from_bytes(bytes.to_vec()).unwrap();
    let address_of = |name| file.dataset(name).unwrap().header_address().unwrap();
    let message = Message::new(
        message_type,
        &Reference::ObjectHeader {
            version: 3,
            ref_type: shared_message::COMMITTED,
            address: address_of(owner_name),
        }
        .build(Widths::EIGHT),
    )
    .with_flags(object_header::MessageFlags::SHARED);
    v2::replace_record(
        bytes,
        address_of(dataset_name) as usize,
        message_type,
        message,
    );
}
