use std::io::Cursor;

use hdf5_pure_format::__private::DecodePrefix;
use hdf5_pure_format::__private::VariableLengthDescriptor;
use hdf5_pure_metadata::__private::global_heap::GlobalHeapPayload;
use test_util::global_heap;
use test_util::variable_length_descriptor::Address;
use test_util::widths::Widths;

use crate::address::{AddressMap, BaseAddress, BaseAddressExt, ImageFormat};
use crate::error::FormatError;
use crate::global_heap as crate_global_heap;
use crate::source::{BytesSource, ReadSeekSource, Source, SourceReader, ValidatedSource};
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

#[test]
fn payload_resolution_propagates_short_source_metadata_reads() {
    struct ShortMetadata(Vec<u8>);

    impl Source for ShortMetadata {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            BytesSource::new(&self.0).read_at(offset, buf)
        }

        fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
            BytesSource::new(&self.0).read_exact_at(offset, len - 1)
        }
    }

    let collection =
        global_heap::collection(&[global_heap::Object::new(1, b"alpha")], Widths::EIGHT);
    let mut file = vec![0; 512];
    file.extend_from_slice(&collection);
    let source = ValidatedSource::new(ShortMetadata(file));
    let acquisition = SourceReader::new(&source);
    let raw = Address::Eight(512).descriptor(5, 1);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, OffsetWidth::Eight)
        .unwrap()
        .into_value();
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::ZERO),
    );
    let mut payloads = Vec::new();
    let err = crate_global_heap::visit_descriptor_payloads(
        &acquisition,
        format,
        &[descriptor],
        1,
        |payload| payloads.push(payload),
    )
    .unwrap_err();
    assert_eq!(
        err,
        FormatError::Source("the source returned 15 bytes for a 16-byte read at offset 512".into())
    );
}

#[test]
fn payload_resolution_matches_streamed_read_seek_source() {
    let collection =
        global_heap::collection(&[global_heap::Object::new(1, b"alpha")], Widths::EIGHT);
    let mut file = vec![0; 512 + 1024];
    file.extend_from_slice(&collection);
    let raw = Address::Eight(1024).descriptor(5, 1);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, OffsetWidth::Eight)
        .unwrap()
        .into_value();
    let format = ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        AddressMap::from_effective_base(BaseAddress::new(512)),
    );
    let streamed = ReadSeekSource::new(Cursor::new(file)).unwrap();
    let reader = SourceReader::new(&streamed);
    let mut payloads = Vec::new();
    crate_global_heap::visit_descriptor_payloads(&reader, format, &[descriptor], 1, |payload| {
        payloads.push(payload);
    })
    .unwrap();
    assert_eq!(payloads, vec![GlobalHeapPayload::Bytes(b"alpha".to_vec())]);
}
