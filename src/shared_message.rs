//! Resolves shared object header message references.
//!
//! Readers resolve references to object headers or objects in shared-message heaps.
//! Resolving a heap reference requires the file's shared-message table.

pub use hdf5_pure_format::__private::DatatypeLocation;
#[cfg(test)]
pub use hdf5_pure_format::__private::FHEAP_ID_LEN;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::SharedLocation;
#[cfg(any(feature = "std", test))]
pub use hdf5_pure_format::__private::SharedMessageRef;
#[cfg(feature = "std")]
pub use hdf5_pure_format::__private::SharedResolver;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::shared_message::ResolvedBody;
#[cfg(any(feature = "std", test))]
pub(crate) use hdf5_pure_metadata::__private::shared_message::SourceResolver;

#[cfg(all(test, feature = "std"))]
mod tests {
    use hdf5_pure_format::__private::AttributeContext;
    use hdf5_pure_format::__private::BorrowedBody;
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_format::__private::ObjectHeaderVersion;
    use hdf5_pure_format::__private::SohmIndexHeader;
    use hdf5_pure_format::__private::SohmIndexKind;
    use hdf5_pure_format::__private::write;
    use rstest::rstest;
    use test_util::attribute;
    use test_util::dataspace;
    use test_util::datatype;
    use test_util::fractal_heap;
    use test_util::object_header::Message;
    use test_util::object_header::MessageType as RecordType;
    use test_util::object_header::v1;
    use test_util::object_header::v2;
    use test_util::widths::Widths;

    use super::*;
    use crate::File;
    use crate::FileBuilder;
    use crate::UserblockSize;
    use crate::access_mode::AccessMode;
    use crate::address::AddressMap;
    use crate::address::BaseAddress;
    use crate::address::BaseAddressExt;
    use crate::address::ImageFormat;
    use crate::address::StoredAddress;
    use crate::address::StoredAddressExt;
    use crate::attribute::AttributeMessage;
    use crate::error::FormatError;
    use crate::message_flags::MessageFlags;
    use crate::message_type::MessageType;
    use crate::object_header::HeaderMessage;
    use crate::object_header::ObjectHeader;
    use crate::reader::OpenedSource;
    use crate::sohm::SohmTable;
    use crate::source;
    use crate::source::BytesSource;
    use crate::source::OriginalSource;
    use crate::width::FormatWidths;
    use crate::width::{LengthWidth, OffsetWidth};

    #[rstest]
    #[case::past_end(false)]
    #[case::maximum_address(true)]
    fn resident_resolvers_reject_a_header_address_past_the_end_of_the_file(
        #[case] maximum: bool,
        #[values(0, 512)] base: usize,
    ) {
        let mut builder = FileBuilder::new();
        builder.with_userblock(UserblockSize::try_from(base as u64).unwrap());
        let image = builder.finish().unwrap();
        let available = image.len() - base;
        let address = if maximum {
            u64::MAX
        } else {
            available as u64 + 1
        };
        let expected = if usize::try_from(address).is_err() {
            FormatError::ValueTooLargeForPlatform {
                value: address,
                target: "usize",
            }
        } else if maximum {
            FormatError::OffsetOverflow {
                offset: address,
                length: 4,
            }
        } else {
            FormatError::UnexpectedSourceEof {
                expected: address + 4,
                available: available as u64,
            }
        };
        let file = File::from_bytes(image).unwrap();
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let reference = test_util::datatype::committed_reference(address);
        let error = file.with_opened_source(|source| {
            SourceResolver::with_resident(source.physical_view(), AccessMode::ReadOnly, None)
                .unwrap()
                .resolve_body(
                    BorrowedBody::exact_object(&reference),
                    widths,
                    MessageType::DATATYPE,
                )
                .unwrap_err()
        });
        assert_eq!(error, expected);
        file.close().unwrap();
    }

    #[rstest]
    #[case::version_1(ObjectHeaderVersion::One)]
    #[case::version_2(ObjectHeaderVersion::Two)]
    fn a_shared_attribute_from_an_object_header_may_end_before_its_record(
        #[case] version: ObjectHeaderVersion,
        #[values(false, true)] streaming: bool,
    ) {
        let message = scale_attribute();
        let mut allocated = [message.as_slice(), &RECORD_TAIL].concat();
        allocated.resize(allocated.len().next_multiple_of(v1::MESSAGE_ALIGNMENT), 0);
        let image = image_with_target(version, RecordType::ATTRIBUTE, &allocated);
        let reference = write::SharedReference::object_header(
            WIDTHS.offsets,
            StoredAddress::new(TARGET_ADDRESS),
        )
        .unwrap();
        assert_eq!(
            read_shared_attribute(&image, None, reference, streaming),
            Ok(vec![standalone_attribute(&message)])
        );
    }

    #[rstest]
    #[case::complete(&[], None)]
    #[case::trailing_bytes(&HEAP_TAIL, Some(HEAP_TAIL.len()))]
    fn a_shared_attribute_from_the_heap_ends_its_object(
        #[case] tail: &[u8],
        #[case] trailing: Option<usize>,
        #[values(false, true)] streaming: bool,
    ) {
        let message = scale_attribute();
        let object = [message.as_slice(), tail].concat();
        let heap = fractal_heap::Header::new(HEAP_BLOCK_ADDRESS)
            .heap_id_length(FHEAP_ID_LEN as u16)
            .managed_object_count(1);
        let mut image = heap.build(Widths::EIGHT);
        image.resize(HEAP_BLOCK_ADDRESS as usize, 0);
        image.extend_from_slice(&heap.direct_block(0, &object, Widths::EIGHT));
        let id = heap
            .managed_id(
                u16::try_from(heap.direct_block_prefix_len(Widths::EIGHT)).unwrap(),
                u8::try_from(object.len()).unwrap(),
            )
            .try_into()
            .unwrap();
        let table = sohm_table(MessageType::ATTRIBUTE);
        let expected = match trailing {
            None => Ok(vec![standalone_attribute(&message)]),
            Some(trailing) => Err(FormatError::TrailingMetadataBytes {
                consumed: message.len(),
                frame_len: message.len() + trailing,
            }),
        };
        assert_eq!(
            read_shared_attribute(
                &image,
                Some(&table),
                write::SharedReference::heap(id),
                streaming
            ),
            expected
        );
    }

    fn header_with(messages: Vec<HeaderMessage>) -> ObjectHeader {
        ObjectHeader {
            version: ObjectHeaderVersion::Two,
            prefix: Some(ObjectHeaderPrefix::UNTRACKED_WITHOUT_OPTIONAL_FIELDS),
            messages,
            reference_count: None,
            flags: 0,
            access_time: None,
            modification_time: None,
            change_time: None,
            birth_time: None,
        }
    }

    fn message(msg_type: MessageType, flags: MessageFlags, data: Vec<u8>) -> HeaderMessage {
        HeaderMessage {
            msg_type,
            size: data.len(),
            flags,
            creation_order: None,
            data,
        }
    }

    fn read_shared_attribute(
        image: &[u8],
        sohm: Option<&SohmTable>,
        reference: write::SharedReference,
        streaming: bool,
    ) -> Result<Vec<AttributeMessage>, FormatError> {
        let header = header_with(vec![message(
            MessageType::ATTRIBUTE,
            MessageFlags::SHARED,
            reference.to_bytes()?,
        )]);
        if !streaming {
            return crate::attribute::extract_attributes_full_from_bytes(
                source::zero_base_bytes(image),
                AccessMode::ReadOnly,
                &header,
                WIDTHS,
                sohm,
            );
        }
        let source = BytesSource::new(image);
        let opened = OpenedSource::for_test(
            &source,
            ImageFormat::new(WIDTHS, AddressMap::from_effective_base(BaseAddress::new(0))),
        );
        crate::attribute::extract_attributes_full(
            opened.physical_view(),
            AccessMode::ReadOnly,
            &header,
            sohm,
        )
    }

    fn scale_attribute() -> Vec<u8> {
        attribute::Attribute::new(
            "scale",
            &datatype::f64_le(),
            &dataspace::scalar(),
            &2.5f64.to_le_bytes(),
        )
        .flags(attribute::Flags::NONE)
        .build()
    }

    fn standalone_attribute(message: &[u8]) -> AttributeMessage {
        crate::attribute::decode_attribute(
            BorrowedBody::exact_object(message),
            AttributeContext::without_resolver(WIDTHS),
        )
        .unwrap()
    }

    fn image_with_target(
        version: ObjectHeaderVersion,
        record_type: RecordType,
        body: &[u8],
    ) -> Vec<u8> {
        let message = Message::new(record_type, body);
        let header = match version {
            ObjectHeaderVersion::One => v1::Header::new().message(message).build(),
            ObjectHeaderVersion::Two => v2::Header::new().message(message).build(),
        };
        let mut image = vec![0; TARGET_ADDRESS as usize];
        image.extend_from_slice(&header);
        image
    }

    fn sohm_table(message_type: MessageType) -> SohmTable {
        SohmTable {
            indexes: vec![SohmIndexHeader {
                message_type_flags: 1 << message_type.to_u16(),
                min_message_size: 0,
                list_max: 0,
                btree_min: 0,
                message_count: 0,
                kind: SohmIndexKind::List,
                index_address: None,
                heap_address: Some(StoredAddress::new(0)),
            }],
        }
    }

    const WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    const TARGET_ADDRESS: u64 = 64;
    const RECORD_TAIL: [u8; 16] = [
        0x01, 0x02, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xa5, 0x5a, 0x00,
        0x7e,
    ];
    const HEAP_TAIL: [u8; 3] = [0xa5, 0x5a, 0x7e];
    const HEAP_BLOCK_ADDRESS: u64 = 256;
}
