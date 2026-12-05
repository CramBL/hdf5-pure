//! Resolves shared object header message references.
//!
//! Readers resolve references to object headers or objects in shared-message heaps.
//! Resolving a heap reference requires the file's shared-message table.

use alloc::borrow::Cow;

use hdf5_pure_format::__private::BorrowedBody;
pub use hdf5_pure_format::__private::DatatypeLocation;
pub use hdf5_pure_format::__private::FHEAP_ID_LEN;
use hdf5_pure_format::__private::OwnedBody;
pub use hdf5_pure_format::__private::SharedLocation;
pub use hdf5_pure_format::__private::SharedMessageRef;
pub use hdf5_pure_format::__private::SharedResolver;

use crate::access_mode::AccessMode;
#[cfg(test)]
use crate::address::AddressContext;
#[cfg(test)]
use crate::address::BaseAddress;
#[cfg(test)]
use crate::address::StoredAddress;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::metadata_acquisition::{BorrowedAcquisition, ByteAcquisition};
use crate::object_header::ObjectHeader;
use crate::sohm::SohmTable;
use crate::source::PhysicalSource;
use crate::source::StoredBytes;
use crate::width::FormatWidths;

/// The body of a header message, borrowed from its record or owned after resolving a shared
/// reference.
pub(crate) enum ResolvedBody<'a> {
    /// The body stored in the message's own record.
    Inline(BorrowedBody<'a>),
    /// The body of the message a shared reference refers to.
    Shared(OwnedBody),
}

impl<'a> ResolvedBody<'a> {
    /// Borrows the body with its origin.
    pub(crate) fn as_body(&self) -> BorrowedBody<'_> {
        match self {
            Self::Inline(body) => *body,
            Self::Shared(body) => body.as_body(),
        }
    }

    /// Returns every byte of the body, borrowed for an inline body and owned for a resolved one.
    pub(crate) fn into_bytes(self) -> Cow<'a, [u8]> {
        match self {
            Self::Inline(body) => Cow::Borrowed(body.bytes()),
            Self::Shared(body) => Cow::Owned(body.into_bytes()),
        }
    }
}

/// Resolves shared messages by borrowing the resident image at stored addresses.
pub(crate) struct StoredResolver<'a> {
    source: StoredBytes<'a>,
    access_mode: AccessMode,
    widths: FormatWidths,
    sohm: Option<&'a SohmTable>,
}

impl<'a> StoredResolver<'a> {
    /// Creates a resolver that borrows resident object headers and heap metadata.
    ///
    /// `sohm` is the file's shared-message table. A heap reference requires this table.
    /// Read-write access requires complete validation of checksummed direct blocks for managed
    /// heap objects.
    pub fn new(
        source: StoredBytes<'a>,
        access_mode: AccessMode,
        widths: FormatWidths,
        sohm: Option<&'a SohmTable>,
    ) -> Self {
        Self {
            source,
            access_mode,
            widths,
            sohm,
        }
    }
}

impl SharedResolver for StoredResolver<'_> {
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        let Self {
            source,
            access_mode,
            widths,
            sohm,
        } = *self;
        let addr = match reference.location {
            SharedLocation::SohmHeap(id) => {
                let table = sohm.ok_or(FormatError::UnsupportedSohmReference)?;
                return crate::sohm::read_heap_message(
                    source,
                    access_mode,
                    table,
                    target,
                    &id,
                    widths,
                )
                .map(OwnedBody::exact_object);
            }
            SharedLocation::ObjectHeader(addr) => addr,
        };
        let header = ObjectHeader::parse(
            source.metadata_frame().bytes(),
            access_mode,
            addr.get().to_usize()?,
            widths,
        )?;
        select_shared_message(&header, target, addr.get())
    }
}

/// Resolves shared messages through a [`PhysicalSource`] and its effective address context.
///
/// Reads object headers and heap objects through the underlying [`ByteAcquisition`]. Heap
/// references require a [`SohmTable`]. Read-write access requires complete validation of
/// checksummed direct blocks for managed heap objects.
pub(crate) struct SourceResolver<'a, A: ByteAcquisition + Copy> {
    physical: PhysicalSource<A>,
    resident: Option<StoredBytes<'a>>,
    access_mode: AccessMode,
    widths: FormatWidths,
    sohm: Option<&'a SohmTable>,
}

impl<'a, A: ByteAcquisition + Copy> SourceResolver<'a, A> {
    /// Creates a resolver that reads metadata through `physical`.
    pub(crate) fn new(
        physical: PhysicalSource<A>,
        access_mode: AccessMode,
        widths: FormatWidths,
        sohm: Option<&'a SohmTable>,
    ) -> Self {
        Self {
            physical,
            resident: None,
            access_mode,
            widths,
            sohm,
        }
    }
}

impl<'a, A: BorrowedAcquisition<'a>> SourceResolver<'a, A> {
    /// Creates a resolver that borrows resident bytes when `physical` exposes them.
    ///
    /// Reads through `physical` when resident bytes are unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if the effective base exceeds the resident
    /// image's byte length.
    pub(crate) fn with_resident(
        physical: PhysicalSource<A>,
        access_mode: AccessMode,
        widths: FormatWidths,
        sohm: Option<&'a SohmTable>,
    ) -> Result<Self, FormatError> {
        Ok(Self {
            resident: physical
                .resident()
                .map(|bytes| bytes.stored())
                .transpose()?,
            ..Self::new(physical, access_mode, widths, sohm)
        })
    }
}

impl<A: ByteAcquisition + Copy> SharedResolver for SourceResolver<'_, A> {
    fn resolve(
        &self,
        reference: &SharedMessageRef,
        target: MessageType,
    ) -> Result<OwnedBody, FormatError> {
        let Self {
            physical,
            resident,
            access_mode,
            widths,
            sohm,
        } = *self;
        if let Some(resident) = resident {
            return StoredResolver::new(resident, access_mode, widths, sohm)
                .resolve(reference, target);
        }
        let address = match reference.location {
            SharedLocation::SohmHeap(id) => {
                let table = sohm.ok_or(FormatError::UnsupportedSohmReference)?;
                return crate::sohm::read_heap_message_from_source(
                    &physical.stored(),
                    access_mode,
                    table,
                    target,
                    &id,
                    widths,
                )
                .map(OwnedBody::exact_object);
            }
            SharedLocation::ObjectHeader(address) => address,
        };
        let addresses = physical.addresses();
        let header = ObjectHeader::parse_from_source(
            &physical.metadata(),
            access_mode,
            addresses.resolve(address)?.get(),
            widths,
            addresses.effective_base(),
        )?;
        select_shared_message(&header, target, address.get())
    }
}

/// Copies the record body of the first inline message of `target_msg_type` in the target header,
/// origin included.
///
/// # Errors
///
/// Returns [`FormatError::SharedMessageMissing`] if the target header has no inline message of
/// that type.
fn select_shared_message(
    target_header: &ObjectHeader,
    target_msg_type: MessageType,
    object_header_address: u64,
) -> Result<OwnedBody, FormatError> {
    target_header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == target_msg_type && !msg.flags.is_shared())
        .map(|(_, body)| body.to_owned_body())
        .ok_or(FormatError::SharedMessageMissing {
            object_header_address,
            message_type: target_msg_type.to_u16(),
        })
}

#[cfg(test)]
mod tests {
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_format::__private::ObjectHeaderPrefix;
    use hdf5_pure_format::__private::ObjectHeaderVersion;

    #[cfg(feature = "std")]
    use hdf5_pure_format::__private::{
        AttributeContext, BodyOrigin, DataspaceRecord, SohmIndexHeader, SohmIndexKind, write,
    };
    #[cfg(feature = "std")]
    use rstest::rstest;
    #[cfg(feature = "std")]
    use test_util::attribute;
    #[cfg(feature = "std")]
    use test_util::dataspace;
    #[cfg(feature = "std")]
    use test_util::datatype;
    #[cfg(feature = "std")]
    use test_util::fractal_heap;
    #[cfg(feature = "std")]
    use test_util::object_header::Message;
    #[cfg(feature = "std")]
    use test_util::object_header::MessageType as RecordType;
    #[cfg(feature = "std")]
    use test_util::object_header::v1;
    #[cfg(feature = "std")]
    use test_util::object_header::v2;
    use test_util::shared_message::HEAP;
    #[cfg(feature = "std")]
    use test_util::widths::Widths;

    use super::*;
    #[cfg(feature = "std")]
    use crate::File;
    #[cfg(feature = "std")]
    use crate::FileBuilder;
    #[cfg(feature = "std")]
    use crate::UserblockSize;
    #[cfg(feature = "std")]
    use crate::address::BaseAddressExt;
    #[cfg(feature = "std")]
    use crate::address::StoredAddressExt;
    #[cfg(feature = "std")]
    use crate::attribute::AttributeMessage;
    #[cfg(feature = "std")]
    use crate::dataspace::{Dataspace, DataspaceType, MaxExtent};
    use crate::message_flags::MessageFlags;
    use crate::object_header::HeaderMessage;
    #[cfg(feature = "std")]
    use crate::reader::OpenedSource;
    use crate::source;
    #[cfg(feature = "std")]
    use crate::source::BytesSource;
    #[cfg(feature = "std")]
    use crate::width::{LengthWidth, OffsetWidth};

    #[cfg(feature = "std")]
    #[derive(Clone, Copy, Debug)]
    enum InvalidReference {
        AddressOverflow,
        MissingMessage,
        MissingTable,
        TruncatedHeader,
        TruncatedReference,
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::address_overflow(InvalidReference::AddressOverflow)]
    #[case::missing_message(InvalidReference::MissingMessage)]
    #[case::missing_table(InvalidReference::MissingTable)]
    #[case::truncated_header(InvalidReference::TruncatedHeader)]
    #[case::truncated_reference(InvalidReference::TruncatedReference)]
    fn opened_resolvers_preserve_exact_reference_errors(
        #[case] invalid: InvalidReference,
        #[values(0, 512)] base: usize,
    ) {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let mut header = v2::Header::new()
            .message(Message::new(RecordType::DATASPACE, &[1, 2, 3]))
            .build();
        let mut reference =
            write::SharedReference::object_header(widths.offsets, StoredAddress::new(64))
                .unwrap()
                .to_bytes()
                .unwrap();
        let expected = match invalid {
            InvalidReference::AddressOverflow => {
                reference[2..].fill(0xFF);
                FormatError::OffsetOverflow {
                    offset: u64::MAX,
                    length: if base == 0 { 4 } else { base as u64 },
                }
            }
            InvalidReference::MissingMessage => FormatError::SharedMessageMissing {
                object_header_address: 64,
                message_type: MessageType::DATATYPE.to_u16(),
            },
            InvalidReference::MissingTable => {
                reference = write::SharedReference::heap([0xFF; FHEAP_ID_LEN])
                    .to_bytes()
                    .unwrap();
                FormatError::UnsupportedSohmReference
            }
            InvalidReference::TruncatedHeader => {
                let expected = (base + 64 + header.len()) as u64;
                header.pop();
                FormatError::UnexpectedSourceEof {
                    expected,
                    available: expected - 1,
                }
            }
            InvalidReference::TruncatedReference => {
                reference.clear();
                FormatError::UnexpectedEof {
                    expected: 2,
                    available: 0,
                }
            }
        };
        let mut image = vec![0; base + 64];
        image.extend_from_slice(&header);
        let source = BytesSource::new(image);
        let opened = OpenedSource::for_test(
            &source,
            AddressContext::from_effective_base(BaseAddress::new(base as u64)),
        );
        let resolver = SourceResolver::new(
            PhysicalSource::new(&opened),
            AccessMode::ReadOnly,
            widths,
            None,
        );
        assert_eq!(
            resolver
                .resolve_body(
                    BorrowedBody::exact_object(&reference),
                    widths,
                    MessageType::DATATYPE
                )
                .unwrap_err(),
            expected
        );
    }

    #[cfg(feature = "std")]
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
            SourceResolver::with_resident(
                PhysicalSource::new(source),
                AccessMode::ReadOnly,
                widths,
                None,
            )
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

    fn header_with(messages: Vec<HeaderMessage>) -> ObjectHeader {
        ObjectHeader {
            version: ObjectHeaderVersion::Two,
            prefix: Some(ObjectHeaderPrefix::PLAIN),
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

    #[test]
    fn a_heap_reference_without_a_table_is_rejected() {
        let reference = SharedMessageRef {
            version: 3,
            ref_type: HEAP,
            location: SharedLocation::SohmHeap([0xFF; FHEAP_ID_LEN]),
        };
        let resolver = StoredResolver::new(
            source::zero_base_bytes(&[]),
            AccessMode::ReadOnly,
            FormatWidths {
                offsets: crate::width::OffsetWidth::Eight,
                lengths: crate::width::LengthWidth::Eight,
            },
            None,
        );

        let err = resolver
            .resolve(&reference, MessageType::DATATYPE)
            .unwrap_err();
        assert_eq!(err, FormatError::UnsupportedSohmReference);
    }

    #[test]
    fn a_reference_to_a_header_without_that_message_is_an_error() {
        let header = header_with(vec![message(
            MessageType::DATASPACE,
            MessageFlags::NONE,
            vec![1, 2, 3],
        )]);
        let err = select_shared_message(&header, MessageType::DATATYPE, 0x320).unwrap_err();
        assert_eq!(
            err,
            FormatError::SharedMessageMissing {
                object_header_address: 0x320,
                message_type: MessageType::DATATYPE.to_u16(),
            }
        );
    }

    #[test]
    fn a_shared_message_in_the_target_is_not_mistaken_for_content() {
        let header = header_with(vec![message(
            MessageType::DATATYPE,
            MessageFlags::SHARED,
            vec![2, 2, 0, 0],
        )]);
        let err = select_shared_message(&header, MessageType::DATATYPE, 0x320).unwrap_err();
        assert_eq!(
            err,
            FormatError::SharedMessageMissing {
                object_header_address: 0x320,
                message_type: MessageType::DATATYPE.to_u16(),
            }
        );
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::version_1(ObjectHeaderVersion::One)]
    #[case::version_2(ObjectHeaderVersion::Two)]
    fn a_target_from_an_object_header_keeps_the_header_version_and_its_record_tail(
        #[case] version: ObjectHeaderVersion,
        #[values(false, true)] streaming: bool,
    ) {
        let description = simple_dataspace();
        let allocated = [description.as_slice(), &RECORD_TAIL].concat();
        let image = image_with_target(version, RecordType::DATASPACE, &allocated);
        let reference = write::SharedReference::object_header(
            WIDTHS.offsets,
            StoredAddress::new(TARGET_ADDRESS),
        )
        .unwrap()
        .to_bytes()
        .unwrap();
        let body = resolve(&image, None, &reference, streaming).unwrap();
        assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

        let record = DataspaceRecord::decode(body.as_body(), WIDTHS.lengths).unwrap();
        assert_eq!(
            record.shape(),
            &Dataspace::new(
                DataspaceType::Simple,
                vec![10, 10],
                Some(vec![MaxExtent::Unlimited, MaxExtent::Unlimited]),
            )
            .unwrap()
        );
        assert_eq!(record.body().consumed(), description.len());
        assert_eq!(record.body().tail(), RECORD_TAIL);
        assert_eq!(body.into_bytes(), allocated);
    }

    #[cfg(feature = "std")]
    #[rstest]
    fn a_target_from_the_shared_message_heap_is_an_exact_object(
        #[values(false, true)] streaming: bool,
    ) {
        let description = dataspace::scalar();
        let (image, table, id) = heap_with_object(&description);
        let body = resolve(
            &image,
            Some(&table),
            &write::SharedReference::heap(id).to_bytes().unwrap(),
            streaming,
        )
        .unwrap();
        assert_eq!(body.origin(), BodyOrigin::ExactObject);
        assert_eq!(body.into_bytes(), description);
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::complete(&[], Ok(Dataspace::scalar()))]
    #[case::trailing_bytes(&HEAP_TAIL, Err(FormatError::TrailingMetadataBytes {
        consumed: 4,
        frame_len: 4 + HEAP_TAIL.len(),
    }))]
    fn an_attribute_reads_a_heap_dataspace_that_ends_its_object(
        #[case] tail: &[u8],
        #[case] expected: Result<Dataspace, FormatError>,
    ) {
        let object = [dataspace::scalar().as_slice(), tail].concat();
        let (image, table, id) = heap_with_object(&object);
        let reference = write::SharedReference::heap(id).to_bytes().unwrap();
        let message = attribute::Attribute::new(
            "scale",
            &datatype::f64_le(),
            &reference,
            &2.5f64.to_le_bytes(),
        )
        .flags(attribute::Flags::SHARED_DATASPACE)
        .build();
        let resolver = StoredResolver::new(
            source::zero_base_bytes(&image),
            AccessMode::ReadOnly,
            WIDTHS,
            Some(&table),
        );
        assert_eq!(
            crate::attribute::decode_attribute(
                BorrowedBody::exact_object(&message),
                AttributeContext::new(WIDTHS, &resolver),
            )
            .map(|attribute| attribute.dataspace),
            expected
        );
    }

    #[cfg(feature = "std")]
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

    #[cfg(feature = "std")]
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

    #[cfg(feature = "std")]
    #[test]
    fn a_resolved_body_owns_its_bytes_after_the_image_is_dropped() {
        let allocated = [simple_dataspace().as_slice(), &RECORD_TAIL].concat();
        let body = {
            let image =
                image_with_target(ObjectHeaderVersion::Two, RecordType::DATASPACE, &allocated);
            let reference = write::SharedReference::object_header(
                WIDTHS.offsets,
                StoredAddress::new(TARGET_ADDRESS),
            )
            .unwrap()
            .to_bytes()
            .unwrap();
            resolve(&image, None, &reference, false).unwrap()
        };
        assert_eq!(body.into_bytes(), allocated);
    }

    #[cfg(feature = "std")]
    fn resolve(
        image: &[u8],
        sohm: Option<&SohmTable>,
        reference: &[u8],
        streaming: bool,
    ) -> Result<OwnedBody, FormatError> {
        if !streaming {
            return StoredResolver::new(
                source::zero_base_bytes(image),
                AccessMode::ReadOnly,
                WIDTHS,
                sohm,
            )
            .resolve_body(
                BorrowedBody::exact_object(reference),
                WIDTHS,
                MessageType::DATASPACE,
            );
        }
        let source = BytesSource::new(image);
        let opened = OpenedSource::for_test(
            &source,
            AddressContext::from_effective_base(BaseAddress::new(0)),
        );
        SourceResolver::new(
            PhysicalSource::new(&opened),
            AccessMode::ReadOnly,
            WIDTHS,
            sohm,
        )
        .resolve_body(
            BorrowedBody::exact_object(reference),
            WIDTHS,
            MessageType::DATASPACE,
        )
    }

    #[cfg(feature = "std")]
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
            return crate::attribute::extract_attributes_full(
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
            AddressContext::from_effective_base(BaseAddress::new(0)),
        );
        crate::attribute::extract_attributes_full_from_source(
            PhysicalSource::new(&opened),
            AccessMode::ReadOnly,
            &header,
            WIDTHS,
            sohm,
        )
    }

    #[cfg(feature = "std")]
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

    #[cfg(feature = "std")]
    fn standalone_attribute(message: &[u8]) -> AttributeMessage {
        crate::attribute::decode_attribute(
            BorrowedBody::exact_object(message),
            AttributeContext::without_resolver(WIDTHS),
        )
        .unwrap()
    }

    #[cfg(feature = "std")]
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

    #[cfg(feature = "std")]
    fn heap_with_object(object: &[u8]) -> (Vec<u8>, SohmTable, [u8; FHEAP_ID_LEN]) {
        let image = fractal_heap::Header::new(256)
            .heap_id_length(FHEAP_ID_LEN as u16)
            .build(Widths::EIGHT);
        let table = sohm_table(MessageType::DATASPACE);
        let id = fractal_heap::TinyId::new(FHEAP_ID_LEN as u16, object)
            .unwrap()
            .build()
            .try_into()
            .unwrap();
        (image, table, id)
    }

    #[cfg(feature = "std")]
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

    #[cfg(feature = "std")]
    fn simple_dataspace() -> Vec<u8> {
        dataspace::v1(
            2,
            dataspace::Flags::MAX_DIMS,
            &[10, 10],
            Some(&[u64::MAX, u64::MAX]),
        )
    }

    #[cfg(feature = "std")]
    const WIDTHS: FormatWidths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    #[cfg(feature = "std")]
    const TARGET_ADDRESS: u64 = 64;
    #[cfg(feature = "std")]
    const RECORD_TAIL: [u8; 16] = [
        0x01, 0x02, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xa5, 0x5a, 0x00,
        0x7e,
    ];
    #[cfg(feature = "std")]
    const HEAP_TAIL: [u8; 3] = [0xa5, 0x5a, 0x7e];
    #[cfg(feature = "std")]
    const HEAP_BLOCK_ADDRESS: u64 = 256;
}
