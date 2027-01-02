use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeContext;
use hdf5_pure_format::__private::BodyOrigin;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FHEAP_ID_LEN;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::HeaderMessage;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_format::__private::ObjectHeaderPrefix;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_format::__private::OwnedBody;
use hdf5_pure_format::__private::SharedLocation;
use hdf5_pure_format::__private::SharedMessageRef;
use hdf5_pure_format::__private::SharedResolver as _;
use hdf5_pure_format::__private::SohmIndexHeader;
use hdf5_pure_format::__private::SohmIndexKind;
use hdf5_pure_format::__private::SohmTable;
use hdf5_pure_format::__private::read;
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
use test_util::shared_message::{COMMITTED, HEAP};
use test_util::widths::Widths;
use test_util_io::{CountingReadAt, NonResidentBytes};

use super::resolve;
use super::{SharedMessageCache, SourceResolver, StoredResolver};
use crate::address::AddressMap;
use crate::address::ImageFormat;
use crate::view::PhysicalBytes;
use crate::view::PhysicalView;
use crate::view::StoredBytes;

#[derive(Clone, Copy, Debug)]
enum InvalidReference {
    AddressOverflow,
    MissingMessage,
    MissingTable,
    TruncatedHeader,
    TruncatedReference,
}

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
        write::SharedReference::object_header(widths.offsets, RelativeAddress::new(64))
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
    let physical = PhysicalView::with_format(
        image.as_slice(),
        ImageFormat::new(
            widths,
            AddressMap::from_effective_base(BaseAddress::new(base as u64)),
        ),
    );
    let resolver = SourceResolver::new(physical, AccessMode::ReadOnly, None);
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

#[test]
fn a_heap_reference_without_a_table_is_rejected() {
    let reference = SharedMessageRef {
        version: 3,
        ref_type: HEAP,
        location: SharedLocation::SohmHeap([0xFF; FHEAP_ID_LEN]),
    };
    let resolver = StoredResolver::new(
        zero_base_bytes(&[]),
        AccessMode::ReadOnly,
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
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
    let err = resolve::select_shared_message(&header, MessageType::DATATYPE, 0x320).unwrap_err();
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
    let err = resolve::select_shared_message(&header, MessageType::DATATYPE, 0x320).unwrap_err();
    assert_eq!(
        err,
        FormatError::SharedMessageMissing {
            object_header_address: 0x320,
            message_type: MessageType::DATATYPE.to_u16(),
        }
    );
}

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
    let reference =
        write::SharedReference::object_header(WIDTHS.offsets, RelativeAddress::new(TARGET_ADDRESS))
            .unwrap()
            .to_bytes()
            .unwrap();
    let body = resolve_target(&image, None, &reference, streaming).unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let record = DataspaceRecord::decode(body.as_body(), WIDTHS.lengths).unwrap();
    assert_eq!(
        record.shape(),
        &Dataspace::new(
            DataspaceType::Simple,
            vec![10, 10],
            Some(vec![MaxExtent::unlimited(), MaxExtent::unlimited()]),
        )
        .unwrap()
    );
    assert_eq!(record.body().consumed(), description.len());
    assert_eq!(record.body().tail(), RECORD_TAIL);
    assert_eq!(body.into_bytes(), allocated);
}

#[rstest]
fn a_target_from_the_shared_message_heap_is_an_exact_object(
    #[values(false, true)] streaming: bool,
) {
    let description = dataspace::scalar();
    let (image, table, id) = heap_with_object(&description);
    let body = resolve_target(
        &image,
        Some(&table),
        &write::SharedReference::heap(id).to_bytes().unwrap(),
        streaming,
    )
    .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ExactObject);
    assert_eq!(body.into_bytes(), description);
}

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
        zero_base_bytes(&image),
        AccessMode::ReadOnly,
        WIDTHS,
        Some(&table),
    );
    assert_eq!(
        BorrowedBody::exact_object(&message)
            .decode::<read::Attribute>(AttributeContext::new(WIDTHS, &resolver))
            .map(|decoded| decoded.into_value().into_message().dataspace),
        expected
    );
}

#[test]
fn a_resolved_body_owns_its_bytes_after_the_image_is_dropped() {
    let allocated = [simple_dataspace().as_slice(), &RECORD_TAIL].concat();
    let body = {
        let image = image_with_target(ObjectHeaderVersion::Two, RecordType::DATASPACE, &allocated);
        let reference = write::SharedReference::object_header(
            WIDTHS.offsets,
            RelativeAddress::new(TARGET_ADDRESS),
        )
        .unwrap()
        .to_bytes()
        .unwrap();
        resolve_target(&image, None, &reference, false).unwrap()
    };
    assert_eq!(body.into_bytes(), allocated);
}

#[rstest]
#[case::datatype(MessageType::DATATYPE, RecordType::DATATYPE, datatype::f64_le())]
#[case::dataspace(MessageType::DATASPACE, RecordType::DATASPACE, dataspace::scalar())]
fn shared_message_cache_hits_for_datatype_and_dataspace_without_rereading_source(
    #[case] message_type: MessageType,
    #[case] record_type: RecordType,
    #[case] encoded: Vec<u8>,
) {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<SharedMessageCache>();

    let image = image_with_target(ObjectHeaderVersion::Two, record_type, &encoded);
    let reference = SharedMessageRef {
        version: SHARED_MESSAGE_VERSION_3,
        ref_type: COMMITTED,
        location: SharedLocation::ObjectHeader(RelativeAddress::new(TARGET_ADDRESS)),
    };
    let counting = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let physical = PhysicalView::with_format(
        &counting,
        ImageFormat::new(WIDTHS, AddressMap::from_effective_base(BaseAddress::ZERO)),
    );

    let mut cache = SharedMessageCache::new();
    let first = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&reference, message_type)
        .unwrap();
    let reads_after_first = counting.read_count();
    assert!(reads_after_first > 0);
    assert_eq!(first.as_body().bytes(), encoded.as_slice());

    let second = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&reference, message_type)
        .unwrap();
    assert_eq!(counting.read_count(), reads_after_first);
    assert_eq!(second, first);

    let stored = cache
        .resolver(StoredResolver::new(
            zero_base_bytes(&image),
            AccessMode::ReadOnly,
            WIDTHS,
            None,
        ))
        .resolve(&reference, message_type)
        .unwrap();
    assert_eq!(stored, first);
}

#[test]
fn shared_message_cache_never_caches_or_evicts_on_attribute_messages() {
    let dt_bytes = datatype::f64_le();
    let attr_bytes = attribute::Attribute::new(
        "shared_attr",
        &dt_bytes,
        &dataspace::scalar(),
        &1.0f64.to_le_bytes(),
    )
    .flags(attribute::Flags::NONE)
    .build();
    let dt_header = v2::Header::new()
        .message(Message::new(RecordType::DATATYPE, &dt_bytes))
        .build();
    let attr_header = v2::Header::new()
        .message(Message::new(RecordType::ATTRIBUTE, &attr_bytes))
        .build();
    let attr_addr: u64 = 256;
    let mut image = vec![0; attr_addr as usize + attr_header.len()];
    image[TARGET_ADDRESS as usize..TARGET_ADDRESS as usize + dt_header.len()]
        .copy_from_slice(&dt_header);
    image[attr_addr as usize..attr_addr as usize + attr_header.len()].copy_from_slice(&attr_header);

    let dt_ref = SharedMessageRef {
        version: SHARED_MESSAGE_VERSION_3,
        ref_type: COMMITTED,
        location: SharedLocation::ObjectHeader(RelativeAddress::new(TARGET_ADDRESS)),
    };
    let attr_ref = SharedMessageRef {
        version: SHARED_MESSAGE_VERSION_3,
        ref_type: COMMITTED,
        location: SharedLocation::ObjectHeader(RelativeAddress::new(attr_addr)),
    };

    let counting = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let physical = PhysicalView::with_format(
        &counting,
        ImageFormat::new(WIDTHS, AddressMap::from_effective_base(BaseAddress::ZERO)),
    );

    let mut cache = SharedMessageCache::new();
    let first_dt = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&dt_ref, MessageType::DATATYPE)
        .unwrap();
    let reads_after_dt = counting.read_count();

    let first_attr = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&attr_ref, MessageType::ATTRIBUTE)
        .unwrap();
    let reads_after_first_attr = counting.read_count();
    assert!(reads_after_first_attr > reads_after_dt);
    assert_eq!(first_attr.as_body().bytes(), attr_bytes.as_slice());

    let second_attr = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&attr_ref, MessageType::ATTRIBUTE)
        .unwrap();
    let reads_after_second_attr = counting.read_count();
    assert!(reads_after_second_attr > reads_after_first_attr);
    assert_eq!(second_attr, first_attr);

    let second_dt = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&dt_ref, MessageType::DATATYPE)
        .unwrap();
    assert_eq!(counting.read_count(), reads_after_second_attr);
    assert_eq!(second_dt, first_dt);
}

#[test]
fn shared_message_cache_replaces_slot_on_miss_and_preserves_slot_on_error() {
    let dt_bytes = datatype::f64_le();
    let ds_bytes = dataspace::scalar();
    let header = v2::Header::new()
        .message(Message::new(RecordType::DATATYPE, &dt_bytes))
        .message(Message::new(RecordType::DATASPACE, &ds_bytes))
        .build();
    let mut image = vec![0; TARGET_ADDRESS as usize];
    image.extend_from_slice(&header);

    let location = SharedLocation::ObjectHeader(RelativeAddress::new(TARGET_ADDRESS));
    let reference = SharedMessageRef {
        version: SHARED_MESSAGE_VERSION_3,
        ref_type: COMMITTED,
        location,
    };
    let missing_ref = SharedMessageRef {
        version: SHARED_MESSAGE_VERSION_3,
        ref_type: HEAP,
        location: SharedLocation::SohmHeap([0; FHEAP_ID_LEN]),
    };

    let counting = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let physical = PhysicalView::with_format(
        &counting,
        ImageFormat::new(WIDTHS, AddressMap::from_effective_base(BaseAddress::ZERO)),
    );

    let mut cache = SharedMessageCache::new();
    let dt = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&reference, MessageType::DATATYPE)
        .unwrap();
    let reads_after_dt = counting.read_count();

    let err = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&missing_ref, MessageType::DATATYPE)
        .unwrap_err();
    assert_eq!(err, FormatError::UnsupportedSohmReference);

    let dt_hit = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&reference, MessageType::DATATYPE)
        .unwrap();
    assert_eq!(counting.read_count(), reads_after_dt);
    assert_eq!(dt_hit, dt);

    let ds = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&reference, MessageType::DATASPACE)
        .unwrap();
    let reads_after_ds = counting.read_count();
    assert!(reads_after_ds > reads_after_dt);
    assert_eq!(ds.as_body().bytes(), ds_bytes.as_slice());

    let ds_hit = cache
        .resolver(SourceResolver::new(physical, AccessMode::ReadOnly, None))
        .resolve(&reference, MessageType::DATASPACE)
        .unwrap();
    assert_eq!(counting.read_count(), reads_after_ds);
    assert_eq!(ds_hit, ds);
}

#[test]
fn shared_message_cache_hits_for_sohm_heap_dataspace_without_rereading_source() {
    let description = dataspace::scalar();
    let (image, table, id) = heap_with_object(&description);
    let reference = SharedMessageRef {
        version: SHARED_MESSAGE_VERSION_3,
        ref_type: HEAP,
        location: SharedLocation::SohmHeap(id),
    };
    let counting = CountingReadAt::new(NonResidentBytes::new(&image).with_owned_metadata());
    let physical = PhysicalView::with_format(
        &counting,
        ImageFormat::new(WIDTHS, AddressMap::from_effective_base(BaseAddress::ZERO)),
    );

    let mut cache = SharedMessageCache::new();
    let first = cache
        .resolver(SourceResolver::new(
            physical,
            AccessMode::ReadOnly,
            Some(&table),
        ))
        .resolve(&reference, MessageType::DATASPACE)
        .unwrap();
    let reads_after_first = counting.read_count();
    assert!(reads_after_first > 0);
    assert_eq!(first.origin(), BodyOrigin::ExactObject);
    assert_eq!(first.as_body().bytes(), description.as_slice());

    let second = cache
        .resolver(SourceResolver::new(
            physical,
            AccessMode::ReadOnly,
            Some(&table),
        ))
        .resolve(&reference, MessageType::DATASPACE)
        .unwrap();
    assert_eq!(counting.read_count(), reads_after_first);
    assert_eq!(second, first);
}

fn resolve_target(
    image: &[u8],
    sohm: Option<&SohmTable>,
    reference: &[u8],
    streaming: bool,
) -> Result<OwnedBody, FormatError> {
    if !streaming {
        return StoredResolver::new(zero_base_bytes(image), AccessMode::ReadOnly, WIDTHS, sohm)
            .resolve_body(
                BorrowedBody::exact_object(reference),
                WIDTHS,
                MessageType::DATASPACE,
            );
    }
    let physical = PhysicalView::with_format(
        image,
        ImageFormat::new(WIDTHS, AddressMap::from_effective_base(BaseAddress::ZERO)),
    );
    SourceResolver::new(physical, AccessMode::ReadOnly, sohm).resolve_body(
        BorrowedBody::exact_object(reference),
        WIDTHS,
        MessageType::DATASPACE,
    )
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
            heap_address: Some(RelativeAddress::new(0)),
        }],
    }
}

fn simple_dataspace() -> Vec<u8> {
    dataspace::v1(
        2,
        dataspace::Flags::MAX_DIMS,
        &[10, 10],
        Some(&[u64::MAX, u64::MAX]),
    )
}

fn zero_base_bytes(image: &[u8]) -> StoredBytes<'_> {
    PhysicalBytes::new(image, AddressMap::from_effective_base(BaseAddress::ZERO))
        .stored()
        .unwrap()
}

// "Data Object Header Shared Message Encoding" of the format specification, version 4.0, defines
// shared message version 3.
const SHARED_MESSAGE_VERSION_3: u8 = 3;
const WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
const TARGET_ADDRESS: u64 = 64;
const RECORD_TAIL: [u8; 16] = [
    0x01, 0x02, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xa5, 0x5a, 0x00, 0x7e,
];
const HEAP_TAIL: [u8; 3] = [0xa5, 0x5a, 0x7e];
