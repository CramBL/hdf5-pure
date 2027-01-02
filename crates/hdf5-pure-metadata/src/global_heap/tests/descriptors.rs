use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{
    BaseAddress, FormatError, LengthWidth, OffsetWidth, PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::{DecodePrefix as _, FormatWidths, VariableLengthDescriptor};
use rstest::rstest;
use test_util::bytes;
use test_util::global_heap;
use test_util::variable_length_descriptor::Address;
use test_util::widths::Widths;
use test_util_io::{NonResidentBytes, ObservedReadAt};

use super::super::{
    CachedGlobalHeapCollection, GlobalHeapId, GlobalHeapPayload, GlobalHeapReference,
};
use crate::address::{AddressMap, ImageFormat};
use crate::global_heap as crate_global_heap;

#[rstest]
#[case::heap_backed_empty(0, 7)]
#[case::multiple_elements(3, 400)]
#[case::full_wire_fields(u32::MAX, u32::from(u16::MAX))]
fn descriptor_resolution_preserves_stored_address_and_count_units(
    #[case] count: u32,
    #[case] index: u32,
    #[values(
        Address::Two(0x1234),
        Address::Four(0x1234_5678),
        Address::Eight(0x1234_5678_9abc_def0)
    )]
    address: Address,
) {
    let offsets = OffsetWidth::try_from(address.width()).unwrap();
    let raw = address.descriptor(count, index);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, offsets)
        .unwrap()
        .into_value();
    let GlobalHeapReference::Object(object) =
        GlobalHeapReference::resolve(descriptor, address_map(512)).unwrap()
    else {
        panic!("expected resolved global heap object");
    };
    assert_eq!(descriptor.collection_address().get(), address.get());
    assert_eq!(object.id().collection.get(), address.get() + 512);
    assert_eq!(object.id().index.get(), u16::try_from(index).unwrap());
    assert_eq!(object.element_count(), count);
    assert_eq!(object.payload_byte_len(2).unwrap(), u64::from(count) * 2);
}

#[rstest]
fn descriptor_resolution_classifies_zero_count_zero_or_undefined_as_null(
    #[values(
        Address::Two(0),
        Address::Four(0),
        Address::Eight(0),
        Address::Two(u16::MAX),
        Address::Four(u32::MAX),
        Address::Eight(u64::MAX)
    )]
    address: Address,
    #[values(0, 512)] base: u64,
) {
    let offsets = OffsetWidth::try_from(address.width()).unwrap();
    let raw = address.descriptor(0, u32::MAX);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, offsets)
        .unwrap()
        .into_value();
    assert_eq!(
        GlobalHeapReference::resolve(descriptor, address_map(base)).unwrap(),
        GlobalHeapReference::Null
    );
}

#[rstest]
fn descriptor_resolution_resolves_defined_references_even_with_zero_count(
    #[values(0, 1)] count: u32,
    #[values(
        Address::Two(0x1234),
        Address::Four(u32::from(u16::MAX)),
        Address::Eight(u64::from(u32::MAX))
    )]
    address: Address,
    #[values(0, 512)] base: u64,
) {
    let offsets = OffsetWidth::try_from(address.width()).unwrap();
    let raw = address.descriptor(count, u32::from(u16::MAX));
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, offsets)
        .unwrap()
        .into_value();
    assert_eq!(
        GlobalHeapReference::resolve(descriptor, address_map(base))
            .unwrap()
            .id(),
        Some(GlobalHeapId {
            collection: PhysicalAddress::new(base + address.get()),
            index: NonZeroU16::new(u16::MAX).unwrap(),
        })
    );
}

#[rstest]
fn descriptor_resolution_preserves_nonempty_zero_address_interpretation(
    #[values(Address::Two(0), Address::Four(0), Address::Eight(0))] address: Address,
    #[values(0, 512)] base: u64,
) {
    let offsets = OffsetWidth::try_from(address.width()).unwrap();
    let raw = address.descriptor(1, 7);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, offsets)
        .unwrap()
        .into_value();
    assert_eq!(
        GlobalHeapReference::resolve(descriptor, address_map(base))
            .unwrap()
            .id(),
        Some(GlobalHeapId {
            collection: PhysicalAddress::new(base),
            index: NonZeroU16::new(7).unwrap(),
        })
    );
}

#[rstest]
#[case::missing(0, IndexFailure::Missing)]
#[case::above_member_field(
    u32::from(u16::MAX) + 1,
    IndexFailure::Wide("global heap object index 65536 does not fit u16")
)]
#[case::full_wire_index(
    u32::MAX,
    IndexFailure::Wide("global heap object index 4294967295 does not fit u16")
)]
fn descriptor_resolution_rejects_invalid_member_indices(
    #[case] index: u32,
    #[case] expected: IndexFailure,
    #[values(0, 1)] count: u32,
    #[values(Address::Two(4096), Address::Four(4096), Address::Eight(4096))] address: Address,
) {
    let offsets = OffsetWidth::try_from(address.width()).unwrap();
    let raw = address.descriptor(count, index);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, offsets)
        .unwrap()
        .into_value();
    let expected = match expected {
        IndexFailure::Missing => FormatError::GlobalHeapObjectNotFound {
            collection_address: 4608,
            index: 0,
        },
        IndexFailure::Wide(message) => FormatError::VlDataError(message.into()),
    };
    assert_eq!(
        GlobalHeapReference::resolve(descriptor, address_map(512)).unwrap_err(),
        expected
    );
}

#[rstest]
fn descriptor_resolution_reports_undefined_before_resolution_or_index_narrowing(
    #[values(
        Address::Two(u16::MAX),
        Address::Four(u32::MAX),
        Address::Eight(u64::MAX)
    )]
    address: Address,
    #[values(1, u32::MAX)] count: u32,
) {
    let offsets = OffsetWidth::try_from(address.width()).unwrap();
    let raw = address.descriptor(count, u32::MAX);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, offsets)
        .unwrap()
        .into_value();
    assert_eq!(
        GlobalHeapReference::resolve(descriptor, address_map(512)).unwrap_err(),
        FormatError::VlDataError("non-empty VL element has an undefined heap address".into())
    );
}

#[rstest]
fn descriptor_resolution_reports_resolution_overflow_before_index_narrowing(
    #[values(0, 1)] count: u32,
) {
    let raw = Address::Eight(u64::MAX - 1).descriptor(count, u32::MAX);
    let descriptor = VariableLengthDescriptor::decode_prefix(&raw, OffsetWidth::Eight)
        .unwrap()
        .into_value();
    assert_eq!(
        GlobalHeapReference::resolve(descriptor, address_map(512)).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX - 1,
            length: 512,
        }
    );
}

#[test]
fn payload_resolution_distinguishes_null_from_defined_zero_length_objects() {
    let file = collection_file(8, Some(4096), &[(1, b"")], Patch::None);
    let descriptors = vec![
        descriptor_at(0, RelativeAddress::undefined(OffsetWidth::Eight), 0),
        descriptor_at(0, RelativeAddress::new(0), 0),
        descriptor_at(0, RelativeAddress::new(COLLECTION as u64), 1),
    ];
    assert_eq!(
        collect_payloads(
            &file.as_slice(),
            image_format(LengthWidth::Eight, BaseAddress::ZERO),
            &descriptors,
            1,
        )
        .unwrap(),
        vec![
            GlobalHeapPayload::Null,
            GlobalHeapPayload::Null,
            GlobalHeapPayload::Bytes(Vec::new()),
        ]
    );
}

#[test]
fn payload_resolution_scales_element_count_by_base_element_size() {
    let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let file = collection_file(8, Some(4096), &[(1, &bytes)], Patch::None);
    let descriptors = [descriptor_at(3, RelativeAddress::new(COLLECTION as u64), 1)];
    assert_eq!(
        collect_payloads(
            &file.as_slice(),
            image_format(LengthWidth::Eight, BaseAddress::ZERO),
            &descriptors,
            4,
        )
        .unwrap(),
        vec![GlobalHeapPayload::Bytes(bytes.to_vec())]
    );
}

#[rstest]
#[case::one_object(4096, &[(1, b"alpha".as_slice())], &[(1, 5)], &[b"alpha".as_slice()])]
#[case::an_empty_object(4096, &[(1, b"".as_slice())], &[(1, 0)], &[b"".as_slice()])]
#[case::a_prefix_of_an_object(4096, &[(1, b"alpha".as_slice())], &[(1, 3)], &[b"alp".as_slice()])]
#[case::free_space_ending_at_the_collection_end(
    4096,
    &[(1, b"alpha".as_slice()), (2, b"beta".as_slice())],
    &[(2, 4), (1, 5)],
    &[b"beta".as_slice(), b"alpha".as_slice()]
)]
#[case::one_alignment_past_the_minimum_size(
    4104,
    &[(1, b"alpha".as_slice())],
    &[(1, 5)],
    &[b"alpha".as_slice()]
)]
fn payload_resolution_returns_requested_objects(
    #[values(2, 4, 8)] lengths: usize,
    #[case] size: usize,
    #[case] objects: &[(u16, &[u8])],
    #[case] requests: &[(u16, u32)],
    #[case] expected: &[&[u8]],
) {
    assert_every_reader_returns(
        &collection_file(lengths, Some(size), objects, Patch::None),
        &descriptors_for(requests),
        lengths,
        BaseAddress::ZERO,
        &Ok(expected.iter().copied().map(payload).collect()),
    );
}

#[rstest]
#[case::zero([0; 8])]
#[case::nonzero_prefix([7, 0, 0, 0, 0, 0, 0, 0])]
#[case::nonzero_bytes([0xff; 8])]
fn payload_resolution_returns_an_object_before_an_implied_free_tail(
    #[values(2, 4, 8)] lengths: usize,
    #[case] tail: [u8; 8],
) {
    let object = [9u8; 4056];
    let mut file = collection_file(lengths, Some(4096), &[(1, &object)], Patch::None);
    file[COLLECTION + 4088..COLLECTION + 4096].copy_from_slice(&tail);
    assert_every_reader_returns(
        &file,
        &descriptors_for(&[(1, 4056)]),
        lengths,
        BaseAddress::ZERO,
        &Ok(vec![payload(&object)]),
    );
}

#[rstest]
#[case::every_object(&(1..=2000).collect::<Vec<u16>>())]
#[case::a_sparse_lookup(&[1500, 7, 2000])]
fn payload_resolution_finds_objects_among_many(
    #[values(2, 4, 8)] lengths: usize,
    #[case] requested: &[u16],
) {
    let payloads: Vec<[u8; 2]> = (1..=2000u16).map(u16::to_le_bytes).collect();
    let objects: Vec<(u16, &[u8])> = (1..)
        .zip(payloads.iter().map(<[u8; 2]>::as_slice))
        .collect();
    let requests: Vec<(u16, u32)> = requested.iter().map(|&index| (index, 2)).collect();
    assert_every_reader_returns(
        &collection_file(lengths, None, &objects, Patch::None),
        &descriptors_for(&requests),
        lengths,
        BaseAddress::ZERO,
        &Ok(requested
            .iter()
            .map(|index| payload(&index.to_le_bytes()))
            .collect()),
    );
}

#[rstest]
fn payload_resolution_returns_an_object_larger_than_a_two_byte_length(
    #[values(4, 8)] lengths: usize,
) {
    let large = vec![7; 70_000];
    assert_every_reader_returns(
        &collection_file(lengths, None, &[(1, &large)], Patch::None),
        &descriptors_for(&[(1, 70_000)]),
        lengths,
        BaseAddress::ZERO,
        &Ok(vec![payload(&large)]),
    );
}

#[rstest]
#[case::a_collection_size_below_the_minimum(
    &[(1, b"alpha".as_slice())],
    Patch::Length { at: 8, value: 4095 },
    1,
    FormatError::GlobalHeapCollectionTooSmall { collection_address: 512, size: 4095 }
)]
#[case::an_unaligned_collection_size(
    &[(1, b"alpha".as_slice())],
    Patch::Length { at: 8, value: 4100 },
    1,
    FormatError::UnalignedGlobalHeapCollection { collection_address: 512, size: 4100 }
)]
#[case::a_duplicate_index_after_the_requested_one(
    &[(1, b"first".as_slice()), (2, b"second".as_slice()), (1, b"again".as_slice())],
    Patch::None,
    1,
    FormatError::DuplicateGlobalHeapObjectIndex { collection_address: 512, index: 1 }
)]
#[case::bytes_after_the_free_space(
    &[(1, b"alpha".as_slice())],
    Patch::Length { at: 48, value: 4048 },
    1,
    FormatError::MisplacedGlobalHeapFreeSpace {
        address: 552,
        size: 4048,
        collection_end: 4608,
    }
)]
#[case::a_final_object_past_the_collection_end(
    &[(1, b"first".as_slice()), (2, b"second".as_slice())],
    Patch::Length { at: 48, value: 4041 },
    1,
    FormatError::GlobalHeapObjectOutsideCollection {
        address: 552,
        index: 2,
        collection_end: 4608,
    }
)]
#[case::an_absent_index(
    &[(1, b"first".as_slice())],
    Patch::None,
    2,
    FormatError::GlobalHeapObjectNotFound { collection_address: 512, index: 2 }
)]
#[case::index_zero(
    &[(1, b"first".as_slice())],
    Patch::None,
    0,
    FormatError::GlobalHeapObjectNotFound { collection_address: 512, index: 0 }
)]
fn payload_resolution_rejects_malformed_collections_and_absent_objects(
    #[values(2, 4, 8)] lengths: usize,
    #[case] objects: &[(u16, &[u8])],
    #[case] patch: Patch,
    #[case] index: u16,
    #[case] expected: FormatError,
) {
    assert_every_reader_returns(
        &collection_file(lengths, Some(4096), objects, patch),
        &descriptors_for(&[(index, 1)]),
        lengths,
        BaseAddress::ZERO,
        &Err(expected),
    );
}

#[test]
fn payload_resolution_reports_unexpected_eof_for_truncated_collection() {
    let mut file = collection_file(8, None, &[(1, b"alpha")], Patch::None);
    file.truncate(4600);
    assert_every_reader_returns(
        &file,
        &descriptors_for(&[(1, 5)]),
        8,
        BaseAddress::ZERO,
        &Err(FormatError::UnexpectedSourceEof {
            expected: 4608,
            available: 4600,
        }),
    );
}

#[rstest]
#[case::read(4096, Ok(vec![payload(b"alpha")]))]
#[case::rejected(
    4095,
    Err(FormatError::GlobalHeapCollectionTooSmall { collection_address: 1536, size: 4095 })
)]
fn payload_resolution_relocates_collection_by_base_address(
    #[case] size: u64,
    #[case] expected: Result<Vec<GlobalHeapPayload>, FormatError>,
) {
    let mut collection = global_heap::collection(&[global_heap::Object::new(1, b"alpha")], WIDTHS);
    bytes::set_uint_at(&mut collection, 8, 8, size);
    let mut file = vec![0; USERBLOCK + 1024];
    file.extend_from_slice(&collection);
    let descriptors = [descriptor_at(5, RelativeAddress::new(1024), 1)];
    assert_every_reader_returns(
        &file,
        &descriptors,
        8,
        BaseAddress::new(USERBLOCK as u64),
        &expected,
    );
}

#[test]
fn payload_resolution_reads_collection_above_four_gib_through_portable_reader() {
    struct Sparse {
        start: u64,
        bytes: Vec<u8>,
    }

    impl ReadAt<PhysicalAddress> for Sparse {
        fn len(&self) -> u64 {
            self.start + self.bytes.len() as u64
        }

        fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
            let at = address.get().checked_sub(self.start).unwrap();
            self.bytes
                .as_slice()
                .read_into(PhysicalAddress::new(at), buf)
        }
    }

    let address = (1u64 << 32) + 4096;
    let source = Sparse {
        start: address,
        bytes: global_heap::collection(
            &[
                global_heap::Object::new(1, b"alpha"),
                global_heap::Object::new(2, b"beta"),
            ],
            WIDTHS,
        ),
    };
    let descriptors = [
        descriptor_at(5, RelativeAddress::new(address), 1),
        descriptor_at(4, RelativeAddress::new(address), 2),
    ];
    assert_eq!(
        collect_payloads(
            &source,
            image_format(LengthWidth::Eight, BaseAddress::ZERO),
            &descriptors,
            1,
        )
        .unwrap(),
        vec![payload(b"alpha"), payload(b"beta")]
    );
}

#[test]
fn cached_payload_resolution_reuses_single_collection_without_rewalking_and_falls_back_for_multiple()
 {
    let first_addr = RelativeAddress::new(512);
    let first_collection = global_heap::collection(
        &[
            global_heap::Object::new(1, b"alpha"),
            global_heap::Object::new(2, b"bravo"),
        ],
        WIDTHS,
    );
    let second_addr = RelativeAddress::new(512 + first_collection.len() as u64);
    let second_collection = global_heap::collection(
        &[
            global_heap::Object::new(1, b"charlie"),
            global_heap::Object::new(2, b"delta"),
        ],
        WIDTHS,
    );
    let mut file = vec![0u8; 512];
    file.extend_from_slice(&first_collection);
    file.extend_from_slice(&second_collection);

    let source = ObservedReadAt::new(NonResidentBytes::new(&file).with_owned_metadata());
    let format = image_format(LengthWidth::Eight, BaseAddress::ZERO);
    let mut cache: Option<CachedGlobalHeapCollection> = None;

    let first = collect_payloads_cached(
        &source,
        format,
        &[descriptor_at(5, first_addr, 1)],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(first, vec![payload(b"alpha")]);
    assert_eq!(source.reads_at(first_addr.get()), 1);
    let reads_after_first = source.read_count();
    assert_eq!(
        cache.as_ref().map(CachedGlobalHeapCollection::address),
        Some(PhysicalAddress::new(first_addr.get()))
    );

    let second = collect_payloads_cached(
        &source,
        format,
        &[
            descriptor_at(0, RelativeAddress::new(0), 0),
            descriptor_at(5, first_addr, 2),
        ],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(second, vec![GlobalHeapPayload::Null, payload(b"bravo")]);
    assert_eq!(source.reads_at(first_addr.get()), 1);
    assert_eq!(source.read_count(), reads_after_first + 1);

    let multi = collect_payloads_cached(
        &source,
        format,
        &[
            descriptor_at(5, first_addr, 1),
            descriptor_at(7, second_addr, 1),
            descriptor_at(5, first_addr, 2),
            descriptor_at(5, second_addr, 2),
        ],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(
        multi,
        vec![
            payload(b"alpha"),
            payload(b"charlie"),
            payload(b"bravo"),
            payload(b"delta"),
        ]
    );
    assert_eq!(source.reads_at(first_addr.get()), 2);
    assert_eq!(source.reads_at(second_addr.get()), 1);
    assert_eq!(
        cache.as_ref().map(CachedGlobalHeapCollection::address),
        Some(PhysicalAddress::new(first_addr.get()))
    );

    let reads_before_third = source.read_count();
    let third = collect_payloads_cached(
        &source,
        format,
        &[descriptor_at(5, first_addr, 1)],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(third, vec![payload(b"alpha")]);
    assert_eq!(source.reads_at(first_addr.get()), 2);
    assert_eq!(source.read_count(), reads_before_third + 1);

    let replaced = collect_payloads_cached(
        &source,
        format,
        &[descriptor_at(7, second_addr, 1)],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(replaced, vec![payload(b"charlie")]);
    assert_eq!(source.reads_at(second_addr.get()), 2);
    assert_eq!(
        cache.as_ref().map(CachedGlobalHeapCollection::address),
        Some(PhysicalAddress::new(second_addr.get()))
    );
    let reads_after_replace = source.read_count();

    let second_hit = collect_payloads_cached(
        &source,
        format,
        &[descriptor_at(5, second_addr, 2)],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(second_hit, vec![payload(b"delta")]);
    assert_eq!(source.reads_at(second_addr.get()), 2);
    assert_eq!(source.read_count(), reads_after_replace + 1);
}

#[test]
fn cached_payload_resolution_caches_multiple_descriptors_in_one_collection() {
    let collection_addr = RelativeAddress::new(COLLECTION as u64);
    let file = collection_file(8, None, &[(1, b"alpha"), (2, b"bravo")], Patch::None);
    let source = ObservedReadAt::new(NonResidentBytes::new(&file).with_owned_metadata());
    let format = image_format(LengthWidth::Eight, BaseAddress::ZERO);
    let mut cache: Option<CachedGlobalHeapCollection> = None;

    let first = collect_payloads_cached(
        &source,
        format,
        &[
            descriptor_at(5, collection_addr, 1),
            descriptor_at(5, collection_addr, 2),
        ],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(first, vec![payload(b"alpha"), payload(b"bravo")]);
    assert_eq!(source.reads_at(collection_addr.get()), 1);
    assert_eq!(
        cache.as_ref().map(CachedGlobalHeapCollection::address),
        Some(PhysicalAddress::new(collection_addr.get()))
    );
    let reads_after_first = source.read_count();

    let second = collect_payloads_cached(
        &source,
        format,
        &[
            descriptor_at(5, collection_addr, 2),
            descriptor_at(5, collection_addr, 1),
        ],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(second, vec![payload(b"bravo"), payload(b"alpha")]);
    assert_eq!(source.reads_at(collection_addr.get()), 1);
    assert_eq!(source.read_count(), reads_after_first + 2);
}

#[test]
fn cached_payload_resolution_falls_back_on_two_distinct_collections() {
    let first_addr = RelativeAddress::new(COLLECTION as u64);
    let first_collection =
        global_heap::collection(&[global_heap::Object::new(1, b"alpha")], WIDTHS);
    let second_addr = RelativeAddress::new(COLLECTION as u64 + first_collection.len() as u64);
    let second_collection =
        global_heap::collection(&[global_heap::Object::new(1, b"charlie")], WIDTHS);
    let mut file = vec![0u8; COLLECTION];
    file.extend_from_slice(&first_collection);
    file.extend_from_slice(&second_collection);

    let format = image_format(LengthWidth::Eight, BaseAddress::ZERO);
    let mut cache: Option<CachedGlobalHeapCollection> = None;

    let payloads = collect_payloads_cached(
        &file.as_slice(),
        format,
        &[
            descriptor_at(5, first_addr, 1),
            descriptor_at(7, second_addr, 1),
        ],
        1,
        &mut cache,
    )
    .unwrap();
    assert_eq!(payloads, vec![payload(b"alpha"), payload(b"charlie")]);
    assert!(cache.is_none());
}

#[test]
fn cached_payload_resolution_preserves_error_precedence_and_existing_cache_slot() {
    let valid_addr = RelativeAddress::new(COLLECTION as u64);
    let file = collection_file(8, None, &[(1, b"ok")], Patch::None);
    let format = image_format(LengthWidth::Eight, BaseAddress::ZERO);
    let mut cache: Option<CachedGlobalHeapCollection> = None;

    let invalid_first = [
        descriptor_at(1, RelativeAddress::undefined(OffsetWidth::Eight), 1),
        descriptor_at(2, valid_addr, 1),
    ];
    assert_eq!(
        collect_payloads_cached(&file.as_slice(), format, &invalid_first, 1, &mut cache)
            .unwrap_err(),
        FormatError::VlDataError("non-empty VL element has an undefined heap address".into())
    );
    assert!(cache.is_none());

    assert_eq!(
        collect_payloads_cached(
            &file.as_slice(),
            format,
            &[descriptor_at(2, valid_addr, 1)],
            1,
            &mut cache,
        )
        .unwrap(),
        vec![payload(b"ok")]
    );
    assert_eq!(
        cache.as_ref().map(CachedGlobalHeapCollection::address),
        Some(PhysicalAddress::new(valid_addr.get()))
    );

    assert_eq!(
        collect_payloads_cached(
            &file.as_slice(),
            format,
            &[descriptor_at(3, valid_addr, 1)],
            1,
            &mut cache,
        )
        .unwrap_err(),
        FormatError::VlDataError("a 3-byte read exceeds global heap object size 2".into())
    );

    assert_eq!(
        collect_payloads_cached(
            &file.as_slice(),
            format,
            &[descriptor_at(1, RelativeAddress::new(0), 1)],
            1,
            &mut cache,
        )
        .unwrap_err(),
        FormatError::InvalidGlobalHeapSignature
    );
    assert_eq!(
        cache.as_ref().map(CachedGlobalHeapCollection::address),
        Some(PhysicalAddress::new(valid_addr.get()))
    );
}

fn address_map(base: u64) -> AddressMap {
    AddressMap::from_effective_base(BaseAddress::new(base))
}

fn image_format(lengths: LengthWidth, base: BaseAddress) -> ImageFormat {
    ImageFormat::new(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths,
        },
        AddressMap::from_effective_base(base),
    )
}

fn length_width(lengths: usize) -> LengthWidth {
    match lengths {
        2 => LengthWidth::Two,
        4 => LengthWidth::Four,
        8 => LengthWidth::Eight,
        other => panic!("unsupported test length width {other}"),
    }
}

fn descriptor_at(count: u32, collection: RelativeAddress, index: u32) -> VariableLengthDescriptor {
    VariableLengthDescriptor::new(OffsetWidth::Eight, count, collection, index).unwrap()
}

fn descriptors_for(requests: &[(u16, u32)]) -> Vec<VariableLengthDescriptor> {
    requests
        .iter()
        .map(|&(index, count)| {
            descriptor_at(
                count,
                RelativeAddress::new(COLLECTION as u64),
                u32::from(index),
            )
        })
        .collect()
}

fn collect_payloads(
    source: &(impl ReadAt<PhysicalAddress> + ?Sized),
    format: ImageFormat,
    descriptors: &[VariableLengthDescriptor],
    element_size: usize,
) -> Result<Vec<GlobalHeapPayload>, FormatError> {
    let mut payloads = Vec::with_capacity(descriptors.len());
    crate_global_heap::visit_descriptor_payloads(
        source,
        format,
        descriptors,
        element_size,
        |payload| {
            payloads.push(payload);
        },
    )?;
    Ok(payloads)
}

fn collect_payloads_cached(
    source: &(impl ReadAt<PhysicalAddress> + ?Sized),
    format: ImageFormat,
    descriptors: &[VariableLengthDescriptor],
    element_size: usize,
    cache: &mut Option<CachedGlobalHeapCollection>,
) -> Result<Vec<GlobalHeapPayload>, FormatError> {
    let mut payloads = Vec::with_capacity(descriptors.len());
    crate_global_heap::visit_descriptor_payloads_cached(
        source,
        format,
        descriptors,
        element_size,
        cache,
        |payload| {
            payloads.push(payload);
        },
    )?;
    Ok(payloads)
}

fn assert_every_reader_returns(
    file: &[u8],
    descriptors: &[VariableLengthDescriptor],
    lengths: usize,
    base: BaseAddress,
    expected: &Result<Vec<GlobalHeapPayload>, FormatError>,
) {
    let format = image_format(length_width(lengths), base);
    assert_eq!(collect_payloads(&file, format, descriptors, 1), *expected);
}

fn collection_file(
    lengths: usize,
    size: Option<usize>,
    objects: &[(u16, &[u8])],
    patch: Patch,
) -> Vec<u8> {
    let objects: Vec<_> = objects
        .iter()
        .map(|&(index, data)| global_heap::Object::new(index, data))
        .collect();
    let widths = Widths::new(8, lengths);
    let mut collection = match size {
        Some(size) => global_heap::collection_of_size(&objects, widths, size),
        None => global_heap::collection(&objects, widths),
    };
    match patch {
        Patch::None => {}
        Patch::Length { at, value } => {
            bytes::set_uint_at(&mut collection, at, lengths, value);
        }
    }
    let mut file = vec![0; COLLECTION];
    file.extend_from_slice(&collection);
    file
}

fn payload(data: &[u8]) -> GlobalHeapPayload {
    GlobalHeapPayload::Bytes(data.to_vec())
}

enum IndexFailure {
    Missing,
    Wide(&'static str),
}

#[derive(Clone, Copy)]
enum Patch {
    Length { at: usize, value: u64 },
    None,
}

const COLLECTION: usize = 512;
const USERBLOCK: usize = 512;
const WIDTHS: Widths = Widths::EIGHT;
