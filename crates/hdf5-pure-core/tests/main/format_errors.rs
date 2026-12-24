extern crate alloc;

use alloc::collections::TryReserveError;
use core::error::Error;
use core::ops::Bound;
use core::str::Utf8Error;

use hdf5_pure_core::AddressRange;
use hdf5_pure_core::CompoundMember;
use hdf5_pure_core::CustomFilterId;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::EditStorageConflict;
use hdf5_pure_core::EnumMember;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FloatingPointField;
use hdf5_pure_core::FloatingPointType;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::NumericDatatypeProperty;
use hdf5_pure_core::PhysicalAddress;

#[test]
fn edit_storage_conflicts_have_no_source() {
    let conflict = EditStorageConflict::Truncation {
        proposed: PhysicalAddress::new(64),
        required: PhysicalAddress::new(128),
    };
    assert!(Error::source(&conflict).is_none());
}

#[test]
fn allocation_failure_exposes_its_reservation_error() {
    let source = Vec::<u8>::new().try_reserve(usize::MAX).unwrap_err();
    let error = FormatError::AllocationFailed {
        values: usize::MAX,
        source: source.clone(),
    };
    assert_eq!(
        Error::source(&error)
            .unwrap()
            .downcast_ref::<TryReserveError>(),
        Some(&source)
    );
}

#[rstest::rstest]
#[case::local_heap(|source| FormatError::InvalidLocalHeapName { offset: 8, source })]
#[case::soft_link(|source| FormatError::InvalidSoftLinkEncoding { source })]
fn utf8_decoding_errors_expose_their_source(#[case] make_error: fn(Utf8Error) -> FormatError) {
    let source = core::str::from_utf8(core::slice::from_ref(&u8::MAX)).unwrap_err();
    let error = make_error(source);
    assert_eq!(
        Error::source(&error).unwrap().downcast_ref::<Utf8Error>(),
        Some(&source)
    );
}

#[test]
fn unsupported_external_storage_formats_the_reason() {
    assert_eq!(
        FormatError::UnsupportedExternalStorage.to_string(),
        "dataset stores its elements in external files, which this reader does not follow"
    );
}

#[rstest::rstest]
#[case::bounds(EditStorageConflict::Bounds { range: storage_range(4_294_967_600, 16), end: PhysicalAddress::new(4_294_967_608) }, "range 4294967600 to 4294967616 extends past 4294967608")]
#[case::overlap(EditStorageConflict::Overlap { first: storage_range(4_294_967_600, 16), second: storage_range(4_294_967_608, 16) }, "ranges 4294967600 to 4294967616 and 4294967608 to 4294967624 overlap")]
#[case::truncation(EditStorageConflict::Truncation { proposed: PhysicalAddress::new(4_294_967_600), required: PhysicalAddress::new(4_294_967_616) }, "proposed end 4294967600 precedes required end 4294967616")]
fn edit_storage_diagnostics_preserve_physical_geometry(
    #[case] error: EditStorageConflict,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

fn storage_range(start: u64, length: u64) -> AddressRange<PhysicalAddress> {
    AddressRange::new(PhysicalAddress::new(start), length).unwrap()
}

#[test]
fn enumeration_offset_width_diagnostic_includes_both_widths() {
    let error = FormatError::EnumBaseOffsetWidthMismatch {
        source_offset_size: 4,
        destination_offset_size: 8,
    };
    assert_eq!(
        error.to_string(),
        "cannot write enumeration values with 4-byte base datatype offsets to a destination \
         that uses 8-byte offsets"
    );
}

#[rstest::rstest]
#[case::decoded_size_limit(
    FormatError::DecodedSizeLimitExceeded {
        expected_decoded_size: 4_294_967_600,
        filter_id: 32_001,
        output_limit: 4_294_967_604,
        minimum_output_size: 4_294_967_605,
    },
    "filter 32001 output needs at least 4294967605 bytes, above limit 4294967604 for a payload expected to decode to 4294967600 bytes"
)]
#[case::resource_limit(
    FormatError::ResourceLimit { limit: 4_294_967_600, required: 4_294_967_616 },
    "resource requires 4294967616, above limit 4294967600"
)]
#[case::decoded_size(
    FormatError::DecodedSizeMismatch { expected: 4_294_967_600, actual: 4_294_967_616 },
    "decoded payload has 4294967616 bytes, expected 4294967600"
)]
#[case::wrong_layout(FormatError::WrongLayout, "reference belongs to another layout")]
#[case::reserved_heap_bits(
    FormatError::InvalidFractalHeapIdFlags(0x01),
    "reserved bits in fractal heap ID: 0x01"
)]
#[case::heap_id_version(
    FormatError::UnsupportedFractalHeapIdVersion(1),
    "unsupported fractal heap ID version: 1"
)]
fn huge_object_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::duplicate_creation_index(
    FormatError::DuplicateAttributeCreationIndex(17),
    "duplicate attribute creation index 17"
)]
#[case::duplicate_name(FormatError::DuplicateAttributeName("a\nb".into()), "duplicate attribute name \"a\\nb\"")]
#[case::creation_counter(FormatError::InvalidAttributeCreationCounter { index: 7, next: 3 }, "attribute creation index 7 is not below the next index 3")]
#[case::phase_change(FormatError::InvalidAttributePhaseChange { max_compact: 7, min_dense: 8 }, "attribute minimum dense count 8 exceeds maximum compact count 7")]
fn attribute_creation_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::duplicate(FormatError::DuplicateGroupInfo, "duplicate Group Info message")]
#[case::flags(
    FormatError::InvalidGroupInfoFlags(0x80),
    "reserved bits in Group Info flags: 0x80"
)]
#[case::length(FormatError::InvalidGroupInfoLength { expected: 6, actual: 4 }, "Group Info message has 4 bytes, expected 6")]
#[case::thresholds(FormatError::InvalidGroupInfoThresholds { max_compact: 3, min_dense: 4 }, "Group Info minimum dense count 4 exceeds maximum compact count 3")]
#[case::version(
    FormatError::InvalidGroupInfoVersion(1),
    "unsupported Group Info version: 1"
)]
fn group_info_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::chunk_length(
    FormatError::InvalidObjectHeaderChunkLength { index: 17, length: 4_294_967_600 },
    "object-header chunk 17 cannot represent its records in 4294967600 bytes"
)]
#[case::allocation_length(
    FormatError::ObjectHeaderAllocationLengthMismatch { expected: 4_294_967_600, actual: 4_294_967_616 },
    "object-header chunks cover 4294967616 bytes, expected 4294967600"
)]
fn object_header_allocation_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[test]
fn enum_member_accessors_return_the_stored_name_and_value() {
    let member = EnumMember::new(DatatypeMemberName::new("value").unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(member.name().as_bytes(), b"value");
    assert_eq!(member.value(), &[1, 2, 3, 4]);
}

#[rstest::rstest]
#[case::empty(FormatError::InvalidEnumerationMemberCount { count: 0 }, "invalid enumeration member count 0")]
#[case::empty_name(FormatError::EmptyEnumMemberName { index: 2 }, "enumeration member 2 has an empty name")]
#[case::duplicate_name(FormatError::DuplicateEnumMemberName(DatatypeMemberName::new("x\ny").unwrap()), "duplicate enumeration member name \"x\\ny\"")]
#[case::duplicate_non_utf8_name(FormatError::DuplicateEnumMemberName(DatatypeMemberName::new(b"\xff").unwrap()), "duplicate enumeration member name \"\\xff\"")]
#[case::duplicate_value(FormatError::DuplicateEnumMemberValue { first: DatatypeMemberName::new("x\ny").unwrap(), second: DatatypeMemberName::new("z").unwrap() }, "enumeration members \"x\\ny\" and \"z\" have the same stored value")]
fn enumeration_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[test]
fn compound_member_accessors_return_the_stored_fields() {
    let datatype = Datatype::FixedPoint(FixedPointType::u32());
    let member = CompoundMember::new(DatatypeMemberName::from(c"field"), 3, datatype.clone());
    assert_eq!(member.name().as_bytes(), b"field");
    assert_eq!(member.byte_offset(), 3);
    assert_eq!(member.datatype(), &datatype);
}

#[rstest::rstest]
#[case::duplicate_member(FormatError::DuplicateGlobalHeapMemberIndex { index: 400 }, "global heap members hold index 400 more than once")]
#[case::insufficient_capacity(FormatError::GlobalHeapCapacityExceeded { capacity: HEAP_MINIMUM, required: HEAP_MINIMUM + HEAP_ALIGNMENT }, "global heap members require 4104 bytes, beyond capacity 4096")]
#[case::minimum_capacity(FormatError::GlobalHeapCapacityTooSmall { capacity: HEAP_MINIMUM - HEAP_ALIGNMENT, minimum: HEAP_MINIMUM }, "global heap capacity 4088 is below the minimum 4096")]
#[case::alignment(FormatError::UnalignedGlobalHeapCapacity { capacity: HEAP_MINIMUM + 1, alignment: HEAP_ALIGNMENT }, "global heap capacity 4097 is not aligned to 8 bytes")]
fn global_heap_validation_errors_report_unplaced_inputs(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::platform(FormatError::ValueTooLargeForPlatform { value: 4_294_967_296, target: "the address space" }, "value 4294967296 does not fit in the address space on this platform")]
#[case::representation(FormatError::ValueTooLargeForRepresentation { value: 65_536, target: "16 bits" }, "value 65536 does not fit in 16 bits")]
#[case::member_array(FormatError::CompoundArraySizeOverflow { size: 65_536, extent: 65_537 }, "compound member array size 65536 times extent 65537 exceeds 32 bits")]
#[case::element_count(FormatError::DataspaceElementCountOverflow { count: 4_294_967_296, dimension: 4_294_967_297 }, "dataspace element count 4294967296 times dimension 4294967297 exceeds 64 bits")]
#[case::dataset_size(FormatError::DatasetSizeOverflow { size: 4_294_967_296, dimension: 4_294_967_297 }, "dataset byte size 4294967296 times dimension 4294967297 exceeds 64 bits")]
#[case::offset(FormatError::OffsetOverflow { offset: u64::MAX, length: 1 }, "offset arithmetic overflow: 18446744073709551615 + 1 exceeds 64 bits")]
#[case::free_section(FormatError::InvalidFreeSpaceSectionSize { size: 9, maximum: 8 }, "free-space section size 9 is outside the range 1 to 8 bytes")]
#[case::deflate_level(FormatError::InvalidDeflateLevel { level: 10 }, "deflate level 10 is outside 0 to 9")]
fn numeric_limit_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::inclusive_end(Bound::Included(5), Bound::Included(3), "starts at 5 and ends at 3")]
#[case::exclusive_end(
    Bound::Included(5),
    Bound::Excluded(3),
    "starts at 5 and ends before 3"
)]
#[case::exclusive_start(
    Bound::Excluded(5),
    Bound::Excluded(3),
    "starts after 5 and ends before 3"
)]
#[case::unbounded_end(
    Bound::Excluded(u64::MAX),
    Bound::Unbounded,
    "starts after 18446744073709551615 and has no end"
)]
#[case::unbounded_start(
    Bound::Unbounded,
    Bound::Included(u64::MAX),
    "has no start and ends at 18446744073709551615"
)]
fn region_range_diagnostic_describes_both_bounds(
    #[case] start: Bound<u64>,
    #[case] end: Bound<u64>,
    #[case] expected: &str,
) {
    let error = FormatError::InvalidRegionRange {
        dimension: 2,
        start,
        end,
    };
    assert_eq!(
        error.to_string(),
        format!("region dimension 2 has an invalid range that {expected}")
    );
}

#[rstest::rstest]
#[case::maximum_count(FormatError::InvalidDataspaceDimensionCount { rank: 2, dimensions: 1, maximum_dimensions: Some(3) }, "dataspace of rank 2 has 1 dimensions and 3 maximum dimensions")]
#[case::absent_maximum(FormatError::InvalidDataspaceDimensionCount { rank: 2, dimensions: 1, maximum_dimensions: None }, "dataspace of rank 2 has 1 dimensions and no maximum dimensions")]
#[case::homogeneous_complex(FormatError::UnsupportedComplexForm { homogeneous: true, form: 1 }, "unsupported homogeneous complex datatype form 1")]
#[case::heterogeneous_complex(FormatError::UnsupportedComplexForm { homogeneous: false, form: 0 }, "unsupported heterogeneous complex datatype form 0")]
#[case::complex_parent(FormatError::InvalidComplexParent { class: 0 }, "complex parent datatype has class 0, expected floating-point")]
#[case::missing_property(FormatError::MissingNumericDatatypeProperty { class: 1, property: NumericDatatypeProperty::ExponentBias }, "datatype class 1 requires the exponent bias property")]
#[case::field_range(FormatError::InvalidFloatingPointField { field: FloatingPointField::Sign, location: 32, size: 1, bit_offset: 0, bit_precision: 32 }, "floating-point sign field at bit 32 with size 1 is outside the significant range at offset 0 with precision 32")]
#[case::field_overlap(FormatError::OverlappingFloatingPointFields { first: FloatingPointField::Exponent, first_location: 22, first_size: 8, second: FloatingPointField::Mantissa, second_location: 0, second_size: 23 }, "floating-point exponent field at bit 22 with size 8 overlaps mantissa field at bit 0 with size 23")]
#[case::float_layout(FormatError::UnsupportedFloatingPointLayout { size: 2, layout: FloatingPointType::ieee754_binary16(DatatypeByteOrder::LittleEndian).layout() }, "unsupported 2-byte floating-point layout: bit offset 0, bit precision 16, sign at bit 15, 5-bit exponent at bit 10 with bias 15, 10-bit mantissa at bit 0 with an implied leading one")]
fn datatype_and_dataspace_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::known_filter_id(FormatError::InvalidCustomFilterId { id: 1 }, "filter identifier 1 belongs to a known filter")]
#[case::filter_name(FormatError::InvalidFilterName { filter_id: 300, reason: "invalid UTF-8" }, "invalid name for filter 300: invalid UTF-8")]
#[case::filter_count(FormatError::InvalidFilterPipelineField { field: "filter count", value: 33, maximum: 32 }, "filter pipeline filter count is 33, above maximum 32")]
#[case::link_name(FormatError::InvalidLinkNameBytes(b"a\xff/".to_vec()), "invalid link name bytes: \"a\\xff/\"")]
fn filter_and_link_diagnostics_preserve_their_fields(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[rstest::rstest]
#[case::known_without_recorded_name(
    FormatError::UnsupportedFilter {
        id: FilterId::Szip,
        name: None,
    },
    "unsupported filter: szip (id 4)"
)]
#[case::known_ignores_recorded_name_in_display(
    FormatError::UnsupportedFilter {
        id: FilterId::Szip,
        name: Some("custom-szip".into()),
    },
    "unsupported filter: szip (id 4)"
)]
#[case::custom_with_recorded_name(
    FormatError::UnsupportedFilter {
        id: FilterId::Custom(CustomFilterId::try_from(32001).unwrap()),
        name: Some("blosc".into()),
    },
    "unsupported filter: \"blosc\" (id 32001)"
)]
#[case::custom_without_recorded_name(
    FormatError::UnsupportedFilter {
        id: FilterId::Custom(CustomFilterId::try_from(40000).unwrap()),
        name: None,
    },
    "unsupported filter: 40000"
)]
#[case::custom_with_empty_recorded_name(
    FormatError::UnsupportedFilter {
        id: FilterId::Custom(CustomFilterId::try_from(40000).unwrap()),
        name: Some(String::new()),
    },
    "unsupported filter: 40000"
)]
fn unsupported_filter_display_formats_known_recorded_and_numeric_ids(
    #[case] error: FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

// Version 1 collections use this geometry ("Global Heap", format specification, version 4.0).
const HEAP_MINIMUM: u64 = 4096;

// Version 1 collections use this geometry ("Global Heap", format specification, version 4.0).
const HEAP_ALIGNMENT: u64 = 8;
