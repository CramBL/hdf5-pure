//! The types a caller reaches by value through the public API can also be
//! named.
//!
//! Every module in this crate is `pub(crate)`, so a type is public API only if
//! `lib.rs` re-exports it — but reading a `pub` field and calling an inherent
//! method need no name, so a type can be reachable and unwritable at once.
//! `File::superblock` hands back a [`Superblock`] and with it a
//! [`BaseAddress`], and `Error::MissingMessage` carries a [`MessageType`].
//!
//! This file is a separate crate, exactly like a consumer, which is what makes
//! it the gate for two things. A re-export dropped from `lib.rs` stops it
//! compiling. So does a *retyped* field of `Superblock`, which nothing else
//! catches: `cargo-semver-checks` ships no lint for one (`struct_pub_field_missing`
//! covers removal and rename), and it could not see these types anyway, since
//! its lints match items by importable path. That combination is how
//! `Superblock::base_address` changed from `u64` to `BaseAddress` in 0.40.0
//! with no finding and no changelog line, leaving callers a value they could
//! compare and print but not use as a number.

use core::num::NonZeroU64;

use hdf5_pure::AddressRange;
use hdf5_pure::CharacterSet;
use hdf5_pure::Datatype;
use hdf5_pure::EofAddress;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FilterDisposition;
use hdf5_pure::FilterId;
use hdf5_pure::FilterParameters;
use hdf5_pure::FormatError;
use hdf5_pure::LengthWidth;
use hdf5_pure::OffsetWidth;
use hdf5_pure::RelativeAddress;
use hdf5_pure::StringPadding;
use hdf5_pure::SuperblockStatusFlag;
use hdf5_pure::SuperblockStatusFlags;
use hdf5_pure::SuperblockVersion;
use hdf5_pure::TraversalLimit;
use hdf5_pure::UserblockSize;
use hdf5_pure::VariableLengthStringType;
use hdf5_pure::VariableLengthType;
use hdf5_pure::{
    Address, FreeSection, FreeSections, FreeSpaceManagerRole, FreeSpaceManagerSections,
    PersistedFreeSections, PhysicalAddress,
};
use hdf5_pure::{BaseAddress, Error, File, FileBuilder, LibVer, MessageType, Superblock};
use rstest::rstest;

use test_util::temp;

#[test]
fn file_space_settings_have_one_type_across_facade_and_core() {
    let settings: FileSpaceSettings = hdf5_pure_core::FileSpaceSettings::default();
    let copied = settings;
    assert_eq!(settings, copied);
    assert_eq!(settings, Clone::clone(&settings));
}

/// A consumer's own helper over the superblock: both types in one signature,
/// which is the thing that could not be written before.
fn image_start(sb: &Superblock) -> BaseAddress {
    sb.base_address()
}

/// What a consumer would use the superblock for — deciding which format a file
/// is in, since HDF5 1.8 cannot open a version 3 superblock at all — written as
/// a function over the type rather than inline at the call site.
fn format_of(sb: &Superblock) -> LibVer {
    LibVer::from_superblock_version(sb.version())
}

/// Checks public superblock accessor and address-helper signatures through consumer bindings.
const fn superblock_accessor_types(sb: &Superblock) {
    let _: fn(RelativeAddress) -> u64 = RelativeAddress::get;
    let _: fn(hdf5_pure_core::RelativeAddress) -> u64 = RelativeAddress::get;
    let _: fn(OffsetWidth) -> RelativeAddress = RelativeAddress::undefined;
    let _: fn(RelativeAddress, OffsetWidth) -> bool = RelativeAddress::is_undefined;
    let _: fn(hdf5_pure_core::OffsetWidth) -> RelativeAddress = RelativeAddress::undefined;
    let _: fn(RelativeAddress, hdf5_pure_core::OffsetWidth) -> bool = RelativeAddress::is_undefined;
    let _: fn(u64) -> EofAddress = EofAddress::new;
    let _: fn(EofAddress) -> u64 = EofAddress::get;
    let _: SuperblockVersion = sb.version();
    let _: hdf5_pure_core::SuperblockVersion = sb.version();
    let _: OffsetWidth = sb.offset_size();
    let _: LengthWidth = sb.length_size();
    let _: BaseAddress = sb.base_address();
    let _: EofAddress = sb.eof_address();
    let _: hdf5_pure_core::EofAddress = sb.eof_address();
    let _: RelativeAddress = sb.root_group_address();
    let _: Option<u16> = sb.group_leaf_node_k();
    let _: Option<u16> = sb.group_internal_node_k();
    let _: Option<u16> = sb.indexed_storage_internal_node_k();
    let _: Option<RelativeAddress> = sb.free_space_address();
    let _: Option<RelativeAddress> = sb.driver_info_address();
    let _: SuperblockStatusFlags = sb.consistency_flags();
    let _: hdf5_pure_core::SuperblockStatusFlags = sb.consistency_flags();
    let _: fn(SuperblockStatusFlags, SuperblockStatusFlag) -> bool =
        SuperblockStatusFlags::contains;
    let _: Option<RelativeAddress> = sb.superblock_extension_address();
    let _: Option<u32> = sb.checksum();
}

#[test]
fn the_superblock_and_its_base_address_can_both_be_named() {
    let path = temp::temp_path("hdf5_pure_api_surface_superblock.h5");
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    b.create_dataset("alpha").with_data::<f64>(&[1.0]);
    std::fs::write(&path, b.finish().unwrap()).unwrap();

    let file = File::open(&path).unwrap();
    let sb: &Superblock = file.superblock();
    superblock_accessor_types(sb);
    let base: BaseAddress = image_start(sb);
    assert_eq!(base.get(), 512, "the base is the userblock size");
    assert_eq!(
        sb.version(),
        SuperblockVersion::Three,
        "the default writer emits a version 3 superblock"
    );
    assert_eq!(format_of(sb), LibVer::V110);

    // Storable, not merely readable: a consumer can keep one past the file it
    // came from. Only the compiler can assert this — the binding names the type
    // and the read happens after the borrow it came from is gone.
    let kept: Superblock = sb.clone();
    drop(file);
    superblock_accessor_types(&kept);

    // The other half of the same question: bounds that select the 1.8 format
    // are visible through the same accessor.
    let old = temp::temp_path("hdf5_pure_api_surface_libver18.h5");
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("alpha").with_data::<f64>(&[1.0]);
    std::fs::write(&old, b.finish().unwrap()).unwrap();
    let file = File::open(&old).unwrap();
    assert_eq!(format_of(file.superblock()), LibVer::V18);
    assert_eq!(image_start(file.superblock()).get(), 0, "no userblock");
}

/// What a consumer does with the error: bind the message type out of the
/// variant and answer a question about it. Naming the type is what lets this be
/// a function at all rather than an arm that can only format its binding.
fn missing_message_id(e: &Error) -> Option<u16> {
    match e {
        Error::MissingMessage(t) => Some(t.to_u16()),
        _ => None,
    }
}

#[test]
fn a_header_message_type_can_be_named_where_an_error_hands_one_over() {
    let named = MessageType::from_u16(0x0008);
    assert_eq!(named, MessageType::DATA_LAYOUT);
    assert_eq!(
        missing_message_id(&Error::MissingMessage(named)),
        Some(0x0008)
    );

    const UNKNOWN_TYPE: u16 = 0x7FFF;

    let unknown = MessageType::from_u16(UNKNOWN_TYPE);
    assert_eq!(unknown.unknown_id(), Some(UNKNOWN_TYPE));
    assert_eq!(
        missing_message_id(&Error::MissingMessage(unknown)),
        Some(UNKNOWN_TYPE)
    );

    assert_eq!(missing_message_id(&Error::SwmrUnsupported), None);
}

#[rstest]
#[case::depth(
    TraversalLimit::Depth,
    "the object graph nests groups more than 2 levels deep, the most a repack writes"
)]
#[case::links(
    TraversalLimit::Links,
    "the object graph holds more than 2 hard links, the most a traversal reads"
)]
#[case::objects(
    TraversalLimit::Objects,
    "the object graph holds more than 2 objects, the most a traversal reads"
)]
fn an_exceeded_traversal_limit_displays_its_count_and_maximum(
    #[case] limit: TraversalLimit,
    #[case] display: &str,
) {
    assert_eq!(
        Error::TraversalLimitExceeded { limit, maximum: 2 }.to_string(),
        display
    );
}

#[rstest]
#[case::depth(TraversalLimit::Depth, "levels of nested groups")]
#[case::links(TraversalLimit::Links, "hard links")]
#[case::objects(TraversalLimit::Objects, "objects")]
fn a_traversal_limit_displays_the_count_it_bounds(
    #[case] limit: TraversalLimit,
    #[case] display: &str,
) {
    assert_eq!(limit.to_string(), display);
}

#[rstest::rstest]
#[case::version_zero(SuperblockVersion::Zero, 0, LibVer::Earliest)]
#[case::version_one(SuperblockVersion::One, 1, LibVer::Earliest)]
#[case::version_two(SuperblockVersion::Two, 2, LibVer::V18)]
#[case::version_three(SuperblockVersion::Three, 3, LibVer::V110)]
fn a_public_superblock_version_has_a_wire_value_and_a_library_bound(
    #[case] version: SuperblockVersion,
    #[case] byte: u8,
    #[case] bound: LibVer,
) {
    assert_eq!(SuperblockVersion::try_from(byte).unwrap(), version);
    assert_eq!(version.get(), byte);
    assert_eq!(LibVer::from_superblock_version(version), bound);
    assert_eq!(
        match version {
            SuperblockVersion::Zero => 0,
            SuperblockVersion::One => 1,
            SuperblockVersion::Two => 2,
            SuperblockVersion::Three => 3,
        },
        byte
    );
    let version = hdf5_pure_core::SuperblockVersion::try_from(byte).unwrap();
    assert_eq!(
        match version {
            hdf5_pure_core::SuperblockVersion::Zero => 0,
            hdf5_pure_core::SuperblockVersion::One => 1,
            hdf5_pure_core::SuperblockVersion::Two => 2,
            hdf5_pure_core::SuperblockVersion::Three => 3,
        },
        byte
    );
}

#[rstest::rstest]
#[case::first_unsupported_version(4)]
#[case::maximum_byte(u8::MAX)]
fn public_superblock_versions_reject_unsupported_bytes(#[case] byte: u8) {
    assert_eq!(
        SuperblockVersion::try_from(byte).unwrap_err(),
        FormatError::UnsupportedVersion(byte)
    );
    assert_eq!(
        hdf5_pure_core::SuperblockVersion::try_from(byte).unwrap_err(),
        hdf5_pure_core::FormatError::UnsupportedVersion(byte)
    );
}

#[test]
fn empty_status_flags_support_public_const_queries() {
    const EMPTY: SuperblockStatusFlags = SuperblockStatusFlags::new();
    const IS_EMPTY: bool = EMPTY.is_empty();
    const HAS_WRITE: bool = EMPTY.contains(SuperblockStatusFlag::WriteAccess);
    const HAS_SWMR: bool = EMPTY.contains(SuperblockStatusFlag::SwmrWriteAccess);
    const IS_INCONSISTENT: bool = EMPTY.is_inconsistent();
    const BITS: u32 = EMPTY.bits();
    const UNKNOWN_BITS: u32 = EMPTY.unknown_bits();

    const {
        assert!(IS_EMPTY);
        assert!(!HAS_WRITE);
        assert!(!HAS_SWMR);
        assert!(!IS_INCONSISTENT);
        assert!(BITS == 0);
        assert!(UNKNOWN_BITS == 0);
    }
    assert_eq!(u8::try_from(EMPTY).unwrap(), 0);
    assert_eq!(EMPTY, SuperblockStatusFlags::default());
}

#[test]
fn filter_metadata_types_are_public() {
    let _: fn(&hdf5_pure::Filter) -> FilterId = hdf5_pure::Filter::id;
    let _: fn(&hdf5_pure::Filter) -> Option<&str> = hdf5_pure::Filter::recorded_name;
    let _: fn(&hdf5_pure::Filter) -> bool = hdf5_pure::Filter::is_optional;
    let _: fn(&hdf5_pure::Filter) -> FilterParameters = hdf5_pure::Filter::parameters;
    let _: fn(&hdf5_pure::Filter) -> u16 = hdf5_pure::Filter::flags;
    let _: fn(&hdf5_pure::Filter) -> &[u32] = hdf5_pure::Filter::client_data;
    let _: fn(&hdf5_pure::Dataset) -> Result<Vec<hdf5_pure::FilterId>, Error> =
        hdf5_pure::Dataset::filters;
    let _: fn(&hdf5_pure::Dataset) -> Result<Vec<hdf5_pure::Filter>, Error> =
        hdf5_pure::Dataset::filter_pipeline;
    let id: hdf5_pure::CustomFilterId = 40000_u16.try_into().unwrap();
    let id: hdf5_pure::FilterId = hdf5_pure::FilterId::Custom(id);
    assert_eq!(id.get(), 40000);
    fn assert_copy<T: Copy>() {}
    assert_copy::<FilterParameters>();
    let _: hdf5_pure::FilterParameters =
        hdf5_pure::FilterParameters::Deflate(hdf5_pure::DeflateLevel::Six);
    let _: hdf5_pure::FilterParameters =
        hdf5_pure::FilterParameters::ScaleOffset(hdf5_pure::ScaleOffset::Integer(0));
    let _: hdf5_pure::FilterParameters = hdf5_pure::FilterParameters::Lzf;
    let _: hdf5_pure::FilterParameters =
        hdf5_pure::FilterParameters::Zfp(hdf5_pure::ZfpRate::try_from(16.0).unwrap());
}

#[test]
fn numeric_datatype_payloads_and_accessors_are_public() {
    use core::num::{NonZeroU16, NonZeroU32};

    use hdf5_pure::{
        BitFieldType, ComplexType, Datatype, DatatypeByteOrder, FixedPointLayout, FixedPointType,
        FloatingPointLayout, FloatingPointType, TimeType,
    };

    let integer = FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 3, 9).unwrap();
    let _: NonZeroU32 = integer.size();
    let layout: FixedPointLayout = integer.layout();
    let fixed_precision: NonZeroU16 = layout.bit_precision();
    assert!(integer.signed());
    assert_eq!(
        (layout.signed(), layout.bit_offset(), fixed_precision.get()),
        (true, 3, 9)
    );
    let Datatype::FixedPoint(integer) = Datatype::FixedPoint(integer) else {
        panic!("expected FixedPoint");
    };
    assert_eq!(integer.byte_order(), DatatypeByteOrder::BigEndian);
    let float = FloatingPointType::ieee754_binary64(DatatypeByteOrder::LittleEndian);
    let layout: FloatingPointLayout = float.layout();
    let float_precision: NonZeroU16 = layout.bit_precision();
    assert_eq!(
        (
            float.size().get(),
            float_precision.get(),
            layout.exponent_size(),
            layout.mantissa_size()
        ),
        (8, 64, 11, 52)
    );
    let Datatype::FloatingPoint(float) = Datatype::FloatingPoint(float) else {
        panic!("expected FloatingPoint");
    };
    assert_eq!(float.layout(), FloatingPointLayout::IEEE754_BINARY64);
    assert_eq!(
        FloatingPointType::f32(),
        FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian)
    );
    assert_eq!(
        FloatingPointType::f64(),
        FloatingPointType::ieee754_binary64(DatatypeByteOrder::LittleEndian)
    );
    assert_eq!(
        FloatingPointType::ieee754_binary16(DatatypeByteOrder::LittleEndian).layout(),
        FloatingPointLayout::IEEE754_BINARY16
    );
    assert_eq!(
        ComplexType::f32(),
        ComplexType::new(FloatingPointType::f32()).unwrap()
    );
    assert_eq!(
        ComplexType::f64(),
        ComplexType::new(FloatingPointType::f64()).unwrap()
    );
    let bit_field = BitFieldType::new(1, DatatypeByteOrder::LittleEndian, 4, 4).unwrap();
    let bit_field_precision: NonZeroU16 = bit_field.bit_precision();
    assert_eq!(bit_field_precision.get(), 4);
    assert_eq!(Datatype::BitField(bit_field).fixed_size().unwrap().get(), 1);
    let time = TimeType::new(8, DatatypeByteOrder::LittleEndian, 64).unwrap();
    let time_precision: NonZeroU16 = time.bit_precision();
    assert_eq!(time_precision.get(), 64);
    assert_eq!(Datatype::Time(time).fixed_size().unwrap().get(), 8);
}

#[test]
fn userblock_properties_use_the_public_domain_type() {
    use hdf5_pure::FileCreateProperties;

    let _: fn(UserblockSize) -> u64 = UserblockSize::get;
    let _: fn(hdf5_pure_core::UserblockSize) -> u64 = UserblockSize::get;
    let _: fn(&mut FileBuilder, UserblockSize) -> &mut FileBuilder = FileBuilder::with_userblock;
    let _: fn(FileCreateProperties, UserblockSize) -> FileCreateProperties =
        FileCreateProperties::with_userblock;
    let properties = FileCreateProperties::new().with_userblock(UserblockSize::MIN);
    let size: UserblockSize = properties.userblock();
    assert_eq!(size, UserblockSize::MIN);
}

#[test]
fn creation_properties_use_public_file_space_settings() {
    use hdf5_pure::{
        FileCreateProperties, FileSpacePageSize, ManagedFileSpaceSettings, RepackOptions,
    };

    let _: fn(&mut FileBuilder, FileSpaceSettings) -> &mut FileBuilder =
        FileBuilder::with_file_space_settings;
    let _: fn(&mut FileBuilder, ManagedFileSpaceSettings) -> &mut FileBuilder =
        FileBuilder::with_file_space_settings;
    let _: fn(FileCreateProperties, FileSpaceSettings) -> FileCreateProperties =
        FileCreateProperties::with_file_space_settings;
    let _: fn(RepackOptions, FileSpaceSettings) -> RepackOptions =
        RepackOptions::with_file_space_settings;
    let _: fn(RepackOptions, ManagedFileSpaceSettings) -> RepackOptions =
        RepackOptions::with_file_space_settings;
    let _: fn(&FileCreateProperties) -> Option<FileSpaceSettings> =
        FileCreateProperties::file_space_settings;
    let managed: ManagedFileSpaceSettings = FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(16)
        .with_page_size(FileSpacePageSize::DEFAULT);
    let settings: FileSpaceSettings = managed.into();
    assert_eq!(settings, managed.build());
    let properties = FileCreateProperties::new().with_file_space_settings(managed.build());
    assert_eq!(properties.file_space_settings(), Some(settings));

    let _: fn(&hdf5_pure::FileSpaceInfo) -> hdf5_pure::FileSpaceStrategy =
        hdf5_pure::FileSpaceInfo::strategy;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> bool = hdf5_pure::FileSpaceInfo::persist;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> u64 = hdf5_pure::FileSpaceInfo::threshold;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> Option<FileSpacePageSize> =
        hdf5_pure::FileSpaceInfo::page_size;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> Option<u16> =
        hdf5_pure::FileSpaceInfo::page_end_meta_threshold;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> Option<hdf5_pure::DecodedRelativeAddress> =
        hdf5_pure::FileSpaceInfo::eoa_pre_fsm;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> &[hdf5_pure::DecodedRelativeAddress] =
        hdf5_pure::FileSpaceInfo::manager_addrs;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> FileSpaceSettings = hdf5_pure::FileSpaceInfo::settings;
    let _: fn(&hdf5_pure::FileSpaceInfo) -> FileSpaceSettings = |info| info.into();
    let _: fn(FileSpacePageSize) -> u64 = u64::from;
    assert_eq!(FileSpacePageSize::DEFAULT.to_string(), "4096");
    assert_eq!(
        hdf5_pure::FileSpaceStrategy::FsmAggr.to_string(),
        "fsm-aggr"
    );
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_rates_are_public_checked_builder_inputs() {
    use hdf5_pure::{DatasetBuilder, ZfpRate};

    let _: fn(hdf5_pure_core::ZfpRate) -> f64 = ZfpRate::get;
    let _: fn(&mut DatasetBuilder, ZfpRate) -> &mut DatasetBuilder = DatasetBuilder::with_zfp;
    assert_eq!(ZfpRate::try_from(16.0).unwrap().get(), 16.0);
}

#[test]
fn chunk_filter_metadata_types_are_public() {
    let _: fn(&hdf5_pure::Chunk) -> &[u64] = hdf5_pure::Chunk::offset;
    let _: fn(&hdf5_pure::Chunk) -> hdf5_pure::PhysicalAddress = hdf5_pure::Chunk::address;
    let _: fn(&hdf5_pure::Chunk) -> u64 = hdf5_pure::Chunk::storage_size;
    let _: fn(&hdf5_pure::Chunk) -> hdf5_pure::FilterMask = hdf5_pure::Chunk::filter_mask;
    let _: fn(&hdf5_pure::Chunk) -> hdf5_pure::ChunkFilterView<'_> = hdf5_pure::Chunk::filters;
    let _: fn(
        hdf5_pure::ChunkFilterView<'static>,
        usize,
    ) -> Option<(&'static hdf5_pure::Filter, hdf5_pure::FilterDisposition)> =
        hdf5_pure::ChunkFilterView::<'static>::filter;
    let _: fn(hdf5_pure::ChunkFilterView<'static>) -> u32 =
        hdf5_pure::ChunkFilterView::<'static>::uninterpreted_bits;
    let _: fn(hdf5_pure::ChunkFilterView<'static>) -> bool =
        hdf5_pure::ChunkFilterView::<'static>::bypasses_pipeline;
    let _: hdf5_pure::FilterDisposition = hdf5_pure::FilterDisposition::PipelineBypassed;
    assert_eq!(hdf5_pure::FilterMask::NONE.raw_bits(), 0);
}

#[rstest::rstest]
#[case::allocated(
    hdf5_pure::ContiguousStorage::Allocated(hdf5_pure::PhysicalAddress::new(64)),
    Some(64)
)]
#[case::external(hdf5_pure::ContiguousStorage::External, None)]
#[case::unallocated(hdf5_pure::ContiguousStorage::Unallocated, None)]
fn contiguous_storage_can_be_matched_exhaustively(
    #[case] storage: hdf5_pure::ContiguousStorage,
    #[case] expected: Option<u64>,
) {
    assert_eq!(
        match storage {
            hdf5_pure::ContiguousStorage::Allocated(address) => Some(address.get()),
            hdf5_pure::ContiguousStorage::External | hdf5_pure::ContiguousStorage::Unallocated => {
                None
            }
        },
        expected
    );
}

#[test]
#[deny(unreachable_patterns)]
fn filter_identifier_matches_require_a_consumer_fallback() {
    let id = FilterId::try_from(40_000).unwrap();
    match id {
        FilterId::Deflate
        | FilterId::Shuffle
        | FilterId::Fletcher32
        | FilterId::Szip
        | FilterId::Nbit
        | FilterId::ScaleOffset
        | FilterId::Lzf
        | FilterId::Zfp
        | FilterId::Custom(_) => assert_eq!(id.get(), 40_000),
        _ => panic!("unexpected filter identifier: {id:?}"),
    }
}

#[test]
#[deny(unreachable_patterns)]
fn filter_parameter_matches_require_a_consumer_fallback() {
    let parameters = FilterParameters::Opaque;
    match parameters {
        FilterParameters::Deflate(_)
        | FilterParameters::Shuffle(_)
        | FilterParameters::Fletcher32
        | FilterParameters::ScaleOffset(_)
        | FilterParameters::Lzf
        | FilterParameters::Zfp(_)
        | FilterParameters::Opaque => assert_eq!(parameters, FilterParameters::Opaque),
        _ => panic!("unexpected filter parameters: {parameters:?}"),
    }
}

#[rstest::rstest]
#[case::applied(FilterDisposition::Applied, (true, true))]
#[case::pipeline_bypassed(FilterDisposition::PipelineBypassed, (false, false))]
#[case::skipped(FilterDisposition::Skipped, (true, false))]
fn filter_dispositions_can_be_matched_exhaustively(
    #[case] disposition: FilterDisposition,
    #[case] expected: (bool, bool),
) {
    assert_eq!(
        match disposition {
            FilterDisposition::Applied => (true, true),
            FilterDisposition::PipelineBypassed => (false, false),
            FilterDisposition::Skipped => (true, false),
        },
        expected
    );
}

#[test]
fn variable_length_kinds_and_string_metadata_are_public() {
    let sequence: hdf5_pure_core::VariableLengthType =
        hdf5_pure_format::VariableLengthType::sequence(Datatype::u32());
    let Datatype::VariableLength(VariableLengthType::Sequence(sequence)) =
        Datatype::VariableLength(sequence)
    else {
        panic!("expected a variable-length sequence");
    };
    assert_eq!(sequence.element_type(), &Datatype::u32());

    let string: hdf5_pure_core::VariableLengthStringType =
        hdf5_pure_format::VariableLengthStringType::new(
            StringPadding::SpacePad,
            CharacterSet::Utf8,
        );
    let _: &VariableLengthStringType = &string;
    let datatype = Datatype::VariableLength(VariableLengthType::String(string));
    let hdf5_pure_format::Datatype::VariableLength(hdf5_pure_format::VariableLengthType::String(
        string,
    )) = datatype
    else {
        panic!("expected a variable-length string");
    };
    assert_eq!(string.padding(), StringPadding::SpacePad);
    assert_eq!(string.charset(), CharacterSet::Utf8);
    assert_eq!(string.base_type(), &Datatype::u8());
}

#[test]
fn free_section_reports_preserve_public_address_types() {
    const fn inspect<A: Address>(section: &FreeSection<A>) -> (A, NonZeroU64) {
        (section.address(), section.length())
    }

    let _: fn(&File, RelativeAddress) -> Result<PhysicalAddress, FormatError> =
        File::resolve_address;
    let _: fn(&File, PhysicalAddress) -> Result<RelativeAddress, FormatError> =
        File::relative_address;
    let _ = inspect::<PhysicalAddress>;
    let _ = inspect::<RelativeAddress>;
    let _: fn(&FreeSection<RelativeAddress>) -> AddressRange<RelativeAddress> =
        FreeSection::<RelativeAddress>::range;
    let _: fn(&FreeSection<PhysicalAddress>) -> AddressRange<PhysicalAddress> =
        FreeSection::<PhysicalAddress>::range;
    let _: fn(PhysicalAddress) -> u64 = hdf5_pure_core::PhysicalAddress::get;
    let _: fn(u64) -> PhysicalAddress = hdf5_pure_core::PhysicalAddress::new;
    let _: fn(PhysicalAddress, u64) -> Result<PhysicalAddress, FormatError> =
        PhysicalAddress::checked_add;
    let _: fn(&FreeSection<RelativeAddress>) -> RelativeAddress =
        FreeSection::<RelativeAddress>::address;
    let _: fn(&FreeSection<RelativeAddress>) -> RelativeAddress =
        FreeSection::<RelativeAddress>::end_address;
    let _: fn(&FreeSection<PhysicalAddress>) -> PhysicalAddress =
        FreeSection::<PhysicalAddress>::address;
    let _: fn(&FreeSection<PhysicalAddress>) -> PhysicalAddress =
        FreeSection::<PhysicalAddress>::end_address;
    let _: fn(&FreeSection<RelativeAddress>) -> NonZeroU64 = FreeSection::<RelativeAddress>::length;
    let _: fn(&FreeSection<PhysicalAddress>) -> NonZeroU64 = FreeSection::<PhysicalAddress>::length;
    let _: fn(&FreeSections<RelativeAddress>) -> &[FreeSection<RelativeAddress>] =
        FreeSections::<RelativeAddress>::sections;
    let _: fn(&FreeSections<PhysicalAddress>) -> &[FreeSection<PhysicalAddress>] =
        FreeSections::<PhysicalAddress>::sections;
    let _: fn(&FreeSections<RelativeAddress>) -> bool = FreeSections::<RelativeAddress>::is_empty;
    let _: fn(&FreeSections<PhysicalAddress>) -> bool = FreeSections::<PhysicalAddress>::is_empty;
    let _: fn(
        &FreeSections<RelativeAddress>,
    ) -> core::slice::Iter<'_, FreeSection<RelativeAddress>> =
        FreeSections::<RelativeAddress>::iter;
    let _: fn(&PersistedFreeSections) -> u64 = PersistedFreeSections::free_bytes;
    let _: fn(&PersistedFreeSections) -> usize = PersistedFreeSections::section_count;
    let _: fn(&PersistedFreeSections) -> bool = PersistedFreeSections::is_empty;
    let _: fn(&FreeSpaceManagerSections) -> &FreeSections<RelativeAddress> =
        FreeSpaceManagerSections::free_sections;
    assert_eq!(FreeSpaceManagerRole::FsmAggr.to_string(), "fsm-aggr");
    let _: fn(&File) -> Result<FreeSections<PhysicalAddress>, Error> = File::reusable_free_sections;
    assert_eq!(
        PhysicalAddress::new(512).checked_add(32).unwrap().get(),
        544
    );
}

#[test]
fn dataset_data_producer_types_and_builder_method_are_public() {
    use alloc::sync::Arc;
    use std::sync::Mutex;

    use hdf5_pure::{DatasetBlock, DatasetBuilder, DatasetDataProducer};

    struct SingleElementProducer {
        observed: Arc<Mutex<Option<DatasetBlock>>>,
    }

    impl DatasetDataProducer for SingleElementProducer {
        fn block_bytes(&self, block: DatasetBlock, out: &mut Vec<u8>) -> Result<(), FormatError> {
            *self.observed.lock().unwrap() = Some(block);
            out.extend_from_slice(&42i32.to_le_bytes());
            Ok(())
        }
    }

    fn stage_producer<'a>(
        builder: &'a mut DatasetBuilder,
        datatype: Datatype,
        shape: &[u64],
        block_elements: NonZeroU64,
        producer: Box<dyn DatasetDataProducer>,
    ) -> Result<&'a mut DatasetBuilder, FormatError> {
        builder.with_data_producer(datatype, shape, block_elements, producer)
    }

    let observed = Arc::new(Mutex::new(None));
    let mut builder = FileBuilder::new();
    stage_producer(
        builder.create_dataset("scalar"),
        Datatype::i32(),
        &[],
        NonZeroU64::new(1).unwrap(),
        Box::new(SingleElementProducer {
            observed: Arc::clone(&observed),
        }),
    )
    .unwrap();
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.dataset("scalar").unwrap().read::<i32>().unwrap(), [42]);
    let block = observed.lock().unwrap().unwrap();
    let index: usize = block.index();
    let first: u64 = block.first_element();
    let count: u64 = block.element_count();
    let element_size: usize = block.element_size();
    let byte_len: usize = block.byte_len();
    assert_eq!(
        (index, first, count, element_size, byte_len),
        (0, 0, 1, 4, 4)
    );
    let copied = block;
    assert_eq!(block, copied);
    assert_eq!(block, Clone::clone(&block));
}
