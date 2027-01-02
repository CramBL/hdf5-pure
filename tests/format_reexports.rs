#![cfg(test)]

extern crate alloc;

use alloc::collections::BTreeMap;
use core::num::NonZeroU32;
use core::num::NonZeroU64;
use core::num::NonZeroUsize;
use core::ops::Bound;

use hdf5_pure::Dataset;
use hdf5_pure::DatasetBlock;
use hdf5_pure::DatasetDataProducer;
use hdf5_pure::DatatypeMemberName;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FilterId;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure::FilterParameters;
use hdf5_pure::Group;
use hdf5_pure::H5Element;
use hdf5_pure::Layout;
use hdf5_pure::Object;
use hdf5_pure::RepackOptions;
#[cfg(feature = "provenance")]
use hdf5_pure::VerifyResult;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

#[test]
fn file_region_failures_use_the_public_error() {
    let range = FileRange::new(hdf5_pure::PhysicalAddress::new(u64::MAX - 4), 4).unwrap();
    let mismatch: hdf5_pure::FormatError = FileRegion::new(range, &[1, 2]).unwrap_err();
    assert_eq!(
        mismatch,
        hdf5_pure::FormatError::FileRegionLengthMismatch {
            range_length: 4,
            bytes_length: 2,
        }
    );
    assert_eq!(
        mismatch.to_string(),
        "file region length is 4 bytes, supplied buffer has 2 bytes"
    );
    let region = FileRegion::new(range, &[1, 2, 3, 4]).unwrap();
    let required = FileRange::new(hdf5_pure::PhysicalAddress::new(u64::MAX - 5), 2).unwrap();
    let insufficient: hdf5_pure::FormatError = region.subregion(required).unwrap_err();
    assert_eq!(
        insufficient,
        hdf5_pure::FormatError::InsufficientRegion {
            required_start: u64::MAX - 5,
            required_length: 2,
            provided_start: u64::MAX - 4,
            provided_length: 4,
        }
    );
    assert_eq!(
        insufficient.to_string(),
        "required file range at 18446744073709551610 with length 2 is outside supplied region \
         at 18446744073709551611 with length 4"
    );
}

#[test]
fn core_types_keep_their_original_paths() {
    const _: Option<hdf5_pure::AttrValue> = None::<hdf5_pure_core::AttrValue>;
    const _: Option<hdf5_pure::Datatype> = None::<hdf5_pure_core::Datatype>;
    const _: Option<hdf5_pure::Datatype> = None::<hdf5_pure_format::Datatype>;
    const _: Option<hdf5_pure::FormatError> = None::<hdf5_pure_core::FormatError>;
    const _: Option<hdf5_pure::FormatError> = None::<hdf5_pure_format::FormatError>;
    const _: Option<hdf5_pure::CompoundMember> = None::<hdf5_pure_core::CompoundMember>;
    const _: Option<hdf5_pure::FillTime> = None::<hdf5_pure_core::FillTime>;
    const _: Option<hdf5_pure::FillTime> = None::<hdf5_pure_format::FillTime>;
    const _: Option<hdf5_pure::EnumMember> = None::<hdf5_pure_core::EnumMember>;
    const _: Option<hdf5_pure::FixedPointType> = None::<hdf5_pure_core::FixedPointType>;
    const _: Option<hdf5_pure::FixedPointType> = None::<hdf5_pure_format::FixedPointType>;
    const _: Option<hdf5_pure::FloatingPointType> = None::<hdf5_pure_core::FloatingPointType>;
    const _: Option<hdf5_pure::FloatingPointType> = None::<hdf5_pure_format::FloatingPointType>;
    const _: Option<hdf5_pure::BitFieldType> = None::<hdf5_pure_core::BitFieldType>;
    const _: Option<hdf5_pure::BitFieldType> = None::<hdf5_pure_format::BitFieldType>;
    const _: Option<hdf5_pure::TimeType> = None::<hdf5_pure_core::TimeType>;
    const _: Option<hdf5_pure::TimeType> = None::<hdf5_pure_format::TimeType>;
    const _: Option<hdf5_pure::FloatingPointField> = None::<hdf5_pure_core::FloatingPointField>;
    const _: Option<hdf5_pure::FloatingPointField> = None::<hdf5_pure_format::FloatingPointField>;
    const _: Option<hdf5_pure::FixedPointLayout> = None::<hdf5_pure_core::FixedPointLayout>;
    const _: Option<hdf5_pure::FloatingPointLayout> = None::<hdf5_pure_core::FloatingPointLayout>;
    const _: Option<hdf5_pure::DatatypeByteOrder> = None::<hdf5_pure_core::DatatypeByteOrder>;
    const _: Option<hdf5_pure::NumericKind> = None::<hdf5_pure_core::NumericKind>;
    const _: Option<hdf5_pure::StringType> = None::<hdf5_pure_core::StringType>;
    const _: Option<hdf5_pure::StringType> = None::<hdf5_pure_format::StringType>;
    const _: Option<hdf5_pure::OpaqueType> = None::<hdf5_pure_core::OpaqueType>;
    const _: Option<hdf5_pure::OpaqueType> = None::<hdf5_pure_format::OpaqueType>;
    const _: Option<hdf5_pure::CompoundType> = None::<hdf5_pure_core::CompoundType>;
    const _: Option<hdf5_pure::CompoundType> = None::<hdf5_pure_format::CompoundType>;
    const _: Option<hdf5_pure::ReferenceKind> = None::<hdf5_pure_core::ReferenceKind>;
    const _: Option<hdf5_pure::ReferenceKind> = None::<hdf5_pure_format::ReferenceKind>;
    const _: Option<hdf5_pure::ReferenceType> = None::<hdf5_pure_core::ReferenceType>;
    const _: Option<hdf5_pure::ReferenceType> = None::<hdf5_pure_format::ReferenceType>;
    const _: Option<hdf5_pure::ArrayType> = None::<hdf5_pure_core::ArrayType>;
    const _: Option<hdf5_pure::ArrayType> = None::<hdf5_pure_format::ArrayType>;
    const _: Option<hdf5_pure::VariableLengthSequenceType> =
        None::<hdf5_pure_core::VariableLengthSequenceType>;
    const _: Option<hdf5_pure::VariableLengthSequenceType> =
        None::<hdf5_pure_format::VariableLengthSequenceType>;
    const _: Option<hdf5_pure::CharacterSet> = None::<hdf5_pure_core::CharacterSet>;
    const _: Option<hdf5_pure::StringPadding> = None::<hdf5_pure_core::StringPadding>;
    const _: Option<hdf5_pure::Dataspace> = None::<hdf5_pure_core::Dataspace>;
    const _: Option<hdf5_pure::Dataspace> = None::<hdf5_pure_format::Dataspace>;
    const _: Option<hdf5_pure::DataspaceType> = None::<hdf5_pure_core::DataspaceType>;
    const _: Option<hdf5_pure::DataspaceType> = None::<hdf5_pure_format::DataspaceType>;
    const _: Option<hdf5_pure::MaxExtent> = None::<hdf5_pure_core::MaxExtent>;
    const _: Option<hdf5_pure::MaxExtent> = None::<hdf5_pure_format::MaxExtent>;
    const _: Option<hdf5_pure::FileSpaceInfo> = None::<hdf5_pure_core::FileSpaceInfo>;
    const _: Option<hdf5_pure::FileSpaceInfo> = None::<hdf5_pure_format::FileSpaceInfo>;
    const _: Option<hdf5_pure::FileSpaceSettings> = None::<hdf5_pure_core::FileSpaceSettings>;
    const _: Option<hdf5_pure::ManagedFileSpaceSettings> =
        None::<hdf5_pure_core::ManagedFileSpaceSettings>;
    const _: Option<hdf5_pure::FileSpaceStrategy> = None::<hdf5_pure_core::FileSpaceStrategy>;
    const _: Option<hdf5_pure::OffsetWidth> = None::<hdf5_pure_core::OffsetWidth>;
    const _: Option<hdf5_pure::OffsetWidth> = None::<hdf5_pure_format::OffsetWidth>;
    const _: Option<hdf5_pure::LengthWidth> = None::<hdf5_pure_core::LengthWidth>;
    const _: Option<hdf5_pure::LengthWidth> = None::<hdf5_pure_format::LengthWidth>;
    const _: Option<hdf5_pure::MetadataCacheConfig> = None::<hdf5_pure_core::MetadataCacheConfig>;
    const _: Option<hdf5_pure::MetadataCacheStats> = None::<hdf5_pure_core::MetadataCacheStats>;
    const _: Option<hdf5_pure::ContiguousStorage> = None::<hdf5_pure_engine::ContiguousStorage>;
    const _: Option<hdf5_pure::Attribute> = None::<hdf5_pure_engine::Attribute>;
    const _: Option<hdf5_pure::Attrs> = None::<hdf5_pure_engine::Attrs>;
    const _: Option<hdf5_pure::CreationOrder> = None::<hdf5_pure_engine::CreationOrder>;
    const _: Option<hdf5_pure::Hyperslab> = None::<hdf5_pure_core::Hyperslab>;
    const _: Option<hdf5_pure::Hyperslab> = None::<hdf5_pure_engine::Hyperslab>;
    const _: Option<hdf5_pure::Link> = None::<hdf5_pure_core::Link>;
    const _: Option<hdf5_pure::LinkName> = None::<hdf5_pure_core::LinkName>;
    const _: Option<hdf5_pure::IterationOrder> = None::<hdf5_pure_core::IterationOrder>;
    const _: Option<hdf5_pure::Links> = None::<hdf5_pure_engine::Links>;
    const _: Option<hdf5_pure::LinkTarget> = None::<hdf5_pure_core::LinkTarget>;
    const _: Option<hdf5_pure::SoftLink> = None::<hdf5_pure_core::SoftLink>;
    const _: Option<hdf5_pure::ExternalLink> = None::<hdf5_pure_core::ExternalLink>;
    const _: Option<hdf5_pure::UserDefinedLink> = None::<hdf5_pure_core::UserDefinedLink>;
    const _: Option<hdf5_pure::UserLinkKind> = None::<hdf5_pure_core::UserLinkKind>;
    const _: Option<hdf5_pure::ObjectTimes> = None::<hdf5_pure_core::ObjectTimes>;
    const _: Option<hdf5_pure::ObjectTimes> = None::<hdf5_pure_format::__private::ObjectTimes>;
    const _: Option<hdf5_pure::LegacyUtcTimestamp> = None::<hdf5_pure_core::LegacyUtcTimestamp>;
    const _: Option<hdf5_pure::LegacyModificationTime> =
        None::<hdf5_pure_core::LegacyModificationTime>;
    const _: Option<hdf5_pure::ObjectTimestamps> = None::<hdf5_pure_core::ObjectTimestamps>;
    const _: Option<hdf5_pure::TimestampTracking> = None::<hdf5_pure_core::TimestampTracking>;
    const _: Option<hdf5_pure::PartialEdgeFiltering> =
        None::<hdf5_pure_engine::PartialEdgeFiltering>;

    fn require_core_source<T: hdf5_pure_core::Source + ?Sized>() {}
    fn require_facade_source<T: hdf5_pure::Source + ?Sized>() {
        require_core_source::<T>();
    }

    fn require_core_compound_field<T: hdf5_pure_core::H5CompoundField>() {}
    fn require_facade_compound_field<T: hdf5_pure::H5CompoundField>() {
        require_core_compound_field::<T>();
    }

    fn require_core_compound_type<T: hdf5_pure_core::H5Compound>() {}
    fn require_facade_compound_type<T: hdf5_pure::H5Compound>() {
        require_core_compound_type::<T>();
    }

    require_facade_source::<dyn hdf5_pure::Source>();
    require_facade_source::<&dyn hdf5_pure::Source>();
    require_facade_source::<Box<dyn hdf5_pure::Source>>();
    require_facade_compound_field::<i32>();
    require_facade_compound_type::<(i32, f64)>();
}

#[test]
fn fill_time_api_is_public() {
    use core::hash::{Hash as _, Hasher as _};
    use std::hash::DefaultHasher;

    assert_eq!(hdf5_pure::FillTime::default(), hdf5_pure::FillTime::IfSet);
    for policy in [
        hdf5_pure::FillTime::Alloc,
        hdf5_pure::FillTime::Never,
        hdf5_pure::FillTime::IfSet,
    ] {
        let mut left = DefaultHasher::new();
        policy.hash(&mut left);
        let mut right = DefaultHasher::new();
        policy.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }
}

#[test]
fn creation_order_api_is_public() {
    use core::hash::{Hash as _, Hasher as _};
    use std::hash::DefaultHasher;

    const DEFAULT_PROPERTIES: FileCreateProperties = FileCreateProperties::new();
    const TRACKED_PROPERTIES: FileCreateProperties = FileCreateProperties::new()
        .with_root_group_link_creation_order(hdf5_pure::CreationOrder::Tracked);
    const INDEXED_PROPERTIES: FileCreateProperties = FileCreateProperties::new()
        .with_root_group_link_creation_order(hdf5_pure::CreationOrder::Indexed);

    const {
        assert!(matches!(
            DEFAULT_PROPERTIES.root_group_link_creation_order(),
            hdf5_pure::CreationOrder::Untracked
        ));
        assert!(matches!(
            TRACKED_PROPERTIES.root_group_link_creation_order(),
            hdf5_pure::CreationOrder::Tracked
        ));
        assert!(matches!(
            INDEXED_PROPERTIES.root_group_link_creation_order(),
            hdf5_pure::CreationOrder::Indexed
        ));
    }

    assert_eq!(
        hdf5_pure::CreationOrder::default(),
        hdf5_pure::CreationOrder::Untracked
    );
    for order in [
        hdf5_pure::CreationOrder::Untracked,
        hdf5_pure::CreationOrder::Tracked,
        hdf5_pure::CreationOrder::Indexed,
    ] {
        let copied = order;
        let expected = match copied {
            hdf5_pure::CreationOrder::Untracked => 0,
            hdf5_pure::CreationOrder::Tracked => 1,
            hdf5_pure::CreationOrder::Indexed => 2,
        };
        assert!(expected <= 2);
        let mut left = DefaultHasher::new();
        order.hash(&mut left);
        let mut right = DefaultHasher::new();
        copied.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }

    let mut builder = FileBuilder::new();
    builder.with_create_properties(INDEXED_PROPERTIES);
    builder.create_dataset("z").with_data::<i32>(&[1]);
    builder.create_group_with("a", |group| {
        group.with_link_creation_order(hdf5_pure::CreationOrder::Tracked);
        group.create_dataset("child").with_data::<i32>(&[2]);
    });
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.dataset("z").unwrap().read::<i32>().unwrap(), [1]);
    assert_eq!(file.dataset("a/child").unwrap().read::<i32>().unwrap(), [2]);
}

#[test]
fn message_type_reexport_and_base_address_get_are_public() {
    const _: Option<hdf5_pure::FixedAscii<4>> = None::<hdf5_pure_core::FixedAscii<4>>;
    const _: Option<hdf5_pure::VlenStringReadOptions> =
        None::<hdf5_pure_core::VlenStringReadOptions>;
    const _: Option<hdf5_pure::MessageType> = None::<hdf5_pure_core::MessageType>;
    const _: Option<hdf5_pure::BaseAddress> = None::<hdf5_pure_core::BaseAddress>;
    const _: Option<hdf5_pure::BaseAddress> = None::<hdf5_pure_format::BaseAddress>;
    const _: Option<hdf5_pure::Superblock> = None::<hdf5_pure_core::Superblock>;
    const _: Option<hdf5_pure::Superblock> = None::<hdf5_pure_format::Superblock>;
    const _: Option<hdf5_pure::SuperblockVersion> = None::<hdf5_pure_core::SuperblockVersion>;
    const _: Option<hdf5_pure::SuperblockStatusFlags> =
        None::<hdf5_pure_core::SuperblockStatusFlags>;
    const _: Option<hdf5_pure::SuperblockStatusFlag> = None::<hdf5_pure_core::SuperblockStatusFlag>;
    fn get(base: hdf5_pure::BaseAddress) -> u64 {
        base.get()
    }
    let _: fn(hdf5_pure::BaseAddress) -> u64 = get;
    assert_eq!(hdf5_pure::MessageType::DATATYPE.to_u16(), 3);
    assert_eq!(
        hdf5_pure::MessageType::OBJECT_MODIFICATION_TIME_OLD.to_u16(),
        0x000E
    );
    assert_eq!(
        hdf5_pure::MessageType::from_u16(0x000E),
        hdf5_pure::MessageType::OBJECT_MODIFICATION_TIME_OLD
    );
    assert_eq!(
        hdf5_pure::MessageType::from_u16(3),
        hdf5_pure::MessageType::DATATYPE
    );
    assert_eq!(
        format!("{:?}", hdf5_pure::MessageType::DATATYPE),
        "MessageType::DATATYPE"
    );
    assert_eq!(
        format!("{:?}", hdf5_pure::MessageType::from_u16(0x00FF)),
        "MessageType::from_u16(0x00ff)"
    );
}

#[expect(
    deprecated,
    reason = "checks that deprecated address type aliases remain exported and match the relative address types"
)]
#[test]
fn deprecated_address_aliases_match_relative_address_types() {
    let stored: hdf5_pure::StoredAddress =
        hdf5_pure::RelativeAddress::undefined(hdf5_pure::OffsetWidth::Two);
    let core_stored: hdf5_pure_core::StoredAddress = stored;
    let relative: hdf5_pure::RelativeAddress = core_stored;
    assert_eq!(relative.get(), 0xFFFF);

    let decoded: hdf5_pure::DecodedStoredAddress =
        hdf5_pure::DecodedRelativeAddress::Defined(stored);
    let core_decoded: hdf5_pure_core::DecodedStoredAddress = decoded;
    let relative_decoded: hdf5_pure::DecodedRelativeAddress = core_decoded;
    assert_eq!(
        relative_decoded,
        hdf5_pure::DecodedRelativeAddress::Defined(relative)
    );
}

#[expect(
    deprecated,
    reason = "checks that deprecated scalar datatype helper functions remain exported and match Datatype constructors"
)]
#[test]
fn deprecated_make_type_helpers_match_datatype_constructors() {
    assert_eq!(hdf5_pure::make_f32_type(), hdf5_pure::Datatype::f32());
    assert_eq!(hdf5_pure::make_f64_type(), hdf5_pure::Datatype::f64());
    assert_eq!(hdf5_pure::make_i8_type(), hdf5_pure::Datatype::i8());
    assert_eq!(hdf5_pure::make_i16_type(), hdf5_pure::Datatype::i16());
    assert_eq!(hdf5_pure::make_i32_type(), hdf5_pure::Datatype::i32());
    assert_eq!(hdf5_pure::make_i64_type(), hdf5_pure::Datatype::i64());
    assert_eq!(hdf5_pure::make_u8_type(), hdf5_pure::Datatype::u8());
    assert_eq!(hdf5_pure::make_u16_type(), hdf5_pure::Datatype::u16());
    assert_eq!(hdf5_pure::make_u32_type(), hdf5_pure::Datatype::u32());
    assert_eq!(hdf5_pure::make_u64_type(), hdf5_pure::Datatype::u64());
}

#[expect(
    deprecated,
    reason = "checks that deprecated DType and Dataset::dtype remain exported for compatibility"
)]
#[test]
fn deprecated_dtype_and_dataset_dtype_remain_callable() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<i32>(&[1, 2, 3]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dtype: hdf5_pure::DType = file.dataset("values").unwrap().dtype().unwrap();
    assert_eq!(dtype, hdf5_pure::DType::I32);
}

#[expect(
    deprecated,
    reason = "checks that deprecated Error::HeapCompactionFailed and HeapCompactionState remain exported for compatibility"
)]
#[test]
fn deprecated_heap_compaction_error_and_state_remain_exported() {
    let error = Error::HeapCompactionFailed {
        completed: 0,
        state: hdf5_pure::HeapCompactionState::Restored,
        source: Box::new(Error::ReadOnly),
    };
    assert!(matches!(
        error,
        Error::HeapCompactionFailed {
            completed: 0,
            state: hdf5_pure::HeapCompactionState::Restored,
            ..
        }
    ));
}

#[expect(
    deprecated,
    reason = "checks that deprecated Error::CommitPartiallyApplied and Error::InconsistentReferenceCount remain exported for compatibility"
)]
#[test]
fn deprecated_commit_and_reference_count_errors_remain_exported() {
    let partial = Error::CommitPartiallyApplied {
        refusal: Box::new(Error::ReadOnly),
        restore: Box::new(Error::FileClosed),
    };
    assert!(matches!(partial, Error::CommitPartiallyApplied { .. }));

    let count = Error::InconsistentReferenceCount {
        address: 4096,
        observed: 1,
        minimum: 2,
    };
    assert!(matches!(
        count,
        Error::InconsistentReferenceCount {
            address: 4096,
            observed: 1,
            minimum: 2,
        }
    ));
}

#[test]
fn existing_error_signatures_and_shapes_compile() {
    fn stored_size(datatype: &hdf5_pure::Datatype) -> Result<NonZeroU32, hdf5_pure::FormatError> {
        datatype.stored_size(hdf5_pure::OffsetWidth::Eight)
    }
    fn display_and_clone<T: core::fmt::Display + Clone>(value: &T) -> String {
        value.clone().to_string()
    }
    let datatype = hdf5_pure::Datatype::String(hdf5_pure::StringType::new(
        const { NonZeroU32::new(4).unwrap() },
        hdf5_pure::StringPadding::NullPad,
        hdf5_pure::CharacterSet::Utf8,
    ));
    assert_eq!(
        stored_size(&datatype).unwrap(),
        datatype.fixed_size().unwrap()
    );
    assert_eq!(display_and_clone(&datatype), "string[4] utf8 null-pad");
    let fixed = hdf5_pure::FixedPointType::i16().layout();
    assert_eq!(fixed.bit_precision().get(), 16);
    let float = hdf5_pure::FloatingPointLayout::IEEE754_BINARY32;
    assert_eq!(float.exponent_location(), 23);
    assert_eq!(float.exponent_size(), 8);
    assert_eq!(float.mantissa_location(), 0);
    assert_eq!(float.mantissa_size(), 23);
    assert_eq!(float.exponent_bias(), 127);
    let integer = hdf5_pure::Datatype::FixedPoint(
        hdf5_pure::FixedPointType::from_layout(
            2,
            hdf5_pure::DatatypeByteOrder::LittleEndian,
            fixed,
        )
        .unwrap(),
    );
    assert_eq!(integer.fixed_size().unwrap().get(), 2);
    assert_eq!(
        hdf5_pure::DatatypeByteOrder::BigEndian,
        hdf5_pure_core::DatatypeByteOrder::BigEndian
    );
    assert_eq!(
        hdf5_pure::ReferenceKind::Object,
        hdf5_pure_core::ReferenceKind::Object
    );
    assert_eq!(
        hdf5_pure::StringPadding::SpacePad,
        hdf5_pure_core::StringPadding::SpacePad
    );
    assert_eq!(hdf5_pure::MaxExtent::unlimited().size(), None);
    assert!(hdf5_pure::MaxExtent::unlimited().is_unlimited());
    assert_eq!(hdf5_pure::MaxExtent::fixed(3).unwrap().size(), Some(3));
    assert!(!hdf5_pure::MaxExtent::fixed(3).unwrap().is_unlimited());
    assert_eq!(
        hdf5_pure::MaxExtent::fixed(u64::MAX),
        Err(hdf5_pure::FormatError::InvalidMaxExtent)
    );
    assert_eq!(
        hdf5_pure::FormatError::SignatureNotFound,
        hdf5_pure_core::FormatError::SignatureNotFound
    );
    let error = hdf5_pure::FormatError::UnexpectedEof {
        expected: 8,
        available: 4,
    };
    assert!(matches!(
        error,
        hdf5_pure::FormatError::UnexpectedEof {
            expected: 8,
            available: 4
        }
    ));
    let slab = hdf5_pure::Hyperslab::new([0..3, 1..4]);
    let copied: hdf5_pure::Hyperslab = slab;
    assert_eq!(slab, copied);
    let invalid = hdf5_pure::FormatError::InvalidRegionRange {
        dimension: 0,
        start: Bound::Included(5),
        end: Bound::Excluded(3),
    };
    assert_eq!(
        invalid.to_string(),
        "region dimension 0 has invalid range 5..3"
    );
}

#[rstest::rstest]
#[case::source_eof(
    hdf5_pure::FormatError::UnexpectedSourceEof { expected: 4_294_967_600, available: 4_294_967_552 },
    "unexpected source EOF: need end position 4294967600, source extent is 4294967552"
)]
#[case::missing_heap_block(
    hdf5_pure::FormatError::MissingFractalHeapBlock { heap_offset: 4_294_967_536, object_length: 64 },
    "no allocated fractal heap block contains object at heap offset 4294967536 with length 64"
)]
fn source_and_heap_diagnostics_preserve_full_width_positions(
    #[case] error: hdf5_pure::FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[test]
fn public_member_accessors_remain_callable() {
    fn compound(
        member: &hdf5_pure::CompoundMember,
    ) -> (&DatatypeMemberName, u64, &hdf5_pure::Datatype) {
        (member.name(), member.byte_offset(), member.datatype())
    }
    fn enumeration(member: &hdf5_pure::EnumMember) -> (&DatatypeMemberName, &[u8]) {
        (member.name(), member.value())
    }
    let _: fn(&hdf5_pure::CompoundMember) -> (&DatatypeMemberName, u64, &hdf5_pure::Datatype) =
        compound;
    let _: fn(&hdf5_pure::EnumMember) -> (&DatatypeMemberName, &[u8]) = enumeration;
}

#[test]
fn zfp_rate_reexport_is_available_without_zfp_feature() {
    let rate = hdf5_pure::ZfpRate::try_from(16.0).unwrap();
    let core_rate: hdf5_pure_core::ZfpRate = rate;
    assert_eq!(core_rate.get(), 16.0);
    assert_eq!(hdf5_pure::ZfpRate::MAX.get(), 64.0);
}

#[test]
fn filter_errors_convert_to_the_public_error() {
    let filter_error: hdf5_pure::FormatError =
        hdf5_pure_filter::__private::Error::UnsupportedFilter {
            id: FilterId::Deflate,
            name: None,
        }
        .into();
    assert_eq!(
        filter_error,
        hdf5_pure::FormatError::UnsupportedFilter {
            id: FilterId::Deflate,
            name: None,
        }
    );
}

#[test]
fn width_and_undefined_address_apis_are_public() {
    assert_eq!(
        hdf5_pure::OffsetWidth::try_from(2),
        Ok(hdf5_pure::OffsetWidth::Two)
    );
    assert_eq!(
        hdf5_pure::OffsetWidth::try_from(4),
        Ok(hdf5_pure::OffsetWidth::Four)
    );
    assert_eq!(
        hdf5_pure::OffsetWidth::try_from(8),
        Ok(hdf5_pure::OffsetWidth::Eight)
    );
    assert_eq!(
        hdf5_pure::OffsetWidth::try_from(1),
        Err(hdf5_pure::FormatError::InvalidOffsetSize(1))
    );
    assert_eq!(hdf5_pure::OffsetWidth::Two.get(), 2);
    assert_eq!(hdf5_pure::OffsetWidth::Four.get(), 4);
    assert_eq!(hdf5_pure::OffsetWidth::Eight.get(), 8);

    assert_eq!(
        hdf5_pure::LengthWidth::try_from(2),
        Ok(hdf5_pure::LengthWidth::Two)
    );
    assert_eq!(
        hdf5_pure::LengthWidth::try_from(4),
        Ok(hdf5_pure::LengthWidth::Four)
    );
    assert_eq!(
        hdf5_pure::LengthWidth::try_from(8),
        Ok(hdf5_pure::LengthWidth::Eight)
    );
    assert_eq!(
        hdf5_pure::LengthWidth::try_from(1),
        Err(hdf5_pure::FormatError::InvalidLengthSize(1))
    );
    assert_eq!(hdf5_pure::LengthWidth::Two.get(), 2);
    assert_eq!(hdf5_pure::LengthWidth::Four.get(), 4);
    assert_eq!(hdf5_pure::LengthWidth::Eight.get(), 8);

    assert_eq!(
        hdf5_pure::RelativeAddress::undefined(hdf5_pure::OffsetWidth::Two).get(),
        0xFFFF
    );
    assert_eq!(
        hdf5_pure::RelativeAddress::undefined(hdf5_pure::OffsetWidth::Four).get(),
        0xFFFF_FFFF
    );
    assert_eq!(
        hdf5_pure::RelativeAddress::undefined(hdf5_pure::OffsetWidth::Eight).get(),
        u64::MAX
    );
    assert!(
        hdf5_pure::RelativeAddress::undefined(hdf5_pure::OffsetWidth::Two)
            .is_undefined(hdf5_pure::OffsetWidth::Two)
    );
    assert!(
        !hdf5_pure::RelativeAddress::undefined(hdf5_pure::OffsetWidth::Two)
            .is_undefined(hdf5_pure::OffsetWidth::Four)
    );
}

#[test]
fn sealed_address_trait_supports_generic_physical_and_relative_operations() {
    fn require_core_address<A: hdf5_pure_core::Address>() {}
    fn span_end_and_distance<A: hdf5_pure::Address>(start: A, length: u64) -> (A, u64) {
        require_core_address::<A>();
        let range = hdf5_pure::AddressRange::new(start, length).unwrap();
        let end = start.checked_add(length).unwrap();
        assert!(range.start() == start);
        assert!(range.end() == end);
        assert!(end.checked_sub(length) == Some(start));
        (end, end.distance_from(start).unwrap())
    }

    let physical_start = hdf5_pure::PhysicalAddress::new(512);
    let (physical_end, physical_distance) = span_end_and_distance(physical_start, 96);
    assert_eq!(physical_end, hdf5_pure::PhysicalAddress::new(608));
    assert_eq!(physical_distance, 96);

    let relative_start = hdf5_pure::RelativeAddress::new(64);
    let (relative_end, relative_distance) = span_end_and_distance(relative_start, 15);
    assert_eq!(relative_end, hdf5_pure::RelativeAddress::new(79));
    assert_eq!(relative_distance, 15);
}

#[test]
fn facade_address_constructors_and_base_queries_work_in_const() {
    const PHYSICAL_ZERO: hdf5_pure::PhysicalAddress = hdf5_pure::PhysicalAddress::ZERO;
    const PHYSICAL_AT: hdf5_pure::PhysicalAddress = hdf5_pure::PhysicalAddress::new(512);
    const RELATIVE_ZERO: hdf5_pure::RelativeAddress = hdf5_pure::RelativeAddress::ZERO;
    const RELATIVE_AT: hdf5_pure::RelativeAddress = hdf5_pure::RelativeAddress::new(96);
    const BASE_ZERO: hdf5_pure::BaseAddress = hdf5_pure::BaseAddress::ZERO;
    const BASE_AT: hdf5_pure::BaseAddress = hdf5_pure::BaseAddress::new(512);
    const BASE_ZERO_IS_ZERO: bool = BASE_ZERO.is_zero();
    const BASE_AT_IS_ZERO: bool = BASE_AT.is_zero();
    const EOF_AT: hdf5_pure::EofAddress = hdf5_pure::EofAddress::new(4096);
    const EOF_RAW: u64 = EOF_AT.get();
    const _: Option<hdf5_pure::EofAddress> = None::<hdf5_pure_core::EofAddress>;

    assert_eq!(PHYSICAL_ZERO.get(), 0);
    assert_eq!(PHYSICAL_AT.get(), 512);
    assert_eq!(RELATIVE_ZERO.get(), 0);
    assert_eq!(RELATIVE_AT.get(), 96);
    assert_eq!(BASE_ZERO.get(), 0);
    assert_eq!(BASE_AT.get(), 512);
    assert_eq!(EOF_RAW, 4096);
    assert!(hdf5_pure::EofAddress::new(0) < EOF_AT);
    const {
        assert!(BASE_ZERO_IS_ZERO);
        assert!(!BASE_AT_IS_ZERO);
        assert!(EOF_RAW == 4096);
    }
    assert!(BASE_ZERO < BASE_AT);
}

#[rstest::rstest]
#[case::logical_data(
    hdf5_pure::FormatError::LogicalDataSizeMismatch { expected: 4_294_967_312, actual: 4_294_967_328 },
    "data size mismatch: expected 4294967312 bytes, got 4294967328 bytes"
)]
#[case::logical_shape(
    hdf5_pure::FormatError::LogicalShapeDataMismatch {
        expected: 8_589_934_592,
        actual: 4_294_967_296,
        element_size: NonZeroU64::new(4_294_967_296).unwrap(),
    },
    "shape/data mismatch: shape requires 2 elements (8589934592 bytes), but 1 elements \
     (4294967296 bytes) were supplied"
)]
#[case::buffer_data(
    hdf5_pure::FormatError::DataSizeMismatch { expected: 16, actual: 8 },
    "data size mismatch: expected 16 bytes, got 8 bytes"
)]
#[case::buffer_shape(
    hdf5_pure::FormatError::ShapeDataMismatch {
        expected: 32,
        actual: 24,
        element_size: NonZeroUsize::new(8).unwrap(),
    },
    "shape/data mismatch: shape requires 4 elements (32 bytes), but 3 elements (24 bytes) \
     were supplied"
)]
fn size_mismatch_diagnostics_preserve_counts_and_element_widths(
    #[case] error: hdf5_pure::FormatError,
    #[case] expected: &str,
) {
    assert_eq!(error.to_string(), expected);
}

#[test]
fn portable_facade_builds_and_reads_files_via_bytes_and_source() {
    struct SequenceProducer;

    impl DatasetDataProducer for SequenceProducer {
        fn block_bytes(
            &self,
            block: DatasetBlock,
            out: &mut Vec<u8>,
        ) -> Result<(), hdf5_pure::FormatError> {
            let start = block.first_element();
            for offset in 0..block.element_count() {
                let value = i32::try_from(start + offset).unwrap() * 10;
                out.extend_from_slice(&value.to_le_bytes());
            }
            Ok(())
        }
    }

    struct MemorySource(Vec<u8>);

    impl hdf5_pure::Source for MemorySource {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), hdf5_pure::FormatError> {
            let end = offset.checked_add(buf.len() as u64).ok_or(
                hdf5_pure::FormatError::OffsetOverflow {
                    offset,
                    length: buf.len() as u64,
                },
            )?;
            if end > self.len() {
                return Err(hdf5_pure::FormatError::UnexpectedSourceEof {
                    expected: end,
                    available: self.len(),
                });
            }
            let Ok(start) = usize::try_from(offset) else {
                return Err(hdf5_pure::FormatError::UnexpectedSourceEof {
                    expected: end,
                    available: self.len(),
                });
            };
            let Ok(end_index) = usize::try_from(end) else {
                return Err(hdf5_pure::FormatError::UnexpectedSourceEof {
                    expected: end,
                    available: self.len(),
                });
            };
            buf.copy_from_slice(&self.0[start..end_index]);
            Ok(())
        }
    }

    fn stage_typed_dataset<T: H5Element>(
        builder: &mut FileBuilder,
        dataset_name: &str,
        values: &[T],
    ) {
        builder
            .create_dataset(dataset_name)
            .with_data(values)
            .set_attr("unit", hdf5_pure::AttrValue::String("m/s".into()));
    }

    let mut builder = FileBuilder::new();
    builder.set_attr("version", hdf5_pure::AttrValue::I64(2));
    stage_typed_dataset(&mut builder, "speeds", &[1_i32, 2, 3]);
    let group = builder.create_group("produced");
    group.create_dataset("sequence").with_data_producer(
        hdf5_pure::Datatype::i32(),
        &[4],
        NonZeroU64::new(2).unwrap(),
        Box::new(SequenceProducer),
    );
    let bytes = builder.finish().unwrap();

    assert!(hdf5_pure::is_hdf5_bytes(&bytes));
    assert!(!hdf5_pure::is_hdf5_bytes(b"not hdf5"));

    let options = RepackOptions::new().drop_path("produced/sequence");
    assert_eq!(options.drop_paths(), ["produced/sequence"]);

    let empty_err: Error = File::from_bytes(Vec::new()).unwrap_err();
    assert!(
        matches!(
            empty_err,
            Error::Format(hdf5_pure::FormatError::SignatureNotFound)
        ),
        "{empty_err:?}"
    );

    let from_bytes = File::from_bytes(bytes.clone()).unwrap();
    let from_source = File::from_source(MemorySource(bytes)).unwrap();

    for file in [from_bytes, from_source] {
        let superblock: &hdf5_pure::Superblock = file.superblock();
        assert_eq!(superblock.offset_size(), hdf5_pure::OffsetWidth::Eight);
        assert_eq!(superblock.length_size(), hdf5_pure::LengthWidth::Eight);

        let root: Group = file.root();
        let root_attrs: BTreeMap<String, hdf5_pure::AttrValue> = root
            .attrs()
            .unwrap()
            .map(|attr| {
                let attr = attr.unwrap();
                (attr.name().to_owned(), attr.value().unwrap())
            })
            .collect();
        assert_eq!(
            root_attrs.get("version"),
            Some(&hdf5_pure::AttrValue::I64(2))
        );
        let version_attr: hdf5_pure::Attribute = root.attr("version").unwrap().unwrap();
        assert_eq!(version_attr.dataspace(), &hdf5_pure::Dataspace::scalar());
        assert_eq!(version_attr.datatype(), &hdf5_pure::Datatype::i64());
        assert_eq!(version_attr.value().unwrap(), hdf5_pure::AttrValue::I64(2));
        assert!(root.attr("missing").unwrap().is_none());
        assert_eq!(root.groups().unwrap(), vec!["produced"]);
        assert_eq!(root.datasets().unwrap(), vec!["speeds"]);

        let speeds: Dataset = file.dataset("speeds").unwrap();
        assert_eq!(
            speeds.datatype().unwrap().numeric_kind(),
            Some(hdf5_pure::NumericKind::I32)
        );
        assert!(matches!(
            speeds.layout().unwrap(),
            Layout::Contiguous {
                storage: hdf5_pure::ContiguousStorage::Allocated(_),
                size: 12,
            }
        ));
        let values: Vec<i32> = speeds.read().unwrap();
        assert_eq!(values, vec![1, 2, 3]);
        let dataset_attrs: BTreeMap<String, hdf5_pure::AttrValue> = speeds
            .attrs()
            .unwrap()
            .map(|attr| {
                let attr = attr.unwrap();
                (attr.name().to_owned(), attr.value().unwrap())
            })
            .collect();
        assert_eq!(
            dataset_attrs.get("unit"),
            Some(&hdf5_pure::AttrValue::String("m/s".into()))
        );
        let unit_attr: hdf5_pure::Attribute = speeds.attr("unit").unwrap().unwrap();
        assert_eq!(unit_attr.dataspace(), &hdf5_pure::Dataspace::scalar());
        assert_eq!(
            unit_attr.value().unwrap(),
            hdf5_pure::AttrValue::String("m/s".into())
        );
        assert!(speeds.attr("missing").unwrap().is_none());

        let group_object = Object::Group(file.group("produced").unwrap());
        let Object::Group(produced_group) = group_object else {
            panic!("expected Object::Group, got {group_object:?}");
        };
        let sequence: Dataset = produced_group.dataset("sequence").unwrap();
        let produced_values: Vec<i32> = sequence.read().unwrap();
        assert_eq!(produced_values, vec![0, 10, 20, 30]);
    }
}

#[cfg(feature = "provenance")]
#[test]
fn provenance_facade_writes_and_verifies_dataset_hashes() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("verified")
        .with_data::<f64>(&[1.0, 2.0, 3.0])
        .with_provenance("rig", "2026-06-16T00:00:00Z", Some("sensor"));
    builder
        .create_dataset("plain")
        .with_data::<f64>(&[4.0, 5.0, 6.0]);
    let bytes = builder.finish().unwrap();

    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(
        file.dataset("verified")
            .unwrap()
            .verify_provenance()
            .unwrap(),
        VerifyResult::Ok
    );
    assert_eq!(
        file.dataset("plain").unwrap().verify_provenance().unwrap(),
        VerifyResult::NoHash
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn deflate_facade_writes_and_reads_compressed_chunked_dataset() {
    let values: Vec<i32> = (0..4096).map(|index| index % 16).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("compressed")
        .with_data::<i32>(&values)
        .with_chunks(&[1024])
        .with_deflate(DeflateLevel::Six);
    let bytes = builder.finish().unwrap();

    let file = File::from_bytes(bytes).unwrap();
    let dataset = file.dataset("compressed").unwrap();
    let layout = dataset.layout().unwrap();
    let Layout::Chunked { chunk_shape, .. } = &layout else {
        panic!("expected a chunked layout, got {layout:?}");
    };
    assert_eq!(chunk_shape, &vec![1024]);

    let filters = dataset.filter_pipeline().unwrap();
    assert_eq!(filters.len(), 1);
    assert_eq!(filters[0].id(), FilterId::Deflate);
    assert_eq!(
        filters[0].parameters(),
        FilterParameters::Deflate(DeflateLevel::Six)
    );

    let chunks = dataset.chunks().unwrap();
    assert_eq!(chunks.len(), 4);
    for chunk in &chunks {
        assert!(chunk.storage_size() < 1024 * 4, "{chunk:?}");
    }
    assert_eq!(dataset.read::<i32>().unwrap(), values);
}

#[cfg(feature = "mat")]
#[test]
fn mat_reexport_matches_hdf5_pure_mat_and_builds_in_memory() {
    use hdf5_pure::LibVer;
    use hdf5_pure::mat::{self, userblock};

    const _: Option<mat::MatBuilder> = None::<hdf5_pure_mat::MatBuilder>;
    const _: Option<mat::StructWriter<'static>> = None::<hdf5_pure_mat::StructWriter<'static>>;
    const _: Option<mat::CellWriter<'static>> = None::<hdf5_pure_mat::CellWriter<'static>>;
    const _: Option<mat::MatClass> = None::<hdf5_pure_mat::MatClass>;
    const _: Option<mat::MatError> = None::<hdf5_pure_mat::MatError>;
    const _: Option<mat::Options> = None::<hdf5_pure_mat::Options>;
    const _: Option<mat::Compression> = None::<hdf5_pure_mat::Compression>;
    const _: Option<mat::EmptyMarkerEncoding> = None::<hdf5_pure_mat::EmptyMarkerEncoding>;
    const _: Option<mat::EmptySequencePolicy> = None::<hdf5_pure_mat::EmptySequencePolicy>;
    const _: Option<mat::InvalidNamePolicy> = None::<hdf5_pure_mat::InvalidNamePolicy>;
    const _: Option<mat::NullPolicy> = None::<hdf5_pure_mat::NullPolicy>;
    const _: Option<mat::OneDimensionalMode> = None::<hdf5_pure_mat::OneDimensionalMode>;
    const _: Option<mat::StringClass> = None::<hdf5_pure_mat::StringClass>;
    const _: Option<mat::UnitVariantEncoding> = None::<hdf5_pure_mat::UnitVariantEncoding>;
    const _: Option<mat::Block> = None::<hdf5_pure_mat::Block>;
    const _: Option<mat::Blocking> = None::<hdf5_pure_mat::Blocking>;

    const OPTIONS: mat::Options = mat::Options::new().with_libver(LibVer::V18);

    fn require_block_element<T: hdf5_pure_mat::BlockElement>() {}
    fn require_facade_block_element<T: mat::BlockElement>() {
        require_block_element::<T>();
    }

    fn require_data_producer<T: hdf5_pure_mat::DataProducer + ?Sized>() {}
    fn require_facade_data_producer<T: mat::DataProducer + ?Sized>() {
        require_data_producer::<T>();
    }

    let copied = OPTIONS;
    assert_eq!(copied.libver(), LibVer::V18);

    require_facade_block_element::<f64>();
    require_facade_data_producer::<dyn mat::DataProducer>();

    let verify_fn: fn(&[u8]) -> Result<(), mat::MatError> = userblock::verify_header;
    let _: fn(&[u8]) -> Result<(), hdf5_pure_mat::MatError> = verify_fn;

    let mut builder = mat::MatBuilder::new(OPTIONS);
    builder.write_scalar_f64("x", 3.5).unwrap();
    let bytes = builder.finish().unwrap();

    userblock::verify_header(&bytes).unwrap();
    let short_error = userblock::verify_header(&[0u8; 4]).unwrap_err();
    let mat::MatError::InvalidUserblock(reason) = short_error else {
        panic!("expected InvalidUserblock, got {short_error:?}");
    };
    assert_eq!(reason, "file too short for MAT v7.3 userblock");

    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.dataset("x").unwrap().read::<f64>().unwrap(), vec![3.5]);
}

#[cfg(all(feature = "mat", feature = "std"))]
#[test]
fn mat_reexport_with_std_writes_to_writer_and_path() {
    use hdf5_pure::mat::{MatBuilder, Options, userblock};

    let mut expected_builder = MatBuilder::new(Options::new());
    expected_builder.write_scalar_f64("x", 7.25).unwrap();
    let expected = expected_builder.finish().unwrap();

    let mut streamed = Vec::new();
    let mut writer_builder = MatBuilder::new(Options::new());
    writer_builder.write_scalar_f64("x", 7.25).unwrap();
    writer_builder.finish_to(&mut streamed).unwrap();
    assert_eq!(streamed, expected);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reexport_builder.mat");
    let mut file_builder = MatBuilder::new(Options::new());
    file_builder.write_scalar_f64("x", 7.25).unwrap();
    file_builder.write(&path).unwrap();

    let on_disk = std::fs::read(&path).unwrap();
    assert_eq!(on_disk, expected);
    userblock::verify_header(&on_disk).unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("x").unwrap().read::<f64>().unwrap(),
        vec![7.25]
    );
    drop(file);
    drop(dir);
}

#[cfg(all(feature = "mat", feature = "serde"))]
#[test]
fn mat_reexport_with_serde_roundtrips_in_memory() {
    use hdf5_pure::mat;
    use serde::{Deserialize, Serialize};

    const _: Option<mat::Complex32> = None::<hdf5_pure_mat::Complex32>;
    const _: Option<mat::Complex64> = None::<hdf5_pure_mat::Complex64>;
    const _: Option<mat::Matrix<f64>> = None::<hdf5_pure_mat::Matrix<f64>>;
    const _: Option<mat::MatDatetime> = None::<hdf5_pure_mat::MatDatetime>;
    const _: Option<mat::MatDuration> = None::<hdf5_pure_mat::MatDuration>;
    const _: Option<mat::MatCategorical> = None::<hdf5_pure_mat::MatCategorical>;
    const _: Option<mat::MatEnum> = None::<hdf5_pure_mat::MatEnum>;
    const _: Option<mat::MatColumn> = None::<hdf5_pure_mat::MatColumn>;
    const _: Option<mat::MatTable> = None::<hdf5_pure_mat::MatTable>;
    const _: Option<mat::MatTimetable> = None::<hdf5_pure_mat::MatTimetable>;

    fn require_mat_element<T: hdf5_pure_mat::MatElement>() {}
    fn require_facade_mat_element<T: mat::MatElement>() {
        require_mat_element::<T>();
    }

    fn require_complex_element<T: hdf5_pure_mat::ComplexElement>() {}
    fn require_facade_complex_element<T: mat::ComplexElement>() {
        require_complex_element::<T>();
    }

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Sample {
        grid: mat::Matrix<f64>,
        phasor: mat::Complex64,
    }

    require_facade_mat_element::<f64>();
    require_facade_complex_element::<mat::Complex64>();

    let sample = Sample {
        grid: mat::Matrix::from_row_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]),
        phasor: mat::Complex64::new(1.5, -2.5),
    };
    let bytes = mat::to_bytes(&sample).unwrap();
    let decoded: Sample = mat::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, sample);
}

#[cfg(all(feature = "mat", feature = "serde", feature = "std"))]
#[test]
fn mat_reexport_with_serde_and_std_roundtrips_writer_and_file() {
    use hdf5_pure::mat;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Record {
        values: Vec<f64>,
    }

    let record = Record {
        values: vec![1.0, 2.0, 3.0],
    };
    let mut streamed = Vec::new();
    mat::to_writer(&record, &mut streamed).unwrap();
    let from_writer: Record = mat::from_bytes(&streamed).unwrap();
    assert_eq!(from_writer, record);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reexport_serde.mat");
    mat::to_file(&record, &path).unwrap();
    let from_file: Record = mat::from_file(&path).unwrap();
    assert_eq!(from_file, record);
    drop(dir);
}

#[cfg(feature = "serde")]
#[test]
fn serde_feature_roundtrips_libver_without_mat_or_std() {
    use hdf5_pure::LibVer;

    for version in [
        LibVer::Earliest,
        LibVer::V18,
        LibVer::V110,
        LibVer::V112,
        LibVer::V114,
        LibVer::V200,
    ] {
        let json = serde_json::to_string(&version).unwrap();
        let decoded: LibVer = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, version);
    }
}

#[cfg(feature = "num-complex")]
#[test]
fn num_complex_feature_enables_mat_complex_element_in_memory() {
    use hdf5_pure::mat::{self, Complex64, ComplexElement};
    use num_complex::Complex;
    use serde::{Deserialize, Serialize};

    fn require_complex_element<T: ComplexElement>() {}

    #[derive(Serialize)]
    struct Out<'a> {
        #[serde(serialize_with = "hdf5_pure::mat::complex::f64_array")]
        samples: &'a [Complex<f64>],
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct In {
        samples: Vec<Complex64>,
    }

    require_complex_element::<Complex<f64>>();

    let input = [Complex::new(1.0, -2.0), Complex::new(3.5, 4.25)];
    let bytes = mat::to_bytes(&Out { samples: &input }).unwrap();
    let decoded: In = mat::from_bytes(&bytes).unwrap();
    assert_eq!(
        decoded,
        In {
            samples: vec![Complex64::new(1.0, -2.0), Complex64::new(3.5, 4.25)],
        }
    );
}

#[test]
fn object_timestamp_types_and_errors_are_public() {
    use core::hash::{Hash as _, Hasher as _};
    use std::hash::DefaultHasher;

    const TIMES: hdf5_pure::ObjectTimes = hdf5_pure::ObjectTimes::at(10)
        .with_access(11)
        .with_modification(12)
        .with_change(13)
        .with_birth(14);
    const UTC: hdf5_pure::LegacyUtcTimestamp = hdf5_pure::LegacyUtcTimestamp::from_unix_seconds(0);
    const LEGACY: hdf5_pure::LegacyModificationTime =
        hdf5_pure::LegacyModificationTime::OldUtc(UTC);
    const TIMESTAMPS: hdf5_pure::ObjectTimestamps = hdf5_pure::ObjectTimestamps::V2(TIMES);
    const TRACKING: hdf5_pure::TimestampTracking = hdf5_pure::TimestampTracking::Fixed(TIMES);

    const {
        assert!(TIMES.access() == 11);
        assert!(TIMES.modification() == 12);
        assert!(TIMES.change() == 13);
        assert!(TIMES.birth() == 14);
        assert!(UTC.year() == 1970);
        assert!(UTC.month() == 1);
        assert!(UTC.day() == 1);
        assert!(UTC.hour() == 0);
        assert!(UTC.minute() == 0);
        assert!(UTC.second() == 0);
        assert!(matches!(LEGACY.unix_seconds(), Some(0)));
        assert!(TIMESTAMPS.v2().is_some());
        assert!(TIMESTAMPS.legacy().is_none());
        assert!(TRACKING.is_tracked());
    }

    assert_eq!(
        hdf5_pure::TimestampTracking::default(),
        hdf5_pure::TimestampTracking::Untracked
    );
    assert!(UTC < hdf5_pure::LegacyUtcTimestamp::new(1970, 1, 1, 0, 0, 1).unwrap());

    for tracking in [
        hdf5_pure::TimestampTracking::Fixed(TIMES),
        hdf5_pure::TimestampTracking::Tracked,
        hdf5_pure::TimestampTracking::Untracked,
    ] {
        let copied = tracking;
        let expected_tracked = match copied {
            hdf5_pure::TimestampTracking::Fixed(_) | hdf5_pure::TimestampTracking::Tracked => true,
            hdf5_pure::TimestampTracking::Untracked => false,
        };
        assert_eq!(copied.is_tracked(), expected_tracked);
        let mut left = DefaultHasher::new();
        tracking.hash(&mut left);
        let mut right = DefaultHasher::new();
        copied.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }

    for legacy in [
        hdf5_pure::LegacyModificationTime::EpochSeconds(42),
        hdf5_pure::LegacyModificationTime::OldUtc(UTC),
    ] {
        let wrapped = hdf5_pure::ObjectTimestamps::Legacy(legacy);
        assert_eq!(wrapped.legacy(), Some(legacy));
        assert_eq!(wrapped.v2(), None);
        let mut left = DefaultHasher::new();
        wrapped.hash(&mut left);
        let mut right = DefaultHasher::new();
        wrapped.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }

    assert_eq!(
        hdf5_pure::FormatError::InvalidObjectModificationTimeVersion(2).to_string(),
        "invalid Object Modification Time message version: 2"
    );
    assert_eq!(
        hdf5_pure::FormatError::InvalidLegacyModificationTime.to_string(),
        "invalid legacy Object Modification Time message"
    );
    assert_eq!(
        hdf5_pure::FormatError::DuplicateObjectModificationTime.to_string(),
        "duplicate Object Modification Time message"
    );
    assert_eq!(
        hdf5_pure::FormatError::ConflictingObjectTimestamps.to_string(),
        "object header stores both version 2 prefix timestamps and a legacy modification time message"
    );
    assert_eq!(
        hdf5_pure::FormatError::TimestampClockUnavailable.to_string(),
        "system clock is unavailable for tracked object timestamps"
    );
}
