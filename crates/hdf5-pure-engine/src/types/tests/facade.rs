use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::OpaqueType;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_io::__private::BytesSource;
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;

use crate::error::Error;
use crate::types::facade;

#[rstest]
#[case::numeric(Datatype::FixedPoint(FixedPointType::i16()), vec![], FormatError::DataSizeMismatch { expected: 2, actual: 0 })]
#[case::fixed_string(Datatype::String(hdf5_pure_core::StringType::new(const { core::num::NonZeroU32::new(2).unwrap() }, StringPadding::NullPad, CharacterSet::Utf8)), vec![0], FormatError::DataSizeMismatch { expected: 0, actual: 1 })]
#[case::variable_length(Datatype::VariableLength(VariableLengthType::string(StringPadding::NullTerminate, CharacterSet::Utf8)), vec![0; 15], FormatError::UnexpectedEof { expected: 16, available: 15 })]
fn attribute_map_decoding_returns_the_original_error_with_context(
    #[case] datatype: Datatype,
    #[case] raw: Vec<u8>,
    #[case] expected: FormatError,
    #[values(false, true)] valid_first: bool,
) {
    let valid = attribute(
        Datatype::FixedPoint(FixedPointType::i16()),
        vec![7, 0],
        DataspaceType::Scalar,
    );
    let mut invalid = attribute(datatype, raw, DataspaceType::Scalar);
    invalid.name = "invalid".into();
    let attrs = if valid_first {
        vec![valid, invalid]
    } else {
        vec![invalid, valid]
    };
    let error = facade::attrs_to_map(&attrs, &BytesSource::new(Vec::new()), widths(), addresses())
        .unwrap_err();
    let Error::AttributeDecode { name, source } = error else {
        panic!("expected AttributeDecode, got {error:?}");
    };
    assert_eq!(name, "invalid");
    assert_eq!(source, expected);
}

#[test]
fn attribute_map_decoding_returns_sorted_keys_and_omits_unsupported_datatypes() {
    let mut zeta = attribute(
        Datatype::FixedPoint(FixedPointType::i16()),
        3_i16.to_le_bytes().to_vec(),
        DataspaceType::Scalar,
    );
    zeta.name = "zeta".into();
    let mut unsupported = attribute(
        Datatype::Opaque(hdf5_pure_core::OpaqueType::untagged(
            core::num::NonZeroU32::MIN,
        )),
        vec![0xAA],
        DataspaceType::Scalar,
    );
    unsupported.name = "middle".into();
    let mut alpha = attribute(
        Datatype::FixedPoint(FixedPointType::i16()),
        1_i16.to_le_bytes().to_vec(),
        DataspaceType::Scalar,
    );
    alpha.name = "alpha".into();
    let mut beta = attribute(
        Datatype::FixedPoint(FixedPointType::i16()),
        2_i16.to_le_bytes().to_vec(),
        DataspaceType::Scalar,
    );
    beta.name = "beta".into();

    let map = facade::attrs_to_map(
        &[zeta, unsupported, alpha, beta],
        &BytesSource::new(Vec::new()),
        widths(),
        addresses(),
    )
    .unwrap();
    let entries: Vec<(String, AttrValue)> = map.into_iter().collect();
    assert_eq!(
        entries,
        vec![
            ("alpha".into(), AttrValue::I16(1)),
            ("beta".into(), AttrValue::I16(2)),
            ("zeta".into(), AttrValue::I16(3)),
        ]
    );
}

#[test]
fn single_attribute_decoding_returns_value_unsupported_datatype_or_decode_error() {
    let valid = attribute(
        Datatype::FixedPoint(FixedPointType::i16()),
        (-5_i16).to_le_bytes().to_vec(),
        DataspaceType::Scalar,
    );
    assert_eq!(
        facade::attr_to_value(&valid, &BytesSource::new(Vec::new()), widths(), addresses())
            .unwrap(),
        AttrValue::I16(-5)
    );

    let opaque = Datatype::Opaque(OpaqueType::untagged(NonZeroU32::MIN));
    let mut unsupported = attribute(opaque.clone(), vec![0xAA], DataspaceType::Scalar);
    unsupported.name = "raw".into();
    let error = facade::attr_to_value(
        &unsupported,
        &BytesSource::new(Vec::new()),
        widths(),
        addresses(),
    )
    .unwrap_err();
    let Error::AttributeDatatypeUnsupported { name, datatype } = error else {
        panic!("expected AttributeDatatypeUnsupported, got {error:?}");
    };
    assert_eq!(name, "raw");
    assert_eq!(datatype, opaque);

    let mut invalid = attribute(
        Datatype::FixedPoint(FixedPointType::i16()),
        vec![],
        DataspaceType::Scalar,
    );
    invalid.name = "short".into();
    let error = facade::attr_to_value(
        &invalid,
        &BytesSource::new(Vec::new()),
        widths(),
        addresses(),
    )
    .unwrap_err();
    let Error::AttributeDecode { name, source } = error else {
        panic!("expected AttributeDecode, got {error:?}");
    };
    assert_eq!(name, "short");
    assert_eq!(
        source,
        FormatError::DataSizeMismatch {
            expected: 2,
            actual: 0,
        }
    );
}

fn attribute(datatype: Datatype, raw_data: Vec<u8>, space_type: DataspaceType) -> AttributeMessage {
    let simple = space_type == DataspaceType::Simple;
    AttributeMessage {
        name: "value".into(),
        datatype,
        dataspace: Dataspace::new(space_type, if simple { vec![0] } else { vec![] }, None).unwrap(),
        raw_data,
        datatype_location: DatatypeLocation::Inline,
    }
}

fn widths() -> FormatWidths {
    FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    }
}

fn addresses() -> AddressMap {
    AddressMap::from_effective_base(BaseAddress::ZERO)
}
