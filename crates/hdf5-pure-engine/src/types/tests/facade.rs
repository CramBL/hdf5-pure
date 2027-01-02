use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::OpaqueType;
use hdf5_pure_format::__private::AttributeMessage;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_io::__private::BytesSource;
use hdf5_pure_metadata::__private::AddressMap;

use crate::error::Error;
use crate::types::facade;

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
