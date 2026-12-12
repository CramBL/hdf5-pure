use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::VariableLengthType;
use rstest::rstest;

use crate::address::{AddressMap, BaseAddress, BaseAddressExt};
use crate::attribute::AttributeMessage;
use crate::dataspace::{Dataspace, DataspaceType};
use crate::datatype::{CharacterSet, Datatype, StringPadding};
use crate::error::{Error, FormatError};
use crate::shared_message::DatatypeLocation;
use crate::source::BytesSource;
use crate::types::facade;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

#[rstest]
#[case::numeric(Datatype::FixedPoint(FixedPointType::i16()), vec![], FormatError::DataSizeMismatch { expected: 2, actual: 0 })]
#[case::fixed_string(Datatype::String { size: 2, padding: StringPadding::NullPad, charset: CharacterSet::Utf8 }, vec![0], FormatError::DataSizeMismatch { expected: 0, actual: 1 })]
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
