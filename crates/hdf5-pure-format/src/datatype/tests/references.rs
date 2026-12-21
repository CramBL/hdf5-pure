use alloc::vec;
use core::num::NonZeroU32;

use hdf5_pure_core::{
    ArrayType, CompoundMember, CompoundType, Datatype, DatatypeByteOrder, DatatypeMemberName,
    EnumMember, FixedPointType, FormatError, ReferenceKind, ReferenceType, VariableLengthType,
};
use test_util::datatype as fixture;
use test_util::datatype::containers::{self, EnumValue};

use super::super::header;
use super::super::message::version::{DATATYPE_VERSION_ONE, DATATYPE_VERSION_THREE};
use super::super::read;
use super::super::references;

#[test]
fn datatype_holds_object_address_recognizes_nested_reference_datatypes() {
    let object_ref = || {
        Datatype::Reference(ReferenceType::new(
            const { NonZeroU32::new(8).unwrap() },
            ReferenceKind::Object,
        ))
    };
    let i32_le = || {
        Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )
    };
    let holds_an_address = [
        ("a bare object reference", object_ref()),
        (
            "a dataset-region reference",
            Datatype::Reference(ReferenceType::new(
                const { NonZeroU32::new(12).unwrap() },
                ReferenceKind::DatasetRegion,
            )),
        ),
        (
            "a compound holding one",
            Datatype::Compound(
                CompoundType::new(
                    const { NonZeroU32::new(12).unwrap() },
                    vec![
                        CompoundMember::new(DatatypeMemberName::from(c"r"), 0, object_ref()),
                        CompoundMember::new(DatatypeMemberName::from(c"i"), 8, i32_le()),
                    ],
                )
                .unwrap(),
            ),
        ),
        (
            "an array of them",
            Datatype::Array(ArrayType::new(object_ref(), vec![2]).unwrap()),
        ),
        (
            "a variable length of them",
            Datatype::VariableLength(VariableLengthType::sequence(object_ref())),
        ),
        (
            "one nested two deep",
            Datatype::Array(
                ArrayType::new(
                    Datatype::Compound(
                        CompoundType::new(
                            const { NonZeroU32::new(8).unwrap() },
                            vec![CompoundMember::new(
                                DatatypeMemberName::from(c"r"),
                                0,
                                object_ref(),
                            )],
                        )
                        .unwrap(),
                    ),
                    vec![3],
                )
                .unwrap(),
            ),
        ),
    ];
    for (what, dt) in holds_an_address {
        assert!(
            references::datatype_holds_object_address(&dt),
            "{what} holds an object address"
        );
    }
}

#[test]
fn object_address_checks_recognize_enumerations_with_reference_bases() {
    let parent = fixture::object_reference(8);
    let value = 0x1234u64.to_le_bytes();
    let bytes = containers::enumeration(
        DATATYPE_VERSION_THREE,
        [1, 0, 0],
        8,
        &parent,
        &[EnumValue {
            name: b"object",
            value: &value,
        }],
    );
    let (decoded, consumed) = read::Datatype::parse_prefix(&bytes).unwrap();
    let datatype = decoded.into_datatype();
    assert_eq!(consumed, bytes.len());
    let Datatype::Enumeration(enumeration) = &datatype else {
        panic!("expected an enumeration, got {datatype:?}");
    };
    assert_eq!(
        enumeration.base_type(),
        &Datatype::Reference(ReferenceType::new(
            const { NonZeroU32::new(8).unwrap() },
            ReferenceKind::Object,
        ))
    );
    assert_eq!(
        enumeration.members(),
        [EnumMember::new(
            DatatypeMemberName::new("object").unwrap(),
            value.to_vec()
        )]
    );
    assert!(references::datatype_holds_object_address(&datatype));
}

#[test]
fn datatype_holds_object_address_returns_false_for_compound_of_integers() {
    let ints = Datatype::Compound(
        CompoundType::new(
            const { NonZeroU32::new(8).unwrap() },
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"a"),
                0,
                Datatype::FixedPoint(
                    FixedPointType::new(8, DatatypeByteOrder::LittleEndian, true, 0, 64).unwrap(),
                ),
            )],
        )
        .unwrap(),
    );
    assert!(!references::datatype_holds_object_address(&ints));
}

#[test]
fn test_reference_object() {
    let buf = header::build_datatype_header(7, DATATYPE_VERSION_ONE, [0, 0, 0], 8);
    let dt = read::Datatype::from_record(&buf).unwrap().into_datatype();
    assert_eq!(
        dt,
        Datatype::Reference(ReferenceType::new(
            const { NonZeroU32::new(8).unwrap() },
            ReferenceKind::Object,
        ))
    );
}

#[test]
fn test_reference_region() {
    let buf = header::build_datatype_header(7, DATATYPE_VERSION_ONE, [1, 0, 0], 12);
    let dt = read::Datatype::from_record(&buf).unwrap().into_datatype();
    assert_eq!(
        dt,
        Datatype::Reference(ReferenceType::new(
            const { NonZeroU32::new(12).unwrap() },
            ReferenceKind::DatasetRegion,
        ))
    );
}

#[test]
fn test_error_invalid_reference_type() {
    let buf = header::build_datatype_header(7, DATATYPE_VERSION_ONE, [5, 0, 0], 8);
    let err = read::Datatype::parse_prefix(&buf).unwrap_err();
    assert_eq!(err, FormatError::InvalidReferenceType(5));
}
