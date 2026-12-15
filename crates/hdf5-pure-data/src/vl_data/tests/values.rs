use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::{
    CharacterSet, Datatype, DatatypeByteOrder, FixedPointType, StringPadding, VariableLengthType,
};

use crate::vl_data::{self, VlByteObject};

#[test]
fn string_decoding_maps_null_and_empty_and_replaces_invalid_utf8() {
    assert_eq!(vl_data::decode_vl_string_bytes(None), Cow::Borrowed(""));
    assert_eq!(
        vl_data::decode_vl_string_bytes(Some(b"")),
        Cow::Borrowed("")
    );
    assert_eq!(
        vl_data::decode_vl_string_bytes(Some("héllo".as_bytes())),
        Cow::Borrowed("héllo")
    );
    assert_eq!(
        vl_data::decode_vl_string_bytes(Some(&[b'a', 0xff, b'b'])),
        Cow::Owned::<str>("a\u{fffd}b".into())
    );

    assert_eq!(vl_data::decode_vl_string_owned(None), "");
    assert_eq!(vl_data::decode_vl_string_owned(Some(Vec::new())), "");
    assert_eq!(
        vl_data::decode_vl_string_owned(Some(b"Alice".to_vec())),
        "Alice"
    );
    assert_eq!(
        vl_data::decode_vl_string_owned(Some(vec![b'a', 0xff, b'b'])),
        "a\u{fffd}b"
    );
}

#[test]
fn byte_object_interpretation_preserves_null_empty_and_raw_bytes() {
    assert_eq!(vl_data::vl_byte_object(None), VlByteObject::Null);
    assert_eq!(
        vl_data::vl_byte_object(Some(Vec::new())),
        VlByteObject::Bytes(Vec::new())
    );
    assert_eq!(
        vl_data::vl_byte_object(Some(vec![b'a', 0, 0xff])),
        VlByteObject::Bytes(vec![b'a', 0, 0xff])
    );
}

#[test]
fn vlen_string_datatype_classification_distinguishes_strings_and_sequences() {
    let utf8_string = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    let ascii_char_sequence = Datatype::VariableLength(VariableLengthType::sequence(
        Datatype::String(hdf5_pure_core::StringType::new(
            const { core::num::NonZeroU32::new(1).unwrap() },
            StringPadding::NullPad,
            CharacterSet::Ascii,
        )),
    ));
    let i32_sequence =
        Datatype::VariableLength(VariableLengthType::sequence(Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )));

    assert!(vl_data::is_vlen_string_datatype(&utf8_string));
    assert!(vl_data::is_vlen_string_datatype(&ascii_char_sequence));
    assert!(!vl_data::is_vlen_string_datatype(&i32_sequence));
}
