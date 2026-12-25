use core::fmt::Debug;
use core::hash::{Hash, Hasher as _};
use std::hash::DefaultHasher;

use hdf5_pure_core::{
    CharacterSet, DatatypeByteOrder, ReferenceKind, StringPadding, VariableLengthStringType,
};
use rstest::rstest;

#[test]
fn datatype_unit_enums_satisfy_copy_eq_and_hash_consistency() {
    assert_copy_eq_hash(&[
        StringPadding::NullTerminate,
        StringPadding::NullPad,
        StringPadding::SpacePad,
    ]);
    assert_copy_eq_hash(&[CharacterSet::Ascii, CharacterSet::Utf8]);
    assert_copy_eq_hash(&[ReferenceKind::Object, ReferenceKind::DatasetRegion]);
    assert_copy_eq_hash(&[
        DatatypeByteOrder::LittleEndian,
        DatatypeByteOrder::BigEndian,
        DatatypeByteOrder::Vax,
    ]);
}

#[rstest]
fn variable_length_string_accessors_return_values_in_const_context(
    #[values(
        StringPadding::NullTerminate,
        StringPadding::NullPad,
        StringPadding::SpacePad
    )]
    padding: StringPadding,
    #[values(CharacterSet::Ascii, CharacterSet::Utf8)] charset: CharacterSet,
) {
    const fn padding_value(string: &VariableLengthStringType) -> StringPadding {
        string.padding()
    }
    const fn charset_value(string: &VariableLengthStringType) -> CharacterSet {
        string.charset()
    }

    let string = VariableLengthStringType::new(padding, charset);
    assert_eq!(padding_value(&string), padding);
    assert_eq!(charset_value(&string), charset);
}

fn assert_copy_eq_hash<T: Copy + Debug + Eq + Hash>(variants: &[T]) {
    for (index, &variant) in variants.iter().enumerate() {
        let copied = variant;
        assert_eq!(variant, copied);
        assert_eq!(hash_of(variant), hash_of(copied));
        for (other_index, &other) in variants.iter().enumerate() {
            if index != other_index {
                assert_ne!(variant, other);
            }
        }
    }
}

fn hash_of<T: Hash>(value: T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}
