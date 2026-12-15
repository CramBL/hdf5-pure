use core::num::NonZeroU32;

use super::{VariableLengthSequenceType, VariableLengthStringType};
use crate::{ArrayType, CharacterSet, Datatype, OpaqueType, StringPadding, StringType};

#[test]
fn variable_length_wrappers_retain_their_base_datatypes() {
    let string_base = Datatype::from(StringType::new(
        NonZeroU32::new(1).unwrap(),
        StringPadding::NullTerminate,
        CharacterSet::Ascii,
    ));
    let vlen_string = VariableLengthStringType::with_base_type(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
        string_base.clone(),
    )
    .unwrap();
    assert_eq!(vlen_string.base_type(), &string_base);

    let array_base = Datatype::from(
        ArrayType::new(
            Datatype::from(OpaqueType::untagged(NonZeroU32::new(2).unwrap())),
            vec![3],
        )
        .unwrap(),
    );
    let sequence = VariableLengthSequenceType::new(array_base.clone());
    assert_eq!(sequence.element_type(), &array_base);
}
