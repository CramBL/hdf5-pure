use crate::error::FormatError;
use crate::fill_value::FillPattern;
use crate::scaleoffset::{self, FillAvailability, ScaleOffsetFill};

#[test]
fn scale_offset_fill_defers_unknown_pattern_until_fill_is_defined() {
    assert_eq!(
        scaleoffset::scale_offset_fill_with_value(
            FillAvailability::Undefined,
            FillPattern::UNKNOWN,
        )
        .unwrap(),
        ScaleOffsetFill::Undefined
    );
    assert_eq!(
        scaleoffset::scale_offset_fill_with_value(FillAvailability::Defined, FillPattern::UNKNOWN,)
            .unwrap_err(),
        FormatError::UnreadableFillValue
    );
}
