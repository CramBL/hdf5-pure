use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::FillTime;
use hdf5_pure_format::__private;
use hdf5_pure_format::__private::{
    Encode, FillValueMessage, FillValueView, V3_FLAGS_DEFAULT, write,
};

use crate::convert;
use crate::error::FormatError;
use crate::fill_value::{FillPattern, PaddingFill};
use crate::message_type::MessageType;
use crate::scaleoffset::{self, FillAvailability, ScaleOffsetFill};

#[test]
fn an_unreadable_message_is_unknown_not_zero() {
    let elem = NonZeroUsize::new(4).unwrap();
    // A v3 message with the *defined* bit set and a 4-byte value.
    let mut defined = vec![3u8, V3_FLAGS_DEFAULT | 0x20, 4, 0, 0, 0];
    defined.extend_from_slice(&[7u8, 0, 0, 0]);
    assert!(matches!(
        PaddingFill::from_message(MessageType::FILL_VALUE, &defined),
        PaddingFill::Value(ref b) if b == &[7u8, 0, 0, 0]
    ));

    // The default message uses zero fill.
    let default = vec![3u8, V3_FLAGS_DEFAULT];
    assert!(matches!(
        PaddingFill::from_message(MessageType::FILL_VALUE, &default),
        PaddingFill::Zero
    ));

    // Version 9 is unsupported.
    let mut unknown_version = defined.clone();
    unknown_version[0] = 9;
    assert!(matches!(
        PaddingFill::from_message(MessageType::FILL_VALUE, &unknown_version),
        PaddingFill::Unknown
    ));
    assert_eq!(
        PaddingFill::from_message(MessageType::FILL_VALUE, &unknown_version)
            .pattern(elem)
            .apply(&mut [0u8; 4])
            .unwrap_err(),
        FormatError::UnreadableFillValue
    );

    // Truncated before the fields it declares: likewise undetermined.
    assert!(matches!(
        PaddingFill::from_message(MessageType::FILL_VALUE, &defined[..3]),
        PaddingFill::Unknown
    ));
}

/// The pattern tiles one element's bytes across a buffer of whole elements.
#[test]
fn a_defined_fill_tiles_across_the_buffer() {
    let seven = 7.0f64.to_le_bytes();
    let p = FillPattern::new(FillTime::IfSet, Some(&seven), convert::nz(8));
    assert_eq!(p.buffer(24).unwrap(), seven.repeat(3));
    // A pattern with interior zero bytes must not be mistaken for the zero
    // pattern: only an *all*-zero value is.
    assert!(seven.iter().filter(|&&b| b == 0).count() >= 6);
}

#[test]
fn a_fill_value_of_the_wrong_width_is_dropped() {
    for bytes in [vec![1u8], vec![1, 2, 3], vec![1; 9], Vec::new()] {
        let p = FillPattern::new(FillTime::IfSet, Some(&bytes), convert::nz(8));
        assert_eq!(
            p.buffer(16).unwrap(),
            vec![0u8; 16],
            "a {}-byte fill over an 8-byte element must not tile",
            bytes.len()
        );
    }
}

/// An all-zero fill value *is* the zero pattern, and says so, so every
/// buffer that would tile zeros stays on the plain allocation path.
#[test]
fn an_all_zero_fill_is_the_zero_pattern() {
    assert_eq!(
        FillPattern::new(FillTime::IfSet, Some(&[0u8; 8]), convert::nz(8))
            .buffer(16)
            .unwrap(),
        vec![0u8; 16]
    );
    assert_eq!(
        FillPattern::new(FillTime::IfSet, None, convert::nz(8))
            .buffer(16)
            .unwrap(),
        vec![0u8; 16]
    );
    assert_eq!(FillPattern::ZERO.buffer(16).unwrap(), vec![0u8; 16]);
}

/// A single-byte element is the degenerate tiling case, and a zero-length
/// buffer must not panic.
#[test]
fn single_byte_elements_and_empty_buffers() {
    let p = FillPattern::new(FillTime::IfSet, Some(&[0xAB]), convert::nz(1));
    assert_eq!(p.buffer(5).unwrap(), vec![0xAB; 5]);
    assert_eq!(p.buffer(0).unwrap(), Vec::<u8>::new());
}

#[test]
fn fill_time_never_reads_as_zeros_despite_defined_fill() {
    let seven = 7.0f64.to_le_bytes();
    let p = FillPattern::new(FillTime::Never, Some(&seven), convert::nz(8));
    assert_eq!(p.buffer(24).unwrap(), vec![0u8; 24]);
    assert_eq!(p.element().unwrap(), None);
}

#[test]
fn fill_time_alloc_tiles_defined_fill() {
    let seven = 7.0f64.to_le_bytes();
    let p = FillPattern::new(FillTime::Alloc, Some(&seven), convert::nz(8));
    assert_eq!(p.buffer(24).unwrap(), seven.repeat(3));
    assert_eq!(p.element().unwrap(), Some(&seven[..]));
}

#[test]
fn an_unknown_fill_refuses_to_materialize() {
    assert!(matches!(
        FillPattern::UNKNOWN.buffer(16),
        Err(FormatError::UnreadableFillValue)
    ));
    // An unknown pattern also rejects an empty materialization request.
    assert_eq!(
        FillPattern::UNKNOWN.buffer(0).unwrap_err(),
        FormatError::UnreadableFillValue
    );
    assert_eq!(FillPattern::ZERO.buffer(0).unwrap(), Vec::<u8>::new());
}

#[test]
fn the_write_time_is_read_from_every_message_version() {
    // Version 3: bits 2-3 of the flags byte. 0x26 is Late alloc, Never, and Defined,
    // and 0x2a the same with IfSet. libhdf5 writes Defined for
    // `H5D_FILL_TIME_NEVER` whenever a fill value is set (`H5Ofill.c`, HDF5 2.1.0).
    let v3 = |flags: u8| vec![3u8, flags, 4, 0, 0, 0, 7, 0, 0, 0];
    assert!(!__private::fill_value_is_written(MessageType::FILL_VALUE, &v3(0x26)).unwrap());
    assert!(__private::fill_value_is_written(MessageType::FILL_VALUE, &v3(0x2a)).unwrap());
    assert!(__private::fill_value_is_written(MessageType::FILL_VALUE, &v3(0x22)).unwrap());

    // Versions 1 and 2: a byte of its own at index 2.
    for version in [1u8, 2] {
        let msg = |write_time: u8| vec![version, 2, write_time, 1, 4, 0, 0, 0, 7, 0, 0, 0];
        assert!(!__private::fill_value_is_written(MessageType::FILL_VALUE, &msg(1)).unwrap());
        assert!(__private::fill_value_is_written(MessageType::FILL_VALUE, &msg(0)).unwrap());
        assert!(__private::fill_value_is_written(MessageType::FILL_VALUE, &msg(2)).unwrap());
    }

    // The legacy message has no write time to read.
    assert!(
        __private::fill_value_is_written(MessageType::FILL_VALUE_OLD, &[4, 0, 0, 0, 7, 0, 0, 0],)
            .unwrap()
    );
}

#[rstest::rstest]
#[case::empty(&[], FormatError::UnexpectedEof { expected: 1, available: 0 })]
#[case::v3_flags(&[3], FormatError::UnexpectedEof { expected: 2, available: 1 })]
#[case::v2_prefix(&[2, 0], FormatError::UnexpectedEof { expected: 4, available: 2 })]
#[case::unsupported_version(&[9, 0], FormatError::UnsupportedFillValueVersion(9))]
fn unreadable_fill_write_times_are_rejected(#[case] bytes: &[u8], #[case] expected: FormatError) {
    assert_eq!(
        __private::fill_value_is_written(MessageType::FILL_VALUE, bytes).unwrap_err(),
        expected
    );
}

#[test]
fn from_message_result_returns_zero_for_absent_message() {
    let result: Result<Option<FillValueMessage>, FormatError> = Ok(None);
    let pattern = FillPattern::from_message_result(&result, convert::nz(4));
    assert_eq!(pattern, FillPattern::ZERO);
    assert_eq!(pattern.element().unwrap(), None);
}

#[rstest::rstest]
#[case::if_set_nonzero(FillTime::IfSet, Some(&[7, 0, 0, 0][..]), Some(&[7, 0, 0, 0][..]))]
#[case::alloc_nonzero(FillTime::Alloc, Some(&[7, 0, 0, 0][..]), Some(&[7, 0, 0, 0][..]))]
#[case::never_nonzero(FillTime::Never, Some(&[7, 0, 0, 0][..]), None)]
#[case::if_set_all_zero(FillTime::IfSet, Some(&[0, 0, 0, 0][..]), None)]
#[case::if_set_absent(FillTime::IfSet, None, None)]
#[case::if_set_mismatched_width(FillTime::IfSet, Some(&[7, 0][..]), None)]
fn from_message_result_interprets_parsed_message(
    #[case] fill_time: FillTime,
    #[case] value: Option<&[u8]>,
    #[case] expected: Option<&[u8]>,
) {
    let message = FillValueView::new(fill_time, value).to_owned();
    let result: Result<Option<FillValueMessage>, FormatError> = Ok(Some(message));
    let pattern = FillPattern::from_message_result(&result, convert::nz(4));
    assert_eq!(pattern.element().unwrap(), expected);
}

#[test]
fn from_message_result_returns_unknown_for_parse_error() {
    let result: Result<Option<FillValueMessage>, FormatError> =
        Err(FormatError::UnsupportedFillValueVersion(9));
    let pattern = FillPattern::from_message_result(&result, convert::nz(4));
    assert_eq!(pattern, FillPattern::UNKNOWN);
    assert_eq!(
        pattern.element().unwrap_err(),
        FormatError::UnreadableFillValue
    );
}

#[rstest::rstest]
#[case::if_set(FillTime::IfSet, Some(&[7, 0, 0, 0][..]))]
#[case::alloc(FillTime::Alloc, Some(&[7, 0, 0, 0][..]))]
#[case::never(FillTime::Never, None)]
fn for_fill_time_clears_defined_pattern_only_for_never(
    #[case] fill_time: FillTime,
    #[case] expected: Option<&[u8]>,
) {
    let pattern = FillPattern::from_value(Some(&[7, 0, 0, 0]), convert::nz(4));
    assert_eq!(
        pattern.for_fill_time(fill_time).element().unwrap(),
        expected
    );
}

#[rstest::rstest]
#[case::if_set(FillTime::IfSet, FillPattern::UNKNOWN)]
#[case::alloc(FillTime::Alloc, FillPattern::UNKNOWN)]
#[case::never(FillTime::Never, FillPattern::ZERO)]
fn for_fill_time_preserves_unknown_unless_never(
    #[case] fill_time: FillTime,
    #[case] expected: FillPattern<'static>,
) {
    assert_eq!(FillPattern::UNKNOWN.for_fill_time(fill_time), expected);
}

#[rstest::rstest]
#[case::never_with_value(FillTime::Never, Some(&[7, 0, 0, 0][..]), PaddingFill::Zero)]
#[case::if_set_all_zero(FillTime::IfSet, Some(&[0, 0, 0, 0][..]), PaddingFill::Zero)]
#[case::if_set_absent(FillTime::IfSet, None, PaddingFill::Zero)]
#[case::if_set_nonzero(FillTime::IfSet, Some(&[7, 0, 0, 0][..]), PaddingFill::Value(vec![7, 0, 0, 0]))]
#[case::alloc_nonzero(FillTime::Alloc, Some(&[7, 0, 0, 0][..]), PaddingFill::Value(vec![7, 0, 0, 0]))]
fn padding_fill_from_view_interprets_policy_and_value(
    #[case] fill_time: FillTime,
    #[case] value: Option<&[u8]>,
    #[case] expected: PaddingFill,
) {
    let view = FillValueView::new(fill_time, value);
    assert_eq!(PaddingFill::from_view(&view), expected);
}

#[test]
fn padding_fill_from_optional_message_handles_absent_valid_and_unreadable_inputs() {
    assert_eq!(PaddingFill::from_optional_message(None), PaddingFill::Zero);

    let defined = write::FillValue::new(FillTime::IfSet, Some(&[7, 0, 0, 0]))
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(
        PaddingFill::from_optional_message(Some((MessageType::FILL_VALUE, &defined))),
        PaddingFill::Value(vec![7, 0, 0, 0])
    );

    let legacy = [4u8, 0, 0, 0, 9, 0, 0, 0];
    assert_eq!(
        PaddingFill::from_optional_message(Some((MessageType::FILL_VALUE_OLD, &legacy))),
        PaddingFill::Value(vec![9, 0, 0, 0])
    );

    let unreadable = [9u8, V3_FLAGS_DEFAULT];
    assert_eq!(
        PaddingFill::from_optional_message(Some((MessageType::FILL_VALUE, &unreadable))),
        PaddingFill::Unknown
    );
}

#[test]
fn unknown_fill_pattern_rejects_element_apply_and_buffer() {
    assert_eq!(
        FillPattern::UNKNOWN.element().unwrap_err(),
        FormatError::UnreadableFillValue
    );
    assert_eq!(
        FillPattern::UNKNOWN.apply(&mut [0u8; 4]).unwrap_err(),
        FormatError::UnreadableFillValue
    );
    assert_eq!(
        FillPattern::UNKNOWN.buffer(4).unwrap_err(),
        FormatError::UnreadableFillValue
    );
}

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
