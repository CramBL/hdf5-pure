use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use hdf5_pure_core::FillTime;

use super::write;
use crate::bytes::ByteCursor;
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode as _, Parsed, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::message_type::MessageType;

/// An error writing a version 3 fill value message.
///
/// [`Error::source`] returns `None`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FillValueError {
    /// The fill value length exceeds the maximum of its four-byte length field.
    TooLarge {
        /// The byte length that exceeds the format limit.
        length: usize,
    },
}

impl fmt::Display for FillValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { length } => write!(
                f,
                "fill value length {length} does not fit a {FILL_VALUE_LENGTH_SIZE}-byte length field"
            ),
        }
    }
}

impl Error for FillValueError {}

impl From<FillValueError> for FormatError {
    /// Converts the error to [`FormatError::LengthTooLarge`], preserving the length in bytes.
    fn from(error: FillValueError) -> Self {
        match error {
            FillValueError::TooLarge { length } => Self::LengthTooLarge {
                length: length.to_u64(),
                length_size: FILL_VALUE_LENGTH_SIZE,
            },
        }
    }
}

/// A borrowed view of a parsed fill value message.
///
/// The message is defined in "The Data Storage - Fill Value Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FillValueView<'a> {
    fill_time: FillTime,
    value: Option<&'a [u8]>,
}

impl<'a> FillValueView<'a> {
    /// Creates a fill value view from a fill time policy and an optional borrowed value.
    pub const fn new(fill_time: FillTime, value: Option<&'a [u8]>) -> Self {
        Self { fill_time, value }
    }

    /// Returns the fill time policy stored in the message.
    pub const fn fill_time(&self) -> FillTime {
        self.fill_time
    }

    /// Returns the borrowed fill value bytes, or `None` if no fill value is defined.
    pub const fn value(&self) -> Option<&'a [u8]> {
        self.value
    }

    /// Copies this view into an owned [`FillValueMessage`].
    pub fn to_owned(&self) -> FillValueMessage {
        FillValueMessage {
            fill_time: self.fill_time,
            value: self.value.map(Vec::from),
        }
    }

    /// Serializes this view as a version 3 fill value message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if the fill value length exceeds [`u32::MAX`],
    /// or [`FormatError::AllocationFailed`] if reserving the output buffer fails.
    pub fn serialize(&self) -> Result<Vec<u8>, FormatError> {
        write::FillValue::new(self.fill_time, self.value)?.to_bytes()
    }

    fn read_old(cursor: &mut ByteCursor<'a>) -> Result<Self, FormatError> {
        let size = cursor.u32()?.to_usize()?;
        let bytes = cursor.take(size)?;
        let value = (!bytes.is_empty()).then_some(bytes);
        Ok(Self {
            fill_time: FillTime::IfSet,
            value,
        })
    }

    fn read_versioned(cursor: &mut ByteCursor<'a>) -> Result<Self, FormatError> {
        match cursor.u8()? {
            VERSION_ONE => Self::read_v1(cursor),
            VERSION_TWO => Self::read_v2(cursor),
            VERSION_THREE => Self::read_v3(cursor),
            other => Err(FormatError::UnsupportedFillValueVersion(other)),
        }
    }

    fn read_v1(cursor: &mut ByteCursor<'a>) -> Result<Self, FormatError> {
        let &[space_alloc_time, fill_time, defined, length @ ..] =
            cursor.take_array::<V1_PREFIX_TAIL_LEN>()?;
        if space_alloc_time > SPACE_ALLOC_TIME_MAX {
            return Err(FormatError::InvalidSpaceAllocationTime(space_alloc_time));
        }
        let fill_time = fill_time_from_u8(fill_time)?;
        if defined > FILL_DEFINED_MAX {
            return Err(FormatError::InvalidFillValueDefined(defined));
        }
        let bytes = cursor.take(u32::from_le_bytes(length).to_usize()?)?;
        let value = (defined != 0 && !bytes.is_empty()).then_some(bytes);
        Ok(Self { fill_time, value })
    }

    fn read_v2(cursor: &mut ByteCursor<'a>) -> Result<Self, FormatError> {
        let &[space_alloc_time, fill_time, defined] = cursor.take_array::<V2_PREFIX_TAIL_LEN>()?;
        if space_alloc_time > SPACE_ALLOC_TIME_MAX {
            return Err(FormatError::InvalidSpaceAllocationTime(space_alloc_time));
        }
        let fill_time = fill_time_from_u8(fill_time)?;
        if defined > FILL_DEFINED_MAX {
            return Err(FormatError::InvalidFillValueDefined(defined));
        }
        if defined == 0 {
            return Ok(Self {
                fill_time,
                value: None,
            });
        }
        let size = cursor.u32()?.to_usize()?;
        let bytes = cursor.take(size)?;
        let value = (!bytes.is_empty()).then_some(bytes);
        Ok(Self { fill_time, value })
    }

    fn read_v3(cursor: &mut ByteCursor<'a>) -> Result<Self, FormatError> {
        let flags = cursor.u8()?;
        if flags & V3_FLAGS_RESERVED != 0 {
            return Err(FormatError::InvalidFillValueFlags(flags));
        }
        if (flags & V3_FLAG_UNDEFINED != 0) && (flags & V3_FLAG_DEFINED != 0) {
            return Err(FormatError::InvalidFillValueFlags(flags));
        }
        let fill_time_code = (flags >> V3_FILL_TIME_SHIFT) & V3_FILL_TIME_MASK;
        let fill_time = fill_time_from_u8(fill_time_code)?;

        if flags & V3_FLAG_DEFINED == 0 {
            return Ok(Self {
                fill_time,
                value: None,
            });
        }
        let size = cursor.u32()?.to_usize()?;
        let bytes = cursor.take(size)?;
        let value = (!bytes.is_empty()).then_some(bytes);
        Ok(Self { fill_time, value })
    }
}

impl<'a> DecodePrefix<'a> for FillValueView<'a> {
    type Context = MessageType;
    type Error = FormatError;

    /// Decodes a fill value message at the start of `input` according to `context`.
    ///
    /// For version 1, reads the eight-byte prefix before interpreting the allocation time,
    /// fill time, or defined indicator.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFillValueMessageType`] if `context` is not a fill value
    /// message type, [`FormatError::UnexpectedEof`] if `input` is truncated, or another
    /// [`FormatError`] if the message contents are malformed.
    fn decode_prefix(input: &'a [u8], context: MessageType) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let view = match context {
            MessageType::FILL_VALUE_OLD => Self::read_old(&mut cursor)?,
            MessageType::FILL_VALUE => Self::read_versioned(&mut cursor)?,
            other => return Err(FormatError::InvalidFillValueMessageType(other.to_u16())),
        };
        Ok(Parsed::from_cursor(view, &cursor))
    }
}

impl<'a> DecodeFrame<'a> for FillValueView<'a> {
    type Context = MessageType;
    type Error = FormatError;

    /// Decodes a fill value message that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::decode_prefix`], and returns
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the message.
    fn decode_frame(frame: &'a [u8], context: MessageType) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(frame, context)?)
    }
}

impl Sealed for FillValueView<'_> {}

/// An owned fill value message.
///
/// The message is defined in "The Data Storage - Fill Value Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FillValueMessage {
    fill_time: FillTime,
    value: Option<Vec<u8>>,
}

impl FillValueMessage {
    /// Creates an owned fill value message from a fill time policy and an optional value.
    pub const fn new(fill_time: FillTime, value: Option<Vec<u8>>) -> Self {
        Self { fill_time, value }
    }

    /// Returns the fill time policy stored in the message.
    pub const fn fill_time(&self) -> FillTime {
        self.fill_time
    }

    /// Returns the fill value bytes, or `None` if no fill value is defined.
    #[inline]
    pub fn value(&self) -> Option<&[u8]> {
        self.value.as_deref()
    }

    /// Consumes the message and returns the fill value bytes, or `None` if no
    /// fill value is defined.
    pub fn into_value(self) -> Option<Vec<u8>> {
        self.value
    }

    /// Returns a borrowed view of this message.
    pub fn as_view(&self) -> FillValueView<'_> {
        FillValueView {
            fill_time: self.fill_time,
            value: self.value.as_deref(),
        }
    }

    /// Serializes this message as a version 3 fill value message.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if the fill value length exceeds [`u32::MAX`],
    /// or [`FormatError::AllocationFailed`] if reserving the output buffer fails.
    pub fn serialize(&self) -> Result<Vec<u8>, FormatError> {
        write::FillValue::new(self.fill_time, self.value.as_deref())?.to_bytes()
    }
}

/// Returns `true` if the fill value message specifies that the fill value is written to storage.
///
/// # Errors
///
/// Returns [`FormatError::InvalidFillValueMessageType`] if `msg_type` is not a fill value
/// message type, [`FormatError::UnexpectedEof`] if `data` is truncated, or another
/// [`FormatError`] if the message contents are malformed.
pub fn fill_value_is_written(msg_type: MessageType, data: &[u8]) -> Result<bool, FormatError> {
    let view = FillValueView::decode_prefix(data, msg_type)?.into_value();
    Ok(view.fill_time() != FillTime::Never)
}

pub(super) const fn fill_time_to_u8(fill_time: FillTime) -> u8 {
    match fill_time {
        FillTime::Alloc => FILL_TIME_ALLOC,
        FillTime::Never => FILL_TIME_NEVER,
        FillTime::IfSet => FILL_TIME_IF_SET,
    }
}

fn fill_time_from_u8(value: u8) -> Result<FillTime, FormatError> {
    match value {
        FILL_TIME_ALLOC => Ok(FillTime::Alloc),
        FILL_TIME_NEVER => Ok(FillTime::Never),
        FILL_TIME_IF_SET => Ok(FillTime::IfSet),
        other => Err(FormatError::InvalidFillTime(other)),
    }
}

/// The default flags byte for a version 3 fill value message with late allocation and write time if set.
pub const V3_FLAGS_DEFAULT: u8 = 0x0a;

// "The Data Storage - Fill Value Message" of the format specification, version 4.0, defines the fill value write time codes.
const FILL_TIME_ALLOC: u8 = 0;
const FILL_TIME_NEVER: u8 = 1;
const FILL_TIME_IF_SET: u8 = 2;

// "The Data Storage - Fill Value Message" of the format specification, version 4.0, defines the fill-value versions and value offsets.
const VERSION_ONE: u8 = 1;
const VERSION_TWO: u8 = 2;
pub(super) const VERSION_THREE: u8 = 3;
const V1_V2_VALUE_OFFSET: usize = 8;
const V1_PREFIX_TAIL_LEN: usize = V1_V2_VALUE_OFFSET - 1;
const V2_PREFIX_TAIL_LEN: usize = 3;
pub(super) const V3_HEADER_SIZE: usize = 2;
pub(super) const V3_VALUE_OFFSET: usize = 6;

// "The Data Storage - Fill Value Message" in the format specification, version 4.0,
// defines a four-byte size field in message version 3.
pub(super) const FILL_VALUE_LENGTH_SIZE: u8 = 4;

const V3_FLAG_UNDEFINED: u8 = 0x10;
pub(super) const V3_FLAG_DEFINED: u8 = 0x20;
const V3_FLAGS_RESERVED: u8 = 0xc0;
pub(super) const V3_FILL_TIME_MASK: u8 = 0x03;
pub(super) const V3_FILL_TIME_SHIFT: u8 = 2;

const SPACE_ALLOC_TIME_MAX: u8 = 3;
const FILL_DEFINED_MAX: u8 = 1;

#[cfg(test)]
mod tests {
    use alloc::vec;

    use rstest::rstest;
    use test_util::conformance::FrameSpec;

    use super::*;

    #[rstest]
    #[case::on_allocation(0, FillTime::Alloc)]
    #[case::never(1, FillTime::Never)]
    #[case::if_set(2, FillTime::IfSet)]
    fn wire_fill_time_roundtrips_defined_codes(#[case] raw: u8, #[case] expected: FillTime) {
        assert_eq!(fill_time_from_u8(raw), Ok(expected));
        assert_eq!(fill_time_to_u8(expected), raw);
    }

    #[rstest]
    #[case::first_unsupported_value(3)]
    #[case::value_four(4)]
    #[case::maximum_byte(255)]
    fn wire_fill_time_rejects_undefined_codes(#[case] raw: u8) {
        assert_eq!(
            fill_time_from_u8(raw),
            Err(FormatError::InvalidFillTime(raw))
        );
    }

    #[test]
    fn default_message_is_unchanged() {
        assert_eq!(
            write::FillValue::new(FillTime::IfSet, None)
                .unwrap()
                .to_bytes()
                .unwrap(),
            vec![3, 0x0a]
        );
    }

    #[test]
    fn defined_message_matches_reference_library_bytes() {
        let msg = write::FillValue::new(FillTime::IfSet, Some(&(-7i32).to_le_bytes()))
            .unwrap()
            .to_bytes()
            .unwrap();
        assert_eq!(msg, vec![3, 0x2a, 4, 0, 0, 0, 0xf9, 0xff, 0xff, 0xff]);
    }

    #[rstest]
    #[case::alloc_absent(FillTime::Alloc, None, vec![3, 0x02])]
    #[case::alloc_defined(FillTime::Alloc, Some(&[1u8, 2, 3, 4][..]), vec![3, 0x22, 4, 0, 0, 0, 1, 2, 3, 4])]
    #[case::never_absent(FillTime::Never, None, vec![3, 0x06])]
    #[case::never_defined(FillTime::Never, Some(&[1u8, 2, 3, 4][..]), vec![3, 0x26, 4, 0, 0, 0, 1, 2, 3, 4])]
    #[case::if_set_absent(FillTime::IfSet, None, vec![3, 0x0a])]
    #[case::if_set_defined(FillTime::IfSet, Some(&[1u8, 2, 3, 4][..]), vec![3, 0x2a, 4, 0, 0, 0, 1, 2, 3, 4])]
    fn canonical_v3_serialization(
        #[case] fill_time: FillTime,
        #[case] fill: Option<&[u8]>,
        #[case] expected: Vec<u8>,
    ) {
        let msg = write::FillValue::new(fill_time, fill)
            .unwrap()
            .to_bytes()
            .unwrap();
        assert_eq!(msg, expected);

        let view = FillValueView::decode_frame(&msg, MessageType::FILL_VALUE).unwrap();
        assert_eq!(view.fill_time(), fill_time);
        assert_eq!(view.value(), fill);

        let owned = view.to_owned();
        assert_eq!(owned.fill_time(), fill_time);
        assert_eq!(owned.value(), fill);
        assert_eq!(owned.serialize().unwrap(), expected);
        assert_eq!(view.serialize().unwrap(), expected);
    }

    #[test]
    fn default_fill_value_message_matches_unspecified_library_default() {
        let msg = FillValueMessage::default();
        assert_eq!(msg.fill_time(), FillTime::IfSet);
        assert_eq!(msg.value(), None);
        assert_eq!(msg.serialize().unwrap(), vec![3, 0x0a]);
    }

    #[rstest]
    #[case::version_one(
        MessageType::FILL_VALUE,
        &[1u8, 2, 1, 1, 4, 0, 0, 0, 42, 0, 0, 0],
        FillTime::Never,
        Some(&[42u8, 0, 0, 0][..])
    )]
    #[case::version_two(
        MessageType::FILL_VALUE,
        &[2u8, 2, 1, 1, 4, 0, 0, 0, 42, 0, 0, 0],
        FillTime::Never,
        Some(&[42u8, 0, 0, 0][..])
    )]
    #[case::version_three(
        MessageType::FILL_VALUE,
        &[3u8, 0x26, 4, 0, 0, 0, 42, 0, 0, 0],
        FillTime::Never,
        Some(&[42u8, 0, 0, 0][..])
    )]
    fn defined_fill_value_and_never_policy_coexist(
        #[case] msg_type: MessageType,
        #[case] bytes: &[u8],
        #[case] expected_time: FillTime,
        #[case] expected_value: Option<&[u8]>,
    ) {
        let view = FillValueView::decode_frame(bytes, msg_type).unwrap();
        assert_eq!(view.fill_time(), expected_time);
        assert_eq!(view.value(), expected_value);
        assert!(!fill_value_is_written(msg_type, bytes).unwrap());
    }

    #[rstest]
    #[case::v1_defined(
        MessageType::FILL_VALUE,
        &[1u8, 2, 2, 1, 2, 0, 0, 0, 0xed, 0xfe],
        FillTime::IfSet,
        Some(&[0xed, 0xfe][..])
    )]
    #[case::v1_undefined_trailing_bytes(
        MessageType::FILL_VALUE,
        &[1u8, 2, 2, 0, 4, 0, 0, 0, 1, 2, 3, 4],
        FillTime::IfSet,
        None
    )]
    #[case::v1_zero_length(
        MessageType::FILL_VALUE,
        &[1u8, 2, 2, 1, 0, 0, 0, 0],
        FillTime::IfSet,
        None
    )]
    #[case::v2_defined(
        MessageType::FILL_VALUE,
        &[2u8, 2, 2, 1, 4, 0, 0, 0, 0xf9, 0xff, 0xff, 0xff],
        FillTime::IfSet,
        Some(&[0xf9, 0xff, 0xff, 0xff][..])
    )]
    #[case::v2_undefined(
        MessageType::FILL_VALUE,
        &[2u8, 2, 2, 0],
        FillTime::IfSet,
        None
    )]
    #[case::v2_zero_length(
        MessageType::FILL_VALUE,
        &[2u8, 2, 2, 1, 0, 0, 0, 0],
        FillTime::IfSet,
        None
    )]
    #[case::v3_default(
        MessageType::FILL_VALUE,
        &[3u8, 0x0a],
        FillTime::IfSet,
        None
    )]
    #[case::v3_undefined(
        MessageType::FILL_VALUE,
        &[3u8, 0x1a],
        FillTime::IfSet,
        None
    )]
    #[case::v3_defined(
        MessageType::FILL_VALUE,
        &[3u8, 0x2a, 4, 0, 0, 0, 5, 6, 7, 8],
        FillTime::IfSet,
        Some(&[5, 6, 7, 8][..])
    )]
    #[case::v3_zero_length(
        MessageType::FILL_VALUE,
        &[3u8, 0x2a, 0, 0, 0, 0],
        FillTime::IfSet,
        None
    )]
    #[case::legacy_defined(
        MessageType::FILL_VALUE_OLD,
        &[4u8, 0, 0, 0, 10, 20, 30, 40],
        FillTime::IfSet,
        Some(&[10, 20, 30, 40][..])
    )]
    #[case::legacy_zero_length(
        MessageType::FILL_VALUE_OLD,
        &[0u8, 0, 0, 0],
        FillTime::IfSet,
        None
    )]
    fn parses_valid_producer_encodings(
        #[case] msg_type: MessageType,
        #[case] bytes: &[u8],
        #[case] expected_time: FillTime,
        #[case] expected_value: Option<&[u8]>,
    ) {
        let view = FillValueView::decode_frame(bytes, msg_type).unwrap();
        assert_eq!(view.fill_time(), expected_time);
        assert_eq!(view.value(), expected_value);
        assert!(fill_value_is_written(msg_type, bytes).unwrap());
    }

    #[rstest]
    #[case::reserved_bit_6(&[3u8, 0x4a], FormatError::InvalidFillValueFlags(0x4a))]
    #[case::reserved_bit_7(&[3u8, 0x8a], FormatError::InvalidFillValueFlags(0x8a))]
    #[case::both_reserved_bits(&[3u8, 0xca], FormatError::InvalidFillValueFlags(0xca))]
    #[case::conflicting_value_flags(&[3u8, 0x3a], FormatError::InvalidFillValueFlags(0x3a))]
    fn v3_rejects_invalid_flags(#[case] bytes: &[u8], #[case] expected: FormatError) {
        let err = FillValueView::decode_frame(bytes, MessageType::FILL_VALUE).unwrap_err();
        assert_eq!(err, expected);
    }

    #[test]
    fn v3_rejects_invalid_fill_time() {
        let bytes = [3u8, 0x0e];
        let err = FillValueView::decode_frame(&bytes, MessageType::FILL_VALUE).unwrap_err();
        assert_eq!(err, FormatError::InvalidFillTime(3));
    }

    #[rstest]
    #[case::v1_time_four(&[1u8, 4, 2, 0, 0, 0, 0, 0], FormatError::InvalidSpaceAllocationTime(4))]
    #[case::v2_time_five(&[2u8, 5, 2, 0], FormatError::InvalidSpaceAllocationTime(5))]
    fn rejects_invalid_space_allocation_time(#[case] bytes: &[u8], #[case] expected: FormatError) {
        let err = FillValueView::decode_frame(bytes, MessageType::FILL_VALUE).unwrap_err();
        assert_eq!(err, expected);
    }

    #[rstest]
    #[case::v1_time_three(&[1u8, 2, 3, 0, 0, 0, 0, 0], FormatError::InvalidFillTime(3))]
    #[case::v2_time_nine(&[2u8, 2, 9, 0], FormatError::InvalidFillTime(9))]
    fn rejects_invalid_fill_time(#[case] bytes: &[u8], #[case] expected: FormatError) {
        let err = FillValueView::decode_frame(bytes, MessageType::FILL_VALUE).unwrap_err();
        assert_eq!(err, expected);
    }

    #[rstest]
    #[case::v1_indicator_two(&[1u8, 2, 2, 2, 0, 0, 0, 0], FormatError::InvalidFillValueDefined(2))]
    #[case::v2_indicator_maximum(&[2u8, 2, 2, 255], FormatError::InvalidFillValueDefined(255))]
    fn rejects_invalid_defined_indicator(#[case] bytes: &[u8], #[case] expected: FormatError) {
        let err = FillValueView::decode_frame(bytes, MessageType::FILL_VALUE).unwrap_err();
        assert_eq!(err, expected);
    }

    #[test]
    fn decode_frame_rejects_invalid_message_type() {
        let err =
            FillValueView::decode_frame(&[0u8; 8], MessageType::from_u16(0x0001)).unwrap_err();
        assert_eq!(err, FormatError::InvalidFillValueMessageType(0x0001));
    }

    #[test]
    fn rejects_unsupported_version() {
        let valid = [3u8, 0x0a];
        FrameSpec::new(&valid).check_bad_versions(0, [0, 4, 255], |version, mutated| {
            let expected = FormatError::UnsupportedFillValueVersion(version);
            assert_eq!(
                FillValueView::decode_prefix(mutated, MessageType::FILL_VALUE).unwrap_err(),
                expected
            );
            assert_eq!(
                FillValueView::decode_frame(mutated, MessageType::FILL_VALUE).unwrap_err(),
                expected
            );
            assert_eq!(
                fill_value_is_written(MessageType::FILL_VALUE, mutated).unwrap_err(),
                expected
            );
        });
    }

    #[rstest]
    #[case::v1_defined(
        MessageType::FILL_VALUE,
        &[1u8, 2, 2, 1, 4, 0, 0, 0, 1, 2, 3, 4],
        &[1, 8, 12]
    )]
    #[case::v1_undefined(
        MessageType::FILL_VALUE,
        &[1u8, 2, 2, 0, 4, 0, 0, 0, 1, 2, 3, 4],
        &[1, 8, 12]
    )]
    #[case::v2_defined(
        MessageType::FILL_VALUE,
        &[2u8, 2, 2, 1, 4, 0, 0, 0, 1, 2, 3, 4],
        &[1, 4, 8, 12]
    )]
    #[case::v3_defined(
        MessageType::FILL_VALUE,
        &[3u8, 0x2a, 4, 0, 0, 0, 1, 2, 3, 4],
        &[1, 2, 6, 10]
    )]
    #[case::legacy_defined(
        MessageType::FILL_VALUE_OLD,
        &[4u8, 0, 0, 0, 1, 2, 3, 4],
        &[4, 8]
    )]
    fn rejects_truncated_bytes(
        #[case] msg_type: MessageType,
        #[case] bytes: &[u8],
        #[case] boundaries: &[usize],
    ) {
        let frame = FrameSpec::new(bytes);
        let expected_for = |available: usize| {
            let expected = boundaries
                .iter()
                .copied()
                .find(|&end| available < end)
                .unwrap();
            FormatError::UnexpectedEof {
                expected,
                available,
            }
        };
        frame.check_truncated_prefixes(
            |prefix| FillValueView::decode_prefix(prefix, msg_type),
            |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
        );
        frame.check_truncated_prefixes(
            |prefix| FillValueView::decode_frame(prefix, msg_type),
            |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
        );
        frame.check_truncated_prefixes(
            |prefix| fill_value_is_written(msg_type, prefix),
            |available, err| assert_eq!(err, expected_for(available), "prefix length {available}"),
        );
    }

    #[rstest]
    #[case::invalid_allocation_time(
        &[1u8, 4, 2, 1, 0, 0, 0, 0],
        FormatError::InvalidSpaceAllocationTime(4)
    )]
    #[case::invalid_fill_time(
        &[1u8, 2, 3, 1, 4, 0, 0, 0],
        FormatError::InvalidFillTime(3)
    )]
    #[case::invalid_defined_indicator(
        &[1u8, 2, 2, 2, 4, 0, 0, 0],
        FormatError::InvalidFillValueDefined(2)
    )]
    fn version_one_reads_full_prefix_before_checking_header_fields(
        #[case] bytes: &[u8],
        #[case] full_error: FormatError,
    ) {
        let frame = FrameSpec::new(bytes);
        frame.check_truncated_prefixes_in(
            1..V1_V2_VALUE_OFFSET,
            |prefix| FillValueView::decode_prefix(prefix, MessageType::FILL_VALUE),
            |available, err| {
                assert_eq!(
                    err,
                    FormatError::UnexpectedEof {
                        expected: V1_V2_VALUE_OFFSET,
                        available,
                    },
                    "prefix length {available}"
                );
            },
        );
        frame.check_truncated_prefixes_in(
            1..V1_V2_VALUE_OFFSET,
            |prefix| FillValueView::decode_frame(prefix, MessageType::FILL_VALUE),
            |available, err| {
                assert_eq!(
                    err,
                    FormatError::UnexpectedEof {
                        expected: V1_V2_VALUE_OFFSET,
                        available,
                    },
                    "prefix length {available}"
                );
            },
        );
        frame.check_truncated_prefixes_in(
            1..V1_V2_VALUE_OFFSET,
            |prefix| fill_value_is_written(MessageType::FILL_VALUE, prefix),
            |available, err| {
                assert_eq!(
                    err,
                    FormatError::UnexpectedEof {
                        expected: V1_V2_VALUE_OFFSET,
                        available,
                    },
                    "prefix length {available}"
                );
            },
        );
        assert_eq!(
            FillValueView::decode_prefix(bytes, MessageType::FILL_VALUE).unwrap_err(),
            full_error
        );
        assert_eq!(
            FillValueView::decode_frame(bytes, MessageType::FILL_VALUE).unwrap_err(),
            full_error
        );
        assert_eq!(
            fill_value_is_written(MessageType::FILL_VALUE, bytes).unwrap_err(),
            full_error
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn converting_a_fill_value_length_error_reports_length_and_field_width() {
        let length = 0x1_0000_0000;
        let error = FillValueError::TooLarge { length };

        assert_eq!(
            error.to_string(),
            "fill value length 4294967296 does not fit a 4-byte length field"
        );
        assert!(Error::source(&error).is_none());
        let converted = FormatError::from(error);
        assert_eq!(
            converted,
            FormatError::LengthTooLarge {
                length: 0x1_0000_0000,
                length_size: FILL_VALUE_LENGTH_SIZE,
            }
        );
        assert!(Error::source(&converted).is_none());
    }
}
