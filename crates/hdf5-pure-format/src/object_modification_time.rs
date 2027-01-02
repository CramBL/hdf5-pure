//! Codecs for the Object Modification Time (`0x0012`) and Object Modification Time (Old) (`0x000E`) messages.

use hdf5_pure_core::LegacyUtcTimestamp;

use crate::bytes::{ByteCursor, UnexpectedEof};
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::error::FormatError;

/// Wire representation of the version 1 Object Modification Time message (`0x0012`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ObjectModificationTimeMessage {
    seconds: u32,
}

impl ObjectModificationTimeMessage {
    /// Constructs a message storing `seconds` after the Unix epoch.
    #[must_use]
    pub const fn new(seconds: u32) -> Self {
        Self { seconds }
    }

    /// Returns the stored modification time in seconds after the Unix epoch.
    #[must_use]
    pub const fn seconds(self) -> u32 {
        self.seconds
    }
}

impl DecodePrefix<'_> for ObjectModificationTimeMessage {
    type Context = ();
    type Error = FormatError;

    /// Decodes an 8-byte version 1 Object Modification Time message from the start of `input`.
    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = ByteCursor::new(input);
        // `H5O__mtime_new_decode` in `src/H5Omtime.c` (HDF5 2.2.0) skips the three reserved bytes
        // without checking them.
        let [version, _, _, _, b0, b1, b2, b3] = cursor.array::<NEW_MESSAGE_LEN>()?;
        if version != NEW_VERSION {
            return Err(FormatError::InvalidObjectModificationTimeVersion(version));
        }
        Ok(Parsed::from_cursor(
            Self::new(u32::from_le_bytes([b0, b1, b2, b3])),
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for ObjectModificationTimeMessage {
    type Context = ();
    type Error = FormatError;

    /// Decodes an 8-byte version 1 Object Modification Time message occupying all of `frame`.
    fn decode_frame(frame: &[u8], (): ()) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, ())?)
    }
}

impl Encode for ObjectModificationTimeMessage {
    type Error = UnexpectedEof;

    /// Returns the encoded message length in bytes.
    fn encoded_len(&self) -> usize {
        NEW_MESSAGE_LEN
    }

    /// Writes the 8-byte version 1 Object Modification Time message into `output`.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let available = output.len();
        let record = output
            .first_chunk_mut::<NEW_MESSAGE_LEN>()
            .ok_or_else(|| UnexpectedEof::new(NEW_MESSAGE_LEN, available))?;
        let [b0, b1, b2, b3] = self.seconds.to_le_bytes();
        *record = [NEW_VERSION, 0, 0, 0, b0, b1, b2, b3];
        Ok(NEW_MESSAGE_LEN)
    }
}

impl Sealed for ObjectModificationTimeMessage {}

/// Wire representation of the legacy Object Modification Time (Old) message (`0x000E`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ObjectModificationTimeOldMessage {
    timestamp: LegacyUtcTimestamp,
}

impl ObjectModificationTimeOldMessage {
    /// Constructs a message storing `timestamp`.
    #[must_use]
    pub const fn new(timestamp: LegacyUtcTimestamp) -> Self {
        Self { timestamp }
    }

    /// Returns the stored UTC calendar timestamp.
    #[must_use]
    pub const fn timestamp(self) -> LegacyUtcTimestamp {
        self.timestamp
    }
}

impl DecodePrefix<'_> for ObjectModificationTimeOldMessage {
    type Context = ();
    type Error = FormatError;

    /// Decodes a 16-byte Object Modification Time (Old) message from the start of `input`.
    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = ByteCursor::new(input);
        // `H5O__mtime_decode` in `src/H5Omtime.c` (HDF5 2.2.0) ignores the two trailing reserved
        // bytes.
        let [
            y0,
            y1,
            y2,
            y3,
            m0,
            m1,
            d0,
            d1,
            h0,
            h1,
            min0,
            min1,
            s0,
            s1,
            _,
            _,
        ] = cursor.array::<OLD_MESSAGE_LEN>()?;
        let year = parse_four_digits(y0, y1, y2, y3)?;
        let month = parse_two_digits(m0, m1)?;
        let day = parse_two_digits(d0, d1)?;
        let hour = parse_two_digits(h0, h1)?;
        let minute = parse_two_digits(min0, min1)?;
        let second = parse_two_digits(s0, s1)?;
        let timestamp = LegacyUtcTimestamp::new(year, month, day, hour, minute, second)?;
        Ok(Parsed::from_cursor(Self::new(timestamp), &cursor))
    }
}

impl DecodeFrame<'_> for ObjectModificationTimeOldMessage {
    type Context = ();
    type Error = FormatError;

    /// Decodes a 16-byte Object Modification Time (Old) message occupying all of `frame`.
    fn decode_frame(frame: &[u8], (): ()) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, ())?)
    }
}

impl Encode for ObjectModificationTimeOldMessage {
    type Error = UnexpectedEof;

    /// Returns the encoded message length in bytes.
    fn encoded_len(&self) -> usize {
        OLD_MESSAGE_LEN
    }

    /// Writes the 16-byte Object Modification Time (Old) message into `output`.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let available = output.len();
        let record = output
            .first_chunk_mut::<OLD_MESSAGE_LEN>()
            .ok_or_else(|| UnexpectedEof::new(OLD_MESSAGE_LEN, available))?;
        let [y0, y1, y2, y3] = format_four_digits(self.timestamp.year());
        let [m0, m1] = format_two_digits(self.timestamp.month());
        let [d0, d1] = format_two_digits(self.timestamp.day());
        let [h0, h1] = format_two_digits(self.timestamp.hour());
        let [min0, min1] = format_two_digits(self.timestamp.minute());
        let [s0, s1] = format_two_digits(self.timestamp.second());
        *record = [
            y0, y1, y2, y3, m0, m1, d0, d1, h0, h1, min0, min1, s0, s1, 0, 0,
        ];
        Ok(OLD_MESSAGE_LEN)
    }
}

impl Sealed for ObjectModificationTimeOldMessage {}

fn parse_four_digits(thousands: u8, hundreds: u8, tens: u8, ones: u8) -> Result<u16, FormatError> {
    Ok(u16::from(parse_ascii_digit(thousands)?) * 1_000
        + u16::from(parse_ascii_digit(hundreds)?) * 100
        + u16::from(parse_ascii_digit(tens)?) * 10
        + u16::from(parse_ascii_digit(ones)?))
}

fn parse_two_digits(tens: u8, ones: u8) -> Result<u8, FormatError> {
    Ok(parse_ascii_digit(tens)? * 10 + parse_ascii_digit(ones)?)
}

fn parse_ascii_digit(byte: u8) -> Result<u8, FormatError> {
    if byte.is_ascii_digit() {
        Ok(byte - b'0')
    } else {
        Err(FormatError::InvalidLegacyModificationTime)
    }
}

fn format_two_digits(value: u8) -> [u8; 2] {
    [b'0' + value / 10, b'0' + value % 10]
}

fn format_four_digits(value: u16) -> [u8; 4] {
    [
        b'0' + (value / 1_000) as u8,
        b'0' + ((value / 100) % 10) as u8,
        b'0' + ((value / 10) % 10) as u8,
        b'0' + (value % 10) as u8,
    ]
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_mod`, version 4.0, defines version 1 with three
// reserved bytes and a 32-bit little-endian Unix timestamp.
const NEW_VERSION: u8 = 1;
const NEW_MESSAGE_LEN: usize = 8;

// Section `subsubsec_fmt4_dataobject_hdr_msg_omodified`, version 4.0, defines 14 ASCII UTC
// calendar digits followed by two reserved bytes.
const OLD_MESSAGE_LEN: usize = 16;

#[cfg(test)]
mod tests {
    use alloc::vec;

    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::epoch_zero(0, [1, 0, 0, 0, 0x00, 0x00, 0x00, 0x00])]
    #[case::distinct_bytes(0x1234_5678, [1, 0, 0, 0, 0x78, 0x56, 0x34, 0x12])]
    #[case::u32_max(u32::MAX, [1, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF])]
    fn new_message_encodes_and_decodes_exact_wire_bytes(
        #[case] seconds: u32,
        #[case] expected: [u8; 8],
    ) {
        let message = ObjectModificationTimeMessage::new(seconds);
        assert_eq!(message.seconds(), seconds);
        assert_eq!(message.encoded_len(), 8);
        assert_eq!(message.to_bytes().unwrap(), expected);

        let mut output = [0xA5; 11];
        assert_eq!(message.encode_into(&mut output).unwrap(), 8);
        assert_eq!(&output[..8], &expected);
        assert_eq!(&output[8..], &[0xA5; 3]);

        let decoded = ObjectModificationTimeMessage::decode_frame(&expected, ()).unwrap();
        assert_eq!(decoded, message);
    }

    #[test]
    fn new_message_tolerates_nonzero_reserved_bytes_on_read_and_zeroes_on_encode() {
        let raw = [1, 0xAA, 0x55, 0xFF, 0x78, 0x56, 0x34, 0x12];
        let parsed = ObjectModificationTimeMessage::decode_prefix(&raw, ()).unwrap();
        assert_eq!(parsed.consumed(), 8);
        assert_eq!(parsed.into_value().seconds(), 0x1234_5678);

        let decoded = ObjectModificationTimeMessage::decode_frame(&raw, ()).unwrap();
        assert_eq!(decoded.seconds(), 0x1234_5678);
        assert_eq!(
            decoded.to_bytes().unwrap(),
            [1, 0, 0, 0, 0x78, 0x56, 0x34, 0x12]
        );
    }

    #[test]
    fn new_message_ignores_trailing_bytes_in_decode_prefix_and_rejects_them_in_decode_frame() {
        let padded = [1, 0, 0, 0, 0x34, 0x12, 0x00, 0x00, 0xDE, 0xAD, 0xBE, 0xEF];
        let parsed = ObjectModificationTimeMessage::decode_prefix(&padded, ()).unwrap();
        assert_eq!(parsed.consumed(), 8);
        assert_eq!(parsed.into_value().seconds(), 0x0000_1234);

        assert_eq!(
            ObjectModificationTimeMessage::decode_frame(&padded, ()),
            Err(FormatError::TrailingMetadataBytes {
                consumed: 8,
                frame_len: 12,
            })
        );
    }

    #[rstest]
    #[case::version_zero(0)]
    #[case::version_two(2)]
    #[case::version_max(u8::MAX)]
    fn new_message_rejects_invalid_version(#[case] version: u8) {
        let raw = [version, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            ObjectModificationTimeMessage::decode_prefix(&raw, ()),
            Err(FormatError::InvalidObjectModificationTimeVersion(version))
        );
        assert_eq!(
            ObjectModificationTimeMessage::decode_frame(&raw, ()),
            Err(FormatError::InvalidObjectModificationTimeVersion(version))
        );
    }

    #[test]
    fn new_message_rejects_short_inputs_and_short_output_buffers() {
        let valid = [1, 0, 0, 0, 1, 2, 3, 4];
        for len in 0..8 {
            assert_eq!(
                ObjectModificationTimeMessage::decode_prefix(&valid[..len], ()),
                Err(FormatError::UnexpectedEof {
                    expected: 8,
                    available: len,
                })
            );
            assert_eq!(
                ObjectModificationTimeMessage::decode_frame(&valid[..len], ()),
                Err(FormatError::UnexpectedEof {
                    expected: 8,
                    available: len,
                })
            );

            let mut output = vec![0x5A; len];
            let err = ObjectModificationTimeMessage::new(42)
                .encode_into(&mut output)
                .unwrap_err();
            assert_eq!(
                FormatError::from(err),
                FormatError::UnexpectedEof {
                    expected: 8,
                    available: len,
                }
            );
            assert!(output.iter().all(|&byte| byte == 0x5A));
        }
    }

    #[rstest]
    #[case::year_zero(0, 1, 1, 0, 0, 0, *b"00000101000000\0\0")]
    #[case::unix_epoch(1970, 1, 1, 0, 0, 0, *b"19700101000000\0\0")]
    #[case::distinct_digits(1987, 6, 25, 14, 38, 59, *b"19870625143859\0\0")]
    #[case::leap_day(2024, 2, 29, 23, 59, 58, *b"20240229235958\0\0")]
    #[case::max_date(9999, 12, 31, 23, 59, 59, *b"99991231235959\0\0")]
    fn old_message_encodes_and_decodes_exact_wire_bytes(
        #[case] year: u16,
        #[case] month: u8,
        #[case] day: u8,
        #[case] hour: u8,
        #[case] minute: u8,
        #[case] second: u8,
        #[case] expected: [u8; 16],
    ) {
        let timestamp = LegacyUtcTimestamp::new(year, month, day, hour, minute, second).unwrap();
        let message = ObjectModificationTimeOldMessage::new(timestamp);
        assert_eq!(message.timestamp(), timestamp);
        assert_eq!(message.encoded_len(), 16);
        assert_eq!(message.to_bytes().unwrap(), expected);

        let mut output = [0xA5; 19];
        assert_eq!(message.encode_into(&mut output).unwrap(), 16);
        assert_eq!(&output[..16], &expected);
        assert_eq!(&output[16..], &[0xA5; 3]);

        let decoded = ObjectModificationTimeOldMessage::decode_frame(&expected, ()).unwrap();
        assert_eq!(decoded, message);
    }

    #[test]
    fn old_message_tolerates_nonzero_reserved_bytes_on_read_and_zeroes_on_encode() {
        let raw = *b"20240229123456\xAB\xCD";
        let expected = LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap();

        let parsed = ObjectModificationTimeOldMessage::decode_prefix(&raw, ()).unwrap();
        assert_eq!(parsed.consumed(), 16);
        assert_eq!(parsed.into_value().timestamp(), expected);

        let decoded = ObjectModificationTimeOldMessage::decode_frame(&raw, ()).unwrap();
        assert_eq!(decoded.timestamp(), expected);
        assert_eq!(decoded.to_bytes().unwrap(), *b"20240229123456\0\0");
    }

    #[test]
    fn old_message_ignores_trailing_bytes_in_decode_prefix_and_rejects_them_in_decode_frame() {
        let padded = *b"19980515102030\0\0\xDE\xAD\xBE\xEF";
        let expected = LegacyUtcTimestamp::new(1998, 5, 15, 10, 20, 30).unwrap();

        let parsed = ObjectModificationTimeOldMessage::decode_prefix(&padded, ()).unwrap();
        assert_eq!(parsed.consumed(), 16);
        assert_eq!(parsed.into_value().timestamp(), expected);

        assert_eq!(
            ObjectModificationTimeOldMessage::decode_frame(&padded, ()),
            Err(FormatError::TrailingMetadataBytes {
                consumed: 16,
                frame_len: 20,
            })
        );
    }

    #[test]
    fn old_message_rejects_non_digit_bytes_at_every_digit_position() {
        for pos in 0..14 {
            for bad_byte in [b'/', b':', b' ', 0x00, 0xFF] {
                let mut raw = *b"20240229123456\0\0";
                raw[pos] = bad_byte;
                assert_eq!(
                    ObjectModificationTimeOldMessage::decode_prefix(&raw, ()),
                    Err(FormatError::InvalidLegacyModificationTime),
                    "position {pos}, byte {bad_byte:#04x}"
                );
                assert_eq!(
                    ObjectModificationTimeOldMessage::decode_frame(&raw, ()),
                    Err(FormatError::InvalidLegacyModificationTime),
                    "position {pos}, byte {bad_byte:#04x}"
                );
            }
        }
    }

    #[rstest]
    #[case::non_leap_feb_29(*b"20230229000000\0\0")]
    #[case::century_non_leap_feb_29(*b"19000229000000\0\0")]
    #[case::month_zero(*b"20240001000000\0\0")]
    #[case::month_thirteen(*b"20241301000000\0\0")]
    #[case::day_zero(*b"20240100000000\0\0")]
    #[case::day_thirty_two(*b"20240132000000\0\0")]
    #[case::hour_twenty_four(*b"20240101240000\0\0")]
    #[case::minute_sixty(*b"20240101006000\0\0")]
    #[case::second_sixty(*b"20240101000060\0\0")]
    fn old_message_rejects_invalid_calendar_digits(#[case] raw: [u8; 16]) {
        assert_eq!(
            ObjectModificationTimeOldMessage::decode_prefix(&raw, ()),
            Err(FormatError::InvalidLegacyModificationTime)
        );
        assert_eq!(
            ObjectModificationTimeOldMessage::decode_frame(&raw, ()),
            Err(FormatError::InvalidLegacyModificationTime)
        );
    }

    #[test]
    fn old_message_rejects_short_inputs_and_short_output_buffers() {
        let valid = *b"20240229123456\0\0";
        let message = ObjectModificationTimeOldMessage::new(
            LegacyUtcTimestamp::new(2024, 2, 29, 12, 34, 56).unwrap(),
        );
        for len in 0..16 {
            assert_eq!(
                ObjectModificationTimeOldMessage::decode_prefix(&valid[..len], ()),
                Err(FormatError::UnexpectedEof {
                    expected: 16,
                    available: len,
                })
            );
            assert_eq!(
                ObjectModificationTimeOldMessage::decode_frame(&valid[..len], ()),
                Err(FormatError::UnexpectedEof {
                    expected: 16,
                    available: len,
                })
            );

            let mut output = vec![0x5A; len];
            let err = message.encode_into(&mut output).unwrap_err();
            assert_eq!(
                FormatError::from(err),
                FormatError::UnexpectedEof {
                    expected: 16,
                    available: len,
                }
            );
            assert!(output.iter().all(|&byte| byte == 0x5A));
        }
    }
}
