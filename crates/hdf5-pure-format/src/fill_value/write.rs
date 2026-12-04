//! Checked encoder for version 3 fill value messages.

use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::FillTime;

use super::message::{
    FILL_VALUE_LENGTH_SIZE, FillValueError, V3_FILL_TIME_MASK, V3_FILL_TIME_SHIFT, V3_FLAG_DEFINED,
    V3_FLAGS_DEFAULT, V3_HEADER_SIZE, V3_VALUE_OFFSET, VERSION_THREE,
};
use crate::bytes::UnexpectedEof;
use crate::codec::{Encode, Sealed};

/// A version 3 fill value message body with checked fields and an exact encoded length.
///
/// [`FillValue::new`] borrows the optional fill value bytes and sets late space allocation,
/// the selected [`FillTime`], and the defined flag when a value is present. Pass a value or
/// reference to [`HeaderMessage::new`][header] to compose a version 2 object header message of
/// type [`MessageType::FILL_VALUE`][msg_type].
///
/// The message is defined in "The Data Storage - Fill Value Message" of the [format
/// specification, version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_format::__private::FillValueError;
/// use hdf5_pure_format::__private::write;
/// use hdf5_pure_format::FillTime;
///
/// let value = (-7i32).to_le_bytes();
/// let body = write::FillValue::new(FillTime::IfSet, Some(&value))?;
/// assert_eq!(
///     body.to_bytes(),
///     [3, 0x2a, 4, 0, 0, 0, 0xf9, 0xff, 0xff, 0xff]
/// );
/// # Ok::<(), FillValueError>(())
/// ```
///
/// [header]: crate::object_header::v2::HeaderMessage::new
/// [msg_type]: crate::message_type::MessageType::FILL_VALUE
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fvmessage
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FillValue<'a> {
    flags: u8,
    value: Option<(&'a [u8], u32)>,
    encoded_len: usize,
}

impl<'a> FillValue<'a> {
    /// Prepares a version 3 fill value message body from `fill_time` and an optional value.
    ///
    /// Sets late space allocation in the flags byte. When `value` is `Some`, sets the defined
    /// flag and encodes the four-byte size field and payload bytes, even when the slice is empty.
    ///
    /// # Errors
    ///
    /// Returns [`FillValueError::TooLarge`] if `value` is longer than [`u32::MAX`] bytes.
    pub fn new(fill_time: FillTime, value: Option<&'a [u8]>) -> Result<Self, FillValueError> {
        let base_flags = (V3_FLAGS_DEFAULT & !(V3_FILL_TIME_MASK << V3_FILL_TIME_SHIFT))
            | (fill_time.to_u8() << V3_FILL_TIME_SHIFT);
        let (flags, value, encoded_len) = match value {
            None => (base_flags, None, V3_HEADER_SIZE),
            Some(bytes) => {
                let (field_len, encoded_len) = checked_defined_len(bytes.len())?;
                (
                    base_flags | V3_FLAG_DEFINED,
                    Some((bytes, field_len)),
                    encoded_len,
                )
            }
        };
        Ok(Self {
            flags,
            value,
            encoded_len,
        })
    }

    /// Writes the fill value message body to a newly allocated vector of
    /// [`encoded_len`](Encode::encoded_len) bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }
}

impl Encode for FillValue<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.encoded_len
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let expected = self.encoded_len;
        let available = output.len();
        let body = output
            .get_mut(..expected)
            .ok_or_else(|| UnexpectedEof::new(expected, available))?;
        let (header, rest) = body.split_at_mut(V3_HEADER_SIZE);
        header.copy_from_slice(&[VERSION_THREE, self.flags]);
        if let Some((bytes, length)) = self.value {
            let (size_field, payload) = rest.split_at_mut(usize::from(FILL_VALUE_LENGTH_SIZE));
            size_field.copy_from_slice(&length.to_le_bytes());
            payload.copy_from_slice(bytes);
        }
        Ok(expected)
    }
}

impl Sealed for FillValue<'_> {}

fn checked_defined_len(len: usize) -> Result<(u32, usize), FillValueError> {
    let field_len =
        u32::try_from(len).map_err(|_out_of_range| FillValueError::TooLarge { length: len })?;
    let encoded_len = V3_VALUE_OFFSET
        .checked_add(len)
        .ok_or(FillValueError::TooLarge { length: len })?;
    Ok((field_len, encoded_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn checked_defined_len_rejects_values_past_u32() {
        assert_eq!(
            checked_defined_len(u32::MAX as usize),
            Ok((u32::MAX, V3_VALUE_OFFSET + u32::MAX as usize))
        );

        let length = u32::MAX as usize + 1;
        assert_eq!(
            checked_defined_len(length),
            Err(FillValueError::TooLarge { length })
        );
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn checked_defined_len_rejects_encoded_len_overflow() {
        let max_len = usize::MAX - V3_VALUE_OFFSET;
        assert_eq!(
            checked_defined_len(max_len),
            Ok((max_len as u32, usize::MAX))
        );

        let length = max_len + 1;
        assert_eq!(
            checked_defined_len(length),
            Err(FillValueError::TooLarge { length })
        );
    }
}
