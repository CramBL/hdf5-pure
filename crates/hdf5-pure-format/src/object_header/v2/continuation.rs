use crate::address::RelativeAddress;
use crate::bytes::ByteCursor;
use crate::codec::{DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::object_header::{BorrowedBody, TypedBody};
use crate::width::FormatWidths;

/// The stored address and byte length of an object header continuation block.
///
/// The fields are defined in "The Object Header Continuation Message" of the [format
/// specification, version 4.0][spec]. The continuation address is defined at the file’s offset width.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_continuation
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectHeaderContinuation {
    /// The address of the continuation block.
    address: RelativeAddress,
    /// The length of the continuation block in bytes.
    length: u64,
}

impl ObjectHeaderContinuation {
    /// Decodes the continuation address and length from the start of `body`.
    ///
    /// `widths` are the offset and length widths from the superblock, and the value occupies their
    /// sum. Decoding a record body retains the bytes after the length field as the tail of the
    /// [`TypedBody`]. Decoding a standalone object requires the value to end at the last byte.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `body` is shorter than the sum of the widths,
    /// [`FormatError::UndefinedContinuationAddress`] if the address is undefined at the offset
    /// width, and [`FormatError::TrailingMetadataBytes`] if bytes follow the length field in a
    /// [`BodyOrigin::ExactObject`] body.
    ///
    /// # Examples
    ///
    /// Decodes the body of a version 2 message record, a two-byte address and a four-byte length
    /// followed by two bytes of its allocation:
    ///
    /// ```
    /// use hdf5_pure_format::__private::{
    ///     FormatWidths, MessageRecordLayout, ObjectHeaderContinuation,
    /// };
    ///
    /// let widths = FormatWidths::from_sizes(2, 4)?;
    /// let region = [0x10, 8, 0, 0, 0x34, 0x12, 0x00, 0x1a, 1, 0, 0xa5, 0xa5];
    /// let record = MessageRecordLayout::CREATION_ORDER_UNTRACKED
    ///     .next_message(&region, 0)?
    ///     .expect("the region holds one record");
    /// let continuation = ObjectHeaderContinuation::decode(record.body_with_origin(), widths)?;
    /// assert_eq!(continuation.value().address().get(), 0x1234);
    /// assert_eq!(continuation.value().length(), 0x0001_1a00);
    /// assert_eq!(continuation.tail(), [0xa5, 0xa5]);
    /// # Ok::<(), hdf5_pure_format::FormatError>(())
    /// ```
    ///
    /// A standalone object must end with the length field:
    ///
    /// ```
    /// use hdf5_pure_format::FormatError;
    /// use hdf5_pure_format::__private::{BorrowedBody, FormatWidths, ObjectHeaderContinuation};
    ///
    /// let widths = FormatWidths::from_sizes(2, 4)?;
    /// let body = BorrowedBody::exact_object(&[0x34, 0x12, 0x00, 0x1a, 1, 0, 0xa5]);
    /// assert_eq!(
    ///     ObjectHeaderContinuation::decode(body, widths),
    ///     Err(FormatError::TrailingMetadataBytes {
    ///         consumed: 6,
    ///         frame_len: 7,
    ///     })
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// [`BodyOrigin::ExactObject`]: crate::object_header::BodyOrigin::ExactObject
    pub fn decode<'a>(
        body: BorrowedBody<'a>,
        widths: FormatWidths,
    ) -> Result<TypedBody<'a, Self>, FormatError> {
        body.decode(widths)
    }

    /// Returns the address of the continuation block, relative to the base address.
    pub fn address(&self) -> RelativeAddress {
        self.address
    }

    /// Returns the length of the continuation block in bytes.
    pub fn length(&self) -> u64 {
        self.length
    }
}

impl DecodePrefix<'_> for ObjectHeaderContinuation {
    type Context = FormatWidths;
    type Error = FormatError;

    fn decode_prefix(
        input: &[u8],
        FormatWidths { offsets, lengths }: FormatWidths,
    ) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(input);
        let mut fields =
            ByteCursor::new(cursor.take(usize::from(offsets.get()) + usize::from(lengths.get()))?);
        let address = fields.address(offsets)?;
        let length = fields.length(lengths)?;
        if address.is_undefined(offsets) {
            return Err(FormatError::UndefinedContinuationAddress);
        }
        Ok(Parsed::from_cursor(Self { address, length }, &cursor))
    }
}

impl Sealed for ObjectHeaderContinuation {}

/// OCHK signature for v2 continuation chunks.
pub(super) const OCHK_SIGNATURE: [u8; 4] = *b"OCHK";

/// The maximum number of continuation messages accepted in one version 2 object header, across
/// chunk 0 and its continuation blocks.
pub const MAX_OBJECT_HEADER_V2_CONTINUATIONS: usize = 256;

#[cfg(test)]
#[path = "tests/continuation.rs"]
mod tests;
