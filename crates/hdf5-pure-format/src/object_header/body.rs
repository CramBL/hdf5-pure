use alloc::vec::Vec;
use core::ops::Range;

use super::ObjectHeaderVersion;
use crate::codec::{self, DecodePrefix, InvalidConsumption};
use crate::error::FormatError;

/// A borrowed message body and its origin.
///
/// Decoding requires the value of a [`BodyOrigin::ExactObject`] body to end at the last byte, and
/// retains the bytes after the value of a [`BodyOrigin::ObjectHeaderRecord`] body as a tail.
/// [`BorrowedBody::exact_object`] wraps a standalone object. A caller takes the body of a version 2
/// record through [`MessageRecord::body_with_origin`], and the message bodies of a parsed header of
/// either version through [`ObjectHeader::message_bodies`].
///
/// [`MessageRecord::body_with_origin`]: super::MessageRecord::body_with_origin
/// [`ObjectHeader::message_bodies`]: super::ObjectHeader::message_bodies
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BorrowedBody<'a> {
    bytes: &'a [u8],
    origin: BodyOrigin,
}

impl<'a> BorrowedBody<'a> {
    /// Wraps the bytes of a standalone object, whose value must end at the last byte.
    #[inline]
    pub const fn exact_object(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            origin: BodyOrigin::ExactObject,
        }
    }

    #[inline]
    pub(super) const fn object_header_record(
        bytes: &'a [u8],
        version: ObjectHeaderVersion,
    ) -> Self {
        Self {
            bytes,
            origin: BodyOrigin::ObjectHeaderRecord { version },
        }
    }

    /// Returns every byte of the body, including any bytes after the message.
    #[inline]
    pub const fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// Returns the structure the body comes from.
    #[inline]
    pub const fn origin(self) -> BodyOrigin {
        self.origin
    }

    /// Copies the bytes into an [`OwnedBody`] with the same origin.
    pub fn to_owned_body(self) -> OwnedBody {
        OwnedBody {
            bytes: self.bytes.to_vec(),
            origin: self.origin,
        }
    }

    /// Decodes a `T` from the start of the body.
    ///
    /// Decoding a standalone object requires the value to end at the last byte. Decoding an
    /// object header record retains the bytes after the value as the tail of the [`TypedBody`].
    ///
    /// # Errors
    ///
    /// Returns the error of `T`'s decoder, [`FormatError::TrailingMetadataBytes`] if bytes
    /// follow the value in a standalone object, or [`FormatError::Internal`] if the decoder
    /// reports more bytes than the body holds.
    ///
    /// # Examples
    ///
    /// Decoding a shared message reference succeeds where it fills a standalone object, and fails
    /// where another byte follows it:
    ///
    /// ```
    /// use hdf5_pure_format::FormatError;
    /// use hdf5_pure_format::__private::{
    ///     BorrowedBody, Encode, FormatWidths, SharedMessageRef, write,
    /// };
    ///
    /// let widths = FormatWidths::from_sizes(8, 8)?;
    /// let heap_id = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    /// let mut object = write::SharedReference::heap(heap_id).to_bytes()?;
    /// let reference = BorrowedBody::exact_object(&object).decode::<SharedMessageRef>(widths)?;
    /// assert_eq!(reference.consumed(), 10);
    /// object.push(0xa5);
    /// assert_eq!(
    ///     BorrowedBody::exact_object(&object).decode::<SharedMessageRef>(widths),
    ///     Err(FormatError::TrailingMetadataBytes {
    ///         consumed: 10,
    ///         frame_len: 11,
    ///     })
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn decode<T>(self, context: T::Context) -> Result<TypedBody<'a, T>, FormatError>
    where
        T: DecodePrefix<'a>,
        T::Error: Into<FormatError>,
    {
        let Self { bytes, origin } = self;
        let (value, consumed) = match origin {
            BodyOrigin::ExactObject => (codec::decode_exact::<T>(bytes, context)?, bytes.len()),
            BodyOrigin::ObjectHeaderRecord { .. } => T::decode_prefix(bytes, context)
                .map_err(Into::into)?
                .into_parts(),
        };
        let (_, tail) = bytes.split_at_checked(consumed).ok_or_else(|| {
            FormatError::from(InvalidConsumption {
                reported: consumed,
                available: bytes.len(),
            })
        })?;
        Ok(TypedBody {
            value,
            body: bytes,
            tail,
        })
    }
}

/// An owned message body and its origin.
///
/// [`BorrowedBody::to_owned_body`] copies a body of either origin, and [`OwnedBody::as_body`]
/// borrows it back for decoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OwnedBody {
    bytes: Vec<u8>,
    origin: BodyOrigin,
}

impl OwnedBody {
    /// Takes the bytes of a standalone object, whose value must end at the last byte.
    #[inline]
    pub const fn exact_object(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            origin: BodyOrigin::ExactObject,
        }
    }

    /// Borrows the body with its origin.
    #[inline]
    pub fn as_body(&self) -> BorrowedBody<'_> {
        BorrowedBody {
            bytes: &self.bytes,
            origin: self.origin,
        }
    }

    /// Returns the structure the body comes from.
    #[inline]
    pub const fn origin(&self) -> BodyOrigin {
        self.origin
    }

    /// Returns every byte of the body, including any bytes after the message.
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// A value decoded from the start of a message body, with the body and the bytes after the value.
///
/// The value and the tail together cover the whole body. The tail of a standalone object is
/// empty, and the tail of an object header record holds the allocated bytes after the message,
/// uninterpreted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TypedBody<'a, T> {
    value: T,
    body: &'a [u8],
    tail: &'a [u8],
}

impl<'a, T> TypedBody<'a, T> {
    /// Borrows the decoded value.
    pub const fn value(&self) -> &T {
        &self.value
    }

    /// Returns the decoded value.
    pub fn into_value(self) -> T {
        self.value
    }

    /// Returns every byte of the body, from the start of the value to the end of the tail.
    pub const fn body(&self) -> &'a [u8] {
        self.body
    }

    /// Returns the number of bytes the value occupies at the start of the body.
    pub const fn consumed(&self) -> usize {
        // `decode` splits `tail` from the end of `body`.
        self.body.len() - self.tail.len()
    }

    /// Returns the bytes after the value.
    pub const fn tail(&self) -> &'a [u8] {
        self.tail
    }

    /// Returns the byte range of the tail relative to the start of the body.
    pub const fn tail_range(&self) -> Range<usize> {
        self.consumed()..self.body.len()
    }

    /// Converts the value with `project`, with the same body and tail.
    ///
    /// # Errors
    ///
    /// Returns the error of `project`.
    pub fn try_map<U, E>(
        self,
        project: impl FnOnce(T) -> Result<U, E>,
    ) -> Result<TypedBody<'a, U>, E> {
        let Self { value, body, tail } = self;
        Ok(TypedBody {
            value: project(value)?,
            body,
            tail,
        })
    }
}

/// The structure a message body comes from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BodyOrigin {
    /// A standalone object, which ends with its value.
    ExactObject,
    /// The allocated body of a message record in an object header of `version`.
    ///
    /// The record's size field declares the allocation, which can extend past the message. A
    /// version 1 body is padded to a multiple of 8 bytes, as "Version 1 Data Object Header
    /// Prefix" of the [format specification, version 4.0][spec] defines.
    ///
    /// libhdf5 keeps the allocation when it rewrites a message as a smaller shared reference,
    /// and writes the allocated size in the size field (`H5O__msg_write_real` and
    /// `H5O_msg_flush` in `H5Omessage.c`, HDF5 2.2.0).
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_one
    ObjectHeaderRecord { version: ObjectHeaderVersion },
}

#[cfg(test)]
#[path = "tests/body.rs"]
mod tests;
