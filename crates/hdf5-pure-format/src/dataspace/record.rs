use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::Dataspace;

use crate::bytes;
use crate::error::FormatError;
use crate::object_header::{BorrowedBody, TypedBody};
use crate::width::LengthWidth;

use super::stored::StoredDataspace;

/// A checked dataspace and the message body that contains it.
#[derive(Debug)]
pub struct DataspaceRecord<'a> {
    body: TypedBody<'a, Dataspace>,
    dimension_fields: Range<usize>,
    width: LengthWidth,
}

impl<'a> DataspaceRecord<'a> {
    /// Reads the dataspace at the start of a message body.
    ///
    /// The dataspace of a standalone object ends at the last byte of the body. The body of an
    /// object header record can extend past the last declared field, and [`Self::body`] returns
    /// those bytes as its tail. Message versions 1 and 2 are defined in "The Dataspace Message"
    /// of the [format specification, version 4.0][spec].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TrailingMetadataBytes`] if bytes follow the dataspace in a
    /// standalone object, and otherwise the header, dimension list, and shape errors of
    /// [`DataspaceFormatExt::parse`](super::DataspaceFormatExt::parse).
    ///
    /// # Examples
    ///
    /// The tail of a record body holds the bytes after the dataspace:
    ///
    /// ```
    /// use hdf5_pure_format::{
    ///     __private as format, Dataspace, FormatError, LengthWidth, MaxExtent, MessageType,
    /// };
    /// use format::Encode;
    ///
    /// let dataspace = Dataspace::simple(vec![3], Some(vec![MaxExtent::fixed(7)?]))?;
    /// let mut body = format::write::Dataspace::new(&dataspace, LengthWidth::Two)?.to_bytes();
    /// body.push(0xaa);
    /// let layout = format::MessageRecordLayout::CREATION_ORDER_UNTRACKED;
    /// let bytes = format::write::HeaderMessage::raw(
    ///     layout,
    ///     format::MessageFlags::NONE,
    ///     0,
    ///     MessageType::DATASPACE,
    ///     &body,
    /// )?
    /// .to_bytes()?;
    /// let message = layout.next_message(&bytes, 0)?.expect("one record");
    /// let record = format::DataspaceRecord::decode(message.body_with_origin(), LengthWidth::Two)?;
    /// assert_eq!(record.dimension_fields(), 4..6);
    /// assert_eq!(record.body().tail(), &[0xaa]);
    /// assert_eq!(record.into_shape(), dataspace);
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// A standalone object ends with its dataspace:
    ///
    /// ```
    /// use hdf5_pure_format::{__private as format, Dataspace, FormatError, LengthWidth, MaxExtent};
    ///
    /// let dataspace = Dataspace::simple(vec![3], Some(vec![MaxExtent::fixed(7)?]))?;
    /// let mut body = format::write::Dataspace::new(&dataspace, LengthWidth::Two)?.to_bytes();
    /// let exact = format::BorrowedBody::exact_object(&body);
    /// let record = format::DataspaceRecord::decode(exact, LengthWidth::Two)?;
    /// assert!(record.body().tail().is_empty());
    ///
    /// body.push(0xaa);
    /// let exact = format::BorrowedBody::exact_object(&body);
    /// assert_eq!(
    ///     format::DataspaceRecord::decode(exact, LengthWidth::Two).unwrap_err(),
    ///     FormatError::TrailingMetadataBytes { consumed: 8, frame_len: 9 },
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_simple
    pub fn decode(body: BorrowedBody<'a>, width: LengthWidth) -> Result<Self, FormatError> {
        let stored = body.decode::<StoredDataspace<'a>>(width)?;
        let dimension_fields = stored.value().dimension_range();
        Ok(Self {
            body: stored.try_map(StoredDataspace::into_dataspace)?,
            dimension_fields,
            width,
        })
    }

    /// Copies the body with its first dimension set to `current`.
    ///
    /// Preserves every byte outside the first dimension field, including the tail.
    /// If the dataspace omits maximum dimensions, its original dimensions are the maxima.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceMaximumTooSmall`] if `current` exceeds the maximum,
    /// or [`FormatError::LengthTooLarge`] if it exceeds the file's length width.
    /// Propagates the dimension errors of
    /// [`DataspaceExt::set_first_dimension`](hdf5_pure_core::__private::DataspaceExt::set_first_dimension).
    pub fn with_first_dimension(self, current: u64) -> Result<Vec<u8>, FormatError> {
        let Self {
            body,
            dimension_fields,
            width,
        } = self;
        let bytes = body.body();
        let mut shape = body.into_value();
        if shape.max_dimensions().is_none()
            && let Some(&maximum) = shape.dimensions().first()
            && current > maximum
        {
            return Err(FormatError::DataspaceMaximumTooSmall {
                dimension: 0,
                current,
                maximum,
            });
        }
        shape.set_first_dimension(current)?;
        let mut updated = bytes.to_vec();
        bytes::write_length_at(&mut updated, dimension_fields.start, current, width)?;
        Ok(updated)
    }

    /// Returns the owned shape.
    pub fn into_shape(self) -> Dataspace {
        self.body.into_value()
    }

    /// Borrows the checked shape.
    pub fn shape(&self) -> &Dataspace {
        self.body.value()
    }

    /// Returns the byte range of the current dimensions relative to the start of the body.
    ///
    /// The range is empty for a scalar or null dataspace.
    pub fn dimension_fields(&self) -> Range<usize> {
        self.dimension_fields.clone()
    }

    /// Borrows the shape with the whole body and the bytes after the dataspace.
    pub fn body(&self) -> &TypedBody<'a, Dataspace> {
        &self.body
    }
}
