//! Checked version 2 Dataspace message encoder.

use alloc::vec;
use alloc::vec::Vec;

use crate::bytes;
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;
use crate::width::LengthWidth;

use super::shape::Dataspace;
use super::stored::{MAX_DIMENSIONS_FLAG, V2_HEADER_SIZE, VERSION_TWO};

/// A version 2 dataspace body ready to write at the selected length width.
///
/// [`Dataspace::prepare`] checks that each current and maximum dimension fits the selected
/// width. The writer can write the same body to multiple destinations.
#[derive(Debug)]
pub struct PreparedDataspace<'a> {
    dataspace: &'a Dataspace,
    length_width: LengthWidth,
}

impl<'a> PreparedDataspace<'a> {
    pub(super) fn new(
        dataspace: &'a Dataspace,
        length_width: LengthWidth,
    ) -> Result<Self, FormatError> {
        for length in dataspace.lengths() {
            bytes::require_length(length, length_width)?;
        }
        Ok(Self {
            dataspace,
            length_width,
        })
    }

    /// Returns the exact body size in bytes, including the four-byte version 2 prefix.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Writes the body to the start of `output` and returns the number of bytes written.
    ///
    /// Leaves bytes after the body untouched.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `output` is shorter than [`Self::encoded_size`],
    /// leaving the entire slice untouched.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_format::{__private as format, FormatError, LengthWidth, MaxExtent};
    ///
    /// let dataspace = format::Dataspace::simple(vec![258], Some(vec![MaxExtent::Fixed(513)]))?;
    /// let prepared = dataspace.prepare(LengthWidth::Two)?;
    /// let mut output = [0xff; 9];
    /// let written = prepared.write_into(&mut output)?;
    ///
    /// assert_eq!(written, prepared.encoded_size());
    /// assert_eq!(output, [2, 1, 1, 1, 2, 1, 1, 2, 0xff]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        Ok(self.encode_into(output)?)
    }

    /// Writes the body to a newly allocated vector of [`Self::encoded_size`] bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut output = vec![0; self.encoded_len()];
        self.write_body(&mut output);
        output
    }

    /// Writes the dataspace into the first [`Self::encoded_size`] bytes of `body`.
    ///
    /// # Panics
    ///
    /// Panics if `body` is shorter than [`Self::encoded_size`].
    pub(crate) fn write_body(&self, body: &mut [u8]) {
        assert!(
            self.encode_into(body).is_ok(),
            "caller reserves the prepared dataspace size"
        );
    }

    fn write_lengths<const N: usize>(&self, fields: &mut [u8]) {
        const { assert!(N > 0 && N <= size_of::<u64>()) };
        let (fields, _) = fields.as_chunks_mut::<N>();
        for (field, length) in fields.iter_mut().zip(self.dataspace.lengths()) {
            field.copy_from_slice(&length.to_le_bytes()[..N]);
        }
    }
}

impl Encode for PreparedDataspace<'_> {
    type Error = bytes::UnexpectedEof;

    fn encoded_len(&self) -> usize {
        V2_HEADER_SIZE
            + usize::from(self.length_width.get())
                * usize::from(self.dataspace.rank())
                * (1 + usize::from(self.dataspace.max_dimensions().is_some()))
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let expected = self.encoded_len();
        let available = output.len();
        let body = output
            .get_mut(..expected)
            .ok_or_else(|| bytes::UnexpectedEof::new(expected, available))?;
        let (header, fields) = body.split_at_mut(V2_HEADER_SIZE);
        let flags = if self.dataspace.max_dimensions().is_some() {
            MAX_DIMENSIONS_FLAG
        } else {
            0
        };
        header.copy_from_slice(&[
            VERSION_TWO,
            self.dataspace.rank(),
            flags,
            self.dataspace.space_type().type_byte(),
        ]);
        match self.length_width {
            LengthWidth::Two => self.write_lengths::<2>(fields),
            LengthWidth::Four => self.write_lengths::<4>(fields),
            LengthWidth::Eight => self.write_lengths::<8>(fields),
        }
        Ok(expected)
    }
}

impl Sealed for PreparedDataspace<'_> {}
