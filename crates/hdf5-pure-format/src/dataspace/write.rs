//! Checked version 2 Dataspace message encoder.

use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::DataspaceTypeExt as _;
use hdf5_pure_core::Dataspace as CoreDataspace;

use super::stored::{MAX_DIMENSIONS_FLAG, V2_HEADER_SIZE, VERSION_TWO};
use crate::bytes;
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;
use crate::width::LengthWidth;

/// A version 2 dataspace body ready to write at the selected length width.
///
/// [`Self::new`] checks that each current and maximum dimension fits the selected
/// width. The writer can write the same body to multiple destinations.
#[derive(Debug)]
pub struct Dataspace<'a> {
    dataspace: &'a CoreDataspace,
    length_width: LengthWidth,
}

impl<'a> Dataspace<'a> {
    /// Borrows `dataspace` for version 2 encoding at the file's length width.
    ///
    /// Checks the fields without allocating or writing bytes.
    ///
    /// An unlimited maximum requires eight-byte lengths. At two- and four-byte lengths,
    /// [`super::stored_max_extent`] converts an unlimited maximum to the largest fixed maximum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] for the first dimension or maximum that
    /// exceeds `length_width`. Checks current dimensions first, then maximum dimensions.
    pub fn new(
        dataspace: &'a CoreDataspace,
        length_width: LengthWidth,
    ) -> Result<Self, FormatError> {
        for length in Self::dataspace_lengths(dataspace) {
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

    pub fn dimension_fields_start(&self) -> Option<usize> {
        (!self.dataspace.dimensions().is_empty()).then_some(V2_HEADER_SIZE)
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
    /// use hdf5_pure_format::{__private as format, Dataspace, FormatError, LengthWidth, MaxExtent};
    ///
    /// let dataspace = Dataspace::simple(vec![258], Some(vec![MaxExtent::fixed(513)?]))?;
    /// let encoded = format::write::Dataspace::new(&dataspace, LengthWidth::Two)?;
    /// let mut output = [0xff; 9];
    /// let written = encoded.write_into(&mut output)?;
    ///
    /// assert_eq!(written, encoded.encoded_size());
    /// assert_eq!(output, [2, 1, 1, 1, 2, 1, 1, 2, 0xff]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        Ok(self.encode_into(output)?)
    }

    /// Writes the body to a newly allocated vector of [`Self::encoded_size`] bytes.
    #[expect(
        clippy::same_name_method,
        reason = "returns Vec<u8> infallibly, whereas Encode::to_bytes returns Result<Vec<u8>, FormatError>"
    )]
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
        for (field, length) in fields
            .iter_mut()
            .zip(Self::dataspace_lengths(self.dataspace))
        {
            field.copy_from_slice(&length.to_le_bytes()[..N]);
        }
    }

    fn dataspace_lengths(dataspace: &CoreDataspace) -> impl Iterator<Item = u64> + '_ {
        dataspace.dimensions().iter().copied().chain(
            dataspace
                .max_dimensions()
                .unwrap_or_default()
                .iter()
                .copied()
                .map(|max| max.size().unwrap_or(UNLIMITED_LENGTH)),
        )
    }
}

impl Encode for Dataspace<'_> {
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

impl Sealed for Dataspace<'_> {}

// `H5S_UNLIMITED` is `HSIZE_UNDEF` (`UINT64_MAX`) in `H5Spublic.h` and `H5public.h`, HDF5 2.2.0.
const UNLIMITED_LENGTH: u64 = u64::MAX;
