//! Typed dataset reads and fill-value decoding on [`Dataset`] through [`H5Element`].

use alloc::vec::Vec;

#[cfg(doc)]
use hdf5_pure_core::FixedAscii;
use hdf5_pure_data::__private::StoredElement;

use super::H5Element;
use crate::error::Error;
#[cfg(doc)]
use crate::error::FormatError;
use crate::reader::Dataset;

impl Dataset {
    /// Reads the dataset's elements as `T`, in row-major order.
    ///
    /// Numeric reads use the conversions of [`read_f64`](Self::read_f64) and its siblings.
    /// These conversions can lose precision. Reading into a fixed byte array requires a
    /// one-dimensional HDF5 array of full-width unsigned bytes with the same element width.
    /// Reading into [`FixedAscii`] requires a null-padded ASCII string datatype of the same
    /// width. The reader checks compatibility even for an empty dataset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the stored datatype is unsupported for `T` or the element
    /// width is invalid. Returns [`FormatError::InvalidAscii`]
    /// through [`Error::Format`] if a byte read into [`FixedAscii`] is outside ASCII. The byte
    /// offset is relative to the current decoding window. Propagates errors from reading the
    /// dataset's metadata and bytes.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("bytes").with_data(&[[0u8, 255], [128, 42]]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let values: Vec<[u8; 2]> = file.dataset("bytes")?.read()?;
    /// assert_eq!(values, [[0, 255], [128, 42]]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read<T: H5Element>(&self) -> Result<Vec<T>, Error> {
        self.read_whole_decoded::<T, <T as StoredElement>::Decoder>()
    }

    /// Returns the dataset's user-defined fill value, converted to `T`.
    ///
    /// Returns `Ok(None)` when no user-defined fill value is stored. The reader converts
    /// a defined value using the rules of [`read`](Self::read). Numeric conversions can lose
    /// precision. Byte arrays and [`FixedAscii`] require compatible datatypes and matching widths.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the Fill Value message is malformed. Returns
    /// [`Error::Format`] if a user-defined fill value is stored and its datatype is unsupported
    /// for `T`, or if a byte read into [`FixedAscii`] is outside ASCII. Returns
    /// [`FormatError::DataSizeMismatch`] through
    /// [`Error::Format`] if the payload length differs from the stored element width.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut fb = FileBuilder::new();
    /// fb.create_dataset("with").with_f64_data(&[1.0]).with_fill_value(9.5_f64);
    /// fb.create_dataset("without").with_f64_data(&[1.0]);
    /// let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    ///
    /// assert_eq!(file.dataset("with").unwrap().fill_value::<f64>().unwrap(), Some(9.5));
    /// assert_eq!(file.dataset("with").unwrap().fill_value::<i32>().unwrap(), Some(9));
    /// assert_eq!(file.dataset("without").unwrap().fill_value::<f64>().unwrap(), None);
    /// ```
    pub fn fill_value<T: H5Element>(&self) -> Result<Option<T>, Error> {
        let Some(bytes) = self.defined_fill_bytes()? else {
            return Ok(None);
        };
        let dt = self.datatype()?;
        Ok(Some(<T as StoredElement>::decode_scalar(&bytes, &dt)?))
    }
}
