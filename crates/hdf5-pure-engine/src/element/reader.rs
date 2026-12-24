//! Typed dataset reads and fill-value decoding on [`Dataset`] through [`H5Element`].

use alloc::vec::Vec;
use core::ops::RangeBounds;

#[cfg(doc)]
use hdf5_pure_core::FixedAscii;
use hdf5_pure_core::Hyperslab;
use hdf5_pure_data::__private::{RegionRequest, StoredElement};

use super::H5Element;
use crate::error::Error;
#[cfg(doc)]
use crate::error::FormatError;
use crate::reader::Dataset;

impl Dataset {
    /// Reads the dataset's elements as `T`, in row-major order.
    ///
    /// Numeric reads decode each element using the stored datatype's byte order, signedness, and
    /// precision, then convert it to `T`. Conversions between different numeric types can lose
    /// precision, so choose the `T` that matches the stored datatype for a lossless read. Reading
    /// into a fixed byte array requires a one-dimensional HDF5 array of full-width unsigned bytes
    /// with the same element width. Reading into [`FixedAscii`] requires a null-padded ASCII
    /// string datatype of the same width. The reader checks compatibility even for an empty
    /// dataset.
    ///
    /// For multi-window datasets whose stored and decoded element widths match, the reader
    /// streams row windows of roughly 1 MiB of stored bytes at a time, keeping one window of
    /// stored bytes beside the returned vector.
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

    /// Reads a region of the dataset as `T`, in row-major order.
    ///
    /// `region` converts into a [`Hyperslab`] with one axis selection per dataset dimension, such
    /// as a range array, a tuple of heterogeneous ranges, `()` for a rank-zero dataspace, or
    /// [`Hyperslab::starting_at`] paired with [`Hyperslab::with_count`] and
    /// [`Hyperslab::with_stride`]. Every axis must be valid, have a positive stride, and fit its
    /// current extent. The reader returns an empty vector when any axis has a zero count or the
    /// dataspace is null, after checking every axis, layout consistency, and datatype
    /// compatibility.
    ///
    /// The reader decodes elements under the rules of [`read`](Self::read): numeric conversions
    /// can lose precision, and fixed byte arrays and [`FixedAscii`] require compatible datatypes
    /// and matching element widths. Contiguous reads fetch the selected byte runs, and chunked
    /// reads decode only chunks intersecting the selected coordinates. For a unit-stride selection
    /// covering complete leading-dimension rows, the reader streams in bounded row windows when
    /// stored and decoded element widths match.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::RegionRankMismatch`] if the start or count length differs from the
    /// dataset rank, [`FormatError::RegionStrideRankMismatch`] if the stride length differs from
    /// the dataset rank, and [`FormatError::DatasetRankUnsupported`] if the dataset rank exceeds
    /// 32. Returns [`FormatError::InvalidRegionRange`] if an axis range is inverted or overflows
    /// [`u64`], [`FormatError::ZeroRegionStride`] if an axis has a zero stride,
    /// [`FormatError::RegionOutOfBounds`] if a range, unit-stride count, or start coordinate
    /// exceeds its current extent, and [`FormatError::StridedRegionOutOfBounds`] if a nonempty
    /// count-based axis with stride greater than 1 extends past its current extent or overflows
    /// [`u64`]. Returns [`FormatError::OffsetOverflow`] if byte arithmetic overflows,
    /// [`FormatError::ValueTooLargeForPlatform`] if the raw selection exceeds the platform's
    /// buffer limit, and [`FormatError::AllocationFailed`] if a windowed read cannot reserve the
    /// output vector. Returns [`Error::Format`] if the stored datatype is unsupported for `T`,
    /// the element width is invalid, or a byte read into [`FixedAscii`] is outside ASCII
    /// ([`FormatError::InvalidAscii`]). These format errors are returned as [`Error::Format`].
    ///
    /// Propagates errors from reading dataset metadata, storage, or filters.
    ///
    /// # Panics
    ///
    /// Panics if the output capacity of a single-window read exceeds [`isize::MAX`] bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder, Hyperslab};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder
    ///     .create_dataset("grid")
    ///     .with_data(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
    ///     .with_shape(&[3, 4]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let dataset = file.dataset("grid")?;
    ///
    /// assert_eq!(dataset.read_region::<f64>([1..3, 1..3])?, [5.0, 6.0, 9.0, 10.0]);
    /// assert_eq!(dataset.read_region::<f64>((1..2, ..))?, [4.0, 5.0, 6.0, 7.0]);
    /// assert_eq!(
    ///     dataset.read_region::<f64>(Hyperslab::starting_at(&[1, 1]).with_count(&[2, 2]))?,
    ///     [5.0, 6.0, 9.0, 10.0],
    /// );
    /// assert_eq!(
    ///     dataset.read_region::<f64>(Hyperslab::new([0..3, 0..4]).with_stride(&[2, 2]))?,
    ///     [0.0, 2.0, 8.0, 10.0],
    /// );
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read_region<T: H5Element>(&self, region: impl Into<Hyperslab>) -> Result<Vec<T>, Error> {
        let hyperslab = region.into();
        self.read_selection_decoded::<T, <T as StoredElement>::Decoder>(RegionRequest::Hyperslab(
            &hyperslab,
        ))
    }

    /// Reads complete leading-dimension rows selected by `rows` as `T`, in row-major order.
    ///
    /// `rows` must stay within the leading dimension's current extent and is never clamped. Each
    /// row contains every element of the inner dimensions. A scalar dataspace has an extent of 1
    /// row, and a null dataspace has an extent of 0 rows. The reader returns an empty vector for
    /// an empty in-bounds range or a dataset with a zero inner dimension, after checking layout
    /// consistency and datatype compatibility.
    ///
    /// The reader decodes elements under the rules of [`read`](Self::read). Compact and contiguous
    /// reads fetch a single bounded byte range, and chunked reads decode intersecting chunks. For
    /// multi-window row bands, the reader streams in bounded row windows when stored and decoded
    /// element widths match.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidRegionRange`] if `rows` is inverted or overflows [`u64`],
    /// and [`FormatError::RegionOutOfBounds`] if `rows` extends past the leading dimension.
    /// Returns [`FormatError::OffsetOverflow`] if byte arithmetic overflows,
    /// [`FormatError::ValueTooLargeForPlatform`] if the raw selection exceeds the platform's
    /// buffer limit, and [`FormatError::AllocationFailed`] if a windowed read cannot reserve the
    /// output vector. Returns [`Error::Format`] if the stored datatype is unsupported for `T`,
    /// the element width is invalid, or a byte read into [`FixedAscii`] is outside ASCII
    /// ([`FormatError::InvalidAscii`]). These format errors are returned as [`Error::Format`].
    ///
    /// Propagates errors from reading dataset metadata, storage, or filters.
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
    /// builder
    ///     .create_dataset("rows")
    ///     .with_data(&[0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    ///     .with_shape(&[3, 4]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let dataset = file.dataset("rows")?;
    ///
    /// assert_eq!(dataset.read_rows::<u32>(1..3)?, [4, 5, 6, 7, 8, 9, 10, 11]);
    /// assert_eq!(dataset.read_rows::<u32>(2..)?, [8, 9, 10, 11]);
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn read_rows<T: H5Element>(&self, rows: impl RangeBounds<u64>) -> Result<Vec<T>, Error> {
        self.read_selection_decoded::<T, <T as StoredElement>::Decoder>(RegionRequest::Rows {
            start: rows.start_bound().cloned(),
            end: rows.end_bound().cloned(),
        })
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
    /// fb.create_dataset("with").with_data(&[1.0]).with_fill_value(9.5_f64);
    /// fb.create_dataset("without").with_data(&[1.0]);
    /// let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    ///
    /// assert_eq!(file.dataset("with").unwrap().fill_value::<f64>().unwrap(), Some(9.5));
    /// assert_eq!(file.dataset("with").unwrap().fill_value::<i32>().unwrap(), Some(9));
    /// assert_eq!(file.dataset("without").unwrap().fill_value::<f64>().unwrap(), None);
    /// ```
    pub fn fill_value<T: H5Element>(&self) -> Result<Option<T>, Error> {
        let Some((bytes, datatype)) = self.defined_fill_value()? else {
            return Ok(None);
        };
        Ok(Some(<T as StoredElement>::decode_scalar(
            &bytes, &datatype,
        )?))
    }
}
