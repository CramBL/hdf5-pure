//! The [`H5Element`] trait and typed dataset-building methods on [`DatasetBuilder`].
//!
//! [`H5Element`] is the element bound for [`DatasetBuilder::with_data`] and [`Dataset::read`].
//! Numeric reads convert stored values to the output scalar type. Reads into fixed byte
//! arrays and [`FixedAscii`] strings require compatible datatypes and preserve each
//! element's bytes.
//!
//! # Examples
//!
//! ```
//! use hdf5_pure::{File, FileBuilder, H5Element};
//!
//! fn round_trip<T: H5Element + PartialEq + std::fmt::Debug>(name: &str, values: &[T]) {
//!     let mut builder = FileBuilder::new();
//!     builder.create_dataset(name).with_data(values);
//!     let file = File::from_bytes(builder.finish().unwrap()).unwrap();
//!     let back: Vec<T> = file.dataset(name).unwrap().read().unwrap();
//!     assert_eq!(values, back.as_slice());
//! }
//!
//! round_trip("ints", &[1i64, 2, 3]);
//! round_trip("floats", &[1.0f32, 2.5, -3.0]);
//! round_trip("bytes", &[[0u8, 255], [128, 42]]);
//! ```

#![expect(
    rustdoc::private_doc_tests,
    reason = "rustdoc's test mode collects a private item, so this example is compiled and run by `cargo test --doc`"
)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use hdf5_pure_core::FixedAscii;
use hdf5_pure_data::__private::StoredElement;

use crate::dataset_request::StagedFill;
use crate::datatype::Datatype;
use crate::error::{Error, FormatError};
#[cfg(doc)]
use crate::reader::Dataset;
use crate::type_builders::{self, DatasetBuilder};

mod sealed {
    use super::StoredElement;

    #[expect(
        unnameable_types,
        reason = "the supertrait that seals `H5Element` has no path outside the crate, so no other crate implements `H5Element`"
    )]
    pub trait Sealed: StoredElement {}
}

/// An element type for typed dataset creation, reads, and appends.
///
/// Implemented for [`f32`], [`f64`], the signed integers [`i8`], [`i16`], [`i32`], and [`i64`],
/// the unsigned integers [`u8`], [`u16`], [`u32`], and [`u64`], fixed byte arrays
/// ([`[u8; N]`](prim@array)), and [`FixedAscii`] strings. This trait is sealed and cannot be
/// implemented outside this crate.
///
/// Numeric reads use the conversions of [`Dataset::read_f64`] and the other scalar readers.
/// A byte array is stored as a one-dimensional HDF5 array of unsigned bytes. Reading a byte
/// array requires the same width and base type, including on empty input. Array widths must
/// be nonzero and fit in [`u32`]. The writer stores [`FixedAscii`] values as null-padded ASCII
/// strings, with the compatibility and encoding checks described on that type.
///
/// # Examples
///
/// ```
/// use hdf5_pure::{File, FileBuilder};
///
/// let values = [[0u8, 255, 128], [1, 2, 3]];
/// let mut builder = FileBuilder::new();
/// builder.create_dataset("bytes").with_data(&values);
/// let file = File::from_bytes(builder.finish()?)?;
/// let dataset = file.dataset("bytes")?;
/// assert_eq!(dataset.read::<[u8; 3]>()?, values);
/// assert_eq!(dataset.shape()?, [2]);
/// # Ok::<(), hdf5_pure::Error>(())
/// ```
pub trait H5Element: sealed::Sealed + Copy {
    /// Returns the datatype used to write an element of this type.
    ///
    /// The writer uses little-endian storage for numeric types. It stores a byte array as a
    /// one-dimensional HDF5 array of unsigned bytes, and [`FixedAscii`] as a fixed-width,
    /// null-padded ASCII string. The array dimension and string width are part of one
    /// element's datatype, independently of the dataset's shape.
    ///
    /// Constructs datatype metadata without constructing or encoding an element. Numeric
    /// reads also support the conversions described by [`Dataset::read`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ZeroSizedDatatype`] for a zero-width byte array, or
    /// [`FormatError::ZeroFixedStringWidth`] for a zero-width [`FixedAscii`]. Returns
    /// [`FormatError::ValueTooLargeForRepresentation`] if either width exceeds [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder, H5Element};
    ///
    /// let datatype = <[u8; 4]>::datatype()?;
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("bytes")
    ///     .with_unallocated_storage(datatype.clone(), &[0]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let dataset = file.dataset("bytes")?;
    /// assert_eq!(dataset.datatype()?, datatype);
    /// assert_eq!(dataset.shape()?, [0]);
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    fn datatype() -> Result<Datatype, FormatError>;

    /// Sets `builder`'s data and datatype from a flat row-major slice.
    #[doc(hidden)]
    fn write_into(builder: &mut DatasetBuilder, data: &[Self]);

    /// Encodes one element for storage as a fill value.
    ///
    /// Numeric elements are encoded little-endian. Byte arrays and [`FixedAscii`] storage
    /// bytes are copied unchanged.
    #[doc(hidden)]
    fn fill_bytes(self) -> Vec<u8>;

    /// Converts stored elements using the same rules as typed dataset reads.
    ///
    /// Numeric values are converted using the byte order, signedness, and precision of `dt`.
    /// Byte arrays and [`FixedAscii`] require compatible datatypes and matching widths. The
    /// reader checks `dt` even when `raw` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `dt` is unsupported for `Self`, the element width is
    /// invalid, or `raw` contains an incomplete element. Returns
    /// [`FormatError::InvalidAscii`](crate::FormatError::InvalidAscii) through [`Error::Format`]
    /// if a byte read into [`FixedAscii`] is outside ASCII, with its offset in `raw`.
    ///
    /// # Panics
    ///
    /// Panics if the new capacity exceeds [`isize::MAX`] bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{Datatype, DatatypeByteOrder, FixedPointType, H5Element};
    ///
    /// let datatype = Datatype::FixedPoint(
    ///     FixedPointType::new(2, DatatypeByteOrder::BigEndian, false, 0, 16)?,
    /// );
    /// assert_eq!(u8::convert_raw(&[0, 42], &datatype)?, [42]);
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    #[doc(hidden)]
    fn convert_raw(raw: &[u8], dt: &Datatype) -> Result<Vec<Self>, Error>;
}

macro_rules! impl_h5_element_facade {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl H5Element for $ty {
                fn datatype() -> Result<Datatype, FormatError> {
                    <Self as StoredElement>::stored_datatype()
                }

                fn write_into(builder: &mut DatasetBuilder, data: &[Self]) {
                    write_element_into(builder, data);
                }

                fn fill_bytes(self) -> Vec<u8> {
                    StoredElement::encode_fill(self)
                }

                fn convert_raw(raw: &[u8], dt: &Datatype) -> Result<Vec<Self>, Error> {
                    Ok(<Self as StoredElement>::decode_slice(raw, dt)?)
                }
            }
        )+
    };
}

impl_h5_element_facade!(f32, f64, i8, i16, i32, i64, u8, u16, u32, u64);

impl<const N: usize> sealed::Sealed for [u8; N] {}

impl<const N: usize> H5Element for [u8; N] {
    fn datatype() -> Result<Datatype, FormatError> {
        <Self as StoredElement>::stored_datatype()
    }

    fn write_into(builder: &mut DatasetBuilder, data: &[Self]) {
        write_element_into(builder, data);
    }

    fn fill_bytes(self) -> Vec<u8> {
        StoredElement::encode_fill(self)
    }

    fn convert_raw(raw: &[u8], datatype: &Datatype) -> Result<Vec<Self>, Error> {
        Ok(<Self as StoredElement>::decode_slice(raw, datatype)?)
    }
}

impl<const N: usize> sealed::Sealed for FixedAscii<N> {}

impl<const N: usize> H5Element for FixedAscii<N> {
    fn datatype() -> Result<Datatype, FormatError> {
        <Self as StoredElement>::stored_datatype()
    }

    fn write_into(builder: &mut DatasetBuilder, data: &[Self]) {
        write_element_into(builder, data);
    }

    fn fill_bytes(self) -> Vec<u8> {
        StoredElement::encode_fill(self)
    }

    fn convert_raw(raw: &[u8], datatype: &Datatype) -> Result<Vec<Self>, Error> {
        Ok(<Self as StoredElement>::decode_slice(raw, datatype)?)
    }
}

impl DatasetBuilder {
    /// Declares the element type and shape without allocating element storage.
    ///
    /// Uses [`H5Element::datatype`] with the shape and allocation behavior of
    /// [`with_unallocated_storage`](Self::with_unallocated_storage). Separately configured
    /// chunking, maximum shape, filters, fill settings, and attributes are retained.
    ///
    /// Type-construction errors are staged in the builder. File finalization and
    /// [`Group::create_dataset`](crate::Group::create_dataset) return them through
    /// [`Error::Format`]. Element data or a data provider conflicts with unallocated storage
    /// and is rejected during preparation with [`FormatError::ConflictingDatasetStorage`].
    ///
    /// # Examples
    ///
    /// Declares a dataset in generic code:
    ///
    /// ```
    /// use hdf5_pure::{DatasetBuilder, File, FileBuilder, H5Element, MaxExtent};
    ///
    /// fn declare<T: H5Element>(dataset: &mut DatasetBuilder) {
    ///     dataset.with_unallocated_storage_for::<T>(&[0])
    ///         .with_chunks(&[2])
    ///         .with_maxshape(&[MaxExtent::Unlimited]);
    /// }
    ///
    /// let mut builder = FileBuilder::new();
    /// declare::<[u8; 4]>(builder.create_dataset("bytes"));
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let dataset = file.dataset("bytes")?;
    /// assert_eq!(dataset.datatype()?, <[u8; 4]>::datatype()?);
    /// assert_eq!(dataset.shape()?, [0]);
    /// assert!(dataset.chunks()?.is_empty());
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    ///
    /// Stages a declaration in a writable file:
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder};
    ///
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("schema.h5");
    /// FileBuilder::new().write(&path)?;
    /// let file = File::open_rw(&path)?;
    /// let dataset = file.root().create_dataset("values", |builder| {
    ///     builder.with_unallocated_storage_for::<u32>(&[3])
    ///         .with_fill_value(7_u32);
    /// })?;
    /// file.commit()?;
    /// assert_eq!(dataset.read::<u32>()?, [7, 7, 7]);
    /// drop(dataset);
    /// file.close()?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_unallocated_storage_for<T: H5Element>(&mut self, dims: &[u64]) -> &mut Self {
        match T::datatype() {
            Ok(datatype) => self.with_unallocated_storage(datatype, dims),
            Err(error) => {
                self.data = Some(Err(Box::new(error)));
                self
            }
        }
    }

    /// Sets the dataset's datatype from `T` and copies its elements in row-major order.
    ///
    /// If a shape has not been set, the writer infers `[data.len()]`. An existing shape is
    /// retained, including one inferred by an earlier data setter. A byte array is one
    /// element, with its width stored in the datatype. [`FixedAscii`] elements retain their
    /// storage width and null padding. The writer rejects zero-width arrays or strings and
    /// widths that exceed [`u32::MAX`] when preparing the dataset.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder, H5Element};
    ///
    /// fn store<T: H5Element>(builder: &mut FileBuilder, name: &str, values: &[T]) {
    ///     builder.create_dataset(name).with_data(values);
    /// }
    ///
    /// let mut builder = FileBuilder::new();
    /// store(&mut builder, "bytes", &[[1u8, 2], [3, 4]]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("bytes")?.read::<[u8; 2]>()?, [[1, 2], [3, 4]]);
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    ///
    /// With the `ndarray` feature, [`with_ndarray`](Self::with_ndarray) also infers the shape
    /// from an N-dimensional array.
    pub fn with_data<T: H5Element>(&mut self, data: &[T]) -> &mut Self {
        T::write_into(self, data);
        self
    }

    /// Sets the value used for unwritten elements of the dataset.
    ///
    /// Encodes one element and retains its storage datatype from [`H5Element::datatype`] until
    /// dataset preparation. The parser checks compatibility with the final datatype, including
    /// for empty and unallocated datasets. Numeric layouts and byte order must match. Byte
    /// arrays require matching dimensions and a full-width unsigned-byte base, whose byte order
    /// is immaterial. For [`FixedAscii`], the parser requires matching width, ASCII, and null
    /// padding.
    ///
    /// File finalization and [`Group::create_dataset`](crate::Group::create_dataset) return
    /// [`FormatError::FillValueSizeMismatch`] through [`Error::Format`] if the widths differ, or
    /// [`FormatError::FillValueDatatypeMismatch`] if equal-width encodings are incompatible.
    /// Type-construction errors from [`H5Element::datatype`] are reported during preparation.
    /// The default fill is zero. [`FillTime::Never`](crate::FillTime::Never) suppresses automatic
    /// filling while retaining the configured value in metadata.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("bytes")
    ///     .with_data(&[[1u8, 2]])
    ///     .with_fill_value([255u8, 0]);
    /// let file = File::from_bytes(builder.finish()?)?;
    /// assert_eq!(file.dataset("bytes")?.fill_value::<[u8; 2]>()?, Some([255, 0]));
    /// # Ok::<(), hdf5_pure::Error>(())
    /// ```
    ///
    /// Dataset preparation rejects incompatible encodings even for an empty dataset:
    ///
    /// ```
    /// use hdf5_pure::{Error, FileBuilder, FormatError};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("values")
    ///     .with_unallocated_storage_for::<f32>(&[0])
    ///     .with_fill_value([255u8, 0, 1, 2]);
    /// let error = builder.finish().unwrap_err();
    /// assert!(
    ///     matches!(error, Error::Format(FormatError::FillValueDatatypeMismatch)),
    ///     "{error:?}",
    /// );
    /// ```
    pub fn with_fill_value<T: H5Element>(&mut self, value: T) -> &mut Self {
        self.fill = Some(StagedFill::typed(value));
        self
    }
}

fn write_element_into<T: StoredElement>(builder: &mut DatasetBuilder, data: &[T]) {
    match T::stored_datatype() {
        Ok(datatype) => {
            builder.with_raw_data(datatype, T::encode_slice(data), data.len() as u64);
        }
        Err(error) => {
            builder.with_raw_data(type_builders::make_u8_type(), Vec::new(), data.len() as u64);
            builder.data = Some(Err(Box::new(error)));
        }
    }
}
