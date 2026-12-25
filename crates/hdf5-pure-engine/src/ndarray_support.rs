//! Reading datasets into [`ndarray`] arrays.
//!
//! Adds [`Dataset::read_array`] and [`Dataset::read_array_dyn`] under the `ndarray` feature,
//! paired with [`DatasetBuilder::with_ndarray`] for writing. Element types and conversions follow
//! [`H5Element`].
//!
//! # Examples
//!
//! ```
//! use hdf5_pure_engine::{File, FileBuilder};
//! use ndarray::{array, Array2};
//!
//! let a: Array2<f64> = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
//!
//! let mut fb = FileBuilder::new();
//! fb.create_dataset("m").with_ndarray(&a);
//! let bytes = fb.finish().unwrap();
//!
//! let file = File::from_bytes(bytes).unwrap();
//! let back: Array2<f64> = file.dataset("m").unwrap().read_array().unwrap();
//! assert_eq!(a, back);
//! ```

#![expect(
    rustdoc::private_doc_tests,
    reason = "rustdoc's test mode collects a private item, so this example is compiled and run by `cargo test --doc`"
)]

use hdf5_pure_data::__private::StoredElement;
use hdf5_pure_format::__private::Narrow as _;
use ndarray::{Array, ArrayD, Dimension, IxDyn};

use crate::element::H5Element;
use crate::error::Error;
use crate::reader::Dataset;
#[cfg(doc)]
use crate::type_builders::DatasetBuilder;

impl Dataset {
    /// Reads the dataset into an [`ndarray::Array`] with rank `D`.
    ///
    /// The rank `D`, such as [`ndarray::Ix2`](tyalias@ndarray::Ix2), is usually inferred
    /// from the binding: `let values: Array2<f64> = dataset.read_array()?;`.
    ///
    /// Element conversion follows [`Dataset::read`]. Numeric conversions can lose precision.
    /// Byte arrays and fixed ASCII strings require compatible datatypes and matching widths.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the dataset's rank differs from `D` or its dimensions
    /// cannot describe an array of the decoded elements. Propagates errors from
    /// [`Dataset::read`] and reading the shape.
    ///
    /// # Panics
    ///
    /// Panics under the conditions described by [`Dataset::read`].
    pub fn read_array<T: H5Element, D: Dimension>(&self) -> Result<Array<T, D>, Error> {
        self.read_array_dyn::<T>()?
            .into_dimensionality::<D>()
            .map_err(|e| Error::Shape(e.to_string()))
    }

    /// Reads the dataset into an [`ndarray::ArrayD`] with the stored shape.
    ///
    /// Element conversion follows [`Dataset::read`]. Numeric conversions can lose precision.
    /// Byte arrays and fixed ASCII strings require compatible datatypes and matching widths.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the stored dimensions cannot describe an array of the
    /// decoded elements. Propagates errors from [`Dataset::read`] and reading the shape.
    ///
    /// # Panics
    ///
    /// Panics under the conditions described by [`Dataset::read`].
    pub fn read_array_dyn<T: H5Element>(&self) -> Result<ArrayD<T>, Error> {
        let (shape, elements) = self.with_reader(|reader| {
            let shape = reader
                .dataspace()?
                .dimensions()
                .iter()
                .map(|&d| d.to_usize())
                .collect::<Result<Vec<_>, _>>()?;
            Ok((
                shape,
                reader.read_decoded::<T, <T as StoredElement>::Decoder>()?,
            ))
        })?;
        let data = elements.into_values::<<T as StoredElement>::Decoder>()?;
        ArrayD::from_shape_vec(IxDyn(&shape), data).map_err(|e| Error::Shape(e.to_string()))
    }
}
