//! Staging datasets from [`ndarray`] arrays on [`DatasetBuilder`].

use alloc::vec::Vec;

use ndarray::{ArrayBase, Data, Dimension};

use super::DatasetBuilder;
use crate::element::H5Element;

impl DatasetBuilder {
    /// Sets the dataset's datatype and shape from an [`ndarray`] array.
    ///
    /// Accepts owned arrays and views by reference. The writer infers the datatype from the
    /// element type and the dataset's shape from the array's dimensions. Byte arrays and fixed
    /// ASCII strings retain their widths within their datatypes.
    ///
    /// The writer copies elements in row-major (C) order. For nonstandard layouts, it first
    /// copies the input into a temporary row-major array.
    #[expect(
        clippy::expect_used,
        clippy::missing_panics_doc,
        reason = "an array in standard layout is contiguous"
    )]
    pub fn with_ndarray<T, S, D>(&mut self, arr: &ArrayBase<S, D>) -> &mut Self
    where
        T: H5Element,
        S: Data<Elem = T>,
        D: Dimension,
    {
        let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
        // `as_standard_layout` borrows when `arr` is already row-major
        // contiguous and copies into a fresh row-major buffer otherwise, so the
        // resulting slice is always the C-order data HDF5 expects.
        let standard = arr.as_standard_layout();
        let flat = standard
            .as_slice()
            .expect("as_standard_layout yields a contiguous standard-layout array");
        T::write_into(self, flat);
        self.shape = Some(shape);
        self
    }
}
