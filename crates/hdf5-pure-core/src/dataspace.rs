//! Dataspace shapes, kinds, and dimension maximum extents.

use alloc::vec::Vec;

use crate::error::FormatError;
use crate::quantity::{ByteLength, ElementCount, ElementSize};

/// The kind of a [`Dataspace`].
///
/// The three kinds are defined in "The Dataspace Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_simple
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DataspaceType {
    /// A rank-zero dataspace containing a single element.
    Scalar,
    /// A rectilinear dataspace with one to 255 dimensions.
    Simple,
    /// A rank-zero dataspace containing no elements.
    Null,
}

/// The shape of a dataset or attribute.
///
/// A simple dataspace has one to 255 dimensions. Each current dimension is finite and at most
/// its maximum. Scalar and null dataspaces have rank zero.
///
/// Dataspace messages are defined in "The Dataspace Message" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_simple
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Dataspace {
    /// The type of this dataspace.
    space_type: DataspaceType,
    /// Current dimension sizes.
    dimensions: Vec<u64>,
    /// The maximum size of each dimension, when the dataspace message stores them.
    max_dimensions: Option<Vec<MaxExtent>>,
}

impl Dataspace {
    /// Creates a rank-zero dataspace containing one element.
    #[must_use]
    pub const fn scalar() -> Self {
        Self {
            space_type: DataspaceType::Scalar,
            dimensions: Vec::new(),
            max_dimensions: None,
        }
    }

    /// Creates a rank-zero dataspace containing no elements.
    #[must_use]
    pub const fn null() -> Self {
        Self {
            space_type: DataspaceType::Null,
            dimensions: Vec::new(),
            max_dimensions: None,
        }
    }

    /// Creates a simple dataspace from a nonempty list of dimensions and optional maxima.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::new`] when the rank or extents are invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{Dataspace, FormatError, MaxExtent};
    ///
    /// let maxima = vec![MaxExtent::unlimited(), MaxExtent::fixed(3)?];
    /// let space = Dataspace::simple(vec![2, 3], Some(maxima))?;
    /// assert!(!space.is_empty());
    /// assert_eq!(space.num_elements()?, 6);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn simple(
        dimensions: Vec<u64>,
        max_dimensions: Option<Vec<MaxExtent>>,
    ) -> Result<Self, FormatError> {
        Self::new(DataspaceType::Simple, dimensions, max_dimensions)
    }

    /// Creates a dataspace of `space_type` from its current dimensions and optional maxima.
    ///
    /// Omitting the maxima describes a fixed shape. A current dimension can be zero.
    /// The element count is computed on request by [`Self::num_elements`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DatasetRankUnsupported`] if the rank exceeds 255, or
    /// [`FormatError::InvalidDataspaceRank`] if the rank is invalid for the kind.
    /// Returns [`FormatError::InvalidDataspaceDimensionCount`] if the two lists differ in length.
    /// Returns [`FormatError::DatasetDimensionUnlimited`] for a current dimension of [`u64::MAX`],
    /// or [`FormatError::DataspaceMaximumTooSmall`] for a maximum below its current dimension.
    pub fn new(
        space_type: DataspaceType,
        dimensions: Vec<u64>,
        max_dimensions: Option<Vec<MaxExtent>>,
    ) -> Result<Self, FormatError> {
        let rank = u8::try_from(dimensions.len()).map_err(|_error| {
            FormatError::DatasetRankUnsupported {
                rank: dimensions.len(),
                maximum: u8::MAX,
            }
        })?;
        if matches!(space_type, DataspaceType::Simple) != (rank != 0) {
            return Err(FormatError::InvalidDataspaceRank {
                space_type: space_type.type_byte(),
                rank,
            });
        }
        if let Some(maxima) = max_dimensions.as_deref()
            && maxima.len() != dimensions.len()
        {
            return Err(FormatError::InvalidDataspaceDimensionCount {
                rank,
                dimensions: dimensions.len(),
                maximum_dimensions: Some(maxima.len()),
            });
        }
        for (dimension, &current) in dimensions.iter().enumerate() {
            Self::require_dimension(
                dimension,
                current,
                max_dimensions
                    .as_deref()
                    .and_then(|maxima| maxima.get(dimension))
                    .copied(),
            )?;
        }
        Ok(Self {
            space_type,
            dimensions,
            max_dimensions,
        })
    }

    /// Returns the scalar, simple, or null kind of this dataspace.
    #[must_use]
    pub const fn space_type(&self) -> DataspaceType {
        self.space_type
    }

    /// Returns the number of dimensions, which is zero for a scalar or null dataspace.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "construction bounds the number of dimensions to one byte and resizing preserves it"
    )]
    #[inline]
    #[must_use]
    pub fn rank(&self) -> u8 {
        self.dimensions.len() as u8
    }

    /// Returns the current size of each dimension in storage order.
    #[inline]
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    /// Returns the explicit maximum sizes, or [`None`] if the shape omits them.
    #[inline]
    #[must_use]
    pub fn max_dimensions(&self) -> Option<&[MaxExtent]> {
        self.max_dimensions.as_deref()
    }

    /// Returns the number of dimensions with an unlimited maximum.
    #[must_use]
    pub fn unlimited_dimensions(&self) -> usize {
        self.max_dimensions()
            .unwrap_or_default()
            .iter()
            .filter(|max| max.is_unlimited())
            .count()
    }

    /// Returns `true` for a null dataspace or a simple dataspace with a zero dimension.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.space_type == DataspaceType::Null || self.dimensions.contains(&0)
    }

    /// Returns the number of elements in the dataspace.
    ///
    /// A scalar contains one element. A null dataspace or a simple dataspace with a zero
    /// dimension contains none.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceElementCountOverflow`] if the product of the current
    /// dimensions exceeds [`u64::MAX`].
    pub fn num_elements(&self) -> Result<u64, FormatError> {
        if self.is_empty() {
            return Ok(0);
        }
        self.dimensions.iter().try_fold(1u64, |count, &dimension| {
            count
                .checked_mul(dimension)
                .ok_or(FormatError::DataspaceElementCountOverflow { count, dimension })
        })
    }

    fn require_dimension(
        dimension: usize,
        current: u64,
        maximum: Option<MaxExtent>,
    ) -> Result<(), FormatError> {
        if current == UNLIMITED_LENGTH {
            return Err(FormatError::DatasetDimensionUnlimited { dimension });
        }
        if let Some(maximum) = maximum.and_then(MaxExtent::size)
            && maximum < current
        {
            return Err(FormatError::DataspaceMaximumTooSmall {
                dimension,
                current,
                maximum,
            });
        }
        Ok(())
    }
}

/// The maximum size of one dimension of a dataspace.
///
/// A dataspace message stores a maximum size for each dimension, and the special "unlimited
/// size" marks a dimension the data may expand along indefinitely. The maximum sizes are
/// defined in "The Dataspace Message" of the [format specification, version 4.0][spec]. The C
/// library calls the unlimited size `H5S_UNLIMITED`.
///
/// A finite extent has a size below [`u64::MAX`], and [`MaxExtent::unlimited`] represents an
/// unbounded dimension. Finite extents are ordered by size, and every finite extent is less
/// than [`MaxExtent::unlimited`].
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{FormatError, MaxExtent};
///
/// // A dataset that grows along its first dimension and keeps three columns.
/// let maxshape = [MaxExtent::unlimited(), MaxExtent::fixed(3)?];
/// assert!(maxshape[0].is_unlimited());
/// assert_eq!(maxshape[0].size(), None);
/// assert_eq!(maxshape[1].size(), Some(3));
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_simple
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MaxExtent(u64);

impl MaxExtent {
    /// Creates an unlimited maximum extent for a dimension that grows without bound.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self(UNLIMITED_LENGTH)
    }

    /// Creates a finite maximum extent of `size` elements.
    ///
    /// [`u64::MAX`] is reserved for [`Self::unlimited`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidMaxExtent`] if `size` is [`u64::MAX`].
    pub const fn fixed(size: u64) -> Result<Self, FormatError> {
        if size == UNLIMITED_LENGTH {
            Err(FormatError::InvalidMaxExtent)
        } else {
            Ok(Self(size))
        }
    }

    /// Returns the number of elements the dimension reaches at most, or `None` for a
    /// dimension that grows without bound.
    #[must_use]
    pub const fn size(self) -> Option<u64> {
        if self.0 == UNLIMITED_LENGTH {
            None
        } else {
            Some(self.0)
        }
    }

    /// Returns `true` if the dimension grows without bound.
    #[must_use]
    pub const fn is_unlimited(self) -> bool {
        self.0 == UNLIMITED_LENGTH
    }
}

/// Internal shape mutations and size calculations for [`Dataspace`].
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait DataspaceExt {
    /// Sets the size of the first dimension to `current`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceHasNoDimensions`] for a scalar or null dataspace,
    /// [`FormatError::DatasetDimensionUnlimited`] if `current` is [`u64::MAX`], or
    /// [`FormatError::DataspaceMaximumTooSmall`] if `current` exceeds the explicit maximum.
    fn set_first_dimension(&mut self, current: u64) -> Result<(), FormatError>;

    /// Returns the explicit maximum dimensions if any dimension can grow past its current size.
    ///
    /// Returns `None` when the dataspace omits maximum dimensions or every maximum equals its
    /// current dimension.
    fn extensible_max_dimensions(&self) -> Option<&[MaxExtent]>;

    /// Returns the number of elements in the dataspace as an [`ElementCount`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceElementCountOverflow`] if the product of the current
    /// dimensions exceeds [`u64::MAX`].
    fn element_count(&self) -> Result<ElementCount, FormatError>;

    /// Returns the total byte length of the dataspace for elements of `element_size` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceElementCountOverflow`] if the element count overflows,
    /// or [`FormatError::OffsetOverflow`] if the byte length exceeds [`u64::MAX`].
    fn byte_length(&self, element_size: ElementSize) -> Result<ByteLength, FormatError>;
}

impl DataspaceExt for Dataspace {
    fn set_first_dimension(&mut self, current: u64) -> Result<(), FormatError> {
        let maximum = self
            .max_dimensions
            .as_ref()
            .and_then(|maxima| maxima.first())
            .copied();
        let first =
            self.dimensions
                .first_mut()
                .ok_or_else(|| FormatError::DataspaceHasNoDimensions {
                    space_type: self.space_type.type_byte(),
                })?;
        Self::require_dimension(0, current, maximum)?;
        *first = current;
        Ok(())
    }

    fn extensible_max_dimensions(&self) -> Option<&[MaxExtent]> {
        let max_dims = self.max_dimensions.as_deref()?;
        let fixed_at_current = max_dims
            .iter()
            .zip(&self.dimensions)
            .all(|(max, &dim)| max.size() == Some(dim));
        (!fixed_at_current).then_some(max_dims)
    }

    fn element_count(&self) -> Result<ElementCount, FormatError> {
        self.num_elements().map(ElementCount::new)
    }

    fn byte_length(&self, element_size: ElementSize) -> Result<ByteLength, FormatError> {
        let count = self.element_count()?;
        element_size
            .byte_length(count)
            .ok_or(FormatError::OffsetOverflow {
                offset: count.get(),
                length: element_size.get(),
            })
    }
}

/// Version 2 wire encoding for [`DataspaceType`].
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait DataspaceTypeExt {
    /// Returns the version 2 dataspace message type byte for this kind.
    fn type_byte(self) -> u8;
}

impl DataspaceTypeExt for DataspaceType {
    #[inline]
    fn type_byte(self) -> u8 {
        match self {
            Self::Scalar => TYPE_SCALAR,
            Self::Simple => TYPE_SIMPLE,
            Self::Null => TYPE_NULL,
        }
    }
}

/// Creates a [`MaxExtent`] from a decoded dimension maximum length.
///
/// Maps [`u64::MAX`] to [`MaxExtent::unlimited`] and every smaller value to a finite extent.
/// Workspace crates import this function from the hidden `__private` module, outside the
/// supported public API.
pub const fn max_extent_from_length(length: u64) -> MaxExtent {
    MaxExtent(length)
}

// "The Dataspace Message" of the format specification, version 4.0, defines the version 2 dataspace type codes.
const TYPE_SCALAR: u8 = 0;
const TYPE_SIMPLE: u8 = 1;
const TYPE_NULL: u8 = 2;

// `H5S_UNLIMITED` is `HSIZE_UNDEF` (`UINT64_MAX`) in `H5Spublic.h` and `H5public.h`, HDF5 2.2.0.
const UNLIMITED_LENGTH: u64 = u64::MAX;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_count_and_byte_length_compute_exact_sizes_and_report_overflow() {
        let space = Dataspace::simple(vec![3, 5], None).unwrap();
        let size = ElementSize::new(4).unwrap();
        assert_eq!(space.element_count(), Ok(ElementCount::new(15)));
        assert_eq!(space.byte_length(size), Ok(ByteLength::new(60)));

        let max_space = Dataspace::simple(vec![u64::MAX / 3, 3], None).unwrap();
        assert_eq!(
            max_space.byte_length(size),
            Err(FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 4,
            })
        );
    }

    #[test]
    fn extensible_max_dimensions_skips_a_maximum_at_the_current_shape() {
        let fixed = Dataspace::simple(
            vec![4, 6],
            Some(vec![
                MaxExtent::fixed(4).unwrap(),
                MaxExtent::fixed(6).unwrap(),
            ]),
        )
        .unwrap();
        assert_eq!(fixed.extensible_max_dimensions(), None);

        let none = Dataspace::simple(vec![4, 6], None).unwrap();
        assert_eq!(none.extensible_max_dimensions(), None);

        let grown = Dataspace::simple(
            vec![4, 6],
            Some(vec![MaxExtent::fixed(4).unwrap(), MaxExtent::unlimited()]),
        )
        .unwrap();
        assert_eq!(
            grown.extensible_max_dimensions(),
            Some(&[MaxExtent::fixed(4).unwrap(), MaxExtent::unlimited()][..])
        );
    }

    #[rstest::rstest]
    #[case::scalar(Dataspace::scalar(), TYPE_SCALAR)]
    #[case::null(Dataspace::null(), TYPE_NULL)]
    fn updating_a_missing_dimension_reports_the_dataspace_kind(
        #[case] mut dataspace: Dataspace,
        #[case] space_type: u8,
    ) {
        assert_eq!(
            dataspace.set_first_dimension(1).unwrap_err(),
            FormatError::DataspaceHasNoDimensions { space_type }
        );
    }

    #[test]
    fn updating_the_first_dimension_preserves_the_shape_on_error() {
        let mut shape = Dataspace::simple(
            vec![3, 4],
            Some(vec![MaxExtent::fixed(5).unwrap(), MaxExtent::unlimited()]),
        )
        .unwrap();
        assert_eq!(
            shape.set_first_dimension(6).unwrap_err(),
            FormatError::DataspaceMaximumTooSmall {
                dimension: 0,
                current: 6,
                maximum: 5
            }
        );
        assert_eq!(shape.dimensions(), [3, 4]);
        shape.set_first_dimension(5).unwrap();
        assert_eq!(shape.dimensions(), [5, 4]);
    }
}
