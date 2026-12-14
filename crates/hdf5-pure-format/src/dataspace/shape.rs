use alloc::vec::Vec;

use hdf5_pure_core::__private::{ByteLength, ElementCount, ElementSize};
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MaxExtent;

/// Type of dataspace.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DataspaceType {
    /// Scalar (single element).
    Scalar,
    /// Simple (N-dimensional array).
    Simple,
    /// Null (no data).
    Null,
}

/// The shape of a dataset or attribute.
///
/// A simple dataspace has one to 255 dimensions. Each current dimension is finite
/// and at most its maximum. Scalar and null dataspaces have rank zero.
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
    /// use hdf5_pure_format::{
    ///     __private::{Dataspace, DataspaceExt},
    ///     FormatError, MaxExtent,
    /// };
    ///
    /// let maxima = vec![MaxExtent::unlimited(), MaxExtent::fixed(3)?];
    /// let mut space = Dataspace::simple(vec![0, 3], Some(maxima))?;
    /// assert!(space.is_empty());
    /// space.set_first_dimension(2)?;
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

    #[expect(
        clippy::cast_possible_truncation,
        reason = "construction bounds the number of dimensions to one byte and resizing preserves it"
    )]
    #[must_use]
    pub fn rank(&self) -> u8 {
        self.dimensions.len() as u8
    }

    /// Returns the current size of each dimension in storage order.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    /// Returns the explicit maximum sizes, or [`None`] if the shape omits them.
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

pub trait DataspaceExt {
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceHasNoDimensions`] for a scalar or null dataspace,
    /// [`FormatError::DatasetDimensionUnlimited`] if `current` is [`u64::MAX`], or
    /// [`FormatError::DataspaceMaximumTooSmall`] if `current` exceeds the explicit maximum.
    fn set_first_dimension(&mut self, current: u64) -> Result<(), FormatError>;

    fn extensible_max_dimensions(&self) -> Option<&[MaxExtent]>;

    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceElementCountOverflow`] if the product of the current
    /// dimensions exceeds [`u64::MAX`].
    fn element_count(&self) -> Result<ElementCount, FormatError>;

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

pub trait DataspaceTypeExt {
    fn type_byte(self) -> u8;
}

impl DataspaceTypeExt for DataspaceType {
    fn type_byte(self) -> u8 {
        match self {
            DataspaceType::Scalar => TYPE_SCALAR,
            DataspaceType::Simple => TYPE_SIMPLE,
            DataspaceType::Null => TYPE_NULL,
        }
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_simple`, version 4.0, defines the version 2 dataspace type codes.
const TYPE_SCALAR: u8 = 0;
const TYPE_SIMPLE: u8 = 1;
const TYPE_NULL: u8 = 2;

// `H5S_UNLIMITED` is `HSIZE_UNDEF` (`UINT64_MAX`) in `H5Spublic.h` and `H5public.h`, HDF5 2.2.0.
const UNLIMITED_LENGTH: u64 = u64::MAX;

#[cfg(test)]
mod tests {
    use core::hash::{Hash, Hasher};
    use std::hash::DefaultHasher;

    use super::*;

    #[test]
    fn scalar_and_null_distinguish_cardinality_and_emptiness() {
        const SCALAR: Dataspace = Dataspace::scalar();
        const NULL: Dataspace = Dataspace::null();

        assert_eq!(SCALAR.space_type(), DataspaceType::Scalar);
        assert_eq!(SCALAR.rank(), 0);
        assert!(SCALAR.dimensions().is_empty());
        assert_eq!(SCALAR.max_dimensions(), None);
        assert_eq!(SCALAR.unlimited_dimensions(), 0);
        assert!(!SCALAR.is_empty());
        assert_eq!(SCALAR.num_elements(), Ok(1));

        assert_eq!(NULL.space_type(), DataspaceType::Null);
        assert_eq!(NULL.rank(), 0);
        assert!(NULL.dimensions().is_empty());
        assert_eq!(NULL.max_dimensions(), None);
        assert_eq!(NULL.unlimited_dimensions(), 0);
        assert!(NULL.is_empty());
        assert_eq!(NULL.num_elements(), Ok(0));
    }

    #[test]
    fn dataspace_type_hashes_consistently_with_equality() {
        for kind in [
            DataspaceType::Scalar,
            DataspaceType::Simple,
            DataspaceType::Null,
        ] {
            let mut left = DefaultHasher::new();
            kind.hash(&mut left);
            let mut right = DefaultHasher::new();
            kind.hash(&mut right);
            assert_eq!(left.finish(), right.finish());
        }
    }

    #[rstest::rstest]
    #[case::scalar_with_rank(DataspaceType::Scalar, vec![1], FormatError::InvalidDataspaceRank { space_type: TYPE_SCALAR, rank: 1 })]
    #[case::null_with_rank(DataspaceType::Null, vec![2, 3], FormatError::InvalidDataspaceRank { space_type: TYPE_NULL, rank: 2 })]
    #[case::simple_rank_zero(DataspaceType::Simple, vec![], FormatError::InvalidDataspaceRank { space_type: TYPE_SIMPLE, rank: 0 })]
    fn new_rejects_mismatched_space_type_and_rank(
        #[case] space_type: DataspaceType,
        #[case] dimensions: Vec<u64>,
        #[case] expected: FormatError,
    ) {
        assert_eq!(Dataspace::new(space_type, dimensions, None), Err(expected));
    }

    #[test]
    fn simple_validates_maxima_length_and_bounds() {
        assert_eq!(
            Dataspace::simple(vec![3, 5], Some(vec![MaxExtent::unlimited()])),
            Err(FormatError::InvalidDataspaceDimensionCount {
                rank: 2,
                dimensions: 2,
                maximum_dimensions: Some(1),
            })
        );
        assert_eq!(
            Dataspace::simple(vec![3, u64::MAX], None),
            Err(FormatError::DatasetDimensionUnlimited { dimension: 1 })
        );
        assert_eq!(
            Dataspace::simple(
                vec![3, 5],
                Some(vec![
                    MaxExtent::fixed(4).unwrap(),
                    MaxExtent::fixed(2).unwrap(),
                ]),
            ),
            Err(FormatError::DataspaceMaximumTooSmall {
                dimension: 1,
                current: 5,
                maximum: 2,
            })
        );
        let space = Dataspace::simple(
            vec![3, 5],
            Some(vec![MaxExtent::unlimited(), MaxExtent::fixed(5).unwrap()]),
        )
        .unwrap();
        assert_eq!(space.rank(), 2);
        assert_eq!(space.dimensions(), &[3, 5]);
        assert_eq!(
            space.max_dimensions(),
            Some(&[MaxExtent::unlimited(), MaxExtent::fixed(5).unwrap()][..])
        );
        assert_eq!(space.unlimited_dimensions(), 1);
        assert!(!space.is_empty());
        assert_eq!(space.num_elements(), Ok(15));
    }

    #[rstest::rstest]
    #[case::zero(&[0], 0)]
    #[case::finite(&[3, 5], 15)]
    #[case::exact_limit(&[u64::MAX / 3, 3], u64::MAX)]
    #[case::zero_after_overflow(&[u64::MAX - 1, 2, 0], 0)]
    #[case::zero_before_overflow(&[0, u64::MAX - 1, 2], 0)]
    fn num_elements_preserves_zero_and_exact_products(
        #[case] dimensions: &[u64],
        #[case] expected: u64,
    ) {
        let space = Dataspace::simple(dimensions.to_vec(), None).unwrap();
        assert_eq!(space.is_empty(), expected == 0);
        assert_eq!(space.num_elements(), Ok(expected));
        assert_eq!(space.element_count(), Ok(ElementCount::new(expected)));
    }

    #[test]
    fn num_elements_reports_first_overflow() {
        let space = Dataspace::simple(vec![1 << 40, 1 << 40, 1 << 40], None).unwrap();
        assert_eq!(
            space.num_elements(),
            Err(FormatError::DataspaceElementCountOverflow {
                count: 1 << 40,
                dimension: 1 << 40,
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

    #[test]
    fn simple_dataspace_accepts_rank_255_and_rejects_rank_256() {
        assert_eq!(Dataspace::simple(vec![1; 255], None).unwrap().rank(), 255);
        assert_eq!(
            Dataspace::simple(vec![1; 256], None).unwrap_err(),
            FormatError::DatasetRankUnsupported {
                rank: 256,
                maximum: 255
            }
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
