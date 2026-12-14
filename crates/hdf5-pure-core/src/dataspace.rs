use crate::error::FormatError;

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

pub const fn max_extent_from_length(length: u64) -> MaxExtent {
    MaxExtent(length)
}

// `H5S_UNLIMITED` is `HSIZE_UNDEF` (`UINT64_MAX`) in `H5Spublic.h` and `H5public.h`, HDF5 2.2.0.
const UNLIMITED_LENGTH: u64 = u64::MAX;
