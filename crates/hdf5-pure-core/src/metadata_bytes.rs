//! Immutable metadata bytes associated with physical file ranges.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Deref;

use crate::address::{BaseAddress, PhysicalAddress};
use crate::error::FormatError;
use crate::fallible_alloc;
use crate::region::{FileRange, FileRegion};

/// Immutable bytes associated with a checked physical file range.
///
/// The byte count equals the range length. Cloning shares the backing bytes. An owned allocation
/// remains valid until its last owner is dropped. The caller supplies the bytes' physical
/// position. Source identity and revision are unchecked. Separate reads of a mutable source may
/// observe different revisions.
///
/// # Examples
///
/// Borrow a slice:
///
/// ```
/// use hdf5_pure_core::MetadataBytes;
///
/// let data = [1, 2, 3, 4];
/// let bytes = MetadataBytes::from_slice(512, &data)?;
/// assert_eq!(bytes.offset(), 512);
/// assert_eq!(bytes.as_ref(), &[1, 2, 3, 4]);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
///
/// Transfer a vector and share its bytes through another owner:
///
/// ```
/// use hdf5_pure_core::MetadataBytes;
///
/// let bytes = MetadataBytes::from_vec(512, vec![1, 2, 3])?;
/// let retained = bytes.clone();
/// drop(bytes);
/// assert_eq!(retained.offset(), 512);
/// assert_eq!(retained.as_ref(), &[1, 2, 3]);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Debug)]
pub struct MetadataBytes<'a> {
    backing: MetadataBacking<'a>,
}

impl<'a> MetadataBytes<'a> {
    /// Borrows bytes whose first byte is at physical file position `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + bytes.len()` exceeds [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::MetadataBytes;
    ///
    /// let data = [1, 2, 3];
    /// let bytes = MetadataBytes::from_slice(512, &data)?;
    /// assert_eq!(bytes.offset(), 512);
    /// assert_eq!(bytes.as_ref(), &[1, 2, 3]);
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn from_slice(offset: u64, bytes: &'a [u8]) -> Result<Self, FormatError> {
        Self::borrowed(
            FileRange::new(PhysicalAddress::new(offset), bytes.len() as u64)?,
            bytes,
        )
    }

    /// Takes ownership of a vector whose first byte is at physical file position `offset`.
    ///
    /// Retains the vector's payload allocation. Clones share that allocation.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + bytes.len()` exceeds [`u64::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::MetadataBytes;
    ///
    /// let bytes = MetadataBytes::from_vec(512, vec![1, 2, 3])?;
    /// let retained = bytes.clone();
    /// drop(bytes);
    /// assert_eq!(retained.offset(), 512);
    /// assert_eq!(retained.as_ref(), &[1, 2, 3]);
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn from_vec(offset: u64, bytes: Vec<u8>) -> Result<Self, FormatError> {
        Self::owned(
            FileRange::new(PhysicalAddress::new(offset), bytes.len() as u64)?,
            bytes,
        )
    }

    /// Returns the physical file position of the first byte.
    #[inline]
    pub fn offset(&self) -> u64 {
        self.range().start().get()
    }

    /// Shares owned backing bytes independently of this owner's lifetime.
    ///
    /// Returns [`None`] for borrowed bytes. The returned owner has the same physical range
    /// and shares the entire backing allocation.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::MetadataBytes;
    ///
    /// let bytes = MetadataBytes::from_vec(512, vec![1, 2, 3])?;
    /// let retained: MetadataBytes<'static> = bytes.shared().unwrap();
    /// drop(bytes);
    /// assert_eq!(retained.as_ref(), &[1, 2, 3]);
    /// assert!(MetadataBytes::from_slice(0, &[4, 5])?.shared().is_none());
    /// # Ok::<(), hdf5_pure_core::FormatError>(())
    /// ```
    pub fn shared(&self) -> Option<MetadataBytes<'static>> {
        match &self.backing {
            MetadataBacking::Borrowed(_) => None,
            MetadataBacking::Shared { range, allocation } => Some(MetadataBytes {
                backing: MetadataBacking::Shared {
                    range: *range,
                    allocation: Arc::clone(allocation),
                },
            }),
        }
    }

    /// Returns the capacity of the owned backing allocation, or zero for borrowed bytes.
    ///
    /// Counts the vector's spare capacity as part of the allocation.
    pub fn retained_bytes(&self) -> usize {
        match &self.backing {
            MetadataBacking::Borrowed(_) => 0,
            MetadataBacking::Shared { allocation, .. } => allocation.capacity(),
        }
    }

    /// Returns the metadata bytes in a vector.
    ///
    /// Reuses the backing vector when this is its sole owner. Copies borrowed bytes and
    /// clones a vector shared with other owners.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AllocationFailed`] if reserving the output vector fails.
    pub fn into_vec(self) -> Result<Vec<u8>, FormatError> {
        match self.backing {
            MetadataBacking::Borrowed(region) => fallible_alloc::copy_slice(region.bytes()),
            MetadataBacking::Shared { allocation, .. } => match Arc::try_unwrap(allocation) {
                Ok(vec) => Ok(vec),
                Err(shared) => fallible_alloc::copy_slice(shared.as_slice()),
            },
        }
    }
}

impl AsRef<[u8]> for MetadataBytes<'_> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        match &self.backing {
            MetadataBacking::Borrowed(region) => region.bytes(),
            MetadataBacking::Shared { allocation, .. } => allocation.as_slice(),
        }
    }
}

impl Deref for MetadataBytes<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

/// Provides physical range operations and constructors for [`MetadataBytes`].
///
/// The trait's items are outside the supported API of [`MetadataBytes`]. The workspace crates
/// import the trait from the hidden `__private` module.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::{FileRange, MetadataBytesExt};
/// use hdf5_pure_core::{MetadataBytes, PhysicalAddress};
///
/// let data = [1, 2, 3, 4];
/// let range = FileRange::new(PhysicalAddress::new(512), 4)?;
/// let bytes = MetadataBytes::borrowed(range, &data)?;
/// let selected = bytes.region().subregion(FileRange::new(PhysicalAddress::new(513), 2)?)?;
/// let selected = MetadataBytes::from_region(selected);
/// assert_eq!(selected.as_ref(), &[2, 3]);
/// assert_eq!(selected.range().start().get(), 513);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
pub trait MetadataBytesExt<'a>: Sized {
    /// Associates borrowed bytes with their physical range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FileRegionLengthMismatch`] if the byte count differs from the
    /// range length.
    fn borrowed(range: FileRange, bytes: &'a [u8]) -> Result<Self, FormatError>;
    /// Associates a vector with its physical range, retaining its allocation.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::FileRegionLengthMismatch`] if the byte count differs from the
    /// range length.
    fn owned(range: FileRange, bytes: Vec<u8>) -> Result<Self, FormatError>;
    /// Wraps a checked region as borrowed metadata.
    fn from_region(region: FileRegion<'a>) -> Self;
    /// Returns the physical range associated with these bytes.
    fn range(&self) -> FileRange;
    /// Borrows the bytes and their checked physical range.
    fn region(&self) -> FileRegion<'_>;
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private range operation behind #[doc(hidden)] __private"
    )]
    fn with_range(self, range: FileRange) -> Result<Self, FormatError>;
}

impl<'a> MetadataBytesExt<'a> for MetadataBytes<'a> {
    fn borrowed(range: FileRange, bytes: &'a [u8]) -> Result<Self, FormatError> {
        Ok(Self::from_region(FileRegion::new(range, bytes)?))
    }

    fn owned(range: FileRange, bytes: Vec<u8>) -> Result<Self, FormatError> {
        let range = FileRegion::new(range, &bytes)?.range();
        Ok(Self {
            backing: MetadataBacking::Shared {
                range,
                allocation: Arc::new(bytes),
            },
        })
    }

    #[inline]
    fn from_region(region: FileRegion<'a>) -> Self {
        Self {
            backing: MetadataBacking::Borrowed(region),
        }
    }

    #[inline]
    fn range(&self) -> FileRange {
        match &self.backing {
            MetadataBacking::Borrowed(region) => region.range(),
            MetadataBacking::Shared { range, .. } => *range,
        }
    }

    #[inline]
    fn region(&self) -> FileRegion<'_> {
        FileRegion::from(self)
    }

    fn with_range(self, range: FileRange) -> Result<Self, FormatError> {
        if range.length() != self.len() as u64 {
            return Err(FormatError::FileRegionLengthMismatch {
                range_length: range.length(),
                bytes_length: self.len() as u64,
            });
        }
        Ok(Self {
            backing: match self.backing {
                MetadataBacking::Borrowed(region) => {
                    MetadataBacking::Borrowed(FileRegion::new(range, region.bytes())?)
                }
                MetadataBacking::Shared { allocation, .. } => {
                    MetadataBacking::Shared { range, allocation }
                }
            },
        })
    }
}

#[derive(Clone, Debug)]
enum MetadataBacking<'a> {
    Borrowed(FileRegion<'a>),
    Shared {
        range: FileRange,
        allocation: Arc<Vec<u8>>,
    },
}

/// A borrowed slice whose first byte has a known physical position.
///
/// Read offsets are relative to the slice's origin. Returned byte owners use physical ranges.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::MetadataFrame;
/// use hdf5_pure_core::PhysicalAddress;
///
/// let data = [1, 2, 3, 4];
/// let frame = MetadataFrame::new(PhysicalAddress::new(512), &data)?;
/// let bytes = frame.borrow_at(1, 2)?;
/// assert_eq!(bytes.as_ref(), &[2, 3]);
/// assert_eq!(bytes.offset(), 513);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct MetadataFrame<'a> {
    region: FileRegion<'a>,
}

impl<'a> MetadataFrame<'a> {
    /// Associates the slice's first byte with `origin`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the slice's physical end exceeds [`u64::MAX`].
    pub fn new(origin: PhysicalAddress, bytes: &'a [u8]) -> Result<Self, FormatError> {
        Ok(Self {
            region: FileRegion::new(FileRange::new(origin, bytes.len() as u64)?, bytes)?,
        })
    }

    /// Borrows the suffix of `bytes` beginning at `base` as a frame with `base` as its physical
    /// origin.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedSourceEof`] if `base` exceeds the length of `bytes`,
    /// or [`FormatError::OffsetOverflow`] if the resulting frame's physical end exceeds
    /// [`u64::MAX`].
    pub fn after_base(bytes: &'a [u8], base: BaseAddress) -> Result<Self, FormatError> {
        let offset = base.get();
        let suffix = usize::try_from(offset)
            .ok()
            .and_then(|start| bytes.get(start..))
            .ok_or(FormatError::UnexpectedSourceEof {
                expected: offset,
                available: bytes.len() as u64,
            })?;
        Self::new(PhysicalAddress::new(offset), suffix)
    }

    /// Returns the complete slice beginning at the frame's origin.
    #[inline]
    pub const fn bytes(self) -> &'a [u8] {
        self.region.bytes()
    }

    /// Returns the physical interval covered by the slice.
    #[inline]
    pub const fn range(self) -> FileRange {
        self.region.range()
    }

    /// Returns the physical position of the slice's first byte.
    #[inline]
    pub const fn origin(self) -> PhysicalAddress {
        self.region.range().start()
    }

    /// Borrows bytes at an offset relative to the slice's origin.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the physical start or end exceeds [`u64::MAX`],
    /// and [`FormatError::InsufficientRegion`] if the range extends outside the slice.
    pub fn borrow_at(self, offset: u64, length: u64) -> Result<MetadataBytes<'a>, FormatError> {
        let range = FileRange::new(self.origin().checked_add(offset)?, length)?;
        Ok(MetadataBytes::from_region(self.region.subregion(range)?))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{MetadataBytes, MetadataBytesExt as _, MetadataFrame};
    use crate::address::{BaseAddress, PhysicalAddress};
    use crate::error::FormatError;
    use crate::region::{FileRange, FileRegion};

    #[derive(Clone, Copy, Debug)]
    enum Backing {
        Borrowed,
        Shared,
    }

    #[rstest]
    #[case::borrowed(Backing::Borrowed)]
    #[case::shared(Backing::Shared)]
    fn with_range_preserves_bytes_pointer_and_backing(#[case] backing: Backing) {
        let data = [1, 2, 3, 4];
        let original = bytes(backing, 0, &data);
        let retained = original.clone();
        let range = FileRange::new(PhysicalAddress::new(512), 4).unwrap();
        let shifted = original.with_range(range).unwrap();
        assert_eq!(shifted.range(), range);
        assert_eq!(shifted.as_ref(), data);
        assert_eq!(shifted.as_ptr(), retained.as_ptr());
        assert_eq!(shifted.retained_bytes(), retained.retained_bytes());
        match (&shifted.backing, &retained.backing) {
            (
                super::MetadataBacking::Shared {
                    allocation: left, ..
                },
                super::MetadataBacking::Shared {
                    allocation: right, ..
                },
            ) => assert!(alloc::sync::Arc::ptr_eq(left, right)),
            (super::MetadataBacking::Borrowed(_), super::MetadataBacking::Borrowed(_)) => {
                assert_eq!(shifted.as_ptr(), data.as_ptr());
            }
            _ => panic!("backing differs"),
        }
    }

    #[rstest]
    #[case::borrowed_short(Backing::Borrowed, 3)]
    #[case::borrowed_long(Backing::Borrowed, 5)]
    #[case::shared_short(Backing::Shared, 3)]
    #[case::shared_long(Backing::Shared, 5)]
    fn with_range_rejects_length_mismatch(#[case] backing: Backing, #[case] length: u64) {
        let original = bytes(backing, 0, &[1, 2, 3, 4]);
        assert_eq!(
            original
                .with_range(FileRange::new(PhysicalAddress::new(512), length).unwrap())
                .unwrap_err(),
            FormatError::FileRegionLengthMismatch {
                range_length: length,
                bytes_length: 4
            }
        );
    }

    fn bytes(backing: Backing, start: u64, data: &[u8]) -> MetadataBytes<'_> {
        let range = FileRange::new(PhysicalAddress::new(start), data.len() as u64).unwrap();
        match backing {
            Backing::Borrowed => MetadataBytes::borrowed(range, data).unwrap(),
            Backing::Shared => MetadataBytes::owned(range, data.to_vec()).unwrap(),
        }
    }

    #[rstest]
    #[case::borrowed(Backing::Borrowed)]
    #[case::shared(Backing::Shared)]
    fn clone_reuses_backing_and_preserves_physical_range(#[case] backing: Backing) {
        let data = [1, 2, 3, 4];
        let original = bytes(backing, u64::MAX - 4, &data);
        let cloned = original.clone();
        assert_eq!(cloned.as_ref(), data);
        assert_eq!(cloned.range(), original.range());
        assert_eq!(cloned.as_ref().as_ptr(), original.as_ref().as_ptr());
        assert_eq!(FileRegion::from(&cloned), original.region());
        if matches!(backing, Backing::Borrowed) {
            assert_eq!(original.as_ref().as_ptr(), data.as_ptr());
        }
    }

    #[rstest]
    #[case::borrowed(Backing::Borrowed)]
    #[case::shared(Backing::Shared)]
    fn empty_owner_preserves_its_physical_position(#[case] backing: Backing) {
        let owner = bytes(backing, u64::MAX, &[]);
        let cloned = owner.clone();
        assert_eq!(cloned.as_ref(), &[]);
        assert_eq!(cloned.range().start().get(), u64::MAX);
        assert_eq!(cloned.range().length(), 0);
        assert_eq!(
            cloned.region().subregion(cloned.range()).unwrap(),
            owner.region()
        );
    }

    #[test]
    fn into_vec_reuses_unique_shared_allocation_and_copies_borrowed_or_aliased() {
        let mut data = Vec::with_capacity(64);
        data.extend_from_slice(&[1, 2, 3, 4]);
        let ptr = data.as_ptr();
        let cap = data.capacity();
        let unique = MetadataBytes::from_vec(512, data).unwrap();
        let moved = unique.into_vec().unwrap();
        assert_eq!(moved, [1, 2, 3, 4]);
        assert_eq!(moved.as_ptr(), ptr);
        assert_eq!(moved.capacity(), cap);

        let shared = MetadataBytes::from_vec(512, moved).unwrap();
        let alias = shared.clone();
        let copied = shared.into_vec().unwrap();
        assert_eq!(copied, [1, 2, 3, 4]);
        assert_ne!(copied.as_ptr(), alias.as_ptr());
        assert_eq!(copied.capacity(), 4);
        assert_eq!(alias.as_ref(), &[1, 2, 3, 4]);

        let raw = [5u8, 6, 7];
        let borrowed = MetadataBytes::from_slice(0, &raw).unwrap();
        let copied_borrowed = borrowed.into_vec().unwrap();
        assert_eq!(copied_borrowed, [5, 6, 7]);
        assert_eq!(copied_borrowed.capacity(), 3);
    }

    #[test]
    fn owned_bytes_retain_the_vector_allocation() {
        let mut data = Vec::with_capacity(64);
        data.extend_from_slice(&[1, 2, 3, 4]);
        let ptr = data.as_ptr();
        let range = FileRange::new(PhysicalAddress::new(512), 4).unwrap();
        let bytes = MetadataBytes::owned(range, data).unwrap();
        assert_eq!(bytes.as_ref(), &[1, 2, 3, 4]);
        assert_eq!(bytes.as_ref().as_ptr(), ptr);
    }

    #[rstest]
    #[case::borrowed_short(Backing::Borrowed, 5)]
    #[case::borrowed_long(Backing::Borrowed, 3)]
    #[case::shared_short(Backing::Shared, 5)]
    #[case::shared_long(Backing::Shared, 3)]
    fn construction_rejects_extent_disagreement(#[case] backing: Backing, #[case] length: u64) {
        let range = FileRange::new(PhysicalAddress::new(512), length).unwrap();
        let data = [1, 2, 3, 4];
        let err = match backing {
            Backing::Borrowed => MetadataBytes::borrowed(range, &data),
            Backing::Shared => MetadataBytes::owned(range, data.to_vec()),
        }
        .unwrap_err();
        assert_eq!(
            err,
            FormatError::FileRegionLengthMismatch {
                range_length: length,
                bytes_length: 4,
            }
        );
    }

    #[rstest]
    #[case::borrowed(Backing::Borrowed)]
    #[case::shared(Backing::Shared)]
    fn nested_subregions_borrow_the_selected_bytes(#[case] backing: Backing) {
        let data = [1, 2, 3, 4, 5, 6];
        let original = bytes(backing, u64::MAX - 6, &data);
        let middle = original
            .region()
            .subregion(FileRange::new(PhysicalAddress::new(u64::MAX - 5), 4).unwrap())
            .unwrap();
        let nested = middle
            .subregion(FileRange::new(PhysicalAddress::new(u64::MAX - 4), 2).unwrap())
            .unwrap();
        assert_eq!(
            nested.bytes().as_ptr(),
            original.as_ref().get(2..).unwrap().as_ptr()
        );
        assert_eq!(nested.bytes(), &[3, 4]);
        assert_eq!(nested.range().start().get(), u64::MAX - 4);
        assert_eq!(nested.range().length(), 2);
    }

    #[test]
    fn shared_owners_and_borrowed_regions_can_be_read_on_another_thread() {
        let owner = MetadataBytes::from_vec(512, vec![1, 2, 3, 4]).unwrap();
        let selected = owner
            .region()
            .subregion(FileRange::new(PhysicalAddress::new(513), 2).unwrap())
            .unwrap();
        let retained = owner.shared().unwrap();
        std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    assert_eq!(selected.bytes(), &[2, 3]);
                    assert_eq!(retained.as_ref(), &[1, 2, 3, 4]);
                })
                .join()
                .unwrap();
        });
    }

    #[rstest]
    #[case::empty_start(512, 0, &[])]
    #[case::whole(512, 4, &[1, 2, 3, 4])]
    #[case::empty_end(516, 0, &[])]
    fn subregions_include_both_empty_endpoints(
        #[case] start: u64,
        #[case] length: u64,
        #[case] expected: &[u8],
    ) {
        let original = bytes(Backing::Shared, 512, &[1, 2, 3, 4]);
        let required = FileRange::new(PhysicalAddress::new(start), length).unwrap();
        let selected = original.region().subregion(required).unwrap();
        assert_eq!(selected.bytes(), expected);
        assert_eq!(selected.range(), required);
    }

    #[rstest]
    #[case::before(511, 1)]
    #[case::after(516, 1)]
    #[case::partial(515, 2)]
    fn subregions_reject_ranges_outside_the_owner(#[case] start: u64, #[case] length: u64) {
        let original = bytes(Backing::Shared, 512, &[1, 2, 3, 4]);
        let required = FileRange::new(PhysicalAddress::new(start), length).unwrap();
        assert_eq!(
            original.region().subregion(required).unwrap_err(),
            FormatError::InsufficientRegion {
                required_start: start,
                required_length: length,
                provided_start: 512,
                provided_length: 4,
            }
        );
    }

    #[rstest]
    #[case::zero(0)]
    #[case::userblock(512)]
    #[case::above_32_bits(1_u64 << 40)]
    fn frame_resolves_its_origin_once_and_borrows_local_bytes(#[case] origin: u64) {
        let data = [1, 2, 3, 4];
        let frame = MetadataFrame::new(PhysicalAddress::new(origin), &data).unwrap();
        let selected = frame.borrow_at(1, 2).unwrap();
        assert_eq!(frame.origin().get(), origin);
        assert_eq!(selected.range().start().get(), origin + 1);
        assert_eq!(selected.as_ref(), &[2, 3]);
        assert_eq!(selected.as_ref().as_ptr(), data.get(1..).unwrap().as_ptr());
    }

    #[test]
    fn frame_rejects_a_physical_extent_overflow() {
        assert_eq!(
            MetadataFrame::new(PhysicalAddress::new(u64::MAX), &[1]).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            }
        );
    }

    #[test]
    fn frame_rejects_a_read_outside_its_extent() {
        let frame = MetadataFrame::new(PhysicalAddress::new(512), &[1, 2]).unwrap();
        assert_eq!(
            frame.borrow_at(1, 2).unwrap_err(),
            FormatError::InsufficientRegion {
                required_start: 513,
                required_length: 2,
                provided_start: 512,
                provided_length: 2,
            }
        );
    }

    #[test]
    fn frame_rejects_origin_resolution_overflow() {
        let frame = MetadataFrame::new(PhysicalAddress::new(u64::MAX), &[]).unwrap();
        assert_eq!(
            frame.borrow_at(1, 0).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            }
        );
    }

    #[test]
    fn frame_after_base_borrows_suffix_and_rejects_short_buffers() {
        let data = [10u8, 20, 30, 40, 50];
        let zero = MetadataFrame::after_base(&data, BaseAddress::ZERO).unwrap();
        assert_eq!(zero.origin(), PhysicalAddress::new(0));
        assert_eq!(zero.bytes(), &data);
        assert_eq!(zero.bytes().as_ptr(), data.as_ptr());

        let shifted = MetadataFrame::after_base(&data, BaseAddress::new(2)).unwrap();
        assert_eq!(shifted.origin(), PhysicalAddress::new(2));
        assert_eq!(shifted.bytes(), &[30, 40, 50]);
        assert_eq!(shifted.bytes().as_ptr(), data[2..].as_ptr());

        let at_end = MetadataFrame::after_base(&data, BaseAddress::new(5)).unwrap();
        assert_eq!(at_end.origin(), PhysicalAddress::new(5));
        assert_eq!(at_end.bytes(), &[]);

        assert_eq!(
            MetadataFrame::after_base(&data, BaseAddress::new(6)).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 6,
                available: 5,
            }
        );
        assert_eq!(
            MetadataFrame::after_base(&data, BaseAddress::new(u64::MAX)).unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: u64::MAX,
                available: 5,
            }
        );
    }
}
