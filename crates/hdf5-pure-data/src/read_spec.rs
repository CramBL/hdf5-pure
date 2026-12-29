//! Dataset storage, shape, filters, fill values, and stored element sizes for raw reads.

use alloc::vec::Vec;
use core::num::NonZeroU32;
use core::num::NonZeroU64;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::__private::ElementSize;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::{Datatype, FormatError, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    ChunkIndexLayout, ChunkedLayoutFlags, DataLayout, FilterPipeline, Narrow as _,
};

use crate::fill_value::FillPattern;

/// The storage and element geometry of a raw dataset read.
///
/// Construction derives the stored element size from the datatype and selected offset width.
/// The reader resolves file addresses with its file context.
#[derive(Clone, Copy, Debug)]
pub struct RawReadSpec<'a> {
    /// Storage properties after dataset-level consistency has been established.
    storage: RawReadStorage<'a>,
    /// The dataset's shape, which fixes how many elements the read produces.
    dataspace: &'a Dataspace,
    /// The datatype used to interpret stored elements and select filter scalar types.
    datatype: &'a Datatype,
    /// The filter pipeline stored bytes passed through, if any.
    pipeline: Option<&'a FilterPipeline>,
    /// What storage that was never allocated reads as.
    fill: FillPattern<'a>,
    /// Logical dataset byte length derived from the dataspace and datatype.
    byte_len: DatasetByteLen,
    /// Stored bytes per element at the selected file offset width.
    element_size: NonZeroU32,
}

impl<'a> RawReadSpec<'a> {
    /// Parses dataset properties with eight-byte heap addresses for test fixtures.
    ///
    /// For allocated compact and contiguous storage, construction compares the
    /// storage extent with the byte length implied by the dataspace and datatype.
    /// [`RawReadStorage`] has no field for a contiguous extent, so downstream
    /// readers cannot use an unchecked extent after construction succeeds.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::parse_with_offset_width`].
    pub fn parse(
        layout: &'a DataLayout,
        dataspace: &'a Dataspace,
        datatype: &'a Datatype,
        pipeline: Option<&'a FilterPipeline>,
        fill: FillPattern<'a>,
    ) -> Result<Self, FormatError> {
        Self::parse_with_offset_width(
            layout,
            dataspace,
            datatype,
            pipeline,
            fill,
            OffsetWidth::Eight,
        )
    }

    /// Parses stored element geometry and allocated storage extents at `offset_width`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LengthTooLarge`] if an array size exceeds its four-byte field,
    /// [`FormatError::DataspaceElementCountOverflow`] if the dataspace element count overflows
    /// [`u64`], [`FormatError::OffsetOverflow`] if the logical dataset byte count exceeds
    /// [`u64::MAX`], or [`FormatError::LogicalDataSizeMismatch`] if nonempty compact or allocated
    /// contiguous storage differs from the logical byte count.
    pub fn parse_with_offset_width(
        layout: &'a DataLayout,
        dataspace: &'a Dataspace,
        datatype: &'a Datatype,
        pipeline: Option<&'a FilterPipeline>,
        fill: FillPattern<'a>,
        offset_width: OffsetWidth,
    ) -> Result<Self, FormatError> {
        let element_size = datatype.stored_size(offset_width)?;
        let byte_len = DatasetByteLen::parse(dataspace, element_size.get())?;
        let storage = RawReadStorage::parse(layout, byte_len, !dataspace.is_empty())?;
        Ok(Self {
            storage,
            dataspace,
            datatype,
            pipeline,
            fill,
            byte_len,
            element_size,
        })
    }

    /// Builds an unchecked spec for tests that drive malformed metadata farther down the read
    /// stack.
    ///
    /// Production readers use [`Self::parse_with_offset_width`].
    pub fn plain(layout: &'a DataLayout, dataspace: &'a Dataspace, datatype: &'a Datatype) -> Self {
        let element_size = datatype
            .stored_size(OffsetWidth::Eight)
            .unwrap_or(NonZeroU32::MIN);
        Self {
            storage: RawReadStorage::plain(layout),
            dataspace,
            datatype,
            pipeline: None,
            fill: FillPattern::ZERO,
            element_size,
            byte_len: DatasetByteLen(ByteLength::new(
                dataspace
                    .num_elements()
                    .unwrap_or(u64::MAX)
                    .saturating_mul(NonZeroU64::from(element_size).get()),
            )),
        }
    }

    /// Returns the stored element width established during construction.
    ///
    /// # Errors
    ///
    /// Never returns an error because construction establishes a nonzero element width.
    #[inline]
    pub const fn element_size(&self) -> Result<NonZeroU32, FormatError> {
        Ok(self.element_size)
    }

    /// Returns the stored element width for a materialized host buffer.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the element width exceeds the
    /// target's [`usize`] range.
    pub fn element_size_usize(&self) -> Result<NonZeroUsize, FormatError> {
        self.element_size()?.narrow()
    }

    /// Returns the dataset's storage layout.
    #[inline]
    pub const fn storage(&self) -> RawReadStorage<'a> {
        self.storage
    }

    /// Returns the dataset's dataspace.
    #[inline]
    pub const fn dataspace(&self) -> &'a Dataspace {
        self.dataspace
    }

    /// Returns the dataset's datatype.
    #[inline]
    pub const fn datatype(&self) -> &'a Datatype {
        self.datatype
    }

    /// Returns the filter pipeline applied to stored chunks, if any.
    #[inline]
    pub const fn pipeline(&self) -> Option<&'a FilterPipeline> {
        self.pipeline
    }

    /// Returns the fill pattern for unallocated storage.
    #[inline]
    pub const fn fill(&self) -> FillPattern<'a> {
        self.fill
    }

    /// Returns the logical dataset byte length.
    #[inline]
    pub(crate) const fn dataset_byte_len(&self) -> DatasetByteLen {
        self.byte_len
    }

    /// Returns the logical dataset byte length narrowed to [`usize`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the byte length exceeds [`usize::MAX`].
    pub fn byte_len(&self) -> Result<usize, FormatError> {
        self.byte_len.to_usize()
    }

    /// Returns the logical dataset byte length as a [`u64`].
    #[inline]
    pub const fn byte_len_u64(&self) -> u64 {
        self.byte_len.get()
    }

    /// Returns fill bytes for a dataset whose storage is unallocated.
    ///
    /// For a zero-element dataset, returns an empty vector without consulting the fill pattern.
    /// Checks the datatype element size and total buffer size before returning.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnreadableFillValue`] if the output is nonempty and the fill pattern
    /// is unreadable, [`FormatError::ZeroSizedDatatype`] if the datatype occupies zero bytes per
    /// element, and [`FormatError::ValueTooLargeForPlatform`] if the element size or total byte
    /// length exceeds [`usize::MAX`].
    pub fn unallocated_buffer(&self) -> Result<Vec<u8>, FormatError> {
        let _ = self.element_size_usize()?;
        let total = self.byte_len.to_usize()?;
        if total == 0 {
            Ok(Vec::new())
        } else {
            self.fill.buffer(total)
        }
    }
}

/// Storage facts that remain after [`RawReadSpec::parse_with_offset_width`] establishes the
/// dataset-level extent invariant.
///
/// The raw contiguous `size` is deliberately absent. Construction returns an
/// allocated contiguous variant only when that size equals the dataset's logical
/// byte length. Downstream readers therefore have no unchecked storage extent.
#[derive(Clone, Copy, Debug)]
pub enum RawReadStorage<'a> {
    Compact {
        data: &'a [u8],
    },
    Contiguous {
        address: RelativeAddress,
    },
    ContiguousUnallocated,
    Chunked {
        flags: ChunkedLayoutFlags,
        chunk_dimensions: &'a [u64],
        index: ChunkIndexLayout,
    },
    Virtual,
}

impl<'a> RawReadStorage<'a> {
    fn parse(
        layout: &'a DataLayout,
        byte_len: DatasetByteLen,
        has_elements: bool,
    ) -> Result<Self, FormatError> {
        Ok(match layout {
            DataLayout::Compact { data } => {
                if has_elements {
                    byte_len.require_storage_extent(data.len().to_u64())?;
                }
                Self::Compact { data }
            }
            DataLayout::Contiguous {
                address: Some(address),
                size,
            } => {
                if has_elements {
                    byte_len.require_storage_extent(*size)?;
                }
                Self::Contiguous { address: *address }
            }
            DataLayout::Contiguous { address: None, .. } => Self::ContiguousUnallocated,
            DataLayout::Chunked {
                flags,
                chunk_dimensions,
                index,
            } => Self::Chunked {
                flags: *flags,
                chunk_dimensions,
                index: *index,
            },
            DataLayout::Virtual => Self::Virtual,
        })
    }

    fn plain(layout: &'a DataLayout) -> Self {
        match layout {
            DataLayout::Compact { data } => Self::Compact { data },
            DataLayout::Contiguous {
                address: Some(address),
                ..
            } => Self::Contiguous { address: *address },
            DataLayout::Contiguous { address: None, .. } => Self::ContiguousUnallocated,
            DataLayout::Chunked {
                flags,
                chunk_dimensions,
                index,
            } => Self::Chunked {
                flags: *flags,
                chunk_dimensions,
                index: *index,
            },
            DataLayout::Virtual => Self::Virtual,
        }
    }
}

/// Logical bytes implied by a dataset's dataspace and datatype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DatasetByteLen(ByteLength);

impl DatasetByteLen {
    /// Computes logical bytes from the dataspace's element count and stored element size.
    ///
    /// A zero element size has a zero byte length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DataspaceElementCountOverflow`] if the dataspace element count
    /// overflows [`u64`], or [`FormatError::OffsetOverflow`] if the byte length exceeds
    /// [`u64::MAX`].
    pub(crate) fn parse(dataspace: &Dataspace, element_size: u32) -> Result<Self, FormatError> {
        Ok(Self(match ElementSize::new(u64::from(element_size)) {
            Some(size) => dataspace.byte_length(size)?,
            None => ByteLength::new(0),
        }))
    }

    /// Returns the logical dataset length in bytes.
    pub(crate) const fn get(self) -> u64 {
        self.0.get()
    }

    fn require_storage_extent(self, actual: u64) -> Result<(), FormatError> {
        if actual == self.0.get() {
            return Ok(());
        }
        Err(FormatError::LogicalDataSizeMismatch {
            expected: self.0.get(),
            actual,
        })
    }

    /// Converts the logical dataset byte length to [`usize`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the byte length exceeds [`usize::MAX`].
    pub(crate) fn to_usize(self) -> Result<usize, FormatError> {
        self.0.to_usize()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::num::NonZeroUsize;

    use hdf5_pure_core::{DatatypeByteOrder, FillTime, FixedPointType};

    use super::*;

    fn make_i32_type() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
        )
    }

    fn make_u8_type() -> Datatype {
        Datatype::FixedPoint(
            FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 0, 8).unwrap(),
        )
    }

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn four_i32s() -> Dataspace {
        Dataspace::simple(vec![4], None).unwrap()
    }

    #[rstest::rstest]
    #[case::empty(&[0], 4, Ok(ByteLength::new(0)))]
    #[case::finite(&[3], 4, Ok(ByteLength::new(12)))]
    #[case::exact_limit(&[3, u64::MAX / 3], 1, Ok(ByteLength::new(u64::MAX)))]
    #[case::zero_size(&[3, u64::MAX / 3], 0, Ok(ByteLength::new(0)))]
    #[case::overflow(
        &[3, u64::MAX / 3],
        2,
        Err(FormatError::OffsetOverflow { offset: u64::MAX, length: 2 }),
    )]
    fn cardinality_to_bytes_preserves_zero_and_overflow(
        #[case] dimensions: &[u64],
        #[case] size: u32,
        #[case] expected: Result<ByteLength, FormatError>,
    ) {
        let dataspace = Dataspace::simple(dimensions.to_vec(), None).unwrap();
        assert_eq!(
            DatasetByteLen::parse(&dataspace, size).map(|len| len.0),
            expected
        );
    }

    #[test]
    fn compact_extent_mismatch_is_rejected_while_parsing_the_read_spec() {
        let layout = DataLayout::Compact { data: vec![0; 8] };
        let Err(err) = RawReadSpec::parse(
            &layout,
            &four_i32s(),
            &make_i32_type(),
            None,
            FillPattern::ZERO,
        ) else {
            panic!("mismatched compact storage extent was accepted");
        };
        let FormatError::LogicalDataSizeMismatch { expected, actual } = err else {
            panic!("expected LogicalDataSizeMismatch, got {err:?}");
        };
        assert_eq!(expected, 16);
        assert_eq!(actual, 8);
    }

    #[test]
    fn contiguous_extent_mismatch_is_rejected_while_parsing_the_read_spec() {
        let layout = DataLayout::Contiguous {
            address: Some(RelativeAddress::new(128)),
            size: 32,
        };
        let Err(err) = RawReadSpec::parse(
            &layout,
            &four_i32s(),
            &make_i32_type(),
            None,
            FillPattern::ZERO,
        ) else {
            panic!("mismatched contiguous storage extent was accepted");
        };
        let FormatError::LogicalDataSizeMismatch { expected, actual } = err else {
            panic!("expected LogicalDataSizeMismatch, got {err:?}");
        };
        assert_eq!(expected, 16);
        assert_eq!(actual, 32);
    }

    #[rstest::rstest]
    #[case::larger_storage(4_294_967_312, 4_294_967_328)]
    #[case::smaller_storage(4_294_967_328, 4_294_967_312)]
    #[case::equal_storage(4_294_967_312, 4_294_967_312)]
    fn logical_storage_extents_preserve_full_width_counts(
        #[case] expected: u64,
        #[case] actual: u64,
    ) {
        let dataspace = Dataspace::simple(vec![expected], None).unwrap();
        let datatype = make_u8_type();
        let layout = DataLayout::Contiguous {
            address: Some(RelativeAddress::new(128)),
            size: actual,
        };
        let result = RawReadSpec::parse(&layout, &dataspace, &datatype, None, FillPattern::ZERO);
        if actual != expected {
            let Err(err) = result else {
                panic!("mismatched contiguous storage extent was accepted");
            };
            assert_eq!(
                err,
                FormatError::LogicalDataSizeMismatch { expected, actual }
            );
            return;
        }
        let spec = result.unwrap();
        assert_eq!(spec.byte_len_u64(), expected);
        #[cfg(target_pointer_width = "32")]
        assert_eq!(
            spec.byte_len(),
            Err(FormatError::ValueTooLargeForPlatform {
                value: expected,
                target: "usize"
            }),
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(spec.byte_len().unwrap() as u64, expected);
    }

    #[test]
    fn unallocated_buffer_reuses_dataset_byte_len_for_empty_scalar_and_filled_shapes() {
        let layout = DataLayout::Contiguous {
            address: None,
            size: 0,
        };
        let datatype = make_i32_type();
        let fill_bytes = 9i32.to_le_bytes();
        let fill = FillPattern::new(FillTime::IfSet, Some(&fill_bytes), nz(4));

        let empty = Dataspace::simple(vec![0, 4], None).unwrap();
        let spec =
            RawReadSpec::parse(&layout, &empty, &datatype, None, FillPattern::UNKNOWN).unwrap();
        assert_eq!(spec.unallocated_buffer().unwrap(), Vec::<u8>::new());

        let scalar = Dataspace::scalar();
        let spec = RawReadSpec::parse(&layout, &scalar, &datatype, None, fill).unwrap();
        assert_eq!(spec.unallocated_buffer().unwrap(), fill_bytes);

        let simple = Dataspace::simple(vec![2, 2], None).unwrap();
        let spec = RawReadSpec::parse(&layout, &simple, &datatype, None, fill).unwrap();
        assert_eq!(spec.unallocated_buffer().unwrap(), fill_bytes.repeat(4));
    }
}
