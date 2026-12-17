use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::{Dataspace, DataspaceType, MaxExtent};

use crate::bytes::{self, ByteCursor, UnexpectedEof};
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::width::{self, LengthWidth};

/// Dataspace message parsing for [`Dataspace`].
///
/// Workspace crates import this trait from the hidden `__private` module, outside the supported
/// public API.
pub trait DataspaceFormatExt: Sized {
    /// Parses one complete dataspace using the file's length width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidDataspaceVersion`] if the version is unsupported,
    /// [`FormatError::InvalidDataspaceType`] if a version 2 type byte is invalid, or
    /// [`FormatError::UnexpectedEof`] if the message ends within a field. Returns
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the declared fields. Propagates the
    /// shape errors of [`Dataspace::new`].
    fn parse(data: &[u8], width: LengthWidth) -> Result<Self, FormatError>;

    /// Reads the shape from the start of an object header record body.
    ///
    /// # Errors
    ///
    /// Returns the header, dimension list, and shape errors of [`Self::parse`].
    fn from_record(data: &[u8], width: LengthWidth) -> Result<Self, FormatError>;
}

impl DataspaceFormatExt for Dataspace {
    #[inline]
    fn parse(data: &[u8], width: LengthWidth) -> Result<Self, FormatError> {
        StoredDataspace::decode_frame(data, width)?.into_dataspace()
    }

    fn from_record(data: &[u8], width: LengthWidth) -> Result<Self, FormatError> {
        StoredDataspace::decode_prefix(data, width)?
            .into_value()
            .into_dataspace()
    }
}

/// Returns the maxima a dataspace message with `length_width`-byte lengths stores for
/// `max_dims`, each as [`stored_max_extent`] returns it.
///
/// # Errors
///
/// Returns [`FormatError::LengthTooLarge`] if a dimension in `dims` exceeds `length_width`. The
/// dimensions are checked first, since a dimension past the width also exceeds the maximum
/// stored for an unlimited one.
pub fn stored_max_dimensions(
    length_width: LengthWidth,
    dims: &[u64],
    max_dims: Vec<MaxExtent>,
) -> Result<Vec<MaxExtent>, FormatError> {
    dims.iter()
        .try_for_each(|&dim| bytes::require_length(dim, length_width))?;
    Ok(max_dims
        .into_iter()
        .map(|max| stored_max_extent(length_width, max))
        .collect())
}

/// Returns the maximum a dataspace message with `length_width`-byte lengths stores for `max`.
///
/// A fixed maximum, and any maximum at eight-byte lengths, is stored as it is. At 2- and 4-byte
/// lengths an unlimited maximum is stored as a fixed [`MaxExtent`] at the largest length the
/// width holds, the value [`DataspaceFormatExt::parse`] reads from an all-ones field of that
/// width.
///
/// # Examples
///
/// ```
/// use hdf5_pure_format::{__private as format, FormatError, LengthWidth, MaxExtent};
///
/// assert_eq!(
///     format::stored_max_extent(LengthWidth::Four, MaxExtent::unlimited()),
///     MaxExtent::fixed(0xffff_ffff)?,
/// );
/// assert_eq!(
///     format::stored_max_extent(LengthWidth::Eight, MaxExtent::unlimited()),
///     MaxExtent::unlimited(),
/// );
/// # Ok::<(), FormatError>(())
/// ```
pub fn stored_max_extent(length_width: LengthWidth, max: MaxExtent) -> MaxExtent {
    match length_width {
        // libhdf5 reads the all-ones field back as this finite size and cannot open an extensible
        // array over it (https://github.com/HDFGroup/hdf5/issues/6864).
        LengthWidth::Two | LengthWidth::Four if max.is_unlimited() => {
            hdf5_pure_core::__private::max_extent_from_length(width::length_width_max(length_width))
        }
        LengthWidth::Two | LengthWidth::Four | LengthWidth::Eight => max,
    }
}

/// A dataspace header and its complete dimension lists borrowed from the input.
#[derive(Debug)]
pub(crate) struct StoredDataspace<'a> {
    header: Header,
    current: DimensionFields<'a>,
    maxima: Option<DimensionFields<'a>>,
}

impl StoredDataspace<'_> {
    /// Returns the range of current dimension bytes relative to the start of the message body.
    pub(super) fn dimension_range(&self) -> Range<usize> {
        let start = match self.header.kind {
            Kind::VersionOne => V1_HEADER_SIZE,
            Kind::VersionTwo(_) => V2_HEADER_SIZE,
        };
        start..start + self.current.byte_len()
    }

    /// Copies the current and maximum dimensions into a shape.
    ///
    /// # Errors
    ///
    /// Propagates the shape errors of [`Dataspace::new`].
    pub(crate) fn into_dataspace(self) -> Result<Dataspace, FormatError> {
        let Self {
            header,
            current,
            maxima,
        } = self;
        Dataspace::new(
            match header.kind {
                Kind::VersionOne if header.rank == 0 => DataspaceType::Scalar,
                Kind::VersionOne => DataspaceType::Simple,
                Kind::VersionTwo(space_type) => space_type,
            },
            current.collect(|value| value),
            maxima.map(|fields| fields.collect(hdf5_pure_core::__private::max_extent_from_length)),
        )
    }
}

impl<'a> DecodePrefix<'a> for StoredDataspace<'a> {
    type Context = LengthWidth;
    type Error = FormatError;

    fn decode_prefix(data: &'a [u8], width: LengthWidth) -> Result<Parsed<Self>, FormatError> {
        let mut cursor = ByteCursor::new(data);
        let header = Header::parse(&mut cursor)?;
        let mut read_list = || DimensionFields::read(&mut cursor, header.rank, width);
        let current = read_list()?;
        let maxima = (header.flags & MAX_DIMENSIONS_FLAG != 0)
            .then(&mut read_list)
            .transpose()?;
        if matches!(header.kind, Kind::VersionOne) && header.flags & PERMUTATION_FLAG != 0 {
            // `H5O__sdspace_decode` in `H5Osdspace.c`, HDF5 2.2.0, ignores a version 1
            // permutation index list. Reading it finds the end of the message.
            read_list()?;
        }
        Ok(Parsed::from_cursor(
            Self {
                header,
                current,
                maxima,
            },
            &cursor,
        ))
    }
}

impl<'a> DecodeFrame<'a> for StoredDataspace<'a> {
    type Context = LengthWidth;
    type Error = FormatError;

    fn decode_frame(data: &'a [u8], width: LengthWidth) -> Result<Self, FormatError> {
        Ok(codec::decode_exact::<Self>(data, width)?)
    }
}

impl Sealed for StoredDataspace<'_> {}

#[derive(Debug)]
struct Header {
    kind: Kind,
    rank: u8,
    flags: u8,
}

impl Header {
    fn parse(cursor: &mut ByteCursor<'_>) -> Result<Self, FormatError> {
        let [version, rank, flags, fourth] = cursor.array::<V2_HEADER_SIZE>()?;
        let kind = match version {
            VERSION_ONE => {
                cursor.take_array::<{ V1_HEADER_SIZE - V2_HEADER_SIZE }>()?;
                Kind::VersionOne
            }
            VERSION_TWO => Kind::VersionTwo(match fourth {
                TYPE_SCALAR => DataspaceType::Scalar,
                TYPE_SIMPLE => DataspaceType::Simple,
                TYPE_NULL => DataspaceType::Null,
                _ => return Err(FormatError::InvalidDataspaceType(fourth)),
            }),
            _ => return Err(FormatError::InvalidDataspaceVersion(version)),
        };
        Ok(Self { kind, rank, flags })
    }
}

#[derive(Debug)]
enum Kind {
    VersionOne,
    VersionTwo(DataspaceType),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DimensionFields<'a> {
    Two(&'a [[u8; 2]]),
    Four(&'a [[u8; 4]]),
    Eight(&'a [[u8; 8]]),
}

impl<'a> DimensionFields<'a> {
    fn read(
        cursor: &mut ByteCursor<'a>,
        rank: u8,
        width: LengthWidth,
    ) -> Result<Self, UnexpectedEof> {
        let count = usize::from(rank);
        let start = cursor.position();
        match width {
            LengthWidth::Two => cursor.take_arrays(count).map(Self::Two),
            LengthWidth::Four => cursor.take_arrays(count).map(Self::Four),
            LengthWidth::Eight => cursor.take_arrays(count).map(Self::Eight),
        }
        .map_err(|error| {
            let width = usize::from(width.get());
            let complete = (error.available - start) / width;
            UnexpectedEof::new(start + (complete + 1) * width, error.available)
        })
    }

    fn byte_len(self) -> usize {
        match self {
            Self::Two(fields) => size_of_val(fields),
            Self::Four(fields) => size_of_val(fields),
            Self::Eight(fields) => size_of_val(fields),
        }
    }

    fn collect<T>(self, convert: impl Fn(u64) -> T) -> Vec<T> {
        fn values<T, const N: usize>(fields: &[[u8; N]], decode: impl Fn([u8; N]) -> T) -> Vec<T> {
            match fields {
                [one] => Vec::from([decode(*one)]),
                [one, two] => Vec::from([decode(*one), decode(*two)]),
                _ => fields.iter().copied().map(decode).collect(),
            }
        }
        match self {
            Self::Two(fields) => values(fields, |bytes| {
                convert(u64::from(u16::from_le_bytes(bytes)))
            }),
            Self::Four(fields) => values(fields, |bytes| {
                convert(u64::from(u32::from_le_bytes(bytes)))
            }),
            Self::Eight(fields) => values(fields, |bytes| convert(u64::from_le_bytes(bytes))),
        }
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_simple`, version 4.0, defines the dataspace headers, types and maximum-dimensions flag.
const VERSION_ONE: u8 = 1;
pub(super) const VERSION_TWO: u8 = 2;
const V1_HEADER_SIZE: usize = 8;
pub(super) const V2_HEADER_SIZE: usize = 4;
const TYPE_SCALAR: u8 = 0;
const TYPE_SIMPLE: u8 = 1;
const TYPE_NULL: u8 = 2;
pub(super) const MAX_DIMENSIONS_FLAG: u8 = 0x01;

// Section `subsubsec_fmt4_dataobject_hdr_msg_simple`, version 4.0, assigns bit 1 to
// the version 1 permutation index list.
const PERMUTATION_FLAG: u8 = 0x02;

#[cfg(test)]
mod tests {
    use test_util::dataspace;
    use test_util::object_header::v2::{self, HeaderFlags};
    use test_util::object_header::{Message, MessageType as RecordType};

    use super::super::write;
    use super::*;
    use crate::dataspace::DataspaceRecord;
    use crate::object_header::{BorrowedBody, MessageRecordLayout};

    #[rstest::rstest]
    #[case::two_reversed(LengthWidth::Two, [2, 1, 0])]
    #[case::four_rotated(LengthWidth::Four, [2, 0, 1])]
    #[case::eight_wide(LengthWidth::Eight, [u64::MAX, 0, 1])]
    fn version_one_permutation_indices_read_the_stored_dimensions(
        #[case] width: LengthWidth,
        #[case] indices: [u64; 3],
        #[values(false, true)] maxima: bool,
    ) {
        let dimensions = [3, 5, 7];
        let maximum_dimensions = maxima.then_some([7, 9, 11]);
        let maximum_dimensions = maximum_dimensions.as_ref().map(<[u64; 3]>::as_slice);
        let mut raw = Version::One.body(&dimensions, maximum_dimensions, width);
        raw[2] |= dataspace::Flags::PERMUTATION.0;
        let size = usize::from(width.get());
        for index in indices {
            raw.extend_from_slice(&index.to_le_bytes()[..size]);
        }
        let end = raw.len();
        let expected = Dataspace::simple(
            dimensions.to_vec(),
            maximum_dimensions.map(|values| {
                values
                    .iter()
                    .map(|&value| MaxExtent::fixed(value).unwrap())
                    .collect()
            }),
        )
        .unwrap();
        let range = dataspace::V1_HEADER_LEN..dataspace::V1_HEADER_LEN + dimensions.len() * size;
        let without = Version::One.body(&dimensions, maximum_dimensions, width);

        assert_eq!(Dataspace::parse(&without, width).unwrap(), expected);
        assert_eq!(Dataspace::parse(&raw, width).unwrap(), expected);
        assert_eq!(Dataspace::from_record(&raw, width).unwrap(), expected);

        let record = DataspaceRecord::decode(BorrowedBody::exact_object(&raw), width).unwrap();
        assert_eq!(record.shape(), &expected);
        assert_eq!(record.dimension_fields(), range);
        assert!(record.body().tail().is_empty());

        raw.extend_from_slice(&[0xef, 0xbe, 0xad, 0xde]);
        let bytes = record_bytes(&raw);
        let record = decode_record(&bytes, width);
        assert_eq!(record.dimension_fields(), range);
        assert_eq!(record.body().tail(), &raw[end..]);
        assert_eq!(record.into_shape(), expected);

        assert_eq!(
            Dataspace::parse(&raw, width).unwrap_err(),
            FormatError::TrailingMetadataBytes {
                consumed: end,
                frame_len: end + 4,
            }
        );
    }

    #[rstest::rstest]
    #[case::empty(&[])]
    #[case::zero_dimension(&[0])]
    #[case::two_dimensions(&[3, 5])]
    #[case::three_dimensions(&[3, 5, u64::from(u16::MAX)])]
    fn dimension_arrays_preserve_values_ranges_and_suffixes(
        #[case] dimensions: &[u64],
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] width: LengthWidth,
        #[values(Version::One, Version::Two)] version: Version,
        #[values(false, true)] maxima: bool,
    ) {
        let maximum = width::length_width_max(width);
        let max_dimensions = maxima.then(|| vec![maximum; dimensions.len()]);
        let mut raw = version.body(dimensions, max_dimensions.as_deref(), width);
        if matches!(version, Version::One) {
            raw[3..8].fill(0xa5);
        }
        raw[2] |= 0xfc;
        let expected = Dataspace::new(
            if dimensions.is_empty() {
                DataspaceType::Scalar
            } else {
                DataspaceType::Simple
            },
            dimensions.to_vec(),
            maxima.then(|| {
                vec![
                    if maximum == u64::MAX {
                        MaxExtent::unlimited()
                    } else {
                        MaxExtent::fixed(maximum).unwrap()
                    };
                    dimensions.len()
                ]
            }),
        )
        .unwrap();
        let range = version.header_size()
            ..version.header_size() + dimensions.len() * usize::from(width.get());
        let record = DataspaceRecord::decode(BorrowedBody::exact_object(&raw), width).unwrap();
        assert_eq!(record.shape(), &expected);
        assert_eq!(record.dimension_fields(), range);
        assert!(record.body().tail().is_empty());
        let end = raw.len();
        raw.extend_from_slice(&[0xef, 0xbe, 0xad, 0xde]);
        let bytes = record_bytes(&raw);
        let record = decode_record(&bytes, width);
        assert_eq!(record.dimension_fields(), range);
        assert_eq!(record.body().tail(), &raw[end..]);
        assert_eq!(record.into_shape(), expected);
    }

    #[rstest::rstest]
    #[case::two(LengthWidth::Two)]
    #[case::four(LengthWidth::Four)]
    #[case::eight(LengthWidth::Eight)]
    fn truncated_dimension_arrays_report_the_first_incomplete_field(
        #[case] width: LengthWidth,
        #[values(Version::One, Version::Two)] version: Version,
    ) {
        let raw = version.body(&[3, 5, 7], Some(&[11, 13, 17]), width);
        let size = usize::from(width.get());
        for available in version.header_size()..raw.len() {
            let complete = (available - version.header_size()) / size;
            assert_eq!(
                Dataspace::parse(&raw[..available], width).unwrap_err(),
                FormatError::UnexpectedEof {
                    expected: version.header_size() + (complete + 1) * size,
                    available,
                }
            );
        }
    }

    #[rstest::rstest]
    #[case::empty_header(&[], 2, FormatError::UnexpectedEof { expected: 4, available: 0 })]
    #[case::one_header_byte(&[1], 4, FormatError::UnexpectedEof { expected: 4, available: 1 })]
    #[case::two_header_bytes(&[2, 3], 8, FormatError::UnexpectedEof { expected: 4, available: 2 })]
    #[case::three_header_bytes(&[1, 3, 0xff], 2, FormatError::UnexpectedEof { expected: 4, available: 3 })]
    #[case::five_version_one_bytes(&[1, 3, 0xff, 9, 0], 4, FormatError::UnexpectedEof { expected: 8, available: 5 })]
    #[case::six_version_one_bytes(&[1, 3, 0xff, 9, 0, 0], 8, FormatError::UnexpectedEof { expected: 8, available: 6 })]
    #[case::seven_version_one_bytes(&[1, 3, 0xff, 9, 0, 0, 0], 2, FormatError::UnexpectedEof { expected: 8, available: 7 })]
    #[case::empty_invalid_width(&[], 0, FormatError::InvalidLengthSize(0))]
    #[case::version_and_type_with_invalid_width(&[9, 3, 0xff, 9], 3, FormatError::InvalidLengthSize(3))]
    #[case::short_before_version(&[9, 3, 0xff], 2, FormatError::UnexpectedEof { expected: 4, available: 3 })]
    #[case::version_before_type(&[9, 3, 0xff, 9], 4, FormatError::InvalidDataspaceVersion(9))]
    #[case::version_one_reserved_header(&[1, 3, 0xff, 9], 8, FormatError::UnexpectedEof { expected: 8, available: 4 })]
    #[case::type_before_dimensions(&[2, 3, 0xff, 9], 2, FormatError::InvalidDataspaceType(9))]
    fn header_errors_precede_dimension_acquisition(
        #[case] raw: &[u8],
        #[case] width: u8,
        #[case] expected: FormatError,
    ) {
        assert_eq!(
            LengthWidth::try_from(width)
                .and_then(|width| Dataspace::parse(raw, width))
                .unwrap_err(),
            expected
        );
    }

    #[rstest::rstest]
    #[case::scalar(0)]
    #[case::null(2)]
    fn version_two_ranked_scalar_and_null_are_rejected(
        #[case] type_byte: u8,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] width: LengthWidth,
    ) {
        let mut raw = Version::Two.body(&[3, 5], None, width);
        raw[3] = type_byte;
        assert_eq!(
            Dataspace::parse(&raw, width).unwrap_err(),
            FormatError::InvalidDataspaceRank {
                space_type: type_byte,
                rank: 2
            }
        );
    }

    #[rstest::rstest]
    fn version_one_permutation_index_list_completes_the_prefix(
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] width: LengthWidth,
        #[values(false, true)] maxima: bool,
    ) {
        let maxima = maxima.then_some([7, 9, 11]);
        let mut raw =
            Version::One.body(&[3, 5, 7], maxima.as_ref().map(<[u64; 3]>::as_slice), width);
        raw[2] |= dataspace::Flags::PERMUTATION.0;
        let size = usize::from(width.get());
        for index in [2u64, 0, 1] {
            raw.extend_from_slice(&index.to_le_bytes()[..size]);
        }
        let end = raw.len();
        raw.push(0xff);
        let parsed = StoredDataspace::decode_prefix(&raw, width).unwrap();
        assert_eq!(parsed.consumed(), end);
        assert_eq!(parsed.value().dimension_range(), 8..8 + 3 * size);
        let space = parsed.into_value().into_dataspace().unwrap();
        assert_eq!(space.dimensions(), [3, 5, 7]);
        assert_eq!(
            space.max_dimensions(),
            maxima
                .map(|values| {
                    values
                        .map(|value| MaxExtent::fixed(value).unwrap())
                        .to_vec()
                })
                .as_deref()
        );
    }

    #[rstest::rstest]
    fn truncated_version_one_permutation_index_list_reports_first_incomplete_field(
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] width: LengthWidth,
        #[values(false, true)] maxima: bool,
    ) {
        let maxima = maxima.then_some([7, 9, 11]);
        let mut raw =
            Version::One.body(&[3, 5, 7], maxima.as_ref().map(<[u64; 3]>::as_slice), width);
        raw[2] |= dataspace::Flags::PERMUTATION.0;
        let size = usize::from(width.get());
        let permutation_at = raw.len();
        for index in [2u64, 0, 1] {
            raw.extend_from_slice(&index.to_le_bytes()[..size]);
        }
        let end = raw.len();
        for available in permutation_at..end {
            let complete = (available - permutation_at) / size;
            assert_eq!(
                Dataspace::parse(&raw[..available], width).unwrap_err(),
                FormatError::UnexpectedEof {
                    expected: permutation_at + (complete + 1) * size,
                    available
                }
            );
        }
    }

    #[rstest::rstest]
    #[case::unlimited_current(
        &[3, u64::MAX],
        None,
        FormatError::DatasetDimensionUnlimited { dimension: 1 }
    )]
    #[case::small_maximum(
        &[3, 5],
        Some([4, 2].as_slice()),
        FormatError::DataspaceMaximumTooSmall { dimension: 1, current: 5, maximum: 2 }
    )]
    fn version_one_permutation_preserves_shape_errors(
        #[case] dimensions: &[u64],
        #[case] maxima: Option<&[u64]>,
        #[case] expected: FormatError,
    ) {
        let mut raw = Version::One.body(dimensions, maxima, LengthWidth::Eight);
        raw[2] |= dataspace::Flags::PERMUTATION.0;
        for index in [1u64, 0] {
            raw.extend_from_slice(&index.to_le_bytes());
        }
        assert_eq!(
            Dataspace::parse(&raw, LengthWidth::Eight).unwrap_err(),
            expected
        );
        assert_eq!(
            Dataspace::from_record(&raw, LengthWidth::Eight).unwrap_err(),
            expected
        );
    }

    #[derive(Clone, Copy, Debug)]
    enum Version {
        One,
        Two,
    }

    impl Version {
        fn body(self, dimensions: &[u64], maxima: Option<&[u64]>, width: LengthWidth) -> Vec<u8> {
            let rank = u8::try_from(dimensions.len()).unwrap();
            let widths = test_util::widths::Widths::new(8, usize::from(width.get()));
            let flags = if maxima.is_some() {
                dataspace::Flags::MAX_DIMS
            } else {
                dataspace::Flags::NONE
            };
            match self {
                Self::One => dataspace::v1_with_widths(rank, flags, dimensions, maxima, widths),
                Self::Two => dataspace::v2_with_widths(
                    rank,
                    flags,
                    if dimensions.is_empty() {
                        dataspace::Kind::SCALAR
                    } else {
                        dataspace::Kind::SIMPLE
                    },
                    dimensions,
                    maxima,
                    widths,
                ),
            }
        }

        fn header_size(self) -> usize {
            match self {
                Self::One => dataspace::V1_HEADER_LEN,
                Self::Two => dataspace::V2_HEADER_LEN,
            }
        }
    }

    #[rstest::rstest]
    #[case::version_one(true, dataspace::V1_HEADER_LEN)]
    #[case::version_two(false, dataspace::V2_HEADER_LEN)]
    fn dimension_fields_exclude_maximum_extents(
        #[case] version_one: bool,
        #[case] start: usize,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    ) {
        let widths = test_util::widths::Widths::new(8, usize::from(lengths.get()));
        let mut encoded = if version_one {
            dataspace::v1_with_widths(
                2,
                dataspace::Flags::MAX_DIMS,
                &[3, 5],
                Some(&[7, 9]),
                widths,
            )
        } else {
            dataspace::v2_with_widths(
                2,
                dataspace::Flags::MAX_DIMS,
                dataspace::Kind::SIMPLE,
                &[3, 5],
                Some(&[7, 9]),
                widths,
            )
        };
        let record =
            DataspaceRecord::decode(BorrowedBody::exact_object(&encoded), lengths).unwrap();
        let fields = record.dimension_fields();
        let parsed = record.into_shape();
        assert_eq!(parsed.dimensions(), [3, 5]);
        assert_eq!(
            parsed.max_dimensions(),
            Some([MaxExtent::fixed(7).unwrap(), MaxExtent::fixed(9).unwrap()].as_slice())
        );
        assert_eq!(fields, start..start + 2 * usize::from(lengths.get()));
        bytes::write_length_at(&mut encoded, fields.start, 6, lengths).unwrap();
        let changed = Dataspace::parse(&encoded, lengths).unwrap();
        assert_eq!(changed.dimensions(), [6, 5]);
        assert_eq!(changed.max_dimensions(), parsed.max_dimensions());
    }

    fn record_bytes(body: &[u8]) -> Vec<u8> {
        v2::message_record(
            &Message::new(RecordType::DATASPACE, body),
            HeaderFlags::default(),
        )
    }

    fn decode_record(record: &[u8], width: LengthWidth) -> DataspaceRecord<'_> {
        let message = MessageRecordLayout::CREATION_ORDER_UNTRACKED
            .next_message(record, 0)
            .unwrap()
            .unwrap();
        DataspaceRecord::decode(message.body_with_origin(), width).unwrap()
    }

    fn build_v1_dataspace(rank: u8, flags: u8, dims: &[u64], max_dims: Option<&[u64]>) -> Vec<u8> {
        dataspace::v1(rank, dataspace::Flags(flags), dims, max_dims)
    }

    fn build_v2_dataspace(
        rank: u8,
        flags: u8,
        type_byte: u8,
        dims: &[u64],
        max_dims: Option<&[u64]>,
    ) -> Vec<u8> {
        dataspace::v2(
            rank,
            dataspace::Flags(flags),
            dataspace::Kind(type_byte),
            dims,
            max_dims,
        )
    }

    #[test]
    fn scalar_v1() {
        let data = build_v1_dataspace(0, 0, &[], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.space_type(), DataspaceType::Scalar);
        assert_eq!(ds.rank(), 0);
        assert!(ds.dimensions().is_empty());
        assert!(ds.max_dimensions().is_none());
        assert_eq!(ds.num_elements().unwrap(), 1);
    }

    #[test]
    fn null_v2() {
        let data = build_v2_dataspace(0, 0, 2, &[], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.space_type(), DataspaceType::Null);
        assert_eq!(ds.num_elements().unwrap(), 0);
    }

    #[test]
    fn simple_1d() {
        let data = build_v1_dataspace(1, 0, &[5], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.space_type(), DataspaceType::Simple);
        assert_eq!(ds.rank(), 1);
        assert_eq!(ds.dimensions(), [5]);
        assert!(ds.max_dimensions().is_none());
        assert_eq!(ds.num_elements().unwrap(), 5);
    }

    #[test]
    fn simple_2d() {
        let data = build_v1_dataspace(2, 0, &[3, 4], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.rank(), 2);
        assert_eq!(ds.dimensions(), [3, 4]);
        assert_eq!(ds.num_elements().unwrap(), 12);
    }

    #[test]
    fn simple_3d_with_max_dims_unlimited() {
        let data = build_v1_dataspace(3, 0x01, &[2, 3, 4], Some(&[10, u64::MAX, 100]));
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.rank(), 3);
        assert_eq!(ds.dimensions(), [2, 3, 4]);
        assert_eq!(
            ds.max_dimensions(),
            Some(
                [
                    MaxExtent::fixed(10).unwrap(),
                    MaxExtent::unlimited(),
                    MaxExtent::fixed(100).unwrap(),
                ]
                .as_slice()
            )
        );
        assert_eq!(ds.num_elements().unwrap(), 24);
    }

    #[rstest::rstest]
    #[case::zero(&[0], 0)]
    #[case::finite(&[3, 5], 15)]
    #[case::exact_limit(&[u64::MAX / 3, 3], u64::MAX)]
    #[case::zero_after_overflow(&[u64::MAX - 1, 2, 0], 0)]
    #[case::zero_before_overflow(&[0, u64::MAX - 1, 2], 0)]
    fn cardinality_preserves_zero_and_exact_products(
        #[case] dimensions: &[u64],
        #[case] expected: u64,
    ) {
        let data = dataspace::v2(
            u8::try_from(dimensions.len()).unwrap(),
            dataspace::Flags::NONE,
            dataspace::Kind::SIMPLE,
            dimensions,
            None,
        );
        let dataspace = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(dataspace.space_type(), DataspaceType::Simple);
        assert_eq!(dataspace.num_elements().unwrap(), expected);
    }

    #[test]
    fn num_elements_reports_the_first_overflow() {
        let data = build_v1_dataspace(3, 0, &[1 << 40, 1 << 40, 1 << 40], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(
            ds.num_elements().unwrap_err(),
            FormatError::DataspaceElementCountOverflow {
                count: 1 << 40,
                dimension: 1 << 40
            }
        );
    }

    #[test]
    fn v2_simple() {
        let data = build_v2_dataspace(1, 0, 1, &[7], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.space_type(), DataspaceType::Simple);
        assert_eq!(ds.dimensions(), [7]);
    }

    #[test]
    fn v2_scalar() {
        let data = build_v2_dataspace(0, 0, 0, &[], None);
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(ds.space_type(), DataspaceType::Scalar);
        assert_eq!(ds.num_elements().unwrap(), 1);
    }

    #[test]
    fn v1_with_4byte_length() {
        let mut buf = Vec::new();
        buf.push(1);
        buf.push(1);
        buf.push(0);
        buf.push(0);
        buf.extend_from_slice(&[0u8; 4]);
        buf.extend_from_slice(&10u32.to_le_bytes());
        let ds = Dataspace::parse(&buf, LengthWidth::Four).unwrap();
        assert_eq!(ds.dimensions(), [10]);
    }

    #[test]
    fn truncated_data_error() {
        let data = [1u8, 2];
        let err = Dataspace::parse(&data, LengthWidth::Eight).unwrap_err();
        assert_eq!(
            err,
            FormatError::UnexpectedEof {
                expected: 4,
                available: 2
            }
        );
    }

    #[test]
    fn invalid_version_error() {
        let data = [5u8, 0, 0, 0, 0, 0, 0, 0];
        let err = Dataspace::parse(&data, LengthWidth::Eight).unwrap_err();
        assert_eq!(err, FormatError::InvalidDataspaceVersion(5));
    }

    #[test]
    fn invalid_v2_type_error() {
        let data = build_v2_dataspace(0, 0, 5, &[], None);
        let err = Dataspace::parse(&data, LengthWidth::Eight).unwrap_err();
        assert_eq!(err, FormatError::InvalidDataspaceType(5));
    }

    #[test]
    fn v1_with_max_dims() {
        let data = build_v1_dataspace(1, 0x01, &[5], Some(&[10]));
        let ds = Dataspace::parse(&data, LengthWidth::Eight).unwrap();
        assert_eq!(
            ds.max_dimensions(),
            Some([MaxExtent::fixed(10).unwrap()].as_slice())
        );
    }

    #[test]
    fn all_ones_max_dimension_is_unlimited_only_at_eight_bytes() {
        let eight = build_v1_dataspace(1, 0x01, &[5], Some(&[u64::MAX]));
        let ds = Dataspace::parse(&eight, LengthWidth::Eight).unwrap();
        assert_eq!(
            ds.max_dimensions(),
            Some([MaxExtent::unlimited()].as_slice())
        );

        let mut four = Vec::new();
        four.extend_from_slice(&[1, 1, 0x01, 0]);
        four.extend_from_slice(&[0u8; 4]);
        four.extend_from_slice(&5u32.to_le_bytes());
        four.extend_from_slice(&u32::MAX.to_le_bytes());
        let ds = Dataspace::parse(&four, LengthWidth::Four).unwrap();
        assert_eq!(
            ds.max_dimensions(),
            Some([MaxExtent::fixed(u64::from(u32::MAX)).unwrap()].as_slice())
        );
    }

    #[test]
    fn serialize_writes_all_ones_for_an_unlimited_maximum() {
        let ds = Dataspace::simple(
            vec![4, 6],
            Some(vec![MaxExtent::unlimited(), MaxExtent::fixed(6).unwrap()]),
        )
        .unwrap();
        let bytes = write::Dataspace::new(&ds, LengthWidth::Eight)
            .unwrap()
            .to_bytes();
        assert_eq!(bytes[..4], [2, 2, 0x01, 1]);
        assert_eq!(bytes[20..28], u64::MAX.to_le_bytes());
        assert_eq!(bytes[28..36], 6u64.to_le_bytes());
        assert_eq!(Dataspace::parse(&bytes, LengthWidth::Eight).unwrap(), ds);
    }

    #[rstest::rstest]
    #[case::empty_simple(&[], None, FormatError::InvalidDataspaceRank { space_type: TYPE_SIMPLE, rank: 0 })]
    #[case::unlimited_current(&[3, u64::MAX], None, FormatError::DatasetDimensionUnlimited { dimension: 1 })]
    #[case::small_maximum(&[3, 5], Some([4, 2].as_slice()), FormatError::DataspaceMaximumTooSmall { dimension: 1, current: 5, maximum: 2 })]
    fn semantic_conversion_rejects_invalid_simple_extents(
        #[case] dimensions: &[u64],
        #[case] maxima: Option<&[u64]>,
        #[case] expected: FormatError,
    ) {
        let flags = if maxima.is_some() {
            dataspace::Flags::MAX_DIMS
        } else {
            dataspace::Flags::NONE
        };
        let bytes = dataspace::v2(
            u8::try_from(dimensions.len()).unwrap(),
            flags,
            dataspace::Kind::SIMPLE,
            dimensions,
            maxima,
        );
        let stored = StoredDataspace::decode_prefix(&bytes, LengthWidth::Eight).unwrap();
        assert_eq!(stored.consumed(), bytes.len());
        assert_eq!(stored.into_value().into_dataspace().unwrap_err(), expected);
    }
}
