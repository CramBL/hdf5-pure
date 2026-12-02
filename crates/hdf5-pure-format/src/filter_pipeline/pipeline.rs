use alloc::string::String;
use alloc::string::ToString;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use hdf5_pure_core::__private::FILTER_COUNT_MAX;

use super::write;
use crate::bytes::{ByteCursor, UnexpectedEof};
use crate::codec::{self, DecodeFrame, DecodePrefix, ExactError, Parsed, Sealed};
use crate::error::FormatError;

// Section `subsubsec_fmt4_dataobject_hdr_msg_filter`, version 4.0, defines the pipeline versions and field widths.
const VERSION_ONE: u8 = 1;
/// Version 2 of the Filter Pipeline message, where only a filter with an identifier of 256 or
/// above stores the Name Length field, and the Name field where that length is not zero. The
/// message is defined in "The Data Storage - Filter Pipeline Message" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter
pub const VERSION_TWO: u8 = 2;
const PREDEFINED_FILTER_LIMIT: u16 = 256;
const VERSION_TWO_HEADER_SIZE: usize = 2;
const VERSION_ONE_FILTER_HEADER_SIZE: usize = 8;
const FILTER_FIELD_SIZE: usize = 2;
const VERSION_TWO_FILTER_FIELDS_SIZE: usize = 4;
pub(super) const VERSION_ONE_RESERVED_SIZE: usize = 6;
const NAME_ALIGNMENT: usize = 8;
pub(super) const CLIENT_DATA_VALUE_SIZE: usize = 4;
pub(super) const FIELD_LENGTH_MAX: usize = u16::MAX as usize;

// Two u16 lengths and the version 1 padding bound each record to fewer than 2^19 bytes.
const _: () = {
    assert!(usize::BITS >= 32);
    assert!(FILTER_COUNT_MAX <= u32::BITS as usize);
};

/// The stored configuration of one filter in a pipeline message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FilterDescription {
    /// Filter identification value.
    pub filter_id: u16,
    /// The recorded ASCII name, where present. Version 2 omits the field for IDs below 256.
    /// A zero stored length represents an absent name. A terminator with zero preceding
    /// characters represents an empty name.
    pub name: Option<String>,
    /// Bit 0 allows the writer to skip the filter if applying it fails. The parser preserves
    /// bits 1 through 7 as opaque flags and rejects set bits in positions 8 through 15.
    pub flags: u16,
    /// Client data values passed to the filter.
    pub client_data: Vec<u32>,
}

impl FilterDescription {
    /// Returns whether this filter is marked optional for output.
    pub fn is_optional(&self) -> bool {
        self.flags & FILTER_FLAG_OPTIONAL != 0
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_filter`, version 4.0, assigns bit zero to optional output.
const FILTER_FLAG_OPTIONAL: u16 = 0x0001;

/// A checked Filter Pipeline message with owned filter descriptions.
///
/// A pipeline holds at most 32 filters. [`DecodePrefix::decode_prefix`] and
/// [`DecodeFrame::decode_frame`] decode stored records, and [`Self::new`] checks supplied
/// descriptions. All retain the message version and filter order for encoding.
///
/// Versions 1 and 2 of the message are defined in "The Data Storage - Filter Pipeline Message"
/// of the [format specification, version 4.0][spec].
///
/// # Examples
///
/// Decodes a version 2 pipeline with an optional custom filter from an exact message frame:
///
/// ```
/// use hdf5_pure_format::__private::{
///     DecodeFrame, FilterDescription, FilterPipeline, FilterPipelineError,
/// };
///
/// let body = b"\x02\x01\x2c\x01\x04\x00\x83\x00\x01\x00odd\0\x07\0\0\0";
/// let pipeline = FilterPipeline::decode_frame(body, ())?;
/// assert_eq!(pipeline.version(), 2);
/// assert_eq!(
///     pipeline.filters(),
///     &[FilterDescription {
///         filter_id: 300,
///         name: Some("odd".into()),
///         flags: 0x83,
///         client_data: vec![7],
///     }]
/// );
/// assert!(pipeline.filters()[0].is_optional());
/// # Ok::<(), FilterPipelineError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FilterPipeline {
    version: PipelineVersion,
    filters: Vec<FilterDescription>,
    encoded_len: u32,
}

impl FilterPipeline {
    /// Checks the filter descriptions for the selected message version and takes ownership of them.
    ///
    /// # Errors
    ///
    /// Returns the version and field errors of [`write::FilterPipeline::new`].
    pub fn new(version: u8, filters: Vec<FilterDescription>) -> Result<Self, FilterPipelineError> {
        let write::FilterPipeline {
            version,
            encoded_len,
            filters: _,
        } = write::FilterPipeline::new(version, &filters)?;
        Ok(Self {
            version,
            filters,
            encoded_len,
        })
    }

    /// Returns the message version, 1 or 2.
    pub fn version(&self) -> u8 {
        self.version.byte()
    }

    /// Returns the filters in encoding order.
    pub fn filters(&self) -> &[FilterDescription] {
        &self.filters
    }

    /// Returns the owned filter descriptions in encoding order.
    pub fn into_filters(self) -> Vec<FilterDescription> {
        self.filters
    }

    /// Borrows the checked descriptions for encoding using the retained size.
    pub fn prepare(&self) -> write::FilterPipeline<'_> {
        write::FilterPipeline {
            version: self.version,
            filters: &self.filters,
            encoded_len: self.encoded_len,
        }
    }

    /// Encodes the descriptions in their retained version into an owned message body.
    ///
    /// The writer uses the shortest name field for that version and writes zero padding
    /// where required.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.prepare().to_bytes()
    }
}

pub(super) fn retain_extent(encoded_len: usize) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a header and at most 32 records of fewer than 2^19 bytes fit in u32"
    )]
    let encoded_len = encoded_len as u32;
    encoded_len
}

impl DecodePrefix<'_> for FilterPipeline {
    type Context = ();
    type Error = FilterPipelineError;

    /// Decodes a version 1 or 2 Filter Pipeline message at the start of `input`.
    ///
    /// Reads the version and count before checking the version. For version 1, reads the six
    /// reserved bytes before checking the count, then checks those bytes for zero.
    ///
    /// Reads each version 1 filter header as one span. For version 2, reads the identifier
    /// first, then the rest of the header selected by that identifier. After reading the header,
    /// checks that the version 1 name length is a multiple of eight, then checks the flags in
    /// either version. Reads the name field, client data, and required client data padding as
    /// one span before checking the name bytes and then the client data padding. Returns the
    /// number of bytes through the last declared filter and ignores any trailing bytes.
    ///
    /// The decoder accepts the eight definition flag bits in `H5Z_FLAG_DEFMASK` (`H5Zpublic.h`,
    /// HDF5 2.2.0). A stored name consists of ASCII bytes and a null terminator. In version 1,
    /// the decoder requires zero padding to a multiple of eight bytes. For version 2,
    /// `H5O__pline_encode` writes the name through its terminator (`H5Opline.c`, HDF5 2.2.0).
    /// The decoder requires the terminator to end the version 2 name field.
    ///
    /// # Errors
    ///
    /// Returns [`FilterPipelineError::Format`] for an unsupported version, truncated input,
    /// a flag bit set above bit 7, or nonzero version 1 reserved bytes or client data padding.
    /// For [`FormatError::UnexpectedEof`], `expected` is the end of the first incomplete span
    /// and `available` is the length of `input`, both in bytes.
    ///
    /// Returns [`FilterPipelineError::FieldTooLarge`] if the filter count exceeds 32, or
    /// [`FilterPipelineError::InvalidName`] if a stored name's length or contents are invalid.
    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = ByteCursor::new(input);
        let [version, filter_count] = cursor.array::<VERSION_TWO_HEADER_SIZE>()?;
        let version = PipelineVersion::try_from(version)?;
        let reserved = if version == PipelineVersion::One {
            Some(cursor.array()?)
        } else {
            None
        };
        let filter_count = usize::from(filter_count);
        check_field_length("filter count", filter_count, FILTER_COUNT_MAX)?;
        if let Some(reserved) = reserved.filter(|&bytes| bytes != [0; VERSION_ONE_RESERVED_SIZE]) {
            return Err(FormatError::InvalidFilterPipelineReservedBytes(reserved).into());
        }

        let mut filters = Vec::with_capacity(filter_count);
        let mut encoded_len = version.header_len();
        for _ in 0..filter_count {
            let header = FilterRecordHeader::read(&mut cursor, version)?;
            let filter = header.read_body(&mut cursor, version)?;
            encoded_len += version.record_len(
                filter.filter_id,
                version.name_length(filter.name.as_deref()),
                filter.client_data.len(),
            );
            filters.push(filter);
        }
        Ok(Parsed::from_cursor(
            Self {
                version,
                filters,
                encoded_len: retain_extent(encoded_len),
            },
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for FilterPipeline {
    type Context = ();
    type Error = FilterPipelineError;

    /// Decodes a version 1 or 2 Filter Pipeline message that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::decode_prefix`], and returns
    /// [`FilterPipelineError::Format`] wrapping [`FormatError::TrailingMetadataBytes`] if bytes
    /// follow the last declared filter.
    fn decode_frame(frame: &[u8], (): ()) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, ())?)
    }
}

impl Sealed for FilterPipeline {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PipelineVersion {
    One,
    Two,
}

impl PipelineVersion {
    pub(super) fn byte(self) -> u8 {
        match self {
            Self::One => VERSION_ONE,
            Self::Two => VERSION_TWO,
        }
    }

    pub(super) fn header_len(self) -> usize {
        VERSION_TWO_HEADER_SIZE + usize::from(self == Self::One) * VERSION_ONE_RESERVED_SIZE
    }

    pub(super) fn stores_name_length(self, id: u16) -> bool {
        self == Self::One || id >= PREDEFINED_FILTER_LIMIT
    }

    pub(super) fn name_length(self, name: Option<&str>) -> usize {
        let Some(name) = name else {
            return 0;
        };
        let length = name.len() + 1;
        match self {
            Self::One => length.next_multiple_of(NAME_ALIGNMENT),
            Self::Two => length,
        }
    }

    pub(super) fn client_padding(self, client_count: usize) -> usize {
        usize::from(self == Self::One && !client_count.is_multiple_of(2)) * CLIENT_DATA_VALUE_SIZE
    }

    pub(super) fn record_len(self, id: u16, name_length: usize, client_count: usize) -> usize {
        FILTER_FIELD_SIZE
            + VERSION_TWO_FILTER_FIELDS_SIZE
            + usize::from(self.stores_name_length(id)) * FILTER_FIELD_SIZE
            + name_length
            + client_count * CLIENT_DATA_VALUE_SIZE
            + self.client_padding(client_count)
    }
}

impl TryFrom<u8> for PipelineVersion {
    type Error = FormatError;

    fn try_from(version: u8) -> Result<Self, Self::Error> {
        match version {
            VERSION_ONE => Ok(Self::One),
            VERSION_TWO => Ok(Self::Two),
            _ => Err(FormatError::InvalidFilterPipelineVersion(version)),
        }
    }
}

struct FilterRecordHeader {
    id: u16,
    name_length: u16,
    flags: u16,
    client_count: u16,
}

impl FilterRecordHeader {
    fn read(cursor: &mut ByteCursor<'_>, version: PipelineVersion) -> Result<Self, UnexpectedEof> {
        let (id, name_length, [flags_lo, flags_hi, count_lo, count_hi]) = match version {
            PipelineVersion::One => {
                let [
                    id_lo,
                    id_hi,
                    name_length_lo,
                    name_length_hi,
                    flags_lo,
                    flags_hi,
                    count_lo,
                    count_hi,
                ] = cursor.array::<VERSION_ONE_FILTER_HEADER_SIZE>()?;
                (
                    u16::from_le_bytes([id_lo, id_hi]),
                    u16::from_le_bytes([name_length_lo, name_length_hi]),
                    [flags_lo, flags_hi, count_lo, count_hi],
                )
            }
            PipelineVersion::Two => {
                let id = u16::from_le_bytes(cursor.array::<FILTER_FIELD_SIZE>()?);
                if id < PREDEFINED_FILTER_LIMIT {
                    (id, 0, cursor.array::<VERSION_TWO_FILTER_FIELDS_SIZE>()?)
                } else {
                    let [
                        name_length_lo,
                        name_length_hi,
                        flags_lo,
                        flags_hi,
                        count_lo,
                        count_hi,
                    ] = cursor.array::<{ FILTER_FIELD_SIZE + VERSION_TWO_FILTER_FIELDS_SIZE }>()?;
                    (
                        id,
                        u16::from_le_bytes([name_length_lo, name_length_hi]),
                        [flags_lo, flags_hi, count_lo, count_hi],
                    )
                }
            }
        };
        Ok(Self {
            id,
            name_length,
            flags: u16::from_le_bytes([flags_lo, flags_hi]),
            client_count: u16::from_le_bytes([count_lo, count_hi]),
        })
    }

    fn read_body(
        self,
        cursor: &mut ByteCursor<'_>,
        version: PipelineVersion,
    ) -> Result<FilterDescription, FilterPipelineError> {
        if version == PipelineVersion::One
            && !usize::from(self.name_length).is_multiple_of(NAME_ALIGNMENT)
        {
            return Err(FilterPipelineError::InvalidName {
                filter_id: self.id,
                reason: "name length is not a multiple of eight",
            });
        }
        let Self {
            id,
            name_length,
            flags,
            client_count,
        } = self;
        check_filter_flags(id, flags)?;
        let name_length = usize::from(name_length);
        let client_count = usize::from(client_count);
        let extent = name_length
            + client_count * CLIENT_DATA_VALUE_SIZE
            + version.client_padding(client_count);
        let (name, client_fields) = cursor.take(extent)?.split_at(name_length);
        let (words, _) = client_fields.as_chunks::<CLIENT_DATA_VALUE_SIZE>();
        let (client_values, padding) = words.split_at(client_count);

        let name = if name.is_empty() {
            None
        } else {
            Some(parse_name(name, id, version)?)
        };
        if let Some(&padding) = padding
            .first()
            .filter(|&&word| word != [0; CLIENT_DATA_VALUE_SIZE])
        {
            return Err(FormatError::InvalidFilterClientDataPadding {
                filter_id: id,
                padding,
            }
            .into());
        }
        Ok(FilterDescription {
            filter_id: id,
            name: name.map(ToString::to_string),
            flags,
            client_data: client_values
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect(),
        })
    }
}

// H5Z_FLAG_DEFMASK in H5Zpublic.h, HDF5 2.2.0, bounds the stored filter definition flags.
const FILTER_DEFINITION_FLAG_MASK: u16 = 0x00ff;

/// An error reading a Filter Pipeline body or checking descriptions for encoding.
///
/// [`Error::source`] returns the wrapped [`FormatError`] for [`Self::Format`]. Field and name
/// errors have no source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterPipelineError {
    /// A filter count or stored field length exceeds its format limit.
    FieldTooLarge {
        /// The field whose value exceeds the limit.
        field: &'static str,
        /// The count or length supplied.
        value: usize,
        /// The maximum value permitted for this field by the format.
        maximum: usize,
    },
    /// A wrapped format error, such as an unsupported version or a truncated record.
    Format(FormatError),
    /// A filter name cannot be parsed or serialized in its message version.
    InvalidName {
        /// Identifier of the filter with the invalid name.
        filter_id: u16,
        /// The name constraint that failed.
        reason: &'static str,
    },
}

impl fmt::Display for FilterPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FieldTooLarge {
                field,
                value,
                maximum,
            } => write!(
                f,
                "filter pipeline {field:?} is {value}, above maximum {maximum}"
            ),
            Self::Format(error) => fmt::Display::fmt(error, f),
            Self::InvalidName { filter_id, reason } => {
                write!(f, "invalid name for filter {filter_id}: {reason:?}")
            }
        }
    }
}

impl Error for FilterPipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Format(error) => Some(error),
            Self::FieldTooLarge { .. } | Self::InvalidName { .. } => None,
        }
    }
}

impl From<FormatError> for FilterPipelineError {
    fn from(error: FormatError) -> Self {
        Self::Format(error)
    }
}

impl From<FilterPipelineError> for FormatError {
    /// Returns the error stored in [`FilterPipelineError::Format`]. Converts name and field
    /// errors to the corresponding [`FormatError`] variants.
    fn from(error: FilterPipelineError) -> Self {
        match error {
            FilterPipelineError::Format(error) => error,
            FilterPipelineError::FieldTooLarge {
                field,
                value,
                maximum,
            } => Self::InvalidFilterPipelineField {
                field,
                value,
                maximum,
            },
            FilterPipelineError::InvalidName { filter_id, reason } => {
                Self::InvalidFilterName { filter_id, reason }
            }
        }
    }
}

impl From<UnexpectedEof> for FilterPipelineError {
    fn from(error: UnexpectedEof) -> Self {
        Self::Format(error.into())
    }
}

impl From<ExactError<FilterPipelineError>> for FilterPipelineError {
    fn from(error: ExactError<FilterPipelineError>) -> Self {
        match error {
            ExactError::Decode(error) => error,
            ExactError::TrailingBytes {
                consumed,
                frame_len,
            } => Self::Format(FormatError::TrailingMetadataBytes {
                consumed,
                frame_len,
            }),
            ExactError::InvalidConsumption(error) => Self::Format(error.into()),
        }
    }
}

pub(super) fn check_field_length(
    field: &'static str,
    value: usize,
    maximum: usize,
) -> Result<(), FilterPipelineError> {
    if value > maximum {
        return Err(FilterPipelineError::FieldTooLarge {
            field,
            value,
            maximum,
        });
    }
    Ok(())
}

fn parse_name(
    bytes: &[u8],
    filter_id: u16,
    version: PipelineVersion,
) -> Result<&str, FilterPipelineError> {
    let Some(terminator) = bytes.iter().position(|&byte| byte == 0) else {
        return Err(FilterPipelineError::InvalidName {
            filter_id,
            reason: "missing null terminator",
        });
    };
    if version == PipelineVersion::One && bytes[terminator..].iter().any(|&byte| byte != 0) {
        return Err(FilterPipelineError::InvalidName {
            filter_id,
            reason: "nonzero byte after null terminator",
        });
    }
    if version == PipelineVersion::Two && terminator + 1 != bytes.len() {
        return Err(FilterPipelineError::InvalidName {
            filter_id,
            reason: "bytes after null terminator",
        });
    }
    let name = core::str::from_utf8(&bytes[..terminator]).map_err(|_invalid_utf8| {
        FilterPipelineError::InvalidName {
            filter_id,
            reason: "invalid UTF-8",
        }
    })?;
    if !name.is_ascii() {
        return Err(FilterPipelineError::InvalidName {
            filter_id,
            reason: "non-ASCII name",
        });
    }
    Ok(name)
}

pub(super) fn check_filter_flags(filter_id: u16, flags: u16) -> Result<(), FormatError> {
    if flags & !FILTER_DEFINITION_FLAG_MASK != 0 {
        return Err(FormatError::InvalidFilterFlags { filter_id, flags });
    }
    Ok(())
}
