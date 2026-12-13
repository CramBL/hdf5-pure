use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;

use hdf5_pure_filter::__private::{
    FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_LZF, FILTER_NBIT, FILTER_RESERVED,
    FILTER_SCALEOFFSET, FILTER_SHUFFLE, FILTER_SZIP, FILTER_ZFP,
};

#[cfg(doc)]
use super::Chunk;
use crate::DeflateLevel;
use crate::FormatError;
use crate::ScaleOffset;
use crate::display::EscapedName;
use crate::filter_pipeline::FilterDescription;
use crate::scaleoffset::ScaleOffsetExt;

/// An immutable description of a filter inspected in a dataset's pipeline.
///
/// Obtain filters in application order from
/// [`Dataset::filter_pipeline`](crate::Dataset::filter_pipeline).
/// The reader preserves the recorded identifier, name, flags, and client data. Interpreted
/// parameters correspond to that identifier and client data. Configure filters for writing
/// through [`DatasetBuilder`](crate::DatasetBuilder).
///
/// A staged dataset reports [`FilterParameters::Pending`] until serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    /// The filter identifier encoded in the pipeline message.
    id: FilterId,
    /// The recorded filter name, if present.
    name: Option<String>,
    /// The interpreted parameters, or their opaque or pending classification.
    parameters: FilterParameters,
    flags: u16,
    client_data: Vec<u32>,
}

impl Filter {
    /// Returns the filter identifier recorded in the pipeline.
    ///
    /// Returns the configured identifier for a staged dataset.
    pub fn id(&self) -> FilterId {
        self.id
    }

    /// Returns the name recorded in the pipeline message, if present.
    ///
    /// The recorded name is independent of the identifier. A built-in filter's recorded name may
    /// be absent.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns whether bit 0 (`H5Z_FLAG_OPTIONAL`) of the recorded flags is set.
    ///
    /// The writer may omit an optional filter if it fails during output. Inspect each chunk's
    /// disposition through [`Chunk::filters`].
    pub fn is_optional(&self) -> bool {
        self.flags & crate::filter_pipeline::H5Z_FLAG_OPTIONAL != 0
    }

    /// Returns an interpretation of the recorded client data for this filter's identifier.
    ///
    /// Use [`Self::client_data`] for the complete encoded parameter vector.
    pub fn parameters(&self) -> &FilterParameters {
        &self.parameters
    }

    /// Returns the complete recorded flag word, including reserved bits.
    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// Returns the complete original parameter vector in its recorded order.
    ///
    /// Includes values that are not represented by [`FilterParameters`].
    /// Returns an empty slice for [`FilterParameters::Pending`].
    pub fn client_data(&self) -> &[u32] {
        &self.client_data
    }
}

/// Crate-internal constructors for [`Filter`].
pub(crate) trait FilterExt: Sized {
    /// Builds a staged filter description whose parameters are [`FilterParameters::Pending`].
    fn pending(id: FilterId, is_optional: bool) -> Self;

    /// Parses a decoded [`FilterDescription`] into an inspected [`Filter`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFilterId`] if the filter identifier is zero. Returns
    /// [`FormatError::InvalidFilterParameterCount`], [`FormatError::InvalidDeflateLevel`],
    /// [`FormatError::InvalidShuffleElementSize`], or a scale-offset [`FormatError`] variant if
    /// an interpreted filter's client data is invalid.
    fn from_description(description: FilterDescription) -> Result<Self, FormatError>;
}

impl FilterExt for Filter {
    fn pending(id: FilterId, is_optional: bool) -> Self {
        Self {
            id,
            name: None,
            parameters: FilterParameters::Pending,
            flags: if is_optional {
                crate::filter_pipeline::H5Z_FLAG_OPTIONAL
            } else {
                0
            },
            client_data: Vec::new(),
        }
    }

    fn from_description(
        FilterDescription {
            filter_id,
            name,
            flags,
            client_data,
        }: FilterDescription,
    ) -> Result<Self, FormatError> {
        let id = FilterId::try_from(filter_id)?;
        let parameters = FilterParameters::parse(id, &client_data)?;
        Ok(Self {
            id,
            name,
            parameters,
            flags,
            client_data,
        })
    }
}

/// The interpreted parameters or interpretation state of a [`Filter`].
///
/// The reader checks the parameter counts and values of the interpreted filters. Match the
/// interpretations needed by the application, with a fallback to [`Filter::client_data`] for
/// the complete encoded parameter vector.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FilterParameters {
    /// The Deflate compression level.
    Deflate(DeflateLevel),
    /// The number of bytes per element for byte shuffling.
    Shuffle(NonZeroU32),
    /// A Fletcher32 checksum, which has no client-data values.
    Fletcher32,
    /// The integer or decimal floating-point scale-offset mode.
    ScaleOffset(ScaleOffsetParameters),
    /// Raw parameters for a filter or mode that this API does not interpret.
    Opaque,
    /// Parameters of a staged dataset that have not yet been serialized.
    ///
    /// Inspect the pipeline again after [`File::commit`](crate::File::commit) for the encoded
    /// parameters and their interpretation.
    Pending,
}

impl FilterParameters {
    pub(super) fn parse(id: FilterId, values: &[u32]) -> Result<Self, FormatError> {
        Ok(match id {
            FilterId::Deflate => {
                let [level] = values else {
                    return Err(FormatError::InvalidFilterParameterCount {
                        filter_id: id.get(),
                        expected: 1,
                        actual: values.len(),
                    });
                };
                Self::Deflate(DeflateLevel::try_from(*level)?)
            }
            FilterId::Shuffle => {
                let [size] = values else {
                    return Err(FormatError::InvalidFilterParameterCount {
                        filter_id: id.get(),
                        expected: 1,
                        actual: values.len(),
                    });
                };
                Self::Shuffle(
                    NonZeroU32::new(*size)
                        .ok_or(FormatError::InvalidShuffleElementSize { size: *size })?,
                )
            }
            FilterId::Fletcher32 => {
                if !values.is_empty() {
                    return Err(FormatError::InvalidFilterParameterCount {
                        filter_id: id.get(),
                        expected: 0,
                        actual: values.len(),
                    });
                }
                Self::Fletcher32
            }
            FilterId::ScaleOffset => {
                let mode = hdf5_pure_filter::__private::parse_scale_offset_parameters(values)?;
                match mode {
                    Some(mode) => Self::ScaleOffset(ScaleOffsetParameters {
                        mode: ScaleOffset::from_filter_mode(mode),
                    }),
                    None => Self::Opaque,
                }
            }
            _ => Self::Opaque,
        })
    }
}

/// The interpreted mode of a stored scale-offset filter.
///
/// The complete parameter vector is available through [`Filter::client_data`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScaleOffsetParameters {
    pub(super) mode: ScaleOffset,
}

impl ScaleOffsetParameters {
    /// Returns the stored integer precision or decimal scaling mode.
    pub fn mode(&self) -> ScaleOffset {
        self.mode
    }
}

/// A nonzero identifier stored in an HDF5 filter pipeline.
///
/// Identifiers are available independently of codec features. Versions 1 and 2 of the filter
/// pipeline message are defined in "The Data Storage - Filter Pipeline Message" of the [format
/// specification, version 4.0][spec]. The reader preserves identifiers without a named variant in
/// [`Custom`](Self::Custom).
///
/// Use [`Self::get`] to compare numeric identifiers independently of their classification as
/// named or [`Custom`](Self::Custom) variants.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FilterId {
    /// Deflate compression.
    Deflate,
    /// Shuffling of data-element bytes.
    Shuffle,
    /// Fletcher32 checksums.
    Fletcher32,
    /// SZIP compression.
    Szip,
    /// N-bit packing.
    Nbit,
    /// Scale-offset compression.
    ScaleOffset,
    /// LZF compression.
    Lzf,
    /// ZFP compression.
    Zfp,
    /// An identifier without a named variant in this enum.
    Custom(CustomFilterId),
}

impl FilterId {
    /// Returns the identifier encoded in the filter pipeline message.
    pub const fn get(self) -> u16 {
        match self {
            Self::Deflate => FILTER_DEFLATE,
            Self::Shuffle => FILTER_SHUFFLE,
            Self::Fletcher32 => FILTER_FLETCHER32,
            Self::Szip => FILTER_SZIP,
            Self::Nbit => FILTER_NBIT,
            Self::ScaleOffset => FILTER_SCALEOFFSET,
            Self::Lzf => FILTER_LZF,
            Self::Zfp => FILTER_ZFP,
            Self::Custom(id) => id.get(),
        }
    }

    /// Returns the registered filter name, or [`None`] for [`Custom`](Self::Custom).
    pub(super) fn name(self) -> Option<&'static str> {
        Some(match self {
            Self::Deflate => "deflate",
            Self::Shuffle => "shuffle",
            Self::Fletcher32 => "fletcher32",
            Self::Szip => "szip",
            Self::Nbit => "nbit",
            Self::ScaleOffset => "scaleoffset",
            Self::Lzf => "lzf",
            Self::Zfp => "zfp",
            Self::Custom(_) => return None,
        })
    }
}

impl TryFrom<u16> for FilterId {
    type Error = FormatError;

    /// Parses an encoded filter identifier.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFilterId`] if `id` is zero.
    fn try_from(id: u16) -> Result<Self, FormatError> {
        Ok(match id {
            FILTER_RESERVED => return Err(FormatError::InvalidFilterId { id }),
            FILTER_DEFLATE => Self::Deflate,
            FILTER_SHUFFLE => Self::Shuffle,
            FILTER_FLETCHER32 => Self::Fletcher32,
            FILTER_SZIP => Self::Szip,
            FILTER_NBIT => Self::Nbit,
            FILTER_SCALEOFFSET => Self::ScaleOffset,
            FILTER_LZF => Self::Lzf,
            FILTER_ZFP => Self::Zfp,
            id => Self::Custom(CustomFilterId(id)),
        })
    }
}

/// A nonzero filter identifier without a named [`FilterId`] variant.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CustomFilterId(u16);

impl CustomFilterId {
    /// Returns the identifier encoded in the filter pipeline message.
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl TryFrom<u16> for CustomFilterId {
    type Error = FormatError;

    /// Parses an identifier without a named [`FilterId`] variant.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidFilterId`] if `id` is zero, and
    /// [`FormatError::InvalidCustomFilterId`] if `id` has a named [`FilterId`] variant.
    fn try_from(id: u16) -> Result<Self, FormatError> {
        match FilterId::try_from(id)? {
            FilterId::Custom(id) => Ok(id),
            _ => Err(FormatError::InvalidCustomFilterId { id }),
        }
    }
}

impl fmt::Display for Filter {
    /// The filter's name and its client data, as `deflate(6)`. A filter this
    /// crate does not name carries its identifier in the same parentheses —
    /// `custom(id=40000)` — so the parentheses hold the filter's parameters and
    /// nothing else.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let well_known = self.id().name();
        match well_known {
            Some(name) => f.write_str(name)?,
            // Recorded by the file, so escaped for the same reason a compound's
            // member name is.
            None => write!(f, "{}", EscapedName(self.name().unwrap_or("filter")))?,
        }

        // An unnamed identifier is a parameter of its own, and comes first.
        let write_id = well_known.is_none();
        if write_id || !self.client_data().is_empty() {
            f.write_str("(")?;
            if write_id {
                write!(f, "id={}", self.id().get())?;
            }
            for (i, value) in self.client_data().iter().enumerate() {
                if write_id || i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{value}")?;
            }
            f.write_str(")")?;
        }

        if self.parameters() == &FilterParameters::Pending {
            f.write_str(" [pending]")?;
        }
        if self.is_optional() {
            f.write_str(" [optional]")?;
        }
        Ok(())
    }
}
