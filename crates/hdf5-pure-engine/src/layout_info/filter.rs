//! Inspected filter pipeline entries, identifiers, and interpreted parameters.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;

use hdf5_pure_core::__private::EscapedName;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::ScaleOffset;
use hdf5_pure_core::ZfpRate;
use hdf5_pure_filter::__private::H5Z_FLAG_OPTIONAL;
use hdf5_pure_format::__private::FilterDescription;

#[cfg(doc)]
use super::Chunk;
use crate::chunked_write::{FilterKind, FilterSpec};

/// An immutable description of a filter inspected in a dataset's pipeline.
///
/// Obtain filters in application order from
/// `Dataset::filter_pipeline`.
/// The reader preserves the recorded identifier, name, flags, and client data. Interpreted
/// parameters correspond to that identifier and client data. Configure filters for writing
/// through `DatasetBuilder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    /// The filter identifier encoded in the pipeline message.
    id: FilterId,
    /// The recorded filter name, if present.
    recorded_name: Option<String>,
    /// The interpreted parameters, or their opaque classification.
    parameters: FilterParameters,
    flags: u16,
    client_data: Vec<u32>,
}

impl Filter {
    /// Returns the filter identifier recorded in the pipeline.
    ///
    /// Returns the configured identifier for a staged dataset.
    #[must_use]
    pub const fn id(&self) -> FilterId {
        self.id
    }

    /// Returns the name recorded in the pipeline message, if present.
    ///
    /// The recorded name is independent of the identifier. A built-in filter's recorded name may
    /// be absent.
    #[must_use]
    pub fn recorded_name(&self) -> Option<&str> {
        self.recorded_name.as_deref()
    }

    /// Returns whether bit 0 (`H5Z_FLAG_OPTIONAL`) of the recorded flags is set.
    ///
    /// The writer may omit an optional filter if it fails during output. Inspect each chunk's
    /// disposition through [`Chunk::filters`].
    #[must_use]
    pub const fn is_optional(&self) -> bool {
        self.flags & H5Z_FLAG_OPTIONAL != 0
    }

    /// Returns an interpretation of the recorded client data for this filter's identifier.
    ///
    /// Returns the configured parameters for a staged dataset before serialization. Use
    /// [`Self::client_data`] for the complete encoded parameter vector.
    #[must_use]
    pub const fn parameters(&self) -> FilterParameters {
        self.parameters
    }

    /// Returns the complete recorded flag word, including reserved bits.
    #[must_use]
    pub const fn flags(&self) -> u16 {
        self.flags
    }

    /// Returns the complete original parameter vector in its recorded order.
    ///
    /// Includes values that are not represented by [`FilterParameters`].
    /// Returns an empty slice for a staged dataset before serialization.
    #[must_use]
    pub fn client_data(&self) -> &[u32] {
        &self.client_data
    }

    /// Builds an inspected [`Filter`] from a staged [`FilterSpec`] before serialization.
    ///
    /// Calls `element_size` only for [`FilterKind::Shuffle`] to populate
    /// [`FilterParameters::Shuffle`]. Leaves `recorded_name` as `None` and `client_data` empty.
    ///
    /// # Errors
    ///
    /// Propagates the [`FormatError`] returned by `element_size` for a shuffle filter.
    pub(crate) fn from_staged(
        spec: FilterSpec,
        element_size: impl FnOnce() -> Result<NonZeroU32, FormatError>,
    ) -> Result<Self, FormatError> {
        let id = spec.kind.filter_id();
        let parameters = match spec.kind {
            #[cfg(feature = "zfp")]
            FilterKind::Zfp(rate) => FilterParameters::Zfp(rate),
            FilterKind::ScaleOffset(mode, _) => FilterParameters::ScaleOffset(mode),
            FilterKind::Shuffle => FilterParameters::Shuffle(element_size()?),
            FilterKind::Lzf => FilterParameters::Lzf,
            FilterKind::Deflate(level) => FilterParameters::Deflate(level),
            FilterKind::Fletcher32 => FilterParameters::Fletcher32,
        };
        Ok(Self {
            id,
            recorded_name: None,
            parameters,
            flags: if spec.optional { H5Z_FLAG_OPTIONAL } else { 0 },
            client_data: Vec::new(),
        })
    }
}

/// Crate-internal constructors for [`Filter`].
pub trait FilterExt: Sized {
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
            recorded_name: name,
            parameters,
            flags,
            client_data,
        })
    }
}

/// The interpreted parameters of a [`Filter`].
///
/// The reader validates the parameter counts and values of Deflate, Shuffle, Fletcher32, and
/// Scale-Offset entries. LZF entries report [`Self::Lzf`], fixed-rate ZFP entries report
/// [`Self::Zfp`], and other filters or unrecognized modes report [`Self::Opaque`]. Match the
/// variants needed by the application, falling back to [`Filter::client_data`] for the complete
/// encoded parameter vector.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterParameters {
    /// The Deflate compression level.
    ///
    /// Empty client data in a Deflate filter entry parses as [`DeflateLevel::Six`].
    Deflate(DeflateLevel),
    /// The number of bytes per element for byte shuffling.
    Shuffle(NonZeroU32),
    /// A Fletcher32 checksum, which has no client-data values.
    Fletcher32,
    /// The integer or decimal floating-point scale-offset mode.
    ScaleOffset(ScaleOffset),
    /// An LZF compression filter, which has no configurable parameters.
    ///
    /// Any recorded client-data values remain available through [`Filter::client_data`].
    Lzf,
    /// A fixed-rate ZFP compression rate in bits per value.
    ///
    /// Non-rate ZFP modes and unrecognized ZFP client data parse as [`Self::Opaque`].
    Zfp(ZfpRate),
    /// Raw parameters for a filter or mode that this API does not interpret.
    Opaque,
}

impl FilterParameters {
    pub(super) fn parse(id: FilterId, values: &[u32]) -> Result<Self, FormatError> {
        Ok(match id {
            FilterId::Deflate => match values {
                [] => Self::Deflate(DeflateLevel::Six),
                [level] => Self::Deflate(DeflateLevel::try_from(*level)?),
                _ => {
                    return Err(FormatError::InvalidFilterParameterCount {
                        filter_id: id.get(),
                        expected: 1,
                        actual: values.len(),
                    });
                }
            },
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
                    Some(mode) => Self::ScaleOffset(mode),
                    None => Self::Opaque,
                }
            }
            FilterId::Lzf => Self::Lzf,
            FilterId::Zfp => match hdf5_pure_filter::__private::parse_zfp_rate_parameters(values) {
                Some(rate) => Self::Zfp(rate),
                None => Self::Opaque,
            },
            FilterId::Szip | FilterId::Nbit | FilterId::Custom(_) | _ => Self::Opaque,
        })
    }
}

impl fmt::Display for Filter {
    /// Formats the filter's name and its client data, such as `deflate(6)`.
    ///
    /// A filter this crate does not name includes its identifier in the same parentheses, as
    /// `custom(id=40000)`, so the parentheses hold the filter's parameters and nothing else.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let well_known = self.id().name();
        match well_known {
            Some(name) => f.write_str(name)?,
            // Recorded by the file, so escaped for the same reason a compound's
            // member name is.
            None => write!(
                f,
                "{}",
                EscapedName(self.recorded_name().unwrap_or("filter"))
            )?,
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

        if self.is_optional() {
            f.write_str(" [optional]")?;
        }
        Ok(())
    }
}
