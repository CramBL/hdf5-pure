use core::fmt;

use crate::FormatError;

/// A nonzero identifier stored in an HDF5 filter pipeline.
///
/// Identifiers are available independently of codec features. Versions 1 and 2 of the filter
/// pipeline message are defined in "The Data Storage - Filter Pipeline Message" of the [format
/// specification, version 4.0][spec]. The reader preserves identifiers without a named variant in
/// [`Custom`](Self::Custom).
///
/// Use [`Self::get`] to compare numeric identifiers independently of their classification as
/// named or [`Custom`](Self::Custom) variants. [`fmt::Display`] formats named variants by
/// [`Self::name`] and [`Custom`](Self::Custom) variants as `custom(<id>)`.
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
    #[must_use]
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

    /// Returns the canonical lowercase name of a named variant, or [`None`] for
    /// [`Custom`](Self::Custom).
    ///
    /// This name is fixed by the variant and is independent of any name recorded in a file's
    /// filter pipeline message.
    #[must_use]
    pub const fn name(self) -> Option<&'static str> {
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

impl From<FilterId> for u16 {
    fn from(id: FilterId) -> Self {
        id.get()
    }
}

impl From<CustomFilterId> for FilterId {
    fn from(id: CustomFilterId) -> Self {
        Self::Custom(id)
    }
}

impl fmt::Display for FilterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => write!(f, "custom({})", self.get()),
        }
    }
}

/// A nonzero filter identifier without a named [`FilterId`] variant.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CustomFilterId(u16);

impl CustomFilterId {
    /// Returns the identifier encoded in the filter pipeline message.
    #[must_use]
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
            FilterId::Deflate
            | FilterId::Shuffle
            | FilterId::Fletcher32
            | FilterId::Szip
            | FilterId::Nbit
            | FilterId::ScaleOffset
            | FilterId::Lzf
            | FilterId::Zfp => Err(FormatError::InvalidCustomFilterId { id }),
        }
    }
}

impl From<CustomFilterId> for u16 {
    fn from(id: CustomFilterId) -> Self {
        id.get()
    }
}

// Section `subsubsec_fmt4_dataobject_hdr_msg_filter`, version 4.0, defines identifiers 0 through 6.
const FILTER_RESERVED: u16 = 0;
const FILTER_DEFLATE: u16 = 1;
const FILTER_SHUFFLE: u16 = 2;
const FILTER_FLETCHER32: u16 = 3;
const FILTER_SZIP: u16 = 4;
const FILTER_NBIT: u16 = 5;
const FILTER_SCALEOFFSET: u16 = 6;
// Registered third-party HDF5 filter identifiers for LZF and ZFP.
const FILTER_LZF: u16 = 32000;
const FILTER_ZFP: u16 = 32013;
