//! Writer configuration options and encoding policies for MAT v7.3 files.

use hdf5_pure_core::DeflateLevel;
use hdf5_pure_engine::LibVer;
#[cfg(feature = "serde")]
use serde::Deserialize;
#[cfg(feature = "serde")]
use serde::Deserializer;
#[cfg(feature = "serde")]
use serde::Serialize;
#[cfg(feature = "serde")]
use serde::Serializer;

/// Configuration options for MAT v7.3 writers.
///
/// The default options select HDF5 1.8 ([`LibVer::V18`]), UTF-16 `char` strings, column vectors
/// for 1-D arrays, uncompressed storage, and strict identifier checking. Construct with
/// [`Options::new`] or [`Options::with_modern_strings`] and customize with `with_*` builders.
///
/// With the `serde` feature enabled, omitted fields deserialize to their [`Options::default`]
/// values.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::DeflateLevel;
/// use hdf5_pure_engine::LibVer;
/// use hdf5_pure_mat::{Compression, OneDimensionalMode, Options, StringClass};
///
/// let options = Options::with_modern_strings()
///     .with_one_dimensional_mode(OneDimensionalMode::RowVector)
///     .with_compression(Compression::Deflate {
///         level: DeflateLevel::Six,
///         shuffle: true,
///     })
///     .with_libver(LibVer::V110);
///
/// assert_eq!(options.string_class(), StringClass::String);
/// assert_eq!(options.one_dimensional_mode(), OneDimensionalMode::RowVector);
/// assert_eq!(options.libver(), LibVer::V110);
/// ```
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Options {
    string_class: StringClass,
    compression: Compression,
    invalid_name_policy: InvalidNamePolicy,
    null_policy: NullPolicy,
    unit_variant_encoding: UnitVariantEncoding,
    empty_sequence_policy: EmptySequencePolicy,
    one_dimensional_mode: OneDimensionalMode,
    empty_marker_encoding: EmptyMarkerEncoding,
    libver: LibVer,
}

impl Options {
    /// Creates default MAT v7.3 writer options.
    ///
    /// Selects [`StringClass::Char`], [`Compression::None`], [`InvalidNamePolicy::Error`],
    /// [`NullPolicy::EmptyStructArray`], [`UnitVariantEncoding::Name`],
    /// [`EmptySequencePolicy::DoubleArray`], [`OneDimensionalMode::ColumnVector`],
    /// [`EmptyMarkerEncoding::DataAsDims`], and [`LibVer::V18`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            string_class: StringClass::Char,
            compression: Compression::None,
            invalid_name_policy: InvalidNamePolicy::Error,
            null_policy: NullPolicy::EmptyStructArray,
            unit_variant_encoding: UnitVariantEncoding::Name,
            empty_sequence_policy: EmptySequencePolicy::DoubleArray,
            one_dimensional_mode: OneDimensionalMode::ColumnVector,
            empty_marker_encoding: EmptyMarkerEncoding::DataAsDims,
            libver: LibVer::V18,
        }
    }

    /// Creates default options with [`StringClass::String`] for MATLAB `string` objects.
    #[must_use]
    pub const fn with_modern_strings() -> Self {
        Self::new().with_string_class(StringClass::String)
    }

    /// Sets the MATLAB class used to encode string values.
    #[must_use]
    pub const fn with_string_class(mut self, string_class: StringClass) -> Self {
        self.string_class = string_class;
        self
    }

    /// Sets the HDF5 dataset compression policy.
    #[must_use]
    pub const fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Sets the policy for invalid MATLAB variable and struct field names.
    #[must_use]
    pub const fn with_invalid_name_policy(
        mut self,
        invalid_name_policy: InvalidNamePolicy,
    ) -> Self {
        self.invalid_name_policy = invalid_name_policy;
        self
    }

    /// Sets the policy for null and `Option::None` values.
    #[must_use]
    pub const fn with_null_policy(mut self, null_policy: NullPolicy) -> Self {
        self.null_policy = null_policy;
        self
    }

    /// Sets the encoding written for fieldless enum variants.
    #[must_use]
    pub const fn with_unit_variant_encoding(
        mut self,
        unit_variant_encoding: UnitVariantEncoding,
    ) -> Self {
        self.unit_variant_encoding = unit_variant_encoding;
        self
    }

    /// Sets the MATLAB class written for empty sequences.
    #[must_use]
    pub const fn with_empty_sequence_policy(
        mut self,
        empty_sequence_policy: EmptySequencePolicy,
    ) -> Self {
        self.empty_sequence_policy = empty_sequence_policy;
        self
    }

    /// Sets the MATLAB vector orientation for 1-D arrays.
    #[must_use]
    pub const fn with_one_dimensional_mode(
        mut self,
        one_dimensional_mode: OneDimensionalMode,
    ) -> Self {
        self.one_dimensional_mode = one_dimensional_mode;
        self
    }

    /// Sets the on-disk encoding for empty array markers.
    #[must_use]
    pub const fn with_empty_marker_encoding(
        mut self,
        empty_marker_encoding: EmptyMarkerEncoding,
    ) -> Self {
        self.empty_marker_encoding = empty_marker_encoding;
        self
    }

    /// Sets the HDF5 file format, which the writers pass as both the lower and the upper
    /// library-version bound.
    ///
    /// Defaults to [`LibVer::V18`] for compatibility with MATLAB's `load`. Set to [`LibVer::V110`]
    /// when enabling [`Compression::Deflate`].
    #[must_use]
    pub const fn with_libver(mut self, libver: LibVer) -> Self {
        self.libver = libver;
        self
    }

    /// Returns the MATLAB class written for string values.
    ///
    /// Defaults to [`StringClass::Char`].
    pub const fn string_class(&self) -> StringClass {
        self.string_class
    }

    /// Returns the dataset compression policy.
    ///
    /// Defaults to [`Compression::None`].
    pub const fn compression(&self) -> Compression {
        self.compression
    }

    /// Returns the policy applied to invalid MATLAB identifiers.
    ///
    /// Defaults to [`InvalidNamePolicy::Error`].
    pub const fn invalid_name_policy(&self) -> InvalidNamePolicy {
        self.invalid_name_policy
    }

    /// Returns the policy applied to null and `Option::None` values.
    ///
    /// Defaults to [`NullPolicy::EmptyStructArray`].
    pub const fn null_policy(&self) -> NullPolicy {
        self.null_policy
    }

    /// Returns the encoding written for fieldless enum variants.
    ///
    /// Defaults to [`UnitVariantEncoding::Name`].
    pub const fn unit_variant_encoding(&self) -> UnitVariantEncoding {
        self.unit_variant_encoding
    }

    /// Returns the MATLAB class written for empty sequences.
    ///
    /// Defaults to [`EmptySequencePolicy::DoubleArray`].
    pub const fn empty_sequence_policy(&self) -> EmptySequencePolicy {
        self.empty_sequence_policy
    }

    /// Returns the MATLAB vector orientation for 1-D arrays.
    ///
    /// Defaults to [`OneDimensionalMode::ColumnVector`].
    pub const fn one_dimensional_mode(&self) -> OneDimensionalMode {
        self.one_dimensional_mode
    }

    /// Returns the on-disk encoding for empty array markers.
    ///
    /// Defaults to [`EmptyMarkerEncoding::DataAsDims`].
    pub const fn empty_marker_encoding(&self) -> EmptyMarkerEncoding {
        self.empty_marker_encoding
    }

    /// Returns the HDF5 file format, which the writers pass as both the lower and the upper
    /// library-version bound.
    ///
    /// Defaults to [`LibVer::V18`].
    pub const fn libver(&self) -> LibVer {
        self.libver
    }
}

impl Default for Options {
    fn default() -> Self {
        Self::new()
    }
}

/// MATLAB class written for string values.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StringClass {
    /// Writes a UTF-16 `char` dataset (`MATLAB_class = "char"`).
    Char,
    /// Writes a MATLAB `string` object using `#refs#` and `#subsystem#/MCOS` metadata.
    String,
}

/// MATLAB orientation for 1-D arrays.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OneDimensionalMode {
    /// Writes a 1-D array as a column vector of MATLAB shape `[N, 1]`.
    ColumnVector,
    /// Writes a 1-D array as a row vector of MATLAB shape `[1, N]`.
    RowVector,
}

/// Policy for null and `Option::None` values in struct fields, maps, and sequences.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NullPolicy {
    /// Writes MATLAB `struct([])`, keeping the field present.
    EmptyStructArray,
    /// Rejects null and `Option::None` values with an error.
    Error,
    /// Omits the field from its parent struct.
    Omit,
}

/// Encoding for fieldless enum variants.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnitVariantEncoding {
    /// Writes the variant's zero-based declaration index as a `uint32`.
    Index,
    /// Writes the variant's name as a MATLAB string.
    Name,
}

/// MATLAB class written for an empty sequence whose element type is unknown.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmptySequencePolicy {
    /// Writes an empty cell array (`{}`).
    Cell,
    /// Writes an empty `double` array (`[]`).
    DoubleArray,
}

/// Policy for invalid MATLAB variable and struct field names.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InvalidNamePolicy {
    /// Rejects invalid names with an error.
    Error,
    /// Rewrites invalid names into valid MATLAB identifiers and appends numeric suffixes on
    /// collisions.
    Sanitize,
}

/// HDF5 dataset compression settings for MAT v7.3 writes.
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Compression {
    /// Applies Deflate compression with an optional byte-shuffle filter.
    ///
    /// With the `serde` feature enabled, `level` serializes as a `u8` in `0..=9` and
    /// deserialization rejects values outside that range.
    Deflate {
        /// Deflate compression level.
        #[cfg_attr(
            feature = "serde",
            serde(
                serialize_with = "serialize_deflate_level",
                deserialize_with = "deserialize_deflate_level"
            )
        )]
        level: DeflateLevel,
        /// Whether to apply the HDF5 byte-shuffle filter before Deflate.
        shuffle: bool,
    },
    /// Writes datasets uncompressed without chunking.
    None,
}

/// On-disk layout for empty array markers (`MATLAB_empty = 1`).
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmptyMarkerEncoding {
    /// Writes a `uint64` dataset whose payload stores the empty array's dimensions.
    DataAsDims,
    /// Writes a zero-element dataset with the empty array's HDF5 storage dimensions.
    ZeroElement,
}

#[cfg(feature = "serde")]
fn serialize_deflate_level<S: Serializer>(
    level: &DeflateLevel,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_u8(level.get())
}

#[cfg(feature = "serde")]
fn deserialize_deflate_level<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<DeflateLevel, D::Error> {
    DeflateLevel::try_from(u8::deserialize(deserializer)?).map_err(serde::de::Error::custom)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "serde")]
    use alloc::string::ToString as _;

    #[cfg(feature = "serde")]
    use hdf5_pure_core::FormatError;
    #[cfg(feature = "serde")]
    use rstest::rstest;

    use super::*;

    const CUSTOM_OPTIONS: Options = Options::new()
        .with_string_class(StringClass::String)
        .with_compression(Compression::Deflate {
            level: DeflateLevel::Six,
            shuffle: true,
        })
        .with_invalid_name_policy(InvalidNamePolicy::Sanitize)
        .with_null_policy(NullPolicy::Omit)
        .with_unit_variant_encoding(UnitVariantEncoding::Index)
        .with_empty_sequence_policy(EmptySequencePolicy::Cell)
        .with_one_dimensional_mode(OneDimensionalMode::RowVector)
        .with_empty_marker_encoding(EmptyMarkerEncoding::ZeroElement)
        .with_libver(LibVer::V110);

    const CUSTOM_STRING_CLASS: StringClass = CUSTOM_OPTIONS.string_class();
    const CUSTOM_COMPRESSION: Compression = CUSTOM_OPTIONS.compression();
    const CUSTOM_INVALID_NAME_POLICY: InvalidNamePolicy = CUSTOM_OPTIONS.invalid_name_policy();
    const CUSTOM_NULL_POLICY: NullPolicy = CUSTOM_OPTIONS.null_policy();
    const CUSTOM_UNIT_VARIANT_ENCODING: UnitVariantEncoding =
        CUSTOM_OPTIONS.unit_variant_encoding();
    const CUSTOM_EMPTY_SEQUENCE_POLICY: EmptySequencePolicy =
        CUSTOM_OPTIONS.empty_sequence_policy();
    const CUSTOM_ONE_DIMENSIONAL_MODE: OneDimensionalMode = CUSTOM_OPTIONS.one_dimensional_mode();
    const CUSTOM_EMPTY_MARKER_ENCODING: EmptyMarkerEncoding =
        CUSTOM_OPTIONS.empty_marker_encoding();
    const CUSTOM_LIBVER: LibVer = CUSTOM_OPTIONS.libver();

    #[test]
    fn options_implements_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<Options>();
    }

    #[test]
    fn default_equals_new_with_expected_field_values() {
        let options = Options::default();
        assert_eq!(options, Options::new());
        assert_eq!(options.string_class(), StringClass::Char);
        assert_eq!(options.compression(), Compression::None);
        assert_eq!(options.invalid_name_policy(), InvalidNamePolicy::Error);
        assert_eq!(options.null_policy(), NullPolicy::EmptyStructArray);
        assert_eq!(options.unit_variant_encoding(), UnitVariantEncoding::Name);
        assert_eq!(
            options.empty_sequence_policy(),
            EmptySequencePolicy::DoubleArray
        );
        assert_eq!(
            options.one_dimensional_mode(),
            OneDimensionalMode::ColumnVector
        );
        assert_eq!(
            options.empty_marker_encoding(),
            EmptyMarkerEncoding::DataAsDims
        );
        assert_eq!(options.libver(), LibVer::V18);
    }

    #[test]
    fn const_setters_and_getters_roundtrip_all_fields() {
        assert_eq!(CUSTOM_STRING_CLASS, StringClass::String);
        assert_eq!(
            CUSTOM_COMPRESSION,
            Compression::Deflate {
                level: DeflateLevel::Six,
                shuffle: true,
            }
        );
        assert_eq!(CUSTOM_INVALID_NAME_POLICY, InvalidNamePolicy::Sanitize);
        assert_eq!(CUSTOM_NULL_POLICY, NullPolicy::Omit);
        assert_eq!(CUSTOM_UNIT_VARIANT_ENCODING, UnitVariantEncoding::Index);
        assert_eq!(CUSTOM_EMPTY_SEQUENCE_POLICY, EmptySequencePolicy::Cell);
        assert_eq!(CUSTOM_ONE_DIMENSIONAL_MODE, OneDimensionalMode::RowVector);
        assert_eq!(
            CUSTOM_EMPTY_MARKER_ENCODING,
            EmptyMarkerEncoding::ZeroElement
        );
        assert_eq!(CUSTOM_LIBVER, LibVer::V110);
    }

    #[test]
    fn modern_strings_constructor_sets_only_string_class() {
        const MODERN: Options = Options::with_modern_strings();
        assert_eq!(
            MODERN,
            Options::new().with_string_class(StringClass::String)
        );
    }

    #[cfg(feature = "serde")]
    #[rstest]
    #[case::level_zero(DeflateLevel::Zero)]
    #[case::level_six(DeflateLevel::Six)]
    #[case::level_nine(DeflateLevel::Nine)]
    fn compression_serializes_deflate_level_as_integer(#[case] level: DeflateLevel) {
        let compression = Compression::Deflate {
            level,
            shuffle: true,
        };
        let value = serde_json::json!({"Deflate": {"level": level.get(), "shuffle": true}});
        assert_eq!(serde_json::to_value(compression).unwrap(), value);
        assert_eq!(
            serde_json::from_value::<Compression>(value).unwrap(),
            compression
        );
    }

    #[cfg(feature = "serde")]
    #[rstest]
    #[case::above_level_limit(10)]
    #[case::byte_limit(u8::MAX)]
    fn compression_rejects_out_of_range_deflate_level(#[case] level: u8) {
        let value = serde_json::json!({"Deflate": {"level": level, "shuffle": true}});
        let error = serde_json::from_value::<Compression>(value).unwrap_err();
        assert_eq!(error.classify(), serde_json::error::Category::Data);
        assert_eq!(
            error.to_string(),
            FormatError::InvalidDeflateLevel {
                level: u32::from(level),
            }
            .to_string()
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn options_deserialization_fills_omitted_fields_with_defaults() {
        let empty: Options = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, Options::new());

        let partial: Options =
            serde_json::from_str(r#"{"string_class":"String","libver":"V110"}"#).unwrap();
        assert_eq!(
            partial,
            Options::new()
                .with_string_class(StringClass::String)
                .with_libver(LibVer::V110)
        );

        let serialized = serde_json::to_string(&CUSTOM_OPTIONS).unwrap();
        let roundtripped: Options = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtripped, CUSTOM_OPTIONS);
    }
}
