//! Writer configuration options for MATLAB v7.3 files.
//!
//! [`Options`] configures string representation, 1-D vector orientation,
//! invalid-name handling, compression, empty-value markers, and the upper HDF5
//! format version bound.

use hdf5_pure::{DeflateLevel, LibVer};
#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// MATLAB class emitted for string values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum StringClass {
    /// Encodes strings as `char` (UTF-16 row vector).
    Char,
    /// Encodes strings as MATLAB `string` objects via `mxOPAQUE_CLASS`.
    String,
}

/// MATLAB matrix orientation for 1-D vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OneDimensionalMode {
    /// MATLAB shape `[N, 1]`.
    ColumnVector,
    /// MATLAB shape `[1, N]`.
    RowVector,
}

/// Handling of `null` or `Option::None` in struct fields, map values, and
/// sequence elements.
///
/// At the file root, `None`, `()`, and unit structs produce a valid MAT file
/// with zero variables under every policy except [`NullPolicy::Error`], which
/// rejects them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum NullPolicy {
    /// Writes `None` as MATLAB `struct([])` (an empty struct array).
    ///
    /// The field stays present in its parent struct so MATLAB code can access
    /// it and check `isempty(fieldnames(x))`. Under
    /// [`EmptyMarkerEncoding::DataAsDims`], `isempty(x)` also reports `true`.
    ///
    /// When deserializing, this marker decodes into `Option<T>` as `None`,
    /// `Vec<T>` as empty, `serde_json::Value` as `Null`, and `()` as `()`. It
    /// fails to deserialize into a bare scalar, `String`, struct, or map, even
    /// with `#[serde(default)]`, because the field is present.
    EmptyStructArray,
    /// Omits the field from its parent struct.
    ///
    /// Sequence elements cannot be omitted without changing the cell array's
    /// dimensions, so a null element inside a sequence uses the `struct([])`
    /// marker.
    ///
    /// At the file root, this produces a valid MAT file with zero variables.
    Omit,
    /// Rejects `None` with an error, including at the file root.
    Error,
}

/// Encoding for fieldless (unit) enum variants during serde serialization.
///
/// The deserializer accepts either a variant name or a numeric index regardless
/// of this setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum UnitVariantEncoding {
    /// Writes the variant name, honoring `#[serde(rename)]`.
    Name,
    /// Writes the variant's zero-based declaration index as a `uint32`.
    ///
    /// Serde reports declaration order starting at zero and ignores explicit
    /// discriminants, so `enum E { A = 5 }` writes `0`. Reordering or inserting
    /// variants changes the encoded index.
    Index,
}

/// Encoding for an empty sequence during serde serialization.
///
/// An empty serde sequence provides no element type from which to infer a
/// MATLAB class, so this policy selects the output class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum EmptySequencePolicy {
    /// Writes an empty `double` array (`[]`).
    DoubleArray,
    /// Writes an empty cell array (`{}`).
    Cell,
}

/// Handling of struct field names or keys that are not valid MATLAB
/// identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum InvalidNamePolicy {
    /// Rejects invalid names with an error.
    Error,
    /// Rewrites invalid names into valid identifiers and resolves collisions
    /// with numeric suffixes.
    Sanitize,
}

/// Handling of input values with no direct MATLAB encoding (such as `bf16`,
/// `f16`, 128-bit integers, or unknown extensions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum UnsupportedPolicy {
    /// Rejects unsupported values with an error.
    Error,
    /// Converts unsupported scalar values to MATLAB `string` objects.
    StringFallback,
    /// Widens `bf16` and `f16` values to MATLAB `single`.
    LossyNumericWidening,
}

/// HDF5 dataset compression settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Compression {
    /// No compression (no chunking).
    None,
    /// Deflate compression with an optional shuffle filter.
    ///
    /// With `serde`, the level is serialized as a number. Deserialization rejects values
    /// outside `0..=9`.
    Deflate {
        /// The level passed to the compressor.
        #[cfg_attr(
            feature = "serde",
            serde(
                serialize_with = "serialize_deflate_level",
                deserialize_with = "deserialize_deflate_level"
            )
        )]
        level: DeflateLevel,
        /// Enables the HDF5 byte-shuffle filter before deflate.
        shuffle: bool,
    },
}

/// Handling of row-major matrix payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RowMajorPolicy {
    /// Transposes row-major payloads into MATLAB column-major order.
    ReorderToColumnMajor,
    /// Rejects row-major payloads with an error.
    Error,
}

/// On-disk encoding for empty MATLAB values such as `[]` or `struct([])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum EmptyMarkerEncoding {
    /// Zero-element dataset of shape `[0, 0]` with `MATLAB_empty = 1`.
    ZeroElement,
    /// `uint64` dataset holding the MATLAB dimension vector with
    /// `MATLAB_empty = 1`.
    DataAsDims,
}

/// Configuration options for MATLAB v7.3 writers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
// Applied at the struct level so older serialized `Options` values load with defaults for newer fields.
#[cfg_attr(feature = "serde", serde(default))]
#[non_exhaustive]
pub struct Options {
    /// MATLAB class for string values.
    pub string_class: StringClass,
    /// HDF5 dataset compression settings.
    pub compression: Compression,
    /// Policy for invalid MATLAB identifiers.
    pub invalid_name_policy: InvalidNamePolicy,
    /// Policy for `null` and `Option::None` values.
    pub null_policy: NullPolicy,
    /// Encoding for fieldless enum variants in serde serialization.
    pub unit_variant_encoding: UnitVariantEncoding,
    /// Encoding for empty sequences in serde serialization.
    pub empty_sequence_policy: EmptySequencePolicy,
    /// Policy for values with no direct MATLAB encoding.
    pub unsupported_policy: UnsupportedPolicy,
    /// MATLAB orientation for 1-D vectors.
    pub one_dimensional_mode: OneDimensionalMode,
    /// Policy for row-major matrix payloads.
    pub row_major_policy: RowMajorPolicy,
    /// On-disk encoding for empty MATLAB values.
    pub empty_marker_encoding: EmptyMarkerEncoding,
    /// Upper HDF5 on-disk format bound passed to
    /// [`FileBuilder::with_libver_bounds`](hdf5_pure::FileBuilder::with_libver_bounds).
    ///
    /// Defaults to [`LibVer::V18`] for compatibility with MATLAB's `load`,
    /// which rejects version 3 superblocks even in releases linking HDF5 1.10.
    ///
    /// Enabling [`Compression::Deflate`] requires [`LibVer::V110`] because
    /// chunked storage uses HDF5 1.10 chunk indices. Combining compression with
    /// [`LibVer::V18`] returns
    /// [`MatError::CompressionNeedsNewerFormat`](crate::MatError::CompressionNeedsNewerFormat).
    pub libver: LibVer,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            string_class: StringClass::Char,
            compression: Compression::None,
            invalid_name_policy: InvalidNamePolicy::Error,
            null_policy: NullPolicy::EmptyStructArray,
            unit_variant_encoding: UnitVariantEncoding::Name,
            empty_sequence_policy: EmptySequencePolicy::DoubleArray,
            unsupported_policy: UnsupportedPolicy::Error,
            one_dimensional_mode: OneDimensionalMode::ColumnVector,
            row_major_policy: RowMajorPolicy::ReorderToColumnMajor,
            empty_marker_encoding: EmptyMarkerEncoding::DataAsDims,
            libver: LibVer::V18,
        }
    }
}

impl Options {
    /// Returns [`Options::default`] with `string_class` set to
    /// [`StringClass::String`].
    pub fn with_modern_strings() -> Self {
        Self {
            string_class: StringClass::String,
            ..Self::default()
        }
    }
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
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[cfg(feature = "serde")]
    #[case::level_zero(DeflateLevel::Zero)]
    #[case::level_six(DeflateLevel::Six)]
    #[case::level_nine(DeflateLevel::Nine)]
    fn serializes_typed_deflate_as_a_number(#[case] level: DeflateLevel) {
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

    #[rstest]
    #[cfg(feature = "serde")]
    #[case::above_level_limit(10)]
    #[case::byte_limit(u8::MAX)]
    fn rejects_invalid_deflate_during_deserialization(#[case] level: u8) {
        let value = serde_json::json!({"Deflate": {"level": level, "shuffle": true}});
        let error = serde_json::from_value::<Compression>(value).unwrap_err();
        assert_eq!(error.classify(), serde_json::error::Category::Data);
        assert_eq!(
            error.to_string(),
            hdf5_pure::FormatError::InvalidDeflateLevel {
                level: u32::from(level),
            }
            .to_string()
        );
    }

    #[test]
    fn default_options_use_char_strings_and_error_on_invalid_names() {
        let o = Options::default();
        assert_eq!(o.string_class, StringClass::Char);
        assert_eq!(o.invalid_name_policy, InvalidNamePolicy::Error);
    }

    #[test]
    fn default_options_use_data_as_dims_and_v18() {
        let o = Options::default();
        assert_eq!(o.empty_marker_encoding, EmptyMarkerEncoding::DataAsDims);
        assert_eq!(o.libver, LibVer::V18);
    }

    #[test]
    fn default_options_use_variant_name_and_empty_double_array() {
        let o = Options::default();
        assert_eq!(o.unit_variant_encoding, UnitVariantEncoding::Name);
        assert_eq!(o.empty_sequence_policy, EmptySequencePolicy::DoubleArray);
    }

    #[test]
    fn with_modern_strings_sets_string_class() {
        let o = Options::with_modern_strings();
        assert_eq!(o.string_class, StringClass::String);
        assert_eq!(o.empty_marker_encoding, EmptyMarkerEncoding::DataAsDims);
    }
}
