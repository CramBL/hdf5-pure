//! Guards the `#[non_exhaustive]` seals and auto traits on the `hdf5-pure-mat` public API.
//!
//! Sealed enums are matched exhaustively with a `_` arm under `#![deny(unreachable_patterns)]`,
//! so removing `#[non_exhaustive]` makes the wildcard arm unreachable and fails compilation.
//! Sealed structs cannot be constructed or destructured without `..` from an external crate, and
//! a redundant `..` is not linted, so these tests check their attributes directly in the crate
//! sources.

#![deny(unreachable_patterns)]

use core::panic::{RefUnwindSafe, UnwindSafe};
use std::fs;
use std::path::Path;

use hdf5_pure_mat::{
    Block, Blocking, Compression, EmptyMarkerEncoding, EmptySequencePolicy, InvalidNamePolicy,
    MatBuilder, MatClass, MatError, NullPolicy, OneDimensionalMode, StringClass,
    UnitVariantEncoding,
};

#[test]
fn sealed_enums_require_wildcard_arm() {
    fn mat_class(class: MatClass) {
        match class {
            MatClass::Cell
            | MatClass::Char
            | MatClass::Double
            | MatClass::Int8
            | MatClass::Int16
            | MatClass::Int32
            | MatClass::Int64
            | MatClass::Logical
            | MatClass::Single
            | MatClass::Struct
            | MatClass::UInt8
            | MatClass::UInt16
            | MatClass::UInt32
            | MatClass::UInt64 => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn mat_error(error: &MatError) {
        match error {
            MatError::BlockSizeMismatch { .. }
            | MatError::CompressionNeedsNewerFormat
            | MatError::CompressionUnsupportedForBlocks
            | MatError::Custom(_)
            | MatError::Format(_)
            | MatError::Hdf5(_)
            | MatError::InvalidUserblock(_)
            | MatError::MissingField(_)
            | MatError::MixedSequenceElementTypes
            | MatError::RootMustBeStruct
            | MatError::ShapeMismatch { .. }
            | MatError::Source(_)
            | MatError::StructArrayFieldShape { .. }
            | MatError::UnknownClass(_)
            | MatError::UnsupportedMatlabClass(_)
            | MatError::UnsupportedType(_)
            | MatError::Utf16Decode(_) => {}
            #[cfg(feature = "std")]
            MatError::Io(_) => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn string_class(class: StringClass) {
        match class {
            StringClass::Char | StringClass::String => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn one_dimensional_mode(mode: OneDimensionalMode) {
        match mode {
            OneDimensionalMode::ColumnVector | OneDimensionalMode::RowVector => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn null_policy(policy: NullPolicy) {
        match policy {
            NullPolicy::EmptyStructArray | NullPolicy::Error | NullPolicy::Omit => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn unit_variant_encoding(encoding: UnitVariantEncoding) {
        match encoding {
            UnitVariantEncoding::Index | UnitVariantEncoding::Name => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn empty_sequence_policy(policy: EmptySequencePolicy) {
        match policy {
            EmptySequencePolicy::Cell | EmptySequencePolicy::DoubleArray => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn invalid_name_policy(policy: InvalidNamePolicy) {
        match policy {
            InvalidNamePolicy::Error | InvalidNamePolicy::Sanitize => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn compression(compression: Compression) {
        match compression {
            Compression::Deflate { .. } | Compression::None => {}
            _ => panic!("unlisted variant"),
        }
    }

    fn empty_marker_encoding(encoding: EmptyMarkerEncoding) {
        match encoding {
            EmptyMarkerEncoding::DataAsDims | EmptyMarkerEncoding::ZeroElement => {}
            _ => panic!("unlisted variant"),
        }
    }

    mat_class(MatClass::Double);
    mat_error(&MatError::RootMustBeStruct);
    string_class(StringClass::Char);
    one_dimensional_mode(OneDimensionalMode::ColumnVector);
    null_policy(NullPolicy::EmptyStructArray);
    unit_variant_encoding(UnitVariantEncoding::Name);
    empty_sequence_policy(EmptySequencePolicy::DoubleArray);
    invalid_name_policy(InvalidNamePolicy::Error);
    compression(Compression::None);
    empty_marker_encoding(EmptyMarkerEncoding::DataAsDims);
}

#[cfg(feature = "serde")]
#[test]
fn sealed_serde_enums_require_wildcard_arm() {
    use hdf5_pure_mat::MatColumn;

    fn mat_column(column: &MatColumn) {
        match column {
            MatColumn::Categorical(_)
            | MatColumn::Datetime(_)
            | MatColumn::Duration(_)
            | MatColumn::Logical(_)
            | MatColumn::Numeric(_)
            | MatColumn::Other
            | MatColumn::Text(_) => {}
            _ => panic!("unlisted variant"),
        }
    }

    mat_column(&MatColumn::Other);
}

#[test]
fn sealed_structs_have_non_exhaustive_attribute() {
    fn reference_live(block: &Block, blocking: &Blocking) -> usize {
        block.index + blocking.block_count
    }
    let _: fn(&Block, &Blocking) -> usize = reference_live;

    for (file, decl) in [
        ("src/producer.rs", "pub struct Block {"),
        ("src/producer.rs", "pub struct Blocking {"),
    ] {
        assert!(
            sealed_in_source(file, decl),
            "`{decl}` in {file} lost its #[non_exhaustive] attribute"
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn sealed_serde_structs_have_non_exhaustive_attribute() {
    use hdf5_pure_mat::{MatCategorical, MatDatetime, MatDuration, MatEnum};

    fn reference_live(
        datetime: &MatDatetime,
        duration: &MatDuration,
        categorical: &MatCategorical,
        mat_enum: &MatEnum,
    ) -> usize {
        datetime.millis_utc.len()
            + duration.millis.len()
            + categorical.codes.len()
            + mat_enum.names.len()
    }
    let _: fn(&MatDatetime, &MatDuration, &MatCategorical, &MatEnum) -> usize = reference_live;

    for (file, decl) in [
        ("src/opaque.rs", "pub struct MatDatetime {"),
        ("src/opaque.rs", "pub struct MatDuration {"),
        ("src/opaque.rs", "pub struct MatCategorical {"),
        ("src/opaque.rs", "pub struct MatEnum {"),
    ] {
        assert!(
            sealed_in_source(file, decl),
            "`{decl}` in {file} lost its #[non_exhaustive] attribute"
        );
    }
}

#[test]
fn mat_builder_implements_send_sync_and_unwind_safe() {
    fn assert_traits<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}

    assert_traits::<MatBuilder>();
}

/// Returns whether `decl` in `file` has `#[non_exhaustive]` in the attributes and comments
/// directly above it.
///
/// # Panics
///
/// Panics if `file` cannot be read or does not contain `decl`.
fn sealed_in_source(file: &str, decl: &str) -> bool {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = fs::read_to_string(root.join(file))
        .unwrap_or_else(|error| panic!("cannot read {file}: {error}"));
    let (before, _) = src
        .split_once(decl)
        .unwrap_or_else(|| panic!("{file} no longer declares `{decl}`"));
    before
        .lines()
        .rev()
        .take_while(|line| {
            let trimmed = line.trim();
            trimmed.starts_with('#') || trimmed.starts_with("///") || trimmed.starts_with("//")
        })
        .any(|line| line.trim() == "#[non_exhaustive]")
}
