//! Checks the `#[non_exhaustive]` attributes and sealed traits of `hdf5-pure-mat`'s public API.
//!
//! Each enum test pairs `#![deny(unreachable_patterns)]` with an exhaustive match and a `_` arm,
//! so removing `#[non_exhaustive]` fails to compile. The struct and trait tests assert the
//! attributes and the `sealed::Sealed` supertrait against the crate's source files.

#![deny(unreachable_patterns)]

use std::fs;
use std::path::Path;

use hdf5_pure_mat::{
    Block, BlockElement, Blocking, Compression, EmptyMarkerEncoding, EmptySequencePolicy,
    InvalidNamePolicy, MatClass, MatError, NullPolicy, OneDimensionalMode, Options, RowMajorPolicy,
    StringClass, UnitVariantEncoding, UnsupportedPolicy,
};
#[cfg(feature = "serde")]
use hdf5_pure_mat::{MatCategorical, MatColumn, MatDatetime, MatDuration, MatElement, MatEnum};

#[test]
fn sealed_enums_still_require_a_wildcard_arm() {
    fn mat_class(c: MatClass) {
        match c {
            MatClass::Double
            | MatClass::Single
            | MatClass::Int8
            | MatClass::Int16
            | MatClass::Int32
            | MatClass::Int64
            | MatClass::UInt8
            | MatClass::UInt16
            | MatClass::UInt32
            | MatClass::UInt64
            | MatClass::Char
            | MatClass::Logical
            | MatClass::Struct
            | MatClass::Cell => {}
            _ => {}
        }
    }

    fn string_class(c: StringClass) {
        match c {
            StringClass::Char | StringClass::String => {}
            _ => {}
        }
    }

    fn one_dimensional_mode(m: OneDimensionalMode) {
        match m {
            OneDimensionalMode::ColumnVector | OneDimensionalMode::RowVector => {}
            _ => {}
        }
    }

    fn null_policy(p: NullPolicy) {
        match p {
            NullPolicy::EmptyStructArray | NullPolicy::Omit | NullPolicy::Error => {}
            _ => {}
        }
    }

    fn unit_variant_encoding(e: UnitVariantEncoding) {
        match e {
            UnitVariantEncoding::Name | UnitVariantEncoding::Index => {}
            _ => {}
        }
    }

    fn empty_sequence_policy(p: EmptySequencePolicy) {
        match p {
            EmptySequencePolicy::DoubleArray | EmptySequencePolicy::Cell => {}
            _ => {}
        }
    }

    fn invalid_name_policy(p: InvalidNamePolicy) {
        match p {
            InvalidNamePolicy::Error | InvalidNamePolicy::Sanitize => {}
            _ => {}
        }
    }

    fn unsupported_policy(p: UnsupportedPolicy) {
        match p {
            UnsupportedPolicy::Error
            | UnsupportedPolicy::StringFallback
            | UnsupportedPolicy::LossyNumericWidening => {}
            _ => {}
        }
    }

    fn compression(c: Compression) {
        match c {
            Compression::None | Compression::Deflate { .. } => {}
            _ => {}
        }
    }

    fn row_major_policy(p: RowMajorPolicy) {
        match p {
            RowMajorPolicy::ReorderToColumnMajor | RowMajorPolicy::Error => {}
            _ => {}
        }
    }

    fn empty_marker_encoding(e: EmptyMarkerEncoding) {
        match e {
            EmptyMarkerEncoding::ZeroElement | EmptyMarkerEncoding::DataAsDims => {}
            _ => {}
        }
    }

    fn mat_error(e: &MatError) {
        match e {
            MatError::Hdf5(_)
            | MatError::Format(_)
            | MatError::Io(_)
            | MatError::RootMustBeStruct
            | MatError::UnsupportedType(_)
            | MatError::MixedSequenceElementTypes
            | MatError::ShapeMismatch { .. }
            | MatError::StructArrayFieldShape { .. }
            | MatError::MissingField(_)
            | MatError::UnknownClass(_)
            | MatError::UnsupportedMatlabClass(_)
            | MatError::Utf16Decode(_)
            | MatError::BlockSizeMismatch { .. }
            | MatError::CompressionUnsupportedForBlocks
            | MatError::CompressionNeedsNewerFormat
            | MatError::Custom(_)
            | MatError::Source(_) => {}
            _ => {}
        }
    }

    mat_class(MatClass::Double);
    string_class(StringClass::Char);
    one_dimensional_mode(OneDimensionalMode::ColumnVector);
    null_policy(NullPolicy::EmptyStructArray);
    unit_variant_encoding(UnitVariantEncoding::Name);
    empty_sequence_policy(EmptySequencePolicy::DoubleArray);
    invalid_name_policy(InvalidNamePolicy::Error);
    unsupported_policy(UnsupportedPolicy::Error);
    compression(Compression::None);
    row_major_policy(RowMajorPolicy::ReorderToColumnMajor);
    empty_marker_encoding(EmptyMarkerEncoding::DataAsDims);
    mat_error(&MatError::RootMustBeStruct);
}

#[cfg(feature = "serde")]
#[test]
fn sealed_serde_enums_still_require_a_wildcard_arm() {
    fn mat_column(c: &MatColumn) {
        match c {
            MatColumn::Numeric(_)
            | MatColumn::Logical(_)
            | MatColumn::Text(_)
            | MatColumn::Datetime(_)
            | MatColumn::Duration(_)
            | MatColumn::Categorical(_)
            | MatColumn::Other => {}
            _ => {}
        }
    }

    mat_column(&MatColumn::Other);
}

#[test]
fn sealed_structs_keep_their_attribute() {
    fn _live(options: &Options, block: &Block, blocking: &Blocking) -> usize {
        usize::from(options.string_class == StringClass::Char)
            + block.element_size
            + blocking.block_count
    }

    #[cfg(feature = "serde")]
    fn _live_serde(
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

    let expected = [
        ("src/options.rs", "pub struct Options {"),
        ("src/producer.rs", "pub struct Block {"),
        ("src/producer.rs", "pub struct Blocking {"),
        ("src/opaque.rs", "pub struct MatDatetime {"),
        ("src/opaque.rs", "pub struct MatDuration {"),
        ("src/opaque.rs", "pub struct MatCategorical {"),
        ("src/opaque.rs", "pub struct MatEnum {"),
    ];

    for (file, decl) in expected {
        assert!(
            sealed_in_source(file, decl),
            "`{decl}` in {file} lost its #[non_exhaustive]"
        );
    }
}

#[test]
fn sealed_traits_keep_their_supertrait() {
    fn _live_block_element<T: BlockElement>() {}
    _live_block_element::<f64>();

    #[cfg(feature = "serde")]
    {
        fn _live_mat_element<T: MatElement>() {}
        _live_mat_element::<f64>();
    }

    for (file, decl) in [
        (
            "src/producer.rs",
            "pub trait BlockElement: sealed::Sealed {",
        ),
        ("src/matrix.rs", "pub trait MatElement: sealed::Sealed {"),
    ] {
        let src = read_crate_source(file);
        assert!(src.contains(decl), "{file} no longer declares `{decl}`");
    }
}

fn sealed_in_source(file: &str, decl: &str) -> bool {
    let src = read_crate_source(file);
    let at = src
        .find(decl)
        .unwrap_or_else(|| panic!("{file} no longer declares `{decl}`"));
    src[..at]
        .lines()
        .rev()
        .take_while(|l| {
            let t = l.trim();
            t.starts_with('#') || t.starts_with("///") || t.starts_with("//")
        })
        .any(|l| l.trim() == "#[non_exhaustive]")
}

fn read_crate_source(file: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    fs::read_to_string(root.join(file)).unwrap_or_else(|e| panic!("cannot read {file}: {e}"))
}
