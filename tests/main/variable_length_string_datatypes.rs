use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::{
    CharacterSet, CompoundTypeBuilder, DatasetBuilder, Datatype, Error, File, FileBuilder,
    FormatError, StringPadding, StringType, VariableLengthStringType, VariableLengthType,
};
use rstest::rstest;
use test_util_hdf5::global_heap_fixture;
use test_util_hdf5::session;

#[rstest]
#[case::inferred_shape(|_: &mut DatasetBuilder| {}, &[4])]
#[case::explicit_shape(|dataset: &mut DatasetBuilder| { dataset.with_shape(&[2, 2]); }, &[2, 2])]
fn ascii_variable_length_strings_store_the_character_set_and_unchecked_values(
    #[case] set_shape: fn(&mut DatasetBuilder),
    #[case] shape: &[u64],
    #[values(Writer::CreateDataset, Writer::FileBuilder, Writer::WriteStaged)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("strings");
    set_shape(dataset);
    dataset.with_vlen_ascii_strings(&["before"; 4]);
    builder.write(&path).unwrap();

    writer
        .write(&path, |dataset| {
            set_shape(dataset);
            dataset.with_vlen_ascii_strings(&["alpha", "", "ζ", "gamma"]);
        })
        .unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset(writer.dataset_path()).unwrap();
    assert_eq!(
        dataset.datatype().unwrap(),
        global_heap_fixture::vlen_string()
    );
    assert_eq!(dataset.shape().unwrap(), shape);
    assert_eq!(dataset.read_string().unwrap(), ["alpha", "", "ζ", "gamma"]);
}

#[rstest]
#[case::integer(&["a"], &[2], Datatype::u64())]
#[case::fixed_string(&["a"], &[1], Datatype::String(StringType::new(const { NonZeroU32::new(16).unwrap() }, StringPadding::NullPad, CharacterSet::Utf8)))]
#[case::object_reference(&["a"], &[2], global_heap_fixture::object_reference())]
#[case::string_after_integer(&["a"; 5], &[4], global_heap_fixture::with_integer(global_heap_fixture::vlen_string()))]
#[case::string_before_padding(&["a"; 2], &[1], CompoundTypeBuilder::with_size(const { NonZeroU32::new(32).unwrap() }).field("a", 0, global_heap_fixture::vlen_string()).build().unwrap().into())]
#[case::integer_sequence(&["abcd"], &[1], global_heap_fixture::vlen_sequence())]
#[case::string_sequence(&["a"], &[1], Datatype::VariableLength(VariableLengthType::sequence(global_heap_fixture::vlen_string())))]
#[case::string_with_float_base_type(&["abcd"], &[1], Datatype::VariableLength(VariableLengthType::String(VariableLengthStringType::with_base_type(StringPadding::NullTerminate, CharacterSet::Ascii, Datatype::f32()).unwrap())))]
#[case::array_of_integer_sequences(&["a"; 2], &[1], global_heap_fixture::array_of(global_heap_fixture::vlen_sequence()))]
#[case::array_of_strings_with_float_base_type(&["abcd"; 2], &[1], global_heap_fixture::array_of(Datatype::VariableLength(VariableLengthType::String(VariableLengthStringType::with_base_type(StringPadding::NullTerminate, CharacterSet::Ascii, Datatype::f32()).unwrap()))))]
#[case::integer_sequence_after_string(&["a"; 2], &[1], CompoundTypeBuilder::new().field("a", global_heap_fixture::vlen_string()).field("b", global_heap_fixture::vlen_sequence()).build().unwrap().into())]
fn variable_length_strings_with_an_unsuitable_datatype_are_rejected(
    #[case] strings: &[&str],
    #[case] shape: &[u64],
    #[case] datatype: Datatype,
    #[values(Writer::CreateDataset, Writer::FileBuilder, Writer::WriteStaged)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("strings").with_vlen_strings(strings);
    builder.write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();

    let error = writer
        .write(&path, |dataset| {
            #[expect(
                deprecated,
                reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
            )]
            dataset
                .with_vlen_strings(strings)
                .with_shape(shape)
                .with_dtype(datatype.clone());
        })
        .unwrap_err();
    assert_datatype_mismatch(error, &datatype);
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[rstest]
#[case::ascii(global_heap_fixture::vlen_string())]
#[case::space_padding(Datatype::VariableLength(VariableLengthType::string(
    StringPadding::SpacePad,
    CharacterSet::Utf8
)))]
#[case::string_base_type(Datatype::VariableLength(VariableLengthType::String(VariableLengthStringType::with_base_type(StringPadding::NullTerminate, CharacterSet::Ascii, Datatype::String(StringType::new(NonZeroU32::MIN, StringPadding::NullPad, CharacterSet::Ascii))).unwrap())))]
#[case::one_byte_string_sequence(Datatype::VariableLength(VariableLengthType::sequence(
    Datatype::String(StringType::new(
        NonZeroU32::MIN,
        StringPadding::NullPad,
        CharacterSet::Ascii
    ))
)))]
fn variable_length_strings_with_another_string_datatype_are_written(
    #[case] datatype: Datatype,
    #[values(Writer::CreateDataset, Writer::FileBuilder, Writer::WriteStaged)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let mut builder = FileBuilder::new();
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
    )]
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["before"; 3])
        .with_dtype(datatype.clone());
    builder.write(&path).unwrap();

    writer
        .write(&path, |dataset| {
            #[expect(
                deprecated,
                reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
            )]
            dataset
                .with_vlen_strings(&["alpha", "", "gamma"])
                .with_dtype(datatype.clone());
        })
        .unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset(writer.dataset_path()).unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.read_string().unwrap(), ["alpha", "", "gamma"]);
}

#[rstest]
#[case::integer(Datatype::u64())]
#[case::integer_sequence(global_heap_fixture::vlen_sequence())]
fn zero_variable_length_strings_with_another_datatype_are_written(
    #[case] datatype: Datatype,
    #[values(Writer::CreateDataset, Writer::FileBuilder)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    FileBuilder::new().write(&path).unwrap();
    writer
        .write(&path, |dataset| {
            #[expect(
                deprecated,
                reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
            )]
            dataset.with_vlen_strings(&[]).with_dtype(datatype.clone());
        })
        .unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset(writer.dataset_path()).unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.shape().unwrap(), [0]);
}

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
)]
fn data_staged_after_a_rejected_datatype_is_written() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["before"])
        .with_dtype(Datatype::u64())
        .with_vlen_strings(&["after"]);
    builder
        .create_dataset("integers")
        .with_vlen_strings(&["before"])
        .with_dtype(Datatype::u64())
        .with_data::<i32>(&[7]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let strings = file.dataset("strings").unwrap();
    assert_eq!(strings.read_string().unwrap(), ["after"]);
    let integers = file.dataset("integers").unwrap();
    assert_eq!(integers.read::<i32>().unwrap(), [7]);
}

#[test]
fn a_rejected_datatype_is_reported_after_a_second_datatype() {
    let mut builder = FileBuilder::new();
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after variable-length strings"
    )]
    builder
        .create_dataset("strings")
        .with_vlen_strings(&["a"])
        .with_dtype(Datatype::u64())
        .with_dtype(global_heap_fixture::vlen_string());
    assert_datatype_mismatch(builder.finish().unwrap_err(), &Datatype::u64());
}

#[derive(Clone, Copy, Debug)]
enum Writer {
    CreateDataset,
    FileBuilder,
    WriteStaged,
}

impl Writer {
    fn write(self, path: &Path, stage: impl FnOnce(&mut DatasetBuilder)) -> Result<(), Error> {
        match self {
            Self::CreateDataset => {
                let file = session::open_rw(path)?;
                let staged = file
                    .root()
                    .create_dataset(self.dataset_path(), stage)
                    .map(drop);
                file.close()?;
                staged
            }
            Self::FileBuilder => {
                let mut builder = FileBuilder::new();
                stage(builder.create_dataset(self.dataset_path()));
                builder.write(path)
            }
            Self::WriteStaged => {
                let file = session::open_rw(path)?;
                let staged = file.dataset(self.dataset_path())?.write_staged(stage);
                file.close()?;
                staged
            }
        }
    }

    fn dataset_path(self) -> &'static str {
        match self {
            Self::CreateDataset => "created",
            Self::FileBuilder | Self::WriteStaged => "strings",
        }
    }
}

#[track_caller]
fn assert_datatype_mismatch(error: Error, expected: &Datatype) {
    let Error::Format(FormatError::DatasetVariableLengthDatatypeMismatch { datatype }) = error
    else {
        panic!("expected DatasetVariableLengthDatatypeMismatch, got {error:?}");
    };
    assert_eq!(*datatype, *expected);
}
