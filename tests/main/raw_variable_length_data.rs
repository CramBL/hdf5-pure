use hdf5_pure::{
    ArrayType, CharacterSet, CompoundTypeBuilder, DatasetBuilder, Datatype, Error, File,
    FileBuilder, FormatError, StringPadding, VariableLengthType,
};
use rstest::rstest;

#[rstest]
#[case::sequence(
    Datatype::VariableLength(VariableLengthType::sequence(Datatype::i32())),
    16
)]
#[case::string(
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8
    )),
    16
)]
#[case::compound(variable_length_compound(), 20)]
#[case::array(Datatype::Array(ArrayType::new(Datatype::VariableLength(VariableLengthType::string(StringPadding::NullTerminate, CharacterSet::Utf8)), vec![2]).unwrap()), 32)]
#[case::array_of_compounds(Datatype::Array(ArrayType::new(variable_length_compound(), vec![2]).unwrap()), 40)]
fn finish_to_rejects_raw_variable_length_data_before_output(
    #[case] datatype: Datatype,
    #[case] element_size: usize,
    #[values(Placement::Root, Placement::NestedGroup, Placement::AttachedGroup)]
    placement: Placement,
) {
    let raw = vec![0; element_size * 2];
    let builder = placement.stage(|dataset| {
        dataset.with_raw_data(datatype.clone(), raw.clone(), 2);
    });
    let mut sink = Vec::new();
    assert_raw_data_rejected(&builder.finish_to(&mut sink).unwrap_err());
    assert_eq!(sink, Vec::<u8>::new());
}

#[rstest]
#[case::compound_data(|dataset: &mut DatasetBuilder| { dataset.with_compound_data(variable_length_compound(), vec![0; 20], 1); })]
#[case::array_data(|dataset: &mut DatasetBuilder| { dataset.with_array_data(Datatype::VariableLength(VariableLengthType::string(StringPadding::NullTerminate, CharacterSet::Utf8)), &[2], vec![0; 32], 1); })]
#[case::chunked(|dataset: &mut DatasetBuilder| { dataset.with_raw_data(variable_length_compound(), vec![0; 40], 2).with_chunks(&[1]); })]
#[case::after_strings(|dataset: &mut DatasetBuilder| { dataset.with_vlen_strings(&["alpha", "beta"]).with_raw_data(Datatype::VariableLength(VariableLengthType::string(StringPadding::NullTerminate, CharacterSet::Utf8)), vec![0; 32], 2); })]
fn finish_rejects_raw_variable_length_data_from_builder_call_sequences(
    #[case] stage: fn(&mut DatasetBuilder),
) {
    let mut builder = FileBuilder::new();
    stage(builder.create_dataset("values"));
    assert_raw_data_rejected(&builder.finish().unwrap_err());
}

#[rstest]
#[case::existing_destination(Some(b"previous contents".as_slice()))]
#[case::absent_destination(None)]
fn elements_read_from_another_file_are_rejected_before_the_destination_changes(
    #[case] previous_contents: Option<&[u8]>,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("names")
        .with_vlen_strings(&["alpha", "beta"]);
    builder.write(&source_path).unwrap();
    let source = File::open(&source_path).unwrap().dataset("names").unwrap();
    let (datatype, raw) = (source.datatype().unwrap(), source.read_raw().unwrap());
    drop(source);

    let destination = directory.path().join("destination.h5");
    if let Some(contents) = previous_contents {
        std::fs::write(&destination, contents).unwrap();
    }
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("names")
        .with_raw_data(datatype, raw, 2);
    assert_raw_data_rejected(&builder.write(&destination).unwrap_err());
    let remaining_contents = destination
        .exists()
        .then(|| std::fs::read(&destination).unwrap());
    assert_eq!(remaining_contents.as_deref(), previous_contents);
}

#[test]
fn typed_data_replaces_raw_variable_length_data() {
    let string = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("names")
        .with_raw_data(string.clone(), vec![0xFF; 32], 2)
        .with_vlen_strings(&["alpha", "beta"]);
    builder
        .create_dataset("counts")
        .with_raw_data(string, vec![0xFF; 32], 2)
        .with_data::<i32>(&[1, 2]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("names").unwrap().read_string().unwrap(),
        ["alpha", "beta"]
    );
    assert_eq!(
        file.dataset("counts").unwrap().read::<i32>().unwrap(),
        [1, 2]
    );
}

#[rstest]
#[case::sequence(Datatype::VariableLength(VariableLengthType::sequence(Datatype::i32())))]
#[case::string(Datatype::VariableLength(VariableLengthType::string(
    StringPadding::NullTerminate,
    CharacterSet::Utf8
)))]
#[case::compound(variable_length_compound())]
fn empty_raw_variable_length_data_is_written(#[case] datatype: Datatype) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_raw_data(datatype.clone(), Vec::new(), 0);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.shape().unwrap(), [0]);
    assert_eq!(dataset.read_raw().unwrap(), Vec::<u8>::new());
}

enum Placement {
    AttachedGroup,
    NestedGroup,
    Root,
}

impl Placement {
    fn stage(self, configure: impl Fn(&mut DatasetBuilder)) -> FileBuilder {
        let mut builder = FileBuilder::new();
        match self {
            Self::AttachedGroup => {
                let mut group = builder.create_group("outer");
                configure(group.create_dataset("values"));
                builder.add_group(group.finish());
            }
            Self::NestedGroup => builder
                .create_group_with("outer", |outer| {
                    outer.create_group_with("inner", |inner| {
                        configure(inner.create_dataset("values"));
                        Ok(())
                    })
                })
                .unwrap(),
            Self::Root => configure(builder.create_dataset("values")),
        }
        builder
    }
}

fn variable_length_compound() -> Datatype {
    CompoundTypeBuilder::new()
        .i32_field("id")
        .field(
            "label",
            Datatype::VariableLength(VariableLengthType::string(
                StringPadding::NullTerminate,
                CharacterSet::Utf8,
            )),
        )
        .build()
        .unwrap()
        .into()
}

#[track_caller]
fn assert_raw_data_rejected(error: &Error) {
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetRawDataDatatypeUnsupported)
        ),
        "{error:?}"
    );
}
