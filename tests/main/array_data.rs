use hdf5_pure::{ArrayType, DatasetBuilder, Datatype, Error, File, FileBuilder, FormatError};
use rstest::rstest;

#[rstest]
#[case::inferred_shape(|_: &mut DatasetBuilder| {}, &[2])]
#[case::explicit_shape(|dataset: &mut DatasetBuilder| { dataset.with_shape(&[2, 1]); }, &[2, 1])]
fn array_data_stores_the_array_datatype_and_element_bytes(
    #[case] set_shape: fn(&mut DatasetBuilder),
    #[case] shape: &[u64],
) {
    let raw = (0_u8..12).collect::<Vec<_>>();
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("arrays");
    set_shape(dataset);
    dataset.with_array_data(Datatype::u16(), &[3, 1], raw.clone(), 2);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("arrays").unwrap();
    assert_eq!(
        dataset.datatype().unwrap(),
        Datatype::Array(ArrayType::new(Datatype::u16(), vec![3, 1]).unwrap())
    );
    assert_eq!(dataset.shape().unwrap(), shape);
    assert_eq!(dataset.read_raw().unwrap(), raw);
}

#[rstest]
#[case::no_dimensions(&[], FormatError::InvalidArrayRank { rank: 0 })]
#[case::zero_dimension(&[2, 0], FormatError::ZeroSizedDatatype { class: 10 })]
#[case::element_size_above_u32(&[u32::MAX, 2], FormatError::LengthTooLarge { length: 8_589_934_590, length_size: 4 })]
fn invalid_array_dimensions_are_reported_when_the_file_is_finished(
    #[case] dimensions: &[u32],
    #[case] expected: FormatError,
) {
    let mut builder = FileBuilder::new();
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after an invalid array"
    )]
    builder
        .create_dataset("arrays")
        .with_array_data(Datatype::u8(), dimensions, vec![0; 2], 1)
        .with_dtype(Datatype::u8());
    let error = builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[test]
fn element_data_replaces_an_invalid_array() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_array_data(Datatype::u8(), &[0], Vec::new(), 1)
        .with_data::<i32>(&[7]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let values = file.dataset("values").unwrap();
    assert_eq!(values.read::<i32>().unwrap(), [7]);
}
