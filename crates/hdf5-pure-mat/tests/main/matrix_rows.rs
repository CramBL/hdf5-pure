use core::fmt::Debug;

use hdf5_pure_core::{AttrValue, CompoundTypeBuilder, Datatype};
use hdf5_pure_engine::FileBuilder;
use hdf5_pure_mat::{Complex64, MatError, Matrix};
use rstest::rstest;
use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Variable<T> {
    values: T,
}

#[derive(Debug, Deserialize, PartialEq)]
struct Pair(i32, i32);

#[derive(Debug, Deserialize, PartialEq)]
struct EmptyTuple();

#[derive(Debug, Deserialize, PartialEq)]
struct SingleElement(i32, #[serde(skip)] i32);

#[derive(Debug, Deserialize, PartialEq)]
struct RowPair([i32; 2], [i32; 2]);

#[derive(Debug, Deserialize, PartialEq)]
struct ComplexRowPair([Complex64; 2], [Complex64; 2]);

#[derive(Debug, Deserialize, PartialEq)]
struct SingleComplexElement(Complex64, #[serde(skip)] i32);

#[derive(Debug, Deserialize, PartialEq)]
struct NamedPair {
    first: i32,
    second: i32,
}

#[rstest]
#[case::two_rows(2, 7)]
#[case::three_rows(3, 2)]
#[case::four_rows(4, 4)]
#[case::five_rows(5, 3)]
#[case::thirty_three_rows(33, 2)]
fn real_matrix_deserializes_into_nested_vectors(#[case] rows: u32, #[case] cols: u32) {
    let values: Vec<f64> = (0..rows * cols).map(f64::from).collect();
    let expected: Vec<Vec<f64>> = values.chunks(cols as usize).map(<[f64]>::to_vec).collect();
    let bytes = matrix_file(rows as usize, cols as usize, values);
    assert_eq!(read_values::<Vec<Vec<f64>>>(&bytes).unwrap(), expected);
}

#[rstest]
#[case::two_rows(2, 7)]
#[case::three_rows(3, 2)]
#[case::four_rows(4, 4)]
#[case::five_rows(5, 3)]
#[case::thirty_three_rows(33, 2)]
fn complex_matrix_deserializes_into_nested_vectors(#[case] rows: u32, #[case] cols: u32) {
    let values: Vec<Complex64> = (0..rows * cols)
        .map(|index| Complex64::new(f64::from(index), -0.5 * f64::from(index)))
        .collect();
    let expected: Vec<Vec<Complex64>> = values
        .chunks(cols as usize)
        .map(<[Complex64]>::to_vec)
        .collect();
    let bytes = matrix_file(rows as usize, cols as usize, values);
    assert_eq!(
        read_values::<Vec<Vec<Complex64>>>(&bytes).unwrap(),
        expected
    );
}

#[rstest]
#[case::arrays([[1, 2], [3, 4], [5, 6]])]
#[case::tuples(((1, 2), (3, 4), (5, 6)))]
#[case::tuple_structs(vec![Pair(1, 2), Pair(3, 4), Pair(5, 6)])]
#[case::optional_vectors(vec![Some(vec![1, 2]), Some(vec![3, 4]), Some(vec![5, 6])])]
#[case::matrices(vec![
    Matrix::from_row_major(1, 2, vec![1, 2]),
    Matrix::from_row_major(1, 2, vec![3, 4]),
    Matrix::from_row_major(1, 2, vec![5, 6]),
])]
#[case::wider_integers(vec![vec![1_i64, 2], vec![3, 4], vec![5, 6]])]
#[case::floats(vec![vec![1.0_f64, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]])]
#[case::ignored_rows((IgnoredAny, vec![3, 4], IgnoredAny))]
#[case::ignored_elements(vec![(IgnoredAny, 2), (IgnoredAny, 4), (IgnoredAny, 6)])]
#[case::json(serde_json::json!([[1, 2], [3, 4], [5, 6]]))]
fn real_matrix_deserializes_into_other_row_types<T>(#[case] expected: T)
where
    T: Debug + DeserializeOwned + PartialEq,
{
    let bytes = matrix_file(3, 2, vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(read_values::<T>(&bytes).unwrap(), expected);
}

#[rstest]
#[case::arrays([
    [Complex64::new(1.0, -1.0), Complex64::new(2.0, -2.0)],
    [Complex64::new(3.0, -3.0), Complex64::new(4.0, -4.0)],
    [Complex64::new(5.0, -5.0), Complex64::new(6.0, -6.0)],
])]
#[case::matrices(vec![
    Matrix::from_row_major(1, 2, vec![Complex64::new(1.0, -1.0), Complex64::new(2.0, -2.0)]),
    Matrix::from_row_major(1, 2, vec![Complex64::new(3.0, -3.0), Complex64::new(4.0, -4.0)]),
    Matrix::from_row_major(1, 2, vec![Complex64::new(5.0, -5.0), Complex64::new(6.0, -6.0)]),
])]
#[case::ignored_rows((IgnoredAny, [Complex64::new(3.0, -3.0), Complex64::new(4.0, -4.0)], IgnoredAny))]
#[case::ignored_elements(vec![
    (IgnoredAny, Complex64::new(2.0, -2.0)),
    (IgnoredAny, Complex64::new(4.0, -4.0)),
    (IgnoredAny, Complex64::new(6.0, -6.0)),
])]
#[case::json(serde_json::json!([
    [{ "real": 1.0, "imag": -1.0 }, { "real": 2.0, "imag": -2.0 }],
    [{ "real": 3.0, "imag": -3.0 }, { "real": 4.0, "imag": -4.0 }],
    [{ "real": 5.0, "imag": -5.0 }, { "real": 6.0, "imag": -6.0 }],
]))]
fn complex_matrix_deserializes_into_other_row_types<T>(#[case] expected: T)
where
    T: Debug + DeserializeOwned + PartialEq,
{
    let values = (1..=6)
        .map(|index| Complex64::new(f64::from(index), -f64::from(index)))
        .collect();
    let bytes = matrix_file(3, 2, values);
    assert_eq!(read_values::<T>(&bytes).unwrap(), expected);
}

#[rstest]
#[case::no_rows(0, 3, vec![])]
#[case::no_columns(3, 0, vec![vec![]; 3])]
fn empty_complex_matrix_deserializes_into_its_rows(
    #[case] rows: usize,
    #[case] cols: usize,
    #[case] expected: Vec<Vec<Complex64>>,
) {
    let bytes = matrix_file(rows, cols, Vec::<Complex64>::new());
    assert_eq!(
        read_values::<Vec<Vec<Complex64>>>(&bytes).unwrap(),
        expected
    );
}

#[rstest]
#[case::no_rows(0, 3)]
#[case::no_columns(3, 0)]
fn empty_real_matrix_deserializes_into_no_rows(#[case] rows: usize, #[case] cols: usize) {
    let bytes = matrix_file(rows, cols, Vec::<f64>::new());
    assert_eq!(
        read_values::<Vec<Vec<f64>>>(&bytes).unwrap(),
        Vec::<Vec<f64>>::new()
    );
}

#[test]
fn complex_matrix_marked_empty_deserializes_into_empty_rows() {
    let datatype = CompoundTypeBuilder::new()
        .field("real", Datatype::f64())
        .field("imag", Datatype::f64())
        .build()
        .unwrap();
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("values");
    dataset
        .with_compound_data(Datatype::Compound(datatype), vec![0; 6 * 16], 6)
        .with_shape(&[2, 3]);
    dataset.set_attr(
        "MATLAB_class",
        AttrValue::AsciiString(String::from("double")),
    );
    dataset.set_attr("MATLAB_empty", AttrValue::U32(1));

    assert_eq!(
        read_values::<Vec<Vec<Complex64>>>(&builder.finish().unwrap()).unwrap(),
        vec![vec![]; 3]
    );
}

#[test]
fn real_matrix_rows_reject_named_structs() {
    let bytes = matrix_file(3, 2, vec![1, 2, 3, 4, 5, 6]);
    assert_custom_error(
        read_values::<Vec<NamedPair>>(&bytes).unwrap_err(),
        "expected map/struct, got 1-D vector",
    );
}

#[test]
fn complex_matrix_rows_reject_named_structs() {
    let bytes = matrix_file(3, 2, vec![Complex64::new(1.0, -1.0); 6]);
    assert_custom_error(
        read_values::<Vec<NamedPair>>(&bytes).unwrap_err(),
        "expected map/struct, got complex vector",
    );
}

#[test]
fn real_matrix_rows_reject_longer_arrays() {
    let bytes = matrix_file(3, 2, vec![1, 2, 3, 4, 5, 6]);
    assert_custom_error(
        read_values::<Vec<[i32; 3]>>(&bytes).unwrap_err(),
        "invalid length 2, expected an array of length 3",
    );
}

#[test]
fn real_matrix_rejects_arrays_with_more_rows() {
    let bytes = matrix_file(3, 2, vec![1, 2, 3, 4, 5, 6]);
    assert_custom_error(
        read_values::<[Vec<i32>; 4]>(&bytes).unwrap_err(),
        "invalid length 3, expected an array of length 4",
    );
}

#[rstest]
#[case::shorter_row_array(
    read_error::<[[i32; 2]; 2]>,
    "invalid length 3, expected an array of length 2"
)]
#[case::empty_row_array(
    read_error::<[[i32; 2]; 0]>,
    "invalid length 3, expected an empty array"
)]
#[case::shorter_row_tuple(
    read_error::<([i32; 2], [i32; 2])>,
    "invalid length 3, expected a tuple of size 2"
)]
#[case::shorter_row_tuple_struct(
    read_error::<RowPair>,
    "invalid length 3, expected tuple struct RowPair with 2 elements"
)]
#[case::empty_row_tuple_struct(
    read_error::<EmptyTuple>,
    "invalid length 3, expected tuple struct EmptyTuple with 0 elements"
)]
#[case::shorter_column_array(
    read_error::<Vec<[i32; 1]>>,
    "invalid length 2, expected an array of length 1"
)]
#[case::empty_column_array(
    read_error::<Vec<[i32; 0]>>,
    "invalid length 2, expected an empty array"
)]
#[case::shorter_column_tuple(
    read_error::<Vec<(i32,)>>,
    "invalid length 2, expected a tuple of size 1"
)]
#[case::shorter_column_tuple_struct(
    read_error::<Vec<SingleElement>>,
    "invalid length 2, expected tuple struct SingleElement with 1 element"
)]
#[case::empty_column_tuple_struct(
    read_error::<Vec<EmptyTuple>>,
    "invalid length 2, expected tuple struct EmptyTuple with 0 elements"
)]
fn real_matrix_rejects_shorter_fixed_sequences(
    #[case] decode: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    let bytes = matrix_file(3, 2, vec![1, 2, 3, 4, 5, 6]);
    assert_custom_error(decode(&bytes), expected);
}

#[rstest]
#[case::shorter_row_array(
    read_error::<[[Complex64; 2]; 1]>,
    "invalid length 3, expected an array of length 1"
)]
#[case::longer_row_array(
    read_error::<[[Complex64; 2]; 4]>,
    "invalid length 3, expected an array of length 4"
)]
#[case::shorter_row_tuple(
    read_error::<([Complex64; 2], [Complex64; 2])>,
    "invalid length 3, expected a tuple of size 2"
)]
#[case::shorter_row_tuple_struct(
    read_error::<ComplexRowPair>,
    "invalid length 3, expected tuple struct ComplexRowPair with 2 elements"
)]
#[case::shorter_column_array(
    read_error::<Vec<[Complex64; 1]>>,
    "invalid length 2, expected an array of length 1"
)]
#[case::longer_column_array(
    read_error::<Vec<[Complex64; 3]>>,
    "invalid length 2, expected an array of length 3"
)]
#[case::shorter_column_tuple(
    read_error::<Vec<(Complex64,)>>,
    "invalid length 2, expected a tuple of size 1"
)]
#[case::shorter_column_tuple_struct(
    read_error::<Vec<SingleComplexElement>>,
    "invalid length 2, expected tuple struct SingleComplexElement with 1 element"
)]
fn complex_matrix_rejects_mismatched_fixed_sequences(
    #[case] decode: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    let values = (1..=6)
        .map(|index| Complex64::new(f64::from(index), -f64::from(index)))
        .collect();
    let bytes = matrix_file(3, 2, values);
    assert_custom_error(decode(&bytes), expected);
}

#[test]
fn empty_complex_matrix_deserializes_exact_empty_rows_and_rejects_mismatched_lengths() {
    let bytes = matrix_file(3, 0, Vec::<Complex64>::new());
    assert_eq!(read_values::<[[Complex64; 0]; 3]>(&bytes).unwrap(), [[]; 3]);
    assert_custom_error(
        read_values::<[[Complex64; 0]; 2]>(&bytes).unwrap_err(),
        "invalid length 3, expected an array of length 2",
    );
    assert_custom_error(
        read_values::<[[Complex64; 0]; 4]>(&bytes).unwrap_err(),
        "invalid length 3, expected an array of length 4",
    );
    assert_custom_error(
        read_values::<[[Complex64; 1]; 3]>(&bytes).unwrap_err(),
        "invalid length 0, expected an array of length 1",
    );
}

fn matrix_file<T>(rows: usize, cols: usize, row_major: Vec<T>) -> Vec<u8>
where
    Matrix<T>: Serialize,
{
    hdf5_pure_mat::to_bytes(&Variable {
        values: Matrix::from_row_major(rows, cols, row_major),
    })
    .unwrap()
}

fn read_values<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, MatError> {
    hdf5_pure_mat::from_bytes::<Variable<T>>(bytes).map(|variable| variable.values)
}

fn read_error<T: Debug + DeserializeOwned>(bytes: &[u8]) -> MatError {
    read_values::<T>(bytes).unwrap_err()
}

fn assert_custom_error(error: MatError, expected: &str) {
    let MatError::Custom(message) = error else {
        panic!("expected Custom, got {error:?}");
    };
    assert_eq!(message, expected);
}
