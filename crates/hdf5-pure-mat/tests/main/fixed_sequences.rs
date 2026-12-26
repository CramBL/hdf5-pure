use core::fmt::Debug;

use hdf5_pure_mat::{Complex64, MatError, OneDimensionalMode, Options};
use rstest::rstest;
use serde::de::{DeserializeOwned, IgnoredAny};
use serde::{Deserialize, Serialize};
use test_util::mat_struct_array;

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Variable<T> {
    values: T,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Item {
    id: i32,
}

#[derive(Debug, Deserialize, PartialEq)]
struct EmptyTuple();

#[derive(Debug, Deserialize, PartialEq)]
struct SingleElement(i32, #[serde(skip)] i32);

#[derive(Debug, Deserialize, PartialEq)]
struct Pair(i32, i32);

#[derive(Debug, Deserialize, PartialEq)]
struct Triple(i32, i32, i32);

#[derive(Debug, Deserialize, PartialEq)]
struct Quad(i32, i32, i32, i32);

#[derive(Debug, Deserialize, PartialEq)]
struct PairWithDefault(i32, #[serde(default)] i32);

#[derive(Debug, Deserialize, PartialEq)]
struct ComplexPair(Complex64, Complex64);

#[derive(Debug, Deserialize, PartialEq)]
struct ComplexTriple(Complex64, Complex64, Complex64);

#[derive(Debug, Deserialize, PartialEq)]
struct ItemPair(Item, Item);

#[derive(Debug, Deserialize, PartialEq)]
struct ItemTriple(Item, Item, Item);

#[derive(Debug, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct StructArrayRecord {
    field_a: u64,
    field_b: String,
    field_c: Vec<i64>,
}

#[derive(Debug, Deserialize, PartialEq)]
struct StructArrayRecordPair(StructArrayRecord, StructArrayRecord);

#[derive(Debug, Deserialize, PartialEq)]
struct GridElement {
    id: f64,
    tag: String,
}

#[derive(Debug, Deserialize, PartialEq)]
struct GridElementPair(GridElement, GridElement);

#[rstest]
#[case::array([1, 2, 3])]
#[case::tuple((1, 2, 3))]
#[case::tuple_struct(Triple(1, 2, 3))]
#[case::ignored_elements((IgnoredAny, 2, IgnoredAny))]
#[case::vector(vec![1, 2, 3])]
#[case::json(serde_json::json!([1, 2, 3]))]
fn real_vector_deserializes_into_matching_and_variable_sequences<T>(
    #[values(OneDimensionalMode::RowVector, OneDimensionalMode::ColumnVector)]
    mode: OneDimensionalMode,
    #[case] expected: T,
) where
    T: Debug + DeserializeOwned + PartialEq,
{
    let bytes = variable_bytes_with_mode(vec![1, 2, 3], mode);
    assert_eq!(read_values::<T>(&bytes).unwrap(), expected);
}

#[rstest]
#[case::shorter_array(
    read_error::<[i32; 2]>,
    "invalid length 3, expected an array of length 2"
)]
#[case::empty_array(
    read_error::<[i32; 0]>,
    "invalid length 3, expected an empty array"
)]
#[case::longer_array(
    read_error::<[i32; 4]>,
    "invalid length 3, expected an array of length 4"
)]
#[case::shorter_tuple(
    read_error::<(i32, i32)>,
    "invalid length 3, expected a tuple of size 2"
)]
#[case::longer_tuple(
    read_error::<(i32, i32, i32, i32)>,
    "invalid length 3, expected a tuple of size 4"
)]
#[case::shorter_tuple_struct(
    read_error::<Pair>,
    "invalid length 3, expected tuple struct Pair with 2 elements"
)]
#[case::single_element_tuple_struct(
    read_error::<SingleElement>,
    "invalid length 3, expected tuple struct SingleElement with 1 element"
)]
#[case::empty_tuple_struct(
    read_error::<EmptyTuple>,
    "invalid length 3, expected tuple struct EmptyTuple with 0 elements"
)]
#[case::longer_tuple_struct(
    read_error::<Quad>,
    "invalid length 3, expected tuple struct Quad with 4 elements"
)]
fn real_vector_rejects_mismatched_fixed_sequences(
    #[values(OneDimensionalMode::RowVector, OneDimensionalMode::ColumnVector)]
    mode: OneDimensionalMode,
    #[case] decode: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    let bytes = variable_bytes_with_mode(vec![1, 2, 3], mode);
    assert_custom_error(decode(&bytes), expected);
}

#[rstest]
#[case::array([Complex64::new(1.0, -1.0), Complex64::new(2.0, -2.0), Complex64::new(3.0, -3.0)])]
#[case::tuple((Complex64::new(1.0, -1.0), Complex64::new(2.0, -2.0), Complex64::new(3.0, -3.0)))]
#[case::tuple_struct(ComplexTriple(
    Complex64::new(1.0, -1.0),
    Complex64::new(2.0, -2.0),
    Complex64::new(3.0, -3.0),
))]
#[case::vector(vec![
    Complex64::new(1.0, -1.0),
    Complex64::new(2.0, -2.0),
    Complex64::new(3.0, -3.0),
])]
fn complex_vector_deserializes_into_matching_and_variable_sequences<T>(
    #[values(OneDimensionalMode::RowVector, OneDimensionalMode::ColumnVector)]
    mode: OneDimensionalMode,
    #[case] expected: T,
) where
    T: Debug + DeserializeOwned + PartialEq,
{
    let values = vec![
        Complex64::new(1.0, -1.0),
        Complex64::new(2.0, -2.0),
        Complex64::new(3.0, -3.0),
    ];
    let bytes = variable_bytes_with_mode(values, mode);
    assert_eq!(read_values::<T>(&bytes).unwrap(), expected);
}

#[rstest]
#[case::shorter_array(
    read_error::<[Complex64; 2]>,
    "invalid length 3, expected an array of length 2"
)]
#[case::longer_array(
    read_error::<[Complex64; 4]>,
    "invalid length 3, expected an array of length 4"
)]
#[case::shorter_tuple(
    read_error::<(Complex64, Complex64)>,
    "invalid length 3, expected a tuple of size 2"
)]
#[case::shorter_tuple_struct(
    read_error::<ComplexPair>,
    "invalid length 3, expected tuple struct ComplexPair with 2 elements"
)]
fn complex_vector_rejects_mismatched_fixed_sequences(
    #[values(OneDimensionalMode::RowVector, OneDimensionalMode::ColumnVector)]
    mode: OneDimensionalMode,
    #[case] decode: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    let values = vec![
        Complex64::new(1.0, -1.0),
        Complex64::new(2.0, -2.0),
        Complex64::new(3.0, -3.0),
    ];
    let bytes = variable_bytes_with_mode(values, mode);
    assert_custom_error(decode(&bytes), expected);
}

#[rstest]
#[case::array([Item { id: 1 }, Item { id: 2 }, Item { id: 3 }])]
#[case::tuple((Item { id: 1 }, Item { id: 2 }, Item { id: 3 }))]
#[case::tuple_struct(ItemTriple(Item { id: 1 }, Item { id: 2 }, Item { id: 3 }))]
#[case::vector(vec![Item { id: 1 }, Item { id: 2 }, Item { id: 3 }])]
fn cell_array_deserializes_into_matching_and_variable_sequences<T>(#[case] expected: T)
where
    T: Debug + DeserializeOwned + PartialEq,
{
    let bytes = variable_bytes(vec![Item { id: 1 }, Item { id: 2 }, Item { id: 3 }]);
    assert_eq!(read_values::<T>(&bytes).unwrap(), expected);
}

#[rstest]
#[case::shorter_array(
    read_error::<[Item; 2]>,
    "invalid length 3, expected an array of length 2"
)]
#[case::longer_array(
    read_error::<[Item; 4]>,
    "invalid length 3, expected an array of length 4"
)]
#[case::shorter_tuple(
    read_error::<(Item, Item)>,
    "invalid length 3, expected a tuple of size 2"
)]
#[case::shorter_tuple_struct(
    read_error::<ItemPair>,
    "invalid length 3, expected tuple struct ItemPair with 2 elements"
)]
#[case::empty_tuple_struct(
    read_error::<EmptyTuple>,
    "invalid length 3, expected tuple struct EmptyTuple with 0 elements"
)]
fn cell_array_rejects_mismatched_fixed_sequences(
    #[case] decode: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    let bytes = variable_bytes(vec![Item { id: 1 }, Item { id: 2 }, Item { id: 3 }]);
    assert_custom_error(decode(&bytes), expected);
}

#[test]
fn one_dimensional_struct_arrays_deserialize_into_exact_arrays_and_reject_mismatches() {
    #[derive(Debug, Deserialize)]
    struct RowArray<T> {
        row: T,
    }
    #[derive(Debug, Deserialize)]
    struct ColumnArray<T> {
        col: T,
    }

    let bytes = mat_struct_array::struct_array();

    let row = hdf5_pure_mat::from_bytes::<RowArray<[StructArrayRecord; 6]>>(&bytes)
        .unwrap()
        .row;
    assert_eq!(row[0].field_a, 1);
    assert_eq!(row[5].field_a, 6);

    let col = hdf5_pure_mat::from_bytes::<ColumnArray<[StructArrayRecord; 6]>>(&bytes)
        .unwrap()
        .col;
    assert_eq!(col[0].field_a, 1);
    assert_eq!(col[5].field_a, 6);

    assert_custom_error(
        hdf5_pure_mat::from_bytes::<RowArray<[StructArrayRecord; 5]>>(&bytes).unwrap_err(),
        "invalid length 6, expected an array of length 5",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<RowArray<[StructArrayRecord; 7]>>(&bytes).unwrap_err(),
        "invalid length 6, expected an array of length 7",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<RowArray<(StructArrayRecord, StructArrayRecord)>>(&bytes)
            .unwrap_err(),
        "invalid length 6, expected a tuple of size 2",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<RowArray<StructArrayRecordPair>>(&bytes).unwrap_err(),
        "invalid length 6, expected tuple struct StructArrayRecordPair with 2 elements",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<ColumnArray<[StructArrayRecord; 4]>>(&bytes).unwrap_err(),
        "invalid length 6, expected an array of length 4",
    );
}

#[test]
fn two_dimensional_struct_array_deserializes_into_exact_grid_and_rejects_mismatches() {
    #[derive(Debug, Deserialize)]
    struct GridFile<T> {
        grid: T,
    }

    let bytes = mat_struct_array::struct_array();

    let grid = hdf5_pure_mat::from_bytes::<GridFile<[[GridElement; 3]; 2]>>(&bytes)
        .unwrap()
        .grid;
    assert_eq!(grid[0][0].id, 0.0);
    assert_eq!(grid[1][2].id, 12.0);

    assert_custom_error(
        hdf5_pure_mat::from_bytes::<GridFile<[[GridElement; 3]; 1]>>(&bytes).unwrap_err(),
        "invalid length 2, expected an array of length 1",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<GridFile<[[GridElement; 3]; 3]>>(&bytes).unwrap_err(),
        "invalid length 2, expected an array of length 3",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<GridFile<([GridElement; 3],)>>(&bytes).unwrap_err(),
        "invalid length 2, expected a tuple of size 1",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<GridFile<Vec<[GridElement; 2]>>>(&bytes).unwrap_err(),
        "invalid length 3, expected an array of length 2",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<GridFile<Vec<[GridElement; 4]>>>(&bytes).unwrap_err(),
        "invalid length 3, expected an array of length 4",
    );
    assert_custom_error(
        hdf5_pure_mat::from_bytes::<GridFile<Vec<GridElementPair>>>(&bytes).unwrap_err(),
        "invalid length 3, expected tuple struct GridElementPair with 2 elements",
    );
}

#[test]
fn empty_struct_array_deserializes_into_empty_sequences_and_rejects_longer_targets() {
    let bytes = variable_bytes(Option::<i32>::None);

    assert_eq!(read_values::<[i32; 0]>(&bytes).unwrap(), [0_i32; 0]);
    assert_eq!(read_values::<EmptyTuple>(&bytes).unwrap(), EmptyTuple());
    assert_eq!(read_values::<Vec<i32>>(&bytes).unwrap(), Vec::<i32>::new());
    assert_eq!(read_values::<Option<[i32; 2]>>(&bytes).unwrap(), None);

    assert_custom_error(
        read_values::<[i32; 1]>(&bytes).unwrap_err(),
        "invalid length 0, expected an array of length 1",
    );
    assert_custom_error(
        read_values::<(i32,)>(&bytes).unwrap_err(),
        "invalid length 0, expected a tuple of size 1",
    );
    assert_custom_error(
        read_values::<Pair>(&bytes).unwrap_err(),
        "invalid length 0, expected tuple struct Pair with 2 elements",
    );
}

#[test]
fn real_scalar_deserializes_into_single_element_sequences_and_rejects_other_lengths() {
    let bytes = variable_bytes(7_i32);

    assert_eq!(read_values::<[i32; 1]>(&bytes).unwrap(), [7]);
    assert_eq!(read_values::<(i32,)>(&bytes).unwrap(), (7,));
    assert_eq!(
        read_values::<SingleElement>(&bytes).unwrap(),
        SingleElement(7, 0)
    );

    assert_custom_error(
        read_values::<[i32; 0]>(&bytes).unwrap_err(),
        "invalid length 1, expected an empty array",
    );
    assert_custom_error(
        read_values::<EmptyTuple>(&bytes).unwrap_err(),
        "invalid length 1, expected tuple struct EmptyTuple with 0 elements",
    );
    assert_custom_error(
        read_values::<[i32; 2]>(&bytes).unwrap_err(),
        "invalid length 1, expected an array of length 2",
    );
    assert_custom_error(
        read_values::<(i32, i32)>(&bytes).unwrap_err(),
        "invalid length 1, expected a tuple of size 2",
    );
    assert_custom_error(
        read_values::<Pair>(&bytes).unwrap_err(),
        "invalid length 1, expected tuple struct Pair with 2 elements",
    );
}

#[test]
fn complex_scalar_deserializes_into_single_element_sequences_and_rejects_other_lengths() {
    let scalar = Complex64::new(1.5, -2.5);
    let bytes = variable_bytes(scalar);

    assert_eq!(read_values::<[Complex64; 1]>(&bytes).unwrap(), [scalar]);
    assert_eq!(read_values::<(Complex64,)>(&bytes).unwrap(), (scalar,));

    assert_custom_error(
        read_values::<[Complex64; 0]>(&bytes).unwrap_err(),
        "invalid length 1, expected an empty array",
    );
    assert_custom_error(
        read_values::<EmptyTuple>(&bytes).unwrap_err(),
        "invalid length 1, expected tuple struct EmptyTuple with 0 elements",
    );
    assert_custom_error(
        read_values::<[Complex64; 2]>(&bytes).unwrap_err(),
        "invalid length 1, expected an array of length 2",
    );
    assert_custom_error(
        read_values::<(Complex64, Complex64)>(&bytes).unwrap_err(),
        "invalid length 1, expected a tuple of size 2",
    );
    assert_custom_error(
        read_values::<ComplexPair>(&bytes).unwrap_err(),
        "invalid length 1, expected tuple struct ComplexPair with 2 elements",
    );
}

#[test]
fn tuple_struct_with_default_field_accepts_shorter_sequence_and_rejects_longer() {
    assert_eq!(
        read_values::<PairWithDefault>(&variable_bytes(vec![1_i32])).unwrap(),
        PairWithDefault(1, 0)
    );
    assert_eq!(
        read_values::<PairWithDefault>(&variable_bytes(vec![1_i32, 2])).unwrap(),
        PairWithDefault(1, 2)
    );
    assert_custom_error(
        read_values::<PairWithDefault>(&variable_bytes(vec![1_i32, 2, 3])).unwrap_err(),
        "invalid length 3, expected tuple struct PairWithDefault with 2 elements",
    );
}

#[rstest]
#[case::string_array(
    variable_bytes(String::from("ab")),
    read_error::<[i32; 2]>,
    "expected sequence, got string"
)]
#[case::string_tuple(
    variable_bytes(String::from("ab")),
    read_error::<(i32, i32)>,
    "expected sequence, got string"
)]
#[case::string_tuple_struct(
    variable_bytes(String::from("ab")),
    read_error::<Pair>,
    "expected sequence, got string"
)]
#[case::struct_array(
    variable_bytes(Item { id: 1 }),
    read_error::<[i32; 2]>,
    "expected sequence, got struct"
)]
#[case::struct_tuple(
    variable_bytes(Item { id: 1 }),
    read_error::<(i32, i32)>,
    "expected sequence, got struct"
)]
#[case::struct_tuple_struct(
    variable_bytes(Item { id: 1 }),
    read_error::<Pair>,
    "expected sequence, got struct"
)]
fn string_and_struct_values_reject_fixed_sequence_targets(
    #[case] bytes: Vec<u8>,
    #[case] decode: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    assert_custom_error(decode(&bytes), expected);
}

fn variable_bytes<T: Serialize>(values: T) -> Vec<u8> {
    hdf5_pure_mat::to_bytes(&Variable { values }).unwrap()
}

fn variable_bytes_with_mode<T: Serialize>(values: T, mode: OneDimensionalMode) -> Vec<u8> {
    let options = Options::default().with_one_dimensional_mode(mode);
    hdf5_pure_mat::to_bytes_with_options(&Variable { values }, &options).unwrap()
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
