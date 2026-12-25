use alloc::collections::BTreeMap;
use core::fmt::{self, Debug};
use core::marker::PhantomData;
use core::num::NonZeroU8;

use hdf5_pure_core::{AttrValue, Datatype, DatatypeByteOrder, EnumerationType, FixedPointType};
use hdf5_pure_engine::{FileBuilder, H5Element};
use hdf5_pure_mat::{Complex32, Complex64, ComplexI16, MatBuilder, MatError, Matrix, Options};
use rstest::rstest;
use serde::de::value::MapAccessDeserializer;
use serde::de::{DeserializeOwned, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Variable<T> {
    values: T,
}

#[derive(Debug, Deserialize, PartialEq)]
struct Newtype(u8);

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Sample<T> {
    count: T,
}

#[derive(Debug, Deserialize, PartialEq)]
struct Flattened<T> {
    #[serde(flatten)]
    sample: Sample<T>,
}

#[derive(Debug, PartialEq)]
struct Bytes(Vec<u8>);

impl<'de> Deserialize<'de> for Bytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor;

        impl Visitor<'_> for BytesVisitor {
            type Value = Bytes;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("bytes")
            }

            fn visit_byte_buf<E>(self, bytes: Vec<u8>) -> Result<Bytes, E> {
                Ok(Bytes(bytes))
            }
        }

        deserializer.deserialize_byte_buf(BytesVisitor)
    }
}

#[derive(Debug, Deserialize)]
enum Mode {
    Off,
    On,
}

#[rstest]
#[case::i8_min(-128_i64, i8::MIN)]
#[case::i8_max(127_u64, i8::MAX)]
#[case::i16_min(-32_768_i64, i16::MIN)]
#[case::i16_max(32_767_u64, i16::MAX)]
#[case::i32_min(-2_147_483_648_i64, i32::MIN)]
#[case::i32_max(2_147_483_647_u64, i32::MAX)]
#[case::i64_min(i64::MIN, i64::MIN)]
#[case::i64_max(9_223_372_036_854_775_807_u64, i64::MAX)]
#[case::u8_min(0_i64, u8::MIN)]
#[case::u8_max(255_i64, u8::MAX)]
#[case::u16_min(0_i64, u16::MIN)]
#[case::u16_max(65_535_i64, u16::MAX)]
#[case::u32_min(0_i64, u32::MIN)]
#[case::u32_max(4_294_967_295_i64, u32::MAX)]
#[case::u64_min(0_i64, u64::MIN)]
#[case::u64_max(u64::MAX, u64::MAX)]
#[case::i8_storage(-5_i8, -5_i64)]
#[case::i16_storage(-300_i16, -300_i32)]
#[case::i32_storage(70_000_i32, 70_000_u64)]
#[case::u8_storage(200_u8, 200_i16)]
#[case::u16_storage(60_000_u16, 60_000_i32)]
#[case::u32_storage(4_000_000_000_u32, 4_000_000_000_i64)]
#[case::i128_from_i64(i64::MIN, -9_223_372_036_854_775_808_i128)]
#[case::i128_from_u64(u64::MAX, 18_446_744_073_709_551_615_i128)]
#[case::u128_from_u64(u64::MAX, 18_446_744_073_709_551_615_u128)]
#[case::usize_from_i64(4_294_967_295_i64, 4_294_967_295_usize)]
#[case::logical(true, 1_u8)]
fn stored_integer_or_logical_reads_as_an_integer_type_that_holds_it<S, T>(
    #[case] stored: S,
    #[case] expected: T,
) where
    S: Serialize,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(read::<T>(&serialize_variable(stored)).unwrap(), expected);
}

#[rstest]
#[case::below_i8(-129_i64, read_error::<i8>, "invalid value: -129, expected i8")]
#[case::above_i8(128_i64, read_error::<i8>, "invalid value: 128, expected i8")]
#[case::below_i16(-32_769_i64, read_error::<i16>, "invalid value: -32769, expected i16")]
#[case::above_i16(32_768_i64, read_error::<i16>, "invalid value: 32768, expected i16")]
#[case::below_i32(
    -2_147_483_649_i64,
    read_error::<i32>,
    "invalid value: -2147483649, expected i32"
)]
#[case::above_i32(
    2_147_483_648_i64,
    read_error::<i32>,
    "invalid value: 2147483648, expected i32"
)]
#[case::above_i64(
    9_223_372_036_854_775_808_u64,
    read_error::<i64>,
    "invalid value: 9223372036854775808, expected i64"
)]
#[case::below_u8(-1_i64, read_error::<u8>, "invalid value: -1, expected u8")]
#[case::above_u8(256_i64, read_error::<u8>, "invalid value: 256, expected u8")]
#[case::below_u16(-1_i64, read_error::<u16>, "invalid value: -1, expected u16")]
#[case::above_u16(65_536_i64, read_error::<u16>, "invalid value: 65536, expected u16")]
#[case::below_u32(-1_i64, read_error::<u32>, "invalid value: -1, expected u32")]
#[case::above_u32(
    4_294_967_296_i64,
    read_error::<u32>,
    "invalid value: 4294967296, expected u32"
)]
#[case::below_u64(-1_i64, read_error::<u64>, "invalid value: -1, expected u64")]
#[case::below_u128(-1_i64, read_error::<u128>, "invalid value: -1, expected u128")]
#[case::below_usize(-1_i64, read_error::<usize>, "invalid value: -1, expected usize")]
#[case::above_nonzero_u8(
    300_i64,
    read_error::<NonZeroU8>,
    "invalid value: 300, expected a nonzero u8"
)]
#[case::i8_storage(-1_i8, read_error::<u64>, "invalid value: -1, expected u64")]
#[case::i16_storage(300_i16, read_error::<u8>, "invalid value: 300, expected u8")]
#[case::i32_storage(300_i32, read_error::<u8>, "invalid value: 300, expected u8")]
#[case::u8_storage(200_u8, read_error::<i8>, "invalid value: 200, expected i8")]
#[case::u16_storage(300_u16, read_error::<u8>, "invalid value: 300, expected u8")]
#[case::u32_storage(300_u32, read_error::<u8>, "invalid value: 300, expected u8")]
fn integer_type_rejects_a_stored_integer_outside_its_range(
    #[case] stored: impl Serialize,
    #[case] read_error: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    assert_custom_error(read_error(&serialize_variable(stored)), expected);
}

#[rstest]
#[case::i8_min(-128.0_f64, i8::MIN)]
#[case::i8_max(127.0_f64, i8::MAX)]
#[case::i16_min(-32_768.0_f64, i16::MIN)]
#[case::i16_max(32_767.0_f64, i16::MAX)]
#[case::i32_min(-2_147_483_648.0_f64, i32::MIN)]
#[case::i32_max(2_147_483_647.0_f64, i32::MAX)]
#[case::i64_min(-TWO_POW_63, i64::MIN)]
#[case::i64_from_the_largest_double_below_two_pow_63(
    TWO_POW_63.next_down(),
    9_223_372_036_854_774_784_i64
)]
#[case::i128_min(-TWO_POW_127, i128::MIN)]
#[case::i128_from_the_largest_double_below_two_pow_127(
    TWO_POW_127.next_down(),
    170_141_183_460_469_212_842_221_372_237_303_250_944_i128
)]
#[case::u8_min(0.0_f64, u8::MIN)]
#[case::u8_max(255.0_f64, u8::MAX)]
#[case::u16_min(0.0_f64, u16::MIN)]
#[case::u16_max(65_535.0_f64, u16::MAX)]
#[case::u32_min(0.0_f64, u32::MIN)]
#[case::u32_max(4_294_967_295.0_f64, u32::MAX)]
#[case::u64_min(0.0_f64, u64::MIN)]
#[case::u64_from_two_pow_63(TWO_POW_63, 9_223_372_036_854_775_808_u64)]
#[case::u64_from_the_largest_double_below_two_pow_64(
    TWO_POW_64.next_down(),
    18_446_744_073_709_549_568_u64
)]
#[case::u128_min(0.0_f64, u128::MIN)]
#[case::u128_from_the_largest_double_below_two_pow_128(
    TWO_POW_128.next_down(),
    340_282_366_920_938_425_684_442_744_474_606_501_888_u128
)]
#[case::usize(3.0_f64, 3_usize)]
#[case::two_pow_53_plus_two(9_007_199_254_740_994.0_f64, 9_007_199_254_740_994_i64)]
#[case::unsigned_from_negative_zero(-0.0_f64, 0_u8)]
#[case::signed_from_negative_zero(-0.0_f64, 0_i8)]
#[case::single_i8_min(-128.0_f32, i8::MIN)]
#[case::single_u16_max(65_535.0_f32, u16::MAX)]
#[case::single_two_pow_31(2_147_483_648.0_f32, 2_147_483_648_u32)]
#[case::single_max(f32::MAX, 340_282_346_638_528_859_811_704_183_484_516_925_440_u128)]
fn whole_floating_point_number_reads_as_an_integer_type_that_holds_it<S, T>(
    #[case] stored: S,
    #[case] expected: T,
) where
    S: Serialize,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(read::<T>(&serialize_variable(stored)).unwrap(), expected);
}

#[rstest]
#[case::below_i8(-129.0_f64, read_error::<i8>, "invalid value: -129.0, expected i8")]
#[case::above_i8(128.0_f64, read_error::<i8>, "invalid value: 128.0, expected i8")]
#[case::below_i16(-32_769.0_f64, read_error::<i16>, "invalid value: -32769.0, expected i16")]
#[case::above_i16(32_768.0_f64, read_error::<i16>, "invalid value: 32768.0, expected i16")]
#[case::below_i32(
    -2_147_483_649.0_f64,
    read_error::<i32>,
    "invalid value: -2147483649.0, expected i32"
)]
#[case::above_i32(
    2_147_483_648.0_f64,
    read_error::<i32>,
    "invalid value: 2147483648.0, expected i32"
)]
#[case::below_i64(
    (-TWO_POW_63).next_down(),
    read_error::<i64>,
    "invalid value: -9.223372036854778e18, expected i64"
)]
#[case::above_i64(
    TWO_POW_63,
    read_error::<i64>,
    "invalid value: 9.223372036854776e18, expected i64"
)]
#[case::below_i128(
    (-TWO_POW_127).next_down(),
    read_error::<i128>,
    "invalid value: -1.7014118346046927e38, expected i128"
)]
#[case::above_i128(
    TWO_POW_127,
    read_error::<i128>,
    "invalid value: 1.7014118346046923e38, expected i128"
)]
#[case::below_u8(-1.0_f64, read_error::<u8>, "invalid value: -1.0, expected u8")]
#[case::above_u8(256.0_f64, read_error::<u8>, "invalid value: 256.0, expected u8")]
#[case::below_u16(-1.0_f64, read_error::<u16>, "invalid value: -1.0, expected u16")]
#[case::above_u16(65_536.0_f64, read_error::<u16>, "invalid value: 65536.0, expected u16")]
#[case::below_u32(-1.0_f64, read_error::<u32>, "invalid value: -1.0, expected u32")]
#[case::above_u32(
    4_294_967_296.0_f64,
    read_error::<u32>,
    "invalid value: 4294967296.0, expected u32"
)]
#[case::below_u64(-1.0_f64, read_error::<u64>, "invalid value: -1.0, expected u64")]
#[case::above_u64(
    TWO_POW_64,
    read_error::<u64>,
    "invalid value: 1.8446744073709552e19, expected u64"
)]
#[case::below_u128(-1.0_f64, read_error::<u128>, "invalid value: -1.0, expected u128")]
#[case::above_u128(
    TWO_POW_128,
    read_error::<u128>,
    "invalid value: 3.402823669209385e38, expected u128"
)]
#[case::largest_double(
    f64::MAX,
    read_error::<i64>,
    "invalid value: 1.7976931348623157e308, expected i64"
)]
#[case::fraction(2.7_f64, read_error::<i32>, "invalid value: 2.7, expected i32")]
#[case::negative_fraction(-0.5_f64, read_error::<i32>, "invalid value: -0.5, expected i32")]
#[case::unsigned_negative_fraction(-0.5_f64, read_error::<u8>, "invalid value: -0.5, expected u8")]
#[case::fraction_above_the_largest_u8(255.5_f64, read_error::<u8>, "invalid value: 255.5, expected u8")]
#[case::fraction_below_two_pow_52(
    4_503_599_627_370_495.5_f64,
    read_error::<i64>,
    "invalid value: 4503599627370495.5, expected i64"
)]
#[case::smallest_positive_double(
    f64::from_bits(1),
    read_error::<u8>,
    "invalid value: 5e-324, expected u8"
)]
#[case::nan(f64::NAN, read_error::<i32>, "invalid value: NaN, expected i32")]
#[case::unsigned_nan(f64::NAN, read_error::<u64>, "invalid value: NaN, expected u64")]
#[case::infinity(f64::INFINITY, read_error::<i64>, "invalid value: inf, expected i64")]
#[case::infinity_as_u128(f64::INFINITY, read_error::<u128>, "invalid value: inf, expected u128")]
#[case::negative_infinity(
    f64::NEG_INFINITY,
    read_error::<i128>,
    "invalid value: -inf, expected i128"
)]
#[case::single_above_u8(300.0_f32, read_error::<u8>, "invalid value: 300.0, expected u8")]
#[case::single_fraction(2.7_f32, read_error::<i32>, "invalid value: 2.7, expected i32")]
#[case::single_two_pow_63(
    9_223_372_036_854_775_808.0_f32,
    read_error::<i64>,
    "invalid value: 9.223372e18, expected i64"
)]
#[case::single_nan(f32::NAN, read_error::<u8>, "invalid value: NaN, expected u8")]
fn integer_type_rejects_a_floating_point_number_it_cannot_hold(
    #[case] stored: impl Serialize,
    #[case] read_error: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    assert_custom_error(read_error(&serialize_variable(stored)), expected);
}

#[rstest]
#[case::vector(vec![1.0, 2.0, 255.0], vec![1_u8, 2, 255])]
#[case::array(vec![1.0, 2.0, 255.0], [1_u8, 2, 255])]
#[case::tuple(vec![-1.0, 2.0, 300.0], (-1_i8, 2_u8, 300_u16))]
#[case::newtypes(vec![1.0, 2.0], vec![Newtype(1), Newtype(2)])]
#[case::options(vec![1.0, 2.0], vec![Some(1_u8), Some(2)])]
#[case::matrix_from_vector(vec![1.0, 2.0], Matrix::from_row_major(2, 1, vec![1_u8, 2]))]
#[case::nested_vectors(vec![vec![1.0, 2.0], vec![3.0, 4.0]], vec![vec![1_i16, 2], vec![3, 4]])]
#[case::matrix(
    Matrix::from_row_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]),
    Matrix::from_row_major(2, 2, vec![1_u32, 2, 3, 4])
)]
#[case::cells(vec![vec![1.0], vec![2.0, 3.0]], vec![vec![1_u64], vec![2, 3]])]
#[case::struct_field(Sample { count: 7.0 }, Sample { count: 7_i64 })]
#[case::struct_array(
    vec![Sample { count: 7.0 }, Sample { count: 8.0 }],
    vec![Sample { count: 7_u8 }, Sample { count: 8 }]
)]
#[case::map_values(
    BTreeMap::from([("a", 1.0), ("b", 2.0)]),
    BTreeMap::from([(String::from("a"), 1_u8), (String::from("b"), 2)])
)]
fn container_of_whole_doubles_reads_as_integers<S, T>(#[case] stored: S, #[case] expected: T)
where
    S: Serialize,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(read::<T>(&serialize_variable(stored)).unwrap(), expected);
}

#[rstest]
#[case::vector(vec![1, 300, 3], read_error::<Vec<u8>>, "invalid value: 300, expected u8")]
#[case::vector_of_doubles(vec![1.0, 2.7, 3.0], read_error::<Vec<u8>>, "invalid value: 2.7, expected u8")]
#[case::array(vec![1, 2, 300], read_error::<[u8; 3]>, "invalid value: 300, expected u8")]
#[case::tuple(vec![1, 300, 3], read_error::<(u8, u8, u8)>, "invalid value: 300, expected u8")]
#[case::newtypes(vec![1, 300], read_error::<Vec<Newtype>>, "invalid value: 300, expected u8")]
#[case::options(vec![1, 300], read_error::<Vec<Option<u8>>>, "invalid value: 300, expected u8")]
#[case::matrix_from_vector(vec![1, 300], read_error::<Matrix<u8>>, "invalid value: 300, expected u8")]
#[case::nested_vectors(
    vec![vec![1, 2], vec![300, 4]],
    read_error::<Vec<Vec<u8>>>,
    "invalid value: 300, expected u8"
)]
#[case::matrix(
    Matrix::from_row_major(2, 2, vec![1.0, 2.0, 3.0, f64::NAN]),
    read_error::<Matrix<u8>>,
    "invalid value: NaN, expected u8"
)]
#[case::cells(
    vec![vec![1], vec![2, 300]],
    read_error::<Vec<Vec<u8>>>,
    "invalid value: 300, expected u8"
)]
#[case::struct_field(
    Sample { count: 300 },
    read_error::<Sample<u8>>,
    "invalid value: 300, expected u8"
)]
#[case::struct_array(
    vec![Sample { count: 1 }, Sample { count: 300 }],
    read_error::<Vec<Sample<u8>>>,
    "invalid value: 300, expected u8"
)]
#[case::map_values(
    BTreeMap::from([("a", 1), ("b", 300)]),
    read_error::<BTreeMap<String, u8>>,
    "invalid value: 300, expected u8"
)]
fn container_rejects_one_number_its_integer_type_cannot_hold(
    #[case] stored: impl Serialize,
    #[case] read_error: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    assert_custom_error(read_error(&serialize_variable(stored)), expected);
}

#[test]
fn cell_of_scalars_reads_whole_numbers_as_integers() {
    assert_eq!(
        read::<Vec<u8>>(&serialize_cell_of_scalars(7.0, 255)).unwrap(),
        [7, 255]
    );
}

#[rstest]
#[case::fraction(7.5, 255, "invalid value: 7.5, expected u8")]
#[case::integer(7.0, 256, "invalid value: 256, expected u8")]
fn cell_of_scalars_rejects_one_number_the_integer_type_cannot_hold(
    #[case] double: f64,
    #[case] integer: i32,
    #[case] expected: &str,
) {
    assert_custom_error(
        read_error::<Vec<u8>>(&serialize_cell_of_scalars(double, integer)),
        expected,
    );
}

#[derive(Debug, PartialEq)]
struct ComplexParts<T> {
    real: T,
    imag: T,
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for ComplexParts<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Parts<T> {
            real: T,
            imag: T,
        }

        struct PartsVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for PartsVisitor<T> {
            type Value = ComplexParts<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a complex number")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let Parts { real, imag } = Parts::deserialize(MapAccessDeserializer::new(map))?;
                Ok(ComplexParts { real, imag })
            }
        }

        deserializer.deserialize_any(PartsVisitor(PhantomData))
    }
}

#[rstest]
#[case::doubles(Complex64::new(1.0, -2.0), ComplexParts { real: 1_i8, imag: -2 })]
#[case::integers(ComplexI16::new(127, -128), ComplexParts { real: 127_i8, imag: -128 })]
#[case::vector(
    vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
    vec![ComplexParts { real: 1_u8, imag: 2 }, ComplexParts { real: 3, imag: 4 }]
)]
fn whole_complex_parts_read_as_integers<S, T>(#[case] stored: S, #[case] expected: T)
where
    S: Serialize,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(read::<T>(&serialize_variable(stored)).unwrap(), expected);
}

#[rstest]
#[case::real_fraction(
    Complex64::new(1.5, 2.0),
    read_error::<ComplexParts<i8>>,
    "invalid value: 1.5, expected i8"
)]
#[case::imaginary_above_i8(
    ComplexI16::new(1, 128),
    read_error::<ComplexParts<i8>>,
    "invalid value: 128, expected i8"
)]
#[case::vector(
    vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    read_error::<Vec<ComplexParts<u8>>>,
    "invalid value: -4.0, expected u8"
)]
fn integer_type_rejects_a_complex_part_it_cannot_hold(
    #[case] stored: impl Serialize,
    #[case] read_error: fn(&[u8]) -> MatError,
    #[case] expected: &str,
) {
    assert_custom_error(read_error(&serialize_variable(stored)), expected);
}

#[rstest]
#[case::integers_in_a_narrower_class("int8", &[1_i32, 300], vec![1_i32, 300])]
#[case::integers_in_a_double_class("double", &[i64::MAX, 1], vec![i64::MAX, 1])]
#[case::one_integer("int8", &[300_i32], 300_i32)]
#[case::doubles_in_an_integer_class("int32", &[1.5_f64, 2.0], vec![1.5_f64, 2.0])]
#[case::doubles_in_a_single_class("single", &[0.1_f64, 2.0], vec![0.1_f64, 2.0])]
#[case::integers_in_a_single_class("single", &[16_777_217_i32, 1], vec![16_777_217_i32, 1])]
fn dataset_with_a_number_inexact_in_its_class_reads_as_stored<S, T>(
    #[case] class: &str,
    #[case] stored: &[S],
    #[case] expected: T,
) where
    S: H5Element,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(
        read::<T>(&serialize_labeled_dataset(class, stored)).unwrap(),
        expected
    );
}

#[rstest]
#[case::integers_of_24_bits(
    "int8",
    FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 24).unwrap(),
    [(-2_i32).to_le_bytes(), 300_i32.to_le_bytes()].concat(),
    vec![-2_i64, 300]
)]
#[case::enumeration(
    "int8",
    EnumerationType::new(FixedPointType::i32(), Vec::new()).unwrap(),
    [1_i32.to_le_bytes(), 300_i32.to_le_bytes()].concat(),
    vec![1_i64, 300]
)]
#[case::integers_of_60_bits(
    "double",
    FixedPointType::new(8, DatatypeByteOrder::LittleEndian, true, 0, 60).unwrap(),
    [1_i64.to_le_bytes(), 9_007_199_254_740_993_i64.to_le_bytes()].concat(),
    vec![1_i64, 9_007_199_254_740_993]
)]
fn partial_precision_integer_or_enumeration_reads_as_stored(
    #[case] class: &str,
    #[case] datatype: impl Into<Datatype>,
    #[case] stored: Vec<u8>,
    #[case] expected: Vec<i64>,
) {
    let datatype = datatype.into();
    let mut labeled = FileBuilder::new();
    labeled
        .create_dataset("values")
        .with_raw_data(datatype.clone(), stored.clone(), 2)
        .set_attr("MATLAB_class", AttrValue::AsciiString(String::from(class)));
    let mut unlabeled = FileBuilder::new();
    unlabeled
        .create_dataset("values")
        .with_raw_data(datatype, stored, 2);
    assert_eq!(
        read::<Vec<i64>>(&labeled.finish().unwrap()).unwrap(),
        expected
    );
    assert_eq!(
        read::<Vec<i64>>(&unlabeled.finish().unwrap()).unwrap(),
        expected
    );
}

#[rstest]
#[case::integers("double", &[1_i32, -2], Complex64::new(1.0, 0.0), Complex64::new(-2.0, 0.0))]
#[case::singles("double", &[0.5_f32, 2.0], Complex64::new(0.5, 0.0), Complex64::new(2.0, 0.0))]
#[case::doubles("single", &[0.5_f64, 2.0], Complex32::new(0.5, 0.0), Complex32::new(2.0, 0.0))]
#[case::integers_in_an_integer_class(
    "int16",
    &[1_i64, -2],
    ComplexI16::new(1, 0),
    ComplexI16::new(-2, 0)
)]
fn complex_type_reads_real_numbers_that_fit_into_the_class<S, T>(
    #[case] class: &str,
    #[case] stored: &[S],
    #[case] first: T,
    #[case] second: T,
) where
    S: H5Element,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(
        read::<Vec<T>>(&serialize_labeled_dataset(class, stored)).unwrap(),
        [first, second]
    );
}

#[test]
fn complex_type_reads_nan_from_doubles_in_a_single_class() {
    let numbers =
        read::<Vec<Complex32>>(&serialize_labeled_dataset("single", &[0.5_f64, f64::NAN])).unwrap();
    let [first, second] = numbers.as_slice() else {
        panic!("expected two numbers, got {numbers:?}");
    };
    assert_eq!(*first, Complex32::new(0.5, 0.0));
    assert!(second.re.is_nan(), "{second:?}");
}

#[test]
fn complex_type_rejects_a_real_number_that_does_not_fit_into_the_class() {
    assert_custom_error(
        read_error::<Vec<Complex64>>(&serialize_labeled_dataset("double", &[1_i64, i64::MAX])),
        "expected a complex double value, got scalar",
    );
}

#[test]
fn bool_reads_integers_that_fit_into_uint8() {
    assert_eq!(
        read::<Vec<bool>>(&serialize_labeled_dataset("uint8", &[0_i32, 1, 255])).unwrap(),
        [false, true, true]
    );
}

#[test]
fn bool_rejects_an_integer_that_does_not_fit_into_uint8() {
    assert_custom_error(
        read_error::<Vec<bool>>(&serialize_labeled_dataset("uint8", &[0_i32, 300])),
        "expected bool, got scalar",
    );
}

#[test]
fn byte_buffer_reads_integers_that_fit_into_uint8() {
    assert_eq!(
        read::<Bytes>(&serialize_labeled_dataset("uint8", &[1_i32, 255])).unwrap(),
        Bytes(vec![1, 255])
    );
}

#[test]
fn byte_buffer_rejects_an_integer_that_does_not_fit_into_uint8() {
    assert_custom_error(
        read_error::<Bytes>(&serialize_labeled_dataset("uint8", &[1_i32, 300])),
        "expected bytes, got 1-D vector",
    );
}

#[rstest]
#[case::integer("int8", &[1_i32, 300], "invalid value: 300, expected i8")]
#[case::fraction("int8", &[1.0_f64, 1.5], "invalid value: 1.5, expected i8")]
fn integer_type_rejects_a_number_that_only_fits_after_conversion_to_the_class(
    #[case] class: &str,
    #[case] stored: &[impl H5Element],
    #[case] expected: &str,
) {
    assert_custom_error(
        read_error::<Vec<i8>>(&serialize_labeled_dataset(class, stored)),
        expected,
    );
}

#[test]
fn flattened_field_reads_a_stored_integer() {
    assert_eq!(
        read::<Flattened<u8>>(&serialize_variable(Sample { count: 200_i32 })).unwrap(),
        Flattened {
            sample: Sample { count: 200 }
        }
    );
}

#[rstest]
#[case::integer_above_u8(
    Sample { count: 300 },
    "invalid value: integer `300`, expected u8"
)]
#[case::whole_double(
    Sample { count: 3.0 },
    "invalid type: floating point `3.0`, expected u8"
)]
#[case::fraction(
    Sample { count: 2.7 },
    "invalid type: floating point `2.7`, expected u8"
)]
fn flattened_u8_field_rejects_doubles_and_larger_integers(
    #[case] stored: impl Serialize,
    #[case] expected: &str,
) {
    assert_custom_error(
        read_error::<Flattened<u8>>(&serialize_variable(stored)),
        expected,
    );
}

#[test]
fn integer_map_keys_reject_field_names() {
    assert_custom_error(
        read_error::<BTreeMap<u8, f64>>(&serialize_variable(BTreeMap::from([("x300", 1.0)]))),
        "invalid type: string \"x300\", expected u8",
    );
}

#[rstest]
#[case::double(1.0)]
#[case::integer(1_i64)]
fn enum_reads_the_variant_of_a_whole_number(#[case] stored: impl Serialize) {
    let mode = read::<Mode>(&serialize_variable(stored)).unwrap();
    assert!(matches!(mode, Mode::On), "{mode:?}");
}

#[test]
fn enum_rejects_an_index_after_its_last_variant() {
    assert_custom_error(
        read_error::<Mode>(&serialize_variable(2.0)),
        "invalid value: integer `2`, expected variant index 0 <= i < 2",
    );
}

#[rstest]
#[case::fraction(0.1_f64, 0.1_f32)]
#[case::above_the_largest_f32(1e300_f64, f32::INFINITY)]
#[case::integer(16_777_217_i32, 16_777_216.0_f32)]
#[case::integer_as_f64(9_007_199_254_740_993_i64, 9_007_199_254_740_992.0_f64)]
fn floating_point_type_rounds_an_inexact_number<S, T>(#[case] stored: S, #[case] expected: T)
where
    S: Serialize,
    T: Debug + DeserializeOwned + PartialEq,
{
    assert_eq!(read::<T>(&serialize_variable(stored)).unwrap(), expected);
}

#[cfg(feature = "fs")]
#[test]
fn doubles_in_a_matlab_file_read_as_integers() {
    #[derive(Debug, Deserialize)]
    struct Element {
        x: Vec<u8>,
    }

    #[derive(Deserialize)]
    struct Workspace {
        s: Vec<Element>,
    }

    let workspace: Workspace =
        hdf5_pure_mat::from_file(test_util::data("matlab/test_struct_unset_field_v73.mat"))
            .unwrap();
    let x: Vec<Vec<u8>> = workspace.s.into_iter().map(|element| element.x).collect();
    assert_eq!(x, [vec![], vec![1]]);
}

fn serialize_variable(values: impl Serialize) -> Vec<u8> {
    hdf5_pure_mat::to_bytes(&Variable { values }).unwrap()
}

fn serialize_labeled_dataset(class: &str, values: &[impl H5Element]) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(values)
        .set_attr("MATLAB_class", AttrValue::AsciiString(String::from(class)));
    builder.finish().unwrap()
}

fn serialize_cell_of_scalars(double: f64, integer: i32) -> Vec<u8> {
    let mut builder = MatBuilder::new(Options::default());
    builder
        .cell("values", &[1, 2], |cell| {
            cell.push_scalar_f64(double)?;
            cell.push_scalar_i32(integer)?;
            Ok(())
        })
        .unwrap();
    builder.finish().unwrap()
}

fn read<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, MatError> {
    hdf5_pure_mat::from_bytes::<Variable<T>>(bytes).map(|variable| variable.values)
}

fn read_error<T: Debug + DeserializeOwned>(bytes: &[u8]) -> MatError {
    read::<T>(bytes).unwrap_err()
}

fn assert_custom_error(error: MatError, expected: &str) {
    let MatError::Custom(message) = error else {
        panic!("expected Custom, got {error:?}");
    };
    assert_eq!(message, expected);
}

const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
const TWO_POW_127: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
const TWO_POW_128: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;
