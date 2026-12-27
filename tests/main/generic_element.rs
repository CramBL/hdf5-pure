//! Generic, type-parameterized dataset I/O via the `H5Element` bound:
//! `DatasetBuilder::with_data` and `Dataset::read`. See issue #53.
//!
//! These exercise the generic path on default features (no `ndarray`), so they
//! also prove the trait is available independently of that feature.

use core::fmt::Debug;
use core::num::NonZeroU32;

use hdf5_pure::{
    ArrayType, CharacterSet, Dataset, Datatype, DatatypeByteOrder, EnumerationType, Error, File,
    FileBuilder, FixedAscii, FixedPointType, FloatingPointType, FormatError, H5Element, MaxExtent,
    StringPadding, StringType,
};
use rstest::rstest;
use test_util_hdf5::session;

/// Round-trip a flat slice through the *generic* write/read entry points and
/// assert the values come back unchanged. The function is itself generic over
/// the element type, which is the capability issue #53 asks for.
fn assert_round_trip<T>(name: &str, values: &[T])
where
    T: H5Element + PartialEq + Debug,
{
    let mut fb = FileBuilder::new();
    fb.create_dataset(name).with_data(values);
    let bytes = fb.finish().unwrap();

    let file = File::from_bytes(bytes).unwrap();
    let back: Vec<T> = file.dataset(name).unwrap().read().unwrap();
    assert_eq!(values, back.as_slice(), "round trip mismatch for {name}");
}

#[test]
fn round_trips_every_supported_scalar() {
    assert_round_trip("f32", &[1.0f32, -2.5, 3.25, f32::MIN, f32::MAX]);
    assert_round_trip("f64", &[1.0f64, -2.5, 3.25, f64::MIN, f64::MAX]);
    assert_round_trip("i8", &[i8::MIN, -1, 0, 1, i8::MAX]);
    assert_round_trip("i16", &[i16::MIN, -1, 0, 1, i16::MAX]);
    assert_round_trip("i32", &[i32::MIN, -1, 0, 1, i32::MAX]);
    assert_round_trip("i64", &[i64::MIN, -1, 0, 1, i64::MAX]);
    assert_round_trip("u8", &[0u8, 1, 128, u8::MAX]);
    assert_round_trip("u16", &[0u16, 1, 128, u16::MAX]);
    assert_round_trip("u32", &[0u32, 1, 128, u32::MAX]);
    assert_round_trip("u64", &[0u64, 1, 128, u64::MAX]);
}

#[test]
#[expect(
    deprecated,
    reason = "verifies DatasetBuilder::with_data matches deprecated with_i64_data"
)]
fn generic_write_matches_type_specific_method() {
    // `with_data` must produce a byte-identical dataset to the hand-written
    // `with_i64_data`, since the generic path is meant to be a drop-in.
    let values: Vec<i64> = (-100..100).collect();

    let mut generic = FileBuilder::new();
    generic.create_dataset("d").with_data(&values);
    let a = generic.finish().unwrap();

    let mut specific = FileBuilder::new();
    specific.create_dataset("d").with_i64_data(&values);
    let b = specific.finish().unwrap();

    assert_eq!(a, b, "with_data must match with_i64_data byte-for-byte");
}

#[test]
fn read_is_type_inferred_and_turbofished() {
    let mut fb = FileBuilder::new();
    fb.create_dataset("v").with_data(&[10.0f64, 20.0, 30.0]);
    let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    let ds = file.dataset("v").unwrap();

    // Inferred from the binding...
    let inferred: Vec<f64> = ds.read().unwrap();
    // ...or named with turbofish.
    let turbofished = ds.read::<f64>().unwrap();
    assert_eq!(inferred, vec![10.0, 20.0, 30.0]);
    assert_eq!(inferred, turbofished);
}

#[test]
fn with_data_preserves_an_explicit_multidimensional_shape() {
    // `with_data` only defaults the shape when none is set, so a chained
    // `with_shape` wins and the flat read returns row-major order.
    let values: Vec<i32> = (0..6).collect();
    let mut fb = FileBuilder::new();
    fb.create_dataset("m")
        .with_data(&values)
        .with_shape(&[2, 3]);
    let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    let ds = file.dataset("m").unwrap();

    assert_eq!(ds.shape().unwrap(), vec![2, 3]);
    assert_eq!(ds.read::<i32>().unwrap(), values);
}

#[test]
#[expect(
    deprecated,
    reason = "verifies Dataset::read matches deprecated read_f64"
)]
fn read_coerces_across_types_like_the_typed_methods() {
    // `read::<T>` requests delivery as `T`; it does not assert the stored type.
    // An i32 dataset read as f64 widens exactly as `read_f64` would.
    let mut fb = FileBuilder::new();
    fb.create_dataset("ints").with_data(&[1i32, 2, 3]);
    let file = File::from_bytes(fb.finish().unwrap()).unwrap();
    let ds = file.dataset("ints").unwrap();

    let as_f64: Vec<f64> = ds.read().unwrap();
    assert_eq!(as_f64, ds.read_f64().unwrap());
    assert_eq!(as_f64, vec![1.0, 2.0, 3.0]);
}

#[test]
fn generic_helpers_compose_into_user_code() {
    // The end-to-end scenario from the issue: one helper writes any scalar
    // type, another reads it back, both generic.
    fn store<T: H5Element>(fb: &mut FileBuilder, name: &str, values: &[T]) {
        fb.create_dataset(name).with_data(values);
    }
    fn load<T: H5Element>(file: &File, name: &str) -> Result<Vec<T>, Error> {
        file.dataset(name)?.read::<T>()
    }

    let mut fb = FileBuilder::new();
    store(&mut fb, "a", &[1u16, 2, 3]);
    let mut g = fb.create_group("grp");
    store_group(&mut g, "b", &[4.0f32, 5.0]);
    fb.add_group(g.finish());
    let file = File::from_bytes(fb.finish().unwrap()).unwrap();

    assert_eq!(load::<u16>(&file, "a").unwrap(), vec![1, 2, 3]);
    assert_eq!(load::<f32>(&file, "grp/b").unwrap(), vec![4.0, 5.0]);
}

/// Helper proving `with_data` is also reachable on datasets created inside a
/// group builder, not just at the file root.
fn store_group<T: H5Element>(g: &mut hdf5_pure::GroupBuilder, name: &str, values: &[T]) {
    g.create_dataset(name).with_data(values);
}

#[rstest]
#[case::unsigned_big_endian(false, DatatypeByteOrder::BigEndian, &[0, 42, 1, 0], &[42, 255], &[42, 127])]
#[case::unsigned_little_endian(false, DatatypeByteOrder::LittleEndian, &[42, 0, 0, 1], &[42, 255], &[42, 127])]
#[case::signed_big_endian(true, DatatypeByteOrder::BigEndian, &[255, 214, 0, 128], &[0, 128], &[-42, 127])]
#[case::signed_little_endian(true, DatatypeByteOrder::LittleEndian, &[214, 255, 128, 0], &[0, 128], &[-42, 127])]
#[case::empty(false, DatatypeByteOrder::BigEndian, &[], &[], &[])]
fn converts_eight_bit_targets_like_numeric_reads(
    #[case] signed: bool,
    #[case] order: DatatypeByteOrder,
    #[case] raw: &[u8],
    #[case] unsigned: &[u8],
    #[case] signed_values: &[i8],
    #[values(false, true)] enumeration: bool,
) {
    let base = FixedPointType::new(2, order, signed, 0, 16).unwrap();
    let datatype = if enumeration {
        Datatype::Enumeration(EnumerationType::new(base, Vec::new()).unwrap())
    } else {
        Datatype::FixedPoint(base)
    };
    let mut builder = FileBuilder::new();
    let count = u64::try_from(unsigned.len()).unwrap();
    builder
        .create_dataset("values")
        .with_raw_data(datatype.clone(), raw.to_vec(), count)
        .with_shape(&[count]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(u8::convert_raw(raw, &datatype).unwrap(), unsigned);
    assert_eq!(i8::convert_raw(raw, &datatype).unwrap(), signed_values);
    assert_eq!(dataset.read::<u8>().unwrap(), unsigned);
    assert_eq!(dataset.read::<i8>().unwrap(), signed_values);
}

#[rstest]
#[case::i8(vec![-1i8, 42], integer_type(1, true))]
#[case::i16(vec![-1i16, 42], integer_type(2, true))]
#[case::i32(vec![-1i32, 42], integer_type(4, true))]
#[case::i64(vec![-1i64, 42], integer_type(8, true))]
#[case::u8(vec![0u8, 42], integer_type(1, false))]
#[case::u16(vec![0u16, 42], integer_type(2, false))]
#[case::u32(vec![0u32, 42], integer_type(4, false))]
#[case::u64(vec![0u64, 42], integer_type(8, false))]
#[case::f32(vec![-1.5f32, 42.25], Datatype::FloatingPoint(
    FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian)
))]
#[case::f64(vec![-1.5f64, 42.25], Datatype::FloatingPoint(
    FloatingPointType::ieee754_binary64(DatatypeByteOrder::LittleEndian)
))]
#[case::byte_array_one(vec![[0u8], [255]], byte_array_type(1))]
#[case::byte_array_three(vec![[0u8, 128, 255], [1, 2, 3]], byte_array_type(3))]
#[case::ascii(vec![FixedAscii::<4>::new("abc").unwrap(), FixedAscii::new("defg").unwrap()],
    Datatype::String(StringType::new(const { NonZeroU32::new(4).unwrap() }, StringPadding::NullPad, CharacterSet::Ascii))
)]
fn element_datatype_matches_complete_write_type<T: H5Element + PartialEq + Debug>(
    #[case] values: Vec<T>,
    #[case] expected: Datatype,
    #[values(false, true)] empty: bool,
) {
    assert_eq!(T::datatype().unwrap(), expected);
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(if empty { &[] } else { &values });
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("values").unwrap().datatype().unwrap(),
        expected
    );
    assert_typed_append_datatype(if empty { &[] } else { &values }, &expected);
}

#[rstest]
#[case::byte_array(<[u8; 0]>::datatype(), FormatError::ZeroSizedDatatype { class: ARRAY_CLASS })]
#[case::ascii(FixedAscii::<0>::datatype(), FormatError::ZeroFixedStringWidth)]
fn element_datatype_rejects_zero_width(
    #[case] result: Result<Datatype, FormatError>,
    #[case] expected: FormatError,
) {
    assert_eq!(result.unwrap_err(), expected);
}

#[cfg(target_pointer_width = "64")]
#[rstest]
#[case::byte_array(<[u8; u32::MAX as usize + 1]>::datatype())]
#[case::ascii(FixedAscii::<{ u32::MAX as usize + 1 }>::datatype())]
fn element_datatype_rejects_unrepresentable_width(#[case] result: Result<Datatype, FormatError>) {
    assert_eq!(
        result.unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: u64::from(u32::MAX) + 1,
            target: "u32",
        }
    );
}

#[cfg(target_pointer_width = "64")]
#[rstest]
#[case::byte_array(<[u8; u32::MAX as usize]>::datatype(), byte_array_type(u32::MAX))]
#[case::ascii(FixedAscii::<{ u32::MAX as usize }>::datatype(), Datatype::String(StringType::new(
    const { NonZeroU32::new(u32::MAX).unwrap() },
    StringPadding::NullPad,
    CharacterSet::Ascii,
)))]
fn element_datatype_accepts_maximum_width_without_elements(
    #[case] result: Result<Datatype, FormatError>,
    #[case] expected: Datatype,
) {
    assert_eq!(result.unwrap(), expected);
}

#[test]
fn big_endian_numeric_reads_preserve_canonical_write_datatype() {
    let stored = Datatype::FixedPoint(
        FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 0, 16).unwrap(),
    );
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_raw_data(stored.clone(), vec![255, 214, 0, 42], 2);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.datatype().unwrap(), stored);
    assert_eq!(dataset.read::<i16>().unwrap(), [-42, 42]);
    assert_eq!(dataset.read::<f64>().unwrap(), [-42.0, 42.0]);
    assert_eq!(i16::datatype().unwrap(), integer_type(2, true));
    assert_eq!(
        f64::datatype().unwrap(),
        Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(
            DatatypeByteOrder::LittleEndian,
        ))
    );
}

fn assert_typed_append_datatype<T: H5Element + PartialEq + Debug>(
    values: &[T],
    expected: &Datatype,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("types.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_unallocated_storage_for::<T>(&[0])
        .with_chunks(&[3])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    dataset
        .append_staged(|append| {
            append.append(values);
        })
        .unwrap();
    file.commit().unwrap();
    assert_eq!(&dataset.datatype().unwrap(), expected);
    assert_eq!(dataset.read::<T>().unwrap(), values);
    dataset.append(values).unwrap();
    assert_eq!(&dataset.datatype().unwrap(), expected);
    assert_eq!(dataset.read::<T>().unwrap(), values.repeat(2));
    drop(dataset);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(&dataset.datatype().unwrap(), expected);
    assert_eq!(dataset.read::<T>().unwrap(), values.repeat(2));
    drop(dataset);
    file.close().unwrap();
}

fn integer_type(size: u32, signed: bool) -> Datatype {
    Datatype::FixedPoint(
        FixedPointType::new(
            size,
            DatatypeByteOrder::LittleEndian,
            signed,
            0,
            (size * 8).try_into().unwrap(),
        )
        .unwrap(),
    )
}

fn byte_array_type(width: u32) -> Datatype {
    Datatype::Array(ArrayType::new(integer_type(1, false), vec![width]).unwrap())
}

const ARRAY_CLASS: u8 = 10;
const _: fn(&Dataset) -> Result<Vec<u8>, Error> = Dataset::read::<u8>;
