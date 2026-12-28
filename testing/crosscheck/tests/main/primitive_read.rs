#![cfg(feature = "libhdf5")]

use hdf5_pure::Error;
use hdf5_pure::FormatError;
use libhdf5::Datatype;
use libhdf5::dataset::Layout;
use libhdf5::datatype::{ByteOrder, EnumVariant};
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric;
use test_util_hdf5::native::region;
use test_util_hdf5::reader::ReadBackend;

macro_rules! exact_reads {
    ($name:ident, $ty:ty) => {
        #[rstest]
        fn $name(
            #[values(Layout::Compact, Layout::Contiguous, Layout::Chunked)] layout: Layout,
            #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
        ) {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("primitives.h5");
            region::write_numeric::<$ty>(&path, layout, &[4, 5]);
            let expected: Vec<$ty> = (0u8..20)
                .map(|value| <$ty>::try_from(value).unwrap())
                .collect();
            let bytes = |values: &[$ty]| {
                values
                    .iter()
                    .flat_map(|value| value.to_ne_bytes())
                    .collect::<Vec<_>>()
            };
            let file = backend.open(&path).unwrap();
            let dataset = file.dataset("data").unwrap();
            assert_eq!(bytes(&dataset.read::<$ty>().unwrap()), bytes(&expected));
            assert_eq!(
                bytes(&dataset.read_rows::<$ty>(1..3).unwrap()),
                bytes(&expected[5..15])
            );
            let selected = [
                expected[6],
                expected[7],
                expected[8],
                expected[11],
                expected[12],
                expected[13],
            ];
            assert_eq!(
                bytes(&dataset.read_region::<$ty>([1..3, 1..4]).unwrap()),
                bytes(&selected)
            );
            assert_eq!(
                bytes(&dataset.read_region::<$ty>([1..3, 1..4]).unwrap()),
                bytes(&selected)
            );
        }
    };
}

exact_reads!(reads_i8, i8);
exact_reads!(reads_i16, i16);
exact_reads!(reads_i32, i32);
exact_reads!(reads_i64, i64);
exact_reads!(reads_u8, u8);
exact_reads!(reads_u16, u16);
exact_reads!(reads_u32, u32);
exact_reads!(reads_u64, u64);
exact_reads!(reads_f32, f32);
exact_reads!(reads_f64, f64);

macro_rules! windowed_reads {
    ($name:ident, $ty:ty) => {
        #[rstest]
        fn $name(
            #[values(false, true)] filtered: bool,
            #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
        ) {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("windows.h5");
            let values: Vec<$ty> = (0..8_195 * 33)
                .map(|value| <$ty>::try_from(value % 113).unwrap())
                .collect();
            {
                let reference = file::libhdf5_create_v18(&path);
                let builder = reference.new_dataset::<$ty>();
                let builder = if filtered {
                    builder.chunk([257, 33]).shuffle().deflate(4).fletcher32()
                } else {
                    builder
                };
                builder
                    .shape([8_195, 33])
                    .create("data")
                    .unwrap()
                    .write_raw(&values)
                    .unwrap();
            }
            let bytes = |values: &[$ty]| {
                values
                    .iter()
                    .flat_map(|value| value.to_ne_bytes())
                    .collect::<Vec<_>>()
            };
            let file = backend.open(&path).unwrap();
            let dataset = file.dataset("data").unwrap();
            assert_eq!(bytes(&dataset.read::<$ty>().unwrap()), bytes(&values));
            assert_eq!(
                bytes(&dataset.read_rows::<$ty>(7_931..8_195).unwrap()),
                bytes(&values[7_931 * 33..])
            );
            assert_eq!(
                bytes(&dataset.read_region::<$ty>([7_931..8_195, 0..33]).unwrap()),
                bytes(&values[7_931 * 33..])
            );
        }
    };
}

windowed_reads!(reads_i32_windows, i32);
windowed_reads!(reads_f64_windows, f64);

#[rstest]
fn reads_i32_enumeration(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("enumeration.h5");
    let values = [i32::MIN, 0, i32::MAX];
    let datatype = i32_enumeration();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    numeric::write_stored(&path, &datatype, &bytes, values.len());
    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), values);
    assert_eq!(dataset.read_rows::<i32>(1..3).unwrap(), values[1..]);
    assert_eq!(dataset.read_region::<i32>((1..3,)).unwrap(), values[1..]);
}

#[rstest]
#[case::fixed_point(Datatype::from_type::<i16>().unwrap(), false)]
#[case::offset(Datatype::from_type::<i16>().unwrap(), true)]
#[case::float32(Datatype::from_type::<f32>().unwrap(), false)]
#[case::float64(Datatype::from_type::<f64>().unwrap(), false)]
fn converts_fill_across_numeric_readers(
    #[case] datatype: Datatype,
    #[case] offset: bool,
    #[values(false, true)] big_endian: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let path = temp::temp_path("fill_windows.h5");
    let count = 600_003;
    let order = if big_endian {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    };
    let datatype = if offset {
        let layout = datatype
            .integer_layout()
            .unwrap()
            .to_builder()
            .bit_precision(12)
            .bit_offset(4)
            .byte_order(order)
            .build()
            .unwrap();
        datatype.with_integer_layout(&layout).unwrap()
    } else {
        datatype.with_byte_order(order).unwrap()
    };
    {
        let reference = file::libhdf5_create_v18(&path);
        let dataset = reference
            .new_dataset_builder()
            .empty_as(&datatype)
            .fill_value(42u16)
            .shape([count])
            .create("values")
            .unwrap();
        assert_eq!(dataset.read_raw::<u16>().unwrap(), vec![42; count]);
    }
    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    macro_rules! assert_conversion {
        ($ty:ty, $expected:expr) => {
            let expected: $ty = $expected;
            assert_eq!(dataset.fill_value::<$ty>().unwrap(), Some(expected));
            assert_eq!(dataset.read::<$ty>().unwrap(), vec![expected; count]);
            assert_eq!(
                dataset.read_rows::<$ty>(599_999..600_003).unwrap(),
                [expected; 4]
            );
            assert_eq!(
                dataset.read_region::<$ty>((599_999..600_003,)).unwrap(),
                [expected; 4]
            );
        };
    }
    assert_conversion!(i8, 42);
    assert_conversion!(i16, 42);
    assert_conversion!(i32, 42);
    assert_conversion!(i64, 42);
    assert_conversion!(u8, 42);
    assert_conversion!(u16, 42);
    assert_conversion!(u32, 42);
    assert_conversion!(u64, 42);
    assert_conversion!(f32, 42.0);
    assert_conversion!(f64, 42.0);
}

#[rstest]
fn rejects_empty_nonnumeric_reads(
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
    #[values(
        NumericSelection::Whole,
        NumericSelection::Rows,
        NumericSelection::Region
    )]
    selection: NumericSelection,
) {
    let path = temp::temp_path("empty.h5");
    {
        let reference = file::libhdf5_create_v18(&path);
        reference
            .new_dataset::<libhdf5::types::FixedAscii<4>>()
            .shape([0])
            .create("values")
            .unwrap();
    }
    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    macro_rules! assert_type_mismatch {
        ($ty:ty) => {
            let error = match selection {
                NumericSelection::Whole => dataset.read::<$ty>().unwrap_err(),
                NumericSelection::Rows => dataset.read_rows::<$ty>(0..0).unwrap_err(),
                NumericSelection::Region => dataset.read_region::<$ty>((0..0,)).unwrap_err(),
            };
            let Error::Format(FormatError::TypeMismatch { expected, actual }) = error else {
                panic!("expected TypeMismatch, got {error:?}");
            };
            assert_eq!(expected, "numeric");
            assert_eq!(actual, "string");
        };
    }
    assert_type_mismatch!(i8);
    assert_type_mismatch!(u8);
    assert_type_mismatch!(f64);
}

#[derive(Clone, Copy)]
enum NumericSelection {
    Region,
    Rows,
    Whole,
}

fn i32_enumeration() -> Datatype {
    let base = Datatype::from_type::<i32>().unwrap();
    Datatype::enumeration(
        &base,
        &[
            EnumVariant {
                name: "min".into(),
                value: i128::from(i32::MIN),
            },
            EnumVariant {
                name: "zero".into(),
                value: 0,
            },
            EnumVariant {
                name: "max".into(),
                value: i128::from(i32::MAX),
            },
        ],
    )
    .unwrap()
}
