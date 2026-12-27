use hdf5_pure::{Error, File, FileBuilder, Hyperslab, MaxExtent};
use test_util_hdf5::session;

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated DatasetBuilder::with_*_data methods match DatasetBuilder::with_data"
)]
fn deprecated_with_typed_data_methods_match_generic_with_data() {
    macro_rules! check_with_data {
        ($method:ident, $values:expr) => {{
            let values = $values;
            let mut deprecated_builder = FileBuilder::new();
            deprecated_builder.create_dataset("flat").$method(&values);
            deprecated_builder
                .create_dataset("grid")
                .$method(&values)
                .with_shape(&[2, 2]);
            let deprecated_bytes = deprecated_builder.finish().unwrap();

            let mut generic_builder = FileBuilder::new();
            generic_builder.create_dataset("flat").with_data(&values);
            generic_builder
                .create_dataset("grid")
                .with_data(&values)
                .with_shape(&[2, 2]);
            let generic_bytes = generic_builder.finish().unwrap();

            assert_eq!(deprecated_bytes, generic_bytes);
        }};
    }

    check_with_data!(with_f64_data, [1.5_f64, -2.25, 0.0, 4.75]);
    check_with_data!(with_f32_data, [1.5_f32, -2.25, 0.0, 4.75]);
    check_with_data!(with_i8_data, [i8::MIN, -1, 0, i8::MAX]);
    check_with_data!(with_i16_data, [i16::MIN, -1, 0, i16::MAX]);
    check_with_data!(with_i32_data, [i32::MIN, -1, 0, i32::MAX]);
    check_with_data!(with_i64_data, [i64::MIN, -1, 0, i64::MAX]);
    check_with_data!(with_u8_data, [0_u8, 1, 128, u8::MAX]);
    check_with_data!(with_u16_data, [0_u16, 1, 128, u16::MAX]);
    check_with_data!(with_u32_data, [0_u32, 1, 128, u32::MAX]);
    check_with_data!(with_u64_data, [0_u64, 1, 128, u64::MAX]);
}

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated Dataset::read_* and read_*_region methods match generic reads"
)]
fn deprecated_read_and_region_methods_match_generic_reads() {
    let values: Vec<i32> = (0..12).collect();
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("grid")
        .with_data(&values)
        .with_shape(&[3, 4]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("grid").unwrap();
    let start = &[1, 1];
    let count = &[2, 2];
    let selection = Hyperslab::starting_at(start).with_count(count);

    macro_rules! check_read {
        ($ty:ty, $whole:ident, $region:ident) => {{
            assert_eq!(dataset.$whole().unwrap(), dataset.read::<$ty>().unwrap());
            assert_eq!(
                dataset.$region(start, count).unwrap(),
                dataset.read_region::<$ty>(selection).unwrap()
            );
        }};
    }

    check_read!(f64, read_f64, read_f64_region);
    check_read!(f32, read_f32, read_f32_region);
    check_read!(i8, read_i8, read_i8_region);
    check_read!(i16, read_i16, read_i16_region);
    check_read!(i32, read_i32, read_i32_region);
    check_read!(i64, read_i64, read_i64_region);
    check_read!(u8, read_u8, read_u8_region);
    check_read!(u16, read_u16, read_u16_region);
    check_read!(u32, read_u32, read_u32_region);
    check_read!(u64, read_u64, read_u64_region);
}

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated Dataset::read_*_rows methods preserve clamping"
)]
fn deprecated_row_readers_match_in_bounds_and_clamp_past_extent() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("grid")
        .with_data(&[1_i32, 2, 3, 4, 5, 6])
        .with_shape(&[3, 2]);
    builder
        .create_dataset("scalar")
        .with_data(&[42_i64])
        .with_shape(&[]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let grid = file.dataset("grid").unwrap();

    macro_rules! check_rows {
        ($ty:ty, $rows:ident) => {{
            assert_eq!(
                grid.$rows(1, 2).unwrap(),
                grid.read_rows::<$ty>(1..3).unwrap()
            );
            assert_eq!(
                grid.$rows(2, 10).unwrap(),
                grid.read_rows::<$ty>(2..3).unwrap()
            );
            assert_eq!(grid.$rows(3, 5).unwrap(), Vec::<$ty>::new());
            assert_eq!(
                grid.$rows(0, u64::MAX).unwrap(),
                grid.read_rows::<$ty>(..).unwrap()
            );
            assert_eq!(grid.$rows(u64::MAX, u64::MAX).unwrap(), Vec::<$ty>::new());
        }};
    }

    check_rows!(f64, read_f64_rows);
    check_rows!(f32, read_f32_rows);
    check_rows!(i8, read_i8_rows);
    check_rows!(i16, read_i16_rows);
    check_rows!(i32, read_i32_rows);
    check_rows!(i64, read_i64_rows);
    check_rows!(u8, read_u8_rows);
    check_rows!(u16, read_u16_rows);
    check_rows!(u32, read_u32_rows);
    check_rows!(u64, read_u64_rows);

    let scalar = file.dataset("scalar").unwrap();
    assert_eq!(scalar.read_i64_rows(0, 1).unwrap(), [42]);
    assert_eq!(scalar.read_i64_rows(1, 1).unwrap(), Vec::<i64>::new());
}

#[test]
#[expect(
    deprecated,
    reason = "verifies deprecated AppendBuilder::append_* methods append and reject mixed types"
)]
fn deprecated_append_methods_append_and_reject_mixed_datatypes() {
    let dir = tempfile::tempdir().unwrap();

    macro_rules! check_append {
        ($name:literal, $ty:ty, $method:ident, $initial:expr, $added:expr) => {{
            let path = dir.path().join(concat!($name, ".h5"));
            let initial: &[$ty] = &$initial;
            let added: &[$ty] = &$added;

            let mut builder = FileBuilder::new();
            builder
                .create_dataset("values")
                .with_data(initial)
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()]);
            builder.write(&path).unwrap();

            let file = session::open_rw(&path).unwrap();
            let mut dataset = file.dataset("values").unwrap();
            dataset
                .append_staged(|append| {
                    append.$method(added);
                })
                .unwrap();
            drop(dataset);
            file.commit().unwrap();
            file.close().unwrap();

            let reopened = File::open(&path).unwrap();
            let mut expected = initial.to_vec();
            expected.extend_from_slice(added);
            assert_eq!(
                reopened.dataset("values").unwrap().read::<$ty>().unwrap(),
                expected
            );
            reopened.close().unwrap();
        }};
    }

    check_append!("f64", f64, append_f64, [1.0, 2.0], [3.5, 4.5]);
    check_append!("f32", f32, append_f32, [1.0, 2.0], [3.5, 4.5]);
    check_append!("i8", i8, append_i8, [-2, -1], [0, 1]);
    check_append!("i16", i16, append_i16, [-2, -1], [0, 1]);
    check_append!("i32", i32, append_i32, [-2, -1], [0, 1]);
    check_append!("i64", i64, append_i64, [-2, -1], [0, 1]);
    check_append!("u8", u8, append_u8, [1, 2], [3, 4]);
    check_append!("u16", u16, append_u16, [1, 2], [3, 4]);
    check_append!("u32", u32, append_u32, [1, 2], [3, 4]);
    check_append!("u64", u64, append_u64, [1, 2], [3, 4]);

    let conflict_path = dir.path().join("conflict.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[1_i32, 2])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&conflict_path).unwrap();

    let file = session::open_rw(&conflict_path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    dataset
        .append_staged(|append| {
            append.append_i32(&[3]).append_u32(&[4]);
        })
        .unwrap();
    drop(dataset);
    let err = file.commit().unwrap_err();
    let Error::AppendUnsupported(reason) = err else {
        panic!("expected Error::AppendUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "one append mixes element types\nHINT: use one element type per append"
    );
    file.close().unwrap();
    dir.close().unwrap();
}
