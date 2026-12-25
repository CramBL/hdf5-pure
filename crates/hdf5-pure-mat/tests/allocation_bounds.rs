#![cfg(test)]
#![cfg(all(
    feature = "fs",
    feature = "serde",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

extern crate alloc;

use alloc::collections::BTreeMap;

use hdf5_pure_mat::{Complex64, Matrix, Options, complex};
use rstest::rstest;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use test_util::allocation::{self, Measured};
use test_util::values;

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();

#[rstest]
#[case::f64_vector(
    "f64_vector",
    |bytes| values::noisy_sine_f64(bytes / 8),
    Copies { peak: 2, total: 3 },
    Copies { peak: 3, total: 4 },
)]
#[case::i16_vector(
    "i16_vector",
    |bytes| (0..=i16::MAX).cycle().take(bytes / 2).collect::<Vec<_>>(),
    Copies { peak: 2, total: 3 },
    Copies { peak: 3, total: 4 },
)]
#[case::f64_matrix(
    "f64_matrix",
    |bytes| Matrix::from_row_major(bytes / 1024, 128, values::noisy_sine_f64(bytes / 8)),
    Copies { peak: 3, total: 4 },
    Copies { peak: 3, total: 5 },
)]
#[case::ascii_string(
    "ascii_string",
    |bytes| "waveform".repeat(bytes / 8),
    Copies { peak: 5, total: 7 },
    Copies { peak: 6, total: 7 },
)]
#[case::complex_vector(
    "complex_vector",
    complex_values,
    Copies { peak: 2, total: 3 },
    Copies { peak: 3, total: 4 },
)]
#[case::complex_matrix(
    "complex_matrix",
    |bytes| Matrix::from_row_major(bytes / 2048, 128, complex_values(bytes)),
    Copies { peak: 2, total: 4 },
    Copies { peak: 3, total: 5 },
)]
fn array_roundtrip_allocations_and_copies_are_bounded<T>(
    #[case] region: &str,
    #[case] build: fn(usize) -> T,
    #[case] write_copies: Copies,
    #[case] read_copies: Copies,
    #[values(Emitter::Default, Emitter::WithOptions)] emitter: Emitter,
) where
    T: DeserializeOwned + PartialEq + Serialize,
{
    let measure = |size, bytes| {
        let root = Variable {
            values: build(bytes),
        };
        measure_roundtrip(&format!("{region}_{emitter:?}_{size}"), &root, |root| {
            emitter.to_bytes(root)
        })
    };
    let small = measure("small", SMALL);
    let large = measure("large", LARGE);

    write_copies.assert_bounds(small.write, SMALL);
    write_copies.assert_bounds(large.write, LARGE);
    read_copies.assert_bounds(small.read, SMALL);
    read_copies
        .with_output_growth()
        .assert_bounds(large.read, LARGE);

    assert_added_blocks(small.write, large.write, 0);
    assert_added_blocks(small.read, large.read, 0);
}

#[test]
fn complex_slice_write_allocations_and_copies_are_bounded() {
    let small = measure_complex_slice_write("complex_slice_small", SMALL);
    let large = measure_complex_slice_write("complex_slice_large", LARGE);

    let copies = Copies { peak: 2, total: 3 };
    copies.assert_bounds(small, SMALL);
    copies.assert_bounds(large, LARGE);
    assert_added_blocks(small, large, 0);
}

fn measure_complex_slice_write(region: &str, bytes: usize) -> Measured {
    #[derive(Serialize)]
    struct ComplexSlice<'a> {
        #[serde(serialize_with = "complex::f64_array")]
        values: &'a [Complex64],
    }

    let values = complex_values(bytes);
    let root = ComplexSlice { values: &values };
    let (file, measured) = allocation::measure(region, || hdf5_pure_mat::to_bytes(&root).unwrap());
    let decoded: Variable<Vec<Complex64>> = hdf5_pure_mat::from_bytes(&file).unwrap();
    assert!(decoded.values == values, "{region}: the values differ");
    measured
}

#[test]
fn file_roundtrip_allocations_and_copies_are_bounded() {
    let small = measure_file_roundtrip("file_small", SMALL);
    let large = measure_file_roundtrip("file_large", LARGE);

    let write_copies = Copies { peak: 2, total: 2 };
    write_copies.assert_bounds(small.write, SMALL);
    write_copies.assert_bounds(large.write, LARGE);
    let read_copies = Copies { peak: 3, total: 4 };
    read_copies.assert_bounds(small.read, SMALL);
    read_copies
        .with_output_growth()
        .assert_bounds(large.read, LARGE);

    assert_added_blocks(small.write, large.write, 0);
    assert_added_blocks(small.read, large.read, 0);
}

fn measure_file_roundtrip(region: &str, bytes: usize) -> Roundtrip {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("array.mat");
    let root = Variable {
        values: values::noisy_sine_f64(bytes / 8),
    };
    let ((), write) = allocation::measure(&format!("{region}_write"), || {
        hdf5_pure_mat::to_file(&root, &path).unwrap();
    });
    let (decoded, read) = allocation::measure(&format!("{region}_read"), || {
        hdf5_pure_mat::from_file::<Variable<Vec<f64>>, _>(&path).unwrap()
    });
    assert!(decoded == root, "{region}: the values differ");
    Roundtrip { write, read }
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn compressed_roundtrip_allocations_and_peak_are_bounded() {
    use hdf5_pure_core::DeflateLevel;
    use hdf5_pure_engine::LibVer;
    use hdf5_pure_mat::Compression;

    const CODEC_OVERHEAD: usize = 1024 * 1024;

    let options = Options::default()
        .with_libver(LibVer::V110)
        .with_compression(Compression::Deflate {
            level: DeflateLevel::One,
            shuffle: true,
        });
    let measure = |region, bytes| {
        let root = Variable {
            values: values::noisy_sine_f64(bytes / 8),
        };
        measure_roundtrip(region, &root, |root| {
            hdf5_pure_mat::to_bytes_with_options(root, &options).unwrap()
        })
    };
    let small = measure("compressed_small", SMALL);
    let large = measure("compressed_large", LARGE);

    assert!(
        small.write.live_bytes < u64::try_from(SMALL).unwrap(),
        "{}",
        small.write
    );
    assert!(
        large.write.live_bytes < u64::try_from(LARGE).unwrap(),
        "{}",
        large.write
    );
    assert_peak(small.write, SMALL, 3 * SMALL + CODEC_OVERHEAD);
    assert_peak(large.write, LARGE, 3 * LARGE + CODEC_OVERHEAD);
    assert_peak(small.read, SMALL, 4 * SMALL + CODEC_OVERHEAD);
    assert_peak(large.read, LARGE, 4 * LARGE + CODEC_OVERHEAD);

    assert_added_blocks(small.write, large.write, 0);
    assert_added_blocks(small.read, large.read, 0);
}

#[rstest]
#[case::f64_rows("f64_rows", |bytes| values::noisy_sine_f64(bytes / 8))]
#[case::complex_rows("complex_rows", complex_values)]
fn nested_vector_roundtrip_allocations_are_bounded_per_row<T>(
    #[case] region: &str,
    #[case] build: fn(usize) -> Vec<T>,
) where
    T: Clone + DeserializeOwned + PartialEq + Serialize,
{
    const ROW_BYTES: usize = 2048;
    const SMALL_ROWS: usize = 64;
    const LARGE_ROWS: usize = 512;

    let measure = |size, rows| {
        let root = Variable {
            values: build(rows * ROW_BYTES)
                .chunks(ROW_BYTES / size_of::<T>())
                .map(<[T]>::to_vec)
                .collect::<Vec<_>>(),
        };
        measure_roundtrip(&format!("{region}_{size}"), &root, |root| {
            hdf5_pure_mat::to_bytes(root).unwrap()
        })
    };
    let small = measure("small", SMALL_ROWS);
    let large = measure("large", LARGE_ROWS);

    let write_copies = Copies { peak: 3, total: 5 };
    write_copies.assert_bounds(small.write, SMALL_ROWS * ROW_BYTES);
    write_copies.assert_bounds(large.write, LARGE_ROWS * ROW_BYTES);
    let read_copies = Copies { peak: 3, total: 7 };
    read_copies.assert_bounds(small.read, SMALL_ROWS * ROW_BYTES);
    read_copies.assert_bounds(large.read, LARGE_ROWS * ROW_BYTES);

    let added_rows = LARGE_ROWS - SMALL_ROWS;
    assert_added_blocks(small.write, large.write, added_rows);
    assert_added_blocks(small.read, large.read, 2 * added_rows);
}

#[test]
fn two_row_matrix_read_copies_are_bounded() {
    const ROW_BYTES: usize = 512 * 1024;

    let root = Variable {
        values: values::noisy_sine_f64(2 * ROW_BYTES / 8)
            .chunks(ROW_BYTES / 8)
            .map(<[f64]>::to_vec)
            .collect::<Vec<_>>(),
    };
    let measured = measure_roundtrip("two_rows", &root, |root| {
        hdf5_pure_mat::to_bytes(root).unwrap()
    });

    // The limits are multiples of one row, which is half of the matrix.
    let read_copies = Copies { peak: 6, total: 11 };
    read_copies.assert_bounds(measured.read, ROW_BYTES);
}

#[rstest]
#[case::scalar_fields(
    "scalar_fields",
    |count| named_fields(count, f64::from),
    PerItem { blocks: 28, bytes: 8 * 1024 },
    PerItem { blocks: 30, bytes: 8 * 1024 },
    PerItem { blocks: 64, bytes: 8 * 1024 },
)]
#[case::struct_fields(
    "struct_fields",
    |count| named_fields(count, Channel::numbered),
    PerItem { blocks: 121, bytes: 32 * 1024 },
    PerItem { blocks: 134, bytes: 32 * 1024 },
    PerItem { blocks: 361, bytes: 40 * 1024 },
)]
#[case::struct_sequence(
    "struct_sequence",
    |count| Variable { values: (0..count).map(Channel::numbered).collect::<Vec<_>>() },
    PerItem { blocks: 162, bytes: 32 * 1024 },
    PerItem { blocks: 173, bytes: 32 * 1024 },
    PerItem { blocks: 310, bytes: 40 * 1024 },
)]
#[case::string_sequence(
    "string_sequence",
    |count| Variable { values: (0..count).map(|index| format!("s{index}")).collect::<Vec<_>>() },
    PerItem { blocks: 55, bytes: 12 * 1024 },
    PerItem { blocks: 56, bytes: 12 * 1024 },
    PerItem { blocks: 36, bytes: 6 * 1024 },
)]
fn roundtrip_allocations_are_bounded_per_item<T>(
    #[case] region: &str,
    #[case] build: fn(u32) -> T,
    #[case] write_growth: PerItem,
    #[case] write_with_options_growth: PerItem,
    #[case] read_growth: PerItem,
) where
    T: DeserializeOwned + PartialEq + Serialize,
{
    let measure = |emitter: Emitter, count| {
        measure_roundtrip(
            &format!("{region}_{emitter:?}_{count}"),
            &build(count),
            |root| emitter.to_bytes(root),
        )
    };
    let few = measure(Emitter::Default, FEW_ITEMS);
    let many = measure(Emitter::Default, MANY_ITEMS);
    write_growth.assert_bounds(few.write, many.write);
    read_growth.assert_bounds(few.read, many.read);

    let few = measure(Emitter::WithOptions, FEW_ITEMS);
    let many = measure(Emitter::WithOptions, MANY_ITEMS);
    write_with_options_growth.assert_bounds(few.write, many.write);
    read_growth.assert_bounds(few.read, many.read);
}

#[rstest]
#[case::default_options(Emitter::Default, 62)]
#[case::explicit_options(Emitter::WithOptions, 69)]
fn nested_struct_roundtrip_allocations_are_bounded_by_depth(
    #[case] emitter: Emitter,
    #[case] write_blocks: u64,
) {
    #[derive(Deserialize, PartialEq, Serialize)]
    struct Node {
        value: f64,
        next: Option<Box<Self>>,
    }

    const SHALLOW: u32 = 16;
    const DEEP: u32 = 64;
    const READ_BLOCKS: u64 = 153;

    let measure = |depth| {
        let innermost = Node {
            value: 0.0,
            next: None,
        };
        let root = (1..depth).fold(innermost, |next, level| Node {
            value: f64::from(level),
            next: Some(Box::new(next)),
        });
        measure_roundtrip(&format!("depth_{depth}_{emitter:?}"), &root, |root| {
            emitter.to_bytes(root)
        })
    };
    let shallow = measure(SHALLOW);
    let deep = measure(DEEP);

    assert!(
        shallow.write.blocks > u64::from(SHALLOW),
        "{}",
        shallow.write
    );
    assert!(shallow.read.blocks > u64::from(SHALLOW), "{}", shallow.read);

    let added_levels = u64::from(DEEP - SHALLOW);
    // Each object path has its own copy of every parent name, so names grow with the depth squared.
    let added_squares = u64::from(DEEP * DEEP - SHALLOW * SHALLOW);
    let write_growth = added_squares / 2 + (write_blocks + 1) * added_levels;
    assert!(
        deep.write.blocks < shallow.write.blocks + write_growth,
        "{}; {}",
        shallow.write,
        deep.write
    );
    let read_growth = added_squares + (READ_BLOCKS + 1) * added_levels;
    assert!(
        deep.read.blocks < shallow.read.blocks + read_growth,
        "{}; {}",
        shallow.read,
        deep.read
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[rstest]
#[case::f64_vector(
    "f64_vector",
    "a vector of f64",
    "elements",
    &[(16_384, "total")],
    values::noisy_sine_f64(16_384),
)]
#[case::struct_sequence(
    "struct_sequence",
    "a sequence of structs of 3 fields",
    "structs",
    &[(64, "total")],
    (0..64).map(Channel::numbered).collect::<Vec<_>>(),
)]
#[ignore = "Measures exact allocation counts in the pinned environment"]
fn write_and_read_match_their_snapshots<T>(
    #[case] snapshot_name: &str,
    #[case] description: &str,
    #[case] unit: &str,
    #[case] sizes: &[(u64, &str)],
    #[case] values: T,
) where
    T: DeserializeOwned + PartialEq + Serialize,
{
    let region = format!("snapshot_{snapshot_name}");
    let Roundtrip { write, read } = measure_roundtrip(&region, &Variable { values }, |root| {
        hdf5_pure_mat::to_bytes(root).unwrap()
    });

    let write_report = write.snapshot_report(
        &format!("Write {description} to a `.mat` file in memory"),
        &[(unit, sizes)],
    );
    let read_report = read.snapshot_report(
        &format!("Read {description} from a `.mat` file in memory"),
        &[(unit, sizes)],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!(format!("{snapshot_name}_write"), write_report);
        insta::assert_snapshot!(format!("{snapshot_name}_read"), read_report);
    });
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[rstest]
#[case::nested_vectors(
    "nested_vectors_read",
    "a matrix of f64 into nested vectors",
    "elements",
    &[(16_384, "total"), (128, "per row")],
    values::noisy_sine_f64(128 * 128).chunks(128).map(<[f64]>::to_vec).collect::<Vec<_>>(),
)]
#[case::complex_vector(
    "complex_vector_read",
    "a vector of complex f64",
    "elements",
    &[(8_192, "total")],
    complex_values(8_192 * size_of::<Complex64>()),
)]
#[case::complex_matrix(
    "complex_matrix_read",
    "a matrix of complex f64",
    "elements",
    &[(8_192, "total"), (128, "per row")],
    Matrix::from_row_major(64, 128, complex_values(64 * 128 * size_of::<Complex64>())),
)]
#[ignore = "Measures exact allocation counts in the pinned environment"]
fn read_matches_its_snapshot<T>(
    #[case] snapshot_name: &str,
    #[case] description: &str,
    #[case] unit: &str,
    #[case] sizes: &[(u64, &str)],
    #[case] values: T,
) where
    T: DeserializeOwned + PartialEq + Serialize,
{
    let region = format!("snapshot_{snapshot_name}");
    let Roundtrip { read, .. } = measure_roundtrip(&region, &Variable { values }, |root| {
        hdf5_pure_mat::to_bytes(root).unwrap()
    });

    let report = read.snapshot_report(
        &format!("Read {description} from a `.mat` file in memory"),
        &[(unit, sizes)],
    );
    insta::with_settings!({snapshot_path => "baselines"}, {
        insta::assert_snapshot!(snapshot_name, report);
    });
}

#[derive(Clone, Copy, Debug)]
enum Emitter {
    Default,
    WithOptions,
}

impl Emitter {
    fn to_bytes<T: Serialize>(self, root: &T) -> Vec<u8> {
        match self {
            Self::Default => hdf5_pure_mat::to_bytes(root),
            Self::WithOptions => hdf5_pure_mat::to_bytes_with_options(root, &Options::default()),
        }
        .unwrap()
    }
}

#[derive(Deserialize, PartialEq, Serialize)]
struct Variable<T> {
    values: T,
}

#[derive(Deserialize, PartialEq, Serialize)]
struct Channel {
    label: String,
    rate: f64,
    samples: Vec<f64>,
}

impl Channel {
    fn numbered(index: u32) -> Self {
        Self {
            label: format!("channel {index}"),
            rate: f64::from(index),
            samples: vec![1.0, 2.0, 3.0],
        }
    }
}

fn named_fields<T>(count: u32, value: impl Fn(u32) -> T) -> BTreeMap<String, T> {
    (0..count)
        .map(|index| (format!("field_{index:04}"), value(index)))
        .collect()
}

fn complex_values(bytes: usize) -> Vec<Complex64> {
    values::noisy_sine_f64(bytes / size_of::<Complex64>())
        .into_iter()
        .map(|real| Complex64::new(real, -real))
        .collect()
}

struct Roundtrip {
    write: Measured,
    read: Measured,
}

fn measure_roundtrip<T>(region: &str, root: &T, to_bytes: impl FnOnce(&T) -> Vec<u8>) -> Roundtrip
where
    T: DeserializeOwned + PartialEq + Serialize,
{
    let (file, write) = allocation::measure(&format!("{region}_write"), || to_bytes(root));
    let (decoded, read) = allocation::measure(&format!("{region}_read"), || {
        hdf5_pure_mat::from_bytes::<T>(&file).unwrap()
    });
    assert!(decoded == *root, "{region}: the values differ");
    Roundtrip { write, read }
}

/// Limits on the allocated bytes, as multiples of the size of the array.
#[derive(Clone, Copy)]
struct Copies {
    peak: usize,
    total: usize,
}

impl Copies {
    /// Allows a decoded vector to grow past the 1 MiB that `serde` reserves for it.
    fn with_output_growth(self) -> Self {
        Self {
            total: self.total + 1,
            ..self
        }
    }

    fn assert_bounds(self, measured: Measured, bytes: usize) {
        assert_peak(measured, bytes, self.peak * bytes + METADATA);
        let bound = u64::try_from(self.total * bytes + METADATA).unwrap();
        assert!(measured.bytes <= bound, "{measured}");
    }
}

/// Limits on the whole allocations and the bytes that each added item costs.
struct PerItem {
    blocks: u64,
    bytes: u64,
}

impl PerItem {
    fn assert_bounds(&self, few: Measured, many: Measured) {
        let added_items = u64::from(MANY_ITEMS - FEW_ITEMS);
        assert!(few.blocks > u64::from(FEW_ITEMS), "{few}");
        assert!(
            many.blocks < few.blocks + (self.blocks + 1) * added_items,
            "{few}; {many}"
        );
        assert!(
            many.bytes <= few.bytes + self.bytes * added_items,
            "{few}; {many}"
        );
    }
}

fn assert_peak(measured: Measured, floor: usize, bound: usize) {
    let floor = u64::try_from(floor).unwrap();
    assert!(measured.peak_bytes >= floor, "{measured}");
    let bound = u64::try_from(bound).unwrap();
    assert!(measured.peak_bytes <= bound, "{measured}");
}

fn assert_added_blocks(small: Measured, large: Measured, expected: usize) {
    let bound = small.blocks + u64::try_from(expected + GROWTH_BLOCKS).unwrap();
    assert!(large.blocks <= bound, "{small}; {large}");
}

const SMALL: usize = 128 * 1024;
const LARGE: usize = 4 * 1024 * 1024;
const METADATA: usize = 32 * 1024;
const GROWTH_BLOCKS: usize = 8;
const FEW_ITEMS: u32 = 64;
const MANY_ITEMS: u32 = 1024;
