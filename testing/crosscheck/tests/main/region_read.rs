#![cfg(feature = "libhdf5")]

use std::path::Path;

use hdf5_pure::Hyperslab;
use libhdf5::dataset::Layout;
use ndarray::IxDyn;
use rstest::rstest;
use test_util_hdf5::native::file;
use test_util_hdf5::native::region::{self, StringKind};
use test_util_hdf5::reader::ReadBackend;

#[rstest]
#[case::matrix_i8_compact_buffered(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<i8>, Layout::Compact, ReadBackend::Buffered)]
#[case::matrix_u16_compact_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<u16>, Layout::Compact, ReadBackend::Streaming)]
#[case::volume_f32_compact_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<f32>, Layout::Compact, ReadBackend::Buffered)]
#[case::volume_i64_compact_streaming(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<i64>, Layout::Compact, ReadBackend::Streaming)]
#[case::matrix_i16_contiguous_buffered(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<i16>, Layout::Contiguous, ReadBackend::Buffered)]
#[case::matrix_u8_contiguous_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<u8>, Layout::Contiguous, ReadBackend::Streaming)]
#[case::volume_u32_contiguous_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<u32>, Layout::Contiguous, ReadBackend::Buffered)]
#[case::volume_f64_contiguous_streaming(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<f64>, Layout::Contiguous, ReadBackend::Streaming)]
#[case::matrix_i32_chunked_buffered(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<i32>, Layout::Chunked, ReadBackend::Buffered)]
#[case::matrix_u64_chunked_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<u64>, Layout::Chunked, ReadBackend::Streaming)]
#[case::volume_i8_chunked_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<i8>, Layout::Chunked, ReadBackend::Buffered)]
#[case::volume_u16_chunked_streaming(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<u16>, Layout::Chunked, ReadBackend::Streaming)]
#[case::matrix_f32_chunked_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], region::write_numeric::<f32>, Layout::Chunked, ReadBackend::Streaming)]
#[case::volume_f64_chunked_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], region::write_numeric::<f64>, Layout::Chunked, ReadBackend::Buffered)]
fn numeric_regions_match_reference_selections(
    #[case] shape: &[usize],
    #[case] start: &[usize],
    #[case] count: &[usize],
    #[case] expected: &[u8],
    #[case] create: fn(&Path, Layout, &[usize]),
    #[case] layout: Layout,
    #[case] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("regions.h5");
    create(&path, layout, shape);
    let reference_dataset = libhdf5::File::open(&path).unwrap().dataset("data").unwrap();
    let expected_bytes = region::numeric_bytes(&reference_dataset.dtype().unwrap(), expected);
    let reference = reference_dataset
        .read_slice::<f64, _, IxDyn>(region::selection(start, count))
        .unwrap()
        .into_raw_vec_and_offset()
        .0;
    let expected: Vec<_> = expected.iter().map(|&value| f64::from(value)).collect();
    assert_eq!(reference, expected);
    let dataset = backend.open(&path).unwrap().dataset("data").unwrap();
    let start: Vec<_> = start.iter().map(|&coordinate| coordinate as u64).collect();
    let count: Vec<_> = count.iter().map(|&length| length as u64).collect();
    let hyperslab = Hyperslab::starting_at(&start).with_count(&count);
    assert_eq!(dataset.read_raw_region(hyperslab).unwrap(), expected_bytes);
    assert_eq!(dataset.read_region::<f64>(hyperslab).unwrap(), expected);
    let row_end = start[0] + count[0];
    let reference_rows = reference_dataset
        .read_slice::<f64, _, IxDyn>(region::selection(
            &[start[0] as usize, 0, 0][..shape.len()],
            &[count[0] as usize, shape[1], *shape.get(2).unwrap_or(&1)][..shape.len()],
        ))
        .unwrap()
        .into_raw_vec_and_offset()
        .0;
    assert_eq!(
        dataset.read_rows::<f64>(start[0]..row_end).unwrap(),
        reference_rows
    );
}

#[rstest]
#[case::matrix_fixed_ascii_compact_buffered(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], StringKind::FixedAscii, Layout::Compact, ReadBackend::Buffered)]
#[case::volume_fixed_ascii_contiguous_streaming(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], StringKind::FixedAscii, Layout::Contiguous, ReadBackend::Streaming)]
#[case::matrix_fixed_ascii_chunked_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], StringKind::FixedAscii, Layout::Chunked, ReadBackend::Streaming)]
#[case::volume_fixed_unicode_compact_streaming(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], StringKind::FixedUnicode, Layout::Compact, ReadBackend::Streaming)]
#[case::matrix_fixed_unicode_contiguous_buffered(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], StringKind::FixedUnicode, Layout::Contiguous, ReadBackend::Buffered)]
#[case::volume_fixed_unicode_chunked_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], StringKind::FixedUnicode, Layout::Chunked, ReadBackend::Buffered)]
#[case::matrix_variable_ascii_compact_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], StringKind::VariableAscii, Layout::Compact, ReadBackend::Streaming)]
#[case::volume_variable_ascii_contiguous_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], StringKind::VariableAscii, Layout::Contiguous, ReadBackend::Buffered)]
#[case::matrix_variable_ascii_chunked_buffered(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], StringKind::VariableAscii, Layout::Chunked, ReadBackend::Buffered)]
#[case::volume_variable_unicode_compact_buffered(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], StringKind::VariableUnicode, Layout::Compact, ReadBackend::Buffered)]
#[case::matrix_variable_unicode_contiguous_streaming(&[4, 5], &[1, 1], &[2, 3], &[6, 7, 8, 11, 12, 13], StringKind::VariableUnicode, Layout::Contiguous, ReadBackend::Streaming)]
#[case::volume_variable_unicode_chunked_streaming(&[4, 5, 6], &[1, 1, 2], &[2, 3, 3], &[38, 39, 40, 44, 45, 46, 50, 51, 52, 68, 69, 70, 74, 75, 76, 80, 81, 82], StringKind::VariableUnicode, Layout::Chunked, ReadBackend::Streaming)]
fn string_regions_match_reference_selections(
    #[case] shape: &[usize],
    #[case] start: &[usize],
    #[case] count: &[usize],
    #[case] expected: &[u8],
    #[case] kind: StringKind,
    #[case] layout: Layout,
    #[case] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    let reference = kind.generate(&path, layout, shape, start, count);
    let expected: Vec<_> = expected.iter().map(|&index| kind.label(index)).collect();
    assert_eq!(reference, expected);
    let start: Vec<_> = start.iter().map(|&coordinate| coordinate as u64).collect();
    let count: Vec<_> = count.iter().map(|&length| length as u64).collect();
    let hyperslab = Hyperslab::starting_at(&start).with_count(&count);
    let dataset = backend.open(&path).unwrap().dataset("data").unwrap();
    assert_eq!(dataset.read_string_region(hyperslab).unwrap(), expected);
    assert_eq!(dataset.read_string_region(hyperslab).unwrap(), expected);
}

#[rstest]
fn regions_read_fill_and_allocated_intersections(
    #[values(Layout::Contiguous, Layout::Chunked)] layout: Layout,
    #[values(false, true)] allocated: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fill.h5");
    {
        let reference = file::libhdf5_create_v18(&path);
        let builder = reference.new_dataset::<i32>().fill_value(17);
        let builder = if layout == Layout::Chunked {
            builder.chunk([2, 3, 4]).deflate(4)
        } else {
            builder.layout(layout)
        };
        let dataset = builder.shape([4, 5, 6]).create("data").unwrap();
        assert_eq!(dataset.storage_size(), 0);
        if allocated {
            dataset
                .write_slice(
                    &ndarray::Array3::from_elem((2, 3, 4), 23),
                    region::selection(&[0, 0, 0], &[2, 3, 4]),
                )
                .unwrap();
        }
    }
    let expected = if allocated {
        vec![
            23, 23, 17, 23, 23, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
        ]
    } else {
        vec![17; 18]
    };
    let reference = libhdf5::File::open(&path)
        .unwrap()
        .dataset("data")
        .unwrap()
        .read_slice::<i32, _, IxDyn>(region::selection(&[1, 1, 2], &[2, 3, 3]))
        .unwrap()
        .into_raw_vec_and_offset()
        .0;
    assert_eq!(reference, expected);
    let dataset = backend.open(&path).unwrap().dataset("data").unwrap();
    assert_eq!(
        dataset.read_region::<i32>((1..3, 1..=3, 2..5)).unwrap(),
        expected
    );
    assert_eq!(
        dataset.read_region::<i32>([1..3, 1..4, 2..5]).unwrap(),
        expected
    );
}

#[rstest]
#[case::line_i8_compact_buffered(&[16], &[1], &[3], &[5], &[1, 6, 11], region::write_numeric::<i8>, Layout::Compact, ReadBackend::Buffered)]
#[case::line_u16_compact_streaming(&[16], &[1], &[3], &[5], &[1, 6, 11], region::write_numeric::<u16>, Layout::Compact, ReadBackend::Streaming)]
#[case::line_i32_contiguous_buffered(&[16], &[1], &[3], &[5], &[1, 6, 11], region::write_numeric::<i32>, Layout::Contiguous, ReadBackend::Buffered)]
#[case::line_f64_contiguous_streaming(&[16], &[1], &[3], &[5], &[1, 6, 11], region::write_numeric::<f64>, Layout::Contiguous, ReadBackend::Streaming)]
#[case::line_f32_chunked_buffered(&[16], &[1], &[3], &[5], &[1, 6, 11], region::write_numeric::<f32>, Layout::Chunked, ReadBackend::Buffered)]
#[case::line_u64_chunked_streaming(&[16], &[1], &[3], &[5], &[1, 6, 11], region::write_numeric::<u64>, Layout::Chunked, ReadBackend::Streaming)]
#[case::matrix_u8_compact_buffered(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], region::write_numeric::<u8>, Layout::Compact, ReadBackend::Buffered)]
#[case::matrix_f32_compact_streaming(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], region::write_numeric::<f32>, Layout::Compact, ReadBackend::Streaming)]
#[case::matrix_i16_contiguous_buffered(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], region::write_numeric::<i16>, Layout::Contiguous, ReadBackend::Buffered)]
#[case::matrix_u32_contiguous_streaming(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], region::write_numeric::<u32>, Layout::Contiguous, ReadBackend::Streaming)]
#[case::matrix_i64_chunked_buffered(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], region::write_numeric::<i64>, Layout::Chunked, ReadBackend::Buffered)]
#[case::matrix_i8_chunked_streaming(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], region::write_numeric::<i8>, Layout::Chunked, ReadBackend::Streaming)]
#[case::volume_i64_compact_buffered(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], region::write_numeric::<i64>, Layout::Compact, ReadBackend::Buffered)]
#[case::volume_u32_compact_streaming(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], region::write_numeric::<u32>, Layout::Compact, ReadBackend::Streaming)]
#[case::volume_u8_contiguous_buffered(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], region::write_numeric::<u8>, Layout::Contiguous, ReadBackend::Buffered)]
#[case::volume_f64_contiguous_streaming(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], region::write_numeric::<f64>, Layout::Contiguous, ReadBackend::Streaming)]
#[case::volume_u16_chunked_buffered(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], region::write_numeric::<u16>, Layout::Chunked, ReadBackend::Buffered)]
#[case::volume_f32_chunked_streaming(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], region::write_numeric::<f32>, Layout::Chunked, ReadBackend::Streaming)]
fn strided_numeric_regions_match_reference_selections(
    #[case] shape: &[usize],
    #[case] start: &[usize],
    #[case] count: &[usize],
    #[case] stride: &[usize],
    #[case] expected: &[u8],
    #[case] create: fn(&Path, Layout, &[usize]),
    #[case] layout: Layout,
    #[case] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strided_regions.h5");
    create(&path, layout, shape);
    let reference_file = libhdf5::File::open(&path).unwrap();
    let reference_dataset = reference_file.dataset("data").unwrap();
    let expected_bytes = region::numeric_bytes(&reference_dataset.dtype().unwrap(), expected);
    let reference = reference_dataset
        .read_slice::<f64, _, IxDyn>(region::strided_selection(start, count, stride))
        .unwrap()
        .into_raw_vec_and_offset()
        .0;
    let expected: Vec<_> = expected.iter().map(|&value| f64::from(value)).collect();
    assert_eq!(reference, expected);
    drop(reference_dataset);
    drop(reference_file);

    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    let start_u64: Vec<_> = start.iter().map(|&coordinate| coordinate as u64).collect();
    let count_u64: Vec<_> = count.iter().map(|&length| length as u64).collect();
    let stride_u64: Vec<_> = stride.iter().map(|&step| step as u64).collect();
    let count_slab = Hyperslab::starting_at(&start_u64)
        .with_count(&count_u64)
        .with_stride(&stride_u64);
    let ranges: Vec<_> = start_u64
        .iter()
        .zip(&count_u64)
        .zip(&stride_u64)
        .map(|((&s, &c), &st)| s..s + (c - 1) * st + 1)
        .collect();
    let range_slab = Hyperslab::from(ranges.as_slice()).with_stride(&stride_u64);
    assert_eq!(dataset.read_raw_region(count_slab).unwrap(), expected_bytes);
    assert_eq!(dataset.read_region::<f64>(count_slab).unwrap(), expected);
    assert_eq!(dataset.read_region::<f64>(range_slab).unwrap(), expected);
    drop(dataset);
    drop(file);
}

#[rstest]
#[case::matrix_fixed_ascii_compact_buffered(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], StringKind::FixedAscii, Layout::Compact, ReadBackend::Buffered)]
#[case::volume_fixed_ascii_contiguous_streaming(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], StringKind::FixedAscii, Layout::Contiguous, ReadBackend::Streaming)]
#[case::matrix_fixed_ascii_chunked_streaming(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], StringKind::FixedAscii, Layout::Chunked, ReadBackend::Streaming)]
#[case::volume_fixed_unicode_compact_streaming(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], StringKind::FixedUnicode, Layout::Compact, ReadBackend::Streaming)]
#[case::matrix_fixed_unicode_contiguous_buffered(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], StringKind::FixedUnicode, Layout::Contiguous, ReadBackend::Buffered)]
#[case::volume_fixed_unicode_chunked_buffered(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], StringKind::FixedUnicode, Layout::Chunked, ReadBackend::Buffered)]
#[case::matrix_variable_ascii_compact_streaming(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], StringKind::VariableAscii, Layout::Compact, ReadBackend::Streaming)]
#[case::volume_variable_ascii_contiguous_buffered(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], StringKind::VariableAscii, Layout::Contiguous, ReadBackend::Buffered)]
#[case::matrix_variable_ascii_chunked_buffered(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], StringKind::VariableAscii, Layout::Chunked, ReadBackend::Buffered)]
#[case::volume_variable_unicode_compact_buffered(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], StringKind::VariableUnicode, Layout::Compact, ReadBackend::Buffered)]
#[case::matrix_variable_unicode_contiguous_streaming(&[6, 7], &[1, 1], &[3, 3], &[2, 2], &[8, 10, 12, 22, 24, 26, 36, 38, 40], StringKind::VariableUnicode, Layout::Contiguous, ReadBackend::Streaming)]
#[case::volume_variable_unicode_chunked_streaming(&[5, 5, 5], &[0, 1, 1], &[3, 2, 2], &[2, 3, 2], &[6, 8, 21, 23, 56, 58, 71, 73, 106, 108, 121, 123], StringKind::VariableUnicode, Layout::Chunked, ReadBackend::Streaming)]
fn strided_string_regions_match_reference_selections(
    #[case] shape: &[usize],
    #[case] start: &[usize],
    #[case] count: &[usize],
    #[case] stride: &[usize],
    #[case] expected: &[u8],
    #[case] kind: StringKind,
    #[case] layout: Layout,
    #[case] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strided_strings.h5");
    let reference = kind.generate_strided(&path, layout, shape, start, count, stride);
    let expected: Vec<_> = expected.iter().map(|&index| kind.label(index)).collect();
    assert_eq!(reference, expected);

    let start_u64: Vec<_> = start.iter().map(|&coordinate| coordinate as u64).collect();
    let count_u64: Vec<_> = count.iter().map(|&length| length as u64).collect();
    let stride_u64: Vec<_> = stride.iter().map(|&step| step as u64).collect();
    let hyperslab = Hyperslab::starting_at(&start_u64)
        .with_count(&count_u64)
        .with_stride(&stride_u64);
    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.read_string_region(hyperslab).unwrap(), expected);
    drop(dataset);
    drop(file);
}

#[rstest]
fn strided_regions_read_fill_and_allocated_intersections(
    #[values(Layout::Contiguous, Layout::Chunked)] layout: Layout,
    #[values(false, true)] allocated: bool,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strided_fill.h5");
    {
        let reference = file::libhdf5_create_v18(&path);
        let builder = reference.new_dataset::<i32>().fill_value(17);
        let builder = if layout == Layout::Chunked {
            builder.chunk([2, 2, 2]).deflate(4)
        } else {
            builder.layout(layout)
        };
        let dataset = builder.shape([10, 6, 6]).create("data").unwrap();
        assert_eq!(dataset.storage_size(), 0);
        if allocated {
            dataset
                .write_slice(
                    &ndarray::Array3::from_elem((2, 4, 4), 23),
                    region::selection(&[0, 0, 0], &[2, 4, 4]),
                )
                .unwrap();
        }
    }
    let start = [0usize, 1, 0];
    let count = [3usize, 2, 3];
    let stride = [4usize, 3, 2];
    let reference_file = libhdf5::File::open(&path).unwrap();
    let reference = reference_file
        .dataset("data")
        .unwrap()
        .read_slice::<i32, _, IxDyn>(region::strided_selection(&start, &count, &stride))
        .unwrap()
        .into_raw_vec_and_offset()
        .0;
    drop(reference_file);

    let file = backend.open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    let hyperslab = Hyperslab::starting_at(&[0, 1, 0])
        .with_count(&[3, 2, 3])
        .with_stride(&[4, 3, 2]);
    assert_eq!(dataset.read_region::<i32>(hyperslab).unwrap(), reference);
    drop(dataset);
    drop(file);
}
