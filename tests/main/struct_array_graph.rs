//! HDF5 object-graph checks for independent MATLAB struct-array images across every read backend.

use rstest::rstest;
use test_util::mat_struct_array;
use test_util_hdf5::reader::ReadBackend;

#[rstest]
#[case::buffered(ReadBackend::Buffered)]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn complete_struct_array_graph(#[case] backend: ReadBackend) {
    let bytes = mat_struct_array::struct_array();
    let file = backend.open_image(bytes.clone()).unwrap();
    test_util_hdf5::mat_struct_array::assert_contents(&file, &bytes);
    file.close().unwrap();
}

#[rstest]
#[case::buffered(ReadBackend::Buffered)]
#[case::bytes(ReadBackend::Bytes)]
#[case::source(ReadBackend::Source)]
#[case::streaming(ReadBackend::Streaming)]
fn complete_mismatched_struct_array_graph(#[case] backend: ReadBackend) {
    let bytes = mat_struct_array::mismatched_struct_array();
    let file = backend.open_image(bytes.clone()).unwrap();
    test_util_hdf5::mat_struct_array::assert_mismatched_contents(&file, &bytes);
    file.close().unwrap();
}
