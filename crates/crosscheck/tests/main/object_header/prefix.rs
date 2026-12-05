#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::{BaseAddress, PhysicalAddress};
use hdf5_pure_format::__private::{
    AccessMode, FormatWidths, MessageFilter, ParsedObjectHeaderPrefix,
};
use rstest::rstest;
use test_util::object_header::v1;
use test_util::object_header::v2::{self, HeaderFlags};
use test_util::widths::Widths;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::file;

#[test]
fn a_native_version_1_prefix_ends_where_its_first_record_starts() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prefix.h5");
    let native = file::libhdf5_create_earliest(&path);
    native.create_group("g").unwrap();
    native.close().unwrap();
    let native = file::libhdf5_open(&path);
    let address = c_object::header_address(&native, "g");
    native.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let at = usize::try_from(address).unwrap();
    let root = &v1::chunks(&bytes, at, Widths::EIGHT)[0];

    let mut observed = Vec::new();
    hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
        bytes.as_slice(),
        AccessMode::ReadOnly,
        PhysicalAddress::new(address),
        FormatWidths::from_sizes(8, 8).unwrap(),
        BaseAddress::ZERO,
        MessageFilter::All,
        &mut |chunk| observed.push((chunk.allocation(), chunk.records().range())),
    )
    .unwrap();

    let (allocation, records) = observed[0];
    assert_eq!(allocation.start().get(), address);
    assert_eq!(
        allocation.end().get(),
        u64::try_from(root.range.end).unwrap()
    );
    assert_eq!(
        records.start().get(),
        u64::try_from(root.range.start).unwrap()
    );
    assert_eq!(records.end(), allocation.end());
}

#[rstest]
#[case::neither(false, DEFAULT_PHASE_CHANGE)]
#[case::times(true, DEFAULT_PHASE_CHANGE)]
#[case::phase_change(false, (32, 24))]
#[case::times_and_phase_change(true, (32, 24))]
fn a_native_version_2_prefix_ends_where_its_first_record_starts(
    #[case] track_times: bool,
    #[case] phase_change: (u32, u32),
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("prefix.h5");
    let native = file::libhdf5_create_v18(&path);
    native
        .create_group_builder()
        .with_gcpl(|properties| {
            properties
                .obj_track_times(track_times)
                .attr_phase_change(phase_change.0, phase_change.1)
        })
        .create("g")
        .unwrap();
    native.close().unwrap();
    let native = file::libhdf5_open(&path);
    let address = c_object::header_address(&native, "g");
    native.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let at = usize::try_from(address).unwrap();
    let flags = HeaderFlags(bytes[at + v2::SIGNATURE.len() + 1]);
    assert_eq!(flags.stores_times(), track_times);
    assert_eq!(
        flags.stores_attribute_phase_change(),
        phase_change != DEFAULT_PHASE_CHANGE
    );
    let first_record = v2::first_record_at(&bytes, at);

    let parsed = ParsedObjectHeaderPrefix::parse_prefix(&bytes[at..]).unwrap();

    assert_eq!(at + parsed.consumed(), first_record);
    let mut observed = Vec::new();
    hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
        bytes.as_slice(),
        AccessMode::ReadOnly,
        PhysicalAddress::new(address),
        FormatWidths::from_sizes(8, 8).unwrap(),
        BaseAddress::ZERO,
        MessageFilter::All,
        &mut |chunk| observed.push(chunk.records().range().start().get()),
    )
    .unwrap();
    assert_eq!(observed[0], u64::try_from(first_record).unwrap());
}

// `H5O_apply_ohdr` in `H5Oint.c`, HDF5 2.2.0, stores the phase change values only where they
// differ from `H5O_CRT_ATTR_MAX_COMPACT_DEF` and `H5O_CRT_ATTR_MIN_DENSE_DEF` (`H5Opkg.h`).
const DEFAULT_PHASE_CHANGE: (u32, u32) = (8, 6);
