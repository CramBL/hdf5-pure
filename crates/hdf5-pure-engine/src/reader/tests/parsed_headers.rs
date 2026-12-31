use ::test_util;
use hdf5_pure_core::PhysicalAddress;
use rstest::rstest;
use test_util::temp;

use super::super::*;
use crate::FileBuilder;

#[rstest]
#[case::source(true)]
#[case::address(false)]
fn parsed_headers_reject_a_different_source_or_address(#[case] other_source: bool) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data::<i32>(&[7]);
    let bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let other = File::from_bytes(bytes).unwrap();
    let address = PhysicalAddress::new(file.dataset("values").unwrap().header_address().unwrap());
    let (_, _, parsed) = file.hard_links_at(address).unwrap();
    let (recipient, address) = if other_source {
        (&other, address)
    } else {
        (
            &file,
            PhysicalAddress::new(file.root().header_address().unwrap()),
        )
    };
    let err = recipient
        .dataset_at(
            address,
            ObjectPathBuf::parse("values").unwrap(),
            Some(parsed),
        )
        .unwrap_err();
    let Error::Format(FormatError::Internal(reason)) = err else {
        panic!("expected Internal, got {err:?}");
    };
    assert_eq!(
        reason,
        "a parsed object header belongs to another source or address"
    );
}

#[test]
fn parsed_headers_read_metadata_again_after_an_in_place_change() {
    let path = temp::temp_path("source.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data::<i32>(&[])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    let address = PhysicalAddress::new(dataset.header_address().unwrap());
    let (_, _, parsed) = file.hard_links_at(address).unwrap();
    assert_eq!(dataset.shape().unwrap(), [0]);
    dataset.append(&[17_i32, 29]).unwrap();
    let fresh = file
        .dataset_at(
            address,
            ObjectPathBuf::parse("values").unwrap(),
            Some(parsed),
        )
        .unwrap();
    assert_eq!(fresh.shape().unwrap(), [2]);
    assert_eq!(fresh.read::<i32>().unwrap(), [17, 29]);
    drop(fresh);
    drop(dataset);
    file.close().unwrap();
}
