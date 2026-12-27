#![cfg(feature = "__libhdf5-1.10")]

use std::path::Path;

use hdf5_pure::{AttrValue, File};
use hdf5_pure_format::__private::{
    AccessMode, BodyOrigin, FormatWidths, MessageFlags, ObjectHeaderVersion,
};
use hdf5_pure_format::MessageType;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::{SharedMessageIndex, SharedMessageType};
use rstest::rstest;
use test_util::dataspace;
use test_util::sohm;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::session;

#[rstest]
#[case::version_1(
    LibraryVersion::Earliest,
    ObjectHeaderVersion::One,
    original_version_1()
)]
#[case::version_2(LibraryVersion::V18, ObjectHeaderVersion::Two, original_version_2())]
fn libhdf5_keeps_the_allocation_of_a_dataspace_record_that_becomes_shared(
    #[case] low: LibraryVersion,
    #[case] version: ObjectHeaderVersion,
    #[case] original: Vec<u8>,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("shared.h5");
    let address = write_dataspace_shared_on_resize(&path, low);

    let (flags, origin, body) = dataspace_record(&path, address);
    assert_eq!(flags, MessageFlags::SHARED);
    assert_eq!(origin, BodyOrigin::ObjectHeaderRecord { version });
    let reference_len = sohm::heap_reference([0; sohm::HEAP_ID_LEN]).len();
    let (reference, tail) = body.split_at(reference_len);
    let heap_id = reference[reference_len - sohm::HEAP_ID_LEN..]
        .try_into()
        .unwrap();
    assert_eq!(reference, sohm::heap_reference(heap_id));
    // libhdf5 encodes the reference over the original description and leaves its later bytes.
    assert_eq!(body.len(), original.len());
    assert_eq!(tail, &original[reference_len..]);

    let pure = File::open(&path).unwrap();
    assert_eq!(pure.dataset("a").unwrap().shape().unwrap(), [20, 20]);
}

#[test]
fn an_attribute_edit_preserves_the_record_tail_for_libhdf5() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("shared.h5");
    let address = write_dataspace_shared_on_resize(&path, LibraryVersion::V18);
    let before = dataspace_record(&path, address);

    {
        let session = session::open_rw(&path).unwrap();
        session
            .dataset("a")
            .unwrap()
            .set_attr("units", AttrValue::I32(7))
            .unwrap();
        session.commit().unwrap();
    }

    let native = libhdf5::File::open(&path).unwrap();
    let after_address = c_object::header_address(&native, "a");
    let dataset = native.dataset("a").unwrap();
    assert_eq!(dataset.shape(), [20, 20]);
    assert_eq!(dataset.space().unwrap().maxdims(), [None, None]);
    assert_eq!(
        dataset.attr("units").unwrap().read_scalar::<i32>().unwrap(),
        7
    );
    drop(dataset);
    native.close().unwrap();
    assert_eq!(after_address, address);
    assert_eq!(dataspace_record(&path, after_address), before);
}

// libhdf5 rewrites the dataspace of "a" as a shared heap reference once it takes the shape of "b".
fn write_dataspace_shared_on_resize(path: &Path, low: LibraryVersion) -> u64 {
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_bounds(low, LibraryVersion::latest()))
        .with_fcpl(|properties| {
            properties.shared_mesg_indexes(&[SharedMessageIndex {
                message_types: SharedMessageType::SIMPLE_DATASPACE,
                min_message_size: 1,
            }])
        })
        .create(path)
        .unwrap();
    let resized = file
        .new_dataset::<i32>()
        .chunk([5, 5])
        .shape([10.., 10..])
        .create("a")
        .unwrap();
    let sharing = file
        .new_dataset::<i32>()
        .chunk([5, 5])
        .shape([20.., 20..])
        .create("b")
        .unwrap();
    resized.resize([20, 20]).unwrap();
    drop(sharing);
    drop(resized);
    let address = c_object::header_address(&file, "a");
    file.close().unwrap();
    address
}

fn dataspace_record(path: &Path, address: u64) -> (MessageFlags, BodyOrigin, Vec<u8>) {
    let image = std::fs::read(path).unwrap();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &image,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        FormatWidths::EIGHT,
    )
    .unwrap();
    let (message, body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::DATASPACE)
        .unwrap();
    (message.flags, body.origin(), body.bytes().to_vec())
}

fn original_version_1() -> Vec<u8> {
    dataspace::v1(
        2,
        dataspace::Flags::MAX_DIMS,
        &[10, 10],
        Some(&[u64::MAX, u64::MAX]),
    )
}

fn original_version_2() -> Vec<u8> {
    dataspace::v2(
        2,
        dataspace::Flags::MAX_DIMS,
        dataspace::Kind::SIMPLE,
        &[10, 10],
        Some(&[u64::MAX, u64::MAX]),
    )
}
