#![cfg(feature = "__libhdf5-1.10")]

use std::fs;

use hdf5_pure::{Error, File, FileBuilder};
use hdf5_pure_core::{MessageType, RelativeAddress};
use hdf5_pure_format::__private::{
    AccessMode, DecodePrefix as _, FormatWidths, MessageFlags, ObjectHeader, SharedLocation,
    SharedMessageRef,
};
use hdf5_pure_format::{LengthWidth, OffsetWidth};
use libhdf5::file::LibraryVersion;
use libhdf5::plist::GroupCreate;
use libhdf5::plist::dataset_create::Layout as NativeLayout;
use libhdf5::plist::file_create::{SharedMessageIndex, SharedMessageType, Sizeof, SizeofInfo};
use rstest::rstest;
use test_util_hdf5::__private::c_object;
use test_util_hdf5::session;

#[rstest]
#[case::delete_originals_first(true)]
#[case::delete_copy_first(false)]
fn copy_chunked_dataset_with_shared_heap_dataspace_preserves_values_and_refcounts(
    #[case] delete_originals_first: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared_chunked_dataspace.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .with_fcpl(|p| {
                p.shared_mesg_indexes(&[SharedMessageIndex {
                    message_types: SharedMessageType::SIMPLE_DATASPACE,
                    min_message_size: 1,
                }])
            })
            .create(&path)
            .unwrap();
        let ds_a = file
            .new_dataset::<i32>()
            .shape((4..,))
            .chunk([2])
            .create("a")
            .unwrap();
        ds_a.write(&[1, 2, 3, 4]).unwrap();
        let ds_b = file
            .new_dataset::<i32>()
            .shape((4..,))
            .chunk([2])
            .create("b")
            .unwrap();
        ds_b.write(&[10, 20, 30, 40]).unwrap();
        let b_addr = c_object::header_address(&file, "b");
        drop(ds_a);
        drop(ds_b);
        file.close().unwrap();

        let image = fs::read(&path).unwrap();
        let b_header = parse_header(&image, b_addr, FormatWidths::EIGHT);
        assert!(matches!(
            shared_location(&b_header, MessageType::DATASPACE, FormatWidths::EIGHT),
            SharedLocation::SohmHeap(_)
        ));
    }

    {
        let file = session::open_rw(&path).unwrap();
        file.copy("b", "c").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    let c_addr = {
        let native = libhdf5::File::open(&path).unwrap();
        let c_addr = c_object::header_address(&native, "c");
        assert_eq!(
            native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
            [1, 2, 3, 4]
        );
        assert_eq!(
            native.dataset("b").unwrap().read_raw::<i32>().unwrap(),
            [10, 20, 30, 40]
        );
        let c = native.dataset("c").unwrap();
        assert_eq!(c.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
        assert_eq!(c.shape(), [4]);
        assert_eq!(c.chunk(), Some(vec![2]));
        assert!(c.is_resizable());
        drop(c);
        native.close().unwrap();
        c_addr
    };

    let image = fs::read(&path).unwrap();
    let c_header = parse_header(&image, c_addr, FormatWidths::EIGHT);
    let c_dataspace = c_header
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATASPACE)
        .unwrap();
    assert!(!c_dataspace.flags.is_shared());
    assert_eq!(
        c_dataspace.flags.difference(MessageFlags::SHAREABLE),
        c_dataspace.flags
    );

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        if delete_originals_first {
            native.unlink("b").unwrap();
            assert_eq!(
                native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
                [1, 2, 3, 4]
            );
            assert_eq!(
                native.dataset("c").unwrap().read_raw::<i32>().unwrap(),
                [10, 20, 30, 40]
            );
            native.unlink("a").unwrap();
            let c = native.dataset("c").unwrap();
            assert_eq!(c.read_raw::<i32>().unwrap(), [10, 20, 30, 40]);
            c.resize([6]).unwrap();
            c.write(&[10, 20, 30, 40, 50, 60]).unwrap();
            assert_eq!(c.read_raw::<i32>().unwrap(), [10, 20, 30, 40, 50, 60]);
            drop(c);
            native.unlink("c").unwrap();
        } else {
            native.unlink("c").unwrap();
            assert_eq!(
                native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
                [1, 2, 3, 4]
            );
            assert_eq!(
                native.dataset("b").unwrap().read_raw::<i32>().unwrap(),
                [10, 20, 30, 40]
            );
            native.unlink("b").unwrap();
            assert_eq!(
                native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
                [1, 2, 3, 4]
            );
            native.unlink("a").unwrap();
        }
        native.close().unwrap();
    }
    dir.close().unwrap();
}

#[test]
fn copy_chunked_dataset_with_committed_datatype_increments_reference_count() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_committed_datatype.h5");
    let committed_addr = {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .create(&path)
            .unwrap();
        let dtype = libhdf5::Datatype::from_type::<i32>().unwrap();
        file.commit_datatype("integer_type", &dtype).unwrap();
        let ds = file
            .new_dataset_builder()
            .empty_as(&dtype)
            .shape([6])
            .chunk([3])
            .deflate(1)
            .create("chunked")
            .unwrap();
        ds.write(&[11, 22, 33, 44, 55, 66]).unwrap();
        let committed_addr = c_object::header_address(&file, "integer_type");
        let ds_addr = c_object::header_address(&file, "chunked");
        drop(ds);
        drop(dtype);
        file.close().unwrap();

        let image = fs::read(&path).unwrap();
        let header = parse_header(&image, ds_addr, FormatWidths::EIGHT);
        assert_eq!(
            shared_location(&header, MessageType::DATATYPE, FormatWidths::EIGHT),
            SharedLocation::ObjectHeader(RelativeAddress::new(committed_addr))
        );
        committed_addr
    };

    {
        let file = session::open_rw(&path).unwrap();
        file.copy("chunked", "copied").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    let copied_addr = {
        let native = libhdf5::File::open(&path).unwrap();
        let copied_addr = c_object::header_address(&native, "copied");
        let orig = native.dataset("chunked").unwrap();
        let copy = native.dataset("copied").unwrap();
        assert!(orig.dtype().unwrap().is_committed());
        assert!(copy.dtype().unwrap().is_committed());
        assert_eq!(orig.read_raw::<i32>().unwrap(), [11, 22, 33, 44, 55, 66]);
        assert_eq!(copy.read_raw::<i32>().unwrap(), [11, 22, 33, 44, 55, 66]);
        assert_eq!(copy.chunk(), Some(vec![3]));
        drop(orig);
        drop(copy);
        native.close().unwrap();
        copied_addr
    };

    let image = fs::read(&path).unwrap();
    let copied_header = parse_header(&image, copied_addr, FormatWidths::EIGHT);
    assert_eq!(
        shared_location(&copied_header, MessageType::DATATYPE, FormatWidths::EIGHT),
        SharedLocation::ObjectHeader(RelativeAddress::new(committed_addr))
    );

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        native.unlink("integer_type").unwrap();
        native.unlink("chunked").unwrap();
        let copy = native.dataset("copied").unwrap();
        assert!(copy.dtype().unwrap().is_committed());
        assert_eq!(copy.read_raw::<i32>().unwrap(), [11, 22, 33, 44, 55, 66]);
        drop(copy);
        native.unlink("copied").unwrap();
        native.close().unwrap();
    }
    dir.close().unwrap();
}

#[rstest]
#[case::list_index(50, 40)]
#[case::btree_index(2, 1)]
fn copy_datasets_with_shared_heap_and_shareable_messages_survives_libhdf5_deletions(
    #[case] max_list: u32,
    #[case] min_btree: u32,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared_all_datasets.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .with_fcpl(|p| {
                p.shared_mesg_phase_change(max_list, min_btree)
                    .shared_mesg_indexes(&[SharedMessageIndex {
                        message_types: SharedMessageType::ALL,
                        min_message_size: 1,
                    }])
            })
            .create(&path)
            .unwrap();

        if max_list <= 2 {
            let extra = file.create_group("extra").unwrap();
            for rank in 1..=6_usize {
                extra
                    .new_dataset::<i32>()
                    .shape([rank, rank + 1])
                    .create(format!("w{rank}").as_str())
                    .unwrap();
            }
        }

        for (index, values) in [(0, [1_i32, 2, 3, 4, 5, 6]), (1, [10, 20, 30, 40, 50, 60])] {
            file.new_dataset::<i32>()
                .shape([6])
                .chunk([3])
                .deflate(1)
                .fill_value(-999_i32)
                .create(format!("ch{index}").as_str())
                .unwrap()
                .write(&values)
                .unwrap();

            file.new_dataset::<i32>()
                .shape([6])
                .fill_value(-777_i32)
                .create(format!("ct{index}").as_str())
                .unwrap()
                .write(&values)
                .unwrap();

            file.new_dataset::<i32>()
                .shape([6])
                .layout(NativeLayout::Compact)
                .fill_value(-555_i32)
                .create(format!("cp{index}").as_str())
                .unwrap()
                .write(&values)
                .unwrap();
        }

        file.new_dataset::<i64>()
            .shape([3])
            .fill_value(-111_i64)
            .create("unique")
            .unwrap()
            .write(&[100_i64, 200, 300])
            .unwrap();

        let ch1_addr = c_object::header_address(&file, "ch1");
        let unique_addr = c_object::header_address(&file, "unique");
        file.close().unwrap();

        let image = fs::read(&path).unwrap();
        let ch1_header = parse_header(&image, ch1_addr, FormatWidths::EIGHT);
        for msg_type in [
            MessageType::DATATYPE,
            MessageType::DATASPACE,
            MessageType::FILL_VALUE,
            MessageType::FILTER_PIPELINE,
        ] {
            assert!(
                matches!(
                    shared_location(&ch1_header, msg_type, FormatWidths::EIGHT),
                    SharedLocation::SohmHeap(_)
                ),
                "expected {msg_type:?} to be stored in the shared-message heap"
            );
        }
        let unique_header = parse_header(&image, unique_addr, FormatWidths::EIGHT);
        let unique_dataspace = unique_header
            .messages
            .iter()
            .find(|m| m.msg_type == MessageType::DATASPACE)
            .unwrap();
        assert!(!unique_dataspace.flags.is_shared());
        assert_ne!(
            unique_dataspace.flags.difference(MessageFlags::SHAREABLE),
            unique_dataspace.flags
        );
    }

    {
        let file = session::open_rw(&path).unwrap();
        file.copy("ch1", "ch_copy").unwrap();
        file.copy("ct1", "ct_copy").unwrap();
        file.copy("cp1", "cp_copy").unwrap();
        file.copy("unique", "unique_copy").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        for name in ["ch1", "ch_copy", "ct1", "ct_copy", "cp1", "cp_copy"] {
            assert_eq!(
                native.dataset(name).unwrap().read_raw::<i32>().unwrap(),
                [10, 20, 30, 40, 50, 60],
                "{name}"
            );
        }
        assert_eq!(native.dataset("ch_copy").unwrap().chunk(), Some(vec![3]));
        assert_eq!(
            native
                .dataset("unique_copy")
                .unwrap()
                .read_raw::<i64>()
                .unwrap(),
            [100, 200, 300]
        );

        native.unlink("unique_copy").unwrap();
        assert_eq!(
            native.dataset("unique").unwrap().read_raw::<i64>().unwrap(),
            [100, 200, 300]
        );
        native.unlink("unique").unwrap();

        for name in ["ch1", "ch0", "ct1", "ct0", "cp1", "cp0"] {
            native.unlink(name).unwrap();
        }
        for (name, expected_fill) in [
            ("ch_copy", -999_i32),
            ("ct_copy", -777_i32),
            ("cp_copy", -555_i32),
        ] {
            let ds = native.dataset(name).unwrap();
            assert_eq!(ds.read_raw::<i32>().unwrap(), [10, 20, 30, 40, 50, 60]);
            assert_eq!(
                ds.create_plist().unwrap().fill_value_as::<i32>().unwrap(),
                expected_fill
            );
        }
        native.close().unwrap();
    }
    dir.close().unwrap();
}

#[rstest]
#[case::compact_attributes(false)]
#[case::dense_attributes(true)]
fn copy_group_with_shared_attributes_and_shared_attribute_fields_survives_deletions(
    #[case] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared_attributes.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .with_fcpl(|p| {
                p.shared_mesg_indexes(&[SharedMessageIndex {
                    message_types: SharedMessageType::ALL,
                    min_message_size: 1,
                }])
            })
            .create(&path)
            .unwrap();

        let committed_i64 = libhdf5::Datatype::from_type::<i64>().unwrap();
        file.commit_datatype("committed_i64", &committed_i64)
            .unwrap();

        let gcpl = if dense {
            GroupCreate::build()
                .attr_phase_change(0, 0)
                .finish()
                .unwrap()
        } else {
            GroupCreate::build().finish().unwrap()
        };

        for index in 0..2_i64 {
            let group = file
                .create_group_builder()
                .set_gcpl(&gcpl)
                .create(format!("g{index}").as_str())
                .unwrap();
            group
                .new_attr::<i64>()
                .shape(())
                .create("shared_whole")
                .unwrap()
                .write_scalar(&-12_345_i64)
                .unwrap();
            group
                .new_attr::<i64>()
                .shape(())
                .create("shared_fields")
                .unwrap()
                .write_scalar(&(100 + index))
                .unwrap();
            group
                .new_attr_builder()
                .empty_as(&committed_i64)
                .shape(())
                .create("shared_committed")
                .unwrap()
                .write_scalar(&777_i64)
                .unwrap();
            group
                .new_attr::<i64>()
                .shape(())
                .create("café")
                .unwrap()
                .write_scalar(&(200 + index))
                .unwrap();
        }
        drop(committed_i64);
        file.close().unwrap();
    }

    {
        let file = session::open_rw(&path).unwrap();
        file.copy("g1", "g_copy").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        native.unlink("committed_i64").unwrap();
        native.unlink("g1").unwrap();
        native.unlink("g0").unwrap();

        let copied = native.group("g_copy").unwrap();
        assert_eq!(
            copied
                .attr("shared_whole")
                .unwrap()
                .read_scalar::<i64>()
                .unwrap(),
            -12_345
        );
        assert_eq!(
            copied
                .attr("shared_fields")
                .unwrap()
                .read_scalar::<i64>()
                .unwrap(),
            101
        );
        let committed_attr = copied.attr("shared_committed").unwrap();
        assert!(committed_attr.dtype().unwrap().is_committed());
        assert_eq!(committed_attr.read_scalar::<i64>().unwrap(), 777);
        assert_eq!(
            copied.attr("café").unwrap().read_scalar::<i64>().unwrap(),
            201
        );
        drop(committed_attr);
        drop(copied);
        native.unlink("g_copy").unwrap();
        native.close().unwrap();
    }
    dir.close().unwrap();
}

#[test]
fn copy_chunked_dataset_with_shared_messages_at_four_byte_offsets_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared_four_byte_offsets.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .with_fcpl(|p| {
                p.sizes(SizeofInfo {
                    sizeof_addr: Sizeof::Bytes4,
                    sizeof_size: Sizeof::Bytes8,
                })
                .shared_mesg_indexes(&[SharedMessageIndex {
                    message_types: SharedMessageType::ALL,
                    min_message_size: 1,
                }])
            })
            .create(&path)
            .unwrap();
        for (name, values) in [("a", [1_i32, 2, 3, 4]), ("b", [5, 6, 7, 8])] {
            file.new_dataset::<i32>()
                .shape([4])
                .chunk([2])
                .create(name)
                .unwrap()
                .write(&values)
                .unwrap();
        }
        let b_addr = c_object::header_address(&file, "b");
        file.close().unwrap();

        let widths = FormatWidths {
            offsets: OffsetWidth::Four,
            lengths: LengthWidth::Eight,
        };
        let image = fs::read(&path).unwrap();
        let header = parse_header(&image, b_addr, widths);
        assert!(matches!(
            shared_location(&header, MessageType::DATASPACE, widths),
            SharedLocation::SohmHeap(_)
        ));
    }

    {
        let file = session::open_rw(&path).unwrap();
        file.copy("b", "c").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }

    {
        let native = libhdf5::File::open_rw(&path).unwrap();
        native.unlink("b").unwrap();
        native.unlink("a").unwrap();
        assert_eq!(
            native.dataset("c").unwrap().read_raw::<i32>().unwrap(),
            [5, 6, 7, 8]
        );
        native.unlink("c").unwrap();
        native.close().unwrap();
    }
    dir.close().unwrap();
}

#[rstest]
#[case::eight_byte_offsets(Sizeof::Bytes8, OffsetWidth::Eight)]
#[case::four_byte_offsets(Sizeof::Bytes4, OffsetWidth::Four)]
fn cross_file_copy_rejects_shared_heap_dataset_without_modifying_destination(
    #[case] native_offsets: Sizeof,
    #[case] pure_offsets: OffsetWidth,
) {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("src_shared.h5");
    let dst_path = dir.path().join("dst.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
            .with_fcpl(|p| {
                p.sizes(SizeofInfo {
                    sizeof_addr: native_offsets,
                    sizeof_size: Sizeof::Bytes8,
                })
                .shared_mesg_indexes(&[SharedMessageIndex {
                    message_types: SharedMessageType::ALL,
                    min_message_size: 1,
                }])
            })
            .create(&src_path)
            .unwrap();
        for (name, values) in [("a", [1_i32, 2, 3, 4]), ("b", [5, 6, 7, 8])] {
            file.new_dataset::<i32>()
                .shape([4])
                .chunk([2])
                .create(name)
                .unwrap()
                .write(&values)
                .unwrap();
        }
        file.close().unwrap();
    }

    let mut builder = FileBuilder::new();
    builder.with_offset_width(pure_offsets);
    builder.create_dataset("existing").with_data::<i32>(&[99]);
    builder.write(&dst_path).unwrap();
    let dst_before = fs::read(&dst_path).unwrap();

    let src = File::open(&src_path).unwrap();
    let dst = session::open_rw(&dst_path).unwrap();
    let error = dst.copy_from(&src, "b", "c").unwrap_err();
    assert!(
        matches!(
            error,
            Error::EditUnsupported(
                "a shared (committed/SOHM) object-header message cannot be copied to another file yet"
            )
        ),
        "{error:?}"
    );
    assert!(!dst.has_staged_edits());
    src.close().unwrap();
    dst.close().unwrap();
    assert_eq!(fs::read(&dst_path).unwrap(), dst_before);
    dir.close().unwrap();
}

fn parse_header(image: &[u8], address: u64, widths: FormatWidths) -> ObjectHeader {
    hdf5_pure_metadata::__private::object_header::parse(
        image,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        widths,
    )
    .unwrap()
}

fn shared_location(
    header: &ObjectHeader,
    msg_type: MessageType,
    widths: FormatWidths,
) -> SharedLocation {
    let message = header
        .messages
        .iter()
        .find(|message| message.msg_type == msg_type)
        .unwrap();
    assert!(message.flags.is_shared());
    SharedMessageRef::decode_prefix(&message.data, widths)
        .unwrap()
        .into_value()
        .location
}
