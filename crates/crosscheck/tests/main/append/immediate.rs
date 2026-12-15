use hdf5_pure::Datatype;
use hdf5_pure::{Chunk, Error, File, FileAccessProperties, SyncPolicy};
use hdf5_pure_format::__private::{ExtensibleArrayHeader, FormatWidths};
use libhdf5::Extent;
use libhdf5::datatype::ByteOrder as NativeByteOrder;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::{FileSpaceStrategy as NativeStrategy, Sizeof, SizeofInfo};
use rstest::rstest;
use test_util_hdf5::__private::ownership_append;
use test_util_hdf5::dataset;
use test_util_hdf5::numeric::ByteOrder;

use crate::test_util::array_index;

#[rstest]
#[case::flat_plain(false, false, false)]
#[case::flat_filtered(false, true, false)]
#[case::page_plain(true, false, false)]
#[case::page_filtered(true, true, false)]
#[case::page_plain_incompressible(true, false, true)]
#[case::page_filtered_incompressible(true, true, true)]
fn immediate_ownership_publication_matches_native_free_sections(
    #[case] paged: bool,
    #[case] filtered: bool,
    #[case] incompressible: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("native-ownership.h5");
    let fixture = ownership_append::Fixture::write(&path, paged, filtered, incompressible);
    for cycle in 0..3 {
        let file = File::open_rw_with_options(
            &path,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        let mut target = file.dataset("d").unwrap();
        target
            .append(&ownership_append::payload(0x3cb6_7710 + cycle))
            .unwrap();
        drop(target);
        file.close().unwrap();
        fixture.assert_contents(&path, cycle);
    }
}

#[rstest]
#[case::flat_borrowed(false, false, false, false)]
#[case::flat_owned_filtered(false, true, true, false)]
#[case::page_borrowed(true, false, false, false)]
#[case::page_owned_filtered(true, true, true, false)]
#[case::flat_borrowed_metadata(false, false, false, true)]
#[case::flat_owned_filtered_metadata(false, true, true, true)]
#[cfg_attr(
    not(feature = "__libhdf5-1.12"),
    ignore = "HDF5 1.10 PAGE metadata creation produces an invalid free-section checksum"
)]
#[case::page_borrowed_metadata(true, false, false, true)]
#[cfg_attr(
    not(feature = "__libhdf5-1.12"),
    ignore = "HDF5 1.10 PAGE metadata creation produces an invalid free-section checksum"
)]
#[case::page_owned_filtered_metadata(true, true, true, true)]
fn appender_values_persist_across_staged_commits_and_native_writes(
    #[case] paged: bool,
    #[case] owned: bool,
    #[case] filtered: bool,
    #[case] native_metadata: bool,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("appender-lifecycle.h5");
    let native = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_v110())
        .with_fcpl(|properties| {
            properties.file_space_strategy(NativeStrategy::FreeSpaceManager {
                paged,
                persist: true,
                threshold: 1,
            })
        })
        .create(&path)
        .unwrap();
    let builder = native
        .new_dataset_builder()
        .empty_as(ByteOrder::LittleEndian.u8_datatype())
        .shape([Extent::resizable(4)])
        .chunk([4]);
    let builder = if filtered {
        builder.deflate(6)
    } else {
        builder
    };
    let dataset = builder.create("d").unwrap();
    drop(builder);
    assert_eq!(
        dataset.dtype().unwrap().byte_order(),
        NativeByteOrder::LittleEndian
    );
    dataset.write_raw(&[0_u8, 1, 2, 3]).unwrap();
    drop(dataset);
    let scratch = native
        .new_dataset_builder()
        .with_data(&vec![7_u8; 65_536])
        .create("scratch")
        .unwrap();
    let hole = (scratch.offset().unwrap(), scratch.storage_size());
    drop(scratch);
    let ceiling = native
        .new_dataset_builder()
        .with_data(&vec![9_u8; 8192])
        .create("ceiling")
        .unwrap();
    assert!(ceiling.offset().unwrap() >= hole.0 + hole.1);
    drop(ceiling);
    native.unlink("scratch").unwrap();
    native.close().unwrap();
    test_util_hdf5::file_space_oracle::assert_persisted_sections(&path);
    let mut access = FileAccessProperties::new().with_sync_policy(policy);
    if policy == SyncPolicy::OnClose {
        access = access.with_page_buffer_size(1 << 20);
    }
    let file = File::open_rw_with_options(&path, access).unwrap();
    let mut target = file.dataset("d").unwrap();
    if owned {
        let mut appender = file.dataset("d").unwrap().into_buffered_appender().unwrap();
        appender.append(&[4_u8, 5]).unwrap();
        drop(file.root().create_group("unrelated").unwrap());
        file.commit().unwrap();
        appender.flush().unwrap();
        assert_eq!(target.read_u8().unwrap(), (0..6).collect::<Vec<_>>());
        appender.append(&(6..14).collect::<Vec<u8>>()).unwrap();
        assert_eq!(appender.buffered_elements(), 2);
        drop(file.root().create_group("later").unwrap());
        file.commit().unwrap();
        appender.finish().unwrap();
    } else {
        let mut appender = target.buffered_appender().unwrap();
        appender.append(&[4_u8, 5]).unwrap();
        drop(file.root().create_group("unrelated").unwrap());
        file.commit().unwrap();
        appender.flush().unwrap();
        assert_eq!(
            file.dataset("d").unwrap().read_u8().unwrap(),
            (0..6).collect::<Vec<_>>()
        );
        appender.append(&(6..14).collect::<Vec<u8>>()).unwrap();
        assert_eq!(appender.buffered_elements(), 2);
        drop(file.root().create_group("later").unwrap());
        file.commit().unwrap();
        appender.finish().unwrap();
    }
    assert_eq!(target.read_u8().unwrap(), (0..14).collect::<Vec<_>>());
    drop(target);
    file.close().unwrap();
    let completed = std::fs::read(&path).unwrap();
    test_util_hdf5::file_space_oracle::assert_persisted_sections(&path);
    let native = libhdf5::File::open(&path).unwrap();
    let dataset = native.dataset("d").unwrap();
    assert_eq!(
        dataset.read_raw::<u8>().unwrap(),
        (0..14).collect::<Vec<_>>()
    );
    assert_eq!(dataset.num_chunks(), Some(4));
    assert!(native.link_exists("unrelated"));
    assert!(native.link_exists("later"));
    drop(dataset);
    native.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), completed);
    let native = libhdf5::File::open_rw(&path).unwrap();
    let ceiling = native.dataset("ceiling").unwrap();
    ceiling.write_raw(&[73_u8; 8192]).unwrap();
    drop(ceiling);
    if native_metadata {
        let dataset = native
            .new_dataset_builder()
            .with_data(&[73_u8; 8192])
            .create("native")
            .unwrap();
        assert_eq!(dataset.read_raw::<u8>().unwrap(), [73; 8192]);
        drop(dataset);
    }
    native.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read_u8().unwrap(),
        (0..14).collect::<Vec<_>>()
    );
    assert_eq!(
        file.dataset("ceiling").unwrap().read_u8().unwrap(),
        [73; 8192]
    );
    if native_metadata {
        assert_eq!(
            file.dataset("native").unwrap().read_u8().unwrap(),
            [73; 8192]
        );
    }
    drop(file);
    test_util_hdf5::file_space_oracle::assert_persisted_sections(&path);
}

#[rstest]
#[case::inline(1, false)]
#[case::direct(4, false)]
#[case::secondary(244, false)]
#[case::paged(132_090, false)]
#[case::page_paged(132_090, true)]
#[case::page_inline(1, true)]
#[case::page_secondary(244, true)]
fn immediate_replacement_reclaims_native_tail_at_each_record_location(
    #[case] slot: usize,
    #[case] paged: bool,
) {
    let path = test_util::temp::temp_path("native-retirement.h5");
    let len = slot * 4 + 1;
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::V110, LibraryVersion::latest())
        })
        .with_fcpl(|properties| {
            properties
                .sizes(SizeofInfo {
                    sizeof_addr: Sizeof::Bytes8,
                    sizeof_size: Sizeof::Bytes8,
                })
                .file_space_strategy(NativeStrategy::FreeSpaceManager {
                    paged,
                    persist: true,
                    threshold: 1,
                })
        })
        .create(&path)
        .unwrap();
    let dataset = file
        .new_dataset_builder()
        .empty_as(ByteOrder::LittleEndian.i32_datatype())
        .chunk((4,))
        .shape((Extent::resizable(len),))
        .deflate(6)
        .create("d")
        .unwrap();
    assert_eq!(
        dataset.dtype().unwrap().byte_order(),
        NativeByteOrder::LittleEndian
    );
    dataset.write_slice(&[7_i32], len - 1..len).unwrap();
    drop(dataset);
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let header_at = test_util::bytes::sole_signature(&bytes, EA_HEADER_SIGNATURE);
    let header =
        ExtensibleArrayHeader::parse_at(&bytes, header_at, FormatWidths::from_sizes(8, 8).unwrap())
            .unwrap();
    assert_eq!(
        (
            header.creation_parameters().inline_elements(),
            header.creation_parameters().min_elements().get(),
            header.creation_parameters().min_data_blocks().get()
        ),
        (4, 16, 4)
    );
    assert_eq!(header.bit_geometry().page_nelmts().get(), 1024);
    let original = array_index::libhdf5_chunks(&path, 0);
    assert_eq!(original.len(), 1);
    assert_eq!(original[0].offset(), &[u64::try_from(slot * 4).unwrap()]);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    assert_eq!(file.dataset("d").unwrap().chunks().unwrap().len(), 1);
    let mut dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.datatype().unwrap(), Datatype::i32());
    let predecessor = dataset.chunks().unwrap().remove(0);
    dataset.append(&[8_i32]).unwrap();
    assert_retired_chunk_is_reusable(&file, &predecessor);
    let predecessor = dataset.chunks().unwrap().remove(0);
    dataset.append(&[9_i32]).unwrap();
    assert_retired_chunk_is_reusable(&file, &predecessor);
    let current = dataset.chunks().unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].offset(), original[0].offset());
    assert_ne!(current[0].address().get(), original[0].address());
    let mut expected = vec![0; len - 1];
    expected.extend([7, 8, 9]);
    assert_eq!(dataset.read_i32().unwrap(), expected);
    drop(dataset);
    file.commit().unwrap();
    file.close().unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        expected
    );
    let native_free = native.free_space();
    native.close().unwrap();
    let file = File::open(&path).unwrap();
    let chunks = array_index::libhdf5_chunks(&path, 0);
    assert_eq!(array_index::pure_chunks(&file), chunks);
    let persisted = file.persisted_free_sections().unwrap().unwrap();
    assert_eq!(persisted.free_sections().free_bytes(), native_free);
    for section in persisted.free_sections().sections() {
        for chunk in &chunks {
            let start = section.address().get();
            assert!(
                start + section.length().get() <= chunk.address()
                    || chunk.address() + chunk.size() <= start
            );
        }
    }
}

#[rstest]
#[case::two(Sizeof::Bytes2)]
#[case::four(Sizeof::Bytes4)]
fn narrow_native_tail_appends_preserve_values_and_ownership(#[case] width: Sizeof) {
    let path = test_util::temp::temp_path("narrow-tail.h5");
    let native = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_v110())
        .with_fcpl(|properties| {
            properties.sizes(SizeofInfo {
                sizeof_addr: width,
                sizeof_size: Sizeof::Bytes8,
            })
        })
        .create(&path)
        .unwrap();
    let dataset = native
        .new_dataset_builder()
        .empty_as(ByteOrder::LittleEndian.i32_datatype())
        .chunk((4,))
        .shape((Extent::resizable(3),))
        .deflate(6)
        .create("d")
        .unwrap();
    dataset.write(&[1, 2, 3]).unwrap();
    drop(dataset);
    native.close().unwrap();
    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[4_i32, 5]).unwrap();
    assert_eq!(dataset.read_i32().unwrap(), [1, 2, 3, 4, 5]);
    let chunks = dataset.chunks().unwrap();
    for section in file.reusable_free_sections().unwrap().sections() {
        for chunk in &chunks {
            let start = section.address().get();
            assert!(
                start + section.length().get() <= chunk.address().get()
                    || chunk.address().get() + chunk.storage_size() <= start
            );
        }
    }
    drop(dataset);
    file.close().unwrap();
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), [1, 2, 3, 4, 5]);
    let native = libhdf5::File::open(&path).unwrap();
    let sizes = native.create_plist().unwrap().get_sizes().unwrap();
    assert_eq!(sizes.sizeof_addr, width);
    assert_eq!(sizes.sizeof_size, Sizeof::Bytes8);
}

#[test]
fn immediate_append_rejects_big_endian_storage_without_changing_the_file() {
    let path = test_util::temp::temp_path("big-endian.h5");
    let native = libhdf5::File::with_options()
        .with_fapl(|properties| properties.libver_v110())
        .create(&path)
        .unwrap();
    let dataset = native
        .new_dataset_builder()
        .empty_as(ByteOrder::BigEndian.i32_datatype())
        .shape([Extent::resizable(3)])
        .chunk([4])
        .deflate(6)
        .create("d")
        .unwrap();
    assert_eq!(
        dataset.dtype().unwrap().byte_order(),
        NativeByteOrder::BigEndian
    );
    dataset.write_raw(&[1_i32, 2, 3]).unwrap();
    drop(dataset);
    native.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.read_i32().unwrap(), [1, 2, 3]);
    let original = dataset.chunks().unwrap();
    let error = dataset.append(&[4_i32]).unwrap_err();
    let Error::AppendInPlaceUnsupported(reason) = error else {
        panic!("expected AppendInPlaceUnsupported, got {error:?}");
    };
    assert_eq!(
        reason,
        "append datatype does not match the on-disk dataset (wrong element type or byte order)"
    );
    assert_eq!(dataset.chunks().unwrap(), original);
    assert_eq!(dataset.shape().unwrap(), [3]);
    assert_eq!(dataset.read_i32().unwrap(), [1, 2, 3]);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), [1, 2, 3]);
}

fn assert_retired_chunk_is_reusable(file: &File, predecessor: &Chunk) {
    assert!(
        file.reusable_free_sections()
            .unwrap()
            .sections()
            .iter()
            .any(
                |section| section.address().get() <= predecessor.address().get()
                    && predecessor.address().get() + predecessor.storage_size()
                        <= section.end_address().get()
            ),
        "predecessor {}..{} is unavailable",
        predecessor.address().get(),
        predecessor.address().get() + predecessor.storage_size()
    );
}

/// The signature of a version 0 Extensible Array header, defined in "The Extensible Array Index"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_extarr
const EA_HEADER_SIGNATURE: &[u8; 4] = b"EAHD";
