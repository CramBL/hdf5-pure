use core::ops::Range;
use std::path::Path;

use hdf5_pure::AddressRange;
use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::MessageType;
use hdf5_pure::PhysicalAddress;
use hdf5_pure::RepackOptions;
use hdf5_pure::UserblockSize;
use hdf5_pure_core::__private::BaseAddressExt as _;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::types::VarLenUnicode;
use rstest::rstest;

use test_util::free_space;
use test_util::object_header::v2 as header_bytes;
use test_util::range;
use test_util::userblock::Userblock;
use test_util_hdf5::file_space;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::page_publication;
use test_util_hdf5::paged;
use test_util_hdf5::session;
use test_util_hdf5::storage;
use test_util_hdf5::userblock;

#[rstest]
#[case::attribute_17(false, false, 512, 0, 17, 512, false)]
#[case::attribute_18(false, false, 512, 0, 18, 512, true)]
#[case::attribute_19(false, false, 512, 0, 19, 512, false)]
#[case::metadata_only(false, false, 512, 0, 18, 0, false)]
#[case::raw_manager(false, false, 512, 0, 18, 511, false)]
#[case::large_manager(false, false, 512, 0, 18, 513, false)]
#[case::raw_and_metadata_managers(false, false, 512, 0, 412, 511, false)]
#[case::large_and_metadata_managers(false, false, 512, 0, 412, 513, false)]
#[case::userblock(false, false, 512, 4096, 18, 512, false)]
#[case::default_page(false, false, 4096, 4096, 3601, 4096, false)]
#[case::larger_page(false, false, 8192, 8192, 7697, 8192, false)]
#[case::c_created(true, false, 512, 0, 18, 512, true)]
#[case::repacked_metadata(false, true, 512, 0, 18, 512, true)]
#[case::repacked_raw(false, true, 512, 0, 18, 511, true)]
#[case::repacked_large(false, true, 512, 0, 18, 513, true)]
fn created_page_tail_survives_reference_library_mutation(
    #[case] c_created: bool,
    #[case] repacked: bool,
    #[case] page: u64,
    #[case] base: u64,
    #[case] attribute_len: usize,
    #[case] raw_len: usize,
    #[case] buffered: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("creation_tail.h5");
    if c_created {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: true,
                    persist: true,
                    threshold: 1,
                })
                .file_space_page_size(page)
                .userblock(base)
            })
            .create(&path)
            .unwrap();
        file.new_attr::<u8>()
            .shape([attribute_len])
            .create("fill")
            .unwrap()
            .write_raw(&vec![0u8; attribute_len])
            .unwrap();
        file.new_dataset::<u8>()
            .shape([raw_len])
            .create("d")
            .unwrap()
            .write_raw(&vec![7u8; raw_len])
            .unwrap();
        file.close().unwrap();
    } else {
        paged::write_metadata_tail(&path, page, base, 1, attribute_len, raw_len);
    }
    let path = if repacked {
        let output = dir.path().join("repacked_tail.h5");
        hdf5_pure::repack(&path, &output, &RepackOptions::new()).unwrap();
        output
    } else {
        path
    };
    let userblock = Userblock::read(&path, usize::try_from(base).unwrap());
    let file = File::open(&path).unwrap();
    if !c_created && page == 512 && attribute_len == 18 && (raw_len == 511 || raw_len == 513) {
        assert_eq!(
            file.file_space_info().unwrap().unwrap().manager_addrs()[0],
            hdf5_pure::DecodedRelativeAddress::Undefined
        );
        let pages = if raw_len == 511 { 2 } else { 3 };
        assert_eq!(file.file_size(), base + pages * page);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), base + pages * page);
    }
    let free: u64 = file
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(file);
    let bytes = std::fs::read(&path).unwrap();
    if !c_created {
        let file = File::open(&path).unwrap();
        for extent in storage::manager_and_extension_extents(&file, &bytes) {
            let start = file
                .superblock()
                .base_address()
                .relative(extent.start())
                .unwrap()
                .get();
            if extent.length() >= page {
                assert_eq!(start % page, 0, "{extent:?}");
            } else {
                assert_eq!(
                    start / page,
                    (start + extent.length() - 1) / page,
                    "{extent:?}"
                );
            }
        }
    }
    let file = session::open_rw(&path).unwrap();
    storage::assert_unavailable(&file, &storage::file_metadata_extents(&file, &bytes));
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    if !c_created {
        assert!(file_space::serialized_manager_padding(&path) < page);
    }
    let mut options = libhdf5::File::with_options();
    if buffered {
        options.with_fapl(|properties| {
            properties.page_buffer_size(usize::try_from(4 * page).unwrap(), 0, 0)
        });
    }
    let file = options.open_rw(&path).unwrap();
    assert_eq!(file.free_space(), free);
    assert_eq!(
        file.create_plist()
            .unwrap()
            .get_file_space_strategy()
            .unwrap(),
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: true,
            threshold: 1
        }
    );
    assert_eq!(
        file.dataset("d").unwrap().read_raw::<u8>().unwrap(),
        vec![7; raw_len]
    );
    assert_eq!(
        file.attr("fill").unwrap().read_raw::<u8>().unwrap(),
        vec![0; attribute_len]
    );
    file.dataset("d")
        .unwrap()
        .write_raw(&vec![11u8; raw_len])
        .unwrap();
    file.attr("fill")
        .unwrap()
        .write_raw(&vec![13u8; attribute_len])
        .unwrap();
    file.new_dataset::<u8>()
        .shape([32])
        .create("from_c")
        .unwrap()
        .write_raw(&[17u8; 32])
        .unwrap();
    file.close().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<u8>().unwrap(),
        vec![11; raw_len]
    );
    assert_eq!(
        file.dataset("from_c").unwrap().read::<u8>().unwrap(),
        vec![17; 32]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["fill"],
        AttrValue::U8Array(vec![13; attribute_len])
    );
    storage::assert_unavailable(&file, &storage::file_metadata_extents(&file, &bytes));
    file.root()
        .create_dataset("from_rust", |builder| {
            builder.with_data::<u8>(&[19; 32]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<u8>().unwrap(),
        vec![11; raw_len]
    );
    assert_eq!(
        file.dataset("from_c").unwrap().read::<u8>().unwrap(),
        vec![17; 32]
    );
    assert_eq!(
        file.dataset("from_rust").unwrap().read::<u8>().unwrap(),
        vec![19; 32]
    );
    userblock.assert_unchanged(&path);
}

#[rstest]
#[case::created(false)]
#[case::repacked(true)]
fn large_page_manager_lists_survive_reference_library_mutation(#[case] repacked: bool) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("collections.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(521).unwrap()),
    );
    for index in 0..80 {
        builder
            .create_dataset(&format!("strings{index:02}"))
            .with_vlen_strings(&["collection"]);
    }
    builder.write(&source).unwrap();
    let path = if repacked {
        let output = directory.path().join("repacked.h5");
        hdf5_pure::repack(&source, &output, &RepackOptions::new()).unwrap();
        output
    } else {
        source
    };
    let bytes = std::fs::read(&path).unwrap();
    let file = File::open(&path).unwrap();
    let extents = storage::manager_and_extension_extents(&file, &bytes);
    assert!(extents.iter().any(|extent| {
        extent.length() >= 521
            && bytes[usize::try_from(extent.start().get()).unwrap()..]
                .starts_with(free_space::SECTIONS_SIGNATURE)
    }));
    for extent in &extents {
        if extent.length() >= 521 {
            assert_eq!(extent.start().get() % 521, 0, "{extent:?}");
        } else {
            assert_eq!(
                extent.start().get() / 521,
                (extent.start().get() + extent.length() - 1) / 521,
                "{extent:?}"
            );
        }
    }
    let free = file
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();
    drop(file);
    let file = session::open_rw(&path).unwrap();
    storage::assert_unavailable(&file, &extents);
    file.close().unwrap();
    let native = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(native.free_space(), free);
    for index in 0..80 {
        assert_eq!(
            native
                .dataset(&format!("strings{index:02}"))
                .unwrap()
                .read_raw::<VarLenUnicode>()
                .unwrap()
                .iter()
                .map(VarLenUnicode::as_str)
                .collect::<Vec<_>>(),
            ["collection"]
        );
    }
    native
        .new_attr::<u32>()
        .create("generation")
        .unwrap()
        .write_scalar(&3)
        .unwrap();
    native.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["generation"],
        AttrValue::U32(3)
    );
    for index in 0..80 {
        assert_eq!(
            file.dataset(&format!("strings{index:02}"))
                .unwrap()
                .read_string()
                .unwrap(),
            ["collection"]
        );
    }
}

#[rstest]
#[case::rust_small(false, 512, 0, 1)]
#[case::c_small(true, 512, 0, 1)]
#[case::rust_default(false, 4_096, 0, 1)]
#[case::c_threshold(true, 4_096, 0, 8_193)]
#[case::rust_userblock(false, 8_192, 8_192, 1)]
#[case::c_userblock(true, 8_192, 8_192, 1)]
fn paged_manager_capacity_survives_reference_library_mutation(
    #[case] c_created: bool,
    #[case] page: u64,
    #[case] base: u64,
    #[case] threshold: u64,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("manager_capacity.h5");
    let raw = vec![3u8; usize::try_from(2 * page).unwrap()];
    if c_created {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged: true,
                    persist: true,
                    threshold,
                })
                .file_space_page_size(page)
                .userblock(base)
            })
            .create(&path)
            .unwrap();
        file.new_dataset::<u8>()
            .shape([100])
            .create("keep")
            .unwrap()
            .write_raw(&[7u8; 100])
            .unwrap();
        file.new_dataset::<u8>()
            .shape([raw.len()])
            .create("victim")
            .unwrap()
            .write_raw(&raw)
            .unwrap();
        file.new_dataset::<u8>()
            .shape([100])
            .create("ceiling")
            .unwrap()
            .write_raw(&[5u8; 100])
            .unwrap();
        file.close().unwrap();
    } else {
        let mut builder = FileBuilder::new();
        builder
            .with_file_space_settings(
                FileSpaceSettings::page()
                    .with_persistence(true)
                    .with_threshold(threshold)
                    .with_page_size(FileSpacePageSize::try_from(page).unwrap()),
            )
            .with_userblock(UserblockSize::try_from(base).unwrap());
        builder.create_dataset("keep").with_data::<u8>(&[7; 100]);
        builder.create_dataset("victim").with_data::<u8>(&raw);
        builder.create_dataset("ceiling").with_data::<u8>(&[5; 100]);
        builder.write(&path).unwrap();
    }
    let userblock = Userblock::read(&path, usize::try_from(base).unwrap());
    let mut file = File::open_rw(&path).unwrap();
    file.root().delete("victim").unwrap();
    file.root()
        .create_dataset("added", |builder| {
            builder.with_data::<u8>(&[9; 100]);
        })
        .unwrap();
    file.commit().unwrap();
    for generation in 0..3 {
        file.root()
            .set_attr("generation", AttrValue::I64(generation))
            .unwrap();
        file.commit().unwrap();
        file.close().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        file = File::open_rw(&path).unwrap();
        let mut allocated = storage::file_metadata_extents(&file, &bytes);
        for name in ["keep", "ceiling", "added"] {
            allocated.extend(storage::header_extents(
                &file,
                &bytes,
                storage::root_object_address(&file, &bytes, name),
            ));
            allocated.extend(file_space::raw_extents(&file, name).iter().map(|extent| {
                AddressRange::new(
                    PhysicalAddress::new(extent.start),
                    extent.end - extent.start,
                )
                .unwrap()
            }));
        }
        storage::assert_unavailable(&file, &allocated);
    }
    let reusable = file.reusable_free_sections().unwrap();
    file.close().unwrap();
    assert_eq!(file_space::serialized_manager_padding(&path), 0);
    assert!(extension_padding_bytes(&path) > 0);
    let total = reusable.free_bytes();
    let file = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(file.free_space(), total);
    assert_eq!(
        file.dataset("keep").unwrap().read_raw::<u8>().unwrap(),
        [7; 100]
    );
    assert_eq!(
        file.dataset("added").unwrap().read_raw::<u8>().unwrap(),
        [9; 100]
    );
    assert_eq!(
        file.dataset("ceiling").unwrap().read_raw::<u8>().unwrap(),
        [5; 100]
    );
    absence::assert_libhdf5_absent(&file.dataset("victim").unwrap_err(), "victim");
    file.dataset("keep")
        .unwrap()
        .write_raw(&[11u8; 100])
        .unwrap();
    let added = file
        .new_dataset::<u8>()
        .shape([100])
        .create("c_added")
        .unwrap();
    added.write_raw(&[13u8; 100]).unwrap();
    let allocation = file_space::libhdf5_contiguous_extent(&added);
    assert_eq!(
        test_util_hdf5::covered_free_bytes!(&reusable, &allocation, PhysicalAddress),
        100
    );
    drop(added);
    file.close().unwrap();
    userblock.assert_unchanged(&path);
    let file = File::open_rw(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<u8>().unwrap(),
        [11; 100]
    );
    assert_eq!(
        file.dataset("added").unwrap().read::<u8>().unwrap(),
        [9; 100]
    );
    assert_eq!(
        file.dataset("ceiling").unwrap().read::<u8>().unwrap(),
        [5; 100]
    );
    assert_eq!(
        file.dataset("c_added").unwrap().read::<u8>().unwrap(),
        [13; 100]
    );
    assert_eq!(
        file.file_space_info().unwrap().unwrap().strategy(),
        FileSpaceStrategy::Page
    );
    assert!(file.file_space_info().unwrap().unwrap().persist());
    file.close().unwrap();
}

fn extension_padding_bytes(path: &Path) -> u64 {
    let bytes = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let address = file
        .resolve_address(file.superblock().superblock_extension_address().unwrap())
        .unwrap();
    let at = usize::try_from(address.get()).unwrap();
    let prefix = ParsedObjectHeaderPrefix::parse_prefix(&bytes[at..]).unwrap();
    let mut padding = 0;
    for extent in storage::header_extents(&file, &bytes, address) {
        let start = usize::try_from(extent.start().get()).unwrap();
        let end = usize::try_from(extent.end().get()).unwrap();
        let chunk = &bytes[start..end];
        let range = if extent.start() == address {
            prefix.consumed()..prefix.consumed() + usize::try_from(prefix.chunk0_size()).unwrap()
        } else {
            format::ObjectHeaderChunkFrame::parse_continuation(chunk, prefix.prefix().layout)
                .unwrap()
                .records_range()
        };
        let records = &chunk[range];
        let mut start = 0;
        while let Some(record) = prefix.prefix().layout.next_message(records, start).unwrap() {
            let end = record.body_range().end;
            if record.msg_type() == MessageType::NIL {
                padding += u64::try_from(end - start).unwrap();
            }
            start = end;
        }
    }
    file.close().unwrap();
    padding
}

#[derive(Clone, Copy, Debug)]
enum HeaderReclamation {
    DeleteDataset,
    DeleteDenseGroup,
    DeleteGroup,
    EditDatasetAttribute,
    RebuildGroup,
    ReplaceDataset,
    UnlinkDataset,
}

#[rstest]
#[case::delete_512(512, 0, HeaderReclamation::DeleteDataset)]
#[case::replace_512(512, 0, HeaderReclamation::ReplaceDataset)]
#[case::attribute_512(512, 0, HeaderReclamation::EditDatasetAttribute)]
#[case::delete_group_512(512, 0, HeaderReclamation::DeleteGroup)]
#[case::rebuild_group_512(512, 0, HeaderReclamation::RebuildGroup)]
#[case::dense_group_512(512, 0, HeaderReclamation::DeleteDenseGroup)]
#[case::hard_link_512(512, 0, HeaderReclamation::UnlinkDataset)]
#[case::delete_4096(4_096, 0, HeaderReclamation::DeleteDataset)]
#[case::replace_4096(4_096, 0, HeaderReclamation::ReplaceDataset)]
#[case::attribute_userblock(4_096, 512, HeaderReclamation::EditDatasetAttribute)]
#[case::delete_group_4096(4_096, 0, HeaderReclamation::DeleteGroup)]
#[case::rebuild_group_userblock(4_096, 512, HeaderReclamation::RebuildGroup)]
#[case::dense_group_4096(4_096, 0, HeaderReclamation::DeleteDenseGroup)]
#[case::delete_8192(8_192, 0, HeaderReclamation::DeleteDataset)]
#[case::replace_8192(8_192, 8_192, HeaderReclamation::ReplaceDataset)]
fn reclaimed_page_header_continuations_remain_compatible_with_c_mutation(
    #[case] page: u64,
    #[case] userblock: u64,
    #[case] action: HeaderReclamation,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("header_reclamation.h5");
    write_c_large_header(&path, page, action);
    if userblock != 0 {
        userblock::prepend(&path, &vec![0xA5; usize::try_from(userblock).unwrap()]);
    }
    let original = std::fs::read(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let owner = match action {
        HeaderReclamation::DeleteDenseGroup
        | HeaderReclamation::DeleteGroup
        | HeaderReclamation::RebuildGroup => "group",
        HeaderReclamation::DeleteDataset
        | HeaderReclamation::EditDatasetAttribute
        | HeaderReclamation::ReplaceDataset
        | HeaderReclamation::UnlinkDataset => "target",
    };
    let address = storage::root_object_address(&file, &original, owner);
    let continuations = storage::header_extents(&file, &original, address)
        .into_iter()
        .filter(|range| {
            range.length() >= page
                && original[usize::try_from(range.start().get()).unwrap()..]
                    .starts_with(header_bytes::CONTINUATION_SIGNATURE)
        })
        .collect::<Vec<_>>();
    assert_eq!(continuations.len(), 1, "{continuations:?}");
    let address = continuations[0].start().get();
    let length = continuations[0].length();
    assert_eq!((address - userblock) % page, 0);
    assert_ne!(length % page, 0);
    if userblock == 512 && page == 4_096 {
        assert_ne!(address % page, 0);
    }
    let partial = address + length / page * page..address + length;
    let generic_fragment =
        partial.end..userblock + (partial.end - userblock).next_multiple_of(page);
    assert!(
        File::from_bytes(original.clone())
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap()
            .sections()
            .any(|section| {
                section.address().get() + userblock == generic_fragment.start
                    && section.end_address().get() + userblock == generic_fragment.end
            }),
        "continuations={continuations:?}, fragment={generic_fragment:?}, free={:?}",
        File::from_bytes(original.clone())
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap()
    );
    match action {
        HeaderReclamation::DeleteDataset | HeaderReclamation::UnlinkDataset => {
            file.root().delete("target").unwrap()
        }
        HeaderReclamation::DeleteDenseGroup | HeaderReclamation::DeleteGroup => {
            file.root().delete("group").unwrap()
        }
        HeaderReclamation::EditDatasetAttribute => file
            .dataset("target")
            .unwrap()
            .set_attr("changed", AttrValue::I32(17))
            .unwrap(),
        HeaderReclamation::RebuildGroup => file
            .group("group")
            .unwrap()
            .set_attr("changed", AttrValue::I32(17))
            .unwrap(),
        HeaderReclamation::ReplaceDataset => file
            .dataset("target")
            .unwrap()
            .write_staged(|builder| {
                builder.with_data::<u8>(&[17; HEADER_TARGET_ELEMENTS]);
            })
            .unwrap(),
    }
    file.commit().unwrap();
    assert_header_reclamation_state(&file, &partial, &generic_fragment, action);
    if matches!(action, HeaderReclamation::UnlinkDataset) {
        assert_eq!(
            file.dataset("alias").unwrap().read::<u8>().unwrap(),
            vec![3; HEADER_TARGET_ELEMENTS]
        );
    }
    file.close().unwrap();
    let file = session::open_rw(&path).unwrap();
    assert_header_reclamation_state(&file, &partial, &generic_fragment, action);
    file.close().unwrap();
    let persisted_bytes: u64 = File::from_bytes(std::fs::read(&path).unwrap())
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .free_bytes();

    let file = libhdf5::File::open_rw(&path).unwrap();
    assert_eq!(file.free_space(), persisted_bytes);
    assert_c_header_survivors(&file, action);
    file.new_dataset_builder()
        .with_data(&[23i32; 64])
        .create("from_c")
        .unwrap();
    file.dataset("keep")
        .unwrap()
        .write_raw(&[11i32; 64])
        .unwrap();
    file.close().unwrap();
    let file = session::open_rw(&path).unwrap();
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [11; 64]
    );
    assert_eq!(
        file.dataset("from_c").unwrap().read::<i32>().unwrap(),
        [23; 64]
    );
    assert_rust_header_survivors(&file, action, 11);
    file.close().unwrap();
    if userblock != 0 {
        assert_eq!(
            &std::fs::read(&path).unwrap()[..usize::try_from(userblock).unwrap()],
            &original[..usize::try_from(userblock).unwrap()]
        );
    }
}

fn write_c_large_header(path: &Path, page: u64, action: HeaderReclamation) {
    let file = libhdf5::FileBuilder::new()
        .with_fapl(|fapl| fapl.libver_v110())
        .with_fcpl(|fcpl| {
            fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                paged: true,
                persist: true,
                threshold: 1,
            })
            .file_space_page_size(page)
        })
        .create(path)
        .unwrap();
    let group = matches!(
        action,
        HeaderReclamation::DeleteGroup
            | HeaderReclamation::DeleteDenseGroup
            | HeaderReclamation::RebuildGroup
    );
    let owner: libhdf5::Location = if group {
        file.create_group("group").unwrap().as_location().unwrap()
    } else {
        let dataset = file
            .new_dataset::<u8>()
            .shape([HEADER_TARGET_ELEMENTS])
            .layout(if matches!(action, HeaderReclamation::ReplaceDataset) {
                CLayout::Compact
            } else {
                CLayout::Contiguous
            })
            .create("target")
            .unwrap();
        dataset.write_raw(&[3u8; HEADER_TARGET_ELEMENTS]).unwrap();
        dataset.as_location().unwrap()
    };
    let elements = usize::try_from((page / 4).max(512)).unwrap();
    owner
        .new_attr::<i64>()
        .shape([elements])
        .create("big_attr")
        .unwrap()
        .write_raw(&vec![7i64; elements])
        .unwrap();
    if group {
        let group = file.group("group").unwrap();
        let count = if matches!(action, HeaderReclamation::DeleteDenseGroup) {
            12
        } else {
            1
        };
        for index in 0..count {
            group
                .new_dataset_builder()
                .with_data(&[index; 4])
                .create(format!("child{index}").as_str())
                .unwrap();
        }
    }
    if matches!(action, HeaderReclamation::DeleteDenseGroup) {
        assert_eq!(
            file.group("group").unwrap().info().unwrap().storage_type,
            libhdf5::GroupStorageType::Dense
        );
    }
    if matches!(action, HeaderReclamation::UnlinkDataset) {
        file.link_hard("target", "alias").unwrap();
    }
    file.new_dataset_builder()
        .with_data(&[7i32; 64])
        .create("keep")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&vec![31i32; usize::try_from(page / 4 + 1).unwrap()])
        .create("anchor")
        .unwrap();
    file.link_soft("/keep", "soft").unwrap();
    let survivor = file.create_group("survivor").unwrap();
    survivor
        .new_attr::<i32>()
        .create("attribute")
        .unwrap()
        .write_scalar(&19)
        .unwrap();
    survivor
        .new_dataset_builder()
        .with_data(&[29i32; 4])
        .create("nested")
        .unwrap();
    drop(survivor);
    drop(owner);
    file.close().unwrap();
}

fn assert_header_reclamation_state(
    file: &File,
    partial: &Range<u64>,
    generic_fragment: &Range<u64>,
    action: HeaderReclamation,
) {
    let free = file.reusable_free_sections().unwrap();
    assert_rust_header_survivors(file, action, 7);
    assert!(
        free.sections().iter().all(|section| !range::overlaps(
            &(section.address().get()..section.end_address().get()),
            partial
        )),
        "{free:?}"
    );
    assert_eq!(
        file.dataset("anchor").unwrap().read::<i32>().unwrap(),
        vec![
            31;
            usize::try_from(
                file.file_space_info()
                    .unwrap()
                    .unwrap()
                    .page_size()
                    .unwrap()
                    .get()
                    / 4
                    + 1
            )
            .unwrap()
        ]
    );
    if !matches!(action, HeaderReclamation::UnlinkDataset) {
        assert_eq!(
            test_util_hdf5::covered_free_bytes!(&free, generic_fragment, PhysicalAddress),
            0
        );
        assert_eq!(
            test_util_hdf5::covered_free_bytes!(&free, partial, PhysicalAddress),
            0
        );
    }
}

fn assert_rust_header_survivors(file: &File, action: HeaderReclamation, keep: i32) {
    let page = file
        .file_space_info()
        .unwrap()
        .unwrap()
        .page_size()
        .unwrap()
        .get();
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [keep; 64]
    );
    assert_eq!(
        file.dataset("survivor/nested")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [29; 4]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.group("survivor").unwrap().attrs().unwrap())["attribute"],
        AttrValue::I32(19)
    );
    assert_eq!(
        file.dataset("anchor").unwrap().read::<i32>().unwrap(),
        vec![31; usize::try_from(page / 4 + 1).unwrap()]
    );
    let attribute = AttrValue::I64Array(vec![7; usize::try_from((page / 4).max(512)).unwrap()]);
    match action {
        HeaderReclamation::UnlinkDataset => {
            let dataset = file.dataset("alias").unwrap();
            assert_eq!(dataset.read::<u8>().unwrap(), [3; HEADER_TARGET_ELEMENTS]);
            assert_eq!(
                test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap())["big_attr"],
                attribute
            );
        }
        HeaderReclamation::ReplaceDataset | HeaderReclamation::EditDatasetAttribute => {
            let dataset = file.dataset("target").unwrap();
            let value = if matches!(action, HeaderReclamation::ReplaceDataset) {
                17
            } else {
                3
            };
            assert_eq!(
                dataset.read::<u8>().unwrap(),
                [value; HEADER_TARGET_ELEMENTS]
            );
            assert_eq!(
                test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap())["big_attr"],
                attribute
            );
            if matches!(action, HeaderReclamation::EditDatasetAttribute) {
                assert_eq!(
                    test_util_hdf5::attr::attrs_map(dataset.attrs().unwrap())["changed"],
                    AttrValue::I32(17)
                );
            }
        }
        HeaderReclamation::RebuildGroup => {
            assert_eq!(
                test_util_hdf5::attr::attrs_map(file.group("group").unwrap().attrs().unwrap())["big_attr"],
                attribute
            );
            assert_eq!(
                test_util_hdf5::attr::attrs_map(file.group("group").unwrap().attrs().unwrap())["changed"],
                AttrValue::I32(17)
            );
            assert_eq!(
                file.dataset("group/child0").unwrap().read::<i32>().unwrap(),
                [0; 4]
            );
        }
        HeaderReclamation::DeleteDataset
        | HeaderReclamation::DeleteDenseGroup
        | HeaderReclamation::DeleteGroup => {}
    }
}

fn assert_c_header_survivors(file: &libhdf5::File, action: HeaderReclamation) {
    assert_eq!(
        file.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        [7; 64]
    );
    assert_eq!(
        file.dataset("soft").unwrap().read_raw::<i32>().unwrap(),
        [7; 64]
    );
    assert_eq!(
        file.dataset("survivor/nested")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [29; 4]
    );
    assert_eq!(
        file.group("survivor")
            .unwrap()
            .attr("attribute")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        19
    );
    assert_eq!(
        file.dataset("anchor").unwrap().read_raw::<i32>().unwrap(),
        vec![31; usize::try_from(file.fcpl().unwrap().file_space_page_size() / 4 + 1).unwrap()]
    );
    let owner = match action {
        HeaderReclamation::UnlinkDataset => {
            Some(file.dataset("alias").unwrap().as_location().unwrap())
        }
        HeaderReclamation::ReplaceDataset | HeaderReclamation::EditDatasetAttribute => {
            Some(file.dataset("target").unwrap().as_location().unwrap())
        }
        HeaderReclamation::RebuildGroup => {
            Some(file.group("group").unwrap().as_location().unwrap())
        }
        HeaderReclamation::DeleteDataset
        | HeaderReclamation::DeleteDenseGroup
        | HeaderReclamation::DeleteGroup => None,
    };
    if let Some(owner) = owner {
        assert_eq!(
            owner.attr("big_attr").unwrap().read_raw::<i64>().unwrap(),
            vec![
                7;
                usize::try_from((file.fcpl().unwrap().file_space_page_size() / 4).max(512))
                    .unwrap()
            ]
        );
    }
    match action {
        HeaderReclamation::DeleteDataset => {
            absence::assert_libhdf5_absent(&file.dataset("target").unwrap_err(), "target")
        }
        HeaderReclamation::DeleteGroup | HeaderReclamation::DeleteDenseGroup => {
            absence::assert_libhdf5_absent(&file.group("group").unwrap_err(), "group")
        }
        HeaderReclamation::UnlinkDataset => assert_eq!(
            file.dataset("alias").unwrap().read_raw::<u8>().unwrap(),
            [3; HEADER_TARGET_ELEMENTS]
        ),
        HeaderReclamation::ReplaceDataset => assert_eq!(
            file.dataset("target").unwrap().read_raw::<u8>().unwrap(),
            [17; HEADER_TARGET_ELEMENTS]
        ),
        HeaderReclamation::EditDatasetAttribute => assert_eq!(
            file.dataset("target")
                .unwrap()
                .attr("changed")
                .unwrap()
                .read_scalar::<i32>()
                .unwrap(),
            17
        ),
        HeaderReclamation::RebuildGroup => {
            assert_eq!(
                file.group("group")
                    .unwrap()
                    .attr("changed")
                    .unwrap()
                    .read_scalar::<i32>()
                    .unwrap(),
                17
            );
            assert_eq!(
                file.dataset("group/child0")
                    .unwrap()
                    .read_raw::<i32>()
                    .unwrap(),
                [0; 4]
            );
        }
    }
}

const HEADER_TARGET_ELEMENTS: usize = 256;

#[rstest]
#[case::plain(4_096, 0)]
#[case::userblock(4_096, 4_096)]
#[case::larger_pages(8_192, 8_192)]
fn nonpersistent_page_staged_edits_alternate_with_c_edits(
    #[case] page_size: u64,
    #[case] userblock: u64,
    #[values(false, true)] c_origin: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nonpersistent_page.h5");
    write_nonpersistent_page_origin(&path, page_size, userblock, c_origin);
    let original = std::fs::read(&path).unwrap();
    add_pure_page_dataset(&path);
    edit_page_with_libhdf5(&path);

    let file = File::open(&path).unwrap();
    let old_eoa = file.superblock().eof_address().get();
    let old_raw = file_space::raw_extents(&file, "keep");
    assert_eq!(
        file.dataset("from_c").unwrap().read::<u8>().unwrap(),
        [13; 64]
    );
    assert_eq!(
        file.dataset("alias").unwrap().read::<u8>().unwrap(),
        [7; 64]
    );
    drop(file);
    replace_and_delete_page_datasets(&path);
    assert_pure_page_edit(&path, page_size, userblock, &original, old_eoa, &old_raw);
    assert_c_page_edit(&path, page_size);
}

/// Writes matching datasets and a group attribute through either writer.
fn write_nonpersistent_page_origin(path: &Path, page_size: u64, userblock: u64, c_origin: bool) {
    if c_origin {
        page_publication::write_origin(path, page_size, userblock);
    } else {
        let mut builder = FileBuilder::new();
        builder
            .with_file_space_settings(
                FileSpaceSettings::page()
                    .with_page_size(FileSpacePageSize::try_from(page_size).unwrap()),
            )
            .with_userblock(UserblockSize::try_from(userblock).unwrap());
        for (name, value) in [("keep", 7), ("replace", 3), ("remove", 5)] {
            builder.create_dataset(name).with_data::<u8>(&[value; 64]);
        }
        let group = builder.create_group("group");
        group.set_attr("attribute", AttrValue::I32(9));
        builder.write(path).unwrap();
    }
    if userblock != 0 {
        let mut bytes = std::fs::read(path).unwrap();
        bytes[..userblock as usize].fill(0xA5);
        std::fs::write(path, bytes).unwrap();
    }
}

/// Commits `added` with hdf5-pure for the libhdf5 editing session to read.
fn add_pure_page_dataset(path: &Path) {
    let file = session::open_rw(path).unwrap();
    file.root()
        .create_dataset("added", |dataset| {
            dataset.with_data::<u8>(&[9; 64]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(file);
}

/// Replaces `added` with `from_c` and creates hard and soft links through libhdf5.
fn edit_page_with_libhdf5(path: &Path) {
    let c_file = libhdf5::File::open_rw(path).unwrap();
    assert_eq!(
        c_file.dataset("added").unwrap().read_raw::<u8>().unwrap(),
        [9; 64]
    );
    assert_eq!(
        c_file.dataset("keep").unwrap().read_raw::<u8>().unwrap(),
        [7; 64]
    );
    c_file.unlink("added").unwrap();
    c_file
        .new_dataset::<u8>()
        .shape(64)
        .create("from_c")
        .unwrap()
        .write_raw(&[13; 64])
        .unwrap();
    c_file.link_hard("keep", "alias").unwrap();
    c_file.link_soft("/keep", "soft").unwrap();
    c_file.close().unwrap();
}

/// Commits dataset replacement, deletion, and creation with hdf5-pure.
fn replace_and_delete_page_datasets(path: &Path) {
    let file = session::open_rw(path).unwrap();
    file.root().delete("remove").unwrap();
    file.dataset("replace")
        .unwrap()
        .write_staged(|dataset| {
            dataset.with_data::<u8>(&[17; 64]);
        })
        .unwrap();
    file.root()
        .create_dataset("second", |dataset| {
            dataset.with_data::<u8>(&[19; 64]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(file);
}

/// Checks appended placement, preserved bytes, and file-space settings after a staged commit.
fn assert_pure_page_edit(
    path: &Path,
    page_size: u64,
    userblock: u64,
    original: &[u8],
    old_eoa: u64,
    old_raw: &[Range<u64>],
) {
    let after = std::fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    assert_eq!(file.superblock().base_address().get(), userblock);
    assert_eq!(
        (file.superblock().eof_address().get() - userblock) % page_size,
        0
    );
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(info.strategy(), FileSpaceStrategy::Page);
    assert_eq!(info.page_size().unwrap().get(), page_size);
    assert!(!info.persist());
    assert!(info.manager_addrs().is_empty());
    assert_eq!(file.persisted_free_sections().unwrap(), None);
    assert_eq!(file.dataset("keep").unwrap().read::<u8>().unwrap(), [7; 64]);
    assert_eq!(
        file.dataset("alias").unwrap().read::<u8>().unwrap(),
        [7; 64]
    );
    assert_eq!(
        file.dataset("from_c").unwrap().read::<u8>().unwrap(),
        [13; 64]
    );
    assert_eq!(
        file.dataset("replace").unwrap().read::<u8>().unwrap(),
        [17; 64]
    );
    assert_eq!(
        file.dataset("second").unwrap().read::<u8>().unwrap(),
        [19; 64]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.group("group").unwrap().attrs().unwrap())
            .get("attribute"),
        Some(&AttrValue::I32(9))
    );
    assert_eq!(file_space::raw_extents(&file, "keep"), old_raw);
    let boundary = (old_eoa - userblock).next_multiple_of(page_size) + userblock;
    assert!(
        file_space::raw_extents(&file, "second")
            .iter()
            .all(|extent| extent.start >= boundary)
    );
    drop(file);
    assert_eq!(
        &after[..userblock as usize],
        &original[..userblock as usize]
    );
    assert!(
        !after
            .windows(4)
            .any(|window| window == free_space::SIGNATURE
                || window == free_space::SECTIONS_SIGNATURE)
    );
    paged::assert_pages_homogeneous(path, page_size, &["replace", "second"]);
}

/// Checks datasets, links, attributes, and file-space settings through libhdf5.
fn assert_c_page_edit(path: &Path, page_size: u64) {
    let c_file = libhdf5::File::open(path).unwrap();
    assert!(!c_file.link_exists("remove"));
    assert!(!c_file.link_exists("added"));
    assert_eq!(
        c_file.dataset("keep").unwrap().read_raw::<u8>().unwrap(),
        [7; 64]
    );
    assert_eq!(
        c_file.dataset("alias").unwrap().read_raw::<u8>().unwrap(),
        [7; 64]
    );
    assert_eq!(
        c_file.dataset("soft").unwrap().read_raw::<u8>().unwrap(),
        [7; 64]
    );
    assert_eq!(
        c_file.dataset("from_c").unwrap().read_raw::<u8>().unwrap(),
        [13; 64]
    );
    assert_eq!(
        c_file.dataset("replace").unwrap().read_raw::<u8>().unwrap(),
        [17; 64]
    );
    assert_eq!(
        c_file.dataset("second").unwrap().read_raw::<u8>().unwrap(),
        [19; 64]
    );
    assert_eq!(
        c_file
            .group("group")
            .unwrap()
            .attr("attribute")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        9
    );
    assert_eq!(
        c_file.fcpl().unwrap().get_file_space_strategy().unwrap(),
        CStrategy::FreeSpaceManager {
            paged: true,
            persist: false,
            threshold: 1
        }
    );
    assert_eq!(
        c_file.fcpl().unwrap().get_file_space_page_size().unwrap(),
        page_size
    );
}
