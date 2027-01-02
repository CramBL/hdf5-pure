use hdf5_pure::AddressRange;
use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FreeSection;
use hdf5_pure::MessageType;
use hdf5_pure::PhysicalAddress;
use hdf5_pure::UserblockSize;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use libhdf5::types::VarLenUnicode;
use rstest::rstest;

use test_util::widths::Widths;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::oracle::FreeSpaceOracleCheckpoint;
use test_util_hdf5::file_space::persisted::PersistedStrategy;
use test_util_hdf5::native::absence;
use test_util_hdf5::reader::ReadBackend;
use test_util_hdf5::storage;

use super::support;

#[rstest]
#[case::zero(0, 0)]
#[case::userblock(4096, 4096)]
#[case::forward(4096, 8192)]
#[case::backward(4096, 0)]
#[case::inserted_userblock(0, 4096)]
fn relocated_native_sections_use_file_context_conversions(
    #[case] encoded_base: usize,
    #[case] signature: usize,
    #[values(PersistedStrategy::FsmAggr, PersistedStrategy::Page)] strategy: PersistedStrategy,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let original_path = directory.path().join("original.h5");
    let path = directory.path().join("relocated.h5");
    let expected = file_space::write_native_persisted_sections(
        &original_path,
        strategy,
        UserblockSize::try_from(u64::try_from(encoded_base).unwrap()).unwrap(),
    );
    let original = std::fs::read(&original_path).unwrap();
    let mut bytes = vec![0; signature];
    bytes.extend_from_slice(&original[encoded_base..]);
    std::fs::write(&path, &bytes).unwrap();
    let file = backend.open(&path).unwrap();
    assert_eq!(
        file.superblock().base_address().get(),
        u64::try_from(encoded_base).unwrap()
    );
    let report = file.persisted_free_sections().unwrap().unwrap();
    assert_eq!(report.section_count(), expected.len());
    let mut report_sections: Vec<_> = report.sections().copied().collect();
    report_sections.sort_by_key(FreeSection::address);
    for (section, (address, length)) in report_sections.iter().zip(expected) {
        assert_eq!(section.address().get(), address);
        assert_eq!(section.length().get(), length);
        let physical = file.resolve_address(section.address()).unwrap();
        assert_eq!(
            physical,
            PhysicalAddress::new(u64::try_from(signature).unwrap() + address)
        );
        assert_eq!(file.relative_address(physical).unwrap(), section.address());
        assert_eq!(
            file.resolve_address(section.end_address()).unwrap(),
            physical.checked_add(length).unwrap()
        );
    }
    let metadata = storage::file_metadata_extents(&file, &bytes);
    storage::assert_unavailable(&file, &metadata);
    assert_eq!(
        metadata[0].start(),
        file.resolve_address(report.managers()[0].address())
            .unwrap()
    );
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}

#[rstest]
#[case::large_threshold(4_096, false, false, false)]
#[case::maximum_threshold(u64::MAX, false, false, false)]
#[case::cyclic_layout(4_096, true, false, false)]
#[case::aliased_root(4_096, false, false, true)]
#[case::aliased_root_maximum_threshold(u64::MAX, false, false, true)]
#[case::aliased_root_cyclic_layout(4_096, true, false, true)]
#[case::ordinary_threshold(1, false, false, false)]
#[case::tracked_space(4_096, false, true, false)]
#[case::intermediate_threshold(200, false, true, false)]
fn c_written_fixed_width_root_updates_reach_stable_physical_length(
    #[case] threshold: u64,
    #[case] cycle: bool,
    #[case] tracked: bool,
    #[case] alias: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("root-reclamation.h5");
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| fcpl.file_space_strategy(support::fsm_aggr(true, threshold)))
            .create(&path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape([3])
            .create("keep")
            .unwrap()
            .write_raw(&[1, 2, 3])
            .unwrap();
        file.new_attr::<i64>()
            .create("generation")
            .unwrap()
            .write_scalar(&-1)
            .unwrap();
        if tracked {
            let data = vec![7u8; 8_192];
            file.new_dataset::<u8>()
                .shape([8_192])
                .create("hole")
                .unwrap()
                .write_raw(&data)
                .unwrap();
            file.new_dataset::<u8>()
                .shape([8_192])
                .create("guard")
                .unwrap()
                .write_raw(&data)
                .unwrap();
        }
        if alias {
            file.link_hard("/", "root_alias").unwrap();
        }
        if cycle {
            file.create_group("cycle")
                .unwrap()
                .link_hard(".", "again")
                .unwrap();
        }
        file.close().unwrap();
    }
    if tracked {
        let file = File::open_rw(&path).unwrap();
        file.root().delete("hole").unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    }
    let mut roots = Vec::new();
    let mut lengths = Vec::new();
    let mut closed_lengths = Vec::new();
    let mut managers = Vec::new();
    for generation in 0..12 {
        let file = File::open_rw(&path).unwrap();
        file.root()
            .set_attr("generation", AttrValue::I64(generation))
            .unwrap();
        file.commit().unwrap();
        roots.push(file.superblock().root_group_address());
        lengths.push(std::fs::metadata(&path).unwrap().len());
        file.close().unwrap();
        closed_lengths.push(std::fs::metadata(&path).unwrap().len());
        let sections = {
            let writable = File::open_rw(&path).unwrap();
            writable.reusable_free_sections().unwrap()
        };
        let reopened = File::open(&path).unwrap();
        let persisted = reopened.persisted_free_sections().unwrap().unwrap();
        assert_eq!(persisted.section_count(), sections.section_count());
        assert_eq!(persisted.free_bytes(), sections.free_bytes());
        let mut stored_sections: Vec<_> = persisted.sections().copied().collect();
        stored_sections.sort_by_key(FreeSection::address);
        let mut previous_end = 0;
        for (stored, physical) in stored_sections.iter().zip(sections.sections()) {
            let stored_address: RelativeAddress = stored.address();
            let physical_address: PhysicalAddress = physical.address();
            assert_eq!(
                physical_address.get(),
                stored_address.get() + reopened.superblock().base_address().get()
            );
            assert_eq!(physical.length(), stored.length());
            assert!(stored_address.get() >= previous_end);
            previous_end = stored.end_address().get();
            assert!(
                previous_end <= reopened.file_size() - reopened.superblock().base_address().get()
            );
        }
        managers.push(
            reopened
                .file_space_info()
                .unwrap()
                .unwrap()
                .manager_addrs()
                .to_vec(),
        );
        drop(reopened);
        FreeSpaceOracleCheckpoint::observe(&path, "root-reclamation", "updated")
            .unwrap()
            .assert_equal();
        let file = libhdf5::File::open(&path).unwrap();
        assert_eq!(
            file.attr("generation")
                .unwrap()
                .read_scalar::<i64>()
                .unwrap(),
            generation
        );
        assert_eq!(
            file.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
            [1, 2, 3]
        );
        if alias {
            assert_eq!(
                file.group("root_alias")
                    .unwrap()
                    .attr("generation")
                    .unwrap()
                    .read_scalar::<i64>()
                    .unwrap(),
                generation
            );
        }
        if cycle {
            assert!(file.link_exists("cycle/again/again"));
        }
        file.close().unwrap();
    }
    if threshold > 1 {
        assert!(roots[4..].iter().all(|&root| root == roots[4]), "{roots:?}");
        assert!(
            managers[4..].iter().all(|set| set == &managers[4]),
            "{managers:?}"
        );
    }
    assert!(
        lengths[4..].iter().all(|&len| len == lengths[4]),
        "{lengths:?}"
    );
    assert!(
        closed_lengths[4..]
            .iter()
            .all(|&len| len == closed_lengths[4]),
        "{closed_lengths:?}"
    );
}

#[test]
fn replacing_a_native_root_attribute_preserves_the_aliased_root_and_its_heap() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("aliased-root-attribute.h5");
    let original = "retained by the root alias";
    {
        let file = libhdf5::FileBuilder::new()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| fcpl.file_space_strategy(support::fsm_aggr(true, u64::MAX)))
            .create(&path)
            .unwrap();
        file.new_attr::<VarLenUnicode>()
            .create("label")
            .unwrap()
            .write_scalar(&original.parse::<VarLenUnicode>().unwrap())
            .unwrap();
        file.link_hard("/", "root_alias").unwrap();
        file.new_dataset::<i32>()
            .shape([1])
            .create("keep")
            .unwrap()
            .write_raw(&[42])
            .unwrap();
        file.close().unwrap();
    }
    let before = std::fs::read(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let info = file.file_space_info().unwrap().unwrap();
    assert_eq!(
        (info.strategy(), info.persist(), info.threshold()),
        (FileSpaceStrategy::FsmAggr, true, u64::MAX)
    );
    assert_eq!(file.reusable_free_sections().unwrap().section_count(), 0);
    let superblock = file.superblock();
    let old_root = file
        .resolve_address(superblock.root_group_address())
        .unwrap();
    let mut retained = storage::header_extents(&file, &before, old_root);
    assert!(
        retained
            .iter()
            .all(|extent| extent.end().get() < superblock.eof_address().get())
    );
    let header = hdf5_pure_metadata::__private::object_header::parse_with_base(
        &before,
        AccessMode::ReadOnly,
        usize::try_from(old_root.get()).unwrap(),
        FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        },
        superblock.base_address(),
    )
    .unwrap();
    assert!(
        header
            .messages
            .iter()
            .any(|msg| msg.msg_type == MessageType::ATTRIBUTE)
    );
    let starts = test_util::global_heap::collection_starts(&before);
    let [heap] = starts.as_slice() else {
        panic!("expected one collection, got {starts:?}");
    };
    let heap_at = usize::try_from(*heap).unwrap();
    let heap_len = test_util::bytes::uint_at(
        &before,
        heap_at + 8,
        usize::from(superblock.length_size().get()),
    );
    retained.push(AddressRange::new(PhysicalAddress::new(*heap), heap_len).unwrap());
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["label"],
        AttrValue::VarLenString(original.into())
    );

    file.root().set_attr("label", AttrValue::I64(7)).unwrap();
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    storage::assert_unavailable(&file, &retained);
    file.close().unwrap();

    let after = std::fs::read(&path).unwrap();
    let heap_end = heap_at + usize::try_from(heap_len).unwrap();
    assert_eq!(after[heap_at..heap_end], before[heap_at..heap_end]);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.resolve_address(file.superblock().root_group_address())
            .unwrap(),
        old_root
    );
    assert_eq!(
        storage::root_object_address(&file, &after, "root_alias"),
        old_root
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["label"],
        AttrValue::I64(7)
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.group("root_alias").unwrap().attrs().unwrap())["label"],
        AttrValue::I64(7)
    );
    assert_eq!(file.dataset("keep").unwrap().read::<i32>().unwrap(), [42]);
    storage::assert_unavailable(&file, &retained);
    file.close().unwrap();

    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(file.attr("label").unwrap().read_scalar::<i64>().unwrap(), 7);
    assert_eq!(file.group("/").unwrap().loc_info().unwrap().num_links, 2);
    let alias = file.group("root_alias").unwrap();
    assert_eq!(alias.loc_info().unwrap().num_links, 2);
    assert_eq!(
        alias.attr("label").unwrap().read_scalar::<i64>().unwrap(),
        7
    );
    assert_eq!(
        alias.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        [42]
    );
    assert_eq!(
        file.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        [42]
    );
    drop(alias);
    file.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum RootContent {
    Numeric,
    RootString,
    DatasetString,
}

#[rstest]
#[case::candidate_free(RootContent::Numeric)]
#[case::root_string(RootContent::RootString)]
#[case::dataset_string(RootContent::DatasetString)]
fn deleting_a_native_root_self_link_preserves_live_values_and_heap_bytes(
    #[case] content: RootContent,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("delete-root-self-link.h5");
    let original = "retained string";
    let native = test_util_hdf5::native::file::libhdf5_create_v110(&path);
    native.link_hard("/", "self").unwrap();
    native
        .new_dataset::<i32>()
        .shape([2])
        .create("data")
        .unwrap()
        .write_raw(&[17, 31])
        .unwrap();
    match content {
        RootContent::Numeric => {}
        RootContent::RootString => native
            .new_attr::<VarLenUnicode>()
            .create("label")
            .unwrap()
            .write_scalar(&original.parse::<VarLenUnicode>().unwrap())
            .unwrap(),
        RootContent::DatasetString => native
            .new_dataset::<VarLenUnicode>()
            .shape([1])
            .create("text")
            .unwrap()
            .write_raw(&[original.parse::<VarLenUnicode>().unwrap()])
            .unwrap(),
    }
    assert_eq!(native.loc_info_by_name("/").unwrap().num_links, 2);
    native.close().unwrap();
    let before = std::fs::read(&path).unwrap();
    let collections = test_util::global_heap::collection_ranges(&before, Widths::EIGHT);
    assert_eq!(
        collections.len(),
        usize::from(!matches!(content, RootContent::Numeric))
    );

    let file = File::open_rw(&path).unwrap();
    file.root().delete("self").unwrap();
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    file.close().unwrap();

    let after = std::fs::read(&path).unwrap();
    for collection in collections {
        let bytes =
            usize::try_from(collection.start).unwrap()..usize::try_from(collection.end).unwrap();
        assert_eq!(after[bytes.clone()], before[bytes]);
    }
    let file = File::open(&path).unwrap();
    assert!(file.root().groups().unwrap().is_empty());
    assert_eq!(
        file.dataset("data").unwrap().read::<i32>().unwrap(),
        [17, 31]
    );
    match content {
        RootContent::Numeric => {}
        RootContent::RootString => assert_eq!(
            test_util_hdf5::attr::attrs_map(file.root().attrs().unwrap())["label"],
            AttrValue::VarLenString(original.into())
        ),
        RootContent::DatasetString => {
            assert_eq!(
                file.dataset("text").unwrap().read_string().unwrap(),
                [original]
            );
        }
    }
    file.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(native.loc_info_by_name("/").unwrap().num_links, 1);
    absence::assert_libhdf5_absent(&native.group("self").unwrap_err(), "self");
    assert_eq!(
        native.dataset("data").unwrap().read_raw::<i32>().unwrap(),
        [17, 31]
    );
    match content {
        RootContent::Numeric => {}
        RootContent::RootString => assert_eq!(
            native
                .attr("label")
                .unwrap()
                .read_scalar::<VarLenUnicode>()
                .unwrap()
                .as_str(),
            original
        ),
        RootContent::DatasetString => {
            let text = native
                .dataset("text")
                .unwrap()
                .read_raw::<VarLenUnicode>()
                .unwrap();
            assert_eq!(
                text.iter().map(VarLenUnicode::as_str).collect::<Vec<_>>(),
                [original]
            );
        }
    }
    native.close().unwrap();
}
