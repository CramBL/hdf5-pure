//! Native observations of link metadata, attributes, and PAGE chunk arrays.

#![cfg(test)]
use core::num::NonZeroUsize;
use std::path::Path;

use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use rstest::rstest;
use test_util_hdf5::file_space;
use test_util_hdf5::native::creation_order;
use test_util_hdf5::native::creation_order::Indexing;
use test_util_hdf5::native::dense_links;
use test_util_hdf5::native::dense_links::GroupOrder;
use test_util_hdf5::native::exotic_attributes;
use test_util_hdf5::native::file;

use super::test_util::ExoticAttributes;
use crate::ChunkIndex;
use crate::Error;
use crate::File;
use crate::FileBuilder;
use crate::RepackOptions;

#[rstest]
#[case::fixed(false, 128)]
#[case::fixed_paged(false, 2_048)]
#[case::extensible(true, 128)]
#[case::extensible_paged(true, 20_480)]
fn whole_file_page_arrays_match_native_page_buffered_values(
    #[case] unlimited: bool,
    #[case] count: usize,
    #[values(512, 4_096)] page: u64,
    #[values(false, true)] filtered: bool,
    #[values(false, true)] source_backed: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let native_path = directory.path().join("native.h5");
    let destination = directory.path().join("written.h5");
    let page_size = FileSpacePageSize::try_from(page).unwrap();
    let userblock = UserblockSize::try_from(page).unwrap();
    let expected: Vec<_> = (0..count)
        .map(|value| i32::try_from(value).unwrap())
        .collect();
    let native = file::libhdf5_create_page(&native_path, page_size, userblock, true);
    let builder = native.new_dataset::<i32>().chunk([1]);
    let builder = if filtered {
        builder.fletcher32()
    } else {
        builder
    };
    let dataset = if unlimited {
        builder.shape((count..,)).create("values")
    } else {
        builder.shape([count]).create("values")
    }
    .unwrap();
    dataset.write_raw(&expected).unwrap();
    drop(dataset);
    native.close().unwrap();
    let native = file::libhdf5_open_with_page_buffer(
        &native_path,
        NonZeroUsize::new(usize::try_from(2 * page).unwrap()).unwrap(),
    );
    let dataset = native.dataset("values").unwrap();
    assert_eq!(dataset.read_raw::<i32>().unwrap(), expected);
    drop(dataset);
    native.close().unwrap();
    let source = File::open(&native_path).unwrap();
    let input = source.dataset("values").unwrap();
    assert_eq!(input.read::<i32>().unwrap(), expected);
    assert_eq!(
        input.chunk_index().unwrap(),
        Some(if unlimited {
            ChunkIndex::ExtensibleArray
        } else {
            ChunkIndex::FixedArray
        })
    );
    drop(input);
    if source_backed {
        super::repack_to_path(&source, &destination, &RepackOptions::new()).unwrap();
    } else {
        let mut builder = FileBuilder::new();
        builder.with_userblock(userblock).with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_threshold(1)
                .with_page_size(page_size),
        );
        let dataset = builder.create_dataset("values");
        dataset.with_data::<i32>(&expected).with_chunks(&[1]);
        if unlimited {
            dataset.with_maxshape(&[MaxExtent::unlimited()]);
        }
        if filtered {
            dataset.with_fletcher32();
        }
        builder.write(&destination).unwrap();
    }
    source.close().unwrap();
    let native = file::libhdf5_open_with_page_buffer(
        &destination,
        NonZeroUsize::new(usize::try_from(2 * page).unwrap()).unwrap(),
    );
    let dataset = native.dataset("values").unwrap();
    assert_eq!(dataset.shape(), [count]);
    assert_eq!(dataset.chunk().unwrap(), [1]);
    assert_eq!(dataset.read_raw::<i32>().unwrap(), expected);
    assert_eq!(dataset.num_chunks().unwrap(), count);
    drop(dataset);
    native.close().unwrap();
    let file = File::open(&destination).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    assert_eq!(
        dataset.chunk_index().unwrap(),
        Some(if unlimited {
            ChunkIndex::ExtensibleArray
        } else {
            ChunkIndex::FixedArray
        })
    );
    drop(dataset);
    file.close().unwrap();
}

#[rstest]
#[case::compact_empty(0, false, "a compact group's link filters cannot be reproduced")]
#[case::compact(6, false, "a compact group's link filters cannot be reproduced")]
#[case::dense(
    16,
    false,
    "a group's fractal heap uses filters, huge objects, or tiny objects"
)]
#[case::huge(
    12,
    true,
    "a group's fractal heap uses filters, huge objects, or tiny objects"
)]
fn repack_rejects_unsupported_link_storage_before_publication_and_can_drop_it(
    #[case] count: usize,
    #[case] huge: bool,
    #[case] reason: &str,
    #[values(false, true)] streaming: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("source.h5");
    let destination = directory.path().join("repacked.h5");
    let group_path = if huge {
        dense_links::write_huge_inspection_fixture(&path);
        "g"
    } else {
        dense_links::write_filtered_link_fixture(&path, count, (8, 6));
        "filtered"
    };
    let source = if streaming {
        File::open(&path)
    } else {
        File::from_bytes(std::fs::read(&path).unwrap())
    }
    .unwrap();
    let header = source.group(group_path).unwrap().header_address().unwrap();
    let header = hdf5_pure_metadata::__private::object_header::parse(
        &std::fs::read(&path).unwrap(),
        source.access_mode(),
        usize::try_from(header).unwrap(),
        crate::file_writer::WIDTHS,
    )
    .unwrap();
    assert_eq!(
        header
            .messages
            .iter()
            .any(|message| message.msg_type == hdf5_pure_core::MessageType::LINK),
        !huge && count != 0 && count <= 8
    );
    let mut sink = Vec::new();
    let error = super::repack_into(&source, &mut sink, &RepackOptions::new()).unwrap_err();
    assert!(
        matches!(error, Error::RepackUnsupported(ref message) if message == reason),
        "{error:?}"
    );
    assert!(sink.is_empty());
    let error = super::repack_to_path(&source, &destination, &RepackOptions::new()).unwrap_err();
    assert!(
        matches!(error, Error::RepackUnsupported(ref message) if message == reason),
        "{error:?}"
    );
    assert!(!destination.exists());
    super::repack_to_path(
        &source,
        &destination,
        &RepackOptions::new().drop_path(group_path),
    )
    .unwrap();
    source.close().unwrap();
    let native = file::libhdf5_open(&destination);
    assert_eq!(native.member_names().unwrap(), Vec::<String>::new());
    assert_eq!(native.info().unwrap().nlinks, 0);
    native.close().unwrap();
    directory.close().unwrap();
}

#[rstest]
#[case::ordinary((12, 8))]
#[case::one_way((12, 0))]
#[case::always_dense((0, 0))]
fn reconstructed_link_policies_keep_counters_across_edits_and_empty_reconstruction(
    #[case] thresholds: (u32, u32),
    #[values(Indexing::No, Indexing::Yes)] indexing: Indexing,
    #[values("/", "/group")] group_path: &str,
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("source.h5");
    let destination = directory.path().join("repacked.h5");
    let empty = directory.path().join("empty.h5");
    creation_order::write_link_fixture(&path, group_path, 13, indexing, thresholds);
    let source = crate::reader::test_util::open_rw(&path).unwrap();
    source
        .group(group_path)
        .unwrap()
        .delete("link_0000")
        .unwrap();
    source.commit().unwrap();
    let expected_policy = source
        .group(group_path)
        .unwrap()
        .link_phase_change()
        .unwrap();
    let options = RepackOptions::new()
        .with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true)
        }));
    super::repack_to_path(&source, &destination, &options).unwrap();
    source.close().unwrap();
    let file = File::open(&destination).unwrap();
    let group = file.group(group_path).unwrap();
    assert_eq!(group.link_phase_change().unwrap(), expected_policy);
    let mut expected = (1..13)
        .map(|index| (format!("link_{index:04}"), index))
        .collect::<Vec<_>>();
    drop(group);
    file.close().unwrap();
    assert_tracked_links(
        &destination,
        group_path,
        &expected,
        13,
        thresholds.0 == 0,
        indexing,
    );
    let file = crate::reader::test_util::open_rw(&destination).unwrap();
    let group = file.group(group_path).unwrap();
    group.create_group("added").unwrap();
    file.commit().unwrap();
    expected.push(("added".into(), 13));
    drop(group);
    file.close().unwrap();
    assert_tracked_links(&destination, group_path, &expected, 14, true, indexing);
    let file = crate::reader::test_util::open_rw(&destination).unwrap();
    let group = file.group(group_path).unwrap();
    for index in 1..6 {
        group.delete(&format!("link_{index:04}")).unwrap();
    }
    file.commit().unwrap();
    expected.retain(|(_, index)| *index >= 6);
    drop(group);
    file.close().unwrap();
    assert_tracked_links(&destination, group_path, &expected, 14, true, indexing);
    let file = crate::reader::test_util::open_rw(&destination).unwrap();
    let group = file.group(group_path).unwrap();
    group.delete("link_0006").unwrap();
    file.commit().unwrap();
    expected.retain(|(_, index)| *index >= 7);
    drop(group);
    file.close().unwrap();
    assert_tracked_links(
        &destination,
        group_path,
        &expected,
        14,
        thresholds.1 == 0,
        indexing,
    );
    let file = crate::reader::test_util::open_rw(&destination).unwrap();
    let group = file.group(group_path).unwrap();
    for (name, _) in &expected {
        group.delete(name).unwrap();
    }
    file.commit().unwrap();
    drop(group);
    file.close().unwrap();
    assert_tracked_links(
        &destination,
        group_path,
        &[],
        14,
        thresholds.1 == 0,
        indexing,
    );
    let file = File::open(&destination).unwrap();
    super::repack_to_path(&file, &empty, &options).unwrap();
    file.close().unwrap();
    let file = File::open(&empty).unwrap();
    assert_eq!(
        file.group(group_path).unwrap().link_phase_change().unwrap(),
        expected_policy
    );
    file.close().unwrap();
    assert_tracked_links(&empty, group_path, &[], 14, false, indexing);
    let native = file::libhdf5_open(&empty);
    let group = native.group(group_path).unwrap();
    let policy = group.gcpl().unwrap().get_link_phase_change().unwrap();
    assert_eq!((policy.max_compact, policy.min_dense), thresholds);
    assert_eq!(group.info().unwrap().max_corder, 14);
    assert_eq!(group.info().unwrap().nlinks, 0);
    drop(group);
    native.close().unwrap();
    creation_order::add_reference_group(&empty, &format!("{group_path}/native"));
    assert_tracked_links(
        &empty,
        group_path,
        &[("native".into(), 14)],
        15,
        thresholds.0 == 0,
        indexing,
    );
    let native = file::libhdf5_open(&empty);
    let group = native.group(group_path).unwrap();
    assert_eq!(group.info().unwrap().max_corder, 15);
    assert_eq!(dense_links::creation_order_names(&group), ["native"]);
    drop(group);
    native.close().unwrap();
    directory.close().unwrap();
}

fn assert_tracked_links(
    file_path: &Path,
    path: &str,
    expected: &[(String, u64)],
    next: u64,
    dense: bool,
    indexing: Indexing,
) {
    let file = File::open(file_path).unwrap();
    let links = read_links(&file, path);
    assert_eq!(links.creation_order().next_index(), Some(next));
    assert_eq!(links.info().fractal_heap_address().is_some(), dense);
    assert_eq!(links.info().btree_name_index_address().is_some(), dense);
    assert_eq!(
        links.info().indexes_creation_order(),
        matches!(indexing, Indexing::Yes)
    );
    assert_eq!(
        links
            .info()
            .creation_order_index()
            .defined_address()
            .is_some(),
        dense && matches!(indexing, Indexing::Yes)
    );
    let mut observed = links
        .links()
        .iter()
        .map(|link| {
            (
                String::from_utf8(link.name().to_vec()).unwrap(),
                link.creation_order().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    observed.sort_by_key(|(_, index)| *index);
    assert_eq!(observed, expected);
    file.close().unwrap();
    creation_order::assert_link_group(file_path, path, expected, next, indexing, dense);
}

#[rstest]
#[case::compact(6)]
#[case::dense(13)]
fn repack_preserves_complete_link_metadata(
    #[case] count: usize,
    #[values(GroupOrder::Untracked, GroupOrder::Tracked, GroupOrder::Indexed)] order: GroupOrder,
    #[values("/", "group")] group_path: &str,
    #[values(false, true)] drop_child: bool,
    #[values(false, true)] streaming: bool,
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let destination = directory.path().join("repacked.h5");
    dense_links::write_repack_link_fixture(&source_path, order, group_path, count);
    let source = if streaming {
        File::open(&source_path)
    } else {
        File::from_bytes(std::fs::read(&source_path).unwrap())
    }
    .unwrap();
    let before = read_links(&source, group_path);
    let expected_policy = source
        .group(group_path)
        .unwrap()
        .link_phase_change()
        .unwrap();
    let expected_creation = before.creation_order();
    assert_eq!(
        expected_creation.next_index(),
        if matches!(order, GroupOrder::Untracked) {
            None
        } else {
            Some(u64::try_from(count + 1).unwrap())
        }
    );
    assert_eq!(before.info().fractal_heap_address().is_some(), count > 12);
    let mut expected = normalized_links(before);
    if drop_child {
        expected.retain(|link| link.name() != b"child");
    }
    let options = RepackOptions::new()
        .with_file_space_settings(file_space::build_settings(strategy, |managed| {
            managed.with_persistence(true)
        }));
    let options = if drop_child {
        options.drop_path(&format!("{group_path}/child"))
    } else {
        options
    };
    super::repack_to_path(&source, &destination, &options).unwrap();
    source.close().unwrap();
    let file = File::open(&destination).unwrap();
    let after = read_links(&file, group_path);
    assert_eq!(after.creation_order(), expected_creation);
    let dense = count - usize::from(drop_child) > 12;
    assert_eq!(after.info().fractal_heap_address().is_some(), dense);
    assert_eq!(after.info().btree_name_index_address().is_some(), dense);
    assert_eq!(
        after.info().indexes_creation_order(),
        matches!(order, GroupOrder::Indexed)
    );
    assert_eq!(
        after
            .info()
            .creation_order_index()
            .defined_address()
            .is_some(),
        dense && matches!(order, GroupOrder::Indexed)
    );
    assert_eq!(normalized_links(after), expected);
    assert_eq!(
        file.group(group_path).unwrap().link_phase_change().unwrap(),
        expected_policy
    );
    assert_eq!(
        file.group(group_path)
            .unwrap()
            .dataset("soft")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [7, 17]
    );
    file.close().unwrap();
    let native = file::libhdf5_open(&destination);
    let group = native.group(group_path).unwrap();
    assert_eq!(
        group.gcpl().unwrap().get_link_creation_order().unwrap(),
        order.creation_order()
    );
    assert_eq!(
        group
            .gcpl()
            .unwrap()
            .get_link_phase_change()
            .unwrap()
            .max_compact,
        12
    );
    assert_eq!(
        group.info().unwrap().nlinks,
        u64::try_from(count - usize::from(drop_child)).unwrap()
    );
    assert_eq!(
        group.dataset("value").unwrap().read_raw::<i32>().unwrap(),
        [7, 17]
    );
    assert_eq!(
        group.dataset("soft").unwrap().read_raw::<i32>().unwrap(),
        [7, 17]
    );
    let mut names = group.member_names().unwrap();
    names.sort();
    assert_eq!(
        names,
        expected
            .iter()
            .map(|link| String::from_utf8(link.name().to_vec()).unwrap())
            .collect::<Vec<_>>()
    );
    let mut observed = Vec::new();
    group
        .iter_visit_default(|name, info| {
            observed.push((name.to_owned(), info.creation_order));
            Ok(())
        })
        .unwrap();
    observed.sort();
    assert_eq!(
        observed,
        expected
            .iter()
            .map(|link| (
                String::from_utf8(link.name().to_vec()).unwrap(),
                link.creation_order()
                    .map(|index| i64::try_from(index).unwrap())
            ))
            .collect::<Vec<_>>()
    );
    if let Some(next) = expected_creation.next_index() {
        assert_eq!(
            group.info().unwrap().max_corder,
            i64::try_from(next).unwrap()
        );
        let mut creation = expected.iter().collect::<Vec<_>>();
        creation.sort_by_key(|link| link.creation_order());
        assert_eq!(
            dense_links::creation_order_names(&group),
            creation
                .iter()
                .map(|link| String::from_utf8(link.name().to_vec()).unwrap())
                .collect::<Vec<_>>()
        );
    }
    let mut identities = Vec::new();
    for link in &expected {
        if matches!(link.target(), OwnedLinkTarget::Hard { .. }) {
            let name = core::str::from_utf8(link.name()).unwrap();
            let identity = group.loc_info_by_name(name).unwrap().token;
            assert!(
                !identities.contains(&identity),
                "duplicate object identity for {name:?}"
            );
            identities.push(identity);
        }
    }
    drop(group);
    native.close().unwrap();
    directory.close().unwrap();
}

#[test]
fn the_c_library_reads_fresh_exotic_attributes_before_and_after_repack() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("source.h5");
    let dst = dir.path().join("repacked.h5");
    let exotic = ExoticAttributes::new();
    exotic.write(&src);
    exotic_attributes::assert_libhdf5_contents(&src);
    super::repack(&src, &dst, &RepackOptions::new()).unwrap();
    exotic.assert_repacked(&src, &dst);
    exotic_attributes::assert_libhdf5_contents(&dst);
}

fn read_links(file: &File, path: &str) -> GroupLinkStorage {
    let address = PhysicalAddress::new(file.group(path).unwrap().header_address().unwrap());
    file.repack_links_at(address).unwrap().1.unwrap()
}

fn normalized_links(storage: GroupLinkStorage) -> Vec<OwnedLink> {
    let mut links = storage.into_links();
    for link in &mut links {
        if matches!(link.target(), OwnedLinkTarget::Hard { .. }) {
            link.set_hard_target(RelativeAddress::ZERO, OffsetWidth::Eight)
                .unwrap();
        }
    }
    links.sort_by(|a, b| a.name().cmp(b.name()));
    links
}
