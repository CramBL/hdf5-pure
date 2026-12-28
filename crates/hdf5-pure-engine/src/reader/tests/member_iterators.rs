use hdf5_pure_core::Datatype;
use test_util_io::{CountingSource as SharedCountingSource, MemorySource, SharedSource};

use super::super::*;
use super::read_counts;
use crate::FileBuilder;
use crate::reader::test_util as reader_test_util;

// -----------------------------------------------------------------------
// Group member iterators (`iter_datasets` / `iter_groups`)
// -----------------------------------------------------------------------

/// Builds root datasets, subgroups with two datasets each, and a committed datatype.
///
/// Names omit zero-padding, so lexical and insertion order differ at two-digit indices.
fn mixed_member_file(datasets: usize, groups: usize) -> Vec<u8> {
    let mut b = FileBuilder::new();
    b.commit_datatype("a_type", Datatype::i32());
    for i in 0..datasets {
        b.create_dataset(&format!("ds{i}"))
            .with_data::<i32>(&[i as i32, -(i as i32)]);
    }
    for i in 0..groups {
        let mut g = b.create_group(&format!("g{i}"));
        g.create_dataset("inner").with_data::<i32>(&[i as i32]);
        g.create_dataset("other").with_data::<i32>(&[-1]);
        b.add_group(g.finish());
    }
    b.finish().expect("write the fixture")
}

#[test]
fn iter_datasets_agrees_with_opening_each_name() {
    let file = File::from_bytes(mixed_member_file(12, 3)).unwrap();

    for group in [file.root(), file.group("g1").unwrap()] {
        let names = group.datasets().unwrap();
        assert!(
            !names.is_empty(),
            "the fixture must have members to compare"
        );

        let iterated: Vec<(String, Dataset)> = group.iter_datasets().unwrap().collect();
        assert_eq!(
            iterated.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
            names,
            "the iterator must yield the members `datasets` lists, in that order"
        );

        for (name, ds) in &iterated {
            let opened = group.dataset(name).unwrap();
            assert_eq!(
                ds.header_address().unwrap(),
                opened.header_address().unwrap(),
                "{name}"
            );
            assert_eq!(ds.shape().unwrap(), opened.shape().unwrap(), "{name}");
            assert_eq!(
                ds.read::<i32>().unwrap(),
                opened.read::<i32>().unwrap(),
                "{name}"
            );
        }
    }
}

#[test]
fn iter_groups_agrees_with_opening_each_name() {
    let file = File::from_bytes(mixed_member_file(4, 5)).unwrap();
    let root = file.root();

    let names = root.groups().unwrap();
    let iterated: Vec<(String, Group)> = root.iter_groups().unwrap().collect();
    assert_eq!(
        iterated.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        names,
        "the iterator must yield the subgroups `groups` lists, in that order"
    );
    assert_eq!(names.len(), 5);

    for (name, group) in &iterated {
        assert_eq!(
            group.header_address().unwrap(),
            root.group(name).unwrap().header_address().unwrap(),
            "{name}"
        );
        let mut inner = group
            .iter_datasets()
            .unwrap()
            .map(|(n, _)| n)
            .collect::<Vec<_>>();
        inner.sort();
        assert_eq!(inner, ["inner", "other"], "{name} must be walkable in turn");
    }
}

// A committed datatype is excluded from both dataset and group iterators.
#[test]
fn the_member_iterators_sort_the_child_kinds_apart() {
    let file = File::from_bytes(mixed_member_file(3, 2)).unwrap();
    let root = file.root();

    let datasets: Vec<String> = root.iter_datasets().unwrap().map(|(n, _)| n).collect();
    let groups: Vec<String> = root.iter_groups().unwrap().map(|(n, _)| n).collect();

    assert_eq!(datasets, ["ds0", "ds1", "ds2"]);
    assert_eq!(groups, ["g0", "g1"]);
    assert_eq!(root.named_datatypes().unwrap(), ["a_type"]);
    assert!(
        !datasets.contains(&"a_type".to_owned()) && !groups.contains(&"a_type".to_owned()),
        "a committed datatype is neither a dataset nor a group"
    );
}

/// Returns bytes read by per-name lookup and by handle iteration for `n` members.
fn member_walk_bytes(n: usize) -> (usize, usize) {
    let mut b = FileBuilder::new();
    for i in 0..n {
        b.create_dataset(&format!("ds{i}"))
            .with_data::<i32>(&[i as i32]);
    }
    let bytes = b.finish().expect("write the fixture");

    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes.clone())));
    let file = File::from_source_with_options(counts.clone(), FileAccessProperties::new()).unwrap();
    let (_, by_name) = read_counts::measure_counted_reads(&counts, || {
        let root = file.root();
        for name in root.datasets().unwrap() {
            root.dataset(&name).unwrap();
        }
    });

    let counts = SharedSource::new(SharedCountingSource::new(MemorySource::new(bytes)));
    let file = File::from_source_with_options(counts.clone(), FileAccessProperties::new()).unwrap();
    let (_, iterated) = read_counts::measure_counted_reads(&counts, || {
        for (_, _ds) in file.root().iter_datasets().unwrap() {}
    });

    (by_name, iterated)
}

#[test]
fn iterating_members_enumerates_the_group_once() {
    let (_, iterated_16) = member_walk_bytes(16);
    let (by_name_64, iterated_64) = member_walk_bytes(64);

    assert!(
        iterated_64 <= 5 * iterated_16,
        "one enumeration plus one header per member is linear, so four times \
         the members must cost about four times the bytes: {iterated_16} -> \
         {iterated_64}"
    );

    assert!(
        iterated_64 < by_name_64,
        "at 64 members the one-enumeration walk should still be the cheaper: \
         {iterated_64} bytes against {by_name_64}"
    );
}

#[test]
fn a_member_handle_carries_the_files_chunk_cache_config() {
    let configured = ChunkCacheConfig::new()
        .with_max_slots(17)
        .with_max_bytes(4096)
        .with_index_cache(false);
    let file = File::from_bytes_with_options(
        mixed_member_file(3, 0),
        FileAccessProperties::new().with_chunk_cache(configured),
    )
    .unwrap();
    let root = file.root();

    let members: Vec<(String, Dataset)> = root.iter_datasets().unwrap().collect();
    assert_eq!(members.len(), 3);
    for (name, ds) in &members {
        assert_eq!(
            ds.chunk_cache_config(),
            root.dataset(name).unwrap().chunk_cache_config(),
            "{name} must resolve its cache the way `dataset` does"
        );
        assert_eq!(
            ds.chunk_cache_config(),
            configured,
            "{name} must carry the configuration the file was opened with"
        );
    }
}

/// Builds root and subgroup children with matching names and a reference to the subgroup.
fn dereferenced_group_file() -> Vec<u8> {
    let mut b = FileBuilder::new();
    b.create_dataset("inner").with_data::<i32>(&[0]);
    let mut root_sub = b.create_group("sub");
    root_sub.create_dataset("x").with_data::<i32>(&[0]);
    b.add_group(root_sub.finish());

    let mut g = b.create_group("g0");
    g.create_dataset("inner").with_data::<i32>(&[1]);
    let mut nested = g.create_group("sub");
    nested.create_dataset("x").with_data::<i32>(&[1]);
    g.add_group(nested.finish());
    b.add_group(g.finish());

    b.create_dataset("refs").with_path_references(&["g0"]);
    b.finish().expect("write the fixture")
}

#[test]
fn members_of_a_dereferenced_group_have_no_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refs.h5");
    std::fs::write(&path, dereferenced_group_file()).unwrap();

    let file = reader_test_util::open_rw(&path).unwrap();
    let mut objects = file.dataset("refs").unwrap().dereference().unwrap();
    let object = objects.remove(0);
    let Object::Group(group) = object else {
        panic!("expected a group, got {object:?}");
    };

    // Writable root objects share these member names.
    let (name, mut member) = group.iter_datasets().unwrap().next().unwrap();
    assert_eq!(name, "inner");
    assert!(
        matches!(
            member.set_attr("tag", AttrValue::I64(1)),
            Err(Error::ReadOnly)
        ),
        "a member of a path-less group must refuse a write, not address `/inner`"
    );

    let (name, subgroup) = group.iter_groups().unwrap().next().unwrap();
    assert_eq!(name, "sub");
    assert!(
        matches!(
            subgroup.set_attr("tag", AttrValue::I64(1)),
            Err(Error::ReadOnly)
        ),
        "and so must a subgroup of one, not address `/sub`"
    );
}

// Subgroup members must retain their full root-relative paths.
#[test]
fn a_member_handle_resolves_to_its_own_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("members.h5");
    std::fs::write(&path, mixed_member_file(2, 2)).unwrap();

    let file = reader_test_util::open_rw(&path).unwrap();
    let group = file.group("g1").unwrap();
    let (name, mut ds) = group
        .iter_datasets()
        .unwrap()
        .find(|(n, _)| n == "inner")
        .expect("g1/inner");
    assert_eq!(name, "inner");
    ds.set_attr("tag", AttrValue::I64(7)).unwrap();
    file.commit().unwrap();
    // Windows holds the write lock until the session is dropped.
    drop(ds);
    drop(group);
    drop(file);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("g1/inner")
            .unwrap()
            .attrs()
            .unwrap()
            .get("tag")
            .and_then(AttrValue::as_i64),
        Some(7),
        "the attribute must land on the member the handle came from"
    );
    assert!(
        !file
            .dataset("g0/inner")
            .unwrap()
            .attrs()
            .unwrap()
            .contains_key("tag"),
        "and on no other group's member of the same name"
    );
}
