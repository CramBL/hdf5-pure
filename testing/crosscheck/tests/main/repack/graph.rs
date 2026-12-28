use std::path::Path;

use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::RepackOptions;
use hdf5_pure::TraversalLimit;
use libhdf5::GroupStorageType;
use rstest::rstest;
use test_util_hdf5::assertion;
use test_util_hdf5::fixtures;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::file;

use super::support::WRITER_CONTENT;
use crate::test_util::hard_link_graphs::RepeatedObjectGraph;
use crate::test_util::hard_link_graphs::TreeGraph;

#[test]
fn c_file_repacked_then_read_by_c_library() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_src.h5");
    let dst = dir.path().join("repacked.h5");

    // libhdf5 writes alpha (f64), doomed (i32, to be dropped), and a group
    // grp/beta (i32), using the 1.10+ format.
    {
        let file = libhdf5::File::create(&src).unwrap();
        fixtures::populate_libhdf5_edit_repack_starter(&file, &[7, 8, 9, 10]);
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("doomed")).unwrap();

    // hdf5-pure reads the repacked file: survivors intact, dropped gone.
    let f = File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("alpha").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        f.dataset("grp/beta").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assertion::path_not_found(f.dataset("doomed").unwrap_err(), "doomed");

    // libhdf5 agrees - the real interop proof.
    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        c.dataset("grp/beta").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    absence::assert_libhdf5_absent(&c.dataset("doomed").unwrap_err(), "doomed");
}

/// A drop path reads the way the C library reads a path it is handed: `H5G__component` walks
/// past the separators between two names, so a repeated or a trailing one separates nothing, and
/// `H5G__traverse_real` resolves a `.` component to the group it is already in (`H5Gname.c` and
/// `H5Gtraverse.c`, HDF5 1.14.6). Every spelling below drops the one dataset the C library wrote
/// at `grp/doomed`, and both readers agree on what the output holds.
#[rstest]
#[case::relative("grp/doomed")]
#[case::absolute("/grp/doomed")]
#[case::repeated_separator("grp//doomed")]
#[case::leading_dot("./grp/doomed")]
#[case::interior_dot_and_trailing_separator("grp/./doomed/")]
fn every_spelling_of_a_drop_path_drops_one_object_the_c_library_wrote(#[case] spelling: &str) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("c_drop_spelling.h5");
    let dst = dir.path().join("drop_spelling_repacked.h5");

    {
        let file = libhdf5::File::create(&src).unwrap();
        let grp = file.create_group("grp").unwrap();
        grp.new_dataset::<i32>()
            .shape((2,))
            .create("doomed")
            .unwrap()
            .write(&[7i32, 8])
            .unwrap();
        grp.new_dataset::<i32>()
            .shape((2,))
            .create("kept")
            .unwrap()
            .write(&[1i32, 2])
            .unwrap();
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path(spelling)).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("grp/kept").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
    let err = f.dataset("grp/doomed").unwrap_err();
    assertion::path_not_found(err, "grp/doomed");

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(
        c.dataset("grp/kept").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2]
    );
    absence::assert_libhdf5_absent(&c.dataset("grp/doomed").unwrap_err(), "doomed");
}

#[rstest]
fn a_repack_rejects_a_surviving_alias_or_cycle_before_it_writes(
    #[values(
        RepeatedObjectGraph::AncestorCycle,
        RepeatedObjectGraph::SelfLinked,
        RepeatedObjectGraph::SharedDataset,
        RepeatedObjectGraph::SharedSubgroup
    )]
    graph: RepeatedObjectGraph,
    #[values(RepackCall::Repack, RepackCall::RepackInto, RepackCall::RepackToPath)]
    call: RepackCall,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("graph.h5");
    graph.write(&src);

    let err = call.rejected(&src, &dir.path().join("repacked.h5"), &RepackOptions::new());

    assertion::repack_unsupported(err, REPEATED_OBJECT);
}

#[rstest]
#[case::closing_link_of_a_self_link(
    RepeatedObjectGraph::SelfLinked,
    "g/self",
    vec![("/", vec!["g"]), ("g", vec![])],
    None
)]
#[case::self_link_spelled_through_the_cycle(
    RepeatedObjectGraph::SelfLinked,
    "g/self/self",
    vec![("/", vec!["g"]), ("g", vec![])],
    None
)]
#[case::closing_link_of_an_ancestor_cycle(
    RepeatedObjectGraph::AncestorCycle,
    "g/child/back",
    vec![("/", vec!["g"]), ("g", vec!["child"]), ("g/child", vec![])],
    None
)]
#[case::first_link_to_a_shared_dataset(
    RepeatedObjectGraph::SharedDataset,
    "g/d1",
    vec![("/", vec!["g"]), ("g", vec!["d2"])],
    Some(("g/d2", vec![1, 2, 3]))
)]
#[case::second_link_to_a_shared_dataset(
    RepeatedObjectGraph::SharedDataset,
    "g/d2",
    vec![("/", vec!["g"]), ("g", vec!["d1"])],
    Some(("g/d1", vec![1, 2, 3]))
)]
#[case::first_link_to_a_shared_subgroup(
    RepeatedObjectGraph::SharedSubgroup,
    "g/a/sub",
    vec![("/", vec!["g"]), ("g", vec!["a", "b"]), ("g/a", vec![]), ("g/b", vec!["sub"]), ("g/b/sub", vec!["d"])],
    Some(("g/b/sub/d", vec![4]))
)]
#[case::second_link_to_a_shared_subgroup(
    RepeatedObjectGraph::SharedSubgroup,
    "g/b/sub",
    vec![("/", vec!["g"]), ("g", vec!["a", "b"]), ("g/a", vec!["sub"]), ("g/b", vec![]), ("g/a/sub", vec!["d"])],
    Some(("g/a/sub/d", vec![4]))
)]
fn a_repack_that_drops_the_repeated_link_writes_a_tree_the_c_library_reads(
    #[case] graph: RepeatedObjectGraph,
    #[case] dropped: &str,
    #[case] members: Vec<(&str, Vec<&str>)>,
    #[case] dataset: Option<(&str, Vec<i32>)>,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("graph.h5");
    let dst = dir.path().join("repacked.h5");
    graph.write(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path(dropped)).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    for (group, expected) in members {
        assert_eq!(
            c.group(group).unwrap().member_names().unwrap(),
            expected,
            "{group}"
        );
    }
    if let Some((path, values)) = dataset {
        assert_eq!(c.dataset(path).unwrap().read_raw::<i32>().unwrap(), values);
    }
}

#[rstest]
#[case::root("/", Some("g"))]
#[case::group("g", Some("h"))]
#[case::nested_group("g/h", None)]
fn the_c_library_reads_the_dense_groups_of_a_repack(
    #[case] group_path: &str,
    #[case] subgroup: Option<&str>,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("dense.h5");
    let dst = dir.path().join("repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        let g = file.create_group("g").unwrap();
        let h = g.create_group("h").unwrap();
        for group in [file.as_group().unwrap(), g, h] {
            for value in 0..DENSE_LINKS {
                group
                    .new_dataset::<i32>()
                    .shape((1,))
                    .create(format!("d{value:02}").as_str())
                    .unwrap()
                    .write(&[value])
                    .unwrap();
            }
        }
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let group = c.group(group_path).unwrap();
    assert_eq!(group.info().unwrap().storage_type, GroupStorageType::Dense);
    let mut names = group.member_names().unwrap();
    names.sort();
    assert_eq!(
        names,
        (0..DENSE_LINKS)
            .map(|value| format!("d{value:02}"))
            .chain(subgroup.map(String::from))
            .collect::<Vec<_>>()
    );
    for value in 0..DENSE_LINKS {
        assert_eq!(
            group
                .dataset(&format!("d{value:02}"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![value]
        );
    }
}

#[test]
fn the_c_library_reads_every_dataset_of_a_repacked_wide_tree() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("wide.h5");
    let dst = dir.path().join("repacked.h5");
    TreeGraph::Wide.write(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    TreeGraph::Wide.assert_read_by_c_library(&c.group("g").unwrap());
}

#[rstest]
fn a_repack_of_a_chain_past_the_depth_bound_reports_the_limit_before_it_writes(
    #[values(RepackCall::Repack, RepackCall::RepackInto, RepackCall::RepackToPath)]
    call: RepackCall,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("deep.h5");
    TreeGraph::DeepChain.write(&src);

    let err = call.rejected(&src, &dir.path().join("repacked.h5"), &RepackOptions::new());

    let Error::TraversalLimitExceeded { limit, maximum } = err else {
        panic!("expected TraversalLimitExceeded, got {err:?}");
    };
    assert_eq!((limit, maximum), (TraversalLimit::Depth, MAX_REPACK_DEPTH));
}

#[test]
fn a_repack_that_drops_a_deep_chain_writes_the_rest_for_the_c_library() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("deep.h5");
    let dst = dir.path().join("repacked.h5");
    TreeGraph::DeepChain.write(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("g/g")).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    assert_eq!(c.member_names().unwrap(), vec!["g"]);
    assert_eq!(
        c.group("g").unwrap().member_names().unwrap(),
        Vec::<String>::new()
    );
}

#[test]
fn the_c_library_reads_a_repacked_chain_at_the_depth_bound() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("chain.h5");
    let dst = dir.path().join("repacked.h5");
    {
        let file = file::libhdf5_create_v110(&src);
        (0..MAX_REPACK_DEPTH).fold(file.as_group().unwrap(), |group, _| {
            group.create_group("g").unwrap()
        });
        file.close().unwrap();
    }

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let c = libhdf5::File::open(&dst).unwrap();
    let deepest = (0..MAX_REPACK_DEPTH).fold(c.as_group().unwrap(), |group, _| {
        assert_eq!(group.member_names().unwrap(), vec!["g"]);
        group.group("g").unwrap()
    });
    assert_eq!(deepest.member_names().unwrap(), Vec::<String>::new());
}

#[derive(Clone, Copy, Debug)]
enum RepackCall {
    Repack,
    RepackInto,
    RepackToPath,
}

impl RepackCall {
    fn rejected(self, src: &Path, dst: &Path, options: &RepackOptions) -> Error {
        let err = match self {
            Self::Repack => hdf5_pure::repack(src, dst, options).unwrap_err(),
            Self::RepackInto => {
                let mut bytes = WRITER_CONTENT.to_vec();
                let err = hdf5_pure::repack_into(&File::open(src).unwrap(), &mut bytes, options)
                    .unwrap_err();
                assert_eq!(bytes, WRITER_CONTENT);
                err
            }
            Self::RepackToPath => {
                hdf5_pure::repack_to_path(&File::open(src).unwrap(), dst, options).unwrap_err()
            }
        };
        assert!(!dst.exists(), "a failed repack created {dst:?}");
        err
    }
}

const REPEATED_OBJECT: &str = "the repacked file would hold more than one hard link to one object \
     (an alias or a cycle), which a repack cannot reproduce yet";

// More than the 8 links a group holds in compact storage by default.
const DENSE_LINKS: i32 = 20;

const MAX_REPACK_DEPTH: usize = 128;
