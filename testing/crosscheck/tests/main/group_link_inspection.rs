#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure::{CharacterSet, Error, File as PureFile, IterationOrder, Link, LinkTarget};
use libhdf5::File as CFile;
use libhdf5::GroupStorageType;
use libhdf5::LinkType;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::link_create::CharEncoding;
use libhdf5::{IndexType, IterationOrder as CIterationOrder};
use rstest::rstest;
use test_util_hdf5::native::dense_links::GroupOrder;

#[rstest]
#[case::untracked(GroupOrder::Untracked)]
#[case::tracked(GroupOrder::Tracked)]
#[case::indexed(GroupOrder::Indexed)]
fn generated_groups_have_expected_storage_policy_and_links(#[case] order: GroupOrder) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group.h5");
    test_util_hdf5::native::dense_links::write_inspection_fixture(&path, order);
    let file = CFile::open(&path).unwrap();
    assert_eq!(file.info().unwrap().storage_type, GroupStorageType::Dense);
    test_util_hdf5::native::dense_links::assert_inspection_group(
        &file,
        &format!("compact_{}", order.label()),
        6,
        GroupStorageType::Compact,
        order.creation_order(),
    );
    test_util_hdf5::native::dense_links::assert_inspection_group(
        &file,
        &format!("dense_{}", order.label()),
        2000,
        GroupStorageType::Dense,
        order.creation_order(),
    );
    assert_eq!(
        file.group("filtered").unwrap().info().unwrap().storage_type,
        GroupStorageType::Dense
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::untracked(GroupOrder::Untracked)]
#[case::tracked(GroupOrder::Tracked)]
#[case::indexed(GroupOrder::Indexed)]
fn pure_group_link_and_links_match_libhdf5_across_compact_dense_and_filtered_groups(
    #[case] order: GroupOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("crosscheck_links.h5");
    test_util_hdf5::native::dense_links::write_inspection_fixture(&path, order);

    let cfile = CFile::open(&path).unwrap();
    let compact_name = format!("compact_{}", order.label());
    let dense_name = format!("dense_{}", order.label());
    let expected_compact_by_name = observe_c_links(&cfile, &compact_name, IndexType::Name);
    let expected_dense_by_name = observe_c_links(&cfile, &dense_name, IndexType::Name);
    let expected_filtered_by_name = observe_c_links(&cfile, "filtered", IndexType::Name);
    let expected_compact_by_creation = if matches!(order, GroupOrder::Untracked) {
        None
    } else {
        Some(observe_c_links(
            &cfile,
            &compact_name,
            IndexType::CreationOrder,
        ))
    };
    let expected_dense_by_creation = if matches!(order, GroupOrder::Untracked) {
        None
    } else {
        Some(observe_c_links(
            &cfile,
            &dense_name,
            IndexType::CreationOrder,
        ))
    };
    cfile.close().unwrap();

    let pure = PureFile::open(&path).unwrap();
    for (group_name, expected_by_name, expected_by_creation) in [
        (
            compact_name.as_str(),
            &expected_compact_by_name,
            expected_compact_by_creation.as_deref(),
        ),
        (
            dense_name.as_str(),
            &expected_dense_by_name,
            expected_dense_by_creation.as_deref(),
        ),
    ] {
        let group = pure.group(group_name).unwrap();

        let pure_by_name: Vec<ObservedLink> = group
            .links_in_order(IterationOrder::Name)
            .unwrap()
            .map(|entry| ObservedLink::from_pure(&entry.unwrap()))
            .collect();
        assert_eq!(&pure_by_name, expected_by_name);

        let mut pure_native: Vec<ObservedLink> = group
            .links()
            .unwrap()
            .map(|entry| ObservedLink::from_pure(&entry.unwrap()))
            .collect();
        pure_native.sort_by(|left, right| left.name.cmp(&right.name));
        assert_eq!(&pure_native, expected_by_name);

        match expected_by_creation {
            Some(expected) => {
                let pure_by_creation: Vec<ObservedLink> = group
                    .links_in_order(IterationOrder::CreationOrder)
                    .unwrap()
                    .map(|entry| ObservedLink::from_pure(&entry.unwrap()))
                    .collect();
                assert_eq!(&pure_by_creation, expected);
            }
            None => {
                let err = group
                    .links_in_order(IterationOrder::CreationOrder)
                    .unwrap_err();
                let Error::CreationOrderNotTracked(reported) = err else {
                    panic!("expected CreationOrderNotTracked, got {err:?}");
                };
                assert_eq!(reported, group_name);
            }
        }

        for probe in ["hard", "soft", "external", "utf8_λ", "k69209", "k155448"] {
            let link = group.link(probe).unwrap().unwrap();
            let observed = ObservedLink::from_pure(&link);
            let expected = expected_by_name
                .iter()
                .find(|entry| entry.name == probe)
                .unwrap();
            assert_eq!(&observed, expected);
            if probe == "soft" {
                let LinkTarget::Soft(soft) = link.target() else {
                    panic!("expected soft target, got {:?}", link.target());
                };
                assert_eq!(soft.as_str(), Ok("/target"));
            } else if probe == "external" {
                let LinkTarget::External(external) = link.target() else {
                    panic!("expected external target, got {:?}", link.target());
                };
                assert_eq!(external.filename(), Ok("外部.h5"));
                assert_eq!(external.object_path(), Ok("/目标"));
            }
        }
        assert_eq!(group.link("removed").unwrap(), None);
        assert_eq!(group.link("missing").unwrap(), None);
    }

    let filtered = pure.group("filtered").unwrap();
    let pure_filtered: Vec<ObservedLink> = filtered
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|entry| ObservedLink::from_pure(&entry.unwrap()))
        .collect();
    assert_eq!(pure_filtered, expected_filtered_by_name);
    let filtered_link = filtered.link("link_0007").unwrap().unwrap();
    assert_eq!(filtered_link.name().as_str(), Ok("link_0007"));
    let LinkTarget::Soft(soft) = filtered_link.target() else {
        panic!("expected soft target, got {:?}", filtered_link.target());
    };
    assert_eq!(soft.as_str(), Ok("/target"));
    drop(filtered);

    pure.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn pure_group_link_and_links_match_libhdf5_on_v1_symbol_table_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_links.h5");
    let cfile = libhdf5::FileBuilder::new()
        .with_fapl(|properties| {
            properties.libver_bounds(LibraryVersion::Earliest, LibraryVersion::latest())
        })
        .create(&path)
        .unwrap();
    let group = cfile.create_group("v1_group").unwrap();
    group
        .new_dataset::<i32>()
        .shape(1)
        .create("ds")
        .unwrap()
        .write(&[7i32])
        .unwrap();
    group.create_group("sub").unwrap();
    group
        .commit_datatype("dt", &libhdf5::Datatype::from_type::<i32>().unwrap())
        .unwrap();
    group.link_soft("/v1_group/ds", "soft_ds").unwrap();
    for index in 0..20 {
        group
            .new_dataset::<i32>()
            .shape(1)
            .create(format!("extra_{index:02}").as_str())
            .unwrap()
            .write(&[index])
            .unwrap();
    }
    assert_eq!(
        group.info().unwrap().storage_type,
        GroupStorageType::SymbolTable
    );
    let expected = observe_c_links(&cfile, "v1_group", IndexType::Name);
    drop(group);
    cfile.close().unwrap();

    let pure = PureFile::open(&path).unwrap();
    let v1_group = pure.group("v1_group").unwrap();

    let pure_native: Vec<ObservedLink> = v1_group
        .links()
        .unwrap()
        .map(|entry| ObservedLink::from_pure(&entry.unwrap()))
        .collect();
    assert_eq!(pure_native, expected);

    let pure_by_name: Vec<ObservedLink> = v1_group
        .links_in_order(IterationOrder::Name)
        .unwrap()
        .map(|entry| ObservedLink::from_pure(&entry.unwrap()))
        .collect();
    assert_eq!(pure_by_name, expected);

    let err = v1_group
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    let Error::CreationOrderNotTracked(reported) = err else {
        panic!("expected CreationOrderNotTracked, got {err:?}");
    };
    assert_eq!(reported, "v1_group");

    for probe in ["ds", "sub", "dt", "soft_ds", "extra_15"] {
        let link = v1_group.link(probe).unwrap().unwrap();
        let observed = ObservedLink::from_pure(&link);
        let expected_link = expected.iter().find(|entry| entry.name == probe).unwrap();
        assert_eq!(&observed, expected_link);
        if probe == "soft_ds" {
            let LinkTarget::Soft(soft) = link.target() else {
                panic!("expected soft target, got {:?}", link.target());
            };
            assert_eq!(soft.as_str(), Ok("/v1_group/ds"));
        }
    }
    assert_eq!(v1_group.link("missing").unwrap(), None);

    drop(v1_group);
    pure.close().unwrap();
    dir.close().unwrap();
}

#[derive(Debug, Eq, PartialEq)]
struct ObservedLink {
    name: String,
    kind: ObservedKind,
    creation_order: Option<u64>,
    charset: CharacterSet,
}

#[derive(Debug, Eq, PartialEq)]
enum ObservedKind {
    External,
    Hard,
    Soft,
}

impl ObservedLink {
    fn from_pure(link: &Link) -> Self {
        let kind = match link.target() {
            LinkTarget::Hard => ObservedKind::Hard,
            LinkTarget::Soft(_) => ObservedKind::Soft,
            LinkTarget::External(_) => ObservedKind::External,
            LinkTarget::UserDefined(ud) => panic!("unexpected user-defined link: {ud:?}"),
        };
        Self {
            name: link.name().as_str().unwrap().to_owned(),
            kind,
            creation_order: link.creation_order(),
            charset: link.charset(),
        }
    }
}

fn observe_c_links(file: &CFile, group_path: &str, index: IndexType) -> Vec<ObservedLink> {
    let group = file.group(group_path).unwrap();
    group
        .links(index, CIterationOrder::Increasing)
        .unwrap()
        .into_iter()
        .map(|(name, info)| {
            let kind = match info.link_type {
                LinkType::Hard => ObservedKind::Hard,
                LinkType::Soft => ObservedKind::Soft,
                LinkType::External => ObservedKind::External,
            };
            let charset = match info.char_encoding {
                CharEncoding::Ascii => CharacterSet::Ascii,
                CharEncoding::Utf8 => CharacterSet::Utf8,
            };
            let creation_order = info
                .creation_order
                .map(|value| u64::try_from(value).unwrap());
            let direct = group.link_info(&name).unwrap();
            assert_eq!(direct.link_type, info.link_type);
            assert_eq!(direct.creation_order, info.creation_order);
            assert_eq!(direct.char_encoding, info.char_encoding);
            ObservedLink {
                name,
                kind,
                creation_order,
                charset,
            }
        })
        .collect()
}
