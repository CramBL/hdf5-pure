use alloc::sync::Arc;
use core::mem;
use std::path::Path;
use std::sync::Mutex;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MetadataCacheConfig;
use hdf5_pure_core::PhysicalAddress;
use rstest::rstest;
use test_util::global_heap::{MIN_COLLECTION_SIZE, Object};
use test_util_hdf5::global_heap::{self, Fixture, Form};

use super::super::{File, FileAccessProperties};
use crate::edit::open_observed_engine;
use crate::{ContiguousStorage, FileBuilder, Layout, SyncPolicy};

#[rstest]
#[case::group(Edit::Group)]
#[case::numeric_attribute(Edit::Attribute)]
#[case::numeric_overwrite(Edit::Overwrite)]
fn candidate_free_public_commits_skip_unrelated_payload_reads(#[case] edit: Edit) {
    let path = test_util::temp::temp_path("candidate-free-commit-reads.h5");
    let parent = fixture(&path);
    let reads = Arc::new(Mutex::new(Vec::new()));
    let file = open_observed_file(&path, &reads);
    let large = extent(&file, "large");
    assert_eq!(large.length(), u64::try_from(LARGE).unwrap());
    let labels = extent(&file, "labels");
    assert_eq!(labels.length(), 16);
    let old_value = extent(&file, "value");
    assert_eq!(old_value.length(), 4);
    let unrelated = [parent, labels, large];

    reads.lock().unwrap().clear();
    assert_eq!(
        file.dataset("labels").unwrap().read_string().unwrap(),
        ["retained"]
    );
    assert_eq!(
        file.dataset("large")
            .unwrap()
            .read_region::<u8>((0..1,))
            .unwrap(),
        [0x2a]
    );
    let control = mem::take(&mut *reads.lock().unwrap());
    for range in unrelated {
        assert!(control.iter().any(|read| read.overlaps(range)));
    }

    match edit {
        Edit::Group => {
            file.root().create_group("added").unwrap();
        }
        Edit::Attribute => file
            .dataset("value")
            .unwrap()
            .set_attr("a", AttrValue::I64(9))
            .unwrap(),
        Edit::Overwrite => file
            .dataset("value")
            .unwrap()
            .write_staged(|builder| {
                builder.with_data::<i32>(&[11]);
            })
            .unwrap(),
    }
    reads.lock().unwrap().clear();
    file.commit().unwrap();
    let requested = mem::take(&mut *reads.lock().unwrap());
    let bytes = requested.iter().map(|read| read.length()).sum::<u64>();
    assert!(
        (1..=64 * 1024).contains(&bytes),
        "commit requested {bytes} bytes"
    );
    for range in unrelated {
        assert!(
            requested.iter().all(|read| !read.overlaps(range)),
            "commit read {range:?}: {requested:?}"
        );
    }
    if matches!(edit, Edit::Overwrite) {
        assert!(requested.iter().all(|read| !read.overlaps(old_value)));
        assert_eq!(extent(&file, "value"), old_value);
    }
    assert!(!file.has_staged_edits());
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    let dataset = file.dataset("value").unwrap();
    let expected = if matches!(edit, Edit::Overwrite) {
        11
    } else {
        7
    };
    assert_eq!(dataset.read::<i32>().unwrap(), [expected]);
    if matches!(edit, Edit::Attribute) {
        assert_eq!(
            crate::reader::attrs_map(dataset.attrs().unwrap())["a"],
            AttrValue::I64(9)
        );
    } else {
        assert!(dataset.attrs().unwrap().is_empty());
    }
    let groups = file.root().groups().unwrap();
    if matches!(edit, Edit::Group) {
        assert_eq!(groups, ["added"]);
    } else {
        assert!(groups.is_empty());
    }
    assert_eq!(
        file.dataset("labels").unwrap().read_string().unwrap(),
        ["retained"]
    );
    assert_eq!(
        file.dataset("large").unwrap().read::<u8>().unwrap(),
        vec![0x2a; LARGE]
    );
}

#[rstest]
#[case::reference_free(false)]
#[case::stored_root_reference(true)]
fn repeated_public_commits_read_untouched_headers_only_when_needed(#[case] references: bool) {
    let path = test_util::temp::temp_path("reference-walk-commit-reads.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::none());
    let probe = builder.create_dataset("probe");
    if references {
        probe.with_path_references(&[""]);
    } else {
        probe.with_data::<u64>(&[37]);
    }
    builder
        .create_dataset("original")
        .with_data::<i32>(&[23, 29]);
    builder.write(&path).unwrap();

    let reads = Arc::new(Mutex::new(Vec::new()));
    let file = open_observed_file(&path, &reads);
    let addresses = ["probe", "original"]
        .map(|name| PhysicalAddress::new(file.dataset(name).unwrap().header_address().unwrap()));
    // Reading either untouched header starts at its signature.
    let headers = addresses.map(|address| FileRange::new(address, 4).unwrap());
    let payload = extent(&file, "probe");
    assert_eq!(payload.length(), 8);
    let mut root = file.root().header_address().unwrap();
    for index in 0..3 {
        file.root()
            .create_dataset(&format!("added{index}"), |builder| {
                builder.with_data::<i32>(&[index]);
            })
            .unwrap();
        reads.lock().unwrap().clear();
        file.commit().unwrap();
        let requested = mem::take(&mut *reads.lock().unwrap());
        for header in headers {
            assert!(
                requested.iter().all(|read| !read.overlaps(header)),
                "commit {index} and header {header:?}: {requested:?}"
            );
        }
        assert!(
            requested.iter().all(|read| !read.overlaps(payload)),
            "commit {index} and payload {payload:?}: {requested:?}"
        );
        assert!(!file.has_staged_edits());
        let published = file.root().header_address().unwrap();
        assert_eq!(published, root);
        root = published;
    }
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    for (name, address) in ["probe", "original"].into_iter().zip(addresses) {
        assert_eq!(
            file.dataset(name).unwrap().header_address().unwrap(),
            address.get()
        );
    }
    assert_eq!(file.root().header_address().unwrap(), root);
    assert_eq!(
        file.dataset("original").unwrap().read::<i32>().unwrap(),
        [23, 29]
    );
    for index in 0..3 {
        let dataset = file.dataset(&format!("added{index}")).unwrap();
        assert_eq!(dataset.read::<i32>().unwrap(), [index]);
    }
    let probe = file.dataset("probe").unwrap();
    if references {
        let resolved = probe.dereference().unwrap();
        let [crate::Object::Group(target)] = resolved.as_slice() else {
            panic!("expected a reference to the current root: {resolved:?}");
        };
        assert_eq!(target.header_address().unwrap(), root);
    } else {
        assert_eq!(probe.read::<u64>().unwrap(), [37]);
    }
}

fn open_observed_file(path: &Path, reads: &Arc<Mutex<Vec<FileRange>>>) -> File {
    File::from_test_edit_session(
        open_observed_engine(path, Arc::clone(reads)),
        FileAccessProperties::new()
            .with_metadata_cache(MetadataCacheConfig::disabled())
            .with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug)]
enum Edit {
    Group,
    Attribute,
    Overwrite,
}

fn fixture(path: &Path) -> FileRange {
    let mut fixture = Fixture::new();
    let parent = fixture.collection(&[Object::new(7, b"retained")]);
    let labels = Form::ContiguousDataset.messages(
        &mut fixture,
        &global_heap::vlen_string(),
        &global_heap::reference(8, parent, 7),
    );
    fixture.object("labels", labels);
    let large = Form::ContiguousDataset.messages(&mut fixture, &Datatype::u8(), &vec![0x2a; LARGE]);
    fixture.object("large", large);
    let value =
        Form::ContiguousDataset.messages(&mut fixture, &Datatype::i32(), &7_i32.to_le_bytes());
    fixture.object("value", value);
    fixture.write(path);
    FileRange::new(
        PhysicalAddress::new(parent),
        u64::try_from(MIN_COLLECTION_SIZE).unwrap(),
    )
    .unwrap()
}

fn extent(file: &File, name: &str) -> FileRange {
    let Layout::Contiguous {
        storage: ContiguousStorage::Allocated(address),
        size,
    } = file.dataset(name).unwrap().layout().unwrap()
    else {
        panic!("{name} lacks allocated contiguous storage");
    };
    FileRange::new(address, size).unwrap()
}

const LARGE: usize = 1 << 20;
