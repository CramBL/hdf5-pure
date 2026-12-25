use alloc::sync::Arc;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::TraversalLimit;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_metadata::__private::superblock::LocatedSuperblock;
use rstest::rstest;

use super::super::*;
use crate::source::{BytesSource, Source};

#[rstest]
#[case::reuse(true)]
#[case::read_again(false)]
fn planning_consumes_discovery_headers(#[case] reuse: bool) {
    let mut builder = FileBuilder::new();
    builder.set_attr("root", AttrValue::I32(5));
    let mut group = GroupBuilder::new("g");
    group.set_attr("group", AttrValue::I32(7));
    group
        .create_dataset("a")
        .with_unallocated_storage(Datatype::i32(), &[4])
        .set_attr("dataset", AttrValue::I32(11));
    builder.add_group(group.finish());
    let reads = Arc::new(AtomicUsize::new(0));
    let file = File::from_source(CountedSource {
        bytes: BytesSource::new(builder.finish().unwrap()),
        reads: Arc::clone(&reads),
    })
    .unwrap();
    let objects = SourceObjects::discover(&file, &BTreeSet::new(), REPACK_BUDGET).unwrap();
    if !reuse {
        objects.release_headers();
    }
    let source = RepackSource { file, objects };
    reads.store(0, Ordering::Relaxed);
    for index in 0..source.len() {
        drop(source.load(index).unwrap());
    }
    assert_eq!(source.len(), 3);
    assert_eq!(reads.load(Ordering::Relaxed), if reuse { 0 } else { 9 });
    reads.store(0, Ordering::Relaxed);
    for index in 0..source.len() {
        drop(source.load(index).unwrap());
    }
    assert_eq!(reads.load(Ordering::Relaxed), 9);
}

#[rstest]
#[case::objects(TraversalBudget::new(3, 3), TraversalLimit::Objects, 3)]
#[case::links(TraversalBudget::new(4, 2), TraversalLimit::Links, 2)]
fn a_repack_past_its_budget_reports_the_limit_it_exceeds(
    #[case] budget: TraversalBudget,
    #[case] limit: TraversalLimit,
    #[case] maximum: usize,
) {
    let err = stage(&budget_source(), &RepackOptions::new(), budget)
        .map(|_| ())
        .unwrap_err();
    let Error::TraversalLimitExceeded {
        limit: exceeded,
        maximum: allowed,
    } = err
    else {
        panic!("expected TraversalLimitExceeded, got {err:?}");
    };
    assert_eq!((exceeded, allowed), (limit, maximum));
}

#[test]
fn a_repack_within_its_budget_stages_every_object() {
    let bytes = stage(
        &budget_source(),
        &RepackOptions::new(),
        TraversalBudget::new(4, 3),
    )
    .unwrap()
    .finish()
    .unwrap();
    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(file.group("g").unwrap().datasets().unwrap(), ["a", "b"]);
    assert_eq!(file.dataset("g/a").unwrap().read::<i32>().unwrap(), [1]);
    assert_eq!(file.dataset("g/b").unwrap().read::<i32>().unwrap(), [2]);
}

#[test]
fn a_repack_rejects_a_root_that_is_not_a_group() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("plain").with_data::<i32>(&[1]);
    let mut bytes = builder.finish().unwrap();
    let dataset = File::from_bytes(bytes.clone())
        .unwrap()
        .dataset("plain")
        .unwrap()
        .header_address()
        .unwrap();
    let LocatedSuperblock {
        address,
        mut superblock,
        ..
    } = hdf5_pure_metadata::__private::superblock::read(bytes.as_slice()).unwrap();
    assert!(superblock.base_address().is_zero());
    superblock.set_root_group_address(RelativeAddress::new(dataset));
    let rewritten = hdf5_pure_format::__private::write::Superblock::new(&superblock)
        .unwrap()
        .to_bytes()
        .unwrap();
    let at = usize::try_from(address.get()).unwrap();
    bytes[at..at + rewritten.len()].copy_from_slice(&rewritten);

    let err = stage(
        &File::from_bytes(bytes).unwrap(),
        &RepackOptions::new(),
        REPACK_BUDGET,
    )
    .map(|_| ())
    .unwrap_err();

    assert!(
        matches!(&err, Error::NotAGroup(path) if path.is_empty()),
        "{err:?}"
    );
}

#[rstest]
#[case::groups(GroupBuilder::new("g"), vec![])]
#[case::groups_and_a_leaf_dataset(leaf_group(), vec!["leaf"])]
fn a_chain_at_the_depth_bound_repacks_on_a_default_thread_stack(
    #[case] innermost: GroupBuilder,
    #[case] datasets: Vec<&str>,
) {
    let source = chain_source_with(objects::MAX_DEPTH, innermost);
    let bytes = thread::Builder::new()
        .stack_size(DEFAULT_THREAD_STACK)
        .spawn(move || {
            let mut bytes = Vec::new();
            repack_into(&source, &mut bytes, &RepackOptions::new()).unwrap();
            bytes
        })
        .unwrap()
        .join()
        .unwrap();

    let file = File::from_bytes(bytes).unwrap();
    let deepest = file.group(&chain_path(objects::MAX_DEPTH)).unwrap();
    assert_eq!(deepest.groups().unwrap(), Vec::<String>::new());
    assert_eq!(deepest.datasets().unwrap(), datasets);
}

#[rstest]
#[case::groups(GroupBuilder::new("g"))]
#[case::groups_and_a_leaf_dataset(leaf_group())]
fn a_repack_rejects_a_chain_past_the_depth_bound_and_leaves_the_writer_unchanged(
    #[case] innermost: GroupBuilder,
) {
    let mut bytes = WRITER_CONTENT.to_vec();
    let err = repack_into(
        &chain_source_with(objects::MAX_DEPTH + 1, innermost),
        &mut bytes,
        &RepackOptions::new(),
    )
    .unwrap_err();

    let Error::TraversalLimitExceeded { limit, maximum } = err else {
        panic!("expected TraversalLimitExceeded, got {err:?}");
    };
    assert_eq!(
        (limit, maximum),
        (TraversalLimit::Depth, objects::MAX_DEPTH)
    );
    assert_eq!(bytes, WRITER_CONTENT);
}

#[test]
fn a_drop_path_that_shortens_a_chain_brings_it_within_the_depth_bound() {
    let mut bytes = Vec::new();
    repack_into(
        &chain_source(objects::MAX_DEPTH + 1),
        &mut bytes,
        &RepackOptions::new().drop_path(&chain_path(objects::MAX_DEPTH + 1)),
    )
    .unwrap();

    let file = File::from_bytes(bytes).unwrap();
    assert_eq!(
        file.group(&chain_path(objects::MAX_DEPTH))
            .unwrap()
            .groups()
            .unwrap(),
        Vec::<String>::new()
    );
}

#[rstest]
#[case::the_chain("g")]
#[case::inside_the_chain("g/g")]
#[case::the_target("g/g/g/leaf")]
fn a_reference_into_a_dropped_chain_reports_the_path_of_its_target(#[case] dropped: &str) {
    let chain = (1..3).fold(leaf_group().finish(), |inner, _| {
        let mut group = GroupBuilder::new("g");
        group.add_group(inner);
        group.finish()
    });
    let mut builder = FileBuilder::new();
    builder.add_group(chain);
    builder
        .create_dataset("refs")
        .with_path_references(&["g/g/g/leaf"]);
    let source = File::from_bytes(builder.finish().unwrap()).unwrap();

    let err = repack_into(
        &source,
        Vec::new(),
        &RepackOptions::new().drop_path(dropped),
    )
    .unwrap_err();

    let Error::RepackUnsupported(reason) = err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "dataset \"refs\": object reference to dropped object \"g/g/g/leaf\" cannot be repacked"
    );
}

fn chain_source(depth: usize) -> File {
    chain_source_with(depth, GroupBuilder::new("g"))
}

fn chain_path(depth: usize) -> String {
    vec!["g"; depth].join("/")
}

fn chain_source_with(depth: usize, innermost: GroupBuilder) -> File {
    let chain = (1..depth).fold(innermost.finish(), |inner, _| {
        let mut group = GroupBuilder::new("g");
        group.add_group(inner);
        group.finish()
    });
    let mut builder = FileBuilder::new();
    builder.add_group(chain);
    File::from_bytes(builder.finish().unwrap()).unwrap()
}

fn leaf_group() -> GroupBuilder {
    let mut group = GroupBuilder::new("g");
    group.create_dataset("leaf").with_data::<i32>(&[1]);
    group
}

// The root group, `g`, and the two datasets of `g`: four objects and three hard links.
fn budget_source() -> File {
    let mut builder = FileBuilder::new();
    let mut group = builder.create_group("g");
    group.create_dataset("a").with_data::<i32>(&[1]);
    group.create_dataset("b").with_data::<i32>(&[2]);
    builder.add_group(group.finish());
    File::from_bytes(builder.finish().unwrap()).unwrap()
}

struct CountedSource {
    bytes: BytesSource<Vec<u8>>,
    reads: Arc<AtomicUsize>,
}

impl Source for CountedSource {
    fn len(&self) -> u64 {
        self.bytes.len()
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), FormatError> {
        let Self { bytes, reads } = self;
        reads.fetch_add(1, Ordering::Relaxed);
        bytes.read_at(offset, out)
    }
}

// The stack `std::thread` gives a spawned thread on every Tier 1 platform.
const DEFAULT_THREAD_STACK: usize = 2 << 20;

const WRITER_CONTENT: &[u8] = b"held by the caller";
