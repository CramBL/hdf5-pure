#![cfg(test)]

use core::hint;
use std::fs;
use std::path::{Path, PathBuf};

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{Error, File, FileBuilder, FormatError, Group, Link, LinkTarget};
use test_util::btree::v1::{self as btree_v1, NodeType};
use test_util::bytes;
use test_util::data_layout;
use test_util::dataspace::{self, Flags};
use test_util::datatype;
use test_util::fractal_heap::{DIRECT_BLOCK_SIGNATURE, INDIRECT_BLOCK_SIGNATURE};
use test_util::image::Image;
use test_util::local_heap::Segment;
use test_util::object_header::v1::Header as V1ObjectHeader;
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v0::Superblock as V0Superblock;
use test_util::symbol_table::{self, Entry};
use test_util::values;
use test_util::widths::Widths;

fn group_links(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let dataset_values = values::noisy_sine_f64(MAX_LINK_COUNT);
    let fixtures: Vec<_> = GroupLayout::VARIANTS
        .iter()
        .map(|&layout| GroupFixture::build(directory.path(), layout, &dataset_values))
        .collect();

    benchmark_lookups(criterion, &fixtures, &dataset_values);
    benchmark_listings(criterion, &fixtures);
    benchmark_early_exit(criterion, &fixtures);
}

fn benchmark_lookups(criterion: &mut Criterion, fixtures: &[GroupFixture], dataset_values: &[f64]) {
    let mut group = criterion.benchmark_group("group_link_lookup");
    group.throughput(Throughput::Elements(1));
    for fixture in fixtures {
        let layout = fixture.layout;
        let target_index = layout.target_index();
        for &backing in StorageBacking::VARIANTS {
            let file = fixture.open(backing);
            let root = file.root();
            for &target in LookupTarget::VARIANTS {
                let case_name = benchmark_case_name!("dataset", layout, backing, target);
                let link_name = target.link_name(target_index);
                assert_lookup_result(
                    &root,
                    target,
                    &link_name,
                    dataset_values[target_index],
                    &case_name,
                );

                group.bench_function(&case_name, |bencher| match target {
                    LookupTarget::Present => {
                        bencher.iter_batched(
                            || (),
                            |()| root.dataset(hint::black_box(&link_name)).unwrap(),
                            BatchSize::SmallInput,
                        );
                    }
                    LookupTarget::Absent => {
                        bencher.iter_batched(
                            || (),
                            |()| root.dataset(hint::black_box(&link_name)).unwrap_err(),
                            BatchSize::SmallInput,
                        );
                    }
                });

                let link_case_name = benchmark_case_name!("link", layout, backing, target);
                assert_link_lookup_result(&root, target, &link_name, &link_case_name);
                group.bench_function(&link_case_name, |bencher| {
                    bencher.iter_batched(
                        || (),
                        |()| root.link(hint::black_box(&link_name)).unwrap(),
                        BatchSize::SmallInput,
                    );
                });
            }
            drop(root);
            file.close().unwrap();
        }
    }
    group.finish();
}

fn benchmark_listings(criterion: &mut Criterion, fixtures: &[GroupFixture]) {
    let mut group = criterion.benchmark_group("group_link_listing");
    for fixture in fixtures {
        let layout = fixture.layout;
        group.throughput(Throughput::Elements(
            u64::try_from(layout.link_count()).unwrap(),
        ));
        let expected_links: Vec<_> = (0..layout.link_count()).map(dataset_link_name).collect();
        for &backing in StorageBacking::VARIANTS {
            let case_name = benchmark_case_name!("datasets", layout, backing);
            let file = fixture.open(backing);
            let root = file.root();
            assert_listing_result(&root, &expected_links, &case_name);

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(|| (), |()| root.datasets().unwrap(), BatchSize::LargeInput);
            });

            let links_case_name = benchmark_case_name!("links", layout, backing);
            assert_links_listing_result(&root, &expected_links, &links_case_name);
            group.bench_function(&links_case_name, |bencher| {
                bencher.iter_batched(
                    || (),
                    |()| {
                        root.links()
                            .unwrap()
                            .collect::<Result<Vec<Link>, Error>>()
                            .unwrap()
                    },
                    BatchSize::LargeInput,
                );
            });
            drop(root);
            file.close().unwrap();
        }
    }
    group.finish();
}

fn benchmark_early_exit(criterion: &mut Criterion, fixtures: &[GroupFixture]) {
    let mut group = criterion.benchmark_group("group_link_early_exit");
    group.throughput(Throughput::Elements(1));
    for fixture in fixtures {
        let layout = fixture.layout;
        let expected_links: Vec<_> = (0..layout.link_count()).map(dataset_link_name).collect();
        for &backing in StorageBacking::VARIANTS {
            let case_name = benchmark_case_name!("links_first", layout, backing);
            let file = fixture.open(backing);
            let root = file.root();
            assert_early_exit_result(&root, &expected_links, &case_name);

            group.bench_function(&case_name, |bencher| {
                bencher.iter_batched(
                    || (),
                    |()| {
                        root.links()
                            .unwrap()
                            .take(1)
                            .collect::<Result<Vec<Link>, Error>>()
                            .unwrap()
                    },
                    BatchSize::SmallInput,
                );
            });
            drop(root);
            file.close().unwrap();
        }
    }
    group.finish();
}

fn assert_lookup_result(
    root: &Group,
    target: LookupTarget,
    link_name: &str,
    expected_value: f64,
    case_name: &str,
) {
    match target {
        LookupTarget::Present => {
            let dataset = root.dataset(link_name).unwrap();
            assert_eq!(
                dataset.read::<f64>().unwrap(),
                vec![expected_value],
                "{case_name} value",
            );
        }
        LookupTarget::Absent => {
            let error = root.dataset(link_name).unwrap_err();
            let Error::Format(FormatError::PathNotFound(actual)) = error else {
                panic!("{case_name}: expected PathNotFound, got {error:?}");
            };
            assert_eq!(actual, link_name, "{case_name} missing path");
        }
    }
}

fn assert_listing_result(root: &Group, expected_links: &[String], case_name: &str) {
    let mut listed = root.datasets().unwrap();
    listed.sort();
    assert_eq!(listed, expected_links, "{case_name} datasets");
}

fn assert_link_lookup_result(root: &Group, target: LookupTarget, link_name: &str, case_name: &str) {
    match target {
        LookupTarget::Present => {
            let link = root.link(link_name).unwrap().unwrap();
            assert_eq!(link.name().as_str(), Ok(link_name), "{case_name} link name");
            assert_eq!(link.target(), &LinkTarget::Hard, "{case_name} link target");
        }
        LookupTarget::Absent => {
            assert_eq!(root.link(link_name).unwrap(), None, "{case_name} absent");
        }
    }
}

fn assert_links_listing_result(root: &Group, expected_links: &[String], case_name: &str) {
    let links: Vec<Link> = root.links().unwrap().collect::<Result<_, _>>().unwrap();
    for link in &links {
        assert_eq!(link.target(), &LinkTarget::Hard, "{case_name} link target");
    }
    let mut listed: Vec<String> = links
        .into_iter()
        .map(|link| link.name().as_str().unwrap().to_owned())
        .collect();
    listed.sort();
    assert_eq!(listed, expected_links, "{case_name} links");
}

fn assert_early_exit_result(root: &Group, expected_links: &[String], case_name: &str) {
    let links: Vec<Link> = root
        .links()
        .unwrap()
        .take(1)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(links.len(), 1, "{case_name} count");
    assert_eq!(
        links[0].target(),
        &LinkTarget::Hard,
        "{case_name} link target"
    );
    let first_name = links[0].name().as_str().unwrap().to_owned();
    assert!(
        expected_links.contains(&first_name),
        "{case_name} unexpected first link {first_name:?}"
    );
}

struct GroupFixture {
    layout: GroupLayout,
    bytes: Vec<u8>,
    path: PathBuf,
}

impl GroupFixture {
    fn build(directory: &Path, layout: GroupLayout, dataset_values: &[f64]) -> Self {
        let bytes = match layout {
            GroupLayout::Compact8 | GroupLayout::Dense256 | GroupLayout::Dense2048 => {
                build_v2_group_bytes(layout.link_count(), dataset_values)
            }
            GroupLayout::SymbolTable64 | GroupLayout::SymbolTable512 => {
                build_symbol_table_group_bytes(layout.link_count(), dataset_values)
            }
        };
        assert_layout_signatures(&bytes, layout);
        let path = directory.join(format!("group_links_{}.h5", layout.case_label()));
        fs::write(&path, &bytes).unwrap();
        Self {
            layout,
            bytes,
            path,
        }
    }

    fn open(&self, backing: StorageBacking) -> File {
        match backing {
            StorageBacking::InMemory => File::from_bytes(self.bytes.clone()).unwrap(),
            StorageBacking::File => {
                let file = File::open(&self.path).unwrap();
                assert_eq!(
                    file.metadata_cache_stats(),
                    None,
                    "{} file open uses uncached metadata",
                    self.layout.case_label(),
                );
                file
            }
        }
    }
}

fn build_v2_group_bytes(link_count: usize, dataset_values: &[f64]) -> Vec<u8> {
    let mut builder = FileBuilder::new();
    for (index, &value) in dataset_values.iter().take(link_count).enumerate() {
        builder
            .create_dataset(&dataset_link_name(index))
            .with_data(&[value]);
    }
    builder.finish().unwrap()
}

fn build_symbol_table_group_bytes(link_count: usize, dataset_values: &[f64]) -> Vec<u8> {
    let mut image = Image::starting_with(&[0; SUPERBLOCK_V0_SIZE]);
    let links: Vec<_> = dataset_values
        .iter()
        .take(link_count)
        .enumerate()
        .map(|(index, &value)| {
            let header_address = append_v1_dataset(&mut image, value);
            (dataset_link_name(index), header_address)
        })
        .collect();

    let heap_names: Vec<_> = core::iter::once("")
        .chain(links.iter().map(|(link_name, _)| link_name.as_str()))
        .collect();
    let mut segment = Segment::of_names(0, &heap_names);
    segment
        .bytes
        .resize(segment.bytes.len().next_multiple_of(ALIGNMENT), 0);
    segment.at = u64::try_from(image.append_aligned(&segment.bytes, ALIGNMENT)).unwrap();
    let heap_address =
        u64::try_from(image.append_aligned(&segment.header(Widths::EIGHT), ALIGNMENT)).unwrap();

    let entries: Vec<_> = links
        .iter()
        .enumerate()
        .map(|(index, (_, header_address))| {
            Entry::new(segment.offset_of(index + 1), *header_address)
        })
        .collect();
    let btree_root_address = append_v1_symbol_table_tree(&mut image, &entries);

    let mut symbol_table_body = Vec::with_capacity(Widths::EIGHT.offset * 2);
    symbol_table_body.extend_from_slice(&btree_root_address.to_le_bytes());
    symbol_table_body.extend_from_slice(&heap_address.to_le_bytes());
    let root_address = u64::try_from(
        image.append_aligned(
            &V1ObjectHeader::new()
                .message(Message::new(MessageType::SYMBOL_TABLE, &symbol_table_body))
                .build(),
            ALIGNMENT,
        ),
    )
    .unwrap();

    let superblock = V0Superblock::new(Widths::EIGHT)
        .root_group(0, root_address)
        .eof_address(u64::try_from(image.as_bytes().len()).unwrap())
        .build();
    assert_eq!(superblock.len(), SUPERBLOCK_V0_SIZE);
    image.place(0, &superblock);
    image.build()
}

fn append_v1_dataset(image: &mut Image, value: f64) -> u64 {
    let raw = value.to_le_bytes();
    let data_address = u64::try_from(image.append_aligned(&raw, ALIGNMENT)).unwrap();
    let header = V1ObjectHeader::new()
        .messages([
            Message::new(
                MessageType::DATASPACE,
                &dataspace::v1(1, Flags::NONE, &[1], None),
            ),
            padded_v1_message(MessageType::DATATYPE, datatype::f64_le()),
            padded_v1_message(
                MessageType::DATA_LAYOUT,
                data_layout::contiguous(data_address, u64::try_from(raw.len()).unwrap()),
            ),
        ])
        .build();
    u64::try_from(image.append_aligned(&header, ALIGNMENT)).unwrap()
}

fn padded_v1_message(kind: MessageType, mut body: Vec<u8>) -> Message {
    body.resize(body.len().next_multiple_of(ALIGNMENT), 0);
    Message::new(kind, &body)
}

fn append_v1_symbol_table_tree(image: &mut Image, entries: &[Entry]) -> u64 {
    assert!(!entries.is_empty());
    let snod_count = entries.len().div_ceil(SYMBOL_NODE_CAPACITY);
    let mut current_level: Vec<_> = partition_ranges(entries.len(), snod_count)
        .map(|(start, end)| {
            let slice = &entries[start..end];
            let mut node = symbol_table::node(slice, Widths::EIGHT);
            node.resize(SYMBOL_NODE_SIZE, 0);
            let address = u64::try_from(image.append_aligned(&node, ALIGNMENT)).unwrap();
            let left_key = if start == 0 {
                0
            } else {
                entries[start - 1].link_name_offset
            };
            let right_key = slice.last().unwrap().link_name_offset;
            BTreeSubtree {
                left_key,
                right_key,
                address,
            }
        })
        .collect();

    let mut level = 0u8;
    loop {
        let node_count = current_level.len().div_ceil(BTREE_CHILD_CAPACITY);
        let level_base = image.as_bytes().len().next_multiple_of(ALIGNMENT);
        let node_address =
            |index: usize| u64::try_from(level_base + index * BTREE_NODE_SIZE).unwrap();

        let next_level: Vec<_> = partition_ranges(current_level.len(), node_count)
            .enumerate()
            .map(|(node_index, (start, end))| {
                let slice = &current_level[start..end];
                let keys: Vec<_> = core::iter::once(slice[0].left_key)
                    .chain(slice.iter().map(|child| child.right_key))
                    .map(|offset| btree_v1::group_key(offset, Widths::EIGHT))
                    .collect();
                let children: Vec<_> = slice.iter().map(|child| child.address).collect();
                let left_sibling = node_index.checked_sub(1).map(node_address);
                let right_sibling =
                    (node_index + 1 < node_count).then(|| node_address(node_index + 1));
                let mut node = btree_v1::node_with_siblings(
                    NodeType::GROUP,
                    level,
                    &keys,
                    &children,
                    left_sibling,
                    right_sibling,
                    Widths::EIGHT,
                );
                node.resize(BTREE_NODE_SIZE, 0);
                let address = u64::try_from(image.append_aligned(&node, ALIGNMENT)).unwrap();
                assert_eq!(address, node_address(node_index));
                BTreeSubtree {
                    left_key: slice[0].left_key,
                    right_key: slice.last().unwrap().right_key,
                    address,
                }
            })
            .collect();

        current_level = next_level;
        if current_level.len() == 1 {
            return current_level[0].address;
        }
        level = level.checked_add(1).unwrap();
    }
}

fn partition_ranges(total: usize, parts: usize) -> impl Iterator<Item = (usize, usize)> {
    let base = total / parts;
    let remainder = total % parts;
    (0..parts).map(move |index| {
        let start = index * base + index.min(remainder);
        let end = start + base + usize::from(index < remainder);
        (start, end)
    })
}

struct BTreeSubtree {
    left_key: u64,
    right_key: u64,
    address: u64,
}

fn assert_layout_signatures(bytes: &[u8], layout: GroupLayout) {
    let label = layout.case_label();
    let direct_blocks = bytes::signature_offsets(bytes, DIRECT_BLOCK_SIGNATURE).len();
    let indirect_blocks = bytes::signature_offsets(bytes, INDIRECT_BLOCK_SIGNATURE).len();
    let symbol_nodes = bytes::signature_offsets(bytes, symbol_table::SIGNATURE).len();
    let btree_v1_nodes = bytes::signature_offsets(bytes, btree_v1::SIGNATURE).len();

    match layout {
        GroupLayout::Compact8 => {
            assert_eq!(direct_blocks, 0, "{label} direct blocks");
            assert_eq!(indirect_blocks, 0, "{label} indirect blocks");
            assert_eq!(symbol_nodes, 0, "{label} symbol table nodes");
            assert_eq!(btree_v1_nodes, 0, "{label} v1 B-tree nodes");
        }
        GroupLayout::Dense256 | GroupLayout::Dense2048 => {
            assert!(
                direct_blocks > 1,
                "{label} spans multiple direct blocks, got {direct_blocks}",
            );
            assert!(
                indirect_blocks >= 1,
                "{label} uses an indirect block, got {indirect_blocks}",
            );
            assert_eq!(symbol_nodes, 0, "{label} symbol table nodes");
            assert_eq!(btree_v1_nodes, 0, "{label} v1 B-tree nodes");
        }
        GroupLayout::SymbolTable64 => {
            assert_eq!(direct_blocks, 0, "{label} direct blocks");
            assert_eq!(indirect_blocks, 0, "{label} indirect blocks");
            assert_eq!(symbol_nodes, 8, "{label} symbol table nodes");
            assert_eq!(btree_v1_nodes, 1, "{label} v1 B-tree nodes");
        }
        GroupLayout::SymbolTable512 => {
            assert_eq!(direct_blocks, 0, "{label} direct blocks");
            assert_eq!(indirect_blocks, 0, "{label} indirect blocks");
            assert_eq!(symbol_nodes, 64, "{label} symbol table nodes");
            assert_eq!(btree_v1_nodes, 3, "{label} v1 B-tree nodes");
        }
    }
}

#[derive(Clone, Copy)]
enum GroupLayout {
    Compact8,
    Dense2048,
    Dense256,
    SymbolTable512,
    SymbolTable64,
}

impl GroupLayout {
    const fn link_count(self) -> usize {
        match self {
            Self::Compact8 => COMPACT_LINK_COUNT,
            Self::Dense256 => DENSE_TYPICAL_LINK_COUNT,
            Self::Dense2048 => DENSE_LARGE_LINK_COUNT,
            Self::SymbolTable64 => SYMBOL_TABLE_TYPICAL_LINK_COUNT,
            Self::SymbolTable512 => SYMBOL_TABLE_LARGE_LINK_COUNT,
        }
    }

    const fn target_index(self) -> usize {
        (self.link_count() * 3) / 4
    }
}

impl WorkloadAxis for GroupLayout {
    const VARIANTS: &'static [Self] = &[
        Self::Compact8,
        Self::Dense256,
        Self::Dense2048,
        Self::SymbolTable64,
        Self::SymbolTable512,
    ];

    fn case_label(self) -> &'static str {
        match self {
            Self::Compact8 => "compact_8",
            Self::Dense256 => "dense_256",
            Self::Dense2048 => "dense_2048",
            Self::SymbolTable64 => "v1_64",
            Self::SymbolTable512 => "v1_512",
        }
    }
}

#[derive(Clone, Copy)]
enum StorageBacking {
    File,
    InMemory,
}

impl WorkloadAxis for StorageBacking {
    const VARIANTS: &'static [Self] = &[Self::InMemory, Self::File];

    fn case_label(self) -> &'static str {
        match self {
            Self::InMemory => "in_memory",
            Self::File => "file",
        }
    }
}

#[derive(Clone, Copy)]
enum LookupTarget {
    Absent,
    Present,
}

impl LookupTarget {
    fn link_name(self, target_index: usize) -> String {
        match self {
            Self::Present => dataset_link_name(target_index),
            Self::Absent => format!("dataset_{target_index:04}_absent"),
        }
    }
}

impl WorkloadAxis for LookupTarget {
    const VARIANTS: &'static [Self] = &[Self::Present, Self::Absent];

    fn case_label(self) -> &'static str {
        match self {
            Self::Present => "present",
            Self::Absent => "absent",
        }
    }
}

fn dataset_link_name(index: usize) -> String {
    format!("dataset_{index:04}")
}

const COMPACT_LINK_COUNT: usize = 8;
const DENSE_TYPICAL_LINK_COUNT: usize = 256;
const DENSE_LARGE_LINK_COUNT: usize = 2_048;
const SYMBOL_TABLE_TYPICAL_LINK_COUNT: usize = 64;
const SYMBOL_TABLE_LARGE_LINK_COUNT: usize = 512;
const MAX_LINK_COUNT: usize = DENSE_LARGE_LINK_COUNT;

// Section `subsec_fmt4_boot_super`, version 4.0, defines the 96-byte version 0 superblock
// with eight-byte offsets and lengths.
const SUPERBLOCK_V0_SIZE: usize = 96;

// Section `subsubsec_fmt4_dataobject_hdr_prefix_one`, version 4.0, aligns version 1 object
// header message bodies to eight bytes.
const ALIGNMENT: usize = 8;

// Section `subsec_fmt4_infra_symboltable`, version 4.0, reserves 2K entries after the
// eight-byte prefix. The version 0 superblock default leaf K is 4.
const SYMBOL_NODE_CAPACITY: usize = 8;
const SYMBOL_NODE_SIZE: usize = 8 + SYMBOL_NODE_CAPACITY * 40;

// Section `subsubsec_fmt4_infra_btrees_v1`, version 4.0, reserves 2K children and 2K+1 keys
// after the 24-byte prefix. The version 0 superblock default internal K is 16.
const BTREE_CHILD_CAPACITY: usize = 32;
const BTREE_NODE_SIZE: usize = 24 + BTREE_CHILD_CAPACITY * 8 + (BTREE_CHILD_CAPACITY + 1) * 8;

benchmark_entry_point!(group_links);
