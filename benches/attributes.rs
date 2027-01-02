#![cfg(test)]

extern crate alloc;

use alloc::collections::BTreeMap;
use core::hint;
use std::fs;
use std::path::{Path, PathBuf};

use benchmark_util::{WorkloadAxis, benchmark_case_name, benchmark_entry_point};
use criterion::{BatchSize, Criterion, Throughput};
use hdf5_pure::{
    AttrValue, CharacterSet, Dataspace, Datatype, File, FileBuilder, Group, StringPadding,
    VariableLengthType,
};
use test_util::btree::v2 as btree_v2;
use test_util::bytes;
use test_util::fractal_heap::{self, DIRECT_BLOCK_SIGNATURE, INDIRECT_BLOCK_SIGNATURE};
use test_util::global_heap;
use test_util::object_header::v2 as object_header_v2;
use test_util::values::{self, Xorshift64};

fn attributes(criterion: &mut Criterion) {
    let directory = tempfile::tempdir().unwrap();
    let scalar_ints = generate_scalar_ints(MAX_ATTRIBUTE_COUNT);
    let vlen_strings = generate_vlen_strings(MAX_ATTRIBUTE_COUNT);
    let large_payload_values =
        values::noisy_sine_f64(LARGE_PAYLOAD_ELEMENTS + LARGE_PAYLOAD_ATTRIBUTE_COUNT);
    let fixtures: Vec<_> = AttributeWorkload::VARIANTS
        .iter()
        .map(|&workload| {
            AttributeFixture::build(
                directory.path(),
                workload,
                &scalar_ints,
                &vlen_strings,
                &large_payload_values,
            )
        })
        .collect();

    benchmark_listings(criterion, &fixtures);
    benchmark_lookups(criterion, &fixtures);
}

fn benchmark_listings(criterion: &mut Criterion, fixtures: &[AttributeFixture]) {
    let mut group = criterion.benchmark_group("attribute_listing");
    for fixture in fixtures {
        let workload = fixture.workload;
        for &backing in StorageBacking::VARIANTS {
            let file = fixture.open(backing);
            let root = file.root();

            let collect_attrs = || {
                root.attrs()
                    .unwrap()
                    .map(|attr| {
                        let attr = attr.unwrap();
                        (attr.name().to_owned(), attr.value().unwrap())
                    })
                    .collect::<BTreeMap<String, AttrValue>>()
            };
            let attrs_case_name = benchmark_case_name!("attrs", workload, backing);
            assert_eq!(
                collect_attrs(),
                fixture.expected_attrs,
                "{attrs_case_name} attrs",
            );
            group.throughput(workload.attrs_throughput());
            group.bench_function(&attrs_case_name, |bencher| {
                bencher.iter_batched(|| (), |()| collect_attrs(), workload.attrs_batch_size());
            });

            let collect_datatypes = || {
                root.attrs()
                    .unwrap()
                    .map(|attr| {
                        let attr = attr.unwrap();
                        (attr.name().to_owned(), attr.datatype().clone())
                    })
                    .collect::<BTreeMap<String, Datatype>>()
            };
            let datatypes_case_name = benchmark_case_name!("attr_datatypes", workload, backing);
            assert_eq!(
                collect_datatypes(),
                fixture.expected_datatypes,
                "{datatypes_case_name} attr_datatypes",
            );
            group.throughput(Throughput::Elements(
                u64::try_from(workload.attribute_count()).unwrap(),
            ));
            group.bench_function(&datatypes_case_name, |bencher| {
                bencher.iter_batched(
                    || (),
                    |()| collect_datatypes(),
                    workload.datatypes_batch_size(),
                );
            });

            drop(root);
            file.close().unwrap();
        }
    }
    group.finish();
}

fn benchmark_lookups(criterion: &mut Criterion, fixtures: &[AttributeFixture]) {
    let mut group = criterion.benchmark_group("attribute_lookup");
    group.throughput(Throughput::Elements(1));
    for fixture in fixtures {
        let workload = fixture.workload;
        let target_index = workload.target_index();
        for &backing in StorageBacking::VARIANTS {
            let file = fixture.open(backing);
            let root = file.root();
            for &target in LookupTarget::VARIANTS {
                let case_name = benchmark_case_name!("attr_value", workload, backing, target);
                let attr_name = target.attribute_name(target_index);
                assert_lookup_result(&root, fixture, target, &attr_name, &case_name);

                group.bench_function(&case_name, |bencher| match target {
                    LookupTarget::Present => {
                        bencher.iter_batched(
                            || (),
                            |()| {
                                root.attr(hint::black_box(&attr_name))
                                    .unwrap()
                                    .unwrap()
                                    .value()
                                    .unwrap()
                            },
                            BatchSize::SmallInput,
                        );
                    }
                    LookupTarget::Absent => {
                        bencher.iter_batched(
                            || (),
                            |()| root.attr(hint::black_box(&attr_name)).unwrap(),
                            BatchSize::SmallInput,
                        );
                    }
                });
            }
            drop(root);
            file.close().unwrap();
        }
    }
    group.finish();
}

fn assert_lookup_result(
    root: &Group,
    fixture: &AttributeFixture,
    target: LookupTarget,
    attr_name: &str,
    case_name: &str,
) {
    match target {
        LookupTarget::Present => {
            let attribute = root.attr(attr_name).unwrap().unwrap();
            assert_eq!(
                attribute.datatype(),
                &fixture.workload.expected_datatype(),
                "{case_name} datatype",
            );
            assert_eq!(
                attribute.dataspace(),
                &fixture.workload.expected_dataspace(),
                "{case_name} dataspace",
            );
            assert_eq!(
                attribute.value().unwrap(),
                fixture.expected_attrs[attr_name],
                "{case_name} value",
            );
        }
        LookupTarget::Absent => {
            if let Some(attribute) = root.attr(attr_name).unwrap() {
                panic!("{case_name}: expected absent attribute, got {attribute:?}");
            }
        }
    }
}

struct AttributeFixture {
    workload: AttributeWorkload,
    bytes: Vec<u8>,
    path: PathBuf,
    expected_attrs: BTreeMap<String, AttrValue>,
    expected_datatypes: BTreeMap<String, Datatype>,
}

impl AttributeFixture {
    fn build(
        directory: &Path,
        workload: AttributeWorkload,
        scalar_ints: &[i64],
        vlen_strings: &[String],
        large_payload_values: &[f64],
    ) -> Self {
        let mut builder = FileBuilder::new();
        let expected_datatype = workload.expected_datatype();
        if matches!(workload, AttributeWorkload::DenseCommitted256) {
            builder.commit_datatype(COMMITTED_DATATYPE_NAME, expected_datatype.clone());
        }

        let mut expected_attrs = BTreeMap::new();
        let mut expected_datatypes = BTreeMap::new();
        for index in 0..workload.attribute_count() {
            let attr_name = attribute_name(index);
            let value = match workload {
                AttributeWorkload::CompactInt8
                | AttributeWorkload::DenseInt256
                | AttributeWorkload::DenseInt2048
                | AttributeWorkload::DenseCommitted256 => AttrValue::I64(scalar_ints[index]),
                AttributeWorkload::CompactVlen8
                | AttributeWorkload::DenseVlen256
                | AttributeWorkload::DenseVlen2048 => {
                    AttrValue::VarLenString(vlen_strings[index].clone())
                }
                AttributeWorkload::DenseLargePayload64 => AttrValue::F64Array(
                    large_payload_values[index..index + LARGE_PAYLOAD_ELEMENTS].to_vec(),
                ),
            };
            if matches!(workload, AttributeWorkload::DenseCommitted256) {
                builder.set_attr_committed(&attr_name, value.clone(), COMMITTED_DATATYPE_NAME);
            } else {
                builder.set_attr(&attr_name, value.clone());
            }
            expected_attrs.insert(attr_name.clone(), value);
            expected_datatypes.insert(attr_name, expected_datatype.clone());
        }

        let bytes = builder.finish().unwrap();
        assert_layout_signatures(&bytes, workload);
        let path = directory.join(format!("attributes_{}.h5", workload.case_label()));
        fs::write(&path, &bytes).unwrap();
        Self {
            workload,
            bytes,
            path,
            expected_attrs,
            expected_datatypes,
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
                    self.workload.case_label(),
                );
                file
            }
        }
    }
}

fn assert_layout_signatures(bytes: &[u8], workload: AttributeWorkload) {
    let label = workload.case_label();
    let heap_headers = bytes::signature_offsets(bytes, fractal_heap::SIGNATURE).len();
    let direct_blocks = bytes::signature_offsets(bytes, DIRECT_BLOCK_SIGNATURE).len();
    let indirect_blocks = bytes::signature_offsets(bytes, INDIRECT_BLOCK_SIGNATURE).len();
    let btree_headers = bytes::signature_offsets(bytes, btree_v2::SIGNATURE).len();
    let global_heaps = bytes::signature_offsets(bytes, global_heap::SIGNATURE).len();
    let object_headers = bytes::signature_offsets(bytes, object_header_v2::SIGNATURE).len();

    match workload {
        AttributeWorkload::CompactInt8 | AttributeWorkload::CompactVlen8 => {
            assert_eq!(heap_headers, 0, "{label} fractal heap headers");
            assert_eq!(direct_blocks, 0, "{label} direct blocks");
            assert_eq!(indirect_blocks, 0, "{label} indirect blocks");
            assert_eq!(btree_headers, 0, "{label} v2 B-tree headers");
        }
        AttributeWorkload::DenseInt256
        | AttributeWorkload::DenseInt2048
        | AttributeWorkload::DenseVlen256
        | AttributeWorkload::DenseVlen2048
        | AttributeWorkload::DenseLargePayload64
        | AttributeWorkload::DenseCommitted256 => {
            assert_eq!(heap_headers, 1, "{label} fractal heap headers");
            assert!(
                direct_blocks > 1,
                "{label} spans multiple direct blocks, got {direct_blocks}",
            );
            assert!(
                indirect_blocks >= 1,
                "{label} uses an indirect block, got {indirect_blocks}",
            );
            assert!(
                btree_headers >= 1,
                "{label} uses a v2 B-tree index, got {btree_headers}",
            );
        }
    }

    match workload {
        AttributeWorkload::CompactInt8
        | AttributeWorkload::DenseInt256
        | AttributeWorkload::DenseInt2048
        | AttributeWorkload::DenseLargePayload64
        | AttributeWorkload::DenseCommitted256 => {
            assert_eq!(global_heaps, 0, "{label} global heap collections");
        }
        AttributeWorkload::CompactVlen8 => {
            assert_eq!(global_heaps, 1, "{label} global heap collections");
        }
        AttributeWorkload::DenseVlen256 | AttributeWorkload::DenseVlen2048 => {
            assert!(
                global_heaps > 1,
                "{label} spans multiple global heap collections, got {global_heaps}",
            );
        }
    }

    let expected_object_headers = match workload {
        AttributeWorkload::DenseCommitted256 => 2,
        AttributeWorkload::CompactInt8
        | AttributeWorkload::CompactVlen8
        | AttributeWorkload::DenseInt256
        | AttributeWorkload::DenseInt2048
        | AttributeWorkload::DenseVlen256
        | AttributeWorkload::DenseVlen2048
        | AttributeWorkload::DenseLargePayload64 => 1,
    };
    assert_eq!(
        object_headers, expected_object_headers,
        "{label} object headers",
    );
}

fn generate_scalar_ints(count: usize) -> Vec<i64> {
    let mut generator = Xorshift64::new(values::GOLDEN_RATIO_SEED);
    (0..count).map(|_| generator.next_u64() as i64).collect()
}

fn generate_vlen_strings(count: usize) -> Vec<String> {
    let mut generator = Xorshift64::new(values::GOLDEN_RATIO_SEED);
    (0..count)
        .map(|index| {
            let extra_len = (generator.next_u64() as usize) % VLEN_EXTRA_LEN_RANGE;
            let suffix: String = (0..extra_len)
                .map(|offset| char::from(b'a' + ((index + offset) % 26) as u8))
                .collect();
            format!("vlen_attr_{index:04}_utf8_\u{03b1}_{suffix}")
        })
        .collect()
}

#[derive(Clone, Copy)]
enum AttributeWorkload {
    CompactInt8,
    CompactVlen8,
    DenseCommitted256,
    DenseInt2048,
    DenseInt256,
    DenseLargePayload64,
    DenseVlen2048,
    DenseVlen256,
}

impl AttributeWorkload {
    const fn attribute_count(self) -> usize {
        match self {
            Self::CompactInt8 | Self::CompactVlen8 => COMPACT_ATTRIBUTE_COUNT,
            Self::DenseInt256 | Self::DenseVlen256 | Self::DenseCommitted256 => {
                DENSE_TYPICAL_ATTRIBUTE_COUNT
            }
            Self::DenseInt2048 | Self::DenseVlen2048 => DENSE_LARGE_ATTRIBUTE_COUNT,
            Self::DenseLargePayload64 => LARGE_PAYLOAD_ATTRIBUTE_COUNT,
        }
    }

    const fn target_index(self) -> usize {
        (self.attribute_count() * 3) / 4
    }

    fn expected_datatype(self) -> Datatype {
        match self {
            Self::CompactInt8
            | Self::DenseInt256
            | Self::DenseInt2048
            | Self::DenseCommitted256 => Datatype::i64(),
            Self::CompactVlen8 | Self::DenseVlen256 | Self::DenseVlen2048 => Datatype::from(
                VariableLengthType::string(StringPadding::NullTerminate, CharacterSet::Utf8),
            ),
            Self::DenseLargePayload64 => Datatype::f64(),
        }
    }

    fn expected_dataspace(self) -> Dataspace {
        match self {
            Self::CompactInt8
            | Self::CompactVlen8
            | Self::DenseInt256
            | Self::DenseInt2048
            | Self::DenseVlen256
            | Self::DenseVlen2048
            | Self::DenseCommitted256 => Dataspace::scalar(),
            Self::DenseLargePayload64 => {
                Dataspace::simple(vec![u64::try_from(LARGE_PAYLOAD_ELEMENTS).unwrap()], None)
                    .unwrap()
            }
        }
    }

    fn attrs_throughput(self) -> Throughput {
        match self {
            Self::DenseLargePayload64 => Throughput::Bytes(
                u64::try_from(self.attribute_count() * LARGE_PAYLOAD_BYTES).unwrap(),
            ),
            Self::CompactInt8
            | Self::CompactVlen8
            | Self::DenseInt256
            | Self::DenseInt2048
            | Self::DenseVlen256
            | Self::DenseVlen2048
            | Self::DenseCommitted256 => {
                Throughput::Elements(u64::try_from(self.attribute_count()).unwrap())
            }
        }
    }

    const fn attrs_batch_size(self) -> BatchSize {
        match self {
            Self::CompactInt8 | Self::CompactVlen8 => BatchSize::SmallInput,
            Self::DenseLargePayload64 => BatchSize::PerIteration,
            Self::DenseInt256
            | Self::DenseInt2048
            | Self::DenseVlen256
            | Self::DenseVlen2048
            | Self::DenseCommitted256 => BatchSize::LargeInput,
        }
    }

    const fn datatypes_batch_size(self) -> BatchSize {
        match self {
            Self::CompactInt8 | Self::CompactVlen8 => BatchSize::SmallInput,
            Self::DenseInt256
            | Self::DenseInt2048
            | Self::DenseVlen256
            | Self::DenseVlen2048
            | Self::DenseLargePayload64
            | Self::DenseCommitted256 => BatchSize::LargeInput,
        }
    }
}

impl WorkloadAxis for AttributeWorkload {
    const VARIANTS: &'static [Self] = &[
        Self::CompactInt8,
        Self::CompactVlen8,
        Self::DenseInt256,
        Self::DenseInt2048,
        Self::DenseVlen256,
        Self::DenseVlen2048,
        Self::DenseLargePayload64,
        Self::DenseCommitted256,
    ];

    fn case_label(self) -> &'static str {
        match self {
            Self::CompactInt8 => "compact_int_8",
            Self::CompactVlen8 => "compact_vlen_8",
            Self::DenseInt256 => "dense_int_256",
            Self::DenseInt2048 => "dense_int_2048",
            Self::DenseVlen256 => "dense_vlen_256",
            Self::DenseVlen2048 => "dense_vlen_2048",
            Self::DenseLargePayload64 => "dense_large_payload_64",
            Self::DenseCommitted256 => "dense_committed_256",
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
    fn attribute_name(self, target_index: usize) -> String {
        match self {
            Self::Present => attribute_name(target_index),
            Self::Absent => format!("attr_{target_index:04}_absent"),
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

fn attribute_name(index: usize) -> String {
    format!("attr_{index:04}")
}

const COMPACT_ATTRIBUTE_COUNT: usize = 8;
const DENSE_TYPICAL_ATTRIBUTE_COUNT: usize = 256;
const DENSE_LARGE_ATTRIBUTE_COUNT: usize = 2_048;
const LARGE_PAYLOAD_ATTRIBUTE_COUNT: usize = 64;
const LARGE_PAYLOAD_ELEMENTS: usize = 2_048;
const LARGE_PAYLOAD_BYTES: usize = LARGE_PAYLOAD_ELEMENTS * size_of::<f64>();
const MAX_ATTRIBUTE_COUNT: usize = DENSE_LARGE_ATTRIBUTE_COUNT;
const VLEN_EXTRA_LEN_RANGE: usize = 48;
const COMMITTED_DATATYPE_NAME: &str = "shared_i64";

benchmark_entry_point!(attributes);
