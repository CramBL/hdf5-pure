//! Epoch fixtures, data checks, and layout coverage counters for the churn workload.

use alloc::collections::{BTreeSet, VecDeque};

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FilterId;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::ScaleOffset;
use hdf5_pure_engine::Chunk;
use hdf5_pure_engine::ChunkIndex;
use hdf5_pure_engine::Error;
use hdf5_pure_engine::File;
use hdf5_pure_engine::Layout;

use crate::dataset::{self, Filter};

pub(super) fn write_epoch(file: &File, spec: EpochSpec) {
    let name = spec.name();
    file.root()
        .create_group_with(&name, |group| {
            group.set_attr(
                "sequence",
                AttrValue::I64(i64::try_from(spec.sequence).unwrap()),
            );
            group.set_attr(
                "label",
                AttrValue::String(format!("epoch-{:06}", spec.sequence)),
            );
            group.set_attr("fraction", AttrValue::F64(spec.sequence as f64 + 0.25));
            group.set_attr(
                "integers",
                AttrValue::I32Array(
                    (0..12)
                        .map(|i| i32::try_from(spec.sequence * 100 + i).unwrap())
                        .collect(),
                ),
            );
            for index in 0..MEDIUM_ATTRS {
                group.set_attr(
                    &format!("payload{index}"),
                    AttrValue::U8Array(spec.medium_attr(index)),
                );
            }
            if spec.flavor() == EpochFlavor::DenseMetadata {
                for index in 0..DENSE_EXTRA_ATTRS {
                    group.set_attr(
                        &format!("dense_extra{index}"),
                        AttrValue::I64(i64::try_from(spec.sequence * 10 + index).unwrap()),
                    );
                }
                group.create_dataset(DENSE_ATTR_DATASET, |builder| {
                    builder.with_data::<i32>(&spec.dense_attr_data());
                    for index in 0..DENSE_DATASET_ATTRS {
                        builder.set_attr(
                            &format!("dense_attr{index}"),
                            AttrValue::I64(i64::try_from(spec.sequence * 100 + index).unwrap()),
                        );
                    }
                });
                group.create_group_with("fanout", |fanout| {
                    for index in 0..FANOUT_CHILDREN {
                        fanout.create_dataset(&format!("child{index:02}"), |builder| {
                            builder.with_data::<i32>(&[
                                i32::try_from(spec.sequence).unwrap(),
                                i32::try_from(index).unwrap(),
                            ]);
                        });
                    }
                    fanout.create_group_with("nested", |nested| {
                        nested.create_dataset("leaf", |builder| {
                            builder
                                .with_data::<i32>(&[i32::try_from(spec.sequence).unwrap(), 0x51A7]);
                        });
                    });
                });
            }
        })
        .unwrap();

    create_i32_dataset(
        file,
        &spec.dataset_path(CONTIGUOUS),
        &spec.data(0),
        None,
        &[],
        true,
    );
    create_i32_dataset(
        file,
        &spec.dataset_path(CHUNKED),
        &spec.data(1),
        Some(CHUNK),
        &[],
        false,
    );
    create_i32_dataset(
        file,
        &spec.dataset_path(DEFLATE),
        &spec.compressible_data(),
        Some(CHUNK),
        &[Filter::Deflate(DeflateLevel::Six)],
        false,
    );
    create_i32_dataset(
        file,
        &spec.dataset_path(SHUFFLE_DEFLATE),
        &spec.data(3),
        Some(CHUNK),
        &[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)],
        false,
    );
    create_i32_dataset(
        file,
        &spec.dataset_path(SCALE_OFFSET),
        &spec.scale_offset_data(),
        Some(CHUNK),
        &[Filter::ScaleOffset(ScaleOffset::Integer(0))],
        false,
    );

    match spec.flavor() {
        EpochFlavor::FixedArray | EpochFlavor::DenseMetadata => {}
        EpochFlavor::Extensible => {
            let data = spec.extensible_data();
            file.root()
                .create_dataset(&spec.dataset_path(EXTENSIBLE), |builder| {
                    builder
                        .with_data::<i32>(&data)
                        .with_shape(&[u64::try_from(data.len()).unwrap()])
                        .with_maxshape(&[MaxExtent::unlimited()])
                        .with_chunks(&[u64::try_from(CHUNK).unwrap()]);
                })
                .unwrap();
        }
        EpochFlavor::Rank2 => {
            let rank2 = spec.rank2_data();
            file.root()
                .create_dataset(&spec.dataset_path(RANK2), |builder| {
                    builder
                        .with_data::<i32>(&rank2)
                        .with_shape(&[
                            u64::try_from(RANK2_ROWS).unwrap(),
                            u64::try_from(RANK2_COLS).unwrap(),
                        ])
                        .with_chunks(&[RANK2_CHUNK_ROWS, RANK2_CHUNK_COLS]);
                    dataset::apply_filters(
                        builder,
                        &[Filter::ScaleOffset(ScaleOffset::Integer(0))],
                    );
                })
                .unwrap();
            let single = spec.single_chunk_data();
            file.root()
                .create_dataset(&spec.dataset_path(SINGLE_CHUNK), |builder| {
                    builder
                        .with_data::<i32>(&single)
                        .with_chunks(&[u64::try_from(SINGLE_CHUNK_LEN).unwrap()]);
                })
                .unwrap();
        }
    }
}

pub(super) fn validate_all_epochs(
    file: &File,
    live: &VecDeque<usize>,
    epochs_written: usize,
) -> Coverage {
    let live_set: BTreeSet<usize> = live.iter().copied().collect();
    let mut coverage = Coverage::default();
    for &sequence in live {
        coverage.add(validate_epoch(file, EpochSpec::new(sequence)));
    }
    for sequence in 0..epochs_written {
        if !live_set.contains(&sequence) {
            assert_deleted_epoch(file, sequence);
        }
    }
    coverage.assert_required();
    coverage
}

pub(super) fn validate_reopen_live_data(
    file: &File,
    live: &VecDeque<usize>,
    epochs_written: usize,
) {
    assert_eq!(
        file.dataset("sentinel").unwrap().read::<i32>().unwrap(),
        vec![7, 11, 13, 17]
    );
    if let Some(&oldest) = live.front() {
        validate_epoch(file, EpochSpec::new(oldest));
    }
    if let Some(&newest) = live.back()
        && live.front().copied() != Some(newest)
    {
        validate_epoch(file, EpochSpec::new(newest));
    }
    if epochs_written > live.len() {
        let first_deleted = (0..epochs_written)
            .find(|sequence| !live.contains(sequence))
            .expect("some epoch has been deleted");
        assert_deleted_epoch(file, first_deleted);
    }
}

fn create_i32_dataset(
    file: &File,
    path: &str,
    values: &[i32],
    chunk: Option<usize>,
    filters: &[Filter],
    compact_attrs: bool,
) {
    file.root()
        .create_dataset(path, |builder| {
            builder.with_data::<i32>(values);
            if let Some(chunk) = chunk {
                builder.with_chunks(&[u64::try_from(chunk).unwrap()]);
            }
            dataset::apply_filters(builder, filters);
            if compact_attrs {
                builder
                    .set_attr("attr_layout", AttrValue::String("compact".into()))
                    .set_attr("attr_version", AttrValue::I64(1));
            }
        })
        .unwrap();
}

fn assert_deleted_epoch(file: &File, sequence: usize) {
    let path = EpochSpec::new(sequence).name();
    let err = file.group(&path).unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, &path);
}

fn validate_epoch(file: &File, spec: EpochSpec) -> Coverage {
    let mut coverage = Coverage::default();
    let group = file.group(&spec.name()).unwrap();
    let attrs = crate::attr::attrs_map(group.attrs().unwrap());
    assert_eq!(
        attrs.get("sequence"),
        Some(&AttrValue::I64(i64::try_from(spec.sequence).unwrap()))
    );
    assert_eq!(
        attrs.get("label"),
        Some(&AttrValue::String(format!("epoch-{:06}", spec.sequence)))
    );
    assert_eq!(
        attrs.get("fraction"),
        Some(&AttrValue::F64(spec.sequence as f64 + 0.25))
    );
    assert_eq!(
        attrs.get("integers"),
        Some(&AttrValue::I32Array(
            (0..12)
                .map(|i| i32::try_from(spec.sequence * 100 + i).unwrap())
                .collect()
        ))
    );
    for index in 0..MEDIUM_ATTRS {
        assert_eq!(
            attrs.get(&format!("payload{index}")),
            Some(&AttrValue::U8Array(spec.medium_attr(index)))
        );
    }
    coverage.compact_link_groups += 1;
    if spec.flavor() == EpochFlavor::DenseMetadata {
        assert_eq!(attrs.len(), 8 + DENSE_EXTRA_ATTRS);
        for index in 0..DENSE_EXTRA_ATTRS {
            assert_eq!(
                attrs.get(&format!("dense_extra{index}")),
                Some(&AttrValue::I64(
                    i64::try_from(spec.sequence * 10 + index).unwrap()
                ))
            );
        }
        coverage.dense_attr_objects += 1;
    } else {
        assert_eq!(attrs.len(), 8);
        coverage.compact_attr_objects += 1;
    }

    coverage.add(validate_dataset(
        file,
        &spec.dataset_path(CONTIGUOUS),
        &spec.data(0),
        &[u64::try_from(spec.len).unwrap()],
        None,
        None,
        &[],
    ));
    let contiguous_attrs = crate::attr::attrs_map(
        file.dataset(&spec.dataset_path(CONTIGUOUS))
            .unwrap()
            .attrs()
            .unwrap(),
    );
    assert_eq!(
        contiguous_attrs.get("attr_layout"),
        Some(&AttrValue::String("compact".into()))
    );
    assert_eq!(
        contiguous_attrs.get("attr_version"),
        Some(&AttrValue::I64(1))
    );
    assert_eq!(contiguous_attrs.len(), 2);
    coverage.compact_attr_objects += 1;

    coverage.add(validate_dataset(
        file,
        &spec.dataset_path(CHUNKED),
        &spec.data(1),
        &[u64::try_from(spec.len).unwrap()],
        Some(&[u64::try_from(CHUNK).unwrap()]),
        Some(ChunkIndex::FixedArray),
        &[],
    ));
    coverage.add(validate_dataset(
        file,
        &spec.dataset_path(DEFLATE),
        &spec.compressible_data(),
        &[u64::try_from(spec.len).unwrap()],
        Some(&[u64::try_from(CHUNK).unwrap()]),
        Some(ChunkIndex::FixedArray),
        &[FILTER_DEFLATE],
    ));
    let deflate_stored: u64 = file
        .dataset(&spec.dataset_path(DEFLATE))
        .unwrap()
        .chunks()
        .unwrap()
        .iter()
        .map(Chunk::storage_size)
        .sum();
    assert!(
        deflate_stored < u64::try_from(spec.len * size_of::<i32>()).unwrap() / 2,
        "the compressible deflate lane must actually compress"
    );
    coverage.compressible_filtered += 1;

    coverage.add(validate_dataset(
        file,
        &spec.dataset_path(SHUFFLE_DEFLATE),
        &spec.data(3),
        &[u64::try_from(spec.len).unwrap()],
        Some(&[u64::try_from(CHUNK).unwrap()]),
        Some(ChunkIndex::FixedArray),
        &[FILTER_SHUFFLE, FILTER_DEFLATE],
    ));
    let shuffled_stored: u64 = file
        .dataset(&spec.dataset_path(SHUFFLE_DEFLATE))
        .unwrap()
        .chunks()
        .unwrap()
        .iter()
        .map(Chunk::storage_size)
        .sum();
    assert!(
        shuffled_stored > u64::try_from(spec.len * size_of::<i32>()).unwrap() / 2,
        "the incompressible lane must stay materially raw-like after filtering"
    );
    coverage.incompressible_filtered += 1;

    coverage.add(validate_dataset(
        file,
        &spec.dataset_path(SCALE_OFFSET),
        &spec.scale_offset_data(),
        &[u64::try_from(spec.len).unwrap()],
        Some(&[u64::try_from(CHUNK).unwrap()]),
        Some(ChunkIndex::FixedArray),
        &[FILTER_SCALE_OFFSET],
    ));

    match spec.flavor() {
        EpochFlavor::FixedArray => {}
        EpochFlavor::DenseMetadata => {
            let dense_path = spec.dataset_path(DENSE_ATTR_DATASET);
            coverage.add(validate_dataset(
                file,
                &dense_path,
                &spec.dense_attr_data(),
                &[u64::try_from(spec.dense_attr_data().len()).unwrap()],
                None,
                None,
                &[],
            ));
            let dense_attrs =
                crate::attr::attrs_map(file.dataset(&dense_path).unwrap().attrs().unwrap());
            assert_eq!(dense_attrs.len(), DENSE_DATASET_ATTRS);
            for index in 0..DENSE_DATASET_ATTRS {
                assert_eq!(
                    dense_attrs.get(&format!("dense_attr{index}")),
                    Some(&AttrValue::I64(
                        i64::try_from(spec.sequence * 100 + index).unwrap()
                    ))
                );
            }
            coverage.dense_attr_objects += 1;

            let fanout_path = format!("{}/fanout", spec.name());
            let fanout = file.group(&fanout_path).unwrap();
            assert_eq!(fanout.datasets().unwrap().len(), FANOUT_CHILDREN);
            assert_eq!(fanout.groups().unwrap(), vec!["nested".to_owned()]);
            for index in 0..FANOUT_CHILDREN {
                assert_eq!(
                    file.dataset(&format!("{fanout_path}/child{index:02}"))
                        .unwrap()
                        .read::<i32>()
                        .unwrap(),
                    vec![
                        i32::try_from(spec.sequence).unwrap(),
                        i32::try_from(index).unwrap()
                    ]
                );
            }
            assert_eq!(
                file.dataset(&format!("{fanout_path}/nested/leaf"))
                    .unwrap()
                    .read::<i32>()
                    .unwrap(),
                vec![i32::try_from(spec.sequence).unwrap(), 0x51A7]
            );
            coverage.nested_epoch_groups += 2;
            coverage.compact_link_groups += 2;
            coverage.high_fanout_compact_link_groups += 1;
        }
        EpochFlavor::Extensible => {
            let path = spec.dataset_path(EXTENSIBLE);
            let expected = spec.extensible_data();
            coverage.add(validate_dataset(
                file,
                &path,
                &expected,
                &[u64::try_from(expected.len()).unwrap()],
                Some(&[u64::try_from(CHUNK).unwrap()]),
                Some(ChunkIndex::ExtensibleArray),
                &[],
            ));
            assert_eq!(
                file.dataset(&path).unwrap().maxshape().unwrap(),
                Some(vec![MaxExtent::unlimited()])
            );
        }
        EpochFlavor::Rank2 => {
            coverage.add(validate_dataset(
                file,
                &spec.dataset_path(RANK2),
                &spec.rank2_data(),
                &[
                    u64::try_from(RANK2_ROWS).unwrap(),
                    u64::try_from(RANK2_COLS).unwrap(),
                ],
                Some(&[RANK2_CHUNK_ROWS, RANK2_CHUNK_COLS]),
                Some(ChunkIndex::FixedArray),
                &[FILTER_SCALE_OFFSET],
            ));
            coverage.add(validate_dataset(
                file,
                &spec.dataset_path(SINGLE_CHUNK),
                &spec.single_chunk_data(),
                &[u64::try_from(SINGLE_CHUNK_LEN).unwrap()],
                Some(&[u64::try_from(SINGLE_CHUNK_LEN).unwrap()]),
                Some(ChunkIndex::SingleChunk),
                &[],
            ));
        }
    }
    coverage
}

fn validate_dataset(
    file: &File,
    path: &str,
    expected: &[i32],
    expected_shape: &[u64],
    expected_chunk_shape: Option<&[u64]>,
    expected_index: Option<ChunkIndex>,
    expected_filters: &[u16],
) -> Coverage {
    let mut coverage = Coverage::default();
    let dataset = file.dataset(path).unwrap();
    let shape = dataset.shape().unwrap();
    assert_eq!(shape, expected_shape);
    match shape.len() {
        1 => coverage.rank1_datasets += 1,
        2 => coverage.rank2_datasets += 1,
        rank => panic!("{path}: expected rank 1 or 2, got {rank}"),
    }
    match (
        expected_chunk_shape,
        expected_index,
        dataset.layout().unwrap(),
    ) {
        (None, None, Layout::Contiguous { .. }) => {}
        (
            Some(expected_chunk_shape),
            Some(expected_index),
            Layout::Chunked {
                chunk_shape, index, ..
            },
        ) => {
            assert_eq!(chunk_shape, expected_chunk_shape);
            assert_eq!(index, expected_index);
            assert_eq!(dataset.chunk_index().unwrap(), Some(expected_index));
            match index {
                ChunkIndex::SingleChunk => coverage.single_chunk += 1,
                ChunkIndex::FixedArray => coverage.fixed_array += 1,
                ChunkIndex::ExtensibleArray => coverage.extensible_array += 1,
                other @ (ChunkIndex::BTreeV1 | ChunkIndex::Implicit | ChunkIndex::BTreeV2 | _) => {
                    panic!("{path}: unexpected chunk index {other:?}")
                }
            }
            if shape
                .iter()
                .zip(&chunk_shape)
                .all(|(&dimension, &chunk)| dimension % chunk == 0)
            {
                coverage.aligned_chunk_grids += 1;
            } else {
                coverage.partial_edge_chunk_grids += 1;
            }
        }
        (_, _, layout) => panic!("{path}: unexpected layout {layout:?}"),
    }
    assert_eq!(
        dataset.filters().unwrap(),
        expected_filters
            .iter()
            .map(|&id| FilterId::try_from(id).unwrap())
            .collect::<Vec<_>>()
    );
    match expected_filters {
        [] => coverage.filter_none += 1,
        [FILTER_DEFLATE] => coverage.filter_deflate += 1,
        [FILTER_SHUFFLE, FILTER_DEFLATE] => coverage.filter_shuffle_deflate += 1,
        [FILTER_SCALE_OFFSET] => coverage.filter_scale_offset += 1,
        other => panic!("{path}: unexpected expected filter pipeline {other:?}"),
    }
    assert_eq!(dataset.read::<i32>().unwrap(), expected);
    coverage
}

#[derive(Clone, Copy)]
pub(super) struct EpochSpec {
    sequence: usize,
    len: usize,
}

impl EpochSpec {
    pub(super) fn new(sequence: usize) -> Self {
        let len = if sequence.is_multiple_of(2) {
            CHUNK * WHOLE_CHUNKS
        } else {
            CHUNK * WHOLE_CHUNKS + 137
        };
        Self { sequence, len }
    }

    pub(super) fn name(self) -> String {
        format!("epoch{:06}", self.sequence)
    }

    fn dataset_path(self, dataset: &str) -> String {
        format!("{}/{dataset}", self.name())
    }

    fn flavor(self) -> EpochFlavor {
        EpochFlavor::for_sequence(self.sequence)
    }

    fn data(self, lane: u32) -> Vec<i32> {
        dataset::incompressible(self.seed(lane), self.len)
    }

    fn compressible_data(self) -> Vec<i32> {
        let Self { sequence, len } = self;
        let sequence = i32::try_from(sequence).expect("the churn sequence fits in i32");
        (0..len)
            .map(|i| i32::try_from(i / 256).unwrap().wrapping_add(sequence) & 0x0f)
            .collect()
    }

    fn extensible_data(self) -> Vec<i32> {
        let len = CHUNK * EXTENSIBLE_CHUNKS + self.sequence % 137;
        dataset::incompressible(self.seed(5), len)
    }

    fn rank2_data(self) -> Vec<i32> {
        let sequence = i32::try_from(self.sequence).expect("the churn sequence fits in i32");
        (0..RANK2_ROWS * RANK2_COLS)
            .map(|i| {
                let i = i32::try_from(i).expect("the rank-2 fixture length fits in i32");
                ((i * 11 + sequence * 37) % 8192) - 4096
            })
            .collect()
    }

    fn single_chunk_data(self) -> Vec<i32> {
        dataset::incompressible(self.seed(6), SINGLE_CHUNK_LEN)
    }

    fn dense_attr_data(self) -> Vec<i32> {
        dataset::incompressible(self.seed(7), CHUNK * 4 + self.sequence % 31)
    }

    fn scale_offset_data(self) -> Vec<i32> {
        let Self { sequence, len } = self;
        let sequence = i32::try_from(sequence).expect("the churn sequence fits in i32");
        (0..len)
            .map(|i| {
                let i = i32::try_from(i).expect("the epoch length fits in i32");
                ((i + sequence * 37) % 4096) - 2048
            })
            .collect()
    }

    fn medium_attr(self, index: usize) -> Vec<u8> {
        let sequence = u8::try_from(self.sequence % 251).unwrap();
        let index = u8::try_from(index).unwrap();
        (0..MEDIUM_ATTR_LEN)
            .map(|i| {
                let i = u8::try_from(i % 251).unwrap();
                sequence
                    .wrapping_mul(17)
                    .wrapping_add(index.wrapping_mul(43))
                    .wrapping_add(i)
            })
            .collect()
    }

    fn seed(self, lane: u32) -> u32 {
        let sequence = u32::try_from(self.sequence).expect("the churn sequence fits in u32");
        0xA511_E9B3u32
            .wrapping_add(sequence.wrapping_mul(0x9E37_79B9))
            .wrapping_add(lane.wrapping_mul(0x85EB_CA6B))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpochFlavor {
    DenseMetadata,
    Extensible,
    FixedArray,
    Rank2,
}

impl EpochFlavor {
    fn for_sequence(sequence: usize) -> Self {
        match sequence % 4 {
            0 => Self::FixedArray,
            1 => Self::DenseMetadata,
            2 => Self::Extensible,
            _ => Self::Rank2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Coverage {
    pub(super) nested_epoch_groups: usize,
    pub(super) compact_attr_objects: usize,
    pub(super) dense_attr_objects: usize,
    pub(super) compact_link_groups: usize,
    pub(super) high_fanout_compact_link_groups: usize,
    pub(super) dense_link_groups: usize,
    pub(super) single_chunk: usize,
    pub(super) fixed_array: usize,
    pub(super) extensible_array: usize,
    pub(super) rank1_datasets: usize,
    pub(super) rank2_datasets: usize,
    pub(super) aligned_chunk_grids: usize,
    pub(super) partial_edge_chunk_grids: usize,
    pub(super) filter_none: usize,
    pub(super) filter_deflate: usize,
    pub(super) filter_shuffle_deflate: usize,
    pub(super) filter_scale_offset: usize,
    pub(super) compressible_filtered: usize,
    pub(super) incompressible_filtered: usize,
}

impl Coverage {
    fn add(
        &mut self,
        Self {
            nested_epoch_groups,
            compact_attr_objects,
            dense_attr_objects,
            compact_link_groups,
            high_fanout_compact_link_groups,
            dense_link_groups,
            single_chunk,
            fixed_array,
            extensible_array,
            rank1_datasets,
            rank2_datasets,
            aligned_chunk_grids,
            partial_edge_chunk_grids,
            filter_none,
            filter_deflate,
            filter_shuffle_deflate,
            filter_scale_offset,
            compressible_filtered,
            incompressible_filtered,
        }: Self,
    ) {
        self.nested_epoch_groups += nested_epoch_groups;
        self.compact_attr_objects += compact_attr_objects;
        self.dense_attr_objects += dense_attr_objects;
        self.compact_link_groups += compact_link_groups;
        self.high_fanout_compact_link_groups += high_fanout_compact_link_groups;
        self.dense_link_groups += dense_link_groups;
        self.single_chunk += single_chunk;
        self.fixed_array += fixed_array;
        self.extensible_array += extensible_array;
        self.rank1_datasets += rank1_datasets;
        self.rank2_datasets += rank2_datasets;
        self.aligned_chunk_grids += aligned_chunk_grids;
        self.partial_edge_chunk_grids += partial_edge_chunk_grids;
        self.filter_none += filter_none;
        self.filter_deflate += filter_deflate;
        self.filter_shuffle_deflate += filter_shuffle_deflate;
        self.filter_scale_offset += filter_scale_offset;
        self.compressible_filtered += compressible_filtered;
        self.incompressible_filtered += incompressible_filtered;
    }

    fn assert_required(&self) {
        let Self {
            nested_epoch_groups,
            compact_attr_objects,
            dense_attr_objects,
            compact_link_groups,
            high_fanout_compact_link_groups,
            dense_link_groups,
            single_chunk,
            fixed_array,
            extensible_array,
            rank1_datasets,
            rank2_datasets,
            aligned_chunk_grids,
            partial_edge_chunk_grids,
            filter_none,
            filter_deflate,
            filter_shuffle_deflate,
            filter_scale_offset,
            compressible_filtered,
            incompressible_filtered,
        } = self;
        assert!(*nested_epoch_groups > 0);
        assert!(*compact_attr_objects > 0);
        assert!(*dense_attr_objects > 0);
        assert!(*compact_link_groups > 0);
        assert!(*high_fanout_compact_link_groups > 0);
        assert_eq!(
            *dense_link_groups, 0,
            "hdf5-pure's writer intentionally keeps group links compact (issue #131)"
        );
        assert!(*single_chunk > 0);
        assert!(*fixed_array > 0);
        assert!(*extensible_array > 0);
        assert!(*rank1_datasets > 0);
        assert!(*rank2_datasets > 0);
        assert!(*aligned_chunk_grids > 0);
        assert!(*partial_edge_chunk_grids > 0);
        assert!(*filter_none > 0);
        assert!(*filter_deflate > 0);
        assert!(*filter_shuffle_deflate > 0);
        assert!(*filter_scale_offset > 0);
        assert!(*compressible_filtered > 0);
        assert!(*incompressible_filtered > 0);
    }
}

const CHUNK: usize = 1024;
const WHOLE_CHUNKS: usize = 80;
const MEDIUM_ATTRS: usize = 4;
const MEDIUM_ATTR_LEN: usize = 256;
const DENSE_EXTRA_ATTRS: usize = 4;
const DENSE_DATASET_ATTRS: usize = 10;
const FANOUT_CHILDREN: usize = 12;
const EXTENSIBLE_CHUNKS: usize = 20;
const RANK2_ROWS: usize = 257;
const RANK2_COLS: usize = 263;
const RANK2_CHUNK_ROWS: u64 = 64;
const RANK2_CHUNK_COLS: u64 = 65;
const SINGLE_CHUNK_LEN: usize = 257;
const CONTIGUOUS: &str = "contiguous";
const CHUNKED: &str = "chunked";
const DEFLATE: &str = "deflate";
const SHUFFLE_DEFLATE: &str = "shuffle_deflate";
const SCALE_OFFSET: &str = "scale_offset";
const DENSE_ATTR_DATASET: &str = "dense_attr_dataset";
const EXTENSIBLE: &str = "extensible";
const RANK2: &str = "rank2";
const SINGLE_CHUNK: &str = "single_chunk";
/// The deflate filter identifier defined in "The Data Storage - Filter Pipeline Message"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter
const FILTER_DEFLATE: u16 = 1;
/// The shuffle filter identifier defined in "The Data Storage - Filter Pipeline Message"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter
const FILTER_SHUFFLE: u16 = 2;
/// The scale-offset filter identifier defined in "The Data Storage - Filter Pipeline Message"
/// of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_filter
const FILTER_SCALE_OFFSET: u16 = 6;
