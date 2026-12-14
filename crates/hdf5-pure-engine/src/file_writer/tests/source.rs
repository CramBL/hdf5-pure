use alloc::borrow::Cow;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use hdf5_pure_core::__private::RelativeAddressExt;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::CharacterSet;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::LinkCreationPolicy;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use rstest::rstest;

use crate::File;
use crate::GroupBuilder;
use crate::LibVer;
use crate::LinkPhaseChange;
use crate::chunked_write::ChunkMeta;
use crate::chunked_write::ChunkProvider;
use crate::error::Error;
use crate::error::FormatError;
use crate::file_writer::source::Object;
use crate::file_writer::source::ObjectSource;
use crate::file_writer::source::Plan;
use crate::file_writer::source::SourceLink;
use crate::link_phase_change::LinkPhaseChangeExt;
use crate::object_path::ObjectPathBuf;
use crate::reader::DatasetExt;
use crate::type_builders::DatasetBuilder;
use crate::type_builders::DatasetBuilderExt;
use crate::type_builders::FinishedGroupExt;
use crate::type_builders::GroupBuilderExt;

#[rstest]
#[case::classic(None)]
#[case::persistent(Some(FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true)))]
#[case::page(Some(FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true)))]
fn empty_index_source_output_reads_back_datasets_and_extensible_arrays(
    #[case] settings: Option<FileSpaceSettings>,
    #[values(8, 9, 32, 128)] count: usize,
    #[values(false, true)] unallocated: bool,
) {
    const FILTERED_MODES: &[bool] = &[
        false,
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        true,
    ];
    for &filtered in FILTERED_MODES {
        let loads = Arc::new((0..=count).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let plan = Plan::new(
            EmptyTree {
                count,
                filtered,
                unallocated,
                loads: Arc::clone(&loads),
            },
            settings,
            None,
            LibVer::V110,
        )
        .unwrap();
        let file = File::from_bytes(plan.finish().unwrap()).unwrap();
        assert_eq!(loads[count].load(Ordering::Relaxed), 2);
        assert_eq!(
            loads
                .iter()
                .take(count)
                .map(|value| value.load(Ordering::Relaxed))
                .collect::<Vec<_>>(),
            vec![2; count]
        );
        assert_eq!(file.file_space_settings().unwrap(), settings);
        let mut paths = file.root().datasets().unwrap();
        paths.sort_unstable();
        assert_eq!(
            paths,
            (0..count)
                .map(|index| format!("d{index:04}"))
                .collect::<Vec<_>>()
        );
        for index in 0..count {
            let dataset = file.dataset(&format!("d{index:04}")).unwrap();
            assert_eq!(dataset.shape().unwrap(), [0]);
            assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![2]));
            assert_eq!(dataset.read_i32().unwrap(), Vec::<i32>::new());
            assert_eq!(dataset.chunks().unwrap(), []);
            assert_eq!(
                dataset.attrs().unwrap()["index"],
                AttrValue::I32(i32::try_from(index).unwrap())
            );
            let layout = dataset.parsed_data_layout().unwrap();
            let DataLayout::Chunked {
                index: ChunkIndexLayout::ExtensibleArray { address, .. },
                ..
            } = layout
            else {
                panic!("expected an extensible array, got {layout:?}");
            };
            assert_eq!(address.is_none(), unallocated);
        }
    }
}

#[rstest]
#[case::version_two(LibVer::V18)]
#[case::version_three(LibVer::V110)]
fn source_writer_empty_root_reads_back_with_no_children(#[case] libver: LibVer) {
    let source = EmptyTree {
        count: 0,
        filtered: false,
        unallocated: false,
        loads: Arc::new(vec![AtomicUsize::new(0)]),
    };
    let image = Plan::new(source, None, Some((libver, libver)), libver)
        .unwrap()
        .finish()
        .unwrap();
    let file = File::from_bytes(image).unwrap();
    assert_eq!(file.root().groups().unwrap(), Vec::<String>::new());
}

#[rstest]
#[case::groups(16)]
#[case::many_groups(64)]
fn dense_attribute_source_output_reads_back_all_groups_and_attributes(#[case] count: usize) {
    let plan = Plan::new(AttributeSource { count }, None, None, LibVer::V110).unwrap();
    let file = File::from_bytes(plan.finish().unwrap()).unwrap();
    let mut groups = file.root().groups().unwrap();
    groups.sort_unstable();
    assert_eq!(
        groups,
        (0..count)
            .map(|index| format!("g{index:04}"))
            .collect::<Vec<_>>()
    );
    for index in 0..count {
        let group = file.group(&format!("g{index:04}")).unwrap();
        assert_eq!(group.datasets().unwrap(), Vec::<String>::new());
        assert_eq!(group.groups().unwrap(), Vec::<String>::new());
        let attributes = group.attrs().unwrap();
        assert_eq!(attributes.len(), 9);
        for attribute in 0..9 {
            assert_eq!(
                attributes[&format!("a{attribute}")],
                AttrValue::I32Array(vec![i32::try_from(index).unwrap(); 4096])
            );
        }
    }
}

#[rstest]
#[case::classic(None)]
#[case::direct(Some(FileSpaceSettings::new(FileSpaceStrategy::None)))]
#[case::persistent(Some(FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true)))]
#[case::page(Some(FileSpaceSettings::new(FileSpaceStrategy::Page)))]
#[case::persistent_page(Some(FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true)))]
fn array_descriptor_source_output_reads_back_chunked_dataset(
    #[case] settings: Option<FileSpaceSettings>,
    #[values(false, true)] encoded: bool,
    #[values(false, true)] unlimited: bool,
) {
    let reads = Arc::new(Mutex::new(Vec::new()));
    let loads = Arc::new(AtomicUsize::new(0));
    let plan = Plan::new(
        ChunkSource {
            reads: Arc::clone(&reads),
            loads: Arc::clone(&loads),
            encoded,
            unlimited,
            chunks: 2,
            chunk_elements: 2,
        },
        settings,
        None,
        LibVer::V110,
    )
    .unwrap();
    let file = File::from_bytes(plan.finish().unwrap()).unwrap();
    assert_eq!(
        *reads.lock().unwrap(),
        if encoded { vec![] } else { vec![0, 1] }
    );
    assert_eq!(loads.load(Ordering::Relaxed), 2);
    assert_eq!(file.file_space_settings().unwrap(), settings);
    assert_eq!(file.root().datasets().unwrap(), ["values"]);
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.shape().unwrap(), [4]);
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![2]));
    assert_eq!(dataset.read_i32().unwrap(), [1, 2, 3, 4]);
}

#[rstest]
#[case::provider(false, 16)]
#[case::encoded(true, 16)]
fn multi_chunk_array_descriptor_source_reads_back_all_values(
    #[case] encoded: bool,
    #[case] chunks: usize,
    #[values(false, true)] paged: bool,
) {
    let reads = Arc::new(Mutex::new(Vec::new()));
    let loads = Arc::new(AtomicUsize::new(0));
    let plan = Plan::new(
        ChunkSource {
            reads: Arc::clone(&reads),
            loads: Arc::clone(&loads),
            encoded,
            unlimited: false,
            chunks,
            chunk_elements: 128,
        },
        paged.then_some(FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true)),
        None,
        LibVer::V110,
    )
    .unwrap();
    let file = File::from_bytes(plan.finish().unwrap()).unwrap();
    assert_eq!(loads.load(Ordering::Relaxed), 2);
    assert_eq!(
        *reads.lock().unwrap(),
        if encoded {
            vec![]
        } else {
            (0..chunks).collect()
        }
    );
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.shape().unwrap(), [(chunks * 128) as u64]);
    assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![128]));
    assert_eq!(
        dataset.read_i32().unwrap(),
        (1..=chunks * 128)
            .map(|value| i32::try_from(value).unwrap())
            .collect::<Vec<_>>()
    );
}

struct EmptyTree {
    count: usize,
    filtered: bool,
    unallocated: bool,
    loads: Arc<Vec<AtomicUsize>>,
}

impl ObjectSource for EmptyTree {
    fn len(&self) -> usize {
        self.count + 1
    }

    fn load(&self, index: usize) -> Result<Object, Error> {
        let Self {
            count,
            filtered,
            unallocated,
            loads,
        } = self;
        loads[index].fetch_add(1, Ordering::Relaxed);
        if index == *count {
            return Ok(Object::group(
                GroupBuilder::new("root").finish().attrs(),
                LinkPhaseChange::default().group_info(),
                LinkCreationPolicy::Untracked,
            )?);
        }
        let mut builder = DatasetBuilder::new(&format!("d{index:04}"));
        if *unallocated {
            builder.with_unallocated_storage(crate::make_i32_type(), &[0]);
        } else {
            builder.with_i32_data(&[]).with_shape(&[0]);
        }
        builder
            .with_chunks(&[2])
            .with_maxshape(&[MaxExtent::Unlimited])
            .set_attr("index", AttrValue::I32(i32::try_from(index).unwrap()));
        #[cfg(any(feature = "deflate", feature = "fast-deflate"))]
        if *filtered {
            builder.with_deflate(DeflateLevel::Six);
        }
        #[cfg(not(any(feature = "deflate", feature = "fast-deflate")))]
        let _ = filtered;
        Ok(Object::dataset(builder)?)
    }

    fn links(
        &self,
        index: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error> {
        Ok((0..if index == self.count { self.count } else { 0 })
            .map(|index| Ok(source_link(format!("d{index:04}"), index))))
    }

    fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error> {
        Err(FormatError::UnknownCommittedDatatype(path.to_string()).into())
    }
}

struct ChunkSource {
    reads: Arc<Mutex<Vec<usize>>>,
    loads: Arc<AtomicUsize>,
    encoded: bool,
    unlimited: bool,
    chunks: usize,
    chunk_elements: usize,
}

impl ObjectSource for ChunkSource {
    fn len(&self) -> usize {
        2
    }

    fn load(&self, index: usize) -> Result<Object, Error> {
        if index == 1 {
            return Ok(Object::group(
                GroupBuilder::new("root").finish().attrs(),
                LinkPhaseChange::default().group_info(),
                LinkCreationPolicy::Untracked,
            )?);
        }
        let Self {
            reads,
            loads,
            encoded,
            unlimited,
            chunks,
            chunk_elements,
        } = self;
        loads.fetch_add(1, Ordering::Relaxed);
        let mut builder = DatasetBuilder::new("values");
        if *encoded {
            let values: Vec<_> = (1..=chunks * chunk_elements)
                .map(|value| i32::try_from(value).unwrap())
                .collect();
            builder
                .with_i32_data(&values)
                .with_chunks(&[*chunk_elements as u64])
                .with_fletcher32();
            if *unlimited {
                builder.with_maxshape(&[MaxExtent::Unlimited]);
            }
            return Ok(Object::dataset(builder)?);
        }
        builder.with_raw_chunks_lazy(
            crate::make_i32_type(),
            &[(chunks * chunk_elements) as u64],
            unlimited.then_some(&[MaxExtent::Unlimited][..]),
            &[*chunk_elements as u64],
            NonZeroUsize::new(4).unwrap(),
            ChunkedLayoutFlags::NONE,
            None,
            vec![
                ChunkMeta {
                    compressed_size: (chunk_elements * 4) as u64,
                    filter_mask: 0,
                };
                *chunks
            ],
            Box::new(CountingChunks {
                reads: Arc::clone(reads),
                chunk_elements: *chunk_elements,
            }),
        );
        Ok(Object::dataset(builder)?)
    }

    fn links(
        &self,
        index: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error> {
        Ok((0..usize::from(index == 1)).map(|_| Ok(source_link("values".into(), 0))))
    }

    fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error> {
        Err(FormatError::UnknownCommittedDatatype(path.to_string()).into())
    }
}

struct CountingChunks {
    reads: Arc<Mutex<Vec<usize>>>,
    chunk_elements: usize,
}

impl ChunkProvider for CountingChunks {
    fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError> {
        let Self {
            reads,
            chunk_elements,
        } = self;
        reads.lock().unwrap().push(index);
        for element in 0..*chunk_elements {
            let value = i32::try_from(index * chunk_elements + element + 1).unwrap();
            out.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

struct AttributeSource {
    count: usize,
}

impl ObjectSource for AttributeSource {
    fn len(&self) -> usize {
        self.count + 1
    }

    fn load(&self, index: usize) -> Result<Object, Error> {
        let mut group = GroupBuilder::new("g");
        if index < self.count {
            for attribute in 0..9 {
                group.set_attr(
                    &format!("a{attribute}"),
                    AttrValue::I32Array(vec![i32::try_from(index).unwrap(); 4096]),
                );
            }
        }
        Ok(Object::group(
            group.finish().attrs(),
            LinkPhaseChange::default().group_info(),
            LinkCreationPolicy::Untracked,
        )?)
    }

    fn links(
        &self,
        index: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error> {
        Ok((0..if index == self.count { self.count } else { 0 })
            .map(|index| Ok(source_link(format!("g{index:04}"), index))))
    }

    fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error> {
        Err(FormatError::UnknownCommittedDatatype(path.to_string()).into())
    }
}

fn source_link(name: String, target: usize) -> SourceLink<'static> {
    SourceLink {
        link: Cow::Owned(
            OwnedLink::new(
                name.into_bytes(),
                CharacterSet::Ascii,
                OwnedLinkTarget::Hard {
                    object_header_address: RelativeAddress::ZERO,
                },
                None,
            )
            .unwrap(),
        ),
        target: Some(target),
    }
}
