use std::io::ErrorKind;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceSettings;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use hdf5_pure_core::FillTime;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::VariableLengthDescriptor;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_space::__private::PageTransition;
use hdf5_pure_space::__private::PageType;
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::dataspace;
use test_util::disk_log;
use test_util::disk_log::IoEvent;
use test_util::disk_log::IoOutcome;

use super::AppendHeaderInspection;
use super::test_util::{Creation, CreationBase};
use crate::File;
use crate::FileAccessProperties;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::FileLocking;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::PersistedFreeSpacePolicy;
use crate::SyncPolicy;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::chunked_write;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::chunked_write::ChunkOptions;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::chunked_write::StorageAllocation;
use crate::dataset_request::{PreparedDataset, StagedFill};
use crate::edit::object_header;
use crate::edit::test_util as edit_test_util;
use crate::edit::{AppendBuilder, WriteEngine};
use crate::error::{Error, FormatError};
use crate::image::WriteBuffering;
use crate::object_path::{ObjectPathBuf, ObjectTarget, PathComponentBuf};
use crate::source::BytesSource;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::source::MetadataCacheConfig;
use crate::source::OpenedSource;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::test_data as filters;
use crate::type_builders;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;

mod contiguous;
mod fragmented;
mod lifecycle;
mod providers;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod resources;

#[test]
fn relocating_append_updates_only_the_first_dataspace_dimension() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[1, 2, 3])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::fixed(8).unwrap()]);
    let mut image = builder.finish().unwrap();
    let file = File::from_bytes(image.clone()).unwrap();
    let address = file.dataset("d").unwrap().header_address().unwrap();
    let addresses = AddressMap::from_effective_base(file.superblock().base_address());
    let widths = file.widths();
    let region = WriteEngine::gather_oh_messages(
        &BytesSource::new(image.as_slice()),
        PhysicalAddress::new(address),
        addresses,
        widths,
    )
    .unwrap();
    let mut body = dataspace::v1(1, dataspace::Flags::MAX_DIMS, &[3], Some(&[8]));
    body.extend_from_slice(&[0xbc, 0, 0xda]);
    let region = super::replace_dataspace_message(&region, &body).unwrap();
    let header = object_header::build_v2_object_header(&region).unwrap();
    let replacement = ObjectId::new(PhysicalAddress::new(u64::try_from(image.len()).unwrap()));
    image.extend_from_slice(&header);
    let source = BytesSource::new(image.as_slice());
    let opened = OpenedSource::from_source(&source, ImageFormat::new(widths, addresses));
    let mut append = AppendBuilder::new();
    append.append::<i32>(&[4, 5]);
    let appended_region =
        WriteEngine::gather_oh_messages(&opened, replacement.header_address(), addresses, widths)
            .unwrap();
    let inspection = AppendHeaderInspection::parse(&appended_region, widths).unwrap();
    let new_elems = inspection.validate_builder(&append).unwrap();
    let new_dim0 = inspection
        .checked_grown_dim(inspection.current_dim0(), new_elems)
        .unwrap();
    let new_dataspace_body = inspection.new_dataspace_body(widths, new_dim0).unwrap();
    let start = dataspace::V1_HEADER_LEN;
    body[start..start + 8].copy_from_slice(&5_u64.to_le_bytes());
    assert_eq!(new_dataspace_body, body);
}

#[rstest]
#[case::deferred_fixed(false, false)]
#[case::deferred_extensible(true, false)]
#[case::empty_fixed(false, true)]
#[case::allocated_extensible(true, true)]
fn empty_page_creation_reserves_only_defined_index_storage(
    #[case] unlimited: bool,
    #[case] allocated: bool,
    #[values(false, true)] filtered: bool,
    #[values(false, true)] persist: bool,
    #[values(512, 4_096)] page: u64,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("empty-created.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(persist)
            .with_page_size(FileSpacePageSize::try_from(page).unwrap()),
    );
    builder.write(&path).unwrap();
    let mut engine = edit_test_util::open_engine(&path);
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    engine.begin_page(PageType::Meta).unwrap();
    engine.append(&[17; 17]).unwrap();
    let before_eoa = engine.end_of_allocation().unwrap();
    assert_ne!(before_eoa.get() % page, 0);
    assert_eq!(
        engine
            .space
            .plan_transition(before_eoa, PageType::Meta)
            .unwrap(),
        Some(PageTransition::Unchanged)
    );
    let before_sections: Vec<_> = engine.space.admitted_snapshot().sections().collect();
    disk_log::start_write_ranges(0);
    let mut dataset = DatasetBuilder::new("d");
    if allocated {
        dataset.with_data::<i32>(&[]).with_shape(&[0]);
    } else {
        dataset.with_unallocated_storage_for::<i32>(&[0]);
    }
    dataset.with_chunks(&[4]);
    if unlimited {
        dataset.with_maxshape(&[MaxExtent::unlimited()]);
    }
    if filtered {
        dataset.with_shuffle();
    }
    let mut flat = super::flatten_dataset(
        engine.context.widths(),
        dataset,
        PathComponentBuf::new("d").unwrap(),
    )
    .unwrap();
    let id = engine.write_chunked_dataset_in_sector(&mut flat).unwrap();
    let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
        &crate::source::SourceReader::new(&engine.image()),
        AccessMode::ReadOnly,
        id.header_address().get(),
        crate::file_writer::WIDTHS,
        engine.address_map().effective_base(),
    )
    .unwrap();
    assert_eq!(
        header
            .messages
            .iter()
            .filter(|message| message.msg_type == MessageType::FILTER_PIPELINE)
            .count(),
        usize::from(filtered)
    );
    let layout = header
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap();
    let DataLayout::Chunked { index, .. } =
        DataLayout::decode_prefix(&layout.data, crate::file_writer::WIDTHS)
            .unwrap()
            .into_value()
            .into_layout()
    else {
        panic!("expected chunked storage");
    };
    let address = match index {
        ChunkIndexLayout::FixedArray { address, .. } if !unlimited => address,
        ChunkIndexLayout::ExtensibleArray { address, .. } if unlimited => address,
        index @ (ChunkIndexLayout::BTreeV1 { .. }
        | ChunkIndexLayout::SingleChunk { .. }
        | ChunkIndexLayout::Implicit { .. }
        | ChunkIndexLayout::FixedArray { .. }
        | ChunkIndexLayout::ExtensibleArray { .. }
        | ChunkIndexLayout::BTreeV2 { .. }) => panic!("unexpected chunk index: {index:?}"),
    };
    let has_index = unlimited && allocated;
    assert_eq!(address.is_some(), has_index);
    let write_ranges = disk_log::take_write_ranges();
    if !has_index {
        let header_spans = engine.oh_chunk_spans(id.header_address()).unwrap();
        assert_eq!(header_spans.len(), 1);
        let header_span = header_spans[0];
        assert_eq!(
            write_ranges,
            vec![(header_span.start().get(), header_span.length())]
        );
        assert_eq!(
            engine
                .space
                .plan_transition(engine.end_of_allocation().unwrap(), PageType::Meta)
                .unwrap(),
            Some(PageTransition::Unchanged)
        );
        let after_sections = engine
            .space
            .admitted_snapshot()
            .sections()
            .collect::<Vec<_>>();
        let before_bytes: u64 = before_sections
            .iter()
            .map(|(extent, _)| extent.len().get())
            .sum();
        let after_bytes: u64 = after_sections
            .iter()
            .map(|(extent, _)| extent.len().get())
            .sum();
        if before_sections != after_sections {
            assert_eq!(before_bytes - after_bytes, header_span.length());
        }
    } else {
        assert!(write_ranges.len() > 1);
    }
}

#[rstest]
#[case::empty_fixed(Creation::Fixed(0))]
#[case::single(Creation::Fixed(1))]
#[case::fixed(Creation::Fixed(40))]
#[case::fixed_sparse(Creation::FixedSparse)]
#[case::fixed_paged(Creation::Fixed(1_025))]
#[case::empty_extensible(Creation::Extensible(0))]
#[case::extensible(Creation::Extensible(40))]
#[case::rotated(Creation::Rotated(8))]
#[case::paged_parent(Creation::Rotated(20_000))]
#[case::pending_append(Creation::Pending)]
#[case::unallocated(Creation::Unallocated)]
fn staged_page_creation_preserves_values_and_complete_index_allocations(
    #[case] creation: Creation,
    #[values(512, 4_096)] page: u64,
    #[values(CreationBase::Zero, CreationBase::Userblock)] base: CreationBase,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("created.h5");
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::try_from(base.base()).unwrap());
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(1)
            .with_page_size(FileSpacePageSize::try_from(page).unwrap()),
    );
    builder.create_dataset("kept").with_data::<i32>(&[31; 32]);
    builder.write(&path).unwrap();
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    let mut dataset = file
        .root()
        .create_dataset("d", |builder| creation.configure(builder, false))
        .unwrap();
    if matches!(creation, Creation::Pending) {
        dataset
            .append_staged(|builder| {
                builder.append::<i32>(&[5, 6, 7, 8]);
            })
            .unwrap();
    }
    file.commit().unwrap();
    let header = dataset.header_address().unwrap();
    assert_eq!(dataset.read::<i32>().unwrap(), creation.expected());
    let mut coordinates: Vec<_> = dataset
        .chunks()
        .unwrap()
        .into_iter()
        .map(|chunk| chunk.offset().to_vec())
        .collect();
    coordinates.sort();
    assert_eq!(coordinates, creation.coordinates());
    drop(dataset);
    file.close().unwrap();
    let engine = edit_test_util::open_engine(&path);
    let index = engine
        .chunked_index_spans(ObjectId::new(PhysicalAddress::new(header)))
        .unwrap();
    match creation {
        Creation::Fixed(0 | 1) => assert!(index.is_empty()),
        Creation::Fixed(_) | Creation::FixedSparse => assert_eq!(index.len(), 2),
        Creation::Extensible(_)
        | Creation::Pending
        | Creation::Rotated(_)
        | Creation::Unallocated => assert!(index.len() >= 2),
    }
    if matches!(creation, Creation::Fixed(1_025) | Creation::Rotated(20_000)) {
        assert!(index.iter().any(|range| range.length() > page));
    }
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        creation.expected()
    );
    assert_eq!(
        file.dataset("kept").unwrap().read::<i32>().unwrap(),
        [31; 32]
    );
    file.close().unwrap();
}

#[rstest]
#[case::first_payload(0, 0, 16)]
#[case::partial_payload(1, 3, 16)]
#[case::array_header(40, 0, 28)]
#[case::array_data(41, 3, 338)]
fn failed_page_creation_preserves_reusable_state_and_existing_values(
    #[case] writes: usize,
    #[case] prefix: usize,
    #[case] requested: usize,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("creation-failure.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder
        .create_dataset("hole")
        .with_data::<u8>(&vec![13; 8_192]);
    builder
        .create_dataset("kept")
        .with_data::<i32>(&[31; 1_024]);
    builder.write(&path).unwrap();
    let mut engine = edit_test_util::open_engine(&path);
    engine.sync_policy = SyncPolicy::OnClose;
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("hole").unwrap())
        .unwrap();
    engine.commit().unwrap();
    let before: Vec<_> = engine.space.admitted_snapshot().sections().collect();
    assert!(
        engine
            .space
            .reusable_sections()
            .any(|extent| extent.len() >= ByteLength::new(640))
    );
    let mut builder = DatasetBuilder::new("d");
    Creation::Fixed(40).configure(&mut builder, false);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("d").unwrap(), builder)
        .unwrap();
    disk_log::start();
    disk_log::fail_write_after(writes, prefix);
    let error = engine.commit().unwrap_err();
    let recording = disk_log::finish();
    let failed: Vec<_> = recording
        .events
        .iter()
        .filter_map(|event| match event {
            IoEvent::Write {
                requested,
                outcome: IoOutcome::Failed(ErrorKind::Other),
                ..
            } => Some(*requested),
            IoEvent::Resize { .. } | IoEvent::Synchronize { .. } | IoEvent::Write { .. } => None,
        })
        .collect();
    assert_eq!(failed, [requested]);
    let Error::Io(error) = error else {
        panic!("expected an I/O error, got {error:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "injected disk write failure");
    assert_eq!(
        engine
            .space
            .admitted_snapshot()
            .sections()
            .collect::<Vec<_>>(),
        before
    );
    drop(engine);
    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), ["kept"]);
    assert_eq!(
        file.dataset("kept").unwrap().read::<i32>().unwrap(),
        [31; 1_024]
    );
    file.close().unwrap();
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::small(256)]
#[case::large(2_048)]
fn page_creation_emits_retained_chunks_without_an_aggregate_payload_buffer(#[case] count: usize) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("creation-memory.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    builder.write(&path).unwrap();
    let mut engine = WriteEngine::open_rw(
        &path,
        MetadataCacheConfig::disabled(),
        FileLocking::Enabled,
        PersistedFreeSpacePolicy::Tolerant,
    )
    .unwrap();
    engine
        .set_write_buffering(WriteBuffering::Unbuffered)
        .unwrap();
    let raw = vec![17; count * 1_024];
    let options = ChunkOptions {
        chunk_dims: Some(vec![256]),
        ..ChunkOptions::default()
    };
    let set = chunked_write::compress_chunks(
        crate::file_writer::WIDTHS,
        &raw,
        &[u64::try_from(count * 256).unwrap()],
        filters::basic_chunk_context(&[256], 4),
        &options,
        None,
        FillPattern::ZERO,
        FillTime::IfSet,
        StorageAllocation::Allocated,
    )
    .unwrap();
    let geometry = set.array_geometry().unwrap();
    disk_log::start_write_ranges(count + 64);
    let (header, measured) =
        allocation::measure(&format!("page_creation_encoding_{count}"), || {
            engine.write_array_chunk_set(&set, geometry).unwrap()
        });
    assert!(
        measured.peak_bytes < u64::try_from(raw.len() / 2).unwrap(),
        "{measured:?}, payload={}",
        raw.len()
    );
    assert!(header.layout.encoded_size() > 0);
    let issued = disk_log::take_write_ranges();
    let payload = &issued[..count];
    let start = payload[0].0;
    assert_eq!(
        payload,
        (0..count)
            .map(|index| (start + u64::try_from(index * 1_024).unwrap(), 1_024))
            .collect::<Vec<_>>()
    );
    assert_eq!(engine.image().read_exact_at(start, raw.len()).unwrap(), raw);
    let (control, copied) = allocation::measure(&format!("page_creation_assembly_{count}"), || {
        chunked_write::assemble_chunked_at(&set, RelativeAddress::new(0)).unwrap()
    });
    assert!(control.data_bytes.starts_with(&raw));
    assert!(
        copied.live_bytes >= u64::try_from(raw.len()).unwrap(),
        "{copied:?}"
    );
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
fn staging_preserves_payload_allocation_with_stored_variable_length_sizes(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let mut builder = DatasetBuilder::new("values");
    builder.with_vlen_strings(&["alpha", "", "gamma"]);
    let pointer = builder.staged_data().unwrap().unwrap().as_ptr();
    let capacity = builder.staged_data().unwrap().unwrap().capacity();
    let datatype = builder.staged_datatype().unwrap().clone();
    builder.set_fill(Some(StagedFill::source(datatype, vec![0; 16])));
    builder.set_attr(
        "labels",
        AttrValue::VarLenStringArray(vec!["one".into(), "two".into()]),
    );
    let mut prepared =
        super::flatten_dataset(widths, builder, PathComponentBuf::new("values").unwrap()).unwrap();
    let stride = VariableLengthDescriptor::serialized_size(offsets);
    assert_eq!(prepared.extent, u64::try_from(3 * stride).unwrap());
    assert_eq!(prepared.storage.raw().len(), 3 * stride);
    assert_eq!(prepared.storage.raw().as_ptr(), pointer);
    assert_eq!(prepared.storage.raw_mut().unwrap().capacity(), capacity);
    assert_eq!(prepared.fill.as_ref().unwrap().as_bytes(), vec![0; stride]);
    assert_eq!(prepared.attrs[0].raw_data.len(), 2 * stride);
    assert_eq!(
        prepared.storage.vl_patch_offsets(),
        Some([0, stride, 2 * stride].as_slice())
    );
    assert_eq!(prepared.storage.staged_vl_collections().unwrap().len(), 1);
}

#[rstest]
#[case::two(OffsetWidth::Two, 10)]
#[case::four(OffsetWidth::Four, 12)]
#[case::eight(OffsetWidth::Eight, 16)]
fn overwrites_prepare_variable_length_bytes_once_before_application(
    #[case] offsets: OffsetWidth,
    #[case] stride: usize,
) {
    let mut builder = DatasetBuilder::new("values");
    builder.with_vlen_strings(&["first", "second"]);
    let pointer = builder.staged_data().unwrap().unwrap().as_ptr();
    let mut prepared = PreparedDataset::parse(LengthWidth::Two, builder)
        .unwrap()
        .into_overwrite()
        .unwrap()
        .into_widths(FormatWidths {
            offsets,
            lengths: LengthWidth::Two,
        })
        .unwrap();
    assert_eq!(prepared.raw().len(), 2 * stride);
    let (bytes, staging) = prepared.take_payload();
    assert_eq!(bytes.as_ptr(), pointer);
    assert_eq!(staging.unwrap().patch_offsets, [0, stride]);
}

#[rstest]
#[case::dimension(65_536, None, 65_536)]
#[case::maximum(1, Some(MaxExtent::fixed(65_536).unwrap()), 65_536)]
#[case::dimension_unlimited(65_536, Some(MaxExtent::unlimited()), 65_536)]
fn staged_declarations_reject_unrepresentable_length_fields(
    #[case] dimension: u64,
    #[case] maximum: Option<MaxExtent>,
    #[case] length: u64,
) {
    let mut builder = DatasetBuilder::new("values");
    builder.with_unallocated_storage(Datatype::u8(), &[dimension]);
    if let Some(maximum) = maximum {
        builder.with_maxshape(&[maximum]);
    }
    let result = super::flatten_dataset(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Two,
        },
        builder,
        PathComponentBuf::new("values").unwrap(),
    );
    let Err(error) = result else {
        panic!("the unrepresentable declaration must fail");
    };
    assert!(
        matches!(error, Error::Format(FormatError::LengthTooLarge { length: actual, length_size: 2 }) if actual == length),
        "{error:?}"
    );
}

#[rstest]
#[case::two(LengthWidth::Two, MaxExtent::fixed(0xffff).unwrap())]
#[case::four(LengthWidth::Four, MaxExtent::fixed(0xffff_ffff).unwrap())]
#[case::eight(LengthWidth::Eight, MaxExtent::unlimited())]
fn staged_declarations_store_an_unlimited_maximum_as_the_length_width_maximum(
    #[case] lengths: LengthWidth,
    #[case] stored: MaxExtent,
) {
    let mut builder = DatasetBuilder::new("values");
    builder
        .with_unallocated_storage(Datatype::u8(), &[3, 4])
        .with_chunks(&[1024, 4])
        .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(4).unwrap()]);
    let staged = super::flatten_dataset(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths,
        },
        builder,
        PathComponentBuf::new("values").unwrap(),
    )
    .unwrap();
    assert_eq!(staged.ds.dimensions(), [3, 4]);
    assert_eq!(
        staged.ds.max_dimensions(),
        Some([stored, MaxExtent::fixed(4).unwrap()].as_slice())
    );
    assert_eq!(staged.maxshape.as_deref(), staged.ds.max_dimensions());
}

#[rstest]
#[case::creation(false)]
#[case::overwrite(true)]
fn dataset_preparation_rejects_unrepresentable_heap_collections(#[case] overwrite: bool) {
    let mut builder = DatasetBuilder::new("values");
    builder.with_vlen_strings(&[&"x".repeat(70_000)]);
    let length = u64::try_from(builder.staged_vl_collections().unwrap()[0].len()).unwrap();
    assert!(length > u64::from(u16::MAX));
    let error = preparation_error(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Two,
        },
        builder,
        overwrite,
    );
    assert!(
        matches!(error, Error::Format(FormatError::LengthTooLarge { length: actual, length_size: 2 }) if actual == length),
        "{error:?}"
    );
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
fn dataset_preparation_rejects_narrow_legacy_references(
    #[case] offsets: OffsetWidth,
    #[values(false, true)] overwrite: bool,
) {
    let mut builder = DatasetBuilder::new("values");
    builder.with_raw_data(type_builders::make_object_reference_type(), vec![0; 8], 1);
    let error = preparation_error(
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
        builder,
        overwrite,
    );
    assert!(
        matches!(error, Error::Format(FormatError::ReferenceWidthUnsupported { offset_size }) if offset_size == offsets.get()),
        "{error:?}"
    );
}

fn preparation_error(widths: FormatWidths, builder: DatasetBuilder, overwrite: bool) -> Error {
    let result = if overwrite {
        PreparedDataset::parse(widths.lengths, builder)
            .unwrap()
            .into_overwrite()
            .unwrap()
            .into_widths(widths)
            .map(|_| ())
            .map_err(Error::Format)
    } else {
        super::flatten_dataset(widths, builder, PathComponentBuf::new("values").unwrap())
            .map(|_| ())
    };
    let Err(error) = result else {
        panic!("the unrepresentable preparation must fail");
    };
    error
}

#[rstest]
#[case::dataset(false)]
#[case::attribute(true)]
fn flatten_dataset_rejects_source_index_committed_datatype_target(#[case] attribute: bool) {
    let mut builder = DatasetBuilder::new("values");
    builder.with_data::<i32>(&[1]);
    if attribute {
        let message = type_builders::build_attr_message("a", &AttrValue::I32(1)).unwrap();
        builder.set_attr_verbatim(message, Some(ObjectTarget::SourceIndex(0)));
    } else {
        builder.with_committed_datatype_target(ObjectTarget::SourceIndex(0));
    }
    let err = super::flatten_dataset(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        builder,
        PathComponentBuf::new("values").unwrap(),
    )
    .err()
    .expect("source-index target must be rejected");
    let Error::Format(FormatError::Internal(reason)) = &err else {
        panic!("expected FormatError::Internal, got {err:?}");
    };
    assert_eq!(reason, "a source object index reaches a path writer");
}
