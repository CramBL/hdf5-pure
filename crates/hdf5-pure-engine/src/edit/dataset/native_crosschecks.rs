#![cfg(test)]

use std::path::Path;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataspaceFormatExt as _;
use hdf5_pure_format::__private::DatatypeLocation;
use hdf5_pure_format::__private::Encode as _;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::MessageFlags;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::{attr, dataset};

use crate::dataset_request::PreparedFill;
use crate::edit::AppendBuilder;
use crate::edit::WriteEngine;
use crate::edit::context;
use crate::edit::object_header;
use crate::error::Error;
use crate::file_writer;
use crate::object_path::PathComponentBuf;
use crate::source::OpenedSource;
use crate::source::{BytesSource, OriginalSource as _, SourceReader};
use crate::type_builders::{self, DatasetBuilderExt as _};
use crate::{DatasetBuilder, File, FileBuilder, LibVer};

#[derive(Clone, Copy, Debug)]
enum IndexCase {
    Empty,
    Fixed,
    Single,
    Unlimited,
}

impl IndexCase {
    fn initial(self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Fixed | Self::Unlimited => 5,
            Self::Single => 3,
        }
    }

    fn maximum(self) -> Option<usize> {
        match self {
            Self::Empty | Self::Fixed => Some(12),
            Self::Single => Some(4),
            Self::Unlimited => None,
        }
    }

    fn grown(self) -> usize {
        match self {
            Self::Empty | Self::Single => 4,
            Self::Fixed | Self::Unlimited => 10,
        }
    }

    fn matches(self, index: ChunkIndexLayout) -> bool {
        match self {
            Self::Empty | Self::Fixed => matches!(index, ChunkIndexLayout::FixedArray { .. }),
            Self::Single => matches!(index, ChunkIndexLayout::SingleChunk { .. }),
            Self::Unlimited => matches!(index, ChunkIndexLayout::ExtensibleArray { .. }),
        }
    }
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
fn finite_append_plans_preserve_native_chunks_at_independent_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[values(IndexCase::Empty, IndexCase::Fixed, IndexCase::Single)] index: IndexCase,
    #[values(false, true)] filtered: bool,
) {
    append_native_dataset(FormatWidths { offsets, lengths }, index, filtered);
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn unlimited_append_plans_preserve_native_chunks_at_selected_offset_width(
    #[case] offsets: OffsetWidth,
    #[values(false, true)] filtered: bool,
) {
    append_native_dataset(
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
        IndexCase::Unlimited,
        filtered,
    );
}

fn append_native_dataset(widths: FormatWidths, index_case: IndexCase, filtered: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("append.h5");
    create_native_dataset(&path, widths, 512, index_case, filtered);
    let mut bytes = std::fs::read(&path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    assert_eq!(located.widths, widths);
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let root = WriteEngine::gather_oh_messages(
        &BytesSource::new(bytes.as_slice()),
        addresses
            .to_physical(located.superblock.root_group_address())
            .unwrap(),
        addresses,
        widths,
    )
    .unwrap();
    let mut link = root_link(&root);
    let LinkTarget::Hard {
        object_header_address,
    } = link.link_target
    else {
        panic!("the native dataset must have a hard link");
    };
    let mut builder = AppendBuilder::new();
    builder.append(
        &(u32::try_from(index_case.initial() + 1).unwrap()
            ..=u32::try_from(index_case.grown()).unwrap())
            .collect::<Vec<_>>(),
    );
    let plan = {
        let source = BytesSource::new(bytes.as_slice());
        let opened = OpenedSource::from_source(&source, ImageFormat::new(widths, addresses));
        let dataset_addr = ObjectId::resolve(addresses, object_header_address).unwrap();
        let region = WriteEngine::gather_oh_messages(
            &source,
            dataset_addr.header_address(),
            addresses,
            widths,
        )
        .unwrap();
        let (dataspace, layout) = dataset_layout(&region);
        let DataLayout::Chunked { index, .. } = layout else {
            panic!("the native dataset must use chunks");
        };
        assert!(index_case.matches(index), "{index:?}");
        let chunks = hdf5_pure_metadata::__private::chunk_index::enumerate_chunks(
            &opened.physical_view().stored(),
            &layout,
            &dataspace,
            widths,
        )
        .unwrap();
        let inspection = super::AppendHeaderInspection::parse(&region, widths).unwrap();
        let new_elems = inspection.validate_builder(&builder).unwrap();
        let current_dim0 = inspection.current_dim0();
        let new_dim0 = inspection
            .checked_grown_dim(current_dim0, new_elems)
            .unwrap();
        inspection
            .require_consistent_index(&opened, widths)
            .unwrap();
        let (kept_chunks, partial_tail) = inspection
            .plan_dense_existing_chunks(&opened, widths)
            .unwrap();
        inspection
            .require_partial_tail_allowed(current_dim0, builder.options())
            .unwrap();
        let index = inspection.plan_index(widths, new_dim0).unwrap();
        let chunk_dims_u32 = inspection.chunk_dims_u32().unwrap();
        let new_dataspace_body = inspection.new_dataspace_body(widths, new_dim0).unwrap();
        let flags = inspection.flags();
        let element_size = inspection.element_size();
        let raw_size = inspection.raw_size();
        let has_filters = inspection.has_filters();
        let partial_info = partial_tail.map(|tail| tail.chunk);
        let encoder = inspection.into_encoder();
        let new_chunks = encoder
            .encode_chunks(
                &opened,
                partial_info.as_ref(),
                current_dim0,
                new_dim0,
                builder.raw(),
            )
            .unwrap();
        assert_eq!(kept_chunks.len(), index_case.initial() / 4);
        assert_eq!(
            kept_chunks
                .iter()
                .map(|chunk| chunk.address)
                .collect::<Vec<_>>(),
            chunks
                .iter()
                .take(index_case.initial() / 4)
                .map(|chunk| chunk.address)
                .collect::<Vec<_>>()
        );
        (
            region,
            new_dataspace_body,
            flags,
            chunk_dims_u32,
            element_size,
            raw_size,
            has_filters,
            index,
            kept_chunks,
            new_chunks,
        )
    };
    let (
        region,
        new_dataspace_body,
        flags,
        chunk_dims_u32,
        element_size,
        raw_size,
        has_filters,
        index,
        mut kept_chunks,
        new_chunks,
    ) = plan;
    for chunk in new_chunks {
        let address = append_checked(&mut bytes, widths, addresses, chunk.bytes());
        kept_chunks.push(ChunkRecord {
            address,
            stored_size: chunk.stored_size(),
            filter_mask: chunk.filter_mask(),
        });
    }
    let index_address = addresses
        .to_stored(PhysicalAddress::new(u64::try_from(bytes.len()).unwrap()))
        .unwrap();
    let encoded = index
        .build_at(widths, &kept_chunks, raw_size, has_filters, index_address)
        .unwrap();
    assert_eq!(
        u64::try_from(encoded.len()).unwrap(),
        index
            .encoded_len(widths, &kept_chunks, raw_size, has_filters)
            .unwrap()
    );
    append_checked(&mut bytes, widths, addresses, &encoded);
    let layout = index
        .kind
        .prepare_layout(
            widths,
            flags,
            &chunk_dims_u32,
            element_size,
            &kept_chunks,
            Some(index_address),
            has_filters,
        )
        .unwrap();
    let region = super::replace_dataspace_message(&region, &new_dataspace_body).unwrap();
    let region = super::replace_layout_message(&region, layout).unwrap();
    let (dataspace, layout) = dataset_layout(&region);
    assert_eq!(
        dataspace.dimensions(),
        [u64::try_from(index_case.grown()).unwrap()]
    );
    let DataLayout::Chunked { index, .. } = layout else {
        panic!("append must retain chunked storage");
    };
    assert!(index_case.matches(index), "{index:?}");
    let header = object_header::build_v2_object_header(&region).unwrap();
    link.link_target = LinkTarget::Hard {
        object_header_address: append_checked(&mut bytes, widths, addresses, &header),
    };
    let root = root.with_bytes(
        root.splice_first(MessageType::LINK)
            .unwrap()
            .unwrap()
            .replace_typed_body(link.encoding(widths.offsets).unwrap())
            .unwrap(),
    );
    let header = object_header::build_v2_object_header(&root).unwrap();
    let mut block = located.superblock;
    block.set_root_group_address(append_checked(&mut bytes, widths, addresses, &header));
    block.set_eof_address(EofAddress::new(u64::try_from(bytes.len()).unwrap()));
    let encoded = hdf5_pure_format::__private::write::Superblock::new(&block)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[512..512 + encoded.len()].copy_from_slice(&encoded);
    std::fs::write(&path, &bytes).unwrap();
    {
        let native = file::libhdf5_open(&path);
        let dataset = native.dataset("values").unwrap();
        assert_eq!(dataset.shape(), [index_case.grown()]);
        assert_eq!(
            dataset.read_raw::<u32>().unwrap(),
            (1..=u32::try_from(index_case.grown()).unwrap()).collect::<Vec<_>>()
        );
    }
    let reopened = File::from_bytes(bytes).unwrap();
    assert_eq!(
        reopened.dataset("values").unwrap().read::<u32>().unwrap(),
        (1..=u32::try_from(index_case.grown()).unwrap()).collect::<Vec<_>>()
    );
    reopened.close().unwrap();
    directory.close().unwrap();
}

fn create_native_dataset(
    path: &Path,
    widths: FormatWidths,
    userblock: u64,
    index: IndexCase,
    filtered: bool,
) {
    let native =
        file::libhdf5_create_v110_with_widths(path, widths.offsets, widths.lengths, userblock);
    let mut builder = native
        .new_dataset_builder()
        .empty_as(ByteOrder::LittleEndian.u32_datatype());
    builder = builder.chunk((4,));
    if filtered {
        builder = builder.deflate(1);
    }
    let dataset = match index.maximum() {
        Some(maximum) => builder
            .shape((index.initial().max(4)..=maximum,))
            .create("values")
            .unwrap(),
        None => builder
            .shape((index.initial()..,))
            .create("values")
            .unwrap(),
    };
    dataset.resize((index.initial(),)).unwrap();
    dataset
        .write_raw(&(1..=u32::try_from(index.initial()).unwrap()).collect::<Vec<_>>())
        .unwrap();
}

fn root_link(region: &super::OhRegion) -> LinkMessage {
    let mut position = 0;
    while let Some((kind, start, end)) = region.next_message(position).unwrap() {
        if kind == MessageType::LINK {
            let link = LinkMessage::parse(&region[start..end], region.widths().offsets).unwrap();
            assert_eq!(link.name, "values");
            return link;
        }
        position = end;
    }
    panic!("the native root must contain the dataset link");
}

fn dataset_layout(region: &super::OhRegion) -> (Dataspace, DataLayout) {
    let mut dataspace = None;
    let mut layout = None;
    let mut position = 0;
    while let Some((kind, start, end)) = region.next_message(position).unwrap() {
        if kind == MessageType::DATASPACE {
            dataspace =
                Some(Dataspace::from_record(&region[start..end], region.widths().lengths).unwrap());
        } else if kind == MessageType::DATA_LAYOUT {
            layout = Some(
                DataLayout::decode_prefix(&region[start..end], region.widths())
                    .unwrap()
                    .into_value()
                    .into_layout(),
            );
        }
        position = end;
    }
    (dataspace.unwrap(), layout.unwrap())
}

fn append_checked(
    bytes: &mut Vec<u8>,
    widths: FormatWidths,
    addresses: AddressMap,
    contents: &[u8],
) -> RelativeAddress {
    let start = PhysicalAddress::new(u64::try_from(bytes.len()).unwrap());
    context::require_range(
        widths.offsets,
        addresses,
        FileRange::new(start, u64::try_from(contents.len()).unwrap()).unwrap(),
    )
    .unwrap();
    bytes.extend_from_slice(contents);
    addresses.to_stored(start).unwrap()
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
fn finite_append_rejects_growth_beyond_native_maximum(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("maximum.h5");
    let widths = FormatWidths { offsets, lengths };
    create_native_dataset(&path, widths, 512, IndexCase::Single, false);
    let bytes = std::fs::read(&path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let source = BytesSource::new(bytes.as_slice());
    let root = WriteEngine::gather_oh_messages(
        &source,
        addresses
            .to_physical(located.superblock.root_group_address())
            .unwrap(),
        addresses,
        widths,
    )
    .unwrap();
    let LinkTarget::Hard {
        object_header_address,
    } = root_link(&root).link_target
    else {
        panic!("a dataset must have a hard link");
    };
    let mut builder = AppendBuilder::new();
    builder.append(&[4_u32, 5]);
    let opened = OpenedSource::from_source(&source, ImageFormat::new(widths, addresses));
    let dataset_region = WriteEngine::gather_oh_messages(
        &opened,
        ObjectId::resolve(addresses, object_header_address)
            .unwrap()
            .header_address(),
        addresses,
        widths,
    )
    .unwrap();
    let inspection = super::AppendHeaderInspection::parse(&dataset_region, widths).unwrap();
    let new_elems = inspection.validate_builder(&builder).unwrap();
    let error = inspection
        .checked_grown_dim(inspection.current_dim0(), new_elems)
        .err()
        .unwrap();
    assert!(
        matches!(
            error,
            Error::AppendUnsupported("append exceeds the dataset's maximum first dimension")
        ),
        "{error:?}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    {
        let native = file::libhdf5_open(&path);
        assert_eq!(
            native.dataset("values").unwrap().read_raw::<u32>().unwrap(),
            [1, 2, 3]
        );
    }
    directory.close().unwrap();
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
fn staged_variable_length_storage_is_native_readable_at_independent_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("strings.h5");
    drop(file::libhdf5_create_with_widths(
        &path, offsets, lengths, 512,
    ));
    let mut bytes = std::fs::read(&path).unwrap();
    let located = superblock::read(bytes.as_slice()).unwrap();
    let widths = located.widths;
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let mut root = WriteEngine::gather_oh_messages(
        &BytesSource::new(bytes.as_slice()),
        addresses
            .to_physical(located.superblock.root_group_address())
            .unwrap(),
        addresses,
        widths,
    )
    .unwrap();
    let mut builder = DatasetBuilder::new("values");
    builder.with_vlen_strings(&["alpha", "", "ζ"]);
    builder.set_attr("label", AttrValue::VarLenString("payload".into()));
    let mut dataset =
        super::flatten_dataset(widths, builder, PathComponentBuf::new("values").unwrap()).unwrap();
    let heaps = dataset
        .storage
        .staged_vl_collections()
        .unwrap()
        .iter()
        .map(|collection| append_checked(&mut bytes, widths, addresses, collection).get())
        .collect::<Vec<_>>();
    dataset
        .storage
        .resolve_vl_references(offsets, &heaps)
        .unwrap();
    for (index, collections) in dataset.take_vl_attrs() {
        let heaps = collections
            .iter()
            .map(|collection| append_checked(&mut bytes, widths, addresses, collection).get())
            .collect::<Vec<_>>();
        type_builders::patch_vl_refs_with_width(
            offsets,
            &mut dataset.attrs[index].raw_data,
            &heaps,
        )
        .unwrap();
    }
    let data = append_checked(&mut bytes, widths, addresses, dataset.storage.raw());
    let header = file_writer::build_dataset_oh(
        &dataset.dt,
        &DatatypeLocation::Inline,
        &dataset.ds,
        file_writer::contiguous_data_layout(LibVer::V110, data, dataset.extent, widths).unwrap(),
        &dataset.attrs,
        None,
        dataset.fill_time,
        dataset.fill.as_ref().map(PreparedFill::as_bytes),
        file_writer::HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS.with_widths(widths),
    )
    .unwrap();
    let dataset_addr = append_checked(&mut bytes, widths, addresses, &header);
    root.push_message(
        &file_writer::make_link("values", dataset_addr)
            .encoding(offsets)
            .unwrap(),
        MessageFlags::NONE,
        0,
    )
    .unwrap();
    let root_header = object_header::build_v2_object_header(&root).unwrap();
    let mut block = located.superblock;
    block.set_root_group_address(append_checked(&mut bytes, widths, addresses, &root_header));
    block.set_eof_address(EofAddress::new(u64::try_from(bytes.len()).unwrap()));
    let encoded = hdf5_pure_format::__private::write::Superblock::new(&block)
        .unwrap()
        .to_bytes()
        .unwrap();
    bytes[512..512 + encoded.len()].copy_from_slice(&encoded);
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        dataset::read_libhdf5_strings(&path, "values"),
        ["alpha", "", "ζ"]
    );
    {
        let native = file::libhdf5_open(&path);
        let dataset = native.dataset("values").unwrap();
        assert_eq!(attr::unicode_array(&dataset, "label"), ["payload"]);
    }
    let reopened = File::from_bytes(bytes).unwrap();
    assert_eq!(
        reopened.dataset("values").unwrap().read_string().unwrap(),
        ["alpha", "", "ζ"]
    );
    reopened.close().unwrap();
    directory.close().unwrap();
}

#[rstest]
#[case::empty(IndexCase::Empty)]
#[case::fixed(IndexCase::Fixed)]
#[case::single(IndexCase::Single)]
fn finite_staged_commits_preserve_native_values(
    #[case] index: IndexCase,
    #[values(false, true)] filtered: bool,
    #[values(false, true)] paged: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("commit.h5");
    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    if paged {
        let mut builder = FileBuilder::new();
        builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
        let dataset = builder.create_dataset("values");
        dataset
            .with_data::<u32>(&(1..=u32::try_from(index.initial()).unwrap()).collect::<Vec<_>>())
            .with_chunks(&[4])
            .with_maxshape(&[
                MaxExtent::fixed(u64::try_from(index.maximum().unwrap()).unwrap()).unwrap(),
            ]);
        if filtered {
            dataset.with_deflate(DeflateLevel::One);
        }
        builder.write(&path).unwrap();
    } else {
        create_native_dataset(&path, widths, 0, index, filtered);
    }
    assert!(index.matches(stored_index(&path)));
    {
        let native = file::libhdf5_open(&path);
        assert_eq!(
            native.dataset("values").unwrap().read_raw::<u32>().unwrap(),
            (1..=u32::try_from(index.initial()).unwrap()).collect::<Vec<_>>()
        );
    }
    let edited = crate::reader::test_util::open_rw(&path).unwrap();
    let mut target = edited.dataset("values").unwrap();
    target
        .append_staged(|append| {
            append.append(
                &(u32::try_from(index.initial() + 1).unwrap()
                    ..=u32::try_from(index.grown()).unwrap())
                    .collect::<Vec<_>>(),
            );
        })
        .unwrap();
    drop(target);
    edited.commit().unwrap();
    assert_eq!(
        edited.dataset("values").unwrap().read::<u32>().unwrap(),
        (1..=u32::try_from(index.grown()).unwrap()).collect::<Vec<_>>()
    );
    edited.close().unwrap();
    assert!(index.matches(stored_index(&path)));
    let located = superblock::read(std::fs::read(&path).unwrap().as_slice()).unwrap();
    assert_eq!(located.widths, widths);
    {
        let native = file::libhdf5_open(&path);
        let dataset = native.dataset("values").unwrap();
        assert_eq!(dataset.shape(), [index.grown()]);
        assert_eq!(
            dataset.read_raw::<u32>().unwrap(),
            (1..=u32::try_from(index.grown()).unwrap()).collect::<Vec<_>>()
        );
    }
    directory.close().unwrap();
}

fn stored_index(path: &Path) -> ChunkIndexLayout {
    let bytes = std::fs::read(path).unwrap();
    let source = BytesSource::new(bytes.as_slice());
    let located = superblock::read(&SourceReader::new(&source)).unwrap();
    let addresses = AddressMap::from_effective_base(located.superblock.base_address());
    let root = WriteEngine::gather_oh_messages(
        &source,
        addresses
            .to_physical(located.superblock.root_group_address())
            .unwrap(),
        addresses,
        located.widths,
    )
    .unwrap();
    let LinkTarget::Hard {
        object_header_address,
    } = root_link(&root).link_target
    else {
        panic!("the dataset must have a hard link");
    };
    let region = WriteEngine::gather_oh_messages(
        &source,
        addresses.to_physical(object_header_address).unwrap(),
        addresses,
        located.widths,
    )
    .unwrap();
    let (_, layout) = dataset_layout(&region);
    let DataLayout::Chunked { index, .. } = layout else {
        panic!("the dataset must retain chunks");
    };
    index
}
