#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure::AttrValue;
use hdf5_pure::ChunkIndex;
use hdf5_pure::DatasetBuilder;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileCreateProperties;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FormatError;
use hdf5_pure::Layout as DiskLayout;
use hdf5_pure::LengthWidth;
use hdf5_pure::MaxExtent;
use hdf5_pure::Object;
use hdf5_pure::OffsetWidth;
use hdf5_pure::PersistedFreeSections;
use hdf5_pure::RepackOptions;
use hdf5_pure::UserblockSize;
use hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT;
use hdf5_pure_format::__private::BTREE_V2_HUGE_OBJECT_DIRECT;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapHeader;
use libhdf5::ObjectReference as _;
use libhdf5::ObjectReference1;
use libhdf5::ReferencedObject;
use libhdf5::plist::file_create::Sizeof;
use libhdf5::plist::file_create::SizeofInfo;
use libhdf5::types::VarLenUnicode;
use rstest::rstest;
use test_util_hdf5::object_copy;

#[derive(Clone, Copy, Debug)]
enum SupportedStorage {
    Bounded {
        lengths: LengthWidth,
        layout: BoundedLayout,
    },
    Extensible(ExtensibleLayout),
}

impl SupportedStorage {
    fn lengths(self) -> LengthWidth {
        match self {
            Self::Bounded { lengths, .. } => lengths,
            Self::Extensible(_) => LengthWidth::Eight,
        }
    }

    fn layout(self) -> Layout {
        match self {
            Self::Bounded { layout, .. } => layout.into(),
            Self::Extensible(layout) => layout.into(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    Contiguous,
    Extensible,
    FilteredExtensible,
    FilteredFixed,
    FilteredSingle,
    Fixed,
    Single,
}

impl From<BoundedLayout> for Layout {
    fn from(layout: BoundedLayout) -> Self {
        match layout {
            BoundedLayout::Contiguous => Self::Contiguous,
            BoundedLayout::FilteredFixed => Self::FilteredFixed,
            BoundedLayout::FilteredSingle => Self::FilteredSingle,
            BoundedLayout::Fixed => Self::Fixed,
            BoundedLayout::Single => Self::Single,
        }
    }
}

impl From<ExtensibleLayout> for Layout {
    fn from(layout: ExtensibleLayout) -> Self {
        match layout {
            ExtensibleLayout::Extensible => Self::Extensible,
            ExtensibleLayout::FilteredExtensible => Self::FilteredExtensible,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum BoundedLayout {
    Contiguous,
    FilteredFixed,
    FilteredSingle,
    Fixed,
    Single,
}

#[derive(Clone, Copy, Debug)]
enum ExtensibleLayout {
    Extensible,
    FilteredExtensible,
}

#[derive(Clone, Copy, Debug)]
enum Space {
    Default,
    FsmAggr,
    Page,
}

#[rstest]
#[case::two_two_contiguous_fsm_aggr(
    OffsetWidth::Two,
    LengthWidth::Two,
    BoundedLayout::Contiguous,
    Space::FsmAggr,
    false,
    false
)]
#[case::two_two_filtered_fixed_default(
    OffsetWidth::Two,
    LengthWidth::Two,
    BoundedLayout::FilteredFixed,
    Space::Default,
    true,
    true
)]
#[case::two_four_fixed_page(
    OffsetWidth::Two,
    LengthWidth::Four,
    BoundedLayout::Fixed,
    Space::Page,
    false,
    false
)]
#[case::two_four_filtered_single_page(
    OffsetWidth::Two,
    LengthWidth::Four,
    BoundedLayout::FilteredSingle,
    Space::Page,
    true,
    false
)]
#[case::two_eight_single_page(
    OffsetWidth::Two,
    LengthWidth::Eight,
    BoundedLayout::Single,
    Space::Page,
    false,
    false
)]
#[case::two_eight_contiguous_page(
    OffsetWidth::Two,
    LengthWidth::Eight,
    BoundedLayout::Contiguous,
    Space::Page,
    true,
    false
)]
#[case::four_two_fixed_fsm_aggr(
    OffsetWidth::Four,
    LengthWidth::Two,
    BoundedLayout::Fixed,
    Space::FsmAggr,
    false,
    false
)]
#[case::four_two_contiguous_page(
    OffsetWidth::Four,
    LengthWidth::Two,
    BoundedLayout::Contiguous,
    Space::Page,
    true,
    false
)]
#[case::four_four_filtered_fixed_page(
    OffsetWidth::Four,
    LengthWidth::Four,
    BoundedLayout::FilteredFixed,
    Space::Page,
    false,
    false
)]
#[case::four_four_single_fsm_aggr(
    OffsetWidth::Four,
    LengthWidth::Four,
    BoundedLayout::Single,
    Space::FsmAggr,
    true,
    false
)]
#[case::four_eight_fixed_default(
    OffsetWidth::Four,
    LengthWidth::Eight,
    BoundedLayout::Fixed,
    Space::Default,
    false,
    true
)]
#[case::four_eight_filtered_single_page(
    OffsetWidth::Four,
    LengthWidth::Eight,
    BoundedLayout::FilteredSingle,
    Space::Page,
    true,
    false
)]
#[case::eight_two_single_default(
    OffsetWidth::Eight,
    LengthWidth::Two,
    BoundedLayout::Single,
    Space::Default,
    false,
    true
)]
#[case::eight_two_filtered_single_fsm_aggr(
    OffsetWidth::Eight,
    LengthWidth::Two,
    BoundedLayout::FilteredSingle,
    Space::FsmAggr,
    true,
    true
)]
#[case::eight_four_contiguous_default(
    OffsetWidth::Eight,
    LengthWidth::Four,
    BoundedLayout::Contiguous,
    Space::Default,
    false,
    true
)]
#[case::eight_four_fixed_page(
    OffsetWidth::Eight,
    LengthWidth::Four,
    BoundedLayout::Fixed,
    Space::Page,
    true,
    true
)]
#[case::eight_eight_filtered_single_default(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    BoundedLayout::FilteredSingle,
    Space::Default,
    false,
    false
)]
#[case::eight_eight_filtered_fixed_fsm_aggr(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    BoundedLayout::FilteredFixed,
    Space::FsmAggr,
    true,
    true
)]
fn creates_files_with_independent_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] layout: BoundedLayout,
    #[case] space: Space,
    #[case] dense: bool,
    #[case] streamed: bool,
) {
    assert_creates_file(
        offsets,
        SupportedStorage::Bounded { lengths, layout },
        space,
        dense,
        streamed,
    );
}

#[rstest]
#[case::two_eight_default_extensible(
    OffsetWidth::Two,
    ExtensibleLayout::Extensible,
    Space::Default,
    false,
    false
)]
#[case::two_eight_fsm_aggr_filtered(
    OffsetWidth::Two,
    ExtensibleLayout::FilteredExtensible,
    Space::FsmAggr,
    true,
    true
)]
#[case::two_eight_page_extensible(
    OffsetWidth::Two,
    ExtensibleLayout::Extensible,
    Space::Page,
    true,
    false
)]
#[case::four_eight_default_filtered(
    OffsetWidth::Four,
    ExtensibleLayout::FilteredExtensible,
    Space::Default,
    true,
    false
)]
#[case::four_eight_fsm_aggr_extensible(
    OffsetWidth::Four,
    ExtensibleLayout::Extensible,
    Space::FsmAggr,
    false,
    true
)]
#[case::four_eight_page_filtered(
    OffsetWidth::Four,
    ExtensibleLayout::FilteredExtensible,
    Space::Page,
    false,
    true
)]
#[case::eight_eight_default_extensible(
    OffsetWidth::Eight,
    ExtensibleLayout::Extensible,
    Space::Default,
    false,
    true
)]
#[case::eight_eight_fsm_aggr_filtered(
    OffsetWidth::Eight,
    ExtensibleLayout::FilteredExtensible,
    Space::FsmAggr,
    false,
    false
)]
#[case::eight_eight_page_extensible(
    OffsetWidth::Eight,
    ExtensibleLayout::Extensible,
    Space::Page,
    true,
    true
)]
fn creates_extensible_datasets_with_eight_byte_lengths(
    #[case] offsets: OffsetWidth,
    #[case] layout: ExtensibleLayout,
    #[case] space: Space,
    #[case] dense: bool,
    #[case] streamed: bool,
) {
    assert_creates_file(
        offsets,
        SupportedStorage::Extensible(layout),
        space,
        dense,
        streamed,
    );
}

#[derive(Clone, Copy, Debug)]
enum Creation {
    Edit,
    Finish,
    FinishTo,
}

#[rstest]
#[case::two_two_one_edit(OffsetWidth::Two, LengthWidth::Two, &[3], &[1024], Creation::Edit)]
#[case::two_two_one_finish(OffsetWidth::Two, LengthWidth::Two, &[3], &[1024], Creation::Finish)]
#[case::two_two_one_finish_to(OffsetWidth::Two, LengthWidth::Two, &[3], &[1024], Creation::FinishTo)]
#[case::four_two_one_finish(OffsetWidth::Four, LengthWidth::Two, &[3], &[1024], Creation::Finish)]
#[case::eight_two_one_edit(OffsetWidth::Eight, LengthWidth::Two, &[3], &[1024], Creation::Edit)]
#[case::four_four_one_edit(OffsetWidth::Four, LengthWidth::Four, &[3], &[1 << 20], Creation::Edit)]
#[case::four_four_one_finish_to(OffsetWidth::Four, LengthWidth::Four, &[3], &[1 << 20], Creation::FinishTo)]
#[case::eight_four_one_finish(OffsetWidth::Eight, LengthWidth::Four, &[3], &[1 << 20], Creation::Finish)]
#[case::four_two_two_edit(OffsetWidth::Four, LengthWidth::Two, &[3, 4], &[512, 512], Creation::Edit)]
#[case::eight_two_two_finish(OffsetWidth::Eight, LengthWidth::Two, &[3, 4], &[512, 512], Creation::Finish)]
#[case::eight_two_two_finish_to(OffsetWidth::Eight, LengthWidth::Two, &[3, 4], &[512, 512], Creation::FinishTo)]
fn unlimited_maxima_at_narrow_lengths_reopen_with_the_length_width_maximum(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] shape: &[u64],
    #[case] chunks: &[u64],
    #[case] creation: Creation,
) {
    let maximum = u64::MAX >> (64 - 8 * lengths.get());
    let stored = vec![MaxExtent::fixed(maximum).unwrap(); shape.len()];
    let declared = vec![MaxExtent::unlimited(); shape.len()];
    let values: Vec<i32> = (0..i32::try_from(shape.iter().product::<u64>()).unwrap()).collect();
    let configure = |dataset: &mut DatasetBuilder| {
        dataset
            .with_data::<i32>(&values)
            .with_shape(shape)
            .with_chunks(chunks)
            .with_maxshape(&declared);
    };
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("unlimited.h5");
    match creation {
        Creation::Edit => {
            let file = File::create_with_options(
                &path,
                FileCreateProperties::new()
                    .with_offset_width(offsets)
                    .with_length_width(lengths),
                FileAccessProperties::new(),
            )
            .unwrap();
            file.root().create_dataset("d", configure).unwrap();
            assert_eq!(
                file.dataset("d").unwrap().maxshape().unwrap(),
                Some(stored.clone())
            );
            file.commit().unwrap();
            file.close().unwrap();
        }
        Creation::Finish | Creation::FinishTo => {
            let mut builder = FileBuilder::new();
            builder
                .with_offset_width(offsets)
                .with_length_width(lengths);
            configure(builder.create_dataset("d"));
            let bytes = if matches!(creation, Creation::FinishTo) {
                let mut bytes = Vec::new();
                builder.finish_to(&mut bytes).unwrap();
                bytes
            } else {
                builder.finish().unwrap()
            };
            std::fs::write(&path, bytes).unwrap();
        }
    }
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("d").unwrap();
    assert_eq!(dataset.maxshape().unwrap(), Some(stored));
    assert!(matches!(
        dataset.layout().unwrap(),
        DiskLayout::Chunked {
            index: ChunkIndex::FixedArray,
            ..
        }
    ));
    assert_eq!(dataset.read::<i32>().unwrap(), values);
    drop(dataset);
    file.close().unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    let dataset = native.dataset("d").unwrap();
    assert_eq!(
        dataset.space().unwrap().maxdims(),
        vec![Some(usize::try_from(maximum).unwrap()); shape.len()]
    );
    assert_eq!(
        dataset.chunk(),
        Some(
            chunks
                .iter()
                .map(|&chunk| usize::try_from(chunk).unwrap())
                .collect()
        )
    );
    assert_eq!(dataset.read_raw::<i32>().unwrap(), values);
    drop(dataset);
    native.close().unwrap();
}

fn assert_creates_file(
    offsets: OffsetWidth,
    storage: SupportedStorage,
    space: Space,
    dense: bool,
    streamed: bool,
) {
    let lengths = storage.lengths();
    let layout = storage.layout();
    let native_sizes = SizeofInfo {
        sizeof_addr: match offsets {
            OffsetWidth::Two => Sizeof::Bytes2,
            OffsetWidth::Four => Sizeof::Bytes4,
            OffsetWidth::Eight => Sizeof::Bytes8,
        },
        sizeof_size: match lengths {
            LengthWidth::Two => Sizeof::Bytes2,
            LengthWidth::Four => Sizeof::Bytes4,
            LengthWidth::Eight => Sizeof::Bytes8,
        },
    };
    let builder = file_builder(offsets, lengths, space, layout, dense);
    let bytes = if streamed {
        let mut bytes = Vec::new();
        builder.finish_to(&mut bytes).unwrap();
        bytes
    } else {
        builder.finish().unwrap()
    };
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("created.h5");
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(&bytes[9..11], &[offsets.get(), lengths.get()]);
    let file = File::open(&path).unwrap();
    assert_eq!(file.superblock().offset_size(), offsets);
    assert_eq!(file.superblock().length_size(), lengths);
    assert_eq!(file.superblock().eof_address().get(), bytes.len() as u64);
    let superblock_size = 16 + 4 * usize::from(offsets.get());
    if matches!(space, Space::Page) {
        assert!(bytes[superblock_size..4096].iter().all(|byte| *byte == 0));
        assert_eq!(&bytes[4096..4100], b"GCOL");
    } else if matches!(layout, Layout::Contiguous) {
        assert_eq!(
            file.superblock().root_group_address().get(),
            superblock_size as u64
        );
        assert_eq!(&bytes[superblock_size..superblock_size + 4], b"OHDR");
    } else {
        assert_eq!(&bytes[superblock_size..superblock_size + 4], b"GCOL");
    }
    let actual_layout = file.dataset("numbers").unwrap().layout().unwrap();
    match (layout, actual_layout) {
        (Layout::Contiguous, DiskLayout::Contiguous { size: 12, .. })
        | (
            Layout::Single | Layout::FilteredSingle,
            DiskLayout::Chunked {
                index: ChunkIndex::SingleChunk,
                ..
            },
        )
        | (
            Layout::Fixed | Layout::FilteredFixed,
            DiskLayout::Chunked {
                index: ChunkIndex::FixedArray,
                ..
            },
        )
        | (
            Layout::Extensible | Layout::FilteredExtensible,
            DiskLayout::Chunked {
                index: ChunkIndex::ExtensibleArray,
                ..
            },
        ) => {}
        (expected, actual) => panic!("expected {expected:?}, got {actual:?}"),
    }
    assert_eq!(
        file.dataset("numbers").unwrap().read::<i32>().unwrap(),
        [3, 5, 7]
    );
    assert_eq!(
        file.dataset("strings").unwrap().read_string().unwrap(),
        ["first", "second"]
    );
    let free = file
        .persisted_free_sections()
        .unwrap()
        .as_ref()
        .map_or(0, PersistedFreeSections::free_bytes);
    assert_eq!(file.dataset("scalar").unwrap().read::<i32>().unwrap(), [11]);
    assert_eq!(
        file.dataset("empty").unwrap().read::<i32>().unwrap(),
        Vec::<i32>::new()
    );
    file.close().unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.create_plist().unwrap().get_sizes().unwrap(),
        native_sizes
    );
    assert_eq!(
        native
            .dataset("numbers")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [3, 5, 7]
    );
    let strings = native
        .dataset("strings")
        .unwrap()
        .read_raw::<VarLenUnicode>()
        .unwrap();
    assert_eq!(
        strings
            .iter()
            .map(VarLenUnicode::as_str)
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert_eq!(
        native
            .dataset("scalar")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        11
    );
    assert_eq!(
        native.dataset("empty").unwrap().read_raw::<i32>().unwrap(),
        Vec::<i32>::new()
    );
    assert_eq!(
        native
            .attr("title")
            .unwrap()
            .read_raw::<VarLenUnicode>()
            .unwrap()[0]
            .as_str(),
        "label"
    );
    assert_eq!(
        native.info().unwrap().storage_type,
        if dense {
            libhdf5::GroupStorageType::Dense
        } else {
            libhdf5::GroupStorageType::Compact
        }
    );
    assert!(
        native
            .dataset("numbers")
            .unwrap()
            .dtype()
            .unwrap()
            .is_committed()
    );
    assert_eq!(native.free_space(), free);
    native.close().unwrap();
}

fn file_builder(
    offsets: OffsetWidth,
    lengths: LengthWidth,
    space: Space,
    layout: Layout,
    dense: bool,
) -> FileBuilder {
    let mut builder = FileBuilder::new();
    builder.with_create_properties(
        FileCreateProperties::new()
            .with_offset_width(offsets)
            .with_length_width(lengths),
    );
    match space {
        Space::Default => {}
        Space::FsmAggr => {
            builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
        }
        Space::Page => {
            builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
        }
    }
    builder.commit_datatype("integer_type", Datatype::i32());
    let numbers = builder.create_dataset("numbers");
    numbers
        .with_data::<i32>(&[3, 5, 7])
        .with_committed_datatype("integer_type");
    configure_dataset(numbers, layout, 3);
    if dense {
        for index in 0..9 {
            numbers.set_attr(&format!("field_{index}"), AttrValue::I64(index));
        }
    }
    let strings = builder.create_dataset("strings");
    strings.with_vlen_strings(&["first", "second"]);
    configure_dataset(strings, layout, 2);
    builder
        .create_dataset("scalar")
        .with_data::<i32>(&[11])
        .with_shape(&[]);
    builder
        .create_dataset("empty")
        .with_data::<i32>(&[])
        .with_shape(&[0]);
    if dense {
        for index in 0..9 {
            builder.set_attr(&format!("field_{index}"), AttrValue::I64(index));
            let group = builder.create_group(&format!("group_{index}"));
            builder.add_group(group.finish());
        }
    }
    builder.set_attr("title", AttrValue::VarLenStringArray(vec!["label".into()]));
    builder
}

fn configure_dataset(builder: &mut DatasetBuilder, layout: Layout, elements: u64) {
    match layout {
        Layout::Contiguous => {}
        Layout::Single | Layout::FilteredSingle => {
            builder.with_chunks(&[elements]);
        }
        Layout::Fixed | Layout::FilteredFixed => {
            builder.with_chunks(&[1]);
        }
        Layout::Extensible | Layout::FilteredExtensible => {
            builder
                .with_chunks(&[1])
                .with_maxshape(&[MaxExtent::unlimited()]);
        }
    }
    if matches!(
        layout,
        Layout::FilteredExtensible | Layout::FilteredFixed | Layout::FilteredSingle
    ) {
        builder.with_deflate(DeflateLevel::Six);
    }
}

#[rstest]
#[case::two_two_default(OffsetWidth::Two, LengthWidth::Two, false)]
#[case::two_two_paged(OffsetWidth::Two, LengthWidth::Two, true)]
#[case::two_four_paged(OffsetWidth::Two, LengthWidth::Four, true)]
#[case::two_eight_default(OffsetWidth::Two, LengthWidth::Eight, false)]
#[case::four_two_paged(OffsetWidth::Four, LengthWidth::Two, true)]
#[case::four_four_default(OffsetWidth::Four, LengthWidth::Four, false)]
#[case::four_eight_paged(OffsetWidth::Four, LengthWidth::Eight, true)]
#[case::eight_two_default(OffsetWidth::Eight, LengthWidth::Two, false)]
#[case::eight_four_paged(OffsetWidth::Eight, LengthWidth::Four, true)]
#[case::eight_eight_default(OffsetWidth::Eight, LengthWidth::Eight, false)]
fn userblocks_unallocated_storage_and_large_attributes_preserve_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] paged: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("source.h5");
    let mut builder = FileBuilder::new();
    let base = if paged { 4096 } else { 512 };
    builder
        .with_offset_width(offsets)
        .with_length_width(lengths)
        .with_userblock(UserblockSize::try_from(base).unwrap())
        .with_userblock_content(b"wrapper");
    if paged {
        builder.with_file_space_settings(FileSpaceSettings::page().with_persistence(true));
    }
    builder
        .create_dataset("values")
        .with_data::<i32>(&[7, 11])
        .with_chunks(&[1])
        .with_maxshape(&[MaxExtent::fixed(4).unwrap()]);
    builder
        .create_dataset("unallocated")
        .with_unallocated_storage(Datatype::i32(), &[2]);
    builder.set_attr("large", AttrValue::U8Array(vec![42; 33_000]));
    builder.write(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..7], b"wrapper");
    assert!(bytes[7..base as usize].iter().all(|&byte| byte == 0));
    assert_eq!(
        &bytes[base as usize..base as usize + 8],
        b"\x89HDF\r\n\x1a\n"
    );
    let pure = File::open(&path).unwrap();
    assert_eq!(pure.superblock().base_address().get(), base);
    assert_eq!(pure.superblock().eof_address().get(), bytes.len() as u64);
    assert_eq!(
        pure.dataset("values").unwrap().read::<i32>().unwrap(),
        [7, 11]
    );
    assert_eq!(
        pure.dataset("unallocated").unwrap().read::<i32>().unwrap(),
        [0, 0]
    );
    pure.close().unwrap();
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.attr("large").unwrap().read_raw::<u8>().unwrap(),
        vec![42; 33_000]
    );
    assert_eq!(
        native.dataset("values").unwrap().read_raw::<i32>().unwrap(),
        [7, 11]
    );
    assert_eq!(
        native
            .dataset("unallocated")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [0, 0]
    );
    assert_eq!(native.dataset("unallocated").unwrap().storage_size(), 0);
    native.close().unwrap();
    let output = directory.path().join("repacked.h5");
    hdf5_pure::repack(&path, &output, &RepackOptions::new()).unwrap();
    let repacked = File::open(&output).unwrap();
    assert_eq!(repacked.superblock().offset_size(), OffsetWidth::Eight);
    assert_eq!(repacked.superblock().length_size(), LengthWidth::Eight);
    assert_eq!(
        repacked.dataset("values").unwrap().read::<i32>().unwrap(),
        [7, 11]
    );
    repacked.close().unwrap();
    let native = libhdf5::File::open(&output).unwrap();
    assert_eq!(
        native.attr("large").unwrap().read_raw::<u8>().unwrap(),
        vec![42; 33_000]
    );
    native.close().unwrap();
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two, Sizeof::Bytes2, Sizeof::Bytes2)]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four, Sizeof::Bytes2, Sizeof::Bytes4)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight, Sizeof::Bytes2, Sizeof::Bytes8)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two, Sizeof::Bytes4, Sizeof::Bytes2)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four, Sizeof::Bytes4, Sizeof::Bytes4)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight, Sizeof::Bytes4, Sizeof::Bytes8)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two, Sizeof::Bytes8, Sizeof::Bytes2)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four, Sizeof::Bytes8, Sizeof::Bytes4)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight, Sizeof::Bytes8, Sizeof::Bytes8)]
fn legacy_reference_creation_and_repack_check_the_offset_width(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] sizeof_addr: Sizeof,
    #[case] sizeof_size: Sizeof,
) {
    let directory = tempfile::tempdir().unwrap();
    let created = directory.path().join("created.h5");
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(offsets)
        .with_length_width(lengths);
    builder.create_dataset("target").with_data::<i32>(&[7]);
    builder
        .create_dataset("references")
        .with_path_references(&["target"]);
    if offsets == OffsetWidth::Eight {
        builder.write(&created).unwrap();
        let file = libhdf5::File::open(&created).unwrap();
        let references = file
            .dataset("references")
            .unwrap()
            .read_raw::<ObjectReference1>()
            .unwrap();
        let ReferencedObject::Dataset(target) = references[0].dereference(&file).unwrap() else {
            panic!("expected a dataset reference");
        };
        assert_eq!(target.read_raw::<i32>().unwrap(), [7]);
        drop(target);
        file.close().unwrap();
    } else {
        let error = builder.finish().unwrap_err();
        let Error::Format(error) = error else {
            panic!("expected Format, got {error:?}");
        };
        assert_eq!(
            error,
            FormatError::ReferenceWidthUnsupported {
                offset_size: offsets.get()
            }
        );
    }
    let source = directory.path().join("native.h5");
    let file = libhdf5::File::with_options()
        .with_create_plist(|properties| {
            properties.sizes(SizeofInfo {
                sizeof_addr,
                sizeof_size,
            })
        })
        .create(&source)
        .unwrap();
    let target = file
        .new_dataset::<i32>()
        .shape([1])
        .create("target")
        .unwrap();
    target.write_raw(&[11]).unwrap();
    let reference = ObjectReference1::create(&file, "target").unwrap();
    let references = file
        .new_dataset::<ObjectReference1>()
        .shape([1])
        .create("references")
        .unwrap();
    references.write_raw(&[reference]).unwrap();
    let stored_reference_size = object_copy::legacy_reference_storage_size(offsets);
    assert_eq!(references.storage_size(), stored_reference_size);
    assert_eq!(
        file.create_plist().unwrap().get_sizes().unwrap(),
        SizeofInfo {
            sizeof_addr,
            sizeof_size
        }
    );
    drop(references);
    drop(target);
    file.close().unwrap();
    let output = directory.path().join("repacked.h5");
    let result = hdf5_pure::repack(&source, &output, &RepackOptions::new());
    if stored_reference_size != 8 {
        let error = result.unwrap_err();
        test_util_hdf5::assertion::repack_unsupported(
            error,
            "dataset \"references\": non-8-byte object reference datatype cannot be repacked faithfully yet",
        );
        assert!(!output.exists());
        return;
    }
    result.unwrap();
    let file = libhdf5::File::open(&output).unwrap();
    assert_eq!(
        file.create_plist().unwrap().get_sizes().unwrap(),
        SizeofInfo {
            sizeof_addr: Sizeof::Bytes8,
            sizeof_size: Sizeof::Bytes8
        }
    );
    let references = file
        .dataset("references")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    let ReferencedObject::Dataset(target) = references[0].dereference(&file).unwrap() else {
        panic!("expected a dataset reference");
    };
    assert_eq!(target.read_raw::<i32>().unwrap(), [11]);
    drop(target);
    file.close().unwrap();
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two, Sizeof::Bytes2, Sizeof::Bytes2)]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four, Sizeof::Bytes2, Sizeof::Bytes4)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight, Sizeof::Bytes2, Sizeof::Bytes8)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two, Sizeof::Bytes4, Sizeof::Bytes2)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four, Sizeof::Bytes4, Sizeof::Bytes4)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight, Sizeof::Bytes4, Sizeof::Bytes8)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two, Sizeof::Bytes8, Sizeof::Bytes2)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four, Sizeof::Bytes8, Sizeof::Bytes4)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight, Sizeof::Bytes8, Sizeof::Bytes8)]
fn legacy_object_references_dereference_across_offset_and_length_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] sizeof_addr: Sizeof,
    #[case] sizeof_size: Sizeof,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("narrow-references.h5");
    let native = libhdf5::File::with_options()
        .with_create_plist(|properties| {
            properties.sizes(SizeofInfo {
                sizeof_addr,
                sizeof_size,
            })
        })
        .create(&path)
        .unwrap();
    let target = native
        .new_dataset::<i32>()
        .shape([3])
        .create("target")
        .unwrap();
    target.write_raw(&[0_i32, 1, 2]).unwrap();
    let subgroup = native.create_group("subgroup").unwrap();
    let member = subgroup
        .new_dataset::<i32>()
        .shape([2])
        .create("member")
        .unwrap();
    member.write_raw(&[7_i32, 9]).unwrap();
    let target_ref = ObjectReference1::create(&native, "target").unwrap();
    let subgroup_ref = ObjectReference1::create(&native, "subgroup").unwrap();
    let references = native
        .new_dataset::<ObjectReference1>()
        .shape([3])
        .create("references")
        .unwrap();
    write_legacy_object_references(&references, &[target_ref, subgroup_ref, target_ref]);
    assert_eq!(
        references.storage_size(),
        3 * object_copy::legacy_reference_storage_size(offsets)
    );
    drop(references);
    drop(member);
    drop(subgroup);
    drop(target);
    native.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.create_plist().unwrap().get_sizes().unwrap(),
        SizeofInfo {
            sizeof_addr,
            sizeof_size,
        }
    );
    let native_dataset = native.dataset("references").unwrap();
    let native_refs = read_legacy_object_references(&native_dataset, 3);
    drop(native_dataset);
    assert_eq!(native_refs.len(), 3);
    let ReferencedObject::Dataset(native_first) = native_refs[0].dereference(&native).unwrap()
    else {
        panic!("expected a dataset reference at index 0");
    };
    let native_first_values = native_first.read_raw::<i32>().unwrap();
    assert_eq!(native_first_values, [0, 1, 2]);
    let ReferencedObject::Group(native_second) = native_refs[1].dereference(&native).unwrap()
    else {
        panic!("expected a group reference at index 1");
    };
    let native_member_values = native_second
        .dataset("member")
        .unwrap()
        .read_raw::<i32>()
        .unwrap();
    assert_eq!(native_member_values, [7, 9]);
    let ReferencedObject::Dataset(native_third) = native_refs[2].dereference(&native).unwrap()
    else {
        panic!("expected a dataset reference at index 2");
    };
    assert_eq!(native_third.read_raw::<i32>().unwrap(), [0, 1, 2]);
    drop(native_third);
    drop(native_second);
    drop(native_first);
    native.close().unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(file.superblock().offset_size(), offsets);
    assert_eq!(file.superblock().length_size(), lengths);
    let resolved = file.dataset("references").unwrap().dereference().unwrap();
    assert_eq!(resolved.len(), 3);
    let Object::Dataset(first) = &resolved[0] else {
        panic!("expected dataset at index 0, got {:?}", resolved[0]);
    };
    assert_eq!(first.read::<i32>().unwrap(), native_first_values);
    let Object::Group(second) = &resolved[1] else {
        panic!("expected group at index 1, got {:?}", resolved[1]);
    };
    assert_eq!(
        second.dataset("member").unwrap().read::<i32>().unwrap(),
        native_member_values
    );
    let Object::Dataset(third) = &resolved[2] else {
        panic!("expected dataset at index 2, got {:?}", resolved[2]);
    };
    assert_eq!(third.read::<i32>().unwrap(), native_first_values);
    drop(resolved);
    file.close().unwrap();
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two, Sizeof::Bytes2, Sizeof::Bytes2)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four, Sizeof::Bytes4, Sizeof::Bytes4)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight, Sizeof::Bytes4, Sizeof::Bytes8)]
fn legacy_object_references_dereference_with_userblock_and_narrow_offsets(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] sizeof_addr: Sizeof,
    #[case] sizeof_size: Sizeof,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("narrow-userblock-references.h5");
    let native = libhdf5::File::with_options()
        .with_create_plist(|properties| {
            properties.userblock(512).sizes(SizeofInfo {
                sizeof_addr,
                sizeof_size,
            })
        })
        .create(&path)
        .unwrap();
    let target = native
        .new_dataset::<i32>()
        .shape([3])
        .create("target")
        .unwrap();
    target.write_raw(&[0_i32, 1, 2]).unwrap();
    let target_ref = ObjectReference1::create(&native, "target").unwrap();
    let references = native
        .new_dataset::<ObjectReference1>()
        .shape([1])
        .create("references")
        .unwrap();
    references.write_raw(&[target_ref]).unwrap();
    assert_eq!(
        references.storage_size(),
        object_copy::legacy_reference_storage_size(offsets)
    );
    drop(references);
    drop(target);
    native.close().unwrap();

    let file = File::open(&path).unwrap();
    assert_eq!(file.superblock().base_address().get(), 512);
    assert_eq!(file.superblock().offset_size(), offsets);
    assert_eq!(file.superblock().length_size(), lengths);
    let resolved = file.dataset("references").unwrap().dereference().unwrap();
    assert_eq!(resolved.len(), 1);
    let Object::Dataset(dataset) = &resolved[0] else {
        panic!("expected dataset at index 0, got {:?}", resolved[0]);
    };
    assert_eq!(dataset.read::<i32>().unwrap(), [0, 1, 2]);
    drop(resolved);
    file.close().unwrap();
}

// Writes one element per call to avoid the 8-byte memory stride mismatch when `sizeof_addr < 8`
// (`H5T__init_package` in `H5T.c`, HDF5 2.2.0, registers `H5T__conv_noop` for `H5T_STD_REF_OBJ`).
fn write_legacy_object_references(dataset: &libhdf5::Dataset, references: &[ObjectReference1]) {
    for (slot, &reference) in references.iter().enumerate() {
        dataset.write_slice(&[reference], slot..slot + 1).unwrap();
    }
}

// Reads one element per call for the same 8-byte memory stride mismatch when `sizeof_addr < 8`.
fn read_legacy_object_references(
    dataset: &libhdf5::Dataset,
    count: usize,
) -> Vec<ObjectReference1> {
    (0..count)
        .map(|slot| {
            dataset
                .read_slice_1d::<ObjectReference1, _>(slot..slot + 1)
                .unwrap()[0]
        })
        .collect()
}

#[rstest]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four, Sizeof::Bytes4, Sizeof::Bytes4)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight, Sizeof::Bytes4, Sizeof::Bytes8)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight, Sizeof::Bytes8, Sizeof::Bytes8)]
fn dense_variable_length_attributes_resolve_every_collection(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] sizeof_addr: Sizeof,
    #[case] sizeof_size: Sizeof,
    #[values(false, true)] populated_tail: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("collections.h5");
    let mut values = vec![String::new(); 65_536];
    if populated_tail {
        values.last_mut().unwrap().push_str("tail");
    }
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(offsets)
        .with_length_width(lengths);
    builder.set_attr("labels", AttrValue::VarLenStringArray(values));
    let bytes = builder.finish().unwrap();
    // A 4096-byte collection holds its 16-byte header, a 16-byte free space object and 254
    // empty strings of 16 bytes each, so 65,536 strings take 259 collections. The last holds
    // 4, with room for the 24-byte "tail".
    assert_eq!(test_util::global_heap::collection_starts(&bytes).len(), 259);
    std::fs::write(&path, bytes).unwrap();
    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        file.create_plist().unwrap().get_sizes().unwrap(),
        SizeofInfo {
            sizeof_addr,
            sizeof_size
        }
    );
    let labels = file.attr("labels").unwrap();
    assert_eq!(labels.shape(), [65_536]);
    let values = labels.read_raw::<VarLenUnicode>().unwrap();
    assert_eq!(values.len(), 65_536);
    assert!(
        values[..65_535]
            .iter()
            .all(|value| value.as_str().is_empty())
    );
    assert_eq!(
        values.last().unwrap().as_str(),
        if populated_tail { "tail" } else { "" }
    );
    drop(labels);
    file.close().unwrap();
}

#[derive(Clone, Copy, Debug)]
enum HugeStorage {
    Direct,
    Indexed,
    Unrepresentable,
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two, 33_000, 1, HugeStorage::Direct)]
#[case::two_four(
    OffsetWidth::Two,
    LengthWidth::Four,
    70_000,
    1,
    HugeStorage::Unrepresentable
)]
#[case::two_eight(
    OffsetWidth::Two,
    LengthWidth::Eight,
    70_000,
    1,
    HugeStorage::Unrepresentable
)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two, 33_000, 1, HugeStorage::Direct)]
#[case::four_two_multiple(OffsetWidth::Four, LengthWidth::Two, 32_723, 2, HugeStorage::Direct)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four, 70_000, 1, HugeStorage::Indexed)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight, 70_000, 1, HugeStorage::Indexed)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two, 33_000, 1, HugeStorage::Indexed)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four, 70_000, 1, HugeStorage::Indexed)]
#[case::eight_eight(
    OffsetWidth::Eight,
    LengthWidth::Eight,
    70_000,
    1,
    HugeStorage::Indexed
)]
fn dense_huge_attributes_select_the_heap_id_and_tracker_geometry(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
    #[case] payload_size: usize,
    #[case] huge_count: usize,
    #[case] storage: HugeStorage,
    #[values(false, true)] streamed: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("huge.h5");
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(offsets)
        .with_length_width(lengths);
    for index in 0..8 {
        builder.set_attr(&format!("field_{index}"), AttrValue::I64(index));
    }
    for index in 0..huge_count {
        builder.set_attr(
            &format!("large{index}"),
            AttrValue::U8Array(vec![42; payload_size]),
        );
    }
    let mut bytes = Vec::new();
    let result = if streamed {
        builder.finish_to(&mut bytes)
    } else {
        builder.finish().map(|output| bytes = output)
    };
    if matches!(storage, HugeStorage::Unrepresentable) {
        let error = result.unwrap_err();
        let Error::Format(FormatError::AddressTooLarge {
            address,
            offset_size,
        }) = error
        else {
            panic!("expected AddressTooLarge, got {error:?}");
        };
        assert_eq!(offset_size, 2);
        assert!(address > u64::from(u16::MAX), "{address}");
        assert!(bytes.is_empty());
        return;
    }
    result.unwrap();
    let heaps = bytes
        .windows(test_util::fractal_heap::SIGNATURE.len())
        .enumerate()
        .filter_map(|(position, signature)| {
            (signature == test_util::fractal_heap::SIGNATURE).then_some(position)
        })
        .collect::<Vec<_>>();
    assert_eq!(heaps.len(), 1);
    let heap =
        FractalHeapHeader::parse_at(&bytes, heaps[0], FormatWidths { offsets, lengths }).unwrap();
    assert_eq!(heap.huge_objects_count, huge_count as u64);
    assert!(heap.huge_objects_size > u64::from(heap.max_managed_object_size));
    let direct = matches!(storage, HugeStorage::Direct);
    assert_eq!(
        heap.huge_ids_direct_with_widths(FormatWidths { offsets, lengths }),
        direct
    );
    let tracker = BTreeV2Header::parse_at(
        &bytes,
        usize::try_from(heap.btree_huge_objects_address.get()).unwrap(),
        FormatWidths { offsets, lengths },
    )
    .unwrap();
    assert_eq!(
        tracker.tree_type,
        if direct {
            BTREE_V2_HUGE_OBJECT_DIRECT
        } else {
            BTREE_V2_HUGE_OBJECT
        }
    );
    assert_eq!(
        tracker.record_size,
        u16::from(offsets.get()) + u16::from(lengths.get()) * if direct { 1 } else { 2 }
    );
    assert_eq!(tracker.total_records, huge_count as u64);
    std::fs::write(&path, bytes).unwrap();
    let file = libhdf5::File::open(&path).unwrap();
    for index in 0..huge_count {
        assert_eq!(
            file.attr(&format!("large{index}"))
                .unwrap()
                .read_raw::<u8>()
                .unwrap(),
            vec![42; payload_size]
        );
    }
    assert_eq!(
        file.attr("field_7").unwrap().read_scalar::<i64>().unwrap(),
        7
    );
    file.close().unwrap();
    if direct && !streamed {
        let output = directory.path().join("repacked.h5");
        hdf5_pure::repack(&path, &output, &RepackOptions::new()).unwrap();
        let file = libhdf5::File::open(&output).unwrap();
        assert_eq!(
            file.create_plist().unwrap().get_sizes().unwrap(),
            SizeofInfo {
                sizeof_addr: Sizeof::Bytes8,
                sizeof_size: Sizeof::Bytes8
            }
        );
        for index in 0..huge_count {
            assert_eq!(
                file.attr(&format!("large{index}"))
                    .unwrap()
                    .read_raw::<u8>()
                    .unwrap(),
                vec![42; payload_size]
            );
        }
        file.close().unwrap();
    }
}
