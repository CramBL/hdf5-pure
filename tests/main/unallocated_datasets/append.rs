use hdf5_pure::Dataset;
use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileBuilder;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::FormatError;
use hdf5_pure::H5Element as _;
use hdf5_pure::MaxExtent;
use hdf5_pure::MessageType;
use hdf5_pure::ScaleOffset;
use hdf5_pure::SyncPolicy;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::FormatWidths;
use rstest::rstest;
use test_util::extensible_array;
use test_util::object_header::MessageType as FixtureMessage;
use test_util::object_header::v2;
use test_util_hdf5::dataset::AppendMode;
use test_util_hdf5::file_space;
use test_util_hdf5::session;

use super::support::SchemaCreation;

#[rstest]
#[case::immediate(AppendMode::Immediate)]
#[case::borrowed(AppendMode::Buffered)]
#[case::owned(AppendMode::OwnedBuffered)]
#[case::staged(AppendMode::Staged)]
fn first_and_subsequent_appends_materialize_deferred_indexes(
    #[case] operation: AppendMode,
    #[values(false, true)] filtered: bool,
    #[values(FileSpaceStrategy::FsmAggr, FileSpaceStrategy::Page)] strategy: FileSpaceStrategy,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] sync: SyncPolicy,
    #[values(
        SchemaCreation::Buffered,
        SchemaCreation::Streaming,
        SchemaCreation::Edit
    )]
    creation: SchemaCreation,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("first.h5");
    creation.write(
        &path,
        file_space::build_settings(strategy, |managed| managed.with_persistence(true)),
        |target| {
            target
                .with_unallocated_storage_for::<i32>(&[0])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_fill_value(-7_i32);
            if filtered {
                target.with_fletcher32();
            }
        },
    );
    assert_deferred_layout(&std::fs::read(&path).unwrap());
    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(sync))
            .unwrap();
    operation
        .append(
            &file,
            &mut file.dataset("schema").unwrap(),
            &(0..7).collect::<Vec<i32>>(),
        )
        .unwrap();
    let target = file.dataset("schema").unwrap();
    assert_eq!(target.read::<i32>().unwrap(), (0..7).collect::<Vec<_>>());
    operation
        .append(
            &file,
            &mut file.dataset("schema").unwrap(),
            &(7..11).collect::<Vec<i32>>(),
        )
        .unwrap();
    assert_eq!(target.read::<i32>().unwrap(), (0..11).collect::<Vec<_>>());
    assert_eq!(target.shape().unwrap(), [11]);
    assert_eq!(target.datatype().unwrap(), i32::datatype().unwrap());
    assert_eq!(target.chunks().unwrap().len(), 3);
    drop(target);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("schema").unwrap().read::<i32>().unwrap(),
        (0..11).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::two_bytes(256)]
#[case::three_bytes(65_536)]
fn first_append_uses_the_layouts_encoded_dimension_width(#[case] chunk_elements: u64) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("wide-dimension.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("schema")
        .with_unallocated_storage(Datatype::i32(), &[0])
        .with_chunks(&[chunk_elements])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_fill_value(-7_i32);
    builder.write(&path).unwrap();
    assert_deferred_layout(&std::fs::read(&path).unwrap());
    let file = session::open_rw(&path).unwrap();
    file.dataset("schema")
        .unwrap()
        .append(&[17_i32, 19])
        .unwrap();
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    let target = file.dataset("schema").unwrap();
    assert_eq!(target.read::<i32>().unwrap(), [17, 19]);
    assert_eq!(target.chunk_shape().unwrap().unwrap(), [chunk_elements]);
    drop(target);
    file.close().unwrap();
}

#[rstest]
#[case::plain(false)]
#[case::filtered(true)]
fn first_append_rejects_unreadable_padding_before_initialization(#[case] filtered: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("fill.h5");
    let mut builder = FileBuilder::new();
    let target = builder.create_dataset("schema");
    target
        .with_unallocated_storage(Datatype::i32(), &[0])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    if filtered {
        target.with_fletcher32();
    }
    builder.write(&path).unwrap();
    let mut image = std::fs::read(&path).unwrap();
    assert_deferred_layout(&image);
    let (header, fill) = test_util::bytes::signature_offsets(&image, v2::SIGNATURE)
        .into_iter()
        .find_map(|at| {
            hdf5_pure_metadata::__private::object_header::parse(
                &image,
                AccessMode::ReadOnly,
                at,
                FormatWidths::EIGHT,
            )
            .unwrap()
            .messages
            .into_iter()
            .find(|message| message.msg_type == MessageType::FILL_VALUE)
            .map(|message| (at, message.data))
        })
        .unwrap();
    let mut fill = fill;
    fill[0] = u8::MAX;
    v2::replace_message(&mut image, header, FixtureMessage::FILL_VALUE, &fill);
    std::fs::write(&path, &image).unwrap();
    let file = session::open_rw(&path).unwrap();
    let error = file
        .dataset("schema")
        .unwrap()
        .append(&[3_i32])
        .unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::UnreadableFillValue)),
        "{error:?}"
    );
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), image);
}

#[rstest]
#[case::immediate(EmptyAppendOperation::Immediate)]
#[case::borrowed_drop(EmptyAppendOperation::BorrowedDrop)]
#[case::borrowed_flush(EmptyAppendOperation::BorrowedFlush)]
#[case::borrowed_finish(EmptyAppendOperation::BorrowedFinish)]
#[case::owned_drop(EmptyAppendOperation::OwnedDrop)]
#[case::owned_flush(EmptyAppendOperation::OwnedFlush)]
#[case::owned_finish(EmptyAppendOperation::OwnedFinish)]
#[case::borrowed_pending(EmptyAppendOperation::BorrowedPending)]
#[case::owned_pending(EmptyAppendOperation::OwnedPending)]
fn empty_append_operations_preserve_index_storage(
    #[case] operation: EmptyAppendOperation,
    #[values(false, true)] unallocated: bool,
    #[values(false, true)] filtered: bool,
    #[values(
        SchemaCreation::Buffered,
        SchemaCreation::Streaming,
        SchemaCreation::Edit
    )]
    creation: SchemaCreation,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("schema.h5");
    creation.write(
        &path,
        FileSpaceSettings::fsm_aggr().with_persistence(true).build(),
        |dataset| {
            if unallocated {
                dataset.with_unallocated_storage_for::<i32>(&[0]);
            } else {
                dataset.with_data::<i32>(&[]).with_shape(&[0]);
            }
            dataset
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[4]);
            if filtered {
                dataset.with_fletcher32();
            }
        },
    );
    let original = std::fs::read(&path).unwrap();
    if unallocated {
        assert_deferred_layout(&original);
    }
    let file = session::open_rw(&path).unwrap();
    let free = File::from_bytes(original.clone())
        .unwrap()
        .persisted_free_sections()
        .unwrap();
    let reusable = file.reusable_space_stats().unwrap();
    operation.run(file.dataset("schema").unwrap());
    assert_eq!(file.reusable_space_stats().unwrap(), reusable);
    assert_eq!(file.dataset("schema").unwrap().shape().unwrap(), [0]);
    assert!(file.dataset("schema").unwrap().chunks().unwrap().is_empty());
    file.close().unwrap();
    let completed = std::fs::read(&path).unwrap();
    assert_eq!(completed, original);
    assert_eq!(
        File::from_bytes(completed)
            .unwrap()
            .persisted_free_sections()
            .unwrap(),
        free
    );
}

#[rstest]
#[case::typed(|dataset: &mut Dataset| dataset.append(&[1_u32]), "append datatype does not match the on-disk dataset (wrong element type or byte order)")]
#[case::typed_empty(|dataset: &mut Dataset| dataset.append::<u16>(&[]), "append datatype does not match the on-disk dataset (wrong element type or byte order)")]
#[case::raw_fragment(|dataset: &mut Dataset| dataset.append_raw(&[1]), "appended byte length is not a whole number of elements")]
fn empty_indexes_reject_incompatible_append_input_before_mutation(
    #[case] operation: fn(&mut Dataset) -> Result<(), Error>,
    #[case] expected: &str,
    #[values(false, true)] unallocated: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("incompatible.h5");
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("d");
    if unallocated {
        dataset.with_unallocated_storage(Datatype::i32(), &[0]);
    } else {
        dataset.with_data::<i32>(&[]).with_shape(&[0]);
    }
    dataset
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()]);
    builder.write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut target = file.dataset("d").unwrap();
    let error = operation(&mut target).unwrap_err();
    let Error::AppendInPlaceUnsupported(reason) = error else {
        panic!("expected incompatible append input, got {error:?}");
    };
    assert_eq!(reason, expected);
    drop(target);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[rstest]
fn empty_lossy_appender_operations_preserve_index_storage(
    #[values(false, true)] unallocated: bool,
    #[values(false, true)] owned: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("lossy.h5");
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("d");
    if unallocated {
        dataset.with_unallocated_storage(Datatype::f64(), &[0]);
    } else {
        dataset.with_data::<f64>(&[]).with_shape(&[0]);
    }
    dataset
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_scale_offset(ScaleOffset::FloatDScale(1));
    builder.write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut target = file.dataset("d").unwrap();
    if owned {
        let mut appender = target.into_buffered_appender().unwrap();
        appender.append::<f64>(&[]).unwrap();
        appender.flush().unwrap();
        appender.finish().unwrap();
    } else {
        let mut appender = target.buffered_appender().unwrap();
        appender.append::<f64>(&[]).unwrap();
        appender.flush().unwrap();
        appender.finish().unwrap();
        drop(target);
    }
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

fn assert_deferred_layout(image: &[u8]) {
    assert!(test_util::bytes::signature_offsets(image, extensible_array::SIGNATURE).is_empty());
    assert!(
        test_util::bytes::signature_offsets(image, extensible_array::INDEX_SIGNATURE).is_empty()
    );
    let layout = test_util::bytes::signature_offsets(image, v2::SIGNATURE)
        .into_iter()
        .find_map(|at| {
            hdf5_pure_metadata::__private::object_header::parse(
                image,
                AccessMode::ReadOnly,
                at,
                FormatWidths::EIGHT,
            )
            .unwrap()
            .messages
            .into_iter()
            .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
            .map(|message| message.data)
        })
        .unwrap();
    assert_eq!(&layout[layout.len() - 8..], &[u8::MAX; 8]);
    assert!(matches!(
        DataLayout::decode_prefix(&layout, FormatWidths::from_sizes(8, 8).unwrap())
            .unwrap()
            .into_value()
            .into_layout(),
        DataLayout::Chunked {
            index: ChunkIndexLayout::ExtensibleArray { address: None, .. },
            ..
        }
    ));
}

#[derive(Clone, Copy)]
enum EmptyAppendOperation {
    BorrowedDrop,
    BorrowedFinish,
    BorrowedFlush,
    BorrowedPending,
    Immediate,
    OwnedDrop,
    OwnedFinish,
    OwnedFlush,
    OwnedPending,
}

impl EmptyAppendOperation {
    fn run(self, mut dataset: Dataset) {
        match self {
            Self::Immediate => {
                dataset.append::<i32>(&[]).unwrap();
                dataset.append_raw(&[]).unwrap();
            }
            Self::BorrowedDrop
            | Self::BorrowedFinish
            | Self::BorrowedFlush
            | Self::BorrowedPending => {
                let mut appender = dataset.buffered_appender().unwrap();
                appender.append::<i32>(&[]).unwrap();
                appender.append_raw(&[]).unwrap();
                assert_eq!(appender.buffered_elements(), 0);
                match self {
                    Self::BorrowedFinish => appender.finish().unwrap(),
                    Self::BorrowedFlush => appender.flush().unwrap(),
                    Self::BorrowedPending => {
                        appender.append(&[7_i32, 9]).unwrap();
                        assert_eq!(appender.buffered_elements(), 2);
                        assert_eq!(
                            appender.discard(),
                            [7_i32.to_le_bytes(), 9_i32.to_le_bytes()].concat()
                        );
                    }
                    Self::BorrowedDrop
                    | Self::Immediate
                    | Self::OwnedDrop
                    | Self::OwnedFinish
                    | Self::OwnedFlush
                    | Self::OwnedPending => {}
                }
            }
            Self::OwnedDrop | Self::OwnedFinish | Self::OwnedFlush | Self::OwnedPending => {
                let mut appender = dataset.into_buffered_appender().unwrap();
                appender.append::<i32>(&[]).unwrap();
                appender.append_raw(&[]).unwrap();
                assert_eq!(appender.buffered_elements(), 0);
                match self {
                    Self::OwnedFinish => appender.finish().unwrap(),
                    Self::OwnedFlush => appender.flush().unwrap(),
                    Self::OwnedPending => {
                        appender.append(&[7_i32, 9]).unwrap();
                        assert_eq!(appender.buffered_elements(), 2);
                        assert_eq!(
                            appender.discard(),
                            [7_i32.to_le_bytes(), 9_i32.to_le_bytes()].concat()
                        );
                    }
                    Self::BorrowedDrop
                    | Self::BorrowedFinish
                    | Self::BorrowedFlush
                    | Self::BorrowedPending
                    | Self::Immediate
                    | Self::OwnedDrop => {}
                }
            }
        }
    }
}
