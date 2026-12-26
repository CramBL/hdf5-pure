use core::num::NonZeroU64;

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::ChunkIndexFields;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_metadata::__private::ObjectId;
use rstest::rstest;
use test_util::data_layout::ArrayIndex;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use test_util::filtered_chunks::PipelinePattern;
use test_util::object_header::MessageFlags as RecordFlags;
use test_util::object_header::v1 as v1_bytes;
use test_util::superblock::v2 as superblock_bytes;
use test_util_hdf5::dataset::FiniteChunkIndex;

use super::*;
use crate::File;

#[rstest]
#[case::exact_limit(u32::MAX, 1, true)]
#[case::one_beyond(1 << 31, 2, false)]
#[case::host_exact(i32::MAX as u32, 1, true)]
#[case::host_one_beyond(1 << 31, 1, true)]
#[cfg_attr(
    target_pointer_width = "64",
    case::host_capacity(u32::MAX, u32::MAX, false)
)]
fn unallocated_finite_chunks_are_bounded_before_materialization(
    #[case] elements: u32,
    #[case] element_size: u32,
    #[case] supported: bool,
    #[values(FiniteChunkIndex::Fixed, FiniteChunkIndex::Single)] index: FiniteChunkIndex,
) {
    let layout = match index {
        FiniteChunkIndex::Single => test_util::data_layout::single_chunk_with_geometry(
            Widths::EIGHT,
            None,
            None,
            elements,
            element_size,
        ),
        FiniteChunkIndex::Fixed => test_util::data_layout::array_chunk_with_geometry(
            Widths::EIGHT,
            ArrayIndex::Fixed { page_bits: 4 },
            None,
            elements,
            element_size,
        ),
    };
    let datatype = test_util::datatype::fixed_string(element_size);
    let dataspace = test_util::dataspace::v2(
        1,
        test_util::dataspace::Flags::MAX_DIMS,
        test_util::dataspace::Kind::SIMPLE,
        &[0],
        Some(&[u64::from(elements)]),
    );
    let reserved = superblock_bytes::Superblock::new(Widths::EIGHT)
        .build()
        .len();
    let store =
        WindowProbeStore::open(Image::starting_with(&vec![0; reserved]).build_with_dataset(
            "d",
            [
                Message::new(RecordType::DATATYPE, &datatype),
                Message::new(RecordType::DATASPACE, &dataspace),
                Message::new(RecordType::DATA_LAYOUT, &layout),
            ],
        ));
    let before = store.data.clone();
    let address = dataset_address(&store);
    let result = edit::locate_dataset_state(&store, address);
    if supported && isize::try_from(elements).is_ok() {
        let state = result.unwrap();
        assert_eq!(
            state.index.chunk_bytes().to_u64(),
            u64::from(elements) * u64::from(element_size)
        );
        assert_eq!(state.index.current_dim(), 0);
    } else {
        let Err(error) = result else {
            panic!("an oversized finite chunk is accepted");
        };
        let expected = if supported {
            FormatError::ValueTooLargeForPlatform {
                value: u64::from(elements) * u64::from(element_size),
                target: "single-chunk allocation",
            }
        } else {
            FormatError::InvalidChunkGeometry(
                "chunk logical byte size exceeds the reader's single-chunk allocation limit",
            )
        };
        assert!(
            matches!(error, Error::Format(ref actual) if actual == &expected),
            "{error:?}"
        );
    }
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
fn single_chunk_interruptions_preserve_the_published_prefix(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let filtered_modes: &[bool] = if cfg!(any(feature = "deflate", feature = "fast-deflate")) {
        &[false, true]
    } else {
        &[false]
    };
    let widths = FormatWidths { offsets, lengths };
    for &filtered in filtered_modes {
        let bytes = finite_interruptions::allocated(widths, 4, filtered);
        finite_interruptions::check(&bytes, widths, crate::ChunkIndex::SingleChunk, &[0], 2);
    }
}

#[rstest]
#[case::reference(Stale::Reference)]
#[case::dimension(Stale::Dimension)]
#[case::width(Stale::Width)]
fn single_chunk_plans_reject_changed_fields_before_allocating(#[case] stale: Stale) {
    let mut store = fixture(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        false,
    );
    let address = dataset_address(&store);
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    let AppendIndex::Single(index) = &mut state.index else {
        panic!("expected a Single Chunk index")
    };
    let plan = index
        .plan(
            &store,
            &state.datatype,
            &state.spatial,
            None,
            LossyTailReencoding::Reject,
            &i32_bytes(&[1]),
            NonZeroU64::new(1).unwrap(),
            state.fill.pattern(state.element_size),
        )
        .unwrap();
    match stale {
        Stale::Width => store.widths.lengths = LengthWidth::Four,
        Stale::Dimension => {
            store.data[usize::try_from(index.geometry.dimension.field_start().get()).unwrap()] = 2
        }
        Stale::Reference => {
            let walk =
                walk_v2_object_header(&store, address.header_address(), store.widths()).unwrap();
            let message = walk
                .messages
                .iter()
                .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
                .unwrap();
            let body = store
                .read_bytes(PhysicalAddress::new(message.data_off), message.size)
                .unwrap();
            let (_, Some(ChunkIndexFields::SingleChunk(field))) =
                DataLayout::decode_prefix(&body, store.widths())
                    .unwrap()
                    .into_value()
                    .into_parts()
            else {
                panic!("expected Single Chunk fields")
            };
            store.data[usize::try_from(message.data_off).unwrap() + field.range().start] ^= 1;
        }
    }
    let before = store.data.clone();
    store.reset_counters();
    let error = index.apply(&mut store, plan).unwrap_err();
    let expected = match stale {
        Stale::Reference => "chunk reference changed after append planning",
        Stale::Dimension => "dataspace extent changed after append planning",
        Stale::Width => "append field widths changed after planning",
    };
    assert!(
        matches!(&error,Error::AppendUnsupported(reason) if *reason==expected),
        "{error:?}"
    );
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);
}

#[test]
fn single_chunk_apply_rechecks_predecessor_after_space_mutation() {
    let mut store = fixture(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        false,
    );
    let address = dataset_address(&store);
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    let AppendIndex::Single(index) = &mut state.index else {
        panic!("expected a Single Chunk index")
    };
    let plan = index
        .plan(
            &store,
            &state.datatype,
            &state.spatial,
            None,
            LossyTailReencoding::Reject,
            &i32_bytes(&[1]),
            NonZeroU64::new(1).unwrap(),
            state.fill.pattern(state.element_size),
        )
        .unwrap();
    let file = File::from_bytes(store.data.clone()).unwrap();
    let chunks = file.dataset("d").unwrap().chunks().unwrap();
    let chunk_start = chunks[0].address().get();
    let chunk_len = chunks[0].storage_size();
    file.close().unwrap();

    store.free = Some((chunk_start, chunk_len));
    let before = store.data.clone();
    store.reset_counters();
    let error = index.apply(&mut store, plan).unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length,
                previous_end,
                ..
            } if address == chunk_start
                && length == chunk_len
                && previous_end == chunk_start + chunk_len
        ),
        "{error:?}"
    );
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[test]
fn single_chunk_filtered_lengths_fail_before_payload_allocation() {
    let bytes = PipelinePattern::Incompressible.data(20_000);
    let mut builder = FileBuilder::new();
    builder.with_length_width(LengthWidth::Two);
    builder
        .create_dataset("d")
        .with_raw_data(
            Datatype::Opaque(hdf5_pure_core::OpaqueType::untagged(
                const { NonZeroU32::new(20_000).unwrap() },
            )),
            bytes[..20_000].to_vec(),
            1,
        )
        .with_maxshape(&[MaxExtent::fixed(4).unwrap()])
        .with_chunks(&[4])
        .with_deflate(DeflateLevel::One);
    let store = WindowProbeStore::open(builder.finish().unwrap());
    let address = dataset_address(&store);
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    let AppendIndex::Single(index) = &mut state.index else {
        panic!("expected a Single Chunk index")
    };
    let before = store.data.clone();
    store.reset_counters();
    let Err(error) = index.plan(
        &store,
        &state.datatype,
        &state.spatial,
        state.pipeline.as_ref(),
        LossyTailReencoding::Reject,
        &bytes[20_000..],
        NonZeroU64::new(3).unwrap(),
        state.fill.pattern(state.element_size),
    ) else {
        panic!("encoded length exceeds its field");
    };
    let Error::Format(FormatError::LengthTooLarge {
        length,
        length_size,
    }) = error
    else {
        panic!("expected compressed length overflow, got {error:?}")
    };
    assert_eq!(length_size, 2);
    assert!(length > u64::from(u16::MAX), "compressed size {length}");
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);
}

#[rstest]
#[case::content(1, 0)]
#[case::eof(2, 0)]
#[case::reference(3, 0)]
#[case::dimension(4, 1)]
fn single_chunk_barrier_failures_keep_unconfirmed_extents_unavailable(
    #[case] synchronization: usize,
    #[case] retired: usize,
) {
    let mut store = fixture(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        false,
    );
    let address = dataset_address(&store);
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    let AppendIndex::Single(index) = &mut state.index else {
        panic!("expected a Single Chunk index")
    };
    let plan = index
        .plan(
            &store,
            &state.datatype,
            &state.spatial,
            None,
            LossyTailReencoding::Reject,
            &i32_bytes(&[1]),
            NonZeroU64::new(1).unwrap(),
            state.fill.pattern(state.element_size),
        )
        .unwrap();
    store.reset_counters();
    store.fail_sync = Some(synchronization);
    let error = index.apply(&mut store, plan).unwrap_err();
    let Error::Io(error) = error else {
        panic!("expected synchronization error, got {error:?}")
    };
    assert_eq!(error.kind(), std::io::ErrorKind::Other);
    assert_eq!(error.to_string(), "injected synchronization failure");
    assert_eq!(store.retired.len(), retired);
    let Err(error) = store.allocate(&[0; 16], AllocationClass::Raw) else {
        panic!("uncertain allocation succeeds");
    };
    assert!(
        matches!(error, Error::AllocationPublicationUncertain),
        "{error:?}"
    );
    let error = store.write_at(0, &[0]).unwrap_err();
    assert!(
        matches!(error, Error::AllocationPublicationUncertain),
        "{error:?}"
    );
    let file = File::from_bytes(store.data).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<i32>().unwrap(),
        if synchronization == 4 {
            vec![0, 1]
        } else {
            vec![0]
        }
    );
    file.close().unwrap();
}

#[test]
fn single_chunk_storage_overlapping_its_header_is_rejected() {
    let mut store = fixture(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        false,
    );
    let address = dataset_address(&store);
    let walk = walk_v2_object_header(&store, address.header_address(), store.widths()).unwrap();
    let message = walk
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap();
    let body = store
        .read_bytes(PhysicalAddress::new(message.data_off), message.size)
        .unwrap();
    let (_, Some(ChunkIndexFields::SingleChunk(field))) =
        DataLayout::decode_prefix(&body, store.widths())
            .unwrap()
            .into_value()
            .into_parts()
    else {
        panic!("expected Single Chunk fields")
    };
    let encoded = field
        .encode(Some(ChunkRecord {
            address: RelativeAddress::new(address.header_address().get()),
            stored_size: 16,
            filter_mask: 0,
        }))
        .unwrap();
    let start = usize::try_from(message.data_off).unwrap() + field.range().start;
    store.data[start..start + encoded.as_bytes().len()].copy_from_slice(encoded.as_bytes());
    test_util::checksum::restamp(
        &mut store.data,
        usize::try_from(message.chunk_start).unwrap(),
        usize::try_from(message.chunk_msg_end - message.chunk_start + EA_CHECKSUM_SIZE).unwrap(),
    );
    let Err(error) = edit::locate_dataset_state(&store, address) else {
        panic!("header storage is accepted as a chunk");
    };
    assert!(
        matches!(&error,Error::AppendUnsupported(reason) if *reason=="chunk storage overlaps its dataset's object header"),
        "{error:?}"
    );
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);
}

#[rstest]
#[case::continuation_header(SingleRangeFailure::ContinuationHeader)]
#[case::beyond_eof(SingleRangeFailure::BeyondEof)]
fn single_chunk_storage_overlapping_continuation_or_beyond_eof_is_rejected(
    #[case] failure: SingleRangeFailure,
) {
    let base = fixture(
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: LengthWidth::Eight,
        },
        false,
    );
    let old_address = dataset_address(&base);
    let walk = walk_v2_object_header(&base, old_address.header_address(), base.widths()).unwrap();
    let mut messages = Vec::new();
    let mut layout_bytes = Vec::new();
    for message in walk.messages {
        let body = base
            .read_bytes(PhysicalAddress::new(message.data_off), message.size)
            .unwrap();
        if message.msg_type == MessageType::DATA_LAYOUT {
            layout_bytes = body;
        } else {
            messages.push(Message::new(RecordType(message.msg_type.to_u16()), &body));
        }
    }
    let (_, Some(ChunkIndexFields::SingleChunk(field))) =
        DataLayout::decode_prefix(&layout_bytes, base.widths())
            .unwrap()
            .into_value()
            .into_parts()
    else {
        panic!("expected Single Chunk fields")
    };
    let mut image = Image::starting_with(&base.data);
    let cont_bytes = v2_bytes::continuation_chunk(
        &[Message::reference_count(1)],
        v2_bytes::HeaderFlags::default(),
    );
    let cont_addr = image.append(&cont_bytes);
    let target = match failure {
        SingleRangeFailure::ContinuationHeader => cont_addr as u64,
        SingleRangeFailure::BeyondEof => (image.as_bytes().len() + 4_096) as u64,
    };
    let encoded = field
        .encode(Some(ChunkRecord {
            address: RelativeAddress::new(target),
            stored_size: 16,
            filter_mask: 0,
        }))
        .unwrap();
    layout_bytes[field.range()].copy_from_slice(encoded.as_bytes());
    messages.push(Message::new(RecordType::DATA_LAYOUT, &layout_bytes));
    let header_addr = image.append(
        &v2_bytes::Header::new()
            .messages(messages)
            .continuation(cont_addr, &cont_bytes, Widths::EIGHT)
            .build(),
    );
    let root_addr = image.append(
        &v2_bytes::Header::new()
            .message(Message::new(
                RecordType::LINK,
                &test_util::link_message::HardLink::new("d", header_addr as u64)
                    .build(Widths::EIGHT),
            ))
            .build(),
    );
    let logical_size = image.as_bytes().len() as u64;
    let superblock = superblock_bytes::Superblock::new(Widths::EIGHT)
        .version(3)
        .root_header_address(root_addr as u64)
        .eof_address(logical_size)
        .build();
    image.place(0, &superblock);
    let before = image.build();

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("single_bounds.h5");
    std::fs::write(&path, &before).unwrap();
    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let error = dataset.append(&[1_i32]).unwrap_err();
    match failure {
        SingleRangeFailure::ContinuationHeader => assert!(
            matches!(
                error,
                Error::AppendUnsupported("chunk storage overlaps its dataset's object header")
            ),
            "{error:?}"
        ),
        SingleRangeFailure::BeyondEof => assert!(
            matches!(
                error,
                Error::InvalidSpaceOwnershipExtent {
                    address,
                    length: 16,
                    previous_end: 0,
                    logical_size: actual_size,
                } if address == target && actual_size == logical_size
            ),
            "{error:?}"
        ),
    }
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::v2_zero_in_root(
    RefCountCase::V2ZeroInRoot,
    "dataset object header has a zero reference count"
)]
#[case::v2_zero_in_continuation(
    RefCountCase::V2ZeroInContinuation,
    "dataset object header has a zero reference count"
)]
#[case::v2_repeated_in_root(
    RefCountCase::V2RepeatedInRoot,
    "dataset object header has repeated reference-count messages"
)]
#[case::v2_repeated_across_continuation(
    RefCountCase::V2RepeatedAcrossContinuation,
    "dataset object header has repeated reference-count messages"
)]
#[case::v2_shared(
    RefCountCase::V2Shared,
    "dataset object header has a shared reference-count message"
)]
#[case::v2_unsupported_version(
    RefCountCase::V2UnsupportedVersion,
    "dataset object header has an unsupported reference-count message"
)]
#[case::v2_short_body(
    RefCountCase::V2ShortBody,
    "dataset object header has an unsupported reference-count message"
)]
#[case::v1_zero(
    RefCountCase::V1Zero,
    "dataset object header has a zero reference count"
)]
#[case::v1_with_count_message(
    RefCountCase::V1WithCountMessage,
    "dataset object header has an unsupported reference-count message"
)]
fn finite_index_rejects_zero_or_invalid_reference_count_headers(
    #[case] case: RefCountCase,
    #[case] expected_reason: &'static str,
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
) {
    let before = build_finite_with_refcount(index, case);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("refcount_reject.h5");
    std::fs::write(&path, &before).unwrap();

    let store = WindowProbeStore::open(before.clone());
    let address = dataset_address(&store);
    let Err(locate_error) = edit::locate_dataset_state(&store, address) else {
        panic!("expected reference-count rejection");
    };
    assert!(
        matches!(locate_error, Error::AppendUnsupported(reason) if reason == expected_reason),
        "{locate_error:?}"
    );
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);

    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let append_error = dataset.append(&[1_i32]).unwrap_err();
    assert!(
        matches!(append_error, Error::AppendUnsupported(reason) if reason == expected_reason),
        "{append_error:?}"
    );
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[derive(Clone, Copy)]
enum HeaderChunkOverlap {
    DuplicateContinuation,
    NestedInRootChunk,
}

#[rstest]
#[case::duplicate_continuation(HeaderChunkOverlap::DuplicateContinuation)]
#[case::nested_in_root_chunk(HeaderChunkOverlap::NestedInRootChunk)]
fn finite_index_rejects_overlapping_object_header_continuation_chunks(
    #[case] overlap: HeaderChunkOverlap,
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
) {
    let (base, mut messages) = base_finite_messages(index);
    let mut expected_conflict = None;
    let before = wrap_dataset_header(&base, |image| match overlap {
        HeaderChunkOverlap::DuplicateContinuation => {
            let cont =
                v2_bytes::continuation_chunk(&[Message::nil(8)], v2_bytes::HeaderFlags::default());
            let cont_addr = image.append(&cont);
            expected_conflict = Some((
                cont_addr as u64,
                cont.len() as u64,
                (cont_addr + cont.len()) as u64,
            ));
            image.append(
                &v2_bytes::Header::new()
                    .messages(messages)
                    .continuation(cont_addr, &cont, Widths::EIGHT)
                    .continuation(cont_addr, &cont, Widths::EIGHT)
                    .build(),
            )
        }
        HeaderChunkOverlap::NestedInRootChunk => {
            let nested =
                v2_bytes::continuation_chunk(&[Message::nil(8)], v2_bytes::HeaderFlags::default());
            messages.push(Message::new(RecordType::OBJECT_COMMENT, &nested));
            let placeholder_addr = image.as_bytes().len();
            let draft = v2_bytes::Header::new()
                .messages(messages.clone())
                .continuation(placeholder_addr, &nested, Widths::EIGHT)
                .build();
            let nested_offset = draft
                .windows(nested.len())
                .position(|window| window == nested.as_slice())
                .unwrap();
            let header_addr = image.as_bytes().len();
            let actual = v2_bytes::Header::new()
                .messages(messages)
                .continuation(header_addr + nested_offset, &nested, Widths::EIGHT)
                .build();
            assert_eq!(actual.len(), draft.len());
            expected_conflict = Some((
                (header_addr + nested_offset) as u64,
                nested.len() as u64,
                (header_addr + actual.len()) as u64,
            ));
            image.append(&actual)
        }
    });
    let (expected_address, expected_length, expected_previous_end) = expected_conflict.unwrap();
    let expected_logical_size = before.len() as u64;

    let store = WindowProbeStore::open(before.clone());
    let address = dataset_address(&store);
    let Err(locate_error) = edit::locate_dataset_state(&store, address) else {
        panic!("overlapping object header chunks were accepted");
    };
    let Error::InvalidSpaceOwnershipExtent {
        address: locate_address,
        length: locate_length,
        previous_end: locate_previous_end,
        logical_size: locate_logical_size,
    } = locate_error
    else {
        panic!("expected InvalidSpaceOwnershipExtent, got {locate_error:?}");
    };
    assert_eq!(locate_address, expected_address);
    assert_eq!(locate_length, expected_length);
    assert_eq!(locate_previous_end, expected_previous_end);
    assert_eq!(locate_logical_size, expected_logical_size);
    assert_eq!(store.data, before);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("overlapping_header_chunks.h5");
    std::fs::write(&path, &before).unwrap();
    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    let append_error = dataset.append(&[1_i32]).unwrap_err();
    let Error::InvalidSpaceOwnershipExtent {
        address: append_address,
        length: append_length,
        previous_end: append_previous_end,
        logical_size: append_logical_size,
    } = append_error
    else {
        panic!("expected InvalidSpaceOwnershipExtent, got {append_error:?}");
    };
    assert_eq!(append_address, expected_address);
    assert_eq!(append_length, expected_length);
    assert_eq!(append_previous_end, expected_previous_end);
    assert_eq!(append_logical_size, expected_logical_size);
    assert_eq!(file.disk_bytes().unwrap(), before);
    drop(dataset);
    file.close().unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[rstest]
#[case::v2_implicit_one(ValidRefCountCase::V2ImplicitOne)]
#[case::v2_explicit_one_in_continuation(ValidRefCountCase::V2ExplicitOneInContinuation)]
#[case::v2_explicit_two(ValidRefCountCase::V2ExplicitTwo)]
#[case::v1_one(ValidRefCountCase::V1One)]
#[case::v1_two(ValidRefCountCase::V1Two)]
fn finite_index_accepts_positive_reference_counts_in_v1_and_v2_headers(
    #[case] case: ValidRefCountCase,
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
) {
    let bytes = build_finite_with_valid_refcount(index, case);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("refcount_accept.h5");
    std::fs::write(&path, &bytes).unwrap();

    let file = File::open_rw(&path).unwrap();
    let mut dataset = file.dataset("d").unwrap();
    dataset.append(&[1_i32]).unwrap();
    drop(dataset);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.dataset("d").unwrap().read::<i32>().unwrap(),
        [0, 1]
    );
    reopened.close().unwrap();
}

#[rstest]
fn finite_index_locate_and_append_skips_unrelated_dataset_bytes(
    #[values(FiniteChunkIndex::Single, FiniteChunkIndex::Fixed)] index: FiniteChunkIndex,
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    builder
        .create_dataset("other")
        .with_data::<i32>(&[10, 20, 30, 40]);
    let mut store = WindowProbeStore::open(builder.finish().unwrap());

    let other_header = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&store.data, store.address_map()),
        AccessMode::ReadOnly,
        &store.superblock,
        store.widths(),
        &ObjectPath::parse("other"),
    )
    .unwrap();
    let other_walk =
        walk_v2_object_header(&store, PhysicalAddress::new(other_header), store.widths()).unwrap();
    let other_header_range = other_walk.chunks.root();
    let file = File::from_bytes(store.data.clone()).unwrap();
    let crate::Layout::Contiguous {
        storage: crate::ContiguousStorage::Allocated(other_data_addr),
        size: other_data_len,
    } = file.dataset("other").unwrap().layout().unwrap()
    else {
        panic!("expected contiguous storage for other")
    };
    let other_data_range = FileRange::new(other_data_addr, other_data_len).unwrap();
    file.close().unwrap();

    let address = dataset_address(&store);
    store.reset_counters();
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    match &mut state.index {
        AppendIndex::Single(single) => {
            let plan = single
                .plan(
                    &store,
                    &state.datatype,
                    &state.spatial,
                    None,
                    LossyTailReencoding::Reject,
                    &i32_bytes(&[1]),
                    NonZeroU64::new(1).unwrap(),
                    state.fill.pattern(state.element_size),
                )
                .unwrap();
            single.apply(&mut store, plan).unwrap();
        }
        AppendIndex::Fixed(fixed) => {
            let plan = fixed
                .plan(
                    &store,
                    &state.datatype,
                    &state.spatial,
                    None,
                    LossyTailReencoding::Reject,
                    &i32_bytes(&[1]),
                    NonZeroU64::new(1).unwrap(),
                    state.fill.pattern(state.element_size),
                )
                .unwrap();
            fixed.apply(&mut store, plan).unwrap();
        }
        AppendIndex::Allocated(_) | AppendIndex::Unallocated(_) => {
            panic!("expected a finite index")
        }
    }
    let reads = store.reads.borrow();
    for &(offset, length) in reads.iter() {
        let range = FileRange::new(PhysicalAddress::new(offset), length.to_u64()).unwrap();
        assert!(
            !range.overlaps(other_header_range) && !range.overlaps(other_data_range),
            "append read unrelated dataset range {range:?}"
        );
    }
}

#[test]
fn single_chunk_address_overflow_preserves_the_previous_reference() {
    let mut store = fixture(
        FormatWidths {
            offsets: OffsetWidth::Two,
            lengths: LengthWidth::Eight,
        },
        false,
    );
    store.data.resize(65_534, 0);
    store.patch_superblock_eof();
    let address = dataset_address(&store);
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    let AppendIndex::Single(index) = &mut state.index else {
        panic!("expected a Single Chunk index")
    };
    let plan = index
        .plan(
            &store,
            &state.datatype,
            &state.spatial,
            None,
            LossyTailReencoding::Reject,
            &i32_bytes(&[1]),
            NonZeroU64::new(1).unwrap(),
            state.fill.pattern(state.element_size),
        )
        .unwrap();
    let before = store.data.clone();
    store.reset_counters();
    let error = index.apply(&mut store, plan).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::AddressTooLarge {
                address: 65_550,
                offset_size: 2
            })
        ),
        "{error:?}"
    );
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.retired, []);
    let file = File::from_bytes(store.data).unwrap();
    assert_eq!(file.dataset("d").unwrap().read::<i32>().unwrap(), [0]);
    file.close().unwrap();
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
#[case::small(128, "single_plan_small", "single_plan_small_control")]
#[case::large(4_096, "single_plan_large", "single_plan_large_control")]
fn single_chunk_planning_retains_one_logical_chunk(
    #[case] chunk: u64,
    #[case] region: &'static str,
    #[case] control_region: &'static str,
) {
    use test_util::allocation;

    let widths = FormatWidths {
        offsets: OffsetWidth::Eight,
        lengths: LengthWidth::Eight,
    };
    let mut store = fixture_chunk(widths, false, chunk);
    let address = dataset_address(&store);
    let mut state = edit::locate_dataset_state(&store, address).unwrap();
    let AppendIndex::Single(index) = &mut state.index else {
        panic!("expected a Single Chunk index")
    };
    let raw = i32_bytes(&[1]);
    let warm = index
        .plan(
            &store,
            &state.datatype,
            &state.spatial,
            None,
            LossyTailReencoding::Reject,
            &raw,
            NonZeroU64::new(1).unwrap(),
            state.fill.pattern(state.element_size),
        )
        .unwrap();
    drop(warm);
    let chunk_bytes = usize::try_from(chunk).unwrap() * 4;
    let (control, positive) = allocation::measure(control_region, || {
        core::hint::black_box(vec![0_u8; chunk_bytes])
    });
    assert!(positive.blocks > 0, "{positive}");
    assert!(
        positive.peak_bytes >= u64::try_from(chunk_bytes).unwrap(),
        "{positive}"
    );
    drop(control);
    store.reset_counters();
    let (plan, costs) = allocation::measure(region, || {
        index
            .plan(
                &store,
                &state.datatype,
                &state.spatial,
                None,
                LossyTailReencoding::Reject,
                &raw,
                NonZeroU64::new(1).unwrap(),
                state.fill.pattern(state.element_size),
            )
            .unwrap()
    });
    assert!(
        costs.bytes <= u64::try_from(chunk_bytes + 512).unwrap(),
        "{costs}"
    );
    assert!(
        costs.peak_bytes <= u64::try_from(chunk_bytes + 512).unwrap(),
        "{costs}"
    );
    assert_eq!(costs.live_bytes, u64::try_from(chunk_bytes).unwrap());
    assert_eq!(
        store.total_read.get(),
        chunk_bytes + usize::from(widths.offsets.get()) + usize::from(widths.lengths.get())
    );
    assert_eq!(store.max_read.get(), chunk_bytes);
    assert_eq!(*store.allocations.borrow(), []);
    index.apply(&mut store, plan).unwrap();
    let file = File::from_bytes(store.data).unwrap();
    assert_eq!(file.dataset("d").unwrap().read::<i32>().unwrap(), [0, 1]);
    file.close().unwrap();
}

#[test]
fn single_chunk_plans_reject_a_different_dataset_before_allocating() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(4).unwrap()])
        .with_chunks(&[4]);
    builder
        .create_dataset("other")
        .with_data::<i32>(&[7])
        .with_maxshape(&[MaxExtent::fixed(4).unwrap()])
        .with_chunks(&[4]);
    let mut store = WindowProbeStore::open(builder.finish().unwrap());
    let address = dataset_address(&store);
    let mut first = edit::locate_dataset_state(&store, address).unwrap();
    let other = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&store.data, store.address_map()),
        AccessMode::ReadOnly,
        &store.superblock,
        store.widths(),
        &ObjectPath::parse("other"),
    )
    .unwrap();
    let mut second =
        edit::locate_dataset_state(&store, ObjectId::new(PhysicalAddress::new(other))).unwrap();
    let AppendIndex::Single(first) = &mut first.index else {
        panic!("expected a Single Chunk index")
    };
    let plan = first
        .plan(
            &store,
            &second.datatype,
            &second.spatial,
            None,
            LossyTailReencoding::Reject,
            &i32_bytes(&[1]),
            NonZeroU64::new(1).unwrap(),
            second.fill.pattern(second.element_size),
        )
        .unwrap();
    let AppendIndex::Single(second) = &mut second.index else {
        panic!("expected a Single Chunk index")
    };
    let before = store.data.clone();
    store.reset_counters();
    let error = second.apply(&mut store, plan).unwrap_err();
    assert!(
        matches!(&error,Error::AppendUnsupported(reason) if *reason=="append plan refers to a different chunk index"),
        "{error:?}"
    );
    assert_eq!(store.data, before);
    assert_eq!(*store.allocations.borrow(), []);
    assert_eq!(store.total_read.get(), 0);
}

fn fixture(widths: FormatWidths, filtered: bool) -> WindowProbeStore {
    fixture_chunk(widths, filtered, 4)
}

fn fixture_chunk(widths: FormatWidths, filtered: bool, chunk: u64) -> WindowProbeStore {
    let mut builder = FileBuilder::new();
    builder
        .with_offset_width(widths.offsets)
        .with_length_width(widths.lengths);
    let target = builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(chunk).unwrap()])
        .with_chunks(&[chunk]);
    if filtered {
        target.with_deflate(DeflateLevel::One);
    }
    WindowProbeStore::open(builder.finish().unwrap())
}

#[derive(Clone, Copy)]
enum Stale {
    Dimension,
    Reference,
    Width,
}

#[derive(Clone, Copy)]
enum SingleRangeFailure {
    BeyondEof,
    ContinuationHeader,
}

#[derive(Clone, Copy)]
enum RefCountCase {
    V1WithCountMessage,
    V1Zero,
    V2RepeatedAcrossContinuation,
    V2RepeatedInRoot,
    V2Shared,
    V2ShortBody,
    V2UnsupportedVersion,
    V2ZeroInContinuation,
    V2ZeroInRoot,
}

#[derive(Clone, Copy)]
enum ValidRefCountCase {
    V1One,
    V1Two,
    V2ExplicitOneInContinuation,
    V2ExplicitTwo,
    V2ImplicitOne,
}

fn base_finite_messages(index: FiniteChunkIndex) -> (Vec<u8>, Vec<Message>) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("d")
        .with_data::<i32>(&[0])
        .with_maxshape(&[MaxExtent::fixed(index.maximum()).unwrap()])
        .with_chunks(&[4]);
    let store = WindowProbeStore::open(builder.finish().unwrap());
    let address = dataset_address(&store);
    let walk = walk_v2_object_header(&store, address.header_address(), store.widths()).unwrap();
    let messages = walk
        .messages
        .into_iter()
        .map(|message| {
            let body = store
                .read_bytes(PhysicalAddress::new(message.data_off), message.size)
                .unwrap();
            Message::new(RecordType(message.msg_type.to_u16()), &body)
        })
        .collect::<Vec<_>>();
    (store.data, messages)
}

fn wrap_dataset_header(base: &[u8], dataset_header: impl FnOnce(&mut Image) -> usize) -> Vec<u8> {
    let mut image = Image::starting_with(base);
    let header_addr = dataset_header(&mut image);
    let root_addr = image.append(
        &v2_bytes::Header::new()
            .message(Message::new(
                RecordType::LINK,
                &test_util::link_message::HardLink::new("d", header_addr as u64)
                    .build(Widths::EIGHT),
            ))
            .build(),
    );
    let superblock = superblock_bytes::Superblock::new(Widths::EIGHT)
        .version(3)
        .root_header_address(root_addr as u64)
        .eof_address(image.as_bytes().len() as u64)
        .build();
    image.place(0, &superblock);
    image.build()
}

fn pad_v1_messages(messages: Vec<Message>) -> Vec<Message> {
    messages
        .into_iter()
        .map(|mut message| {
            let rem = message.data.len() % 8;
            if rem != 0 {
                message.data.resize(message.data.len() + (8 - rem), 0);
            }
            message
        })
        .collect()
}

fn build_finite_with_refcount(index: FiniteChunkIndex, case: RefCountCase) -> Vec<u8> {
    let (base, mut messages) = base_finite_messages(index);
    wrap_dataset_header(&base, |image| match case {
        RefCountCase::V2ZeroInRoot => {
            messages.push(Message::reference_count(0));
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        RefCountCase::V2ZeroInContinuation => {
            let cont = v2_bytes::continuation_chunk(
                &[Message::reference_count(0)],
                v2_bytes::HeaderFlags::default(),
            );
            let cont_addr = image.append(&cont);
            image.append(
                &v2_bytes::Header::new()
                    .messages(messages)
                    .continuation(cont_addr, &cont, Widths::EIGHT)
                    .build(),
            )
        }
        RefCountCase::V2RepeatedInRoot => {
            messages.push(Message::reference_count(1));
            messages.push(Message::reference_count(1));
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        RefCountCase::V2RepeatedAcrossContinuation => {
            messages.push(Message::reference_count(1));
            let cont = v2_bytes::continuation_chunk(
                &[Message::reference_count(1)],
                v2_bytes::HeaderFlags::default(),
            );
            let cont_addr = image.append(&cont);
            image.append(
                &v2_bytes::Header::new()
                    .messages(messages)
                    .continuation(cont_addr, &cont, Widths::EIGHT)
                    .build(),
            )
        }
        RefCountCase::V2Shared => {
            messages.push(Message::reference_count(1).with_flags(RecordFlags::SHARED));
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        RefCountCase::V2UnsupportedVersion => {
            messages.push(Message::new(
                RecordType::OBJECT_REFERENCE_COUNT,
                &[1, 1, 0, 0, 0],
            ));
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        RefCountCase::V2ShortBody => {
            messages.push(Message::new(RecordType::OBJECT_REFERENCE_COUNT, &[0, 1]));
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        RefCountCase::V1Zero => image.append(
            &v1_bytes::Header::new()
                .reference_count(0)
                .messages(pad_v1_messages(messages))
                .build(),
        ),
        RefCountCase::V1WithCountMessage => {
            messages.push(Message::reference_count(1));
            image.append(
                &v1_bytes::Header::new()
                    .reference_count(1)
                    .messages(pad_v1_messages(messages))
                    .build(),
            )
        }
    })
}

fn build_finite_with_valid_refcount(index: FiniteChunkIndex, case: ValidRefCountCase) -> Vec<u8> {
    let (base, mut messages) = base_finite_messages(index);
    wrap_dataset_header(&base, |image| match case {
        ValidRefCountCase::V2ImplicitOne => {
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        ValidRefCountCase::V2ExplicitOneInContinuation => {
            let cont = v2_bytes::continuation_chunk(
                &[Message::reference_count(1)],
                v2_bytes::HeaderFlags::default(),
            );
            let cont_addr = image.append(&cont);
            image.append(
                &v2_bytes::Header::new()
                    .messages(messages)
                    .continuation(cont_addr, &cont, Widths::EIGHT)
                    .build(),
            )
        }
        ValidRefCountCase::V2ExplicitTwo => {
            messages.push(Message::reference_count(2));
            image.append(&v2_bytes::Header::new().messages(messages).build())
        }
        ValidRefCountCase::V1One => image.append(
            &v1_bytes::Header::new()
                .reference_count(1)
                .messages(pad_v1_messages(messages))
                .build(),
        ),
        ValidRefCountCase::V1Two => image.append(
            &v1_bytes::Header::new()
                .reference_count(2)
                .messages(pad_v1_messages(messages))
                .build(),
        ),
    })
}
