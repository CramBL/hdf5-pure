use core::num::NonZeroU32;

use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::ObjectReferenceCountIssue;
use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;
use hdf5_pure_metadata::__private::AddressMap;
use rstest::rstest;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use test_util::allocation;
use test_util::checksum;
use test_util::object_header::Message;
use test_util::object_header::MessageFlags;
use test_util::object_header::MessageType;
use test_util::object_header::v2;
use test_util::widths::Widths;

use crate::edit::object_header;
use crate::error::FormatError;
use crate::source::BytesSource;

use super::HeaderCountError;
use super::OhRegion;

#[rstest]
#[case::unchanged(0x1234_5678)]
#[case::one(1)]
#[case::maximum(u32::MAX)]
#[case::zero(0)]
fn explicit_count_projection_preserves_record_geometry_and_unrelated_bytes(
    #[case] count: u32,
    #[values(false, true)] tracked: bool,
    #[values(0, 2)] gap: usize,
) {
    let flags = flags(tracked);
    let initial = records(0x1234_5678);
    let mut region = region(&initial, tracked, gap);
    let props = region.v2_prefix();
    let capacity = region.bytes.capacity();
    let projection = region.reference_count_mut().unwrap();
    assert_eq!(projection.count(), 0x1234_5678);
    projection.set(count).unwrap();
    let mut expected = v2::message_records(&records(count), flags);
    expected.extend(core::iter::repeat_n(0xA5, gap));
    assert_eq!(&region[..], expected);
    assert_eq!(region.v2_prefix(), props);
    assert_eq!(region.bytes.capacity(), capacity);
    let encoded = props.unwrap().encode_header(&region);
    let checksum_at = encoded.len() - checksum::CHECKSUM;
    assert_eq!(
        &encoded[checksum_at..],
        checksum::lookup3(&encoded[..checksum_at]).to_le_bytes()
    );
}

#[rstest]
#[case::implicit_one(1)]
#[case::explicit(2)]
#[case::zero(0)]
fn absent_counts_are_inserted_before_a_trailing_gap_only_when_needed(
    #[case] count: u32,
    #[values(false, true)] tracked: bool,
    #[values(false, true)] occupied: bool,
) {
    let mut records = if occupied {
        vec![Message::new(MessageType::UNKNOWN, &[0xD5; 7])]
    } else {
        vec![]
    };
    let mut region = region(&records, tracked, 2);
    let props = region.v2_prefix();
    let projection = region.reference_count_mut().unwrap();
    assert_eq!(projection.count(), 1);
    projection.set(count).unwrap();
    if count != 1 {
        records.push(Message::reference_count(count));
    }
    let mut expected = v2::message_records(&records, flags(tracked));
    expected.extend_from_slice(&[0xA5; 2]);
    assert_eq!(&region[..], expected);
    assert_eq!(region.v2_prefix(), props);
}

#[rstest]
#[case::shared(
    vec![Message::reference_count(7).with_flags(MessageFlags::SHARED)],
    HeaderCountError::Unsupported(ObjectReferenceCountIssue::Shared),
)]
#[case::version(
    vec![Message::new(MessageType::OBJECT_REFERENCE_COUNT, &[1, 7, 0, 0, 0])],
    HeaderCountError::Unsupported(ObjectReferenceCountIssue::MessageVersion(1)),
)]
#[case::short(
    vec![Message::new(MessageType::OBJECT_REFERENCE_COUNT, &[0, 7])],
    HeaderCountError::Unsupported(ObjectReferenceCountIssue::BodyLength(2)),
)]
#[case::repeated(
    vec![Message::reference_count(7), Message::reference_count(7)],
    HeaderCountError::Ambiguous,
)]
fn unusable_count_projections_leave_the_owned_region_unchanged(
    #[case] records: Vec<Message>,
    #[case] expected: HeaderCountError,
    #[values(false, true)] tracked: bool,
) {
    let mut region = region(&records, tracked, 2);
    let original = region.clone();
    let Err(error) = region.reference_count_mut() else {
        panic!("expected an unusable count projection")
    };
    assert_eq!(error, expected);
    assert_eq!(&region[..], &original[..]);
    assert_eq!(region.v2_prefix(), original.v2_prefix());
}

#[rstest]
fn a_count_projection_requires_complete_local_framing(#[values(false, true)] tracked: bool) {
    let mut region = region(&[Message::reference_count(7)], tracked, 0);
    let mut truncated = v2::message_record(
        &Message::new(MessageType::UNKNOWN, &[0; 20]),
        flags(tracked),
    );
    let expected = region.len() + truncated.len();
    truncated.truncate(truncated.len() - 17);
    region.bytes.extend_from_slice(&truncated);
    let original = region.clone();
    let Err(error) = region.reference_count_mut() else {
        panic!("expected incomplete local framing")
    };
    assert_eq!(
        error,
        HeaderCountError::Framing(FormatError::UnexpectedEof {
            expected,
            available: original.len(),
        })
    );
    assert_eq!(&region[..], &original[..]);
    assert_eq!(region.v2_prefix(), original.v2_prefix());
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[rstest]
fn existing_count_updates_allocate_no_replacement_buffers(#[values(false, true)] tracked: bool) {
    let mut existing = region(&records(7), tracked, 2);
    let mut absent = region(&[], tracked, 2);
    let (control, allocated) = allocation::measure(&format!("insert_count_{tracked}"), || {
        absent.reference_count_mut().and_then(|count| count.set(3))
    });
    control.unwrap();
    assert!(allocated.blocks >= 1 && allocated.bytes >= 9, "{allocated}");
    let (result, measured) = allocation::measure(&format!("update_count_{tracked}"), || {
        existing
            .reference_count_mut()
            .and_then(|count| count.set(3))
    });
    result.unwrap();
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(existing.reference_count_mut().unwrap().count(), 3);
    assert_eq!(absent.reference_count_mut().unwrap().count(), 3);
}

#[rstest]
#[case::implicit_one(vec![Message::new(MessageType::UNKNOWN, &[0xD5; 7])], 1)]
#[case::explicit_one(records(1), 1)]
#[case::explicit_two(records(2), 2)]
#[case::explicit_max(records(u32::MAX), u32::MAX)]
fn reference_count_reads_implicit_and_explicit_counts_without_mutating(
    #[case] input: Vec<Message>,
    #[case] expected: u32,
    #[values(false, true)] tracked: bool,
    #[values(0, 2)] gap: usize,
) {
    let region = region(&input, tracked, gap);
    assert_eq!(region.reference_count().unwrap(), expected);
}

#[rstest]
#[case::shared(
    vec![Message::reference_count(7).with_flags(MessageFlags::SHARED)],
    HeaderCountError::Unsupported(ObjectReferenceCountIssue::Shared),
)]
#[case::version(
    vec![Message::new(MessageType::OBJECT_REFERENCE_COUNT, &[1, 7, 0, 0, 0])],
    HeaderCountError::Unsupported(ObjectReferenceCountIssue::MessageVersion(1)),
)]
#[case::short(
    vec![Message::new(MessageType::OBJECT_REFERENCE_COUNT, &[0, 7])],
    HeaderCountError::Unsupported(ObjectReferenceCountIssue::BodyLength(2)),
)]
#[case::repeated(
    vec![Message::reference_count(7), Message::reference_count(7)],
    HeaderCountError::Ambiguous,
)]
fn reference_count_rejects_unusable_count_messages(
    #[case] input: Vec<Message>,
    #[case] expected: HeaderCountError,
    #[values(false, true)] tracked: bool,
) {
    let region = region(&input, tracked, 2);
    assert_eq!(region.reference_count(), Err(expected));
}

#[rstest]
#[case::two_to_one(2)]
#[case::five_to_one(5)]
#[case::explicit_one_to_implicit_one(1)]
fn set_omitting_one_removes_existing_count_record_and_preserves_other_records_and_gap(
    #[case] initial: u32,
    #[values(false, true)] tracked: bool,
    #[values(0, 2)] gap: usize,
) {
    let mut region = region(&records(initial), tracked, gap);
    let props = region.v2_prefix();
    region
        .reference_count_mut()
        .unwrap()
        .set_omitting_one(NonZeroU32::new(1).unwrap())
        .unwrap();

    let remaining = vec![
        Message::new(MessageType::UNKNOWN, &[0xD5; 7]).with_creation_order(11),
        Message::nil(9),
    ];
    let mut expected = v2::message_records(&remaining, flags(tracked));
    expected.extend(core::iter::repeat_n(0xA5, gap));
    assert_eq!(&region[..], expected);
    assert_eq!(region.v2_prefix(), props);
    assert_eq!(region.reference_count().unwrap(), 1);
}

#[rstest]
#[case::one_to_two(None, 2)]
#[case::one_to_five(None, 5)]
#[case::two_to_five(Some(2), 5)]
#[case::five_to_three(Some(5), 3)]
#[case::implicit_one_unchanged(None, 1)]
fn set_omitting_one_handles_insert_update_and_implicit_one_transitions(
    #[case] initial: Option<u32>,
    #[case] target: u32,
    #[values(false, true)] tracked: bool,
    #[values(0, 2)] gap: usize,
) {
    let mut input = vec![Message::new(MessageType::UNKNOWN, &[0xD5; 7])];
    if let Some(count) = initial {
        input.push(Message::reference_count(count));
    }
    let mut region = region(&input, tracked, gap);
    region
        .reference_count_mut()
        .unwrap()
        .set_omitting_one(NonZeroU32::new(target).unwrap())
        .unwrap();

    assert_eq!(region.reference_count().unwrap(), target);
    let mut expected_records = vec![Message::new(MessageType::UNKNOWN, &[0xD5; 7])];
    if target > 1 {
        expected_records.push(Message::reference_count(target));
    }
    let mut expected = v2::message_records(&expected_records, flags(tracked));
    expected.extend(core::iter::repeat_n(0xA5, gap));
    assert_eq!(&region[..], expected);
}

#[test]
fn reference_count_in_chunks_reads_across_continuations_and_rejects_duplicates_and_empty() {
    let err = super::reference_count_in_chunks(&[]).unwrap_err();
    assert!(
        matches!(err, HeaderCountError::Framing(FormatError::Internal(_))),
        "{err:?}"
    );

    let body_rel = 512u64;
    let body = v2::continuation_chunk(
        &[
            Message::new(MessageType::UNKNOWN, &[0xAB; 8]),
            Message::reference_count(4),
        ],
        v2::HeaderFlags::default(),
    );
    let root = v2::Header::new()
        .message(Message::continuation(
            body_rel,
            body.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let mut image = vec![0u8; body_rel as usize + body.len()];
    image[64..64 + root.len()].copy_from_slice(&root);
    image[body_rel as usize..body_rel as usize + body.len()].copy_from_slice(&body);
    let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
    let chunks = object_header::read_oh_chunks(
        &BytesSource::new(&image),
        PhysicalAddress::new(64),
        addresses,
        FormatWidths::EIGHT,
    )
    .unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(super::reference_count_in_chunks(&chunks).unwrap(), 4);

    let dup_root = v2::Header::new()
        .message(Message::reference_count(4))
        .message(Message::continuation(
            body_rel,
            body.len() as u64,
            Widths::EIGHT,
        ))
        .build();
    let mut dup_image = vec![0u8; body_rel as usize + body.len()];
    dup_image[64..64 + dup_root.len()].copy_from_slice(&dup_root);
    dup_image[body_rel as usize..body_rel as usize + body.len()].copy_from_slice(&body);
    let dup_chunks = object_header::read_oh_chunks(
        &BytesSource::new(&dup_image),
        PhysicalAddress::new(64),
        addresses,
        FormatWidths::EIGHT,
    )
    .unwrap();
    assert_eq!(
        super::reference_count_in_chunks(&dup_chunks),
        Err(HeaderCountError::Ambiguous)
    );
}

fn records(count: u32) -> Vec<Message> {
    let mut count = Message::reference_count(count)
        .with_flags(MessageFlags::FORBID_SHARING)
        .with_creation_order(17);
    count.data.extend_from_slice(&[0xA7, 0x59, 0x31]);
    vec![
        Message::new(MessageType::UNKNOWN, &[0xD5; 7]).with_creation_order(11),
        count,
        Message::nil(9),
    ]
}

fn region(records: &[Message], tracked: bool, gap: usize) -> OhRegion {
    let mut bytes = v2::message_records(records, flags(tracked));
    bytes.extend(core::iter::repeat_n(0xA5, gap));
    let header = v2::Header::new()
        .flags(flags(tracked))
        .timestamps(v2::Timestamps {
            access: 11,
            modification: 13,
            change: 17,
            birth: 19,
        })
        .phase_change(9, 4)
        .messages(records.iter().cloned())
        .build();
    OhRegion::new(
        crate::file_writer::WIDTHS,
        bytes,
        ParsedObjectHeaderPrefix::parse_prefix(&header)
            .unwrap()
            .prefix(),
    )
}

fn flags(tracked: bool) -> v2::HeaderFlags {
    if tracked {
        v2::HeaderFlags::TRACKS_CREATION_ORDER | v2::HeaderFlags::INDEXES_CREATION_ORDER
    } else {
        v2::HeaderFlags::default()
    }
}
