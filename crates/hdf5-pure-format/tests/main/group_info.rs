use core::num::NonZeroU16;

use hdf5_pure_format::__private::{
    BodyOrigin, BorrowedBody, DecodeFrame as _, DecodePrefix as _, Encode as _, GroupEstimates,
    GroupInfo, GroupInfoOutputTooSmall, GroupPhaseChange, GroupThresholds, LinkStorage,
    ObjectHeaderVersion,
};
use hdf5_pure_format::{FormatError, MessageType};
use rstest::rstest;
use test_util::conformance::FrameSpec;
use test_util::group_info::{self, Estimates, PhaseChange};
use test_util::object_header::v1::MESSAGE_ALIGNMENT;
use test_util::object_header::{Message, MessageType as FixtureMessageType, v1, v2};

use crate::conformance;

#[rstest]
#[case::omitted(None)]
#[case::explicit_defaults(Some((8, 6)))]
#[case::always_dense(Some((0, 0)))]
#[case::equal(Some((1, 1)))]
#[case::one_way(Some((12, 0)))]
#[case::maximum(Some((u16::MAX, u16::MAX)))]
#[case::high_bytes(Some((0x1234, 0x0567)))]
fn parses_stored_fields_and_effective_thresholds(
    #[case] phase_change: Option<(u16, u16)>,
    #[values(None, Some((4, 8)), Some((0, 0)), Some((0x1234, 0xabcd)))] estimates: Option<(
        u16,
        u16,
    )>,
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let info = GroupInfo::decode_frame(&fixture.build(), ()).unwrap();
    assert_eq!(info, GroupInfo::new(stored, estimates));
    assert_eq!(info.stored_phase_change(), stored);
    assert_eq!(info.estimates(), estimates);
    assert_eq!(
        (
            info.phase_change().max_compact(),
            info.phase_change().min_dense()
        ),
        phase_change.unwrap_or((8, 6)),
    );
}

#[rstest]
#[case::neither(None, None)]
#[case::phase_change(Some((8, 6)), None)]
#[case::estimates(None, Some((4, 8)))]
#[case::both(Some((8, 6)), Some((4, 8)))]
#[case::always_dense(Some((0, 0)), Some((0, 0)))]
#[case::equal(Some((1, 1)), None)]
#[case::maximum(Some((u16::MAX, u16::MAX)), Some((u16::MAX, u16::MAX)))]
#[case::high_bytes(Some((0x1234, 0x0567)), Some((0x1357, 0x2468)))]
fn bounded_output_matches_independent_bytes(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
    #[values(0, 4)] suffix: usize,
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let info = GroupInfo::new(stored, estimates);
    let body = fixture.build();
    let mut output = vec![0xa5; 1 + body.len() + suffix];
    assert_eq!(info.encoded_size(), body.len());
    assert_eq!(info.write_into(&mut output[1..]).unwrap(), body.len());
    let mut expected = vec![0xa5; output.len()];
    expected[1..1 + body.len()].copy_from_slice(&body);
    assert_eq!(output, expected);
    assert_eq!(info.to_bytes().unwrap(), body);
}

#[rstest]
#[case::neither(None, None)]
#[case::phase_change(Some((8, 6)), None)]
#[case::estimates(None, Some((4, 8)))]
#[case::both(Some((8, 6)), Some((4, 8)))]
fn short_output_preserves_bytes(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let info = GroupInfo::new(stored, estimates);
    let required = fixture.build().len();
    for available in 0..required {
        let mut output = [0xa5; 12];
        assert_eq!(
            info.write_into(&mut output[1..1 + available]).unwrap_err(),
            GroupInfoOutputTooSmall {
                required,
                available
            },
        );
        assert_eq!(output, [0xa5; 12]);
    }
}

#[rstest]
#[case::neither(None, None)]
#[case::phase_change(Some((8, 6)), None)]
#[case::estimates(None, Some((4, 8)))]
#[case::both(Some((8, 6)), Some((4, 8)))]
fn reports_the_required_extent_of_a_truncation(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
) {
    let valid = fixture(phase_change, estimates).build();
    let frame = FrameSpec::new(&valid);
    let expected_for = |actual: usize| FormatError::InvalidGroupInfoLength {
        expected: if actual < 2 { 2 } else { valid.len() },
        actual,
    };
    conformance::assert_decode_prefix_truncated::<GroupInfo, _, _>(&frame, (), |actual, err| {
        assert_eq!(err, expected_for(actual), "prefix length {actual}");
    });
    conformance::assert_decode_frame_truncated::<GroupInfo, _, _>(&frame, (), |actual, err| {
        assert_eq!(err, expected_for(actual), "prefix length {actual}");
    });
}

#[test]
fn rejects_unsupported_versions() {
    let valid = fixture(Some((8, 6)), Some((4, 8))).build();
    FrameSpec::new(&valid).check_bad_versions(0, [1, 2, 255], |version, mutated| {
        assert_eq!(
            GroupInfo::decode_prefix(mutated, ()).unwrap_err(),
            FormatError::InvalidGroupInfoVersion(version)
        );
        assert_eq!(
            GroupInfo::decode_frame(mutated, ()).unwrap_err(),
            FormatError::InvalidGroupInfoVersion(version)
        );
    });
}

#[rstest]
#[case::version_without_flags(&[1], FormatError::InvalidGroupInfoLength { expected: 2, actual: 1 })]
#[case::version_with_reserved_flags(&[1, 0x83], FormatError::InvalidGroupInfoVersion(1))]
#[case::reserved_flags_without_payload(&[0, 0x83], FormatError::InvalidGroupInfoFlags(0x83))]
fn checks_prefix_length_version_and_flags_before_body(
    #[case] bytes: &[u8],
    #[case] error: FormatError,
) {
    assert_eq!(GroupInfo::decode_prefix(bytes, ()).unwrap_err(), error);
    assert_eq!(GroupInfo::decode_frame(bytes, ()).unwrap_err(), error);
}

#[rstest]
#[case::neither(None, None, 2)]
#[case::phase_change(Some((8, 6)), None, 6)]
#[case::estimates(None, Some((4, 8)), 6)]
#[case::both(Some((8, 6)), Some((4, 8)), 10)]
fn accepts_padding_for_prefix_reads_and_rejects_it_for_exact_reads(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
    #[case] expected: usize,
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let mut body = fixture.build();
    body.resize(body.len().next_multiple_of(MESSAGE_ALIGNMENT), 0);
    assert_eq!(
        GroupInfo::decode_prefix(&body, ()).unwrap().into_parts(),
        (GroupInfo::new(stored, estimates), expected)
    );
    assert_eq!(
        GroupInfo::decode_frame(&body, ()).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed: expected,
            frame_len: body.len()
        },
    );
}

#[test]
fn decode_prefix_and_decode_frame_reject_inverted_thresholds() {
    let mut body = fixture(Some((8, 6)), None).build();
    body[4] = 9;
    let error = FormatError::InvalidGroupInfoThresholds {
        max_compact: 8,
        min_dense: 9,
    };
    assert_eq!(GroupInfo::decode_frame(&body, ()).unwrap_err(), error);
    body.extend_from_slice(&[0, 0]);
    assert_eq!(GroupInfo::decode_prefix(&body, ()).unwrap_err(), error);
}

#[rstest]
#[case::inverted(3, 4)]
#[case::zero_maximum(0, 1)]
fn rejects_inverted_thresholds_at_construction(#[case] max_compact: u16, #[case] min_dense: u16) {
    assert_eq!(
        GroupPhaseChange::new(max_compact, min_dense).unwrap_err(),
        FormatError::InvalidGroupInfoThresholds {
            max_compact,
            min_dense
        },
    );
}

#[rstest]
#[case::always_dense(GroupPhaseChange::from_constants::<0, 0>(), 0, 0)]
#[case::minimum_one_way(GroupPhaseChange::from_constants::<1, 0>(), 1, 0)]
#[case::minimum_equal(GroupPhaseChange::from_constants::<1, 1>(), 1, 1)]
#[case::one_way(GroupPhaseChange::from_constants::<12, 0>(), 12, 0)]
#[case::thresholds(GroupPhaseChange::from_constants::<12, 8>(), 12, 8)]
#[case::equal(GroupPhaseChange::from_constants::<12, 12>(), 12, 12)]
#[case::maximum_one_way(GroupPhaseChange::from_constants::<{ u16::MAX }, 0>(), u16::MAX, 0)]
#[case::maximum_equal(GroupPhaseChange::from_constants::<{ u16::MAX }, { u16::MAX }>(), u16::MAX, u16::MAX)]
fn group_phase_change_from_constants_matches_runtime_constructors(
    #[case] constant: GroupPhaseChange,
    #[case] max_compact: u16,
    #[case] min_dense: u16,
) {
    let runtime = GroupPhaseChange::new(max_compact, min_dense).unwrap();
    assert_eq!(constant, runtime);
    assert_eq!(
        (constant.max_compact(), constant.min_dense()),
        (max_compact, min_dense)
    );
    match NonZeroU16::new(max_compact) {
        Some(max_compact) => {
            let thresholds = GroupThresholds::new(max_compact, min_dense).unwrap();
            assert_eq!(constant.thresholds(), Some(thresholds));
            assert_eq!(thresholds.max_compact(), max_compact);
            assert_eq!(thresholds.min_dense(), min_dense);
        }
        None => {
            assert_eq!(constant, GroupPhaseChange::ALWAYS_DENSE);
            assert_eq!(constant.thresholds(), None);
        }
    }
}

#[rstest]
#[case::inverted(8, 9)]
#[case::near_maximum(u16::MAX - 1, u16::MAX)]
fn group_thresholds_new_rejects_min_dense_above_max_compact(
    #[case] max_compact: u16,
    #[case] min_dense: u16,
) {
    let max_compact_nonzero = NonZeroU16::new(max_compact).unwrap();
    assert_eq!(GroupThresholds::new(max_compact_nonzero, min_dense), None);
}

#[rstest]
#[case::neither(None, None, 2)]
#[case::phase_change(Some((8, 6)), None, 6)]
#[case::estimates(None, Some((4, 8)), 6)]
#[case::both(Some((8, 6)), Some((4, 8)), 10)]
fn decode_prefix_reports_exact_consumed_length_and_decode_frame_rejects_trailing_bytes(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
    #[case] expected_len: usize,
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let expected = GroupInfo::new(stored, estimates);
    let encoded = fixture.build();
    assert_eq!(encoded.len(), expected_len);

    let written = conformance::assert_encode_contract(&expected);
    assert_eq!(written, encoded);
    conformance::assert_decode_prefix_roundtrip(&encoded, (), &[0xaa, 0xbb], &expected);
    conformance::assert_decode_frame_roundtrip(&encoded, (), &[0xaa, 0xbb], &expected);
}

#[rstest]
#[case::phase_change_only(Some((8, 6)), None, 6, 7)]
#[case::both_pairs(Some((8, 6)), Some((4, 8)), 10, 11)]
fn decode_frame_rejects_trailing_bytes_before_invalid_thresholds(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
    #[case] consumed: usize,
    #[case] frame_len: usize,
) {
    let mut body = fixture(phase_change, estimates).build();
    body[4] = 9;
    body.resize(frame_len, 0);
    assert_eq!(
        GroupInfo::decode_frame(&body, ()).unwrap_err(),
        FormatError::TrailingMetadataBytes {
            consumed,
            frame_len,
        },
    );
}

#[test]
fn decode_frame_rejects_truncated_estimates_before_invalid_thresholds() {
    let mut body = fixture(Some((8, 6)), Some((4, 8))).build();
    body[4] = 9;
    body.truncate(9);
    assert_eq!(
        GroupInfo::decode_frame(&body, ()).unwrap_err(),
        FormatError::InvalidGroupInfoLength {
            expected: 10,
            actual: 9,
        },
    );
}

#[rstest]
#[case::v1_neither(ObjectHeaderVersion::One, None, None, &[0; 6])]
#[case::v1_phase_change(ObjectHeaderVersion::One, Some((8, 6)), None, &[0; 2])]
#[case::v1_estimates(ObjectHeaderVersion::One, None, Some((4, 8)), &[0xaa, 0xbb])]
#[case::v2_both(ObjectHeaderVersion::Two, Some((8, 6)), Some((4, 8)), &[0xee, 0xff, 0x11])]
fn borrowed_body_decode_retains_tail_for_object_header_record(
    #[case] version: ObjectHeaderVersion,
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
    #[case] tail: &[u8],
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let expected = GroupInfo::new(stored, estimates);
    let encoded = fixture.build();
    let allocated = [encoded.as_slice(), tail].concat();
    let header_bytes = match version {
        ObjectHeaderVersion::One => v1::Header::new()
            .message(Message::new(FixtureMessageType::GROUP_INFO, &allocated))
            .build(),
        ObjectHeaderVersion::Two => v2::Header::new()
            .message(Message::new(FixtureMessageType::GROUP_INFO, &allocated))
            .build(),
    };
    let header = crate::object_header_support::decode_single_chunk(&header_bytes);
    let (_, body) = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::GROUP_INFO)
        .unwrap();
    assert_eq!(body.origin(), BodyOrigin::ObjectHeaderRecord { version });

    let decoded = body.decode::<GroupInfo>(()).unwrap();
    assert_eq!(*decoded.value(), expected);
    assert_eq!(decoded.consumed(), encoded.len());
    assert_eq!(decoded.tail(), tail);
    assert_eq!(decoded.tail_range(), encoded.len()..allocated.len());
}

#[rstest]
#[case::neither(None, None)]
#[case::phase_change(Some((8, 6)), None)]
#[case::estimates(None, Some((4, 8)))]
#[case::both(Some((8, 6)), Some((4, 8)))]
fn borrowed_body_decode_enforces_exact_framing_for_exact_object(
    #[case] phase_change: Option<(u16, u16)>,
    #[case] estimates: Option<(u16, u16)>,
) {
    let fixture = fixture(phase_change, estimates);
    let (stored, estimates) = fields(fixture);
    let expected = GroupInfo::new(stored, estimates);
    let encoded = fixture.build();
    let exact = BorrowedBody::exact_object(&encoded)
        .decode::<GroupInfo>(())
        .unwrap();
    assert_eq!(*exact.value(), expected);
    assert_eq!(exact.consumed(), encoded.len());
    assert_eq!(exact.tail(), &[]);

    let with_tail = [encoded.as_slice(), &[0xa5]].concat();
    assert_eq!(
        BorrowedBody::exact_object(&with_tail).decode::<GroupInfo>(()),
        Err(FormatError::TrailingMetadataBytes {
            consumed: encoded.len(),
            frame_len: with_tail.len(),
        }),
    );
}

#[rstest]
#[case::default_compact_at_max(
    GroupPhaseChange::DEFAULT,
    LinkStorage::Compact,
    8,
    LinkStorage::Compact
)]
#[case::default_dense_above_max(
    GroupPhaseChange::DEFAULT,
    LinkStorage::Compact,
    9,
    LinkStorage::Dense
)]
#[case::default_dense_at_min(GroupPhaseChange::DEFAULT, LinkStorage::Dense, 6, LinkStorage::Dense)]
#[case::default_compact_below_min(
    GroupPhaseChange::DEFAULT,
    LinkStorage::Dense,
    5,
    LinkStorage::Compact
)]
#[case::always_dense_empty_compact(
    GroupPhaseChange::ALWAYS_DENSE,
    LinkStorage::Compact,
    0,
    LinkStorage::Compact
)]
#[case::always_dense_nonempty(
    GroupPhaseChange::ALWAYS_DENSE,
    LinkStorage::Compact,
    1,
    LinkStorage::Dense
)]
#[case::always_dense_stays_dense(
    GroupPhaseChange::ALWAYS_DENSE,
    LinkStorage::Dense,
    0,
    LinkStorage::Dense
)]
#[case::disabled_reversion_keeps_dense(GroupPhaseChange::new(12, 0).unwrap(), LinkStorage::Dense, 0, LinkStorage::Dense)]
#[case::disabled_reversion_compact_at_max(GroupPhaseChange::new(12, 0).unwrap(), LinkStorage::Compact, 12, LinkStorage::Compact)]
#[case::disabled_reversion_dense_above_max(GroupPhaseChange::new(12, 0).unwrap(), LinkStorage::Compact, 13, LinkStorage::Dense)]
fn group_phase_change_selects_link_storage(
    #[case] phase_change: GroupPhaseChange,
    #[case] current: LinkStorage,
    #[case] count: usize,
    #[case] expected: LinkStorage,
) {
    assert_eq!(phase_change.select(current, count), expected);
    if current == LinkStorage::Compact {
        assert_eq!(phase_change.select_initial(count), expected);
    }
}

fn fixture(
    phase_change: Option<(u16, u16)>,
    estimates: Option<(u16, u16)>,
) -> group_info::GroupInfo {
    group_info::GroupInfo {
        phase_change: phase_change.map(|(max, min)| PhaseChange::new(max, min).unwrap()),
        estimates: estimates.map(|(entries, name_length)| Estimates {
            entries,
            name_length,
        }),
    }
}

fn fields(fixture: group_info::GroupInfo) -> (Option<GroupPhaseChange>, Option<GroupEstimates>) {
    (
        fixture.phase_change.map(|phase| {
            let (max, min) = phase.thresholds();
            GroupPhaseChange::new(max, min).unwrap()
        }),
        fixture.estimates.map(
            |Estimates {
                 entries,
                 name_length,
             }| GroupEstimates {
                entries,
                name_length,
            },
        ),
    )
}
