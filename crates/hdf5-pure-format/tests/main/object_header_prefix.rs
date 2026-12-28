use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;
use hdf5_pure_format::FormatError;
use rstest::rstest;
use test_util::checksum;
use test_util::conformance::FrameSpec;
use test_util::object_header::v2::{self, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageType};

use crate::conformance;

#[rstest]
#[case::neither(OptionalFields::Neither)]
#[case::times(OptionalFields::Times)]
#[case::phase_change(OptionalFields::PhaseChange)]
#[case::times_and_phase_change(OptionalFields::Both)]
fn a_version_2_prefix_ends_where_its_first_record_starts(
    #[case] fields: OptionalFields,
    #[values(0, 1, 2, 3)] size_width_bits: u8,
) {
    let flags = HeaderFlags(size_width_bits);
    let messages = [Message::new(MessageType::DATATYPE, &[0x42; 3])];
    let records = v2::message_records(&messages, flags);
    let bytes = fields.header(flags).messages(messages).build();
    let first_record = bytes.len() - records.len() - checksum::CHECKSUM;

    let parsed = ParsedObjectHeaderPrefix::parse_prefix(&bytes).unwrap();

    assert_eq!(parsed.consumed(), first_record);
    assert_eq!(parsed.chunk0_size(), u64::try_from(records.len()).unwrap());
}

#[test]
fn a_truncated_version_2_prefix_reports_the_end_of_the_field_it_reads() {
    let bytes = OptionalFields::Both
        .header(HeaderFlags(3))
        .message(Message::new(MessageType::DATATYPE, &[0x42; 3]))
        .build();
    let frame = FrameSpec::subframe(&bytes, 0..34);

    conformance::assert_decode_prefix_truncated::<ParsedObjectHeaderPrefix, _, _>(
        &frame,
        (),
        |available, err| {
            let expected = match available {
                0..6 => 6,
                6..22 => 22,
                22..26 => 26,
                26..34 => 34,
                _ => panic!("prefix length {available} outside 0..34"),
            };
            assert_eq!(
                err,
                FormatError::UnexpectedEof {
                    expected,
                    available,
                }
            );
        },
    );
}

#[test]
fn a_version_2_prefix_rejects_bad_signatures_and_versions() {
    let bytes = OptionalFields::Neither
        .header(HeaderFlags(0))
        .message(Message::new(MessageType::DATATYPE, &[0x42; 3]))
        .build();
    let frame = FrameSpec::new(&bytes);

    frame.check_bad_signature(0, b"OHD!", |mutated| {
        assert_eq!(
            ParsedObjectHeaderPrefix::parse_prefix(mutated).unwrap_err(),
            FormatError::InvalidObjectHeaderSignature
        );
    });

    frame.check_bad_versions(4, [0, 1, 3, 255], |version, mutated| {
        assert_eq!(
            ParsedObjectHeaderPrefix::parse_prefix(mutated).unwrap_err(),
            FormatError::InvalidObjectHeaderVersion(version)
        );
    });
}

#[derive(Clone, Copy, Debug)]
enum OptionalFields {
    Both,
    Neither,
    PhaseChange,
    Times,
}

impl OptionalFields {
    fn header(self, flags: HeaderFlags) -> v2::Header {
        let header = v2::Header::new().flags(flags);
        match self {
            Self::Both => header.timestamps(TIMES).phase_change(32, 24),
            Self::Neither => header,
            Self::PhaseChange => header.phase_change(32, 24),
            Self::Times => header.timestamps(TIMES),
        }
    }
}

const TIMES: Timestamps = Timestamps {
    access: 1,
    modification: 2,
    change: 3,
    birth: 4,
};
