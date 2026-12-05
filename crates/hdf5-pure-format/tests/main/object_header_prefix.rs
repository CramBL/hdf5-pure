use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::{BaseAddress, PhysicalAddress};
use hdf5_pure_format::__private::{
    AccessMode, FormatWidths, MessageFilter, ParsedObjectHeaderPrefix,
};
use hdf5_pure_format::FormatError;
use rstest::rstest;
use test_util::checksum;
use test_util::object_header::v2::{self, HeaderFlags, Timestamps};
use test_util::object_header::{Message, MessageType};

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
    let mut observed = Vec::new();
    hdf5_pure_format::__private::object_header::parse_from_source_with_chunk_observer(
        bytes.as_slice(),
        AccessMode::ReadOnly,
        PhysicalAddress::new(0),
        FormatWidths::from_sizes(8, 8).unwrap(),
        BaseAddress::ZERO,
        MessageFilter::All,
        &mut |chunk| observed.push(chunk.records().range().start().get()),
    )
    .unwrap();
    assert_eq!(observed, [u64::try_from(first_record).unwrap()]);
}

#[rstest]
#[case::empty(0, 6)]
#[case::inside_the_signature(3, 6)]
#[case::before_the_version(4, 6)]
#[case::before_the_flags(5, 6)]
#[case::before_the_times(6, 22)]
#[case::inside_the_times(21, 22)]
#[case::before_the_phase_change(22, 26)]
#[case::before_the_chunk_size(26, 34)]
#[case::inside_the_chunk_size(33, 34)]
fn a_truncated_version_2_prefix_reports_the_end_of_the_field_it_reads(
    #[case] available: usize,
    #[case] expected: usize,
) {
    let bytes = OptionalFields::Both
        .header(HeaderFlags(3))
        .message(Message::new(MessageType::DATATYPE, &[0x42; 3]))
        .build();

    assert_eq!(
        ParsedObjectHeaderPrefix::parse_prefix(&bytes[..available]).unwrap_err(),
        FormatError::UnexpectedEof {
            expected,
            available,
        }
    );
}

#[test]
fn a_buffered_parse_reports_a_truncated_version_2_prefix_at_its_file_position() {
    let header = OptionalFields::Both.header(HeaderFlags(0)).build();
    let mut file = vec![0; HEADER_AT];
    file.extend_from_slice(&header[..10]);

    assert_eq!(
        hdf5_pure_format::__private::object_header::parse(
            &file,
            AccessMode::ReadOnly,
            HEADER_AT,
            FormatWidths::from_sizes(8, 8).unwrap(),
        )
        .unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: u64::try_from(HEADER_AT + 22).unwrap(),
            available: u64::try_from(HEADER_AT + 10).unwrap(),
        }
    );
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

const HEADER_AT: usize = 24;

const TIMES: Timestamps = Timestamps {
    access: 1,
    modification: 2,
    change: 3,
    birth: 4,
};
