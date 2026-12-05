use hdf5_pure_format::__private::{AccessMode, FormatWidths, ObjectClass, ObjectHeader};
use hdf5_pure_format::MessageType;
use rstest::rstest;
use test_util::object_header::{Message, MessageType as FixtureType, v2};

#[test]
fn has_message_reports_retained_message_types() {
    let header = header_with_messages(&[FixtureType::DATATYPE, FixtureType::DATA_LAYOUT]);
    assert!(header.has_message(MessageType::DATATYPE));
    assert!(header.has_message(MessageType::DATA_LAYOUT));
    assert!(!header.has_message(MessageType::LINK_INFO));
    assert!(!header.has_message(MessageType::SYMBOL_TABLE));
}

#[rstest]
#[case::v1_group(&[FixtureType::SYMBOL_TABLE], true, true, false, false)]
#[case::v2_link_info_group(&[FixtureType::LINK_INFO], true, false, true, false)]
#[case::v2_link_group(&[FixtureType::LINK], true, false, true, false)]
#[case::v1_and_v2_group(&[FixtureType::SYMBOL_TABLE, FixtureType::LINK_INFO], true, true, true, false)]
#[case::group_with_dataset_and_datatype(&[FixtureType::SYMBOL_TABLE, FixtureType::DATA_LAYOUT, FixtureType::DATATYPE], true, true, false, false)]
#[case::v2_group_with_datatype(&[FixtureType::LINK, FixtureType::DATATYPE], true, false, true, false)]
#[case::dataset_with_datatype(&[FixtureType::DATA_LAYOUT, FixtureType::DATATYPE], false, false, false, false)]
#[case::dataset_without_datatype(&[FixtureType::DATA_LAYOUT], false, false, false, false)]
#[case::named_datatype(&[FixtureType::DATATYPE], false, false, false, true)]
#[case::empty(&[], false, false, false, false)]
fn header_predicates_match_group_and_named_datatype_precedence(
    #[case] messages: &[FixtureType],
    #[case] expected_group: bool,
    #[case] expected_v1_group: bool,
    #[case] expected_v2_group: bool,
    #[case] expected_named_datatype: bool,
) {
    let header = header_with_messages(messages);
    assert_eq!(header.is_group(), expected_group);
    assert_eq!(header.is_v1_group(), expected_v1_group);
    assert_eq!(header.is_v2_group(), expected_v2_group);
    assert_eq!(header.is_named_datatype(), expected_named_datatype);
}

#[rstest]
#[case::v1_group(&[FixtureType::SYMBOL_TABLE], ObjectClass::Group)]
#[case::v2_link_info_group(&[FixtureType::LINK_INFO], ObjectClass::Group)]
#[case::v2_link_group(&[FixtureType::LINK], ObjectClass::Group)]
#[case::group_precedes_dataset_and_datatype(
    &[FixtureType::SYMBOL_TABLE, FixtureType::DATA_LAYOUT, FixtureType::DATATYPE],
    ObjectClass::Group,
)]
#[case::v2_group_precedes_dataset_and_datatype(
    &[FixtureType::LINK_INFO, FixtureType::DATA_LAYOUT, FixtureType::DATATYPE],
    ObjectClass::Group,
)]
#[case::dataset_precedes_datatype(
    &[FixtureType::DATA_LAYOUT, FixtureType::DATATYPE],
    ObjectClass::Dataset,
)]
#[case::dataset_without_datatype(&[FixtureType::DATA_LAYOUT], ObjectClass::Dataset)]
#[case::named_datatype(&[FixtureType::DATATYPE], ObjectClass::NamedDatatype)]
#[case::empty(&[], ObjectClass::Unknown)]
fn object_class_matches_header_precedence(
    #[case] messages: &[FixtureType],
    #[case] expected: ObjectClass,
) {
    let header = header_with_messages(messages);
    assert_eq!(ObjectClass::from(&header), expected);
}

fn header_with_messages(message_types: &[FixtureType]) -> ObjectHeader {
    let mut builder = v2::Header::new();
    for &msg_type in message_types {
        builder = builder.message(Message::new(msg_type, &[0; 8]));
    }
    let bytes = builder.build();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    ObjectHeader::parse(&bytes, AccessMode::ReadOnly, 0, widths).unwrap()
}
