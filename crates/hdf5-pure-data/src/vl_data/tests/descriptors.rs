use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::{
    CharacterSet, CompoundMember, Datatype, DatatypeByteOrder, DatatypeMemberName, FixedPointType,
    FormatError, OffsetWidth, StringPadding, VariableLengthType, VlenStringReadOptions,
};
use hdf5_pure_format::__private::VariableLengthDescriptor;
use rstest::rstest;
use test_util::global_heap;
use test_util::widths::Widths;

use crate::vl_data::{self, CheckedVlDescriptors};

#[test]
fn checked_descriptors_parse_two_elements() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&global_heap::reference(5, 0x1000, 1, Widths::EIGHT));
    raw.extend_from_slice(&global_heap::reference(5, 0x1000, 2, Widths::EIGHT));
    let checked = CheckedVlDescriptors::parse(
        &raw,
        ElementCount::new(2),
        OffsetWidth::Eight,
        VlenStringReadOptions::default(),
    )
    .unwrap();
    assert_eq!(checked.len(), 2);
    assert_eq!(checked.total_element_count(), 10);
    assert_eq!(checked.as_slice()[0].element_count(), 5);
    assert_eq!(checked.as_slice()[0].collection_address().get(), 0x1000);
    assert_eq!(checked.as_slice()[0].object_index(), 1);
    assert_eq!(checked.as_slice()[1].element_count(), 5);
    assert_eq!(checked.as_slice()[1].object_index(), 2);
}

#[test]
fn checked_descriptors_reject_truncated_input() {
    let raw = vec![0u8; 10];
    let error = CheckedVlDescriptors::parse(
        &raw,
        ElementCount::new(1),
        OffsetWidth::Eight,
        VlenStringReadOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        FormatError::UnexpectedEof {
            expected: 16,
            available: 10,
        }
    );
}

#[test]
fn checked_descriptors_enforce_element_and_payload_limits() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&global_heap::reference(5, 0x1000, 1, Widths::EIGHT));
    raw.extend_from_slice(&global_heap::reference(6, 0x1000, 2, Widths::EIGHT));

    assert_eq!(
        CheckedVlDescriptors::parse(
            &raw,
            ElementCount::new(2),
            OffsetWidth::Eight,
            VlenStringReadOptions::new().with_max_elements(1),
        )
        .unwrap_err(),
        FormatError::VariableLengthElementLimitExceeded {
            limit: 1,
            actual: 2,
        }
    );
    assert_eq!(
        CheckedVlDescriptors::parse(
            &raw,
            ElementCount::new(2),
            OffsetWidth::Eight,
            VlenStringReadOptions::new().with_max_payload_bytes(10),
        )
        .unwrap_err(),
        FormatError::VariableLengthByteLimitExceeded {
            limit: 10,
            required: 11,
        }
    );
    assert_eq!(
        vl_data::vlen_string_payload_size(&raw, ElementCount::new(2), OffsetWidth::Eight).unwrap(),
        11
    );
}

#[rstest]
#[case::two(OffsetWidth::Two)]
#[case::four(OffsetWidth::Four)]
#[case::eight(OffsetWidth::Eight)]
fn embedded_descriptor_extraction_groups_slots_and_preserves_offsets(#[case] offsets: OffsetWidth) {
    let ref_size = VariableLengthDescriptor::serialized_size(offsets);
    let widths = Widths::new(usize::from(offsets.get()), 8);
    let datatype = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            core::num::NonZeroU32::new((ref_size + 4 + ref_size) as u32).unwrap(),
            vec![
                CompoundMember::new(
                    DatatypeMemberName::new("label").unwrap(),
                    0,
                    Datatype::VariableLength(VariableLengthType::string(
                        StringPadding::NullTerminate,
                        CharacterSet::Utf8,
                    )),
                ),
                CompoundMember::new(
                    DatatypeMemberName::new("id").unwrap(),
                    ref_size as u64,
                    Datatype::FixedPoint(
                        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32)
                            .unwrap(),
                    ),
                ),
                CompoundMember::new(
                    DatatypeMemberName::new("values").unwrap(),
                    (ref_size + 4) as u64,
                    Datatype::VariableLength(VariableLengthType::sequence(Datatype::FixedPoint(
                        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32)
                            .unwrap(),
                    ))),
                ),
            ],
        )
        .unwrap(),
    );
    let slots = hdf5_pure_format::__private::embedded_vlen_slots(&datatype, offsets)
        .unwrap()
        .unwrap();
    let stride = slots.element_size();
    let mut raw = Vec::new();
    for (index, (label_len, values_len)) in [(3u32, 2u32), (0u32, 4u32)].into_iter().enumerate() {
        raw.extend_from_slice(&global_heap::reference(
            label_len,
            0x200,
            (index * 2 + 1) as u32,
            widths,
        ));
        raw.extend_from_slice(&i32::try_from(index).unwrap().to_le_bytes());
        raw.extend_from_slice(&global_heap::reference(
            values_len,
            0x200,
            (index * 2 + 2) as u32,
            widths,
        ));
    }

    let extracted = vl_data::extract_embedded_vl_descriptors(
        &raw,
        &slots,
        ElementCount::new(2),
        VlenStringReadOptions::default(),
    )
    .unwrap();
    assert_eq!(
        extracted.offsets,
        vec![0, stride, ref_size + 4, stride + ref_size + 4]
    );
    assert_eq!(extracted.slots.len(), 2);
    assert_eq!(extracted.slots[0].element_size, 1);
    assert_eq!(extracted.slots[0].descriptors.total_element_count(), 3);
    assert_eq!(extracted.slots[1].element_size, 4);
    assert_eq!(extracted.slots[1].descriptors.total_element_count(), 6);
}

#[test]
fn embedded_descriptor_extraction_returns_empty_for_zero_elements_and_rejects_short_buffers() {
    let datatype = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    let slots = vl_data::embedded_vlen_slots(&datatype).unwrap();
    let empty = vl_data::extract_embedded_vl_descriptors(
        &[],
        &slots,
        ElementCount::new(0),
        VlenStringReadOptions::default(),
    )
    .unwrap();
    assert!(empty.offsets.is_empty());
    assert!(empty.slots.is_empty());

    assert_eq!(
        vl_data::extract_embedded_vl_descriptors(
            &[0u8; 15],
            &slots,
            ElementCount::new(1),
            VlenStringReadOptions::default(),
        )
        .unwrap_err(),
        FormatError::UnexpectedEof {
            expected: 16,
            available: 15,
        }
    );
}
