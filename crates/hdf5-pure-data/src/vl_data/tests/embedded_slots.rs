use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use hdf5_pure_core::{
    CharacterSet, CompoundMember, Datatype, DatatypeByteOrder, DatatypeMemberName, FixedPointType,
    FormatError, OffsetWidth, StringPadding, VariableLengthType,
};
use hdf5_pure_format::__private as format;
use rstest::rstest;

use crate::vl_data::{self, EmbeddedVlenSlots};

fn vlen_slots_in_element(datatype: &Datatype) -> Option<Vec<(Range<usize>, usize)>> {
    slots_in_element(vl_data::embedded_vlen_slots(datatype))
}

fn slots_in_element(slots: Option<EmbeddedVlenSlots>) -> Option<Vec<(Range<usize>, usize)>> {
    slots.map(|slots| {
        let raw = vec![0; slots.element_size()];
        slots.slots_in(&raw).collect()
    })
}

fn vlen_string() -> Datatype {
    Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ))
}

fn vlen_i32_sequence() -> Datatype {
    Datatype::VariableLength(VariableLengthType::sequence(i32_type()))
}

fn i32_type() -> Datatype {
    Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    )
}

fn member(name: &str, byte_offset: u64, datatype: Datatype) -> CompoundMember {
    CompoundMember::new(
        DatatypeMemberName::new(name).unwrap(),
        byte_offset,
        datatype,
    )
}

#[test]
fn a_plain_datatype_reaches_no_reference() {
    assert_eq!(vlen_slots_in_element(&i32_type()), Some(Vec::new()));
}

#[test]
fn a_top_level_vlen_is_its_own_slot() {
    assert_eq!(
        vlen_slots_in_element(&vlen_string()),
        Some(vec![(0..16, 1)])
    );
}

#[test]
fn compound_members_keep_their_own_element_size() {
    let dt = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(40).unwrap() },
            vec![
                member("label", 0, vlen_string()),
                member("id", 16, i32_type()),
                member("samples", 24, vlen_i32_sequence()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(
        vlen_slots_in_element(&dt),
        Some(vec![(0..16, 1), (24..40, 4),])
    );
}

#[test]
fn nested_compounds_and_arrays_are_walked() {
    let inner = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(20).unwrap() },
            vec![member("id", 0, i32_type()), member("s", 4, vlen_string())],
        )
        .unwrap(),
    );
    let nested = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(24).unwrap() },
            vec![
                member("n", 0, i32_type()),
                member("inner", 4, inner.clone()),
            ],
        )
        .unwrap(),
    );
    assert_eq!(vlen_slots_in_element(&nested), Some(vec![(8..24, 1)]));

    let array = Datatype::Array(hdf5_pure_core::ArrayType::new(inner, vec![3]).unwrap());
    assert_eq!(
        vlen_slots_in_element(&array),
        Some(vec![(4..20, 1), (24..40, 1), (44..60, 1),])
    );
}

#[test]
fn a_datatype_too_small_for_its_own_references_is_rejected() {
    let dt = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { core::num::NonZeroU32::new(12).unwrap() },
            vec![member("s", 0, vlen_string())],
        )
        .unwrap(),
    );
    assert_eq!(vlen_slots_in_element(&dt), None);
}

#[test]
fn an_array_declaring_absurd_dimensions_is_rejected_not_walked() {
    let dt =
        Datatype::Array(hdf5_pure_core::ArrayType::new(vlen_string(), vec![300_000_000]).unwrap());
    assert_eq!(vlen_slots_in_element(&dt), None);
}

#[test]
fn nested_array_slots_require_a_complete_element() {
    let mut dt = vlen_string();
    for _ in 0..17 {
        dt = Datatype::Array(hdf5_pure_core::ArrayType::new(dt, vec![2]).unwrap());
    }
    let slots = vl_data::embedded_vlen_slots(&dt).unwrap();

    assert_eq!(slots.len(), 1 << 17);
    assert_eq!(slots.element_size(), 16 * (1 << 17));
    assert_eq!(slots.slots_in(&[0; 16]).next(), None);
}

#[rstest]
#[case::strings(vlen_string(), 1)]
#[case::sequences(vlen_i32_sequence(), 4)]
fn stored_array_slots_use_the_file_reference_width(
    #[case] datatype: Datatype,
    #[case] element_size: usize,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
) {
    let datatype = Datatype::Array(hdf5_pure_core::ArrayType::new(datatype, vec![3]).unwrap());
    let stride = 4 + usize::from(offsets.get()) + 4;
    assert_eq!(
        slots_in_element(format::embedded_vlen_slots(&datatype, offsets).unwrap()),
        Some(
            (0..3)
                .map(|index| (index * stride..(index + 1) * stride, element_size))
                .collect()
        )
    );
}

#[rstest]
#[case::four(OffsetWidth::Four, 360_000_000, 4_320_000_000)]
#[case::eight(OffsetWidth::Eight, 300_000_000, 4_800_000_000)]
fn unrepresentable_array_slots_return_the_field_error(
    #[case] offsets: OffsetWidth,
    #[case] extent: u32,
    #[case] length: u64,
) {
    let datatype =
        Datatype::Array(hdf5_pure_core::ArrayType::new(vlen_string(), vec![extent]).unwrap());
    assert_eq!(
        format::embedded_vlen_slots(&datatype, offsets).unwrap_err(),
        FormatError::LengthTooLarge {
            length,
            length_size: 4
        }
    );
}
