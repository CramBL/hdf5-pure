use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::{
    AttrValue, CharacterSet, CompoundTypeBuilder, Datatype, FormatError, LengthWidth, MessageType,
    OffsetWidth, RelativeAddress, VariableLengthType,
};
use hdf5_pure_data::__private::{self as data, FillPattern, RawReadSpec, WholeReadPlan};
use hdf5_pure_format::__private::{
    AccessMode, DataLayout, DataspaceFormatExt, DecodeFrame, FormatWidths,
    VariableLengthDescriptor, read,
};
use hdf5_pure_metadata::__private::{
    AddressMap, ImageFormat, PhysicalBytes, global_heap, group, object_header, superblock,
};
use rstest::rstest;

use crate::Error;
use crate::FileBuilder;
use crate::file_writer::FileWriter;
use crate::object_path::ObjectPath;
use crate::type_builders::{
    self, DatasetBuilder, DatasetBuilderExt, ObjectRefPatch, ObjectRefTarget, VlStringElement,
};

#[rstest]
#[case::empty(0, Ok(0))]
#[case::u32_limit(u64::from(u32::MAX), Ok(u32::MAX))]
#[case::above_u32_limit(
    u64::from(u32::MAX) + 1,
    Err(FormatError::ValueTooLargeForRepresentation {
        value: 4_294_967_296,
        target: "u32",
    })
)]
fn a_descriptor_count_uses_the_full_u32_range(
    #[case] count: u64,
    #[case] expected: Result<u32, FormatError>,
) {
    assert_eq!(type_builders::vl_element_count(count), expected);
}

#[rstest]
#[case::byte_elements(1, 8)]
#[case::two_byte_elements(2, 4)]
#[case::four_byte_elements(4, 2)]
fn sequence_counts_are_measured_in_base_elements(#[case] width: usize, #[case] count: u32) {
    let elements = [
        VlStringElement::Bytes(vec![1, 2, 3, 4, 5, 6, 7, 8]),
        VlStringElement::Null,
        VlStringElement::Bytes(Vec::new()),
    ];
    let (refs, staging) =
        type_builders::stage_vl_elements(&elements, NonZeroUsize::new(width).unwrap()).unwrap();
    let mut expected = Vec::new();
    expected.extend_from_slice(&count.to_le_bytes());
    expected.extend_from_slice(&0u64.to_le_bytes());
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&[0; 16]);
    expected.extend_from_slice(&0u32.to_le_bytes());
    expected.extend_from_slice(&0u64.to_le_bytes());
    expected.extend_from_slice(&2u32.to_le_bytes());
    assert_eq!(refs, expected);
    assert_eq!(staging.patch_offsets, vec![0, 32]);
    assert_eq!(staging.collections.len(), 1);
}

#[test]
fn a_sequence_setter_preserves_its_base_element_count() {
    let mut builder = DatasetBuilder::new("sequence");
    let datatype = Datatype::VariableLength(VariableLengthType::sequence(Datatype::u32()));
    builder
        .with_vlen_sequence_elements(
            datatype,
            &[VlStringElement::Bytes(vec![1, 0, 0, 0, 2, 0, 0, 0])],
        )
        .unwrap();
    assert_eq!(
        builder.data.unwrap().unwrap(),
        vec![2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    );
}

#[rstest]
#[case::no_patches(vec![], None)]
#[case::one_patch(
    vec![ObjectRefPatch {
        byte_offset: 16,
        target: ObjectRefTarget::Raw(RelativeAddress::new(0x1234)),
    }],
    Some(vec![ObjectRefPatch {
        byte_offset: 16,
        target: ObjectRefTarget::Raw(RelativeAddress::new(0x1234)),
    }]),
)]
fn embedded_variable_length_elements_store_reference_targets_only_for_nonempty_patches(
    #[case] patches: Vec<ObjectRefPatch>,
    #[case] expected: Option<Vec<ObjectRefPatch>>,
) {
    let datatype = CompoundTypeBuilder::new()
        .field(
            "text",
            type_builders::make_vlen_string_type(CharacterSet::Utf8),
        )
        .field("reference", type_builders::make_object_reference_type())
        .build()
        .unwrap()
        .into();
    let mut builder = DatasetBuilder::new("records");
    builder.with_embedded_vlen_elements(
        datatype,
        vec![0; 24],
        1,
        &[0],
        &[VlStringElement::Bytes(b"ab".to_vec())],
        patches,
    );
    assert_eq!(builder.reference_targets, expected);
    assert_eq!(builder.vl_string_staging.unwrap().patch_offsets, [0]);
}

#[test]
fn a_staged_count_error_reaches_the_public_file_builder() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("text").stage_elements(
        type_builders::make_vlen_string_type(CharacterSet::Utf8),
        1,
        type_builders::vl_element_count(4_294_967_296).map(|_| panic!("expected a count overflow")),
        None,
    );
    let error = builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error")
    };
    assert_eq!(
        error,
        FormatError::ValueTooLargeForRepresentation {
            value: 4_294_967_296,
            target: "u32",
        }
    );
}

#[rstest]
#[case::utf8_strings(AttrValue::VarLenStringArray(vec!["é".into(), String::new()]))]
#[case::ascii_strings(AttrValue::VarLenAsciiStringArray(vec!["ab".into(), String::new()]))]
#[case::ascii_char_arrays(AttrValue::VarLenAsciiCharArray(vec!["ab".into(), String::new()]))]
fn attribute_descriptors_count_payload_bytes(#[case] value: AttrValue) {
    let message = type_builders::build_attr_message("text", &value).unwrap();
    assert_eq!(
        message.raw_data,
        vec![
            2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2,
            0, 0, 0
        ],
    );
}

#[rstest]
#[case::populated_shape(false)]
#[case::empty_shape(true)]
fn a_staged_count_error_reaches_finish_even_for_an_empty_shape(#[case] empty: bool) {
    let mut writer = FileWriter::new();
    let dataset = writer.create_dataset("text");
    dataset.with_vlen_strings(&["previous"]);
    dataset.stage_elements(
        type_builders::make_vlen_string_type(CharacterSet::Utf8),
        1,
        type_builders::vl_element_count(4_294_967_296).map(|_| panic!("expected a count overflow")),
        None,
    );
    if empty {
        dataset.with_shape(&[0]);
    }
    assert!(dataset.vl_string_staging.is_none());
    assert!(dataset.reference_targets.is_none());
    assert_eq!(
        writer.finish().unwrap_err(),
        FormatError::ValueTooLargeForRepresentation {
            value: 4_294_967_296,
            target: "u32",
        },
    );
}

#[rstest]
#[case::numeric_data(false)]
#[case::string_data(true)]
fn replacing_element_data_clears_a_staged_count_error(#[case] strings: bool) {
    let mut writer = FileWriter::new();
    let dataset = writer.create_dataset("text");
    dataset.stage_elements(
        type_builders::make_vlen_string_type(CharacterSet::Utf8),
        1,
        type_builders::vl_element_count(4_294_967_296).map(|_| panic!("expected a count overflow")),
        None,
    );
    if strings {
        dataset.with_vlen_strings(&["é"]);
    } else {
        dataset.with_data::<u8>(&[7]);
    }
    let bytes = writer.finish().unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let widths = FormatWidths {
        offsets: sb.offset_size(),
        lengths: sb.length_size(),
    };
    let map = AddressMap::from_effective_base(sb.base_address());
    let physical = PhysicalBytes::new(&bytes, map);
    let address = group::v2::resolve_path_any_from_bytes(
        physical,
        AccessMode::ReadOnly,
        &sb,
        widths,
        &ObjectPath::parse("text"),
    )
    .unwrap();
    let header = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        widths,
    )
    .unwrap();
    let dt = read::Datatype::from_record(
        &header
            .messages
            .iter()
            .find(|message| message.msg_type == MessageType::DATATYPE)
            .unwrap()
            .data,
    )
    .unwrap()
    .into_datatype();
    let ds = Dataspace::from_record(
        &header
            .messages
            .iter()
            .find(|message| message.msg_type == MessageType::DATASPACE)
            .unwrap()
            .data,
        sb.length_size(),
    )
    .unwrap();
    let dl = DataLayout::decode_prefix(
        &header
            .messages
            .iter()
            .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
            .unwrap()
            .data,
        widths,
    )
    .unwrap()
    .into_value()
    .into_layout();
    let spec = RawReadSpec::parse(&dl, &ds, &dt, None, FillPattern::ZERO).unwrap();
    let WholeReadPlan::Contiguous { range, .. } = data::plan_whole_read(spec).unwrap() else {
        panic!("expected contiguous storage");
    };
    let raw = physical.stored().unwrap().borrow_range(range).unwrap();
    if strings {
        let descriptor = VariableLengthDescriptor::decode_frame(raw, sb.offset_size()).unwrap();
        let mut decoded = Vec::new();
        global_heap::visit_descriptor_payloads(
            bytes.as_slice(),
            ImageFormat::new(widths, map),
            &[descriptor],
            1,
            |payload| {
                decoded.push(String::from_utf8(payload.as_bytes().unwrap().to_vec()).unwrap())
            },
        )
        .unwrap();
        assert_eq!(decoded, vec!["é"]);
    } else {
        assert_eq!(raw, [7]);
    }
}

#[test]
fn a_string_datatype_mismatch_preserves_previous_staging() {
    let mut builder = DatasetBuilder::new("text");
    builder.with_vlen_strings(&["previous"]);
    let data = builder.data.clone();
    let offsets = builder
        .vl_string_staging
        .as_ref()
        .unwrap()
        .patch_offsets
        .clone();
    let error = builder.with_vlen_string_elements(Datatype::u8(), &[]);
    let Err(error) = error else {
        panic!("expected TypeMismatch")
    };
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected: "VariableLength string",
            actual: "non-VariableLength string",
        }
    );
    assert_eq!(builder.data, data);
    assert_eq!(
        builder.vl_string_staging.as_ref().unwrap().patch_offsets,
        offsets
    );
}

#[rstest]
#[case::two_two(OffsetWidth::Two, LengthWidth::Two)]
#[case::two_four(OffsetWidth::Two, LengthWidth::Four)]
#[case::two_eight(OffsetWidth::Two, LengthWidth::Eight)]
#[case::four_two(OffsetWidth::Four, LengthWidth::Two)]
#[case::four_four(OffsetWidth::Four, LengthWidth::Four)]
#[case::four_eight(OffsetWidth::Four, LengthWidth::Eight)]
#[case::eight_two(OffsetWidth::Eight, LengthWidth::Two)]
#[case::eight_four(OffsetWidth::Eight, LengthWidth::Four)]
#[case::eight_eight(OffsetWidth::Eight, LengthWidth::Eight)]
fn variable_length_staging_uses_independent_widths(
    #[case] offsets: OffsetWidth,
    #[case] lengths: LengthWidth,
) {
    let (references, staging) = type_builders::stage_vl_payloads_with_widths(
        [Some(b"abcd".as_slice()), None, Some(b"".as_slice())].into_iter(),
        NonZeroUsize::new(2).unwrap(),
        FormatWidths { offsets, lengths },
    )
    .unwrap();
    let reference_size = 8 + usize::from(offsets.get());
    let mut expected = vec![0; 3 * reference_size];
    expected[..4].copy_from_slice(&2u32.to_le_bytes());
    expected[reference_size - 4..reference_size].copy_from_slice(&1u32.to_le_bytes());
    expected[3 * reference_size - 4..].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(references, expected);
    assert_eq!(staging.patch_offsets, [0, 2 * reference_size]);
    assert_eq!(staging.collections.len(), 1);
    let collection = &staging.collections[0];
    assert_eq!(&collection[..8], b"GCOL\x01\0\0\0");
    assert_eq!(collection.len(), 4096);
    let mut size = [0; 8];
    size[..usize::from(lengths.get())]
        .copy_from_slice(&collection[8..8 + usize::from(lengths.get())]);
    assert_eq!(u64::from_le_bytes(size), 4096);
    assert_eq!(&collection[32..36], b"abcd");
}

#[rstest]
#[case::single_payload(65_536, 1, LengthWidth::Two, 65_584)]
#[case::repeated_borrow(65_535, 65_535, LengthWidth::Four, 4_295_950_352)]
fn variable_length_staging_rejects_an_unrepresentable_collection(
    #[case] payload_length: usize,
    #[case] count: usize,
    #[case] lengths: LengthWidth,
    #[case] length: u64,
) {
    let payload = vec![1; payload_length];
    let error = type_builders::stage_vl_payloads_with_widths(
        core::iter::repeat_n(Some(payload.as_slice()), count),
        NonZeroUsize::new(1).unwrap(),
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths,
        },
    )
    .err()
    .unwrap();
    assert_eq!(
        error,
        FormatError::LengthTooLarge {
            length,
            length_size: lengths.get()
        }
    );
}

#[test]
#[cfg(target_pointer_width = "32")]
fn global_heap_preparation_rejects_a_collection_larger_than_the_host() {
    let payload = vec![1; 65_535];
    let objects = vec![payload.as_slice(); 65_535];
    assert_eq!(
        type_builders::build_global_heap_collections_from_bytes(&objects),
        Err(FormatError::ValueTooLargeForPlatform {
            value: 4_295_950_352,
            target: "usize"
        }),
    );
}

#[rstest]
#[case::two(OffsetWidth::Two, 10)]
#[case::four(OffsetWidth::Four, 12)]
#[case::eight(OffsetWidth::Eight, 16)]
fn variable_length_staging_rejects_a_reference_buffer_above_the_host_capacity(
    #[case] offsets: OffsetWidth,
    #[case] reference_size: usize,
) {
    let count = isize::MAX as usize / reference_size + 1;
    let requested = count * reference_size;
    let result = type_builders::stage_vl_payloads_with_widths(
        core::iter::repeat_n(None, count),
        NonZeroUsize::new(1).unwrap(),
        FormatWidths {
            offsets,
            lengths: LengthWidth::Eight,
        },
    );
    let Err(FormatError::AllocationFailed { values, .. }) = result else {
        panic!("expected AllocationFailed for {requested} reference bytes");
    };
    assert_eq!(values, requested);
}
