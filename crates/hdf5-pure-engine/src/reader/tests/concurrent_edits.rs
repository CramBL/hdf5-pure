use std::path::Path;

use ::test_util;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::VlenStringReadOptions;
use hdf5_pure_format::__private as format;
use rstest::rstest;
use test_util::object_header;
use test_util::temp;

use super::super::*;
use crate::FileBuilder;
use crate::reader::session_observer;
use crate::type_builders::VlStringElement;

#[rstest]
#[case::compound(
    write_compounds,
    |dataset: &Dataset| format!("{:?}", dataset.read_compound::<(u32, u32)>().unwrap())
)]
#[case::embedded_vlen_bytes(write_vlen_strings, read_embedded_objects)]
#[case::fixed_string_region(
    write_fixed_strings,
    |dataset: &Dataset| format!("{:?}", dataset.read_string_region((1..3,)).unwrap())
)]
#[case::fixed_strings(
    write_fixed_strings,
    |dataset: &Dataset| format!("{:?}", dataset.read_string().unwrap())
)]
#[case::payload_size(
    write_vlen_strings,
    |dataset: &Dataset| format!("{:?}", dataset.vlen_string_payload_size().unwrap())
)]
#[case::raw(write_numbers, |dataset: &Dataset| format!("{:?}", dataset.read_raw().unwrap()))]
#[case::raw_region(
    write_numbers,
    |dataset: &Dataset| format!("{:?}", dataset.read_raw_region((1..3,)).unwrap())
)]
#[case::raw_rows(
    write_numbers,
    |dataset: &Dataset| format!("{:?}", dataset.read_raw_rows(1..3).unwrap())
)]
#[case::typed(write_numbers, |dataset: &Dataset| format!("{:?}", dataset.read::<u32>().unwrap()))]
#[case::typed_region(
    write_numbers,
    |dataset: &Dataset| format!("{:?}", dataset.read_region::<u32>((1..3,)).unwrap())
)]
#[case::typed_rows(
    write_numbers,
    |dataset: &Dataset| format!("{:?}", dataset.read_rows::<u32>(1..3).unwrap())
)]
#[case::typed_windows(
    write_windowed_numbers,
    |dataset: &Dataset| format!("{:?}", dataset.read::<u32>().unwrap())
)]
#[case::visited_vlen_strings(write_vlen_strings, visit_strings)]
#[case::vlen_sequence_bytes(write_sequences, read_sequence_objects)]
#[case::vlen_string_bytes(write_vlen_strings, read_string_objects)]
#[case::vlen_string_rows(
    write_vlen_strings,
    |dataset: &Dataset| format!("{:?}", dataset.read_string_rows(1..3).unwrap())
)]
#[case::vlen_strings(
    write_vlen_strings,
    |dataset: &Dataset| format!("{:?}", dataset.read_string().unwrap())
)]
fn an_element_read_returns_the_values_of_an_edit_before_its_only_session_acquisition(
    #[case] write: fn(&mut DatasetBuilder, u32),
    #[case] read: fn(&Dataset) -> String,
) {
    assert_read_returns_replacement(write, read);
}

#[cfg(feature = "ndarray")]
#[test]
fn an_array_read_returns_the_values_of_an_edit_before_its_only_session_acquisition() {
    assert_read_returns_replacement(write_numbers, |dataset| {
        format!("{:?}", dataset.read_array_dyn::<u32>().unwrap())
    });
}

#[rstest]
#[case::chunk_shape(|dataset: &Dataset| format!("{:?}", dataset.chunk_shape().unwrap()))]
#[case::datatype(|dataset: &Dataset| format!("{:?}", dataset.datatype().unwrap()))]
#[case::fill_value(|dataset: &Dataset| format!("{:?}", dataset.fill_value::<u32>().unwrap()))]
#[case::filters(|dataset: &Dataset| format!("{:?}", dataset.filters().unwrap()))]
#[case::layout(|dataset: &Dataset| format!("{:?}", dataset.layout().unwrap()))]
#[case::maxshape(|dataset: &Dataset| format!("{:?}", dataset.maxshape().unwrap()))]
#[case::shape(|dataset: &Dataset| format!("{:?}", dataset.shape().unwrap()))]
fn a_query_of_inline_messages_acquires_the_session_only_after_an_edit(
    #[case] query: fn(&Dataset) -> String,
) {
    let path = temp::temp_path("inline-queries.h5");
    write_appendable_dataset(&path);
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file.dataset("values").unwrap();

    let (_, acquisitions) = session_observer::observe_acquisitions(|_| {}, || query(&dataset));
    assert_eq!(acquisitions, 0);

    file.dataset("values").unwrap().append(&[4u32]).unwrap();
    let (_, acquisitions) = session_observer::observe_acquisitions(|_| {}, || query(&dataset));
    assert_eq!(acquisitions, 1);
}

#[test]
fn clones_with_a_shared_chunk_cache_read_the_values_another_handle_appended() {
    let path = temp::temp_path("cloned-readers.h5");
    write_appendable_dataset(&path);
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let clone = dataset.clone();
    assert_eq!(dataset.read::<u32>().unwrap(), [0, 1, 2, 3]);
    assert_eq!(clone.read::<u32>().unwrap(), [0, 1, 2, 3]);

    let mut editor = file.dataset("values").unwrap();
    let ((first, second), acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| match acquisition {
            0 => {
                editor.append(&[4u32]).unwrap();
                assert_eq!(clone.read::<u32>().unwrap(), [0, 1, 2, 3, 4]);
            }
            _ => {
                editor.append(&[5u32]).unwrap();
                assert_eq!(clone.read::<u32>().unwrap(), [0, 1, 2, 3, 4, 5]);
            }
        },
        || {
            (
                dataset.read::<u32>().unwrap(),
                dataset.read::<u32>().unwrap(),
            )
        },
    );
    assert_eq!(first, [0, 1, 2, 3, 4]);
    assert_eq!(second, [0, 1, 2, 3, 4, 5]);
    assert_eq!(acquisitions, 2);
}

#[test]
fn a_staged_numeric_dataset_returns_type_mismatch_to_a_string_read_and_not_committed_to_a_raw_read()
{
    let path = temp::temp_path("staged-numbers.h5");
    write_appendable_dataset(&path);
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file
        .root()
        .create_dataset("staged", |builder| write_numbers(builder, 1))
        .unwrap();

    let error = dataset
        .read_vlen_strings(VlenStringReadOptions::new())
        .unwrap_err();
    let Error::Format(FormatError::TypeMismatch { expected, actual }) = &error else {
        panic!("expected TypeMismatch, got {error:?}");
    };
    assert_eq!(*expected, "variable-length string");
    assert_eq!(*actual, "non-variable-length string");
    let error = dataset.read_raw().unwrap_err();
    assert!(
        matches!(&error, Error::NotCommitted(path) if path == "staged"),
        "{error:?}"
    );
}

#[test]
fn an_embedded_read_of_zero_elements_of_a_staged_dataset_returns_empty_data_outside_the_session_lock()
 {
    let path = temp::temp_path("staged-strings.h5");
    write_appendable_dataset(&path);
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file
        .root()
        .create_dataset("staged", |builder| write_vlen_strings(builder, 1))
        .unwrap();
    let slots = string_slots();

    let (read, acquisitions) = session_observer::observe_acquisitions(
        |_| {},
        || {
            dataset.read_embedded_vlen_bytes(
                &slots,
                ElementCount::new(0),
                VlenStringReadOptions::new(),
            )
        },
    );
    let read = read.unwrap();
    assert!(read.raw.is_empty());
    assert!(read.offsets.is_empty());
    assert!(read.objects.is_empty());
    assert_eq!(acquisitions, 0);
}

#[rstest]
#[case::datatype(
    write_numbers,
    VlenStringReadOptions::new(),
    FormatError::TypeMismatch {
        expected: "variable-length string",
        actual: "non-variable-length string",
    }
)]
#[case::element_limit(
    write_vlen_strings,
    VlenStringReadOptions::new().with_max_elements(3),
    FormatError::VariableLengthElementLimitExceeded { limit: 3, actual: 4 }
)]
#[case::storage(
    write_vlen_strings,
    VlenStringReadOptions::new(),
    FormatError::UnsupportedExternalStorage
)]
fn a_string_read_checks_the_datatype_and_the_element_limit_before_external_storage(
    #[case] write: fn(&mut DatasetBuilder, u32),
    #[case] options: VlenStringReadOptions,
    #[case] expected: FormatError,
) {
    let mut builder = FileBuilder::new();
    write(builder.create_dataset("values"), 1);
    let mut bytes = builder.finish().unwrap();
    let dataset = File::from_bytes(bytes.clone())
        .unwrap()
        .dataset("values")
        .unwrap();
    object_header::v2::replace_record(
        &mut bytes,
        dataset.header_address().unwrap() as usize,
        object_header::MessageType::FILL_VALUE,
        object_header::Message::new(object_header::MessageType::EXTERNAL_DATA_FILES, &[0; 2]),
    );

    let dataset = File::from_bytes(bytes).unwrap().dataset("values").unwrap();
    let error = dataset.read_vlen_strings(options).unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected {expected:?}, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[track_caller]
fn assert_read_returns_replacement(
    write: fn(&mut DatasetBuilder, u32),
    read: fn(&Dataset) -> String,
) {
    let path = temp::temp_path("replaced-dataset.h5");
    let mut builder = FileBuilder::new();
    write(builder.create_dataset("values"), 1);
    builder.write(&path).unwrap();

    let mut expected = FileBuilder::new();
    write(expected.create_dataset("values"), 2);
    let expected = File::from_bytes(expected.finish().unwrap()).unwrap();
    let expected = read(&expected.dataset("values").unwrap());

    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    assert_ne!(read(&dataset), expected);

    let editor = file.clone();
    let (values, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                let root = editor.root();
                root.delete("values").unwrap();
                root.create_dataset("values", |builder| write(builder, 2))
                    .unwrap();
                editor.commit().unwrap();
                // The new dataset can take the storage that the replaced one released.
                root.create_dataset("other", |builder| write(builder, 3))
                    .unwrap();
                editor.commit().unwrap();
            }
        },
        || read(&dataset),
    );
    assert_eq!(values, expected);
    assert_eq!(acquisitions, 1);
}

fn write_appendable_dataset(path: &Path) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[0u32, 1, 2, 3])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[8])
        .with_shuffle();
    builder.write(path).unwrap();
}

fn write_numbers(builder: &mut DatasetBuilder, seed: u32) {
    builder.with_data(&[seed, seed * 10, seed * 100, seed * 1000]);
}

fn write_windowed_numbers(builder: &mut DatasetBuilder, seed: u32) {
    let window = TYPED_READ_WINDOW_BYTES as u32 / 4;
    builder.with_data(&(seed..seed + 2 * window).collect::<Vec<_>>());
}

fn write_compounds(builder: &mut DatasetBuilder, seed: u32) {
    builder
        .with_compound_values(&[(seed, 1u32), (seed, 2), (seed, 3)])
        .unwrap();
}

fn write_fixed_strings(builder: &mut DatasetBuilder, seed: u32) {
    let strings = [1, 2, 3, 4].map(|index| format!("text {seed} {index}"));
    builder
        .with_strings(&strings.each_ref().map(String::as_str))
        .unwrap();
}

fn write_vlen_strings(builder: &mut DatasetBuilder, seed: u32) {
    let strings = [1, 2, 3, 4].map(|index| "text ".repeat((seed + index) as usize));
    builder.with_vlen_strings(&strings.each_ref().map(String::as_str));
}

fn write_sequences(builder: &mut DatasetBuilder, seed: u32) {
    let datatype = Datatype::VariableLength(VariableLengthType::sequence(Datatype::u8()));
    let elements = [1, 2, 3].map(|index| VlStringElement::Bytes(vec![seed as u8; index]));
    builder
        .with_vlen_sequence_elements(datatype, &elements)
        .unwrap();
}

fn read_string_objects(dataset: &Dataset) -> String {
    format!(
        "{:?}",
        dataset
            .read_vlen_string_bytes(VlenStringReadOptions::new())
            .unwrap()
    )
}

fn read_sequence_objects(dataset: &Dataset) -> String {
    format!(
        "{:?}",
        dataset
            .read_vlen_sequence_bytes(VlenStringReadOptions::new())
            .unwrap()
    )
}

fn read_embedded_objects(dataset: &Dataset) -> String {
    let read = dataset
        .read_embedded_vlen_bytes(
            &string_slots(),
            ElementCount::new(4),
            VlenStringReadOptions::new(),
        )
        .unwrap();
    format!("{:?}", read.objects)
}

fn visit_strings(dataset: &Dataset) -> String {
    let mut strings = Vec::new();
    dataset
        .visit_vlen_strings(VlenStringReadOptions::new(), |string| {
            strings.push(string.to_owned());
        })
        .unwrap();
    format!("{strings:?}")
}

fn string_slots() -> data::EmbeddedVlenSlots {
    let datatype = Datatype::VariableLength(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    format::embedded_vlen_slots(&datatype, OffsetWidth::Eight)
        .unwrap()
        .unwrap()
}
