use std::path::Path;

use ::test_util;
use hdf5_pure_core::Datatype;
use rstest::rstest;
use test_util::object_header::{Message, MessageType as WireType, v2};
use test_util::temp;

use super::super::*;
use crate::FileBuilder;

#[rstest]
#[case::chunked(write_chunked, |dataset: &Dataset| format!("{:?}", dataset.read_raw().unwrap()))]
#[case::committed_datatype(
    write_committed_datatype,
    |dataset: &Dataset| format!("{:?}", dataset.read::<i32>().unwrap())
)]
#[case::contiguous(
    write_contiguous,
    |dataset: &Dataset| format!("{:?}", dataset.read_rows::<f64>(1..3).unwrap())
)]
#[case::variable_length_strings(
    write_strings,
    |dataset: &Dataset| format!("{:?}", dataset.read_string().unwrap())
)]
fn repeated_reads_and_queries_through_a_handle_and_its_clone_use_kept_metadata(
    #[case] write: fn(&mut FileBuilder),
    #[case] read: fn(&Dataset) -> String,
    #[values(open_bytes, open_streaming, open_editable, open_swmr)] open: fn(&Path) -> File,
) {
    let path = temp::temp_path("reread.h5");
    let mut builder = FileBuilder::new();
    write(&mut builder);
    builder.write(&path).unwrap();
    let file = open(&path);
    let dataset = file.dataset("values").unwrap();

    let queries = |dataset: &Dataset| {
        (
            dataset.datatype().unwrap(),
            dataset.element_size().unwrap(),
            dataset.maxshape().unwrap(),
            dataset.shape().unwrap(),
        )
    };
    let first = (read(&dataset), queries(&dataset));
    // With the header's messages cleared, a read or query that decodes one fails.
    let mut state = dataset.state.take().unwrap();
    Arc::get_mut(&mut state).unwrap().header.messages.clear();
    let revision = state.at.content_revision;
    dataset.state.store_if_current_or_newer(revision, state);
    assert_eq!((read(&dataset), queries(&dataset)), first);
    let clone = dataset.clone();
    assert_eq!((read(&clone), queries(&clone)), first);
}

#[rstest]
#[case::append_through_another_handle(write_chunked, |file: &File, _: &mut Dataset| {
    file.dataset("values").unwrap().append(&[4u32]).unwrap();
})]
#[case::append_through_the_same_handle(write_chunked, |_: &File, dataset: &mut Dataset| {
    dataset.append(&[4u32]).unwrap();
})]
#[case::replacement_in_a_commit(write_chunked, |file: &File, _: &mut Dataset| {
    replace_values_with_floats(file);
})]
#[case::replacement_of_a_committed_datatype(
    write_committed_datatype,
    |file: &File, _: &mut Dataset| {
        file.root().delete("type").unwrap();
        replace_values_with_floats(file);
    }
)]
fn a_handle_that_kept_metadata_reads_the_new_version_after_an_edit(
    #[case] write: fn(&mut FileBuilder),
    #[case] edit: fn(&File, &mut Dataset),
) {
    let path = temp::temp_path("edited.h5");
    let mut builder = FileBuilder::new();
    write(&mut builder);
    builder.write(&path).unwrap();
    let file = crate::reader::test_util::open_rw(&path).unwrap();
    let mut dataset = file.dataset("values").unwrap();
    let original = describe(&dataset);
    let clone = dataset.clone();
    assert_eq!(describe(&clone), original);

    edit(&file, &mut dataset);
    let edited = describe(&file.dataset("values").unwrap());
    assert_ne!(edited, original);
    assert_eq!(describe(&dataset), edited);
    assert_eq!(describe(&clone), edited);
}

#[rstest]
#[case::dataspace_before_layout(
    &[WireType::DATASPACE, WireType::DATA_LAYOUT],
    FormatError::InvalidDataspaceVersion(0xff)
)]
#[case::datatype_before_dataspace(
    &[WireType::DATATYPE, WireType::DATASPACE],
    FormatError::InvalidDatatypeMessageVersion(0x0f)
)]
#[case::filter_pipeline(&[WireType::FILTER_PIPELINE], FormatError::InvalidFilterPipelineVersion(0xff))]
#[case::layout_before_filter_pipeline(
    &[WireType::DATA_LAYOUT, WireType::FILTER_PIPELINE],
    FormatError::InvalidLayoutVersion(0xff)
)]
fn a_failed_read_returns_the_same_error_again_and_after_queries(
    #[case] damaged: &[WireType],
    #[case] expected: FormatError,
) {
    let dataset = open_damaged(damaged);
    let errors = [read_error(&dataset), read_error(&dataset), {
        dataset.datatype().ok();
        dataset.shape().ok();
        read_error(&dataset)
    }];
    assert_eq!(errors, [expected.clone(), expected.clone(), expected]);
}

#[rstest]
#[case::chunk_shape(WireType::DATATYPE, FormatError::InvalidDatatypeMessageVersion(0x0f), |dataset: &Dataset| format!("{:?}", dataset.chunk_shape().unwrap()))]
#[case::datatype(WireType::DATASPACE, FormatError::InvalidDataspaceVersion(0xff), |dataset: &Dataset| format!("{:?}", dataset.datatype().unwrap()))]
#[case::fill_value(WireType::DATA_LAYOUT, FormatError::InvalidLayoutVersion(0xff), |dataset: &Dataset| format!("{:?}", dataset.fill_value::<u32>().unwrap()))]
#[case::filters(WireType::DATA_LAYOUT, FormatError::InvalidLayoutVersion(0xff), |dataset: &Dataset| format!("{:?}", dataset.filters().unwrap()))]
#[case::layout(WireType::FILTER_PIPELINE, FormatError::InvalidFilterPipelineVersion(0xff), |dataset: &Dataset| format!("{:?}", dataset.layout().unwrap()))]
#[case::shape(WireType::DATATYPE, FormatError::InvalidDatatypeMessageVersion(0x0f), |dataset: &Dataset| format!("{:?}", dataset.shape().unwrap()))]
fn a_query_matches_the_intact_dataset_after_a_read_failed_on_a_damaged_message(
    #[case] damaged: WireType,
    #[case] expected: FormatError,
    #[case] query: fn(&Dataset) -> String,
) {
    let dataset = open_damaged(&[damaged]);
    assert_eq!(read_error(&dataset), expected);
    assert_eq!(query(&dataset), query(&open_damaged(&[])));
}

#[test]
fn a_layout_query_returns_external_storage_after_a_read_rejected_it() {
    let mut builder = FileBuilder::new();
    write_contiguous(&mut builder);
    let bytes = replace_message(
        builder.finish().unwrap(),
        WireType::FILL_VALUE,
        Message::new(WireType::EXTERNAL_DATA_FILES, &[0; 2]),
    );
    let dataset = File::from_bytes(bytes).unwrap().dataset("values").unwrap();
    assert_eq!(
        [read_error(&dataset), read_error(&dataset)],
        [
            FormatError::UnsupportedExternalStorage,
            FormatError::UnsupportedExternalStorage
        ]
    );
    assert_eq!(
        dataset.layout().unwrap(),
        Layout::Contiguous {
            storage: ContiguousStorage::External,
            size: 32
        }
    );
}

#[test]
fn a_chunk_listing_of_unallocated_storage_succeeds_with_a_damaged_datatype() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_unallocated_storage(Datatype::u32(), &[4])
        .with_chunks(&[2]);
    let bytes = replace_message(
        builder.finish().unwrap(),
        WireType::DATATYPE,
        Message::new(WireType::DATATYPE, &[0xff]),
    );
    let dataset = File::from_bytes(bytes).unwrap().dataset("values").unwrap();
    assert_eq!(dataset.chunks().unwrap(), []);
}

#[test]
fn kept_datatype_is_none_before_parsing_and_returns_the_datatype_after() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("values").with_data(&[1u32, 2]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    let state = dataset
        .current_state(dataset.file.content_revision())
        .unwrap();

    assert!(state.kept_datatype().is_none());
    assert_eq!(dataset.datatype().unwrap(), Datatype::u32());
    assert_eq!(
        state.kept_datatype().map(|datatype| datatype.datatype()),
        Some(&Datatype::u32()),
    );
}

#[test]
fn kept_dataspace_is_none_before_parsing_and_returns_the_dataspace_after() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[1u32, 2])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::fixed(6).unwrap()]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("values").unwrap();
    let state = dataset
        .current_state(dataset.file.content_revision())
        .unwrap();

    assert!(state.kept_dataspace().is_none());
    assert_eq!(dataset.shape().unwrap(), vec![2]);
    let dataspace = state.kept_dataspace().unwrap();
    assert_eq!(dataspace.dimensions(), &[2]);
    assert_eq!(
        dataspace.extensible_max_dimensions(),
        Some(&[MaxExtent::fixed(6).unwrap()][..]),
    );
}

fn write_chunked(builder: &mut FileBuilder) {
    builder
        .create_dataset("values")
        .with_data(&[0u32, 1, 2, 3])
        .with_chunks(&[2])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_shuffle()
        .with_fill_value(7u32);
}

fn write_committed_datatype(builder: &mut FileBuilder) {
    builder.commit_datatype("type", Datatype::i32());
    builder
        .create_dataset("values")
        .with_data(&[1i32, 2])
        .with_committed_datatype("type");
}

fn write_contiguous(builder: &mut FileBuilder) {
    builder
        .create_dataset("values")
        .with_data(&[0.5f64, 1.5, 2.5, 3.5]);
}

fn write_strings(builder: &mut FileBuilder) {
    builder
        .create_dataset("values")
        .with_vlen_strings(&["one", "two"]);
}

fn replace_values_with_floats(file: &File) {
    file.root().delete("values").unwrap();
    file.root()
        .create_dataset("values", |builder| {
            builder.with_data(&[0.5f64, 1.5, 2.5]);
        })
        .unwrap();
    file.commit().unwrap();
}

pub(super) fn open_bytes(path: &Path) -> File {
    File::from_bytes(std::fs::read(path).unwrap()).unwrap()
}

pub(super) fn open_streaming(path: &Path) -> File {
    File::open(path).unwrap()
}

pub(super) fn open_editable(path: &Path) -> File {
    crate::reader::test_util::open_rw(path).unwrap()
}

pub(super) fn open_swmr(path: &Path) -> File {
    File::open_swmr(path).unwrap()
}

fn open_damaged(damaged: &[WireType]) -> Dataset {
    let mut builder = FileBuilder::new();
    write_chunked(&mut builder);
    let bytes = damaged
        .iter()
        .fold(builder.finish().unwrap(), |bytes, &message_type| {
            replace_message(bytes, message_type, Message::new(message_type, &[0xff; 8]))
        });
    File::from_bytes(bytes).unwrap().dataset("values").unwrap()
}

fn replace_message(mut bytes: Vec<u8>, message_type: WireType, replacement: Message) -> Vec<u8> {
    let address = File::from_bytes(bytes.clone())
        .unwrap()
        .dataset("values")
        .unwrap()
        .header_address()
        .unwrap();
    v2::replace_record(&mut bytes, address as usize, message_type, replacement);
    bytes
}

#[track_caller]
fn read_error(dataset: &Dataset) -> FormatError {
    let error = dataset.read_raw().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    error
}

fn describe(dataset: &Dataset) -> String {
    format!(
        "{:?} {:?} {:?} {} {:?} {:?}",
        dataset.datatype().unwrap(),
        dataset.shape().unwrap(),
        dataset.maxshape().unwrap(),
        dataset.element_size().unwrap(),
        dataset.layout().unwrap(),
        dataset.read_raw().unwrap(),
    )
}
