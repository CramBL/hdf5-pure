use core::num::NonZeroU32;

use hdf5_pure::{
    ContiguousStorage, DatasetBuilder, Datatype, Error, File, FileBuilder, FormatError, Layout,
    Object, ReferenceKind, ReferenceType, RepackOptions,
};
use rstest::rstest;
use test_util_hdf5::global_heap_fixture;
use test_util_hdf5::session;

#[rstest]
#[case::object(global_heap_fixture::object_reference(), 8)]
#[case::wide_object(Datatype::Reference(ReferenceType::new(const { NonZeroU32::new(16).unwrap() }, ReferenceKind::Object)), 16)]
#[case::region(Datatype::Reference(REGION_REFERENCE), 12)]
#[case::compound(
    global_heap_fixture::with_integer(global_heap_fixture::object_reference()),
    12
)]
#[case::region_compound(
    global_heap_fixture::with_integer(Datatype::Reference(REGION_REFERENCE)),
    16
)]
#[case::array(
    global_heap_fixture::array_of(global_heap_fixture::object_reference()),
    16
)]
#[case::array_of_compounds(
    global_heap_fixture::array_of(global_heap_fixture::with_integer(
        global_heap_fixture::object_reference()
    )),
    24
)]
#[case::compound_of_arrays(
    global_heap_fixture::with_integer(global_heap_fixture::array_of(Datatype::Reference(
        REGION_REFERENCE
    ))),
    28
)]
fn finish_to_rejects_raw_reference_data_before_output(
    #[case] datatype: Datatype,
    #[case] element_size: usize,
    #[values(0, 0x60)] byte: u8,
) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    builder
        .create_dataset("refs")
        .with_raw_data(datatype, vec![byte; element_size * 2], 2);
    let mut sink = Vec::new();
    let error = builder.finish_to(&mut sink).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetRawDataDatatypeUnsupported)
        ),
        "{error:?}"
    );
    assert_eq!(sink, Vec::<u8>::new());
}

#[rstest]
#[case::reference_data(|dataset: &mut DatasetBuilder| { dataset.with_reference_data(&[0x60]); })]
#[case::compound_data(|dataset: &mut DatasetBuilder| { dataset.with_compound_data(global_heap_fixture::with_integer(global_heap_fixture::object_reference()), vec![0; 12], 1); })]
#[case::array_data(|dataset: &mut DatasetBuilder| { dataset.with_array_data(Datatype::Reference(REGION_REFERENCE), &[2], vec![0; 24], 1); })]
#[case::chunked(|dataset: &mut DatasetBuilder| { dataset.with_raw_data(global_heap_fixture::object_reference(), vec![0; 16], 2).with_chunks(&[1]); })]
#[case::after_path_references(|dataset: &mut DatasetBuilder| { dataset.with_path_references(&["target"]).with_raw_data(global_heap_fixture::object_reference(), vec![0; 8], 1); })]
#[case::datatype_after_integers(|dataset: &mut DatasetBuilder| { #[expect(deprecated, reason = "verifies deprecated DatasetBuilder::with_dtype after element data")] dataset.with_data::<u64>(&[0x60]).with_dtype(global_heap_fixture::object_reference()); })]
fn finish_rejects_raw_reference_data_from_builder_call_sequences(
    #[case] stage: fn(&mut DatasetBuilder),
) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    stage(builder.create_dataset("refs"));
    let error = builder.finish().unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetRawDataDatatypeUnsupported)
        ),
        "{error:?}"
    );
}

#[rstest]
#[case::existing_destination(Some(b"previous contents".as_slice()))]
#[case::absent_destination(None)]
fn references_read_from_another_file_are_rejected_before_the_destination_changes(
    #[case] previous_contents: Option<&[u8]>,
) {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("other").with_data::<i32>(&[1]);
    builder.create_dataset("target").with_data::<i32>(&[2]);
    builder
        .create_dataset("refs")
        .with_path_references(&["target"]);
    builder.write(&source_path).unwrap();
    let source = File::open(&source_path).unwrap().dataset("refs").unwrap();
    let (datatype, raw) = (source.datatype().unwrap(), source.read_raw().unwrap());
    drop(source);

    let destination = directory.path().join("destination.h5");
    if let Some(contents) = previous_contents {
        std::fs::write(&destination, contents).unwrap();
    }
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    builder
        .create_dataset("refs")
        .with_raw_data(datatype, raw, 1);
    let error = builder.write(&destination).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetRawDataDatatypeUnsupported)
        ),
        "{error:?}"
    );
    let remaining_contents = destination
        .exists()
        .then(|| std::fs::read(&destination).unwrap());
    assert_eq!(remaining_contents.as_deref(), previous_contents);
}

#[test]
fn staged_data_replaces_raw_reference_data() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    builder
        .create_dataset("refs")
        .with_raw_data(global_heap_fixture::object_reference(), vec![0xFF; 8], 1)
        .with_path_references(&["target"]);
    builder
        .create_dataset("counts")
        .with_raw_data(global_heap_fixture::object_reference(), vec![0xFF; 8], 1)
        .with_data::<i32>(&[7]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(referenced_values(&file, "refs"), [[2]]);
    assert_eq!(file.dataset("counts").unwrap().read::<i32>().unwrap(), [7]);
}

#[rstest]
#[case::object(global_heap_fixture::object_reference())]
#[case::region(Datatype::Reference(REGION_REFERENCE))]
#[case::compound(global_heap_fixture::with_integer(global_heap_fixture::object_reference()))]
#[case::array(global_heap_fixture::array_of(Datatype::Reference(REGION_REFERENCE)))]
fn empty_raw_reference_data_is_written(#[case] datatype: Datatype) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("refs")
        .with_raw_data(datatype.clone(), Vec::new(), 0);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("refs").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.shape().unwrap(), [0]);
    assert_eq!(dataset.read_raw().unwrap(), Vec::<u8>::new());
}

#[rstest]
#[case::object(global_heap_fixture::object_reference())]
#[case::region(Datatype::Reference(REGION_REFERENCE))]
#[case::compound(global_heap_fixture::with_integer(global_heap_fixture::object_reference()))]
#[case::array(global_heap_fixture::array_of(Datatype::Reference(REGION_REFERENCE)))]
fn unallocated_reference_datasets_are_written(#[case] datatype: Datatype) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("refs")
        .with_unallocated_storage(datatype.clone(), &[3]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("refs").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.shape().unwrap(), [3]);
    let Layout::Contiguous { storage, .. } = dataset.layout().unwrap() else {
        panic!("expected a contiguous layout");
    };
    assert_eq!(storage, ContiguousStorage::Unallocated);
}

#[rstest]
#[case::created(true)]
#[case::opened(false)]
fn editing_accepts_raw_references_to_objects_in_the_file(#[case] created: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("references.h5");
    let file = if created {
        File::create(&path).unwrap()
    } else {
        FileBuilder::new().write(&path).unwrap();
        session::open_rw(&path).unwrap()
    };
    file.root()
        .create_dataset("target", |dataset| {
            dataset.with_data::<i32>(&[2]);
        })
        .unwrap();
    file.commit().unwrap();
    file.root()
        .create_dataset("path_refs", |dataset| {
            dataset.with_path_references(&["target"]);
        })
        .unwrap();
    file.commit().unwrap();
    let raw = file.dataset("path_refs").unwrap().read_raw().unwrap();
    file.root()
        .create_dataset("raw_refs", |dataset| {
            dataset.with_raw_data(global_heap_fixture::object_reference(), raw, 1);
        })
        .unwrap();
    file.close().unwrap();
    assert_eq!(
        referenced_values(&File::open(&path).unwrap(), "raw_refs"),
        [[2]]
    );
}

#[rstest]
#[case::object(global_heap_fixture::object_reference(), 8)]
#[case::compound(
    global_heap_fixture::with_integer(global_heap_fixture::object_reference()),
    12
)]
fn repack_preserves_null_references(#[case] datatype: Datatype, #[case] element_size: usize) {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.h5");
    let destination = directory.path().join("destination.h5");
    let raw = vec![0; element_size * 2];
    let file = File::create(&source).unwrap();
    file.root()
        .create_dataset("refs", |dataset| {
            dataset.with_raw_data(datatype.clone(), raw.clone(), 2);
        })
        .unwrap();
    file.close().unwrap();
    hdf5_pure::repack(&source, &destination, &RepackOptions::default()).unwrap();
    let file = File::open(&destination).unwrap();
    let dataset = file.dataset("refs").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.read_raw().unwrap(), raw);
}

fn referenced_values(file: &File, path: &str) -> Vec<Vec<i32>> {
    file.dataset(path)
        .unwrap()
        .dereference()
        .unwrap()
        .into_iter()
        .map(|object| {
            let Object::Dataset(target) = object else {
                panic!("expected a dataset, got {object:?}");
            };
            target.read::<i32>().unwrap()
        })
        .collect()
}

const REGION_REFERENCE: ReferenceType =
    ReferenceType::new(NonZeroU32::new(12).unwrap(), ReferenceKind::DatasetRegion);
