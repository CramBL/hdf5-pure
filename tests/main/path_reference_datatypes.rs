use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure::{
    CompoundTypeBuilder, DatasetBuilder, Datatype, Error, File, FileBuilder, FormatError,
    ReferenceKind, ReferenceType,
};
use rstest::rstest;
use test_util_hdf5::global_heap_fixture;
use test_util_hdf5::session;

#[rstest]
#[case::region_references(&["target"; 3], &[2], Datatype::Reference(REGION_REFERENCE))]
#[case::wide_object_reference(&["target"; 2], &[1], Datatype::Reference(ReferenceType::new(const { NonZeroU32::new(16).unwrap() }, ReferenceKind::Object)))]
#[case::integer(&["target"], &[1], Datatype::u64())]
#[case::variable_length_string(&["target"; 2], &[1], global_heap_fixture::vlen_string())]
#[case::array_of_region_references(&["target"; 3], &[1], global_heap_fixture::array_of(Datatype::Reference(REGION_REFERENCE)))]
#[case::object_reference_after_integer(&["target"; 3], &[2], global_heap_fixture::with_integer(global_heap_fixture::object_reference()))]
#[case::object_reference_in_second_half(&["target"; 2], &[1], CompoundTypeBuilder::with_size(const { NonZeroU32::new(16).unwrap() }).field("a", 0, Datatype::u64()).field("b", 8, global_heap_fixture::object_reference()).build().unwrap().into())]
fn path_references_outside_the_object_references_of_the_datatype_are_rejected(
    #[case] paths: &[&str],
    #[case] shape: &[u64],
    #[case] datatype: Datatype,
    #[values(Writer::Editor, Writer::FileBuilder)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("references.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    builder.create_dataset("other").with_data::<i32>(&[3]);
    builder.write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();

    let error = writer
        .create_references(&path, |dataset| {
            #[expect(
                deprecated,
                reason = "verifies deprecated DatasetBuilder::with_dtype after path references"
            )]
            dataset
                .with_path_references(paths)
                .with_shape(shape)
                .with_dtype(datatype.clone());
        })
        .unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetReferenceTargetMismatch)
        ),
        "{error:?}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[test]
fn finish_to_rejects_path_references_with_a_region_datatype_before_output() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after path references"
    )]
    builder
        .create_dataset("refs")
        .with_path_references(&["target"; 3])
        .with_shape(&[2])
        .with_dtype(Datatype::Reference(REGION_REFERENCE));
    let mut sink = Vec::new();
    let error = builder.finish_to(&mut sink).unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetReferenceTargetMismatch)
        ),
        "{error:?}"
    );
    assert_eq!(sink, Vec::<u8>::new());
}

#[rstest]
#[case::same_datatype(&[2], global_heap_fixture::object_reference())]
#[case::two_dimensions(&[2, 1], global_heap_fixture::object_reference())]
#[case::array(&[1], global_heap_fixture::array_of(global_heap_fixture::object_reference()))]
#[case::compound(&[1], CompoundTypeBuilder::with_size(const { NonZeroU32::new(16).unwrap() }).field("a", 0, global_heap_fixture::object_reference()).field("b", 8, global_heap_fixture::object_reference()).build().unwrap().into())]
#[case::compound_in_descending_offset_order(&[1], CompoundTypeBuilder::with_size(const { NonZeroU32::new(16).unwrap() }).field("a", 8, global_heap_fixture::object_reference()).field("b", 0, global_heap_fixture::object_reference()).build().unwrap().into())]
fn path_references_at_the_object_references_of_the_datatype_are_written(
    #[case] shape: &[u64],
    #[case] datatype: Datatype,
    #[values(Writer::Editor, Writer::FileBuilder)] writer: Writer,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("references.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("target").with_data::<i32>(&[2]);
    builder.create_dataset("other").with_data::<i32>(&[3]);
    builder.write(&path).unwrap();

    writer
        .create_references(&path, |dataset| {
            #[expect(
                deprecated,
                reason = "verifies deprecated DatasetBuilder::with_dtype after path references"
            )]
            dataset
                .with_path_references(&["target", "other"])
                .with_shape(shape)
                .with_dtype(datatype.clone());
        })
        .unwrap();
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("refs").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.shape().unwrap(), shape);
    let addresses = file.dataset("addresses").unwrap().read_raw().unwrap();
    assert_eq!(dataset.read_raw().unwrap(), addresses);
}

#[test]
fn empty_path_references_with_a_region_datatype_are_written() {
    let mut builder = FileBuilder::new();
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype after path references"
    )]
    builder
        .create_dataset("refs")
        .with_path_references(&[])
        .with_dtype(Datatype::Reference(REGION_REFERENCE));
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let dataset = file.dataset("refs").unwrap();
    assert_eq!(
        dataset.datatype().unwrap(),
        Datatype::Reference(REGION_REFERENCE)
    );
    assert_eq!(dataset.shape().unwrap(), [0]);
}

#[derive(Clone, Copy, Debug)]
enum Writer {
    Editor,
    FileBuilder,
}

impl Writer {
    fn create_references(
        self,
        path: &Path,
        stage: impl FnOnce(&mut DatasetBuilder),
    ) -> Result<(), Error> {
        match self {
            Self::Editor => {
                let file = session::open_rw(path)?;
                file.root().create_dataset("refs", stage)?;
                file.root().create_dataset("addresses", |dataset| {
                    dataset.with_path_references(&["target", "other"]);
                })?;
                file.close()
            }
            Self::FileBuilder => {
                let mut builder = FileBuilder::new();
                builder.create_dataset("target").with_data::<i32>(&[2]);
                builder.create_dataset("other").with_data::<i32>(&[3]);
                stage(builder.create_dataset("refs"));
                builder
                    .create_dataset("addresses")
                    .with_path_references(&["target", "other"]);
                builder.write(path)
            }
        }
    }
}

const REGION_REFERENCE: ReferenceType = ReferenceType::new(
    const { NonZeroU32::new(12).unwrap() },
    ReferenceKind::DatasetRegion,
);
