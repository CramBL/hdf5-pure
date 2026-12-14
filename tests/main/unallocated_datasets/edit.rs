use hdf5_pure::AttrValue;
use hdf5_pure::DatasetBuilder;
use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FillTime;
use hdf5_pure::FormatError;
use hdf5_pure::Layout;
use hdf5_pure::MaxExtent;
use rstest::rstest;

use super::support;

#[rstest]
#[case::contiguous(&[3, 4], false, false)]
#[case::chunked(&[3, 4], true, false)]
#[case::extensible(&[3, 4], true, true)]
#[case::empty(&[0, 4], true, true)]
#[case::scalar(&[], false, false)]
fn edited_schemas_read_fill_without_element_storage(
    #[case] shape: &[u64],
    #[case] chunked: bool,
    #[case] extensible: bool,
    #[values(None, Some(-7_i32))] fill: Option<i32>,
    #[values(FillTime::IfSet, FillTime::Never)] fill_time: FillTime,
) {
    let bytes = support::edit_schema(|schema| {
        schema
            .with_unallocated_storage(hdf5_pure::make_i32_type(), shape)
            .with_fill_time(fill_time)
            .set_attr("units", AttrValue::String("counts".into()));
        if let Some(fill) = fill {
            schema.with_fill_value(fill);
        }
        if chunked {
            schema.with_chunks(&[2, 2]).with_fletcher32();
        }
        if extensible {
            schema.with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(4).unwrap()]);
        }
    })
    .unwrap();
    let file = File::from_bytes(bytes).unwrap();
    let dataset = file.dataset("schema").unwrap();
    assert_eq!(dataset.shape().unwrap(), shape);
    assert_eq!(dataset.datatype().unwrap(), hdf5_pure::make_i32_type());
    let expected_fill = if fill_time == FillTime::Never {
        0
    } else {
        fill.unwrap_or(0)
    };
    assert_eq!(
        dataset.read_i32().unwrap(),
        vec![expected_fill; shape.iter().product::<u64>() as usize]
    );
    assert_eq!(
        dataset.attrs().unwrap()["units"],
        AttrValue::String("counts".into())
    );
    if chunked {
        assert_eq!(dataset.chunks().unwrap().len(), 0);
    } else {
        assert_eq!(
            dataset.layout().unwrap(),
            Layout::Contiguous {
                address: None,
                size: shape.iter().product::<u64>() * 4,
            }
        );
    }
}

#[rstest]
#[case::rank(&[1; 33], FormatError::DatasetRankUnsupported { rank: 33, maximum: 32 })]
#[case::unlimited(&[u64::MAX], FormatError::DatasetDimensionUnlimited { dimension: 0 })]
#[case::empty_unlimited(&[0, u64::MAX], FormatError::DatasetDimensionUnlimited { dimension: 1 })]
#[case::overflow(&[u64::MAX / 4 + 1], FormatError::DatasetSizeOverflow { size: 4, dimension: u64::MAX / 4 + 1 })]
fn edited_schemas_reject_unrepresentable_shapes(
    #[case] shape: &[u64],
    #[case] expected: FormatError,
) {
    let error = support::edit_schema(|schema| {
        schema.with_unallocated_storage(hdf5_pure::make_i32_type(), shape);
    })
    .unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::fill_width(|schema: &mut DatasetBuilder| { schema.with_fill_value(1_u8); }, Error::Format(FormatError::FillValueSizeMismatch { expected: 4, actual: 1 }))]
#[case::chunk_rank(|schema: &mut DatasetBuilder| { schema.with_chunks(&[2]); }, Error::Format(FormatError::InvalidChunkGeometry("chunk dimensions must have the same rank as the dataset shape")))]
#[case::zero_chunk(|schema: &mut DatasetBuilder| { schema.with_chunks(&[0, 2]); }, Error::Format(FormatError::InvalidChunkGeometry("chunk dimensions must all be non-zero")))]
#[case::wide_chunk(|schema: &mut DatasetBuilder| { schema.with_chunks(&[4_294_967_297, 1]); }, Error::Format(FormatError::InvalidChunkGeometry("chunk logical byte size exceeds the reader's single-chunk allocation limit")))]
#[case::large_chunk(|schema: &mut DatasetBuilder| { schema.with_dtype(hdf5_pure::make_u8_type()).with_chunks(&[65_536, 65_536]); }, Error::Format(FormatError::InvalidChunkGeometry("chunk logical byte size exceeds the reader's single-chunk allocation limit")))]
#[case::maximum_shape(|schema: &mut DatasetBuilder| { schema.with_maxshape(&[MaxExtent::fixed(2).unwrap(), MaxExtent::fixed(4).unwrap()]); }, Error::Format(FormatError::InvalidChunkGeometry("maxshape must be at least the current shape in every dimension")))]
#[case::scalar_chunk(|schema: &mut DatasetBuilder| { schema.with_shape(&[]).with_chunks(&[]); }, Error::Format(FormatError::InvalidChunkGeometry("a scalar dataset cannot be chunked, filtered, or extensible")))]
#[case::zero_width_type(|schema: &mut DatasetBuilder| { schema.with_dtype(Datatype::String { size: 0, padding: hdf5_pure::StringPadding::NullPad, charset: hdf5_pure::CharacterSet::Ascii }); }, Error::Format(FormatError::ZeroSizedDatatype { class: 3 }))]
#[case::filter_type(|schema: &mut DatasetBuilder| { schema.with_dtype(Datatype::String { size: 4, padding: hdf5_pure::StringPadding::NullPad, charset: hdf5_pure::CharacterSet::Ascii }).with_scale_offset(hdf5_pure::ScaleOffset::Integer(0)); }, Error::Format(FormatError::FilterError("scale-offset requires an integer or floating-point scalar datatype with a definite (little/big endian) byte order".into())))]
#[case::payload(|schema: &mut DatasetBuilder| { schema.with_i32_data(&[1, 2, 3]); }, Error::Format(FormatError::ConflictingDatasetStorage))]
#[case::empty_payload(|schema: &mut DatasetBuilder| { schema.with_i32_data(&[]); }, Error::Format(FormatError::ConflictingDatasetStorage))]
fn edited_schemas_reject_incompatible_settings(
    #[case] configure: fn(&mut DatasetBuilder),
    #[case] expected: Error,
) {
    let error = support::edit_schema(|schema| {
        schema.with_unallocated_storage(hdf5_pure::make_i32_type(), &[3, 4]);
        configure(schema);
    })
    .unwrap_err();
    match (error, expected) {
        (Error::Format(actual), Error::Format(expected)) => assert_eq!(actual, expected),
        (Error::EditUnsupported(actual), Error::EditUnsupported(expected)) => {
            assert_eq!(actual, expected);
        }
        (actual, expected) => panic!("expected {expected:?}, got {actual:?}"),
    }
}

#[rstest]
#[case::before_commit(false)]
#[case::after_commit(true)]
fn edited_logging_schema_can_be_appended(#[case] commit_before_append: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("schema.h5");
    FileBuilder::new().write(&path).unwrap();
    {
        let file = File::open_rw(&path).unwrap();
        let mut dataset = file
            .root()
            .create_dataset("temperature", |schema| {
                schema
                    .with_unallocated_storage(hdf5_pure::make_f64_type(), &[0])
                    .with_chunks(&[512])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
        if commit_before_append {
            file.commit().unwrap();
        }
        dataset
            .append_staged(|append| {
                append.append_f64(&[18.5, 19.0]);
            })
            .unwrap();
        file.commit().unwrap();
    }
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("temperature").unwrap();
    assert_eq!(dataset.shape().unwrap(), [2]);
    assert_eq!(dataset.read_f64().unwrap(), [18.5, 19.0]);
}

#[rstest]
#[case::contiguous(false)]
#[case::chunked(true)]
fn appending_to_a_staged_schema_preserves_fill(#[case] chunked: bool) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("schema.h5");
    FileBuilder::new().write(&path).unwrap();
    {
        let file = File::open_rw(&path).unwrap();
        let mut dataset = file
            .root()
            .create_dataset("schema", |schema| {
                schema
                    .with_unallocated_storage(hdf5_pure::make_i32_type(), &[3])
                    .with_fill_value(-7_i32);
                if chunked {
                    schema.with_chunks(&[2]);
                }
            })
            .unwrap();
        dataset
            .append_staged(|append| {
                append.append_i32(&[8, 9]);
            })
            .unwrap();
        file.commit().unwrap();
    }
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("schema")
            .unwrap()
            .read_i32()
            .unwrap(),
        [-7, -7, -7, 8, 9]
    );
}

#[test]
fn unallocated_storage_cannot_replace_dataset_values() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("schema.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("schema").with_i32_data(&[1, 2, 3]);
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let error = file
        .dataset("schema")
        .unwrap()
        .write_staged(|schema| {
            schema.with_unallocated_storage(hdf5_pure::make_i32_type(), &[3]);
        })
        .unwrap_err();
    assert!(
        matches!(
            error,
            Error::EditUnsupported("write_dataset requires element data, not unallocated storage")
        ),
        "{error:?}"
    );
    assert!(!file.has_staged_edits());
    file.commit().unwrap();
    assert_eq!(
        file.dataset("schema").unwrap().read_i32().unwrap(),
        [1, 2, 3]
    );
}

#[cfg(feature = "provenance")]
#[test]
fn edited_nonempty_schemas_require_element_data_for_provenance() {
    let error = support::edit_schema(|schema| {
        schema
            .with_unallocated_storage(hdf5_pure::make_i32_type(), &[3])
            .with_provenance("acquisition", "2026-10-21T00:00:00Z", None);
    })
    .unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetProvenanceRequiresData)
        ),
        "{error:?}"
    );
}
