use hdf5_pure::DatasetBuilder;
use hdf5_pure::Datatype;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::Layout;
use hdf5_pure::MaxExtent;
use hdf5_pure::ScaleOffset;
use rstest::rstest;

use super::support::{self, SchemaCreation};

#[rstest]
#[case::contiguous(&[3, 4], false, false, -7)]
#[case::chunked(&[3, 4], true, false, -7)]
#[case::extensible(&[3, 4], true, true, -7)]
#[case::empty(&[0, 4], true, true, -7)]
#[case::scalar(&[], false, false, -7)]
#[case::default_fill(&[3, 4], false, false, 0)]
fn schemas_read_as_fill_without_element_storage(
    #[case] shape: &[u64],
    #[case] chunked: bool,
    #[case] extensible: bool,
    #[case] fill: i32,
    #[values(false, true)] streaming: bool,
) {
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("schema")
        .with_unallocated_storage(hdf5_pure::make_i32_type(), shape);
    if fill != 0 {
        dataset.with_fill_value(fill);
    }
    if chunked {
        dataset.with_chunks(&[2, 2]).with_fletcher32();
    }
    if extensible {
        dataset.with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(4).unwrap()]);
    }
    let bytes = if streaming {
        let mut bytes = Vec::new();
        builder.finish_to(&mut bytes).unwrap();
        bytes
    } else {
        builder.finish().unwrap()
    };
    let file = File::from_bytes(bytes).unwrap();
    let dataset = file.dataset("schema").unwrap();
    assert_eq!(dataset.shape().unwrap(), shape);
    assert_eq!(dataset.datatype().unwrap(), hdf5_pure::make_i32_type());
    assert_eq!(
        dataset.read_i32().unwrap(),
        vec![fill; shape.iter().product::<u64>() as usize]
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

// One byte over `isize::MAX` fits in `usize` and exceeds Rust's maximum allocation.
#[rstest]
#[case::contiguous(false)]
#[case::chunked(true)]
fn reads_return_an_error_when_the_fill_buffer_allocation_fails(#[case] chunked: bool) {
    let len = (isize::MAX as u64 + 1) / 4;
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("schema")
        .with_unallocated_storage(hdf5_pure::make_i32_type(), &[len]);
    if chunked {
        dataset.with_chunks(&[1 << 20]);
    }
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    let err = file.dataset("schema").unwrap().read_raw().unwrap_err();
    let Error::Format(FormatError::AllocationFailed { values, .. }) = &err else {
        panic!("expected AllocationFailed, got {err:?}");
    };
    assert_eq!(*values, usize::try_from(len * 4).unwrap());
}

#[rstest]
#[case::before_data(true, &[1, 2, 3])]
#[case::after_data(false, &[1, 2, 3])]
#[case::before_empty_data(true, &[])]
#[case::after_empty_data(false, &[])]
fn unallocated_storage_rejects_element_payloads(#[case] schema_first: bool, #[case] data: &[i32]) {
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("schema");
    if schema_first {
        dataset.with_unallocated_storage(hdf5_pure::make_i32_type(), &[3]);
    }
    dataset.with_i32_data(data);
    if !schema_first {
        dataset.with_unallocated_storage(hdf5_pure::make_i32_type(), &[3]);
    }
    let error = builder.finish().unwrap_err();
    assert!(
        matches!(error, Error::Format(FormatError::ConflictingDatasetStorage)),
        "{error:?}"
    );
}

#[rstest]
#[case::missing_datatype(false, true, FormatError::DatasetMissingDatatype)]
#[case::missing_shape(true, false, FormatError::DatasetMissingShape)]
#[case::missing_data(true, true, FormatError::DatasetMissingData)]
fn ordinary_builders_require_data(
    #[case] datatype: bool,
    #[case] shape: bool,
    #[case] expected: FormatError,
) {
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("incomplete");
    if datatype {
        dataset.with_dtype(hdf5_pure::make_i32_type());
    }
    if shape {
        dataset.with_shape(&[3]);
    }
    let error = builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::element_count(hdf5_pure::make_u8_type(), &[u64::MAX - 1, 2], FormatError::DatasetSizeOverflow { size: u64::MAX - 1, dimension: 2 })]
#[case::byte_size(hdf5_pure::make_i32_type(), &[u64::MAX / 4 + 1], FormatError::DatasetSizeOverflow { size: 4, dimension: u64::MAX / 4 + 1 })]
#[case::rank(hdf5_pure::make_i32_type(), &[1; 33], FormatError::DatasetRankUnsupported { rank: 33, maximum: 32 })]
#[case::unlimited_dimension(hdf5_pure::make_u8_type(), &[u64::MAX], FormatError::DatasetDimensionUnlimited { dimension: 0 })]
#[case::empty_unlimited_dimension(hdf5_pure::make_u8_type(), &[0, u64::MAX], FormatError::DatasetDimensionUnlimited { dimension: 1 })]
fn schemas_reject_unrepresentable_shapes(
    #[case] datatype: Datatype,
    #[case] shape: &[u64],
    #[case] expected: FormatError,
) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("schema")
        .with_unallocated_storage(datatype, shape);
    let error = builder.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::fill_width(|dataset: &mut DatasetBuilder| { dataset.with_fill_value(1_u8); }, FormatError::FillValueSizeMismatch { expected: 4, actual: 1 })]
#[case::chunk_rank(|dataset: &mut DatasetBuilder| { dataset.with_chunks(&[2]); }, FormatError::InvalidChunkGeometry("chunk dimensions must have the same rank as the dataset shape"))]
#[case::wide_chunk(|dataset: &mut DatasetBuilder| { dataset.with_chunks(&[4_294_967_297, 1]); }, FormatError::InvalidChunkGeometry("chunk logical byte size exceeds the reader's single-chunk allocation limit"))]
#[case::large_chunk(|dataset: &mut DatasetBuilder| { dataset.with_dtype(hdf5_pure::make_u8_type()).with_chunks(&[65_536, 65_536]); }, FormatError::InvalidChunkGeometry("chunk logical byte size exceeds the reader's single-chunk allocation limit"))]
#[case::maximum_shape(|dataset: &mut DatasetBuilder| { dataset.with_maxshape(&[MaxExtent::fixed(2).unwrap(), MaxExtent::fixed(4).unwrap()]); }, FormatError::InvalidChunkGeometry("maxshape must be at least the current shape in every dimension"))]
fn schemas_reject_incompatible_settings(
    #[case] configure: fn(&mut DatasetBuilder),
    #[case] expected: FormatError,
    #[values(false, true)] streaming: bool,
) {
    let mut builder = FileBuilder::new();
    configure(
        builder
            .create_dataset("schema")
            .with_unallocated_storage(hdf5_pure::make_i32_type(), &[3, 4]),
    );
    let error = if streaming {
        builder.finish_to(&mut Vec::new()).unwrap_err()
    } else {
        builder.finish().unwrap_err()
    };
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::fill_width(|schema: &mut DatasetBuilder| { schema.with_fill_value(1_u8); }, FormatError::FillValueSizeMismatch { expected: 4, actual: 1 })]
#[case::chunk_rank(|schema: &mut DatasetBuilder| { schema.with_chunks(&[2]); }, FormatError::InvalidChunkGeometry("chunk dimensions must have the same rank as the dataset shape"))]
#[case::zero_chunk(|schema: &mut DatasetBuilder| { schema.with_chunks(&[0, 2]); }, FormatError::InvalidChunkGeometry("chunk dimensions must all be non-zero"))]
#[case::large_chunk(|schema: &mut DatasetBuilder| { schema.with_chunks(&[65_536, 65_536]); }, FormatError::InvalidChunkGeometry("chunk logical byte size exceeds the reader's single-chunk allocation limit"))]
#[case::maximum_shape(|schema: &mut DatasetBuilder| { schema.with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(3).unwrap()]); }, FormatError::InvalidChunkGeometry("maxshape must be at least the current shape in every dimension"))]
#[case::unlimited_dimensions(|schema: &mut DatasetBuilder| { schema.with_maxshape(&[MaxExtent::unlimited(), MaxExtent::unlimited()]); }, FormatError::InvalidChunkGeometry("at most one dimension of a maxshape may be unlimited; the chunk index for more than one is a version-2 B-tree, which this crate cannot write"))]
#[case::zero_width_type(|schema: &mut DatasetBuilder| { schema.with_dtype(Datatype::String { size: 0, padding: hdf5_pure::StringPadding::NullPad, charset: hdf5_pure::CharacterSet::Ascii }); }, FormatError::ZeroSizedDatatype { class: 3 })]
#[case::filter_type(|schema: &mut DatasetBuilder| { schema.with_dtype(Datatype::String { size: 4, padding: hdf5_pure::StringPadding::NullPad, charset: hdf5_pure::CharacterSet::Ascii }).with_scale_offset(ScaleOffset::Integer(0)); }, FormatError::FilterError("scale-offset requires an integer or floating-point scalar datatype with a definite (little/big endian) byte order".into()))]
fn empty_resizable_schemas_reject_incompatible_settings_before_allocation(
    #[case] configure: fn(&mut DatasetBuilder),
    #[case] expected: FormatError,
    #[values(
        SchemaCreation::Buffered,
        SchemaCreation::Streaming,
        SchemaCreation::Edit
    )]
    creation: SchemaCreation,
) {
    let configure_schema = |schema: &mut DatasetBuilder| {
        schema
            .with_unallocated_storage(hdf5_pure::make_i32_type(), &[0, 4])
            .with_chunks(&[2, 2])
            .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(4).unwrap()]);
        configure(schema);
    };
    let error = match creation {
        SchemaCreation::Edit => support::edit_schema(configure_schema).unwrap_err(),
        SchemaCreation::Buffered | SchemaCreation::Streaming => {
            let mut builder = FileBuilder::new();
            configure_schema(builder.create_dataset("schema"));
            if matches!(creation, SchemaCreation::Buffered) {
                builder.finish().unwrap_err()
            } else {
                builder.finish_to(&mut Vec::new()).unwrap_err()
            }
        }
    };
    let Error::Format(actual) = error else {
        panic!("expected {expected:?}, got {error:?}");
    };
    assert_eq!(actual, expected);
}

#[cfg(feature = "provenance")]
#[rstest]
#[case::contiguous(false)]
#[case::chunked(true)]
fn nonempty_schemas_require_element_data_for_provenance(#[case] chunked: bool) {
    let mut builder = FileBuilder::new();
    let schema = builder
        .create_dataset("schema")
        .with_unallocated_storage(hdf5_pure::make_i32_type(), &[3])
        .with_provenance("acquisition", "2026-10-21T00:00:00Z", None);
    if chunked {
        schema.with_chunks(&[2]);
    }
    let error = builder.finish().unwrap_err();
    assert!(
        matches!(
            error,
            Error::Format(FormatError::DatasetProvenanceRequiresData)
        ),
        "{error:?}"
    );
}

#[cfg(feature = "provenance")]
#[test]
fn empty_schemas_verify_their_provenance() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("schema")
        .with_unallocated_storage(hdf5_pure::make_i32_type(), &[0])
        .with_provenance("acquisition", "2026-10-21T00:00:00Z", None);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(
        file.dataset("schema").unwrap().verify_provenance().unwrap(),
        hdf5_pure::VerifyResult::Ok
    );
}
