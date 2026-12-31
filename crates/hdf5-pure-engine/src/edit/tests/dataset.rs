//! Dataset request errors, overwrite compatibility, and append behavior.

use core::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::ComplexType;
use hdf5_pure_core::CompoundMember;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::DatatypeMemberName;
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::FixedPointType;
use hdf5_pure_core::FloatingPointLayout;
use hdf5_pure_core::FloatingPointType;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::VariableLengthStringType;
use hdf5_pure_core::VariableLengthType;
#[cfg(feature = "zfp")]
use hdf5_pure_core::ZfpRate;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_data::__private::PaddingFill;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeInfoMessage;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::ChunkIndexLayout;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::ChunkedGeometry;
use hdf5_pure_format::__private::ChunkedLayoutFlags;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::DONT_FILTER_PARTIAL_BOUND_CHUNKS;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::DataLayout;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_format::__private::FILTER_PIPELINE_VERSION_TWO;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_metadata::__private::ObjectId;
use rstest::rstest;

use super::common;
use crate::LibVer;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::chunked_write;
use crate::edit;
use crate::edit::AppendBuilder;
use crate::edit::AppendTarget;
use crate::edit::WriteEngine;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::edit::dataset::{ChunkGeometry, ChunkedOverwrite};
use crate::error::{Error, FormatError};
use crate::file_lock::FileLocking;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::filter_pipeline::FILTER_DEFLATE;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::filter_pipeline::FilterDescription;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::filter_pipeline::FilterPipeline;
use crate::object_path::{ObjectPathBuf, PathComponent};
use crate::reader::{File, FileAccessProperties};
use crate::source::PhysicalBytes;
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use crate::test_data as filters;
use crate::type_builders;
use crate::type_builders::test_util::UnreadProvider;
use crate::type_builders::{
    DatasetBuilder, DatasetBuilderExt as _, GroupBuilderExt as _, VlStringElement,
};
use crate::writer::FileBuilder;

#[rstest]
#[case::native(false)]
#[case::array(true)]
fn native_complex_editing_applies_ceilings_to_attribute_metadata(
    #[case] array: bool,
    #[values(None, Some(LibVer::V18), Some(LibVer::V114))] ceiling: Option<LibVer>,
    #[values(false, true)] dense: bool,
) {
    let path = test_util::temp::temp_path("editing_attribute_ceiling.h5");
    FileBuilder::new().write(&path).unwrap();
    let original = std::fs::read(&path).unwrap();
    let properties = ceiling
        .map_or_else(FileAccessProperties::new, |ceiling| {
            FileAccessProperties::new().with_libver_bounds(LibVer::Earliest, ceiling)
        })
        .with_locking(FileLocking::Disabled);
    let file = File::open_rw_with_options(&path, properties).unwrap();
    let component = FloatingPointType::ieee754_binary32(DatatypeByteOrder::LittleEndian);
    let datatype = Datatype::Complex(ComplexType::new(component).unwrap());
    let datatype = if array {
        Datatype::Array(hdf5_pure_core::ArrayType::new(datatype, vec![1]).unwrap())
    } else {
        datatype
    };
    let mut message = type_builders::build_attr_message("complex", &AttrValue::I32(0)).unwrap();
    message.datatype = datatype.clone();
    message.raw_data = vec![0; 8];
    let dataset = file
        .root()
        .create_dataset("data", |builder| {
            builder.with_data::<i32>(&[1]);
            if dense {
                for index in 0..10 {
                    builder.set_attr(&format!("filler{index}"), AttrValue::I32(index));
                }
            }
            builder.set_attr_verbatim(message, None);
        })
        .unwrap();
    if let Some(ceiling) = ceiling {
        let error = file.commit().unwrap_err();
        let Error::Format(actual) = error else {
            panic!("expected format error, got {error:?}");
        };
        assert_eq!(
            actual,
            FormatError::LibverTooOldForContent {
                content: "a native complex datatype",
                needs: "v2.0",
                writing: ceiling.name(),
            }
        );
        assert_eq!(std::fs::read(&path).unwrap(), original);
    } else {
        file.commit().unwrap();
        assert_eq!(dataset.read::<i32>().unwrap(), [1]);
        let attributes = dataset.attr_datatypes().unwrap();
        assert_eq!(attributes["complex"], datatype);
        assert_eq!(attributes.len(), if dense { 11 } else { 1 });
        let image = std::fs::read(&path).unwrap();
        let file = File::from_bytes(image.clone()).unwrap();
        let address = hdf5_pure_metadata::__private::group::v2::resolve_path_any_from_bytes(
            PhysicalBytes::new(&image, file.address_map()),
            AccessMode::ReadOnly,
            file.superblock(),
            FormatWidths {
                offsets: file.superblock().offset_size(),
                lengths: file.superblock().length_size(),
            },
            &ObjectPathBuf::parse("data").unwrap().as_path(),
        )
        .unwrap();
        let header = hdf5_pure_metadata::__private::object_header::parse(
            &image,
            AccessMode::ReadOnly,
            usize::try_from(address).unwrap(),
            FormatWidths {
                offsets: file.superblock().offset_size(),
                lengths: file.superblock().length_size(),
            },
        )
        .unwrap();
        let (_, body) = header
            .message_bodies()
            .find(|(message, _)| message.msg_type == MessageType::ATTRIBUTE_INFO)
            .unwrap();
        let info = body
            .decode::<AttributeInfoMessage>(file.superblock().offset_size())
            .unwrap()
            .into_value();
        assert_eq!(info.fractal_heap_address().is_some(), dense);
    }
    drop(dataset);
    drop(file);
}

#[rstest]
#[case::unbounded(None)]
#[case::v18(Some(LibVer::V18))]
#[case::v114(Some(LibVer::V114))]
fn native_complex_editing_applies_ceilings_to_copied_group_attributes(
    #[case] ceiling: Option<LibVer>,
    #[values(false, true)] dense: bool,
    #[values(false, true)] foreign: bool,
) {
    let path = test_util::temp::temp_path("editing_copied_attribute_ceiling.h5");
    let datatype = Datatype::Array(
        hdf5_pure_core::ArrayType::new(
            Datatype::Complex(
                ComplexType::new(FloatingPointType::ieee754_binary32(
                    DatatypeByteOrder::LittleEndian,
                ))
                .unwrap(),
            ),
            vec![1],
        )
        .unwrap(),
    );
    let mut message = type_builders::build_attr_message("complex", &AttrValue::I32(0)).unwrap();
    message.datatype = datatype.clone();
    message.raw_data = vec![0; 8];
    let mut builder = FileBuilder::new();
    let mut group = builder.create_group("group");
    group.create_dataset("plain").with_data::<i32>(&[7]);
    if dense {
        for index in 0..10 {
            group.set_attr(&format!("filler{index}"), AttrValue::I32(index));
        }
    }
    group.set_attr_verbatim(message, None);
    builder.add_group(group.finish());
    let original = builder.finish().unwrap();
    std::fs::write(&path, &original).unwrap();
    let properties = ceiling.map_or_else(FileAccessProperties::new, |ceiling| {
        FileAccessProperties::new().with_libver_bounds(LibVer::Earliest, ceiling)
    });
    let file = File::open_rw_with_options(&path, properties).unwrap();
    if foreign {
        let source = File::from_bytes(original.clone()).unwrap();
        file.copy_from(&source, "group", "copied").unwrap();
        source.close().unwrap();
    } else {
        file.copy("group", "copied").unwrap();
    }
    if let Some(ceiling) = ceiling {
        let error = file.commit().unwrap_err();
        let Error::Format(actual) = error else {
            panic!("expected format error, got {error:?}");
        };
        assert_eq!(
            actual,
            FormatError::LibverTooOldForContent {
                content: "a native complex datatype",
                needs: "v2.0",
                writing: ceiling.name(),
            }
        );
    } else {
        file.commit().unwrap();
        let group = file.group("copied").unwrap();
        let attributes = group.attr_datatypes().unwrap();
        assert_eq!(attributes["complex"], datatype);
        assert_eq!(attributes.len(), if dense { 11 } else { 1 });
        assert_eq!(
            file.dataset("copied/plain").unwrap().read::<i32>().unwrap(),
            [7]
        );
        drop(group);
    }
    drop(file);
    if ceiling.is_some() {
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
}

#[rstest]
#[case::missing_datatype(false, |b: &mut DatasetBuilder| { b.with_shape(&[1]); }, FormatError::DatasetMissingDatatype)]
#[case::missing_shape(false, |b: &mut DatasetBuilder| { #[expect(deprecated, reason = "verifies deprecated DatasetBuilder::with_dtype without a shape")] b.with_dtype(Datatype::i32()); }, FormatError::DatasetMissingShape)]
#[case::missing_data(false, |b: &mut DatasetBuilder| { #[expect(deprecated, reason = "verifies deprecated DatasetBuilder::with_dtype without data")] b.with_dtype(Datatype::i32()).with_shape(&[1]); }, FormatError::DatasetMissingData)]
#[case::shape_payload(true, |b: &mut DatasetBuilder| { b.with_shape(&[2]); }, FormatError::LogicalShapeDataMismatch {
    expected: 8, actual: 4, element_size: NonZeroU32::new(4).unwrap().into(),
})]
#[case::zero_extent_payload(true, |b: &mut DatasetBuilder| { b.with_shape(&[0]); }, FormatError::LogicalShapeDataMismatch {
    expected: 0, actual: 4, element_size: NonZeroU32::new(4).unwrap().into(),
})]
#[case::fill_width(true, |b: &mut DatasetBuilder| { b.with_fill_value(1_u8); }, FormatError::FillValueSizeMismatch { expected: 4, actual: 1 })]
#[case::rank(true, |b: &mut DatasetBuilder| { b.with_shape(&[1; 33]); }, FormatError::DatasetRankUnsupported { rank: 33, maximum: 32 })]
#[case::unlimited_current(true, |b: &mut DatasetBuilder| { b.with_shape(&[u64::MAX]); }, FormatError::DatasetDimensionUnlimited { dimension: 0 })]
#[case::chunk_rank(true, |b: &mut DatasetBuilder| { b.with_chunks(&[1, 1]); }, FormatError::InvalidChunkGeometry("chunk dimensions must have the same rank as the dataset shape"))]
#[case::chunk_zero(true, |b: &mut DatasetBuilder| { b.with_chunks(&[0]); }, FormatError::InvalidChunkGeometry("chunk dimensions must all be non-zero"))]
#[case::scalar_chunks(true, |b: &mut DatasetBuilder| { b.with_shape(&[]).with_chunks(&[1]); }, FormatError::InvalidChunkGeometry("a scalar dataset cannot be chunked, filtered, or extensible"))]
#[case::maximum_rank(true, |b: &mut DatasetBuilder| { b.with_maxshape(&[MaxExtent::fixed(1).unwrap(), MaxExtent::fixed(1).unwrap()]); }, FormatError::InvalidChunkGeometry("maxshape must have the same rank as the dataset shape"))]
#[case::maximum_below_current(true, |b: &mut DatasetBuilder| { b.with_maxshape(&[MaxExtent::fixed(0).unwrap()]); }, FormatError::InvalidChunkGeometry("maxshape must be at least the current shape in every dimension"))]
#[case::byte_extent_overflow(true, |b: &mut DatasetBuilder| { b.with_shape(&[u64::MAX / 4 + 1]); }, FormatError::DatasetSizeOverflow { size: 4, dimension: u64::MAX / 4 + 1 })]
#[case::unallocated_payload(true, |b: &mut DatasetBuilder| { b.with_unallocated_storage(Datatype::i32(), &[1]); }, FormatError::ConflictingDatasetStorage)]
#[case::producer_schema(false, |b: &mut DatasetBuilder| {
    b.with_data_producer(
        Datatype::i32(),
        &[1],
        NonZeroU64::new(1).unwrap(),
        Box::new(UnreadProvider),
    )
    .unwrap()
    .with_shape(&[2]);
}, FormatError::DatasetProducerSchemaMismatch)]
#[case::empty_attribute(true, |b: &mut DatasetBuilder| { b.set_attr("", AttrValue::I32(1)); }, FormatError::InvalidAttributeName { name: String::new() })]
#[case::null_attribute(true, |b: &mut DatasetBuilder| { b.set_attr("a\0b", AttrValue::I32(1)); }, FormatError::InvalidAttributeName { name: "a\0b".into() })]
fn creation_backends_preserve_common_request_causes(
    #[case] seed_i32: bool,
    #[case] configure: fn(&mut DatasetBuilder),
    #[case] expected: FormatError,
) {
    let mut file = FileBuilder::new();
    let builder = file.create_dataset("values");
    if seed_i32 {
        builder.with_data::<i32>(&[1]);
    }
    configure(builder);
    let error = file.finish().unwrap_err();
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, expected);

    let mut builder = DatasetBuilder::new("values");
    if seed_i32 {
        builder.with_data::<i32>(&[1]);
    }
    configure(&mut builder);
    let result = edit::dataset::flatten_dataset(
        crate::file_writer::WIDTHS,
        builder,
        PathComponent::new("values").unwrap().into(),
    );
    let Err(Error::Format(error)) = result else {
        panic!("expected the same format error from in-place creation");
    };
    assert_eq!(error, expected);
}

#[rstest]
#[case::unsigned_byte(1, false, 0, 8, false, 0, 8, true)]
#[case::signed_byte(1, true, 0, 8, true, 0, 8, true)]
#[case::narrow_byte(1, false, 1, 7, false, 1, 7, true)]
#[case::two_bytes(2, false, 0, 16, false, 0, 16, false)]
#[case::four_bytes(4, false, 0, 32, false, 0, 32, false)]
#[case::signedness(1, false, 0, 8, true, 0, 8, false)]
#[case::offset(1, false, 0, 7, false, 1, 7, false)]
#[case::precision(1, false, 0, 8, false, 0, 7, false)]
fn overwrite_ignores_one_byte_order_and_requires_matching_layout(
    #[case] size: u32,
    #[case] disk_signed: bool,
    #[case] disk_offset: u16,
    #[case] disk_precision: u16,
    #[case] staged_signed: bool,
    #[case] staged_offset: u16,
    #[case] staged_precision: u16,
    #[case] compatible: bool,
) {
    let disk = Datatype::FixedPoint(
        FixedPointType::new(
            size,
            DatatypeByteOrder::BigEndian,
            disk_signed,
            disk_offset,
            disk_precision,
        )
        .unwrap(),
    );
    let staged = Datatype::FixedPoint(
        FixedPointType::new(
            size,
            DatatypeByteOrder::LittleEndian,
            staged_signed,
            staged_offset,
            staged_precision,
        )
        .unwrap(),
    );
    assert_ne!(disk, staged);
    assert_eq!(
        edit::dataset::overwrite_datatypes_match(&disk, &staged),
        compatible
    );
    assert_eq!(
        edit::dataset::overwrite_datatypes_match(&staged, &disk),
        compatible
    );
}

#[rstest]
#[case::array(array_type(big_endian_u8_type(), vec![2]), array_type(Datatype::u8(), vec![2]), true)]
#[case::array_shape(array_type(big_endian_u8_type(), vec![2]), array_type(Datatype::u8(), vec![1, 2]), false)]
#[case::compound(
    single_member_compound_type(big_endian_u8_type(), 1, "x", 0),
    single_member_compound_type(Datatype::u8(), 1, "x", 0),
    true
)]
#[case::compound_size(
    single_member_compound_type(big_endian_u8_type(), 2, "x", 0),
    single_member_compound_type(Datatype::u8(), 1, "x", 0),
    false
)]
#[case::compound_name(
    single_member_compound_type(big_endian_u8_type(), 1, "x", 0),
    single_member_compound_type(Datatype::u8(), 1, "y", 0),
    false
)]
#[case::compound_offset(
    single_member_compound_type(big_endian_u8_type(), 2, "x", 1),
    single_member_compound_type(Datatype::u8(), 2, "x", 0),
    false
)]
#[case::enum_base(
    single_member_enumeration_type(&big_endian_u8_type(), 1),
    single_member_enumeration_type(&Datatype::u8(), 1),
    true
)]
#[case::enum_value(
    single_member_enumeration_type(&big_endian_u8_type(), 1),
    single_member_enumeration_type(&Datatype::u8(), 2),
    false
)]
#[case::vlen_string(
    variable_length_string_type(
        big_endian_u8_type(),
        CharacterSet::Utf8,
        StringPadding::NullTerminate
    ),
    variable_length_string_type(Datatype::u8(), CharacterSet::Utf8, StringPadding::NullTerminate),
    true
)]
#[case::vlen_sequence(
    Datatype::VariableLength(VariableLengthType::sequence(big_endian_u8_type())),
    Datatype::VariableLength(VariableLengthType::sequence(Datatype::u8())),
    true
)]
#[case::vlen_kind(
    Datatype::VariableLength(VariableLengthType::sequence(big_endian_u8_type())),
    variable_length_string_type(Datatype::u8(), CharacterSet::Utf8, StringPadding::NullTerminate),
    false
)]
#[case::vlen_charset(
    variable_length_string_type(
        big_endian_u8_type(),
        CharacterSet::Ascii,
        StringPadding::NullTerminate
    ),
    variable_length_string_type(Datatype::u8(), CharacterSet::Utf8, StringPadding::NullTerminate),
    false
)]
#[case::vlen_padding(
    variable_length_string_type(big_endian_u8_type(), CharacterSet::Utf8, StringPadding::SpacePad),
    variable_length_string_type(Datatype::u8(), CharacterSet::Utf8, StringPadding::NullTerminate),
    false
)]
#[case::nested(array_type(single_member_compound_type(variable_length_string_type(big_endian_u8_type(), CharacterSet::Utf8, StringPadding::NullTerminate), 16, "x", 0), vec![2]), array_type(single_member_compound_type(variable_length_string_type(Datatype::u8(), CharacterSet::Utf8, StringPadding::NullTerminate), 16, "x", 0), vec![2]), true)]
fn overwrite_requires_matching_nested_fields_except_one_byte_order(
    #[case] disk: Datatype,
    #[case] staged: Datatype,
    #[case] compatible: bool,
) {
    assert_ne!(disk, staged);
    assert_eq!(
        edit::dataset::overwrite_datatypes_match(&disk, &staged),
        compatible
    );
    assert_eq!(
        edit::dataset::overwrite_datatypes_match(&staged, &disk),
        compatible
    );
}

#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
#[rstest]
#[case::rank_1_partial_tail(&[10], &[4], &[false, false, true])]
#[case::partial_along_both_axes(&[5, 5], &[2, 3], &[false, true, false, true, true, true])]
#[case::partial_along_the_inner_axis(&[4, 5], &[2, 3], &[false, true, false, true])]
#[case::partial_along_the_outer_axis(
    &[5, 6],
    &[2, 3],
    &[false, false, false, false, true, true],
)]
#[case::partial_along_the_first_and_last_of_three_axes(
    &[3, 4, 5],
    &[2, 4, 3],
    &[false, true, true, true],
)]
fn a_chunked_overwrite_stores_its_partial_edge_chunks_raw_under_the_layout_flag(
    #[case] shape: &[u64],
    #[case] chunk_dims: &[u64],
    #[case] partial: &[bool],
    #[values(false, true)] stored_raw: bool,
) {
    let element_size = crate::test_data::nonzero_usize(4);
    let pipeline = FilterPipeline::new(
        FILTER_PIPELINE_VERSION_TWO,
        vec![FilterDescription {
            filter_id: FILTER_DEFLATE,
            name: None,
            flags: 0,
            client_data: vec![6],
        }],
    )
    .unwrap();
    let padding = PaddingFill::Value(17_i32.to_le_bytes().to_vec());
    let values: Vec<u8> = (0..shape.iter().product::<u64>())
        .flat_map(|value| i32::try_from(value).unwrap().to_le_bytes())
        .collect();
    let logical = chunked_write::split_into_chunks(
        &values,
        shape,
        chunk_dims,
        element_size,
        padding.pattern(element_size),
    )
    .unwrap();
    let dt = Datatype::FixedPoint(
        FixedPointType::new(4, DatatypeByteOrder::LittleEndian, true, 0, 32).unwrap(),
    );
    let expected: Vec<(Vec<u8>, u32)> = logical
        .iter()
        .zip(partial)
        .map(|(logical, &partial)| {
            let bytes = if stored_raw && partial {
                logical.clone()
            } else {
                filters::compress_chunk(
                    logical,
                    &pipeline,
                    hdf5_pure_data::__private::chunk_context_from_datatype(
                        chunk_dims,
                        &dt,
                        OffsetWidth::Eight,
                    )
                    .unwrap(),
                )
                .unwrap()
            };
            (bytes, 0)
        })
        .collect();
    let flags = if stored_raw {
        ChunkedLayoutFlags::new(DONT_FILTER_PARTIAL_BOUND_CHUNKS)
    } else {
        ChunkedLayoutFlags::NONE
    };
    let dataspace = Dataspace::simple(shape.to_vec(), None).unwrap();
    let layout = DataLayout::Chunked {
        flags,
        chunk_dimensions: chunk_dims
            .iter()
            .copied()
            .chain([element_size.get() as u64])
            .collect(),
        index: ChunkIndexLayout::FixedArray { address: None },
    };
    let overwrite = ChunkedOverwrite {
        geometry: ChunkGeometry::new(
            &dataspace,
            ChunkedGeometry::new(&dt, &dataspace, &layout).unwrap(),
        ),
        flags,
        pipeline: Some(pipeline),
        padding,
        dt,
    };

    let chunks = overwrite.prepare_chunks(&values).unwrap();

    let stored: Vec<(Vec<u8>, u32)> = chunks
        .iter()
        .map(|chunk| (chunk.bytes().to_vec(), chunk.filter_mask()))
        .collect();
    assert_eq!(stored, expected);
}

#[rstest]
#[case::scalar(false, false)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::chunked_scalar(false, true)
)]
#[case::vlen(true, false)]
#[cfg_attr(
    any(feature = "deflate", feature = "fast-deflate"),
    case::chunked_vlen(true, true)
)]
fn overwrite_preserves_the_on_disk_one_byte_order(#[case] vlen: bool, #[case] chunked: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("byte_order.h5");
    let datatype = if vlen {
        variable_length_string_type(
            big_endian_u8_type(),
            CharacterSet::Utf8,
            StringPadding::NullTerminate,
        )
    } else {
        big_endian_u8_type()
    };
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("data");
    if vlen {
        dataset
            .with_vlen_string_elements(
                datatype.clone(),
                &[
                    VlStringElement::Bytes(b"before".to_vec()),
                    VlStringElement::Bytes(b"original".to_vec()),
                ],
            )
            .unwrap();
    } else {
        dataset.with_raw_data(datatype.clone(), vec![1, 2], 2);
    }
    if chunked {
        dataset.with_chunks(&[1]).with_deflate(DeflateLevel::Six);
    }
    builder.write(&path).unwrap();
    {
        let file = crate::reader::test_util::open_rw(&path).unwrap();
        file.dataset("data")
            .unwrap()
            .write_staged(|dataset| {
                if vlen {
                    dataset.with_vlen_strings(&["after", "replacement"]);
                } else {
                    dataset.with_data::<u8>(&[3, 4]);
                }
            })
            .unwrap();
        file.commit().unwrap();
    }
    let file = File::open(&path).unwrap();
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.datatype().unwrap(), datatype);
    if vlen {
        assert_eq!(dataset.read_string().unwrap(), ["after", "replacement"]);
    } else {
        assert_eq!(dataset.read::<u8>().unwrap(), [3, 4]);
    }
}

#[cfg(feature = "zfp")]
#[test]
fn append_onto_a_lossy_partial_tail_is_rejected() {
    use crate::reader::File as PureFile;
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let committed: Vec<f64> = vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5];
    let build = |path: &std::path::Path| {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<f64>(&committed)
            .with_shape(&[6])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4])
            .with_zfp(ZfpRate::try_from(8.0).unwrap());
        b.write(path).unwrap();
    };
    let p = dir.path().join("inplace.h5");
    build(&p);
    let before = std::fs::read(&p).unwrap();
    {
        let f = crate::reader::test_util::open_rw(&p).unwrap();
        let err = f
            .dataset("d")
            .unwrap()
            .append(&[99.0f64, 98.0, 97.0])
            .expect_err("a lossy pipeline must not have its trailing chunk re-encoded");
        assert!(
            matches!(
                &err,
                Error::AppendInPlaceUnsupported(
                    "this dataset's filter pipeline is lossy (ZFP, or float D-scale scale-offset), and its length is not a whole multiple of the chunk length: growing that trailing chunk would decode and re-encode values that are already committed, changing them\nHINT: append whole chunks from a chunk-aligned length instead"
                )
            ),
            "got: {err:?}"
        );
    }
    assert_eq!(
        std::fs::read(&p).unwrap(),
        before,
        "the refusal wrote bytes"
    );
    assert_eq!(
        PureFile::open(&p)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        committed
    );
    let p = dir.path().join("aligned.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<f64>(&committed[..4])
            .with_shape(&[4])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4])
            .with_zfp(ZfpRate::try_from(8.0).unwrap());
        b.write(&p).unwrap();
    }
    {
        let f = crate::reader::test_util::open_rw(&p).unwrap();
        f.dataset("d").unwrap().append(&[9.5f64, 8.5, 7.5]).unwrap();
    }
    {
        let file = PureFile::open(&p).unwrap();
        let dataset = file.dataset("d").unwrap();
        assert_eq!(dataset.shape().unwrap(), [7]);
        let values = dataset.read::<f64>().unwrap();
        assert_eq!(values.len(), 7);
        assert_eq!(values[..4], committed[..4], "an untouched chunk changed");
        assert!(
            values[4..]
                .iter()
                .zip([9.5, 8.5, 7.5])
                .all(|(actual, expected)| (actual - expected).abs() <= 1.5),
            "{values:?}"
        );
    }
    let p = dir.path().join("staged.h5");
    build(&p);
    let before = std::fs::read(&p).unwrap();
    {
        let f = crate::reader::test_util::open_rw(&p).unwrap();
        let err = f
            .dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<f64>(&[99.0, 98.0, 97.0]);
            })
            .expect_err("a staged append must not re-encode the committed tail either");
        assert!(
            matches!(
                &err,
                Error::AppendUnsupported(
                    "this dataset's filter pipeline is lossy (ZFP, or float D-scale scale-offset), and its length is not a whole multiple of the chunk length: growing that trailing chunk would decode and re-encode values that are already committed, changing them\nHINT: append whole chunks from a chunk-aligned length instead"
                )
            ),
            "got: {err:?}"
        );
        f.close().unwrap();
    }
    assert_eq!(
        std::fs::read(&p).unwrap(),
        before,
        "the refusal wrote bytes"
    );
    let p = dir.path().join("buffered.h5");
    build(&p);
    {
        let f = crate::reader::test_util::open_rw(&p).unwrap();
        let mut ds = f.dataset("d").unwrap();
        let err = ds
            .buffered_appender()
            .expect_err("its first write would re-encode the committed tail");
        assert!(
            matches!(
                &err,
                Error::AppendInPlaceUnsupported(
                    "this dataset's filter pipeline is lossy and its length is not a whole multiple of the chunk length, so a buffered appender's first write would have to re-encode already-committed values\nHINT: append whole chunks from a chunk-aligned length instead"
                )
            ),
            "got: {err:?}"
        );
    }
}

#[test]
fn a_lossy_scale_offset_mode_is_rejected_and_a_lossless_one_is_not() {
    use hdf5_pure_core::ScaleOffset;

    use crate::reader::File as PureFile;
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();

    let p = dir.path().join("dscale.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<f64>(&[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
            .with_shape(&[6])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4])
            .with_scale_offset(ScaleOffset::FloatDScale(1));
        b.write(&p).unwrap();
    }
    {
        let f = crate::reader::test_util::open_rw(&p).unwrap();
        let err = f
            .dataset("d")
            .unwrap()
            .append(&[99.0f64, 98.0, 97.0])
            .expect_err("float D-scale is lossy");
        assert!(
            matches!(
                &err,
                Error::AppendInPlaceUnsupported(
                    "this dataset's filter pipeline is lossy (ZFP, or float D-scale scale-offset), and its length is not a whole multiple of the chunk length: growing that trailing chunk would decode and re-encode values that are already committed, changing them\nHINT: append whole chunks from a chunk-aligned length instead"
                )
            ),
            "got: {err:?}"
        );
    }

    let p = dir.path().join("int.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&(0..6).collect::<Vec<_>>())
            .with_shape(&[6])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4])
            .with_scale_offset(ScaleOffset::Integer(0));
        b.write(&p).unwrap();
    }
    {
        let f = crate::reader::test_util::open_rw(&p).unwrap();
        let mut ds = f.dataset("d").unwrap();
        ds.append(&[6i32, 7, 8]).unwrap();
        ds.append(&[9i32]).unwrap();
    }
    assert_eq!(
        PureFile::open(&p)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        (0..10).collect::<Vec<_>>()
    );
}

#[test]
fn raw_appendable_recurses_into_aggregates() {
    let f64_with = |byte_order| {
        Datatype::FloatingPoint(
            FloatingPointType::from_layout(8, byte_order, FloatingPointLayout::IEEE754_BINARY64)
                .unwrap(),
        )
    };
    let le_f64 = f64_with(DatatypeByteOrder::LittleEndian);
    let be_f64 = f64_with(DatatypeByteOrder::BigEndian);
    assert!(edit::datatype_is_raw_appendable(&le_f64));
    assert!(!edit::datatype_is_raw_appendable(&be_f64));
    assert!(edit::datatype_is_raw_appendable(&big_endian_u8_type()));
    let be_member = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { NonZeroU32::new(8).unwrap() },
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"x"),
                0,
                be_f64.clone(),
            )],
        )
        .unwrap(),
    );
    assert!(!edit::datatype_is_raw_appendable(&be_member));
    let le_member = Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            const { NonZeroU32::new(8).unwrap() },
            vec![CompoundMember::new(
                DatatypeMemberName::from(c"x"),
                0,
                le_f64.clone(),
            )],
        )
        .unwrap(),
    );
    assert!(edit::datatype_is_raw_appendable(&le_member));
    assert!(!edit::datatype_is_raw_appendable(&Datatype::Array(
        hdf5_pure_core::ArrayType::new(be_f64.clone(), vec![4]).unwrap(),
    )));
    assert!(!edit::datatype_is_raw_appendable(
        &Datatype::VariableLength(VariableLengthType::sequence(le_f64.clone()))
    ));
    assert!(!edit::datatype_is_raw_appendable(&Datatype::Reference(
        hdf5_pure_core::ReferenceType::new(
            const { NonZeroU32::new(8).unwrap() },
            hdf5_pure_core::ReferenceKind::Object,
        ),
    )));
}

#[test]
fn add_vlen_string_dataset_with_null_elements_via_edit_session() {
    use crate::writer::FileBuilder;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen_null.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("seed").with_data::<i32>(&[0]);
    b.write(&path).unwrap();

    let datatype = type_builders::make_vlen_string_type(CharacterSet::Utf8);
    let elements = vec![
        VlStringElement::Bytes(b"alpha".to_vec()),
        VlStringElement::Null,
        VlStringElement::Bytes(b"gamma".to_vec()),
    ];

    {
        let mut s = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let mut b = DatasetBuilder::new("labels");
        b.with_vlen_string_elements(datatype, &elements).unwrap();
        s.stage_created_dataset(&ObjectPathBuf::parse("labels").unwrap(), b)
            .unwrap();
        s.commit().unwrap();
    }

    let file = File::open(&path).unwrap();
    let ds = file.dataset("labels").unwrap();
    assert_eq!(
        ds.read_string().unwrap(),
        vec!["alpha".to_owned(), String::new(), "gamma".to_owned()]
    );
}

#[test]
fn bounded_multi_batch_append_commits_every_batch() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("multibatch.h5");
    common::build_appendable(&p, 5, 512);
    let total = 700_000i32;
    {
        let mut engine = common::open_bounded_session(&p);
        let addr = common::dataset_addr(&engine);
        let mut b = AppendBuilder::new();
        b.append::<i32>(&(5..total).collect::<Vec<_>>());
        engine
            .append_inplace_gathered(
                AppendTarget::Header(ObjectId::new(PhysicalAddress::new(addr))),
                &b,
            )
            .unwrap();
    }
    let got = File::open(&p)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<i32>()
        .unwrap();
    assert_eq!(got.len(), total as usize);
    assert!(got.iter().enumerate().all(|(i, &v)| v == i as i32));
}

#[test]
fn only_a_bounded_session_batches_a_large_append() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("batching.h5");
    common::build_appendable(&p, 8, 4);

    let bounded_batch = {
        let mut engine = common::open_bounded_session(&p);
        engine
            .append_geometry(AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()))
            .unwrap()
            .full_batch_elems
    };
    let mirror_batch = {
        let mut engine = WriteEngine::open_with_locking(&p, FileLocking::Enabled).unwrap();
        engine
            .append_geometry(AppendTarget::Path(&ObjectPathBuf::parse("d").unwrap()))
            .unwrap()
            .full_batch_elems
    };

    assert_eq!(
        mirror_batch,
        u64::MAX,
        "a mirror session must take the whole append as one crash-atomic batch"
    );
    assert!(
        bounded_batch < u64::MAX,
        "a bounded session must cap a batch, got {bounded_batch}"
    );
    assert_eq!(
        bounded_batch % 4,
        0,
        "a batch must be a whole number of chunks"
    );
}

fn big_endian_u8_type() -> Datatype {
    Datatype::FixedPoint(FixedPointType::new(1, DatatypeByteOrder::BigEndian, false, 0, 8).unwrap())
}

fn array_type(base: Datatype, dimensions: Vec<u32>) -> Datatype {
    Datatype::Array(hdf5_pure_core::ArrayType::new(base, dimensions).unwrap())
}

fn single_member_compound_type(base: Datatype, size: u32, name: &str, offset: u64) -> Datatype {
    Datatype::Compound(
        hdf5_pure_core::CompoundType::new(
            NonZeroU32::new(size).unwrap(),
            vec![CompoundMember::new(
                DatatypeMemberName::new(name).unwrap(),
                offset,
                base,
            )],
        )
        .unwrap(),
    )
}

fn single_member_enumeration_type(base: &Datatype, value: u8) -> Datatype {
    let Datatype::FixedPoint(base) = base else {
        panic!("expected fixed-point base, got {base:?}");
    };
    hdf5_pure_core::EnumTypeBuilder::new(*base)
        .u8_value("x", value)
        .build()
        .unwrap()
        .into()
}

fn variable_length_string_type(
    base: Datatype,
    charset: CharacterSet,
    padding: StringPadding,
) -> Datatype {
    Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::with_base_type(padding, charset, base).unwrap(),
    ))
}

#[rstest]
#[case::encoded_chunks(true, "encoded chunk providers cannot be added in place yet")]
#[case::producer(false, "data producers cannot be added in place yet")]
fn in_place_creation_rejects_provider_sources(
    #[case] chunks: bool,
    #[case] expected: &str,
    #[values(false, true)] empty: bool,
) {
    let shape = [u64::from(!empty)];
    let mut builder = DatasetBuilder::new("provider");
    if chunks {
        builder.with_raw_chunks_lazy(
            Datatype::i32(),
            &shape,
            None,
            &[1],
            NonZeroUsize::new(4).unwrap(),
            ChunkedLayoutFlags::new(0),
            None,
            Vec::new(),
            Box::new(UnreadProvider),
        );
    } else {
        builder
            .with_data_producer(
                Datatype::i32(),
                &shape,
                NonZeroU64::new(1).unwrap(),
                Box::new(UnreadProvider),
            )
            .unwrap();
    }
    let result = edit::dataset::flatten_dataset(
        crate::file_writer::WIDTHS,
        builder,
        PathComponent::new("provider").unwrap().into(),
    );
    let Err(error) = result else {
        panic!("expected an unsupported provider source");
    };
    let Error::EditUnsupported(reason) = error else {
        panic!("expected an unsupported provider source, got {error:?}");
    };
    assert_eq!(reason, expected);
}

#[test]
fn in_place_creation_preserves_the_missing_data_cause() {
    let mut builder = DatasetBuilder::new("missing");
    #[expect(
        deprecated,
        reason = "verifies deprecated DatasetBuilder::with_dtype without data"
    )]
    builder.with_dtype(Datatype::i32()).with_shape(&[1]);
    let result = edit::dataset::flatten_dataset(
        crate::file_writer::WIDTHS,
        builder,
        PathComponent::new("missing").unwrap().into(),
    );
    let Err(error) = result else {
        panic!("expected a missing data error");
    };
    let Error::Format(error) = error else {
        panic!("expected a format error, got {error:?}");
    };
    assert_eq!(error, FormatError::DatasetMissingData);
}
