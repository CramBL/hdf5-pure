#![cfg(feature = "__libhdf5-1.10")]

use hdf5_pure::File;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BorrowedBody;
use hdf5_pure_format::__private::DataspaceRecord;
use hdf5_pure_format::__private::FormatWidths;
use libhdf5::Extents;
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::Sizeof;
use libhdf5::plist::file_create::SizeofInfo;
use rstest::rstest;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype::leaf;
use test_util::image::Image;
use test_util::link_info;
use test_util::link_info::{CreationIndex, Width};
use test_util::link_message::HardLink;
use test_util::object_header::v2::Header as ObjectHeader;
use test_util::object_header::{Message, MessageType as RecordMessageType};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util_hdf5::__private::c_object;

#[rstest]
#[case::two_version_one_scalar(LengthWidth::Two, Sizeof::Bytes2, Shape::Scalar, false)]
#[case::two_version_two_bounded(LengthWidth::Two, Sizeof::Bytes2, Shape::Bounded, true)]
#[case::four_version_one_bounded(LengthWidth::Four, Sizeof::Bytes4, Shape::Bounded, false)]
#[case::four_version_two_fixed(LengthWidth::Four, Sizeof::Bytes4, Shape::Fixed, true)]
#[case::eight_version_one_fixed(LengthWidth::Eight, Sizeof::Bytes8, Shape::Fixed, false)]
#[case::eight_version_two_scalar(LengthWidth::Eight, Sizeof::Bytes8, Shape::Scalar, true)]
fn dataspace_dimension_arrays_preserve_native_values_and_ranges(
    #[case] width: LengthWidth,
    #[case] size: Sizeof,
    #[case] shape: Shape,
    #[case] latest: bool,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dimensions.h5");
    let file = libhdf5::File::with_options()
        .with_fapl(|properties| {
            if latest {
                properties.libver_bounds(LibraryVersion::latest(), LibraryVersion::latest())
            } else {
                properties.libver_bounds(LibraryVersion::Earliest, LibraryVersion::V18)
            }
        })
        .with_fcpl(|properties| {
            properties.sizes(SizeofInfo {
                sizeof_addr: Sizeof::Bytes8,
                sizeof_size: size,
            })
        })
        .create(&path)
        .unwrap();
    let builder = file.new_dataset::<u8>().shape(shape.extents());
    let builder = if matches!(shape, Shape::Bounded) {
        builder.chunk([3, 5])
    } else {
        builder
    };
    let dataset = builder.create("values").unwrap();
    drop(builder);
    let dimensions: Vec<_> = dataset
        .shape()
        .into_iter()
        .map(|dimension| u64::try_from(dimension).unwrap())
        .collect();
    let maxima: Vec<_> = dataset
        .space()
        .unwrap()
        .maxdims()
        .into_iter()
        .map(|maximum| MaxExtent::fixed(u64::try_from(maximum.unwrap()).unwrap()).unwrap())
        .collect();
    let address = c_object::header_address(&file, "values");
    drop(dataset);
    file.close().unwrap();

    let image = std::fs::read(&path).unwrap();
    let pure = File::from_bytes(image.clone()).unwrap();
    assert_eq!(pure.superblock().length_size(), width);
    let header = hdf5_pure_metadata::__private::object_header::parse_with_base(
        &image,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        FormatWidths {
            offsets: OffsetWidth::Eight,
            lengths: width,
        },
        pure.superblock().base_address(),
    )
    .unwrap();
    let (_, record_body) = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::DATASPACE)
        .unwrap();
    let body = record_body.bytes();
    assert_eq!(body[0], if latest { 2 } else { 1 });
    let header_size = if latest {
        dataspace::V2_HEADER_LEN
    } else {
        dataspace::V1_HEADER_LEN
    };
    let expected_range = header_size..header_size + dimensions.len() * usize::from(width.get());
    let record = DataspaceRecord::decode(record_body, width).unwrap();
    assert_eq!(record.dimension_fields(), expected_range);
    assert_eq!(
        record.into_shape(),
        Dataspace::new(
            match shape {
                Shape::Scalar => DataspaceType::Scalar,
                Shape::Fixed | Shape::Bounded => DataspaceType::Simple,
            },
            dimensions,
            (body[2] & dataspace::Flags::MAX_DIMS.0 != 0).then_some(maxima)
        )
        .unwrap()
    );
    drop(pure);
    directory.close().unwrap();
}

#[test]
fn libhdf5_reads_rewritten_version_one_dataspace_with_permutation_indices() {
    let flags = dataspace::Flags(dataspace::Flags::MAX_DIMS.0 | dataspace::Flags::PERMUTATION.0);
    let mut source = dataspace::v1(2, flags, &[3, 5], Some(&[7, 9]));
    source.extend_from_slice(&1u64.to_le_bytes());
    source.extend_from_slice(&0u64.to_le_bytes());
    let record =
        DataspaceRecord::decode(BorrowedBody::exact_object(&source), LengthWidth::Eight).unwrap();
    let rewritten = record.with_first_dimension(6).unwrap();

    let mut expected = dataspace::v1(2, flags, &[6, 5], Some(&[7, 9]));
    expected.extend_from_slice(&1u64.to_le_bytes());
    expected.extend_from_slice(&0u64.to_le_bytes());
    assert_eq!(rewritten, expected);

    let datatype = leaf::unsigned_byte(leaf::Version::One);
    let payload = [0x5a; 30];
    let superblock = Superblock::new(Widths::EIGHT);
    let mut image = Image::starting_with(&superblock.build());
    let dataset = image.append(
        &ObjectHeader::new()
            .messages([
                Message::new(RecordMessageType::DATASPACE, &rewritten),
                Message::new(RecordMessageType::DATATYPE, &datatype),
                Message::new(
                    RecordMessageType::DATA_LAYOUT,
                    &data_layout::compact(&payload),
                ),
            ])
            .build(),
    );
    let link_info = link_info::Body::new(Width::Eight, None, None, None, CreationIndex::Absent)
        .unwrap()
        .build();
    let root = image.append(
        &ObjectHeader::new()
            .messages([
                Message::new(RecordMessageType::LINK_INFO, &link_info),
                Message::new(
                    RecordMessageType::LINK,
                    &HardLink::new("values", dataset as u64).build(Widths::EIGHT),
                ),
            ])
            .build(),
    );
    image.place(
        0,
        &superblock
            .root_header_address(root as u64)
            .eof_address(image.as_bytes().len() as u64)
            .build(),
    );
    let bytes = image.build();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("permuted.h5");
    std::fs::write(&path, bytes).unwrap();
    let file = libhdf5::File::open(&path).unwrap();
    let dataset = file.dataset("values").unwrap();
    let dimensions: Vec<_> = dataset
        .shape()
        .into_iter()
        .map(|dimension| u64::try_from(dimension).unwrap())
        .collect();
    assert_eq!(dimensions, [6, 5]);
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Bounded,
    Fixed,
    Scalar,
}

impl Shape {
    fn extents(self) -> Extents {
        match self {
            Self::Bounded => [(3, Some(7)), (5, Some(9))].into(),
            Self::Fixed => [3, 5].into(),
            Self::Scalar => ().into(),
        }
    }
}
