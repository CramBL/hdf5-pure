use hdf5_pure_core::Datatype;
use hdf5_pure_core::SuperblockVersion;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ObjectHeaderVersion;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::object_header;
use hdf5_pure_metadata::__private::superblock;
use rstest::rstest;

use super::super::*;
use super::support;
use crate::object_path::ObjectPath;

#[rstest]
#[case::inline(DatatypeLocation::Inline)]
#[case::committed(DatatypeLocation::Committed(RelativeAddress::new(0x1234)))]
fn dataset_header_matches_independent_bytes(#[case] location: DatatypeLocation) {
    let datatype = Datatype::u8();
    let dataspace = support::test_dataset_space();
    let actual = support::test_dataset_header(&datatype, &location, &dataspace);
    assert_eq!(actual, support::expected_dataset_header(&location));
}

#[test]
fn empty_file_root_group_only() {
    let fw = FileWriter::new();
    let bytes = fw.finish().unwrap();
    let (sb, oh) = support::parse_file(&bytes);
    assert_eq!(sb.version(), SuperblockVersion::Three);
    assert_eq!(oh.version, ObjectHeaderVersion::Two);
}

#[test]
fn file_with_dataset_attrs() {
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("data")
        .with_data::<f64>(&[1.0, 2.0])
        .set_attr("scale", AttrValue::F64(0.5));
    let bytes = fw.finish().unwrap();
    assert_eq!(support::read_dataset_f64(&bytes, "data"), vec![1.0, 2.0]);
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("data").unwrap(),
    )
    .unwrap();
    let hdr = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let attrs = support::extract_attributes(&hdr, WIDTHS).unwrap();
    assert_eq!(attrs.len(), 1);
    assert_eq!(attrs[0].name, "scale");
}

#[test]
fn file_with_group_and_dataset() {
    let mut fw = FileWriter::new();
    let mut gb = GroupBuilder::new("grp");
    gb.create_dataset("vals").with_data::<f64>(&[10.0, 20.0]);
    fw.root_mut().add_group(gb.finish());
    let bytes = fw.finish().unwrap();
    assert_eq!(
        support::read_dataset_f64(&bytes, "grp/vals"),
        vec![10.0, 20.0]
    );
}

#[test]
fn root_group_carries_no_timestamps() {
    let fw = FileWriter::new();
    let bytes = fw.finish().unwrap();
    let (_, oh) = support::parse_file(&bytes);
    assert_eq!(oh.flags & 0x20, 0, "times-stored flag must be clear");
    assert!(oh.modification_time.is_none());
    assert!(oh.access_time.is_none());
    assert!(oh.change_time.is_none());
    assert!(oh.birth_time.is_none());
}

#[test]
fn sub_group_carries_no_timestamps() {
    let mut fw = FileWriter::new();
    let mut gb = GroupBuilder::new("grp");
    gb.create_dataset("vals").with_data::<f64>(&[1.0]);
    fw.root_mut().add_group(gb.finish());
    let bytes = fw.finish().unwrap();
    let sb = superblock::read(bytes.as_slice()).unwrap().superblock;
    let addr = group_v2::resolve_path_any_from_bytes(
        PhysicalBytes::new(&bytes, AddressMap::from_effective_base(sb.base_address())),
        AccessMode::ReadOnly,
        &sb,
        WIDTHS,
        &ObjectPath::parse("grp").unwrap(),
    )
    .unwrap();
    let hdr = object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    assert_eq!(hdr.flags & 0x20, 0, "times-stored flag must be clear");
    assert!(hdr.modification_time.is_none());
}

#[test]
fn file_with_root_attr() {
    let mut fw = FileWriter::new();
    fw.root_mut().set_attr("version", AttrValue::I64(42));
    let bytes = fw.finish().unwrap();
    let (_sb, oh) = support::parse_file(&bytes);
    let attrs = support::extract_attributes(&oh, WIDTHS).unwrap();
    assert_eq!(attrs[0].name, "version");
}
