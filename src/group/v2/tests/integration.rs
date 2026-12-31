use ::test_util;
#[cfg(feature = "std")]
use hdf5_pure_core::__private::SuperblockExt as _;
use hdf5_pure_data::__private as data_read;
use hdf5_pure_data::__private::{FillPattern, RawReadSpec};
use hdf5_pure_engine::__private::data_read as engine_data_read;
use hdf5_pure_format::__private::DataspaceFormatExt as _;
use hdf5_pure_format::__private::read;

use super::super::*;
#[cfg(feature = "std")]
use crate::File;
#[cfg(feature = "std")]
use crate::FileBuilder;
#[cfg(feature = "std")]
use crate::PhysicalAddress;
use crate::SuperblockVersion;
#[cfg(feature = "std")]
use crate::UserblockSize;
use crate::access_mode::AccessMode;
use crate::address::AddressMap;
#[cfg(feature = "std")]
use crate::address::{BaseAddress, ImageFormat};
#[cfg(feature = "std")]
use crate::convert::Narrow as _;
use crate::data_layout::DataLayout;
use crate::dataspace::Dataspace;
use crate::datatype::Datatype;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::object_header::ObjectHeader;
use crate::object_path::ObjectPath;
use crate::source;
use crate::source::PhysicalBytes;
#[cfg(feature = "std")]
use crate::source::PhysicalView;
use crate::superblock::Superblock;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

fn test_widths(superblock: &Superblock) -> FormatWidths {
    FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    }
}

#[cfg(feature = "std")]
#[rstest::rstest]
#[case::buffered(false)]
#[case::source(true)]
fn path_navigation_uses_the_opened_image_context(#[case] source_backed: bool) {
    let mut builder = FileBuilder::new();
    builder.with_userblock(UserblockSize::MIN);
    let mut group = builder.create_group("group");
    group.create_dataset("data").with_data::<i32>(&[1, 2, 3]);
    builder.add_group(group.finish());
    let bytes = builder.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let mut superblock = file.superblock().clone();
    let addresses = AddressMap::from_effective_base(superblock.base_address());
    superblock.set_base_address(BaseAddress::new(2048));
    let path = ObjectPath::parse("group/data").unwrap();

    let object_at = if source_backed {
        resolve_path_any(
            PhysicalView::with_format(
                &bytes[..],
                ImageFormat::new(test_widths(&superblock), addresses),
            ),
            AccessMode::ReadOnly,
            &superblock,
            &path,
        )
    } else {
        resolve_path_any_from_bytes(
            PhysicalBytes::new(&bytes, addresses),
            AccessMode::ReadOnly,
            &superblock,
            test_widths(&superblock),
            &path,
        )
    }
    .unwrap();

    let header = crate::object_header::parse_with_base(
        &bytes,
        AccessMode::ReadOnly,
        object_at.to_usize().unwrap(),
        FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        },
        addresses.effective_base(),
    )
    .unwrap();
    let (datatype, dataspace, layout) = extract_dataset(&bytes, &header, test_widths(&superblock));
    let raw = read_raw_data(
        PhysicalBytes::new(&bytes, addresses)
            .stored()
            .unwrap()
            .metadata_frame()
            .bytes(),
        &layout,
        &dataspace,
        &datatype,
    )
    .unwrap();
    assert_eq!(data_read::read_as_i32(&raw, &datatype).unwrap(), [1, 2, 3]);
}

fn extract_dataset(
    _file_data: &[u8],
    hdr: &ObjectHeader,
    widths: FormatWidths,
) -> (Datatype, Dataspace, DataLayout) {
    let dt_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATATYPE)
        .unwrap()
        .data;
    let ds_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATASPACE)
        .unwrap()
        .data;
    let dl_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATA_LAYOUT)
        .unwrap()
        .data;
    let dt = read::Datatype::from_record(dt_data)
        .unwrap()
        .into_datatype();
    let ds = Dataspace::from_record(ds_data, widths.lengths).unwrap();
    let dl = DataLayout::decode_prefix(dl_data, widths)
        .unwrap()
        .into_value()
        .into_layout();
    (dt, ds, dl)
}

#[test]
fn integration_v2_groups_temperature() {
    let bytes = test_util::modern::v2_groups();
    let file_data = bytes.as_slice();
    let sb = crate::superblock::read(file_data).unwrap().superblock;
    assert!(matches!(
        sb.version(),
        SuperblockVersion::Two | SuperblockVersion::Three
    ));

    let addr = resolve_path_any_from_bytes(
        PhysicalBytes::new(
            file_data,
            AddressMap::from_effective_base(sb.base_address()),
        ),
        AccessMode::ReadOnly,
        &sb,
        test_widths(&sb),
        &ObjectPath::parse("sensors/temperature").unwrap(),
    )
    .unwrap();
    let hdr = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (dt, ds, dl) = extract_dataset(
        file_data,
        &hdr,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    );
    let raw = read_raw_data(file_data, &dl, &ds, &dt).unwrap();
    let values = data_read::read_as_f64(&raw, &dt).unwrap();
    assert_eq!(values, vec![22.5, 23.1, 21.8]);
}

#[test]
fn integration_v2_groups_humidity() {
    let bytes = test_util::modern::v2_groups();
    let file_data = bytes.as_slice();
    let sb = crate::superblock::read(file_data).unwrap().superblock;

    let addr = resolve_path_any_from_bytes(
        PhysicalBytes::new(
            file_data,
            AddressMap::from_effective_base(sb.base_address()),
        ),
        AccessMode::ReadOnly,
        &sb,
        test_widths(&sb),
        &ObjectPath::parse("sensors/humidity").unwrap(),
    )
    .unwrap();
    let hdr = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (dt, ds, dl) = extract_dataset(
        file_data,
        &hdr,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    );
    let raw = read_raw_data(file_data, &dl, &ds, &dt).unwrap();
    let values = data_read::read_as_i32(&raw, &dt).unwrap();
    assert_eq!(values, vec![45, 50, 55]);
}

#[test]
fn integration_v2_many_links() {
    let bytes = test_util::modern::v2_many_links();
    let file_data = bytes.as_slice();
    let sb = crate::superblock::read(file_data).unwrap().superblock;

    let addr = resolve_path_any_from_bytes(
        PhysicalBytes::new(
            file_data,
            AddressMap::from_effective_base(sb.base_address()),
        ),
        AccessMode::ReadOnly,
        &sb,
        test_widths(&sb),
        &ObjectPath::parse("dataset_015").unwrap(),
    )
    .unwrap();
    let hdr = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (dt, ds, dl) = extract_dataset(
        file_data,
        &hdr,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    );
    let raw = read_raw_data(file_data, &dl, &ds, &dt).unwrap();
    let values = data_read::read_as_f64(&raw, &dt).unwrap();
    assert_eq!(values, vec![15.0]);
}

#[test]
fn integration_resolve_path_any_v1() {
    let bytes = test_util::legacy::two_groups();
    let file_data = bytes.as_slice();
    let sb = crate::superblock::read(file_data).unwrap().superblock;

    let addr = resolve_path_any_from_bytes(
        PhysicalBytes::new(
            file_data,
            AddressMap::from_effective_base(sb.base_address()),
        ),
        AccessMode::ReadOnly,
        &sb,
        test_widths(&sb),
        &ObjectPath::parse("group1/values").unwrap(),
    )
    .unwrap();
    let hdr = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (dt, ds, dl) = extract_dataset(
        file_data,
        &hdr,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    );
    let raw = read_raw_data(file_data, &dl, &ds, &dt).unwrap();
    let values = data_read::read_as_i32(&raw, &dt).unwrap();
    assert_eq!(values, vec![10, 20, 30]);
}

#[test]
fn integration_resolve_path_any_v2() {
    let bytes = test_util::modern::v2_groups();
    let file_data = bytes.as_slice();
    let sb = crate::superblock::read(file_data).unwrap().superblock;

    let addr = resolve_path_any_from_bytes(
        PhysicalBytes::new(
            file_data,
            AddressMap::from_effective_base(sb.base_address()),
        ),
        AccessMode::ReadOnly,
        &sb,
        test_widths(&sb),
        &ObjectPath::parse("sensors/temperature").unwrap(),
    )
    .unwrap();
    let hdr = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        addr as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (dt, ds, dl) = extract_dataset(
        file_data,
        &hdr,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    );
    let raw = read_raw_data(file_data, &dl, &ds, &dt).unwrap();
    let values = data_read::read_as_f64(&raw, &dt).unwrap();
    assert_eq!(values, vec![22.5, 23.1, 21.8]);
}

// A nonzero userblock base makes adding the undefined stored address overflow.
#[cfg(feature = "std")]
#[test]
fn a_link_target_that_overflows_the_base_address_is_refused() {
    const UB: u64 = 512;
    const TARGET: u64 = u64::MAX - 1;

    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::try_from(UB).unwrap());
    b.create_dataset("d")
        .with_data::<i32>(&[1, 2, 3])
        .with_shape(&[3]);
    let mut bytes = b.finish().unwrap();

    let root_oh = bytes
        .windows(4)
        .position(|w| w == b"OHDR")
        .expect("a latest-format file has a version 2 root object header");
    let link = bytes
        .windows(2)
        .position(|w| w == [1, b'd'])
        .expect("the root header holds a one-character link name");
    let target = link + 2;
    let stored = u64::from_le_bytes(bytes[target..target + 8].try_into().unwrap());
    assert_eq!(
        stored + UB,
        bytes
            .windows(4)
            .enumerate()
            .filter(|(_, w)| *w == b"OHDR")
            .nth(1)
            .expect("the dataset has an object header too")
            .0 as u64,
        "the bytes after the link name must be the dataset's stored address"
    );

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub.h5");
    std::fs::write(&path, &bytes).unwrap();
    for read in [
        File::from_bytes(bytes.clone()).unwrap(),
        File::open(&path).unwrap(),
    ] {
        assert_eq!(read.dataset("d").unwrap().read::<i32>().unwrap(), [1, 2, 3]);
    }

    let chunk = hdf5_pure_engine::__private::edit::object_header::read_oh_chunks(
        &source::BytesSource::new(&bytes[..]),
        PhysicalAddress::new(root_oh as u64),
        AddressMap::from_effective_base(BaseAddress::new(0)),
        TEST_WIDTHS,
    )
    .expect("the root header is readable")[0]
        .span;
    let chunk_at = chunk.start().get();
    let end = chunk.end().get().to_usize().unwrap() - 4;
    bytes[target..target + 8].copy_from_slice(&TARGET.to_le_bytes());
    let repaired = crate::checksum::jenkins_lookup3(&bytes[chunk_at.to_usize().unwrap()..end]);
    bytes[end..end + 4].copy_from_slice(&repaired.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();

    for (backend, file) in [
        ("buffered", File::from_bytes(bytes).unwrap()),
        ("streaming", File::open(&path).unwrap()),
    ] {
        let err = file.dataset("d").unwrap_err();
        assert!(
            matches!(
                err,
                crate::Error::Format(FormatError::OffsetOverflow {
                    offset: TARGET,
                    length: UB,
                })
            ),
            "{backend}: expected the base-address addition to be refused, got {err:?}"
        );
    }
}

fn read_raw_data(
    file_data: &[u8],
    layout: &DataLayout,
    dataspace: &Dataspace,
    datatype: &Datatype,
) -> Result<Vec<u8>, FormatError> {
    engine_data_read::read_raw_data_full(
        source::zero_base_bytes(file_data),
        &RawReadSpec::parse(layout, dataspace, datatype, None, FillPattern::ZERO)?,
        TEST_WIDTHS,
    )
}

const TEST_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
