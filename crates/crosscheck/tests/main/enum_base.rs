#![cfg(feature = "__libhdf5-1.10")]
//! libhdf5 must agree about an enumeration this crate wrote over
//! a base type other than `i32`/`u8` (issue #208).
//!
//! `EnumTypeBuilder::new` constructs enumerations over any `FixedPointType`,
//! and the writer encodes the base type and each member's raw bytes. These
//! tests check that libhdf5 recovers the same base width, signedness, and
//! member values through `H5Tget_super`, `H5Tget_member_value`, and `H5Dread`.
//!
//! Safe `hdf5-metno` calls serialize through its internal lock, and direct
//! `libhdf5_sys` calls run inside `libhdf5::sync::sync`.

use hdf5_pure::{DatatypeByteOrder, EnumTypeBuilder, FileBuilder, FixedPointType};
use libhdf5::globals;
use libhdf5::types::TypeDescriptor;
use libhdf5_sys::{h5d, h5p, h5s, h5t};

/// Read the enumeration descriptor the C library recovers for dataset `name`.
fn c_enum_descriptor(path: &std::path::Path, name: &str) -> libhdf5::types::EnumType {
    let file = libhdf5::File::open(path).expect("libhdf5 should open the file");
    let ds = file.dataset(name).expect("dataset should exist");
    let descriptor = ds.dtype().unwrap().to_descriptor().unwrap();
    let TypeDescriptor::Enum(e) = descriptor else {
        panic!("the C library read a non-enumeration datatype: {descriptor:?}");
    };
    e
}

#[test]
#[cfg(target_endian = "little")]
fn c_library_agrees_on_an_unsigned_16_bit_enum() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u16_enum.h5");

    let dt = EnumTypeBuilder::new(FixedPointType::u16())
        .u16_value("low", 1)
        .u16_value("high", 40_000)
        .build()
        .unwrap()
        .into();

    let mut b = FileBuilder::new();
    let mut raw = Vec::new();
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&40_000u16.to_le_bytes());
    b.create_dataset("e")
        .with_raw_data(dt, raw, 2)
        .with_shape(&[2]);
    b.write(&path).unwrap();

    let e = c_enum_descriptor(&path, "e");
    assert_eq!(e.size, libhdf5::types::IntSize::U2, "H5Tget_super width");
    assert!(!e.signed, "an unsigned base must not read back as signed");
    let members: Vec<(String, u64)> = e
        .members
        .iter()
        .map(|m| (m.name.clone(), m.value))
        .collect();
    assert_eq!(
        members,
        vec![("low".to_owned(), 1u64), ("high".to_owned(), 40_000u64)],
        "H5Tget_member_value should recover both members verbatim"
    );
}

#[test]
#[cfg(target_endian = "little")]
fn c_library_agrees_on_a_signed_16_bit_enum() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("i16_enum.h5");

    let dt = EnumTypeBuilder::new(FixedPointType::i16())
        .i16_value("neg", -2)
        .i16_value("pos", 7)
        .build()
        .unwrap()
        .into();

    let mut b = FileBuilder::new();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(-2i16).to_le_bytes());
    raw.extend_from_slice(&7i16.to_le_bytes());
    b.create_dataset("e")
        .with_raw_data(dt, raw, 2)
        .with_shape(&[2]);
    b.write(&path).unwrap();

    let e = c_enum_descriptor(&path, "e");
    assert_eq!(e.size, libhdf5::types::IntSize::U2);
    assert!(e.signed, "a signed base must read back as signed");
    // `EnumMember::value` is a `u64` holding the raw bit pattern, so a signed
    // member must be reinterpreted at the base type's width to compare.
    let values: Vec<i16> = e.members.iter().map(|m| m.value as u16 as i16).collect();
    assert_eq!(
        values,
        vec![-2, 7],
        "a negative member value must survive the round trip"
    );
}

#[test]
fn c_library_agrees_on_a_64_bit_enum_built_from_raw_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u64_enum.h5");

    let dt = EnumTypeBuilder::new(FixedPointType::u64())
        .raw_value("max", &u64::MAX.to_le_bytes())
        .raw_value("zero", &0u64.to_le_bytes())
        .build()
        .unwrap()
        .into();

    let mut b = FileBuilder::new();
    let mut raw = Vec::new();
    raw.extend_from_slice(&u64::MAX.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    b.create_dataset("e")
        .with_raw_data(dt, raw, 2)
        .with_shape(&[2]);
    b.write(&path).unwrap();

    let e = c_enum_descriptor(&path, "e");
    assert_eq!(e.size, libhdf5::types::IntSize::U8);
    assert!(!e.signed);
    assert_eq!(
        e.members.iter().map(|m| m.name.clone()).collect::<Vec<_>>(),
        vec!["max".to_owned(), "zero".to_owned()]
    );
    // `u64::MAX` is read back through the descriptor's unsigned accessor.
    assert_eq!(e.members[0].value, u64::MAX);
    assert_eq!(e.members[1].value, 0);
}

#[test]
fn c_library_agrees_on_u64_max_enum_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u64_max_enum.h5");

    let enumeration = EnumTypeBuilder::new(FixedPointType::u64())
        .u64_value("max", u64::MAX)
        .u64_value("zero", 0)
        .build()
        .unwrap();

    let mut raw = Vec::new();
    raw.extend_from_slice(enumeration.members()[0].value());
    raw.extend_from_slice(enumeration.members()[1].value());

    let mut b = FileBuilder::new();
    b.create_dataset("e")
        .with_raw_data(enumeration.into(), raw, 2)
        .with_shape(&[2]);
    b.write(&path).unwrap();

    let e = c_enum_descriptor(&path, "e");
    assert_eq!(e.size, libhdf5::types::IntSize::U8);
    assert!(!e.signed);
    assert_eq!(e.members[0].name, "max");
    assert_eq!(e.members[0].value, u64::MAX);
    assert_eq!(e.members[1].name, "zero");
    assert_eq!(e.members[1].value, 0);

    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        file.dataset("e").unwrap().read_raw::<u64>().unwrap(),
        vec![u64::MAX, 0]
    );
}

fn c_enum_member_bytes(
    path: &std::path::Path,
    name: &str,
    count: u32,
    width: usize,
) -> Vec<Vec<u8>> {
    let file = libhdf5::File::open(path).expect("libhdf5 should open the file");
    let ds = file.dataset(name).expect("dataset should exist");
    let dtype = ds.dtype().unwrap();
    assert_eq!(dtype.size(), width);
    libhdf5::sync::sync(|| {
        let mut out = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut buf = vec![0u8; width];
            // SAFETY: The library lock is held, `dtype.id()` is a live enum datatype, and `buf`
            // has `width` bytes matching the enum's element size.
            let status =
                unsafe { h5t::H5Tget_member_value(dtype.id(), index, buf.as_mut_ptr().cast()) };
            assert!(status >= 0, "H5Tget_member_value failed for member {index}");
            out.push(buf);
        }
        out
    })
}

#[test]
fn c_library_agrees_on_three_byte_big_endian_offset_enum() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("be_3byte_offset_enum.h5");

    let base = FixedPointType::new(3, DatatypeByteOrder::BigEndian, false, 2, 20).unwrap();
    let enumeration = EnumTypeBuilder::new(base)
        .u32_value("one", 1)
        .u32_value("max", (1 << 20) - 1)
        .build()
        .unwrap();

    let mut raw = Vec::new();
    raw.extend_from_slice(enumeration.members()[0].value());
    raw.extend_from_slice(enumeration.members()[1].value());

    let mut b = FileBuilder::new();
    b.create_dataset("e")
        .with_raw_data(enumeration.into(), raw, 2)
        .with_shape(&[2]);
    b.write(&path).unwrap();

    assert_eq!(
        c_enum_member_bytes(&path, "e", 2, 3),
        vec![vec![0, 0, 4], vec![0x3F, 0xFF, 0xFC]]
    );

    let file = libhdf5::File::open(&path).unwrap();
    let ds = file.dataset("e").unwrap();
    let mut values = [0u32; 2];
    let status = libhdf5::sync::sync(|| {
        // SAFETY: The library lock is held, `ds.id()` is a live 2-element dataset, and `values`
        // holds two native `u32` elements.
        unsafe {
            h5d::H5Dread(
                ds.id(),
                *globals::H5T_NATIVE_UINT32,
                h5s::H5S_ALL,
                h5s::H5S_ALL,
                h5p::H5P_DEFAULT,
                values.as_mut_ptr().cast(),
            )
        }
    });
    assert!(status >= 0, "H5Dread failed");
    assert_eq!(values, [1, (1 << 20) - 1]);
}

#[test]
fn c_library_agrees_on_sub_byte_precision_enum() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sub_byte_enum.h5");

    let base = FixedPointType::new(1, DatatypeByteOrder::LittleEndian, false, 4, 4).unwrap();
    let enumeration = EnumTypeBuilder::new(base)
        .u8_value("zero", 0)
        .u8_value("five", 5)
        .u8_value("fifteen", 15)
        .build()
        .unwrap();

    let mut raw = Vec::new();
    for member in enumeration.members() {
        raw.extend_from_slice(member.value());
    }

    let mut b = FileBuilder::new();
    b.create_dataset("e")
        .with_raw_data(enumeration.into(), raw, 3)
        .with_shape(&[3]);
    b.write(&path).unwrap();

    assert_eq!(
        c_enum_member_bytes(&path, "e", 3, 1),
        vec![vec![0x00], vec![0x50], vec![0xF0]]
    );

    let file = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        file.dataset("e").unwrap().read_raw::<u8>().unwrap(),
        vec![0, 5, 15]
    );
}
