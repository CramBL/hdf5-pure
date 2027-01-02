#![cfg(feature = "libhdf5")]

use alloc::collections::BTreeMap;
use alloc::ffi::CString;
use core::num::NonZeroU32;

use hdf5_pure::{
    AttrValue, Attribute, CompoundMember, CompoundType, CreationOrder, Dataspace, DataspaceType,
    Datatype, DatatypeByteOrder, DatatypeMemberName, Error, File, FixedPointType,
    FloatingPointType, MantissaNormalization, MaxExtent, OpaqueType,
};
use hdf5_pure_format::__private as format_private;
use libhdf5::Datatype as CDatatype;
use libhdf5::Extents;
use libhdf5::Location;
use libhdf5::datatype::{
    ByteOrder, CompoundMember as NativeCompoundMember, FloatLayout, Normalization,
};
use libhdf5::plist::group_create::AttrCreationOrder;
use libhdf5_sys::h5a;
use libhdf5_sys::h5t;
use rstest::rstest;
use test_util::attribute::Attribute as RawAttribute;
use test_util::btree::v1 as btree_v1;
use test_util::dataspace as raw_dataspace;
use test_util::image::Image;
use test_util::local_heap::Segment;
use test_util::object_header::v1 as oh_v1;
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v0 as sb_v0;
use test_util::widths::Widths;
use test_util_hdf5::native::file;
use test_util_hdf5::reader::ReadBackend;

#[rstest]
fn libhdf5_multidimensional_attributes_preserve_shape_and_values(
    #[values(
        ReadBackend::Buffered,
        ReadBackend::Bytes,
        ReadBackend::Source,
        ReadBackend::Streaming
    )]
    backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multidim_attrs.h5");
    {
        let native = file::libhdf5_create_v18(&path);
        let group = native.create_group("g").unwrap();
        let ds = native.new_dataset::<i32>().shape([1]).create("d").unwrap();
        ds.write_raw(&[1]).unwrap();

        let mat_values = [10i32, 20, 30, 40];
        let cube_values: Vec<f64> = (1..=12).map(f64::from).collect();
        for target in [&*group, &*ds] {
            target
                .new_attr::<i32>()
                .shape([2, 2])
                .create("matrix_2x2")
                .unwrap()
                .write_raw(&mat_values)
                .unwrap();
            target
                .new_attr::<f64>()
                .shape([2, 3, 2])
                .create("cube_2x3x2")
                .unwrap()
                .write_raw(&cube_values)
                .unwrap();
        }
        drop(ds);
        drop(group);
        native.close().unwrap();
    }

    let file = backend.open(&path).unwrap();
    let matrix = open_attr(&file, dataset, "matrix_2x2").unwrap().unwrap();
    assert_eq!(
        matrix.dataspace(),
        &Dataspace::simple(
            vec![2, 2],
            Some(vec![
                MaxExtent::fixed(2).unwrap(),
                MaxExtent::fixed(2).unwrap(),
            ]),
        )
        .unwrap()
    );
    assert_eq!(matrix.datatype(), &native_i32_datatype());
    assert_eq!(
        matrix.value().unwrap(),
        AttrValue::I32Array(vec![10, 20, 30, 40])
    );

    let cube = open_attr(&file, dataset, "cube_2x3x2").unwrap().unwrap();
    assert_eq!(
        cube.dataspace(),
        &Dataspace::simple(
            vec![2, 3, 2],
            Some(vec![
                MaxExtent::fixed(2).unwrap(),
                MaxExtent::fixed(3).unwrap(),
                MaxExtent::fixed(2).unwrap(),
            ]),
        )
        .unwrap()
    );
    assert_eq!(cube.datatype(), &native_f64_datatype());
    assert_eq!(
        cube.value().unwrap(),
        AttrValue::F64Array((1..=12).map(f64::from).collect())
    );
    assert!(open_attr(&file, dataset, "absent").unwrap().is_none());

    drop(matrix);
    drop(cube);
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::earliest(true)]
#[case::v18(false)]
fn libhdf5_null_dataspace_attributes_read_through_attrs_and_attr(
    #[case] earliest: bool,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("null_attrs.h5");
    {
        let native = if earliest {
            file::libhdf5_create_earliest(&path)
        } else {
            file::libhdf5_create_v18(&path)
        };
        let group = native.create_group("g").unwrap();
        let ds = native.new_dataset::<i32>().shape([1]).create("d").unwrap();
        ds.write_raw(&[1]).unwrap();
        for target in [&*group, &*ds] {
            target
                .new_attr::<u32>()
                .shape(Extents::Null)
                .create("empty_u32")
                .unwrap();
            target
                .new_attr::<i32>()
                .shape(())
                .create("count")
                .unwrap()
                .write_scalar(&7)
                .unwrap();
        }
        drop(ds);
        drop(group);
        native.close().unwrap();
    }

    let file = File::open(&path).unwrap();
    let map = if dataset {
        test_util_hdf5::attr::attrs_map(file.dataset("d").unwrap().attrs().unwrap())
    } else {
        test_util_hdf5::attr::attrs_map(file.group("g").unwrap().attrs().unwrap())
    };
    assert_eq!(
        map,
        BTreeMap::from([
            ("count".into(), AttrValue::I32(7)),
            ("empty_u32".into(), AttrValue::U32Array(Vec::new())),
        ])
    );

    let attr = open_attr(&file, dataset, "empty_u32").unwrap().unwrap();
    assert_eq!(attr.dataspace().space_type(), DataspaceType::Null);
    assert_eq!(attr.datatype(), &native_u32_datatype());
    assert_eq!(attr.value().unwrap(), AttrValue::U32Array(Vec::new()));

    drop(attr);
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn libhdf5_and_pure_both_read_version_one_padded_inline_null_dataspace_attribute() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1_padded_null_attr.h5");
    let u32_bytes = format_private::serialize_datatype(&Datatype::u32()).unwrap();
    let mut padded_null_ds = raw_dataspace::VersionTwo::null().build();
    padded_null_ds.resize(8, 0);
    let mut attr_body = RawAttribute::new("null_v1", &u32_bytes, &padded_null_ds, &[]).build();
    attr_body.resize(
        attr_body.len().next_multiple_of(oh_v1::MESSAGE_ALIGNMENT),
        0,
    );

    let mut image = Image::starting_with(&[0; 96]);
    let mut segment = Segment::of_names(0, &[""]);
    segment
        .bytes
        .resize(segment.bytes.len().next_multiple_of(8), 0);
    segment.at = image.append_aligned(&segment.bytes, 8) as u64;
    let heap = image.append_aligned(&segment.header(Widths::EIGHT), 8) as u64;
    let mut tree =
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0], &[], Widths::EIGHT);
    tree.resize(544, 0);
    let tree = image.append_aligned(&tree, 8) as u64;
    let mut table = tree.to_le_bytes().to_vec();
    table.extend_from_slice(&heap.to_le_bytes());
    let root = image.append_aligned(
        &oh_v1::Header::new()
            .message(Message::new(MessageType::SYMBOL_TABLE, &table))
            .message(Message::new(MessageType::ATTRIBUTE, &attr_body))
            .build(),
        8,
    ) as u64;
    let eof = image.as_bytes().len() as u64;
    image.place(
        0,
        &sb_v0::Superblock::new(Widths::EIGHT)
            .root_group(0, root)
            .eof_address(eof)
            .build(),
    );
    std::fs::write(&path, image.build()).unwrap();

    let native = file::libhdf5_open(&path);
    let native_attr = native.attr("null_v1").unwrap();
    assert_eq!(
        native_attr.space().unwrap().extents().unwrap(),
        Extents::Null
    );
    assert_eq!(native_attr.dtype().unwrap().size(), 4);
    drop(native_attr);
    native.close().unwrap();

    let pure = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(pure.root().attrs().unwrap()),
        BTreeMap::from([("null_v1".into(), AttrValue::U32Array(Vec::new()))])
    );
    assert_eq!(
        test_util_hdf5::attr::attr_datatypes_map(pure.root().attrs().unwrap()),
        BTreeMap::from([("null_v1".into(), Datatype::u32())])
    );
    let attr = pure.root().attr("null_v1").unwrap().unwrap();
    assert_eq!(attr.dataspace().space_type(), DataspaceType::Null);
    assert_eq!(attr.datatype(), &Datatype::u32());
    assert_eq!(attr.value().unwrap(), AttrValue::U32Array(Vec::new()));
    drop(attr);
    pure.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
fn libhdf5_dense_and_committed_attributes_open_individually(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense_attr_access.h5");
    {
        let native = file::libhdf5_create_v18(&path);
        let committed_type = CDatatype::from_type::<i32>().unwrap();
        native
            .commit_datatype("shared_i32", &committed_type)
            .unwrap();

        let group = native
            .create_group_builder()
            .with_gcpl(|properties| properties.attr_phase_change(0, 0))
            .create("g")
            .unwrap();
        let ds = native
            .new_dataset::<i32>()
            .with_dcpl(|properties| properties.attr_phase_change(0, 0))
            .shape([1])
            .create("d")
            .unwrap();
        ds.write_raw(&[1]).unwrap();

        for target in [&*group, &*ds] {
            for index in 0..10i32 {
                target
                    .new_attr::<i32>()
                    .shape(())
                    .create(format!("item_{index:02}").as_str())
                    .unwrap()
                    .write_scalar(&index)
                    .unwrap();
            }
            target
                .new_attr::<i32>()
                .shape([2, 2])
                .create("grid")
                .unwrap()
                .write_raw(&[1, 2, 3, 4])
                .unwrap();
            let committed_attr = target
                .new_attr_builder()
                .empty_as(&committed_type)
                .shape(())
                .create("committed")
                .unwrap();
            committed_attr.write_scalar(&77i32).unwrap();
        }
        drop(ds);
        drop(group);
        drop(committed_type);
        native.close().unwrap();
    }

    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.windows(4).any(|window| window == b"FRHP"));
    let file = backend.open_image(bytes).unwrap();

    for index in 0..10i32 {
        let name = format!("item_{index:02}");
        let attr = open_attr(&file, dataset, &name).unwrap().unwrap();
        assert_eq!(attr.dataspace(), &Dataspace::scalar());
        assert_eq!(attr.value().unwrap(), AttrValue::I32(index));
    }
    let grid = open_attr(&file, dataset, "grid").unwrap().unwrap();
    assert_eq!(
        grid.dataspace(),
        &Dataspace::simple(
            vec![2, 2],
            Some(vec![
                MaxExtent::fixed(2).unwrap(),
                MaxExtent::fixed(2).unwrap(),
            ]),
        )
        .unwrap()
    );
    assert_eq!(grid.value().unwrap(), AttrValue::I32Array(vec![1, 2, 3, 4]));

    let committed = open_attr(&file, dataset, "committed").unwrap().unwrap();
    assert_eq!(committed.dataspace(), &Dataspace::scalar());
    assert_eq!(committed.datatype(), &native_i32_datatype());
    assert_eq!(committed.value().unwrap(), AttrValue::I32(77));
    assert!(open_attr(&file, dataset, "missing").unwrap().is_none());

    drop(grid);
    drop(committed);
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
fn libhdf5_unsupported_float_compound_and_opaque_attributes_are_omitted_and_inspectable(
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unsupported_attrs.h5");
    let float_specs = [
        FloatSpec {
            name: "f16",
            size: 2,
            bit_precision: 16,
            sign_location: 15,
            exponent_location: 10,
            exponent_size: 5,
            mantissa_location: 0,
            mantissa_size: 10,
            exponent_bias: 15,
        },
        FloatSpec {
            name: "bf16",
            size: 2,
            bit_precision: 16,
            sign_location: 15,
            exponent_location: 7,
            exponent_size: 8,
            mantissa_location: 0,
            mantissa_size: 7,
            exponent_bias: 127,
        },
        FloatSpec {
            name: "f8_e4m3",
            size: 1,
            bit_precision: 8,
            sign_location: 7,
            exponent_location: 3,
            exponent_size: 4,
            mantissa_location: 0,
            mantissa_size: 3,
            exponent_bias: 7,
        },
        FloatSpec {
            name: "f8_e5m2",
            size: 1,
            bit_precision: 8,
            sign_location: 7,
            exponent_location: 2,
            exponent_size: 5,
            mantissa_location: 0,
            mantissa_size: 2,
            exponent_bias: 15,
        },
        FloatSpec {
            name: "f6_e2m3",
            size: 1,
            bit_precision: 6,
            sign_location: 5,
            exponent_location: 3,
            exponent_size: 2,
            mantissa_location: 0,
            mantissa_size: 3,
            exponent_bias: 1,
        },
        FloatSpec {
            name: "f4_e2m1",
            size: 1,
            bit_precision: 4,
            sign_location: 3,
            exponent_location: 1,
            exponent_size: 2,
            mantissa_location: 0,
            mantissa_size: 1,
            exponent_bias: 1,
        },
    ];
    let expected_opaque = Datatype::Opaque(
        OpaqueType::new(const { NonZeroU32::new(3).unwrap() }, b"rgb".to_vec()).unwrap(),
    );
    let expected_compound = Datatype::Compound(
        CompoundType::new(
            const { NonZeroU32::new(8).unwrap() },
            vec![
                CompoundMember::new(DatatypeMemberName::from(c"a"), 0, Datatype::i32()),
                CompoundMember::new(DatatypeMemberName::from(c"b"), 4, Datatype::u32()),
            ],
        )
        .unwrap(),
    );

    {
        let native = file::libhdf5_create_v18(&path);
        let group = native.create_group("g").unwrap();
        let ds = native.new_dataset::<i32>().shape([1]).create("d").unwrap();
        ds.write_raw(&[1]).unwrap();

        for target in [&*group, &*ds] {
            for spec in &float_specs {
                let raw = vec![0u8; spec.size as usize];
                write_raw_c_attr(target, spec.name, &spec.to_c_datatype(), &raw);
            }
            write_raw_c_attr(target, "opaque_rgb", &create_c_opaque(3, "rgb"), &[1, 2, 3]);
            write_raw_c_attr(target, "pair", &create_c_compound_i32_u32(), &[0u8; 8]);
            target
                .new_attr::<f64>()
                .shape(())
                .create("healthy")
                .unwrap()
                .write_scalar(&12.5)
                .unwrap();
        }
        drop(ds);
        drop(group);
        native.close().unwrap();
    }

    let file = backend.open(&path).unwrap();
    let yielded: BTreeMap<String, Attribute> = if dataset {
        file.dataset("d").unwrap().attrs().unwrap()
    } else {
        file.group("g").unwrap().attrs().unwrap()
    }
    .map(|attr| {
        let attr = attr.unwrap();
        (attr.name().to_owned(), attr)
    })
    .collect();
    assert_eq!(yielded.len(), float_specs.len() + 3);
    assert_eq!(yielded["healthy"].value().unwrap(), AttrValue::F64(12.5));
    let datatypes: BTreeMap<String, Datatype> = yielded
        .iter()
        .map(|(name, attr)| (name.clone(), attr.datatype().clone()))
        .collect();
    for spec in &float_specs {
        let expected_dt = spec.to_pure_datatype();
        assert_eq!(datatypes.get(spec.name), Some(&expected_dt));
        let yielded_attr = &yielded[spec.name];
        assert_eq!(yielded_attr.dataspace(), &Dataspace::scalar());
        assert_eq!(yielded_attr.datatype(), &expected_dt);
        assert_eq!(yielded_attr.raw_data(), vec![0u8; spec.size as usize]);
        let err = yielded_attr.value().unwrap_err();
        let Error::AttributeDatatypeUnsupported {
            name: err_name,
            datatype: err_dt,
        } = err
        else {
            panic!(
                "expected AttributeDatatypeUnsupported from attrs() for {}, got {err:?}",
                spec.name
            );
        };
        assert_eq!(err_name, spec.name);
        assert_eq!(err_dt, expected_dt);
        let attr = open_attr(&file, dataset, spec.name).unwrap().unwrap();
        assert_eq!(attr.dataspace(), &Dataspace::scalar());
        assert_eq!(attr.datatype(), &expected_dt);
        let err = attr.value().unwrap_err();
        let Error::AttributeDatatypeUnsupported {
            name: err_name,
            datatype: err_dt,
        } = err
        else {
            panic!(
                "expected AttributeDatatypeUnsupported for {}, got {err:?}",
                spec.name
            );
        };
        assert_eq!(err_name, spec.name);
        assert_eq!(err_dt, expected_dt);
    }

    for (name, expected_dt) in [
        ("opaque_rgb", &expected_opaque),
        ("pair", &expected_compound),
    ] {
        assert_eq!(datatypes.get(name), Some(expected_dt));
        let attr = open_attr(&file, dataset, name).unwrap().unwrap();
        assert_eq!(attr.dataspace(), &Dataspace::scalar());
        assert_eq!(attr.datatype(), expected_dt);
        let err = attr.value().unwrap_err();
        let Error::AttributeDatatypeUnsupported {
            name: err_name,
            datatype: err_dt,
        } = err
        else {
            panic!("expected AttributeDatatypeUnsupported for {name}, got {err:?}");
        };
        assert_eq!(err_name, name);
        assert_eq!(&err_dt, expected_dt);
    }

    let healthy = open_attr(&file, dataset, "healthy").unwrap().unwrap();
    assert_eq!(healthy.value().unwrap(), AttrValue::F64(12.5));
    drop(healthy);
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::untracked_compact(CreationOrder::Untracked, false)]
#[case::untracked_dense(CreationOrder::Untracked, true)]
#[case::tracked_compact(CreationOrder::Tracked, false)]
#[case::tracked_dense(CreationOrder::Tracked, true)]
#[case::indexed_compact(CreationOrder::Indexed, false)]
#[case::indexed_dense(CreationOrder::Indexed, true)]
fn libhdf5_attribute_creation_order_policy_and_indices_match(
    #[case] expected_order: CreationOrder,
    #[case] dense: bool,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attr_creation_order.h5");
    let names = ["zeta", "alpha", "mu", "beta", "omega"];

    {
        let native = file::libhdf5_create_v18(&path);
        let group = native
            .create_group_builder()
            .with_gcpl(|properties| {
                let properties = if dense {
                    properties.attr_phase_change(0, 0)
                } else {
                    properties
                };
                match expected_order {
                    CreationOrder::Untracked => properties,
                    CreationOrder::Tracked => {
                        properties.attr_creation_order(AttrCreationOrder::Tracked)
                    }
                    CreationOrder::Indexed => {
                        properties.attr_creation_order(AttrCreationOrder::Indexed)
                    }
                }
            })
            .create("g")
            .unwrap();
        let ds = native
            .new_dataset::<i32>()
            .with_dcpl(|properties| {
                let properties = if dense {
                    properties.attr_phase_change(0, 0)
                } else {
                    properties
                };
                match expected_order {
                    CreationOrder::Untracked => properties,
                    CreationOrder::Tracked => {
                        properties.attr_creation_order(AttrCreationOrder::Tracked)
                    }
                    CreationOrder::Indexed => {
                        properties.attr_creation_order(AttrCreationOrder::Indexed)
                    }
                }
            })
            .shape([1])
            .create("d")
            .unwrap();
        ds.write_raw(&[1]).unwrap();

        for target in [&*group, &*ds] {
            for (index, name) in names.iter().enumerate() {
                target
                    .new_attr::<i32>()
                    .shape(())
                    .create(*name)
                    .unwrap()
                    .write_scalar(&(i32::try_from(index).unwrap()))
                    .unwrap();
            }
        }
        drop(ds);
        drop(group);
        native.close().unwrap();
    }

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes.windows(4).any(|window| window == b"FRHP"), dense);

    let file = backend.open_image(bytes).unwrap();
    let reported_order = if dataset {
        file.dataset("d")
            .unwrap()
            .attribute_creation_order()
            .unwrap()
    } else {
        file.group("g").unwrap().attribute_creation_order().unwrap()
    };
    assert_eq!(reported_order, expected_order);

    for (index, name) in names.iter().enumerate() {
        let attr = open_attr(&file, dataset, name).unwrap().unwrap();
        assert_eq!(attr.name(), *name);
        let expected_value = i32::try_from(index).unwrap();
        assert_eq!(attr.raw_data(), &expected_value.to_ne_bytes());
        assert_eq!(attr.value().unwrap(), AttrValue::I32(expected_value));
        let expected_index = match expected_order {
            CreationOrder::Untracked => None,
            CreationOrder::Tracked | CreationOrder::Indexed => Some(u16::try_from(index).unwrap()),
        };
        assert_eq!(attr.creation_order(), expected_index);
    }

    file.close().unwrap();
    dir.close().unwrap();
}

fn open_attr(file: &File, dataset: bool, name: &str) -> Result<Option<Attribute>, Error> {
    if dataset {
        file.dataset("d").unwrap().attr(name)
    } else {
        file.group("g").unwrap().attr(name)
    }
}

fn native_byte_order() -> DatatypeByteOrder {
    if cfg!(target_endian = "big") {
        DatatypeByteOrder::BigEndian
    } else {
        DatatypeByteOrder::LittleEndian
    }
}

pub(super) fn native_i32_datatype() -> Datatype {
    Datatype::FixedPoint(FixedPointType::new(4, native_byte_order(), true, 0, 32).unwrap())
}

fn native_u32_datatype() -> Datatype {
    Datatype::FixedPoint(FixedPointType::new(4, native_byte_order(), false, 0, 32).unwrap())
}

fn native_f64_datatype() -> Datatype {
    Datatype::FloatingPoint(FloatingPointType::ieee754_binary64(native_byte_order()))
}

struct FloatSpec {
    name: &'static str,
    size: u32,
    bit_precision: u16,
    sign_location: u8,
    exponent_location: u8,
    exponent_size: u8,
    mantissa_location: u8,
    mantissa_size: u8,
    exponent_bias: u32,
}

impl FloatSpec {
    fn to_pure_datatype(&self) -> Datatype {
        Datatype::FloatingPoint(
            FloatingPointType::builder()
                .size(self.size)
                .byte_order(DatatypeByteOrder::LittleEndian)
                .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
                .sign_location(self.sign_location)
                .bit_offset(0)
                .bit_precision(self.bit_precision)
                .exponent_location(self.exponent_location)
                .exponent_size(self.exponent_size)
                .mantissa_location(self.mantissa_location)
                .mantissa_size(self.mantissa_size)
                .exponent_bias(self.exponent_bias)
                .build()
                .unwrap(),
        )
    }

    fn to_c_datatype(&self) -> CDatatype {
        let layout = FloatLayout::builder()
            .size(self.size)
            .byte_order(ByteOrder::LittleEndian)
            .bit_precision(self.bit_precision)
            .sign_position(self.sign_location)
            .exponent_position(self.exponent_location)
            .exponent_size(self.exponent_size)
            .mantissa_position(self.mantissa_location)
            .mantissa_size(self.mantissa_size)
            .exponent_bias(self.exponent_bias)
            .normalization(Normalization::Implied)
            .build()
            .unwrap();
        CDatatype::from_float_layout(&layout).unwrap()
    }
}

pub(super) fn create_c_opaque(size: usize, tag: &str) -> CDatatype {
    let datatype = CDatatype::opaque(size).unwrap();
    let tag = CString::new(tag).unwrap();
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access, `datatype` is a live opaque datatype, and `tag`
        // is null-terminated.
        assert_eq!(unsafe { h5t::H5Tset_tag(datatype.id(), tag.as_ptr()) }, 0);
    });
    datatype
}

pub(super) fn create_c_compound_i32_u32() -> CDatatype {
    let a = CDatatype::from_type::<i32>()
        .unwrap()
        .with_byte_order(ByteOrder::LittleEndian)
        .unwrap();
    let b = CDatatype::from_type::<u32>()
        .unwrap()
        .with_byte_order(ByteOrder::LittleEndian)
        .unwrap();
    CDatatype::compound_with_size(
        8,
        &[
            NativeCompoundMember {
                name: "a".into(),
                offset: 0,
                datatype: a,
            },
            NativeCompoundMember {
                name: "b".into(),
                offset: 4,
                datatype: b,
            },
        ],
    )
    .unwrap()
}

pub(super) fn write_raw_c_attr(
    location: &Location,
    name: &str,
    dtype: &CDatatype,
    raw_bytes: &[u8],
) {
    assert_eq!(dtype.size(), raw_bytes.len());
    let attr = location
        .new_attr_builder()
        .empty_as(dtype)
        .shape(())
        .create(name)
        .unwrap();
    libhdf5::sync::sync(|| {
        assert_eq!(
            // SAFETY: Both handles are live, and `raw_bytes` holds one element.
            unsafe { h5a::H5Awrite(attr.id(), dtype.id(), raw_bytes.as_ptr().cast()) },
            0
        );
    });
}
