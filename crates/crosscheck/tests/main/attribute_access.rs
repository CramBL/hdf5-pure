#![cfg(feature = "libhdf5")]

use alloc::collections::BTreeMap;
use alloc::ffi::CString;
use core::num::NonZeroU32;

use hdf5_pure::{
    AttrValue, Attribute, CompoundMember, CompoundType, Dataspace, DataspaceType, Datatype,
    DatatypeByteOrder, DatatypeMemberName, Error, File, FixedPointType, FloatingPointType,
    MantissaNormalization, MaxExtent, OpaqueType,
};
use hdf5_pure_format::__private as format_private;
use libhdf5::Datatype as CDatatype;
use libhdf5::Extents;
use libhdf5::globals;
use libhdf5_sys::h5a;
use libhdf5_sys::h5i::hid_t;
use libhdf5_sys::h5p::H5P_DEFAULT;
use libhdf5_sys::h5s;
use libhdf5_sys::h5t::{self, H5T_class_t, H5T_norm_t, H5T_order_t};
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
use test_util_hdf5::file;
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
        file.dataset("d").unwrap().attrs().unwrap()
    } else {
        file.group("g").unwrap().attrs().unwrap()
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
        pure.root().attrs().unwrap(),
        BTreeMap::from([("null_v1".into(), AttrValue::U32Array(Vec::new()))])
    );
    assert_eq!(
        pure.root().attr_datatypes().unwrap(),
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
        let status = libhdf5::sync::sync(|| {
            let name = CString::new("shared_i32").unwrap();
            // SAFETY: The library lock and live file/datatype handles cover the call.
            unsafe {
                h5t::H5Tcommit2(
                    native.id(),
                    name.as_ptr(),
                    committed_type.id(),
                    H5P_DEFAULT,
                    H5P_DEFAULT,
                    H5P_DEFAULT,
                )
            }
        });
        assert_eq!(status, 0);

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

        for target_id in [group.id(), ds.id()] {
            for spec in &float_specs {
                let raw = vec![0u8; spec.size as usize];
                write_raw_c_attr(target_id, spec.name, &spec.to_c_datatype(), &raw);
            }
            write_raw_c_attr(
                target_id,
                "opaque_rgb",
                &create_c_opaque(3, "rgb"),
                &[1, 2, 3],
            );
            write_raw_c_attr(target_id, "pair", &create_c_compound_i32_u32(), &[0u8; 8]);
        }
        for target in [&*group, &*ds] {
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
    let values = if dataset {
        file.dataset("d").unwrap().attrs().unwrap()
    } else {
        file.group("g").unwrap().attrs().unwrap()
    };
    assert_eq!(
        values,
        BTreeMap::from([("healthy".into(), AttrValue::F64(12.5))])
    );

    let datatypes = if dataset {
        file.dataset("d").unwrap().attr_datatypes().unwrap()
    } else {
        file.group("g").unwrap().attr_datatypes().unwrap()
    };
    for spec in &float_specs {
        let expected_dt = spec.to_pure_datatype();
        assert_eq!(datatypes.get(spec.name), Some(&expected_dt));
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

fn native_i32_datatype() -> Datatype {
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
        libhdf5::sync::sync(|| {
            // SAFETY: The lock serializes access, and the predefined datatype is live.
            let tid = unsafe { h5t::H5Tcopy(*globals::H5T_IEEE_F32LE) };
            assert!(tid >= 0);
            assert_eq!(
                // SAFETY: The lock serializes access, and `tid` is a live transient datatype.
                unsafe { h5t::H5Tset_order(tid, H5T_order_t::H5T_ORDER_LE) },
                0
            );
            assert_eq!(
                // SAFETY: The lock serializes access, and `tid` is a live transient datatype.
                unsafe {
                    h5t::H5Tset_fields(
                        tid,
                        usize::from(self.sign_location),
                        usize::from(self.exponent_location),
                        usize::from(self.exponent_size),
                        usize::from(self.mantissa_location),
                        usize::from(self.mantissa_size),
                    )
                },
                0
            );
            assert_eq!(
                // SAFETY: The lock serializes access, and `tid` is a live transient datatype.
                unsafe { h5t::H5Tset_ebias(tid, self.exponent_bias as usize) },
                0
            );
            assert_eq!(
                // SAFETY: The lock serializes access, and `tid` is a live transient datatype.
                unsafe { h5t::H5Tset_norm(tid, H5T_norm_t::H5T_NORM_IMPLIED) },
                0
            );
            assert_eq!(
                // SAFETY: The lock serializes access, and `tid` is a live transient datatype.
                unsafe { h5t::H5Tset_precision(tid, usize::from(self.bit_precision)) },
                0
            );
            assert_eq!(
                // SAFETY: The lock serializes access, and `tid` is a live transient datatype.
                unsafe { h5t::H5Tset_size(tid, self.size as usize) },
                0
            );
            // SAFETY: `tid` is a newly created transient datatype identifier owned by this call.
            unsafe { libhdf5::from_id::<CDatatype>(tid) }.unwrap()
        })
    }
}

fn create_c_opaque(size: usize, tag: &str) -> CDatatype {
    let tag = CString::new(tag).unwrap();
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access, and every argument is a plain value.
        let tid = unsafe { h5t::H5Tcreate(H5T_class_t::H5T_OPAQUE, size) };
        assert!(tid >= 0);
        // SAFETY: `tid` is a live opaque datatype, and `tag` is null-terminated.
        assert_eq!(unsafe { h5t::H5Tset_tag(tid, tag.as_ptr()) }, 0);
        // SAFETY: `tid` is a newly created transient datatype identifier owned by this call.
        unsafe { libhdf5::from_id::<CDatatype>(tid) }.unwrap()
    })
}

fn create_c_compound_i32_u32() -> CDatatype {
    let a = CString::new("a").unwrap();
    let b = CString::new("b").unwrap();
    libhdf5::sync::sync(|| {
        // SAFETY: The lock serializes access, and every argument is a plain value.
        let tid = unsafe { h5t::H5Tcreate(H5T_class_t::H5T_COMPOUND, 8) };
        assert!(tid >= 0);
        assert_eq!(
            // SAFETY: Both datatypes are live, and the name is null-terminated.
            unsafe { h5t::H5Tinsert(tid, a.as_ptr(), 0, *globals::H5T_STD_I32LE) },
            0
        );
        assert_eq!(
            // SAFETY: Both datatypes are live, and the name is null-terminated.
            unsafe { h5t::H5Tinsert(tid, b.as_ptr(), 4, *globals::H5T_STD_U32LE) },
            0
        );
        // SAFETY: `tid` is a newly created transient datatype identifier owned by this call.
        unsafe { libhdf5::from_id::<CDatatype>(tid) }.unwrap()
    })
}

fn write_raw_c_attr(loc_id: hid_t, name: &str, dtype: &CDatatype, raw_bytes: &[u8]) {
    let cname = CString::new(name).unwrap();
    let dtype_id = dtype.id();
    libhdf5::sync::sync(|| {
        assert_eq!(
            // SAFETY: The lock serializes access, and `dtype` owns a live datatype.
            unsafe { h5t::H5Tget_size(dtype_id) },
            raw_bytes.len()
        );
        // SAFETY: The lock serializes access, and every argument is a plain value.
        let sid = unsafe { h5s::H5Screate(h5s::H5S_class_t::H5S_SCALAR) };
        assert!(sid >= 0);
        // SAFETY: Every handle is live, and the name is null-terminated.
        let aid = unsafe {
            h5a::H5Acreate2(
                loc_id,
                cname.as_ptr(),
                dtype_id,
                sid,
                H5P_DEFAULT,
                H5P_DEFAULT,
            )
        };
        assert!(aid >= 0);
        assert_eq!(
            // SAFETY: Both handles are live, and `raw_bytes` holds one element.
            unsafe { h5a::H5Awrite(aid, dtype_id, raw_bytes.as_ptr().cast()) },
            0
        );
        // SAFETY: This function owns `aid` and does not use it again.
        assert_eq!(unsafe { h5a::H5Aclose(aid) }, 0);
        // SAFETY: This function owns `sid` and does not use it again.
        assert_eq!(unsafe { h5s::H5Sclose(sid) }, 0);
    });
}
