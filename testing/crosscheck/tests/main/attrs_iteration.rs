#![cfg(feature = "libhdf5")]

use core::num::NonZeroU32;
use core::str::FromStr as _;

use hdf5_pure::{
    ArrayType, AttrValue, Attribute, Attrs, CharacterSet, CompoundMember, CompoundType,
    CreationOrder, Dataspace, Datatype, DatatypeByteOrder, DatatypeMemberName, Error, File,
    FixedPointType, IterationOrder, MaxExtent, OpaqueType, StringPadding, VariableLengthStringType,
    VariableLengthType,
};
use libhdf5::Datatype as CDatatype;
use libhdf5::Location;
use libhdf5::datatype::ByteOrder;
use libhdf5::plist::group_create::AttrCreationOrder;
use libhdf5::types::{IntSize, TypeDescriptor, VarLenUnicode};
use libhdf5::{IndexType, IterationOrder as CIterationOrder};
use rstest::rstest;
use test_util::bytes as test_bytes;
use test_util::fractal_heap::{self, DIRECT_BLOCK_SIGNATURE};
use test_util_hdf5::native::file;
use test_util_hdf5::reader::ReadBackend;

use super::attribute_access;

#[rstest]
#[case::compact_untracked(false, CreationOrder::Untracked)]
#[case::compact_tracked(false, CreationOrder::Tracked)]
#[case::compact_indexed(false, CreationOrder::Indexed)]
#[case::dense_untracked(true, CreationOrder::Untracked)]
#[case::dense_tracked(true, CreationOrder::Tracked)]
#[case::dense_indexed(true, CreationOrder::Indexed)]
fn libhdf5_attrs_iteration_matches_h5aiterate2_across_policies_and_datatypes(
    #[case] dense: bool,
    #[case] policy: CreationOrder,
    #[values(ReadBackend::Bytes, ReadBackend::Source)] backend: ReadBackend,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs_iteration_crosscheck.h5");
    let array_raw: Vec<u8> = [3i32, 4i32]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect();
    let compound_raw = [1u8, 0, 0, 0, 2, 0, 0, 0];
    let opaque_raw = [10u8, 20, 30];

    let (c_name_inc, c_name_dec, c_corder_inc, c_corder_dec) = {
        let native = file::libhdf5_create_v18(&path);
        let committed_type = CDatatype::from_type::<i32>()
            .unwrap()
            .with_byte_order(ByteOrder::LittleEndian)
            .unwrap();
        native
            .commit_datatype("shared_i32", &committed_type)
            .unwrap();

        let c_order = native_attr_creation_order(policy);
        let group = native
            .create_group_builder()
            .with_gcpl(|properties| {
                let properties = if dense {
                    properties.attr_phase_change(0, 0)
                } else {
                    properties.attr_phase_change(32, 16)
                };
                properties.attr_creation_order(c_order)
            })
            .create("g")
            .unwrap();
        let ds = native
            .new_dataset::<i32>()
            .with_dcpl(|properties| {
                let properties = if dense {
                    properties.attr_phase_change(0, 0)
                } else {
                    properties.attr_phase_change(32, 16)
                };
                properties.attr_creation_order(c_order)
            })
            .shape([1])
            .create("d")
            .unwrap();
        ds.write_raw(&[1]).unwrap();

        let compound_type = attribute_access::create_c_compound_i32_u32();
        let array_type = CDatatype::from_descriptor(&TypeDescriptor::FixedArray(
            Box::new(TypeDescriptor::Integer(IntSize::U4)),
            2,
        ))
        .unwrap();
        let opaque_type = attribute_access::create_c_opaque(3, "rgb");

        for target in [&*group, &*ds] {
            target
                .new_attr::<i32>()
                .shape(())
                .create("z_scalar")
                .unwrap()
                .write_scalar(&101i32)
                .unwrap();
            target
                .new_attr_builder()
                .empty_as(&committed_type)
                .shape(())
                .create("m_committed")
                .unwrap()
                .write_scalar(&202i32)
                .unwrap();
            target
                .new_attr::<VarLenUnicode>()
                .shape(())
                .create("a_vlen_str")
                .unwrap()
                .write_scalar(&VarLenUnicode::from_str("mètre").unwrap())
                .unwrap();
            target
                .new_attr::<i32>()
                .shape(())
                .create("r_deleted")
                .unwrap()
                .write_scalar(&999i32)
                .unwrap();
            target
                .new_attr::<VarLenUnicode>()
                .shape([2])
                .create("d_vlen_arr")
                .unwrap()
                .write_raw(&[
                    VarLenUnicode::from_str("north").unwrap(),
                    VarLenUnicode::from_str("south").unwrap(),
                ])
                .unwrap();
            attribute_access::write_raw_c_attr(target, "k_compound", &compound_type, &compound_raw);
            attribute_access::write_raw_c_attr(target, "b_array", &array_type, &array_raw);
            attribute_access::write_raw_c_attr(target, "p_opaque", &opaque_type, &opaque_raw);
            target
                .new_attr_builder()
                .empty_as(&committed_type)
                .shape(())
                .create("c_committed_second")
                .unwrap()
                .write_scalar(&303i32)
                .unwrap();
            if dense {
                for index in 0..24i32 {
                    let shuffled = (index * 11 + 5) % 24;
                    target
                        .new_attr::<i32>()
                        .shape(())
                        .create(format!("extra_{shuffled:02}").as_str())
                        .unwrap()
                        .write_scalar(&(1000 + shuffled))
                        .unwrap();
                }
            }
            target.delete_attr("r_deleted").unwrap();
        }

        let target: &Location = if dataset { &ds } else { &group };
        let name_inc = observe_c_attrs(
            target,
            IndexType::Name,
            CIterationOrder::Increasing,
            policy,
            dense,
        );
        let name_dec = observe_c_attrs(
            target,
            IndexType::Name,
            CIterationOrder::Decreasing,
            policy,
            dense,
        );
        let (corder_inc, corder_dec) = match policy {
            CreationOrder::Untracked => (None, None),
            CreationOrder::Tracked | CreationOrder::Indexed => (
                Some(observe_c_attrs(
                    target,
                    IndexType::CreationOrder,
                    CIterationOrder::Increasing,
                    policy,
                    dense,
                )),
                Some(observe_c_attrs(
                    target,
                    IndexType::CreationOrder,
                    CIterationOrder::Decreasing,
                    policy,
                    dense,
                )),
            ),
        };

        drop(ds);
        drop(group);
        drop(committed_type);
        drop(compound_type);
        drop(array_type);
        drop(opaque_type);
        native.close().unwrap();
        (name_inc, name_dec, corder_inc, corder_dec)
    };

    let bytes = std::fs::read(&path).unwrap();
    let direct_block_count = test_bytes::signature_offsets(&bytes, DIRECT_BLOCK_SIGNATURE).len();
    if dense {
        assert!(
            direct_block_count >= 4,
            "expected multi-block dense attribute heaps for /g and /d, got {direct_block_count}"
        );
    } else {
        assert_eq!(direct_block_count, 0);
        assert!(!fractal_heap::has_fractal_heap(&bytes));
    }
    let expected_count = if dense { 32 } else { 8 };
    assert_eq!(c_name_inc.len(), expected_count);

    let file = backend.open_image(bytes).unwrap();
    let reported_policy = if dataset {
        file.dataset("d")
            .unwrap()
            .attribute_creation_order()
            .unwrap()
    } else {
        file.group("g").unwrap().attribute_creation_order().unwrap()
    };
    assert_eq!(reported_policy, policy);

    let pure_name_inc: Vec<Attribute> = open_attrs_in_order(&file, dataset, IterationOrder::Name)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(observe_pure_attrs(&pure_name_inc), c_name_inc);
    for attr in &pure_name_inc {
        assert_attribute_contents(attr, &array_raw, &compound_raw, &opaque_raw);
    }

    let pure_name_dec: Vec<Attribute> = open_attrs_in_order(&file, dataset, IterationOrder::Name)
        .unwrap()
        .rev()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(observe_pure_attrs(&pure_name_dec), c_name_dec);

    let pure_native: Vec<Attribute> = open_attrs(&file, dataset)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let mut pure_native_rev: Vec<Attribute> = open_attrs(&file, dataset)
        .unwrap()
        .rev()
        .collect::<Result<_, _>>()
        .unwrap();
    pure_native_rev.reverse();
    assert_eq!(
        observe_pure_attrs(&pure_native_rev),
        observe_pure_attrs(&pure_native)
    );
    let mut pure_native_sorted = observe_pure_attrs(&pure_native);
    pure_native_sorted.sort_by(|left, right| left.name.cmp(&right.name));
    assert_eq!(pure_native_sorted, c_name_inc);
    for attr in &pure_native {
        assert_attribute_contents(attr, &array_raw, &compound_raw, &opaque_raw);
    }

    match (c_corder_inc, c_corder_dec) {
        (None, None) => {
            let err =
                open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder).unwrap_err();
            let Error::CreationOrderNotTracked(reported_path) = err else {
                panic!("expected CreationOrderNotTracked, got {err:?}");
            };
            assert_eq!(reported_path, if dataset { "d" } else { "g" });
        }
        (Some(expected_inc), Some(expected_dec)) => {
            assert_eq!(expected_inc[0].creation_order, Some(0));
            assert_eq!(expected_inc[2].creation_order, Some(2));
            assert_eq!(expected_inc[3].creation_order, Some(4));

            let pure_corder_inc: Vec<Attribute> =
                open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder)
                    .unwrap()
                    .collect::<Result<_, _>>()
                    .unwrap();
            assert_eq!(observe_pure_attrs(&pure_corder_inc), expected_inc);

            let pure_corder_dec: Vec<Attribute> =
                open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder)
                    .unwrap()
                    .rev()
                    .collect::<Result<_, _>>()
                    .unwrap();
            assert_eq!(observe_pure_attrs(&pure_corder_dec), expected_dec);
        }
        _ => panic!("inconsistent expected creation-order vectors"),
    }

    drop(pure_name_inc);
    drop(pure_name_dec);
    drop(pure_native);
    drop(pure_native_rev);
    file.close().unwrap();
    dir.close().unwrap();
}

#[derive(Debug, Eq, PartialEq)]
struct ObservedAttr {
    name: String,
    creation_order: Option<u16>,
    fixed_data_size: Option<u64>,
}

fn observe_c_attrs(
    location: &Location,
    index: IndexType,
    order: CIterationOrder,
    policy: CreationOrder,
    dense: bool,
) -> Vec<ObservedAttr> {
    location
        .attrs(index, order)
        .unwrap()
        .into_iter()
        .map(|(name, info)| {
            let is_vlen = name == "a_vlen_str" || name == "d_vlen_arr";
            let creation_order = match policy {
                CreationOrder::Untracked => {
                    if dense {
                        assert_eq!(info.creation_order, None);
                    }
                    None
                }
                CreationOrder::Tracked | CreationOrder::Indexed => {
                    Some(u16::try_from(info.creation_order.unwrap()).unwrap())
                }
            };
            ObservedAttr {
                name,
                creation_order,
                fixed_data_size: (!is_vlen).then_some(info.data_size),
            }
        })
        .collect()
}

fn observe_pure_attrs(attrs: &[Attribute]) -> Vec<ObservedAttr> {
    attrs
        .iter()
        .map(|attr| {
            let is_vlen = matches!(attr.datatype(), Datatype::VariableLength(_));
            ObservedAttr {
                name: attr.name().to_owned(),
                creation_order: attr.creation_order(),
                fixed_data_size: (!is_vlen)
                    .then_some(u64::try_from(attr.raw_data().len()).unwrap()),
            }
        })
        .collect()
}

fn assert_attribute_contents(
    attr: &Attribute,
    array_raw: &[u8],
    compound_raw: &[u8],
    opaque_raw: &[u8],
) {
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
    let expected_array =
        Datatype::Array(ArrayType::new(attribute_access::native_i32_datatype(), vec![2]).unwrap());
    let expected_opaque = Datatype::Opaque(
        OpaqueType::new(const { NonZeroU32::new(3).unwrap() }, b"rgb".to_vec()).unwrap(),
    );
    let native_byte_order = if cfg!(target_endian = "big") {
        DatatypeByteOrder::BigEndian
    } else {
        DatatypeByteOrder::LittleEndian
    };
    let expected_vlen_str = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::with_base_type(
            StringPadding::NullTerminate,
            CharacterSet::Utf8,
            Datatype::FixedPoint(FixedPointType::new(1, native_byte_order, false, 0, 8).unwrap()),
        )
        .unwrap(),
    ));

    match attr.name() {
        "z_scalar" => {
            assert_eq!(attr.datatype(), &attribute_access::native_i32_datatype());
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.value().unwrap(), AttrValue::I32(101));
        }
        "m_committed" => {
            assert_eq!(attr.datatype(), &Datatype::i32());
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.value().unwrap(), AttrValue::I32(202));
        }
        "c_committed_second" => {
            assert_eq!(attr.datatype(), &Datatype::i32());
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.value().unwrap(), AttrValue::I32(303));
        }
        "a_vlen_str" => {
            assert_eq!(attr.datatype(), &expected_vlen_str);
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(
                attr.value().unwrap(),
                AttrValue::VarLenString("mètre".into())
            );
        }
        "d_vlen_arr" => {
            assert_eq!(attr.datatype(), &expected_vlen_str);
            assert_eq!(
                attr.dataspace(),
                &Dataspace::simple(vec![2], Some(vec![MaxExtent::fixed(2).unwrap()])).unwrap()
            );
            assert_eq!(
                attr.value().unwrap(),
                AttrValue::VarLenStringArray(vec!["north".into(), "south".into()])
            );
        }
        "k_compound" => {
            assert_eq!(attr.datatype(), &expected_compound);
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.raw_data(), compound_raw);
            assert_unsupported_attr(attr, "k_compound", &expected_compound);
        }
        "b_array" => {
            assert_eq!(attr.datatype(), &expected_array);
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.raw_data(), array_raw);
            assert_unsupported_attr(attr, "b_array", &expected_array);
        }
        "p_opaque" => {
            assert_eq!(attr.datatype(), &expected_opaque);
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.raw_data(), opaque_raw);
            assert_unsupported_attr(attr, "p_opaque", &expected_opaque);
        }
        other => {
            let suffix = other
                .strip_prefix("extra_")
                .unwrap_or_else(|| panic!("unexpected attribute {other:?}"));
            let index: i32 = suffix.parse().unwrap();
            assert_eq!(attr.datatype(), &attribute_access::native_i32_datatype());
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.value().unwrap(), AttrValue::I32(1000 + index));
        }
    }
}

fn assert_unsupported_attr(attr: &Attribute, expected_name: &str, expected_datatype: &Datatype) {
    let err = attr.value().unwrap_err();
    let Error::AttributeDatatypeUnsupported { name, datatype } = err else {
        panic!("expected AttributeDatatypeUnsupported for {expected_name}, got {err:?}");
    };
    assert_eq!(name, expected_name);
    assert_eq!(&datatype, expected_datatype);
}

fn open_attrs(file: &File, dataset: bool) -> Result<Attrs, Error> {
    if dataset {
        file.dataset("d").unwrap().attrs()
    } else {
        file.group("g").unwrap().attrs()
    }
}

fn open_attrs_in_order(file: &File, dataset: bool, order: IterationOrder) -> Result<Attrs, Error> {
    if dataset {
        file.dataset("d").unwrap().attrs_in_order(order)
    } else {
        file.group("g").unwrap().attrs_in_order(order)
    }
}

fn native_attr_creation_order(policy: CreationOrder) -> AttrCreationOrder {
    match policy {
        CreationOrder::Untracked => AttrCreationOrder::Untracked,
        CreationOrder::Tracked => AttrCreationOrder::Tracked,
        CreationOrder::Indexed => AttrCreationOrder::Indexed,
    }
}
