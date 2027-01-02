use alloc::collections::BTreeMap;
use core::iter::FusedIterator;
use core::num::NonZeroU32;
use std::fs;
use std::path::Path;

use hdf5_pure::{
    ArrayType, AttrValue, Attribute, Attrs, CharacterSet, CompoundMember, CompoundType,
    CreationOrder, Dataspace, Datatype, DatatypeByteOrder, DatatypeMemberName, Error, File,
    FileAccessProperties, FileBuilder, FixedPointType, FloatingPointType, FormatError,
    IterationOrder, LibVer, MantissaNormalization, MaxExtent, Object, OpaqueType, RelativeAddress,
    StringPadding, VariableLengthStringType, VariableLengthType,
};
use hdf5_pure_format::__private::{
    self as format_private, AttributeInfoMessage, AttributeMessage, DatatypeLocation,
    DenseAttrCreationOrder, Encode as _,
};
use rstest::rstest;
use test_util::attribute::{Attribute as RawAttribute, Flags as RawAttributeFlags};
use test_util::attribute_info::{AttributeInfo, CreationOrderIndex, Width};
use test_util::bytes as test_bytes;
use test_util::data_layout;
use test_util::dataspace as raw_dataspace;
use test_util::datatype as raw_datatype;
use test_util::dense_attributes::{self, Fixture as DenseAttrTarget, RawDenseAttributeEntry};
use test_util::fractal_heap::{self, DIRECT_BLOCK_SIGNATURE};
use test_util::global_heap::{self as raw_global_heap, Object as RawHeapObject};
use test_util::image::Image;
use test_util::legacy_attributes;
use test_util::link_info::{self, Body as LinkInfoBody};
use test_util::link_message::HardLink;
use test_util::object_header::v2::{self as object_header_v2, Header as V2Header, HeaderFlags};
use test_util::object_header::{Message, MessageType};
use test_util::superblock::v2::Superblock as V2Superblock;
use test_util::variable_length_descriptor::Address as RawVlAddress;
use test_util::widths::Widths;
use test_util_io::{CountingSource, MemorySource, RecordingSource, SharedSource};

#[rstest]
#[case::compact_untracked(false, CreationOrder::Untracked)]
#[case::compact_tracked(false, CreationOrder::Tracked)]
#[case::compact_indexed(false, CreationOrder::Indexed)]
#[case::dense_untracked(true, CreationOrder::Untracked)]
#[case::dense_tracked(true, CreationOrder::Tracked)]
#[case::dense_indexed(true, CreationOrder::Indexed)]
fn attrs_in_order_handles_v2_compact_and_dense_policies_for_groups_and_datasets(
    #[case] dense: bool,
    #[case] policy: CreationOrder,
    #[values(false, true)] dataset: bool,
) {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<Attrs>();
    assert_send_sync::<Attribute>();

    let count = if dense { 16 } else { 6 };
    let fixture = build_order_fixture(dense, policy, count, dataset);
    let source = SharedSource::new(RecordingSource::new(MemorySource::new(
        fixture.bytes.clone(),
    )));
    let file = File::from_source(source.clone()).unwrap();
    assert_eq!(file.metadata_cache_stats(), None);

    let mut expected_sorted: Vec<&str> = fixture
        .entries
        .iter()
        .map(|(name, _, _)| name.as_str())
        .collect();
    expected_sorted.sort_unstable();

    let native_iter = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    assert!(format!("{native_iter:?}").starts_with("Attrs"));
    let native_attrs: Vec<Attribute> = native_iter.collect::<Result<_, _>>().unwrap();
    let mut native_names: Vec<&str> = native_attrs.iter().map(Attribute::name).collect();
    native_names.sort_unstable();
    assert_eq!(native_names, expected_sorted);
    for attr in &native_attrs {
        let (_, expected_value, expected_order) = fixture
            .entries
            .iter()
            .find(|(name, _, _)| name == attr.name())
            .unwrap();
        assert_eq!(attr.value().unwrap(), AttrValue::I64(*expected_value));
        assert_eq!(attr.creation_order(), *expected_order);
    }

    let by_name: Vec<String> = open_attrs_in_order(&file, dataset, IterationOrder::Name)
        .unwrap()
        .map(|item| item.unwrap().name().to_owned())
        .collect();
    assert_eq!(by_name, expected_sorted);

    match policy {
        CreationOrder::Untracked => {
            let err =
                open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder).unwrap_err();
            let Error::CreationOrderNotTracked(path) = err else {
                panic!("expected CreationOrderNotTracked, got {err:?}");
            };
            assert_eq!(path, if dataset { "data" } else { "" });
        }
        CreationOrder::Tracked | CreationOrder::Indexed => {
            let mut expected_by_creation = fixture.entries.clone();
            expected_by_creation.sort_by_key(|(_, _, order)| order.unwrap());

            source.clear();
            let creation_iter =
                open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder).unwrap();
            let open_reads = source.reads();
            for &direct_block in &fixture.direct_block_offsets {
                assert_eq!(reads_touching(&open_reads, direct_block), 0);
            }
            if policy == CreationOrder::Indexed
                && let (Some(name_btree), Some(creation_btree)) =
                    (fixture.name_btree_offset, fixture.creation_btree_offset)
            {
                assert!(reads_touching(&open_reads, creation_btree) > 0);
                assert_eq!(reads_touching(&open_reads, name_btree), 0);
            }

            let observed: Vec<(String, i64, Option<u16>)> = creation_iter
                .map(|item| {
                    let attr = item.unwrap();
                    let AttrValue::I64(value) = attr.value().unwrap() else {
                        panic!("expected I64 attribute value");
                    };
                    (attr.name().to_owned(), value, attr.creation_order())
                })
                .collect();
            assert_eq!(observed, expected_by_creation);
        }
    }

    file.close().unwrap();
}

#[test]
fn attrs_in_order_handles_v1_headers_and_rejects_creation_order() {
    let file = File::from_bytes(legacy_attributes::attrs()).unwrap();
    let root_names: Vec<String> = file
        .root()
        .attrs_in_order(IterationOrder::Name)
        .unwrap()
        .map(|item| {
            let attr = item.unwrap();
            assert_eq!(attr.creation_order(), None);
            attr.name().to_owned()
        })
        .collect();
    assert_eq!(root_names, vec!["file_type"]);
    let err = file
        .root()
        .attrs_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    let Error::CreationOrderNotTracked(root_path) = err else {
        panic!("expected CreationOrderNotTracked for v1 root, got {err:?}");
    };
    assert_eq!(root_path, "");

    let ds = file.dataset("data").unwrap();
    let ds_native: Vec<String> = ds
        .attrs()
        .unwrap()
        .map(|item| {
            let attr = item.unwrap();
            assert_eq!(attr.creation_order(), None);
            attr.name().to_owned()
        })
        .collect();
    let ds_by_name: Vec<String> = ds
        .attrs_in_order(IterationOrder::Name)
        .unwrap()
        .map(|item| item.unwrap().name().to_owned())
        .collect();
    assert_eq!(ds_native, vec!["description", "scale", "version"]);
    assert_eq!(ds_by_name, ds_native);
    let err = ds
        .attrs_in_order(IterationOrder::CreationOrder)
        .unwrap_err();
    let Error::CreationOrderNotTracked(ds_path) = err else {
        panic!("expected CreationOrderNotTracked for v1 dataset, got {err:?}");
    };
    assert_eq!(ds_path, "data");
    drop(ds);
    file.close().unwrap();
}

#[rstest]
fn attrs_in_order_handles_mixed_compact_and_dense_storage(#[values(false, true)] dataset: bool) {
    let compact_entries = [("c_zeta", 10i64, 5u16), ("c_alpha", 20, 1), ("c_mu", 30, 9)];
    let dense_entries = [
        ("d_omega", 40i64, 8u16),
        ("d_beta", 50, 2),
        ("d_gamma", 60, 6),
        ("d_delta", 70, 4),
    ];
    let bytes = build_mixed_compact_dense_image(&compact_entries, &dense_entries, dataset);
    let file = File::from_bytes(bytes).unwrap();
    let total = compact_entries.len() + dense_entries.len();

    let mut native = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    assert_eq!(native.len(), total);
    assert_eq!(native.size_hint(), (0, Some(total)));
    let forward_names: Vec<String> = native
        .by_ref()
        .map(|item| item.unwrap().name().to_owned())
        .collect();
    assert_fused_empty(&mut native);
    assert_eq!(&forward_names[..3], &["c_zeta", "c_alpha", "c_mu"]);
    let mut dense_tail = forward_names[3..].to_vec();
    dense_tail.sort();
    assert_eq!(dense_tail, vec!["d_beta", "d_delta", "d_gamma", "d_omega"]);

    let mut reversed_names: Vec<String> =
        open_attrs_in_order(&file, dataset, IterationOrder::Native)
            .unwrap()
            .rev()
            .map(|item| item.unwrap().name().to_owned())
            .collect();
    reversed_names.reverse();
    assert_eq!(reversed_names, forward_names);

    let mut interleaved = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    let mut from_front = Vec::new();
    let mut from_back = Vec::new();
    let mut take_front = true;
    while !interleaved.is_empty() {
        let remaining = interleaved.len() - 1;
        let attr = if take_front {
            interleaved.next().unwrap().unwrap()
        } else {
            interleaved.next_back().unwrap().unwrap()
        };
        assert_eq!(interleaved.len(), remaining);
        assert_eq!(interleaved.size_hint(), (0, Some(remaining)));
        if take_front {
            from_front.push(attr.name().to_owned());
        } else {
            from_back.push(attr.name().to_owned());
        }
        take_front = !take_front;
    }
    assert_fused_empty(&mut interleaved);
    from_back.reverse();
    from_front.extend(from_back);
    assert_eq!(from_front, forward_names);

    let by_name: Vec<String> = open_attrs_in_order(&file, dataset, IterationOrder::Name)
        .unwrap()
        .map(|item| item.unwrap().name().to_owned())
        .collect();
    assert_eq!(
        by_name,
        vec![
            "c_alpha", "c_mu", "c_zeta", "d_beta", "d_delta", "d_gamma", "d_omega",
        ]
    );

    let by_creation: Vec<(String, Option<u16>)> =
        open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder)
            .unwrap()
            .map(|item| {
                let attr = item.unwrap();
                (attr.name().to_owned(), attr.creation_order())
            })
            .collect();
    assert_eq!(
        by_creation,
        vec![
            ("c_alpha".into(), Some(1)),
            ("d_beta".into(), Some(2)),
            ("d_delta".into(), Some(4)),
            ("c_zeta".into(), Some(5)),
            ("d_gamma".into(), Some(6)),
            ("d_omega".into(), Some(8)),
            ("c_mu".into(), Some(9)),
        ]
    );
    file.close().unwrap();
}

#[rstest]
fn attrs_rejects_missing_or_out_of_range_dense_creation_order_metadata(
    #[values(false, true)] dataset: bool,
) {
    let only = [AttributeMessage {
        name: "only".into(),
        datatype: Datatype::i64(),
        dataspace: Dataspace::scalar(),
        raw_data: 1i64.to_le_bytes().to_vec(),
        datatype_location: DatatypeLocation::Inline,
    }];
    let order = DenseAttrCreationOrder::Tracked {
        indices: vec![0],
        max: 1,
        indexed: false,
    };

    let mut image = Image::starting_with(&V2Superblock::new(Widths::EIGHT).build());
    let (heap_addr, info) = append_dense_plan(&mut image, &only, order);
    let missing_creation = AttributeInfo::new(
        Width::Eight,
        Some(10),
        Some(heap_addr),
        Some(info.btree_name_index_address().unwrap().get()),
        CreationOrderIndex::Undefined,
    )
    .build();
    let file = File::from_bytes(finish_v2_image(
        image,
        HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER,
        vec![Message::new(MessageType::ATTRIBUTE_INFO, &missing_creation)],
        dataset,
    ))
    .unwrap();
    let err = open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::MissingDenseAttributeCreationOrderIndex)
        ),
        "{err:?}"
    );
    file.close().unwrap();

    let i64_bytes = format_private::serialize_datatype(&Datatype::i64()).unwrap();
    let overflow = RawAttribute::new(
        "overflow",
        &i64_bytes,
        &raw_dataspace::scalar(),
        &1i64.to_le_bytes(),
    )
    .flags(RawAttributeFlags::NONE)
    .build();
    let target = if dataset {
        DenseAttrTarget::Dataset
    } else {
        DenseAttrTarget::Root
    };
    let file = File::from_bytes(dense_attributes::raw_entries(
        target,
        HeaderFlags::TRACKS_CREATION_ORDER,
        Some(10),
        &[RawDenseAttributeEntry {
            name: "overflow",
            body: &overflow,
            creation_order: u32::from(u16::MAX) + 1,
        }],
    ))
    .unwrap();
    let err = open_attrs_in_order(&file, dataset, IterationOrder::CreationOrder).unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::AttributeCreationOrderOutOfRange(65_536))
        ),
        "{err:?}"
    );
    file.close().unwrap();
}

#[rstest]
#[case::empty(IteratorShapeCase::Empty)]
#[case::compact_native(IteratorShapeCase::Compact(IterationOrder::Native))]
#[case::compact_name(IteratorShapeCase::Compact(IterationOrder::Name))]
#[case::dense_native(IteratorShapeCase::Dense(IterationOrder::Native))]
#[case::dense_name_buffered(IteratorShapeCase::Dense(IterationOrder::Name))]
#[case::dense_creation_order(IteratorShapeCase::Dense(IterationOrder::CreationOrder))]
fn attrs_supports_double_ended_interleaved_and_fused_iteration(
    #[case] case: IteratorShapeCase,
    #[values(false, true)] dataset: bool,
) {
    fn assert_fused<T: FusedIterator>(_: &T) {}

    let (bytes, order, expected_count) = match case {
        IteratorShapeCase::Empty => {
            let mut builder = FileBuilder::new();
            builder.create_dataset("data").with_data::<i32>(&[1]);
            (builder.finish().unwrap(), IterationOrder::Native, 0usize)
        }
        IteratorShapeCase::Compact(order) => {
            let fixture = build_order_fixture(false, CreationOrder::Tracked, 6, dataset);
            (fixture.bytes, order, fixture.entries.len())
        }
        IteratorShapeCase::Dense(order) => {
            let fixture = build_order_fixture(true, CreationOrder::Indexed, 16, dataset);
            (fixture.bytes, order, fixture.entries.len())
        }
    };

    let file = File::from_bytes(bytes).unwrap();
    let mut forward = open_attrs_in_order(&file, dataset, order).unwrap();
    assert_fused(&forward);
    assert_eq!(forward.len(), expected_count);
    assert_eq!(forward.is_empty(), expected_count == 0);
    assert_eq!(forward.size_hint(), (0, Some(expected_count)));

    let mut forward_names = Vec::with_capacity(expected_count);
    while let Some(item) = forward.next() {
        forward_names.push(item.unwrap().name().to_owned());
        let remaining = expected_count - forward_names.len();
        assert_eq!(forward.len(), remaining);
        assert_eq!(forward.is_empty(), remaining == 0);
        assert_eq!(forward.size_hint(), (0, Some(remaining)));
    }
    assert_fused_empty(&mut forward);

    let mut reversed_names: Vec<String> = open_attrs_in_order(&file, dataset, order)
        .unwrap()
        .rev()
        .map(|item| item.unwrap().name().to_owned())
        .collect();
    reversed_names.reverse();
    assert_eq!(reversed_names, forward_names);

    let mut interleaved = open_attrs_in_order(&file, dataset, order).unwrap();
    let mut from_front = Vec::new();
    let mut from_back = Vec::new();
    let mut take_front = true;
    while !interleaved.is_empty() {
        let remaining = interleaved.len() - 1;
        let attr = if take_front {
            interleaved.next().unwrap().unwrap()
        } else {
            interleaved.next_back().unwrap().unwrap()
        };
        assert_eq!(interleaved.len(), remaining);
        assert_eq!(interleaved.size_hint(), (0, Some(remaining)));
        if take_front {
            from_front.push(attr.name().to_owned());
        } else {
            from_back.push(attr.name().to_owned());
        }
        take_front = !take_front;
    }
    assert_fused_empty(&mut interleaved);
    from_back.reverse();
    from_front.extend(from_back);
    assert_eq!(from_front, forward_names);
    file.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_yields_unsupported_datatypes_and_rejects_only_value(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let unsupported_specs = [
        (
            "u_compound",
            Datatype::Compound(
                CompoundType::new(
                    const { NonZeroU32::new(8).unwrap() },
                    vec![
                        CompoundMember::new(DatatypeMemberName::from(c"a"), 0, Datatype::i32()),
                        CompoundMember::new(DatatypeMemberName::from(c"b"), 4, Datatype::u32()),
                    ],
                )
                .unwrap(),
            ),
            vec![1, 0, 0, 0, 2, 0, 0, 0],
            1u16,
        ),
        (
            "u_array",
            Datatype::Array(ArrayType::new(Datatype::i32(), vec![2]).unwrap()),
            vec![3, 0, 0, 0, 4, 0, 0, 0],
            2u16,
        ),
        (
            "u_opaque",
            Datatype::Opaque(
                OpaqueType::new(const { NonZeroU32::new(3).unwrap() }, b"rgb".to_vec()).unwrap(),
            ),
            vec![10, 20, 30],
            3u16,
        ),
        (
            "u_wide_int",
            Datatype::FixedPoint(
                FixedPointType::new(9, DatatypeByteOrder::LittleEndian, false, 0, 72).unwrap(),
            ),
            vec![0, 0, 0, 0, 0, 0, 0, 0, 1],
            4u16,
        ),
        (
            "u_bf16",
            Datatype::FloatingPoint(
                FloatingPointType::builder()
                    .size(2)
                    .byte_order(DatatypeByteOrder::LittleEndian)
                    .mantissa_normalization(MantissaNormalization::ImpliedLeadingOne)
                    .sign_location(15)
                    .bit_offset(0)
                    .bit_precision(16)
                    .exponent_location(7)
                    .exponent_size(8)
                    .mantissa_location(0)
                    .mantissa_size(7)
                    .exponent_bias(127)
                    .build()
                    .unwrap(),
            ),
            vec![0x80, 0x3f],
            5u16,
        ),
    ];

    let mut entries = vec![(
        AttributeMessage {
            name: "before".into(),
            datatype: Datatype::i64(),
            dataspace: Dataspace::scalar(),
            raw_data: 11i64.to_le_bytes().to_vec(),
            datatype_location: DatatypeLocation::Inline,
        },
        0u16,
    )];
    for (name, dt, raw, order) in &unsupported_specs {
        entries.push((
            AttributeMessage {
                name: (*name).into(),
                datatype: dt.clone(),
                dataspace: Dataspace::scalar(),
                raw_data: raw.clone(),
                datatype_location: DatatypeLocation::Inline,
            },
            *order,
        ));
    }
    entries.push((
        AttributeMessage {
            name: "after".into(),
            datatype: Datatype::i64(),
            dataspace: Dataspace::scalar(),
            raw_data: 22i64.to_le_bytes().to_vec(),
            datatype_location: DatatypeLocation::Inline,
        },
        6u16,
    ));

    let (bytes, _, _) = build_v2_attrs_image(
        Image::starting_with(&V2Superblock::new(Widths::EIGHT).build()),
        &entries,
        CreationOrder::Indexed,
        dense,
        dataset,
    );
    let file = File::from_bytes(bytes).unwrap();
    let yielded: BTreeMap<String, Attribute> =
        open_attrs_in_order(&file, dataset, IterationOrder::Native)
            .unwrap()
            .map(|item| {
                let attr = item.unwrap();
                (attr.name().to_owned(), attr)
            })
            .collect();
    assert_eq!(yielded.len(), entries.len());
    assert_eq!(yielded["before"].value().unwrap(), AttrValue::I64(11));
    assert_eq!(yielded["before"].creation_order(), Some(0));
    assert_eq!(yielded["after"].value().unwrap(), AttrValue::I64(22));
    assert_eq!(yielded["after"].creation_order(), Some(6));
    for (name, expected_dt, expected_raw, expected_order) in &unsupported_specs {
        let attr = &yielded[*name];
        assert_eq!(attr.datatype(), expected_dt);
        assert_eq!(attr.dataspace(), &Dataspace::scalar());
        assert_eq!(attr.raw_data(), expected_raw.as_slice());
        assert_eq!(attr.creation_order(), Some(*expected_order));
        let err = attr.value().unwrap_err();
        let Error::AttributeDatatypeUnsupported {
            name: err_name,
            datatype: err_dt,
        } = err
        else {
            panic!("expected AttributeDatatypeUnsupported for {name}, got {err:?}");
        };
        assert_eq!(err_name, *name);
        assert_eq!(&err_dt, expected_dt);
    }
    file.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_isolates_corrupt_vlen_payloads_from_sibling_attributes(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let mut image = Image::starting_with(&V2Superblock::new(Widths::EIGHT).build());
    let gcol_addr = u64::try_from(image.append_aligned(
        &raw_global_heap::collection(&[RawHeapObject::new(1, b"valid")], Widths::EIGHT),
        8,
    ))
    .unwrap();
    let vlen_dt = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
    ));
    let payload_entries = [
        (
            AttributeMessage {
                name: "before".into(),
                datatype: Datatype::i64(),
                dataspace: Dataspace::scalar(),
                raw_data: 101i64.to_le_bytes().to_vec(),
                datatype_location: DatatypeLocation::Inline,
            },
            0u16,
        ),
        (
            AttributeMessage {
                name: "bad_vlen".into(),
                datatype: vlen_dt.clone(),
                dataspace: Dataspace::scalar(),
                raw_data: RawVlAddress::Eight(gcol_addr).descriptor(5, 99),
                datatype_location: DatatypeLocation::Inline,
            },
            1u16,
        ),
        (
            AttributeMessage {
                name: "bad_vlen_addr".into(),
                datatype: vlen_dt,
                dataspace: Dataspace::scalar(),
                raw_data: RawVlAddress::Eight(u64::MAX).descriptor(5, 1),
                datatype_location: DatatypeLocation::Inline,
            },
            2u16,
        ),
        (
            AttributeMessage {
                name: "after".into(),
                datatype: Datatype::i64(),
                dataspace: Dataspace::scalar(),
                raw_data: 202i64.to_le_bytes().to_vec(),
                datatype_location: DatatypeLocation::Inline,
            },
            3u16,
        ),
    ];
    let (payload_bytes, _, _) = build_v2_attrs_image(
        image,
        &payload_entries,
        CreationOrder::Untracked,
        dense,
        dataset,
    );
    let file = File::from_bytes(payload_bytes).unwrap();
    let by_name: BTreeMap<String, Attribute> =
        open_attrs_in_order(&file, dataset, IterationOrder::Native)
            .unwrap()
            .map(|item| {
                let attr = item.unwrap();
                (attr.name().to_owned(), attr)
            })
            .collect();
    assert_eq!(by_name.len(), 4);
    assert_eq!(by_name["before"].value().unwrap(), AttrValue::I64(101));
    assert_eq!(by_name["after"].value().unwrap(), AttrValue::I64(202));

    let err = by_name["bad_vlen"].value().unwrap_err();
    let Error::AttributeDecode { name, source } = err else {
        panic!("expected AttributeDecode for bad_vlen, got {err:?}");
    };
    assert_eq!(name, "bad_vlen");
    assert_eq!(
        source,
        FormatError::GlobalHeapObjectNotFound {
            collection_address: gcol_addr,
            index: 99,
        }
    );

    let err = by_name["bad_vlen_addr"].value().unwrap_err();
    let Error::AttributeDecode { name, source } = err else {
        panic!("expected AttributeDecode for bad_vlen_addr, got {err:?}");
    };
    assert_eq!(name, "bad_vlen_addr");
    assert!(matches!(source, FormatError::VlDataError(_)), "{source:?}");
    file.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_fuses_after_malformed_attribute_message_in_either_direction(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let i64_bytes = format_private::serialize_datatype(&Datatype::i64()).unwrap();
    let before = RawAttribute::new(
        "before",
        &i64_bytes,
        &raw_dataspace::scalar(),
        &1i64.to_le_bytes(),
    )
    .flags(RawAttributeFlags::NONE)
    .build();
    let broken = RawAttribute::new("broken", &[0xFF; 8], &raw_dataspace::scalar(), &[])
        .flags(RawAttributeFlags::NONE)
        .build();
    let after = RawAttribute::new(
        "after",
        &i64_bytes,
        &raw_dataspace::scalar(),
        &3i64.to_le_bytes(),
    )
    .flags(RawAttributeFlags::NONE)
    .build();
    let bytes = if dense {
        let target = if dataset {
            DenseAttrTarget::Dataset
        } else {
            DenseAttrTarget::Root
        };
        dense_attributes::raw_entries(
            target,
            HeaderFlags::default(),
            None,
            &[
                RawDenseAttributeEntry {
                    name: "before",
                    body: &before,
                    creation_order: 0,
                },
                RawDenseAttributeEntry {
                    name: "broken",
                    body: &broken,
                    creation_order: 1,
                },
                RawDenseAttributeEntry {
                    name: "after",
                    body: &after,
                    creation_order: 2,
                },
            ],
        )
    } else {
        finish_v2_image(
            Image::starting_with(&V2Superblock::new(Widths::EIGHT).build()),
            HeaderFlags::default(),
            vec![
                Message::new(MessageType::ATTRIBUTE, &before),
                Message::new(MessageType::ATTRIBUTE, &broken),
                Message::new(MessageType::ATTRIBUTE, &after),
            ],
            dataset,
        )
    };
    let file = File::from_bytes(bytes).unwrap();

    let mut forward = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    let first = forward.next().unwrap().unwrap();
    assert_eq!(first.name(), "before");
    assert_eq!(first.value().unwrap(), AttrValue::I64(1));
    let err = forward.next().unwrap().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::InvalidDatatypeMessageVersion(15))
        ),
        "{err:?}"
    );
    assert_fused_empty(&mut forward);

    let mut backward = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    let last = backward.next_back().unwrap().unwrap();
    assert_eq!(last.name(), "after");
    assert_eq!(last.value().unwrap(), AttrValue::I64(3));
    let err = backward.next_back().unwrap().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::InvalidDatatypeMessageVersion(15))
        ),
        "{err:?}"
    );
    assert_fused_empty(&mut backward);
    file.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_survives_staged_edits_and_in_place_append(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs-staged-append.h5");
    let attr_count = write_lifecycle_fixture(&path, dense);

    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    let mut ds_handle = file.dataset("data").unwrap();

    let mut seen = Vec::new();
    for (step, item) in open_attrs_in_order(&file, dataset, IterationOrder::Native)
        .unwrap()
        .enumerate()
    {
        let attr = item.unwrap();
        seen.push((attr.name().to_owned(), attr.value().unwrap()));
        if step == 0 {
            ds_handle.append(&[3i32, 4]).unwrap();
        } else if step == 1 {
            root.set_attr("staged_group_attr", AttrValue::I32(10))
                .unwrap();
            root.remove_attr("a_01").unwrap();
            root.create_group("staged_sub").unwrap();
            ds_handle
                .set_attr("staged_ds_attr", AttrValue::I32(20))
                .unwrap();
            ds_handle.remove_attr("a_01").unwrap();
            file.sync().unwrap();
        }
    }
    assert_eq!(seen.len(), attr_count);
    assert_eq!(ds_handle.read::<i32>().unwrap(), vec![1, 2, 3, 4]);
    file.discard_staged_edits().unwrap();

    drop(ds_handle);
    drop(root);
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_invalidates_and_fuses_on_file_commit(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs-commit-invalidation.h5");
    let _attr_count = write_lifecycle_fixture(&path, dense);

    let file = File::open_rw(&path).unwrap();
    for order in [IterationOrder::Native, IterationOrder::Name] {
        let mut front_iter = open_attrs_in_order(&file, dataset, order).unwrap();
        let mut back_iter = open_attrs_in_order(&file, dataset, order).unwrap();
        drop(front_iter.next().unwrap().unwrap());
        drop(back_iter.next_back().unwrap().unwrap());
        file.commit().unwrap();
        assert_attrs_invalidated_and_fused(&mut front_iter, false);
        assert_attrs_invalidated_and_fused(&mut back_iter, true);
    }
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn attrs_handles_rw_weak_close_strong_close_and_ro_weak_close(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs-close.h5");
    let attr_count = write_lifecycle_fixture(&path, dense);

    let rw_weak = File::open_rw(&path).unwrap();
    let mut weak_close_iter =
        open_attrs_in_order(&rw_weak, dataset, IterationOrder::Native).unwrap();
    drop(weak_close_iter.next().unwrap().unwrap());
    rw_weak.close_weak().unwrap();
    assert_attrs_invalidated_and_fused(&mut weak_close_iter, false);
    drop(weak_close_iter);

    let rw_strong = File::open_rw(&path).unwrap();
    let mut close_iter = open_attrs_in_order(&rw_strong, dataset, IterationOrder::Native).unwrap();
    drop(close_iter.next().unwrap().unwrap());
    rw_strong.close().unwrap();
    let step = close_iter.next();
    assert!(matches!(step, Some(Err(Error::FileClosed))), "{step:?}");
    assert_fused_empty(&mut close_iter);
    drop(close_iter);

    let ro = File::open(&path).unwrap();
    let mut ro_weak_iter = open_attrs_in_order(&ro, dataset, IterationOrder::Native).unwrap();
    drop(ro_weak_iter.next().unwrap().unwrap());
    ro.close_weak().unwrap();
    let remaining: Vec<Attribute> = ro_weak_iter.collect::<Result<_, _>>().unwrap();
    assert_eq!(remaining.len(), attr_count - 1);
    drop(remaining);
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn swmr_refresh_rejects_live_attrs_iterator_until_dropped(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs-swmr-refresh.h5");
    let _attr_count = write_lifecycle_fixture(&path, dense);

    let mut swmr = File::open_swmr_with_options(&path, FileAccessProperties::new()).unwrap();
    let swmr_iter = open_attrs_in_order(&swmr, dataset, IterationOrder::Native).unwrap();
    let err = swmr.refresh().unwrap_err();
    assert!(matches!(err, Error::HandlesOutstanding), "{err:?}");
    drop(swmr_iter);
    swmr.refresh().unwrap();
    swmr.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn attrs_rejects_uncommitted_and_discarded_staged_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs-staged-handles.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("existing").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    let pending_group = root.create_group("pending_group").unwrap();
    let pending_ds = root
        .create_dataset("pending_ds", |b| {
            b.with_data::<i32>(&[5]);
        })
        .unwrap();
    for order in [IterationOrder::Native, IterationOrder::Name] {
        let err = pending_group.attrs_in_order(order).unwrap_err();
        let Error::NotCommitted(group_path) = err else {
            panic!("expected NotCommitted for pending_group, got {err:?}");
        };
        assert_eq!(group_path, "pending_group");

        let err = pending_ds.attrs_in_order(order).unwrap_err();
        let Error::NotCommitted(ds_path) = err else {
            panic!("expected NotCommitted for pending_ds, got {err:?}");
        };
        assert_eq!(ds_path, "pending_ds");
    }

    root.delete("pending_group").unwrap();
    root.delete("pending_ds").unwrap();
    let err = pending_group.attrs().unwrap_err();
    let Error::CreationDiscarded(group_path) = err else {
        panic!("expected CreationDiscarded for pending_group, got {err:?}");
    };
    assert_eq!(group_path, "pending_group");

    let err = pending_ds.attrs().unwrap_err();
    let Error::CreationDiscarded(ds_path) = err else {
        panic!("expected CreationDiscarded for pending_ds, got {err:?}");
    };
    assert_eq!(ds_path, "pending_ds");

    drop(pending_group);
    drop(pending_ds);
    drop(root);
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn attrs_rejects_stale_dereferenced_object_handles_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("attrs-stale-refs.h5");
    let mut builder = FileBuilder::new();
    builder.create_group_with("target_group", |group| {
        group.set_attr("g_attr", AttrValue::I32(7));
    });
    builder
        .create_dataset("target_ds")
        .with_data::<i32>(&[1, 2])
        .set_attr("d_attr", AttrValue::I32(9));
    builder
        .create_dataset("refs")
        .with_path_references(&["target_group", "target_ds"]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let objects = file.dataset("refs").unwrap().dereference().unwrap();
    let Object::Group(ref_group) = &objects[0] else {
        panic!("expected Group, got {:?}", objects[0]);
    };
    let Object::Dataset(ref_ds) = &objects[1] else {
        panic!("expected Dataset, got {:?}", objects[1]);
    };
    assert_eq!(ref_group.attrs().unwrap().count(), 1);
    assert_eq!(ref_ds.attrs().unwrap().count(), 1);
    file.commit().unwrap();
    let err = ref_group.attrs().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    let err = ref_ds.attrs().unwrap_err();
    assert!(matches!(err, Error::StaleHandle), "{err:?}");
    drop(objects);
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
fn dense_vlen_attrs_listing_performs_zero_global_heap_reads(#[values(false, true)] dataset: bool) {
    let (bytes, expected) = build_dense_vlen_builder_image(256, dataset);
    let direct_blocks = direct_block_offsets(&bytes);
    let gcol_ranges = raw_global_heap::collection_ranges(&bytes, Widths::EIGHT);
    assert!(direct_blocks.len() > 1, "direct_blocks={direct_blocks:?}");
    assert!(gcol_ranges.len() > 1, "gcol_ranges={gcol_ranges:?}");

    let source = SharedSource::new(RecordingSource::new(MemorySource::new(bytes)));
    let file = File::from_source(source.clone()).unwrap();
    assert_eq!(file.metadata_cache_stats(), None);

    let expected_dt = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
    ));
    for order in [IterationOrder::Native, IterationOrder::Name] {
        source.clear();
        let mut names = Vec::with_capacity(expected.len());
        for item in open_attrs_in_order(&file, dataset, order).unwrap() {
            let attr = item.unwrap();
            assert_eq!(attr.datatype(), &expected_dt);
            assert_eq!(attr.dataspace(), &Dataspace::scalar());
            assert_eq!(attr.raw_data().len(), 16);
            assert_eq!(attr.creation_order(), None);
            names.push(attr.name().to_owned());
        }
        names.sort();
        assert_eq!(names, expected.keys().cloned().collect::<Vec<_>>());

        let reads = source.reads();
        for range in &gcol_ranges {
            assert_eq!(
                reads_overlapping(&reads, range.start, range.end),
                0,
                "listing in {order:?} must not read global heap collection {}..{}",
                range.start,
                range.end
            );
        }
    }

    file.close().unwrap();
}

#[rstest]
fn dense_native_attrs_reads_each_direct_block_and_global_heap_collection_once(
    #[values(false, true)] dataset: bool,
) {
    let (bytes, expected) = build_dense_vlen_builder_image(256, dataset);
    let direct_blocks = direct_block_offsets(&bytes);
    let gcol_ranges = raw_global_heap::collection_ranges(&bytes, Widths::EIGHT);
    assert!(direct_blocks.len() > 1, "direct_blocks={direct_blocks:?}");
    assert!(gcol_ranges.len() > 1, "gcol_ranges={gcol_ranges:?}");

    let source = SharedSource::new(RecordingSource::new(MemorySource::new(bytes)));
    let file = File::from_source(source.clone()).unwrap();
    assert_eq!(file.metadata_cache_stats(), None);

    source.clear();
    let mut observed = BTreeMap::new();
    for item in open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap() {
        let attr = item.unwrap();
        let AttrValue::VarLenString(text) = attr.value().unwrap() else {
            panic!("expected VarLenString for {}", attr.name());
        };
        assert!(observed.insert(attr.name().to_owned(), text).is_none());
    }
    assert_eq!(observed, expected);

    let reads = source.reads();
    for &direct_block in &direct_blocks {
        assert_eq!(
            reads_touching(&reads, direct_block),
            1,
            "direct block at {direct_block} should be read once"
        );
    }
    for range in &gcol_ranges {
        assert_eq!(
            reads_touching(&reads, range.start),
            1,
            "global heap collection header at {} should be walked once",
            range.start
        );
    }

    file.close().unwrap();
}

#[rstest]
fn dense_native_attrs_reads_committed_datatype_header_once_across_many_attributes(
    #[values(false, true)] dataset: bool,
) {
    const COUNT: usize = 256;

    let mut builder = FileBuilder::new();
    builder.commit_datatype("shared_i64", Datatype::i64());
    let mut expected = BTreeMap::new();
    if dataset {
        let ds = builder.create_dataset("data").with_data::<i32>(&[1]);
        for index in 0..COUNT {
            let name = format!("committed_{index:03}");
            let value = i64::try_from(index * 11 + 3).unwrap();
            ds.set_attr_committed(&name, AttrValue::I64(value), "shared_i64");
            expected.insert(name, value);
        }
    } else {
        for index in 0..COUNT {
            let name = format!("committed_{index:03}");
            let value = i64::try_from(index * 11 + 3).unwrap();
            builder.set_attr_committed(&name, AttrValue::I64(value), "shared_i64");
            expected.insert(name, value);
        }
    }
    let bytes = builder.finish().unwrap();
    let direct_blocks = direct_block_offsets(&bytes);
    assert!(direct_blocks.len() > 1, "direct_blocks={direct_blocks:?}");

    let source = SharedSource::new(RecordingSource::new(MemorySource::new(bytes.clone())));
    let file = File::from_source(source.clone()).unwrap();
    assert_eq!(file.metadata_cache_stats(), None);

    let all_ohdrs: Vec<u64> = test_bytes::signature_offsets(&bytes, object_header_v2::SIGNATURE)
        .into_iter()
        .map(|offset| u64::try_from(offset).unwrap())
        .collect();
    assert_eq!(
        all_ohdrs.len(),
        if dataset { 3 } else { 2 },
        "{all_ohdrs:?}"
    );

    let mut one_iter = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    source.clear();
    let first = one_iter.next().unwrap().unwrap();
    assert_eq!(first.datatype(), &Datatype::i64());
    let first_step_reads = source.reads();
    drop(first);
    drop(one_iter);

    let touched_ohdrs: Vec<u64> = all_ohdrs
        .into_iter()
        .filter(|&offset| reads_touching(&first_step_reads, offset) > 0)
        .collect();
    assert_eq!(touched_ohdrs.len(), 1, "{touched_ohdrs:?}");
    let committed_header = touched_ohdrs[0];
    let single_attr_header_reads = reads_touching(&first_step_reads, committed_header);
    assert!(single_attr_header_reads >= 1);

    source.clear();
    let mut observed = BTreeMap::new();
    for item in open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap() {
        let attr = item.unwrap();
        assert_eq!(attr.datatype(), &Datatype::i64());
        let AttrValue::I64(value) = attr.value().unwrap() else {
            panic!("expected I64 for {}", attr.name());
        };
        assert!(observed.insert(attr.name().to_owned(), value).is_none());
    }
    assert_eq!(observed, expected);

    let reads = source.reads();
    assert_eq!(
        reads_touching(&reads, committed_header),
        single_attr_header_reads,
        "committed datatype header at {committed_header} should be read only on the first attribute"
    );
    for &direct_block in &direct_blocks {
        assert_eq!(
            reads_touching(&reads, direct_block),
            1,
            "direct block at {direct_block} should be read once"
        );
    }

    file.close().unwrap();
}

#[rstest]
fn dense_native_attrs_resolves_multi_collection_vlen_array_without_thrashing(
    #[values(false, true)] dataset: bool,
) {
    let mut image = Image::starting_with(&V2Superblock::new(Widths::EIGHT).build());
    let first_gcol = u64::try_from(image.append_aligned(
        &raw_global_heap::collection(
            &[
                RawHeapObject::new(1, b"alpha"),
                RawHeapObject::new(2, b"beta"),
                RawHeapObject::new(3, b"gamma"),
            ],
            Widths::EIGHT,
        ),
        8,
    ))
    .unwrap();
    let second_gcol = u64::try_from(image.append_aligned(
        &raw_global_heap::collection(
            &[
                RawHeapObject::new(1, b"delta"),
                RawHeapObject::new(2, b"epsilon"),
            ],
            Widths::EIGHT,
        ),
        8,
    ))
    .unwrap();

    let vlen_dt = Datatype::VariableLength(VariableLengthType::String(
        VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
    ));
    let mut multi_raw = Vec::new();
    for (gcol, len, obj_idx) in [
        (first_gcol, 5u32, 1u32),
        (second_gcol, 5, 1),
        (first_gcol, 4, 2),
        (second_gcol, 7, 2),
        (first_gcol, 5, 3),
        (second_gcol, 5, 1),
    ] {
        multi_raw.extend_from_slice(&RawVlAddress::Eight(gcol).descriptor(len, obj_idx));
    }

    let mut entries = Vec::new();
    for index in 0..8usize {
        let (len, obj_idx) = match index % 3 {
            0 => (5u32, 1u32),
            1 => (4, 2),
            _ => (5, 3),
        };
        entries.push((
            AttributeMessage {
                name: format!("before_{index:02}"),
                datatype: vlen_dt.clone(),
                dataspace: Dataspace::scalar(),
                raw_data: RawVlAddress::Eight(first_gcol).descriptor(len, obj_idx),
                datatype_location: DatatypeLocation::Inline,
            },
            u16::try_from(index).unwrap(),
        ));
    }
    entries.push((
        AttributeMessage {
            name: "multi_array".into(),
            datatype: vlen_dt.clone(),
            dataspace: Dataspace::simple(vec![6], None).unwrap(),
            raw_data: multi_raw,
            datatype_location: DatatypeLocation::Inline,
        },
        8,
    ));
    for index in 0..4usize {
        let (len, obj_idx) = if index % 2 == 0 { (5u32, 1u32) } else { (4, 2) };
        entries.push((
            AttributeMessage {
                name: format!("after_{index:02}"),
                datatype: vlen_dt.clone(),
                dataspace: Dataspace::scalar(),
                raw_data: RawVlAddress::Eight(first_gcol).descriptor(len, obj_idx),
                datatype_location: DatatypeLocation::Inline,
            },
            u16::try_from(9 + index).unwrap(),
        ));
    }

    let (bytes, _, _) =
        build_v2_attrs_image(image, &entries, CreationOrder::Indexed, true, dataset);
    let source = SharedSource::new(RecordingSource::new(MemorySource::new(bytes)));
    let file = File::from_source(source.clone()).unwrap();
    assert_eq!(file.metadata_cache_stats(), None);

    let mut iter = open_attrs_in_order(&file, dataset, IterationOrder::Native).unwrap();
    let mut yielded_order = Vec::new();
    let mut multi_reads_first = None;
    let mut multi_reads_second = None;
    let mut after_reads_first = 0usize;
    let mut before_reads_first = 0usize;

    for item in iter.by_ref() {
        let attr = item.unwrap();
        let name = attr.name().to_owned();
        source.clear();
        let value = attr.value().unwrap();
        let reads = source.reads();
        if name == "multi_array" {
            assert_eq!(
                value,
                AttrValue::VarLenStringArray(vec![
                    "alpha".into(),
                    "delta".into(),
                    "beta".into(),
                    "epsilon".into(),
                    "gamma".into(),
                    "delta".into(),
                ])
            );
            multi_reads_first = Some(reads_touching(&reads, first_gcol));
            multi_reads_second = Some(reads_touching(&reads, second_gcol));
        } else if name.starts_with("before_") {
            before_reads_first += reads_touching(&reads, first_gcol);
            assert_eq!(reads_touching(&reads, second_gcol), 0);
        } else {
            after_reads_first += reads_touching(&reads, first_gcol);
            assert_eq!(reads_touching(&reads, second_gcol), 0);
        }
        yielded_order.push(name);
    }

    assert_eq!(yielded_order.len(), entries.len());
    assert_eq!(yielded_order[8], "multi_array");
    assert_eq!(before_reads_first, 1);
    assert_eq!(multi_reads_first, Some(1));
    assert_eq!(multi_reads_second, Some(1));
    assert_eq!(after_reads_first, 0);

    drop(iter);
    file.close().unwrap();
}

#[rstest]
#[case::native(CreationOrder::Untracked, IterationOrder::Native)]
#[case::tracked_creation_order(CreationOrder::Tracked, IterationOrder::CreationOrder)]
#[case::indexed_creation_order(CreationOrder::Indexed, IterationOrder::CreationOrder)]
fn dense_attrs_early_exit_reads_strictly_fewer_direct_blocks_than_full_scan(
    #[case] policy: CreationOrder,
    #[case] order: IterationOrder,
    #[values(false, true)] dataset: bool,
) {
    let fixture = build_order_fixture(true, policy, 256, dataset);
    assert!(
        fixture.direct_block_offsets.len() >= 4,
        "direct_blocks={}",
        fixture.direct_block_offsets.len()
    );

    let full_recording = SharedSource::new(RecordingSource::new(MemorySource::new(
        fixture.bytes.clone(),
    )));
    let full_counting = SharedSource::new(CountingSource::new(full_recording.clone()));
    let full_file = File::from_source(full_counting.clone()).unwrap();
    full_recording.clear();
    full_counting.reset();
    let full_attrs: Vec<(String, AttrValue, Option<u16>)> =
        open_attrs_in_order(&full_file, dataset, order)
            .unwrap()
            .map(|item| {
                let attr = item.unwrap();
                (
                    attr.name().to_owned(),
                    attr.value().unwrap(),
                    attr.creation_order(),
                )
            })
            .collect();
    let full_reads = full_counting.read_count();
    let full_bytes = full_counting.bytes_read();
    let full_blocks_touched =
        distinct_offsets_touched(&full_recording.reads(), &fixture.direct_block_offsets);
    assert_eq!(full_blocks_touched, fixture.direct_block_offsets.len());
    full_file.close().unwrap();

    for from_back in [false, true] {
        let early_recording = SharedSource::new(RecordingSource::new(MemorySource::new(
            fixture.bytes.clone(),
        )));
        let early_counting = SharedSource::new(CountingSource::new(early_recording.clone()));
        let early_file = File::from_source(early_counting.clone()).unwrap();
        early_recording.clear();
        early_counting.reset();
        let mut iter = open_attrs_in_order(&early_file, dataset, order).unwrap();
        let first = if from_back {
            iter.next_back().unwrap().unwrap()
        } else {
            iter.next().unwrap().unwrap()
        };
        let early_reads = early_counting.read_count();
        let early_bytes = early_counting.bytes_read();
        let early_blocks_touched =
            distinct_offsets_touched(&early_recording.reads(), &fixture.direct_block_offsets);
        let expected = if from_back {
            full_attrs.last().unwrap()
        } else {
            &full_attrs[0]
        };
        assert_eq!(
            (
                first.name().to_owned(),
                first.value().unwrap(),
                first.creation_order()
            ),
            *expected
        );
        assert_eq!(early_blocks_touched, 1);
        assert!(early_blocks_touched < full_blocks_touched);
        assert!(early_reads < full_reads);
        assert!(early_bytes < full_bytes);
        drop(first);
        drop(iter);
        early_file.close().unwrap();
    }
}

#[derive(Clone, Copy)]
enum IteratorShapeCase {
    Compact(IterationOrder),
    Dense(IterationOrder),
    Empty,
}

struct OrderFixture {
    bytes: Vec<u8>,
    entries: Vec<(String, i64, Option<u16>)>,
    direct_block_offsets: Vec<u64>,
    name_btree_offset: Option<u64>,
    creation_btree_offset: Option<u64>,
}

fn open_attrs_in_order(file: &File, dataset: bool, order: IterationOrder) -> Result<Attrs, Error> {
    if dataset {
        file.dataset("data").unwrap().attrs_in_order(order)
    } else {
        file.root().attrs_in_order(order)
    }
}

fn assert_attrs_invalidated_and_fused(attrs: &mut Attrs, from_back: bool) {
    let step = if from_back {
        attrs.next_back()
    } else {
        attrs.next()
    };
    assert!(
        matches!(step, Some(Err(Error::IteratorInvalidated))),
        "{step:?}"
    );
    assert_fused_empty(attrs);
}

fn assert_fused_empty(attrs: &mut Attrs) {
    assert_eq!(attrs.len(), 0);
    assert!(attrs.is_empty());
    assert_eq!(attrs.size_hint(), (0, Some(0)));
    assert!(attrs.next().is_none());
    assert!(attrs.next().is_none());
    assert!(attrs.next_back().is_none());
}

fn reads_touching(reads: &[(u64, usize)], target: u64) -> usize {
    reads
        .iter()
        .filter(|&&(offset, len)| {
            offset <= target && target < offset.saturating_add(u64::try_from(len).unwrap())
        })
        .count()
}

fn reads_overlapping(reads: &[(u64, usize)], start: u64, end: u64) -> usize {
    reads
        .iter()
        .filter(|&&(offset, len)| {
            let read_end = offset.saturating_add(u64::try_from(len).unwrap());
            offset < end && start < read_end
        })
        .count()
}

fn distinct_offsets_touched(reads: &[(u64, usize)], offsets: &[u64]) -> usize {
    offsets
        .iter()
        .filter(|&&offset| reads_touching(reads, offset) > 0)
        .count()
}

fn direct_block_offsets(bytes: &[u8]) -> Vec<u64> {
    test_bytes::signature_offsets(bytes, DIRECT_BLOCK_SIGNATURE)
        .into_iter()
        .map(|offset| u64::try_from(offset).unwrap())
        .collect()
}

fn build_dense_vlen_builder_image(
    count: usize,
    dataset: bool,
) -> (Vec<u8>, BTreeMap<String, String>) {
    let entries: Vec<(String, String)> = (0..count)
        .map(|index| {
            (
                format!("vlen_{index:03}"),
                format!("payload_{index:03}_utf8_\u{03b1}_{:024}", index * 17),
            )
        })
        .collect();
    let mut builder = FileBuilder::new();
    if dataset {
        let ds = builder.create_dataset("data").with_data::<i32>(&[1]);
        for (name, value) in &entries {
            ds.set_attr(name, AttrValue::VarLenString(value.clone()));
        }
    } else {
        for (name, value) in &entries {
            builder.set_attr(name, AttrValue::VarLenString(value.clone()));
        }
    }
    (builder.finish().unwrap(), entries.into_iter().collect())
}

fn write_lifecycle_fixture(path: &Path, dense: bool) -> usize {
    let attr_count = if dense { 16usize } else { 4usize };
    let mut builder = FileBuilder::new();
    builder.with_libver_bounds(LibVer::V110, LibVer::V110);
    for index in 0..attr_count {
        builder.set_attr(
            &format!("a_{index:02}"),
            AttrValue::I64(i64::try_from(index).unwrap()),
        );
    }
    let ds = builder
        .create_dataset("data")
        .with_data::<i32>(&[1, 2])
        .with_shape(&[2])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    for index in 0..attr_count {
        ds.set_attr(
            &format!("a_{index:02}"),
            AttrValue::I64(i64::try_from(index).unwrap()),
        );
    }
    builder.write(path).unwrap();
    assert_eq!(
        fractal_heap::has_fractal_heap(&fs::read(path).unwrap()),
        dense
    );
    attr_count
}

fn build_order_fixture(
    dense: bool,
    policy: CreationOrder,
    count: usize,
    dataset: bool,
) -> OrderFixture {
    let tracked = policy != CreationOrder::Untracked;
    let mut messages = Vec::with_capacity(count);
    let mut entries = Vec::with_capacity(count);
    for index in 0..count {
        let name = format!("attr_{:03}", (index * 37 + 11) % count);
        let value = i64::try_from(index * 5).unwrap();
        let creation_index = u16::try_from((count - index) * 2).unwrap();
        messages.push((
            AttributeMessage {
                name: name.clone(),
                datatype: Datatype::i64(),
                dataspace: Dataspace::scalar(),
                raw_data: value.to_le_bytes().to_vec(),
                datatype_location: DatatypeLocation::Inline,
            },
            creation_index,
        ));
        entries.push((name, value, tracked.then_some(creation_index)));
    }
    let (bytes, name_btree_offset, creation_btree_offset) = build_v2_attrs_image(
        Image::starting_with(&V2Superblock::new(Widths::EIGHT).build()),
        &messages,
        policy,
        dense,
        dataset,
    );
    let direct_block_offsets = direct_block_offsets(&bytes);
    OrderFixture {
        bytes,
        entries,
        direct_block_offsets,
        name_btree_offset,
        creation_btree_offset,
    }
}

fn build_mixed_compact_dense_image(
    compact: &[(&str, i64, u16)],
    dense: &[(&str, i64, u16)],
    dataset: bool,
) -> Vec<u8> {
    let mut image = Image::starting_with(&V2Superblock::new(Widths::EIGHT).build());
    let dense_messages: Vec<AttributeMessage> = dense
        .iter()
        .map(|&(name, value, _)| AttributeMessage {
            name: name.into(),
            datatype: Datatype::i64(),
            dataspace: Dataspace::scalar(),
            raw_data: value.to_le_bytes().to_vec(),
            datatype_location: DatatypeLocation::Inline,
        })
        .collect();
    let max_order = compact
        .iter()
        .chain(dense.iter())
        .map(|&(_, _, order)| order)
        .max()
        .unwrap_or(0)
        + 1;
    let (_, info) = append_dense_plan(
        &mut image,
        &dense_messages,
        DenseAttrCreationOrder::Tracked {
            indices: dense.iter().map(|&(_, _, order)| order).collect(),
            max: max_order,
            indexed: true,
        },
    );
    let i64_bytes = format_private::serialize_datatype(&Datatype::i64()).unwrap();
    let mut messages = vec![Message::new(
        MessageType::ATTRIBUTE_INFO,
        &info.to_bytes().unwrap(),
    )];
    for &(name, value, order) in compact {
        let body = RawAttribute::new(
            name,
            &i64_bytes,
            &raw_dataspace::scalar(),
            &value.to_le_bytes(),
        )
        .flags(RawAttributeFlags::NONE)
        .build();
        messages.push(Message::new(MessageType::ATTRIBUTE, &body).with_creation_order(order));
    }
    finish_v2_image(
        image,
        HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER,
        messages,
        dataset,
    )
}

fn build_v2_attrs_image(
    mut image: Image,
    entries: &[(AttributeMessage, u16)],
    policy: CreationOrder,
    dense: bool,
    dataset: bool,
) -> (Vec<u8>, Option<u64>, Option<u64>) {
    let flags = match policy {
        CreationOrder::Untracked => HeaderFlags::default(),
        CreationOrder::Tracked => HeaderFlags::TRACKS_CREATION_ORDER,
        CreationOrder::Indexed => {
            HeaderFlags::TRACKS_CREATION_ORDER | HeaderFlags::INDEXES_CREATION_ORDER
        }
    };
    let max_order = entries.iter().map(|(_, order)| *order).max().unwrap_or(0) + 1;
    if dense {
        let messages: Vec<AttributeMessage> = entries.iter().map(|(msg, _)| msg.clone()).collect();
        let order = if policy == CreationOrder::Untracked {
            DenseAttrCreationOrder::Untracked
        } else {
            DenseAttrCreationOrder::Tracked {
                indices: entries.iter().map(|(_, order)| *order).collect(),
                max: max_order,
                indexed: policy == CreationOrder::Indexed,
            }
        };
        let (_, info) = append_dense_plan(&mut image, &messages, order);
        let name_btree = info.btree_name_index_address().map(RelativeAddress::get);
        let creation_btree = info
            .creation_order_index()
            .defined_address()
            .map(RelativeAddress::get);
        let bytes = finish_v2_image(
            image,
            flags,
            vec![Message::new(
                MessageType::ATTRIBUTE_INFO,
                &info.to_bytes().unwrap(),
            )],
            dataset,
        );
        return (bytes, name_btree, creation_btree);
    }

    let attr_messages = entries.iter().map(|(attr, order)| {
        let dt = format_private::serialize_datatype(&attr.datatype).unwrap();
        let body = RawAttribute::new(&attr.name, &dt, &raw_dataspace::scalar(), &attr.raw_data)
            .flags(RawAttributeFlags::NONE)
            .build();
        Message::new(MessageType::ATTRIBUTE, &body).with_creation_order(*order)
    });
    let info_msg = match policy {
        CreationOrder::Untracked => None,
        CreationOrder::Tracked => Some(
            AttributeInfo::new(
                Width::Eight,
                Some(max_order),
                None,
                None,
                CreationOrderIndex::Absent,
            )
            .build(),
        ),
        CreationOrder::Indexed => Some(
            AttributeInfo::new(
                Width::Eight,
                Some(max_order),
                None,
                None,
                CreationOrderIndex::Undefined,
            )
            .build(),
        ),
    }
    .map(|body| Message::new(MessageType::ATTRIBUTE_INFO, &body));
    let bytes = finish_v2_image(
        image,
        flags,
        info_msg.into_iter().chain(attr_messages).collect(),
        dataset,
    );
    (bytes, None, None)
}

fn append_dense_plan(
    image: &mut Image,
    messages: &[AttributeMessage],
    order: DenseAttrCreationOrder,
) -> (u64, AttributeInfoMessage) {
    let plan = format_private::dense_attrs_plan(messages, order).unwrap();
    let heap_addr = u64::try_from(image.as_bytes().len()).unwrap();
    let blob = plan.build(RelativeAddress::new(heap_addr)).unwrap();
    image.append(&blob.blob);
    (heap_addr, blob.attribute_info)
}

fn finish_v2_image(
    mut image: Image,
    flags: HeaderFlags,
    target_messages: Vec<Message>,
    dataset: bool,
) -> Vec<u8> {
    let mut dataset_header = V2Header::new()
        .flags(if dataset {
            flags | HeaderFlags::CHUNK_SIZE_WIDTH
        } else {
            HeaderFlags::CHUNK_SIZE_WIDTH
        })
        .message(Message::new(
            MessageType::DATASPACE,
            &raw_dataspace::scalar(),
        ))
        .message(Message::new(MessageType::DATATYPE, &raw_datatype::f64_le()))
        .message(Message::new(
            MessageType::DATA_LAYOUT,
            &data_layout::compact(&1.0f64.to_le_bytes()),
        ));
    if dataset {
        dataset_header = dataset_header.messages(target_messages.clone());
    }
    let dataset_addr = u64::try_from(image.append(&dataset_header.build())).unwrap();

    let mut root_header = V2Header::new()
        .flags(if dataset {
            HeaderFlags::CHUNK_SIZE_WIDTH
        } else {
            flags | HeaderFlags::CHUNK_SIZE_WIDTH
        })
        .message(Message::new(
            MessageType::LINK_INFO,
            &LinkInfoBody::new(
                link_info::Width::Eight,
                None,
                None,
                None,
                link_info::CreationIndex::Absent,
            )
            .unwrap()
            .build(),
        ))
        .message(Message::new(
            MessageType::LINK,
            &HardLink::new("data", dataset_addr).build(Widths::EIGHT),
        ));
    if !dataset {
        root_header = root_header.messages(target_messages);
    }
    let root_addr = u64::try_from(image.append(&root_header.build())).unwrap();

    let eof = u64::try_from(image.as_bytes().len()).unwrap();
    image.place(
        0,
        &V2Superblock::new(Widths::EIGHT)
            .root_header_address(root_addr)
            .eof_address(eof)
            .build(),
    );
    image.build()
}
