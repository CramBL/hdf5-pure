use ::test_util::attribute::Attribute as RawAttribute;
use ::test_util::dataspace as raw_dataspace;
use ::test_util::global_heap::{self as raw_global_heap, Object as RawHeapObject};
use ::test_util::image::Image;
use ::test_util::link_info::{self as raw_link_info, Body as RawLinkInfoBody};
use ::test_util::object_header::v2::Header as V2Header;
use ::test_util::object_header::{Message as RawMessage, MessageType as RawMessageType};
use ::test_util::superblock::v2::Superblock as V2Superblock;
use ::test_util::variable_length_descriptor::Address as RawVlAddress;
use ::test_util::widths::Widths;
use hdf5_pure_core::{
    CharacterSet, Datatype, DatatypeByteOrder, StringPadding, VariableLengthStringType,
    VariableLengthType,
};
use hdf5_pure_format::__private as format_private;
use hdf5_pure_metadata::__private::global_heap::CachedGlobalHeapCollection;
use rstest::rstest;
use test_util_io::{CountingSource, MemorySource, SharedSource};

use super::super::*;
use crate::FileBuilder;
use crate::reader::session_observer;
use crate::reader::test_util as reader_test_util;
use crate::writer::FileBuilderExt as _;

/// The attributes yielded for one owner.
struct OwnerAttrs {
    owner: &'static str,
    attributes: BTreeMap<String, Attribute>,
}

/// One written file: its bytes, and the attributes read back from each owner.
struct AttrFile {
    /// The file as written, so a test can assert which storage form it got.
    bytes: Vec<u8>,
    owners: Vec<OwnerAttrs>,
}

fn collect_owner_attrs(attrs: Attrs) -> BTreeMap<String, Attribute> {
    attrs
        .map(|attr| {
            let attr = attr.unwrap();
            (attr.name().to_owned(), attr)
        })
        .collect()
}

/// Writes the same attributes on the root and dataset and opens them through `attrs()`.
fn owner_attrs(values: &[(&str, AttrValue)], verbatim: &[AttributeMessage]) -> AttrFile {
    let mut b = FileBuilder::new();
    for (name, value) in values {
        b.set_attr(name, value.clone());
    }
    for message in verbatim {
        b.set_attr_verbatim(message.clone(), None);
    }
    {
        let ds = b.create_dataset("data").with_data::<f64>(&[1.0]);
        for (name, value) in values {
            ds.set_attr(name, value.clone());
        }
        for message in verbatim {
            ds.set_attr_verbatim(message.clone(), None);
        }
    }
    let bytes = b.finish().unwrap();
    let file = File::from_bytes(bytes.clone()).unwrap();
    let root = file.root();
    let dataset = file.dataset("data").unwrap();
    AttrFile {
        bytes,
        owners: vec![
            OwnerAttrs {
                owner: "root group",
                attributes: collect_owner_attrs(root.attrs().unwrap()),
            },
            OwnerAttrs {
                owner: "dataset",
                attributes: collect_owner_attrs(dataset.attrs().unwrap()),
            },
        ],
    }
}

// Both integer attributes decode to `I32`, despite different byte orders.
#[test]
fn attribute_datatype_reports_the_byte_order_value_normalizes() {
    let be = AttributeMessage {
        name: "be".into(),
        datatype: Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::BigEndian, true, 0, 32).unwrap(),
        ),
        dataspace: Dataspace::scalar(),
        raw_data: (-7i32).to_be_bytes().to_vec(),
        datatype_location: hdf5_pure_format::__private::DatatypeLocation::Inline,
    };

    for c in owner_attrs(&[("count", AttrValue::I32(-7))], core::slice::from_ref(&be)).owners {
        let count = &c.attributes["count"];
        assert_eq!(
            count.value().unwrap(),
            AttrValue::I32(-7),
            "{}: the value keeps the width the attribute was written at",
            c.owner
        );
        let Datatype::FixedPoint(numeric) = count.datatype() else {
            panic!(
                "{}: expected a fixed-point datatype, got {:?}",
                c.owner,
                count.datatype()
            );
        };
        assert_eq!(
            (numeric.size().get(), numeric.layout().signed()),
            (4, true),
            "{}: the datatype must report the width on disk",
            c.owner
        );

        let be_attr = &c.attributes["be"];
        assert_eq!(
            be_attr.value().unwrap(),
            AttrValue::I32(-7),
            "{}: a big-endian attribute decodes to the value it holds",
            c.owner
        );
        let Datatype::FixedPoint(numeric) = be_attr.datatype() else {
            panic!(
                "{}: expected a fixed-point datatype, got {:?}",
                c.owner,
                be_attr.datatype()
            );
        };
        assert_eq!(
            numeric.byte_order(),
            DatatypeByteOrder::BigEndian,
            "{}: the datatype is the only record of the byte order",
            c.owner
        );
    }
}

#[test]
fn attrs_yields_opaque_attribute_and_value_rejects_unsupported_datatype() {
    let opaque = Datatype::Opaque(
        hdf5_pure_core::OpaqueType::new(const { NonZeroU32::new(3).unwrap() }, b"rgb".to_vec())
            .unwrap(),
    );
    let raw = AttributeMessage {
        name: "raw".into(),
        datatype: opaque.clone(),
        dataspace: Dataspace::scalar(),
        raw_data: vec![1, 2, 3],
        datatype_location: hdf5_pure_format::__private::DatatypeLocation::Inline,
    };

    for c in owner_attrs(&[("count", AttrValue::I32(1))], core::slice::from_ref(&raw)).owners {
        let raw_attr = &c.attributes["raw"];
        assert_eq!(raw_attr.datatype(), &opaque, "{}", c.owner);
        assert_eq!(raw_attr.dataspace(), &Dataspace::scalar(), "{}", c.owner);
        assert_eq!(raw_attr.raw_data(), [1, 2, 3], "{}", c.owner);
        let Error::AttributeDatatypeUnsupported { name, datatype } = raw_attr.value().unwrap_err()
        else {
            panic!("{}: expected AttributeDatatypeUnsupported", c.owner);
        };
        assert_eq!(name, "raw");
        assert_eq!(datatype, opaque);
        assert_eq!(
            c.attributes["count"].value().unwrap(),
            AttrValue::I32(1),
            "{}: the attribute beside it must still decode",
            c.owner
        );
    }
}

#[test]
fn an_attribute_too_wide_to_decode_is_rejected_by_value_rather_than_truncated() {
    let wide = Datatype::FixedPoint(
        FixedPointType::new(9, DatatypeByteOrder::LittleEndian, false, 0, 72).unwrap(),
    );
    // 2^64 exactly, so every one of the low 64 bits is zero.
    let mut raw_data = vec![0u8; 9];
    raw_data[8] = 1;
    let huge = AttributeMessage {
        name: "huge".into(),
        datatype: wide.clone(),
        dataspace: Dataspace::scalar(),
        raw_data: raw_data.clone(),
        datatype_location: hdf5_pure_format::__private::DatatypeLocation::Inline,
    };

    for c in owner_attrs(
        &[("count", AttrValue::I32(1))],
        core::slice::from_ref(&huge),
    )
    .owners
    {
        let huge_attr = &c.attributes["huge"];
        assert_eq!(huge_attr.datatype(), &wide, "{}", c.owner);
        assert_eq!(huge_attr.dataspace(), &Dataspace::scalar(), "{}", c.owner);
        assert_eq!(huge_attr.raw_data(), raw_data.as_slice(), "{}", c.owner);
        let Error::AttributeDatatypeUnsupported { name, datatype } = huge_attr.value().unwrap_err()
        else {
            panic!(
                "{}: expected AttributeDatatypeUnsupported instead of truncating 2^64",
                c.owner
            );
        };
        assert_eq!(name, "huge");
        assert_eq!(datatype, wide);
        assert_eq!(
            c.attributes["count"].value().unwrap(),
            AttrValue::I32(1),
            "{}: the attribute beside it must still decode",
            c.owner
        );
    }
}

// Twelve attributes force dense storage, confirmed by the fractal-heap signature.
#[test]
fn attrs_covers_dense_attribute_storage_datatypes_and_values() {
    let names: Vec<String> = (0..12).map(|i| format!("a{i:02}")).collect();
    let values: Vec<(&str, AttrValue)> = names
        .iter()
        .zip(0..)
        .map(|(n, i)| (n.as_str(), AttrValue::I32(i)))
        .collect();

    let f = owner_attrs(&values, &[]);
    assert!(
        f.bytes.windows(4).any(|w| w == b"FRHP"),
        "the fixture must really use dense storage, or this test proves \
         nothing beyond the compact path the other tests already cover"
    );

    for c in f.owners {
        assert_eq!(
            c.attributes.len(),
            names.len(),
            "{}: every attribute in the heap must be reported, got {:?}",
            c.owner,
            c.attributes.keys().collect::<Vec<_>>()
        );
        for (index, name) in names.iter().enumerate() {
            let attr = &c.attributes[name];
            assert!(
                matches!(
                    attr.datatype(),
                    Datatype::FixedPoint(numeric) if numeric.size().get() == 4
                ),
                "{}: {name} must keep its 4-byte width through the heap, got {:?}",
                c.owner,
                attr.datatype()
            );
            assert_eq!(
                attr.value().unwrap(),
                AttrValue::I32(i32::try_from(index).unwrap()),
                "{}: {name} value",
                c.owner
            );
        }
    }
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn non_vlen_attribute_value_acquires_zero_session_locks_and_rejects_closed_file(
    #[case] dense: bool,
    #[values(false, true)] dataset: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("non-vlen-lock-free.h5");
    let count = if dense { 12 } else { 2 };
    let mut builder = FileBuilder::new();
    for index in 0..count {
        builder.set_attr(&format!("a{index:02}"), AttrValue::I64(index));
    }
    builder.set_attr("label", AttrValue::String("fixed-inline".into()));
    let ds = builder.create_dataset("data").with_data::<i32>(&[1, 2]);
    for index in 0..count {
        ds.set_attr(&format!("a{index:02}"), AttrValue::I64(index));
    }
    ds.set_attr("label", AttrValue::String("fixed-inline".into()));
    builder.write(&path).unwrap();

    let file = reader_test_util::open_rw(&path).unwrap();
    let numeric = if dataset {
        file.dataset("data").unwrap().attr("a01").unwrap().unwrap()
    } else {
        file.root().attr("a01").unwrap().unwrap()
    };
    let text = if dataset {
        file.dataset("data")
            .unwrap()
            .attr("label")
            .unwrap()
            .unwrap()
    } else {
        file.root().attr("label").unwrap().unwrap()
    };

    let (numeric_value, numeric_acquisitions) =
        session_observer::observe_acquisitions(|_| {}, || numeric.value());
    assert_eq!(numeric_acquisitions, 0);
    assert_eq!(numeric_value.unwrap(), AttrValue::I64(1));

    let (text_value, text_acquisitions) =
        session_observer::observe_acquisitions(|_| {}, || text.value());
    assert_eq!(text_acquisitions, 0);
    assert_eq!(
        text_value.unwrap(),
        AttrValue::String("fixed-inline".into())
    );

    file.root().set_attr("staged", AttrValue::I32(9)).unwrap();
    file.commit().unwrap();
    let (after_commit, after_commit_acquisitions) =
        session_observer::observe_acquisitions(|_| {}, || numeric.value());
    assert_eq!(after_commit_acquisitions, 0);
    assert_eq!(after_commit.unwrap(), AttrValue::I64(1));

    file.close().unwrap();
    let err = numeric.value().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");
    let err = text.value().unwrap_err();
    assert!(matches!(err, Error::FileClosed), "{err:?}");

    drop(numeric);
    drop(text);
    dir.close().unwrap();
}

#[test]
fn vlen_attribute_value_reuses_shared_global_heap_cache_and_falls_back_across_collections() {
    let widths = Widths::EIGHT;
    let mut image = Image::starting_with(&[0; 48]);

    let first_collection = raw_global_heap::collection(
        &[
            RawHeapObject::new(1, b"first"),
            RawHeapObject::new(2, b"second"),
        ],
        widths,
    );
    let first_collection_addr = image.append_aligned(&first_collection, 8) as u64;

    let second_collection = raw_global_heap::collection(&[RawHeapObject::new(1, b"third")], widths);
    let second_collection_addr = image.append_aligned(&second_collection, 8) as u64;

    let vlen_dt =
        format_private::serialize_datatype(&Datatype::VariableLength(VariableLengthType::String(
            VariableLengthStringType::new(StringPadding::NullTerminate, CharacterSet::Utf8),
        )))
        .unwrap();
    let scalar_space = raw_dataspace::scalar();
    let array_space = raw_dataspace::VersionTwo::simple(widths, &[2], None).build();

    let desc_first = RawVlAddress::Eight(first_collection_addr).descriptor(5, 1);
    let desc_second = RawVlAddress::Eight(first_collection_addr).descriptor(6, 2);
    let mut desc_multi = RawVlAddress::Eight(first_collection_addr).descriptor(5, 1);
    desc_multi.extend_from_slice(&RawVlAddress::Eight(second_collection_addr).descriptor(5, 1));

    let attr_one = RawAttribute::new("s1", &vlen_dt, &scalar_space, &desc_first).build();
    let attr_two = RawAttribute::new("s2", &vlen_dt, &scalar_space, &desc_second).build();
    let attr_multi = RawAttribute::new("multi", &vlen_dt, &array_space, &desc_multi).build();

    let root_header = V2Header::new()
        .message(RawMessage::new(
            RawMessageType::LINK_INFO,
            &RawLinkInfoBody::new(
                raw_link_info::Width::Eight,
                None,
                None,
                None,
                raw_link_info::CreationIndex::Absent,
            )
            .unwrap()
            .build(),
        ))
        .message(RawMessage::new(RawMessageType::ATTRIBUTE, &attr_one))
        .message(RawMessage::new(RawMessageType::ATTRIBUTE, &attr_two))
        .message(RawMessage::new(RawMessageType::ATTRIBUTE, &attr_multi))
        .build();
    let root_addr = image.append(&root_header) as u64;

    let eof = image.as_bytes().len() as u64;
    image.place(
        0,
        &V2Superblock::new(widths)
            .root_header_address(root_addr)
            .eof_address(eof)
            .build(),
    );

    let counts = SharedSource::new(CountingSource::new(MemorySource::new(image.build())));
    let file = File::from_source(counts.clone()).unwrap();
    let cache = Shared::new(CachedState::<CachedGlobalHeapCollection>::empty());

    let (stored_s1, stored_s2, stored_multi, committed) = file
        .root()
        .with_header(|section, header| {
            Ok((
                section.find_attribute(header, "s1")?.unwrap(),
                section.find_attribute(header, "s2")?.unwrap(),
                section.find_attribute(header, "multi")?.unwrap(),
                section.revisions().committed,
            ))
        })
        .unwrap();

    let a1 = Attribute::with_global_heap_cache(
        Shared::clone(&file.inner),
        stored_s1,
        committed,
        Some(Shared::clone(&cache)),
    );
    let a2 = Attribute::with_global_heap_cache(
        Shared::clone(&file.inner),
        stored_s2,
        committed,
        Some(Shared::clone(&cache)),
    );
    let multi = Attribute::with_global_heap_cache(
        Shared::clone(&file.inner),
        stored_multi,
        committed,
        Some(Shared::clone(&cache)),
    );

    let before_a1 = counts.read_count();
    assert_eq!(a1.value().unwrap(), AttrValue::VarLenString("first".into()));
    let reads_a1 = counts.read_count() - before_a1;
    assert!(reads_a1 >= 2);
    assert!(cache.is_some());

    let before_a2 = counts.read_count();
    assert_eq!(
        a2.value().unwrap(),
        AttrValue::VarLenString("second".into())
    );
    let reads_a2 = counts.read_count() - before_a2;
    assert_eq!(reads_a2, 1);

    let before_multi = counts.read_count();
    assert_eq!(
        multi.value().unwrap(),
        AttrValue::VarLenStringArray(vec!["first".into(), "third".into()])
    );
    let reads_multi = counts.read_count() - before_multi;
    assert!(reads_multi >= 4);
    assert_eq!(
        cache.read_with_at(committed, |cached| cached.address().get()),
        Some(first_collection_addr)
    );

    drop(a1);
    drop(a2);
    drop(multi);
    file.close().unwrap();
}
