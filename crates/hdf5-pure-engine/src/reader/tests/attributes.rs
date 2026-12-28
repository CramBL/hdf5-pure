use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;

use super::super::*;
use crate::FileBuilder;
use crate::writer::FileBuilderExt as _;

/// The two channels a caller has for one object's attributes.
struct AttrChannels {
    owner: &'static str,
    /// Decoded attribute values.
    values: BTreeMap<String, AttrValue>,
    /// Exact stored datatype descriptions.
    datatypes: BTreeMap<String, Datatype>,
}

/// One written file: its bytes, and both channels read back from each owner.
struct AttrFile {
    /// The file as written, so a test can assert which storage form it got.
    bytes: Vec<u8>,
    owners: Vec<AttrChannels>,
}

/// Writes the same attributes on the root and dataset and reads values and datatypes.
fn attr_channels(values: &[(&str, AttrValue)], verbatim: &[AttributeMessage]) -> AttrFile {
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
            AttrChannels {
                owner: "root group",
                values: root.attrs().unwrap(),
                datatypes: root.attr_datatypes().unwrap(),
            },
            AttrChannels {
                owner: "dataset",
                values: dataset.attrs().unwrap(),
                datatypes: dataset.attr_datatypes().unwrap(),
            },
        ],
    }
}

// Both integer attributes decode to `I32`, despite different byte orders.
#[test]
fn attr_datatypes_reports_the_byte_order_attrs_normalizes() {
    let be = AttributeMessage {
        name: "be".into(),
        datatype: Datatype::FixedPoint(
            FixedPointType::new(4, DatatypeByteOrder::BigEndian, true, 0, 32).unwrap(),
        ),
        dataspace: Dataspace::scalar(),
        raw_data: (-7i32).to_be_bytes().to_vec(),
        datatype_location: hdf5_pure_format::__private::DatatypeLocation::Inline,
    };

    for c in attr_channels(&[("count", AttrValue::I32(-7))], core::slice::from_ref(&be)).owners {
        assert_eq!(
            c.values.get("count"),
            Some(&AttrValue::I32(-7)),
            "{}: the value channel keeps the width the attribute was written at",
            c.owner
        );
        let Some(Datatype::FixedPoint(numeric)) = c.datatypes.get("count") else {
            panic!(
                "{}: expected a fixed-point datatype, got {:?}",
                c.owner,
                c.datatypes.get("count")
            );
        };
        assert_eq!(
            (numeric.size().get(), numeric.layout().signed()),
            (4, true),
            "{}: the datatype channel must report the width on disk",
            c.owner
        );

        assert_eq!(
            c.values.get("be"),
            Some(&AttrValue::I32(-7)),
            "{}: a big-endian attribute decodes to the value it holds",
            c.owner
        );
        let Some(Datatype::FixedPoint(numeric)) = c.datatypes.get("be") else {
            panic!(
                "{}: expected a fixed-point datatype, got {:?}",
                c.owner,
                c.datatypes.get("be")
            );
        };
        assert_eq!(
            numeric.byte_order(),
            DatatypeByteOrder::BigEndian,
            "{}: the datatype channel is the only record of the byte order",
            c.owner
        );
    }
}

// The opaque attribute has a datatype but no decoded `AttrValue`.
#[test]
fn attr_datatypes_reports_an_attribute_attrs_omits() {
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

    for c in attr_channels(&[("count", AttrValue::I32(1))], core::slice::from_ref(&raw)).owners {
        assert!(
            !c.values.contains_key("raw"),
            "{}: an opaque attribute has no `AttrValue`, so `attrs` omits it — \
             if that changes, this test is measuring the wrong thing",
            c.owner
        );
        assert_eq!(
            c.datatypes.get("raw"),
            Some(&opaque),
            "{}: the datatype channel must report an attribute `attrs` omits",
            c.owner
        );
        // Specific to the one attribute: a channel that reported only the
        // undecodable one, or dropped its neighbour, would pass the above.
        assert!(
            c.values.contains_key("count") && c.datatypes.contains_key("count"),
            "{}: the attribute beside it must appear in both channels",
            c.owner
        );
    }
}

#[test]
fn an_attribute_too_wide_to_decode_is_omitted_rather_than_truncated() {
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
        raw_data,
        datatype_location: hdf5_pure_format::__private::DatatypeLocation::Inline,
    };

    for c in attr_channels(
        &[("count", AttrValue::I32(1))],
        core::slice::from_ref(&huge),
    )
    .owners
    {
        assert!(
            !c.values.contains_key("huge"),
            "{}: decoding this attribute would report 0 for a value of 2^64",
            c.owner
        );
        assert_eq!(
            c.datatypes.get("huge"),
            Some(&wide),
            "{}: the datatype channel must still report the width on disk",
            c.owner
        );
        assert!(
            c.values.contains_key("count") && c.datatypes.contains_key("count"),
            "{}: the attribute beside it must still decode",
            c.owner
        );
    }
}

// Twelve attributes force dense storage, confirmed by the fractal-heap signature.
#[test]
fn attr_datatypes_covers_dense_attribute_storage() {
    let names: Vec<String> = (0..12).map(|i| format!("a{i:02}")).collect();
    let values: Vec<(&str, AttrValue)> = names
        .iter()
        .zip(0..)
        .map(|(n, i)| (n.as_str(), AttrValue::I32(i)))
        .collect();

    let f = attr_channels(&values, &[]);
    assert!(
        f.bytes.windows(4).any(|w| w == b"FRHP"),
        "the fixture must really use dense storage, or this test proves \
         nothing beyond the compact path the other tests already cover"
    );

    for c in f.owners {
        assert_eq!(
            c.datatypes.len(),
            names.len(),
            "{}: every attribute in the heap must be reported, got {:?}",
            c.owner,
            c.datatypes.keys().collect::<Vec<_>>()
        );
        // The two channels must agree on which attributes exist: all of these
        // decode, so neither one has anything to omit here.
        let mut from_values: Vec<&String> = c.values.keys().collect();
        let mut from_types: Vec<&String> = c.datatypes.keys().collect();
        from_values.sort();
        from_types.sort();
        assert_eq!(
            from_values, from_types,
            "{}: the channels disagree",
            c.owner
        );
        for name in &names {
            assert!(
                matches!(
                    c.datatypes.get(name),
                    Some(Datatype::FixedPoint(numeric)) if numeric.size().get() == 4
                ),
                "{}: {name} must keep its 4-byte width through the heap, got {:?}",
                c.owner,
                c.datatypes.get(name)
            );
        }
    }
}
