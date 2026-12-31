#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::{CharacterSet, Datatype, FormatError, MaxExtent, VariableLengthType};
use hdf5_pure_format::__private::ModernSuperblockLayout;

use super::super::*;

#[test]
fn vlen_string_dataset_roundtrips_values() {
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("labels")
        .with_vlen_strings(&["alpha", "beta", "gamma"]);
    let bytes = fw.finish().unwrap();
    let objs = read_vl_bytes(bytes, "labels");
    let got: Vec<_> = objs
        .iter()
        .map(|o| match o {
            hdf5_pure_data::__private::VlByteObject::Bytes(b) => {
                String::from_utf8(b.clone()).unwrap()
            }
            hdf5_pure_data::__private::VlByteObject::Null => "<null>".to_owned(),
        })
        .collect();
    assert_eq!(got, vec!["alpha", "beta", "gamma"]);
}

#[test]
fn vlen_string_dataset_preserves_null_vs_empty() {
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let dt = type_builders::make_vlen_string_type(CharacterSet::Utf8);
    let elements = vec![
        VlStringElement::Bytes(b"hi".to_vec()),
        VlStringElement::Null,
        VlStringElement::Bytes(Vec::new()), // empty string, not null
        VlStringElement::Bytes(b"end".to_vec()),
    ];
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("mixed")
        .with_vlen_string_elements(dt, &elements)
        .unwrap();
    let bytes = fw.finish().unwrap();
    let objs = read_vl_bytes(bytes, "mixed");
    assert_eq!(
        objs,
        vec![
            VlByteObject::Bytes(b"hi".to_vec()),
            VlByteObject::Null,
            VlByteObject::Bytes(Vec::new()),
            VlByteObject::Bytes(b"end".to_vec()),
        ]
    );
}

#[test]
fn vlen_string_dataset_preserves_embedded_nul() {
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let dt = type_builders::make_vlen_string_type(CharacterSet::Ascii);
    let payload = b"a\0b\0c".to_vec();
    let elements = vec![VlStringElement::Bytes(payload.clone())];
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("nul")
        .with_vlen_string_elements(dt, &elements)
        .unwrap();
    let bytes = fw.finish().unwrap();
    let objs = read_vl_bytes(bytes, "nul");
    assert_eq!(objs, vec![VlByteObject::Bytes(payload)]);
}

#[test]
fn vlen_string_dataset_preserves_non_utf8_bytes() {
    // Include invalid UTF-8 and an embedded null byte in the byte-preserving path.
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let dt = type_builders::make_vlen_string_type(CharacterSet::Ascii);
    let payload = vec![0xffu8, 0xfe, 0x80, 0x00, 0x41];
    let elements = vec![VlStringElement::Bytes(payload.clone())];
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("raw")
        .with_vlen_string_elements(dt, &elements)
        .unwrap();
    let bytes = fw.finish().unwrap();
    let objs = read_vl_bytes(bytes, "raw");
    assert_eq!(objs, vec![VlByteObject::Bytes(payload)]);
}

#[test]
fn vlen_string_dataset_2d_shape_roundtrips() {
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("grid")
        .with_vlen_strings(&["a", "bb", "ccc", "dddd"])
        .with_shape(&[2, 2]);
    let bytes = fw.finish().unwrap();
    let file = crate::reader::File::from_bytes(bytes).unwrap();
    let ds = file.dataset("grid").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2, 2]);
    assert_eq!(
        ds.read_vlen_strings(hdf5_pure_core::VlenStringReadOptions::default())
            .unwrap(),
        vec!["a", "bb", "ccc", "dddd"]
    );
}

#[test]
fn vlen_string_dataset_all_null_no_heap() {
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let dt = type_builders::make_vlen_string_type(CharacterSet::Utf8);
    let elements = vec![VlStringElement::Null, VlStringElement::Null];
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("nulls")
        .with_vlen_string_elements(dt, &elements)
        .unwrap();
    let bytes = fw.finish().unwrap();
    let objs = read_vl_bytes(bytes, "nulls");
    assert_eq!(objs, vec![VlByteObject::Null, VlByteObject::Null]);
}

#[test]
fn vlen_string_dataset_with_nulls_spans_multiple_heap_collections() {
    // Interleave null elements so heap-object and dataset-element indices diverge.
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let count = 100_000;
    let elements: Vec<VlStringElement> = (0..count)
        .map(|i| {
            if i % 3 == 0 {
                VlStringElement::Null
            } else {
                VlStringElement::Bytes(format!("s{i}").into_bytes())
            }
        })
        .collect();
    let dt = type_builders::make_vlen_string_type(CharacterSet::Utf8);
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("mixed")
        .with_vlen_string_elements(dt, &elements)
        .unwrap();
    let bytes = fw.finish().unwrap();
    let objs = read_vl_bytes(bytes, "mixed");

    assert_eq!(objs.len(), count);
    // The 65,536th heap object belongs to dataset element 98,303.
    for i in [0, 1, 65_535, 98_302, 98_303, 98_304, count - 1] {
        let expected = if i % 3 == 0 {
            VlByteObject::Null
        } else {
            VlByteObject::Bytes(format!("s{i}").into_bytes())
        };
        assert_eq!(objs[i], expected, "element {i} did not round-trip");
    }
}

#[test]
fn chunked_vlen_string_dataset_roundtrips() {
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("chunked")
        .with_vlen_strings(&["a", "bb", "ccc", "dddd"])
        .with_chunks(&[2]);
    let bytes = fw.finish().unwrap();
    let f = crate::reader::File::from_bytes(bytes).unwrap();
    let ds = f.dataset("chunked").unwrap();
    assert_eq!(ds.read_string().unwrap(), ["a", "bb", "ccc", "dddd"]);
}

// Decode filtered chunks to check that their heap references resolve to the expected strings.
#[test]
#[cfg(any(feature = "deflate", feature = "fast-deflate"))]
fn filtered_chunked_vlen_string_dataset_roundtrips() {
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("filtered")
        .with_vlen_strings(&["alpha", "beta", "gamma", "delta"])
        .with_chunks(&[2])
        .with_deflate(DeflateLevel::Six);
    let bytes = fw.finish().unwrap();
    let f = crate::reader::File::from_bytes(bytes).unwrap();
    let ds = f.dataset("filtered").unwrap();
    assert_eq!(
        ds.read_string().unwrap(),
        ["alpha", "beta", "gamma", "delta"]
    );
}

#[test]
fn resizable_vlen_string_dataset_roundtrips() {
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("growable")
        .with_vlen_strings(&["one", "two", "three"])
        .with_shape(&[3])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[2]);
    let bytes = fw.finish().unwrap();
    let f = crate::reader::File::from_bytes(bytes).unwrap();
    let ds = f.dataset("growable").unwrap();
    assert_eq!(ds.read_string().unwrap(), ["one", "two", "three"]);
}

// Check that null elements and empty strings stay distinct in a chunked variable-length dataset.
#[test]
fn chunked_vlen_string_dataset_preserves_nulls() {
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let dt = type_builders::make_vlen_string_type(CharacterSet::Utf8);
    let elements = vec![
        VlStringElement::Bytes(b"set".to_vec()),
        VlStringElement::Null,
        VlStringElement::Bytes(Vec::new()), // empty string, not null
        VlStringElement::Bytes(b"tail".to_vec()),
    ];
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("mixed")
        .with_vlen_string_elements(dt, &elements)
        .unwrap()
        .with_chunks(&[2]);
    let bytes = fw.finish().unwrap();
    assert_eq!(
        read_vl_bytes(bytes, "mixed"),
        vec![
            VlByteObject::Bytes(b"set".to_vec()),
            VlByteObject::Null,
            VlByteObject::Bytes(Vec::new()),
            VlByteObject::Bytes(b"tail".to_vec()),
        ]
    );
}

#[test]
fn contiguous_vlen_file_places_root_header_after_superblock() {
    let build = || {
        let mut fw = FileWriter::new();
        fw.root_mut()
            .create_dataset("plain")
            .with_vlen_strings(&["a", "bb", "ccc"]);
        fw.finish().unwrap()
    };
    // The root group object header sits immediately after the superblock when
    // nothing is placed early.
    let bytes = build();
    let superblock_size = ModernSuperblockLayout::new(WIDTHS).encoded_size();
    assert_eq!(
        &bytes[superblock_size..superblock_size + 4],
        b"OHDR",
        "a contiguous-only VL file must still open with the root OH at superblock_size"
    );
}

#[test]
fn vlen_sequence_dataset_roundtrips_i32() {
    // Non-string VL (`H5T_VLEN { i32 }`): the per-element reference stores an
    // element *count*, while the heap object holds count*4 bytes. The
    // writer/reader pair must agree on that, including an empty sequence.
    use hdf5_pure_core::VlenStringReadOptions;
    use hdf5_pure_data::__private::VlByteObject;

    use crate::type_builders::VlStringElement;

    let dt = Datatype::VariableLength(VariableLengthType::sequence(Datatype::i32()));
    let seqs: Vec<Vec<i32>> = vec![vec![1, 2, 3], vec![], vec![-7, 42]];
    let elements: Vec<VlStringElement> = seqs
        .iter()
        .map(|s| VlStringElement::Bytes(s.iter().flat_map(|v| v.to_le_bytes()).collect()))
        .collect();
    let mut fw = FileWriter::new();
    fw.root_mut()
        .create_dataset("seq")
        .with_vlen_sequence_elements(dt, &elements)
        .unwrap();
    let bytes = fw.finish().unwrap();

    let file = crate::reader::File::from_bytes(bytes).unwrap();
    let ds = file.dataset("seq").unwrap();
    assert!(
        matches!(
            ds.datatype().unwrap(),
            Datatype::VariableLength(VariableLengthType::Sequence { .. })
        ),
        "datatype must stay a non-string variable-length sequence"
    );
    let (objs, elem_size) = ds
        .read_vlen_sequence_bytes(VlenStringReadOptions::default())
        .unwrap();
    assert_eq!(elem_size, 4);
    let got: Vec<Vec<i32>> = objs
        .iter()
        .map(|o| match o {
            VlByteObject::Null => Vec::new(),
            VlByteObject::Bytes(b) => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect(),
        })
        .collect();
    assert_eq!(got, seqs);
}

#[test]
fn vlen_sequence_rejects_string_datatype() {
    use crate::type_builders::VlStringElement;
    let dt = type_builders::make_vlen_string_type(CharacterSet::Utf8);
    assert!(matches!(
        &dt,
        Datatype::VariableLength(VariableLengthType::String(_))
    ));
    let mut fw = FileWriter::new();
    let res = fw
        .root_mut()
        .create_dataset("x")
        .with_vlen_sequence_elements(dt, &[VlStringElement::Bytes(b"hi".to_vec())]);
    let Err(error) = res else {
        panic!("a variable-length string was accepted as a sequence");
    };
    assert_eq!(
        error,
        FormatError::TypeMismatch {
            expected: "non-string variable-length",
            actual: "non-variable-length",
        }
    );
}

/// Reads a dataset's VL-string byte objects from a complete file image.
fn read_vl_bytes(bytes: Vec<u8>, path: &str) -> Vec<hdf5_pure_data::__private::VlByteObject> {
    let file = crate::reader::File::from_bytes(bytes).unwrap();
    file.dataset(path)
        .unwrap()
        .read_vlen_string_bytes(hdf5_pure_core::VlenStringReadOptions::default())
        .unwrap()
}
