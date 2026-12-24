//! Whole-file repack (issue #21): compaction, object dropping, fidelity of
//! survivors, and fail-loud refusal of features that cannot be reproduced.

use core::num::NonZeroU32;

use hdf5_pure::BitFieldType;
use hdf5_pure::DatasetBuilder;
use hdf5_pure::DatasetCreateProperties;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceSettings;
use hdf5_pure::FormatError;
use hdf5_pure::PartialEdgeFiltering;
use hdf5_pure::PersistedFreeSpacePolicy;
use hdf5_pure::SuperblockVersion;
use hdf5_pure::UserblockSize;
#[cfg(feature = "zfp")]
use hdf5_pure::ZfpRate;
use hdf5_pure::{
    AttrValue, Datatype, DatatypeByteOrder, FileBuilder, FileSpaceStrategy, LibVer, MaxExtent,
    OpaqueType, RepackOptions, ScaleOffset,
};
use hdf5_pure_core::__private::BaseAddressExt;
use rstest::rstest;
use test_util::bytes;
use test_util::file_space_info;
use test_util::fuzz;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::object_header::v2;
use test_util::widths::Widths;
use test_util::{superblock, temp};
use test_util_hdf5::dataset::{Filter, Unlimited};
use test_util_hdf5::file_space;

/// A variable-length attribute survives a repack still variable-length.
///
/// Repack reads every attribute and writes it back, so it can only preserve
/// what the reader reports. While a variable-length array read as a
/// fixed-width one, repack kept the strings and silently re-encoded the
/// layout — which is the encoding MATLAB and matio require for
/// `MATLAB_fields`. Only the VLEN read path yields `VarLenAsciiCharArray`, so
/// asserting the variant asserts the encoding, not just the values.
#[test]
fn carries_a_variable_length_attribute_without_re_encoding_it() {
    let src = temp::temp_path("hdf5_pure_repack_vlen_attr_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_vlen_attr_dst.h5");
    let fields: Vec<String> = vec!["x".into(), "y".into(), "velocity".into()];
    let mut b = FileBuilder::new();
    b.create_dataset("x").with_data::<f64>(&[1.0]);
    b.set_attr("fields", AttrValue::VarLenAsciiCharArray(fields.clone()));
    let mut g = b.create_group("grp");
    g.create_dataset("inner").with_data::<f64>(&[2.0]);
    g.set_attr("fields", AttrValue::VarLenAsciiCharArray(fields.clone()));
    b.add_group(g.finish());
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(
        f.root().attrs().unwrap().get("fields"),
        Some(&AttrValue::VarLenAsciiCharArray(fields.clone())),
        "root attribute must stay variable-length"
    );
    assert_eq!(
        f.group("grp").unwrap().attrs().unwrap().get("fields"),
        Some(&AttrValue::VarLenAsciiCharArray(fields)),
        "group attribute must stay variable-length"
    );
}

#[test]
fn drops_object_and_shrinks_file() {
    let src = temp::temp_path("hdf5_pure_repack_drop_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_drop_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("bulk").with_data::<f64>(&vec![9.0; 4096]);
    b.write(&src).unwrap();
    let src_size = std::fs::metadata(&src).unwrap().len();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("bulk")).unwrap();

    let dst_size = std::fs::metadata(&dst).unwrap().len();
    assert!(
        dst_size < src_size,
        "dropping the bulk dataset should shrink the file (src {src_size}, dst {dst_size})"
    );

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(f.root().datasets().unwrap(), vec!["keep".to_string()]);
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    test_util_hdf5::assertion::path_not_found(f.dataset("bulk").unwrap_err(), "bulk");
}

/// `repack_into` and `repack_to_path` write the bytes `repack` writes.
#[test]
fn repack_into_and_repack_to_path_write_the_bytes_repack_writes() {
    let src = temp::temp_path("hdf5_pure_repack_into_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_into_dst.h5");
    let to_path = temp::temp_path("hdf5_pure_repack_into_to_path.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("bulk").with_data::<f64>(&vec![9.0; 4096]);
    b.write(&src).unwrap();
    let options = RepackOptions::new().drop_path("bulk");

    hdf5_pure::repack(&src, &dst, &options).unwrap();
    let source = File::open(&src).unwrap();
    let mut bytes = Vec::new();
    hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap();
    hdf5_pure::repack_to_path(&source, &to_path, &options).unwrap();

    let expected = std::fs::read(&dst).unwrap();
    assert_eq!(bytes, expected);
    assert_eq!(std::fs::read(&to_path).unwrap(), expected);
}

/// A `repack_into` that reports an error writes nothing into its writer.
#[test]
fn a_failed_repack_into_writes_nothing() {
    let src = temp::temp_path("hdf5_pure_repack_into_missing_src.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&src).unwrap();
    let source = File::open(&src).unwrap();

    let mut bytes = Vec::new();
    let err = hdf5_pure::repack_into(
        &source,
        &mut bytes,
        &RepackOptions::new().drop_path("missing"),
    )
    .unwrap_err();

    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "drop path does not exist in the source: \"missing\""
    );
    assert!(bytes.is_empty());
}

/// Parsing a source as a writer does needs a source opened for writing.
#[test]
fn repack_into_a_read_only_source_needs_its_writer_parse_opened_for_writing() {
    let src = temp::temp_path("hdf5_pure_repack_into_read_only_src.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.write(&src).unwrap();
    let source = File::open(&src).unwrap();

    let mut bytes = Vec::new();
    let err = hdf5_pure::repack_into(
        &source,
        &mut bytes,
        &RepackOptions::new().reject_unknown_messages_only_a_writer_must_understand(),
    )
    .unwrap_err();

    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "rejecting unknown messages that only a writer must understand requires a source opened for writing"
    );
    assert!(bytes.is_empty());
}

#[test]
fn pure_compaction_preserves_everything() {
    let src = temp::temp_path("hdf5_pure_repack_compact_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_compact_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("ints").with_data::<i64>(&[10, 20, 30, 40]);
    b.create_dataset("floats")
        .with_data::<f64>(&[1.5, 2.5, 3.5]);
    b.set_attr("title", AttrValue::String("experiment".to_string()));
    let mut g = b.create_group("grp");
    g.create_dataset("inner").with_data::<f32>(&[0.25, 0.5]);
    g.set_attr("units", AttrValue::AsciiString("m/s".to_string()));
    b.add_group(g.finish());
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("ints").unwrap().read::<i64>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        f.dataset("floats").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5, 3.5]
    );
    assert_eq!(
        f.dataset("grp/inner").unwrap().read::<f32>().unwrap(),
        vec![0.25, 0.5]
    );
    // Attributes carried over.
    let root_attrs = f.root().attrs().unwrap();
    assert_eq!(
        root_attrs.get("title"),
        Some(&AttrValue::String("experiment".to_string()))
    );
    let grp_attrs = f.group("grp").unwrap().attrs().unwrap();
    // The charset survives too: repack reads each attribute and writes it back,
    // so a fixed-width ASCII string used to come out UTF-8 once the reader had
    // dropped the distinction. It is written as ASCII here.
    assert_eq!(
        grp_attrs.get("units"),
        Some(&AttrValue::AsciiString("m/s".to_string()))
    );
}

#[test]
fn repacks_v1_symbol_table_source_with_attributes() {
    // The independent source has symbol-table groups and compact attributes.
    let dst = temp::temp_path("hdf5_pure_repack_v1_attrs_dst.h5");
    let src = temp::temp_path("attrs.h5");
    std::fs::write(&src, test_util::legacy_attributes::attrs()).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    test_util_hdf5::legacy_attributes::assert_contents(
        &f,
        test_util::legacy_attributes::Fixture::CompactAttributes,
        hdf5_pure::DatatypeByteOrder::LittleEndian,
    );
}

#[test]
fn repacks_v1_nested_symbol_table_groups() {
    // `two_groups.h5` has v1 symbol-table groups nested under the root. Repacking
    // it exercises the streaming v1 B-tree/local-heap/SNOD traversal across
    // multiple groups and preserves the full subtree.
    let dst = temp::temp_path("hdf5_pure_repack_v1_groups_dst.h5");
    let src = temp::temp_path("two_groups.h5");
    std::fs::write(&src, test_util::legacy::two_groups()).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let mut groups = f.root().groups().unwrap();
    groups.sort();
    assert_eq!(groups, vec!["group1".to_string(), "group2".to_string()]);
    assert_eq!(
        f.dataset("group1/values").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30]
    );
    assert_eq!(
        f.group("group2").unwrap().datasets().unwrap(),
        vec!["temps".to_string()]
    );
    test_util_hdf5::legacy::assert_contents(
        &f,
        test_util::legacy::Fixture::TwoGroups,
        hdf5_pure::DatatypeByteOrder::LittleEndian,
    );
    drop(f);
}

#[test]
fn carries_dataset_attributes() {
    let src = temp::temp_path("hdf5_pure_repack_dsattr_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_dsattr_dst.h5");
    let mut b = FileBuilder::new();
    let ds = b.create_dataset("signal");
    ds.with_data::<f64>(&[1.0, 2.0, 3.0]);
    ds.set_attr("sample_rate", AttrValue::F64(44100.0));
    ds.set_attr("label", AttrValue::String("voltage".to_string()));
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let attrs = f.dataset("signal").unwrap().attrs().unwrap();
    assert_eq!(attrs.get("sample_rate"), Some(&AttrValue::F64(44100.0)));
    assert_eq!(
        attrs.get("label"),
        Some(&AttrValue::String("voltage".to_string()))
    );
    assert_eq!(
        f.dataset("signal").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn drops_whole_group_subtree() {
    let src = temp::temp_path("hdf5_pure_repack_dropgrp_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_dropgrp_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("root_ds").with_data::<i32>(&[1]);
    let mut g = b.create_group("doomed");
    g.create_dataset("a").with_data::<i32>(&[1, 2]);
    g.create_dataset("b").with_data::<i32>(&[3, 4]);
    b.add_group(g.finish());
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("/doomed")).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(f.root().datasets().unwrap(), vec!["root_ds".to_string()]);
    test_util_hdf5::assertion::path_not_found(f.group("doomed").unwrap_err(), "doomed");
    test_util_hdf5::assertion::path_not_found(f.dataset("doomed/a").unwrap_err(), "doomed");
}

#[rstest]
fn a_repack_rejects_a_source_with_staged_edits_before_it_writes(
    #[values(true, false)] into_writer: bool,
) {
    let src = temp::temp_path("hdf5_pure_repack_staged_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_staged_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("kept").with_data::<i32>(&[1]);
    b.write(&src).unwrap();
    let session = File::open_rw(&src).unwrap();
    session
        .root()
        .create_dataset("staged", |dataset| {
            dataset.with_data::<i32>(&[2]);
        })
        .unwrap();

    let err = if into_writer {
        let mut bytes = WRITER_CONTENT.to_vec();
        let err = hdf5_pure::repack_into(&session, &mut bytes, &RepackOptions::new()).unwrap_err();
        assert_eq!(bytes, WRITER_CONTENT);
        err
    } else {
        hdf5_pure::repack_to_path(&session, &dst, &RepackOptions::new()).unwrap_err()
    };

    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "the source holds staged edits, and a repack reads only what the source has committed"
    );
    assert!(!dst.exists(), "dst must not be created when a repack fails");
}

#[test]
fn a_repack_accepts_a_drop_path_under_a_dropped_group() {
    let src = temp::temp_path("hdf5_pure_repack_drop_nested_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_drop_nested_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("kept").with_data::<i32>(&[1]);
    let mut g = b.create_group("doomed");
    g.create_dataset("a").with_data::<i32>(&[2]);
    b.add_group(g.finish());
    b.write(&src).unwrap();

    let options = RepackOptions::new()
        .drop_path("doomed")
        .drop_path("doomed/a");
    hdf5_pure::repack(&src, &dst, &options).unwrap();

    let f = File::open(&dst).unwrap();
    assert_eq!(f.root().datasets().unwrap(), ["kept"]);
    assert!(f.root().groups().unwrap().is_empty());
}

#[test]
fn a_repack_rejects_a_link_to_an_object_of_an_unknown_class() {
    let src = temp::temp_path("hdf5_pure_repack_unknown_class_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_unknown_class_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("odd").with_data::<u8>(&[1, 2]);
    let mut image = b.finish().unwrap();
    let header_at = *bytes::signature_offsets(&image, v2::SIGNATURE)
        .last()
        .expect("the dataset's object header follows the root group's");
    for msg_type in [MessageType::DATATYPE, MessageType::DATA_LAYOUT] {
        v2::replace_record(&mut image, header_at, msg_type, Message::nil(0));
    }
    std::fs::write(&src, image).unwrap();

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();

    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "root group: the link \"odd\" refers to an object that is neither a group, a dataset nor \
         a committed datatype"
    );
    assert!(!dst.exists(), "dst must not be created when a repack fails");
}

#[test]
fn preserves_chunked_and_compressed_dataset() {
    let src = temp::temp_path("hdf5_pure_repack_chunk_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_chunk_dst.h5");
    let data: Vec<f64> = (0..2048).map(|i| i as f64 * 0.5).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[7]);
    b.create_dataset("comp")
        .with_data::<f64>(&data)
        .with_chunks(&[256])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    b.write(&src).unwrap();

    // Drop nothing; just compact. The chunked+filtered dataset must survive with
    // byte-exact values.
    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(f.dataset("comp").unwrap().read::<f64>().unwrap(), data);
    assert_eq!(f.dataset("keep").unwrap().read::<i32>().unwrap(), vec![7]);
}

#[test]
fn preserves_multidim_and_maxshape() {
    let src = temp::temp_path("hdf5_pure_repack_md_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_md_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("grid")
        .with_data::<f64>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .with_shape(&[2, 3])
        .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(3).unwrap()])
        .with_chunks(&[1, 3]);
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let ds = f.dataset("grid").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![2, 3]);
    assert_eq!(
        ds.read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

#[test]
fn roundtrips_integer_scale_offset() {
    // Integer scale-offset is lossless, so repack re-applies it (decompress +
    // recompress reconstructs the exact bytes). Highly compressible data (a tiny
    // value range) makes the filter's survival observable from the file size.
    let data: Vec<i32> = (0..4096).map(|i| i % 8).collect();

    let so_src = temp::temp_path("hdf5_pure_repack_so_src.h5");
    let so_dst = temp::temp_path("hdf5_pure_repack_so_dst.h5");
    let plain_src = temp::temp_path("hdf5_pure_repack_soplain_src.h5");
    let plain_dst = temp::temp_path("hdf5_pure_repack_soplain_dst.h5");

    let mut b = FileBuilder::new();
    b.create_dataset("vals")
        .with_data::<i32>(&data)
        .with_chunks(&[512])
        .with_scale_offset(ScaleOffset::Integer(0));
    b.write(&so_src).unwrap();

    // The same data, chunked but unfiltered, as a baseline for the size check.
    let mut p = FileBuilder::new();
    p.create_dataset("vals")
        .with_data::<i32>(&data)
        .with_chunks(&[512]);
    p.write(&plain_src).unwrap();

    hdf5_pure::repack(&so_src, &so_dst, &RepackOptions::new()).unwrap();
    hdf5_pure::repack(&plain_src, &plain_dst, &RepackOptions::new()).unwrap();

    // Values survive byte-exact.
    let f = hdf5_pure::File::open(&so_dst).unwrap();
    assert_eq!(f.dataset("vals").unwrap().read::<i32>().unwrap(), data);

    // The filter survived the repack: had it been dropped, the scale-offset copy
    // would be no smaller than the unfiltered one.
    let so_size = std::fs::metadata(&so_dst).unwrap().len();
    let plain_size = std::fs::metadata(&plain_dst).unwrap().len();
    assert!(
        so_size < plain_size,
        "repacked scale-offset file ({so_size}) should be smaller than the unfiltered hdf5_pure::repack ({plain_size}), proving the filter was re-applied"
    );
}

#[test]
fn roundtrips_lossy_float_scale_offset_verbatim() {
    // Float D-scale scale-offset is lossy, but a CHUNKED dataset's compressed
    // chunks are copied verbatim (never decoded), so repack reproduces the data
    // byte-exact instead of refusing. The values read back from the repacked file
    // must equal the values read back from the source (the lossy rounding is
    // baked into the stored bytes and carried through unchanged).
    let src = temp::temp_path("hdf5_pure_repack_fso_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_fso_dst.h5");
    let data: Vec<f64> = (0..1024).map(|i| (i as f64) * 0.01).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("vals")
        .with_data::<f64>(&data)
        .with_chunks(&[256])
        .with_scale_offset(ScaleOffset::FloatDScale(3));
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let src_vals = hdf5_pure::File::open(&src)
        .unwrap()
        .dataset("vals")
        .unwrap()
        .read::<f64>()
        .unwrap();
    let dst_f = hdf5_pure::File::open(&dst).unwrap();
    let dst_ds = dst_f.dataset("vals").unwrap();
    assert_eq!(
        dst_ds.read::<f64>().unwrap(),
        src_vals,
        "verbatim chunk copy must reproduce the (lossy-rounded) values exactly"
    );
    // The dataset is still chunked + filtered: a read loads the chunk index into
    // the per-dataset chunk cache (a contiguous dataset never would), and the
    // filter shrinks the file well below the raw 1024*8 bytes of element data.
    assert!(
        dst_ds.chunk_cache_stats().index_loaded(),
        "repacked dataset should still be chunked"
    );
    assert!(
        std::fs::metadata(&dst).unwrap().len() < 1024 * 8,
        "scale-offset filter should keep the repacked file below the raw data size"
    );
}

#[rstest]
#[case::empty_default_fill(0, hdf5_pure::FillTime::IfSet, None)]
#[case::empty_explicit_fill(0, hdf5_pure::FillTime::IfSet, Some(7.25))]
#[case::unwritten_unlimited(2000, hdf5_pure::FillTime::Alloc, Some(7.25))]
#[case::unwritten_never_fill(2000, hdf5_pure::FillTime::Never, Some(7.25))]
fn repack_preserves_unallocated_lossy_float_datasets(
    #[case] size: u64,
    #[case] fill_time: hdf5_pure::FillTime,
    #[case] fill_value: Option<f64>,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("empty_float");
    if size == 0 {
        dataset.with_data::<f64>(&[]);
    } else {
        dataset.with_unallocated_storage(Datatype::f64(), &[size]);
    }
    dataset
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[512])
        .with_fill_time(fill_time)
        .with_scale_offset(ScaleOffset::FloatDScale(7));
    if let Some(fill_value) = fill_value {
        dataset.with_fill_value(fill_value);
    }
    dataset.set_attr("units", AttrValue::String("temperature".into()));
    builder.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let source = File::open(&src).unwrap();
    let source = source.dataset("empty_float").unwrap();
    let destination = File::open(&dst).unwrap();
    let destination = destination.dataset("empty_float").unwrap();
    assert_eq!(source.chunks().unwrap(), []);
    assert_eq!(destination.chunks().unwrap(), []);
    assert_eq!(destination.datatype().unwrap(), Datatype::f64());
    assert_eq!(destination.shape().unwrap(), [size]);
    assert_eq!(
        destination.maxshape().unwrap(),
        Some(vec![MaxExtent::unlimited()])
    );
    assert_eq!(destination.chunk_shape().unwrap(), Some(vec![512]));
    assert_eq!(destination.fill_value::<f64>().unwrap(), fill_value);
    assert_eq!(destination.fill_time().unwrap(), fill_time);
    assert_eq!(
        destination.filter_pipeline().unwrap(),
        source.filter_pipeline().unwrap()
    );
    assert_eq!(destination.attrs().unwrap(), source.attrs().unwrap());
    let fill = if fill_time == hdf5_pure::FillTime::Never {
        0.0
    } else {
        fill_value.unwrap_or(0.0)
    };
    assert_eq!(
        destination.read::<f64>().unwrap(),
        vec![fill; usize::try_from(size).unwrap()]
    );
}

#[test]
fn roundtrips_opaque_and_bitfield_datatypes() {
    // Opaque and bit-field datatypes now serialize losslessly, so repack carries
    // them through byte-for-byte instead of refusing.
    let src = temp::temp_path("hdf5_pure_repack_dt_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_dt_dst.h5");

    let opaque_dt = Datatype::Opaque(
        OpaqueType::new(const { NonZeroU32::new(4).unwrap() }, b"rgba".to_vec()).unwrap(),
    );
    let opaque_raw: Vec<u8> = vec![0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 9, 8, 7, 6];
    let bitfield_dt =
        Datatype::BitField(BitFieldType::new(2, DatatypeByteOrder::LittleEndian, 0, 12).unwrap());
    let bitfield_raw: Vec<u8> = vec![0x34, 0x12, 0xFF, 0x0F];

    let mut b = FileBuilder::new();
    b.create_dataset("blob")
        .with_raw_data(opaque_dt.clone(), opaque_raw.clone(), 3);
    b.create_dataset("flags")
        .with_raw_data(bitfield_dt.clone(), bitfield_raw.clone(), 2);
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let blob = f.dataset("blob").unwrap();
    assert_eq!(blob.datatype().unwrap(), opaque_dt);
    assert_eq!(blob.read_raw().unwrap(), opaque_raw);
    let flags = f.dataset("flags").unwrap();
    assert_eq!(flags.datatype().unwrap(), bitfield_dt);
    assert_eq!(flags.read_raw().unwrap(), bitfield_raw);
}

#[rstest]
fn repack_reads_source_file_space_settings_only_without_an_override(
    #[values(false, true)] override_settings: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let (src, dst) = (dir.path().join("src.h5"), dir.path().join("dst.h5"));
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.with_file_space_settings(FileSpaceSettings::page());
    b.write(&src).unwrap();
    let extension = {
        let file = File::open(&src).unwrap();
        let superblock = file.superblock();
        superblock
            .base_address()
            .resolve(superblock.superblock_extension_address().unwrap())
            .unwrap()
            .get()
    };
    file_space_info::replace_message(
        &src,
        extension,
        &file_space_info::non_persistent_version_1(
            Widths::EIGHT,
            file_space_info::PAGE,
            1,
            2 << 30,
        ),
    );

    if override_settings {
        let settings = FileSpaceSettings::none();
        hdf5_pure::repack(
            &src,
            &dst,
            &RepackOptions::new().with_file_space_settings(settings),
        )
        .unwrap();
        let output = File::open(&dst).unwrap();
        assert_eq!(output.file_space_settings().unwrap(), Some(settings));
        assert_eq!(
            output.dataset("keep").unwrap().read::<i32>().unwrap(),
            [1, 2, 3]
        );
        return;
    }

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();
    let Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        (reason.as_str(), dst.exists()),
        (
            "the File Space Info of the source cannot be read: invalid file-space page size \
             2147483648: must be from 512 to 1073741824 bytes",
            false
        )
    );
}

#[rstest]
#[case::fsm(FileSpaceStrategy::FsmAggr, false)]
#[case::persistent_fsm(FileSpaceStrategy::FsmAggr, true)]
#[case::page(FileSpaceStrategy::Page, false)]
#[case::persistent_page(FileSpaceStrategy::Page, true)]
#[case::aggr(FileSpaceStrategy::Aggr, true)]
#[case::none(FileSpaceStrategy::None, true)]
fn preserves_effective_file_space_settings(
    #[case] strategy: FileSpaceStrategy,
    #[case] persist: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    b.create_dataset("drop_me")
        .with_data::<f64>(&vec![0.0; 1000]);
    let settings = file_space::build_settings(strategy, |managed| {
        managed.with_persistence(persist).with_threshold(4)
    })
    .with_page_size(FileSpacePageSize::try_from(8192).unwrap());
    b.with_file_space_settings(settings);
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("drop_me")).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(f.file_space_settings().unwrap(), Some(settings));
    assert_eq!(
        f.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(f.root().datasets().unwrap(), ["keep"]);
}

#[test]
fn file_space_override_replaces_the_previous_option() {
    let settings = FileSpaceSettings::none();
    assert_eq!(RepackOptions::new().file_space_settings(), None);
    let options = RepackOptions::new()
        .with_file_space_settings(FileSpaceSettings::page())
        .with_file_space_settings(settings);
    assert_eq!(options.file_space_settings(), Some(settings));
}

#[rstest]
#[case::absent(None, None)]
#[case::absent_overridden(None, Some(FileSpaceSettings::none()))]
#[case::page_to_none(Some(FileSpaceSettings::page().build()), Some(FileSpaceSettings::none()))]
#[case::page_to_aggr(Some(FileSpaceSettings::page().build()), Some(FileSpaceSettings::aggr()))]
#[case::page_to_fsm(Some(FileSpaceSettings::page().build()), Some(FileSpaceSettings::fsm_aggr().with_persistence(true).with_threshold(0).build()))]
#[case::fsm_to_page(Some(FileSpaceSettings::fsm_aggr().build()), Some(FileSpaceSettings::page().with_persistence(true).with_threshold(0).build()))]
fn output_settings_follow_the_override_then_source_then_builder_default(
    #[case] source_settings: Option<FileSpaceSettings>,
    #[case] override_settings: Option<FileSpaceSettings>,
) {
    let mut builder = FileBuilder::new();
    if let Some(settings) = source_settings {
        builder.with_file_space_settings(settings);
    }
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    let source = File::from_bytes(builder.finish().unwrap()).unwrap();
    let mut options = RepackOptions::new();
    if let Some(settings) = override_settings {
        options = options.with_file_space_settings(settings);
    }
    let mut bytes = Vec::new();
    hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap();
    let output = File::from_bytes(bytes).unwrap();
    assert_eq!(
        output.file_space_settings().unwrap(),
        override_settings.or(source_settings)
    );
    assert_eq!(
        output.dataset("d").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    if override_settings.is_some_and(|settings| {
        matches!(
            settings.strategy(),
            FileSpaceStrategy::Aggr | FileSpaceStrategy::None
        )
    }) {
        assert!(
            output
                .file_space_info()
                .unwrap()
                .unwrap()
                .manager_addrs()
                .is_empty()
        );
        assert_eq!(output.persisted_free_sections().unwrap(), None);
    }
}

#[rstest]
#[case::preserved(None)]
#[case::new_page_size(Some(8192))]
fn persistent_page_output_supports_strict_editing(#[case] page_size: Option<u64>) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.h5");
    let dst = dir.path().join("dst.h5");
    let source_settings = FileSpaceSettings::page()
        .with_persistence(true)
        .with_threshold(0)
        .with_page_size(FileSpacePageSize::try_from(16_384).unwrap())
        .build();
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(source_settings);
    builder.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    builder
        .create_dataset("drop_me")
        .with_data::<i32>(&vec![9; 10_000]);
    builder.write(&src).unwrap();
    let expected = page_size.map_or(source_settings, |size| {
        source_settings.with_page_size(FileSpacePageSize::try_from(size).unwrap())
    });
    let mut options = RepackOptions::new().drop_path("drop_me");
    if page_size.is_some() {
        options = options.with_file_space_settings(expected);
    }
    hdf5_pure::repack(&src, &dst, &options).unwrap();
    let file = File::open_rw_with_options(
        &dst,
        FileAccessProperties::new()
            .with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict),
    )
    .unwrap();
    assert_eq!(file.file_space_settings().unwrap(), Some(expected));
    file.root()
        .create_dataset("added", |dataset| {
            dataset.with_data::<i32>(&[4, 5, 6]);
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();
    let file = File::open(&dst).unwrap();
    assert_eq!(file.root().datasets().unwrap(), ["keep", "added"]);
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        file.dataset("added").unwrap().read::<i32>().unwrap(),
        [4, 5, 6]
    );
}

#[rstest]
#[case::fsm(FileSpaceSettings::fsm_aggr().build())]
#[case::page(FileSpaceSettings::page().build())]
#[case::aggr(FileSpaceSettings::aggr())]
#[case::none(FileSpaceSettings::none())]
fn incompatible_file_space_bounds_fail_before_output(
    #[case] settings: FileSpaceSettings,
    #[values(false, true)] into_writer: bool,
) {
    let path = test_util::temp::temp_path("destination.h5");
    let mut builder = FileBuilder::new();
    builder.create_dataset("d").with_data::<i32>(&[1, 2, 3]);
    let source = File::from_bytes(builder.finish().unwrap()).unwrap();
    let options = RepackOptions::new()
        .with_file_space_settings(settings)
        .with_libver_bounds(LibVer::Earliest, LibVer::V18);
    let mut bytes = Vec::new();
    let error = if into_writer {
        hdf5_pure::repack_into(&source, &mut bytes, &options).unwrap_err()
    } else {
        hdf5_pure::repack_to_path(&source, &path, &options).unwrap_err()
    };
    assert!(bytes.is_empty());
    assert!(!path.exists());
    let Error::Format(FormatError::LibverTooOldForContent {
        content,
        needs,
        writing,
    }) = error
    else {
        panic!("expected LibverTooOldForContent, got {error:?}");
    };
    assert_eq!(
        (content, needs, writing),
        ("a file-space setting", "v1.10", "v1.8")
    );
}

#[test]
fn asking_a_repack_to_reject_unknown_messages_only_a_writer_must_understand_records_it_beside_its_other_options()
 {
    assert!(
        !RepackOptions::new().rejects_unknown_messages_only_a_writer_must_understand(),
        "a repack reads its source read-only by default"
    );
    assert!(
        RepackOptions::new()
            .reject_unknown_messages_only_a_writer_must_understand()
            .rejects_unknown_messages_only_a_writer_must_understand()
    );
    let options = RepackOptions::new()
        .drop_path("drop_me")
        .reject_unknown_messages_only_a_writer_must_understand()
        .with_libver_bounds(LibVer::Earliest, LibVer::V18);
    assert_eq!(options.drop_paths(), ["drop_me"]);
    assert_eq!(
        options.libver_bounds(),
        Some((LibVer::Earliest, LibVer::V18))
    );
    assert!(options.rejects_unknown_messages_only_a_writer_must_understand());
}

#[test]
fn a_repack_asked_to_reject_unknown_messages_only_a_writer_must_understand_repacks_a_source_that_holds_none()
 {
    let src = temp::temp_path("hdf5_pure_repack_writer_message_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_writer_message_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("values").with_data::<i32>(&[1, 2, 3]);
    b.set_attr("note", AttrValue::I64(7));
    b.write(&src).unwrap();

    hdf5_pure::repack(
        &src,
        &dst,
        &RepackOptions::new().reject_unknown_messages_only_a_writer_must_understand(),
    )
    .unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(
        f.dataset("values").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(f.root().attrs().unwrap()["note"], AttrValue::I64(7));
}

#[test]
fn rejects_nonexistent_drop_path() {
    let src = temp::temp_path("hdf5_pure_repack_baddrop_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_baddrop_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("present").with_data::<i32>(&[1]);
    b.write(&src).unwrap();

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path("absent")).unwrap_err();
    let Error::RepackUnsupported(actual) = err else {
        panic!("unexpected error: {err:?}");
    };
    assert_eq!(actual, "drop path does not exist in the source: \"absent\"");
    // Nothing should have been written to dst.
    assert!(
        !dst.exists(),
        "dst must not be created when the repack fails"
    );
}

#[test]
fn verbatim_chunk_copy_preserves_compressed_bytes() {
    // A chunked + deflate dataset: repack copies its compressed chunks verbatim,
    // so the values read back are byte-identical and the dataset stays chunked +
    // compressed (the file remains far smaller than the raw element bytes).
    let src = temp::temp_path("hdf5_pure_repack_verbatim_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_verbatim_dst.h5");
    // Highly compressible data so the filter's survival is observable by size.
    let data: Vec<i32> = (0..4096).map(|i| i % 4).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("vals")
        .with_data::<i32>(&data)
        .with_chunks(&[512])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let ds = f.dataset("vals").unwrap();
    assert_eq!(
        ds.read::<i32>().unwrap(),
        data,
        "values must round-trip exactly"
    );
    assert!(
        ds.chunk_cache_stats().index_loaded(),
        "repacked dataset must still be chunked"
    );
    assert!(
        std::fs::metadata(&dst).unwrap().len() < 4096 * 4,
        "deflate filter must survive (file smaller than raw element bytes)"
    );
}

#[test]
fn repacks_multichunk_2d_fixed_array() {
    // A 2D dataset chunked into a 2x2 grid uses a v4 Fixed Array index. Repack's
    // verbatim path must lay the four chunks back in dense grid order so the
    // values round-trip exactly.
    let src = temp::temp_path("hdf5_pure_repack_fa_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_fa_dst.h5");
    // 4x4 grid, chunk 2x2 -> a 2x2 chunk grid (four chunks).
    let data: Vec<f64> = (0..16).map(|i| i as f64 * 1.5).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("grid")
        .with_data::<f64>(&data)
        .with_shape(&[4, 4])
        .with_chunks(&[2, 2])
        .with_deflate(DeflateLevel::Four);
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let ds = f.dataset("grid").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![4, 4]);
    assert_eq!(ds.read::<f64>().unwrap(), data);
    assert!(ds.chunk_cache_stats().index_loaded());
}

#[test]
fn repacks_resizable_extensible_array() {
    // An unlimited-maxshape dataset uses a v4 Extensible Array index. Repack must
    // carry the maxshape through and reproduce the values exactly.
    let src = temp::temp_path("hdf5_pure_repack_ea_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_ea_dst.h5");
    let data: Vec<i64> = (0..1000).collect();
    Unlimited::new("series", &data, 128)
        .filters(&[Filter::Deflate(DeflateLevel::Three)])
        .pure_create(&src);

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let ds = f.dataset("series").unwrap();
    assert_eq!(ds.read::<i64>().unwrap(), data);
    // Maxshape (resizability) is carried through.
    assert_eq!(ds.shape().unwrap(), vec![1000]);
    assert!(ds.chunk_cache_stats().index_loaded());
}

#[cfg(feature = "zfp")]
#[test]
fn roundtrips_zfp_verbatim() {
    // ZFP is a lossy filter this crate's read-raw path would refuse to re-encode,
    // but a chunked dataset's compressed chunks are copied verbatim, so repack
    // reproduces the stored (lossy-compressed) values byte-exact. The values read
    // back from the repacked file must equal those read back from the source.
    let src = temp::temp_path("hdf5_pure_repack_zfp_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_zfp_dst.h5");
    let data: Vec<f64> = (0..1024).map(|i| (i as f64).sin()).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("vals")
        .with_data::<f64>(&data)
        .with_chunks(&[256])
        .with_zfp(ZfpRate::try_from(32.0).unwrap());
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let src_vals = hdf5_pure::File::open(&src)
        .unwrap()
        .dataset("vals")
        .unwrap()
        .read::<f64>()
        .unwrap();
    let dst_f = hdf5_pure::File::open(&dst).unwrap();
    let dst_ds = dst_f.dataset("vals").unwrap();
    assert_eq!(
        dst_ds.read::<f64>().unwrap(),
        src_vals,
        "verbatim ZFP chunk copy must reproduce the stored values exactly"
    );
    assert!(
        dst_ds.chunk_cache_stats().index_loaded(),
        "repacked ZFP dataset must still be chunked"
    );
}

#[test]
fn repacks_single_chunk_filtered_verbatim() {
    // A dataset whose single chunk covers the whole dataset uses the v4
    // single-chunk index. The verbatim path must carry the chunk's real filter
    // mask into that index and reproduce the values exactly.
    let src = temp::temp_path("hdf5_pure_repack_single_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_single_dst.h5");
    let data: Vec<i32> = (0..256).map(|i| i % 5).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("vals")
        .with_data::<i32>(&data)
        .with_chunks(&[256]) // one chunk covers all 256 elements
        .with_deflate(DeflateLevel::Six);
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    let ds = f.dataset("vals").unwrap();
    assert_eq!(ds.read::<i32>().unwrap(), data);
    assert!(ds.chunk_cache_stats().index_loaded());
}

#[test]
fn repacks_chunked_dataset_from_a_userblock_file() {
    // The source carries a userblock (non-zero base address), so its chunk index
    // and chunk data are stored base-relative. Repack reads each chunk verbatim
    // from the source; it must apply the base address, or it reads the wrong bytes
    // and produces a corrupt copy.
    let src = temp::temp_path("hdf5_pure_repack_ub_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_ub_dst.h5");
    let data: Vec<f64> = (0..1000).map(|i| i as f64 * 0.25).collect();
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    b.create_dataset("chk")
        .with_data::<f64>(&data)
        .with_shape(&[1000])
        .with_deflate(DeflateLevel::Six);
    b.create_dataset("plain").with_data::<f64>(&[1.0, 2.0, 3.0]);
    std::fs::write(&src, b.finish().unwrap()).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(f.dataset("chk").unwrap().read::<f64>().unwrap(), data);
    assert_eq!(
        f.dataset("plain").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
}

/// A repack carries the source's on-disk format forward.
///
/// The format is the one property whose loss is invisible: the repacked file
/// opens fine here, in `h5py`, and in every current-libhdf5 reader, and refuses
/// to open only in the old library the bound was set for. So it is asserted at
/// the byte the bound decides — the superblock version — rather than through a
/// read that would pass either way.
#[test]
fn preserves_the_source_on_disk_format() {
    let src = temp::temp_path("hdf5_pure_repack_libver_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_libver_dst.h5");
    let mut b = FileBuilder::new();
    b.with_libver_bounds(LibVer::Earliest, LibVer::V18);
    b.create_dataset("values")
        .with_data::<f64>(&[1.0, 2.0, 3.0]);
    b.write(&src).unwrap();
    assert_eq!(superblock::version(&src), 2, "the source is the 1.8 format");

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(superblock::version(&dst), 2, "repack rewrote the format");
    assert_eq!(
        hdf5_pure::File::open(&dst)
            .unwrap()
            .dataset("values")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![1.0, 2.0, 3.0]
    );
}

// The chunked source pairs a version 0 superblock with a version 1 chunk index.
#[test]
fn upgrades_only_where_the_source_format_cannot_hold_the_content() {
    let directory = tempfile::tempdir().unwrap();
    let contiguous = directory.path().join("contiguous.h5");
    let chunked = directory.path().join("chunked.h5");
    let destination = directory.path().join("destination.h5");
    std::fs::write(&contiguous, test_util::legacy::simple_dataset()).unwrap();
    assert_eq!(
        File::open(&contiguous).unwrap().superblock().version(),
        SuperblockVersion::Zero
    );
    hdf5_pure::repack(&contiguous, &destination, &RepackOptions::new()).unwrap();
    {
        let file = File::open(&destination).unwrap();
        assert_eq!(file.superblock().version(), SuperblockVersion::Two);
        test_util_hdf5::legacy::assert_contents(
            &file,
            test_util::legacy::Fixture::SimpleDataset,
            DatatypeByteOrder::LittleEndian,
        );
    }
    let bytes = test_util::legacy_chunked::chunked_deflate();
    std::fs::write(&chunked, &bytes).unwrap();
    {
        let file = File::open(&chunked).unwrap();
        test_util_hdf5::legacy_chunked::assert_source_storage(&file, &bytes);
        test_util_hdf5::legacy_chunked::assert_contents(&file, DatatypeByteOrder::LittleEndian);
    }
    hdf5_pure::repack(&chunked, &destination, &RepackOptions::new()).unwrap();
    let file = File::open(&destination).unwrap();
    test_util_hdf5::legacy_chunked::assert_repacked(&file, DatatypeByteOrder::LittleEndian);
    drop(file);
}

/// An explicit bound is a guarantee, not a preference: content it cannot express
/// is refused rather than upgraded past it, which is the difference between it
/// and the carried-forward default above.
#[test]
fn an_explicit_bound_refuses_content_it_cannot_express() {
    let src = temp::temp_path("hdf5_pure_repack_libver_chunked_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_libver_chunked_dst.h5");
    let data: Vec<f64> = (0..1000).map(|i| i as f64).collect();
    let mut b = FileBuilder::new();
    b.create_dataset("chk")
        .with_data::<f64>(&data)
        .with_shape(&[1000])
        .with_deflate(DeflateLevel::Six);
    b.write(&src).unwrap();

    // Re-target down to 1.8: the chunked dataset cannot be written there.
    let to_v18 = RepackOptions::new().with_libver_bounds(LibVer::Earliest, LibVer::V18);
    let Error::Format(actual) = hdf5_pure::repack(&src, &dst, &to_v18).unwrap_err() else {
        panic!("expected a format error");
    };
    assert_eq!(
        actual,
        FormatError::LibverTooOldForContent {
            content: "a chunked, filtered, or resizable dataset",
            needs: "v1.10",
            writing: "v1.8"
        }
    );

    // And the same bound raised to 1.10 succeeds, so the refusal is about the
    // content and not about the option being set at all.
    let to_v110 = RepackOptions::new().with_libver_bounds(LibVer::V110, LibVer::V110);
    hdf5_pure::repack(&src, &dst, &to_v110).unwrap();
    assert_eq!(superblock::version(&dst), 3);
}

/// Every spelling of one path identifies one object to a drop, as it does to a read.
#[rstest]
#[case::relative("doomed/a")]
#[case::absolute("/doomed/a")]
#[case::repeated_separator("doomed//a")]
#[case::leading_dot("./doomed/a")]
#[case::interior_dot_and_trailing_separator("doomed/./a/")]
fn every_spelling_of_a_drop_path_drops_one_object(#[case] spelling: &str) {
    let src = temp::temp_path("hdf5_pure_repack_drop_spelling_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_drop_spelling_dst.h5");
    let mut b = FileBuilder::new();
    let mut g = b.create_group("doomed");
    g.create_dataset("a").with_data::<i32>(&[1, 2]);
    g.create_dataset("b").with_data::<i32>(&[3, 4]);
    b.add_group(g.finish());
    b.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path(spelling)).unwrap();

    let f = hdf5_pure::File::open(&dst).unwrap();
    assert_eq!(
        f.group("doomed").unwrap().datasets().unwrap(),
        vec!["b".to_string()]
    );
}

#[test]
fn a_drop_path_is_recorded_in_its_root_relative_form() {
    let options = RepackOptions::new()
        .drop_path("/a//b/")
        .drop_path("./c")
        .drop_path("d");
    assert_eq!(options.drop_paths(), ["a/b", "c", "d"]);
}

#[rstest]
#[case::root_separator("/")]
#[case::dot(".")]
#[case::empty("")]
fn a_drop_of_the_root_group_is_rejected(#[case] spelling: &str) {
    let src = temp::temp_path("hdf5_pure_repack_drop_root_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_drop_root_dst.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("keep").with_data::<i32>(&[1]);
    b.write(&src).unwrap();

    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new().drop_path(spelling)).unwrap_err();
    let hdf5_pure::Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(reason, "a repack cannot drop the root group");
    assert!(!dst.exists(), "dst must not be created when a repack fails");
}

/// The fixture's one link has an empty name, which is not a component of an object path, so
/// the object it identifies has no path in the output.
#[test]
fn a_source_link_whose_name_is_not_a_path_component_is_rejected() {
    let dst = temp::temp_path("hdf5_pure_repack_nameless_link_dst.h5");

    let src = temp::temp_path("hdf5_pure_repack_nameless_link_src.h5");
    std::fs::write(
        &src,
        fuzz::fixture_with_recorded_extent("oom_chunked_string_huge_elem.h5"),
    )
    .unwrap();
    let err = hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap_err();
    let hdf5_pure::Error::RepackUnsupported(reason) = &err else {
        panic!("expected RepackUnsupported, got {err:?}");
    };
    assert_eq!(
        reason,
        "root group: the link \"\" has a name that is not a component of an object path, so \
         the object it identifies has no path in the output"
    );
    assert!(!dst.exists(), "dst must not be created when a repack fails");
}

#[rstest]
fn a_repack_that_rebuilds_a_chunked_dataset_writes_the_bytes_of_its_source(
    #[values(
        RebuiltContent::Unallocated,
        RebuiltContent::UnallocatedResizable,
        RebuiltContent::VariableLengthStrings
    )]
    content: RebuiltContent,
    #[values(PartialEdgeFiltering::Apply, PartialEdgeFiltering::Skip)]
    filtering: PartialEdgeFiltering,
) {
    let src = temp::temp_path("hdf5_pure_repack_partial_edge_src.h5");
    let dst = temp::temp_path("hdf5_pure_repack_partial_edge_dst.h5");
    let mut builder = FileBuilder::new();
    let dataset = builder.create_dataset("d");
    content.stage(dataset);
    dataset.with_create_properties(
        DatasetCreateProperties::new()
            .with_chunks(&[4])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six)
            .with_partial_edge_filtering(filtering),
    );
    builder.write(&src).unwrap();

    hdf5_pure::repack(&src, &dst, &RepackOptions::new()).unwrap();

    assert_eq!(std::fs::read(&dst).unwrap(), std::fs::read(&src).unwrap());
}

#[derive(Clone, Copy, Debug)]
enum RebuiltContent {
    Unallocated,
    UnallocatedResizable,
    VariableLengthStrings,
}

impl RebuiltContent {
    fn stage(self, dataset: &mut DatasetBuilder) {
        match self {
            Self::Unallocated => {
                dataset.with_unallocated_storage(Datatype::i32(), &[10]);
            }
            Self::UnallocatedResizable => {
                dataset
                    .with_unallocated_storage(Datatype::i32(), &[10])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            }
            Self::VariableLengthStrings => {
                dataset.with_vlen_strings(&["a", "bb", "ccc", "", "e", "f", "g", "h", "i", "j"]);
            }
        }
    }
}

const WRITER_CONTENT: &[u8] = b"held by the caller";
