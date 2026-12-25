use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::AttrValue;
use rstest::rstest;

use super::super::{REPACK_BUDGET, RepackOptions};
use crate::error::{Error, FormatError};
use crate::reader::{File, FileAccessProperties};
use crate::source::{BytesSource, MetadataCacheConfig};
use crate::type_builders::{GroupBuilder, GroupBuilderExt as _};
use crate::writer::FileBuilder;

#[rstest]
#[case::bytes(OpenSource::Bytes)]
#[case::source_uncached(OpenSource::SourceUncached)]
#[case::source_cached(OpenSource::SourceCached)]
fn stage_and_finish_repacks_retained_objects_and_drops_selected_paths(#[case] mode: OpenSource) {
    let source = open_source(repack_fixture(), mode);
    let options = RepackOptions::new()
        .drop_path("drop_me")
        .drop_path("drop_group");
    let repacked = super::super::stage(&source, &options, REPACK_BUDGET)
        .unwrap()
        .finish()
        .unwrap();

    let output = File::from_bytes(repacked).unwrap();
    assert_eq!(output.root().groups().unwrap(), vec!["keep"]);
    assert_eq!(output.root().datasets().unwrap(), Vec::<String>::new());
    assert_eq!(
        output.root().attrs().unwrap(),
        BTreeMap::from([(String::from("version"), AttrValue::I64(3))])
    );

    let values = output.dataset("keep/values").unwrap();
    assert_eq!(values.read::<i32>().unwrap(), vec![10, 20, 30]);
    assert_eq!(
        values.attrs().unwrap(),
        BTreeMap::from([(
            String::from("label"),
            AttrValue::String(String::from("kept"))
        )])
    );

    let chunked = output.dataset("keep/chunked").unwrap();
    assert_eq!(chunked.read::<i32>().unwrap(), vec![1, 2, 3, 4, 5, 6]);

    let missing = output.dataset("drop_me").unwrap_err();
    let Error::Format(FormatError::PathNotFound(path)) = missing else {
        panic!("expected PathNotFound, got {missing:?}");
    };
    assert_eq!(path, "drop_me");
}

#[test]
fn stage_rejects_dropping_root_and_missing_drop_paths() {
    let source = File::from_bytes(repack_fixture()).unwrap();

    let root_err =
        super::super::stage(&source, &RepackOptions::new().drop_path("/"), REPACK_BUDGET)
            .err()
            .unwrap();
    let Error::RepackUnsupported(reason) = root_err else {
        panic!("expected RepackUnsupported, got {root_err:?}");
    };
    assert_eq!(reason, "a repack cannot drop the root group");

    let missing_err = super::super::stage(
        &source,
        &RepackOptions::new().drop_path("absent"),
        REPACK_BUDGET,
    )
    .err()
    .unwrap();
    let Error::RepackUnsupported(reason) = missing_err else {
        panic!("expected RepackUnsupported, got {missing_err:?}");
    };
    assert_eq!(reason, "drop path does not exist in the source: \"absent\"");
}

fn open_source(bytes: Vec<u8>, mode: OpenSource) -> File {
    match mode {
        OpenSource::Bytes => File::from_bytes(bytes).unwrap(),
        OpenSource::SourceCached => File::from_source_with_options(
            BytesSource::new(bytes),
            FileAccessProperties::new().with_metadata_cache(MetadataCacheConfig::new(64 * 1024)),
        )
        .unwrap(),
        OpenSource::SourceUncached => File::from_source(BytesSource::new(bytes)).unwrap(),
    }
}

fn repack_fixture() -> Vec<u8> {
    let mut builder = FileBuilder::new();
    builder.set_attr("version", AttrValue::I64(3));

    let mut keep = GroupBuilder::new("keep");
    keep.create_dataset("values")
        .with_data(&[10_i32, 20, 30])
        .set_attr("label", AttrValue::String(String::from("kept")));
    keep.create_dataset("chunked")
        .with_data(&[1_i32, 2, 3, 4, 5, 6])
        .with_chunks(&[4]);
    builder.add_group(keep.finish());

    let mut dropped = GroupBuilder::new("drop_group");
    dropped.create_dataset("old").with_data(&[99_i32]);
    builder.add_group(dropped.finish());

    builder.create_dataset("drop_me").with_data(&[0.0_f64; 8]);
    builder.finish().unwrap()
}

#[derive(Clone, Copy)]
enum OpenSource {
    Bytes,
    SourceCached,
    SourceUncached,
}
