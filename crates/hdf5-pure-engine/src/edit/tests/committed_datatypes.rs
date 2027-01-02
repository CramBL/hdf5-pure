use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use std::fs;

#[cfg(feature = "deflate")]
use hdf5_pure_core::DeflateLevel;
use hdf5_pure_core::{
    AttrValue, CharacterSet, ComplexType, Datatype, FileSpaceSettings, FloatingPointType,
    IterationOrder, MaxExtent, MessageType as CoreMessageType, OffsetWidth, PhysicalAddress,
    RelativeAddress, SoftLink, StringPadding, VariableLengthType,
};
use hdf5_pure_format::__private::{
    AttributeInfoMessage, DecodePrefix as _, Encode as _, LinkInfoMessage, write,
};
use rstest::rstest;
use test_util::checksum;
use test_util::datatype;
use test_util::legacy;
use test_util::object_header::{
    Message, MessageFlags, MessageType, v1 as v1_header, v2 as v2_header,
};
use test_util_hdf5::global_heap::Fixture;

use crate::edit::WriteEngine;
use crate::edit::object_header;
use crate::error::{Error, FormatError};
use crate::file_lock::FileLocking;
use crate::object_path::ObjectPathBuf;
use crate::type_builders::{DatasetBuilderExt as _, ObjectRefTarget};
use crate::{
    CreationOrder, File, FileAccessProperties, FileBuilder, LibVer, LinkPhaseChange, Object,
};

#[test]
fn commit_datatype_interleaves_with_tracked_and_indexed_link_creation_order_and_dense_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("commit-datatype-link-order.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .create_group_with("ordered", |group| {
            group
                .with_link_creation_order(CreationOrder::Indexed)
                .with_link_phase_change(LinkPhaseChange::new(4, 2).unwrap())
                .commit_datatype("t0", Datatype::i32())
                .create_dataset("d1", |ds| {
                    ds.with_data::<i32>(&[1]);
                })
                .create_soft_link("s2", SoftLink::new("/ordered/d1").unwrap())
                .create_group("g3")
                .commit_datatype("t4", Datatype::f64())
                .commit_datatype("t5", Datatype::u8());
        })
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let names: Vec<String> = reopened
        .group("ordered")
        .unwrap()
        .links_in_order(IterationOrder::CreationOrder)
        .unwrap()
        .map(|link| link.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(names, vec!["t0", "d1", "s2", "g3", "t4", "t5"]);
    assert_eq!(
        reopened.root().named_datatype("ordered/t0").unwrap(),
        Datatype::i32()
    );
    assert_eq!(
        reopened.root().named_datatype("ordered/t4").unwrap(),
        Datatype::f64()
    );
    assert_eq!(
        reopened.root().named_datatype("ordered/t5").unwrap(),
        Datatype::u8()
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn commit_datatype_converts_symbol_table_group_and_supports_discard_and_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("symtab-committed-dt.h5");
    fs::write(&path, legacy::nested_groups()).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.group("a")
        .unwrap()
        .commit_datatype("temp", Datatype::i32())
        .unwrap();
    assert_eq!(
        file.group("a").unwrap().named_datatypes().unwrap(),
        vec!["temp"]
    );
    file.group("a").unwrap().delete("temp").unwrap();
    assert!(
        file.group("a")
            .unwrap()
            .named_datatypes()
            .unwrap()
            .is_empty()
    );

    file.group("a")
        .unwrap()
        .commit_datatype("kept", Datatype::f32())
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(
        file.root().named_datatype("a/kept").unwrap(),
        Datatype::f32()
    );
    file.group("a").unwrap().delete("kept").unwrap();
    file.group("a")
        .unwrap()
        .commit_datatype("kept", Datatype::f64())
        .unwrap();
    assert_eq!(
        file.root().named_datatype("a/kept").unwrap(),
        Datatype::f64()
    );
    file.group("a").unwrap().delete("kept").unwrap();
    assert_eq!(
        file.root().named_datatype("a/kept").unwrap(),
        Datatype::f32()
    );
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert!(
        reopened
            .group("a")
            .unwrap()
            .named_datatypes()
            .unwrap()
            .is_empty()
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn commit_datatype_rejects_invalid_paths_libver_and_staged_group_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("commit-datatype-errors.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new().with_libver_bounds(LibVer::V110, LibVer::V110),
    )
    .unwrap();
    let err = file
        .root()
        .create_group_with("rolled", |group| {
            group
                .commit_datatype("ok_dt", Datatype::i32())
                .commit_datatype("bad\0name", Datatype::f64());
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::InvalidLinkName(_))),
        "{err:?}"
    );
    assert!(file.root().groups().unwrap().is_empty());
    assert!(file.root().named_datatypes().unwrap().is_empty());

    let complex = Datatype::Complex(ComplexType::new(FloatingPointType::f64()).unwrap());
    file.root().commit_datatype("cplx", complex).unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::LibverTooOldForContent { .. })
        ),
        "{err:?}"
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn object_reference_dataset_targets_same_commit_committed_datatype() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ref-to-same-commit-dt.h5");
    FileBuilder::new().write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("target_dt", Datatype::i64())
        .unwrap();
    drop(
        file.root()
            .create_dataset("refs", |ds| {
                ds.with_path_references(&["target_dt"]);
            })
            .unwrap(),
    );
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    let derefs = reopened.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(derefs.len(), 1);
    assert!(matches!(derefs[0], Object::NamedDatatype(ref dt) if dt == &Datatype::i64()));
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn set_attr_committed_targets_existing_and_same_commit_datatypes_across_objects(
    #[case] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("set-attr-committed.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("existing_i32", Datatype::i32());
    builder.create_group("existing_group");
    builder.create_dataset("ds").with_data::<i32>(&[10, 20]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    drop(file.root().create_group("types").unwrap());
    file.root()
        .commit_datatype("types/staged_f64", Datatype::f64())
        .unwrap();
    let root = file.root();
    let existing_group = file.group("existing_group").unwrap();
    let mut ds = file.dataset("ds").unwrap();

    if dense {
        for i in 0..9_i32 {
            let name = format!("pad_{i}");
            root.set_attr(&name, AttrValue::I32(i)).unwrap();
            existing_group.set_attr(&name, AttrValue::I32(i)).unwrap();
            ds.set_attr(&name, AttrValue::I32(i)).unwrap();
        }
    }

    root.set_attr_committed("from_existing", AttrValue::I32(1), "existing_i32")
        .unwrap();
    root.set_attr_committed("from_staged", AttrValue::F64(2.5), "/types/staged_f64")
        .unwrap();
    existing_group
        .set_attr_committed("g_existing", AttrValue::I32(3), "/existing_i32")
        .unwrap();
    existing_group
        .set_attr_committed("g_staged", AttrValue::F64(4.5), "types/staged_f64")
        .unwrap();
    ds.set_attr_committed("d_existing", AttrValue::I32(5), "existing_i32")
        .unwrap();
    ds.set_attr_committed("d_staged", AttrValue::F64(6.5), "types/staged_f64")
        .unwrap();

    file.root()
        .create_group_with("new_group", |group| {
            if dense {
                for i in 0..9_i32 {
                    group.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
            group
                .set_attr_committed("ng_existing", AttrValue::I32(7), "existing_i32")
                .set_attr_committed("ng_staged", AttrValue::F64(8.5), "types/staged_f64");
        })
        .unwrap();

    drop(ds);
    drop(existing_group);
    drop(root);
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("existing_i32")
            .unwrap(),
        5
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("types/staged_f64")
            .unwrap(),
        5
    );
    assert_eq!(
        reopened
            .root()
            .attr("from_existing")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(1)
    );
    assert_eq!(
        reopened
            .root()
            .attr("from_staged")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(2.5)
    );
    assert_eq!(
        reopened
            .group("existing_group")
            .unwrap()
            .attr("g_existing")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(3)
    );
    assert_eq!(
        reopened
            .group("existing_group")
            .unwrap()
            .attr("g_staged")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(4.5)
    );
    assert_eq!(
        reopened
            .dataset("ds")
            .unwrap()
            .attr("d_existing")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(5)
    );
    assert_eq!(
        reopened
            .dataset("ds")
            .unwrap()
            .attr("d_staged")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(6.5)
    );
    assert_eq!(
        reopened
            .group("new_group")
            .unwrap()
            .attr("ng_existing")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(7)
    );
    assert_eq!(
        reopened
            .group("new_group")
            .unwrap()
            .attr("ng_staged")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(8.5)
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn vlen_string_attributes_with_committed_vlen_datatype_work_in_compact_and_dense_storage(
    #[case] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vlen-committed-attr.h5");
    let vlen_utf8 = Datatype::from(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    let mut builder = FileBuilder::new();
    builder.commit_datatype("existing_vstr", vlen_utf8.clone());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("staged_vstr", vlen_utf8)
        .unwrap();
    if dense {
        for i in 0..9_i32 {
            file.root()
                .set_attr(&format!("p{i}"), AttrValue::I32(i))
                .unwrap();
        }
    }
    file.root()
        .set_attr_committed(
            "a_existing",
            AttrValue::VarLenString("hello existing".into()),
            "existing_vstr",
        )
        .unwrap();
    file.root()
        .set_attr_committed(
            "a_staged",
            AttrValue::VarLenString("hello staged".into()),
            "staged_vstr",
        )
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("existing_vstr")
            .unwrap(),
        2
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("staged_vstr")
            .unwrap(),
        2
    );
    assert_eq!(
        reopened
            .root()
            .attr("a_existing")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::VarLenString("hello existing".into())
    );
    assert_eq!(
        reopened
            .root()
            .attr("a_staged")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::VarLenString("hello staged".into())
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn compact_dense_transitions_preserve_unchanged_committed_attributes_with_zero_refcount_delta() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compact-dense-transition.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("shared", Datatype::i32());
    builder.set_attr_committed("kept", AttrValue::I32(99), "shared");
    for i in 0..7_i32 {
        builder.set_attr(&format!("a{i}"), AttrValue::I32(i));
    }
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().named_datatype_references("shared").unwrap(), 2);
    file.root().set_attr("a7", AttrValue::I32(7)).unwrap();
    file.root().set_attr("a8", AttrValue::I32(8)).unwrap();
    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("shared").unwrap(), 2);
    assert_eq!(
        file.root().attr("kept").unwrap().unwrap().value().unwrap(),
        AttrValue::I32(99)
    );

    for i in 0..6_i32 {
        file.root().remove_attr(&format!("a{i}")).unwrap();
    }
    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("shared").unwrap(), 2);
    assert_eq!(
        file.root().attr("kept").unwrap().unwrap().value().unwrap(),
        AttrValue::I32(99)
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn v1_header_accepts_committed_datatype_attributes_for_existing_and_staged_types() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1-committed-attr.h5");
    fs::write(&path, legacy::nested_groups()).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("t_existing", Datatype::i32())
        .unwrap();
    file.commit().unwrap();

    file.root()
        .commit_datatype("t_staged", Datatype::f64())
        .unwrap();
    file.group("a")
        .unwrap()
        .set_attr_committed("a1", AttrValue::I32(11), "t_existing")
        .unwrap();
    file.group("a")
        .unwrap()
        .set_attr_committed("a2", AttrValue::F64(22.5), "t_staged")
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("t_existing")
            .unwrap(),
        2
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("t_staged")
            .unwrap(),
        2
    );
    assert_eq!(
        reopened
            .group("a")
            .unwrap()
            .attr("a1")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(11)
    );
    assert_eq!(
        reopened
            .group("a")
            .unwrap()
            .attr("a2")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::F64(22.5)
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn multiple_staged_ops_on_same_attribute_count_only_surviving_increments_and_single_decrement(
    #[case] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi-op-attr-refcounts.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("t0", Datatype::i32());
    builder.commit_datatype("t1", Datatype::i32());
    builder.commit_datatype("t2", Datatype::i32());
    if dense {
        for i in 0..9_i32 {
            builder.set_attr(&format!("p{i}"), AttrValue::I32(i));
        }
    }
    builder.set_attr_committed("target", AttrValue::I32(1), "t0");
    builder.set_attr_committed("removed", AttrValue::I32(2), "t0");
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().named_datatype_references("t0").unwrap(), 3);
    assert_eq!(file.root().named_datatype_references("t1").unwrap(), 1);
    assert_eq!(file.root().named_datatype_references("t2").unwrap(), 1);

    file.root()
        .set_attr_committed("target", AttrValue::I32(10), "t1")
        .unwrap();
    file.root()
        .set_attr_committed("target", AttrValue::I32(20), "t2")
        .unwrap();

    file.root()
        .set_attr_committed("removed", AttrValue::I32(30), "t1")
        .unwrap();
    file.root().remove_attr("removed").unwrap();

    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("t0").unwrap(), 1);
    assert_eq!(file.root().named_datatype_references("t1").unwrap(), 1);
    assert_eq!(file.root().named_datatype_references("t2").unwrap(), 2);
    assert_eq!(
        file.root()
            .attr("target")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(20)
    );
    assert!(file.root().attr("removed").unwrap().is_none());
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn set_attr_committed_rejects_invalid_unknown_mismatched_read_only_and_pending_targets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("set-attr-committed-errors.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("t_i32", Datatype::i32());
    builder
        .create_group("g")
        .commit_datatype("t_nested", Datatype::i32());
    builder.create_group("sub");
    builder.create_dataset("ds").with_data::<i32>(&[1]);
    builder.create_soft_link("soft_to_t", SoftLink::new("/t_i32").unwrap());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    let err = file
        .root()
        .set_attr_committed("a", AttrValue::I32(1), "bad\0path")
        .unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::InvalidLinkName(_))),
        "{err:?}"
    );
    let err = file
        .dataset("ds")
        .unwrap()
        .set_attr_committed("a", AttrValue::I32(1), "bad\0path")
        .unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::InvalidLinkName(_))),
        "{err:?}"
    );

    for (label, target) in [
        ("missing", "missing_dt"),
        ("root", ""),
        ("root slash", "/"),
        ("group", "sub"),
        ("dataset", "ds"),
        ("soft link", "soft_to_t"),
    ] {
        file.root()
            .set_attr_committed("a", AttrValue::I32(1), target)
            .unwrap();
        let err = file.commit().unwrap_err();
        assert!(
            matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(_))),
            "{label}: {err:?}"
        );
    }

    file.root().delete("t_i32").unwrap();
    file.root()
        .set_attr_committed("a", AttrValue::I32(1), "t_i32")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == "t_i32"),
        "{err:?}"
    );

    file.root().delete("g").unwrap();
    drop(file.root().create_group("g").unwrap());
    file.root()
        .set_attr_committed("a", AttrValue::I32(1), "g/t_nested")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == "g/t_nested"),
        "{err:?}"
    );

    file.root()
        .create_soft_link("staged_soft", SoftLink::new("/t_i32").unwrap())
        .unwrap();
    file.root()
        .set_attr_committed("a", AttrValue::I32(1), "staged_soft")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == "staged_soft"),
        "{err:?}"
    );

    file.root()
        .set_attr_committed("tag", AttrValue::F64(1.0), "t_i32")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::CommittedDatatypeMismatch {
                ref path,
                ref user,
            }) if path == "t_i32" && user == "root attribute \"tag\""
        ),
        "{err:?}"
    );

    file.group("sub")
        .unwrap()
        .set_attr_committed("tag", AttrValue::F64(1.0), "t_i32")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::CommittedDatatypeMismatch {
                ref path,
                ref user,
            }) if path == "t_i32" && user == "attribute \"tag\" of group \"sub\""
        ),
        "{err:?}"
    );

    file.dataset("ds")
        .unwrap()
        .set_attr_committed("tag", AttrValue::F64(1.0), "t_i32")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::CommittedDatatypeMismatch {
                ref path,
                ref user,
            }) if path == "t_i32" && user == "attribute \"tag\" of dataset \"ds\""
        ),
        "{err:?}"
    );

    file.root()
        .set_attr_committed("bad_first", AttrValue::F64(1.0), "t_i32")
        .unwrap();
    file.root()
        .set_attr("bad_first", AttrValue::I32(1))
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::CommittedDatatypeMismatch { .. })
        ),
        "{err:?}"
    );

    file.close().unwrap();

    let readonly = File::open(&path).unwrap();
    assert!(matches!(
        readonly.root().commit_datatype("ro", Datatype::i32()),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(
        readonly
            .root()
            .set_attr_committed("a", AttrValue::I32(1), "t_i32"),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(
        readonly
            .dataset("ds")
            .unwrap()
            .set_attr_committed("a", AttrValue::I32(1), "t_i32"),
        Err(Error::ReadOnly)
    ));
    readonly.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    let mut pending_ds = file
        .root()
        .create_dataset("pending", |ds| {
            ds.with_data::<i32>(&[1]);
        })
        .unwrap();
    assert!(matches!(
        pending_ds.set_attr_committed("a", AttrValue::I32(1), "t_i32"),
        Err(Error::NotCommitted(ref p)) if p == "pending"
    ));
    drop(pending_ds);
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn target_committed_datatype_with_shared_flag_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shared-flag-committed-dt.h5");
    let mut fixture = Fixture::new();
    let real_dt = fixture.append_header(vec![Message::new(
        MessageType::DATATYPE,
        &datatype::f64_le(),
    )]);
    let shared_ref =
        write::SharedReference::object_header(OffsetWidth::Eight, RelativeAddress::new(real_dt))
            .unwrap()
            .to_bytes()
            .unwrap();
    let bogus = fixture.append_header(vec![
        Message::new(MessageType::DATATYPE, &shared_ref).with_flags(MessageFlags::SHARED),
    ]);
    fixture.link("real_dt", real_dt);
    fixture.link("bogus_dt", bogus);
    fixture.write(&path);

    let file = File::open_rw(&path).unwrap();
    file.root()
        .set_attr_committed("a", AttrValue::F64(1.0), "bogus_dt")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == "bogus_dt"),
        "{err:?}"
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn anonymous_committed_datatype_reclaims_when_last_attribute_removed_without_delete() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("anonymous-committed-reclaim.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.commit_datatype("anon_dt", Datatype::i32());
    builder.set_attr_committed("holder", AttrValue::I32(7), "anon_dt");
    builder
        .create_dataset("survivor")
        .with_data::<i32>(&[1, 2, 3]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().named_datatype_references("anon_dt").unwrap(), 2);
    file.root().delete("anon_dt").unwrap();
    file.commit().unwrap();
    assert!(file.root().named_datatypes().unwrap().is_empty());
    assert_eq!(
        file.root()
            .attr("holder")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(7)
    );
    let free_before = file.reusable_space_stats().unwrap().reusable_free_bytes();

    file.root().remove_attr("holder").unwrap();
    file.commit().unwrap();
    let free_after = file.reusable_space_stats().unwrap().reusable_free_bytes();
    assert!(
        free_after > free_before,
        "expected anonymous committed datatype header reclamation: before={free_before}, after={free_after}"
    );
    assert!(file.root().attr("holder").unwrap().is_none());
    assert_eq!(
        file.dataset("survivor").unwrap().read::<i32>().unwrap(),
        [1, 2, 3]
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn same_commit_release_and_reacquire_keeps_refcount_exact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("release-reacquire.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("t", Datatype::i32());
    builder.set_attr_committed("a", AttrValue::I32(1), "t");
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().named_datatype_references("t").unwrap(), 2);

    file.root().remove_attr("a").unwrap();
    file.root()
        .set_attr_committed("b", AttrValue::I32(2), "t")
        .unwrap();
    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("t").unwrap(), 2);
    assert!(file.root().attr("a").unwrap().is_none());
    assert_eq!(
        file.root().attr("b").unwrap().unwrap().value().unwrap(),
        AttrValue::I32(2)
    );

    file.root()
        .set_attr_committed("b", AttrValue::I32(3), "t")
        .unwrap();
    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("t").unwrap(), 2);
    assert_eq!(
        file.root().attr("b").unwrap().unwrap().value().unwrap(),
        AttrValue::I32(3)
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn replacing_committed_datatype_and_referencing_replacement_in_one_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace-and-reference-same-commit.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("t", Datatype::i32());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("t").unwrap();
    file.root().commit_datatype("t", Datatype::f64()).unwrap();
    file.root()
        .set_attr_committed("a", AttrValue::F64(3.5), "t")
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.root().named_datatype("t").unwrap(),
        Datatype::f64()
    );
    assert_eq!(reopened.root().named_datatype_references("t").unwrap(), 2);
    assert_eq!(
        reopened.root().attr("a").unwrap().unwrap().value().unwrap(),
        AttrValue::F64(3.5)
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn deleting_group_and_dataset_cascades_committed_datatype_decrements_and_reclaims_anonymous() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cascade-dying-committed-refs.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.commit_datatype("kept_dt", Datatype::i32());
    builder.commit_datatype("dying_dt", Datatype::i32());
    builder.create_group_with("g", |group| {
        for i in 0..9_i32 {
            group.set_attr(&format!("p{i}"), AttrValue::I32(i));
        }
        group.set_attr_committed("dense_ref", AttrValue::I32(1), "kept_dt");
        group
            .create_dataset("ds")
            .with_data::<i32>(&[10, 20])
            .with_committed_datatype("kept_dt")
            .set_attr_committed("ds_attr", AttrValue::I32(2), "dying_dt");
    });
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().named_datatype_references("kept_dt").unwrap(), 3);
    assert_eq!(
        file.root().named_datatype_references("dying_dt").unwrap(),
        2
    );

    file.root().delete("dying_dt").unwrap();
    file.commit().unwrap();
    assert!(file.root().named_datatypes().unwrap() == ["kept_dt"]);

    file.root().delete("g").unwrap();
    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("kept_dt").unwrap(), 1);
    assert!(file.root().groups().unwrap().is_empty());
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn refcount_overflow_and_undersized_header_increment_are_rejected_without_corrupting_file() {
    let dir = tempfile::tempdir().unwrap();

    let overflow_path = dir.path().join("refcount-overflow.h5");
    let mut fixture = Fixture::new();
    let dt_addr = fixture.append_header(vec![
        Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        Message::reference_count(u32::MAX),
        Message::nil(32),
    ]);
    fixture.link("max_dt", dt_addr);
    fixture.write(&overflow_path);
    let before = fs::read(&overflow_path).unwrap();

    let file = File::open_rw(&overflow_path).unwrap();
    assert_eq!(
        file.root().named_datatype_references("max_dt").unwrap(),
        u32::MAX
    );
    file.root()
        .set_attr_committed("a", AttrValue::F64(1.0), "max_dt")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("the planned reference count does not fit its stored field")
        ),
        "{err:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&overflow_path).unwrap(), before);

    let undersized_path = dir.path().join("undersized-committed-dt.h5");
    let mut fixture = Fixture::new();
    let tiny_dt = write::Datatype::new(&Datatype::u8(), OffsetWidth::Eight)
        .unwrap()
        .to_bytes();
    let tiny_hdr = v2_header::Header::new()
        .message(Message::new(MessageType::DATATYPE, &tiny_dt))
        .build();
    let tiny_addr = u64::try_from(fixture.image.append(&tiny_hdr)).unwrap();
    fixture.link("tiny_dt", tiny_addr);
    fixture.write(&undersized_path);
    let before_tiny = fs::read(&undersized_path).unwrap();

    let file = File::open_rw(&undersized_path).unwrap();
    file.root()
        .set_attr_committed("a", AttrValue::U8(1), "tiny_dt")
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "cannot relocate an undersized object header with multiple hard links"
            )
        ),
        "{err:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&undersized_path).unwrap(), before_tiny);

    let v1_underflow_path = dir.path().join("v1-underflow.h5");
    let mut fixture = Fixture::new();
    let mut dt = datatype::f64_le();
    dt.resize(dt.len().next_multiple_of(8), 0);
    let v1_hdr = v1_header::Header::new()
        .reference_count(1)
        .message(Message::new(MessageType::DATATYPE, &dt))
        .build();
    let v1_addr = u64::try_from(fixture.image.append(&v1_hdr)).unwrap();
    fixture.link("alias_a", v1_addr);
    fixture.link("alias_b", v1_addr);
    fixture.write(&v1_underflow_path);

    let file = File::open_rw(&v1_underflow_path).unwrap();
    file.root().delete("alias_a").unwrap();
    file.root().delete("alias_b").unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("the planned reference count drops below one")
        ),
        "{err:?}"
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn hard_linked_committed_datatype_handles_aliased_increment_and_unlink_in_one_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("aliased-committed-dt.h5");
    let mut fixture = Fixture::new();
    let dt_addr = fixture.append_header(vec![
        Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        Message::reference_count(2),
        Message::nil(32),
    ]);
    fixture.link("t1", dt_addr);
    fixture.link("t2", dt_addr);
    fixture.write(&path);

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.root().named_datatype_references("t1").unwrap(), 2);
    file.root().delete("t1").unwrap();
    file.root()
        .set_attr_committed("a", AttrValue::F64(3.5), "t2")
        .unwrap();
    file.commit().unwrap();
    assert_eq!(file.root().named_datatype_references("t2").unwrap(), 2);
    assert_eq!(
        file.root().attr("a").unwrap().unwrap().value().unwrap(),
        AttrValue::F64(3.5)
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn replacing_inline_attribute_with_committed_attribute_preserves_sibling_attributes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tracked-committed-attr-order.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("t", Datatype::i32());
    builder.set_attr("first", AttrValue::I32(1));
    builder.set_attr("second", AttrValue::I32(2));
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .set_attr_committed("first", AttrValue::I32(10), "t")
        .unwrap();
    file.root()
        .set_attr_committed("third", AttrValue::I32(30), "t")
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(reopened.root().named_datatype_references("t").unwrap(), 3);
    assert_eq!(
        reopened
            .root()
            .attr("first")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(10)
    );
    assert_eq!(
        reopened
            .root()
            .attr("second")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(2)
    );
    assert_eq!(
        reopened
            .root()
            .attr("third")
            .unwrap()
            .unwrap()
            .value()
            .unwrap(),
        AttrValue::I32(30)
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn staged_committed_datatype_visibility_scopes_parents_replacements_and_dereferenced_groups() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("staged-visibility-deref.h5");

    let mut builder = FileBuilder::new();
    builder.create_group_with("g", |group| {
        group.create_dataset("old").with_data::<i32>(&[1]);
    });
    builder.create_group("other");
    builder
        .create_dataset("g_ref")
        .with_object_references(vec![ObjectRefTarget::Path(
            ObjectPathBuf::parse("/g").unwrap(),
        )]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("root_dt", Datatype::f64())
        .unwrap();
    file.group("g")
        .unwrap()
        .commit_datatype("sub_dt", Datatype::i32())
        .unwrap();
    file.group("other")
        .unwrap()
        .commit_datatype("other_dt", Datatype::u8())
        .unwrap();

    file.group("g").unwrap().delete("old").unwrap();
    file.group("g")
        .unwrap()
        .commit_datatype("old", Datatype::u16())
        .unwrap();

    assert_eq!(file.root().named_datatypes().unwrap(), vec!["root_dt"]);
    let mut g_dts = file.group("g").unwrap().named_datatypes().unwrap();
    g_dts.sort();
    assert_eq!(g_dts, vec!["old", "sub_dt"]);

    let mut g_links: Vec<String> = file
        .group("g")
        .unwrap()
        .links()
        .unwrap()
        .map(|link| link.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    g_links.sort();
    assert_eq!(g_links, vec!["old", "sub_dt"]);

    let mut derefed = file.dataset("g_ref").unwrap().dereference().unwrap();
    let Object::Group(deref_g) = derefed.remove(0) else {
        panic!("expected dereferenced group");
    };
    let mut deref_dts = deref_g.named_datatypes().unwrap();
    deref_dts.sort();
    assert_eq!(deref_dts, vec!["old", "sub_dt"]);
    let mut deref_links: Vec<String> = deref_g
        .links()
        .unwrap()
        .map(|link| link.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    deref_links.sort();
    assert_eq!(deref_links, vec!["old", "sub_dt"]);
    drop(deref_g);

    assert_eq!(
        file.group("other").unwrap().named_datatypes().unwrap(),
        vec!["other_dt"]
    );
    file.group("other").unwrap().delete("other_dt").unwrap();
    assert!(
        file.group("other")
            .unwrap()
            .named_datatypes()
            .unwrap()
            .is_empty()
    );

    file.root().delete("other").unwrap();
    file.root()
        .create_group_with("other", |group| {
            group.commit_datatype("replaced_dt", Datatype::u32());
        })
        .unwrap();
    assert_eq!(
        file.group("other").unwrap().named_datatypes().unwrap(),
        vec!["replaced_dt"]
    );
    let other_links: Vec<String> = file
        .group("other")
        .unwrap()
        .links()
        .unwrap()
        .map(|link| link.unwrap().name().as_str().unwrap().to_owned())
        .collect();
    assert_eq!(other_links, vec!["replaced_dt"]);

    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn dense_link_edit_without_attr_edits_preserves_heap_shared_with_dense_attributes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense-link-shared-attr-heap.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    builder.create_group_with("g", |group| {
        group.with_link_phase_change(LinkPhaseChange::new(2, 1).unwrap());
        for i in 0..3 {
            group.create_group(&format!("c{i}"));
        }
        for i in 0..9_i32 {
            group.set_attr(&format!("a{i}"), AttrValue::I32(i));
        }
    });
    builder.write(&path).unwrap();

    let g_addr = {
        let reader = File::open(&path).unwrap();
        let addr = PhysicalAddress::new(reader.group("g").unwrap().header_address().unwrap());
        reader.close().unwrap();
        addr
    };

    let (chunk_start, chunk_len, link_heap_addr, attr_body) = {
        let engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
        let chunks = object_header::read_header_chunks(
            engine.image(),
            g_addr,
            engine.address_map(),
            engine.widths(),
        )
        .unwrap();
        assert_eq!(chunks.spans().len(), 1);
        let span = chunks.spans()[0];
        let region = chunks.to_region(engine.widths()).unwrap();
        let mut link_heap = None;
        let mut attr_info_body = None;
        let mut pos = 0;
        while let Some(record) = region.next_record(pos).unwrap() {
            if record.msg_type() == CoreMessageType::LINK_INFO {
                let info = LinkInfoMessage::decode_prefix(record.body(), engine.widths().offsets)
                    .unwrap()
                    .into_value();
                link_heap = info.fractal_heap_address();
            } else if record.msg_type() == CoreMessageType::ATTRIBUTE_INFO {
                let info =
                    AttributeInfoMessage::decode_prefix(record.body(), engine.widths().offsets)
                        .unwrap()
                        .into_value();
                assert!(info.fractal_heap_address().is_some());
                attr_info_body = Some(record.body().to_vec());
            }
            pos = record.range().end;
        }
        let chunk_start = usize::try_from(span.start().get()).unwrap();
        let chunk_len = usize::try_from(span.length()).unwrap();
        (
            chunk_start,
            chunk_len,
            link_heap.unwrap(),
            attr_info_body.unwrap(),
        )
    };

    let mut raw = fs::read(&path).unwrap();
    let rel_pos = raw[chunk_start..chunk_start + chunk_len]
        .windows(attr_body.len())
        .position(|window| window == attr_body.as_slice())
        .unwrap();
    let attr_info_offset = chunk_start + rel_pos;
    let info = AttributeInfoMessage::decode_prefix(
        &raw[attr_info_offset..chunk_start + chunk_len - 4],
        OffsetWidth::Eight,
    )
    .unwrap()
    .into_value();
    let old_attr_heap = info.fractal_heap_address().unwrap().get().to_le_bytes();
    let heap_field_pos = raw[attr_info_offset..chunk_start + chunk_len - 4]
        .windows(8)
        .position(|window| window == old_attr_heap)
        .unwrap();
    raw[attr_info_offset + heap_field_pos..attr_info_offset + heap_field_pos + 8]
        .copy_from_slice(&link_heap_addr.get().to_le_bytes());
    let header_checksum = checksum::lookup3(&raw[chunk_start..chunk_start + chunk_len - 4]);
    raw[chunk_start + chunk_len - 4..chunk_start + chunk_len]
        .copy_from_slice(&header_checksum.to_le_bytes());
    fs::write(&path, raw).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine
        .delete(&ObjectPathBuf::parse("g/c0").unwrap())
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("g/c1").unwrap())
        .unwrap();
    engine.commit().unwrap();

    assert!(
        engine
            .reusable_free_sections()
            .unwrap()
            .sections()
            .iter()
            .all(|section| {
                section.end_address().get() <= link_heap_addr.get()
                    || link_heap_addr.get() < section.address().get()
            }),
        "shared fractal heap at {} must not be reclaimed when ATTRIBUTE_INFO still references it",
        link_heap_addr.get()
    );
    drop(engine);
    dir.close().unwrap();
}

#[rstest]
#[case::compact_fsm(false, false)]
#[case::dense_fsm(true, false)]
#[case::dense_paged(true, true)]
fn create_dataset_with_committed_datatype_and_attrs_across_layouts_and_same_commit_targets(
    #[case] dense: bool,
    #[case] paged: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("create-dataset-committed-dt.h5");
    let vlen_utf8 = Datatype::from(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(if paged {
        FileSpaceSettings::page().with_persistence(true)
    } else {
        FileSpaceSettings::fsm_aggr()
    });
    builder.commit_datatype("existing_i32", Datatype::i32());
    builder.commit_datatype("replaced_dt", Datatype::u8());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("replaced_dt").unwrap();
    file.root()
        .commit_datatype("replaced_dt", Datatype::f64())
        .unwrap();
    file.root()
        .create_group_with("types", |group| {
            group
                .commit_datatype("staged_f64", Datatype::f64())
                .commit_datatype("staged_vstr", vlen_utf8.clone());
        })
        .unwrap();

    let contig_ds = file
        .root()
        .create_dataset("contig", |ds| {
            ds.with_data::<i32>(&[10, 20, 30])
                .with_committed_datatype("existing_i32")
                .set_attr_committed("a_existing", AttrValue::I32(7), "/existing_i32")
                .set_attr_committed("a_staged", AttrValue::F64(1.25), "types/staged_f64")
                .set_attr_committed(
                    "a_vstr",
                    AttrValue::VarLenString("shared vlen".into()),
                    "/types/staged_vstr",
                );
            if dense {
                for i in 0..8_i32 {
                    ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
        })
        .unwrap();
    assert_eq!(contig_ds.datatype().unwrap(), Datatype::i32());
    drop(contig_ds);

    file.root()
        .create_dataset("contig_empty", |ds| {
            ds.with_unallocated_storage(Datatype::f64(), &[0])
                .with_committed_datatype("/types/staged_f64")
                .set_attr_committed("tag", AttrValue::I32(9), "existing_i32");
        })
        .unwrap();

    file.root()
        .create_group_with("nested", |group| {
            group.create_dataset("chunked_filtered", |ds| {
                ds.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0])
                    .with_chunks(&[2])
                    .with_fletcher32()
                    .with_committed_datatype("replaced_dt")
                    .set_attr_committed(
                        "a_vstr",
                        AttrValue::VarLenString("nested vlen".into()),
                        "types/staged_vstr",
                    );
                #[cfg(feature = "deflate")]
                ds.with_deflate(DeflateLevel::Six);
                if dense {
                    for i in 0..9_i32 {
                        ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                    }
                }
            });
        })
        .unwrap();

    file.root()
        .create_dataset("chunked_unalloc", |ds| {
            ds.with_unallocated_storage(Datatype::i32(), &[8])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_committed_datatype("existing_i32");
        })
        .unwrap();

    let mut ext_committed = file
        .root()
        .create_dataset("ext_committed", |ds| {
            ds.with_data::<i32>(&[1, 2])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_committed_datatype("existing_i32")
                .set_attr_committed("a_staged", AttrValue::F64(2.5), "/types/staged_f64");
        })
        .unwrap();
    assert_eq!(ext_committed.datatype().unwrap(), Datatype::i32());
    ext_committed
        .append_staged(|append| {
            append.append(&[3_i32, 4]);
        })
        .unwrap();

    let mut ext_attr_only = file
        .root()
        .create_dataset("ext_attr_only", |ds| {
            ds.with_data::<i32>(&[10, 20])
                .with_chunks(&[4])
                .with_maxshape(&[MaxExtent::unlimited()])
                .set_attr_committed("a_existing", AttrValue::I32(5), "existing_i32");
            #[cfg(feature = "provenance")]
            ds.with_provenance("test-suite", "2027-01-01T00:00:00Z", None);
            if dense {
                for i in 0..9_i32 {
                    ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
        })
        .unwrap();
    ext_attr_only
        .append_staged(|append| {
            append.append(&[30_i32, 40]);
        })
        .unwrap();

    file.commit().unwrap();

    let append_err = ext_committed.append(&[5_i32]).unwrap_err();
    assert!(
        matches!(
            append_err,
            Error::AppendInPlaceUnsupported(
                "dataset has a committed (shared) datatype, dataspace, or filter pipeline"
            )
        ),
        "{append_err:?}"
    );
    ext_attr_only.append(&[50_i32, 60]).unwrap();
    drop(ext_committed);
    drop(ext_attr_only);
    file.close().unwrap();

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("existing_i32")
            .unwrap(),
        7
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("types/staged_f64")
            .unwrap(),
        4
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("types/staged_vstr")
            .unwrap(),
        3
    );
    assert_eq!(
        reopened
            .root()
            .named_datatype_references("replaced_dt")
            .unwrap(),
        2
    );

    let contig = reopened.dataset("contig").unwrap();
    assert_eq!(contig.read::<i32>().unwrap(), [10, 20, 30]);
    assert_eq!(contig.datatype().unwrap(), Datatype::i32());
    let contig_attrs = crate::reader::attrs_map(contig.attrs().unwrap());
    assert_eq!(contig_attrs["a_existing"], AttrValue::I32(7));
    assert_eq!(contig_attrs["a_staged"], AttrValue::F64(1.25));
    assert_eq!(
        contig_attrs["a_vstr"],
        AttrValue::VarLenString("shared vlen".into())
    );
    assert_eq!(
        crate::reader::attr_datatypes_map(contig.attrs().unwrap())["a_vstr"],
        vlen_utf8
    );

    let contig_empty = reopened.dataset("contig_empty").unwrap();
    assert_eq!(contig_empty.datatype().unwrap(), Datatype::f64());
    assert!(contig_empty.read::<f64>().unwrap().is_empty());
    assert_eq!(
        crate::reader::attrs_map(contig_empty.attrs().unwrap())["tag"],
        AttrValue::I32(9)
    );

    let nested = reopened.dataset("nested/chunked_filtered").unwrap();
    assert_eq!(nested.datatype().unwrap(), Datatype::f64());
    assert_eq!(nested.read::<f64>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        crate::reader::attrs_map(nested.attrs().unwrap())["a_vstr"],
        AttrValue::VarLenString("nested vlen".into())
    );

    let unalloc = reopened.dataset("chunked_unalloc").unwrap();
    assert_eq!(unalloc.datatype().unwrap(), Datatype::i32());
    assert_eq!(unalloc.read::<i32>().unwrap(), vec![0_i32; 8]);

    let ext_c = reopened.dataset("ext_committed").unwrap();
    assert_eq!(ext_c.read::<i32>().unwrap(), [1, 2, 3, 4]);
    assert_eq!(
        crate::reader::attrs_map(ext_c.attrs().unwrap())["a_staged"],
        AttrValue::F64(2.5)
    );

    let ext_a = reopened.dataset("ext_attr_only").unwrap();
    assert_eq!(ext_a.read::<i32>().unwrap(), [10, 20, 30, 40, 50, 60]);
    assert_eq!(
        crate::reader::attrs_map(ext_a.attrs().unwrap())["a_existing"],
        AttrValue::I32(5)
    );
    drop((contig, contig_empty, nested, unalloc, ext_c, ext_a));
    reopened.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn create_dataset_with_committed_datatype_rejects_unknown_mismatched_libver_and_overflow() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("create-dataset-committed-errors.h5");

    let mut builder = FileBuilder::new();
    builder.commit_datatype("t_i32", Datatype::i32());
    builder.create_group("g");
    builder.create_dataset("existing_ds").with_data::<i32>(&[1]);
    builder.write(&path).unwrap();
    let before = fs::read(&path).unwrap();

    for (target, expected) in [
        ("missing", "missing"),
        ("g", "g"),
        ("existing_ds", "existing_ds"),
        ("/", ""),
    ] {
        for attribute in [false, true] {
            let file = File::open_rw(&path).unwrap();
            file.root()
                .create_dataset("bad", |ds| {
                    ds.with_data::<i32>(&[1]);
                    if attribute {
                        ds.set_attr_committed("a", AttrValue::I32(1), target);
                    } else {
                        ds.with_committed_datatype(target);
                    }
                })
                .unwrap();
            let err = file.commit().unwrap_err();
            assert!(
                matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == expected),
                "target={target:?} attribute={attribute}: {err:?}"
            );
            file.close().unwrap();
            assert_eq!(fs::read(&path).unwrap(), before);
        }
    }

    for attribute in [false, true] {
        let file = File::open_rw(&path).unwrap();
        file.root().delete("t_i32").unwrap();
        file.root()
            .create_dataset("bad_deleted", |ds| {
                ds.with_data::<i32>(&[1]);
                if attribute {
                    ds.set_attr_committed("a", AttrValue::I32(1), "t_i32");
                } else {
                    ds.with_committed_datatype("t_i32");
                }
            })
            .unwrap();
        let err = file.commit().unwrap_err();
        assert!(
            matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == "t_i32"),
            "{err:?}"
        );
        file.close().unwrap();
        assert_eq!(fs::read(&path).unwrap(), before);
    }

    for attribute in [false, true] {
        let file = File::open_rw(&path).unwrap();
        file.root()
            .create_soft_link("soft_dt", SoftLink::new("/t_i32").unwrap())
            .unwrap();
        file.root()
            .create_dataset("bad_soft", |ds| {
                ds.with_data::<i32>(&[1]);
                if attribute {
                    ds.set_attr_committed("a", AttrValue::I32(1), "soft_dt");
                } else {
                    ds.with_committed_datatype("soft_dt");
                }
            })
            .unwrap();
        let err = file.commit().unwrap_err();
        assert!(
            matches!(err, Error::Format(FormatError::UnknownCommittedDatatype(ref p)) if p == "soft_dt"),
            "{err:?}"
        );
        file.close().unwrap();
        assert_eq!(fs::read(&path).unwrap(), before);
    }

    let file = File::open_rw(&path).unwrap();
    file.group("g")
        .unwrap()
        .create_dataset("bad_ds", |ds| {
            ds.with_data::<f64>(&[1.0]).with_committed_datatype("t_i32");
        })
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::CommittedDatatypeMismatch {
                ref path,
                ref user,
            }) if path == "t_i32" && user == "dataset \"g/bad_ds\""
        ),
        "{err:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);

    let file = File::open_rw(&path).unwrap();
    file.group("g")
        .unwrap()
        .create_dataset("bad_attr_ds", |ds| {
            ds.with_data::<i32>(&[1])
                .set_attr_committed("bad_attr", AttrValue::F64(1.0), "t_i32");
        })
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::CommittedDatatypeMismatch {
                ref path,
                ref user,
            }) if path == "t_i32" && user == "attribute \"bad_attr\" of dataset \"g/bad_attr_ds\""
        ),
        "{err:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);

    let libver_path = dir.path().join("libver-complex-ds.h5");
    let complex_dt = Datatype::Complex(ComplexType::new(FloatingPointType::f64()).unwrap());
    let mut complex_builder = FileBuilder::new();
    complex_builder.with_libver_bounds(LibVer::V200, LibVer::V200);
    complex_builder.commit_datatype("c64", complex_dt.clone());
    complex_builder.write(&libver_path).unwrap();
    let complex_before = fs::read(&libver_path).unwrap();

    let file = File::open_rw_with_options(
        &libver_path,
        FileAccessProperties::new().with_libver_bounds(LibVer::V110, LibVer::V110),
    )
    .unwrap();
    file.root()
        .create_dataset("complex_ds", |ds| {
            ds.with_unallocated_storage(complex_dt, &[2])
                .with_committed_datatype("c64");
        })
        .unwrap();
    let err = file.commit().unwrap_err();
    let Error::Format(actual) = err else {
        panic!("expected FormatError::LibverTooOldForContent, got {err:?}");
    };
    assert_eq!(
        actual,
        FormatError::LibverTooOldForContent {
            content: "a native complex datatype",
            needs: "v2.0",
            writing: "v1.10",
        }
    );
    file.close().unwrap();
    assert_eq!(fs::read(&libver_path).unwrap(), complex_before);

    let overflow_path = dir.path().join("ds-refcount-overflow.h5");
    let mut fixture = Fixture::new();
    let dt_addr = fixture.append_header(vec![
        Message::new(MessageType::DATATYPE, &datatype::f64_le()),
        Message::reference_count(u32::MAX),
        Message::nil(32),
    ]);
    fixture.link("max_dt", dt_addr);
    fixture.write(&overflow_path);
    let overflow_before = fs::read(&overflow_path).unwrap();

    let file = File::open_rw(&overflow_path).unwrap();
    file.root()
        .create_dataset("overflow_ds", |ds| {
            ds.with_data::<f64>(&[1.0])
                .with_committed_datatype("max_dt");
        })
        .unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("the planned reference count does not fit its stored field")
        ),
        "{err:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&overflow_path).unwrap(), overflow_before);
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn deleting_in_place_created_committed_datasets_decrements_and_reclaims_anonymous_datatypes(
    #[case] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reclaim-committed-ds.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr());
    builder.commit_datatype("shared_i32", Datatype::i32());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("anon_f64", Datatype::f64())
        .unwrap();
    file.root()
        .create_dataset("dual_user", |ds| {
            ds.with_data::<i32>(&[1, 2])
                .with_committed_datatype("shared_i32")
                .set_attr_committed("a_shared", AttrValue::I32(3), "shared_i32")
                .set_attr_committed("a_anon", AttrValue::F64(4.5), "anon_f64");
            if dense {
                for i in 0..8_i32 {
                    ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
        })
        .unwrap();
    file.root()
        .create_dataset("anon_ds", |ds| {
            ds.with_data::<f64>(&[9.0])
                .with_committed_datatype("anon_f64");
        })
        .unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.root().named_datatype_references("shared_i32").unwrap(),
        3
    );
    assert_eq!(
        file.root().named_datatype_references("anon_f64").unwrap(),
        3
    );

    file.root().delete("anon_f64").unwrap();
    file.root().delete("dual_user").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.root().named_datatype_references("shared_i32").unwrap(),
        1
    );
    assert_eq!(
        file.dataset("anon_ds").unwrap().read::<f64>().unwrap(),
        [9.0]
    );

    let free_before = file.reusable_space_stats().unwrap().reusable_free_bytes();
    file.root().delete("anon_ds").unwrap();
    file.commit().unwrap();
    let free_after = file.reusable_space_stats().unwrap().reusable_free_bytes();
    assert!(
        free_after > free_before,
        "deleting the last dataset referencing an anonymous committed datatype must reclaim its \
         header: before={free_before}, after={free_after}"
    );
    file.close().unwrap();
    dir.close().unwrap();
}
