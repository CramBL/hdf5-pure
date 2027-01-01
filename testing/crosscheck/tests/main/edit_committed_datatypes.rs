#![cfg(feature = "__libhdf5-1.10")]

use std::fs;

use hdf5_pure::{
    AttrValue, CharacterSet, CreationOrder, Datatype, DeflateLevel, Error, File, FileBuilder,
    FileSpaceSettings, LinkPhaseChange, StringPadding, VariableLengthType,
};
use libhdf5::file::LibraryVersion;
use libhdf5::plist::file_create::{
    FileSpaceStrategy as NativeSpace, SharedMessageIndex, SharedMessageType,
};
use libhdf5::types::{FloatSize, IntSize, TypeDescriptor, VarLenUnicode};
use rstest::rstest;
use test_util_hdf5::file_space::oracle;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::numeric::ByteOrder;

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn libhdf5_reads_in_place_committed_datatypes_attributes_and_exact_refcounts(#[case] dense: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native-in-place-committed-dt.h5");
    let vlen_utf8 = Datatype::from(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));

    let mut builder = FileBuilder::new();
    builder.commit_datatype("existing_i32", Datatype::i32());
    builder.create_group("existing_group");
    builder.create_dataset("ds").with_data::<i32>(&[10, 20, 30]);
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("staged_f64", Datatype::f64())
        .unwrap();
    file.root()
        .commit_datatype("staged_vstr", vlen_utf8)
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
    root.set_attr_committed("root_existing", AttrValue::I32(7), "existing_i32")
        .unwrap();
    root.set_attr_committed("root_staged", AttrValue::F64(3.25), "staged_f64")
        .unwrap();
    root.set_attr_committed(
        "root_vstr",
        AttrValue::VarLenString("hello libhdf5".into()),
        "staged_vstr",
    )
    .unwrap();
    existing_group
        .set_attr_committed("g_existing", AttrValue::I32(8), "existing_i32")
        .unwrap();
    existing_group
        .set_attr_committed("g_staged", AttrValue::F64(4.5), "staged_f64")
        .unwrap();
    ds.set_attr_committed("d_existing", AttrValue::I32(9), "existing_i32")
        .unwrap();
    ds.set_attr_committed(
        "d_vstr",
        AttrValue::VarLenString("dataset vlen".into()),
        "staged_vstr",
    )
    .unwrap();

    file.root()
        .create_group_with("created", |group| {
            group
                .with_link_creation_order(CreationOrder::Indexed)
                .with_link_phase_change(LinkPhaseChange::new(4, 2).unwrap())
                .commit_datatype("local_i64", Datatype::i64());
            if dense {
                for i in 0..9_i32 {
                    group.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
            group
                .set_attr_committed("ng_local", AttrValue::I64(42), "created/local_i64")
                .set_attr_committed("ng_staged", AttrValue::F64(5.75), "staged_f64");
        })
        .unwrap();

    drop(ds);
    drop(existing_group);
    drop(root);
    file.commit().unwrap();
    file.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.loc_info_by_name("existing_i32").unwrap().num_links,
        4
    );
    assert_eq!(native.loc_info_by_name("staged_f64").unwrap().num_links, 4);
    assert_eq!(native.loc_info_by_name("staged_vstr").unwrap().num_links, 3);
    assert_eq!(
        native
            .loc_info_by_name("created/local_i64")
            .unwrap()
            .num_links,
        2
    );

    let root_attr = native.attr("root_existing").unwrap();
    assert!(root_attr.dtype().unwrap().is_committed());
    assert_eq!(
        root_attr.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::Integer(IntSize::U4)
    );
    assert_eq!(root_attr.read_scalar::<i32>().unwrap(), 7);

    let staged_attr = native.attr("root_staged").unwrap();
    assert!(staged_attr.dtype().unwrap().is_committed());
    assert_eq!(
        staged_attr.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::Float(FloatSize::U8)
    );
    assert_eq!(staged_attr.read_scalar::<f64>().unwrap(), 3.25);

    let vstr_attr = native.attr("root_vstr").unwrap();
    assert!(vstr_attr.dtype().unwrap().is_committed());
    assert_eq!(
        vstr_attr.read_scalar::<VarLenUnicode>().unwrap().as_str(),
        "hello libhdf5"
    );

    let g_attr = native
        .group("existing_group")
        .unwrap()
        .attr("g_staged")
        .unwrap();
    assert!(g_attr.dtype().unwrap().is_committed());
    assert_eq!(g_attr.read_scalar::<f64>().unwrap(), 4.5);

    let ds_attr = native.dataset("ds").unwrap().attr("d_vstr").unwrap();
    assert!(ds_attr.dtype().unwrap().is_committed());
    assert_eq!(
        ds_attr.read_scalar::<VarLenUnicode>().unwrap().as_str(),
        "dataset vlen"
    );

    let ng_attr = native.group("created").unwrap().attr("ng_local").unwrap();
    assert!(ng_attr.dtype().unwrap().is_committed());
    assert_eq!(
        ng_attr.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::Integer(IntSize::U8)
    );
    assert_eq!(ng_attr.read_scalar::<i64>().unwrap(), 42);
    drop((root_attr, staged_attr, vstr_attr, g_attr, ds_attr, ng_attr));
    native.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::earliest(LibraryVersion::Earliest)]
#[case::latest(LibraryVersion::V110)]
fn open_rw_edits_decrements_and_reclaims_libhdf5_committed_datatypes(
    #[case] low_version: LibraryVersion,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("libhdf5-committed-dt-edit.h5");

    let mut fapl = libhdf5::File::with_options();
    let fapl = fapl
        .with_fapl(|properties| properties.libver_bounds(low_version, LibraryVersion::latest()));
    let native = if low_version == LibraryVersion::V110 {
        fapl.with_fcpl(|properties| {
            properties.file_space_strategy(NativeSpace::FreeSpaceManager {
                paged: false,
                persist: true,
                threshold: 1,
            })
        })
        .create(&path)
        .unwrap()
    } else {
        fapl.create(&path).unwrap()
    };

    let shared_i32 = ByteOrder::LittleEndian.i32_datatype();
    native.commit_datatype("shared_i32", &shared_i32).unwrap();
    let anon_i32 = ByteOrder::LittleEndian.i32_datatype();
    native.commit_datatype("anon_i32", &anon_i32).unwrap();

    let ds = native
        .new_dataset_builder()
        .empty_as(&shared_i32)
        .shape([2])
        .create("typed_ds")
        .unwrap();
    ds.write(&[100_i32, 200]).unwrap();
    let ds_attr = ds
        .new_attr_builder()
        .empty_as(&shared_i32)
        .create("da")
        .unwrap();
    ds_attr.write_scalar(&11_i32).unwrap();
    drop(ds_attr);
    drop(ds);

    let root_attr = native
        .new_attr_builder()
        .empty_as(&shared_i32)
        .create("ra")
        .unwrap();
    root_attr.write_scalar(&22_i32).unwrap();
    drop(root_attr);

    let anon_attr = native
        .new_attr_builder()
        .empty_as(&anon_i32)
        .create("aa")
        .unwrap();
    anon_attr.write_scalar(&33_i32).unwrap();
    drop(anon_attr);

    assert_eq!(native.loc_info_by_name("shared_i32").unwrap().num_links, 4);
    assert_eq!(native.loc_info_by_name("anon_i32").unwrap().num_links, 2);
    drop(shared_i32);
    drop(anon_i32);
    native.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .set_attr_committed("ra_new", AttrValue::I32(44), "shared_i32")
        .unwrap();
    file.root().remove_attr("ra").unwrap();
    file.root().delete("typed_ds").unwrap();
    file.root().delete("anon_i32").unwrap();
    file.commit().unwrap();
    assert_eq!(
        file.root().named_datatype_references("shared_i32").unwrap(),
        2
    );
    file.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(native.loc_info_by_name("shared_i32").unwrap().num_links, 2);
    absence::assert_libhdf5_absent(&native.dataset("typed_ds").unwrap_err(), "typed_ds");
    absence::assert_libhdf5_absent(&native.dataset("anon_i32").unwrap_err(), "anon_i32");
    let ra_new = native.attr("ra_new").unwrap();
    assert!(ra_new.dtype().unwrap().is_committed());
    assert_eq!(ra_new.read_scalar::<i32>().unwrap(), 44);
    drop(ra_new);
    assert_eq!(native.attr("aa").unwrap().read_scalar::<i32>().unwrap(), 33);
    native.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    let free_before = file.reusable_space_stats().unwrap().reusable_free_bytes();
    file.root().remove_attr("aa").unwrap();
    file.commit().unwrap();
    if low_version == LibraryVersion::V110 {
        let free_after = file.reusable_space_stats().unwrap().reusable_free_bytes();
        assert!(
            free_after > free_before,
            "expected anonymous libhdf5 committed datatype reclamation: before={free_before}, after={free_after}"
        );
    }
    file.close().unwrap();

    if low_version == LibraryVersion::V110 {
        oracle::assert_persisted_sections(&path);
    }
    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(native.loc_info_by_name("shared_i32").unwrap().num_links, 2);
    absence::assert_libhdf5_absent(&native.attr("aa").unwrap_err(), "aa");
    native.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn open_rw_fails_closed_when_deleting_libhdf5_object_with_sohm_shared_attribute() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("libhdf5-sohm-shared-attr.h5");

    let native = libhdf5::File::with_options()
        .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::latest()))
        .with_fcpl(|p| {
            p.shared_mesg_phase_change(50, 0)
                .shared_mesg_indexes(&[SharedMessageIndex {
                    message_types: SharedMessageType::ATTRIBUTE,
                    min_message_size: 1,
                }])
        })
        .create(&path)
        .unwrap();
    for name in ["g1", "g2"] {
        let group = native.create_group(name).unwrap();
        let attr = group
            .new_attr::<i32>()
            .shape([1])
            .create("shared_attr")
            .unwrap();
        attr.write(&[123_i32]).unwrap();
        drop(attr);
        drop(group);
    }
    native.close().unwrap();
    let before = fs::read(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("g2").unwrap();
    let err = file.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "a dying object has a shared header message whose committed-datatype references \
                 cannot be verified"
            )
        ),
        "{err:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
    dir.close().unwrap();
}

#[rstest]
#[case::compact(false)]
#[case::dense(true)]
fn libhdf5_reads_in_place_created_datasets_with_committed_datatypes_and_tracks_deletion_refcounts(
    #[case] dense: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native-in-place-committed-ds.h5");
    let vlen_utf8 = Datatype::from(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));

    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    builder.commit_datatype("existing_i32", Datatype::i32());
    builder.commit_datatype("anon_f64", Datatype::f64());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root()
        .commit_datatype("staged_f64", Datatype::f64())
        .unwrap();
    file.root()
        .commit_datatype("staged_vstr", vlen_utf8)
        .unwrap();

    file.root()
        .create_dataset("contig", |ds| {
            ds.with_data::<i32>(&[10, 20, 30])
                .with_committed_datatype("existing_i32")
                .set_attr_committed("a_existing", AttrValue::I32(7), "/existing_i32")
                .set_attr_committed("a_staged", AttrValue::F64(3.25), "staged_f64")
                .set_attr_committed(
                    "a_vstr",
                    AttrValue::VarLenString("contig vlen".into()),
                    "staged_vstr",
                );
            if dense {
                for i in 0..8_i32 {
                    ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
        })
        .unwrap();

    file.root()
        .create_dataset("contig_empty", |ds| {
            ds.with_unallocated_storage(Datatype::f64(), &[0])
                .with_committed_datatype("/staged_f64");
        })
        .unwrap();

    file.root()
        .create_dataset("chunked_anon", |ds| {
            ds.with_data::<f64>(&[1.5, 2.5, 3.5, 4.5])
                .with_chunks(&[2])
                .with_deflate(DeflateLevel::Six)
                .with_committed_datatype("anon_f64")
                .set_attr_committed("a_anon", AttrValue::F64(9.25), "anon_f64");
            if dense {
                for i in 0..9_i32 {
                    ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                }
            }
        })
        .unwrap();

    file.root()
        .create_group_with("nested", |group| {
            group.create_dataset("chunked", |ds| {
                ds.with_data::<f64>(&[10.0, 20.0])
                    .with_chunks(&[2])
                    .with_fletcher32()
                    .with_committed_datatype("staged_f64")
                    .set_attr_committed("a_existing", AttrValue::I32(11), "existing_i32")
                    .set_attr_committed(
                        "a_vstr",
                        AttrValue::VarLenString("nested vlen".into()),
                        "staged_vstr",
                    );
                if dense {
                    for i in 0..9_i32 {
                        ds.set_attr(&format!("pad_{i}"), AttrValue::I32(i));
                    }
                }
            });
        })
        .unwrap();

    file.commit().unwrap();
    file.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.loc_info_by_name("existing_i32").unwrap().num_links,
        4
    );
    assert_eq!(native.loc_info_by_name("anon_f64").unwrap().num_links, 3);
    assert_eq!(native.loc_info_by_name("staged_f64").unwrap().num_links, 4);
    assert_eq!(native.loc_info_by_name("staged_vstr").unwrap().num_links, 3);

    let contig = native.dataset("contig").unwrap();
    assert!(contig.dtype().unwrap().is_committed());
    assert_eq!(
        contig.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::Integer(IntSize::U4)
    );
    assert_eq!(
        contig.read_1d::<i32>().unwrap().as_slice(),
        Some(&[10, 20, 30][..])
    );
    let a_existing = contig.attr("a_existing").unwrap();
    assert!(a_existing.dtype().unwrap().is_committed());
    assert_eq!(a_existing.read_scalar::<i32>().unwrap(), 7);
    let a_staged = contig.attr("a_staged").unwrap();
    assert!(a_staged.dtype().unwrap().is_committed());
    assert_eq!(a_staged.read_scalar::<f64>().unwrap(), 3.25);
    let a_vstr = contig.attr("a_vstr").unwrap();
    assert!(a_vstr.dtype().unwrap().is_committed());
    assert_eq!(
        a_vstr.read_scalar::<VarLenUnicode>().unwrap().as_str(),
        "contig vlen"
    );
    drop((a_existing, a_staged, a_vstr, contig));

    let contig_empty = native.dataset("contig_empty").unwrap();
    assert!(contig_empty.dtype().unwrap().is_committed());
    assert_eq!(
        contig_empty.dtype().unwrap().to_descriptor().unwrap(),
        TypeDescriptor::Float(FloatSize::U8)
    );
    assert!(contig_empty.read_1d::<f64>().unwrap().is_empty());
    drop(contig_empty);

    let chunked_anon = native.dataset("chunked_anon").unwrap();
    assert!(chunked_anon.dtype().unwrap().is_committed());
    assert_eq!(
        chunked_anon.read_1d::<f64>().unwrap().as_slice(),
        Some(&[1.5, 2.5, 3.5, 4.5][..])
    );
    let a_anon = chunked_anon.attr("a_anon").unwrap();
    assert!(a_anon.dtype().unwrap().is_committed());
    assert_eq!(a_anon.read_scalar::<f64>().unwrap(), 9.25);
    drop((a_anon, chunked_anon));

    let nested = native.dataset("nested/chunked").unwrap();
    assert!(nested.dtype().unwrap().is_committed());
    assert_eq!(
        nested.read_1d::<f64>().unwrap().as_slice(),
        Some(&[10.0, 20.0][..])
    );
    let nested_vstr = nested.attr("a_vstr").unwrap();
    assert!(nested_vstr.dtype().unwrap().is_committed());
    assert_eq!(
        nested_vstr.read_scalar::<VarLenUnicode>().unwrap().as_str(),
        "nested vlen"
    );
    drop((nested_vstr, nested));
    native.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    file.root().delete("anon_f64").unwrap();
    file.root().delete("contig").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let native = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        native.loc_info_by_name("existing_i32").unwrap().num_links,
        2
    );
    assert_eq!(native.loc_info_by_name("staged_f64").unwrap().num_links, 3);
    assert_eq!(native.loc_info_by_name("staged_vstr").unwrap().num_links, 2);
    absence::assert_libhdf5_absent(&native.dataset("contig").unwrap_err(), "contig");
    absence::assert_libhdf5_absent(&native.dataset("anon_f64").unwrap_err(), "anon_f64");
    let chunked_anon = native.dataset("chunked_anon").unwrap();
    assert!(chunked_anon.dtype().unwrap().is_committed());
    assert_eq!(
        chunked_anon.read_1d::<f64>().unwrap().as_slice(),
        Some(&[1.5, 2.5, 3.5, 4.5][..])
    );
    drop(chunked_anon);
    native.close().unwrap();

    let file = File::open_rw(&path).unwrap();
    let free_before = file.reusable_space_stats().unwrap().reusable_free_bytes();
    file.root().delete("chunked_anon").unwrap();
    file.commit().unwrap();
    let free_after = file.reusable_space_stats().unwrap().reusable_free_bytes();
    assert!(
        free_after > free_before,
        "expected anonymous committed datatype reclamation after deleting last dataset: \
         before={free_before}, after={free_after}"
    );
    file.close().unwrap();

    oracle::assert_persisted_sections(&path);
    let native = libhdf5::File::open(&path).unwrap();
    absence::assert_libhdf5_absent(&native.dataset("chunked_anon").unwrap_err(), "chunked_anon");
    assert_eq!(
        native.loc_info_by_name("existing_i32").unwrap().num_links,
        2
    );
    assert_eq!(native.loc_info_by_name("staged_f64").unwrap().num_links, 3);
    assert_eq!(native.loc_info_by_name("staged_vstr").unwrap().num_links, 2);
    native.close().unwrap();
    dir.close().unwrap();
}
