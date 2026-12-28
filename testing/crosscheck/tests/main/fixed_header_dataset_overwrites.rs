#![cfg(feature = "__libhdf5-1.10")]

use std::fs;

use hdf5_pure::{
    AttrValue, ChunkIndex, DeflateLevel, File, FileAccessProperties, FileBuilder,
    FileSpacePageSize, FileSpaceSettings, LibVer, MaxExtent, Object, SyncPolicy,
};
use libhdf5::file::LibraryVersion;
use libhdf5::filters::Filter;
use libhdf5::plist::dataset_create::AllocTime;
use libhdf5::types::{VarLenArray, VarLenUnicode};
use libhdf5::{Extents, ObjectReference as _, ObjectReference1, ReferencedObject};
use rstest::rstest;
use test_util::global_heap;
use test_util::widths::Widths;
use test_util_hdf5::__private::heap_members::MemberLifetime;
use test_util_hdf5::assertion;
use test_util_hdf5::file_space::oracle;
use test_util_hdf5::native::absence;
use test_util_hdf5::native::file;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::session;

use crate::test_util::c_object;

#[test]
fn libhdf5_reads_chunked_overwrites_across_index_kinds_and_rejects_btree_v2() {
    let dir = tempfile::tempdir().unwrap();

    let v110_path = dir.path().join("chunked_v110_indexes.h5");
    {
        let native = file::libhdf5_create_v110(&v110_path);
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        let initial_32: Vec<i32> = (0..32).collect();
        let initial_64: Vec<i32> = (0..64).collect();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([32])
            .chunk([32])
            .create("single_raw")
            .unwrap()
            .write(&initial_32)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([32])
            .chunk([32])
            .deflate(6)
            .create("single_deflate")
            .unwrap()
            .write(&initial_32)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([64])
            .chunk([16])
            .create("fixed_raw")
            .unwrap()
            .write(&initial_64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([64])
            .chunk([16])
            .deflate(6)
            .create("fixed_deflate")
            .unwrap()
            .write(&initial_64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape(Extents::resizable([64].into()))
            .chunk([16])
            .create("extensible_raw")
            .unwrap()
            .write(&initial_64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape(Extents::resizable([64].into()))
            .chunk([16])
            .deflate(6)
            .create("extensible_deflate")
            .unwrap()
            .write(&initial_64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([64])
            .chunk([16])
            .alloc_time(Some(AllocTime::Early))
            .create("implicit_raw")
            .unwrap()
            .write(&initial_64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape(Extents::resizable([4, 4].into()))
            .chunk([2, 2])
            .create("btree_v2")
            .unwrap()
            .write(&ndarray::Array2::from_shape_vec((4, 4), (0_i32..16).collect()).unwrap())
            .unwrap();
        native.close().unwrap();
    }

    let names_32 = ["single_raw", "single_deflate"];
    let names_64 = [
        "fixed_raw",
        "fixed_deflate",
        "extensible_raw",
        "extensible_deflate",
        "implicit_raw",
    ];
    let addrs_before: Vec<_> = {
        let native = file::libhdf5_open(&v110_path);
        let all = names_32
            .iter()
            .chain(&names_64)
            .map(|&name| (name, c_object::header_address(&native, name)))
            .collect();
        native.close().unwrap();
        all
    };

    let pure_check = File::open(&v110_path).unwrap();
    assert_eq!(
        pure_check
            .dataset("single_raw")
            .unwrap()
            .chunk_index()
            .unwrap(),
        Some(ChunkIndex::SingleChunk)
    );
    assert_eq!(
        pure_check
            .dataset("fixed_raw")
            .unwrap()
            .chunk_index()
            .unwrap(),
        Some(ChunkIndex::FixedArray)
    );
    assert_eq!(
        pure_check
            .dataset("extensible_raw")
            .unwrap()
            .chunk_index()
            .unwrap(),
        Some(ChunkIndex::ExtensibleArray)
    );
    assert_eq!(
        pure_check
            .dataset("implicit_raw")
            .unwrap()
            .chunk_index()
            .unwrap(),
        Some(ChunkIndex::Implicit)
    );
    assert_eq!(
        pure_check
            .dataset("btree_v2")
            .unwrap()
            .chunk_index()
            .unwrap(),
        Some(ChunkIndex::BTreeV2)
    );
    pure_check.close().unwrap();

    let before_btree_v2 = fs::read(&v110_path).unwrap();
    {
        let pure = session::open_rw(&v110_path).unwrap();
        pure.dataset("btree_v2")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&(100_i32..116).collect::<Vec<_>>())
                    .with_shape(&[4, 4]);
            })
            .unwrap();
        let err = pure.commit().unwrap_err();
        assertion::edit_unsupported(
            &err,
            "a chunked dataset with a version-2 B-tree chunk index cannot be overwritten in place yet",
        );
        pure.close().unwrap();
    }
    assert_eq!(fs::read(&v110_path).unwrap(), before_btree_v2);

    let new_32: Vec<i32> = (1000..1032).collect();
    let new_64: Vec<i32> = (2000..2064).collect();
    {
        let pure = session::open_rw(&v110_path).unwrap();
        for name in names_32 {
            pure.dataset(name)
                .unwrap()
                .write_staged(|b| {
                    b.with_data::<i32>(&new_32);
                })
                .unwrap();
        }
        for name in names_64 {
            pure.dataset(name)
                .unwrap()
                .write_staged(|b| {
                    b.with_data::<i32>(&new_64);
                })
                .unwrap();
        }
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&v110_path);
    for (name, addr) in addrs_before {
        assert_eq!(c_object::header_address(&native, name), addr);
        let ds = native.dataset(name).unwrap();
        assert!(ds.chunk().is_some());
        let expected = if names_32.contains(&name) {
            &new_32
        } else {
            &new_64
        };
        assert_eq!(ds.read_raw::<i32>().unwrap(), *expected);
    }
    native.close().unwrap();

    let v18_path = dir.path().join("chunked_v18_btree_v1.h5");
    let v18_old: Vec<i32> = (0..64).collect();
    let v18_new: Vec<i32> = (500..564).collect();
    {
        let native = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::V18))
            .create(&v18_path)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([64])
            .chunk([16])
            .create("btree_v1")
            .unwrap()
            .write(&v18_old)
            .unwrap();
        native.close().unwrap();
    }
    let v18_addr = {
        let native = file::libhdf5_open(&v18_path);
        let addr = c_object::header_address(&native, "btree_v1");
        native.close().unwrap();
        addr
    };
    let pure_v18 = File::open(&v18_path).unwrap();
    assert_eq!(
        pure_v18.dataset("btree_v1").unwrap().chunk_index().unwrap(),
        Some(ChunkIndex::BTreeV1)
    );
    pure_v18.close().unwrap();

    {
        let pure = File::open_rw_with_options(
            &v18_path,
            FileAccessProperties::new()
                .with_sync_policy(SyncPolicy::Always)
                .with_page_buffer_size(0),
        )
        .unwrap();
        pure.dataset("btree_v1")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&v18_new);
            })
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&v18_path);
    assert_eq!(c_object::header_address(&native, "btree_v1"), v18_addr);
    assert_eq!(
        native
            .dataset("btree_v1")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        v18_new
    );
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_compact_and_contiguous_fixed_header_overwrites() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("compact_and_contiguous.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let datatype = ByteOrder::LittleEndian.i32_datatype();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([4])
            .layout(libhdf5::plist::dataset_create::Layout::Compact)
            .create("compact")
            .unwrap()
            .write(&[1_i32, 2, 3, 4])
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([4])
            .create("contiguous")
            .unwrap()
            .write(&[10_i32, 20, 30, 40])
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&datatype)
            .shape([4])
            .create("unallocated")
            .unwrap();
        native
            .new_dataset_builder()
            .with_data(&[
                "one".parse::<VarLenUnicode>().unwrap(),
                "two".parse::<VarLenUnicode>().unwrap(),
            ])
            .create("vlen")
            .unwrap();
        native.close().unwrap();
    }

    let addrs_before: Vec<_> = {
        let native = file::libhdf5_open(&path);
        let addrs = ["compact", "contiguous", "unallocated", "vlen"]
            .into_iter()
            .map(|name| (name, c_object::header_address(&native, name)))
            .collect();
        native.close().unwrap();
        addrs
    };

    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("compact")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[5, 6, 7, 8]);
            })
            .unwrap();
        pure.dataset("contiguous")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[100, 200, 300, 400]);
            })
            .unwrap();
        pure.dataset("unallocated")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[9, 8, 7, 6]);
            })
            .unwrap();
        pure.dataset("vlen")
            .unwrap()
            .write_staged(|b| {
                b.with_vlen_strings(&["updated-alpha", "updated-beta"]);
            })
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&path);
    for (name, addr) in addrs_before {
        assert_eq!(c_object::header_address(&native, name), addr);
    }
    assert_eq!(
        native
            .dataset("compact")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [5, 6, 7, 8]
    );
    assert_eq!(
        native
            .dataset("contiguous")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [100, 200, 300, 400]
    );
    assert_eq!(
        native
            .dataset("unallocated")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [9, 8, 7, 6]
    );
    let strings: Vec<String> = native
        .dataset("vlen")
        .unwrap()
        .read_raw::<VarLenUnicode>()
        .unwrap()
        .into_iter()
        .map(|s| s.as_str().to_owned())
        .collect();
    assert_eq!(strings, ["updated-alpha", "updated-beta"]);
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_combined_hard_link_overwrites_and_unchanged_object_and_region_references() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed_overwrite_refs.h5");
    let lifetime = MemberLifetime::write(&path);
    {
        let native = file::libhdf5_open_rw(&path);
        native
            .new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([32])
            .chunk([8])
            .deflate(6)
            .create("shared_a")
            .unwrap()
            .write(&(0_i32..32).collect::<Vec<_>>())
            .unwrap();
        native.link_hard("shared_a", "shared_b").unwrap();

        let data_ref = ObjectReference1::create(&native, "data").unwrap();
        let shared_ref = ObjectReference1::create(&native, "shared_a").unwrap();
        native
            .new_dataset::<ObjectReference1>()
            .shape([2])
            .create("obj_refs")
            .unwrap()
            .write(&[data_ref, shared_ref])
            .unwrap();
        let holder = native
            .new_dataset_builder()
            .with_data(&[0_i32])
            .create("dim_holder")
            .unwrap();
        holder
            .new_attr::<VarLenArray<ObjectReference1>>()
            .shape([1])
            .create("DIMENSION_LIST")
            .unwrap()
            .write(&[VarLenArray::from_slice(&[shared_ref])])
            .unwrap();
        drop(holder);
        native.close().unwrap();
    }

    let (data_addr, shared_addr, raw_refs_before) = {
        let native = file::libhdf5_open(&path);
        let addrs = (
            c_object::header_address(&native, "data"),
            c_object::header_address(&native, "shared_a"),
        );
        assert_eq!(c_object::header_address(&native, "shared_b"), addrs.1);
        native.close().unwrap();
        let pure = File::open(&path).unwrap();
        let raw = pure.dataset("obj_refs").unwrap().read_raw().unwrap();
        pure.close().unwrap();
        (addrs.0, addrs.1, raw)
    };

    let shared_mid: Vec<i32> = (100..132).collect();
    let shared_final: Vec<i32> = (200..232).collect();
    {
        let pure = session::open_rw(&path).unwrap();
        pure.dataset("shared_a")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&shared_mid);
            })
            .unwrap();
        pure.dataset("shared_b")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&shared_final);
            })
            .unwrap();
        pure.dataset("shared_a")
            .unwrap()
            .set_attr("from_a", AttrValue::I64(1))
            .unwrap();
        pure.dataset("shared_b")
            .unwrap()
            .set_attr("from_b", AttrValue::String("x".repeat(320)))
            .unwrap();
        pure.dataset("data")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[7, 11, 13, 17]);
            })
            .unwrap();
        pure.dataset("data")
            .unwrap()
            .set_attr("edited", AttrValue::I64(42))
            .unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let pure = File::open(&path).unwrap();
    assert_eq!(
        pure.dataset("obj_refs").unwrap().read_raw().unwrap(),
        raw_refs_before
    );
    let objects = pure.dataset("obj_refs").unwrap().dereference().unwrap();
    assert_eq!(objects.len(), 2);
    let Object::Dataset(ref ds_shared) = objects[1] else {
        panic!("expected dataset reference, got {:?}", objects[1]);
    };
    assert_eq!(ds_shared.read::<i32>().unwrap(), shared_final);
    assert_eq!(ds_shared.attrs().unwrap()["from_a"], AttrValue::I64(1));
    assert_eq!(
        ds_shared.attrs().unwrap()["from_b"],
        AttrValue::String("x".repeat(320))
    );
    drop(objects);
    pure.close().unwrap();

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "data"), data_addr);
    assert_eq!(c_object::header_address(&native, "shared_a"), shared_addr);
    assert_eq!(c_object::header_address(&native, "shared_b"), shared_addr);
    lifetime.original().assert_region(&native);
    lifetime.retained().assert_region(&native);
    for link in ["shared_a", "shared_b"] {
        let ds = native.dataset(link).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), shared_final);
        assert_eq!(ds.attr("from_a").unwrap().read_scalar::<i64>().unwrap(), 1);
    }
    let refs = native
        .dataset("obj_refs")
        .unwrap()
        .read_raw::<ObjectReference1>()
        .unwrap();
    let object = refs[1].dereference(&native).unwrap();
    let ReferencedObject::Dataset(ds) = object else {
        panic!("expected dereferenced dataset, got {object:?}");
    };
    assert_eq!(ds.read_raw::<i32>().unwrap(), shared_final);
    assert_eq!(ds.attr("from_a").unwrap().read_scalar::<i64>().unwrap(), 1);
    drop(ds);
    let dim_list = native
        .dataset("dim_holder")
        .unwrap()
        .attr("DIMENSION_LIST")
        .unwrap()
        .read_raw::<VarLenArray<ObjectReference1>>()
        .unwrap();
    let object = dim_list[0][0].dereference(&native).unwrap();
    let ReferencedObject::Dataset(ds) = object else {
        panic!("expected DIMENSION_LIST dataset, got {object:?}");
    };
    assert_eq!(ds.read_raw::<i32>().unwrap(), shared_final);
    drop(ds);
    native.close().unwrap();
}

#[test]
fn libhdf5_reads_immediate_append_after_chunked_overwrite_and_header_split() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked_overwrite_split_append.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1),
    );
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("series")
        .with_data::<i32>(&[1, 2, 3, 4])
        .with_chunks(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_deflate(DeflateLevel::Six);
    builder.write(&path).unwrap();

    let addr_before = {
        let native = file::libhdf5_open(&path);
        let addr = c_object::header_address(&native, "series");
        native.close().unwrap();
        addr
    };

    {
        let pure = session::open_rw(&path).unwrap();
        let mut ds = pure.dataset("series").unwrap();
        ds.write_staged(|b| {
            b.with_data::<i32>(&[10, 20, 30, 40]);
        })
        .unwrap();
        ds.set_attr("meta", AttrValue::String("m".repeat(360)))
            .unwrap();
        pure.commit().unwrap();

        ds.append(&[50, 60, 70, 80]).unwrap();
        ds.write_staged(|b| {
            b.with_data::<i32>(&[11, 22, 33, 44, 55, 66, 77, 88]);
        })
        .unwrap();
        pure.commit().unwrap();
        ds.append(&[99, 110]).unwrap();
        drop(ds);
        pure.close().unwrap();
    }

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "series"), addr_before);
    let ds = native.dataset("series").unwrap();
    assert_eq!(
        ds.read_raw::<i32>().unwrap(),
        [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
    );
    assert!(ds.filters().contains(&Filter::Deflate(6)));
    drop(ds);
    native.close().unwrap();
}

#[rstest]
#[case::persistent_fsm_always(false, SyncPolicy::Always)]
#[case::persistent_page_always(true, SyncPolicy::Always)]
#[case::persistent_fsm_on_close(false, SyncPolicy::OnClose)]
#[case::persistent_page_on_close(true, SyncPolicy::OnClose)]
fn libhdf5_reads_repeated_chunked_overwrites_with_bounded_file_size(
    #[case] paged: bool,
    #[case] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repeated_chunked_interop.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(if paged {
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(512).unwrap())
            .with_threshold(1)
    } else {
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1)
    });
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("series")
        .with_data::<i32>(&(0..256).collect::<Vec<_>>())
        .with_chunks(&[64]);
    builder.write(&path).unwrap();

    let addr_before = {
        let native = file::libhdf5_open(&path);
        let addr = c_object::header_address(&native, "series");
        native.close().unwrap();
        addr
    };

    let mut sizes = Vec::new();
    let final_values: Vec<i32> = (0..256).map(|i| 15 * 1000 + i).collect();
    {
        let pure =
            File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
                .unwrap();
        for round in 0..16_i32 {
            let values: Vec<i32> = (0..256).map(|i| round * 1000 + i).collect();
            pure.dataset("series")
                .unwrap()
                .write_staged(|b| {
                    b.with_data::<i32>(&values);
                })
                .unwrap();
            pure.commit().unwrap();
            if policy == SyncPolicy::OnClose {
                pure.sync().unwrap();
            }
            sizes.push(pure.file_size());
        }
        pure.close().unwrap();
    }

    let settled = *sizes[..8].iter().max().unwrap();
    assert!(
        sizes[8..].iter().all(|&size| size <= settled),
        "repeated chunked overwrites grew unboundedly: {sizes:?}"
    );

    let native = file::libhdf5_open(&path);
    assert_eq!(c_object::header_address(&native, "series"), addr_before);
    assert_eq!(
        native.dataset("series").unwrap().read_raw::<i32>().unwrap(),
        final_values
    );
    native.close().unwrap();
}

#[rstest]
#[case::persistent_fsm(false)]
#[case::persistent_page(true)]
fn libhdf5_reads_vlen_survivors_after_same_session_vlen_reclamation(#[case] paged: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("same_session_vlen_reclamation.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(if paged {
        FileSpaceSettings::page()
            .with_persistence(true)
            .with_page_size(FileSpacePageSize::try_from(4096).unwrap())
            .with_threshold(1)
    } else {
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(1)
    });
    builder.with_libver_bounds(LibVer::V110, LibVer::V114);
    builder
        .create_dataset("pre_vlen")
        .with_vlen_strings(&["pre-session-one", "pre-session-two"]);
    builder.create_dataset("keep_vlen").with_vlen_strings(&[
        "keep-alpha",
        "keep-beta",
        "keep-gamma",
    ]);
    builder.write(&path).unwrap();

    let pre_collections = global_heap::collection_ranges(&fs::read(&path).unwrap(), Widths::EIGHT);
    assert_eq!(pre_collections.len(), 2);
    let keep_addr = {
        let native = file::libhdf5_open(&path);
        let addr = c_object::header_address(&native, "keep_vlen");
        native.close().unwrap();
        addr
    };

    let mut sizes = Vec::new();
    {
        let pure = File::open_rw(&path).unwrap();
        pure.root()
            .create_dataset("session_vlen", |b| {
                b.with_vlen_strings(&["session-initial-a", "session-initial-b"]);
            })
            .unwrap();
        pure.root()
            .create_dataset("ceiling", |b| {
                b.with_data::<i32>(&vec![11_i32; 1024]);
            })
            .unwrap();
        pure.commit().unwrap();
        sizes.push(pure.file_size());

        for round in 0..8_u32 {
            let first = format!("session-round-{round}-alpha");
            let second = format!("session-round-{round}-beta");
            pure.dataset("session_vlen")
                .unwrap()
                .write_staged(|b| {
                    b.with_vlen_strings(&[first.as_str(), second.as_str()]);
                })
                .unwrap();
            pure.commit().unwrap();
            sizes.push(pure.file_size());
        }

        pure.root()
            .create_dataset("ceiling2", |b| {
                b.with_data::<i32>(&vec![22_i32; 2048]);
            })
            .unwrap();
        pure.root().delete("session_vlen").unwrap();
        pure.root().delete("pre_vlen").unwrap();
        pure.commit().unwrap();
        pure.close().unwrap();
    }

    let settled = *sizes[..4].iter().max().unwrap();
    assert!(
        sizes[4..].iter().all(|&size| size <= settled),
        "repeated same-session vlen overwrites grew unboundedly: {sizes:?}"
    );

    oracle::assert_persisted_sections(&path);

    {
        let pure = File::open(&path).unwrap();
        let report = pure.persisted_free_sections().unwrap().unwrap();
        assert!(
            report.free_bytes() >= 4096,
            "expected reclaimed session-local vlen heap in persisted free space, got {report:?}"
        );
        for pre in &pre_collections {
            for section in report.sections() {
                let sec_start = section.address().get();
                let sec_end = sec_start + section.length().get();
                assert!(
                    sec_end <= pre.start || pre.end <= sec_start,
                    "pre-session global heap {pre:?} must not overlap reclaimed section {section:?}"
                );
            }
        }
        pure.close().unwrap();
    }

    {
        let native = file::libhdf5_open_rw(&path);
        assert_eq!(c_object::header_address(&native, "keep_vlen"), keep_addr);
        absence::assert_libhdf5_absent(
            &native.dataset("session_vlen").unwrap_err(),
            "session_vlen",
        );
        absence::assert_libhdf5_absent(&native.dataset("pre_vlen").unwrap_err(), "pre_vlen");
        let keep_strings: Vec<String> = native
            .dataset("keep_vlen")
            .unwrap()
            .read_raw::<VarLenUnicode>()
            .unwrap()
            .into_iter()
            .map(|s| s.as_str().to_owned())
            .collect();
        assert_eq!(keep_strings, ["keep-alpha", "keep-beta", "keep-gamma"]);
        assert_eq!(
            native
                .dataset("ceiling")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![11_i32; 1024]
        );
        assert_eq!(
            native
                .dataset("ceiling2")
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![22_i32; 2048]
        );
        native
            .new_dataset_builder()
            .with_data(&[
                "from-c-one".parse::<VarLenUnicode>().unwrap(),
                "from-c-two".parse::<VarLenUnicode>().unwrap(),
            ])
            .create("from_c_vlen")
            .unwrap();
        native.close().unwrap();
    }

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened
            .dataset("from_c_vlen")
            .unwrap()
            .read_string()
            .unwrap(),
        ["from-c-one", "from-c-two"]
    );
    assert_eq!(
        reopened
            .dataset("keep_vlen")
            .unwrap()
            .read_string()
            .unwrap(),
        ["keep-alpha", "keep-beta", "keep-gamma"]
    );
    reopened.close().unwrap();
}

#[test]
fn libhdf5_reads_dataset_write_overwrites_across_scalar_and_multidimensional_layouts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("shaped_dataset_write.h5");
    {
        let native = file::libhdf5_create_v110(&path);
        let f64_le = ByteOrder::LittleEndian.f64_datatype();
        let i32_le = ByteOrder::LittleEndian.i32_datatype();

        native
            .new_dataset_builder()
            .empty_as(&f64_le)
            .layout(libhdf5::plist::dataset_create::Layout::Compact)
            .create("scalar_compact")
            .unwrap()
            .write_scalar(&1.5_f64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&f64_le)
            .layout(libhdf5::plist::dataset_create::Layout::Contiguous)
            .create("scalar_contiguous")
            .unwrap()
            .write_scalar(&2.5_f64)
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2, 2])
            .layout(libhdf5::plist::dataset_create::Layout::Compact)
            .create("matrix_compact")
            .unwrap()
            .write(&ndarray::arr2(&[[1_i32, 2], [3, 4]]))
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&f64_le)
            .shape([2, 2])
            .layout(libhdf5::plist::dataset_create::Layout::Contiguous)
            .create("matrix_contiguous")
            .unwrap()
            .write(&ndarray::arr2(&[[1.0_f64, 2.0], [3.0, 4.0]]))
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2, 3])
            .chunk([1, 2])
            .create("matrix_chunked")
            .unwrap()
            .write(&ndarray::arr2(&[[1_i32, 2, 3], [4, 5, 6]]))
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2, 3, 2])
            .layout(libhdf5::plist::dataset_create::Layout::Contiguous)
            .create("tensor_contiguous")
            .unwrap()
            .write(&ndarray::Array3::from_shape_vec((2, 3, 2), (0_i32..12).collect()).unwrap())
            .unwrap();
        native
            .new_dataset_builder()
            .empty_as(&i32_le)
            .shape([2, 3, 2])
            .chunk([1, 2, 2])
            .create("tensor_chunked")
            .unwrap()
            .write(&ndarray::Array3::from_shape_vec((2, 3, 2), (0_i32..12).collect()).unwrap())
            .unwrap();
        native.close().unwrap();
    }

    let tensor_updated: Vec<i32> = (100..112).collect();
    let file = session::open_rw(&path).unwrap();
    file.dataset("scalar_compact")
        .unwrap()
        .write(&[9.5_f64])
        .unwrap();
    file.dataset("scalar_contiguous")
        .unwrap()
        .write(&[10.5_f64])
        .unwrap();
    file.dataset("matrix_compact")
        .unwrap()
        .write(&[10_i32, 20, 30, 40])
        .unwrap();
    file.dataset("matrix_contiguous")
        .unwrap()
        .write(&[5.0_f64, 6.0, 7.0, 8.0])
        .unwrap();
    file.dataset("matrix_chunked")
        .unwrap()
        .write(&[11_i32, 12, 13, 14, 15, 16])
        .unwrap();
    file.dataset("tensor_contiguous")
        .unwrap()
        .write(&tensor_updated)
        .unwrap();
    file.dataset("tensor_chunked")
        .unwrap()
        .write(&tensor_updated)
        .unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let native = file::libhdf5_open(&path);
    {
        let scalar_compact = native.dataset("scalar_compact").unwrap();
        assert_eq!(scalar_compact.shape(), Vec::<usize>::new());
        assert_eq!(scalar_compact.read_scalar::<f64>().unwrap(), 9.5);
        let scalar_contiguous = native.dataset("scalar_contiguous").unwrap();
        assert_eq!(scalar_contiguous.shape(), Vec::<usize>::new());
        assert_eq!(scalar_contiguous.read_scalar::<f64>().unwrap(), 10.5);
        let matrix_compact = native.dataset("matrix_compact").unwrap();
        assert_eq!(matrix_compact.shape(), vec![2, 2]);
        assert_eq!(
            matrix_compact.read_2d::<i32>().unwrap(),
            ndarray::arr2(&[[10_i32, 20], [30, 40]])
        );
        let matrix_contiguous = native.dataset("matrix_contiguous").unwrap();
        assert_eq!(matrix_contiguous.shape(), vec![2, 2]);
        assert_eq!(
            matrix_contiguous.read_2d::<f64>().unwrap(),
            ndarray::arr2(&[[5.0_f64, 6.0], [7.0, 8.0]])
        );
        let matrix_chunked = native.dataset("matrix_chunked").unwrap();
        assert_eq!(matrix_chunked.shape(), vec![2, 3]);
        assert_eq!(
            matrix_chunked.read_2d::<i32>().unwrap(),
            ndarray::arr2(&[[11_i32, 12, 13], [14, 15, 16]])
        );
        let expected_tensor = ndarray::Array3::from_shape_vec((2, 3, 2), tensor_updated).unwrap();
        for dataset_name in ["tensor_contiguous", "tensor_chunked"] {
            let tensor = native.dataset(dataset_name).unwrap();
            assert_eq!(tensor.shape(), vec![2, 3, 2]);
            assert_eq!(
                tensor.read_dyn::<i32>().unwrap(),
                expected_tensor.clone().into_dyn()
            );
        }
    }
    native.close().unwrap();
}
