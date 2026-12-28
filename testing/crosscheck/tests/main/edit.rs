#![cfg(feature = "__libhdf5-1.10")]
//! In-place edits of libhdf5 files read through both libraries.

use hdf5_pure::AttrValue;
use hdf5_pure::ChunkIndex;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FilterId;
use hdf5_pure::FilterParameters;
use hdf5_pure::Layout;
use hdf5_pure::MaxExtent;
use hdf5_pure::ScaleOffset;
use hdf5_pure::SuperblockVersion;
use libhdf5::dataset::Layout as CLayout;
use libhdf5::file::LibraryVersion;
use libhdf5::types::VarLenUnicode;

use rstest::rstest;
use test_util_hdf5::native::numeric::ByteOrder;
use test_util_hdf5::native::{absence, file};
use test_util_hdf5::session::EditFixture;
use test_util_hdf5::{assertion, fixtures};

use crate::test_util::hard_link_graphs::RepeatedObjectGraph;
use crate::test_util::hard_link_graphs::TreeGraph;

#[rstest]
#[case::compact(CLayout::Compact)]
#[case::contiguous(CLayout::Contiguous)]
#[case::chunked(CLayout::Chunked)]
fn mixed_overwrites_preserve_native_values_after_payload_transfer(#[case] layout: CLayout) {
    let fixture = EditFixture::write_with("payloads.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        file.new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([3])
            .create("fixed")
            .unwrap()
            .write(&[1, 2, 3])
            .unwrap();
        let strings = file.new_dataset::<VarLenUnicode>().shape([3]);
        let strings = if layout == CLayout::Chunked {
            strings.chunk([2]).deflate(6)
        } else {
            strings.layout(layout)
        };
        let values: Vec<VarLenUnicode> = ["old", "values", "here"]
            .into_iter()
            .map(|value| value.parse().unwrap())
            .collect();
        strings.create("strings").unwrap().write(&values).unwrap();
        drop(strings);
        file.close().unwrap();
    });
    {
        let file = fixture.reopen();
        let strings = file.dataset("strings").unwrap();
        assert_eq!(strings.read_string().unwrap(), ["old", "values", "here"]);
        match (layout, strings.layout().unwrap()) {
            (CLayout::Compact, Layout::Compact { size }) => assert!(size > 0),
            (CLayout::Contiguous, Layout::Contiguous { storage, size }) => {
                assert!(matches!(
                    storage,
                    hdf5_pure::ContiguousStorage::Allocated(_)
                ));
                assert!(size > 0);
            }
            (CLayout::Chunked, Layout::Chunked { .. }) => {
                assert_eq!(strings.chunk_shape().unwrap(), Some(vec![2]));
                let filters = strings.filter_pipeline().unwrap();
                assert_eq!(filters.len(), 1);
                assert_eq!(filters[0].id(), FilterId::Deflate);
                assert_eq!(
                    filters[0].parameters(),
                    FilterParameters::Deflate(DeflateLevel::Six)
                );
            }
            (_, actual) => panic!("expected {layout:?} storage, got {actual:?}"),
        }
    }
    {
        let session = fixture.open_rw();
        session
            .dataset("strings")
            .unwrap()
            .write_staged(|builder| {
                builder.with_vlen_strings(&["replacement", "", "mètre"]);
            })
            .unwrap();
        session
            .dataset("fixed")
            .unwrap()
            .write_staged(|builder| {
                builder.with_data::<i32>(&[11, 22, 33]);
            })
            .unwrap();
        session.commit().unwrap();
        assert!(!session.has_staged_edits());
        session.commit().unwrap();
        session.close().unwrap();
    }
    let committed = fixture.bytes();
    {
        let session = fixture.open_rw();
        session.commit().unwrap();
        assert!(!session.has_staged_edits());
        session.close().unwrap();
    }
    assert_eq!(fixture.bytes(), committed);
    let pure = fixture.reopen();
    assert_eq!(
        pure.dataset("fixed").unwrap().read::<i32>().unwrap(),
        [11, 22, 33]
    );
    assert_eq!(
        pure.dataset("strings").unwrap().read_string().unwrap(),
        ["replacement", "", "mètre"]
    );
    let native = fixture.reopen_native();
    assert_eq!(
        native.dataset("fixed").unwrap().read_raw::<i32>().unwrap(),
        [11, 22, 33]
    );
    assert_eq!(
        native
            .dataset("strings")
            .unwrap()
            .read_raw::<VarLenUnicode>()
            .unwrap()
            .iter()
            .map(VarLenUnicode::as_str)
            .collect::<Vec<_>>(),
        ["replacement", "", "mètre"]
    );
}

/// Stage an add, an add-into-a-group, a delete, and a copy — the full op set.
fn stage_edits(session: &File) {
    session
        .root()
        .create_dataset("added", |b| {
            b.with_data::<f64>(&[100.0, 200.0]);
        })
        .unwrap();
    session
        .root()
        .create_dataset("grp/gamma", |b| {
            b.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    session.root().delete("doomed").unwrap();
    session.copy("alpha", "alpha_copy").unwrap();
}

/// Read the edited file back through both readers and assert every object is
/// correct (and the deleted one is gone).
fn assert_edits_applied(fixture: &EditFixture) {
    // hdf5-pure reader.
    let f = fixture.reopen();
    assert_eq!(
        f.dataset("alpha").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        f.dataset("alpha_copy").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        f.dataset("added").unwrap().read::<f64>().unwrap(),
        vec![100.0, 200.0]
    );
    assert_eq!(
        f.dataset("grp/beta").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        f.dataset("grp/gamma").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assertion::path_not_found(f.dataset("doomed").unwrap_err(), "doomed");

    // Reference C library reader — the real interop proof.
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("alpha_copy").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        c.dataset("added").unwrap().read_raw::<f64>().unwrap(),
        vec![100.0, 200.0]
    );
    assert_eq!(
        c.dataset("grp/beta").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        c.dataset("grp/gamma").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    absence::assert_libhdf5_absent(&c.dataset("doomed").unwrap_err(), "doomed");
}

#[test]
fn pure_written_file_edited_then_read_by_c_library() {
    let fixture = EditFixture::from_builder("pure.h5", |b| {
        fixtures::edit_repack_starter(b, &[7, 8]);
    });

    fixture.edit(stage_edits);

    assert_edits_applied(&fixture);
}

#[test]
fn c_written_v2_file_edited_in_place() {
    let fixture = EditFixture::write_with("c_v2.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V18,
            LibraryVersion::V18,
            &[7, 8],
        )
        .close()
        .unwrap();
    });
    assert_eq!(
        fixture.reopen().superblock().version(),
        SuperblockVersion::Two
    );

    fixture.edit(stage_edits);

    assert_edits_applied(&fixture);
}

#[test]
fn c_written_v3_file_edited_in_place() {
    let fixture = EditFixture::write_with("c_v3.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        )
        .close()
        .unwrap();
    });
    assert_eq!(
        fixture.reopen().superblock().version(),
        SuperblockVersion::Three
    );

    fixture.edit(stage_edits);

    assert_edits_applied(&fixture);
}

#[test]
fn c_multichunk_group_header_is_collapsed_and_edited() {
    // libhdf5 lays a group header out across multiple chunks once it holds
    // enough messages; several root attributes reliably force that. The editor
    // must collapse the continuation chunks into one header on rewrite, preserve
    // the existing messages (the attributes), and apply the edit.
    let fixture = EditFixture::write_with("c_multichunk.h5", |path| {
        let file = fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        );
        // Several root-group attributes push the root header past one chunk.
        for i in 0..6 {
            let a = file
                .new_attr::<i64>()
                .shape(())
                .create(format!("meta{i}").as_str())
                .unwrap();
            a.write_scalar(&(i64::from(i) * 100)).unwrap();
        }
        file.close().unwrap();
    });

    fixture.edit(stage_edits);

    assert_edits_applied(&fixture);

    // The C-written root attributes survived the multi-chunk -> single-chunk
    // rewrite of the root header (verified by the C library).
    let c = fixture.reopen_native();
    for i in 0..6 {
        let v: i64 = c.attr(&format!("meta{i}")).unwrap().read_scalar().unwrap();
        assert_eq!(
            v,
            i64::from(i) * 100,
            "root attribute meta{i} lost or corrupted"
        );
    }
}

#[test]
fn c_v0_symboltable_file_edited_then_read_by_c_library() {
    // Earliest low bound yields a version 0 superblock with symbol-table groups.
    let fixture = EditFixture::write_with("c_v0.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::Earliest,
            LibraryVersion::V18,
            &[7, 8],
        )
        .close()
        .unwrap();
    });
    assert!(
        matches!(
            fixture.reopen().superblock().version(),
            SuperblockVersion::Zero | SuperblockVersion::One
        ),
        "expected a v0/v1 superblock from the earliest libver bound"
    );

    // Add at root, add into the (symbol-table) group, and delete a root dataset.
    // (Copy of the existing v1 objects is not supported, so it is not staged.)
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added", |b| {
                b.with_data::<f64>(&[100.0, 200.0]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("grp/gamma", |b| {
                b.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
        session.root().delete("doomed").unwrap();
    });

    // The superblock stays version 0; the edited groups were converted to v2.
    let f = fixture.reopen();
    assert!(matches!(
        f.superblock().version(),
        SuperblockVersion::Zero | SuperblockVersion::One
    ));
    assert_eq!(
        f.dataset("alpha").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        f.dataset("added").unwrap().read::<f64>().unwrap(),
        vec![100.0, 200.0]
    );
    assert_eq!(
        f.dataset("grp/beta").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        f.dataset("grp/gamma").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assertion::path_not_found(f.dataset("doomed").unwrap_err(), "doomed");

    // libhdf5 reads the edited version-0 file and agrees.
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        c.dataset("added").unwrap().read_raw::<f64>().unwrap(),
        vec![100.0, 200.0]
    );
    assert_eq!(
        c.dataset("grp/beta").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        c.dataset("grp/gamma").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    absence::assert_libhdf5_absent(&c.dataset("doomed").unwrap_err(), "doomed");
}

#[test]
fn c_v0_root_attributes_survive_conversion() {
    // A version-0 root is a symbol-table (v1) group; editing converts it to v2.
    // Its existing attributes must survive that conversion, verified by the C
    // library reading them back.
    let fixture = EditFixture::write_with("c_v0_attrs.h5", |path| {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::Earliest, LibraryVersion::V18))
            .create(path)
            .unwrap();
        file.new_dataset::<f64>()
            .shape((2,))
            .create("d")
            .unwrap()
            .write(&[1.0f64, 2.0])
            .unwrap();
        file.new_attr::<i64>()
            .shape(())
            .create("tag")
            .unwrap()
            .write_scalar(&77i64)
            .unwrap();
        file.close().unwrap();
    });
    assert!(matches!(
        fixture.reopen().superblock().version(),
        SuperblockVersion::Zero | SuperblockVersion::One
    ));

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("extra", |b| {
                b.with_data::<i32>(&[9]);
            })
            .unwrap();
    });

    let c = fixture.reopen_native();
    let tag: i64 = c.attr("tag").unwrap().read_scalar().unwrap();
    assert_eq!(tag, 77, "root attribute lost converting the v0 group to v2");
    assert_eq!(
        c.dataset("d").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        c.dataset("extra").unwrap().read_raw::<i32>().unwrap(),
        vec![9]
    );
}

#[test]
fn c_library_reads_group_attributes_edited_in_place() {
    let fixture = EditFixture::from_builder("c_group_attrs.h5", |b| {
        let mut g = b.create_group("grp");
        g.set_attr("count", AttrValue::I64(1));
        g.set_attr("drop", AttrValue::I64(9));
        b.add_group(g.finish());
    });

    fixture.edit(|session| {
        session
            .group("grp")
            .unwrap()
            .set_attr("count", AttrValue::I64(2))
            .unwrap();
        session
            .group("grp")
            .unwrap()
            .set_attr("added", AttrValue::I64(3))
            .unwrap();
        session.group("grp").unwrap().remove_attr("drop").unwrap();
        session
            .root()
            .create_group_with("new_grp", |g| {
                g.set_attr("tag", AttrValue::I64(55));
            })
            .unwrap();
    });

    let c = fixture.reopen_native();
    let grp = c.group("grp").unwrap();
    let count: i64 = grp.attr("count").unwrap().read_scalar().unwrap();
    let added: i64 = grp.attr("added").unwrap().read_scalar().unwrap();
    assert_eq!(count, 2);
    assert_eq!(added, 3);
    absence::assert_libhdf5_absent(&grp.attr("drop").unwrap_err(), "grp/@drop");
    let tag: i64 = c
        .group("new_grp")
        .unwrap()
        .attr("tag")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(tag, 55);
}

#[test]
fn free_space_reuse_and_truncation_stay_c_readable() {
    // Free-space management (issue #21): within one session, add a large dataset
    // then delete it. The freed blocks and superseded headers are reclaimed and
    // the file is truncated. libhdf5 must still read the survivor
    // correctly from the shrunken file, and its end-of-file must be consistent.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_freespace.h5");
    fixtures::libhdf5_edit_repack_starter(
        &path,
        LibraryVersion::V110,
        LibraryVersion::latest(),
        &[7, 8],
    )
    .close()
    .unwrap();
    let size_start = std::fs::metadata(&path).unwrap().len();

    {
        let session = File::open_rw(&path).unwrap();
        session
            .root()
            .create_dataset("bulk", |b| {
                b.with_data::<f64>(&vec![9.0; 2048]);
            })
            .unwrap();
        session.commit().unwrap();
        let size_with_bulk = std::fs::metadata(&path).unwrap().len();
        assert!(size_with_bulk > size_start);

        session.root().delete("bulk").unwrap();
        session.commit().unwrap();
        session.close().unwrap();
        let size_after = std::fs::metadata(&path).unwrap().len();
        assert!(
            size_after < size_with_bulk,
            "deleting the bulk dataset should shrink the file (was {size_with_bulk}, now {size_after})"
        );
    }

    // hdf5-pure: end-of-file matches the truncated physical size.
    let f = File::open(&path).unwrap();
    assert_eq!(f.file_size(), std::fs::metadata(&path).unwrap().len());
    assertion::path_not_found(f.dataset("bulk").unwrap_err(), "bulk");

    // libhdf5 reads the shrunken file and the survivors intact.
    let c = libhdf5::File::open(&path).unwrap();
    absence::assert_libhdf5_absent(&c.dataset("bulk").unwrap_err(), "bulk");
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        c.dataset("grp/beta").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20, 30, 40]
    );
}

#[test]
fn a_chunked_dataset_written_into_a_freed_hole_stays_c_readable() {
    // Issue #261: a chunked dataset's data region is sized before it is placed, so
    // it can land in a region an earlier commit freed instead of at end-of-file.
    // Every address it carries — each chunk's, the index's, the one in the
    // data-layout message — is then computed from that interior address rather
    // than from the end of the file, which is exactly the class of mistake a
    // reader catches and a size assertion does not. So make the reference C
    // library resolve them: it reads the relocated dataset, and the survivors
    // above and below the hole, from a file it wrote itself.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_chunked_hole.h5");
    fixtures::libhdf5_edit_repack_starter(
        &path,
        LibraryVersion::V110,
        LibraryVersion::latest(),
        &[7, 8],
    )
    .close()
    .unwrap();

    let filtered: Vec<f64> = (0..4096).map(|i| f64::from(i % 37)).collect();
    let size_before;
    {
        let session = File::open_rw(&path).unwrap();
        session
            .root()
            .create_dataset("victim", |b| {
                b.with_data::<f64>(&vec![9.0; 4096]).with_chunks(&[512]);
            })
            .unwrap();
        session.commit().unwrap();
        // A dataset *above* the victim, so deleting it leaves an interior hole
        // rather than a trailing run the commit would simply truncate away.
        session
            .root()
            .create_dataset("ceiling", |b| {
                b.with_data::<i32>(&[4; 256]);
            })
            .unwrap();
        session.commit().unwrap();
        size_before = std::fs::metadata(&path).unwrap().len();

        session.root().delete("victim").unwrap();
        session.commit().unwrap();
        session
            .root()
            .create_dataset("replacement", |b| {
                b.with_data::<f64>(&filtered)
                    .with_chunks(&[512])
                    .with_deflate(DeflateLevel::Four);
            })
            .unwrap();
        session.commit().unwrap();
    }

    let size_after = std::fs::metadata(&path).unwrap().len();
    assert!(
        size_after <= size_before,
        "the replacement fits the freed hole, so the file must not grow \
         (was {size_before}, now {size_after})"
    );

    let c = libhdf5::File::open(&path).unwrap();
    absence::assert_libhdf5_absent(&c.dataset("victim").unwrap_err(), "victim");
    assert_eq!(
        c.dataset("replacement").unwrap().read_raw::<f64>().unwrap(),
        filtered,
        "the C library resolves the chunk index of a dataset placed mid-file"
    );
    assert_eq!(
        c.dataset("ceiling").unwrap().read_raw::<i32>().unwrap(),
        vec![4; 256]
    );
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn chunked_and_filtered_datasets_added_in_place_are_c_readable() {
    // Issue #76: chunked / filtered / extensible datasets added in place to a
    // file the editor did not write must be read back faithfully by the
    // reference C library — the real interop proof that their chunk data, index,
    // and filter pipeline are emitted correctly.
    let fixture = EditFixture::write_with("c_chunked_edit.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        )
        .close()
        .unwrap();
    });

    let f64_data: Vec<f64> = (0..400).map(|i| f64::from(i) * 0.25).collect();
    let i32_data: Vec<i32> = (0..256).map(|i| 1000 + (i % 11)).collect();
    let ext_data: Vec<i32> = (0..128).collect();

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("deflated", |b| {
                b.with_data::<f64>(&f64_data)
                    .with_chunks(&[100])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
        session
            .root()
            .create_dataset("shuffled", |b| {
                b.with_data::<f64>(&f64_data)
                    .with_chunks(&[64])
                    .with_shuffle()
                    .with_deflate(DeflateLevel::Four);
            })
            .unwrap();
        session
            .root()
            .create_dataset("checked", |b| {
                b.with_data::<i32>(&i32_data)
                    .with_chunks(&[80])
                    .with_fletcher32();
            })
            .unwrap();
        session
            .root()
            .create_dataset("scaled", |b| {
                b.with_data::<i32>(&i32_data)
                    .with_chunks(&[80])
                    .with_scale_offset(ScaleOffset::Integer(0));
            })
            .unwrap();
        // Into a group the C library wrote, exercising header relocation.
        session
            .root()
            .create_dataset("grp/grid", |b| {
                b.with_data::<i32>(&(0..(6 * 4)).collect::<Vec<i32>>())
                    .with_shape(&[6, 4])
                    .with_chunks(&[4, 3]);
            })
            .unwrap();
        // Extensible (unlimited) dataset → Extensible-Array chunk index.
        session
            .root()
            .create_dataset("stream", |b| {
                b.with_data::<i32>(&ext_data)
                    .with_shape(&[128])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[32]);
            })
            .unwrap();
    });

    // hdf5-pure reads everything back.
    {
        let f = fixture.reopen();
        assert_eq!(
            f.dataset("deflated").unwrap().read::<f64>().unwrap(),
            f64_data
        );
        assert_eq!(
            f.dataset("shuffled").unwrap().read::<f64>().unwrap(),
            f64_data
        );
        assert_eq!(
            f.dataset("checked").unwrap().read::<i32>().unwrap(),
            i32_data
        );
        assert_eq!(
            f.dataset("scaled").unwrap().read::<i32>().unwrap(),
            i32_data
        );
        assert_eq!(
            f.dataset("grp/grid").unwrap().read::<i32>().unwrap(),
            (0..(6 * 4)).collect::<Vec<i32>>()
        );
        assert_eq!(
            f.dataset("stream").unwrap().read::<i32>().unwrap(),
            ext_data
        );
        // The C-written survivors are intact.
        assert_eq!(
            f.dataset("alpha").unwrap().read::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0]
        );
    }

    // libhdf5 reads the filtered/chunked/extensible additions and
    // sees them as chunked storage.
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("deflated").unwrap().read_raw::<f64>().unwrap(),
        f64_data
    );
    assert_eq!(
        c.dataset("shuffled").unwrap().read_raw::<f64>().unwrap(),
        f64_data
    );
    assert_eq!(
        c.dataset("checked").unwrap().read_raw::<i32>().unwrap(),
        i32_data
    );
    assert_eq!(
        c.dataset("scaled").unwrap().read_raw::<i32>().unwrap(),
        i32_data
    );
    assert_eq!(
        c.dataset("grp/grid").unwrap().read_raw::<i32>().unwrap(),
        (0..(6 * 4)).collect::<Vec<i32>>()
    );
    assert_eq!(
        c.dataset("stream").unwrap().read_raw::<i32>().unwrap(),
        ext_data
    );
    for name in [
        "deflated", "shuffled", "checked", "scaled", "grp/grid", "stream",
    ] {
        assert!(
            c.dataset(name).unwrap().chunk().is_some(),
            "C library does not see {name} as chunked"
        );
    }
    // The C-written original is untouched.
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn deleting_chunked_datasets_in_place_stays_c_readable() {
    // Reclaiming chunked storage on delete (issue #77) must leave a file the
    // reference C library still reads. The starter is written by the C library
    // with HDF5 1.8 bounds, so its chunked dataset uses a *B-tree v1* index — the
    // foreign layout the editor's own writer never emits. The editor deletes it
    // in place, then churns an editor-written (Fixed Array) chunked dataset to
    // prove its storage is reclaimed and reused rather than leaked. Finally both
    // readers see only the contiguous survivor in the shrunken, valid file.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_chunked_delete.h5");
    {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::V18))
            .create(&path)
            .unwrap();
        file.new_dataset::<f64>()
            .shape((3,))
            .create("keep")
            .unwrap()
            .write(&[1.0f64, 2.0, 3.0])
            .unwrap();
        let chunked: Vec<i32> = (0..2048).collect();
        file.new_dataset::<i32>()
            .shape((2048,))
            .chunk((256,)) // 8 chunks of 256 i32 = 1024 bytes each, B-tree v1
            .create("c_chunked")
            .unwrap()
            .write(&chunked)
            .unwrap();
        file.close().unwrap();
    }

    let with_c_chunked = std::fs::metadata(&path).unwrap().len();

    {
        let session = File::open_rw(&path).unwrap();
        // Reclaim the C-written B-tree-v1 chunked dataset.
        session.root().delete("c_chunked").unwrap();
        session.commit().unwrap();
        // Re-add *contiguous* datasets sized to the reclaimed 1024-byte chunk
        // holes. (Chunked adds always append their blob, so contiguous adds are
        // what exercise reuse of a freed interior hole.) Six 1024-byte blocks fit
        // within the ~8 KB the delete freed, so the file barely grows; if the
        // B-tree-v1 storage had leaked instead, they would all append and the
        // file would grow by ~6 KB, failing the bound below.
        for i in 0..6 {
            session
                .root()
                .create_dataset(&format!("r{i}"), |b| {
                    b.with_data::<i32>(&vec![i; 256]);
                })
                .unwrap(); // 256 i32 = 1024 bytes, one chunk hole
            session.commit().unwrap();
        }
    }
    let after = std::fs::metadata(&path).unwrap().len();
    assert!(
        after < with_c_chunked + 4096,
        "deleting the C-written B-tree-v1 chunked dataset must reclaim its storage \
         for the contiguous re-adds to reuse, not leak it (was {with_c_chunked}, \
         after six 1 KiB re-adds {after})"
    );

    // hdf5-pure: the deleted dataset is gone, the survivor and re-adds read back,
    // and the recorded end-of-file matches the physical size.
    let f = File::open(&path).unwrap();
    assert_eq!(f.file_size(), std::fs::metadata(&path).unwrap().len());
    assertion::path_not_found(f.dataset("c_chunked").unwrap_err(), "c_chunked");
    assert_eq!(
        f.dataset("keep").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    for i in 0..6 {
        assert_eq!(
            f.dataset(&format!("r{i}")).unwrap().read::<i32>().unwrap(),
            vec![i; 256]
        );
    }

    // libhdf5 reads the reclaimed file too.
    let c = libhdf5::File::open(&path).unwrap();
    absence::assert_libhdf5_absent(&c.dataset("c_chunked").unwrap_err(), "c_chunked");
    assert_eq!(
        c.dataset("keep").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
    for i in 0..6 {
        assert_eq!(
            c.dataset(&format!("r{i}"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            vec![i; 256]
        );
    }
}

#[test]
#[cfg(target_endian = "little")]
fn overwriting_chunked_datasets_in_place_stays_c_readable() {
    // Issue #101: overwriting a chunked dataset's values in place must leave a
    // file libhdf5 still reads. Two paths are exercised:
    //  - a C-written HDF5-1.8 dataset uses a *B-tree v1* chunk index (the foreign
    //    layout the editor never emits); an unfiltered same-shape overwrite reuses
    //    its chunk slots without rewriting the index, so it stays B-tree v1; and
    //  - an editor-written deflate dataset whose values change compressibility is
    //    rebuilt and relocated, staying chunked + compressed.
    let btree: Vec<i32> = (0..2048).collect();
    let fixture = EditFixture::write_with("c_chunked_overwrite.h5", |path| {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::V18))
            .create(path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((2048,))
            .chunk((256,)) // 8 chunks, B-tree v1 index
            .create("c_chunked")
            .unwrap()
            .write(&btree)
            .unwrap();
        file.close().unwrap();
    });

    // Add an editor-written deflate dataset (highly compressible to start).
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("deflated", |b| {
                b.with_data::<i32>(&vec![0i32; 2048])
                    .with_shape(&[2048])
                    .with_chunks(&[256])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
    });

    let size_before = fixture.file_size();

    // Overwrite both: the B-tree-v1 one in place (unfiltered, same slots), the
    // deflate one with incompressible values (forces a relocate).
    let btree_new: Vec<i32> = btree.iter().rev().copied().collect();
    let deflate_new: Vec<i32> = (0..2048i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    fixture.edit(|session| {
        session
            .dataset("c_chunked")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&btree_new).with_shape(&[2048]);
            })
            .unwrap();
        session
            .dataset("deflated")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&deflate_new).with_shape(&[2048]);
            })
            .unwrap();
    });

    // The unfiltered B-tree-v1 overwrite touched only chunk payload bytes, so the
    // file grew only by the relocated deflate dataset's storage.
    assert!(fixture.file_size() >= size_before);

    // hdf5-pure reads both back.
    {
        let f = fixture.reopen();
        assert_eq!(
            f.dataset("c_chunked").unwrap().read::<i32>().unwrap(),
            btree_new
        );
        assert_eq!(
            f.dataset("deflated").unwrap().read::<i32>().unwrap(),
            deflate_new
        );
    }
    // libhdf5 reads both and still sees them as chunked.
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("c_chunked").unwrap().read_raw::<i32>().unwrap(),
        btree_new
    );
    assert_eq!(
        c.dataset("deflated").unwrap().read_raw::<i32>().unwrap(),
        deflate_new
    );
    for name in ["c_chunked", "deflated"] {
        assert!(
            c.dataset(name).unwrap().chunk().is_some(),
            "C library does not see {name} as chunked after overwrite"
        );
    }
}

#[test]
fn fits_with_slack_filtered_overwrite_stays_c_readable() {
    // Issue #101 follow-up: when a filtered chunked dataset is overwritten with
    // more-compressible values, the re-encoded chunks shrink and fit their slots,
    // so the chunk index is rebuilt *in place* to record the new sizes. The
    // reference C library must still read the rebuilt index and the new values.
    let fixture = EditFixture::write_with("c_fits_with_slack.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        )
        .close()
        .unwrap();
    });

    // Editor writes an incompressible deflate dataset (large chunk slots, v4
    // Fixed-Array index).
    let orig: Vec<i32> = (0..2048i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&orig)
                    .with_shape(&[2048])
                    .with_chunks(&[512])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
    });
    let header_before =
        test_util_hdf5::storage::root_object_address(&fixture.reopen(), &fixture.bytes(), "d");

    // Overwrite with highly compressible values: chunks shrink and are written to fresh storage.
    let updated: Vec<i32> = vec![5; 2048];
    fixture.edit(|session| {
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[2048]);
            })
            .unwrap();
    });

    // hdf5-pure reads the new values at the same fixed header address.
    let pure = fixture.reopen();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&pure, &fixture.bytes(), "d"),
        header_before
    );
    assert_eq!(pure.dataset("d").unwrap().read::<i32>().unwrap(), updated);
    drop(pure);
    // libhdf5 reads the rebuilt index + new values, and
    // still sees the dataset as chunked.
    let c = fixture.reopen_native();
    assert_eq!(c.dataset("d").unwrap().read_raw::<i32>().unwrap(), updated);
    assert!(
        c.dataset("d").unwrap().chunk().is_some(),
        "C library does not see the dataset as chunked after chunked overwrite"
    );
}

#[test]
fn copying_chunked_datasets_in_place_stays_c_readable() {
    // Issue #101: copying a chunked/filtered dataset in place must leave a file
    // libhdf5 still reads, with the copy chunked + compressed. A
    // C-written B-tree-v1 source is reproduced with a v4 index (the writer emits
    // only single/fixed/extensible), which the C library reads as chunked too.
    let btree: Vec<i32> = (0..2048).collect();
    let fixture = EditFixture::write_with("c_chunked_copy.h5", |path| {
        let file = libhdf5::File::with_options()
            .with_fapl(|p| p.libver_bounds(LibraryVersion::V18, LibraryVersion::V18))
            .create(path)
            .unwrap();
        file.new_dataset::<i32>()
            .shape((2048,))
            .chunk((256,)) // B-tree v1 index
            .create("c_chunked")
            .unwrap()
            .write(&btree)
            .unwrap();
        file.close().unwrap();
    });
    // An editor-written, highly compressible deflate dataset to copy too.
    let deflate: Vec<i32> = (0..4096).map(|i| i % 4).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("deflated", |b| {
                b.with_data::<i32>(&deflate)
                    .with_shape(&[4096])
                    .with_chunks(&[512])
                    .with_shuffle()
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
    });
    fixture.edit(|session| {
        session.copy("c_chunked", "c_chunked_copy").unwrap();
        session.copy("deflated", "deflated_copy").unwrap();
    });

    // hdf5-pure: sources untouched, copies correct.
    {
        let f = fixture.reopen();
        assert_eq!(
            f.dataset("c_chunked").unwrap().read::<i32>().unwrap(),
            btree
        );
        assert_eq!(
            f.dataset("c_chunked_copy").unwrap().read::<i32>().unwrap(),
            btree
        );
        assert_eq!(
            f.dataset("deflated").unwrap().read::<i32>().unwrap(),
            deflate
        );
        assert_eq!(
            f.dataset("deflated_copy").unwrap().read::<i32>().unwrap(),
            deflate
        );
    }
    // libhdf5 reads the copies and sees them as chunked.
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("c_chunked_copy")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        btree
    );
    assert_eq!(
        c.dataset("deflated_copy")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        deflate
    );
    for name in ["c_chunked_copy", "deflated_copy"] {
        assert!(
            c.dataset(name).unwrap().chunk().is_some(),
            "C library does not see {name} as chunked after copy"
        );
    }
}

#[test]
fn overwriting_multiply_linked_chunked_dataset_updates_both_links_at_fixed_header() {
    let fixture = EditFixture::write_with("c_chunked_multilink.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        file.new_dataset::<f64>()
            .shape((3,))
            .create("anchor")
            .unwrap();
        file.close().unwrap();
    });
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&vec![0i32; 1024])
                    .with_shape(&[1024])
                    .with_chunks(&[256])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
    });
    {
        let file = libhdf5::File::open_rw(fixture.path()).unwrap();
        file.link_hard("d", "d_alias").unwrap();
        file.close().unwrap();
    }
    let header_before =
        test_util_hdf5::storage::root_object_address(&fixture.reopen(), &fixture.bytes(), "d");
    let updated: Vec<i32> = (0..1024i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    fixture.edit(|session| {
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[1024]);
            })
            .unwrap();
    });
    let pure = fixture.reopen();
    let bytes = fixture.bytes();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&pure, &bytes, "d"),
        header_before
    );
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&pure, &bytes, "d_alias"),
        header_before
    );
    assert_eq!(pure.dataset("d").unwrap().read::<i32>().unwrap(), updated);
    assert_eq!(
        pure.dataset("d_alias").unwrap().read::<i32>().unwrap(),
        updated
    );
    drop(pure);
    let native = fixture.reopen_native();
    assert_eq!(
        native.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        updated
    );
    assert_eq!(
        native
            .dataset("d_alias")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        updated
    );
}

#[test]
fn deleting_one_of_several_hard_links_keeps_the_survivor() {
    // Issue #77 review (finding #1): an HDF5 object can have several hard links.
    // Deleting ONE link must not reclaim the object's storage while another link
    // still references it — freeing it would corrupt the survivor once the bytes
    // are reused. Covers a chunked (Fixed Array) object and a contiguous one,
    // each linked twice; one link of each is deleted, then churn forces the
    // allocator to reuse anything wrongly freed.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_hardlink_survivor.h5");
    let chunked: Vec<i32> = (0..512).collect();
    {
        let file = file::libhdf5_create_v110(&path);
        file.new_dataset::<i32>()
            .shape((512,))
            .chunk((64,))
            .create("chunked_orig")
            .unwrap()
            .write(&chunked)
            .unwrap();
        file.link_hard("/chunked_orig", "chunked_alias").unwrap();
        file.new_dataset::<f64>()
            .shape((4,))
            .create("contig_orig")
            .unwrap()
            .write(&[1.0f64, 2.0, 3.0, 4.0])
            .unwrap();
        file.link_hard("/contig_orig", "contig_alias").unwrap();
        file.close().unwrap();
    }

    {
        let session = File::open_rw(&path).unwrap();
        session.root().delete("chunked_orig").unwrap();
        session.root().delete("contig_orig").unwrap();
        session.commit().unwrap();
        for i in 0..6 {
            session
                .root()
                .create_dataset(&format!("f{i}"), |b| {
                    b.with_data::<i32>(&vec![i; 300]);
                })
                .unwrap();
            session.commit().unwrap();
            session.root().delete(&format!("f{i}")).unwrap();
            session.commit().unwrap();
        }
    }

    // The surviving aliases must still read their data through both readers; the
    // deleted link names are gone.
    let f = File::open(&path).unwrap();
    assertion::path_not_found(f.dataset("chunked_orig").unwrap_err(), "chunked_orig");
    assertion::path_not_found(f.dataset("contig_orig").unwrap_err(), "contig_orig");
    assert_eq!(
        f.dataset("chunked_alias").unwrap().read::<i32>().unwrap(),
        chunked
    );
    assert_eq!(
        f.dataset("contig_alias").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    let c = libhdf5::File::open(&path).unwrap();
    absence::assert_libhdf5_absent(&c.dataset("chunked_orig").unwrap_err(), "chunked_orig");
    assert_eq!(
        c.dataset("chunked_alias")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        chunked
    );
    assert_eq!(
        c.dataset("contig_alias")
            .unwrap()
            .read_raw::<f64>()
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn deleting_all_hard_links_to_an_object_in_one_commit_is_safe() {
    // Issue #77 review (finding #2): deleting every hard link to a chunked object
    // in a single commit must not double-free its storage (a debug-build panic in
    // the free list) nor corrupt the file. The storage is conservatively left as
    // dead bytes; the file stays valid and the unrelated survivor reads back.
    let fixture = EditFixture::write_with("c_hardlink_all.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        file.new_dataset::<i32>()
            .shape((512,))
            .chunk((64,))
            .create("orig")
            .unwrap()
            .write(&(0..512).collect::<Vec<i32>>())
            .unwrap();
        file.link_hard("/orig", "alias").unwrap();
        file.new_dataset::<f64>()
            .shape((2,))
            .create("keep")
            .unwrap()
            .write(&[9.0f64, 8.0])
            .unwrap();
        file.close().unwrap();
    });
    fixture.edit(|session| {
        session.root().delete("orig").unwrap();
        session.root().delete("alias").unwrap(); // both links to the same object, one commit
    });
    let f = fixture.reopen();
    assertion::path_not_found(f.dataset("orig").unwrap_err(), "orig");
    assertion::path_not_found(f.dataset("alias").unwrap_err(), "alias");
    assert_eq!(
        f.dataset("keep").unwrap().read::<f64>().unwrap(),
        vec![9.0, 8.0]
    );
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("keep").unwrap().read_raw::<f64>().unwrap(),
        vec![9.0, 8.0]
    );
}

#[test]
fn cross_file_copy_from_read_by_c_library() {
    // A cross-file `copy_from` must produce a destination libhdf5
    // can read: the copied object's verbatim headers, data, and attributes have to
    // be valid in the new file, not just resolvable by this crate's own reader.
    // Source: an attributed dataset and a group subtree. Written with this crate
    // (compact attributes, which the verbatim copy reproduces — the C library
    // stores even a single latest-format attribute densely, which the copy path
    // does not yet handle for either same- or cross-file copies).
    let src = EditFixture::from_builder("xsrc.h5", |b| {
        let ds = b.create_dataset("calibration");
        ds.with_data::<f64>(&[0.99, 1.0, 1.01]);
        ds.set_attr("revision", AttrValue::I64(7));
        let mut bundle = b.create_group("bundle");
        bundle.create_dataset("inner").with_data::<i32>(&[5, 6]);
        b.add_group(bundle.finish());
    });

    // Destination: a C-written starter (alpha, doomed, grp/beta).
    let dst = EditFixture::write_with("xdst.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        )
        .close()
        .unwrap();
    });

    let source = src.reopen();
    dst.edit(|session| {
        session
            .copy_from(&source, "calibration", "calibration")
            .unwrap();
        session.copy_from(&source, "bundle", "bundle").unwrap();
    });
    drop(source);

    // hdf5-pure reader.
    let f = dst.reopen();
    assert_eq!(
        f.dataset("calibration").unwrap().read::<f64>().unwrap(),
        vec![0.99, 1.0, 1.01]
    );
    assert_eq!(
        f.dataset("bundle/inner").unwrap().read::<i32>().unwrap(),
        vec![5, 6]
    );

    // Reference C library reader — the interop proof.
    let c = dst.reopen_native();
    assert_eq!(
        c.dataset("calibration").unwrap().read_raw::<f64>().unwrap(),
        vec![0.99, 1.0, 1.01]
    );
    let revision: i64 = c
        .dataset("calibration")
        .unwrap()
        .attr("revision")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(revision, 7);
    assert_eq!(
        c.dataset("bundle/inner")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        vec![5, 6]
    );
    // The destination's pre-existing objects survive.
    assert_eq!(
        c.dataset("alpha").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0]
    );
}

#[test]
fn cross_file_copy_from_c_written_attributed_dataset() {
    // A C-library-written object with a few attributes stores them compactly but
    // also carries an Attribute Info message with an *undefined* heap address; the
    // copy path must treat that as compact (not dense), so `copy_from` succeeds and
    // the C library reads the copy back — attributes included.
    let src = EditFixture::write_with("c_attr_src.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        let ds = file
            .new_dataset::<f64>()
            .shape((3,))
            .create("calibration")
            .unwrap();
        ds.write(&[0.99f64, 1.0, 1.01]).unwrap();
        ds.new_attr::<i64>()
            .shape(())
            .create("revision")
            .unwrap()
            .write_scalar(&7i64)
            .unwrap();
        ds.new_attr::<f64>()
            .shape(())
            .create("gain")
            .unwrap()
            .write_scalar(&2.5f64)
            .unwrap();
        file.close().unwrap();
    });
    let dst = EditFixture::write_with("c_attr_dst.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        )
        .close()
        .unwrap();
    });

    let source = src.reopen();
    dst.edit(|session| {
        session
            .copy_from(&source, "calibration", "calibration")
            .unwrap();
    });
    drop(source);

    let c = dst.reopen_native();
    assert_eq!(
        c.dataset("calibration").unwrap().read_raw::<f64>().unwrap(),
        vec![0.99, 1.0, 1.01]
    );
    let revision: i64 = c
        .dataset("calibration")
        .unwrap()
        .attr("revision")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(revision, 7);
    let gain: f64 = c
        .dataset("calibration")
        .unwrap()
        .attr("gain")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(gain, 2.5);
}

#[test]
fn same_file_copy_of_c_written_attributed_object() {
    // The same compact-attribute fix applies to the in-file `copy`: a C-written
    // attributed object is now copyable in place and read back by the C library.
    let fixture = EditFixture::write_with("c_attr_infile.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        let ds = file.new_dataset::<i32>().shape((2,)).create("src").unwrap();
        ds.write(&[10i32, 20]).unwrap();
        ds.new_attr::<i64>()
            .shape(())
            .create("tag")
            .unwrap()
            .write_scalar(&99i64)
            .unwrap();
        file.close().unwrap();
    });

    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });

    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("dup").unwrap().read_raw::<i32>().unwrap(),
        vec![10, 20]
    );
    let tag: i64 = c
        .dataset("dup")
        .unwrap()
        .attr("tag")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(tag, 99);
}

#[test]
fn cross_file_copy_from_reproduces_c_written_dense_attributes() {
    // Above the compact threshold (8 attributes) the C library stores attributes
    // densely — a real fractal heap. A cross-file copy of a *fixed-size* dense
    // attribute set is now reproduced (issue #87): the attributes are read out of
    // the source heap and a fresh heap is built in the destination, which the C
    // library then reads back. (A variable-length/reference dense set is still
    // refused cross-file; see `edit_dense_attr_copy.rs`.)
    let src = EditFixture::write_with("dense_src.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        let ds = file.new_dataset::<i32>().shape((1,)).create("ds").unwrap();
        ds.write(&[1i32]).unwrap();
        for i in 0..12 {
            ds.new_attr::<i64>()
                .shape(())
                .create(format!("a{i}").as_str())
                .unwrap()
                .write_scalar(&i64::from(i))
                .unwrap();
        }
        file.close().unwrap();
    });
    let dst = EditFixture::write_with("dense_dst.h5", |path| {
        fixtures::libhdf5_edit_repack_starter(
            path,
            LibraryVersion::V110,
            LibraryVersion::latest(),
            &[7, 8],
        )
        .close()
        .unwrap();
    });

    let source = src.reopen();
    dst.edit(|session| {
        session.copy_from(&source, "ds", "dup").unwrap();
    });
    drop(source);

    let c = dst.reopen_native();
    let ds = c.dataset("dup").unwrap();
    assert_eq!(ds.read_raw::<i32>().unwrap(), vec![1]);
    for i in 0..12 {
        let got: i64 = ds.attr(&format!("a{i}")).unwrap().read_scalar().unwrap();
        assert_eq!(got, i64::from(i), "dense attr a{i} mismatch");
    }
}

// ---- write_dataset (issue #79): value-overwrite crosschecks ----

/// Overwrite a C-library-written contiguous dataset in place (same size) and read
/// the new values back through both readers. Covers the no-relocation fast path,
/// in both the HDF5 1.8 (v2 superblock) and 1.10+ (v3 superblock) formats.
#[test]
#[cfg(target_endian = "little")]
fn write_dataset_same_size_crosscheck() {
    for (low, high) in [
        (LibraryVersion::V18, LibraryVersion::V18),
        (LibraryVersion::V110, LibraryVersion::latest()),
    ] {
        let fixture = EditFixture::write_with("w.h5", |path| {
            let file = libhdf5::File::with_options()
                .with_fapl(|p| p.libver_bounds(low, high))
                .create(path)
                .unwrap();
            file.new_dataset::<f64>()
                .shape((4,))
                .create("d")
                .unwrap()
                .write(&[1.0f64, 2.0, 3.0, 4.0])
                .unwrap();
            file.close().unwrap();
        });

        fixture.edit(|session| {
            session
                .dataset("d")
                .unwrap()
                .write_staged(|b| {
                    b.with_data::<f64>(&[9.0, 8.0, 7.0, 6.0]);
                })
                .unwrap();
        });

        let pure = fixture.reopen();
        assert_eq!(
            pure.dataset("d").unwrap().read::<f64>().unwrap(),
            vec![9.0, 8.0, 7.0, 6.0]
        );
        let c = fixture.reopen_native();
        assert_eq!(
            c.dataset("d").unwrap().read_raw::<f64>().unwrap(),
            vec![9.0, 8.0, 7.0, 6.0]
        );
    }
}

/// Overwrite a dataset the C library created but never wrote — its contiguous
/// data address is undefined, so the overwrite relocates the header, repoints the
/// data-layout message, and relinks the parent. Read the result back with both
/// readers (the relocation path proven against the reference library).
#[test]
#[cfg(target_endian = "little")]
fn write_dataset_undefined_address_relocates_crosscheck() {
    let fixture = EditFixture::write_with("empty.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        // `new_dataset(...).create(...)` creates without writing: a contiguous
        // dataset whose data address stays undefined until data is written.
        file.new_dataset::<i32>()
            .shape((3,))
            .create("blank")
            .unwrap();
        // A neighbour dataset so the group keeps a stable, re-linkable parent.
        file.new_dataset::<f64>()
            .shape((2,))
            .create("keep")
            .unwrap()
            .write(&[1.0f64, 2.0])
            .unwrap();
        file.close().unwrap();
    });

    fixture.edit(|session| {
        session
            .dataset("blank")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[5, 6, 7]);
            })
            .unwrap();
    });

    let pure = fixture.reopen();
    assert_eq!(
        pure.dataset("blank").unwrap().read::<i32>().unwrap(),
        vec![5, 6, 7]
    );
    assert_eq!(
        pure.dataset("keep").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0]
    );
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("blank").unwrap().read_raw::<i32>().unwrap(),
        vec![5, 6, 7]
    );
    assert_eq!(
        c.dataset("keep").unwrap().read_raw::<f64>().unwrap(),
        vec![1.0, 2.0]
    );
}

/// A dataset reachable by two hard links shares a single object header. A
/// same-size in-place overwrite does not relocate that header, so both names see
/// the new data — verified through both readers.
#[test]
#[cfg(target_endian = "little")]
fn write_dataset_shared_hard_link_crosscheck() {
    let fixture = EditFixture::write_with("shared.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        file.new_dataset::<i32>()
            .shape((3,))
            .create("a")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        // Second hard link to the very same object header.
        file.link_hard("a", "b").unwrap();
        file.close().unwrap();
    });

    fixture.edit(|session| {
        session
            .dataset("a")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[40, 50, 60]);
            })
            .unwrap();
    });

    // Both links see the new data through both readers.
    let pure = fixture.reopen();
    assert_eq!(
        pure.dataset("a").unwrap().read::<i32>().unwrap(),
        vec![40, 50, 60]
    );
    assert_eq!(
        pure.dataset("b").unwrap().read::<i32>().unwrap(),
        vec![40, 50, 60]
    );
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![40, 50, 60]
    );
    assert_eq!(
        c.dataset("b").unwrap().read_raw::<i32>().unwrap(),
        vec![40, 50, 60]
    );
}

#[test]
#[cfg(target_endian = "little")]
fn write_dataset_unallocated_with_multiple_hard_links_updates_both_links_at_fixed_header() {
    let fixture = EditFixture::write_with("shared_relocate.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        file.new_dataset::<i32>().shape((3,)).create("a").unwrap();
        file.link_hard("a", "b").unwrap();
        file.close().unwrap();
    });
    let header_before =
        test_util_hdf5::storage::root_object_address(&fixture.reopen(), &fixture.bytes(), "a");
    fixture.edit(|session| {
        session
            .dataset("a")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
    });
    let pure = fixture.reopen();
    let bytes = fixture.bytes();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&pure, &bytes, "a"),
        header_before
    );
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&pure, &bytes, "b"),
        header_before
    );
    assert_eq!(
        pure.dataset("a").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        pure.dataset("b").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    drop(pure);
    let native = fixture.reopen_native();
    assert_eq!(
        native.dataset("a").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        native.dataset("b").unwrap().read_raw::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

/// A delete and a create at the same path in one commit (issue #305), on files
/// the C library wrote in both formats, read back by the C library.
///
/// The replacement changes the dataset's length, so a file where the original
/// survived — or where its link was left beside the replacement's — reads as the
/// wrong length rather than as plausible data. The *datatype* does no work here:
/// the C library converts silently, and `read_raw::<i32>()` on a surviving f64
/// original returns values rather than an error. `h5py` and `h5dump` go through
/// this same reader.
#[test]
fn a_replaced_object_is_read_by_the_c_library() {
    for (name, low, high, want_sb) in [
        (
            "replace_v2.h5",
            LibraryVersion::V18,
            LibraryVersion::V18,
            SuperblockVersion::Two,
        ),
        (
            "replace_v3.h5",
            LibraryVersion::V110,
            LibraryVersion::latest(),
            SuperblockVersion::Three,
        ),
    ] {
        let fixture = EditFixture::write_with(name, |path| {
            fixtures::libhdf5_edit_repack_starter(path, low, high, &[7, 8])
                .close()
                .unwrap();
        });
        assert_eq!(fixture.reopen().superblock().version(), want_sb);

        fixture.edit(|session| {
            // A dataset replaced at its own path, and a group replaced with its
            // whole subtree — the two shapes a rotation takes.
            session.root().delete("alpha").unwrap();
            session
                .root()
                .create_dataset("alpha", |b| {
                    b.with_data::<i32>(&[11, 22]);
                })
                .unwrap();
            session.root().delete("grp").unwrap();
            session
                .root()
                .create_group_with("grp", |g| {
                    g.set_attr("generation", AttrValue::I64(2));
                    g.create_dataset("delta", |b| {
                        b.with_data::<f64>(&[9.5]);
                    });
                })
                .unwrap();
        });

        let c = fixture.reopen_native();
        assert_eq!(
            c.dataset("alpha").unwrap().read_raw::<i32>().unwrap(),
            vec![11, 22],
            "{name}: the C library sees the original rather than the replacement"
        );
        assert_eq!(
            c.dataset("grp/delta").unwrap().read_raw::<f64>().unwrap(),
            vec![9.5]
        );
        absence::assert_libhdf5_absent(&c.dataset("grp/beta").unwrap_err(), "grp/beta");
        assert_eq!(
            c.group("grp")
                .unwrap()
                .attr("generation")
                .unwrap()
                .read_scalar::<i64>()
                .unwrap(),
            2
        );
        // The untouched neighbour, to show the rotation did not disturb the rest
        // of the group it rebuilt.
        assert_eq!(
            c.dataset("doomed").unwrap().read_raw::<i32>().unwrap(),
            vec![7, 8]
        );
    }
}

// ---- hard-linked groups (issue #327) ----

/// A file the C library writes: `/g` holding one dataset, hard-linked as
/// `/alias`, plus an unrelated `/keep` so the refusals below can be shown to
/// leave the rest of the file alone.
fn write_hard_linked_group(path: &std::path::Path) {
    let file = file::libhdf5_create_v18(path);
    let g = file.create_group("g").unwrap();
    g.new_dataset::<i32>()
        .shape((3,))
        .create("inner")
        .unwrap()
        .write(&[1i32, 2, 3])
        .unwrap();
    file.link_hard("/g", "/alias").unwrap();
    file.new_dataset::<f64>()
        .shape((2,))
        .create("keep")
        .unwrap()
        .write(&[9.0f64, 8.0])
        .unwrap();
    drop(g);
    file.close().unwrap();
}

/// Editing a group with more than one hard link is refused rather than
/// silently diverging its aliases (issue #327).
///
/// A commit rebuilds a dirty group's object header at a fresh address and
/// patches the one link it resolved the group through. Every other link was
/// left naming the old header, which the same commit freed — so `/alias` showed
#[test]
fn editing_a_hard_linked_group_preserves_both_links() {
    let fixture = EditFixture::write_with("c_hardlink_group.h5", write_hard_linked_group);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("g/extra", |b| {
                b.with_data::<i32>(&[9]);
            })
            .unwrap();
    });

    let c = fixture.reopen_native();
    for name in ["g", "alias"] {
        let mut members = c.group(name).unwrap().member_names().unwrap();
        members.sort();
        assert_eq!(
            members,
            vec!["extra".to_owned(), "inner".to_owned()],
            "{name} must observe the added dataset"
        );
        assert_eq!(
            c.dataset(&format!("{name}/extra"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [9]
        );
    }
}

#[test]
fn editing_below_a_hard_linked_group_preserves_both_links() {
    let fixture = EditFixture::write_with("c_hardlink_group_deep.h5", |path| {
        let file = file::libhdf5_create_v18(path);
        let g = file.create_group("g").unwrap();
        g.create_group("child").unwrap();
        file.link_hard("/g", "/alias").unwrap();
        drop(g);
        file.close().unwrap();
    });

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("g/child/deep", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
    });

    let c = fixture.reopen_native();
    for name in ["g", "alias"] {
        assert_eq!(
            c.dataset(&format!("{name}/child/deep"))
                .unwrap()
                .read_raw::<i32>()
                .unwrap(),
            [1]
        );
    }
}

/// The rule is about *hard* links, and about groups that actually have more
/// than one. Everything else still edits.
#[test]
fn the_hard_link_rule_does_not_refuse_an_ordinary_group() {
    let fixture = EditFixture::write_with("c_hardlink_group_ok.h5", |path| {
        let file = file::libhdf5_create_v18(path);
        let g = file.create_group("g").unwrap();
        g.create_group("child").unwrap();
        // A *soft* link is not a hard link: it resolves by path, so it still
        // finds the group after the rebuild and nothing is stranded.
        file.link_soft("/g", "/pointer").unwrap();
        file.close().unwrap();
    });

    fixture.edit(|session| {
        // The root group is rebuilt by every commit and referenced from the superblock
        // directly, so it must never be caught by this rule.
        session
            .root()
            .create_dataset("at_root", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("g/child/deep", |b| {
                b.with_data::<i32>(&[2]);
            })
            .unwrap();
    });

    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("at_root").unwrap().read_raw::<i32>().unwrap(),
        [1]
    );
    assert_eq!(
        c.dataset("g/child/deep")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [2]
    );
    assert_eq!(
        c.dataset("pointer/child/deep")
            .unwrap()
            .read_raw::<i32>()
            .unwrap(),
        [2],
        "the soft link still resolves to the rebuilt group"
    );
}

/// A hard-linked *dataset* under a hard-linked group, deleted rather than
/// edited: deletion does not relocate a header, so it is unaffected.
#[test]
fn deleting_a_link_to_a_hard_linked_group_still_works() {
    let fixture = EditFixture::write_with("c_hardlink_group_delete.h5", write_hard_linked_group);

    fixture.edit(|session| {
        session.root().delete("alias").unwrap();
    });

    let c = fixture.reopen_native();
    absence::assert_libhdf5_absent(&c.group("alias").unwrap_err(), "alias");
    assert_eq!(
        c.group("g").unwrap().member_names().unwrap(),
        vec!["inner".to_owned()],
        "the object survives its other link"
    );
}

#[test]
fn editing_a_group_succeeds_alongside_an_untouched_corrupt_sibling_header() {
    let fixture = EditFixture::write_with("c_hardlink_group_damaged.h5", |path| {
        let file = file::libhdf5_create_v18(path);
        let g = file.create_group("g").unwrap();
        g.new_dataset::<i32>()
            .shape((3,))
            .create("inner")
            .unwrap()
            .write(&[1i32, 2, 3])
            .unwrap();
        file.new_dataset::<i32>()
            .shape((1,))
            .create("damaged")
            .unwrap()
            .write(&[1i32])
            .unwrap();
        file.close().unwrap();
    });

    let mut bytes = fixture.bytes();
    let last = (0..bytes.len() - 4)
        .rfind(|&i| &bytes[i..i + 4] == b"OHDR")
        .expect("the fixture must carry version 2 object headers");
    bytes[last + 4] = 9;
    std::fs::write(fixture.path(), &bytes).unwrap();

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("g/extra", |b| {
                b.with_data::<i32>(&[9]);
            })
            .unwrap();
    });

    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("g/inner").unwrap().read_raw::<i32>().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(
        c.dataset("g/extra").unwrap().read_raw::<i32>().unwrap(),
        [9]
    );
}

/// A dataset the reference library created and never wrote is copied as the
/// storage it has — none — rather than refused (issue #336).
///
/// libhdf5 does not allocate a contiguous dataset's data until something
/// is written to it, so one created and never written stores no data block at
/// all and its layout message carries the undefined address. Reading it answers
/// the fill value for every element (#284), which is exactly what makes a copy
/// that reproduced what it *read* look correct: a destination storing a grid of
/// fill values reads identically to one storing nothing. So the copy is checked
/// for what it **stores** — no data address, and a file too small to hold the
/// elements — as well as for what it reads. `repack` learned the same lesson in
/// #293.
///
/// The fill value is deliberately not zero: a copy that lost it would still read
/// as a plausible run of zeros.
#[test]
fn a_never_written_dataset_is_copied_as_the_storage_it_never_had() {
    const N: usize = 100_000;
    const FILL: i32 = -12_345;

    let fixture = EditFixture::write_with("never_written_copy.h5", |path| {
        // The copy path needs a version 2 object header, so the format is named
        // rather than left to the linked library's default (which has moved).
        let file = file::libhdf5_create_v110(path);
        let ds = file
            .new_dataset::<i32>()
            .shape((N,))
            .fill_value(FILL)
            .create("d")
            .unwrap();
        ds.new_attr::<i32>()
            .shape(())
            .create("tag")
            .unwrap()
            .write_scalar(&99i32)
            .unwrap();
        // A group holding another one, to copy the same shape recursively.
        let g = file.create_group("g").unwrap();
        g.new_dataset::<f64>()
            .shape((4, 5))
            .create("inner")
            .unwrap();
        file.close().unwrap();
    });
    // The source stores no data block: this is the shape under test, not an
    // assumption about it.
    {
        let before = fixture.reopen();
        assert!(
            matches!(
                before.dataset("d").unwrap().layout().unwrap(),
                Layout::Contiguous {
                    storage: hdf5_pure::ContiguousStorage::Unallocated,
                    ..
                }
            ),
            "the fixture is meant to be a never-written dataset"
        );
    }

    fixture.edit(|session| {
        session.copy("d", "d_copy").unwrap();
        session.copy("g", "g_copy").unwrap();
    });

    let f = fixture.reopen();
    for name in ["d_copy", "g_copy/inner"] {
        let ds = f.dataset(name).unwrap();
        assert!(
            matches!(
                ds.layout().unwrap(),
                Layout::Contiguous {
                    storage: hdf5_pure::ContiguousStorage::Unallocated,
                    ..
                }
            ),
            "{name}: the copy materialized storage the source never had: {:?}",
            ds.layout().unwrap()
        );
    }
    let copied = f.dataset("d_copy").unwrap();
    assert_eq!(copied.read::<i32>().unwrap(), vec![FILL; N], "values match");
    assert_eq!(
        copied.fill_value::<i32>().unwrap(),
        Some(FILL),
        "the fill value carried across"
    );
    assert_eq!(copied.shape().unwrap(), vec![N as u64], "shape carried");
    assert_eq!(
        copied.attrs().unwrap().get("tag"),
        Some(&AttrValue::I32(99)),
        "the attribute carried across"
    );
    assert_eq!(
        f.dataset("g_copy/inner").unwrap().read::<f64>().unwrap(),
        vec![0.0; 20],
        "the group's never-written child copied too"
    );
    drop(f);

    // The elements are absent rather than merely small: the whole file is
    // smaller than the run of bytes one copy of them would occupy. Stated as a
    // rule against the dataset's own size so it holds whatever the surrounding
    // metadata costs.
    let materialized = (N * size_of::<i32>()) as u64;
    let len = fixture.file_size();
    assert!(
        len < materialized,
        "the file ({len} B) carries the {materialized} B of elements neither the \
         source nor its copy ever stored"
    );

    // The reference library reads its own convention back out of the copy.
    let c = fixture.reopen_native();
    assert_eq!(
        c.dataset("d_copy").unwrap().read_raw::<i32>().unwrap(),
        vec![FILL; N],
        "the C library reads the copy as its fill value"
    );
    assert_eq!(
        c.dataset("g_copy/inner")
            .unwrap()
            .read_raw::<f64>()
            .unwrap(),
        vec![0.0; 20]
    );
    c.close().unwrap();

    // The cross-file path reads the source at staging time and screens each
    // copied header for addresses that would dangle in another file, so it
    // reaches the same dataset through a different set of checks.
    let dst = EditFixture::from_builder("cross.h5", |b| {
        b.create_dataset("keep").with_data::<i32>(&[1, 2, 3]);
    });
    let source = fixture.reopen();
    dst.edit(|session| {
        session.copy_from(&source, "d", "d_copy").unwrap();
    });
    drop(source);

    let f = dst.reopen();
    let ds = f.dataset("d_copy").unwrap();
    assert!(
        matches!(
            ds.layout().unwrap(),
            Layout::Contiguous {
                storage: hdf5_pure::ContiguousStorage::Unallocated,
                ..
            }
        ),
        "the cross-file copy materialized storage the source never had: {:?}",
        ds.layout().unwrap()
    );
    assert_eq!(ds.read::<i32>().unwrap(), vec![FILL; N]);
    drop(f);
    let len = dst.file_size();
    assert!(
        len < materialized,
        "the cross-file destination ({len} B) carries the {materialized} B of \
         elements the source never stored"
    );
}

/// A never-written dataset whose *datatype* declares an object reference stores
/// no address at all, so copying it beside a delete has nothing that could point
/// into the space the delete reclaims (issues #317, #336).
///
/// The screen that enforces #317 reads a copied dataset's element bytes and
/// refuses any address landing in a vacated span. A dataset with no storage has
/// no element bytes to read, so it has to be skipped rather than screened as an
/// empty run — because when that screen cannot *map* a datatype's addresses it
/// refuses unconditionally, before reading a byte, and an empty run does not
/// save it.
///
/// Which is why all three unmappable shapes are here and not just the one this
/// crate can write. A dataset-region reference and a variable length of object
/// references are exactly the datatypes that refusal names, and an
/// object-reference dataset — the only one with mappable addresses — passes for
/// a reason that tells you nothing about the other two. Before #336 the whole
/// combination was unreachable: the copy was refused before any screen ran.
#[test]
fn a_never_written_reference_dataset_copies_beside_a_delete() {
    use libhdf5::types::{Reference, TypeDescriptor};

    for (label, desc) in [
        ("object", TypeDescriptor::Reference(Reference::Object)),
        ("region", TypeDescriptor::Reference(Reference::Region)),
        (
            "vlen-of-object",
            TypeDescriptor::VarLenArray(Box::new(TypeDescriptor::Reference(Reference::Object))),
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("never_written_refs.h5");
        {
            // As above: the copy path needs a version 2 object header.
            let file = file::libhdf5_create_v110(&path);
            file.new_dataset_builder()
                .empty_as(&desc)
                .shape((4,))
                .create("refs")
                .unwrap();
            file.new_dataset::<i32>()
                .shape((3,))
                .create("doomed")
                .unwrap()
                .write(&[1i32, 2, 3])
                .unwrap();
            file.close().unwrap();
        }

        let session = File::open_rw(&path).unwrap();
        session.copy("refs", "refs_copy").unwrap();
        session.root().delete("doomed").unwrap();
        session
            .commit()
            .unwrap_or_else(|e| panic!("{label}: a dataset storing no reference was refused: {e}"));
        drop(session);

        let f = File::open(&path).unwrap();
        let ds = f.dataset("refs_copy").unwrap();
        assert!(
            matches!(
                ds.layout().unwrap(),
                Layout::Contiguous {
                    storage: hdf5_pure::ContiguousStorage::Unallocated,
                    ..
                }
            ),
            "{label}: the copy materialized storage the source never had: {:?}",
            ds.layout().unwrap()
        );
        assertion::path_not_found(f.dataset("doomed").unwrap_err(), "doomed");
    }
}

#[test]
fn appending_into_a_staged_contiguous_dataset_stays_c_readable() {
    // `Dataset::append_staged` on a dataset staged in the *same* session folds
    // the elements into the pending creation, growing its raw bytes and its
    // leading dimension together. That pairing is reachable no other way — a
    // builder is handed its whole shape at once — and what it produces is an
    // ordinary fixed-shape contiguous dataset, so the reference library is what
    // proves the two halves agree (issue #392).
    let fixture = EditFixture::from_builder("staged_append.h5", |b| {
        b.create_dataset("keep").with_data::<i32>(&[1]);
    });

    fixture.edit(|session| {
        let mut col = session
            .root()
            .create_dataset("col", |b| {
                b.with_data::<f64>(&[1.0, 2.0]);
            })
            .unwrap();
        col.append_staged(|a| {
            a.append::<f64>(&[3.0, 4.0, 5.0]);
        })
        .unwrap();
        assert_eq!(col.shape().unwrap(), vec![5]);
    });

    let f = fixture.reopen();
    assert_eq!(
        f.dataset("col").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0]
    );

    let c = fixture.reopen_native();
    let ds = c.dataset("col").unwrap();
    assert_eq!(ds.shape(), vec![5], "the C library reads the grown shape");
    assert_eq!(
        ds.read_raw::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        "and every element the fold appended"
    );
}

#[rstest]
#[case::fixed(Some(8), ChunkIndex::FixedArray)]
#[case::finite_maximum(Some(16), ChunkIndex::FixedArray)]
#[case::unlimited(None, ChunkIndex::ExtensibleArray)]
fn copied_chunked_geometry_preserves_stored_bytes_and_maximum_dimensions(
    #[case] maximum: Option<usize>,
    #[case] expected_index: ChunkIndex,
) {
    let values: Vec<i32> = (0..64).collect();
    let fixture = EditFixture::write_with("chunked_geometry.h5", |path| {
        let file = file::libhdf5_create_v110(path);
        file.new_dataset_builder()
            .empty_as(ByteOrder::LittleEndian.i32_datatype())
            .shape([libhdf5::Extent::new(8, maximum), libhdf5::Extent::fixed(8)])
            .chunk([2, 4])
            .shuffle()
            .deflate(6)
            .create("d")
            .unwrap()
            .write_raw(&values)
            .unwrap();
        file.close().unwrap();
    });
    fixture.edit(|file| {
        file.copy("d", "copy").unwrap();
    });
    {
        let file = fixture.reopen_native();
        let source = file.dataset("d").unwrap();
        let copy = file.dataset("copy").unwrap();
        assert_eq!(copy.shape(), [8, 8]);
        assert_eq!(copy.chunk(), Some(vec![2, 4]));
        assert_eq!(copy.space().unwrap().maxdims(), [maximum, Some(8)]);
        assert_eq!(copy.read_raw::<i32>().unwrap(), values);
        let image = fixture.bytes();
        assert_eq!(source.num_chunks(), Some(8));
        assert_eq!(copy.num_chunks(), Some(8));
        for index in 0..8 {
            let source = source.chunk_info(index).unwrap();
            let copy = copy.chunk_info(index).unwrap();
            assert_eq!(copy.offset, source.offset);
            assert_eq!(copy.size, source.size);
            assert_eq!(copy.filter_mask, source.filter_mask);
            let source_start = usize::try_from(source.addr).unwrap();
            let copy_start = usize::try_from(copy.addr).unwrap();
            let size = usize::try_from(source.size).unwrap();
            assert_eq!(
                image[copy_start..copy_start + size],
                image[source_start..source_start + size],
            );
        }
    }
    {
        let file = fixture.reopen();
        assert_eq!(
            file.dataset("copy").unwrap().chunk_index().unwrap(),
            Some(expected_index)
        );
    }
    let updated: Vec<i32> = values.iter().map(|value| value * 7919).collect();
    fixture.edit(|file| {
        file.dataset("d")
            .unwrap()
            .write_staged(|dataset| {
                dataset.with_data::<i32>(&updated).with_shape(&[8, 8]);
            })
            .unwrap();
    });
    let file = fixture.reopen_native();
    let source = file.dataset("d").unwrap();
    let copy = file.dataset("copy").unwrap();
    assert_eq!(source.read_raw::<i32>().unwrap(), updated);
    assert_eq!(copy.read_raw::<i32>().unwrap(), values);
    assert_eq!(source.chunk(), Some(vec![2, 4]));
    assert_eq!(source.space().unwrap().maxdims(), [maximum, Some(8)]);
}

#[rstest]
#[case::self_linked(RepeatedObjectGraph::SelfLinked)]
#[case::ancestor_cycle(RepeatedObjectGraph::AncestorCycle)]
#[case::shared_subgroup(RepeatedObjectGraph::SharedSubgroup)]
#[case::shared_dataset(RepeatedObjectGraph::SharedDataset)]
fn copy_rejects_a_source_that_reaches_an_object_twice_at_commit(
    #[case] graph: RepeatedObjectGraph,
) {
    let fixture = EditFixture::write_with("graph.h5", |path| graph.write(path));
    let before = fixture.bytes();
    {
        let session = fixture.open_rw();
        session.copy("g", "g_copy").unwrap();
        let err = session.commit().unwrap_err();
        assertion::edit_unsupported(&err, REPEATED_OBJECT);
    }
    assert_eq!(fixture.bytes(), before);
}

#[rstest]
#[case::self_linked(RepeatedObjectGraph::SelfLinked)]
#[case::ancestor_cycle(RepeatedObjectGraph::AncestorCycle)]
#[case::shared_subgroup(RepeatedObjectGraph::SharedSubgroup)]
#[case::shared_dataset(RepeatedObjectGraph::SharedDataset)]
fn copy_from_rejects_a_source_that_reaches_an_object_twice_before_staging(
    #[case] graph: RepeatedObjectGraph,
) {
    let src = EditFixture::write_with("graph.h5", |path| graph.write(path));
    let dst = EditFixture::write_with("destination.h5", |path| {
        file::libhdf5_create_v110(path).close().unwrap();
    });
    let before = dst.bytes();
    let source = src.reopen();
    dst.edit(|session| {
        let err = session.copy_from(&source, "g", "g").unwrap_err();
        assertion::edit_unsupported(&err, REPEATED_OBJECT);
        assert!(!session.has_staged_edits());
    });
    drop(source);
    assert_eq!(dst.bytes(), before);
}

#[rstest]
fn a_copied_tree_is_read_by_the_c_library(
    #[values(TreeGraph::AliasOutsideSource, TreeGraph::DeepChain, TreeGraph::Wide)]
    graph: TreeGraph,
    #[values(CopyCall::Copy, CopyCall::CopyFrom)] call: CopyCall,
) {
    let src = EditFixture::write_with("graph.h5", |path| graph.write(path));
    let target = match call {
        CopyCall::Copy => {
            src.edit(|session| {
                session.copy("g", "g_copy").unwrap();
            });
            src
        }
        CopyCall::CopyFrom => {
            let dst = EditFixture::write_with("destination.h5", |path| {
                file::libhdf5_create_v110(path).close().unwrap();
            });
            let source = src.reopen();
            dst.edit(|session| {
                session.copy_from(&source, "g", "g_copy").unwrap();
            });
            drop(source);
            dst
        }
    };
    let c = target.reopen_native();
    graph.assert_read_by_c_library(&c.group("g_copy").unwrap());
}

#[derive(Clone, Copy, Debug)]
enum CopyCall {
    Copy,
    CopyFrom,
}

const REPEATED_OBJECT: &str = "a copy source reaches one object through more than one hard link (an \
     alias or a cycle), which a copy cannot reproduce yet";
