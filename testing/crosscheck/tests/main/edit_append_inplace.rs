#![cfg(feature = "__libhdf5-1.10")]
//! Reference-C-library interop for issue #146: the unified append + edit session.
//!
//! Covers the fast, immediate `Dataset::append` and the staged
//! `set_dataset_attr` / `remove_dataset_attr` against files the C library *wrote*,
//! reading the result back with both the C library and this crate. The
//! make-or-break case is `set_dataset_attr` / `set_group_attr` on a C-written
//! object carrying an *undefined-address* Attribute Info message (which nearly
//! every real-world object has, for attribute creation-order metadata): the shared
//! compact-attribute walkers must accept it rather than mistake it for dense
//! storage.

use hdf5_pure::DeflateLevel;
use hdf5_pure::{AttrValue, File};
use libhdf5::Extent;
use libhdf5::plist::file_create::FileSpaceStrategy as CStrategy;
use libhdf5::types::FixedAscii;
use rstest::rstest;

use test_util_hdf5::dataset::{self, Filter, Unlimited};
use test_util_hdf5::native::absence;
use test_util_hdf5::native::file;
use test_util_hdf5::session;

use crate::test_util::c_object;

#[rstest]
#[case::flat(false)]
#[case::paged(true)]
fn libhdf5_reads_appends_across_new_array_blocks(#[case] paged: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("array_blocks.h5");
    let expected: Vec<String> = (0..340).map(|value| format!("{value:03}")).collect();
    {
        let reference = libhdf5::File::with_options()
            .with_fapl(|fapl| fapl.libver_v110())
            .with_fcpl(|fcpl| {
                fcpl.file_space_strategy(CStrategy::FreeSpaceManager {
                    paged,
                    persist: true,
                    threshold: 1,
                })
            })
            .create(&path)
            .unwrap();
        let dataset = reference
            .new_dataset::<FixedAscii<3>>()
            .chunk((1,))
            .shape((Extent::resizable(4),))
            .create("d")
            .unwrap();
        dataset
            .write(
                &expected[..4]
                    .iter()
                    .map(|value| FixedAscii::<3>::from_ascii(value.as_bytes()).unwrap())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
    }
    {
        let editable = session::open_rw(&path).unwrap();
        {
            let mut dataset = editable.dataset("d").unwrap();
            dataset
                .append_raw(expected[4..180].concat().as_bytes())
                .unwrap();
        }
        editable.close().unwrap();
    }
    {
        let editable = session::open_rw(&path).unwrap();
        {
            let mut dataset = editable.dataset("d").unwrap();
            dataset
                .append_raw(expected[180..].concat().as_bytes())
                .unwrap();
        }
        editable.close().unwrap();
    }
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read_string()
            .unwrap(),
        expected
    );
    assert_eq!(
        dataset::read_libhdf5::<FixedAscii<3>>(&path, "d")
            .into_iter()
            .map(|value| value.as_str().to_owned())
            .collect::<Vec<_>>(),
        expected,
    );
}

// ---- in-place append against C-written files --------------------------------

#[test]
#[cfg(target_endian = "little")]
fn append_inplace_to_c_dataset_both_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).libhdf5_create(&path);

    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d").unwrap().append(&[8, 9, 10, 11, 12]).unwrap(); // any length (unfiltered)
    }

    let expected: Vec<i32> = (0..13).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

/// A filtered dataset this crate leaves on a partial trailing chunk, then grows
/// again (issue #393). The re-encoded chunk is zero-padded to the full chunk
/// size before the pipeline runs and the dataspace dimension is what bounds the
/// live elements, so a reader that took the chunk size for the live length would
/// read the padding back as data — which is what the C library is here to rule
/// out.
#[test]
#[cfg(target_endian = "little")]
fn append_inplace_grows_a_filtered_partial_tail_both_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("filtered_tail.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Four)])
        .libhdf5_create(&path);

    {
        let s = session::open_rw(&path).unwrap();
        let mut ds = s.dataset("d").unwrap();
        ds.append(&[8, 9]).unwrap(); // leaves a partial trailing chunk
        ds.append(&[10, 11]).unwrap(); // grows it
        ds.append(&[12, 13, 14]).unwrap(); // grows it again, crossing a boundary
    }

    let expected: Vec<i32> = (0..15).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

/// The same growth onto a partial trailing chunk the **C library itself** wrote,
/// whose stored chunk may carry a non-zero filter mask. This crate decodes it
/// with that mask and re-encodes with none, which is what an aligned filtered
/// append has always done.
#[test]
#[cfg(target_endian = "little")]
fn append_inplace_grows_a_c_written_filtered_partial_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_filtered_tail.h5");
    Unlimited::new("d", &(0..10).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Four)])
        .libhdf5_create(&path); // 10 % 4 != 0

    {
        let s = session::open_rw(&path).unwrap();
        let mut ds = s.dataset("d").unwrap();
        ds.append(&[10, 11]).unwrap(); // completes the C-written partial chunk
        ds.append(&[12]).unwrap(); // opens a new one
        ds.append(&(13..20).collect::<Vec<_>>()).unwrap(); // grows across chunks
    }

    let expected: Vec<i32> = (0..20).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "d"), expected);
}

#[test]
#[cfg(target_endian = "little")]
fn hard_link_aliasing_append_inplace_stays_coherent() {
    // Two hard links to one dataset: appending in place via either path must stay
    // coherent, because the geometry cache is keyed by object-header address, not
    // by path (both links share the one header).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("alias.h5");
    Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4).libhdf5_create(&path);
    {
        let file = libhdf5::File::open_rw(&path).unwrap();
        file.link_hard("d", "alias").unwrap();
        file.close().unwrap();
    }

    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d").unwrap().append(&[4, 5]).unwrap(); // via "d"    -> 0..6
        s.dataset("alias").unwrap().append(&[6, 7]).unwrap(); // via alias -> 0..8
        s.dataset("d").unwrap().append(&[8]).unwrap(); // via "d"    -> 0..9
    }

    let expected: Vec<i32> = (0..9).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "alias"), expected); // same object, both names
}

// ---- dataset attributes on C-written objects (undefined-AttributeInfo) -------

#[test]
fn c_dataset_with_attribute_info_accepts_set_dataset_attr() {
    // A C-written dataset carrying attributes has an *undefined-address* Attribute
    // Info message (creation-order metadata, not dense storage). `set_dataset_attr`
    // must accept it, preserve the existing attribute, and add the new one — read
    // back by both libraries.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_ds_attr.h5");
    {
        let file = file::libhdf5_create_v110(&path);
        let ds = file.new_dataset::<i32>().shape((4,)).create("d").unwrap();
        ds.write(&[1i32, 2, 3, 4]).unwrap();
        let a = ds.new_attr::<i64>().shape(()).create("orig").unwrap();
        a.write_scalar(&7i64).unwrap();
        drop(a);
        drop(ds);
        file.close().unwrap();
    }

    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .set_attr("added", AttrValue::I64(3))
            .unwrap();
        s.commit().unwrap(); // must NOT be refused as "dense attribute storage"
    }

    // Reference C library sees the data and both attributes.
    let c = libhdf5::File::open(&path).unwrap();
    let d = c.dataset("d").unwrap();
    assert_eq!(d.read_raw::<i32>().unwrap(), vec![1, 2, 3, 4]);
    let orig: i64 = d.attr("orig").unwrap().read_scalar().unwrap();
    let added: i64 = d.attr("added").unwrap().read_scalar().unwrap();
    assert_eq!((orig, added), (7, 3));
    drop(d);
    c.close().unwrap();

    // Pure reader agrees.
    let f = File::open(&path).unwrap();
    let attrs = test_util_hdf5::attr::attrs_map(f.dataset("d").unwrap().attrs().unwrap());
    assert_eq!(attrs.get("orig"), Some(&AttrValue::I64(7)));
    assert_eq!(attrs.get("added"), Some(&AttrValue::I64(3)));
}

#[test]
fn c_group_with_attribute_info_accepts_set_group_attr() {
    // Regression for the shared-walker fix on the *group* path: a C-written group
    // carrying an attribute also has an undefined-address Attribute Info message,
    // and `set_group_attr` (which pre-dates this fix) must no longer spuriously
    // refuse it.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_grp_attr.h5");
    {
        let file = file::libhdf5_create_v110(&path);
        let g = file.create_group("grp").unwrap();
        let a = g.new_attr::<i64>().shape(()).create("orig").unwrap();
        a.write_scalar(&11i64).unwrap();
        // A dataset so the file has content besides the group.
        file.new_dataset::<i32>()
            .shape((2,))
            .create("d")
            .unwrap()
            .write(&[5i32, 6])
            .unwrap();
        file.close().unwrap();
    }

    {
        let s = session::open_rw(&path).unwrap();
        s.group("grp")
            .unwrap()
            .set_attr("added", AttrValue::I64(22))
            .unwrap();
        s.commit().unwrap();
    }

    let c = libhdf5::File::open(&path).unwrap();
    let g = c.group("grp").unwrap();
    let orig: i64 = g.attr("orig").unwrap().read_scalar().unwrap();
    let added: i64 = g.attr("added").unwrap().read_scalar().unwrap();
    assert_eq!((orig, added), (11, 22));
}

#[test]
#[cfg(target_endian = "little")]
fn set_dataset_attr_on_chunked_dataset_c_reads() {
    // An attribute edit on a *chunked* (Extensible-Array) dataset relocates the
    // header while preserving the data-layout message verbatim, so the chunk data
    // and index stay in place. Both libraries must read the grown-attribute dataset
    // and its data correctly, and a subsequent in-place append must still work
    // (the header address changed, so the geometry cache re-locates).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_chunked_attr.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).libhdf5_create(&path);

    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .set_attr("checked", AttrValue::I64(1))
            .unwrap();
        s.commit().unwrap();
        s.dataset("d").unwrap().append(&[8, 9, 10, 11]).unwrap(); // re-locates, then grows
    }

    let expected: Vec<i32> = (0..12).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    let c = libhdf5::File::open(&path).unwrap();
    assert_eq!(c.dataset("d").unwrap().read_raw::<i32>().unwrap(), expected);
    let checked: i64 = c
        .dataset("d")
        .unwrap()
        .attr("checked")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(checked, 1);
}

#[test]
fn set_dataset_attr_multi_hard_link_updates_shared_object_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c_ds_multilink.h5");
    Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4).libhdf5_create(&path);
    let addr_before = {
        let file = libhdf5::File::open_rw(&path).unwrap();
        file.link_hard("d", "alias").unwrap();
        let addr = c_object::header_address(&file, "d");
        assert_eq!(c_object::header_address(&file, "alias"), addr);
        file.close().unwrap();
        addr
    };

    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .set_attr("x", AttrValue::I64(1))
            .unwrap();
        s.commit().unwrap();
        assert_eq!(
            s.dataset("alias")
                .unwrap()
                .attr("x")
                .unwrap()
                .unwrap()
                .value()
                .unwrap(),
            AttrValue::I64(1)
        );
    }

    let c = libhdf5::File::open(&path).unwrap();
    assert_eq!(c_object::header_address(&c, "d"), addr_before);
    assert_eq!(c_object::header_address(&c, "alias"), addr_before);
    assert_eq!(
        c.dataset("d").unwrap().read_raw::<i32>().unwrap(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        c.dataset("d")
            .unwrap()
            .attr("x")
            .unwrap()
            .read_scalar::<i64>()
            .unwrap(),
        1
    );
    assert_eq!(
        c.dataset("alias")
            .unwrap()
            .attr("x")
            .unwrap()
            .read_scalar::<i64>()
            .unwrap(),
        1
    );
    c.close().unwrap();
}

// ---- combined mixed edits ---------------------------------------------------

#[test]
#[cfg(target_endian = "little")]
fn combined_mixed_edits_c_readable() {
    // One long-lived session mixes an immediate in-place append, a staged group
    // creation, a staged dataset-attribute edit, and a staged recursive delete —
    // then more in-place appends after the commit. libhdf5 reads
    // every result correctly.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("combined.h5");
    {
        let file = file::libhdf5_create_v110(&path);
        file.new_dataset::<i32>()
            .chunk((4,))
            .shape((Extent::resizable(4),))
            .create("log")
            .unwrap()
            .write(&[0i32, 1, 2, 3])
            .unwrap();
        file.new_dataset::<i32>()
            .shape((3,))
            .create("keep")
            .unwrap()
            .write(&[7i32, 8, 9])
            .unwrap();
        let g = file.create_group("old").unwrap();
        g.new_dataset::<i32>()
            .shape((2,))
            .create("inner")
            .unwrap()
            .write(&[1i32, 2])
            .unwrap();
        file.close().unwrap();
    }

    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("log").unwrap().append(&[4, 5, 6, 7]).unwrap(); // immediate -> 0..8
        s.root().create_group("run").unwrap(); // staged
        s.dataset("keep")
            .unwrap()
            .set_attr("checked", AttrValue::I64(1))
            .unwrap(); // staged
        s.root().delete("old").unwrap(); // staged recursive delete
        s.commit().unwrap();
        s.dataset("log").unwrap().append(&[8, 9]).unwrap(); // immediate -> 0..10
    }

    // Reference C library.
    let c = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        c.dataset("log").unwrap().read_raw::<i32>().unwrap(),
        (0..10).collect::<Vec<_>>()
    );
    assert_eq!(
        c.dataset("keep").unwrap().read_raw::<i32>().unwrap(),
        vec![7, 8, 9]
    );
    let checked: i64 = c
        .dataset("keep")
        .unwrap()
        .attr("checked")
        .unwrap()
        .read_scalar()
        .unwrap();
    assert_eq!(checked, 1);
    let run = c.group("run").unwrap();
    assert!(run.member_names().unwrap().is_empty());
    assert!(run.attr_names().unwrap().is_empty());
    drop(run);
    absence::assert_libhdf5_absent(&c.group("old").unwrap_err(), "old");
    c.close().unwrap();

    // Pure reader agrees on the grown dataset.
    assert_eq!(
        dataset::read_pure::<i32>(&path, "log"),
        (0..10).collect::<Vec<_>>()
    );
}

/// The shape that used to wedge a `BufferedAppender`: a *filtered* dataset
/// sitting on a partial trailing chunk with a second hard link (issue #316).
///
/// The appender used to realign such a dataset with an internal
/// `append_staged` + `commit`, and a commit relocates the object header, which
/// the append preflight refuses for a dataset with more than one hard link — so
/// the appender could never write and the session could never be sealed. Since
/// issue #393 the trailing chunk is re-encoded in place instead, which moves no
/// header, so both links keep naming the grown dataset.
#[test]
fn a_filtered_partial_tail_with_two_hard_links_appends_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("aliased_tail.h5");
    {
        let mut b = hdf5_pure::FileBuilder::new();
        Unlimited::new("d", &(0..10).collect::<Vec<i32>>(), 8)
            .filters(&[Filter::Deflate(DeflateLevel::One)])
            .add_to(&mut b);
        b.write(&path).unwrap();
    }
    {
        let file = libhdf5::File::open_rw(&path).unwrap();
        file.link_hard("d", "alias").unwrap();
        file.close().unwrap();
    }

    let session = session::open_rw(&path).unwrap();
    {
        let mut ds = session.dataset("d").unwrap();
        let mut app = ds.buffered_appender().unwrap();
        app.append(&(10..30i32).collect::<Vec<_>>()).unwrap();
        app.finish().unwrap();
    }
    session.close().unwrap();

    let expected: Vec<i32> = (0..30).collect();
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);
    assert_eq!(dataset::read_pure::<i32>(&path, "alias"), expected);
    assert_eq!(dataset::read_libhdf5::<i32>(&path, "alias"), expected);
}

/// An immediate append that draws its chunks from freed space (issue #349)
/// produces a file libhdf5 reads in full - the appended
/// dataset, and the neighbours whose bytes the reuse must not have reached.
///
/// The free-space assertion is what stops this from passing vacuously: a C read
/// succeeds just as well if the append quietly extended end-of-file instead, so
/// the session is asked to confirm it spent the hole first.
#[test]
#[cfg(target_endian = "little")]
fn an_append_into_freed_space_stays_c_readable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reuse.h5");
    let payload: Vec<i32> = (4..8196).collect();
    {
        let file = file::libhdf5_create_v110(&path);
        file.new_dataset::<i32>()
            .chunk((1024,))
            .shape((Extent::resizable(4),))
            .create("log")
            .unwrap()
            .write(&[0i32, 1, 2, 3])
            .unwrap();
        // Vacated below. Sized so its hole dominates what the append allocates,
        // not so it swallows it whole: the appended chunks total more than this
        // (a partial leading chunk is rewritten too) and the extensible-array
        // blocks are on top, so some of the append still reaches end-of-file.
        file.new_dataset::<i32>()
            .shape((payload.len(),))
            .create("scratch")
            .unwrap()
            .write(&vec![5i32; payload.len()])
            .unwrap();
        // Live, and after the hole, so the delete cannot simply truncate.
        file.new_dataset::<i32>()
            .shape((3,))
            .create("ceiling")
            .unwrap()
            .write(&[7i32, 8, 9])
            .unwrap();
        file.close().unwrap();
    }

    {
        let s = File::open_rw(&path).unwrap();
        s.root().delete("scratch").unwrap();
        s.commit().unwrap();
        let before = s.reusable_space_stats().unwrap().reusable_free_bytes();
        s.dataset("log").unwrap().append(&payload).unwrap();
        let after = s.reusable_space_stats().unwrap().reusable_free_bytes();
        // Most of the hole, rather than a byte count that happens to match the
        // payload: the point is that the append drew on the free list at all,
        // and an exact figure would be a coincidence of this fixture's sizes.
        assert!(
            after < before / 2,
            "the append should have spent the hole on its chunks \
             ({before} -> {after} reusable)"
        );
        s.close().unwrap();
    }

    let c = libhdf5::File::open(&path).unwrap();
    assert_eq!(
        c.dataset("log").unwrap().read_raw::<i32>().unwrap(),
        (0..8196).collect::<Vec<_>>()
    );
    assert_eq!(
        c.dataset("ceiling").unwrap().read_raw::<i32>().unwrap(),
        vec![7, 8, 9]
    );
    absence::assert_libhdf5_absent(&c.dataset("scratch").unwrap_err(), "scratch");
    c.close().unwrap();

    assert_eq!(
        dataset::read_pure::<i32>(&path, "log"),
        (0..8196).collect::<Vec<_>>()
    );
}
