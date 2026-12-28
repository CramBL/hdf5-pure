use core::num::NonZeroU32;

use hdf5_pure::AttrValue;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::MaxExtent;
use hdf5_pure::NumericKind;
use hdf5_pure::Object;
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::global_heap::{self, Fixture, Form};
use test_util_hdf5::session::{self, EditFixture};

use super::support;

// ---- `write_dataset`: in-place value overwrite (issue #79) ----

#[test]
fn write_dataset_same_size_overwrites_in_place() {
    let fixture = EditFixture::write_with("hdf5_pure_write_same_size.h5", support::write_starter); // "original" = [1.0, 2.0, 3.0, 4.0] (contiguous f64)
    let size_before = fixture.file_size();

    fixture.edit(|session| {
        session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[9.0, 8.0, 7.0, 6.0]);
            })
            .unwrap();
    });

    // Same-length overwrite reuses the existing block: the file does not grow.
    let size_after = fixture.file_size();
    assert_eq!(
        size_after, size_before,
        "same-size write should not grow file"
    );

    let file = fixture.reopen();
    let ds = file.dataset("original").unwrap();
    assert_eq!(
        ds.datatype().unwrap().numeric_kind(),
        Some(NumericKind::F64)
    );
    assert_eq!(ds.read::<f64>().unwrap(), vec![9.0, 8.0, 7.0, 6.0]);
}

#[test]
fn write_dataset_resize_keeping_shape_is_a_reshape_and_refused() {
    // For a fixed-size datatype the byte length is shape * element size, so a
    // different-length replacement necessarily changes the shape, which is a
    // reshape, not a value overwrite, and is rejected. (The genuine relocation
    // path (overwriting a never-written, undefined-address dataset) is exercised
    // in the crosscheck against the C library, which can create one.)
    let fixture =
        EditFixture::write_with("hdf5_pure_write_resize_refused.h5", support::write_starter); // "original" = 4 f64
    let before = fixture.bytes();
    {
        let session = fixture.open_rw();
        session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[42.0]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "dataset overwrite shape does not match the on-disk dataset (overwrite, not reshape)",
        );
    }
    assert_eq!(fixture.bytes(), before, "file modified on refusal");
}

#[test]
fn write_dataset_in_a_nested_group() {
    let fixture = EditFixture::from_builder("hdf5_pure_write_nested.h5", |b| {
        let mut g = b.create_group("grp");
        g.create_dataset("inner").with_data::<i32>(&[1, 2, 3]);
        b.add_group(g.finish());
    });
    fixture.edit(|session| {
        // Same size (in place) for the nested dataset.
        session
            .dataset("grp/inner")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[10, 20, 30]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("grp/inner").unwrap().read::<i32>().unwrap(),
        vec![10, 20, 30]
    );
}

#[test]
fn write_dataset_rejects_datatype_mismatch() {
    let fixture =
        EditFixture::write_with("hdf5_pure_write_type_mismatch.h5", support::write_starter); // f64
    let before = fixture.bytes();
    {
        let session = fixture.open_rw();
        // i32 data for an f64 dataset: a retype, rejected.
        session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[1, 2, 3, 4]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "dataset overwrite datatype does not match the on-disk dataset (overwrite, not retype)",
        );
    }
    assert_eq!(fixture.bytes(), before, "file modified on refusal");
}

#[test]
fn write_dataset_rejects_shape_mismatch() {
    let fixture = EditFixture::from_builder("hdf5_pure_write_shape_mismatch.h5", |b| {
        // A 2-D dataset, so a 1-D replacement of the same element count is a
        // reshape (different dataspace bytes), which is rejected.
        b.create_dataset("m")
            .with_data::<i32>(&[1, 2, 3, 4, 5, 6])
            .with_shape(&[2, 3]);
    });
    let before = fixture.bytes();
    {
        let session = fixture.open_rw();
        session
            .dataset("m")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[1, 2, 3, 4, 5, 6]).with_shape(&[6]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "dataset overwrite shape does not match the on-disk dataset (overwrite, not reshape)",
        );
    }
    assert_eq!(fixture.bytes(), before, "file modified on refusal");
}

#[test]
fn write_dataset_rejects_missing_target() {
    let fixture = EditFixture::write_with("hdf5_pure_write_missing.h5", support::write_starter);
    {
        let session = fixture.open_rw();
        // The missing target is now reported when the handle is resolved, before
        // an overwrite can be staged, not at commit.
        let err = session.dataset("nope").unwrap_err();
        test_util_hdf5::assertion::path_not_found(err, "nope");
        assert!(!session.has_staged_edits());
        session.close().unwrap();
    }
}

#[test]
fn write_dataset_overwrites_unfiltered_chunked_via_new_chunks() {
    let path = temp::temp_path("hdf5_pure_write_chunked.h5");
    {
        let mut b = FileBuilder::new();
        b.create_dataset("c")
            .with_data::<i32>(&[1, 2, 3, 4, 5, 6, 7, 8])
            .with_shape(&[8])
            .with_chunks(&[4]);
        b.write(&path).unwrap();
    }
    let chunks_before: Vec<_> = {
        let f = File::open(&path).unwrap();
        f.dataset("c")
            .unwrap()
            .chunks()
            .unwrap()
            .into_iter()
            .map(|chunk| chunk.address())
            .collect()
    };
    let header_before = test_util_hdf5::storage::root_object_address(
        &File::open(&path).unwrap(),
        &std::fs::read(&path).unwrap(),
        "c",
    );
    {
        let session = File::open_rw(&path).unwrap();
        session
            .dataset("c")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&[8, 7, 6, 5, 4, 3, 2, 1])
                    .with_shape(&[8]);
            })
            .unwrap();
        session.commit().unwrap();
        assert!(
            session
                .reusable_space_stats()
                .unwrap()
                .reusable_free_bytes()
                >= 8 * 4
        );
    }
    let file = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&file, &std::fs::read(&path).unwrap(), "c"),
        header_before
    );
    let c = file.dataset("c").unwrap();
    let chunks_after: Vec<_> = c
        .chunks()
        .unwrap()
        .into_iter()
        .map(|chunk| chunk.address())
        .collect();
    assert_ne!(chunks_after, chunks_before);
    assert_eq!(c.shape().unwrap(), vec![8]);
    assert_eq!(c.read::<i32>().unwrap(), vec![8, 7, 6, 5, 4, 3, 2, 1]);
    assert!(
        c.chunk_cache_stats().index_loaded(),
        "dataset must still be chunked"
    );
}

#[test]
fn write_dataset_overwrites_2d_edge_chunked_via_new_chunks() {
    let orig: Vec<i32> = (0..35).collect();
    let fixture = EditFixture::from_builder("hdf5_pure_write_2d_edge_chunked.h5", |b| {
        b.create_dataset("g")
            .with_data::<i32>(&orig)
            .with_shape(&[7, 5])
            .with_chunks(&[3, 2]);
    });
    let header_before =
        test_util_hdf5::storage::root_object_address(&fixture.reopen(), &fixture.bytes(), "g");
    let updated: Vec<i32> = orig.iter().rev().copied().collect();
    fixture.edit(|session| {
        session
            .dataset("g")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[7, 5]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&file, &fixture.bytes(), "g"),
        header_before
    );
    let g = file.dataset("g").unwrap();
    assert_eq!(g.shape().unwrap(), vec![7, 5]);
    assert_eq!(g.read::<i32>().unwrap(), updated);
}

/// An extensible (unlimited-dimension, Extensible-Array index) chunked dataset is
/// overwritten in place.
#[test]
fn write_dataset_overwrites_extensible_chunked_in_place() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_write_extensible_chunked.h5",
        support::write_starter,
    );
    let orig: Vec<f64> = (0..60).map(f64::from).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("ext", |b| {
                b.with_data::<f64>(&orig)
                    .with_shape(&[60])
                    .with_chunks(&[16])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
    });
    let updated: Vec<f64> = orig.iter().map(|v| v * 2.0).collect();
    fixture.edit(|session| {
        session
            .dataset("ext")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&updated).with_shape(&[60]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(file.dataset("ext").unwrap().read::<f64>().unwrap(), updated);
}

#[test]
fn write_dataset_overwrites_fletcher32_chunked_via_new_chunks() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_write_fletcher_chunked.h5",
        support::write_starter,
    );
    let orig: Vec<f64> = (0..128).map(f64::from).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("ck", |b| {
                b.with_data::<f64>(&orig)
                    .with_shape(&[128])
                    .with_chunks(&[64])
                    .with_fletcher32();
            })
            .unwrap();
    });
    let header_before =
        test_util_hdf5::storage::root_object_address(&fixture.reopen(), &fixture.bytes(), "ck");
    let updated: Vec<f64> = orig.iter().map(|v| v + 1000.0).collect();
    fixture.edit(|session| {
        session
            .dataset("ck")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&updated).with_shape(&[128]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&file, &fixture.bytes(), "ck"),
        header_before
    );
    let ck = file.dataset("ck").unwrap();
    assert_eq!(ck.read::<f64>().unwrap(), updated);
    assert!(ck.chunk_cache_stats().index_loaded());
}

#[test]
fn write_dataset_overwrites_deflate_chunked_equal_size_via_new_chunks() {
    let data: Vec<f64> = (0..200).map(f64::from).collect();
    let fixture = EditFixture::from_builder("hdf5_pure_write_deflate_equal.h5", |b| {
        b.create_dataset("d")
            .with_data::<f64>(&data)
            .with_shape(&[200])
            .with_chunks(&[50])
            .with_deflate(DeflateLevel::Six);
    });
    let header_before =
        test_util_hdf5::storage::root_object_address(&fixture.reopen(), &fixture.bytes(), "d");
    fixture.edit(|session| {
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&data).with_shape(&[200]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&file, &fixture.bytes(), "d"),
        header_before
    );
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read::<f64>().unwrap(), data);
}

/// A deflate dataset overwritten with values of different compressibility
/// re-encodes to a different size, so the dataset is rebuilt and relocated. The
/// new values still read back and the dataset stays chunked + compressed.
#[test]
fn write_dataset_overwrites_deflate_chunked_relocates_on_size_change() {
    // Highly compressible original, then incompressible-ish replacement.
    let orig: Vec<i32> = vec![0; 4096];
    let fixture = EditFixture::from_builder("hdf5_pure_write_deflate_relocate.h5", |b| {
        b.create_dataset("d")
            .with_data::<i32>(&orig)
            .with_shape(&[4096])
            .with_chunks(&[512])
            .with_deflate(DeflateLevel::Six);
    });
    let updated: Vec<i32> = (0..4096i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    fixture.edit(|session| {
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[4096]);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read::<i32>().unwrap(), updated);
    assert!(
        d.chunk_cache_stats().index_loaded(),
        "relocated dataset must still be chunked"
    );
}

/// A relocating chunked overwrite returns the old chunk storage to the session's
/// free list (the same path the delete reclaim uses), and a subsequent addition
/// in the same session draws from it. This exercises the relocate -> free ->
/// reuse interplay: the file must stay valid and both datasets read back exactly
/// (a double-free or stale span would corrupt one of them).
#[test]
fn write_dataset_chunked_relocate_then_reuse_stays_valid() {
    let path = temp::temp_path("hdf5_pure_write_chunked_reclaim.h5");
    {
        let mut b = FileBuilder::new();
        // Highly compressible start => tiny chunk slots.
        b.create_dataset("d")
            .with_data::<i32>(&vec![0i32; 4096])
            .with_shape(&[4096])
            .with_chunks(&[512])
            .with_deflate(DeflateLevel::Six);
        b.write(&path).unwrap();
    }
    // Incompressible new values grow the chunks past their tiny slots, forcing a
    // relocate that frees the old chunk storage into the session free list.
    let updated: Vec<i32> = (0..4096i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    let filler: Vec<f64> = (0..64).map(f64::from).collect();
    {
        let session = File::open_rw(&path).unwrap();
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[4096]);
            })
            .unwrap();
        session.commit().unwrap();

        // A later addition in the same session draws from the freed regions.
        session
            .root()
            .create_dataset("filler", |b| {
                b.with_data::<f64>(&filler);
            })
            .unwrap();
        session.commit().unwrap();
    } // drop the editor (release its file lock) before reading back

    let file = File::open(&path).unwrap();
    assert_eq!(file.dataset("d").unwrap().read::<i32>().unwrap(), updated);
    assert_eq!(
        file.dataset("filler").unwrap().read::<f64>().unwrap(),
        filler
    );
}

#[test]
fn write_dataset_overwrites_filtered_chunked_shrinking_via_new_chunks() {
    let path = temp::temp_path("hdf5_pure_write_fits_slack_fa.h5");
    let orig: Vec<i32> = (0..2048i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d")
            .with_data::<i32>(&orig)
            .with_shape(&[2048])
            .with_chunks(&[512])
            .with_deflate(DeflateLevel::Six);
        b.write(&path).unwrap();
    }
    let header_before = test_util_hdf5::storage::root_object_address(
        &File::open(&path).unwrap(),
        &std::fs::read(&path).unwrap(),
        "d",
    );
    let updated: Vec<i32> = vec![7; 2048];
    {
        let session = File::open_rw(&path).unwrap();
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[2048]);
            })
            .unwrap();
        session.commit().unwrap();
        assert!(
            session
                .reusable_space_stats()
                .unwrap()
                .reusable_free_bytes()
                > 0
        );
    }
    let file = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&file, &std::fs::read(&path).unwrap(), "d"),
        header_before
    );
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read::<i32>().unwrap(), updated);
    assert!(d.chunk_cache_stats().index_loaded(), "still chunked");
}

#[test]
fn write_dataset_overwrites_filtered_extensible_shrinking_via_new_chunks() {
    let path = temp::temp_path("hdf5_pure_write_fits_slack_ea.h5");
    let orig: Vec<i32> = (0..2048i32)
        .map(|i| i.wrapping_mul(2_654_435_761u32 as i32) ^ (i << 3))
        .collect();
    support::write_starter(&path);
    {
        let session = session::open_rw(&path).unwrap();
        session
            .root()
            .create_dataset("d", |b| {
                b.with_data::<i32>(&orig)
                    .with_shape(&[2048])
                    .with_chunks(&[512])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
        session.commit().unwrap();
    }
    let header_before = test_util_hdf5::storage::root_object_address(
        &File::open(&path).unwrap(),
        &std::fs::read(&path).unwrap(),
        "d",
    );
    let updated: Vec<i32> = vec![3; 2048];
    {
        let session = File::open_rw(&path).unwrap();
        session
            .dataset("d")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<i32>(&updated).with_shape(&[2048]);
            })
            .unwrap();
        session.commit().unwrap();
        assert!(
            session
                .reusable_space_stats()
                .unwrap()
                .reusable_free_bytes()
                > 0
        );
    }
    let file = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::storage::root_object_address(&file, &std::fs::read(&path).unwrap(), "d"),
        header_before
    );
    let d = file.dataset("d").unwrap();
    assert_eq!(d.read::<i32>().unwrap(), updated);
    assert!(d.chunk_cache_stats().index_loaded(), "still chunked");
}

#[test]
fn write_dataset_rejects_filtered_request() {
    // A builder that itself requests chunking/filtering is rejected as "not a
    // value overwrite" before the on-disk dataset is even consulted. That is
    // why the rejection arrives from `write_staged` and not from the commit.
    let fixture = EditFixture::write_with(
        "hdf5_pure_write_filtered_request.h5",
        support::write_starter,
    );
    {
        let session = fixture.open_rw();
        let err = session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0])
                    .with_shape(&[4])
                    .with_chunks(&[2]);
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an overwrite changes values only; it cannot make a dataset chunked, filtered, or extensible",
        );
        assert!(
            !session.has_staged_edits(),
            "a refused overwrite must not be left staged"
        );
        session.close().unwrap();
    }
}

#[test]
fn write_dataset_rejects_staged_attributes() {
    // Attributes set on the `write_dataset` builder cannot be applied by a value
    // overwrite, so they must be rejected and not silently dropped.
    let fixture =
        EditFixture::write_with("hdf5_pure_write_attr_refused.h5", support::write_starter);
    let before = fixture.bytes();
    {
        let session = fixture.open_rw();
        let err = session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[5.0, 6.0, 7.0, 8.0]) // same size, valid overwrite
                    .set_attr("units", AttrValue::String("m/s".into()));
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an overwrite changes values only; it cannot set attributes\nHINT: set them with a separate edit",
        );
        assert!(
            !session.has_staged_edits(),
            "a refused overwrite must not be left staged"
        );
        session.close().unwrap();
    }
    assert_eq!(fixture.bytes(), before, "file modified on refusal");
}

#[test]
fn write_dataset_alongside_other_edits() {
    // A value overwrite coexists with an addition and a delete in one commit.
    let fixture = EditFixture::from_builder("hdf5_pure_write_mixed.h5", |b| {
        b.create_dataset("keep").with_data::<f64>(&[1.0, 2.0]);
        b.create_dataset("doomed").with_data::<i32>(&[9]);
    });
    fixture.edit(|session| {
        session
            .dataset("keep")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[5.0, 6.0]);
            })
            .unwrap(); // same size
        session
            .root()
            .create_dataset("added", |b| {
                b.with_data::<i32>(&[3, 4]);
            })
            .unwrap();
        session.root().delete("doomed").unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("keep").unwrap().read::<f64>().unwrap(),
        vec![5.0, 6.0]
    );
    assert_eq!(
        file.dataset("added").unwrap().read::<i32>().unwrap(),
        vec![3, 4]
    );
    test_util_hdf5::assertion::path_not_found(file.dataset("doomed").unwrap_err(), "doomed");
}

#[test]
fn write_dataset_with_no_other_edits_takes_inplace_fast_path() {
    // A lone same-size overwrite must not rewrite headers or flip the root: the
    // only on-disk bytes that change are the data block itself.
    let fixture = EditFixture::write_with("hdf5_pure_write_fastpath.h5", support::write_starter);
    let before = fixture.bytes();
    fixture.edit(|session| {
        session
            .dataset("original")
            .unwrap()
            .write_staged(|b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0]);
            })
            .unwrap(); // identical bytes
    });
    // Identical data written back in place leaves the file byte-for-byte the same.
    assert_eq!(
        fixture.bytes(),
        before,
        "in-place rewrite of identical data changed the file"
    );
}

/// The object-reference counterpart of
/// [`write_dataset_rejects_vlen_strings_without_writing`], and the regression
/// test for issue #318: both builders stage placeholder element bytes that only
/// the add path resolves, so both are rejected as the overwrite is staged.
///
/// Before the rejection existed, this same sequence returned `Ok` from
/// `write_staged` **and** from `commit`, having written eight zero bytes over a
/// working reference dataset. The file-content and `dereference` assertions are
/// what make this a test about that, not about an error message. No
/// mutation of the code as it stands reaches them, since the rejection precedes
/// every write, and they are here for a version of this code where it does not.
#[test]
fn write_dataset_rejects_object_references_without_writing() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_write_object_ref_rejected.h5", |b| {
        b.create_dataset("a").with_data::<i32>(&[1]);
        b.create_dataset("bb").with_data::<i32>(&[2]);
        b.create_dataset("refs").with_path_references(&["a"]);
    });
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        let err = session
            .dataset("refs")
            .unwrap()
            .write_staged(|b| {
                b.with_path_references(&["bb"]);
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "an object-reference dataset cannot be overwritten in place yet",
        );
        assert!(
            !session.has_staged_edits(),
            "a refused overwrite must not be left staged"
        );
        session.close().unwrap();
    }

    assert_eq!(fixture.bytes(), before, "file modified on refusal");
    let file = fixture.reopen();
    // Still a live reference to `a`, not the address-zero placeholder the
    // unrefused write left behind.
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![1]);
    drop(file);
}

/// The boundary of the rejection above: what it rejects is an *unresolved* target,
/// not the object-reference datatype. `with_reference_data` supplies the stored
/// addresses itself, so there is nothing for the commit to resolve and the
/// overwrite is applied.
///
/// This is the other half of issue #318's fix. Widening the rejection to "any
/// reference dataset" would take a working capability away, and the whole suite
/// would still pass.
///
/// It pins that the write *applies*, not that the addresses are sound. Nothing
/// screens them: an address into a subtree the same commit deletes is stored
/// as-is, where the same target named as a path is rejected (issue #317's family,
/// which this rejection neither creates nor closes).
#[test]
fn write_dataset_accepts_resolved_reference_addresses() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_write_resolved_refs.h5", |b| {
        b.create_dataset("a").with_data::<i32>(&[1]);
        b.create_dataset("bb").with_data::<i32>(&[2]);
        b.create_dataset("refs").with_path_references(&["a"]);
        // A second reference dataset is how the test learns `bb`'s address without
        // reaching into the file format itself.
        b.create_dataset("refs_to_bb").with_path_references(&["bb"]);
    });

    let addr_bb = {
        let file = fixture.reopen();
        let raw = file.dataset("refs_to_bb").unwrap().read_raw().unwrap();
        u64::from_le_bytes(raw[..8].try_into().unwrap())
    };

    fixture.edit(|session| {
        session
            .dataset("refs")
            .unwrap()
            .write_staged(|b| {
                b.with_reference_data(&[addr_bb]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let targets = file.dataset("refs").unwrap().dereference().unwrap();
    assert_eq!(targets.len(), 1);
    let Object::Dataset(ds) = &targets[0] else {
        panic!("expected a dataset reference, got {:?}", targets[0]);
    };
    assert_eq!(ds.read::<i32>().unwrap(), vec![2]);
    drop(file);
}

#[rstest]
#[case::reference_to_root(false)]
#[case::variable_length_with_root_alias(true)]
fn same_size_raw_overwrites_keep_the_root_and_contiguous_storage(#[case] vlen: bool) {
    let mut raw_fixture = Fixture::new();
    let (datatype, original, replacement) = if vlen {
        raw_fixture = raw_fixture.with_root_reference_count(NonZeroU32::new(2).unwrap());
        raw_fixture.link("root_alias", Fixture::ROOT);
        let heap = raw_fixture.collection(&[
            test_util::global_heap::Object::new(1, b"first"),
            test_util::global_heap::Object::new(2, b"second"),
        ]);
        (
            global_heap::vlen_string(),
            global_heap::reference(5, heap, 1),
            global_heap::reference(6, heap, 2),
        )
    } else {
        let numeric = Form::ContiguousDataset.messages(
            &mut raw_fixture,
            &Datatype::i32(),
            &42i32.to_le_bytes(),
        );
        let target = raw_fixture.append_header(numeric);
        raw_fixture.link("keep", target);
        (
            global_heap::object_reference(),
            target.to_le_bytes().to_vec(),
            Fixture::ROOT.to_le_bytes().to_vec(),
        )
    };
    let messages = Form::ContiguousDataset.messages(&mut raw_fixture, &datatype, &original);
    raw_fixture.object("data", messages);
    let fixture = EditFixture::write_with("raw-overwrite-keeps-root.h5", |path| {
        raw_fixture.write(path);
    });

    let file = fixture.open_rw();
    let mut dataset = file.dataset("data").unwrap();
    let layout = dataset.layout().unwrap();
    assert!(matches!(
        layout,
        hdf5_pure::Layout::Contiguous {
            storage: hdf5_pure::ContiguousStorage::Allocated(_),
            size,
        }
            if size == u64::try_from(replacement.len()).unwrap()
    ));
    assert_eq!(dataset.shape().unwrap(), [1]);
    assert_eq!(dataset.read_raw().unwrap(), original);
    dataset
        .write_staged(|builder| {
            builder.with_raw_data(datatype.clone(), replacement.clone(), 1);
        })
        .unwrap();
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    drop(dataset);
    file.close().unwrap();

    let file = fixture.reopen();
    assert_eq!(file.superblock().root_group_address().get(), Fixture::ROOT);
    let dataset = file.dataset("data").unwrap();
    assert_eq!(dataset.layout().unwrap(), layout);
    assert_eq!(dataset.datatype().unwrap(), datatype);
    assert_eq!(dataset.read_raw().unwrap(), replacement);
    if vlen {
        assert_eq!(dataset.read_string().unwrap(), ["second"]);
        assert_eq!(
            file.dataset("root_alias/data")
                .unwrap()
                .read_string()
                .unwrap(),
            ["second"]
        );
    } else {
        let targets = dataset.dereference().unwrap();
        let [Object::Group(root)] = targets.as_slice() else {
            panic!("expected a reference to the root, got {targets:?}");
        };
        assert_eq!(root.dataset("keep").unwrap().read::<i32>().unwrap(), [42]);
    }
}
