use core::num::NonZeroU32;

use hdf5_pure::AttrValue;
use hdf5_pure::DatasetBuilder;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::Error;
use hdf5_pure::File;
use hdf5_pure::FileBuilder;
use hdf5_pure::FormatError;
use hdf5_pure::MaxExtent;
use hdf5_pure::NumericKind;
use hdf5_pure::ScaleOffset;
#[cfg(feature = "zfp")]
use hdf5_pure::ZfpRate;
use rstest::rstest;
#[cfg(feature = "provenance")]
use test_util::fractal_heap;
use test_util::temp;
use test_util_hdf5::dataset;
use test_util_hdf5::session::EditFixture;

use super::support;

#[test]
fn add_dataset_preserves_original_and_adds_new() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_one.h5", support::write_starter);
    let size_before = fixture.file_size();

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("added", |b| {
                b.with_data::<i32>(&[10, 20, 30]);
            })
            .unwrap();
    });

    // Only grew. Existing bytes were not rewritten.
    let size_after = fixture.file_size();
    assert!(size_after > size_before);

    let file = fixture.reopen();
    // Original dataset still intact.
    let orig = file.dataset("original").unwrap();
    assert_eq!(
        orig.datatype().unwrap().numeric_kind(),
        Some(NumericKind::F64)
    );
    assert_eq!(orig.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    // New dataset present and correct.
    let added = file.dataset("added").unwrap();
    assert_eq!(
        added.datatype().unwrap().numeric_kind(),
        Some(NumericKind::I32)
    );
    assert_eq!(added.read::<i32>().unwrap(), vec![10, 20, 30]);

    // Root group lists exactly the two datasets.
    let mut names = file.root().datasets().unwrap();
    names.sort();
    assert_eq!(names, vec!["added".to_owned(), "original".to_owned()]);
}

#[test]
fn add_multiple_datasets_in_one_commit() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_many.h5", support::write_starter);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("a", |b| {
                b.with_data::<f64>(&[1.5, 2.5]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("b", |b| {
                b.with_data::<i32>(&[7, 8, 9]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("a").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5]
    );
    assert_eq!(
        file.dataset("b").unwrap().read::<i32>().unwrap(),
        vec![7, 8, 9]
    );
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn successive_commits_accumulate() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_successive.h5", support::write_starter);

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("first", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        session.commit().unwrap();
        session
            .root()
            .create_dataset("second", |b| {
                b.with_data::<i32>(&[2]);
            })
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("first").unwrap().read::<i32>().unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("second").unwrap().read::<i32>().unwrap(),
        vec![2]
    );
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn add_dataset_with_multidim_shape() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_2d.h5", support::write_starter);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("matrix", |b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
                    .with_shape(&[2, 3]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let m = file.dataset("matrix").unwrap();
    assert_eq!(m.shape().unwrap(), vec![2, 3]);
    assert_eq!(m.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn commit_without_staged_datasets_is_noop() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_noop.h5", support::write_starter);
    let before = fixture.bytes();

    fixture.edit(|_session| {});

    let after = fixture.bytes();
    assert_eq!(before, after, "empty commit must not modify the file");
}

#[test]
fn create_group_at_root() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_group.h5", support::write_starter);

    fixture.edit(|session| {
        session.root().create_group("results").unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(file.root().groups().unwrap(), vec!["results".to_owned()]);
    // The new group is empty and openable.
    assert!(
        file.group("results")
            .unwrap()
            .datasets()
            .unwrap()
            .is_empty()
    );
    // Original dataset intact.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn add_dataset_into_new_nested_group() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_nested.h5", support::write_starter);

    fixture.edit(|session| {
        session.root().create_group("measurements").unwrap();
        session.root().create_group("measurements/run1").unwrap();
        session
            .root()
            .create_dataset("measurements/run1/signal", |b| {
                b.with_data::<f64>(&[10.0, 11.0, 12.0]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("measurements/run1/signal").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![10.0, 11.0, 12.0]);
    // Ancestors and the original survive.
    assert_eq!(
        file.group("measurements").unwrap().groups().unwrap(),
        vec!["run1".to_owned()]
    );
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn add_into_existing_group_across_commits() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_existing_group.h5", support::write_starter);

    {
        let session = fixture.open_rw();
        session.root().create_group("g").unwrap();
        session
            .root()
            .create_dataset("g/a", |b| {
                b.with_data::<i32>(&[1, 2]);
            })
            .unwrap();
        session.commit().unwrap();
        // Second commit adds into the now-existing group g.
        session
            .root()
            .create_dataset("g/b", |b| {
                b.with_data::<i32>(&[3, 4]);
            })
            .unwrap();
        session.commit().unwrap();
        session.close().unwrap();
    }

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("g/a").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        file.dataset("g/b").unwrap().read::<i32>().unwrap(),
        vec![3, 4]
    );
    let mut names = file.group("g").unwrap().datasets().unwrap();
    names.sort();
    assert_eq!(names, vec!["a".to_owned(), "b".to_owned()]);
}

#[test]
fn add_into_two_sibling_groups_one_commit() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_siblings.h5", support::write_starter);

    fixture.edit(|session| {
        session.root().create_group("x").unwrap();
        session.root().create_group("y").unwrap();
        session
            .root()
            .create_dataset("x/d", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("y/d", |b| {
                b.with_data::<i32>(&[2]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(file.dataset("x/d").unwrap().read::<i32>().unwrap(), vec![1]);
    assert_eq!(file.dataset("y/d").unwrap().read::<i32>().unwrap(), vec![2]);
}

#[test]
fn dataset_into_missing_group_is_rejected() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_missing_group.h5", support::write_starter);
    let before = fixture.bytes();

    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("nope/d", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::path_not_found(err, "nope");
    }
    assert_eq!(fixture.bytes(), before);
}

#[test]
fn duplicate_name_is_rejected_without_writing() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_dup.h5", support::write_starter);
    let before = fixture.bytes();

    // Collide with the existing "original" dataset. Rejected where it is staged,
    // since `create_dataset` returns a handle onto what it stages and there is
    // no new object for one to address.
    {
        let session = fixture.open_rw();
        let err = session
            .root()
            .create_dataset("original", |b| {
                b.with_data::<i32>(&[1, 2]);
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a link with this name already exists in the target group",
        );
    }
    assert_eq!(fixture.bytes(), before);

    // Collide between two datasets staged in the same commit. Neither shadows an
    // object in the file, but the by-path index keeps the first record, so the
    // handle the second call returns would return the first creation until
    // the commit rejected the batch. Rejected where it is staged, for the same
    // reason the file collision above is.
    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("dup", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        let err = session
            .root()
            .create_dataset("dup", |b| {
                b.with_data::<f64>(&[2.0, 3.0]).with_shape(&[2]);
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "this session already stages an object with this name in the target group\nHINT: delete it to discard that creation before staging another in its place",
        );
    }
    assert_eq!(fixture.bytes(), before);

    // A group creation collides with a staged dataset, and a dataset creation
    // with a staged group: one path, two objects, and a handle onto either
    // reports the kind the index found first.
    {
        let session = fixture.open_rw();
        session
            .root()
            .create_dataset("mixed", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap();
        let err = session.root().create_group("mixed").unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "this session already stages an object with this name in the target group\nHINT: delete it to discard that creation before staging another in its place",
        );
    }
    {
        let session = fixture.open_rw();
        session.root().create_group("mixed").unwrap();
        let err = session
            .root()
            .create_dataset("mixed", |b| {
                b.with_data::<i32>(&[1]);
            })
            .unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "this session already stages an object with this name in the target group\nHINT: delete it to discard that creation before staging another in its place",
        );
    }
    assert_eq!(fixture.bytes(), before);
}

/// The rejection above leaves the session holding exactly what it held before the
/// second call: the first creation still commits, and its handle still addresses
/// it. A rejected duplicate must not discard the creation it collided with.
#[test]
fn refused_duplicate_leaves_the_first_creation_standing() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_dup_first_stands.h5", support::write_starter);

    let session = fixture.open_rw();
    let first = session
        .root()
        .create_dataset("dup", |b| {
            b.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    let err = session
        .root()
        .create_dataset("dup", |b| {
            b.with_data::<f64>(&[4.0, 5.0]).with_shape(&[2]);
        })
        .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "this session already stages an object with this name in the target group\nHINT: delete it to discard that creation before staging another in its place",
    );

    // The surviving handle refers to what it staged, not to the rejected call.
    assert_eq!(first.shape().unwrap(), vec![3]);
    assert_eq!(
        first.datatype().unwrap().numeric_kind(),
        Some(NumericKind::I32)
    );
    session.commit().unwrap();
    assert_eq!(first.read::<i32>().unwrap(), vec![1, 2, 3]);
    // Windows rejects a second open while the session still holds its lock.
    drop(first);
    session.close().unwrap();

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("dup").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

#[test]
fn discarding_a_staged_creation_frees_its_name_again() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_dup_discard.h5", support::write_starter);

    let session = fixture.open_rw();
    session
        .root()
        .create_dataset("swap", |b| {
            b.with_data::<i32>(&[1, 2, 3]);
        })
        .unwrap();
    session.root().delete("swap").unwrap();
    let second = session
        .root()
        .create_dataset("swap", |b| {
            b.with_data::<f64>(&[4.0, 5.0]).with_shape(&[2]);
        })
        .unwrap();
    assert_eq!(second.shape().unwrap(), vec![2]);
    session.commit().unwrap();
    // Windows rejects a second open while the session still holds its lock.
    drop(second);
    session.close().unwrap();

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("swap").unwrap().read::<f64>().unwrap(),
        vec![4.0, 5.0]
    );
}

/// Two group creations at one path stay allowed: they refer to one node, so a
/// handle onto either addresses the group the commit builds. Re-staging is how
/// attributes and children are added to a group already staged.
#[test]
fn restaging_a_group_addresses_the_same_group() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_dup_group.h5", support::write_starter);

    let session = fixture.open_rw();
    let first = session.root().create_group("g").unwrap();
    first.set_attr("from", AttrValue::I64(1)).unwrap();
    let again = session.root().create_group("g").unwrap();
    again.set_attr("also", AttrValue::I64(2)).unwrap();
    again
        .create_dataset("inner", |b| {
            b.with_data::<i32>(&[7]);
        })
        .unwrap();
    session.commit().unwrap();
    // Windows rejects a second open while the session still holds its lock.
    drop(again);
    drop(first);
    session.close().unwrap();

    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(file.group("g").unwrap().attrs().unwrap());
    assert_eq!(attrs.get("from"), Some(&AttrValue::I64(1)));
    assert_eq!(attrs.get("also"), Some(&AttrValue::I64(2)));
    assert_eq!(
        file.dataset("g/inner").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
}

#[test]
fn edit_preserves_multiple_root_datasets() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_multi_root.h5", |b| {
        b.create_dataset("d0").with_data::<i32>(&[0]);
        b.create_dataset("d1").with_data::<i32>(&[1]);
        b.create_dataset("d2").with_data::<i32>(&[2]);
    });

    fixture.edit(|session| {
        session.root().create_group("extra").unwrap();
    });

    let file = fixture.reopen();
    let mut names = file.root().datasets().unwrap();
    names.sort();
    assert_eq!(names, vec!["d0", "d1", "d2"]);
    for (i, n) in ["d0", "d1", "d2"].iter().enumerate() {
        assert_eq!(
            file.dataset(n).unwrap().read::<i32>().unwrap(),
            vec![i as i32]
        );
    }
    assert_eq!(file.root().groups().unwrap(), vec!["extra".to_owned()]);
}

#[test]
fn mixed_add_delete_copy_in_one_commit() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_mixed.h5", |b| {
        b.create_dataset("keep").with_data::<i32>(&[1, 1]);
        b.create_dataset("remove").with_data::<i32>(&[9]);
        b.create_dataset("source")
            .with_data::<f64>(&[3.0, 3.0, 3.0]);
    });

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("fresh", |b| {
                b.with_data::<i32>(&[42]);
            })
            .unwrap(); // add
        session.root().delete("remove").unwrap(); // delete
        session.copy("source", "source_copy").unwrap(); // copy
    });

    let file = fixture.reopen();
    let mut names = file.root().datasets().unwrap();
    names.sort();
    assert_eq!(names, vec!["fresh", "keep", "source", "source_copy"]);
    test_util_hdf5::assertion::path_not_found(file.dataset("remove").unwrap_err(), "remove");
    assert_eq!(
        file.dataset("fresh").unwrap().read::<i32>().unwrap(),
        vec![42]
    );
    assert_eq!(
        file.dataset("source_copy").unwrap().read::<f64>().unwrap(),
        vec![3.0, 3.0, 3.0]
    );
    assert_eq!(
        file.dataset("keep").unwrap().read::<i32>().unwrap(),
        vec![1, 1]
    );
}

#[test]
fn superblock_eof_matches_file_size_after_edit() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_eof.h5", support::write_starter);
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("more", |b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let on_disk = fixture.file_size();
    // The edit updates the superblock's logical end-of-file to the new size.
    assert_eq!(file.file_size(), on_disk);
    assert_eq!(file.superblock().eof_address().get(), on_disk);
}

/// A chunked (but unfiltered) dataset can be added in place and read back, and
/// the original dataset is left intact.
#[test]
fn add_chunked_dataset() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_chunked.h5", support::write_starter);

    let data: Vec<f64> = (0..100).map(|i| f64::from(i) * 0.5).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("chunky", |b| {
                b.with_data::<f64>(&data).with_chunks(&[25]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let chunky = file.dataset("chunky").unwrap();
    assert_eq!(chunky.shape().unwrap(), vec![100]);
    assert_eq!(chunky.read::<f64>().unwrap(), data);
    // Original dataset untouched.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    // The superblock's end-of-file matches the physical size after appending the
    // chunk data, index, and header.
    assert_eq!(file.file_size(), fixture.file_size());
}

/// Deflate, shuffle+deflate, and fletcher32 filtered datasets each round-trip
/// through the in-place editor and the reader.
#[test]
fn add_filtered_datasets() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_filtered.h5", support::write_starter);

    let data: Vec<f64> = (0..200).map(f64::from).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("deflated", |b| {
                b.with_data::<f64>(&data)
                    .with_chunks(&[50])
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
        session
            .root()
            .create_dataset("shuffled", |b| {
                b.with_data::<f64>(&data)
                    .with_chunks(&[50])
                    .with_shuffle()
                    .with_deflate(DeflateLevel::Four);
            })
            .unwrap();
        session
            .root()
            .create_dataset("checked", |b| {
                b.with_data::<f64>(&data)
                    .with_chunks(&[64])
                    .with_fletcher32();
            })
            .unwrap();
    });

    let file = fixture.reopen();
    for name in ["deflated", "shuffled", "checked"] {
        assert_eq!(
            file.dataset(name).unwrap().read::<f64>().unwrap(),
            data,
            "dataset {name} did not round-trip"
        );
    }
    assert_eq!(file.file_size(), fixture.file_size());
}

/// A lossless integer scale-offset dataset round-trips.
#[test]
fn add_scale_offset_dataset() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_scaleoffset.h5", support::write_starter);

    let data: Vec<i32> = (0..120).map(|i| 1000 + (i % 7)).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("counts", |b| {
                b.with_data::<i32>(&data)
                    .with_chunks(&[40])
                    .with_scale_offset(ScaleOffset::Integer(0));
            })
            .unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(file.dataset("counts").unwrap().read::<i32>().unwrap(), data);
}

/// A 2-D chunked dataset whose chunks don't evenly divide the shape round-trips
/// (exercises edge chunks and the fixed-array index used for >1 chunk).
#[test]
fn add_2d_chunked_dataset() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_2d_chunked.h5", support::write_starter);

    let data: Vec<i32> = (0..(7 * 5)).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("grid", |b| {
                b.with_data::<i32>(&data)
                    .with_shape(&[7, 5])
                    .with_chunks(&[3, 2]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let grid = file.dataset("grid").unwrap();
    assert_eq!(grid.shape().unwrap(), vec![7, 5]);
    assert_eq!(grid.read::<i32>().unwrap(), data);
}

/// An extensible (unlimited-dimension) dataset can be added in place. Its data
/// reads back and the file remains valid. The unlimited dimension selects the
/// Extensible-Array chunk index.
#[test]
fn add_extensible_dataset() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_extensible.h5", support::write_starter);

    let data: Vec<i32> = (0..64).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("stream", |b| {
                b.with_data::<i32>(&data)
                    .with_shape(&[64])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[16]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let stream = file.dataset("stream").unwrap();
    assert_eq!(stream.shape().unwrap(), vec![64]);
    assert_eq!(stream.read::<i32>().unwrap(), data);
    assert_eq!(file.file_size(), fixture.file_size());
}

/// One commit can mix a contiguous dataset and a chunked/compressed dataset
/// into a nested group, alongside the original.
#[test]
fn add_mixed_contiguous_and_chunked_in_group() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_mixed.h5", support::write_starter);

    let wave: Vec<f64> = (0..512).map(|i| (f64::from(i) * 0.1).cos()).collect();
    fixture.edit(|session| {
        session.root().create_group("run").unwrap();
        session
            .root()
            .create_dataset("run/scalarish", |b| {
                b.with_data::<i32>(&[1, 2, 3]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("run/wave", |b| {
                b.with_data::<f64>(&wave)
                    .with_chunks(&[128])
                    .with_shuffle()
                    .with_deflate(DeflateLevel::Six);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("run/scalarish")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        file.dataset("run/wave").unwrap().read::<f64>().unwrap(),
        wave
    );
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(file.file_size(), fixture.file_size());
}

/// A chunked dataset whose datatype is `f64` still reports the right dtype after
/// an in-place add, confirming the header is a faithful chunked dataset header.
#[test]
fn added_chunked_dataset_reports_dtype() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_chunked_dtype.h5", support::write_starter);
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("c", |b| {
                b.with_data::<f64>(&(0..50).map(f64::from).collect::<Vec<_>>())
                    .with_chunks(&[10])
                    .with_deflate(DeflateLevel::Three);
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("c")
            .unwrap()
            .datatype()
            .unwrap()
            .numeric_kind(),
        Some(NumericKind::F64)
    );
}

/// A ZFP fixed-rate compressed dataset can be added in place and reads back
/// within ZFP's lossy tolerance (gated on the `zfp` feature).
#[test]
#[cfg(feature = "zfp")]
fn add_zfp_dataset() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_zfp.h5", support::write_starter);

    let data: Vec<f64> = (0..256).map(|i| (f64::from(i) * 0.05).sin()).collect();
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("zfp", |b| {
                b.with_data::<f64>(&data)
                    .with_chunks(&[64])
                    .with_zfp(ZfpRate::try_from(32.0).unwrap());
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let back = file.dataset("zfp").unwrap().read::<f64>().unwrap();
    assert_eq!(back.len(), data.len());
    let max_err = data
        .iter()
        .zip(back.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0f64, f64::max);
    assert!(max_err < 1e-6, "ZFP max_err {max_err} > 1e-6");
}

#[rstest]
#[case::auto_chunked_empty(dataset::INVALID_GEOMETRY_CASES[0].configure, "a zero-element dataset must be given explicit chunk dimensions (its shape has none to derive)")]
#[case::chunk_rank(dataset::INVALID_GEOMETRY_CASES[1].configure, "chunk dimensions must have the same rank as the dataset shape")]
#[case::zero_chunk(dataset::INVALID_GEOMETRY_CASES[2].configure, "chunk dimensions must all be non-zero")]
#[case::maximum_rank(dataset::INVALID_GEOMETRY_CASES[3].configure, "maxshape must have the same rank as the dataset shape")]
#[case::scalar(dataset::INVALID_GEOMETRY_CASES[4].configure, "a scalar dataset cannot be chunked, filtered, or extensible")]
#[case::maximum_below_current(dataset::INVALID_GEOMETRY_CASES[5].configure, "maxshape must be at least the current shape in every dimension")]
fn malformed_chunked_requests_are_rejected_without_writing(
    #[case] configure: fn(&mut DatasetBuilder),
    #[case] expected: &str,
) {
    let fixture = EditFixture::write_with("geometry.h5", support::write_starter);
    let before = fixture.bytes();
    fixture.edit(|session| {
        let error = session.root().create_dataset("bad", configure).unwrap_err();
        let Error::Format(FormatError::InvalidChunkGeometry(reason)) = error else {
            panic!("expected a structured geometry error, got {error:?}");
        };
        assert_eq!(reason, expected);
        assert!(!session.has_staged_edits());
    });
    assert_eq!(fixture.bytes(), before);
}

/// A zero-element (empty) contiguous dataset (the on-disk equivalent of the
/// whole-file writer's `HADDR_UNDEF` data address for "no storage allocated",
/// issue #105) can be added in place, alongside an ordinary dataset in the
/// same commit.
#[test]
fn add_empty_dataset_via_edit_session() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_add_empty.h5", support::write_starter);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("empty", |b| {
                b.with_data::<f64>(&[]).with_shape(&[0, 3]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("added", |b| {
                b.with_data::<i32>(&[7, 8]);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let empty = file.dataset("empty").unwrap();
    assert_eq!(empty.shape().unwrap(), vec![0, 3]);
    assert_eq!(
        empty.datatype().unwrap().numeric_kind(),
        Some(NumericKind::F64)
    );
    assert_eq!(empty.read::<f64>().unwrap(), Vec::<f64>::new());
    assert_eq!(
        file.dataset("added").unwrap().read::<i32>().unwrap(),
        vec![7, 8]
    );
    // The original, pre-existing dataset is untouched.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

/// An empty dataset whose supplied data does not match its (zero-element)
/// shape is rejected and not silently written as unreachable, orphaned
/// storage: `flatten_dataset` must validate `raw` against the shape even when
/// the shape contains a `0` dimension, not just for non-empty shapes.
#[test]
fn add_empty_dataset_with_mismatched_data_is_rejected_without_writing() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_empty_mismatched.h5",
        support::write_starter,
    );
    let before = fixture.bytes();

    fixture.edit(|session| {
        let err = session
            .root()
            .create_dataset("bogus", |b| {
                b.with_data::<f64>(&[9.0, 9.0, 9.0]).with_shape(&[0, 3]);
            })
            .unwrap_err();
        let Error::Format(actual) = err else {
            panic!("{err:?}");
        };
        assert_eq!(
            actual,
            FormatError::LogicalShapeDataMismatch {
                expected: 0,
                actual: 24,
                element_size: NonZeroU32::new(8).unwrap().into()
            }
        );
    });

    assert_eq!(fixture.bytes(), before);
}

/// A `provenance`-tagged dataset (issue #105) can be added in place. The
/// SHA-256/creator/timestamp/source attributes are computed and stored
/// exactly as the whole-file writer does, and `verify_provenance` confirms
/// the hash while the attribute values themselves are checked directly.
#[cfg(feature = "provenance")]
#[test]
fn add_provenance_dataset_via_edit_session() {
    use hdf5_pure::VerifyResult;

    let fixture =
        EditFixture::write_with("hdf5_pure_edit_add_provenance.h5", support::write_starter);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("sensor", |b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0]).with_provenance(
                    "test-suite",
                    "2026-02-19T12:00:00Z",
                    Some("bench"),
                );
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("sensor").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(ds.verify_provenance().unwrap(), VerifyResult::Ok);
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(
        attrs.get("_provenance_creator"),
        Some(&AttrValue::String("test-suite".into()))
    );
    assert_eq!(
        attrs.get("_provenance_timestamp"),
        Some(&AttrValue::String("2026-02-19T12:00:00Z".into()))
    );
    assert_eq!(
        attrs.get("_provenance_source"),
        Some(&AttrValue::String("bench".into()))
    );
}

/// `Dataset::append_staged` folds elements into a dataset staged in the same
/// session, and the `provenance` digest covers what is written, not what
/// was first staged: the attributes are computed from the raw bytes, so growing
/// them without recomputing left `verify_provenance` reporting a mismatch on an
/// uncorrupted file (issue #392).
#[cfg(feature = "provenance")]
#[test]
fn appending_to_a_staged_provenance_dataset_keeps_its_hash_true() {
    use hdf5_pure::VerifyResult;

    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_provenance_append_staged.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        let mut col = session
            .root()
            .create_dataset("col", |b| {
                b.with_data::<f64>(&[1.0, 2.0])
                    .with_shape(&[2])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[4])
                    .with_provenance("test-suite", "2026-02-19T12:00:00Z", Some("bench"));
            })
            .unwrap();
        col.append_staged(|a| {
            a.append::<f64>(&[3.0, 4.0]);
        })
        .unwrap();
        assert_eq!(col.shape().unwrap(), vec![4]);
    });

    let file = fixture.reopen();
    let ds = file.dataset("col").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        ds.verify_provenance().unwrap(),
        VerifyResult::Ok,
        "the stored digest must cover the appended elements too"
    );
    // The rest of the `provenance` set is rebuilt from the same inputs, so it is
    // unchanged by the append.
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(
        attrs.get("_provenance_creator"),
        Some(&AttrValue::String("test-suite".into()))
    );
    assert_eq!(
        attrs.get("_provenance_timestamp"),
        Some(&AttrValue::String("2026-02-19T12:00:00Z".into()))
    );
    assert_eq!(
        attrs.get("_provenance_source"),
        Some(&AttrValue::String("bench".into()))
    );
}

/// A `provenance`-tagged dataset can also be chunked/compressed in the same
/// commit: `provenance` attributes and chunked storage flow through the same
/// `attrs` `Vec` and apply-loop path independently, so this combination should
/// work. This test is the regression guard for that claim.
#[cfg(all(
    feature = "provenance",
    any(feature = "deflate", feature = "fast-deflate")
))]
#[test]
fn add_provenance_chunked_dataset_via_edit_session() {
    use hdf5_pure::VerifyResult;

    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_provenance_chunked.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("sensor_chunked", |b| {
                b.with_data::<f64>(&[1.0, 2.0, 3.0, 4.0])
                    .with_shape(&[4])
                    .with_chunks(&[2])
                    .with_deflate(DeflateLevel::Six)
                    .with_provenance("test-suite", "2026-02-19T12:00:00Z", None);
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("sensor_chunked").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(ds.verify_provenance().unwrap(), VerifyResult::Ok);
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    assert_eq!(
        attrs.get("_provenance_creator"),
        Some(&AttrValue::String("test-suite".into()))
    );
    assert!(
        !attrs.contains_key("_provenance_source"),
        "no source was given, so no source attribute should be written"
    );
}

/// `provenance` attributes (up to 4) are appended to `attrs` before the
/// dense-attribute (`MAX_COMPACT_ATTRS` = 8) budget check runs, so a dataset
/// that would otherwise fit can be pushed over the limit by its own
/// `provenance` metadata. Exactly at the boundary (8 total) must succeed with
/// every value intact.
#[cfg(feature = "provenance")]
#[test]
fn add_provenance_dataset_at_attr_budget_boundary_via_edit_session() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_provenance_at_budget.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("sensor_at_budget", |ds| {
                ds.with_data::<f64>(&[1.0, 2.0]);
                // 4 plain attributes + 4 `provenance` attributes (source included) = 8.
                for i in 0..4i64 {
                    ds.set_attr(&format!("plain_{i}"), AttrValue::I64(i));
                }
                ds.with_provenance("test-suite", "2026-02-19T12:00:00Z", Some("bench"));
            })
            .unwrap();
    });

    let file = fixture.reopen();
    let ds = file.dataset("sensor_at_budget").unwrap();
    assert_eq!(ds.read::<f64>().unwrap(), vec![1.0, 2.0]);
    let attrs = test_util_hdf5::attr::attrs_map(ds.attrs().unwrap());
    for i in 0..4i64 {
        assert_eq!(
            attrs.get(&format!("plain_{i}")),
            Some(&AttrValue::I64(i)),
            "plain_{i} attribute value mismatch"
        );
    }
    assert_eq!(
        attrs.get("_provenance_creator"),
        Some(&AttrValue::String("test-suite".into()))
    );
}

/// One attribute past the boundary above (9 total, once `provenance` is appended)
/// no longer fits the object header, so the whole set moves to a fractal heap:
/// `provenance` attributes count toward the budget like the caller's own
/// (issue #102).
#[cfg(feature = "provenance")]
#[test]
fn add_provenance_dataset_over_attr_budget_uses_a_heap() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_add_provenance_over_budget.h5",
        support::write_starter,
    );
    assert!(!fractal_heap::has_fractal_heap(&fixture.bytes()));

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("sensor_over_budget", |ds| {
                ds.with_data::<f64>(&[1.0, 2.0]);
                // 5 plain attributes + 4 `provenance` attributes (source included) = 9.
                for i in 0..5 {
                    ds.set_attr(&format!("plain_{i}"), AttrValue::I32(i));
                }
                ds.with_provenance("test-suite", "2026-02-19T12:00:00Z", Some("bench"));
            })
            .unwrap();
    });

    assert!(
        fractal_heap::has_fractal_heap(&fixture.bytes()),
        "nine attributes are one past what the object header holds",
    );
    let file = fixture.reopen();
    let attrs = test_util_hdf5::attr::attrs_map(
        file.dataset("sensor_over_budget").unwrap().attrs().unwrap(),
    );
    assert_eq!(attrs.len(), 9);
    for i in 0..5 {
        assert_eq!(attrs.get(&format!("plain_{i}")), Some(&AttrValue::I32(i)));
    }
    assert_eq!(
        attrs.get("_provenance_creator"),
        Some(&AttrValue::String("test-suite".into())),
    );
}

/// An empty (zero-element) chunked, unlimited dataset added in place: the shape
/// an incremental writer declares its schema at before any data has arrived
/// (issue #284). The edit engine used to reject it outright, so a schema-first
/// writer had to rewrite the whole file to declare one column.
///
/// The dataset that comes out has to be the same one the whole-file writer
/// makes, which means growable: the append in the second session is what proves
/// the index over zero chunks is a real Extensible Array and not a placeholder.
#[test]
fn add_empty_extensible_chunked_dataset_and_grow_it() {
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_empty_chunked.h5", support::write_starter);

    fixture.edit(|session| {
        session
            .root()
            .create_dataset("col", |b| {
                b.with_data::<i64>(&[])
                    .with_shape(&[0])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[2]);
            })
            .unwrap();
    });

    {
        let file = fixture.reopen();
        let ds = file.dataset("col").unwrap();
        assert_eq!(ds.shape().unwrap(), vec![0]);
        assert_eq!(ds.read::<i64>().unwrap(), Vec::<i64>::new());
        // Chunked storage with the growable index, not a contiguous fallback.
        assert!(
            matches!(
                ds.layout().unwrap(),
                hdf5_pure::Layout::Chunked {
                    index: hdf5_pure::ChunkIndex::ExtensibleArray,
                    ..
                }
            ),
            "expected an extensible-array chunked layout, got {:?}",
            ds.layout().unwrap()
        );
    }

    // Two appends of two whole chunks each (the chunk is 2 elements wide), so
    // the second grows an index that already holds chunks, not one built
    // empty. A chunk wide enough to swallow both batches would exercise the
    // first case twice and never the second.
    for batch in [[1i64, 2, 3, 4].as_slice(), [5i64, 6, 7, 8].as_slice()] {
        fixture.edit(|session| {
            session
                .dataset("col")
                .unwrap()
                .append_staged(|a| {
                    a.append::<i64>(batch);
                })
                .unwrap();
        });
    }

    let file = fixture.reopen();
    let ds = file.dataset("col").unwrap();
    assert_eq!(ds.shape().unwrap(), vec![8]);
    assert_eq!(ds.read::<i64>().unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    // Four chunks of two, so the index really did grow past what it was built
    // holding.
    assert_eq!(ds.chunks().unwrap().len(), 4);
    // The file the edits were appended into is untouched.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    drop(file);
}

/// The other empty-chunked shapes the same lifted rejection now admits: a
/// fixed-shape (non-extensible) one, a multi-dimensional one, and a filtered
/// one. Each has zero chunks, so each exercises a different index built over
/// nothing: a fixed array, and the filtered pipeline that never runs.
#[test]
fn add_empty_chunked_datasets_of_every_flavor() {
    let fixture = EditFixture::write_with(
        "hdf5_pure_edit_empty_chunked_flavors.h5",
        support::write_starter,
    );

    fixture.edit(|session| {
        let root = session.root();
        root.create_dataset("fixed", |b| {
            b.with_data::<i32>(&[]).with_shape(&[0]).with_chunks(&[8]);
        })
        .unwrap();
        root.create_dataset("two_d", |b| {
            b.with_data::<f64>(&[])
                .with_shape(&[0, 3])
                .with_maxshape(&[MaxExtent::unlimited(), MaxExtent::fixed(3).unwrap()])
                .with_chunks(&[4, 3]);
        })
        .unwrap();
        root.create_dataset("raw", |b| {
            b.with_raw_data(Datatype::u64(), vec![], 0)
                .with_shape(&[0])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[512]);
        })
        .unwrap();
        root.create_dataset("filtered", |b| {
            b.with_data::<i32>(&[])
                .with_shape(&[0])
                .with_maxshape(&[MaxExtent::unlimited()])
                .with_chunks(&[16])
                .with_deflate(DeflateLevel::Six)
                .with_shuffle();
        })
        .unwrap();
    });

    // Every flavor asserts its chunk index, not just its shape and an empty
    // read: a contiguous dataset satisfies those two just as well, so on their
    // own they cannot check whether chunked storage was emitted at all.
    let index_of = |name: &str| match fixture.reopen().dataset(name).unwrap().layout() {
        Ok(hdf5_pure::Layout::Chunked { index, .. }) => format!("{index:?}"),
        other => panic!("[{name}] expected chunked storage, got {other:?}"),
    };
    assert_eq!(index_of("fixed"), "FixedArray");
    assert_eq!(index_of("two_d"), "ExtensibleArray");
    assert_eq!(index_of("raw"), "ExtensibleArray");
    assert_eq!(index_of("filtered"), "ExtensibleArray");

    let file = fixture.reopen();
    assert_eq!(file.dataset("fixed").unwrap().shape().unwrap(), vec![0]);
    assert_eq!(
        file.dataset("fixed").unwrap().read::<i32>().unwrap(),
        Vec::<i32>::new()
    );
    assert_eq!(file.dataset("two_d").unwrap().shape().unwrap(), vec![0, 3]);
    assert_eq!(
        file.dataset("two_d").unwrap().read::<f64>().unwrap(),
        Vec::<f64>::new()
    );
    assert_eq!(file.dataset("raw").unwrap().shape().unwrap(), vec![0]);
    assert_eq!(
        file.dataset("raw").unwrap().read::<u64>().unwrap(),
        Vec::<u64>::new()
    );
    assert_eq!(file.dataset("filtered").unwrap().shape().unwrap(), vec![0]);
    assert_eq!(
        file.dataset("filtered").unwrap().read::<i32>().unwrap(),
        Vec::<i32>::new()
    );
    // The filter pipeline is recorded even though no chunk was ever encoded, so
    // the first append compresses and does not silently write raw chunks.
    assert!(
        !file
            .dataset("filtered")
            .unwrap()
            .filter_pipeline()
            .unwrap()
            .is_empty(),
        "the filter pipeline must survive a dataset with no chunks"
    );

    // Growing the filtered one is the case an incremental writer actually runs.
    drop(file);
    fixture.edit(|session| {
        session
            .dataset("filtered")
            .unwrap()
            .append_staged(|a| {
                a.append::<i32>(&(0..40).collect::<Vec<_>>());
            })
            .unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(
        file.dataset("filtered").unwrap().read::<i32>().unwrap(),
        (0..40).collect::<Vec<i32>>()
    );
    drop(file);
}

/// A group gains its new links in the order the commit places them: copied
/// objects first (in-file copies, then cross-file ones) and then the
/// datasets added to it.
///
/// The names are chosen so that order is not the alphabetical one, and not the
/// reverse of it either, so the assertion cannot pass by coincidence. It is
/// pinned because the commit's cross-file copies join their group's other
/// copies at the point of no return, not while the plan is built, and
/// nothing else observes where in the sequence they land.
#[test]
fn a_group_gains_its_new_links_in_placement_order() {
    let donor_fixture = EditFixture::from_builder("hdf5_pure_link_order_donor.h5", |b| {
        b.create_dataset("donated").with_data::<i32>(&[3]);
    });
    let fixture = EditFixture::from_builder("hdf5_pure_link_order.h5", |b| {
        b.create_dataset("source").with_data::<i32>(&[1]);
    });

    {
        let donor = donor_fixture.reopen();
        fixture.edit(|session| {
            session.root().create_group("g").unwrap();
            session
                .root()
                .create_dataset("g/z_added", |b| {
                    b.with_data::<i32>(&[2]);
                })
                .unwrap();
            session.copy("source", "g/m_copied").unwrap();
            session
                .copy_from(&donor, "donated", "g/a_from_other")
                .unwrap();
        });
        donor.close().unwrap();
    }

    let file = fixture.reopen();
    assert_eq!(
        file.group("g").unwrap().datasets().unwrap(),
        vec![
            "m_copied".to_owned(),
            "a_from_other".to_owned(),
            "z_added".to_owned()
        ]
    );
    drop(file);
}

/// The first data setter's string references are longer than the replacement bytes (issue #321).
#[test]
fn replacing_staged_data_with_fewer_bytes_does_not_panic() {
    let path = temp::temp_path("hdf5_pure_edit_short_raw_after_staging.h5");
    let mut b = FileBuilder::new();
    b.create_dataset("d")
        .with_shape(&[1])
        .with_vlen_strings(&["aa", "bb"])
        .with_data::<u64>(&[0xAAAA_AAAA]);
    b.write(&path)
        .expect("a shorter replacement must not panic");

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("d").unwrap().read::<u64>().unwrap(),
        [0xAAAA_AAAA]
    );
}
