use std::io::Cursor;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::Datatype;
use hdf5_pure::DeflateLevel;
use hdf5_pure::File;
use hdf5_pure::LengthWidth;
use hdf5_pure::MaxExtent;
use hdf5_pure::NumericKind;
use hdf5_pure::OffsetWidth;
use hdf5_pure::ReadSeekSource;
use hdf5_pure::UserblockSize;
use rstest::rstest;
use test_util_hdf5::session::EditFixture;

use super::support;

#[test]
fn copy_dataset_to_new_name() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_ds.h5", |b| {
        b.create_dataset("src").with_data::<f64>(&[1.5, 2.5, 3.5]);
    });

    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });

    let file = fixture.reopen();
    // Original and copy both present and identical.
    assert_eq!(
        file.dataset("src").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5, 3.5]
    );
    assert_eq!(
        file.dataset("dup").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5, 3.5]
    );
    assert_eq!(
        file.dataset("dup")
            .unwrap()
            .datatype()
            .unwrap()
            .numeric_kind(),
        Some(NumericKind::F64)
    );
}

#[test]
fn copy_group_subtree() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_copy_grp.h5", support::write_starter);
    fixture.edit(|session| {
        session.root().create_group("template").unwrap();
        session.root().create_group("template/inner").unwrap();
        session
            .root()
            .create_dataset("template/a", |b| {
                b.with_data::<i32>(&[1, 2]);
            })
            .unwrap();
        session
            .root()
            .create_dataset("template/inner/b", |b| {
                b.with_data::<f64>(&[9.0]);
            })
            .unwrap();
    });

    // Copy the whole subtree under a new name.
    fixture.edit(|session| {
        session.copy("template", "run1").unwrap();
    });

    let file = fixture.reopen();
    // Deep structure duplicated.
    assert_eq!(
        file.dataset("run1/a").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        file.dataset("run1/inner/b").unwrap().read::<f64>().unwrap(),
        vec![9.0]
    );
    assert_eq!(
        file.group("run1").unwrap().groups().unwrap(),
        vec!["inner".to_owned()]
    );
    // Original subtree untouched.
    assert_eq!(
        file.dataset("template/a").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
}

#[test]
fn copy_into_subgroup() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_into.h5", |b| {
        b.create_dataset("payload").with_data::<i32>(&[7, 8, 9]);
    });
    fixture.edit(|session| {
        session.root().create_group("dest").unwrap();
        session.copy("payload", "dest/payload_copy").unwrap();
    });

    let file = fixture.reopen();
    assert_eq!(
        file.dataset("dest/payload_copy")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![7, 8, 9]
    );
    assert_eq!(
        file.dataset("payload").unwrap().read::<i32>().unwrap(),
        vec![7, 8, 9]
    );
}

#[test]
fn copy_rejects_missing_source_and_cycle() {
    let fixture = EditFixture::write_with("hdf5_pure_edit_copy_reject.h5", support::write_starter);
    fixture.edit(|session| {
        session.root().create_group("g").unwrap();
    });
    let before = fixture.bytes();

    // Missing source.
    {
        let session = fixture.open_rw();
        session.copy("ghost", "x").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::path_not_found(err, "ghost");
    }
    assert_eq!(fixture.bytes(), before);

    // Copy a group into its own subtree.
    {
        let session = fixture.open_rw();
        session.copy("g", "g/inside").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "cannot copy an object into itself or its own subtree",
        );
    }
    assert_eq!(fixture.bytes(), before);
}

#[test]
fn copy_preserves_dataset_attributes() {
    // Exercises the "verbatim message bytes" claim: a copied dataset's
    // attributes (separate header messages) must survive byte-for-byte.
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_attrs.h5", |b| {
        let ds = b.create_dataset("src");
        ds.with_data::<i32>(&[5, 6, 7]);
        ds.set_attr("label", AttrValue::String("alpha".into()));
        ds.set_attr("scale", AttrValue::F64(2.5));
    });

    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });

    let file = fixture.reopen();
    let src_attrs = test_util_hdf5::attr::attrs_map(file.dataset("src").unwrap().attrs().unwrap());
    let dup = file.dataset("dup").unwrap();
    assert_eq!(dup.read::<i32>().unwrap(), vec![5, 6, 7]);
    // The copy's attributes equal the source's.
    assert_eq!(
        test_util_hdf5::attr::attrs_map(dup.attrs().unwrap()),
        src_attrs
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(dup.attrs().unwrap()).get("label"),
        Some(&AttrValue::String("alpha".into()))
    );
}

/// An unfiltered 2-D chunked dataset is copied: the values round-trip and the
/// copy is still chunked (the index is rebuilt at the new location).
#[test]
fn copy_unfiltered_chunked_dataset() {
    let data: Vec<i32> = (0..24).collect();
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_chunked.h5", |b| {
        b.create_dataset("src")
            .with_data::<i32>(&data)
            .with_shape(&[4, 6])
            .with_chunks(&[2, 3]);
    });
    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });
    let file = fixture.reopen();
    // Source untouched.
    assert_eq!(file.dataset("src").unwrap().read::<i32>().unwrap(), data);
    let dup = file.dataset("dup").unwrap();
    assert_eq!(dup.shape().unwrap(), vec![4, 6]);
    assert_eq!(dup.read::<i32>().unwrap(), data);
    assert!(
        dup.chunk_cache_stats().index_loaded(),
        "copied dataset must still be chunked"
    );
}

/// A filtered (shuffle + deflate) chunked dataset is copied verbatim: the chunk
/// bytes and filter pipeline are preserved (no recompression), the values round-
/// trip, the filter survives (the file stays far smaller than the raw bytes), and
/// the dataset's attributes are carried over.
#[test]
fn copy_filtered_chunked_dataset_preserves_pipeline_and_attrs() {
    let data: Vec<i32> = (0..4096).map(|i| i % 4).collect(); // highly compressible
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_filtered_chunked.h5", |b| {
        let ds = b.create_dataset("src");
        ds.with_data::<i32>(&data)
            .with_shape(&[4096])
            .with_chunks(&[512])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
        ds.set_attr("units", AttrValue::String("counts".into()));
    });
    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });
    let file = fixture.reopen();
    let dup = file.dataset("dup").unwrap();
    assert_eq!(dup.read::<i32>().unwrap(), data);
    assert!(
        dup.chunk_cache_stats().index_loaded(),
        "copied dataset must still be chunked"
    );
    // The filter survived: the whole file is far smaller than the raw element
    // bytes of a single copy, let alone two.
    assert!(
        fixture.file_size() < (4096 * 4) as u64,
        "deflate filter must survive the copy"
    );
    // Attributes were preserved (the header is kept verbatim except its layout).
    assert_eq!(
        test_util_hdf5::attr::attrs_map(dup.attrs().unwrap()).get("units"),
        Some(&AttrValue::String("counts".into()))
    );
}

/// An extensible (unlimited-dimension) chunked dataset copied within the file
/// stays readable. The copy uses an Extensible-Array index (selected from the
/// source's unlimited maxshape).
#[test]
fn copy_extensible_chunked_dataset() {
    let data: Vec<f64> = (0..80).map(|i| f64::from(i) * 0.25).collect();
    let fixture =
        EditFixture::write_with("hdf5_pure_edit_copy_extensible.h5", support::write_starter);
    fixture.edit(|session| {
        session
            .root()
            .create_dataset("src", |b| {
                b.with_data::<f64>(&data)
                    .with_shape(&[80])
                    .with_chunks(&[16])
                    .with_maxshape(&[MaxExtent::unlimited()]);
            })
            .unwrap();
    });
    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });
    let file = fixture.reopen();
    let dup = file.dataset("dup").unwrap();
    assert_eq!(dup.read::<f64>().unwrap(), data);
    assert!(dup.chunk_cache_stats().index_loaded());
}

/// A single-chunk dataset is copied (the chunk address lives in the layout
/// message. The verbatim path re-emits a single-chunk layout).
#[test]
fn copy_single_chunk_dataset() {
    let data: Vec<i32> = (0..16).collect();
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_single_chunk.h5", |b| {
        b.create_dataset("src")
            .with_data::<i32>(&data)
            .with_shape(&[16])
            .with_chunks(&[16]); // one chunk covers the whole dataset
    });
    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });
    let file = fixture.reopen();
    assert_eq!(file.dataset("dup").unwrap().read::<i32>().unwrap(), data);
}

#[test]
fn copy_from_file_dataset() {
    // Cross-file H5Ocopy: copy a dataset out of a separate open file.
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_ds.h5", |b| {
        b.create_dataset("payload")
            .with_data::<f64>(&[1.5, 2.5, 3.5]);
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_ds.h5", support::write_starter);
    let src_bytes_before = src.bytes();

    {
        let source = src.reopen();
        dst.edit(|session| {
            session.copy_from(&source, "payload", "imported").unwrap();
        });
        source.close().unwrap();
    }

    // The copy landed in the destination, byte-equal to the source data.
    let file = dst.reopen();
    assert_eq!(
        file.dataset("imported").unwrap().read::<f64>().unwrap(),
        vec![1.5, 2.5, 3.5]
    );
    assert_eq!(
        file.dataset("imported")
            .unwrap()
            .datatype()
            .unwrap()
            .numeric_kind(),
        Some(NumericKind::F64)
    );
    // The destination's pre-existing dataset is untouched.
    assert_eq!(
        file.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    // The source file was not modified at all.
    assert_eq!(src.bytes(), src_bytes_before);
}

#[test]
fn copy_from_file_group_subtree() {
    // A whole group subtree copied across files keeps its deep structure.
    let src = EditFixture::write_with("hdf5_pure_xcopy_src_grp.h5", support::write_starter);
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_grp.h5", support::write_starter);
    // Build the nested source subtree (FileBuilder::create_dataset does not
    // split paths into groups, so create the hierarchy explicitly).
    src.edit(|s| {
        s.root().create_group("template").unwrap();
        s.root().create_group("template/inner").unwrap();
        s.root()
            .create_dataset("template/a", |b| {
                b.with_data::<i32>(&[1, 2]);
            })
            .unwrap();
        s.root()
            .create_dataset("template/inner/b", |b| {
                b.with_data::<f64>(&[9.0]);
            })
            .unwrap();
    });

    {
        let source = src.reopen();
        dst.edit(|session| {
            session.copy_from(&source, "template", "run1").unwrap();
        });
        source.close().unwrap();
    }

    let file = dst.reopen();
    assert_eq!(
        file.dataset("run1/a").unwrap().read::<i32>().unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        file.dataset("run1/inner/b").unwrap().read::<f64>().unwrap(),
        vec![9.0]
    );
    assert_eq!(
        file.group("run1").unwrap().groups().unwrap(),
        vec!["inner".to_owned()]
    );
}

#[test]
fn copy_from_file_into_subgroup_created_same_session() {
    // The destination parent may be a group created earlier in this session.
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_into.h5", |b| {
        b.create_dataset("payload").with_data::<i32>(&[7, 8, 9]);
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_into.h5", support::write_starter);

    {
        let source = src.reopen();
        dst.edit(|session| {
            session.root().create_group("dest").unwrap();
            session
                .copy_from(&source, "payload", "dest/payload_copy")
                .unwrap();
        });
        source.close().unwrap();
    }

    let file = dst.reopen();
    assert_eq!(
        file.dataset("dest/payload_copy")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![7, 8, 9]
    );
}

#[test]
fn copy_from_file_preserves_attributes() {
    // Fixed-size attributes survive a cross-file copy byte-for-byte.
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_attrs.h5", |b| {
        let ds = b.create_dataset("src");
        ds.with_data::<i32>(&[5, 6, 7]);
        ds.set_attr("label", AttrValue::String("alpha".into()));
        ds.set_attr("scale", AttrValue::F64(2.5));
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_attrs.h5", support::write_starter);

    let src_attrs = {
        let source = src.reopen();
        let attrs =
            test_util_hdf5::attr::attrs_map(source.dataset("src").unwrap().attrs().unwrap());
        dst.edit(|session| {
            session.copy_from(&source, "src", "dup").unwrap();
        });
        source.close().unwrap();
        attrs
    };

    let file = dst.reopen();
    let dup = file.dataset("dup").unwrap();
    assert_eq!(dup.read::<i32>().unwrap(), vec![5, 6, 7]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(dup.attrs().unwrap()),
        src_attrs
    );
}

#[test]
fn copy_from_file_rejects_variable_length() {
    // A variable-length attribute stores global-heap references into the source
    // file. A verbatim cross-file copy cannot translate them, so it is rejected.
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_vlen.h5", |b| {
        let ds = b.create_dataset("src");
        ds.with_data::<i32>(&[1, 2, 3]);
        ds.set_attr(
            "tags",
            AttrValue::VarLenAsciiCharArray(vec!["one".into(), "two".into()]),
        );
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_vlen.h5", support::write_starter);
    let dst_before = dst.bytes();

    {
        let source = src.reopen();
        let session = dst.open_rw();
        let err = session.copy_from(&source, "src", "dup").unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "variable-length or reference attributes cannot be copied to another file yet",
        );
        // Nothing was staged successfully, so a commit is a no-op.
        session.commit().unwrap();
        source.close().unwrap();
        session.close().unwrap();
    }

    // The destination is byte-unchanged. The same-file `copy` would have allowed
    // this (shared heap), but the cross-file path rejects it up front.
    assert_eq!(dst.bytes(), dst_before);
}

#[test]
fn copy_from_file_rejects_reference_dataset() {
    // An object-reference dataset stores absolute source-file object addresses. A
    // verbatim cross-file copy cannot translate them. This exercises the
    // datatype-message rejection branch (the variable-length test above covers the
    // attribute branch).
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_ref.h5", |b| {
        b.create_dataset("target").with_data::<i32>(&[1, 2, 3]);
        b.create_dataset("refs").with_path_references(&["target"]);
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_ref.h5", support::write_starter);
    let dst_before = dst.bytes();

    {
        let source = src.reopen();
        let session = dst.open_rw();
        let err = session.copy_from(&source, "refs", "dup").unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "variable-length or reference datasets cannot be copied to another file yet",
        );
        source.close().unwrap();
    }
    assert_eq!(dst.bytes(), dst_before);
}

#[test]
fn copy_from_file_rejects_missing_source() {
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_missing.h5", |b| {
        b.create_dataset("present").with_data::<i32>(&[1]);
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_missing.h5", support::write_starter);

    let source = src.reopen();
    let session = dst.open_rw();
    let err = session.copy_from(&source, "ghost", "x").unwrap_err();
    test_util_hdf5::assertion::path_not_found(err, "ghost");
    source.close().unwrap();
    session.close().unwrap();
}

#[test]
fn copy_from_file_rejects_destination_collision() {
    // A destination name already present in the parent group is rejected at commit,
    // leaving the file untouched.
    let src = EditFixture::from_builder("hdf5_pure_xcopy_src_collide.h5", |b| {
        b.create_dataset("payload").with_data::<i32>(&[1]);
    });
    let dst = EditFixture::write_with("hdf5_pure_xcopy_dst_collide.h5", support::write_starter); // contains "original"
    let dst_before = dst.bytes();

    {
        let source = src.reopen();
        let session = dst.open_rw();
        session.copy_from(&source, "payload", "original").unwrap();
        let err = session.commit().unwrap_err();
        test_util_hdf5::assertion::edit_unsupported(
            &err,
            "a link with this name already exists in the target group",
        );
        source.close().unwrap();
    }
    assert_eq!(dst.bytes(), dst_before);
}

#[rstest]
#[case::streaming(PositionedCopySource::Streaming)]
#[case::from_source(PositionedCopySource::FromSource)]
fn copy_from_positioned_source_matches_buffered_copy(#[case] source_kind: PositionedCopySource) {
    let src = EditFixture::from_builder("source.h5", |builder| {
        let payload = builder.create_dataset("payload");
        payload.with_data::<f64>(&[1.5, 2.5, 3.5]);
        payload.set_attr("label", AttrValue::String("alpha".into()));
        payload.set_attr("scale", AttrValue::F64(2.5));
        builder
            .create_dataset("chunked")
            .with_data::<i32>(&[10, 20, 30, 40])
            .with_chunks(&[2]);
        let template = builder.create_group("template");
        template.set_attr("kind", AttrValue::String("run".into()));
        template.create_dataset("a").with_data::<i32>(&[1, 2]);
        let inner = template.create_group("inner");
        inner.create_dataset("b").with_data::<f64>(&[9.0]);
    });
    let src_bytes = src.bytes();
    let positioned_dst = EditFixture::write_with("positioned_dst.h5", support::write_starter);
    let buffered_dst = EditFixture::write_with("buffered_dst.h5", support::write_starter);

    {
        let source = source_kind.open(src.path());
        positioned_dst.edit(|destination| {
            destination
                .copy_from(&source, "payload", "payload_copy")
                .unwrap();
            destination
                .copy_from(&source, "chunked", "chunked_copy")
                .unwrap();
            destination
                .copy_from(&source, "template", "template_copy")
                .unwrap();
        });
        source.close().unwrap();
    }
    {
        let source = File::from_bytes(src_bytes.clone()).unwrap();
        buffered_dst.edit(|destination| {
            destination
                .copy_from(&source, "payload", "payload_copy")
                .unwrap();
            destination
                .copy_from(&source, "chunked", "chunked_copy")
                .unwrap();
            destination
                .copy_from(&source, "template", "template_copy")
                .unwrap();
        });
        source.close().unwrap();
    }

    assert_eq!(src.bytes(), src_bytes);

    let positioned = positioned_dst.reopen();
    let buffered = buffered_dst.reopen();
    assert_eq!(
        positioned
            .dataset("original")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        positioned
            .dataset("payload_copy")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        buffered
            .dataset("payload_copy")
            .unwrap()
            .read::<f64>()
            .unwrap()
    );
    assert_eq!(
        positioned
            .dataset("payload_copy")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![1.5, 2.5, 3.5]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(
            positioned.dataset("payload_copy").unwrap().attrs().unwrap()
        ),
        test_util_hdf5::attr::attrs_map(buffered.dataset("payload_copy").unwrap().attrs().unwrap())
    );
    assert_eq!(
        positioned
            .dataset("chunked_copy")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        buffered
            .dataset("chunked_copy")
            .unwrap()
            .read::<i32>()
            .unwrap()
    );
    assert_eq!(
        positioned
            .dataset("chunked_copy")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![10, 20, 30, 40]
    );
    assert_eq!(
        test_util_hdf5::attr::attrs_map(
            positioned.group("template_copy").unwrap().attrs().unwrap()
        ),
        test_util_hdf5::attr::attrs_map(buffered.group("template_copy").unwrap().attrs().unwrap())
    );
    assert_eq!(
        positioned.group("template_copy").unwrap().groups().unwrap(),
        vec!["inner".to_owned()]
    );
    assert_eq!(
        positioned
            .dataset("template_copy/a")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        buffered
            .dataset("template_copy/a")
            .unwrap()
            .read::<i32>()
            .unwrap()
    );
    assert_eq!(
        positioned
            .dataset("template_copy/inner/b")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        buffered
            .dataset("template_copy/inner/b")
            .unwrap()
            .read::<f64>()
            .unwrap()
    );
    positioned.close().unwrap();
    buffered.close().unwrap();
}

#[rstest]
#[case::userblock(
    UnsupportedPositionedCopyCase::Userblock,
    "payload",
    "dup",
    "cross-file copy requires the source file to have no userblock (base address 0)"
)]
#[case::mismatched_widths(
    UnsupportedPositionedCopyCase::MismatchedWidths,
    "payload",
    "dup",
    "cross-file copy requires matching address and length widths"
)]
#[case::empty_source_path(
    UnsupportedPositionedCopyCase::EmptySourcePath,
    "",
    "dup",
    "cannot copy the root group"
)]
#[case::root_source_path(
    UnsupportedPositionedCopyCase::RootSourcePath,
    "/",
    "dup",
    "cannot copy the root group"
)]
#[case::empty_destination_path(
    UnsupportedPositionedCopyCase::EmptyDestinationPath,
    "payload",
    "",
    "copy destination path is empty"
)]
#[case::variable_length_attribute(
    UnsupportedPositionedCopyCase::VariableLengthAttribute,
    "payload",
    "dup",
    "variable-length or reference attributes cannot be copied to another file yet"
)]
#[case::reference_dataset(
    UnsupportedPositionedCopyCase::ReferenceDataset,
    "refs",
    "dup",
    "variable-length or reference datasets cannot be copied to another file yet"
)]
#[case::shared_header_message(
    UnsupportedPositionedCopyCase::SharedHeaderMessage,
    "shared",
    "dup",
    "a shared (committed/SOHM) object-header message cannot be copied to another file yet"
)]
fn copy_from_positioned_source_rejects_unsupported_sources_and_paths(
    #[case] case: UnsupportedPositionedCopyCase,
    #[case] source_object_path: &str,
    #[case] destination_object_path: &str,
    #[case] expected_reason: &str,
    #[values(PositionedCopySource::Streaming, PositionedCopySource::FromSource)]
    source_kind: PositionedCopySource,
) {
    let source_fixture = EditFixture::from_builder("source.h5", |builder| match case {
        UnsupportedPositionedCopyCase::Userblock => {
            builder.with_userblock(UserblockSize::MIN);
            builder
                .create_dataset("payload")
                .with_data::<i32>(&[1, 2, 3]);
        }
        UnsupportedPositionedCopyCase::MismatchedWidths => {
            builder
                .with_offset_width(OffsetWidth::Four)
                .with_length_width(LengthWidth::Four);
            builder
                .create_dataset("payload")
                .with_data::<i32>(&[1, 2, 3]);
        }
        UnsupportedPositionedCopyCase::EmptySourcePath
        | UnsupportedPositionedCopyCase::RootSourcePath
        | UnsupportedPositionedCopyCase::EmptyDestinationPath => {
            builder
                .create_dataset("payload")
                .with_data::<i32>(&[1, 2, 3]);
        }
        UnsupportedPositionedCopyCase::VariableLengthAttribute => {
            let dataset = builder.create_dataset("payload");
            dataset.with_data::<i32>(&[1, 2, 3]);
            dataset.set_attr(
                "tags",
                AttrValue::VarLenAsciiCharArray(vec!["one".into(), "two".into()]),
            );
        }
        UnsupportedPositionedCopyCase::ReferenceDataset => {
            builder
                .create_dataset("target")
                .with_data::<i32>(&[1, 2, 3]);
            builder
                .create_dataset("refs")
                .with_path_references(&["target"]);
        }
        UnsupportedPositionedCopyCase::SharedHeaderMessage => {
            builder.commit_datatype("integer_type", Datatype::i32());
            builder
                .create_dataset("shared")
                .with_data::<i32>(&[1, 2, 3])
                .with_committed_datatype("integer_type");
        }
    });
    let destination_fixture = EditFixture::write_with("destination.h5", support::write_starter);
    let dst_before = destination_fixture.bytes();

    let source = source_kind.open(source_fixture.path());
    let destination = destination_fixture.open_rw();
    let err = destination
        .copy_from(&source, source_object_path, destination_object_path)
        .unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(&err, expected_reason);
    assert!(!destination.has_staged_edits());
    source.close().unwrap();
    destination.close().unwrap();
    assert_eq!(destination_fixture.bytes(), dst_before);
}

#[derive(Clone, Copy, Debug)]
enum UnsupportedPositionedCopyCase {
    EmptyDestinationPath,
    EmptySourcePath,
    MismatchedWidths,
    ReferenceDataset,
    RootSourcePath,
    SharedHeaderMessage,
    Userblock,
    VariableLengthAttribute,
}

#[rstest]
#[case::streaming(PositionedCopySource::Streaming)]
#[case::from_source(PositionedCopySource::FromSource)]
fn copy_from_positioned_source_rejects_missing_path(#[case] source_kind: PositionedCopySource) {
    let src = EditFixture::from_builder("source.h5", |builder| {
        builder.create_dataset("present").with_data::<i32>(&[1]);
    });
    let dst = EditFixture::write_with("destination.h5", support::write_starter);

    let source = source_kind.open(src.path());
    let destination = dst.open_rw();
    let err = destination
        .copy_from(&source, "ghost", "copied")
        .unwrap_err();
    test_util_hdf5::assertion::path_not_found(err, "ghost");
    source.close().unwrap();
    destination.close().unwrap();
}

#[rstest]
#[case::streaming(PositionedCopySource::Streaming)]
#[case::from_source(PositionedCopySource::FromSource)]
fn copy_from_positioned_source_rejects_destination_collision(
    #[case] source_kind: PositionedCopySource,
) {
    let src = EditFixture::from_builder("source.h5", |builder| {
        builder.create_dataset("payload").with_data::<i32>(&[1]);
    });
    let dst = EditFixture::write_with("destination.h5", support::write_starter);
    let dst_before = dst.bytes();

    let source = source_kind.open(src.path());
    let destination = dst.open_rw();
    destination
        .copy_from(&source, "payload", "original")
        .unwrap();
    let err = destination.commit().unwrap_err();
    test_util_hdf5::assertion::edit_unsupported(
        &err,
        "a link with this name already exists in the target group",
    );
    source.close().unwrap();
    drop(destination);
    assert_eq!(dst.bytes(), dst_before);
}

#[derive(Clone, Copy, Debug)]
enum PositionedCopySource {
    FromSource,
    Streaming,
}

impl PositionedCopySource {
    fn open(self, path: &Path) -> File {
        match self {
            Self::FromSource => {
                let bytes = std::fs::read(path).unwrap();
                File::from_source(ReadSeekSource::new(Cursor::new(bytes)).unwrap()).unwrap()
            }
            Self::Streaming => File::open(path).unwrap(),
        }
    }
}

#[test]
fn copy_from_same_read_write_file_and_clone_copies_dataset() {
    let fixture = EditFixture::write_with("self_copy.h5", support::write_starter);

    fixture.edit(|file| {
        let cloned = file.clone();
        file.copy_from(file, "original", "copied_self").unwrap();
        file.copy_from(&cloned, "original", "copied_clone").unwrap();
    });

    let reopened = fixture.reopen();
    assert_eq!(
        reopened.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        reopened
            .dataset("copied_self")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        reopened
            .dataset("copied_clone")
            .unwrap()
            .read::<f64>()
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    reopened.close().unwrap();
}

#[test]
fn copy_from_distinct_read_write_source_copies_committed_dataset() {
    let src = EditFixture::write_with("source.h5", support::write_starter);
    let dst = EditFixture::write_with("destination.h5", support::write_starter);

    let source = src.open_rw();
    source
        .root()
        .create_dataset("added", |builder| {
            builder.with_data::<i32>(&[42, 43, 44]);
            builder.set_attr("origin", AttrValue::String("rw".into()));
        })
        .unwrap();
    source.commit().unwrap();

    dst.edit(|destination| {
        destination.copy_from(&source, "added", "imported").unwrap();
    });
    source.close().unwrap();

    let reopened = dst.reopen();
    let imported = reopened.dataset("imported").unwrap();
    assert_eq!(imported.read::<i32>().unwrap(), vec![42, 43, 44]);
    assert_eq!(
        test_util_hdf5::attr::attrs_map(imported.attrs().unwrap()).get("origin"),
        Some(&AttrValue::String("rw".into()))
    );
    assert_eq!(
        reopened.dataset("original").unwrap().read::<f64>().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    drop(imported);
    reopened.close().unwrap();
}

#[test]
fn copy_same_file_still_allows_variable_length_attribute() {
    // Regression guard: the foreign-address rejection is cross-file only. An in-file
    // `copy` of a dataset carrying a variable-length attribute still works (the
    // copy shares the source file's global heap).
    let fixture = EditFixture::from_builder("hdf5_pure_xcopy_infile_vlen.h5", |b| {
        let ds = b.create_dataset("src");
        ds.with_data::<i32>(&[1, 2, 3]);
        ds.set_attr(
            "tags",
            AttrValue::VarLenAsciiCharArray(vec!["one".into(), "two".into()]),
        );
    });

    fixture.edit(|session| {
        session.copy("src", "dup").unwrap();
    });

    let file = fixture.reopen();
    let src_attrs = test_util_hdf5::attr::attrs_map(file.dataset("src").unwrap().attrs().unwrap());
    assert_eq!(
        test_util_hdf5::attr::attrs_map(file.dataset("dup").unwrap().attrs().unwrap()),
        src_attrs
    );
    assert_eq!(
        file.dataset("dup").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3]
    );
}

/// A zero-element contiguous dataset (one this crate writes itself, with no
/// help from the reference library) copies without being rejected as out of
/// bounds (issue #336).
///
/// The issue reached this through a dataset the C library created and never
/// wrote, but the encoding is the same one `FileBuilder` produces for a shape
/// with no elements: there is nothing to store, so the layout message carries the
/// undefined address. That makes this the half of the defect reachable with no
/// reference library in the picture at all.
#[test]
fn a_zero_element_dataset_copies_as_the_storage_it_never_had() {
    let fixture = EditFixture::from_builder("hdf5_pure_edit_copy_zero_element.h5", |b| {
        b.create_dataset("empty")
            .with_data::<i32>(&[])
            .with_shape(&[0]);
        b.create_dataset("full").with_data::<i32>(&[1, 2, 3]);
    });
    // The fixture's premise: no data block, which is what the copy has to carry.
    {
        let f = fixture.reopen();
        assert!(
            matches!(
                f.dataset("empty").unwrap().layout().unwrap(),
                hdf5_pure::Layout::Contiguous {
                    storage: hdf5_pure::ContiguousStorage::Unallocated,
                    ..
                }
            ),
            "the fixture is meant to store nothing"
        );
    }

    fixture.edit(|session| {
        session.copy("empty", "empty_copy").unwrap();
        // Beside a dataset that does hold data, so the same commit proves the
        // allocated path still places and repoints its block.
        session.copy("full", "full_copy").unwrap();
    });

    let f = fixture.reopen();
    let copied = f.dataset("empty_copy").unwrap();
    assert!(
        matches!(
            copied.layout().unwrap(),
            hdf5_pure::Layout::Contiguous {
                storage: hdf5_pure::ContiguousStorage::Unallocated,
                ..
            }
        ),
        "the copy materialized storage the source never had: {:?}",
        copied.layout().unwrap()
    );
    assert_eq!(copied.shape().unwrap(), vec![0], "shape carried across");
    assert_eq!(copied.read::<i32>().unwrap(), Vec::<i32>::new());
    assert_eq!(
        f.dataset("full_copy").unwrap().read::<i32>().unwrap(),
        vec![1, 2, 3],
        "the dataset that does store data copied it"
    );
}
