//! Staged appends to rank-1 chunked datasets with finite or unlimited maximum extents.
//!
//! Covers filtered and unfiltered data, partial trailing chunks, maximum-extent errors,
//! and retention of complete chunk storage.

use rstest::rstest;

use hdf5_pure::DeflateLevel;
use hdf5_pure::FilterId;
use hdf5_pure::UserblockSize;
use hdf5_pure::{
    AppendBuilder, AttrValue, ChunkIndex, DatasetBuilder, Error, File, FileBuilder, MaxExtent,
    ScaleOffset,
};

use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::image::Image;
use test_util::object_header::{Message, MessageType};
use test_util_hdf5::dataset::{self, Filter, Unlimited};
use test_util_hdf5::session;

#[test]
fn append_deflate_shuffle_chunk_aligned() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // 8 elements, chunk 4 => 2 full chunks. Append 8 more (2 chunks): aligned.
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&path);
    dataset::pure_append_staged(&path, "d", &(8..16).collect::<Vec<_>>());
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..16).collect::<Vec<_>>()
    );
}

#[test]
fn append_unaligned_crosses_chunk_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // 6 elements, chunk 4 => 1 full chunk + a partial (2 of 4). Append 5 => 11:
    // the partial chunk is rewritten and the tail grows to 3 chunks.
    Unlimited::new("d", &(0..6).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&path);
    dataset::pure_append_staged(&path, "d", &(6..11).collect::<Vec<_>>());
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..11).collect::<Vec<_>>()
    );
}

#[test]
fn append_repeated_partial_then_partial() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &(0..3).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&path); // 1 partial chunk (3 of 4)
    dataset::pure_append_staged(&path, "d", &[3, 4]); // -> 5 (crosses into chunk 1, partial)
    dataset::pure_append_staged(&path, "d", &[5, 6, 7]); // -> 8 (fills chunk 1)
    dataset::pure_append_staged(&path, "d", &[8]); // -> 9 (new partial chunk 2)
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..9).collect::<Vec<_>>()
    );
}

#[test]
fn append_unfiltered() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &(0..6).collect::<Vec<i32>>(), 3).pure_create(&path);
    dataset::pure_append_staged(&path, "d", &(6..13).collect::<Vec<_>>()); // unaligned (6->13)
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..13).collect::<Vec<_>>()
    );
}

#[test]
fn append_fletcher32() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &(0..5).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Deflate(DeflateLevel::Six), Filter::Fletcher32])
        .pure_create(&path);
    dataset::pure_append_staged(&path, "d", &(5..12).collect::<Vec<_>>());
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..12).collect::<Vec<_>>()
    );
}

#[test]
fn append_scale_offset_f64() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // Float D-scale is lossy, so the length has to be chunk-aligned: growing a
    // partial trailing chunk is refused (see the test below).
    let init: Vec<f64> = (0..6).map(|i| f64::from(i) * 0.25).collect();
    Unlimited::new("d", &init, 3)
        .filters(&[Filter::ScaleOffset(ScaleOffset::FloatDScale(2))])
        .pure_create(&path);

    let more: Vec<f64> = (6..14).map(|i| f64::from(i) * 0.25).collect();
    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<f64>(&more);
            })
            .unwrap();
        s.commit().unwrap();
    }
    let back = File::open(&path)
        .unwrap()
        .dataset("d")
        .unwrap()
        .read::<f64>()
        .unwrap();
    let expected: Vec<f64> = (0..14).map(|i| f64::from(i) * 0.25).collect();
    assert_eq!(back.len(), expected.len());
    for (a, b) in back.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
}

/// A staged append onto a partial trailing chunk decodes that chunk and encodes
/// it again with the new elements, and under float D-scale that is not the
/// identity: the filter packs each value as an offset from the chunk's minimum,
/// and a smaller appended value moves that minimum, so a committed value is
/// rounded again from a different origin. Measured on this fixture before the
/// refusal existed: the committed `1.45` and `1.55` read back as `1.5` and `1.6`
/// once `1.0` joined their chunk. So the rewrite is refused at
/// `append_staged` — nothing is staged, the file is left as it was, and the same
/// dataset grows from a chunk-aligned length (issue #407).
///
/// `append_staged` rejects the rewrite at the call. A commit that rejected it
/// would discard every edit staged beside it, and `close` runs a commit and
/// returns its `Err`. The last part of this test is that other edits survive.
#[test]
fn a_staged_append_onto_a_lossy_partial_tail_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // Clear of the default fill value's tolerance window, so every element is
    // stored as itself.
    let written = [1.05f64, 1.15, 1.25, 1.35, 1.45, 1.55];
    let build = |path: &std::path::Path, data: &[f64]| {
        Unlimited::new("d", data, 4)
            .filters(&[Filter::ScaleOffset(ScaleOffset::FloatDScale(1))])
            .pure_create(path);
    };
    let read = |path: &std::path::Path| {
        File::open(path)
            .unwrap()
            .dataset("d")
            .unwrap()
            .read::<f64>()
            .unwrap()
    };

    // Six of a chunk of four: 1.45 and 1.55 sit in a partial trailing chunk.
    let path = dir.path().join("unaligned.h5");
    build(&path, &written);
    let committed = read(&path);
    {
        let s = session::open_rw(&path).unwrap();
        // An unrelated edit staged first, to show the refusal costs it nothing.
        s.dataset("d")
            .unwrap()
            .set_attr("note", AttrValue::I64(7))
            .unwrap();
        let err = s
            .dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<f64>(&[1.0, 2.0]);
            })
            .expect_err("a lossy pipeline must not have its trailing chunk re-encoded");
        let Error::AppendUnsupported(actual) = err else {
            panic!("unexpected error: {err:?}");
        };
        assert_eq!(
            actual,
            "this dataset's filter pipeline is lossy (ZFP, or float D-scale scale-offset), and its length is not a whole multiple of the chunk length: growing that trailing chunk would decode and re-encode values that are already committed, changing them\nHINT: append whole chunks from a chunk-aligned length instead"
        );
        // Nothing was staged by the rejected call, so the session still commits
        // and closes.
        s.close().unwrap();
    }
    let reopened = File::open(&path).unwrap();
    assert_eq!(
        test_util_hdf5::attr::attrs_map(reopened.dataset("d").unwrap().attrs().unwrap())
            .get("note"),
        Some(&AttrValue::I64(7)),
        "the refused append discarded an edit staged beside it"
    );
    drop(reopened);
    assert_eq!(
        read(&path),
        committed,
        "the refusal changed committed values"
    );

    // The same refusal, with nothing else staged: not one byte moves.
    let path = dir.path().join("unaligned_only.h5");
    build(&path, &written);
    let before = std::fs::read(&path).unwrap();
    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<f64>(&[1.0, 2.0]);
            })
            .expect_err("a lossy pipeline must not have its trailing chunk re-encoded");
        s.close().unwrap();
    }
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "the refusal wrote bytes"
    );
    assert_eq!(read(&path), committed);

    // From a chunk-aligned length the append touches no committed chunk.
    let path = dir.path().join("aligned.h5");
    build(&path, &written[..4]);
    let committed = read(&path);
    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<f64>(&[1.0, 2.0]);
            })
            .unwrap();
        s.commit().unwrap();
    }
    let back = read(&path);
    assert_eq!(back[..4], committed[..], "an untouched chunk changed");
    assert_eq!(back[4..], [1.0, 2.0]);
}

#[test]
fn append_generic_and_raw() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::UnlimitedI32;
    fixture.write(&path);
    // Generic append<T>.
    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append(&[4i32, 5, 6, 7]);
            })
            .unwrap();
        s.commit().unwrap();
    }
    // Raw append (little-endian i32 bytes).
    {
        let s = session::open_rw(&path).unwrap();
        let mut bytes = Vec::new();
        for v in [8i32, 9, 10] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append_raw(&bytes);
            })
            .unwrap();
        s.commit().unwrap();
    }
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..11).collect::<Vec<_>>()
    );
}

#[test]
fn append_to_userblock_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ub.h5");
    // A 512-byte userblock (as a .mat file has) makes the superblock base nonzero,
    // so every stored address is base-relative. The append must place and index
    // its new chunks base-relative too.
    let mut b = FileBuilder::new();
    b.with_userblock(UserblockSize::MIN);
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])
        .add_to(&mut b);
    b.write(&path).unwrap();
    dataset::pure_append_staged(&path, "d", &(8..17).collect::<Vec<_>>()); // unaligned 8 -> 17
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..17).collect::<Vec<_>>()
    );
}

#[test]
fn zero_length_append_is_noop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &(0..5).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&path);
    {
        let s = session::open_rw(&path).unwrap();
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[]);
            })
            .unwrap();
        s.commit().unwrap();
    }
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..5).collect::<Vec<_>>()
    );
}

#[test]
fn many_appends_do_not_rewrite_existing_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // Incompressible base data so its on-disk size dominates the per-append index
    // overhead: if each append rewrote the whole dataset the file would grow by
    // ~one base per append (10x+); keeping existing chunk data in place bounds it.
    let lcg = |mut x: u32| {
        move || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x as i32
        }
    };
    let base_n = 20_000usize;
    let mut rng = lcg(0x1234_5678);
    let base: Vec<i32> = (0..base_n).map(|_| rng()).collect();
    {
        Unlimited::new("d", &base, 200)
            .filters(&[Filter::Deflate(DeflateLevel::Six)])
            .pure_create(&path);
    }
    let size_after_create = std::fs::metadata(&path).unwrap().len();

    let mut expected = base;
    {
        let s = session::open_rw(&path).unwrap();
        for _ in 0..10 {
            let batch: Vec<i32> = (0..200).map(|_| rng()).collect();
            expected.extend_from_slice(&batch);
            s.dataset("d")
                .unwrap()
                .append_staged(|b| {
                    b.append::<i32>(&batch);
                })
                .unwrap();
            s.commit().unwrap();
        }
    }
    assert_eq!(dataset::read_pure::<i32>(&path, "d"), expected);

    let final_size = std::fs::metadata(&path).unwrap().len();
    // 10 appends of 200 to a 20 000-element incompressible base. Rewriting the
    // dataset each append would roughly multiply the file size; keeping data in
    // place keeps growth to index/header churn, well under a single extra base.
    assert!(
        final_size < size_after_create * 2,
        "file grew from {size_after_create} to {final_size}; appends must not rewrite existing data"
    );
}

#[test]
fn introspection_reports_eligibility() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&path);
    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert!(ds.is_chunked());
    assert_eq!(ds.maxshape().unwrap(), Some(vec![MaxExtent::unlimited()]));
    assert_eq!(ds.chunk_shape().unwrap(), Some(vec![4]));
    // shuffle (2) then deflate (1), in pipeline order.
    assert_eq!(
        ds.filters().unwrap(),
        vec![FilterId::Shuffle, FilterId::Deflate]
    );
}

#[test]
fn introspection_on_contiguous_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::Contiguous;
    fixture.write(&path);
    let f = File::open(&path).unwrap();
    let ds = f.dataset("d").unwrap();
    assert!(!ds.is_chunked());
    assert_eq!(ds.maxshape().unwrap(), None);
    assert_eq!(ds.chunk_shape().unwrap(), None);
    assert!(ds.filters().unwrap().is_empty());
}

/// Stage an append on `dataset` via `build`, commit, and return the result —
/// dropping the session (and its exclusive file lock) before returning so a
/// subsequent readback can reopen the file. On Windows the write lock is
/// mandatory, so a still-open session makes `File::open` fail with a lock
/// violation; keeping the session scoped here is what lets each case verify the
/// file is unchanged after a refused commit.
fn commit_append(
    path: &std::path::Path,
    dataset: &str,
    build: impl FnOnce(&mut AppendBuilder),
) -> Result<(), Error> {
    let file = session::open_rw(path).unwrap();
    file.dataset(dataset)?.append_staged(build)?;
    file.commit()
}

fn assert_append_unsupported(res: Result<(), Error>, expected: &str) {
    let error = res.unwrap_err();
    let Error::AppendUnsupported(actual) = error else {
        panic!("{error:?}");
    };
    assert_eq!(actual, expected);
}

#[test]
fn refuse_contiguous() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::Contiguous;
    fixture.write(&path);
    assert_append_unsupported(
        commit_append(&path, "d", |a| {
            a.append::<i32>(&[4, 5]);
        }),
        "append requires a chunked dataset",
    );
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        fixture.expected_i32()
    );
}

#[test]
fn staged_append_grows_a_finite_chunked_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    dataset::AppendRefusalFixture::FixedChunked.write(&path);
    commit_append(&path, "d", |append| {
        append.append::<i32>(&[6, 7, 8]);
    })
    .unwrap();
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        (0..9).collect::<Vec<_>>()
    );
}

#[test]
fn staged_append_rejects_growth_beyond_a_finite_maximum() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::FixedChunked;
    fixture.write(&path);
    let before = std::fs::read(&path).unwrap();
    assert_append_unsupported(
        commit_append(&path, "d", |append| {
            append.append::<i32>(&(6..101).collect::<Vec<_>>());
        }),
        "append exceeds the dataset's maximum first dimension",
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        fixture.expected_i32()
    );
}

#[test]
fn refuse_rank2() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    // 2-D dataset with one unlimited axis (EA index) — refused as rank > 1.
    dataset::AppendRefusalFixture::Rank2.write(&path);
    assert_append_unsupported(
        commit_append(&path, "d", |a| {
            a.append::<i32>(&[0, 0, 0, 0]);
        }),
        "append requires a rank-1 dataset in this release",
    );
}

#[test]
fn refuse_datatype_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::UnlimitedI32;
    fixture.write(&path);
    assert_append_unsupported(
        commit_append(&path, "d", |a| {
            a.append::<f64>(&[1.0, 2.0]); // f64 onto i32
        }),
        "append datatype does not match the on-disk dataset (wrong element type or byte order)",
    );
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        fixture.expected_i32()
    );
}

#[test]
fn refuse_raw_wrong_length() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::UnlimitedI32;
    fixture.write(&path);
    assert_append_unsupported(
        commit_append(&path, "d", |a| {
            a.append_raw(&[1, 2, 3]); // 3 bytes, elem size 4
        }),
        "appended byte length is not a whole number of elements",
    );
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        fixture.expected_i32()
    );
}

#[rstest]
#[case::mixed_element_types(
    |builder: &mut DatasetBuilder| {
        builder
            .with_data(&[1_i32, 2])
            .with_chunks(&[4])
            .with_maxshape(&[MaxExtent::unlimited()]);
    },
    |append: &mut AppendBuilder| {
        append.append::<i32>(&[3]).append::<i64>(&[4]);
    },
    "this append mixes element datatypes\n\
     HINT: use one element type per append"
)]
#[case::variable_length_strings(
    |builder: &mut DatasetBuilder| {
        builder.with_vlen_strings(&["a", "b"]);
    },
    |append: &mut AppendBuilder| {
        append.append::<i32>(&[3]);
    },
    "a staged variable-length-string or object-reference dataset cannot be appended to before it \
     is committed: its per-element side table is built with the dataset\n\
     HINT: supply every element when the dataset is created"
)]
fn unsupported_append_to_a_staged_creation_is_rejected(
    #[case] create: fn(&mut DatasetBuilder),
    #[case] append: fn(&mut AppendBuilder),
    #[case] reason: &str,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    FileBuilder::new().write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut dataset = file.root().create_dataset("d", create).unwrap();

    assert_append_unsupported(dataset.append_staged(append), reason);
}

#[test]
fn refuse_mixed_element_types() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::UnlimitedI32;
    fixture.write(&path);
    assert_append_unsupported(
        commit_append(&path, "d", |a| {
            a.append::<i32>(&[4, 5]).append::<i64>(&[6]);
        }),
        "one append mixes element types\nHINT: use one element type per append",
    );
    assert_eq!(
        dataset::read_pure::<i32>(&path, "d"),
        fixture.expected_i32()
    );
}

#[test]
fn refuse_nonexistent_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let fixture = dataset::AppendRefusalFixture::UnlimitedI32;
    fixture.write(&path);
    // A missing dataset is now caught when the handle is resolved, before an
    // append can be staged at all, rather than at commit.
    let err = commit_append(&path, "missing", |a| {
        a.append::<i32>(&[1]);
    })
    .unwrap_err();
    test_util_hdf5::assertion::path_not_found(err, "missing");
}

enum UnsupportedStagedIndex {
    BTreeV2,
    Implicit,
}

#[rstest]
#[case::implicit(UnsupportedStagedIndex::Implicit, ChunkIndex::Implicit)]
#[case::btree_v2(UnsupportedStagedIndex::BTreeV2, ChunkIndex::BTreeV2)]
fn staged_append_rejects_unsupported_chunk_indexes_with_supported_index_names(
    #[case] index: UnsupportedStagedIndex,
    #[case] expected_index: ChunkIndex,
) {
    let mut image = Image::starting_with(&[0; 64]);
    let (layout, shape) = match index {
        UnsupportedStagedIndex::Implicit => {
            let data: Vec<u8> = [1.0_f64, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect();
            let data_address = image.append(&data) as u64;
            (data_layout::implicit(data_address, &[4], 8), [4_u64])
        }
        UnsupportedStagedIndex::BTreeV2 => (
            data_layout::btree_v2(data_layout::UNDEFINED_ADDRESS, &[4], 8, 4096, 100, 40),
            [0_u64],
        ),
    };
    let bytes = image.build_with_dataset(
        "d",
        [
            Message::new(
                MessageType::DATASPACE,
                &dataspace::v2(
                    1,
                    dataspace::Flags::NONE,
                    dataspace::Kind::SIMPLE,
                    &shape,
                    None,
                ),
            ),
            Message::new(MessageType::DATATYPE, &datatype::f64_le()),
            Message::new(MessageType::DATA_LAYOUT, &layout),
        ],
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unsupported_index.h5");
    std::fs::write(&path, &bytes).unwrap();
    let opened = File::open(&path).unwrap();
    assert_eq!(
        opened.dataset("d").unwrap().chunk_index().unwrap(),
        Some(expected_index)
    );
    drop(opened);

    assert_append_unsupported(
        commit_append(&path, "d", |append| {
            append.append::<f64>(&[5.0]);
        }),
        "append requires a single-chunk, Fixed Array, Extensible Array, or version 1 B-tree index",
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    dir.close().unwrap();
}
