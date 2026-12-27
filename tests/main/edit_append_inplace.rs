//! Pure-Rust tests for [`Dataset::append`] (issue #146): immediate,
//! crash-atomic O(1) in-place appends driven from the same long-lived
//! `File::open_rw` that stages group/dataset/attribute/delete edits — interleaved
//! with those staged edits, without reopening the file. Crash-consistency phasing
//! lives in the in-crate `edit::tests` module; C-library interop (including
//! hard-link aliasing and a combined mixed-edit file) lives in
//! `crates/crosscheck/tests/main/edit.rs`.

use core::error::Error as StdError;
use core::panic::AssertUnwindSafe;
use std::fs;
use std::panic;

use hdf5_pure::DeflateLevel;
use hdf5_pure::RelativeAddress;
use hdf5_pure::UserblockSize;
use hdf5_pure::{
    AttrValue, BaseAddress, Error, File, FileAccessProperties, FileBuilder, FileSpaceSettings,
    FormatError, ManagedFileSpaceSettings, MaxExtent, PhysicalAddress, ScaleOffset, SyncPolicy,
};
use hdf5_pure_core::__private::{FileRange, FileRegion};
use hdf5_pure_format::__private::{
    ExtensibleArrayHeader, ExtensibleArrayHeaderLocator, FormatWidths,
};
use rstest::rstest;

use test_util::checksum;
use test_util_hdf5::dataset::{self, Filter, Unlimited};
use test_util_hdf5::file_space;
use test_util_hdf5::session;

#[test]
fn allocation_publication_uncertainty_has_a_distinct_recovery_error() {
    let error = Error::AllocationPublicationUncertain;
    assert_eq!(
        error.to_string(),
        "allocation publication is unconfirmed\nHINT: close and reopen the file before editing"
    );
    assert!(StdError::source(&error).is_none());
}

// ---- functional -------------------------------------------------------------

#[test]
fn unfiltered_any_length_across_calls() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..6).collect::<Vec<i32>>(), 4).pure_create(&p); // partial tail (6 % 4 != 0)

    {
        let s = session::open_rw(&p).unwrap();
        s.dataset("d").unwrap().append(&[6, 7]).unwrap(); // grows the partial chunk
        s.dataset("d").unwrap().append(&[8, 9, 10, 11, 12]).unwrap(); // any length
        s.dataset("d").unwrap().append(&[13i32]).unwrap(); // generic entry point
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..14).collect::<Vec<_>>()
    );
}

#[test]
fn unfiltered_raw_append() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4).pure_create(&p);

    {
        let s = session::open_rw(&p).unwrap();
        let bytes: Vec<u8> = [4i32, 5, 6].iter().flat_map(|v| v.to_le_bytes()).collect();
        s.dataset("d").unwrap().append_raw(&bytes).unwrap();
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..7).collect::<Vec<_>>()
    );
}

#[test]
fn filtered_whole_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&p); // 2 full chunks, deflate

    {
        let s = session::open_rw(&p).unwrap();
        s.dataset("d").unwrap().append(&[8, 9, 10, 11]).unwrap(); // one whole chunk
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..12).collect::<Vec<_>>()
    );
}

/// A filtered dataset left on a partial trailing chunk grows in place (issue
/// #393): the trailing chunk is decoded, extended, re-encoded and written to a
/// fresh allocation, and its one index element is repointed. Before the fix the
/// second append here was `AppendInPlaceUnsupported` and the dataset was stuck
/// on the staged path for the rest of its life.
#[test]
fn filtered_onto_a_partial_trailing_chunk_grows() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&p);

    {
        let s = session::open_rw(&p).unwrap();
        // Not a whole chunk (2 of 4): leaves the dataset on a partial tail.
        s.dataset("d").unwrap().append(&[8, 9]).unwrap();
        // Grows that partial tail, then crosses into a fresh chunk, then leaves
        // another partial tail behind — three shapes in one session.
        s.dataset("d").unwrap().append(&[10, 11]).unwrap();
        s.dataset("d").unwrap().append(&[12, 13, 14]).unwrap();
        s.dataset("d").unwrap().append(&[15]).unwrap();
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..16).collect::<Vec<_>>()
    );
}

/// The shape issue #393 reports: chunk 1000, then appends of 1000, 100 and 100.
/// The first lands on a boundary, the second leaves a partial tail, and the
/// third has to grow that tail — under every filter stack this crate can
/// re-encode.
#[rstest]
#[case::deflate(&[Filter::Deflate(DeflateLevel::Six)])]
#[case::shuffle_deflate(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])]
#[case::scale_offset(&[Filter::ScaleOffset(ScaleOffset::Integer(0))])]
#[case::lzf(&[Filter::Lzf])]
fn a_filtered_timer_flush_pattern_appends_by_any_length(#[case] filters: &[Filter]) {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::<u64>::new("d", &[], 1000)
        .filters(filters)
        .pure_create(&p);

    {
        let s = session::open_rw(&p).unwrap();
        let mut ds = s.dataset("d").unwrap();
        ds.append(&(0..1000u64).collect::<Vec<_>>()).unwrap();
        ds.append(&(1000..1100u64).collect::<Vec<_>>()).unwrap();
        ds.append(&(1100..1200u64).collect::<Vec<_>>()).unwrap();
    }

    let f = File::open(&p).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read::<u64>().unwrap(),
        (0..1200u64).collect::<Vec<_>>(),
        "{filters:?}"
    );
}

/// A hundred short appends in a row, each one re-encoding the tail the previous
/// one left. The values are what catch a chunk that was decoded, extended and
/// re-encoded against the wrong live prefix.
#[rstest]
#[case::deflate(&[Filter::Deflate(DeflateLevel::Six)])]
#[case::shuffle_deflate(&[Filter::Shuffle, Filter::Deflate(DeflateLevel::Six)])]
#[case::scale_offset(&[Filter::ScaleOffset(ScaleOffset::Integer(0))])]
#[case::lzf(&[Filter::Lzf])]
fn repeated_short_filtered_appends_keep_every_element(#[case] filters: &[Filter]) {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::<u64>::new("d", &[], 64)
        .filters(filters)
        .pure_create(&p);

    {
        // One barrier, at close: this loop is about what the file ends up
        // holding, and the fsync cadence plays no part in it.
        let s = File::open_rw_with_options(
            &p,
            FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        let mut ds = s.dataset("d").unwrap();
        for i in 0..100u64 {
            ds.append(&(i * 7..i * 7 + 7).collect::<Vec<_>>()).unwrap();
        }
    }

    let f = File::open(&p).unwrap();
    assert_eq!(
        f.dataset("d").unwrap().read::<u64>().unwrap(),
        (0..700u64).collect::<Vec<_>>(),
        "{filters:?}"
    );
}

/// `append_raw` reaches the same engine, so it grows a filtered partial tail too.
#[test]
fn filtered_raw_append_onto_a_partial_trailing_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4)
        .filters(&[Filter::Deflate(DeflateLevel::Six)])
        .pure_create(&p);

    {
        let s = session::open_rw(&p).unwrap();
        s.dataset("d").unwrap().append(&[8, 9]).unwrap();
        let bytes: Vec<u8> = [10i32, 11, 12]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        s.dataset("d").unwrap().append_raw(&bytes).unwrap();
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..13).collect::<Vec<_>>()
    );
}

#[rstest]
#[case::page_exponent_64(11, 64)]
#[case::maximum_element_bits_255(7, 255)]
fn append_to_malformed_ea_bit_geometry_returns_a_format_error_and_preserves_the_file(
    #[case] byte: usize,
    #[case] value: u8,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    Unlimited::new("d", &[0i32, 1, 2, 3], 4).pure_create(&path);
    let mut bytes = fs::read(&path).unwrap();
    let at = bytes
        .windows(EA_HEADER_SIGNATURE.len())
        .position(|signature| signature == EA_HEADER_SIGNATURE)
        .unwrap();
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let header_len = ExtensibleArrayHeader::serialized_size(widths);
    let header = ExtensibleArrayHeader::parse_at(&bytes, at, widths).unwrap();
    assert_eq!(header.stored_statistics().max_idx_set, 1);
    bytes[at + byte] = value;
    checksum::restamp(&mut bytes, at, header_len);
    fs::write(&path, &bytes).unwrap();

    {
        let file = session::open_rw(&path).unwrap();
        let mut dataset = file.dataset("d").unwrap();
        let err = panic::catch_unwind(AssertUnwindSafe(|| dataset.append(&[4i32, 5, 6, 7])))
            .expect("append must reject malformed geometry without panicking")
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::Format(FormatError::InvalidExtensibleArrayGeometry)
            ),
            "{err:?}"
        );
    }
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

#[rstest]
fn append_to_a_partial_chunk_stored_in_persisted_free_space_is_rejected(
    #[values(FileSpaceSettings::fsm_aggr(), FileSpaceSettings::page())]
    settings: ManagedFileSpaceSettings,
    #[values(SyncPolicy::Always, SyncPolicy::OnClose)] policy: SyncPolicy,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("d.h5");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(settings.with_persistence(true));
    Unlimited::new("d", &[0_i32, 1], 4).add_to(&mut builder);
    builder
        .create_dataset("deleted")
        .with_data::<i32>(&[7; 128]);
    builder.create_dataset("after").with_data::<i32>(&[8; 128]);
    builder.write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    file.root().delete("deleted").unwrap();
    file.commit().unwrap();
    file.close().unwrap();

    let file = File::open(&path).unwrap();
    let logical_size = file.superblock().eof_address().get();
    let chunk = file.dataset("d").unwrap().chunks().unwrap()[0]
        .address()
        .get();
    let free = file
        .persisted_free_sections()
        .unwrap()
        .unwrap()
        .sections()
        .max_by_key(|section| section.length())
        .copied()
        .unwrap();
    file.close().unwrap();
    assert!(free.length().get() >= 16);

    let mut bytes = fs::read(&path).unwrap();
    let header = bytes
        .windows(EA_HEADER_SIGNATURE.len())
        .position(|signature| signature == EA_HEADER_SIGNATURE)
        .unwrap();
    let index_block = ExtensibleArrayHeaderLocator::new(
        FormatWidths::from_sizes(8, 8).unwrap(),
        BaseAddress::ZERO,
        RelativeAddress::new(u64::try_from(header).unwrap()),
    )
    .parse(
        FileRegion::new(
            FileRange::new(PhysicalAddress::ZERO, u64::try_from(bytes.len()).unwrap()).unwrap(),
            &bytes,
        )
        .unwrap(),
    )
    .unwrap()
    .index_block()
    .unwrap()
    .range();
    let at = usize::try_from(index_block.start().get()).unwrap();
    let length = usize::try_from(index_block.length()).unwrap();
    let element = at
        + bytes[at..at + length]
            .windows(8)
            .position(|window| window == chunk.to_le_bytes())
            .unwrap();
    bytes[element..element + 8].copy_from_slice(&free.address().get().to_le_bytes());
    checksum::restamp(&mut bytes, at, length);
    fs::write(&path, &bytes).unwrap();

    let file =
        File::open_rw_with_options(&path, FileAccessProperties::new().with_sync_policy(policy))
            .unwrap();
    let error = file.dataset("d").unwrap().append(&[2_i32]).unwrap_err();
    assert!(
        matches!(
            error,
            Error::InvalidSpaceOwnershipExtent {
                address,
                length: 16,
                previous_end,
                logical_size: actual_size,
            } if address == free.address().get()
                && previous_end == free.end_address().get()
                && actual_size == logical_size
        ),
        "{error:?}"
    );
    file.close().unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

// ---- interleave with staged tree edits --------------------------------------

#[test]
fn interleave_append_stage_commit_append() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    // Two datasets: "d" grows in place, "doomed" is deleted.
    {
        let mut b = FileBuilder::new();
        Unlimited::new("d", &(0..6).collect::<Vec<i32>>(), 4).add_to(&mut b);
        b.create_dataset("doomed").with_data::<i32>(&[1, 2, 3]);
        b.write(&p).unwrap();
    }

    {
        let s = session::open_rw(&p).unwrap();
        // Immediate append.
        s.dataset("d").unwrap().append(&[6, 7, 8]).unwrap(); // d -> 0..9
        assert!(!s.has_staged_edits());

        // Stage a batch of tree edits.
        s.root()
            .create_group_with("run2", |g| {
                g.set_attr("count", AttrValue::I64(7));
            })
            .unwrap();
        s.root()
            .create_dataset("created", |b| {
                b.with_data::<i32>(&(0..4).collect::<Vec<_>>())
                    .with_shape(&[4])
                    .with_maxshape(&[MaxExtent::unlimited()])
                    .with_chunks(&[4]);
            })
            .unwrap();
        s.root().delete("doomed").unwrap();
        assert!(s.has_staged_edits());
        s.commit().unwrap();
        assert!(!s.has_staged_edits());

        // Append again after the header-relocating + deleting commit: the cache was
        // invalidated at commit entry, so this re-locates against the fresh mirror.
        s.dataset("d").unwrap().append(&[9, 10]).unwrap(); // d -> 0..11
        // And append to the dataset created by the staged commit.
        s.dataset("created").unwrap().append(&[4, 5, 6, 7]).unwrap(); // created -> 0..8
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..11).collect::<Vec<_>>()
    );
    assert_eq!(
        dataset::read_pure::<i32>(&p, "created"),
        (0..8).collect::<Vec<_>>()
    );

    let f = File::open(&p).unwrap();
    let attrs = f.group("run2").unwrap().attrs().unwrap();
    assert_eq!(attrs.get("count"), Some(&AttrValue::I64(7)));
    test_util_hdf5::assertion::path_not_found(f.dataset("doomed").unwrap_err(), "doomed");
}

// ---- pending-conflict guard -------------------------------------------------

#[test]
fn guard_refuses_pending_delete() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4).pure_create(&p);

    let s = session::open_rw(&p).unwrap();
    s.root().delete("d").unwrap();
    let err = s.dataset("d").unwrap().append(&[4]).unwrap_err();
    test_util_hdf5::assertion::append_in_place_unsupported(
        &err,
        "the dataset or an ancestor has a staged edit pending in this session\nHINT: commit the staged edits first, or use append_staged",
    );
}

#[test]
fn guard_refuses_append_after_staged_write() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4).pure_create(&p);

    let s = session::open_rw(&p).unwrap();
    // First append is fine (nothing staged yet).
    s.dataset("d").unwrap().append(&[4, 5]).unwrap();
    // Now stage an overwrite of the same dataset; a second in-place append must be
    // refused (commit would relocate the header the append planned against).
    s.dataset("d")
        .unwrap()
        .write_staged(|b| {
            b.with_data::<i32>(&(0..6).collect::<Vec<_>>())
                .with_shape(&[6]);
        })
        .unwrap();
    let err = s.dataset("d").unwrap().append(&[6]).unwrap_err();
    test_util_hdf5::assertion::append_in_place_unsupported(
        &err,
        "the dataset or an ancestor has a staged edit pending in this session\nHINT: commit the staged edits first, or use append_staged",
    );
}

#[test]
fn guard_refuses_ancestor_delete() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    {
        let mut b = FileBuilder::new();
        let mut grp = b.create_group("grp");
        grp.create_dataset("d")
            .with_data::<i32>(&(0..4).collect::<Vec<_>>())
            .with_shape(&[4])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
        b.add_group(grp.finish());
        b.write(&p).unwrap();
    }

    let s = session::open_rw(&p).unwrap();
    s.root().delete("grp").unwrap(); // deletes the ancestor group of grp/d
    // The delete is staged, so the dataset still resolves and a handle onto it
    // still opens. The append is what the guard rejects, since the commit deletes
    // the group the appended rows would land in.
    let err = s.dataset("grp/d").unwrap().append(&[4]).unwrap_err();
    let Error::AppendInPlaceUnsupported(reason) = &err else {
        panic!("expected AppendInPlaceUnsupported, got {err:?}");
    };
    assert_eq!(
        *reason,
        "the dataset or an ancestor has a staged edit pending in this session\n\
         HINT: commit the staged edits first, or use append_staged"
    );
}

// ---- fast-path refusals + fallback ------------------------------------------

#[test]
fn fallback_non_extensible_array_refused() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    // A plain contiguous dataset (no maxshape / chunks) is not Extensible-Array
    // indexed.
    {
        let mut b = FileBuilder::new();
        b.create_dataset("d").with_data::<i32>(&[1, 2, 3, 4]);
        b.write(&p).unwrap();
    }

    let s = session::open_rw(&p).unwrap();
    let err = s.dataset("d").unwrap().append(&[5]).unwrap_err();
    test_util_hdf5::assertion::append_in_place_unsupported(
        &err,
        "append requires a single-chunk, Fixed Array, or Extensible Array index",
    );
    s.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn userblock_refuses_inplace_but_staged_append_dataset_works() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("ub.h5");
    {
        let mut b = FileBuilder::new();
        b.with_userblock(UserblockSize::MIN);
        Unlimited::new("d", &(0..8).collect::<Vec<i32>>(), 4).add_to(&mut b);
        b.write(&p).unwrap();
    }

    {
        let s = session::open_rw(&p).unwrap();
        // Fast path refuses a userblock (base address != 0), with the distinct,
        // catchable error.
        let err = s.dataset("d").unwrap().append(&[8, 9, 10, 11]).unwrap_err();
        test_util_hdf5::assertion::append_in_place_unsupported(
            &err,
            "in-place append does not support a file with a userblock (non-zero base address)\nHINT: use append_staged",
        );
        // The staged fallback handles it: rebuild the index, repoint last.
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[8, 9, 10, 11]);
            })
            .unwrap();
        s.commit().unwrap();
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..12).collect::<Vec<_>>()
    );
}

#[test]
fn refusal_leaves_session_usable() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::new("d", &(0..4).collect::<Vec<i32>>(), 4).pure_create(&p);

    {
        let s = session::open_rw(&p).unwrap();
        // A datatype mismatch is refused...
        let err = s.dataset("d").unwrap().append(&[1.0]).unwrap_err();
        test_util_hdf5::assertion::append_in_place_unsupported(
            &err,
            "append datatype does not match the on-disk dataset (wrong element type or byte order)",
        );
        // ...and the session keeps working for a correct append afterward.
        s.dataset("d").unwrap().append(&[4, 5, 6]).unwrap();
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..7).collect::<Vec<_>>()
    );
}

/// A file that persists its free space accepts an immediate in-place append as
/// well as a staged one (issue #198). The in-place path leaves the on-disk
/// free-space managers describing a file shorter than it has become, which is what
/// `File::close` rewrites; both paths must leave every row readable.
#[test]
fn persisting_file_takes_both_inplace_and_staged_appends() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("persist.h5");
    file_space::write_persisting_unlimited_i32(&p, 8, 4, 1);

    {
        let s = session::open_rw(&p).unwrap();
        s.dataset("d").unwrap().append(&[8, 9, 10, 11]).unwrap();
        s.dataset("d")
            .unwrap()
            .append_staged(|b| {
                b.append::<i32>(&[12, 13, 14, 15]);
            })
            .unwrap();
        s.commit().unwrap();
        s.close().unwrap();
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..16).collect::<Vec<_>>()
    );
    let before = File::open(&p)
        .unwrap()
        .persisted_free_sections()
        .unwrap()
        .unwrap();

    // A second session appends in place again and closes without staging
    // anything, so the manager re-homing is `close`'s doing rather than a
    // commit's. It re-homes the extension and manager blocks, freeing the ones
    // it supersedes, so the recorded free space must differ afterwards — which
    // is what distinguishes a real rewrite from a skipped one.
    {
        let s = session::open_rw(&p).unwrap();
        s.dataset("d").unwrap().append(&[16, 17]).unwrap();
        s.close().unwrap();
    }
    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..18).collect::<Vec<_>>()
    );
    assert_ne!(
        File::open(&p)
            .unwrap()
            .persisted_free_sections()
            .unwrap()
            .unwrap()
            .sections()
            .copied()
            .collect::<Vec<_>>(),
        before.sections().copied().collect::<Vec<_>>(),
        "closing the session did not rewrite the free-space managers"
    );
    // The re-homed managers must still parse: every region they describe has to
    // lie inside the file, which is what a stale (mid-file) manager set would
    // not survive.
    let reopened = File::open(&p).unwrap();
    let size = reopened.file_size();
    let report = reopened.persisted_free_sections().unwrap().unwrap();
    for section in report.sections() {
        let address: RelativeAddress = section.address();
        let (addr, len) = (address.get(), section.length().get());
        assert!(
            addr + len <= size,
            "free region {addr}+{len} runs past the {size}-byte file"
        );
    }
}

#[test]
fn many_small_appends_one_session() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("d.h5");
    Unlimited::<i32>::new("d", &[], 8).pure_create(&p); // start empty (but index allocated by the writer)

    {
        let s = session::open_rw(&p).unwrap();
        for i in 0..100i32 {
            s.dataset("d").unwrap().append(&[i]).unwrap();
        }
    }

    assert_eq!(
        dataset::read_pure::<i32>(&p, "d"),
        (0..100).collect::<Vec<_>>()
    );
}

// Section `subsec_fmt4_appendixc_extarr`, version 4.0, defines the EA header signature.
const EA_HEADER_SIGNATURE: &[u8; 4] = b"EAHD";
