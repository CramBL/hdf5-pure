//! File-space fixture builders for reuse, fragmentation, and persistence tests.

use std::path::Path;

use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FileSpaceStrategy;
#[cfg(feature = "__libhdf5-1.10")]
use hdf5_pure_core::UserblockSize;
use hdf5_pure_engine::FileAccessProperties;
use hdf5_pure_engine::SyncPolicy;
use hdf5_pure_engine::{File, FileBuilder};
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::File as Hdf5File;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::FileBuilder as Hdf5FileBuilder;
#[cfg(feature = "__libhdf5-1.10")]
use libhdf5::plist::file_create::FileSpaceStrategy as Hdf5FileSpaceStrategy;

#[cfg(feature = "__libhdf5-1.10")]
use super::inspect;
#[cfg(feature = "__libhdf5-1.10")]
use super::persisted::PersistedStrategy;
use crate::dataset::Unlimited;
use crate::file_space;

/// Creates a writable session after committing deletions of `holes` alternating datasets.
///
/// Creates `2 * holes + 1` datasets and deletes every other one, leaving a final survivor.
/// The free-section count depends on the strategy and metadata layout. The returned session
/// uses [`SyncPolicy::OnClose`].
///
/// # Panics
///
/// Panics if the object count overflows, or creating, opening, deleting, or committing fails.
pub fn fragmented_session(path: &Path, strategy: FileSpaceStrategy, holes: usize) -> File {
    let objects = holes
        .checked_mul(2)
        .and_then(|count| count.checked_add(1))
        .expect("the fixture object count fits usize");
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(true)
    }));
    builder.write(path).unwrap();
    let file = File::open_rw_with_options(
        path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
    .unwrap();
    for index in 0..objects {
        file.root()
            .create_dataset(&format!("data_{index:05}"), |builder| {
                builder.with_data::<i32>(&[7; 256]);
            })
            .unwrap();
    }
    file.commit().unwrap();
    for index in (0..holes * 2).step_by(2) {
        file.root().delete(&format!("data_{index:05}")).unwrap();
    }
    file.commit().unwrap();
    file.sync().unwrap();
    file
}

/// Writes the `a`, `b`, `c` fixture used by file-space strategy reuse tests.
///
/// Dataset `b` is deliberately larger than its neighbors so deleting it leaves a
/// recognizable interior extent for the replacement-allocation assertions.
///
/// # Panics
///
/// Panics if writing `path` fails.
pub fn write_strategy_triplet(
    path: &Path,
    strategy: FileSpaceStrategy,
    persist: bool,
    threshold: u64,
) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("a").with_data::<i32>(&[1; 100]);
    builder
        .create_dataset("b")
        .with_data::<i32>(&[2; STRATEGY_DELETED_ELEMENTS]);
    builder.create_dataset("c").with_data::<i32>(&[3; 100]);
    builder.with_file_space_settings(file_space::build_settings(strategy, |managed| {
        managed.with_persistence(persist).with_threshold(threshold)
    }));
    builder.write(path).unwrap();
}

/// Writes the same `a`, `b`, `c` strategy-reuse fixture with the C library.
///
/// # Panics
///
/// Panics if libhdf5 fails to create, write, or close `path`.
#[cfg(feature = "__libhdf5-1.10")]
pub fn libhdf5_write_strategy_triplet(path: &Path, strategy: Hdf5FileSpaceStrategy) {
    let file = Hdf5FileBuilder::new()
        .with_fapl(|fapl| fapl.libver_v110())
        .with_fcpl(|fcpl| fcpl.file_space_strategy(strategy))
        .create(path)
        .unwrap();
    for (name, value, len) in [
        ("a", 1, 100),
        ("b", 2, STRATEGY_DELETED_ELEMENTS),
        ("c", 3, 100),
    ] {
        file.new_dataset::<i32>()
            .shape((len,))
            .create(name)
            .unwrap()
            .write(&vec![value; len])
            .unwrap();
    }
    file.close().unwrap();
}

/// Writes a libhdf5 fixture and returns its persisted free sections.
///
/// Returns `(stored_address, length)` pairs sorted by address after closing and reopening
/// the file. Uses `strategy`, `userblock`, persistence, and a one-byte threshold. Dataset `b`
/// is deleted between the surviving datasets `a` and `c`.
///
/// # Panics
///
/// Panics if creating, writing, inspecting, or closing the file fails, the section list is empty,
/// or its byte total differs from the native free-space total.
#[cfg(feature = "__libhdf5-1.10")]
pub fn write_native_persisted_sections(
    path: &Path,
    strategy: PersistedStrategy,
    userblock: UserblockSize,
) -> Vec<(u64, u64)> {
    let native = Hdf5FileBuilder::new()
        .with_fapl(|properties| properties.libver_v110())
        .with_fcpl(|properties| {
            properties.userblock(userblock.get()).file_space_strategy(
                Hdf5FileSpaceStrategy::FreeSpaceManager {
                    paged: matches!(strategy, PersistedStrategy::Page),
                    persist: true,
                    threshold: 1,
                },
            )
        })
        .create(path)
        .unwrap();
    native
        .new_dataset::<i32>()
        .shape([100])
        .create("a")
        .unwrap()
        .write_raw(&[1; 100])
        .unwrap();
    native
        .new_dataset::<i32>()
        .shape([4096])
        .create("b")
        .unwrap()
        .write_raw(&[2; 4096])
        .unwrap();
    native
        .new_dataset::<i32>()
        .shape([100])
        .create("c")
        .unwrap()
        .write_raw(&[3; 100])
        .unwrap();
    native.unlink("b").unwrap();
    native.close().unwrap();
    let native = Hdf5File::open(path).unwrap();
    let mut sections = inspect::libhdf5_free_sections(&native).unwrap();
    sections.sort_unstable();
    assert!(!sections.is_empty());
    assert_eq!(
        sections.iter().map(|(_, length)| length).sum::<u64>(),
        native.free_space()
    );
    native.close().unwrap();
    sections
}

/// Writes a persisting interior-hole fixture and deletes `big` in a committed edit.
///
/// # Panics
///
/// Panics if writing, opening, deleting `big`, or committing `path` fails.
pub fn write_persisted_interior_hole(path: &Path) {
    write_interior_hole_source(path, true);
    let file = File::open_rw(path).unwrap();
    file.root().delete("big").unwrap();
    file.commit().unwrap();
}

/// Writes the `a`, `big`, `c` fixture used to leave an interior hole.
///
/// When `persist` is true, the file uses a persisting [`FileSpaceStrategy::FsmAggr`] strategy
/// with a threshold of one byte. Dataset `big` occupies 1600 raw bytes between two live
/// datasets, so deleting it leaves reusable interior space between live allocations.
///
/// # Panics
///
/// Panics if writing `path` fails.
pub fn write_interior_hole_source(path: &Path, persist: bool) {
    let mut builder = FileBuilder::new();
    builder.create_dataset("a").with_data::<i32>(&[1; 100]);
    builder.create_dataset("big").with_data::<i32>(&[7; 400]);
    builder.create_dataset("c").with_data::<i32>(&[3; 100]);
    if persist {
        builder.with_file_space_settings(FileSpaceSettings::fsm_aggr().with_persistence(true));
    }
    builder.write(path).unwrap();
}

/// Writes a persisting [`FileSpaceStrategy::FsmAggr`] file with an unlimited rank-1 `i32`
/// dataset `d`.
///
/// # Panics
///
/// Panics if writing `path` fails.
pub fn write_persisting_unlimited_i32(path: &Path, len: i32, chunk: u64, threshold: u64) {
    let data: Vec<i32> = (0..len).collect();
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        FileSpaceSettings::fsm_aggr()
            .with_persistence(true)
            .with_threshold(threshold),
    );
    Unlimited::new("d", &data, chunk).add_to(&mut builder);
    builder.write(path).unwrap();
}

/// Number of `i32` elements in the middle dataset of the strategy-reuse fixture.
pub const STRATEGY_DELETED_ELEMENTS: usize = 400;

/// Byte length of the middle dataset in the strategy-reuse fixture.
pub const STRATEGY_DELETED_LEN: u64 =
    (STRATEGY_DELETED_ELEMENTS * core::mem::size_of::<i32>()) as u64;
