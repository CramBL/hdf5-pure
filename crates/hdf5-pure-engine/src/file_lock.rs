//! OS file locking and superblock status flags for filesystem opens.
//!
//! `acquire_exclusive` attempts to acquire an exclusive OS lock. The OS releases a lock when
//! the process exits. [`check_status_flags`] checks the durable superblock flags, which can
//! remain set after a writer exits without closing the file.
//!
//! With locking enabled, editors acquire an exclusive lock. Readers and SWMR writers run without a
//! lock so that a
//! SWMR writer can publish appends to concurrent readers, including on Windows, where a file
//! lock blocks reads through other handles.
//!
//! A writer of a whole file locks its destination before it truncates it.
//!
//! `File::clear_status_flags` clears flags left by an interrupted ordinary or SWMR
//! writer, including a page-buffered session. The caller must ensure that the writer has
//! stopped, since the exclusive-lock attempt cannot exclude a live SWMR writer.

use alloc::format;
use core::fmt;
use core::marker::PhantomData;
#[cfg(feature = "fs")]
use std::path::Path;

#[cfg(feature = "fs")]
use hdf5_pure_core::__private::SuperblockExt;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::SuperblockStatusFlag;
#[cfg(any(feature = "fs", test))]
use hdf5_pure_core::SuperblockStatusFlags;
use hdf5_pure_core::SuperblockVersion;
#[cfg(feature = "fs")]
use hdf5_pure_format::__private::write;
#[cfg(feature = "fs")]
use hdf5_pure_fs::__private::{FileBackend, LockError, LockMode};
#[cfg(feature = "fs")]
use hdf5_pure_io::__private::{ProbingSource, SourceReader, StorageBackend};
#[cfg(feature = "fs")]
use hdf5_pure_metadata::__private::superblock::{self, LocatedSuperblock};

use crate::error::Error;

/// Policy for OS advisory file locking when opening a file for editing or creating one with
/// `File::create_with_options`.
///
/// The default is [`FileLocking::Enabled`]. The `HDF5_USE_FILE_LOCKING`
/// environment variable, when set to a recognized value, overrides this
/// policy (matching the reference HDF5 library): `FALSE`/`0`/`NO`/`OFF` disable
/// locking, `BEST_EFFORT` selects best-effort, and `TRUE`/`1`/`YES`/`ON` enable
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileLocking {
    /// Acquires the lock, and fails the open with `Error::Io` if the filesystem
    /// does not support locking. A lock held by another process always fails the
    /// open with [`Error::FileLocked`].
    #[default]
    Enabled,
    /// Skips locking.
    Disabled,
    /// Attempts to lock, and proceeds without a lock when the filesystem reports
    /// that locking is unavailable (e.g. some NFS / network mounts). A lock held
    /// by another process still fails the open. Mirrors the reference library's
    /// `BEST_EFFORT` / `ignore_disabled_locks`.
    ///
    /// `FileBuilder::write`, `repack`, `repack_to_path`, and the MAT file writers use it.
    BestEffort,
}

#[cfg(feature = "fs")]
impl From<FileLocking> for LockMode {
    fn from(policy: FileLocking) -> Self {
        match policy {
            FileLocking::Enabled => Self::Enabled,
            FileLocking::Disabled => Self::Disabled,
            FileLocking::BestEffort => Self::BestEffort,
        }
    }
}

/// Attempts a non-blocking exclusive advisory lock on `file` for a writer open.
///
/// Resolves `requested` against `HDF5_USE_FILE_LOCKING` before locking. The OS releases the lock
/// when `file` is dropped or the process exits.
///
/// # Errors
///
/// Returns [`Error::FileLocked`] naming `path` if another handle holds a conflicting lock and the
/// resolved mode is [`LockMode::Enabled`] or [`LockMode::BestEffort`], or [`Error::Io`] if locking
/// fails with an I/O error and the resolved mode is [`LockMode::Enabled`].
#[cfg(feature = "fs")]
pub fn acquire_exclusive(
    file: &FileBackend,
    requested: FileLocking,
    path: &Path,
) -> Result<(), Error> {
    let mode = LockMode::from(requested).resolve_env();
    file.try_lock_exclusive(mode)
        .map_err(|error| map_lock_error(error, path))
}

/// Opens `path` for reading and writing, and locks it as [`acquire_exclusive`] does.
///
/// # Errors
///
/// Returns [`Error::Io`] if opening `path` fails, or the errors of [`acquire_exclusive`].
#[cfg(feature = "fs")]
pub fn open_exclusive(path: &Path, requested: FileLocking) -> Result<FileBackend, Error> {
    let file = FileBackend::open_rw(path).map_err(Error::Io)?;
    acquire_exclusive(&file, requested, path)?;
    Ok(file)
}

#[cfg(feature = "fs")]
fn map_lock_error(error: LockError, path: &Path) -> Error {
    match error {
        LockError::WouldBlock => Error::FileLocked(format!(
            "{}: file is already locked by another process. If a previous writer \
             crashed, the OS lock is released automatically (try again); leftover \
             on-disk status flags can be cleared with File::clear_status_flags. Set \
             HDF5_USE_FILE_LOCKING=FALSE or pass FileLocking::Disabled to bypass locking.",
            path.display(),
        )),
        LockError::Io(io_error) => Error::Io(io_error),
    }
}

/// Superblock status-flag bit 0 (`H5F_SUPER_WRITE_ACCESS`): the file is open
/// for write access. libhdf5 raises it for *any* writer. This
/// crate raises it for two:
///
/// - `File::open_swmr_writer`, alongside [`SWMR_WRITE_ACCESS`].
/// - A session given a page buffer
///   (`FileAccessProperties::with_page_buffer_size`), which raises this
///   bit alone. That session holds dirty pages across the write engine's
///   ordering barriers, so a process that died mid-flush could leave a file that
///   reads clean and returns the wrong bytes. The mark causes every reader to
///   reject the file (issue #308) until a caller passes
///   [`WriteMarkPolicy::AllowSnapshot`].
///
/// An ordinary `File::open_rw` session raises nothing, and is guarded by
/// the OS lock alone.
const WRITE_ACCESS: SuperblockStatusFlag = SuperblockStatusFlag::WriteAccess;

/// Superblock status-flag bit 2 (`H5F_SUPER_SWMR_WRITE_ACCESS`): the writer
/// holding the file is a SWMR writer, so a SWMR reader may attach to it.
const SWMR_WRITE_ACCESS: SuperblockStatusFlag = SuperblockStatusFlag::SwmrWriteAccess;

/// Policy for a read-only open of a file whose superblock marks it as open for
/// write by a non-SWMR writer. Superblock status-flag bit 0
/// (`H5F_SUPER_WRITE_ACCESS`) alone is the mark a page-buffered session
/// (`FileAccessProperties::with_page_buffer_size`) holds for its life.
///
/// Set it with
/// `FileAccessProperties::with_write_mark_policy`,
/// which states when the assertion [`AllowSnapshot`](Self::AllowSnapshot) makes
/// is true. It governs the read-only opens only: a SWMR pair is followed with
/// `File::open_swmr` whatever this says, and no value of it lets a
/// second writer join a file a writer holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WriteMarkPolicy {
    /// Rejects the open with [`Error::FileMarkedInUse`]. The default, matching
    /// `H5Fopen`.
    #[default]
    Refuse,
    /// Reads the file as it stands when write-access bit 0 is set alone, on the
    /// caller's assertion that the writer has flushed: it called `File::sync`,
    /// or it stopped after a flush. Rejects the open if SWMR-write bit 2 is set. The
    /// snapshot open does not check that the writer has flushed. The caller must
    /// ensure it.
    AllowSnapshot,
}

/// What an open intends to do with the file, selecting which status-flag
/// combinations [`check_status_flags`] rejects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenIntent {
    /// A read-only open through `File::open` or `File::from_source`,
    /// matching libhdf5's `H5F_ACC_RDONLY`.
    ///
    /// Stores the caller's [`WriteMarkPolicy`], which applies only to read-only opens.
    Read(WriteMarkPolicy),
    /// A SWMR read (`File::open_swmr`), matching the C library's
    /// `H5F_ACC_RDONLY | H5F_ACC_SWMR_READ`.
    #[cfg_attr(
        not(any(feature = "fs", test)),
        expect(
            dead_code,
            reason = "constructed by `File::open_swmr` under the `fs` feature and status-flag tests"
        )
    )]
    SwmrRead,
    /// An open that may modify the file (`File::open_rw` and
    /// `File::open_swmr_writer`), matching the C library's `H5F_ACC_RDWR` with or
    /// without `H5F_ACC_SWMR_WRITE`.
    Write,
}

/// The target of an open operation, used to format [`Error::FileMarkedInUse`] diagnostics.
///
/// [`check_status_flags`] bases its decision on the superblock flags and [`OpenIntent`], and uses
/// `OpenTarget` to identify the target in the diagnostic and select applicable recovery options.
/// `File::open_swmr` and `File::clear_status_flags` require a filesystem path, so diagnostics for
/// [`Self::SOURCE`] omit path-only recovery instructions.
///
/// [`Self::SOURCE`] is always available, and `Self::path` is enabled with the `fs` feature.
#[derive(Debug, Clone, Copy)]
pub struct OpenTarget<'a> {
    #[cfg(feature = "fs")]
    path: Option<&'a Path>,
    _marker: PhantomData<&'a ()>,
}

impl<'a> OpenTarget<'a> {
    /// A byte-source target passed to `File::from_source`, with no filesystem path or in-place
    /// status-flag recovery.
    pub const SOURCE: Self = Self {
        #[cfg(feature = "fs")]
        path: None,
        _marker: PhantomData,
    };

    /// Creates a target for a file opened at `path`, whose status flags
    /// `File::clear_status_flags` can clear in place.
    #[cfg(feature = "fs")]
    pub const fn path(path: &'a Path) -> Self {
        Self {
            path: Some(path),
            _marker: PhantomData,
        }
    }

    /// Returns the recovery guidance for a rejected snapshot read based on the target and whether
    /// the SWMR-write flag is set.
    ///
    /// A byte source has no filesystem path for `File::open_swmr` or `File::clear_status_flags`.
    /// When only [`WRITE_ACCESS`] is set, `File::open_swmr` rejects the mismatched flags, so the
    /// guidance recommends [`WriteMarkPolicy::AllowSnapshot`] instead. When `swmr_claimed` is set
    /// without [`WRITE_ACCESS`], [`WriteMarkPolicy::AllowSnapshot`] does not admit the file, so
    /// the guidance directs the caller to `File::open_swmr`, whose diagnostic identifies the flag
    /// mismatch.
    fn read_recovery(self, swmr_claimed: bool) -> &'static str {
        #[cfg(feature = "fs")]
        let has_path = self.path.is_some();
        #[cfg(not(feature = "fs"))]
        let has_path = false;
        match (has_path, swmr_claimed) {
            (true, true) => {
                "Use File::open_swmr to follow a live SWMR writer, or File::from_bytes to read \
                 the bytes as they stand; if a writer exited without closing the file, clear \
                 the flag with File::clear_status_flags"
            }
            (false, true) => {
                "Use File::from_bytes to read the bytes as they stand; following a live writer \
                 with File::open_swmr, and clearing a flag a writer left behind with \
                 File::clear_status_flags, both need a filesystem path"
            }
            (true, false) => {
                "No SWMR writer holds it, so no reader can follow it as one. Pass \
                 FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot) to \
                 read it as it stands, which is a consistent snapshot once the writer has called \
                 File::sync or closed the file, or use File::from_bytes to read the bytes as they \
                 stand; if a writer exited without closing the file, clear the flag with \
                 File::clear_status_flags"
            }
            (false, false) => {
                "No SWMR writer holds it, so no reader can follow it as one. Pass \
                 FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot) to \
                 read it as it stands, which is a consistent snapshot once the writer has called \
                 File::sync or closed the file, or use File::from_bytes to read the bytes as they \
                 stand; clearing a flag a writer left behind with File::clear_status_flags needs a \
                 filesystem path"
            }
        }
    }
}

impl fmt::Display for OpenTarget<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(feature = "fs")]
        if let Some(path) = self.path {
            return write!(f, "{}", path.display());
        }
        f.write_str("a byte source")
    }
}

/// Rejects an open whose superblock status flags are incompatible with `intent`, matching
/// `H5F_open`'s check of the same byte.
///
/// The status flags record that a writer holds the file. Because the byte is durable, it means
/// either that a writer is active or that a writer exited without clearing it. The two cases are
/// indistinguishable from the byte alone, so the error reports `File::clear_status_flags` as a
/// recovery option. The rules, one per intent:
///
/// - [`Write`](OpenIntent::Write) rejects either bit: a second writer must not join a file a
///   writer already holds. A SWMR writer runs without an OS lock, so the status flags guard
///   against concurrent writers.
/// - [`Read`](OpenIntent::Read) rejects either bit: a plain reader buffers a snapshot with no
///   protocol for a writer mutating the file underneath it. Use `File::open_swmr` to follow a
///   live SWMR writer. [`WriteMarkPolicy::AllowSnapshot`] in [`OpenIntent::Read`] admits a file
///   with [`SuperblockStatusFlag::WriteAccess`] set alone (the mark a page-buffered session
///   leaves) on the caller's assertion that the writer has flushed. It does not admit a SWMR
///   pair.
/// - [`SwmrRead`](OpenIntent::SwmrRead) rejects a mismatched pair (one bit without the other).
///   Both bits mark a live SWMR writer, and neither marks a quiescent file.
///
/// `target` does not affect the allow-or-reject decision, which depends only on the superblock
/// flags and `intent`. It determines how the diagnostic identifies the file and which recovery
/// options the error reports.
///
/// # Superblock versions
///
/// The check applies only to superblock version 3, matching libhdf5. The C library raises the
/// write bit on version 0, 1, and 2 files without checking it on open, so checking older versions
/// would reject files `H5Fopen` accepts. Both paths in this crate that raise a status flag
/// require a version 3 superblock: SWMR writing requires version 3 in both libraries (see
/// `File::open_swmr_writer`), and page buffering rejects older superblock versions.
///
/// # Errors
///
/// Returns [`Error::FileMarkedInUse`] if `superblock` is version 3 and its status flags are
/// incompatible with `intent`.
pub fn check_status_flags(
    superblock: &Superblock,
    intent: OpenIntent,
    target: OpenTarget<'_>,
) -> Result<(), Error> {
    if superblock.version() != SuperblockVersion::Three {
        return Ok(());
    }
    let flags = superblock.consistency_flags();
    let write = flags.contains(WRITE_ACCESS);
    let swmr = flags.contains(SWMR_WRITE_ACCESS);
    // Format the whole condition per arm: "marked open for write" describes two
    // of the three, and reporting the SWMR-read mismatch that way would misname
    // the case where only the SWMR bit is set.
    let reason = match intent {
        OpenIntent::Write if write || swmr => format!(
            "the superblock marks the file as open for write (status flags {flags:#04x}), so \
             another writer holds it. Open it read-only, or — if a writer exited without \
             closing the file — clear the flag with File::clear_status_flags",
            flags = flags.bits(),
        ),
        // Check the opt-in inside the arm to keep the flag rule and the
        // snapshot override in one place.
        OpenIntent::Read(policy) if write || swmr => {
            if policy == WriteMarkPolicy::AllowSnapshot && !swmr {
                return Ok(());
            }
            format!(
                "the superblock marks the file as open for write (status flags {flags:#04x}), so \
                 a snapshot read is not safe. {}",
                target.read_recovery(swmr),
                flags = flags.bits(),
            )
        }
        OpenIntent::SwmrRead if write != swmr => format!(
            "the superblock's status flags disagree ({flags:#04x}): a SWMR reader needs a SWMR \
             writer (both the write and SWMR-write bits) or a quiescent file (neither). Clear \
             them with File::clear_status_flags if a writer exited without closing the file",
            flags = flags.bits(),
        ),
        _ => return Ok(()),
    };
    Err(Error::FileMarkedInUse(format!("{target}: {reason}.")))
}

/// Clears the status flags in `path` and updates the superblock checksum.
///
/// Version 0 and 1 superblocks are left unchanged. [`check_status_flags`] checks version 3,
/// and the serializer supports versions 2 and 3.
///
/// # Errors
///
/// Returns [`Error::FileLocked`], [`Error::Io`], or [`Error::Format`] under the conditions
/// documented by `File::clear_status_flags`.
#[cfg(feature = "fs")]
pub fn clear_status_flags_at(path: &Path) -> Result<(), Error> {
    // With locking enabled, a conflicting lock prevents clearing flags. A SWMR writer runs
    // without a lock, so the caller must ensure that it has stopped.
    let mut file = open_exclusive(path, FileLocking::Enabled)?;
    let len = file.refresh_len().map_err(Error::Io)?;
    let probe = ProbingSource::new(&file, len);
    let LocatedSuperblock {
        address,
        superblock: mut sb,
        ..
    } = probe.finish(superblock::read(&SourceReader::new(&probe)).map_err(Error::from))?;
    if matches!(
        sb.version(),
        SuperblockVersion::Zero | SuperblockVersion::One
    ) {
        // `check_status_flags` ignores the flags in versions 0 and 1. `write::Superblock`
        // writes versions 2 and 3.
        return Ok(());
    }
    if sb.consistency_flags().is_empty() {
        return Ok(());
    }
    sb.set_consistency_flags(SuperblockStatusFlags::new())?;
    let mut bytes = [0; write::Superblock::MAX_ENCODED_SIZE];
    let len = write::Superblock::new(&sb)?.write_into(&mut bytes)?;
    file.write_all_at(address.get(), &bytes[..len])
        .map_err(Error::Io)?;
    file.sync_data().map_err(Error::Io)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::format;
    #[cfg(feature = "fs")]
    use alloc::string::String;
    use alloc::string::ToString;
    #[cfg(feature = "fs")]
    use alloc::vec::Vec;
    #[cfg(feature = "fs")]
    use std::io;

    use hdf5_pure_core::__private::{SuperblockFields, SuperblockStatus, SuperblockStatusFlagsExt};
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::EofAddress;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::RelativeAddress;
    #[cfg(feature = "fs")]
    use hdf5_pure_format::__private::Encode;
    #[cfg(feature = "fs")]
    use test_util_hdf5::assertion::StatusOpen;

    use super::*;
    #[cfg(feature = "fs")]
    use crate::{File, FileBuilder};

    #[test]
    fn default_is_enabled() {
        assert_eq!(FileLocking::default(), FileLocking::Enabled);
    }

    #[cfg(feature = "fs")]
    #[rstest::rstest]
    #[case::enabled(FileLocking::Enabled, LockMode::Enabled)]
    #[case::disabled(FileLocking::Disabled, LockMode::Disabled)]
    #[case::best_effort(FileLocking::BestEffort, LockMode::BestEffort)]
    fn lock_mode_from_file_locking_maps_each_variant(
        #[case] policy: FileLocking,
        #[case] expected: LockMode,
    ) {
        assert_eq!(LockMode::from(policy), expected);
    }

    #[cfg(feature = "fs")]
    #[test]
    fn map_lock_error_preserves_contention_message_and_io_cause() {
        let path = Path::new("sample.h5");
        assert_file_locked(map_lock_error(LockError::WouldBlock, path), path);

        let mapped = map_lock_error(LockError::Io(io::Error::from_raw_os_error(13)), path);
        let Error::Io(io_error) = mapped else {
            panic!("expected Error::Io, got {mapped:?}");
        };
        assert_eq!(io_error.raw_os_error(), Some(13));
    }

    #[cfg(feature = "fs")]
    #[test]
    fn acquire_exclusive_reports_file_locked_on_contending_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("locked.h5");
        let first = FileBackend::create(&path).unwrap();
        let second = FileBackend::open_rw(&path).unwrap();

        first.try_lock_exclusive(LockMode::Enabled).unwrap();
        let err = acquire_exclusive(&second, FileLocking::Enabled, &path).unwrap_err();
        assert_file_locked(err, &path);
        drop(second);
        drop(first);
    }

    /// Returns a minimal superblock with `version` and `flags`. Every other field is
    /// irrelevant to the status-flag rules.
    fn flagged(version: SuperblockVersion, flags: SuperblockStatusFlags) -> Superblock {
        SuperblockFields {
            status: SuperblockStatus::new(version, flags).unwrap(),
            offset_size: OffsetWidth::Eight,
            length_size: LengthWidth::Eight,
            base_address: BaseAddress::ZERO,
            eof_address: EofAddress::new(0),
            root_group_address: RelativeAddress::ZERO,
            group_leaf_node_k: None,
            group_internal_node_k: None,
            indexed_storage_internal_node_k: None,
            free_space_address: None,
            driver_info_address: None,
            superblock_extension_address: None,
            checksum: None,
        }
        .build()
    }

    /// A snapshot read under the default policy, which is what every rule
    /// below is stated against unless it selects the opt-in.
    const READ: OpenIntent = OpenIntent::Read(WriteMarkPolicy::Refuse);

    #[rstest::rstest]
    #[case::unmarked(0x00, [true, true, true, true])]
    #[case::write_mark(0x01, [false, false, true, false])]
    #[case::swmr_mark_without_write(0x04, [false, false, false, false])]
    #[case::write_and_swmr_marks(0x05, [false, false, false, true])]
    #[case::unrelated_low_bit(0x02, [true, true, true, true])]
    #[case::write_mark_with_high_bit(0x81, [false, false, true, false])]
    #[case::swmr_mark_with_high_bit(0x84, [false, false, false, false])]
    #[case::all_bits(0xFF, [false, false, false, true])]
    fn status_flags_follow_the_version_and_open_intent(
        #[case] bits: u32,
        #[case] allowed: [bool; 4],
        #[values(
            SuperblockVersion::Zero,
            SuperblockVersion::One,
            SuperblockVersion::Two,
            SuperblockVersion::Three
        )]
        version: SuperblockVersion,
        #[values((OpenIntent::Write, 0), (READ, 1), (OpenIntent::Read(WriteMarkPolicy::AllowSnapshot), 2), (OpenIntent::SwmrRead, 3))]
        (intent, index): (OpenIntent, usize),
    ) {
        let flags = hdf5_pure_core::__private::superblock_status_flags(bits);
        let result = check_status_flags(&flagged(version, flags), intent, OpenTarget::SOURCE);
        if version != SuperblockVersion::Three || allowed[index] {
            result.unwrap();
        } else {
            assert_source_status_error(result.unwrap_err(), flags, intent);
        }
    }

    #[rstest::rstest]
    #[case::swmr_source(SuperblockStatusFlags::swmr_write_marked())]
    #[case::write_mark_source(SuperblockStatusFlags::write_marked())]
    fn a_marked_source_read_reports_complete_recovery(#[case] flags: SuperblockStatusFlags) {
        let error = check_status_flags(
            &flagged(SuperblockVersion::Three, flags),
            READ,
            OpenTarget::SOURCE,
        )
        .unwrap_err();
        assert_read_status_error(error, flags, None);
    }

    #[cfg(feature = "fs")]
    #[rstest::rstest]
    #[case::swmr_path_d(SuperblockStatusFlags::swmr_write_marked(), Path::new("d.h5"))]
    #[case::write_mark_path(SuperblockStatusFlags::write_marked(), Path::new("buffered.h5"))]
    #[case::swmr_path_swmr(SuperblockStatusFlags::swmr_write_marked(), Path::new("swmr.h5"))]
    fn a_marked_path_read_reports_complete_recovery(
        #[case] flags: SuperblockStatusFlags,
        #[case] path: &Path,
    ) {
        let error = check_status_flags(
            &flagged(SuperblockVersion::Three, flags),
            READ,
            OpenTarget::path(path),
        )
        .unwrap_err();
        assert_read_status_error(error, flags, Some(&path.display().to_string()));
    }

    #[cfg(feature = "fs")]
    #[test]
    fn a_flagged_v2_file_still_opens() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v2.h5");
        write_file_with(
            &path,
            SuperblockVersion::Two,
            SuperblockStatusFlags::swmr_write_marked(),
        );

        let file = File::open(&path).expect("a v2 file's status flags are not checked");
        assert_eq!(
            file.superblock().consistency_flags(),
            SuperblockStatusFlags::swmr_write_marked()
        );
    }

    #[cfg(feature = "fs")]
    #[test]
    fn the_swmr_writer_rejects_a_superblock_the_gate_skips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v2.h5");
        write_file_with(&path, SuperblockVersion::Two, SuperblockStatusFlags::new());

        let err = File::open_swmr_writer(&path).expect_err("SWMR writing requires a v3 superblock");
        assert!(
            matches!(
                err,
                Error::SwmrAppendUnsupported(
                    "SWMR writing requires a latest-format file (v3 superblock) with no userblock and no persisted free-space"
                )
            ),
            "{err:?}"
        );
        let bytes = std::fs::read(&path).unwrap();
        let off =
            usize::try_from(superblock::read(bytes.as_slice()).unwrap().address.get()).unwrap();
        assert_eq!(
            bytes[off + 11],
            0,
            "a refused writer must not have flagged the file on its way out"
        );
    }

    #[cfg(feature = "fs")]
    #[test]
    fn a_swmr_reader_rejects_write_access_without_the_swmr_bit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("half.h5");
        write_file_with(
            &path,
            SuperblockVersion::Three,
            SuperblockStatusFlags::write_marked(),
        );

        let err =
            File::open_swmr(&path).expect_err("a SWMR reader needs a SWMR writer, not a plain one");
        assert_status_error(
            err,
            SuperblockStatusFlags::write_marked(),
            StatusOpen::SwmrRead(&path),
        );
        assert_status_error(
            File::open(&path).unwrap_err(),
            SuperblockStatusFlags::write_marked(),
            StatusOpen::Read(&path),
        );

        write_file_with(
            &path,
            SuperblockVersion::Three,
            SuperblockStatusFlags::swmr_write_marked(),
        );
        let file = File::open_swmr(&path).unwrap();
        assert_eq!(file.root().datasets().unwrap(), Vec::<String>::new());
    }

    fn assert_source_status_error(error: Error, flags: SuperblockStatusFlags, intent: OpenIntent) {
        let bits = flags.bits();
        let reason = match intent {
            OpenIntent::Read(_) => {
                assert_read_status_error(error, flags, None);
                return;
            }
            OpenIntent::Write => format!(
                "a byte source: the superblock marks the file as open for write (status flags {bits:#04x}), so another writer holds it. Open it read-only, or — if a writer exited without closing the file — clear the flag with File::clear_status_flags."
            ),
            OpenIntent::SwmrRead => format!(
                "a byte source: the superblock's status flags disagree ({bits:#04x}): a SWMR reader needs a SWMR writer (both the write and SWMR-write bits) or a quiescent file (neither). Clear them with File::clear_status_flags if a writer exited without closing the file."
            ),
        };
        let Error::FileMarkedInUse(actual) = error else {
            panic!("expected FileMarkedInUse, got {error:?}");
        };
        assert_eq!(actual, reason);
    }

    #[cfg(feature = "fs")]
    fn assert_file_locked(error: Error, path: &Path) {
        let Error::FileLocked(actual) = error else {
            panic!("expected FileLocked, got {error:?}");
        };
        assert_eq!(
            actual,
            format!(
                "{}: file is already locked by another process. If a previous writer crashed, \
                 the OS lock is released automatically (try again); leftover on-disk status flags \
                 can be cleared with File::clear_status_flags. Set HDF5_USE_FILE_LOCKING=FALSE or \
                 pass FileLocking::Disabled to bypass locking.",
                path.display()
            )
        );
    }

    fn assert_read_status_error(error: Error, flags: SuperblockStatusFlags, path: Option<&str>) {
        let printed = error.to_string();
        let Error::FileMarkedInUse(actual) = error else {
            panic!("expected FileMarkedInUse, got {error:?}");
        };
        let swmr = flags.contains(SuperblockStatusFlag::SwmrWriteAccess);
        let target = path.unwrap_or("a byte source");
        let recovery = match (path.is_some(), swmr) {
            (true, true) => {
                "Use File::open_swmr to follow a live SWMR writer, or File::from_bytes to read the bytes as they stand; if a writer exited without closing the file, clear the flag with File::clear_status_flags"
            }
            (false, true) => {
                "Use File::from_bytes to read the bytes as they stand; following a live writer with File::open_swmr, and clearing a flag a writer left behind with File::clear_status_flags, both need a filesystem path"
            }
            (true, false) => {
                "No SWMR writer holds it, so no reader can follow it as one. Pass FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot) to read it as it stands, which is a consistent snapshot once the writer has called File::sync or closed the file, or use File::from_bytes to read the bytes as they stand; if a writer exited without closing the file, clear the flag with File::clear_status_flags"
            }
            (false, false) => {
                "No SWMR writer holds it, so no reader can follow it as one. Pass FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot) to read it as it stands, which is a consistent snapshot once the writer has called File::sync or closed the file, or use File::from_bytes to read the bytes as they stand; clearing a flag a writer left behind with File::clear_status_flags needs a filesystem path"
            }
        };
        let expected = format!(
            "{target}: the superblock marks the file as open for write (status flags {:#04x}), so a snapshot read is not safe. {recovery}.",
            flags.bits()
        );
        assert_eq!(actual, expected);
        assert_eq!(printed, format!("file is marked in use: {expected}"));
    }

    #[cfg(feature = "fs")]
    fn write_file_with(path: &Path, version: SuperblockVersion, flags: SuperblockStatusFlags) {
        let mut bytes = FileBuilder::new().finish().unwrap();
        let LocatedSuperblock {
            address,
            superblock: mut sb,
            ..
        } = superblock::read(bytes.as_slice()).unwrap();
        let off = usize::try_from(address.get()).unwrap();
        assert_eq!(
            sb.version(),
            SuperblockVersion::Three,
            "this writer emits a v3 superblock"
        );
        sb.set_version(version).unwrap();
        sb.set_consistency_flags(flags).unwrap();
        let patched = write::Superblock::new(&sb).unwrap().to_bytes().unwrap();
        bytes[off..off + patched.len()].copy_from_slice(&patched);
        std::fs::write(path, &bytes).unwrap();
    }

    #[cfg(feature = "fs")]
    fn assert_status_error(error: Error, flags: SuperblockStatusFlags, open: StatusOpen<'_>) {
        let printed = error.to_string();
        let Error::FileMarkedInUse(actual) = error else {
            panic!("expected FileMarkedInUse, got {error:?}");
        };
        let expected = open.message(flags);
        assert_eq!(actual, expected);
        assert_eq!(printed, format!("file is marked in use: {expected}"));
    }
}
