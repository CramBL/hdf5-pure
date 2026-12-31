//! Path-backed repack entry points: [`repack`] and [`repack_to_path`].

use std::path::Path;

use super::RepackOptions;
use crate::error::Error;
#[cfg(doc)]
use crate::error::FormatError;
use crate::reader::File;

/// Repacks `src` into a file at `dst`, applying `options`.
///
/// Reads every object of `src` not excluded by [`RepackOptions::drop_path`] and
/// writes them into a fresh, compact file at `dst`, replacing any file already there. On success
/// `dst` is a normal HDF5 file holding the surviving objects, allocated under the destination
/// file-space settings.
///
/// Preserves the source's recorded effective file-space settings by default, including
/// persistence. [`RepackOptions::with_file_space_settings`] selects a different output policy.
/// Retains each group's link thresholds and stored entry estimates when reconstructing its header.
///
/// Fidelity checks and destination layout planning run before output. An
/// [`Error::RepackUnsupported`] for an object or drop path is reported before bytes are written
/// to `dst`. The writer rereads object metadata during emission and streams eligible encoded
/// chunks from `src`.
///
/// The writer opens `dst` when the first byte is ready, takes an exclusive lock on it, and then
/// truncates it. An error before the first byte, or a lock that another handle holds, leaves an
/// existing `dst` unchanged. An I/O error reading the source or writing the destination after the
/// truncation leaves a partial `dst` and loses the previous contents.
///
/// See [`Error::RepackUnsupported`] for the objects that cannot be reproduced
/// faithfully.
///
/// `src` is opened for streaming reads under the shared lock of [`File::open`](crate::File::open).
/// A file whose superblock marks it as held by a writer is rejected with
/// [`Error::FileMarkedInUse`], since repacking a file a writer is still growing would capture a
/// torn view. Clear a flag a stopped writer left with
/// [`File::clear_status_flags`](crate::File::clear_status_flags) before repacking. Clearing the
/// flags does not guarantee data integrity.
///
/// The source's object headers are parsed read-only by default, so a message of a
/// type this crate cannot name that only a decoder with write access must
/// understand is read past, and `repack` writes the object into `dst` without it,
/// wherever the message sits. `h5repack` opens its input read-only as well and
/// rebuilds a group or a named datatype, so both tools drop such a message from
/// those headers. A dataset that `h5repack` copies with `H5Ocopy` keeps the message
/// in the output (`h5repack_copy.c` and `H5Ocopy.c`, HDF5 2.2.0).
///
/// [`RepackOptions::reject_unknown_messages_only_a_writer_must_understand`] parses
/// them as a writer does, so such a message is reported as
/// [`FormatError::UnsupportedMessage`] before any byte reaches `dst`.
///
/// # Errors
///
/// Returns [`Error::RepackUnsupported`] if `dst` is the file `src`, also through a symbolic link,
/// a hard link, or another spelling of the path, before the writer touches `dst`. Returns
/// [`Error::FileLocked`] if another handle holds a conflicting lock on `src`, such as that of a
/// file open for editing, or on `dst`, such as the shared lock of
/// [`File::open`](crate::File::open). Returns
/// [`Error::RepackUnsupported`] if an object of `src` cannot be reproduced faithfully, if
/// a drop path matches no link, or if, after the drop paths, an object of `src` has more than one
/// path, through an alias or a cycle, since a repack writes each object at one path. Returns
/// [`Error::TraversalLimitExceeded`] if `src` reaches more than 16,777,216 objects or hard links,
/// or if, after the drop paths, `src` nests groups more than 128 levels deep.
/// Returns [`Error::RepackUnsupported`] for group link filters, including those configured on
/// compact groups before dense storage is allocated, or embedded variable-length references in
/// a source with two- or four-byte addresses. Returns [`Error::Format`] containing
/// [`FormatError::InvalidLinkName`] if any drop path in `options` contains a NUL byte, or
/// [`FormatError::LibverTooOldForContent`] if explicit bounds cannot represent retained content.
///
/// # Platform-specific behavior
///
/// `repack` recognizes `src` as `dst` on Unix and Windows. On another platform, or on a Windows
/// file system whose file identifiers are unusable, `repack` accepts a `dst` that is `src`, and
/// truncating it removes data the writer has yet to read.
pub fn repack<P: AsRef<Path>, Q: AsRef<Path>>(
    src: P,
    dst: Q,
    options: &RepackOptions,
) -> Result<(), Error> {
    // Read source metadata and payloads on demand.
    let source = File::open_with_access_mode(src.as_ref(), options.source_access_mode())?;
    repack_to_path(&source, dst, options)
}

/// Repacks the open file `source` into a file at `path`, applying `options`.
///
/// Does what [`repack`](fn@repack) does for a source the caller has already opened, replacing
/// any file already at `path`.
///
/// The caller must keep source contents unchanged during planning and emission. An edit during
/// planning leaves an existing `path` unchanged. An edit during emission can leave a file at
/// `path` that is incomplete or mixes two versions of the source, in place of its previous
/// contents.
///
/// `repack_to_path` cannot recognize `path` as the file that the
/// [`Source`](hdf5_pure_core::Source) of a [`File::from_source`] handle reads. Truncating `path`
/// then removes data the writer has yet to read.
///
/// # Errors
///
/// Returns [`Error::RepackUnsupported`] if `source` was opened from a path and `path` reaches the
/// same file, also through a symbolic link, a hard link, or another spelling. Returns
/// [`Error::FileLocked`] if another handle holds a conflicting lock on `path`, such as the shared
/// lock of [`File::open`](crate::File::open), and the errors of
/// [`repack_into`](super::repack_into).
///
/// Returns [`Error::RepackSourceChanged`] if `source` is edited during the repack. If opening,
/// writing, or flushing `path` fails, that error is returned, even if the source was edited.
///
/// # Platform-specific behavior
///
/// Where [`repack`](fn@repack) accepts a `dst` that is `src`, `repack_to_path` accepts a `path`
/// that reaches the file `source` was opened from.
pub fn repack_to_path(
    source: &File,
    path: impl AsRef<Path>,
    options: &RepackOptions,
) -> Result<(), Error> {
    super::check_source_access_mode(source, options)?;
    super::repack_unchanged_source(source, options, |plan| plan.write(path, source.identity()))
}
