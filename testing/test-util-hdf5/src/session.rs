//! Editing sessions for tests of file contents and editing behavior.
//!
//! These helpers select [`SyncPolicy::OnClose`], which skips intermediate filesystem
//! synchronization and synchronizes when the session closes. Tests of durability semantics select
//! [`SyncPolicy::Always`] explicitly through [`File::open_rw_with_options`].

use std::fs;
use std::path::Path;

use hdf5_pure_engine::{Error, File, FileAccessProperties, FileLocking, SyncPolicy};

/// Writes `template` to `path` and opens that copy with [`open_rw`].
///
/// # Errors
///
/// Returns [`Error::Io`] if the file cannot be written, or an error documented in [`open_rw`].
pub fn open_rw_copy(path: &Path, template: &[u8]) -> Result<File, Error> {
    fs::write(path, template)?;
    open_rw(path)
}

/// Opens a file for editing with [`SyncPolicy::OnClose`].
///
/// # Errors
///
/// Returns [`Error::Io`] if opening or reading fails, or another error documented in
/// [`File::open_rw`].
pub fn open_rw(path: &Path) -> Result<File, Error> {
    File::open_rw_with_options(
        path,
        FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
    )
}

/// Returns access properties for a page-buffered editing session.
///
/// The page buffer is one mebibyte. Locking is disabled so tests
/// can inspect the file while it is open; OS locks are mandatory on Windows and would otherwise
/// block that observation.
pub fn page_buffered() -> FileAccessProperties {
    FileAccessProperties::new()
        .with_sync_policy(SyncPolicy::OnClose)
        .with_locking(FileLocking::Disabled)
        .with_page_buffer_size(1 << 20)
}
