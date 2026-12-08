//! Filesystem storage, locking, and durability interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::borrowed_handle::BorrowedHandle;
pub use crate::deferred_file_writer::DeferredFileWriter;
pub use crate::file::open_read;
pub use crate::file::open_read_seek;
pub use crate::file::open_read_write;
pub use crate::file::read_all_from_start;
pub use crate::file::read_file;
pub use crate::file::read_mirror;
pub use crate::file::write_file;
pub use crate::file_backend::FileBackend;
pub use crate::lock::LockError;
pub use crate::lock::LockMode;
pub use crate::lock::try_lock_exclusive;
