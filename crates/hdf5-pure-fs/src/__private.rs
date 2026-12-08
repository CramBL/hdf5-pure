//! Filesystem storage, locking, and durability interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::borrowed_handle::BorrowedHandle;
pub use crate::deferred_file_writer::DeferredFileWriter;
pub use crate::file_backend::FileBackend;
pub use crate::lock::LockError;
pub use crate::lock::LockMode;
pub use crate::lock::try_lock_exclusive;
