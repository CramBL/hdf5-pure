//! Filesystem storage, locking, and durability interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::file_backend::FileBackend;
pub use crate::file_identity::FileIdentity;
pub use crate::lock::LockError;
pub use crate::lock::LockMode;
pub use crate::lock::try_lock_exclusive;
pub use crate::regular_file::is_regular_file;
