//! Filesystem storage, locking, and durability interfaces shared with the workspace.
//!
//! This module sits outside the crate's compatibility guarantee and may change in any release.

pub use crate::error::FileError;
pub use crate::file_backend::FileBackend;
pub use crate::file_identity::FileIdentity;
pub use crate::file_input::read_file;
pub use crate::file_output::FileOutput;
pub use crate::lock::LockMode;
