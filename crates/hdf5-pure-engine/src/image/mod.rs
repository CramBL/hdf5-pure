//! File-image re-exports from `hdf5-pure-fs` and `hdf5-pure-io`, with the [`EditImage`] and
//! [`PersistedHandle`] adapters.
//!
//! [`EditImage`] adapts [`FileImage`] to [`crate::Error`], and [`PersistedHandle`] borrows a
//! [`StorageBackend`] to read persisted free-space managers while opening an editing session.

mod edit;
#[cfg(test)]
#[cfg(feature = "std")]
mod logged;
mod persisted;
#[cfg(test)]
#[cfg(feature = "std")]
mod test_doubles;
#[cfg(test)]
#[cfg(feature = "fs")]
mod tests;

#[cfg(feature = "fs")]
pub(crate) use hdf5_pure_fs::__private::FileBackend;
pub(crate) use hdf5_pure_io::__private::BufferedStorage;
#[cfg(any(doc, all(test, feature = "std")))]
pub(crate) use hdf5_pure_io::__private::FileImage;
#[cfg(test)]
pub(crate) use hdf5_pure_io::__private::InMemoryBackend;
pub(crate) use hdf5_pure_io::__private::ProbingSource;
pub(crate) use hdf5_pure_io::__private::StorageBackend;
#[cfg(all(test, feature = "std"))]
pub(crate) use hdf5_pure_io::__private::StorageError;
pub(crate) use hdf5_pure_io::__private::WriteBuffering;

pub use self::edit::EditImage;
#[cfg(all(test, feature = "std"))]
pub(crate) use self::logged::LoggedStore;
pub use self::persisted::PersistedHandle;
#[cfg(all(test, feature = "std"))]
pub(crate) use self::test_doubles::{
    CountingImage, FaultyImage, ImageFaults, OperationFault, SyncKind, TornWriteImage, WriteFault,
    WriteKind,
};
