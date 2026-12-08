//! File-image re-exports from `hdf5-pure-fs` and `hdf5-pure-io`, with the [`PersistedHandle`]
//! adapter.
//!
//! [`PersistedHandle`] borrows a [`FileBackend`] to read persisted free-space managers while opening
//! an editing session.

#[cfg(test)]
mod logged;
mod persisted;
#[cfg(test)]
mod test_doubles;
#[cfg(test)]
mod tests;

pub(crate) use hdf5_pure_fs::__private::BorrowedHandle;
pub(crate) use hdf5_pure_fs::__private::FileBackend;
pub(crate) use hdf5_pure_io::__private::ByteStore;
pub(crate) use hdf5_pure_io::__private::FileImage;
pub(crate) use hdf5_pure_io::__private::HandleImage;
pub(crate) use hdf5_pure_io::__private::ImageError;
pub(crate) use hdf5_pure_io::__private::MirrorImage;
pub(crate) use hdf5_pure_io::__private::WriteBuffering;

#[cfg(test)]
pub(crate) use self::logged::LoggedStore;
pub(crate) use self::persisted::PersistedHandle;
#[cfg(test)]
pub(crate) use self::test_doubles::{CountingImage, SourceOnlyImage, TornWriteImage};
