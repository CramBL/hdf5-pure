//! Editing-session image adapters and re-exports from `hdf5-pure-fs` and `hdf5-pure-io`.
//!
//! [`PersistedHandle`] borrows an [`OsFile`] to read persisted free-space managers while opening
//! an editing session. [`OsFile`] and [`BorrowedHandle`] are re-exported from `hdf5-pure-fs`.
//! [`ByteStore`], [`FileImage`], [`MirrorImage`], [`HandleImage`], [`BufferedWrites`],
//! [`WriteBuffering`], and [`ImageError`] are re-exported from `hdf5-pure-io`.

#[cfg(test)]
mod logged;
#[cfg(test)]
mod observations;
mod persisted;
#[cfg(test)]
mod test_doubles;
#[cfg(test)]
mod tests;

pub(crate) use hdf5_pure_fs::__private::BorrowedHandle;
pub(crate) use hdf5_pure_fs::__private::OsFile;
#[cfg(any(test, doc))]
pub(crate) use hdf5_pure_io::__private::BufferedWrites;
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
