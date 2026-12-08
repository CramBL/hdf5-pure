//! Filesystem adapters for editing images and re-exports of the portable image types from
//! `hdf5-pure-io`.
//!
//! [`OsFile`] implements [`ByteStore`] over [`std::fs::File`], and [`BorrowedHandle`] and
//! [`PersistedHandle`] borrow an [`OsFile`] while opening an editing session. [`ByteStore`],
//! [`FileImage`], [`MirrorImage`], [`HandleImage`], [`BufferedWrites`], [`WriteBuffering`], and
//! [`ImageError`] are re-exported from `hdf5-pure-io`.

#[cfg(test)]
mod logged;
#[cfg(test)]
mod observations;
mod os_file;
mod persisted;
#[cfg(test)]
mod test_doubles;
#[cfg(test)]
mod tests;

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
pub(crate) use self::os_file::OsFile;
pub(crate) use self::persisted::BorrowedHandle;
#[cfg(doc)]
pub(crate) use self::persisted::PersistedHandle;
#[cfg(test)]
pub(crate) use self::test_doubles::{CountingImage, SourceOnlyImage, TornWriteImage};
