//! Mutable byte images for editing sessions: [`ByteStore`], [`FileImage`], and their backings.
//!
//! [`ByteStore`] abstracts positioned reads, writes, resizing, and durability barriers over a
//! backing store. [`FileImage`] extends [`Source`](crate::source::Source) with the operations an
//! editing session uses to read and mutate an image. [`MirrorImage`] keeps a whole-file buffer in
//! memory beside the store, and [`HandleImage`] serves positioned reads directly from the store
//! through a bounded metadata cache.
//!
//! # The end-of-file cursor
//!
//! [`Source::len`](crate::source::Source::len) reports the image's end-of-file.
//! [`FileImage::append`] writes bytes at that offset and extends it by `bytes.len()`. Callers
//! compute interior addresses against `len()` before appending, so `append` writes bytes without
//! padding.
//!
//! # Buffered writes
//!
//! Both [`MirrorImage`] and [`HandleImage`] issue writes to their [`ByteStore`] through
//! [`BufferedWrites`], which merges adjacent writes and joins runs sharing a dirty page on flush
//! when buffering is enabled. New images start in [`WriteBuffering::Unbuffered`], and callers
//! configure [`WriteBuffering`] to control when buffered writes reach the backing store.

mod buffer;
mod file_image;
mod handle;
#[cfg(all(test, feature = "std"))]
mod logged;
mod mirror;
#[cfg(all(test, feature = "std"))]
mod observations;
#[cfg(feature = "std")]
mod os_file;
#[cfg(feature = "std")]
mod persisted;
mod store;
#[cfg(all(test, feature = "std"))]
mod test_doubles;
#[cfg(test)]
mod tests;
pub(crate) mod zeros;

#[cfg(any(test, doc))]
pub(crate) use self::buffer::BufferedWrites;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use self::buffer::WriteBuffering;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use self::file_image::FileImage;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use self::handle::HandleImage;
#[cfg(all(test, feature = "std"))]
pub(crate) use self::logged::LoggedStore;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use self::mirror::MirrorImage;
#[cfg(feature = "std")]
pub(crate) use self::os_file::OsFile;
#[cfg(feature = "std")]
pub(crate) use self::persisted::BorrowedHandle;
#[cfg(all(doc, feature = "std"))]
pub(crate) use self::persisted::PersistedHandle;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use self::store::ByteStore;
#[cfg(any(feature = "std", test, doc))]
pub(crate) use self::store::ImageError;
#[cfg(all(test, feature = "std"))]
pub(crate) use self::test_doubles::{CountingImage, SourceOnlyImage, TornWriteImage};
