//! Mutable byte images, write buffering, and zero emission for editing sessions.
//!
//! [`ByteStore`] is the backing-store interface for positioned reads, writes, resizing, and
//! durability barriers. [`FileImage`] extends [`Source`](hdf5_pure_core::Source) with mutations,
//! implemented by [`MirrorImage`] with a whole-file memory buffer and by [`HandleImage`] with
//! positioned store reads and a bounded metadata cache.
//!
//! Both backings route writes through [`BufferedWrites`], which coalesces adjacent writes and
//! joins runs sharing a dirty page on flush according to [`WriteBuffering`]. [`zeros`] emits
//! zero-filled ranges through a bounded scratch buffer.

mod buffer;
mod file_image;
mod handle;
mod mirror;
mod store;
pub mod zeros;

pub use self::buffer::BufferedWrites;
pub use self::buffer::WriteBuffering;
pub use self::file_image::FileImage;
pub use self::handle::HandleImage;
pub use self::mirror::MirrorImage;
pub use self::store::ByteStore;
pub use self::store::ImageError;
pub use self::store::checked_range_end;
pub use self::store::read_bounded;

#[cfg(test)]
mod tests;
