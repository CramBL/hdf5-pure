//! Storage backends, mutable byte images, write buffering, and zero emission for editing sessions.
//!
//! [`StorageBackend`] is the backing-store interface for positioned reads, writes, resizing, and
//! durability barriers, with [`InMemoryBackend`] as an in-memory implementation. [`ProbingSource`]
//! adapts a borrowed [`StorageBackend`] to [`Source`](hdf5_pure_core::Source) while capturing
//! backend read errors. [`FileImage`] extends [`Source`](hdf5_pure_core::Source) with mutations,
//! implemented by [`BufferedStorage`] with positioned store reads and a bounded metadata cache.
//!
//! Writes go through [`BufferedWrites`], which coalesces adjacent writes and
//! joins runs sharing a dirty page on flush according to [`WriteBuffering`]. [`zeros`] emits
//! zero-filled ranges through a bounded scratch buffer.

mod buffer;
mod buffered_storage;
mod file_image;
mod in_memory;
mod probing_source;
mod storage;
pub mod zeros;

pub use self::buffer::BufferedWrites;
pub use self::buffer::WriteBuffering;
pub use self::buffered_storage::BufferedStorage;
pub use self::file_image::FileImage;
pub use self::in_memory::InMemoryBackend;
pub use self::probing_source::ProbingSource;
pub use self::storage::StorageBackend;
pub use self::storage::StorageError;
pub use self::storage::checked_range_end;
pub use self::storage::read_bounded;

#[cfg(test)]
mod tests;
