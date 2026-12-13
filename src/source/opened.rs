//! Borrowed original backends paired with their [`ImageFormat`].

use alloc::vec::Vec;

use hdf5_pure_core::MetadataBytes;

use crate::address::ImageFormat;
use crate::error::FormatError;

use super::{BytesSource, MetadataCacheStats, OriginalSource, Source};

/// A borrowed original backend paired with the format and address map of its owning image.
///
/// Reader dispatch and the write engine construct this value from the backend they own.
/// Reads preserve the backend's metadata ownership, physical ranges, and cache behavior.
#[derive(Clone, Copy)]
pub(crate) struct OpenedSource<'a> {
    backing: Backing<'a>,
    format: ImageFormat,
}

impl<'a> OpenedSource<'a> {
    /// Pairs a borrowed image slice with `format` and exposes it through
    /// [`OriginalSource::resident_bytes`].
    pub(crate) const fn from_bytes(bytes: &'a [u8], format: ImageFormat) -> Self {
        Self {
            backing: Backing::Bytes(BytesSource(bytes)),
            format,
        }
    }

    /// Pairs a borrowed [`Source`] with `format`.
    ///
    /// [`OriginalSource::resident_bytes`] returns [`None`] on the resulting source.
    pub(crate) const fn from_source(source: &'a dyn Source, format: ImageFormat) -> Self {
        Self {
            backing: Backing::Source(source),
            format,
        }
    }

    fn source(&self) -> &dyn Source {
        match &self.backing {
            Backing::Bytes(bytes) => bytes,
            Backing::Source(source) => *source,
        }
    }
}

impl OriginalSource for OpenedSource<'_> {
    fn format(&self) -> ImageFormat {
        self.format
    }

    fn resident_bytes(&self) -> Option<&[u8]> {
        match self.backing {
            Backing::Bytes(bytes) => Some(bytes.0),
            Backing::Source(_) => None,
        }
    }
}

impl Source for OpenedSource<'_> {
    fn len(&self) -> u64 {
        self.source().len()
    }
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.source().read_at(offset, buffer)
    }
    fn read_exact_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.source().read_exact_at(offset, length)
    }
    fn read_metadata_at(&self, offset: u64, length: usize) -> Result<Vec<u8>, FormatError> {
        self.source().read_metadata_at(offset, length)
    }
    fn read_metadata(&self, offset: u64, length: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.source().read_metadata(offset, length)
    }
    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.source().metadata_origin()
    }
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.source().metadata_cache_stats()
    }
    fn reset_metadata_cache_stats(&self) {
        self.source().reset_metadata_cache_stats();
    }
}

#[derive(Clone, Copy)]
enum Backing<'a> {
    Bytes(BytesSource<&'a [u8]>),
    Source(&'a dyn Source),
}
