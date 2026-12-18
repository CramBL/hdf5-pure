//! Stored chunks that can outlive the file they came from.

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::num::NonZeroU32;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::Datatype;
use hdf5_pure_data::__private as read_execution;
use hdf5_pure_data::__private::{ChunkedReadGeometry, FillPattern, RawReadSpec};
use hdf5_pure_filter::__private::FilterScratch;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_metadata::__private::chunk_index::ChunkFiltering;

use super::{Backend, Dataset, FileInner};
use crate::error::{Error, FormatError};
use crate::filter_pipeline::FilterPipeline;
use crate::layout_info::Chunk;
use crate::source::OriginalSource;

impl Dataset {
    /// Lists reads of allocated chunks in the same index order as [`Self::chunks`].
    ///
    /// Collects metadata for all allocated chunks without fetching their payloads. Select or sort
    /// requests by [`ChunkRead::chunk`], then call [`ChunkRead::read`] to fetch a payload.
    /// Unallocated chunks have no request. The source must stay unchanged until the last read.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for a non-chunked dataset, an editing session or a single-writer
    /// multiple-reader session. These sessions can invalidate an outstanding chunk address.
    /// Propagates errors reading the dataset metadata or index.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_engine::{File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.create_dataset("d").with_data(&[1_i32, 2, 3, 4])
    ///     .with_chunks(&[2]).with_shuffle();
    /// let file = File::from_bytes(builder.finish()?)?;
    /// let dataset = file.dataset("d")?;
    /// let mut reads: Vec<_> = dataset.chunk_reads()?.collect();
    /// reads.sort_by_key(|read| read.chunk().address().get());
    /// for read in reads {
    ///     let stored = read.read()?;
    ///     assert_eq!(stored.decode()?.len(), 8);
    /// }
    /// # Ok::<(), hdf5_pure_engine::Error>(())
    /// ```
    pub fn chunk_reads(&self) -> Result<impl ExactSizeIterator<Item = ChunkRead<'_>>, Error> {
        if !matches!(
            self.file.backend,
            Backend::Streaming(_) | Backend::InMemory(_)
        ) {
            return Err(FormatError::ChunkedReadError(
                "deferred chunk reads require a stable read-only file".into(),
            )
            .into());
        }
        let datatype = self.datatype()?;
        let dataspace = self.dataspace()?;
        let layout = self.read_layout()?;
        let pipeline = self.filter_pipeline_parsed()?;
        let spec = RawReadSpec::parse_with_offset_width(
            &layout,
            &dataspace,
            &datatype,
            pipeline.as_ref(),
            FillPattern::UNKNOWN,
            self.file.widths.offsets,
        )?;
        let geometry = ChunkedReadGeometry::parse(spec)?;
        let decoder = Arc::new(ChunkDecoder {
            dimensions: geometry.chunk_dims().to_vec(),
            expected: geometry.chunk_bytes(),
            element_size: spec.element_size()?,
            datatype,
            pipeline,
        });
        Ok(self.chunks()?.into_iter().map(move |chunk| ChunkRead {
            file: &self.file,
            chunk,
            decoder: Arc::clone(&decoder),
        }))
    }
}

/// A request bound to one allocated chunk of the file that supplied its index.
pub struct ChunkRead<'a> {
    file: &'a FileInner,
    chunk: Chunk,
    decoder: Arc<ChunkDecoder>,
}

impl ChunkRead<'_> {
    /// Returns the location and filter metadata without reading the payload.
    #[must_use]
    pub fn chunk(&self) -> &Chunk {
        &self.chunk
    }

    /// Fetches the stored bytes without decoding or populating the decoded chunk cache.
    ///
    /// # Errors
    ///
    /// Propagates errors if the stored range exceeds the platform or source bounds or the read fails.
    pub fn read(self) -> Result<StoredChunk, Error> {
        let length = self.chunk.storage_size().narrow::<usize>()?;
        let bytes = self.file.with_opened_source(|source| {
            source
                .physical_view()
                .read_bytes(self.chunk.address(), length)
        })?;
        Ok(StoredChunk {
            bytes,
            chunk: self.chunk,
            decoder: self.decoder,
        })
    }
}

/// An owned chunk ready to decode on another thread, even after the file closes.
pub struct StoredChunk {
    bytes: Vec<u8>,
    chunk: Chunk,
    decoder: Arc<ChunkDecoder>,
}

impl StoredChunk {
    /// Returns the chunk's location and filter metadata.
    #[must_use]
    pub fn chunk(&self) -> &Chunk {
        &self.chunk
    }

    /// Reverses the applied filters without accessing the source.
    ///
    /// Returns the whole chunk in row-major order and the stored datatype's byte order,
    /// including elements past the dataset edge.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if a filter fails or the decoded size differs from a whole chunk.
    pub fn decode(self) -> Result<Vec<u8>, Error> {
        let filtering = if self.chunk.filters().bypasses_pipeline() {
            ChunkFiltering::Unfiltered
        } else {
            ChunkFiltering::Filtered {
                filter_mask: self.chunk.filter_mask().raw_bits(),
            }
        };
        let decoder = &self.decoder;
        let context = read_execution::chunk_context_from_stored_datatype(
            &decoder.dimensions,
            &decoder.datatype,
            decoder.element_size,
        );
        Ok(read_execution::decode_chunk_with_expected_len(
            &mut FilterScratch::new(),
            Cow::Owned(self.bytes),
            decoder.pipeline.as_ref(),
            context,
            filtering,
            decoder.expected,
        )?
        .into_owned())
    }
}

/// Dataset metadata shared by all requests from one index walk.
struct ChunkDecoder {
    dimensions: Vec<u64>,
    expected: usize,
    element_size: NonZeroU32,
    datatype: Datatype,
    pipeline: Option<FilterPipeline>,
}
