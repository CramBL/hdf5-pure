//! [`DatasetReader`], which reads a dataset's elements through one [`ReadSection`].

use alloc::string::String;
use alloc::vec::Vec;

use hdf5_pure_core::__private::DataspaceExt as _;
use hdf5_pure_core::__private::ElementCount;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::ReferenceKind;
use hdf5_pure_core::VlenStringReadOptions;
use hdf5_pure_data::__private::FillPattern;
use hdf5_pure_data::__private::RawReadSpec;
use hdf5_pure_data::__private::RawReadStorage;
use hdf5_pure_data::__private::ReadRegion;
use hdf5_pure_data::__private::RegionRequest;
use hdf5_pure_data::__private::{self as data, CheckedVlDescriptors, ElementDecoder};
use hdf5_pure_format::__private::VariableLengthDescriptor;
use hdf5_pure_format::__private::read;
use hdf5_pure_metadata::__private::global_heap;
use hdf5_pure_metadata::__private::global_heap::GlobalHeapPayload;

use super::Dataset;
use super::dataset_state::{DatasetState, StorageSettings};
use super::read_section::ReadSection;
use super::sync::Shared;
use crate::chunk_cache::CachePass;
use crate::chunked_read::{self, ChunkRead};
use crate::data_read;
use crate::edit::StagedMeta;
use crate::error::{Error, FormatError};
use crate::source::OriginalSource as _;
use crate::source::SourceReader;

impl Dataset {
    /// Calls `read` in one [`ReadSection`], again after a checksum mismatch on a SWMR reader.
    pub(crate) fn with_reader<R>(
        &self,
        mut read: impl FnMut(&DatasetReader<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.file.try_with_read_section(|section| {
            read(&DatasetReader {
                section,
                dataset: self,
                record: match self.staged_meta_in(section)? {
                    Some(meta) => DatasetRecord::Staged(meta),
                    None => DatasetRecord::Stored(self.resolve_in(section)?),
                },
            })
        })
    }

    pub(super) fn read_cached_whole_raw(&self) -> Result<CachedWholeRead<Vec<u8>>, Error> {
        self.with_kept_chunked_read(|_, spec| {
            Ok(chunked_read::read_chunked_data_from_cache(
                spec,
                &self.chunk_cache,
            )?)
        })
    }

    pub(super) fn read_cached_whole_decoded<T, D: ElementDecoder<T>>(
        &self,
    ) -> Result<CachedWholeRead<Vec<T>>, Error> {
        self.with_kept_chunked_read(|prepared, spec| {
            if prepared.whole_read_window_rows::<T, D>(spec)?.is_some() {
                return Ok(None);
            }
            let Some(bytes) = chunked_read::read_chunked_data_from_cache(spec, &self.chunk_cache)?
            else {
                return Ok(None);
            };
            Ok(Some(
                D::parse_decoder(prepared.datatype.datatype())?.decode_values(&bytes)?,
            ))
        })
    }

    pub(super) fn with_fallback_reader<R>(
        &self,
        state: Option<ImmutableDatasetState>,
        mut read: impl FnMut(&DatasetReader<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        match state {
            Some(ImmutableDatasetState(state)) if self.file.is_immutable_read_only() => self
                .file
                .with_read_section(|section| read(&DatasetReader::stored(self, section, state))),
            _ => self.with_reader(read),
        }
    }

    fn with_kept_chunked_read<R>(
        &self,
        read: impl FnOnce(PreparedReadView<'_>, &RawReadSpec<'_>) -> Result<Option<R>, Error>,
    ) -> Result<CachedWholeRead<R>, Error> {
        if !self.file.is_immutable_read_only()
            || !self.chunk_cache.index_cache_enabled()
            || !self.chunk_cache.data_cache_enabled()
        {
            return Ok(CachedWholeRead::Fallback(None));
        }
        if self.file.is_read_closed() {
            return Err(Error::FileClosed);
        }
        let Some(state) = self.state.load_at(self.file.content_revision()) else {
            return Ok(CachedWholeRead::Fallback(None));
        };
        if let Some(prepared) =
            PreparedReadView::from_kept_chunked(&state, self.file.widths.offsets)
            && let Some(values) = read(prepared, &prepared.spec()?)?
        {
            return Ok(CachedWholeRead::Hit(values));
        }
        Ok(CachedWholeRead::Fallback(Some(ImmutableDatasetState(
            state,
        ))))
    }
}

pub(super) enum CachedWholeRead<R> {
    Fallback(Option<ImmutableDatasetState>),
    Hit(R),
}

pub(super) struct ImmutableDatasetState(Shared<DatasetState>);

/// A dataset's staged creation or current header, with the section it was resolved in.
pub(crate) struct DatasetReader<'a> {
    pub(super) section: &'a ReadSection<'a>,
    dataset: &'a Dataset,
    record: DatasetRecord,
}

impl<'a> DatasetReader<'a> {
    /// Returns a reader of a dataset the file stores, whose header `state` is current in
    /// `section`.
    pub(super) const fn stored(
        dataset: &'a Dataset,
        section: &'a ReadSection<'a>,
        state: Shared<DatasetState>,
    ) -> Self {
        Self {
            section,
            dataset,
            record: DatasetRecord::Stored(state),
        }
    }

    pub(super) fn datatype(&self) -> Result<&Datatype, Error> {
        match &self.record {
            DatasetRecord::Staged(meta) => Ok(&meta.datatype),
            DatasetRecord::Stored(state) => {
                Ok(state.messages_in(self.section).datatype()?.datatype())
            }
        }
    }

    /// Returns the stored dataspace, or [`Error::NotCommitted`] for a staged dataset.
    pub(crate) fn dataspace(&self) -> Result<&Dataspace, Error> {
        self.state()?.messages_in(self.section).dataspace()
    }

    pub(super) fn with_prepared<R>(
        &self,
        read: impl FnOnce(PreparedReadView<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let state = self.state()?;
        let offset_width = self.section.format_widths().offsets;
        if let Some((datatype, dataspace, storage)) = state.kept_read_metadata() {
            return read(PreparedReadView {
                datatype,
                dataspace,
                storage,
                offset_width,
            });
        }
        self.with_decoded_prepared(state, offset_width, read)
    }

    pub(super) fn read_raw_bytes(&self) -> Result<Vec<u8>, Error> {
        self.with_prepared(|prepared| self.read_bytes(&prepared.spec()?))
    }

    pub(super) fn read_bytes(&self, spec: &RawReadSpec<'_>) -> Result<Vec<u8>, Error> {
        Ok(self
            .section
            .read_elements(spec, &self.dataset.chunk_cache)?)
    }

    pub(super) fn read_region_bytes(&self, region: &ReadRegion<'_>) -> Result<Vec<u8>, Error> {
        Ok(self
            .section
            .read_region(region, &self.dataset.chunk_cache, CachePass::LRU)?)
    }

    pub(crate) fn read_decoded<T, D: ElementDecoder<T>>(&self) -> Result<ElementRead<T>, Error> {
        self.with_prepared(|prepared| {
            let spec = prepared.spec()?;
            let Some((n0, rows)) = prepared.whole_read_window_rows::<T, D>(&spec)? else {
                let bytes = self.read_bytes(&spec)?;
                return Ok(prepared.into_stored(bytes));
            };
            let values = prepared.dataspace.element_count()?.to_usize()?;
            self.read_row_band_decoded::<T, D>(&spec, 0, n0, rows, values)
                .map(ElementRead::Decoded)
        })
    }

    pub(super) fn read_selection_decoded<T, D: ElementDecoder<T>>(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<ElementRead<T>, Error> {
        self.with_prepared(|prepared| {
            let spec = prepared.spec()?;
            let region = request.parse(&spec)?;
            let decoded_width = D::decoded_width(prepared.datatype.datatype());
            if let Some((start_row, end_row)) = region.row_span() {
                let storage = prepared.storage;
                let rows = super::typed_window_rows(
                    &storage.layout,
                    prepared.dataspace,
                    storage.element_size,
                )?
                .get();
                if end_row - start_row > rows && decoded_width == spec.element_size()?.get() {
                    let values = region.byte_len() / storage.element_size;
                    return self
                        .read_row_band_decoded::<T, D>(&spec, start_row, end_row, rows, values)
                        .map(ElementRead::Decoded);
                }
            }
            let bytes = self.read_region_bytes(&region)?;
            Ok(prepared.into_stored(bytes))
        })
    }

    /// Reads the bytes of the object references in this dataset, with the width of each.
    pub(super) fn read_object_references(&self) -> Result<(Vec<u8>, OffsetWidth), Error> {
        let Datatype::Reference(reference) = self.datatype()? else {
            return Err(FormatError::TypeMismatch {
                expected: "object reference",
                actual: "non-reference datatype",
            }
            .into());
        };
        match reference.kind() {
            ReferenceKind::Object => {}
            ReferenceKind::DatasetRegion => {
                return Err(FormatError::TypeMismatch {
                    expected: "object reference",
                    actual: "dataset region reference",
                }
                .into());
            }
            _ => {
                return Err(FormatError::TypeMismatch {
                    expected: "object reference",
                    actual: "non-object reference",
                }
                .into());
            }
        }
        let width = super::resolve_object_reference_width(
            reference.size(),
            self.section.format_widths().offsets,
        )?;
        let element_size = usize::from(width.get());
        let bytes = self.read_raw_bytes()?;
        if !bytes.len().is_multiple_of(element_size) {
            return Err(FormatError::DataSizeMismatch {
                expected: element_size,
                actual: bytes.len(),
            }
            .into());
        }
        Ok((bytes, width))
    }

    pub(super) fn read_vlen_descriptors(
        &self,
        options: VlenStringReadOptions,
    ) -> Result<CheckedVlDescriptors, Error> {
        let count = self.dataspace()?.element_count()?;
        data::check_vlen_element_limit(options, count)?;
        let bytes = self.read_raw_bytes()?;
        Ok(CheckedVlDescriptors::parse(
            &bytes,
            count,
            self.section.format_widths().offsets,
            options,
        )?)
    }

    pub(super) fn read_vlen_strings(
        &self,
        descriptors: &CheckedVlDescriptors,
    ) -> Result<Vec<String>, Error> {
        let mut strings = Vec::with_capacity(descriptors.len());
        self.visit_payloads(descriptors, 1, |payload| {
            strings.push(data::decode_vl_string_owned(payload.into_bytes()));
        })?;
        Ok(strings)
    }

    pub(super) fn read_vlen_objects(
        &self,
        descriptors: &CheckedVlDescriptors,
        element_size: usize,
    ) -> Result<Vec<data::VlByteObject>, Error> {
        let mut objects = Vec::with_capacity(descriptors.len());
        self.visit_payloads(descriptors, element_size, |payload| {
            objects.push(data::vl_byte_object(payload.into_bytes()));
        })?;
        Ok(objects)
    }

    pub(super) fn visit_payloads(
        &self,
        descriptors: &CheckedVlDescriptors,
        element_size: usize,
        visit: impl FnMut(GlobalHeapPayload),
    ) -> Result<(), Error> {
        Ok(global_heap::visit_descriptor_payloads(
            &SourceReader::new(self.section.source()),
            self.section.source().format(),
            descriptors.as_slice(),
            element_size,
            visit,
        )?)
    }

    pub(super) fn read_selected_strings(
        &self,
        request: RegionRequest<'_>,
    ) -> Result<ElementRead<String>, Error> {
        self.with_prepared(|prepared| {
            let bytes = self.read_region_bytes(&request.parse(&prepared.spec()?)?)?;
            if !data::is_vlen_string_datatype(prepared.datatype.datatype()) {
                return Ok(prepared.into_stored(bytes));
            }
            let offset_width = self.section.format_widths().offsets;
            let count = bytes.len() / VariableLengthDescriptor::serialized_size(offset_width);
            let descriptors = CheckedVlDescriptors::parse(
                &bytes,
                ElementCount::new(count as u64),
                offset_width,
                VlenStringReadOptions::default(),
            )?;
            self.read_vlen_strings(&descriptors)
                .map(ElementRead::Decoded)
        })
    }

    fn with_decoded_prepared<R>(
        &self,
        state: &DatasetState,
        offset_width: OffsetWidth,
        read: impl FnOnce(PreparedReadView<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let messages = state.messages_in(self.section);
        let datatype = messages.datatype()?;
        let dataspace = messages.dataspace()?;
        state.with_storage(&messages, self.section, |storage| {
            read(PreparedReadView {
                datatype,
                dataspace,
                storage,
                offset_width,
            })
        })
    }

    fn read_row_band_decoded<T, D: ElementDecoder<T>>(
        &self,
        spec: &RawReadSpec<'_>,
        start_row: u64,
        end_row: u64,
        rows: u64,
        values: usize,
    ) -> Result<Vec<T>, Error> {
        // One pass for the whole sweep, not one per window: the sweep visits each
        // chunk exactly once, so a window that offered its chunks to a cache
        // already full would copy and evict with no later reader for either. The
        // cache ends up holding what a whole read would have left it: the
        // chunks reached first. See [`CachePass`].
        let cache = &*self.dataset.chunk_cache;
        let widths = self.section.format_widths();
        let mut out = Vec::new();
        let indexes = self.section.source().physical_view().stored();

        let mut chunks = matches!(spec.storage(), RawReadStorage::Chunked { .. })
            .then(|| ChunkRead::new(spec, widths, cache));
        let mut read_rows = |start, count| match &mut chunks {
            Some(chunks) => chunks.read_rows(&indexes, start, count),
            None => {
                let region = ReadRegion::rows(spec, start, count)?;
                super::read_region_framed(&indexes, &region, widths, cache, CachePass::LRU)
            }
        };
        let first_window = match spec.storage() {
            RawReadStorage::Chunked {
                chunk_dimensions, ..
            } => match chunk_dimensions.first().copied().filter(|&band| band > 0) {
                Some(band) => rows - start_row % band,
                None => rows,
            },
            RawReadStorage::Compact { .. }
            | RawReadStorage::Contiguous { .. }
            | RawReadStorage::ContiguousUnallocated
            | RawReadStorage::Virtual => rows,
        };
        let first_count = first_window.min(end_row - start_row);
        let decoder = {
            let raw = read_rows(start_row, first_count)?;
            // The reader returns errors from reading the first window before reserving output from
            // file dimensions. It uses `try_reserve` to return allocation errors if that capacity
            // is unavailable.
            out.try_reserve(values)
                .map_err(|source| FormatError::AllocationFailed { values, source })?;
            let decoder = D::parse_decoder(spec.datatype())?;
            decoder.append_values(&raw, &mut out)?;
            decoder
        };
        let mut start = start_row + first_count;
        while start < end_row {
            let count = rows.min(end_row - start);
            let raw = read_rows(start, count)?;
            decoder.append_values(&raw, &mut out)?;
            start += count;
        }
        Ok(out)
    }

    fn state(&self) -> Result<&DatasetState, Error> {
        match &self.record {
            DatasetRecord::Staged(_) => Err(self.not_committed_error()),
            DatasetRecord::Stored(state) => Ok(state),
        }
    }

    #[cold]
    #[inline(never)]
    fn not_committed_error(&self) -> Error {
        Error::NotCommitted(super::reported_path(self.dataset.path.as_ref()))
    }
}

/// A dataset's staged creation, or the header the file stores for it.
enum DatasetRecord {
    Staged(StagedMeta),
    Stored(Shared<DatasetState>),
}

#[derive(Clone, Copy)]
pub(super) struct PreparedReadView<'a> {
    pub(super) datatype: &'a Shared<read::Datatype>,
    pub(super) dataspace: &'a Dataspace,
    storage: &'a StorageSettings,
    offset_width: OffsetWidth,
}

impl<'a> PreparedReadView<'a> {
    fn from_kept_chunked(state: &'a DatasetState, offset_width: OffsetWidth) -> Option<Self> {
        let (datatype, dataspace, storage) = state.kept_chunked_read_metadata()?;
        Some(Self {
            datatype,
            dataspace,
            storage,
            offset_width,
        })
    }

    pub(super) fn spec(self) -> Result<RawReadSpec<'a>, FormatError> {
        let Self {
            datatype,
            dataspace,
            storage,
            offset_width,
        } = self;
        let StorageSettings {
            layout,
            pipeline,
            element_size,
            fill_value,
        } = storage;
        // A fill value message this parser cannot read does not, by itself,
        // make the dataset unreadable: it only decides what *unallocated*
        // storage looks like. Carry the uncertainty into the read and let it
        // fail there, and only there. `Dataset::fill_value` still reports the
        // parse error to a caller that requests the value.
        RawReadSpec::parse_with_offset_width(
            layout,
            dataspace,
            datatype.datatype(),
            pipeline.as_ref(),
            FillPattern::from_message_result(fill_value, *element_size),
            offset_width,
        )
    }

    pub(super) fn into_stored<T>(self, bytes: Vec<u8>) -> ElementRead<T> {
        ElementRead::Stored {
            bytes,
            datatype: Shared::clone(self.datatype),
        }
    }

    fn whole_read_window_rows<T, D: ElementDecoder<T>>(
        self,
        spec: &RawReadSpec<'_>,
    ) -> Result<Option<(u64, u64)>, FormatError> {
        // A window is cut by the *stored* element width, while a decoder slices
        // what it is handed by the width of the type it decodes, which is the
        // base type for an enumeration. Those are the same width for every valid file, an
        // enumeration's size being its base's. A crafted file where they differ
        // must not get one verdict from a sweep and another from a whole read, so
        // it is read whole.
        let decoded_width = D::decoded_width(self.datatype.datatype());
        let n0 = self.dataspace.dimensions().first().copied().unwrap_or(1);
        let rows = super::typed_window_rows(
            &self.storage.layout,
            self.dataspace,
            self.storage.element_size,
        )?
        .get();
        if n0 <= rows || decoded_width != spec.element_size()?.get() {
            return Ok(None);
        }
        Ok(Some((n0, rows)))
    }
}

/// Elements decoded inside a [`ReadSection`], or stored bytes to decode after it.
pub(crate) enum ElementRead<T> {
    Decoded(Vec<T>),
    Stored {
        bytes: Vec<u8>,
        datatype: Shared<read::Datatype>,
    },
}

impl<T> ElementRead<T> {
    pub(crate) fn into_values<D: ElementDecoder<T>>(self) -> Result<Vec<T>, Error> {
        Ok(match self {
            Self::Decoded(values) => values,
            Self::Stored { bytes, datatype } => {
                D::parse_decoder(datatype.datatype())?.decode_values(&bytes)?
            }
        })
    }
}

impl ElementRead<String> {
    pub(super) fn into_strings(self) -> Result<Vec<String>, Error> {
        Ok(match self {
            Self::Decoded(strings) => strings,
            Self::Stored { bytes, datatype } => {
                data_read::read_as_strings(&bytes, datatype.datatype())?
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use core::mem;

    use super::PreparedReadView;

    #[test]
    fn prepared_read_view_is_copy_without_drop_and_within_size_bound() {
        fn require_copy<T: Copy>() {}

        require_copy::<PreparedReadView<'_>>();
        assert!(!mem::needs_drop::<PreparedReadView<'_>>());
        assert!(size_of::<PreparedReadView<'_>>() <= 40);
    }
}
