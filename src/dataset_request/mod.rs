//! Dataset requests, backend preparation, and deferred element references.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::num::NonZeroUsize;

#[cfg(feature = "std")]
use hdf5_pure_format::__private::write;

use crate::FillTime;
use crate::address::StoredAddress;
use crate::attribute_request::PreparedAttributes;
use crate::chunked_write::{ChunkOptions, StorageAllocation};
use crate::convert::Narrow;
use crate::dataspace::{Dataspace, DataspaceType};
use crate::datatype::Datatype;
#[cfg(feature = "std")]
use crate::error::Error;
use crate::error::FormatError;
use crate::file_writer::{MAX_DATASET_RANK, UNLIMITED_DIMENSION};
use crate::object_path::ObjectTarget;
#[cfg(feature = "provenance")]
use crate::provenance::Provenance;
#[cfg(feature = "std")]
use crate::type_builders::ProducedPayload;
use crate::type_builders::{
    AttributeSpecs, DatasetBuilder, ObjectRefPatch, ObjectRefTarget, RawChunkPayload,
    VlStringStaging,
};
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

mod fill;

pub(crate) use fill::{PreparedFill, StagedFill};

/// A dataset request with a nonzero element width and checked shape, payload, fill, and attributes.
///
/// Explicit creation options are preserved until conversion to a backend operation. Deferred
/// object and heap references remain unresolved.
pub(crate) struct PreparedDataset {
    metadata: DatasetMetadata,
    storage: PreparedStorage,
    attribute_specs: AttributeSpecs,
}

impl PreparedDataset {
    /// Parses the common dataset invariants without resolving file addresses.
    ///
    /// At 2- and 4-byte `length_width`, each unlimited maximum becomes a fixed maximum at the
    /// largest length the width holds.
    ///
    /// # Errors
    ///
    /// Propagates an element-encoding error staged in the builder before parsing metadata.
    ///
    /// Returns [`FormatError::DatasetMissingDatatype`] or [`FormatError::DatasetMissingShape`]
    /// if required metadata is absent, [`FormatError::DatasetRankUnsupported`] if the rank exceeds
    /// [`MAX_DATASET_RANK`], or [`FormatError::DatasetDimensionUnlimited`] if a current dimension
    /// is unlimited. Returns [`FormatError::LengthTooLarge`] if the request has a maximum shape and
    /// a dimension exceeds `length_width`.
    ///
    /// Returns [`FormatError::DatasetSizeOverflow`] if the byte extent overflows,
    /// [`FormatError::LogicalShapeDataMismatch`] if an allocated element buffer's length or a
    /// producer's declared byte length disagrees with that extent,
    /// [`FormatError::InvalidChunkGeometry`] if chunk dimensions or maxima are incompatible, or
    /// [`FormatError::FillValueSizeMismatch`] if a fill value is not one element wide. Returns
    /// [`FormatError::FillValueDatatypeMismatch`] if the fill's storage encoding is incompatible
    /// with the dataset datatype. Propagates a staged fill type-construction error.
    ///
    /// With the `provenance` feature, returns [`FormatError::DatasetProvenanceRequiresData`] for a
    /// nonempty unallocated declaration with requested checksums. Propagates datatype, storage,
    /// and attribute preparation errors.
    pub(crate) fn parse(
        length_width: LengthWidth,
        builder: DatasetBuilder,
    ) -> Result<Self, FormatError> {
        let DatasetBuilder {
            name: _,
            datatype,
            shape,
            maxshape,
            data,
            attrs,
            chunk_options,
            raw_chunks,
            #[cfg(feature = "std")]
            produced,
            reference_targets,
            vl_string_staging,
            fill,
            fill_time,
            allocation,
            committed_datatype_target,
            #[cfg(feature = "provenance")]
            provenance,
        } = builder;
        let data = data.transpose().map_err(|error| *error)?;
        let dt = datatype.ok_or(FormatError::DatasetMissingDatatype)?;
        let shape = shape.ok_or(FormatError::DatasetMissingShape)?;
        let storage = PreparedStorage::parse(
            data,
            raw_chunks,
            #[cfg(feature = "std")]
            produced,
            allocation,
            shape.contains(&0),
            reference_targets,
            vl_string_staging,
        )?;
        #[cfg(feature = "std")]
        if let Some(produced) = storage.produced() {
            if chunk_options.is_chunked()
                || chunk_options.partial_edge_filtering.is_some()
                || maxshape.is_some()
            {
                return Err(FormatError::DatasetProducerRequiresContiguousStorage);
            }
            #[cfg(feature = "provenance")]
            if provenance.is_some() {
                return Err(FormatError::DatasetProducerProvenanceUnsupported);
            }
            let plan = produced.plan();
            if dt != *plan.datatype() || shape.as_slice() != plan.shape() {
                return Err(FormatError::DatasetProducerSchemaMismatch);
            }
        }
        let width = dt.element_size()?;
        let element_size = width.narrow::<NonZeroUsize>()?;
        if shape.len() > usize::from(MAX_DATASET_RANK) {
            return Err(FormatError::DatasetRankUnsupported {
                rank: shape.len(),
                maximum: MAX_DATASET_RANK,
            });
        }
        if let Some(dimension) = shape.iter().position(|&size| size == UNLIMITED_DIMENSION) {
            return Err(FormatError::DatasetDimensionUnlimited { dimension });
        }
        let extent = if shape.contains(&0) {
            0
        } else {
            shape
                .iter()
                .try_fold(u64::from(width.get()), |size, &dimension| {
                    size.checked_mul(dimension)
                        .ok_or(FormatError::DatasetSizeOverflow { size, dimension })
                })?
        };
        let unallocated = storage.allocation() == StorageAllocation::Unallocated;
        #[cfg(feature = "std")]
        let region_len = storage
            .produced()
            .map_or(storage.raw().len() as u64, ProducedPayload::total_bytes);
        #[cfg(not(feature = "std"))]
        let region_len = storage.raw().len() as u64;
        if !unallocated && storage.chunks().is_none() && region_len != extent {
            return Err(FormatError::LogicalShapeDataMismatch {
                expected: extent,
                actual: region_len,
                element_size: width.into(),
            });
        }
        let maxshape = maxshape
            .map(|maxshape| {
                hdf5_pure_format::__private::stored_max_dimensions(length_width, &shape, maxshape)
            })
            .transpose()?;
        let space_type = if shape.is_empty() {
            DataspaceType::Scalar
        } else {
            DataspaceType::Simple
        };
        let ds = Dataspace::new(space_type, shape, maxshape).map_err(|error| match error {
            FormatError::InvalidDataspaceDimensionCount { .. } => FormatError::InvalidChunkGeometry("maxshape must have the same rank as the dataset shape"),
            FormatError::DataspaceMaximumTooSmall { .. } => FormatError::InvalidChunkGeometry("maxshape must be at least the current shape in every dimension"),
            FormatError::InvalidDataspaceMaximum { .. } => FormatError::InvalidChunkGeometry("a fixed maximum of u64::MAX is the format's unlimited marker; name MaxExtent::Unlimited for a dimension that grows without bound"),
            error => error,
        })?;
        if chunk_options.is_chunked() || ds.max_dimensions().is_some() {
            chunk_options
                .validate_geometry(&ds)
                .map_err(FormatError::InvalidChunkGeometry)?;
        }
        let fill = fill
            .map(|fill| PreparedFill::parse(fill, &dt, element_size))
            .transpose()?;
        #[cfg(feature = "provenance")]
        if unallocated && extent != 0 && provenance.is_some() {
            return Err(FormatError::DatasetProvenanceRequiresData);
        }
        let prepared_attrs = PreparedAttributes::parse(&attrs)?;
        Ok(Self {
            metadata: DatasetMetadata {
                dt,
                element_size,
                ds,
                extent,
                attrs: prepared_attrs,
                chunk_options,
                fill,
                fill_time,
                committed_datatype_target,
                #[cfg(feature = "provenance")]
                provenance: provenance.map(|p| Provenance {
                    creator: p.creator,
                    timestamp: p.timestamp,
                    source: p.source,
                }),
            },
            storage,
            attribute_specs: attrs,
        })
    }

    /// Prepares creation with providers and committed datatype targets available to the writer.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::PartialEdgeSkipRequiresChunking`] if the request disables partial
    /// edge filtering on contiguous storage.
    pub(crate) fn into_whole_file(self) -> Result<WholeFileDataset, FormatError> {
        self.metadata
            .chunk_options
            .validate_partial_edge_filtering(self.metadata.ds.max_dimensions())?;
        Ok(WholeFileDataset {
            metadata: self.metadata,
            storage: self.storage,
            attribute_specs: self.attribute_specs,
        })
    }

    /// Prepares creation using the storage and datatypes supported by the editor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for providers, committed datatypes, or chunked or
    /// extensible datasets with deferred element references. Returns [`Error::Format`] with
    /// [`FormatError::PartialEdgeSkipRequiresChunking`] if the request disables partial edge
    /// filtering on contiguous storage.
    #[cfg(feature = "std")]
    pub(crate) fn into_in_place(self) -> Result<InPlaceDataset, Error> {
        self.metadata
            .chunk_options
            .validate_partial_edge_filtering(self.metadata.ds.max_dimensions())?;
        self.into_editor()
    }

    /// Prepares replacement values after rejecting explicit creation options.
    ///
    /// Compatibility with the existing datatype and shape is checked during commit planning.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] for unallocated storage, providers, committed datatypes,
    /// deferred object references, or creation options. An explicitly supplied fill policy is
    /// rejected even when it equals the default.
    ///
    /// Returns [`Error::Format`] with [`FormatError::Internal`] if allocated storage has no element
    /// buffer after the capability checks.
    #[cfg(feature = "std")]
    pub(crate) fn into_overwrite(self) -> Result<ValueOverwrite, Error> {
        let Self {
            metadata,
            storage,
            attribute_specs,
        } = self;
        if storage.allocation() == StorageAllocation::Unallocated {
            return Err(Error::EditUnsupported(
                "write_dataset requires element data, not unallocated storage",
            ));
        }
        if metadata.chunk_options.is_chunked() || metadata.ds.max_dimensions().is_some() {
            return Err(Error::EditUnsupported(
                "write_dataset overwrites values only; it cannot make a dataset chunked, filtered, or extensible",
            ));
        }
        if metadata.chunk_options.partial_edge_filtering.is_some() {
            return Err(Error::EditUnsupported(
                "write_dataset overwrites values only; it cannot set whether partial edge chunks are filtered (set it when the dataset is created)",
            ));
        }
        #[cfg(feature = "provenance")]
        let generated_attrs = metadata.provenance.is_some();
        #[cfg(not(feature = "provenance"))]
        let generated_attrs = false;
        if !metadata.attrs.messages.is_empty() || generated_attrs {
            return Err(Error::EditUnsupported(
                "write_dataset overwrites values only; it cannot set attributes (set them with a separate edit)",
            ));
        }
        if metadata.fill.is_some() {
            return Err(Error::EditUnsupported(
                "write_dataset overwrites values only; it cannot change the fill value (set it when the dataset is created)",
            ));
        }
        if metadata.fill_time.is_some() {
            return Err(Error::EditUnsupported(
                "write_dataset overwrites values only; it cannot change the fill time (set it when the dataset is created)",
            ));
        }
        if storage.reference_targets().is_some() {
            return Err(Error::EditUnsupported(
                "write_dataset cannot overwrite an object-reference dataset's data in place yet",
            ));
        }
        let editor = Self {
            metadata,
            storage,
            attribute_specs,
        }
        .into_editor()?;
        let PreparedElements::Bytes(bytes) = editor.storage else {
            return Err(FormatError::Internal(
                "an allocated overwrite has no element buffer".into(),
            )
            .into());
        };
        Ok(ValueOverwrite {
            dt: editor.metadata.dt,
            ds: editor.metadata.ds,
            bytes,
        })
    }

    #[cfg(feature = "std")]
    fn into_editor(self) -> Result<InPlaceDataset, Error> {
        let Self {
            metadata,
            storage,
            attribute_specs,
        } = self;
        let storage = match storage {
            PreparedStorage::Elements(elements) => elements,
            PreparedStorage::Chunks(_) => {
                return Err(Error::EditUnsupported(
                    "encoded chunk providers cannot be added in place yet",
                ));
            }
            PreparedStorage::Produced(_) => {
                return Err(Error::EditUnsupported(
                    "data producers cannot be added in place yet",
                ));
            }
        };
        let chunked = metadata.chunk_options.is_chunked() || metadata.ds.max_dimensions().is_some();
        if storage.has_staged_vl_references() && chunked {
            return Err(Error::EditUnsupported(
                "chunked or extensible variable-length-string datasets cannot be added in place yet",
            ));
        }
        if storage.reference_targets().is_some() && chunked {
            return Err(Error::EditUnsupported(
                "chunked or extensible object-reference datasets cannot be added in place yet",
            ));
        }
        if metadata.committed_datatype_target.is_some()
            || metadata
                .attrs
                .messages
                .iter()
                .any(|a| a.datatype_location.is_committed())
        {
            return Err(Error::EditUnsupported(
                "a dataset or attribute naming a committed (shared) datatype cannot be added in place; write the file with FileBuilder instead",
            ));
        }
        Ok(InPlaceDataset {
            vl_attrs: attribute_specs
                .var_len_strings()
                .map(|(index, strings)| {
                    crate::type_builders::build_global_heap_collections(strings)
                        .map(|collections| (index, collections))
                })
                .collect::<Result<_, _>>()?,
            metadata,
            storage,
        })
    }
}

/// Common metadata with checked dimensions and explicit fill settings.
pub(crate) struct DatasetMetadata {
    /// The element datatype, including the definition of a requested committed datatype.
    pub(crate) dt: Datatype,
    pub(crate) element_size: NonZeroUsize,
    /// The checked current dimensions and optional compatible maximum dimensions.
    pub(crate) ds: Dataspace,
    /// The logical byte length, including elements whose storage remains unallocated.
    pub(crate) extent: u64,
    pub(crate) attrs: PreparedAttributes,
    pub(crate) chunk_options: ChunkOptions,
    /// One checked fill element, or `None` for the library default.
    pub(crate) fill: Option<PreparedFill>,
    /// The explicitly supplied fill policy, before default normalization.
    pub(crate) fill_time: Option<FillTime>,
    /// The committed datatype target awaiting address resolution, if supplied.
    pub(crate) committed_datatype_target: Option<ObjectTarget>,
    /// Inputs for attributes generated from the prepared element bytes.
    #[cfg(feature = "provenance")]
    pub(crate) provenance: Option<Provenance>,
}

/// A creation request with providers and committed attribute targets available for file placement.
pub(crate) struct WholeFileDataset {
    pub(crate) metadata: DatasetMetadata,
    pub(crate) storage: PreparedStorage,
    /// The attributes as requested, whose committed datatypes and variable-length strings the
    /// writer places.
    pub(crate) attribute_specs: AttributeSpecs,
}

/// A creation request with inline datatypes and storage without providers.
#[cfg(feature = "std")]
pub(crate) struct InPlaceDataset {
    pub(crate) metadata: DatasetMetadata,
    pub(crate) storage: PreparedElements,
    /// Attribute collections awaiting placement.
    pub(crate) vl_attrs: Vec<(usize, Vec<Vec<u8>>)>,
}

/// Replacement values without creation options, pending compatibility with an existing dataset.
#[cfg(feature = "std")]
pub(crate) struct ValueOverwrite {
    pub(crate) dt: Datatype,
    pub(crate) ds: Dataspace,
    bytes: PreparedBytes,
}

#[cfg(feature = "std")]
impl ValueOverwrite {
    /// Converts canonical variable-length payloads to the destination's stored representation.
    ///
    /// Checks dataspace dimensions and deferred collection sizes before returning the replacement.
    ///
    /// # Errors
    ///
    /// Returns reference-width errors from [`crate::file_writer::require_reference_width`],
    /// dataspace errors from [`write::Dataspace::new`], or conversion
    /// errors from [`PreparedBytes::prepare_widths`].
    pub(crate) fn into_widths(mut self, widths: FormatWidths) -> Result<Self, FormatError> {
        crate::file_writer::require_reference_width(widths, &self.dt)?;
        write::Dataspace::new(&self.ds, widths.lengths)?;
        self.bytes.prepare_widths(widths, &self.dt)?;
        Ok(self)
    }

    /// Takes the replacement buffer and deferred heap staging, leaving an empty buffer and `None`.
    pub(crate) fn take_payload(&mut self) -> (Vec<u8>, Option<VlStringStaging>) {
        let staging = match (
            self.bytes.heap_collections.take(),
            self.bytes.vl_patch_offsets.take(),
        ) {
            (Some(collections), Some(patch_offsets)) => Some(VlStringStaging {
                collections,
                patch_offsets,
            }),
            _ => None,
        };
        (core::mem::take(&mut self.bytes.raw), staging)
    }

    /// Returns replacement element bytes before deferred heap addresses are assigned.
    pub(crate) fn raw(&self) -> &[u8] {
        &self.bytes.raw
    }

    /// Returns `true` if all deferred element references are resolved.
    pub(crate) fn elements_resolved(&self) -> bool {
        self.bytes.elements_resolved()
    }
}

/// A dataset's single storage source after parsing its builder request.
///
/// Deferred references are stored with their element bytes. An empty allocated dataset with
/// no explicit source has an empty element buffer.
pub(crate) enum PreparedStorage {
    /// Encoded chunks read verbatim from a provider during emission.
    Chunks(RawChunkPayload),
    /// Element bytes or an unallocated declaration.
    Elements(PreparedElements),
    /// Contiguous element bytes read from a provider during emission.
    #[cfg(feature = "std")]
    Produced(ProducedPayload),
}

impl PreparedStorage {
    /// Parses one storage source and its deferred references.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ConflictingDatasetStorage`] if multiple sources are supplied,
    /// unallocated storage is paired with a source, or deferred references lack an element
    /// buffer. Returns [`FormatError::DatasetMissingData`] if a nonempty allocated dataset has
    /// no source.
    pub(crate) fn parse(
        data: Option<Vec<u8>>,
        chunks: Option<RawChunkPayload>,
        #[cfg(feature = "std")] produced: Option<ProducedPayload>,
        allocation: StorageAllocation,
        empty: bool,
        reference_targets: Option<Vec<ObjectRefPatch>>,
        vl_string_staging: Option<VlStringStaging>,
    ) -> Result<Self, FormatError> {
        let deferred = reference_targets.is_some() || vl_string_staging.is_some();
        #[cfg(not(feature = "std"))]
        let produced: Option<core::convert::Infallible> = None;
        match (allocation, data, chunks, produced) {
            (StorageAllocation::Unallocated, None, None, None) if !deferred => {
                Ok(Self::Elements(PreparedElements::Unallocated))
            }
            (StorageAllocation::Allocated, Some(raw), None, None) => {
                let (heap_collections, vl_patch_offsets) = match vl_string_staging {
                    Some(VlStringStaging {
                        collections,
                        patch_offsets,
                    }) => (Some(collections), Some(patch_offsets)),
                    None => (None, None),
                };
                Ok(Self::Elements(PreparedElements::Bytes(PreparedBytes {
                    raw,
                    reference_targets,
                    vl_patch_offsets,
                    heap_collections,
                })))
            }
            (StorageAllocation::Allocated, None, Some(chunks), None) if !deferred => {
                Ok(Self::Chunks(chunks))
            }
            #[cfg(feature = "std")]
            (StorageAllocation::Allocated, None, None, Some(produced)) if !deferred => {
                Ok(Self::Produced(produced))
            }
            (StorageAllocation::Allocated, None, None, None) if empty && !deferred => Ok(
                Self::Elements(PreparedElements::Bytes(PreparedBytes::new(Vec::new()))),
            ),
            (StorageAllocation::Allocated, None, None, None) if !deferred => {
                Err(FormatError::DatasetMissingData)
            }
            _ => Err(FormatError::ConflictingDatasetStorage),
        }
    }

    /// Converts buffered canonical elements to the destination's stored representation.
    ///
    /// Unallocated and provider-backed storage are left unchanged.
    ///
    /// # Errors
    ///
    /// Propagates collection-size and conversion errors from [`PreparedBytes::prepare_widths`].
    pub(crate) fn prepare_widths(
        &mut self,
        widths: FormatWidths,
        datatype: &Datatype,
    ) -> Result<(), FormatError> {
        if let Self::Elements(PreparedElements::Bytes(bytes)) = self {
            bytes.prepare_widths(widths, datatype)?;
        }
        Ok(())
    }

    /// Writes placed global heap addresses into staged variable-length references and marks them
    /// resolved.
    ///
    /// Retains the heap collections until emission.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if storage is not an allocated element buffer or
    /// variable-length references are already resolved. Propagates patching errors from
    /// [`crate::type_builders::patch_vl_refs_masked_with_width`].
    pub(crate) fn resolve_vl_references(
        &mut self,
        offsets: OffsetWidth,
        addresses: &[u64],
    ) -> Result<(), FormatError> {
        self.elements_mut()?
            .bytes_mut()?
            .resolve_vl_references(offsets, addresses)
    }

    /// Resolves staged object references through `resolve`, writes their addresses into the
    /// element buffer, and marks them resolved.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if storage is not an allocated element buffer or object
    /// references are already resolved, or propagates the first error from `resolve`.
    pub(crate) fn resolve_object_references<E: From<FormatError>>(
        &mut self,
        resolve: impl FnMut(&ObjectRefTarget) -> Result<StoredAddress, E>,
    ) -> Result<(), E> {
        self.elements_mut()?
            .bytes_mut()?
            .resolve_object_references(resolve)
    }

    /// Returns the element bytes, or an empty slice for storage with no element buffer.
    pub(crate) fn raw(&self) -> &[u8] {
        self.elements().map_or(&[], PreparedElements::raw)
    }

    /// Returns the element bytes once all deferred references are resolved, or an empty slice for
    /// unallocated storage.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if storage is provider-backed or unresolved references
    /// remain.
    pub(crate) fn resolved_bytes(&self) -> Result<&[u8], FormatError> {
        match self {
            Self::Elements(elements) => elements.resolved_bytes(),
            Self::Chunks(_) => Err(FormatError::Internal(
                "resolved element bytes require an in-memory dataset".into(),
            )),
            #[cfg(feature = "std")]
            Self::Produced(_) => Err(FormatError::Internal(
                "resolved element bytes require an in-memory dataset".into(),
            )),
        }
    }

    /// Returns `true` if all deferred element references are resolved.
    pub(crate) fn elements_resolved(&self) -> bool {
        self.elements()
            .is_none_or(PreparedElements::elements_resolved)
    }

    /// Returns the provider and metadata for encoded chunks, if supplied.
    pub(crate) fn chunks(&self) -> Option<&RawChunkPayload> {
        match self {
            Self::Chunks(chunks) => Some(chunks),
            Self::Elements(_) => None,
            #[cfg(feature = "std")]
            Self::Produced(_) => None,
        }
    }

    /// Returns the provider and declared lengths for contiguous data, if supplied.
    #[cfg(feature = "std")]
    pub(crate) fn produced(&self) -> Option<&ProducedPayload> {
        match self {
            Self::Produced(produced) => Some(produced),
            Self::Chunks(_) | Self::Elements(_) => None,
        }
    }

    /// Returns the allocation policy for element storage.
    pub(crate) fn allocation(&self) -> StorageAllocation {
        self.elements()
            .map_or(StorageAllocation::Allocated, PreparedElements::allocation)
    }

    /// Returns the unresolved object-reference targets, if present.
    pub(crate) fn reference_targets(&self) -> Option<&[ObjectRefPatch]> {
        self.elements()
            .and_then(PreparedElements::reference_targets)
    }

    /// Returns `true` if variable-length element references await heap-address resolution.
    pub(crate) fn has_staged_vl_references(&self) -> bool {
        self.elements()
            .is_some_and(PreparedElements::has_staged_vl_references)
    }

    /// Returns the global heap collections for unresolved variable-length element references.
    pub(crate) fn staged_vl_collections(&self) -> Option<&[Vec<u8>]> {
        self.elements()
            .and_then(PreparedElements::staged_vl_collections)
    }

    /// Returns the global heap collections owned by this dataset, before or after reference
    /// resolution.
    pub(crate) fn heap_collections(&self) -> Option<&[Vec<u8>]> {
        self.elements().and_then(PreparedElements::heap_collections)
    }

    fn elements_mut(&mut self) -> Result<&mut PreparedElements, FormatError> {
        match self {
            Self::Elements(elements) => Ok(elements),
            Self::Chunks(_) => Err(FormatError::Internal(
                "element patching requires an in-memory dataset".into(),
            )),
            #[cfg(feature = "std")]
            Self::Produced(_) => Err(FormatError::Internal(
                "element patching requires an in-memory dataset".into(),
            )),
        }
    }

    fn elements(&self) -> Option<&PreparedElements> {
        match self {
            Self::Elements(elements) => Some(elements),
            Self::Chunks(_) => None,
            #[cfg(feature = "std")]
            Self::Produced(_) => None,
        }
    }
}

/// Element storage supported by in-place dataset creation.
///
/// Providers are represented separately in [`PreparedStorage`].
pub(crate) enum PreparedElements {
    /// An element buffer and its deferred references.
    Bytes(PreparedBytes),
    /// A declaration whose element storage remains unallocated.
    Unallocated,
}

impl PreparedElements {
    /// Converts buffered canonical elements to the destination's stored representation.
    ///
    /// Checks the datatype's reference-width requirements for unallocated storage too.
    ///
    /// # Errors
    ///
    /// Returns reference-width errors from [`crate::file_writer::require_reference_width`] or
    /// conversion errors from [`PreparedBytes::prepare_widths`].
    #[cfg(feature = "std")]
    pub(crate) fn into_widths(
        mut self,
        widths: FormatWidths,
        datatype: &Datatype,
    ) -> Result<Self, FormatError> {
        crate::file_writer::require_reference_width(widths, datatype)?;
        if let Self::Bytes(bytes) = &mut self {
            bytes.prepare_widths(widths, datatype)?;
        }
        Ok(self)
    }

    /// Returns the element buffer for reference patching or appending.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if this dataset has no element buffer.
    pub(crate) fn raw_mut(&mut self) -> Result<&mut Vec<u8>, FormatError> {
        Ok(&mut self.bytes_mut()?.raw)
    }

    /// Takes the unresolved object-reference targets, leaving `None`.
    pub(crate) fn take_reference_targets(&mut self) -> Option<Vec<ObjectRefPatch>> {
        match self {
            Self::Bytes(bytes) => bytes.reference_targets.take(),
            Self::Unallocated => None,
        }
    }

    /// Writes placed global heap addresses into staged variable-length references and marks them
    /// resolved.
    ///
    /// Retains the heap collections until emission.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if this dataset is unallocated or variable-length
    /// references are already resolved. Propagates patching errors from
    /// [`crate::type_builders::patch_vl_refs_masked_with_width`].
    #[cfg(feature = "std")]
    pub(crate) fn resolve_vl_references(
        &mut self,
        offsets: OffsetWidth,
        addresses: &[u64],
    ) -> Result<(), FormatError> {
        self.bytes_mut()?.resolve_vl_references(offsets, addresses)
    }

    /// Returns the element bytes, or an empty slice for storage with no element buffer.
    pub(crate) fn raw(&self) -> &[u8] {
        match self {
            Self::Bytes(bytes) => &bytes.raw,
            Self::Unallocated => &[],
        }
    }

    /// Returns the element bytes once all deferred references are resolved, or an empty slice for
    /// unallocated storage.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if unresolved element references remain.
    pub(crate) fn resolved_bytes(&self) -> Result<&[u8], FormatError> {
        match self {
            Self::Bytes(bytes) => bytes.resolved_bytes(),
            Self::Unallocated => Ok(&[]),
        }
    }

    /// Returns `true` if all deferred element references are resolved.
    pub(crate) fn elements_resolved(&self) -> bool {
        match self {
            Self::Bytes(bytes) => bytes.elements_resolved(),
            Self::Unallocated => true,
        }
    }

    /// Returns the allocation policy for element storage.
    pub(crate) fn allocation(&self) -> StorageAllocation {
        match self {
            Self::Bytes(_) => StorageAllocation::Allocated,
            Self::Unallocated => StorageAllocation::Unallocated,
        }
    }

    /// Returns the unresolved object-reference targets, if present.
    pub(crate) fn reference_targets(&self) -> Option<&[ObjectRefPatch]> {
        match self {
            Self::Bytes(bytes) => bytes.reference_targets.as_deref(),
            Self::Unallocated => None,
        }
    }

    /// Returns `true` if variable-length element references await heap-address resolution.
    pub(crate) fn has_staged_vl_references(&self) -> bool {
        match self {
            Self::Bytes(bytes) => bytes.vl_patch_offsets.is_some(),
            Self::Unallocated => false,
        }
    }

    /// Returns the global heap collections for unresolved variable-length element references.
    pub(crate) fn staged_vl_collections(&self) -> Option<&[Vec<u8>]> {
        match self {
            Self::Bytes(bytes) if bytes.vl_patch_offsets.is_some() => {
                bytes.heap_collections.as_deref()
            }
            Self::Bytes(_) | Self::Unallocated => None,
        }
    }

    /// Returns the global heap collections owned by this dataset, before or after reference
    /// resolution.
    pub(crate) fn heap_collections(&self) -> Option<&[Vec<u8>]> {
        match self {
            Self::Bytes(bytes) => bytes.heap_collections.as_deref(),
            Self::Unallocated => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn vl_patch_offsets(&self) -> Option<&[usize]> {
        match self {
            Self::Bytes(bytes) => bytes.vl_patch_offsets.as_deref(),
            Self::Unallocated => None,
        }
    }

    fn bytes_mut(&mut self) -> Result<&mut PreparedBytes, FormatError> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            Self::Unallocated => Err(FormatError::Internal(
                "element patching requires an allocated dataset".into(),
            )),
        }
    }
}

/// An element buffer with optional object targets and variable-length heap collections.
pub(crate) struct PreparedBytes {
    raw: Vec<u8>,
    /// Object-reference patches awaiting target-address resolution.
    reference_targets: Option<Vec<ObjectRefPatch>>,
    /// Byte offsets of staged variable-length references awaiting heap addresses, or `None` once
    /// resolved.
    vl_patch_offsets: Option<Vec<usize>>,
    /// Global heap collections for variable-length elements, retained until emission.
    heap_collections: Option<Vec<Vec<u8>>>,
}

impl PreparedBytes {
    /// Creates an element buffer whose deferred-reference lists are empty.
    pub(crate) fn new(raw: Vec<u8>) -> Self {
        Self {
            raw,
            reference_targets: None,
            vl_patch_offsets: None,
            heap_collections: None,
        }
    }

    fn resolve_vl_references(
        &mut self,
        offsets: OffsetWidth,
        addresses: &[u64],
    ) -> Result<(), FormatError> {
        let Some(patch_offsets) = self.vl_patch_offsets.as_deref() else {
            return Err(FormatError::Internal(
                "variable-length element references are already resolved".into(),
            ));
        };
        crate::type_builders::patch_vl_refs_masked_with_width(
            offsets,
            &mut self.raw,
            patch_offsets,
            addresses,
        )?;
        self.vl_patch_offsets = None;
        Ok(())
    }

    fn resolve_object_references<E: From<FormatError>>(
        &mut self,
        mut resolve: impl FnMut(&ObjectRefTarget) -> Result<StoredAddress, E>,
    ) -> Result<(), E> {
        let Some(patches) = self.reference_targets.as_deref() else {
            return Err(
                FormatError::Internal("object references are already resolved".into()).into(),
            );
        };
        for patch in patches {
            let address = resolve(&patch.target)?;
            crate::type_builders::write_reference_address(
                &mut self.raw,
                patch.byte_offset,
                address,
            );
        }
        self.reference_targets = None;
        Ok(())
    }

    fn elements_resolved(&self) -> bool {
        self.reference_targets.is_none() && self.vl_patch_offsets.is_none()
    }

    fn resolved_bytes(&self) -> Result<&[u8], FormatError> {
        if self.elements_resolved() {
            Ok(&self.raw)
        } else {
            Err(FormatError::Internal(
                "element bytes still contain unresolved references".into(),
            ))
        }
    }

    /// Compacts canonical variable-length references and their deferred patch offsets in place.
    ///
    /// Checks deferred heap collection sizes against the destination length width. The caller
    /// converts each canonical buffer once before sizing or emitting its stored elements.
    ///
    /// # Errors
    ///
    /// Returns collection-size errors from [`crate::file_writer::validate_collections`] or
    /// conversion errors from [`hdf5_pure_format::__private::narrow_variable_length_references`].
    /// A conversion error can leave the buffer partially modified.
    fn prepare_widths(
        &mut self,
        widths: FormatWidths,
        datatype: &Datatype,
    ) -> Result<(), FormatError> {
        if let Some(collections) = &self.heap_collections {
            crate::file_writer::validate_collections(widths, collections)?;
        }
        hdf5_pure_format::__private::narrow_variable_length_references(
            widths.offsets,
            datatype,
            &mut self.raw,
            self.vl_patch_offsets.as_deref_mut(),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::vec;
    use alloc::vec::Vec;
    #[cfg(feature = "std")]
    use core::num::NonZeroU64;
    use core::num::NonZeroUsize;
    use core::panic::AssertUnwindSafe;

    use rstest::rstest;

    use crate::address::{StoredAddress, StoredAddressExt};
    use crate::chunked_write::{ChunkProvider, StorageAllocation};
    use crate::data_layout::ChunkedLayoutFlags;
    use crate::error::FormatError;
    #[cfg(feature = "std")]
    use crate::type_builders::{
        DatasetBlock, DatasetBuilder, DatasetDataProducer, ProducedPayload,
    };
    use crate::type_builders::{ObjectRefPatch, ObjectRefTarget, RawChunkPayload, VlStringStaging};
    #[cfg(feature = "std")]
    use crate::width::LengthWidth;
    use crate::width::OffsetWidth;
    #[cfg(feature = "std")]
    use crate::{Error, FillTime};

    #[cfg(feature = "std")]
    use super::PreparedDataset;
    use super::PreparedStorage;

    #[rstest]
    #[case::bytes_and_chunks([true, true], StorageAllocation::Allocated, false)]
    #[case::unallocated_bytes([true, false], StorageAllocation::Unallocated, false)]
    #[case::unallocated_chunks([false, true], StorageAllocation::Unallocated, false)]
    #[case::deferred_chunks([false, true], StorageAllocation::Allocated, true)]
    #[case::deferred_unallocated([false, false], StorageAllocation::Unallocated, true)]
    #[case::deferred_without_bytes([false, false], StorageAllocation::Allocated, true)]
    fn conflicting_storage_sources_are_rejected(
        #[case] sources: [bool; 2],
        #[case] allocation: StorageAllocation,
        #[case] deferred: bool,
        #[values(false, true)] empty: bool,
    ) {
        let [bytes, chunks] = sources;
        let result = PreparedStorage::parse(
            bytes.then(Vec::new),
            chunks.then(raw_chunks),
            #[cfg(feature = "std")]
            None,
            allocation,
            empty,
            deferred.then(Vec::new),
            None,
        );
        let Err(error) = result else {
            panic!("expected conflicting storage sources");
        };
        assert_eq!(error, FormatError::ConflictingDatasetStorage);
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::bytes_and_producer([true, false], StorageAllocation::Allocated, false)]
    #[case::chunks_and_producer([false, true], StorageAllocation::Allocated, false)]
    #[case::all_sources([true, true], StorageAllocation::Allocated, false)]
    #[case::unallocated_producer([false, false], StorageAllocation::Unallocated, false)]
    #[case::deferred_producer([false, false], StorageAllocation::Allocated, true)]
    fn conflicting_produced_storage_sources_are_rejected(
        #[case] sources: [bool; 2],
        #[case] allocation: StorageAllocation,
        #[case] deferred: bool,
        #[values(false, true)] empty: bool,
    ) {
        let [bytes, chunks] = sources;
        let result = PreparedStorage::parse(
            bytes.then(Vec::new),
            chunks.then(raw_chunks),
            Some(produced_bytes()),
            allocation,
            empty,
            deferred.then(Vec::new),
            None,
        );
        let Err(error) = result else {
            panic!("expected conflicting storage sources");
        };
        assert_eq!(error, FormatError::ConflictingDatasetStorage);
    }

    #[rstest]
    #[case::object_references(true)]
    #[case::variable_length_references(false)]
    fn deferred_references_resolve_in_place_and_retain_heap_collections(#[case] object: bool) {
        let mut storage = PreparedStorage::parse(
            Some(vec![0; 16]),
            None,
            #[cfg(feature = "std")]
            None,
            StorageAllocation::Allocated,
            false,
            object.then(|| {
                vec![ObjectRefPatch {
                    byte_offset: 0,
                    target: ObjectRefTarget::Raw(StoredAddress::new(0x1234)),
                }]
            }),
            (!object).then(|| VlStringStaging {
                collections: vec![vec![1, 2, 3]],
                patch_offsets: vec![0],
            }),
        )
        .unwrap();
        assert_eq!(storage.raw(), &[0; 16]);
        assert_eq!(storage.allocation(), StorageAllocation::Allocated);
        assert_eq!(storage.reference_targets().is_some(), object);
        assert_eq!(storage.has_staged_vl_references(), !object);
        assert!(!storage.elements_resolved());
        assert_eq!(
            storage.resolved_bytes().unwrap_err(),
            FormatError::Internal("element bytes still contain unresolved references".into())
        );

        if object {
            storage
                .resolve_object_references::<FormatError>(|target| match target {
                    ObjectRefTarget::Raw(address) => Ok(*address),
                    other => panic!("unexpected object reference target: {other:?}"),
                })
                .unwrap();
            assert!(storage.reference_targets().is_none());
            assert!(storage.elements_resolved());
            let resolved = storage.resolved_bytes().unwrap();
            assert_eq!(&resolved[..8], &0x1234_u64.to_le_bytes());
            assert_eq!(
                storage
                    .resolve_object_references::<FormatError>(|target| {
                        panic!("resolved storage invoked callback for {target:?}")
                    })
                    .unwrap_err(),
                FormatError::Internal("object references are already resolved".into())
            );
        } else {
            assert_eq!(storage.staged_vl_collections(), Some(&[vec![1, 2, 3]][..]));
            storage
                .resolve_vl_references(OffsetWidth::Eight, &[0x5678])
                .unwrap();
            assert!(!storage.has_staged_vl_references());
            assert!(storage.staged_vl_collections().is_none());
            assert_eq!(storage.heap_collections(), Some(&[vec![1, 2, 3]][..]));
            assert!(storage.elements_resolved());
            let resolved = storage.resolved_bytes().unwrap();
            assert_eq!(&resolved[4..12], &0x5678_u64.to_le_bytes());
            assert_eq!(
                storage
                    .resolve_vl_references(OffsetWidth::Eight, &[0x5678])
                    .unwrap_err(),
                FormatError::Internal(
                    "variable-length element references are already resolved".into()
                )
            );
        }
    }

    #[test]
    fn compound_storage_stays_staged_until_both_reference_kinds_are_resolved() {
        let mut storage = PreparedStorage::parse(
            Some(vec![0; 24]),
            None,
            #[cfg(feature = "std")]
            None,
            StorageAllocation::Allocated,
            false,
            Some(vec![ObjectRefPatch {
                byte_offset: 16,
                target: ObjectRefTarget::Raw(StoredAddress::new(0x1111)),
            }]),
            Some(VlStringStaging {
                collections: vec![vec![9, 8]],
                patch_offsets: vec![0],
            }),
        )
        .unwrap();
        assert!(!storage.elements_resolved());
        storage
            .resolve_vl_references(OffsetWidth::Eight, &[0x2222])
            .unwrap();
        assert!(!storage.has_staged_vl_references());
        assert_eq!(storage.heap_collections(), Some(&[vec![9, 8]][..]));
        assert!(!storage.elements_resolved());
        assert_eq!(
            storage.resolved_bytes().unwrap_err(),
            FormatError::Internal("element bytes still contain unresolved references".into())
        );

        storage
            .resolve_object_references::<FormatError>(|target| match target {
                ObjectRefTarget::Raw(address) => Ok(*address),
                other => panic!("unexpected object reference target: {other:?}"),
            })
            .unwrap();
        assert!(storage.elements_resolved());
        let resolved = storage.resolved_bytes().unwrap();
        assert_eq!(&resolved[4..12], &0x2222_u64.to_le_bytes());
        assert_eq!(&resolved[16..24], &0x1111_u64.to_le_bytes());
    }

    #[rstest]
    #[case::allocated(StorageAllocation::Allocated)]
    #[case::unallocated(StorageAllocation::Unallocated)]
    fn empty_storage_preserves_allocation(#[case] allocation: StorageAllocation) {
        let storage = PreparedStorage::parse(
            None,
            None,
            #[cfg(feature = "std")]
            None,
            allocation,
            true,
            None,
            None,
        )
        .unwrap();
        assert_eq!(storage.allocation(), allocation);
        assert_eq!(storage.raw(), b"");
        assert!(storage.elements_resolved());
        assert_eq!(storage.resolved_bytes().unwrap(), b"");
        assert!(storage.reference_targets().is_none());
        assert!(!storage.has_staged_vl_references());
        assert!(storage.heap_collections().is_none());
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::default_policy(FillTime::IfSet)]
    #[case::allocate(FillTime::Alloc)]
    #[case::never(FillTime::Never)]
    fn overwrites_reject_explicit_fill_time(#[case] fill_time: FillTime) {
        let mut builder = DatasetBuilder::new("values");
        builder.with_i32_data(&[1]).with_fill_time(fill_time);
        let result = PreparedDataset::parse(LengthWidth::Eight, builder)
            .unwrap()
            .into_overwrite();
        let Err(Error::EditUnsupported(reason)) = result else {
            panic!("expected an unsupported overwrite option");
        };
        assert_eq!(
            reason,
            "write_dataset overwrites values only; it cannot change the fill time (set it when the dataset is created)"
        );
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::chunks(true)]
    #[case::producer(false)]
    fn typed_unallocated_declarations_reject_providers(
        #[case] chunks: bool,
        #[values(false, true)] declaration_first: bool,
    ) {
        let mut builder = DatasetBuilder::new("schema");
        if declaration_first {
            builder.with_unallocated_storage_for::<u8>(&[0]);
        }
        if chunks {
            builder.raw_chunks = Some(raw_chunks());
        } else {
            builder.produced = Some(produced_bytes());
        }
        if !declaration_first {
            builder.with_unallocated_storage_for::<u8>(&[0]);
        }
        let Err(error) = PreparedDataset::parse(LengthWidth::Eight, builder) else {
            panic!("expected conflicting storage sources");
        };
        assert_eq!(error, FormatError::ConflictingDatasetStorage);
    }

    #[cfg(feature = "std")]
    #[rstest]
    #[case::chunks(true)]
    #[case::producer(false)]
    fn incompatible_fills_are_rejected_without_reading_providers(#[case] chunks: bool) {
        let mut builder = DatasetBuilder::new("values");
        if chunks {
            builder.with_f32_data(&[1.0]).with_fill_value([1_u8; 4]);
            builder.data = None;
            builder.raw_chunks = Some(raw_chunks());
        } else {
            builder
                .with_data_producer(
                    crate::make_f32_type(),
                    &[1],
                    NonZeroU64::new(1).unwrap(),
                    Box::new(UnreadProvider),
                )
                .unwrap()
                .with_fill_value([1_u8; 4]);
        }
        let Err(error) = PreparedDataset::parse(LengthWidth::Eight, builder) else {
            panic!("expected an incompatible fill");
        };
        assert_eq!(error, FormatError::FillValueDatatypeMismatch);
    }

    struct UnreadProvider;

    impl ChunkProvider for UnreadProvider {
        fn chunk_bytes(&self, _: usize, _: &mut Vec<u8>) -> Result<(), FormatError> {
            Err(FormatError::Internal(
                "request parsing read the provider".into(),
            ))
        }
    }

    #[cfg(feature = "std")]
    impl DatasetDataProducer for UnreadProvider {
        fn block_bytes(&self, _: DatasetBlock, _: &mut Vec<u8>) -> Result<(), FormatError> {
            Err(FormatError::Internal(
                "request parsing read the provider".into(),
            ))
        }
    }

    fn raw_chunks() -> RawChunkPayload {
        RawChunkPayload {
            chunk_dims: vec![1],
            element_size: NonZeroUsize::new(1).unwrap(),
            flags: ChunkedLayoutFlags::new(0),
            pipeline_message: None,
            meta: Vec::new(),
            provider: AssertUnwindSafe(Box::new(UnreadProvider)),
        }
    }

    #[cfg(feature = "std")]
    fn produced_bytes() -> ProducedPayload {
        let mut builder = DatasetBuilder::new("values");
        builder
            .with_data_producer(
                crate::make_u8_type(),
                &[0],
                NonZeroU64::new(1).unwrap(),
                Box::new(UnreadProvider),
            )
            .unwrap();
        builder.produced.take().unwrap()
    }
}
