//! Dataset requests, backend preparation, and deferred element references.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::Dataspace;
use hdf5_pure_core::DataspaceType;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FillTime;
use hdf5_pure_core::LengthWidth;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::write;

use crate::attribute_request::{self, PreparedAttributes};
use crate::chunked_write::{ChunkOptions, StorageAllocation};
use crate::error::Error;
use crate::error::FormatError;
use crate::object_path::ObjectTarget;
#[cfg(feature = "provenance")]
use crate::provenance::Provenance;
use crate::type_builders::{
    AttributeSpecs, DatasetBuilder, MAX_DATASET_RANK, ObjectRefPatch, ObjectRefTarget,
    ProducedPayload, RawChunkPayload, UNLIMITED_DIMENSION, VlStringStaging,
};

mod fill;

pub use fill::{PreparedFill, StagedFill};

/// A dataset request with a nonzero element width and checked shape, payload, fill, and attributes.
///
/// Explicit creation options are preserved until conversion to a backend operation. Deferred
/// object and heap references remain unresolved.
pub struct PreparedDataset {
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
    /// `MAX_DATASET_RANK`, or [`FormatError::DatasetDimensionUnlimited`] if a current dimension
    /// is unlimited. Returns [`FormatError::LengthTooLarge`] if the request has a maximum shape and
    /// a dimension exceeds `length_width`.
    ///
    /// Returns [`FormatError::DatasetSizeOverflow`] if the byte extent overflows,
    /// [`FormatError::LogicalShapeDataMismatch`] if an allocated element buffer's length or a
    /// producer's declared byte length disagrees with that extent,
    /// [`FormatError::InvalidChunkGeometry`] if chunk dimensions or maxima are incompatible, or
    /// [`FormatError::FillValueSizeMismatch`] if a fill value is not one element wide. Returns
    /// [`FormatError::FillValueDatatypeMismatch`] if the fill's storage encoding is incompatible
    /// with the dataset datatype. Returns [`FormatError::DatasetReferenceTargetMismatch`] if the
    /// datatype's 8-byte object references are not at the positions of the staged reference
    /// targets. Propagates a staged fill type-construction error.
    ///
    /// With the `provenance` feature, returns [`FormatError::DatasetProvenanceRequiresData`] for a
    /// nonempty unallocated declaration with requested checksums. Propagates datatype, storage,
    /// and attribute preparation errors.
    pub fn parse(length_width: LengthWidth, builder: DatasetBuilder) -> Result<Self, FormatError> {
        let DatasetBuilder {
            name: _,
            datatype,
            shape,
            maxshape,
            data,
            attrs,
            chunk_options,
            raw_chunks,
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
            produced,
            allocation,
            shape.contains(&0),
            reference_targets,
            vl_string_staging,
        )?;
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
        let width = dt.stored_size(OffsetWidth::Eight)?;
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
        let region_len = storage
            .produced()
            .map_or(storage.raw().len() as u64, ProducedPayload::total_bytes);
        if !unallocated && storage.chunks().is_none() && region_len != extent {
            return Err(FormatError::LogicalShapeDataMismatch {
                expected: extent,
                actual: region_len,
                element_size: width.into(),
            });
        }
        storage.require_targets_at_object_references(&dt)?;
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
            FormatError::InvalidDataspaceDimensionCount { .. } => {
                FormatError::InvalidChunkGeometry(
                    "maxshape must have the same rank as the dataset shape",
                )
            }
            FormatError::DataspaceMaximumTooSmall { .. } => FormatError::InvalidChunkGeometry(
                "maxshape must be at least the current shape in every dimension",
            ),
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
    /// edge filtering on contiguous storage, or [`FormatError::DatasetRawDataDatatypeUnsupported`]
    /// if it has element bytes without staged heap references under a datatype that contains
    /// variable-length data, or without staged reference targets under one that contains
    /// references.
    pub(crate) fn into_whole_file(self) -> Result<WholeFileDataset, FormatError> {
        self.metadata
            .chunk_options
            .validate_partial_edge_filtering(self.metadata.ds.max_dimensions())?;
        let has_raw_variable_length = !self.storage.has_staged_vl_references()
            && hdf5_pure_format::__private::datatype_holds_variable_length(&self.metadata.dt);
        let has_raw_references = self.storage.reference_targets().is_none()
            && hdf5_pure_format::__private::datatype_holds_object_address(&self.metadata.dt);
        if !self.storage.raw().is_empty() && (has_raw_variable_length || has_raw_references) {
            return Err(FormatError::DatasetRawDataDatatypeUnsupported);
        }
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
    pub fn into_in_place(self) -> Result<InPlaceDataset, Error> {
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
    pub fn into_overwrite(self) -> Result<ValueOverwrite, Error> {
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
pub struct DatasetMetadata {
    /// The element datatype, including the definition of a requested committed datatype.
    pub dt: Datatype,
    pub element_size: NonZeroUsize,
    /// The checked current dimensions and optional compatible maximum dimensions.
    pub ds: Dataspace,
    /// The logical byte length, including elements whose storage remains unallocated.
    pub extent: u64,
    pub attrs: PreparedAttributes,
    pub chunk_options: ChunkOptions,
    /// One checked fill element, or `None` for the library default.
    pub fill: Option<PreparedFill>,
    /// The explicitly supplied fill policy, before default normalization.
    pub fill_time: Option<FillTime>,
    /// The committed datatype target awaiting address resolution, if supplied.
    pub committed_datatype_target: Option<ObjectTarget>,
    /// Inputs for attributes generated from the prepared element bytes.
    #[cfg(feature = "provenance")]
    pub provenance: Option<Provenance>,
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
pub struct InPlaceDataset {
    pub metadata: DatasetMetadata,
    pub storage: PreparedElements,
    /// Attribute collections awaiting placement.
    pub vl_attrs: Vec<(usize, Vec<Vec<u8>>)>,
}

/// Replacement values without creation options, pending compatibility with an existing dataset.
pub struct ValueOverwrite {
    pub dt: Datatype,
    pub ds: Dataspace,
    bytes: PreparedBytes,
}

impl ValueOverwrite {
    /// Converts canonical variable-length payloads to the destination's stored representation.
    ///
    /// Checks dataspace dimensions and deferred collection sizes before returning the replacement.
    ///
    /// # Errors
    ///
    /// Returns reference-width errors from [`attribute_request::require_reference_width`],
    /// dataspace errors from [`write::Dataspace::new`], or conversion
    /// errors from `PreparedBytes::prepare_widths`.
    pub fn into_widths(mut self, widths: FormatWidths) -> Result<Self, FormatError> {
        attribute_request::require_reference_width(widths, &self.dt)?;
        write::Dataspace::new(&self.ds, widths.lengths)?;
        self.bytes.prepare_widths(widths, &self.dt)?;
        Ok(self)
    }

    /// Takes the replacement buffer and deferred heap staging, leaving an empty buffer and `None`.
    pub fn take_payload(&mut self) -> (Vec<u8>, Option<VlStringStaging>) {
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
    pub fn raw(&self) -> &[u8] {
        &self.bytes.raw
    }

    /// Returns `true` if all deferred element references are resolved.
    pub fn elements_resolved(&self) -> bool {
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
    pub fn parse(
        data: Option<Vec<u8>>,
        chunks: Option<RawChunkPayload>,
        produced: Option<ProducedPayload>,
        allocation: StorageAllocation,
        empty: bool,
        reference_targets: Option<Vec<ObjectRefPatch>>,
        vl_string_staging: Option<VlStringStaging>,
    ) -> Result<Self, FormatError> {
        let deferred = reference_targets.is_some() || vl_string_staging.is_some();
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
    /// `crate::type_builders::patch_vl_refs_masked_with_width`.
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
        resolve: impl FnMut(&ObjectRefTarget) -> Result<RelativeAddress, E>,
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
            Self::Chunks(_) | Self::Produced(_) => Err(FormatError::Internal(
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
            Self::Elements(_) | Self::Produced(_) => None,
        }
    }

    /// Returns the provider and declared lengths for contiguous data, if supplied.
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
            Self::Chunks(_) | Self::Produced(_) => Err(FormatError::Internal(
                "element patching requires an in-memory dataset".into(),
            )),
        }
    }

    /// Checks that the staged targets and `datatype`'s object references have the same offsets.
    fn require_targets_at_object_references(&self, datatype: &Datatype) -> Result<(), FormatError> {
        let Some(patches) = self.reference_targets() else {
            return Ok(());
        };
        if patches.is_empty() && self.raw().is_empty() {
            return Ok(());
        }
        let slots = hdf5_pure_format::__private::embedded_reference_slots(datatype)
            .ok_or(FormatError::DatasetReferenceTargetMismatch)?;
        let reference_offsets = || {
            slots
                .stored_references(self.raw())
                .map(|reference| reference.map(|(byte_offset, _)| byte_offset))
        };
        let target_offsets = patches.iter().map(|patch| patch.byte_offset);
        if reference_offsets().eq(target_offsets.clone().map(Ok)) {
            return Ok(());
        }
        // Compound members can be declared in any offset order.
        let mut reference_offsets = reference_offsets().collect::<Result<Vec<_>, _>>()?;
        let mut target_offsets = target_offsets.collect::<Vec<_>>();
        reference_offsets.sort_unstable();
        target_offsets.sort_unstable();
        if reference_offsets != target_offsets {
            return Err(FormatError::DatasetReferenceTargetMismatch);
        }
        Ok(())
    }

    fn elements(&self) -> Option<&PreparedElements> {
        match self {
            Self::Elements(elements) => Some(elements),
            Self::Chunks(_) | Self::Produced(_) => None,
        }
    }
}

/// Element storage supported by in-place dataset creation.
///
/// Providers are represented separately in `PreparedStorage`.
pub enum PreparedElements {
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
    /// Returns reference-width errors from [`attribute_request::require_reference_width`] or
    /// conversion errors from `PreparedBytes::prepare_widths`.
    pub fn into_widths(
        mut self,
        widths: FormatWidths,
        datatype: &Datatype,
    ) -> Result<Self, FormatError> {
        attribute_request::require_reference_width(widths, datatype)?;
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
    pub fn raw_mut(&mut self) -> Result<&mut Vec<u8>, FormatError> {
        Ok(&mut self.bytes_mut()?.raw)
    }

    /// Takes the unresolved object-reference targets, leaving `None`.
    pub fn take_reference_targets(&mut self) -> Option<Vec<ObjectRefPatch>> {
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
    /// `crate::type_builders::patch_vl_refs_masked_with_width`.
    pub fn resolve_vl_references(
        &mut self,
        offsets: OffsetWidth,
        addresses: &[u64],
    ) -> Result<(), FormatError> {
        self.bytes_mut()?.resolve_vl_references(offsets, addresses)
    }

    /// Returns the element bytes, or an empty slice for storage with no element buffer.
    pub fn raw(&self) -> &[u8] {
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
    pub fn resolved_bytes(&self) -> Result<&[u8], FormatError> {
        match self {
            Self::Bytes(bytes) => bytes.resolved_bytes(),
            Self::Unallocated => Ok(&[]),
        }
    }

    /// Returns `true` if all deferred element references are resolved.
    pub fn elements_resolved(&self) -> bool {
        match self {
            Self::Bytes(bytes) => bytes.elements_resolved(),
            Self::Unallocated => true,
        }
    }

    /// Returns the allocation policy for element storage.
    pub fn allocation(&self) -> StorageAllocation {
        match self {
            Self::Bytes(_) => StorageAllocation::Allocated,
            Self::Unallocated => StorageAllocation::Unallocated,
        }
    }

    /// Returns the unresolved object-reference targets, if present.
    pub fn reference_targets(&self) -> Option<&[ObjectRefPatch]> {
        match self {
            Self::Bytes(bytes) => bytes.reference_targets.as_deref(),
            Self::Unallocated => None,
        }
    }

    /// Returns `true` if variable-length element references await heap-address resolution.
    pub fn has_staged_vl_references(&self) -> bool {
        match self {
            Self::Bytes(bytes) => bytes.vl_patch_offsets.is_some(),
            Self::Unallocated => false,
        }
    }

    /// Returns the global heap collections for unresolved variable-length element references.
    pub fn staged_vl_collections(&self) -> Option<&[Vec<u8>]> {
        match self {
            Self::Bytes(bytes) if bytes.vl_patch_offsets.is_some() => {
                bytes.heap_collections.as_deref()
            }
            Self::Bytes(_) | Self::Unallocated => None,
        }
    }

    /// Returns the global heap collections owned by this dataset, before or after reference
    /// resolution.
    pub fn heap_collections(&self) -> Option<&[Vec<u8>]> {
        match self {
            Self::Bytes(bytes) => bytes.heap_collections.as_deref(),
            Self::Unallocated => None,
        }
    }

    /// Returns the byte offsets of unresolved variable-length element references, if staged.
    pub fn vl_patch_offsets(&self) -> Option<&[usize]> {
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
pub struct PreparedBytes {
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
    pub fn new(raw: Vec<u8>) -> Self {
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
        mut resolve: impl FnMut(&ObjectRefTarget) -> Result<RelativeAddress, E>,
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
    /// Returns collection-size errors from [`attribute_request::validate_collections`] or
    /// conversion errors from [`hdf5_pure_format::__private::narrow_variable_length_references`].
    /// A conversion error can leave the buffer partially modified.
    fn prepare_widths(
        &mut self,
        widths: FormatWidths,
        datatype: &Datatype,
    ) -> Result<(), FormatError> {
        if let Some(collections) = &self.heap_collections {
            attribute_request::validate_collections(widths, collections)?;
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
    use core::num::NonZeroU64;
    use core::num::NonZeroUsize;
    use core::panic::AssertUnwindSafe;

    use hdf5_pure_core::Datatype;
    use hdf5_pure_core::FillTime;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_format::__private::ChunkedLayoutFlags;
    use rstest::rstest;

    use crate::Error;
    use crate::chunked_write::{ChunkProvider, StorageAllocation};
    use crate::error::FormatError;
    use crate::type_builders::{
        DatasetBlock, DatasetBuilder, DatasetBuilderExt, DatasetDataProducer, ObjectRefPatch,
        ObjectRefTarget, ProducedPayload, RawChunkPayload, VlStringStaging,
    };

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
            None,
            StorageAllocation::Allocated,
            false,
            object.then(|| {
                vec![ObjectRefPatch {
                    byte_offset: 0,
                    target: ObjectRefTarget::Raw(RelativeAddress::new(0x1234)),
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
            None,
            StorageAllocation::Allocated,
            false,
            Some(vec![ObjectRefPatch {
                byte_offset: 16,
                target: ObjectRefTarget::Raw(RelativeAddress::new(0x1111)),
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
        let storage =
            PreparedStorage::parse(None, None, None, allocation, true, None, None).unwrap();
        assert_eq!(storage.allocation(), allocation);
        assert_eq!(storage.raw(), b"");
        assert!(storage.elements_resolved());
        assert_eq!(storage.resolved_bytes().unwrap(), b"");
        assert!(storage.reference_targets().is_none());
        assert!(!storage.has_staged_vl_references());
        assert!(storage.heap_collections().is_none());
    }

    #[rstest]
    #[case::default_policy(FillTime::IfSet)]
    #[case::allocate(FillTime::Alloc)]
    #[case::never(FillTime::Never)]
    fn overwrites_reject_explicit_fill_time(#[case] fill_time: FillTime) {
        let mut builder = DatasetBuilder::new("values");
        builder.with_data::<i32>(&[1]).with_fill_time(fill_time);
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

    #[rstest]
    #[case::chunks(true)]
    #[case::producer(false)]
    fn incompatible_fills_are_rejected_without_reading_providers(#[case] chunks: bool) {
        let mut builder = DatasetBuilder::new("values");
        if chunks {
            builder.with_data::<f32>(&[1.0]).with_fill_value([1_u8; 4]);
            builder.data = None;
            builder.raw_chunks = Some(raw_chunks());
        } else {
            builder
                .with_data_producer(
                    Datatype::f32(),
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

    fn produced_bytes() -> ProducedPayload {
        let mut builder = DatasetBuilder::new("values");
        builder
            .with_data_producer(
                Datatype::u8(),
                &[0],
                NonZeroU64::new(1).unwrap(),
                Box::new(UnreadProvider),
            )
            .unwrap();
        builder.produced.take().unwrap()
    }
}
