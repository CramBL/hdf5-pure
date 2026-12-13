//! File layout and emission from an indexed source of object metadata.
//!
//! The writer reconstructs individual objects during planning and emission. Per-object records
//! retain allocations, object-use counts, and occupied chunk records with logical slots. The plan
//! also retains serialized file-space managers and PAGE array block addresses. The writer
//! serializes PAGE arrays from retained metadata. Source and provider storage have separate costs.
//! The writer uses eight-byte address and length fields independently of the source widths.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU64;
#[cfg(feature = "std")]
use std::io::{BufWriter, Write};
#[cfg(feature = "std")]
use std::path::Path;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileSpaceSettingsExt;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::DenseAttrCreationOrder;
use hdf5_pure_format::__private::DenseAttrFixup;
use hdf5_pure_format::__private::DenseLinkPlan;
use hdf5_pure_format::__private::GroupInfo;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::GroupPhaseChange;
use hdf5_pure_format::__private::LinkCreationOrderIndex;
use hdf5_pure_format::__private::LinkCreationPolicy;
use hdf5_pure_format::__private::ModernSuperblockLayout;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use hdf5_pure_format::__private::write;
#[cfg(feature = "std")]
use hdf5_pure_fs::__private::DeferredFileWriter;
use hdf5_pure_space::__private::AllocationClass;

use super::layout;
use super::layout::Allocation;
use super::layout::ArrayAllocation;
use super::layout::ObjectAllocation;
use super::layout::ObjectMeasure;
use super::preparation::PreparedAttributes;
use super::preparation::PreparedDataset;
use super::preparation::VlPatch;
use crate::FileSpaceSettings;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::attribute::AttributeMessage;
use crate::attribute_info::AttributeInfoMessage;
use crate::byte_writer::ByteWriter;
#[cfg(feature = "std")]
use crate::byte_writer::IoWriter;
use crate::chunked_write::ChunkedMeasure;
use crate::chunked_write::CompressedChunkSet;
use crate::chunked_write::EmptyChunkIndex;
use crate::chunked_write::VerbatimPayload;
use crate::convert::Narrow;
use crate::datatype::Datatype;
use crate::error::Error;
use crate::error::FormatError;
use crate::file_allocation::FileAllocation;
use crate::file_emission::EmissionError;
use crate::file_emission::Reservation;
use crate::file_space_info;
use crate::file_space_info::DEFAULT_THRESHOLD;
use crate::file_space_info::FileSpaceStrategy;
use crate::free_space_manager::EncodedManager;
use crate::libver::LibVer;
use crate::libver::LibVerExt;
use crate::libver::WritableTarget;
use crate::link_info::LinkInfoMessage;
use crate::link_phase_change::{LinkPhaseChange, LinkPhaseChangeExt, LinkStorage};
use crate::object_path::ObjectPathBuf;
use crate::object_path::ObjectTarget;
use crate::shared_message::DatatypeLocation;
use crate::type_builders;
use crate::type_builders::AttributeSpecs;
use crate::type_builders::DatasetBuilder;
use crate::type_builders::ObjectRefTarget;
use crate::type_builders::SharedHeapCollections;
use crate::width::OffsetWidth;

mod inherited;

#[cfg(any(feature = "std", test))]
pub(crate) use inherited::AttributeReconstruction;
pub(crate) use inherited::InheritedHeader;

/// An indexed source of reproducible object metadata and encoded links.
///
/// The final index identifies the root group. Indices, links, and object contents must remain
/// consistent across calls during planning and emission.
pub(crate) trait ObjectSource {
    /// Returns the number of objects, including the root group.
    fn len(&self) -> usize;

    /// Reconstructs the object at `index` with unresolved destination addresses.
    ///
    /// # Errors
    ///
    /// Propagates source reading and object preparation errors.
    fn load(&self, index: usize) -> Result<Object, Error>;

    /// Releases source state retained for initial object measurement.
    ///
    /// Called after metadata reservation and before final layout checks and emission.
    /// The default implementation is empty.
    fn finish_planning(&self) {}

    /// Returns the encoded links of the object at `index`.
    ///
    /// Link records may borrow from the source. Hard links include the target object's source
    /// index. Soft and external links retain their encoded targets. The reader reports errors for
    /// individual links.
    ///
    /// # Errors
    ///
    /// Propagates source reading and object index errors.
    fn links(
        &self,
        index: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error>;

    /// Resolves a committed datatype target to its source object index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a source index is outside the source. Propagates
    /// path resolution errors.
    fn datatype_index(&self, target: &ObjectTarget) -> Result<usize, Error> {
        match target {
            ObjectTarget::Path(path) => self.resolve(path),
            ObjectTarget::SourceIndex(index) if *index < self.len() => Ok(*index),
            ObjectTarget::SourceIndex(_) => Err(inconsistent().into()),
        }
    }

    /// Returns the index of the object at `path` under the root group.
    ///
    /// # Errors
    ///
    /// Propagates path resolution errors.
    fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error>;
}

/// An encoded link and the source object index for a hard target.
pub(crate) struct SourceLink<'a> {
    /// The stored name, target, character set, and creation index.
    pub(crate) link: Cow<'a, OwnedLink>,
    /// The hard target's source index, or [`None`] for a soft or external link.
    pub(crate) target: Option<usize>,
}

/// A prepared object and its variable-length attribute heap collections.
///
/// The strings of the object's attributes share its collections. Dataset element heap
/// collections are held in prepared storage.
pub(crate) struct Object {
    /// Source metadata, absent for an object prepared with fresh defaults.
    inherited: Option<InheritedHeader>,
    kind: Kind,
    /// Where the strings of each variable-length attribute are in `attr_collections`.
    heaps: Vec<VlPatch>,
    attr_collections: Vec<Vec<u8>>,
}

impl Object {
    /// Prepares dataset metadata, attributes, and its storage source.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`PreparedDataset::prepare`].
    pub(crate) fn dataset(builder: DatasetBuilder) -> Result<Self, FormatError> {
        let mut attr_heap = SharedHeapCollections::new();
        let (dataset, heaps) = PreparedDataset::prepare(builder, &mut attr_heap)?;
        Ok(Self::new(
            Kind::Dataset(Box::new(dataset)),
            heaps,
            attr_heap.finish()?,
        ))
    }

    /// Prepares a group's attributes, link thresholds, entry estimates, and creation-order policy.
    ///
    /// Hard links are supplied separately through [`ObjectSource::links`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`PreparedAttributes::new`].
    pub(crate) fn group(
        attributes: &AttributeSpecs,
        group_info: GroupInfo,
        creation_order: LinkCreationPolicy,
    ) -> Result<Self, FormatError> {
        let mut attr_heap = SharedHeapCollections::new();
        let PreparedAttributes {
            messages,
            committed_datatype_targets,
            heaps,
        } = PreparedAttributes::new(attributes, &mut attr_heap)?;
        Ok(Self::new(
            Kind::Group {
                attributes: messages,
                group_info,
                creation_order,
                targets: committed_datatype_targets,
            },
            heaps,
            attr_heap.finish()?,
        ))
    }

    /// Prepares a committed datatype with a nonzero element size.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Datatype::element_size`].
    pub(crate) fn committed(datatype: Datatype) -> Result<Self, FormatError> {
        datatype.element_size()?;
        Ok(Self::new(Kind::Committed(datatype), Vec::new(), Vec::new()))
    }

    fn new(kind: Kind, heaps: Vec<VlPatch>, attr_collections: Vec<Vec<u8>>) -> Self {
        Self {
            inherited: None,
            kind,
            heaps,
            attr_collections,
        }
    }

    /// Attaches source metadata for attributes in their prepared name order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the source and prepared attribute counts differ.
    pub(crate) fn with_inherited(
        mut self,
        inherited: InheritedHeader,
    ) -> Result<Self, FormatError> {
        if inherited.count != self.attributes().len() {
            return Err(inconsistent());
        }
        self.inherited = Some(inherited);
        Ok(self)
    }

    /// Returns an iterator over the object's datatype, if any, and the datatypes of its attributes.
    fn datatypes(&self) -> impl Iterator<Item = &Datatype> {
        let datatype = match &self.kind {
            Kind::Committed(datatype) => Some(datatype),
            Kind::Dataset(dataset) => Some(dataset.datatype()),
            Kind::Group { .. } => None,
        };
        datatype.into_iter().chain(
            self.attributes()
                .iter()
                .map(|attribute| &attribute.datatype),
        )
    }

    /// Returns inherited prefix and creation metadata, or fresh header defaults.
    fn header_options(&self) -> super::HeaderOptions<'_> {
        match &self.inherited {
            Some(inherited) => super::HeaderOptions {
                prefix: inherited.prefix,
                widths: super::WIDTHS,
                creation: &inherited.creation,
            },
            None => super::HeaderOptions::UNTRACKED_WITHOUT_OPTIONAL_FIELDS,
        }
    }

    /// Adds dataset and attribute uses of committed datatypes to `references`.
    ///
    /// Compares the encoded bodies at the destination's eight-byte offset width.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::CommittedDatatypeMismatch`] if the encoded bodies differ, or
    /// [`FormatError::Internal`] if the target is a group or dataset or its index is outside
    /// `references`. Propagates errors from source loading, path resolution, and datatype preparation.
    fn count_uses(&self, source: &impl ObjectSource, references: &mut [u32]) -> Result<(), Error> {
        let mut use_type = |target: &ObjectTarget, datatype: &Datatype| -> Result<(), Error> {
            let index = source.datatype_index(target)?;
            let Kind::Committed(committed) = source.load(index)?.kind else {
                return Err(inconsistent().into());
            };
            let committed = write::Datatype::new(&committed, super::OFFSET_WIDTH)?;
            if !committed.matches_datatype(datatype)? {
                return Err(FormatError::CommittedDatatypeMismatch {
                    path: target.to_string(),
                    user: "a repacked object".into(),
                }
                .into());
            }
            let count = references.get_mut(index).ok_or_else(inconsistent)?;
            *count = count.saturating_add(1);
            Ok(())
        };
        for (index, target) in self.targets() {
            let attribute = self.attributes().get(*index).ok_or_else(inconsistent)?;
            use_type(target, &attribute.datatype)?;
        }
        if let Kind::Dataset(dataset) = &self.kind {
            if let Some(target) = &dataset.committed_datatype_target {
                use_type(target, dataset.datatype())?;
            }
        }
        Ok(())
    }

    /// Measures an object's metadata and data regions after assigning heap addresses.
    ///
    /// A committed datatype's record has a provisional header length of zero. The writer measures
    /// its header after counting all uses.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if heap allocations differ from the prepared collections.
    /// Propagates source link, heap patching, chunk preparation, and serialization errors.
    fn measure(
        mut self,
        source: &impl ObjectSource,
        index: usize,
        libver: LibVer,
        heaps: Vec<Allocation>,
    ) -> Result<Record, Error> {
        self.patch_heaps(&heaps)?;
        let dense = self.dense()?;
        let info = dense
            .as_ref()
            .map(|dense| dense.attribute_info_for_heap(StoredAddress::ZERO))
            .transpose()?;
        let (header, data, data_measure, array_payload, links, dense_links) = match &self.kind {
            Kind::Dataset(dataset) => {
                let chunks = self.chunks()?;
                let (measured, array_payload) = dataset.measure_source(
                    StoredAddress::ZERO,
                    chunks.as_ref(),
                    info.as_ref(),
                    libver,
                    self.header_options(),
                )?;
                (
                    measured.header_len as u64,
                    Some(Allocation {
                        address: StoredAddress::ZERO,
                        length: measured.data.length()?,
                    }),
                    measured.data,
                    array_payload,
                    None,
                    None,
                )
            }
            Kind::Group {
                attributes,
                group_info,
                creation_order,
                ..
            } => {
                let links = links_at(source, index, None)?;
                let dense = LinkPhaseChange::from_group_phase_change(group_info.phase_change())
                    .select_initial(links.len())
                    == LinkStorage::Dense;
                let storage = link_storage(links, *creation_order)?;
                let (links, plan) = if dense {
                    (
                        Vec::new(),
                        Some(
                            DenseLinkPlan::new(storage, super::LENGTH_WIDTH)
                                .map_err(super::dense_link_error)?,
                        ),
                    )
                } else {
                    (storage.into_links(), None)
                };
                let link_info = plan
                    .as_ref()
                    .map(|plan| plan.link_info(StoredAddress::ZERO))
                    .transpose()
                    .map_err(super::dense_link_error)?;
                let header = group_header(
                    &links,
                    attributes,
                    info.as_ref(),
                    link_info
                        .as_ref()
                        .unwrap_or(&compact_link_info(*creation_order)),
                    *group_info,
                    self.header_options(),
                )?;
                (
                    header.len() as u64,
                    None,
                    layout::DataMeasure::new(ByteLength::new(0), layout::DataKind::Contiguous),
                    None,
                    plan.as_ref().map(|plan| Allocation {
                        address: StoredAddress::ZERO,
                        length: ByteLength::new(plan.serialized_len()),
                    }),
                    link_info
                        .as_ref()
                        .map(|info| DenseLinks::new(info, group_info.phase_change()))
                        .transpose()?,
                )
            }
            Kind::Committed(_) => (
                0,
                None,
                layout::DataMeasure::new(ByteLength::new(0), layout::DataKind::Contiguous),
                None,
                None,
                None,
            ),
        };
        let preflight = !heaps.is_empty()
            || dense.is_some()
            || !self.targets().is_empty()
            || matches!(&self.kind, Kind::Dataset(dataset) if dataset.storage.reference_targets().is_some() || dataset.committed_datatype_target.is_some());
        Ok(Record {
            metadata: ObjectAllocation {
                header: Allocation {
                    address: StoredAddress::ZERO,
                    length: ByteLength::new(header),
                },
                attributes: dense.map(|dense| Allocation {
                    address: StoredAddress::ZERO,
                    length: ByteLength::new(dense.blob_len()),
                }),
                links,
            },
            data,
            data_measure,
            array_payload: array_payload.map(Box::new),
            array: None,
            dense_links,
            heaps,
            references: 1,
            preflight,
        })
    }

    fn attributes(&self) -> &[AttributeMessage] {
        match &self.kind {
            Kind::Dataset(dataset) => &dataset.attrs,
            Kind::Group { attributes, .. } => attributes,
            Kind::Committed(_) => &[],
        }
    }

    fn attributes_mut(&mut self) -> &mut [AttributeMessage] {
        match &mut self.kind {
            Kind::Dataset(dataset) => &mut dataset.attrs,
            Kind::Group { attributes, .. } => attributes,
            Kind::Committed(_) => &mut [],
        }
    }

    /// Returns attribute indices paired with committed datatype targets.
    fn targets(&self) -> &[(usize, ObjectTarget)] {
        match &self.kind {
            Kind::Dataset(dataset) => &dataset.attr_committed_datatype_targets,
            Kind::Group { targets, .. } => targets,
            Kind::Committed(_) => &[],
        }
    }

    /// Returns attribute heap collections followed by dataset element heap collections.
    fn collections(&self) -> impl Iterator<Item = &Vec<u8>> {
        let Self {
            inherited: _,
            kind,
            heaps: _,
            attr_collections,
        } = self;
        attr_collections.iter().chain(
            match kind {
                Kind::Dataset(dataset) => dataset.storage.heap_collections(),
                _ => None,
            }
            .into_iter()
            .flatten(),
        )
    }

    /// Returns the heap collection at `index` in [`Self::collections`] order.
    ///
    /// Returns [`None`] if `index` is outside that sequence.
    fn collection(&self, index: usize) -> Option<&Vec<u8>> {
        let Self {
            inherited: _,
            kind,
            heaps: _,
            attr_collections,
        } = self;
        if let Some(collection) = attr_collections.get(index) {
            return Some(collection);
        }
        let Kind::Dataset(dataset) = kind else {
            return None;
        };
        dataset
            .storage
            .heap_collections()?
            .get(index - attr_collections.len())
    }

    /// Assigns collection addresses to variable-length attribute and dataset references.
    ///
    /// `spans` has the order of [`Self::collections`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if collection counts, lengths, or attribute indices differ
    /// from the prepared metadata. Propagates the errors of [`type_builders::patch_vl_refs_at`]
    /// and errors accessing dataset element bytes.
    fn patch_heaps(&mut self, spans: &[Allocation]) -> Result<(), FormatError> {
        let Self {
            inherited: _,
            kind,
            heaps,
            attr_collections,
        } = self;
        let addresses: Vec<u64> = spans.iter().map(|span| span.address.get()).collect();
        let mut cursor = attr_collections.len();
        let attr_addresses = addresses.get(..cursor).ok_or_else(inconsistent)?;
        for patch in heaps.iter() {
            let attributes = match &mut *kind {
                Kind::Dataset(dataset) => &mut dataset.attrs,
                Kind::Group { attributes, .. } => attributes,
                Kind::Committed(_) => return Err(inconsistent()),
            };
            type_builders::patch_vl_refs_at(
                OffsetWidth::Eight,
                &mut attributes
                    .get_mut(patch.attr_index)
                    .ok_or_else(inconsistent)?
                    .raw_data,
                attr_addresses,
                &patch.locations,
            )?;
        }
        if let Kind::Dataset(dataset) = &mut *kind {
            if let Some(collections) = dataset.storage.staged_vl_collections() {
                let end = cursor + collections.len();
                let target_addresses = addresses.get(cursor..end).ok_or_else(inconsistent)?;
                dataset
                    .storage
                    .resolve_vl_references(OffsetWidth::Eight, target_addresses)?;
                cursor = end;
            }
        }
        if cursor != spans.len()
            || self
                .collections()
                .zip(spans)
                .any(|(bytes, span)| ByteLength::new(bytes.len().to_u64()) != span.length)
        {
            return Err(inconsistent());
        }
        Ok(())
    }

    /// Prepares dense attribute storage when the attributes require it.
    ///
    /// Uses inherited policy, current storage form, and creation metadata for reconstructed
    /// objects. Uses the default policy for fresh objects.
    ///
    /// # Errors
    ///
    /// Propagates attribute sizing and dense storage preparation errors.
    fn dense(&self) -> Result<Option<write::DenseAttrs>, FormatError> {
        let attributes = self.attributes();
        let dense = match &self.inherited {
            Some(inherited) => {
                super::select_attribute_storage(
                    super::WIDTHS,
                    attributes,
                    inherited.policy,
                    inherited.current,
                    inherited.count,
                )? == crate::attribute_policy::AttributeStorage::Dense
            }
            None => super::needs_dense_attrs(attributes)?,
        };
        if !dense {
            return Ok(None);
        }
        let fixups = self
            .heaps
            .iter()
            .map(|patch| DenseAttrFixup::GlobalHeap {
                attribute: patch.attr_index,
            })
            .chain(
                attributes
                    .iter()
                    .enumerate()
                    .filter_map(|(attribute, attr)| {
                        attr.datatype_location
                            .is_committed()
                            .then_some(DenseAttrFixup::CommittedDatatype { attribute })
                    }),
            );
        write::DenseAttrs::new(
            attributes,
            self.inherited
                .as_ref()
                .map_or(DenseAttrCreationOrder::Untracked, |inherited| {
                    inherited.creation.clone()
                }),
            fixups,
        )
        .map(Some)
    }

    /// Encodes chunks for a chunked dataset whose storage is not verbatim.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`PreparedDataset::compress_chunks`].
    fn chunks(&self) -> Result<Option<CompressedChunkSet>, FormatError> {
        match &self.kind {
            Kind::Dataset(dataset)
                if dataset.is_chunked()
                    && dataset.storage.chunks().is_none()
                    && dataset.storage.elements_resolved() =>
            {
                dataset.compress_chunks().map(Some)
            }
            _ => Ok(None),
        }
    }
}

/// The prepared content of a committed datatype, dataset, or group.
enum Kind {
    Committed(Datatype),
    Dataset(Box<PreparedDataset>),
    Group {
        attributes: Vec<AttributeMessage>,
        group_info: GroupInfo,
        creation_order: LinkCreationPolicy,
        /// Indices in `attributes` paired with their committed datatype targets.
        targets: Vec<(usize, ObjectTarget)>,
    },
}

/// Stored allocations and file metadata for emission from a retained source.
///
/// Object metadata is reconstructed from `source` for layout checks and emission. Records retain
/// allocation spans, counts, and metadata for occupied chunk arrays. Serialized file-space
/// managers are retained.
pub(crate) struct Plan<S> {
    source: S,
    records: Vec<Record>,
    libver: LibVer,
    extension: Option<(Allocation, Vec<u8>)>,
    managers: Vec<EncodedManager>,
    end: StoredAddress,
}

const SUPERBLOCK_LAYOUT: ModernSuperblockLayout = ModernSuperblockLayout::new(super::WIDTHS);

impl<S: ObjectSource> Plan<S> {
    /// Plans object allocations, resolves references, and checks metadata before output.
    ///
    /// Uses `inherited` when `bounds` is absent, upgrading the format for content that requires
    /// it. Each source object is reconstructed for measurement and, where needed, final checks.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::LibverTooOldForContent`] if explicit bounds cannot represent the
    /// content. Propagates source, preparation, allocation, and metadata serialization errors.
    pub(crate) fn new(
        source: S,
        settings: Option<FileSpaceSettings>,
        bounds: Option<(LibVer, LibVer)>,
        inherited: LibVer,
    ) -> Result<Self, Error> {
        let mut target = WritableTarget::parse(bounds)?;
        let mut libver = if bounds.is_some() {
            target.profile()
        } else {
            LibVer::resolve_writable(Some((LibVer::Earliest, inherited)))?
        };
        let mut latest = settings.is_some();
        let threshold = match settings {
            None => Some(ByteLength::new(DEFAULT_THRESHOLD)),
            Some(settings) if settings.strategy() == FileSpaceStrategy::FsmAggr => {
                Some(settings.threshold_length())
            }
            _ => None,
        };
        let paged = settings.filter(|settings| settings.strategy() == FileSpaceStrategy::Page);
        let aggregated = paged.is_none()
            && (threshold.is_some()
                || settings.is_some_and(|settings| settings.strategy() == FileSpaceStrategy::Aggr));
        let first_allocation = StoredAddress::new(SUPERBLOCK_LAYOUT.encoded_size().to_u64());
        let mut allocation = FileAllocation::new(first_allocation, aggregated, threshold);
        let mut collections = paged
            .map(|settings| layout::PagedCollections::new(first_allocation, settings.page_size()));
        let mut records = Vec::with_capacity(source.len());
        let mut references = vec![1u32; source.len()];
        for index in 0..source.len() {
            let object = source.load(index)?;
            target = target.with_datatypes(object.datatypes())?;
            object.count_uses(&source, &mut references)?;
            if let Kind::Dataset(dataset) = &object.kind {
                latest |= dataset.is_chunked();
            }
            let heaps = object
                .collections()
                .map(|bytes| match &mut collections {
                    Some(collections) => collections.reserve(ByteLength::new(bytes.len().to_u64())),
                    None => Ok(Allocation {
                        address: allocation
                            .reserve(ByteLength::new(bytes.len().to_u64()), AllocationClass::Raw)?,
                        length: ByteLength::new(bytes.len().to_u64()),
                    }),
                })
                .collect::<Result<Vec<_>, FormatError>>()?;
            records.push(object.measure(&source, index, libver, heaps)?);
        }
        if latest && bounds.is_none() {
            libver = LibVer::WRITER_DEFAULT;
        }
        if latest && libver < LibVer::V110 {
            return Err(FormatError::LibverTooOldForContent {
                content: if settings.is_some() {
                    "a file-space setting"
                } else {
                    "a chunked, filtered, or resizable dataset"
                },
                needs: LibVer::V110.name(),
                writing: libver.name(),
            }
            .into());
        }
        if let Some(collections) = &collections {
            allocation = FileAllocation::new(collections.end, false, None);
        }
        reserve_metadata(&source, &mut records, &references, &mut allocation)?;
        drop(references);
        source.finish_planning();
        let FileLayout {
            extension,
            end,
            managers,
        } = FileLayout::finish(allocation, collections, settings, &mut records)?;
        let plan = Self {
            source,
            records,
            libver,
            extension,
            managers,
            end,
        };
        plan.preflight()?;
        Ok(plan)
    }

    /// Serializes the planned file into memory.
    ///
    /// # Errors
    ///
    /// Returns the [`SourceEmissionError::Source`] errors of [`Self::finish_to_writer`].
    #[cfg(test)]
    pub(crate) fn finish(self) -> Result<Vec<u8>, Error> {
        let mut bytes = Vec::new();
        match self.finish_to_writer(&mut bytes) {
            Ok(()) => Ok(bytes),
            Err(SourceEmissionError::Source(error)) => Err(error),
            Err(SourceEmissionError::Writer(infallible)) => match infallible {},
        }
    }

    /// Writes the plan to `path`, creating the file on the first output write.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::finish_to`]. An emission failure can leave a partial file.
    #[cfg(feature = "std")]
    pub(crate) fn write(self, path: impl AsRef<Path>) -> Result<(), Error> {
        self.finish_to(DeferredFileWriter::new(path.as_ref()))
    }

    /// Writes planned regions to `writer` through a buffered [`Write`] sink.
    ///
    /// Flushes the buffer after [`Self::finish_to_writer`] emits the final padding.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] for output or flush failures, or the source and format errors of
    /// [`Self::finish_to_writer`].
    #[cfg(feature = "std")]
    pub(crate) fn finish_to(self, writer: impl Write) -> Result<(), Error> {
        let mut writer = IoWriter::new(BufWriter::new(writer));
        self.finish_to_writer(&mut writer)
            .map_err(|error| match error {
                SourceEmissionError::Source(error) => error,
                SourceEmissionError::Writer(error) => Error::Io(error),
            })?;
        writer.into_inner().flush()?;
        Ok(())
    }

    /// Writes planned regions to `writer` in ascending-address order.
    ///
    /// Retains one working object until another object is needed. The writer serializes PAGE
    /// arrays from retained chunk records or scalar geometry, separately from object
    /// reconstruction. Chunk providers supply verbatim payloads during data emission. For
    /// reconstructed encoded storage, the writer prepares chunks when emitting a header or data
    /// region.
    ///
    /// # Errors
    ///
    /// Returns [`SourceEmissionError::Source`] with [`Error::Format`] containing
    /// [`FormatError::Internal`] if reconstructed output differs from its planned spans, or with
    /// source, reference-resolution, serialization, and provider errors. Returns
    /// [`SourceEmissionError::Writer`] with the original error if a write fails.
    pub(crate) fn finish_to_writer<W: ByteWriter>(
        self,
        writer: &mut W,
    ) -> Result<(), SourceEmissionError<W::Error>> {
        let Self {
            source: _,
            records,
            libver,
            extension,
            managers,
            end,
        } = &self;
        let eof = BaseAddress::ZERO.resolve(*end)?;
        let superblock = write::Superblock::from_fields(
            SUPERBLOCK_LAYOUT,
            super::superblock_status(*libver),
            BaseAddress::ZERO,
            extension.as_ref().map(|(span, _)| span.address),
            eof,
            records
                .last()
                .ok_or_else(inconsistent)?
                .metadata
                .header
                .address,
        )?;
        super::put_superblock(writer, &superblock)?;
        let mut spans = Vec::new();
        for (index, record) in records.iter().enumerate() {
            spans.push(
                record
                    .metadata
                    .header
                    .reservation(BaseAddress::ZERO, Part::Header(index))?,
            );
            if let Some(span) = record.metadata.attributes {
                spans.push(span.reservation(BaseAddress::ZERO, Part::Attributes(index))?);
            }
            if let Some(span) = record.metadata.links {
                spans.push(span.reservation(BaseAddress::ZERO, Part::Links(index))?);
            }
            for (collection, &span) in record.heaps.iter().enumerate() {
                spans.push(span.reservation(BaseAddress::ZERO, Part::Heap(index, collection))?);
            }
            if let Some(span) = record.data.filter(|span| !span.length.is_zero()) {
                spans.push(
                    span.reservation(
                        BaseAddress::ZERO,
                        record
                            .data_measure
                            .empty_index()
                            .map_or(Part::Data(index), Part::EmptyIndex),
                    )?,
                );
            }
        }
        for (index, record) in records.iter().enumerate() {
            if let Some(array) = &record.array {
                spans.push(array.reservation(BaseAddress::ZERO, Part::Array(index))?);
            }
        }
        if let Some((span, _)) = extension.as_ref() {
            spans.push(Reservation::new(
                BaseAddress::ZERO,
                span.address,
                span.length,
                Part::Extension,
            )?);
        }
        for (index, manager) in managers.iter().enumerate() {
            spans.push(Reservation::new(
                BaseAddress::ZERO,
                manager.header_address,
                ByteLength::new(manager.header().len() as u64),
                Part::ManagerHeader(index),
            )?);
            spans.push(Reservation::new(
                BaseAddress::ZERO,
                manager.section_list_address,
                ByteLength::new(manager.section_list().len() as u64),
                Part::ManagerSections(index),
            )?);
        }
        spans.sort_unstable_by_key(Reservation::start);
        let mut working = None;
        for span in spans {
            let (range, part) = span.into_parts();
            let start = range.start();
            let end = range.end();
            pad(writer, start)?;
            if let Some(index) = part.object() {
                if !working
                    .as_ref()
                    .is_some_and(|(current, _, _)| *current == index)
                {
                    drop(working.take());
                    let object = self.load(index)?;
                    working = Some((index, object, None));
                }
            }
            match part {
                Part::Array(index) => self.records[index].emit_array(writer)?,
                Part::EmptyIndex(index) => super::preparation::emit_empty_index(
                    writer,
                    BaseAddress::ZERO,
                    index,
                    BaseAddress::ZERO.relative(start)?,
                )?,
                Part::Links(index) => writer
                    .put(&self.links(
                        index,
                        Allocation {
                            address: BaseAddress::ZERO.relative(start)?,
                            length: ByteLength::new(range.length()),
                        },
                    )?)
                    .map_err(SourceEmissionError::Writer)?,
                Part::Extension => writer
                    .put(&extension.as_ref().ok_or_else(inconsistent)?.1)
                    .map_err(SourceEmissionError::Writer)?,
                Part::ManagerHeader(index) => writer
                    .put(managers[index].header())
                    .map_err(SourceEmissionError::Writer)?,
                Part::ManagerSections(index) => writer
                    .put(managers[index].section_list())
                    .map_err(SourceEmissionError::Writer)?,
                part => {
                    let (index, object, chunks) = working.as_mut().ok_or_else(inconsistent)?;
                    if chunks.is_none() && matches!(part, Part::Header(_) | Part::Data(_)) {
                        *chunks = object.chunks()?;
                    }
                    match part {
                        Part::Header(_) => writer
                            .put(&self.header(*index, object, chunks.as_ref())?)
                            .map_err(SourceEmissionError::Writer)?,
                        Part::Attributes(_) => writer
                            .put(&self.attributes(
                                object,
                                Allocation {
                                    address: BaseAddress::ZERO.relative(start)?,
                                    length: ByteLength::new(range.length()),
                                },
                            )?)
                            .map_err(SourceEmissionError::Writer)?,
                        Part::Heap(_, collection) => writer
                            .put(object.collection(collection).ok_or_else(inconsistent)?)
                            .map_err(SourceEmissionError::Writer)?,
                        Part::Data(_) => {
                            let Kind::Dataset(dataset) = &mut object.kind else {
                                return Err(inconsistent().into());
                            };
                            self.records[*index].emit_data(writer, dataset, chunks.as_ref())?;
                        }
                        _ => return Err(inconsistent().into()),
                    }
                }
            }
            if writer.position() != end {
                return Err(inconsistent().into());
            }
        }
        pad(writer, eof)?;
        Ok(())
    }

    /// Checks relocated metadata and lengths for records that require destination addresses.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if emitted lengths would differ from the reservations.
    /// Propagates source loading, relocation, and serialization errors.
    fn preflight(&self) -> Result<(), Error> {
        for index in 0..self.records.len() {
            if !self.records[index].preflight {
                continue;
            }
            let object = self.load(index)?;
            let chunks = object.chunks()?;
            let record = &self.records[index];
            check_length(
                &self.header(index, &object, chunks.as_ref())?,
                record.metadata.header,
            )?;
            if let Some(span) = record.metadata.attributes {
                check_length(&self.attributes(&object, span)?, span)?;
            }
            if let (Kind::Dataset(dataset), Some(span)) = (&object.kind, record.data) {
                let length = if record.data_measure.is_chunked() {
                    dataset
                        .build_chunked(
                            span.address,
                            chunks.as_ref(),
                            &record.data_measure,
                            record.array_address()?,
                        )?
                        .data
                        .len()
                } else {
                    dataset.contiguous_len()
                };
                let expected = if record.array.is_some() {
                    record.data_measure.payload_length()
                } else {
                    ByteLength::new(length)
                };
                if expected != span.length {
                    return Err(inconsistent().into());
                }
            }
        }
        Ok(())
    }

    /// Reconstructs an object and resolves its heap, committed datatype, and object references.
    ///
    /// # Errors
    ///
    /// Propagates source loading, reference resolution, heap patching, and content hash errors.
    fn load(&self, index: usize) -> Result<Object, Error> {
        let mut object = self.source.load(index)?;
        let record = self.records.get(index).ok_or_else(inconsistent)?;
        object.patch_heaps(&record.heaps)?;
        let locations = object
            .targets()
            .iter()
            .map(|(index, target)| self.target_address(target).map(|address| (*index, address)))
            .collect::<Result<Vec<_>, Error>>()?;
        for (index, location) in locations {
            object
                .attributes_mut()
                .get_mut(index)
                .ok_or_else(inconsistent)?
                .datatype_location = DatatypeLocation::Committed(location);
        }
        if let Kind::Dataset(dataset) = &mut object.kind {
            if let Some(target) = &dataset.committed_datatype_target {
                dataset.dt_location = DatatypeLocation::Committed(self.target_address(target)?);
            }
            if dataset.storage.reference_targets().is_some() {
                dataset
                    .storage
                    .resolve_object_references(|target| match target {
                        ObjectRefTarget::Path(path) => self.address(path),
                        ObjectRefTarget::Raw(address) => Ok(*address),
                        ObjectRefTarget::SourceIndex(index) => self.address_at(*index),
                    })?;
            }
            #[cfg(feature = "provenance")]
            if let Some(hash) = dataset.pending_hash.take() {
                hash.complete(&mut dataset.attrs, dataset.storage.raw())?;
            }
        }
        Ok(object)
    }

    /// Returns the destination header address for a source object index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `index` is outside the plan.
    fn address_at(&self, index: usize) -> Result<StoredAddress, Error> {
        Ok(self
            .records
            .get(index)
            .ok_or_else(inconsistent)?
            .metadata
            .header
            .address)
    }

    /// Returns the destination address of a committed datatype target.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ObjectSource::datatype_index`] and [`Self::address_at`].
    fn target_address(&self, target: &ObjectTarget) -> Result<StoredAddress, Error> {
        self.address_at(self.source.datatype_index(target)?)
    }

    /// Returns the destination header address for a source object path.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if a resolved index is outside the plan. Propagates
    /// path resolution errors.
    fn address(&self, path: &ObjectPathBuf) -> Result<StoredAddress, Error> {
        Ok(self
            .records
            .get(self.source.resolve(path)?)
            .ok_or_else(inconsistent)?
            .metadata
            .header
            .address)
    }

    /// Serializes an object's header using its planned addresses and committed-type use count.
    ///
    /// # Errors
    ///
    /// Propagates source link, chunk measurement, dense metadata, and header serialization errors.
    fn header(
        &self,
        index: usize,
        object: &Object,
        chunks: Option<&CompressedChunkSet>,
    ) -> Result<Vec<u8>, Error> {
        let record = &self.records[index];
        let info = object
            .dense()?
            .map(|dense| {
                dense.attribute_info_for_heap(
                    record.metadata.attributes.ok_or_else(inconsistent)?.address,
                )
            })
            .transpose()?;
        Ok(match &object.kind {
            Kind::Dataset(dataset) => {
                let address = record
                    .data
                    .map_or(super::UNDEF_ADDRESS, |span| span.address);
                let measured = dataset
                    .is_chunked()
                    .then(|| {
                        if record.array.is_some() {
                            let built = dataset.build_chunked(
                                address,
                                chunks,
                                &record.data_measure,
                                record.array_address()?,
                            )?;
                            Ok(ChunkedMeasure {
                                data_len: built.data.len(),
                                layout: built.layout,
                                pipeline_message: built.pipeline_message,
                            })
                        } else {
                            dataset.measure_chunked(address, chunks)
                        }
                    })
                    .transpose()?;
                if let Some(measured) = &measured {
                    if ByteLength::new(measured.data_len) != record.data_measure.length()? {
                        return Err(inconsistent().into());
                    }
                }
                dataset.build_header(
                    address,
                    measured.as_ref().map(|measured| {
                        (
                            measured.layout.as_prepared(),
                            measured.pipeline_message.as_deref(),
                        )
                    }),
                    info.as_ref(),
                    self.libver,
                    object.header_options(),
                )?
            }
            Kind::Group {
                attributes,
                group_info,
                creation_order,
                ..
            } => {
                let link_info = record
                    .link_info()?
                    .unwrap_or_else(|| compact_link_info(*creation_order));
                let links = if link_info.fractal_heap_address().is_some() {
                    Vec::new()
                } else {
                    links_at(&self.source, index, Some(&self.records))?
                };
                group_header(
                    &links,
                    attributes,
                    info.as_ref(),
                    &link_info,
                    *group_info,
                    object.header_options(),
                )?
            }
            Kind::Committed(datatype) => {
                let datatype = write::Datatype::new(datatype, super::OFFSET_WIDTH)?;
                super::build_committed_datatype_oh(datatype, record.references)?
            }
        })
    }

    /// Serializes dense attribute storage at its reserved address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the object has no dense attribute storage. Propagates
    /// dense attribute preparation and serialization errors.
    fn attributes(&self, object: &Object, span: Allocation) -> Result<Vec<u8>, FormatError> {
        let prepared = object.dense()?.ok_or_else(inconsistent)?;
        Ok(super::finalize_dense_attrs(prepared, object.attributes())?
            .build(span.address)?
            .blob)
    }

    /// Serializes a group's dense links with destination object addresses.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] for inconsistent plan geometry or a serialized length
    /// different from the reservation. Propagates source link and dense-link planning or
    /// serialization errors.
    fn links(&self, index: usize, span: Allocation) -> Result<Vec<u8>, Error> {
        let geometry = self
            .records
            .get(index)
            .and_then(|record| record.dense_links)
            .ok_or_else(inconsistent)?;
        let links = links_at(&self.source, index, Some(&self.records))?;
        if LinkPhaseChange::from_group_phase_change(geometry.phase_change)
            .select_initial(links.len())
            == LinkStorage::Compact
        {
            return Err(inconsistent().into());
        }
        let plan = DenseLinkPlan::new(
            link_storage(links, geometry.creation_order)?,
            super::LENGTH_WIDTH,
        )
        .map_err(super::dense_link_error)?;
        let image = plan
            .serialize(span.address)
            .map_err(super::dense_link_error)?;
        if ByteLength::new(image.bytes.len().to_u64()) != span.length {
            return Err(inconsistent().into());
        }
        Ok(image.bytes)
    }
}

/// A failure while emitting a source-backed [`Plan`] to a [`ByteWriter`].
///
/// Source failures wrap errors from loading source objects, resolving references, or serializing
/// metadata. Writer failures hold the original error from [`ByteWriter::put`] or
/// [`ByteWriter::put_zeros`].
#[derive(Debug)]
pub(crate) enum SourceEmissionError<E> {
    /// A source-loading, planning, or serialization failure.
    Source(Error),
    /// A failure to write output bytes or padding.
    Writer(E),
}

impl<E> From<Error> for SourceEmissionError<E> {
    fn from(error: Error) -> Self {
        Self::Source(error)
    }
}

impl<E> From<FormatError> for SourceEmissionError<E> {
    fn from(error: FormatError) -> Self {
        Self::Source(Error::Format(error))
    }
}

impl<E> From<EmissionError<E>> for SourceEmissionError<E> {
    fn from(error: EmissionError<E>) -> Self {
        match error {
            EmissionError::Format(error) => Self::Source(Error::Format(error)),
            EmissionError::Writer(error) => Self::Writer(error),
        }
    }
}

/// The thresholds, creation-order policy, and index offsets for dense link storage.
#[derive(Clone, Copy)]
struct DenseLinks {
    phase_change: GroupPhaseChange,
    creation_order: LinkCreationPolicy,
    creation_index_offset: Option<NonZeroU64>,
    /// Relative to the stored address of the fractal heap.
    name_index_offset: NonZeroU64,
}

impl DenseLinks {
    /// Records thresholds and index geometry measured with the heap at address zero.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the creation-order policy is inconsistent, the heap
    /// address is absent or nonzero, or a required index address is absent or zero.
    fn new(info: &LinkInfoMessage, phase_change: GroupPhaseChange) -> Result<Self, FormatError> {
        let creation_order =
            LinkCreationPolicy::from_info(info).map_err(|_error| inconsistent())?;
        if info.fractal_heap_address() != Some(StoredAddress::ZERO) {
            return Err(inconsistent());
        }
        let creation_index_offset = match info.creation_order_index() {
            LinkCreationOrderIndex::Absent => None,
            LinkCreationOrderIndex::Defined(address) => {
                Some(NonZeroU64::new(address.get()).ok_or_else(inconsistent)?)
            }
            LinkCreationOrderIndex::Undefined => return Err(inconsistent()),
        };
        Ok(Self {
            phase_change,
            creation_order,
            creation_index_offset,
            name_index_offset: NonZeroU64::new(
                info.btree_name_index_address()
                    .ok_or_else(inconsistent)?
                    .get(),
            )
            .ok_or_else(inconsistent)?,
        })
    }

    /// Returns stored heap and index addresses for `span`, retaining the creation-order policy.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `span` starts at the undefined address,
    /// [`FormatError::OffsetOverflow`] if its end exceeds [`u64::MAX`], or
    /// [`FormatError::Internal`] if an index offset is outside the allocation.
    fn link_info(self, span: Allocation) -> Result<LinkInfoMessage, FormatError> {
        let Self {
            name_index_offset,
            creation_order,
            creation_index_offset,
            phase_change: _,
        } = self;
        let Allocation { address, length } = span;
        if address == super::UNDEF_ADDRESS {
            return Err(FormatError::AddressTooLarge {
                address: address.get(),
                offset_size: super::OFFSET_WIDTH.get(),
            });
        }
        address.checked_add(length.get())?;
        if name_index_offset.get() >= length.get()
            || creation_index_offset.is_some_and(|offset| offset.get() >= length.get())
        {
            return Err(inconsistent());
        }
        let name_index = address.checked_add(name_index_offset.get())?;
        LinkInfoMessage::new(
            super::OFFSET_WIDTH,
            creation_order.next_index(),
            Some(address),
            Some(name_index),
            creation_index_offset
                .map(|offset| address.checked_add(offset.get()))
                .transpose()?
                .map_or(
                    LinkCreationOrderIndex::Absent,
                    LinkCreationOrderIndex::Defined,
                ),
        )
    }
}

/// Allocations, storage kind, and relocation state for one source object.
struct Record {
    metadata: ObjectAllocation,
    /// The PAGE payload allocation, or the combined classic payload and index region.
    data: Option<Allocation>,
    /// Payload length, storage kind, and retained array block geometry.
    data_measure: layout::DataMeasure,
    /// Chunk records and logical slots for an occupied array, excluding encoded bytes.
    array_payload: Option<Box<VerbatimPayload>>,
    /// Separate PAGE array block placements, including for an allocated empty array.
    array: Option<Box<ArrayAllocation>>,
    /// Relative name-index geometry for the dense links in `metadata`.
    dense_links: Option<DenseLinks>,
    heaps: Vec<Allocation>,
    references: u32,
    /// Whether heaps, dense attributes, or references require final metadata checks.
    preflight: bool,
}

impl Record {
    /// Relocates retained chunk records before storing the data allocation.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if retained records have no data allocation or their
    /// payload length differs from the measurement. Propagates relocation errors from
    /// [`VerbatimPayload::assign_data_address`].
    fn assign_data(&mut self, data: Option<Allocation>) -> Result<(), FormatError> {
        if let Some(payload) = &mut self.array_payload {
            payload.assign_data_address(data.ok_or_else(inconsistent)?.address)?;
            if ByteLength::new(payload.len()) != self.data_measure.payload_length() {
                return Err(inconsistent());
            }
        }
        self.data = data;
        Ok(())
    }

    /// Writes a data allocation using retained array records when available.
    ///
    /// The caller positions `writer` at the data allocation's start. Provider-backed output uses
    /// retained records for payload checks. Classic output includes consecutive array blocks.
    /// PAGE array blocks are written through [`Self::emit_array`]. Encoded payloads are borrowed
    /// from `chunks`. Source reconstruction and encoding are separate operations. A failure can
    /// leave partial output.
    ///
    /// # Errors
    ///
    /// Returns [`SourceEmissionError::Source`] with [`Error::Format`] containing
    /// [`FormatError::Internal`] if required allocations, array geometry, or encoded chunks are
    /// absent, or with payload planning, provider, and serialization errors. Returns
    /// [`SourceEmissionError::Writer`] if a write fails.
    fn emit_data<W: ByteWriter>(
        &self,
        writer: &mut W,
        dataset: &PreparedDataset,
        chunks: Option<&CompressedChunkSet>,
    ) -> Result<(), SourceEmissionError<W::Error>> {
        let address = self.data.ok_or_else(inconsistent)?.address;
        if !dataset.is_chunked() {
            return dataset
                .contiguous_data()
                .emit(writer, BaseAddress::ZERO, &dataset.storage)
                .map_err(SourceEmissionError::from);
        }
        if let Some(payload) = &self.array_payload {
            if let Some(source) = dataset.storage.chunks() {
                payload.emit_payload(writer, source.provider.0.as_ref())?;
            } else {
                chunks
                    .ok_or_else(inconsistent)?
                    .emit_payload(writer)
                    .map_err(SourceEmissionError::Writer)?;
            }
            if self.array.is_some() {
                return Ok(());
            }
            super::preparation::emit_array(
                writer,
                BaseAddress::ZERO,
                self.data_measure.array.as_ref().ok_or_else(inconsistent)?,
                &payload.index_slots()?,
                self.data_measure
                    .array_address(address)?
                    .ok_or_else(inconsistent)?,
            )
            .map_err(SourceEmissionError::from)
        } else {
            let built = dataset.build_chunked(
                address,
                chunks,
                &self.data_measure,
                self.array_address()?,
            )?;
            if self.array.is_some() {
                built
                    .data
                    .emit_payload(writer, &dataset.storage)
                    .map_err(SourceEmissionError::from)
            } else {
                built
                    .data
                    .emit(writer, BaseAddress::ZERO, &dataset.storage)
                    .map_err(SourceEmissionError::from)
            }
        }
    }

    /// Writes PAGE array blocks from retained chunk metadata or scalar empty-array geometry.
    ///
    /// Pads gaps between blocks using the assigned addresses. Source objects and provider
    /// payloads are read separately.
    ///
    /// # Errors
    ///
    /// Returns [`SourceEmissionError::Source`] with [`Error::Format`] containing
    /// [`FormatError::Internal`] if the array placement or geometry is absent, or with slot,
    /// placement, encoding, and physical-range errors. Returns [`SourceEmissionError::Writer`] if
    /// a write fails.
    fn emit_array<W: ByteWriter>(
        &self,
        writer: &mut W,
    ) -> Result<(), SourceEmissionError<W::Error>> {
        let array = self.array.as_ref().ok_or_else(inconsistent)?;
        match &self.array_payload {
            Some(payload) => super::preparation::emit_array_at(
                writer,
                BaseAddress::ZERO,
                self.data_measure.array.as_ref().ok_or_else(inconsistent)?,
                &payload.index_slots()?,
                &array.addresses,
            )
            .map_err(SourceEmissionError::from),
            None => super::preparation::emit_empty_index_at(
                writer,
                BaseAddress::ZERO,
                self.data_measure.empty_index().ok_or_else(inconsistent)?,
                &array.addresses,
            )
            .map_err(SourceEmissionError::from),
        }
    }

    /// Returns the PAGE array root or the consecutive array address after the classic payload.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if separate array placement has no blocks. Propagates
    /// consecutive address errors from [`layout::DataMeasure::array_address`].
    fn array_address(&self) -> Result<Option<StoredAddress>, FormatError> {
        match &self.array {
            Some(array) => array.address().map(Some),
            None => self
                .data
                .map(|span| self.data_measure.array_address(span.address))
                .transpose()
                .map(Option::flatten),
        }
    }

    /// Returns dense link addresses from the reserved span and relative geometry.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if only the span or geometry is present. Propagates
    /// errors from [`DenseLinks::link_info`].
    fn link_info(&self) -> Result<Option<LinkInfoMessage>, FormatError> {
        match (self.dense_links, self.metadata.links) {
            (Some(info), Some(span)) => info.link_info(span).map(Some),
            (None, None) => Ok(None),
            _ => Err(inconsistent()),
        }
    }
}

/// The source of bytes for one region in the ordered output.
enum Part {
    /// Complete array blocks and the padding between them.
    Array(usize),
    Attributes(usize),
    Data(usize),
    /// An array index emitted from scalar geometry.
    EmptyIndex(EmptyChunkIndex),
    Extension,
    Header(usize),
    Heap(usize, usize),
    Links(usize),
    ManagerHeader(usize),
    ManagerSections(usize),
}

impl Part {
    fn object(&self) -> Option<usize> {
        match *self {
            Self::Attributes(index)
            | Self::Data(index)
            | Self::Header(index)
            | Self::Heap(index, _) => Some(index),
            Self::Array(_)
            | Self::EmptyIndex(_)
            | Self::Links(_)
            | Self::Extension
            | Self::ManagerHeader(_)
            | Self::ManagerSections(_) => None,
        }
    }
}

/// Reserves root, group, committed datatype, and dataset metadata in that order.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if a committed datatype record has another object kind.
/// Propagates source loading, header serialization, and allocation errors.
fn reserve_metadata(
    source: &impl ObjectSource,
    records: &mut [Record],
    references: &[u32],
    allocation: &mut FileAllocation,
) -> Result<(), Error> {
    let root = records.len().checked_sub(1).ok_or_else(inconsistent)?;
    let mut order: Vec<_> = (0..records.len()).collect();
    order.sort_by_key(|&index| {
        let record = &records[index];
        if index == root {
            0
        } else if record.data.is_some() {
            3
        } else if record.metadata.header.length.is_zero() {
            2
        } else {
            1
        }
    });
    for index in order {
        let record = &mut records[index];
        record.references = references[index];
        if record.metadata.header.length.is_zero() {
            let Kind::Committed(datatype) = source.load(index)?.kind else {
                return Err(inconsistent().into());
            };
            let datatype = write::Datatype::new(&datatype, super::OFFSET_WIDTH)?;
            record.metadata.header.length = ByteLength::new(
                super::build_committed_datatype_oh(datatype, record.references)?
                    .len()
                    .to_u64(),
            );
        }
        let ObjectAllocation {
            header,
            attributes,
            links,
        } = record.metadata;
        record.metadata = ObjectMeasure {
            header: header.length,
            attributes: attributes.map(|span| span.length),
            links: links.map(|span| span.length),
        }
        .reserve(allocation)?;
        if let Some(info) = record.dense_links {
            info.link_info(record.metadata.links.ok_or_else(inconsistent)?)?;
        }
    }
    Ok(())
}

/// The superblock extension, serialized managers, and stored end of allocation.
struct FileLayout {
    extension: Option<(Allocation, Vec<u8>)>,
    end: StoredAddress,
    managers: Vec<EncodedManager>,
}

impl FileLayout {
    /// Places dataset regions and serializes file-space settings and managers.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if extension lengths differ from their reservations.
    /// Propagates classic or PAGE allocation and file-space serialization errors.
    fn finish(
        mut allocation: FileAllocation,
        collections: Option<layout::PagedCollections>,
        settings: Option<FileSpaceSettings>,
        records: &mut [Record],
    ) -> Result<Self, Error> {
        let extension = settings
            .map(|settings| {
                super::file_space_extension_oh(
                    super::WIDTHS,
                    &super::file_space_placeholder(super::WIDTHS, settings),
                )
            })
            .transpose()?;
        let (extension_span, end, managers, extension_info) = if let Some(settings) =
            settings.filter(|settings| settings.strategy() == FileSpaceStrategy::Page)
        {
            let layout::PagedLayout {
                extension,
                data,
                arrays,
                small: _,
                large: _,
                slots,
                managers,
                metadata_end: _,
                raw_start: _,
                small_end: _,
                end,
            } = layout::PagedLayout::new(
                super::WIDTHS,
                settings.page_size(),
                settings.persist(),
                allocation.end(),
                extension.as_ref().map_or(ByteLength::new(0), |bytes| {
                    ByteLength::new(bytes.len().to_u64())
                }),
                records.iter().map(|record| &record.data_measure),
                collections.ok_or_else(inconsistent)?.sections,
                |_, placed, _| Ok(placed),
            )?;
            for (index, array) in arrays {
                records[index].array = Some(Box::new(array));
            }
            for (record, placed) in records.iter_mut().zip(data) {
                record.assign_data(placed)?;
            }
            let info = settings.persist().then(|| {
                file_space_info::persistent_managers(
                    FileSpaceStrategy::Page,
                    settings.threshold_length(),
                    settings.page_size(),
                    slots,
                    end,
                )
            });
            (
                Some(extension),
                end,
                managers.into_iter().flatten().collect(),
                info,
            )
        } else {
            for record in &mut *records {
                if record.data.is_some() {
                    record.assign_data(record.data_measure.reserve(&mut allocation)?)?;
                }
            }
            let layout::ClassicLayout {
                extension: span,
                end,
                manager,
            } = layout::ClassicLayout::finish(
                allocation,
                extension
                    .as_ref()
                    .map(|bytes| ByteLength::new(bytes.len().to_u64())),
                settings.is_some_and(|settings| settings.persist()),
            )?;
            let info =
                settings
                    .filter(|settings| settings.persist())
                    .map(|settings| match &manager {
                        Some(manager) => file_space_info::persistent_single_manager(
                            super::OFFSET_WIDTH,
                            settings.strategy(),
                            settings.threshold_length(),
                            settings.page_size(),
                            manager.header_address,
                            end,
                        ),
                        None => file_space_info::persistent_empty(
                            super::OFFSET_WIDTH,
                            settings.strategy(),
                            settings.threshold_length(),
                            settings.page_size(),
                            end,
                        ),
                    });
            (span, end, manager.into_iter().collect(), info)
        };
        let extension = extension_info
            .as_ref()
            .map(|info| super::file_space_extension_oh(super::WIDTHS, info))
            .transpose()?
            .or(extension);
        let extension = match (extension_span, extension) {
            (Some(span), Some(bytes)) if span.length == ByteLength::new(bytes.len().to_u64()) => {
                Some((span, bytes))
            }
            (None, None) => None,
            _ => return Err(inconsistent().into()),
        };
        Ok(Self {
            extension,
            end,
            managers,
        })
    }
}

/// Copies encoded links, resolving hard targets to planned addresses or zero placeholders.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if a target index is outside the source or `records`, or
/// a target index disagrees with the encoded link kind. Propagates source and link-storage errors.
fn links_at(
    source: &impl ObjectSource,
    index: usize,
    records: Option<&[Record]>,
) -> Result<Vec<OwnedLink>, Error> {
    source
        .links(index)?
        .map(|link| {
            let SourceLink { link, target } = link?;
            let mut link = link.into_owned();
            match (target, link.target()) {
                (Some(index), OwnedLinkTarget::Hard { .. }) => {
                    let address = match records {
                        Some(records) => {
                            records
                                .get(index)
                                .ok_or_else(inconsistent)?
                                .metadata
                                .header
                                .address
                        }
                        None if index < source.len() => StoredAddress::ZERO,
                        None => return Err(inconsistent().into()),
                    };
                    link.set_hard_target(address, super::OFFSET_WIDTH)
                        .map_err(super::link_storage_error)?;
                }
                (None, OwnedLinkTarget::Indirect(_)) => {}
                _ => return Err(inconsistent().into()),
            }
            Ok(link)
        })
        .collect()
}

fn compact_link_info(creation: LinkCreationPolicy) -> LinkInfoMessage {
    LinkInfoMessage::compact(
        super::OFFSET_WIDTH,
        creation.next_index(),
        creation.is_indexed(),
    )
}

fn link_storage(
    links: Vec<OwnedLink>,
    creation: LinkCreationPolicy,
) -> Result<GroupLinkStorage, FormatError> {
    GroupLinkStorage::new(&compact_link_info(creation), links).map_err(super::link_storage_error)
}

fn group_header(
    links: &[OwnedLink],
    attributes: &[AttributeMessage],
    attribute_info: Option<&AttributeInfoMessage>,
    link_info: &LinkInfoMessage,
    group_info: GroupInfo,
    header: super::HeaderOptions<'_>,
) -> Result<Vec<u8>, FormatError> {
    super::group_header(
        links.iter().map(|link| {
            link.encoding(super::OFFSET_WIDTH)
                .map_err(super::link_storage_error)
        }),
        attributes,
        attribute_info,
        link_info,
        group_info,
        header,
    )
}

/// Writes zero padding in bounded blocks up to the absolute output position `end`.
///
/// # Errors
///
/// Returns [`SourceEmissionError::Source`] with [`Error::Format`] containing
/// [`FormatError::Internal`] if `writer` is past `end`, or
/// [`FormatError::ValueTooLargeForPlatform`] if a block length exceeds [`usize::MAX`]. Returns
/// [`SourceEmissionError::Writer`] if a write fails.
fn pad<W: ByteWriter>(
    writer: &mut W,
    end: PhysicalAddress,
) -> Result<(), SourceEmissionError<W::Error>> {
    if end < writer.position() {
        return Err(inconsistent().into());
    }
    while let Some(length) = writer.remaining_to(end)?.nonzero() {
        writer
            .put_zeros(length.length().min(ByteLength::new(65_536)).to_usize()?)
            .map_err(SourceEmissionError::Writer)?;
    }
    Ok(())
}

/// Checks serialized bytes against their reserved length.
///
/// # Errors
///
/// Returns [`FormatError::Internal`] if the lengths differ.
fn check_length(bytes: &[u8], span: Allocation) -> Result<(), FormatError> {
    if ByteLength::new(bytes.len().to_u64()) != span.length {
        return Err(inconsistent());
    }
    Ok(())
}

fn inconsistent() -> FormatError {
    FormatError::Internal("source-backed metadata differs from its planned allocation".into())
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use alloc::borrow::Cow;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use core::mem;
    use core::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_format::__private as format;
    use hdf5_pure_format::__private::ChunkRecord;
    use hdf5_pure_format::__private::DenseLinkPlan;
    use hdf5_pure_format::__private::IndexSlots;
    use hdf5_pure_format::__private::LinkCreationPolicy;
    use hdf5_pure_format::__private::OwnedLink;
    use hdf5_pure_format::__private::OwnedLinkTarget;
    use hdf5_pure_format::__private::{LinkCreationOrderIndex, LinkInfoMessage};
    use rstest::rstest;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use test_util::allocation;
    use test_util::superblock::{VERSION_2, VERSION_3, v2};
    use test_util::widths::Widths;

    use super::Allocation;
    use super::DenseLinks;
    use super::Object;
    use super::ObjectSource;
    use super::Plan;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use super::Record;
    use super::SourceEmissionError;
    use super::SourceLink;
    use crate::AttrValue;
    use crate::DeflateLevel;
    use crate::File;
    use crate::FileSpaceSettings;
    use crate::FileSpaceStrategy;
    use crate::GroupBuilder;
    use crate::LibVer;
    use crate::LinkPhaseChange;
    use crate::MaxExtent;
    use crate::address::StoredAddress;
    use crate::address::StoredAddressExt;
    use crate::byte_writer::ByteWriter;
    use crate::chunked_write::ChunkMeta;
    use crate::chunked_write::ChunkProvider;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use crate::chunked_write::VerbatimPayload;
    use crate::data_layout::ChunkIndexLayout;
    use crate::data_layout::ChunkedLayoutFlags;
    use crate::data_layout::DataLayout;
    use crate::datatype::CharacterSet;
    use crate::error::Error;
    use crate::error::FormatError;
    use crate::file_writer;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use crate::free_space_manager::EncodedManager;
    use crate::link_phase_change::LinkPhaseChangeExt;
    use crate::object_path::ObjectPathBuf;
    use crate::type_builders::DatasetBuilder;
    use crate::type_builders::DatasetBuilderExt;
    use crate::type_builders::FinishedGroupExt;
    use crate::type_builders::GroupBuilderExt;

    #[rstest]
    #[case::zero(Some(0))]
    #[case::above_four_gibibytes(Some((1_u64 << 32) + 512))]
    #[case::maximum(None)]
    fn dense_link_geometry_matches_the_full_plan(#[case] address: Option<u64>) {
        let links: Vec<_> = (0..9)
            .map(|index| file_writer::make_link(&format!("d{index:04}"), StoredAddress::new(100)))
            .collect();
        let plan = file_writer::dense_links_plan(
            crate::file_writer::WIDTHS,
            &links,
            LinkPhaseChange::default().group_phase_change(),
        )
        .unwrap()
        .unwrap();
        let geometry = DenseLinks::new(
            &plan.link_info(StoredAddress::new(0)).unwrap(),
            LinkPhaseChange::default().group_phase_change(),
        )
        .unwrap();
        let span = Allocation {
            address: StoredAddress::new(address.unwrap_or(u64::MAX - plan.serialized_len())),
            length: ByteLength::new(plan.serialized_len()),
        };
        assert_eq!(
            geometry.link_info(span).unwrap(),
            plan.link_info(span.address).unwrap()
        );
    }

    #[rstest]
    #[case::tracked(false)]
    #[case::indexed(true)]
    fn tracked_dense_link_geometry_retains_offsets_and_counter(
        #[case] indexed: bool,
        #[values(0, (1_u64 << 32) + 512)] address: u64,
    ) {
        let plan = tracked_dense_plan(indexed);
        let geometry = DenseLinks::new(
            &plan.link_info(StoredAddress::ZERO).unwrap(),
            LinkPhaseChange::default().group_phase_change(),
        )
        .unwrap();
        let span = Allocation {
            address: StoredAddress::new(address),
            length: ByteLength::new(plan.serialized_len()),
        };
        assert_eq!(
            geometry.link_info(span).unwrap(),
            plan.link_info(span.address).unwrap()
        );
        assert_eq!(
            geometry.link_info(span).unwrap().max_creation_order(),
            Some(17)
        );
    }

    fn tracked_dense_plan(indexed: bool) -> DenseLinkPlan {
        let info = LinkInfoMessage::compact(super::super::OFFSET_WIDTH, Some(17), indexed);
        let links = (0..9)
            .map(|index| {
                OwnedLink::new(
                    format!("d{index:04}").into_bytes(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::Hard {
                        object_header_address: StoredAddress::new(100),
                    },
                    Some(index + 1),
                )
                .unwrap()
            })
            .collect();
        DenseLinkPlan::new(
            super::link_storage(links, LinkCreationPolicy::from_info(&info).unwrap()).unwrap(),
            super::super::LENGTH_WIDTH,
        )
        .unwrap()
    }

    #[rstest]
    #[case::absent(None)]
    #[case::zero(Some(StoredAddress::ZERO))]
    fn dense_link_geometry_rejects_an_unmeasured_creation_index(
        #[case] creation: Option<StoredAddress>,
    ) {
        let info = LinkInfoMessage::new(
            super::super::OFFSET_WIDTH,
            Some(17),
            Some(StoredAddress::ZERO),
            Some(StoredAddress::new(512)),
            creation.map_or(
                LinkCreationOrderIndex::Undefined,
                LinkCreationOrderIndex::Defined,
            ),
        )
        .unwrap();
        assert_eq!(
            DenseLinks::new(&info, LinkPhaseChange::default().group_phase_change(),)
                .map(|_| ())
                .unwrap_err(),
            FormatError::Internal(
                "source-backed metadata differs from its planned allocation".into()
            )
        );
    }

    #[rstest]
    #[case::before_creation_index(1023)]
    #[case::at_creation_index(1024)]
    fn dense_link_geometry_rejects_a_creation_index_outside_the_reservation(#[case] length: u64) {
        let geometry = DenseLinks::new(
            &LinkInfoMessage::new(
                super::super::OFFSET_WIDTH,
                Some(17),
                Some(StoredAddress::ZERO),
                Some(StoredAddress::new(512)),
                LinkCreationOrderIndex::Defined(StoredAddress::new(1024)),
            )
            .unwrap(),
            LinkPhaseChange::default().group_phase_change(),
        )
        .unwrap();
        assert_eq!(
            geometry
                .link_info(Allocation {
                    address: StoredAddress::new(4096),
                    length: ByteLength::new(length),
                })
                .unwrap_err(),
            FormatError::Internal(
                "source-backed metadata differs from its planned allocation".into()
            )
        );
    }

    #[rstest]
    #[case::undefined(true)]
    #[case::overflow(false)]
    fn dense_link_geometry_rejects_a_placement_outside_the_address_width(
        #[case] undefined: bool,
        #[values(None, Some(false), Some(true))] indexed: Option<bool>,
    ) {
        let links: Vec<_> = (0..9)
            .map(|index| file_writer::make_link(&format!("d{index:04}"), StoredAddress::new(100)))
            .collect();
        let plan = file_writer::dense_links_plan(
            crate::file_writer::WIDTHS,
            &links,
            LinkPhaseChange::default().group_phase_change(),
        )
        .unwrap()
        .unwrap();
        let plan = indexed.map(tracked_dense_plan).unwrap_or(plan);
        let geometry = DenseLinks::new(
            &plan.link_info(StoredAddress::new(0)).unwrap(),
            LinkPhaseChange::default().group_phase_change(),
        )
        .unwrap();
        let length = plan.serialized_len();
        let address = if undefined {
            u64::MAX
        } else {
            u64::MAX - length + 1
        };
        let error = geometry
            .link_info(Allocation {
                address: StoredAddress::new(address),
                length: ByteLength::new(length),
            })
            .unwrap_err();
        if undefined {
            assert_eq!(
                error,
                FormatError::AddressTooLarge {
                    address,
                    offset_size: super::super::OFFSET_WIDTH.get()
                }
            );
        } else {
            assert_eq!(
                error,
                FormatError::OffsetOverflow {
                    offset: address,
                    length
                }
            );
        }
    }

    #[rstest]
    #[case::classic(None)]
    #[case::persistent(Some(FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true)))]
    #[case::page(Some(FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true)))]
    fn empty_index_emission_uses_retained_geometry(
        #[case] settings: Option<FileSpaceSettings>,
        #[values(8, 9, 32, 128)] count: usize,
        #[values(false, true)] filtered: bool,
        #[values(false, true)] unallocated: bool,
    ) {
        let loads = Arc::new((0..=count).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let plan = Plan::new(
            EmptyTree {
                count,
                filtered,
                unallocated,
                loads: Arc::clone(&loads),
            },
            settings,
            None,
            LibVer::V110,
        )
        .unwrap();
        let addresses: Vec<_> = plan
            .records
            .iter()
            .take(count)
            .map(|record| {
                assert_eq!(record.data_measure.empty_index().is_none(), unallocated);
                if unallocated {
                    assert_eq!(record.data.unwrap().length, ByteLength::new(0));
                    None
                } else {
                    let allocation = record.data.unwrap();
                    assert!(!record.data_measure.length().unwrap().is_zero());
                    assert_eq!(allocation.length.is_zero(), record.array.is_some());
                    record.array_address().unwrap()
                }
            })
            .collect();
        assert_eq!(
            loads
                .iter()
                .take(count)
                .map(|value| value.load(Ordering::Relaxed))
                .collect::<Vec<_>>(),
            vec![1; count]
        );
        let file = File::from_bytes(plan.finish().unwrap()).unwrap();
        assert_eq!(loads[count].load(Ordering::Relaxed), 2);
        assert_eq!(
            loads
                .iter()
                .take(count)
                .map(|value| value.load(Ordering::Relaxed))
                .collect::<Vec<_>>(),
            vec![2; count]
        );
        assert_eq!(file.file_space_settings().unwrap(), settings);
        let mut paths = file.root().datasets().unwrap();
        paths.sort_unstable();
        assert_eq!(
            paths,
            (0..count)
                .map(|index| format!("d{index:04}"))
                .collect::<Vec<_>>()
        );
        for (index, address) in addresses.into_iter().enumerate() {
            let dataset = file.dataset(&format!("d{index:04}")).unwrap();
            assert_eq!(dataset.shape().unwrap(), [0]);
            assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![2]));
            assert_eq!(dataset.read_i32().unwrap(), Vec::<i32>::new());
            assert_eq!(dataset.chunks().unwrap(), []);
            assert_eq!(
                dataset.attrs().unwrap()["index"],
                AttrValue::I32(i32::try_from(index).unwrap())
            );
            let layout = dataset.data_layout().unwrap();
            let DataLayout::Chunked {
                index:
                    ChunkIndexLayout::ExtensibleArray {
                        address: actual, ..
                    },
                ..
            } = layout
            else {
                panic!("expected an extensible array, got {layout:?}");
            };
            assert_eq!(actual, address);
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[rstest]
    #[case::small(32, "empty_array_geometry", "empty_array_geometry_control")]
    #[case::large(128, "many_empty_array_geometry", "many_empty_array_geometry_control")]
    fn empty_array_planning_retains_scalar_geometry(
        #[case] count: usize,
        #[case] region: &'static str,
        #[case] control_region: &'static str,
        #[values(false, true)] paged: bool,
    ) {
        let loads = Arc::new((0..=count).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let (control, positive) =
            allocation::measure(control_region, || core::hint::black_box(vec![0_u8; 1024]));
        assert!(positive.blocks > 0, "{positive}");
        assert!(positive.peak_bytes >= 1024, "{positive}");
        drop(control);
        let (plan, measured) = allocation::measure(region, || {
            Plan::new(
                EmptyTree {
                    count,
                    filtered: false,
                    unallocated: false,
                    loads: Arc::clone(&loads),
                },
                paged.then_some(
                    FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true),
                ),
                None,
                LibVer::V110,
            )
            .unwrap()
        });
        let retained = (plan.records.capacity() * mem::size_of::<Record>()
            + page_metadata_capacity(&plan)) as u64;
        assert_eq!(measured.live_bytes, retained, "{measured}");
        assert!(measured.peak_bytes >= retained, "{measured}");
        assert!(measured.peak_bytes <= retained + 262_144, "{measured}");
        for record in &plan.records[..count] {
            assert!(record.data_measure.empty_index().is_some());
            assert_eq!(record.data_measure.length().unwrap(), ByteLength::new(370));
            assert_eq!(
                record.data.unwrap().length,
                ByteLength::new(if paged { 0 } else { 370 })
            );
        }
        assert_eq!(
            loads
                .iter()
                .take(count)
                .map(|value| value.load(Ordering::Relaxed))
                .collect::<Vec<_>>(),
            vec![1; count]
        );
    }

    #[rstest]
    #[case::version_two(LibVer::V18, VERSION_2)]
    #[case::version_three(LibVer::V110, VERSION_3)]
    fn source_writer_places_the_root_immediately_after_the_superblock(
        #[case] libver: LibVer,
        #[case] version: u8,
    ) {
        let source = EmptyTree {
            count: 0,
            filtered: false,
            unallocated: false,
            loads: Arc::new(vec![AtomicUsize::new(0)]),
        };
        let image = Plan::new(source, None, Some((libver, libver)), libver)
            .unwrap()
            .finish()
            .unwrap();
        let fixture = v2::Superblock::new(Widths::EIGHT)
            .version(version)
            .eof_address(u64::try_from(image.len()).unwrap());
        let root = fixture.build().len();
        let expected = fixture
            .root_header_address(u64::try_from(root).unwrap())
            .build();
        assert_eq!(&image[..root], expected);
        let file = File::from_bytes(image).unwrap();
        assert_eq!(file.root().groups().unwrap(), Vec::<String>::new());
    }

    struct EmptyTree {
        count: usize,
        filtered: bool,
        unallocated: bool,
        loads: Arc<Vec<AtomicUsize>>,
    }

    impl ObjectSource for EmptyTree {
        fn len(&self) -> usize {
            self.count + 1
        }

        fn load(&self, index: usize) -> Result<Object, Error> {
            let Self {
                count,
                filtered,
                unallocated,
                loads,
            } = self;
            loads[index].fetch_add(1, Ordering::Relaxed);
            if index == *count {
                return Ok(Object::group(
                    GroupBuilder::new("root").finish().attrs(),
                    LinkPhaseChange::default().group_info(),
                    LinkCreationPolicy::Untracked,
                )?);
            }
            let mut builder = DatasetBuilder::new(&format!("d{index:04}"));
            if *unallocated {
                builder.with_unallocated_storage(crate::make_i32_type(), &[0]);
            } else {
                builder.with_i32_data(&[]).with_shape(&[0]);
            }
            builder
                .with_chunks(&[2])
                .with_maxshape(&[MaxExtent::Unlimited])
                .set_attr("index", AttrValue::I32(i32::try_from(index).unwrap()));
            if *filtered {
                builder.with_deflate(DeflateLevel::Six);
            }
            Ok(Object::dataset(builder)?)
        }

        fn links(
            &self,
            index: usize,
        ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error> {
            Ok((0..if index == self.count { self.count } else { 0 })
                .map(|index| Ok(source_link(format!("d{index:04}"), index))))
        }

        fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error> {
            Err(FormatError::UnknownCommittedDatatype(path.to_string()).into())
        }
    }

    #[rstest]
    #[case::attributes(0)]
    #[case::elements(1)]
    #[case::past_end(2)]
    fn collection_lookup_preserves_attribute_and_element_order(#[case] index: usize) {
        let mut builder = DatasetBuilder::new("values");
        builder.with_vlen_strings(&["element"]);
        builder.set_attr("first", AttrValue::VarLenString("first".into()));
        builder.set_attr("empty", AttrValue::VarLenStringArray(Vec::new()));
        builder.set_attr("second", AttrValue::VarLenString("second".into()));
        let object = Object::dataset(builder).unwrap();
        // The strings of both attributes share the object's one attribute collection.
        assert_eq!(object.attr_collections.len(), 1);
        let expected = match index {
            0 => object.attr_collections.first(),
            1 => match &object.kind {
                super::Kind::Dataset(dataset) => dataset
                    .storage
                    .heap_collections()
                    .and_then(|collections| collections.first()),
                _ => None,
            },
            _ => None,
        };
        assert_eq!(expected.is_some(), index < 2);
        assert_eq!(object.collection(index), expected);
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[rstest]
    #[case::groups(16, "source_groups", "source_groups_control")]
    #[case::many_groups(64, "source_many_groups", "source_many_groups_control")]
    fn planning_retains_compact_allocation_records(
        #[case] count: usize,
        #[case] region: &'static str,
        #[case] control_region: &'static str,
    ) {
        let (control, positive) =
            allocation::measure(control_region, || core::hint::black_box(vec![0_u8; 1024]));
        assert!(positive.blocks > 0, "{positive}");
        assert!(positive.peak_bytes >= 1024, "{positive}");
        drop(control);
        let (plan, measured) = allocation::measure(region, || {
            Plan::new(AttributeSource { count }, None, None, LibVer::V110).unwrap()
        });
        let retained = (plan.records.capacity() * mem::size_of::<Record>()) as u64;
        assert_eq!(measured.live_bytes, retained, "{measured}");
        assert!(measured.peak_bytes >= 9 * 16_384, "{measured}");
        assert!(measured.peak_bytes <= retained + 1_048_576, "{measured}");
        let file = File::from_bytes(plan.finish().unwrap()).unwrap();
        let mut groups = file.root().groups().unwrap();
        groups.sort_unstable();
        assert_eq!(
            groups,
            (0..count)
                .map(|index| format!("g{index:04}"))
                .collect::<Vec<_>>()
        );
        for index in 0..count {
            let group = file.group(&format!("g{index:04}")).unwrap();
            assert_eq!(group.datasets().unwrap(), Vec::<String>::new());
            assert_eq!(group.groups().unwrap(), Vec::<String>::new());
            let attributes = group.attrs().unwrap();
            assert_eq!(attributes.len(), 9);
            for attribute in 0..9 {
                assert_eq!(
                    attributes[&format!("a{attribute}")],
                    AttrValue::I32Array(vec![i32::try_from(index).unwrap(); 4096])
                );
            }
        }
    }

    #[rstest]
    #[case::classic(None)]
    #[case::direct(Some(FileSpaceSettings::new(FileSpaceStrategy::None)))]
    #[case::persistent(Some(FileSpaceSettings::new(FileSpaceStrategy::FsmAggr).with_persistence(true)))]
    #[case::page(Some(FileSpaceSettings::new(FileSpaceStrategy::Page)))]
    #[case::persistent_page(Some(FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true)))]
    fn array_descriptors_preserve_payload_reads_and_values(
        #[case] settings: Option<FileSpaceSettings>,
        #[values(false, true)] encoded: bool,
        #[values(false, true)] unlimited: bool,
    ) {
        let reads = Arc::new(Mutex::new(Vec::new()));
        let loads = Arc::new(AtomicUsize::new(0));
        let plan = Plan::new(
            ChunkSource {
                reads: Arc::clone(&reads),
                loads: Arc::clone(&loads),
                encoded,
                unlimited,
                chunks: 2,
                chunk_elements: 2,
            },
            settings,
            None,
            LibVer::V110,
        )
        .unwrap();
        assert_eq!(*reads.lock().unwrap(), Vec::<usize>::new());
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        assert!(plan.records[0].array_payload.is_some());
        let record = &plan.records[0];
        let payload = record.data.unwrap().address;
        let width = if encoded { 12 } else { 8 };
        let records = [
            ChunkRecord {
                address: payload,
                stored_size: width,
                filter_mask: 0,
            },
            ChunkRecord {
                address: payload.checked_add(width).unwrap(),
                stored_size: width,
                filter_mask: 0,
            },
        ];
        let slots = IndexSlots::new(&records, &[0, 1], 2).unwrap();
        let array = record.array_address().unwrap().unwrap();
        let placed = record.array.as_ref().map(|array| array.addresses.clone());
        let measure = &record.data_measure;
        let expected = if unlimited {
            format::build_extensible_array_at(
                &slots,
                8,
                super::super::OFFSET_WIDTH,
                super::super::LENGTH_WIDTH,
                encoded,
                array,
            )
        } else {
            format::build_fixed_array_at(
                &slots,
                8,
                super::super::OFFSET_WIDTH,
                super::super::LENGTH_WIDTH,
                encoded,
                array,
            )
        }
        .unwrap();
        let mut expected_blocks = Vec::new();
        if let Some(addresses) = &placed {
            assert!(array < payload);
            measure
                .array
                .as_ref()
                .unwrap()
                .write_at(&slots, addresses, |address, bytes| {
                    expected_blocks.push((address, bytes.to_vec()));
                    Ok::<(), core::convert::Infallible>(())
                })
                .unwrap();
        } else {
            expected_blocks.push((array, expected));
        }
        let image = plan.finish().unwrap();
        for (address, bytes) in expected_blocks {
            let at = usize::try_from(address.get()).unwrap();
            assert_eq!(&image[at..at + bytes.len()], bytes);
        }
        let file = File::from_bytes(image).unwrap();
        assert_eq!(
            *reads.lock().unwrap(),
            if encoded { vec![] } else { vec![0, 1] }
        );
        assert_eq!(loads.load(Ordering::Relaxed), 2);
        assert_eq!(file.file_space_settings().unwrap(), settings);
        assert_eq!(file.root().datasets().unwrap(), ["values"]);
        let dataset = file.dataset("values").unwrap();
        assert_eq!(dataset.shape().unwrap(), [4]);
        assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![2]));
        assert_eq!(dataset.read_i32().unwrap(), [1, 2, 3, 4]);
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[rstest]
    #[case::provider_small(false, 16, "provider_array_records")]
    #[case::provider_large(false, 128, "many_provider_array_records")]
    #[case::encoded_small(true, 16, "encoded_array_records")]
    #[case::encoded_large(true, 128, "many_encoded_array_records")]
    fn array_descriptor_planning_bounds_retained_and_active_storage(
        #[case] encoded: bool,
        #[case] chunks: usize,
        #[case] region: &str,
        #[values(false, true)] paged: bool,
    ) {
        let reads = Arc::new(Mutex::new(Vec::new()));
        let loads = Arc::new(AtomicUsize::new(0));
        let source = ChunkSource {
            reads: Arc::clone(&reads),
            loads: Arc::clone(&loads),
            encoded,
            unlimited: false,
            chunks,
            chunk_elements: 128,
        };
        let (control, positive) =
            allocation::measure("array_descriptor_control", || vec![0_u8; 1_024]);
        assert!(positive.blocks > 0, "{positive}");
        assert_eq!(positive.peak_bytes, 1_024, "{positive}");
        drop(control);
        let (plan, measured) = allocation::measure(region, || {
            Plan::new(
                source,
                paged.then_some(
                    FileSpaceSettings::new(FileSpaceStrategy::Page).with_persistence(true),
                ),
                None,
                LibVer::V110,
            )
            .unwrap()
        });
        let descriptors = chunks * (mem::size_of::<ChunkRecord>() + mem::size_of::<u64>());
        let retained = plan.records.capacity() * mem::size_of::<Record>()
            + descriptors
            + mem::size_of::<VerbatimPayload>()
            + page_metadata_capacity(&plan);
        let payload_bytes = chunks * 128 * 4;
        assert_eq!(measured.live_bytes, retained as u64, "{measured}");
        assert!(measured.live_bytes >= descriptors as u64, "{measured}");
        assert!(measured.peak_bytes >= measured.live_bytes, "{measured}");
        assert!(
            measured.peak_bytes <= (retained + payload_bytes * 4 + 65_536) as u64,
            "{measured}"
        );
        assert!(reads.lock().unwrap().is_empty());
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        let file = File::from_bytes(plan.finish().unwrap()).unwrap();
        assert_eq!(loads.load(Ordering::Relaxed), 2);
        assert_eq!(
            *reads.lock().unwrap(),
            if encoded {
                vec![]
            } else {
                (0..chunks).collect()
            }
        );
        let dataset = file.dataset("values").unwrap();
        assert_eq!(dataset.shape().unwrap(), [(chunks * 128) as u64]);
        assert_eq!(dataset.chunk_shape().unwrap(), Some(vec![128]));
        assert_eq!(
            dataset.read_i32().unwrap(),
            (1..=chunks * 128)
                .map(|value| i32::try_from(value).unwrap())
                .collect::<Vec<_>>()
        );
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn page_metadata_capacity(plan: &Plan<impl ObjectSource>) -> usize {
        plan.records
            .iter()
            .filter_map(|record| record.array.as_deref())
            .map(|array| {
                mem::size_of_val(array)
                    + array.addresses.capacity() * mem::size_of::<StoredAddress>()
            })
            .sum::<usize>()
            + plan
                .extension
                .as_ref()
                .map_or(0, |(_, bytes)| bytes.capacity())
            + plan.managers.capacity() * mem::size_of::<EncodedManager>()
            + plan
                .managers
                .iter()
                .map(|manager| manager.section_list_capacity())
                .sum::<usize>()
    }

    struct ChunkSource {
        reads: Arc<Mutex<Vec<usize>>>,
        loads: Arc<AtomicUsize>,
        encoded: bool,
        unlimited: bool,
        chunks: usize,
        chunk_elements: usize,
    }

    impl ObjectSource for ChunkSource {
        fn len(&self) -> usize {
            2
        }

        fn load(&self, index: usize) -> Result<Object, Error> {
            if index == 1 {
                return Ok(Object::group(
                    GroupBuilder::new("root").finish().attrs(),
                    LinkPhaseChange::default().group_info(),
                    LinkCreationPolicy::Untracked,
                )?);
            }
            let Self {
                reads,
                loads,
                encoded,
                unlimited,
                chunks,
                chunk_elements,
            } = self;
            loads.fetch_add(1, Ordering::Relaxed);
            let mut builder = DatasetBuilder::new("values");
            if *encoded {
                let values: Vec<_> = (1..=chunks * chunk_elements)
                    .map(|value| i32::try_from(value).unwrap())
                    .collect();
                builder
                    .with_i32_data(&values)
                    .with_chunks(&[*chunk_elements as u64])
                    .with_fletcher32();
                if *unlimited {
                    builder.with_maxshape(&[MaxExtent::Unlimited]);
                }
                return Ok(Object::dataset(builder)?);
            }
            builder.with_raw_chunks_lazy(
                crate::make_i32_type(),
                &[(chunks * chunk_elements) as u64],
                unlimited.then_some(&[MaxExtent::Unlimited][..]),
                &[*chunk_elements as u64],
                NonZeroUsize::new(4).unwrap(),
                ChunkedLayoutFlags::NONE,
                None,
                vec![
                    ChunkMeta {
                        compressed_size: (chunk_elements * 4) as u64,
                        filter_mask: 0
                    };
                    *chunks
                ],
                Box::new(CountingChunks {
                    reads: Arc::clone(reads),
                    chunk_elements: *chunk_elements,
                }),
            );
            Ok(Object::dataset(builder)?)
        }

        fn links(
            &self,
            index: usize,
        ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error> {
            Ok((0..usize::from(index == 1)).map(|_| Ok(source_link("values".into(), 0))))
        }

        fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error> {
            Err(FormatError::UnknownCommittedDatatype(path.to_string()).into())
        }
    }

    struct CountingChunks {
        reads: Arc<Mutex<Vec<usize>>>,
        chunk_elements: usize,
    }

    impl ChunkProvider for CountingChunks {
        fn chunk_bytes(&self, index: usize, out: &mut Vec<u8>) -> Result<(), FormatError> {
            let Self {
                reads,
                chunk_elements,
            } = self;
            reads.lock().unwrap().push(index);
            for element in 0..*chunk_elements {
                let value = i32::try_from(index * chunk_elements + element + 1).unwrap();
                out.extend_from_slice(&value.to_le_bytes());
            }
            Ok(())
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    struct AttributeSource {
        count: usize,
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    impl ObjectSource for AttributeSource {
        fn len(&self) -> usize {
            self.count + 1
        }

        fn load(&self, index: usize) -> Result<Object, Error> {
            let mut group = GroupBuilder::new("g");
            if index < self.count {
                for attribute in 0..9 {
                    group.set_attr(
                        &format!("a{attribute}"),
                        AttrValue::I32Array(vec![i32::try_from(index).unwrap(); 4096]),
                    );
                }
            }
            Ok(Object::group(
                group.finish().attrs(),
                LinkPhaseChange::default().group_info(),
                LinkCreationPolicy::Untracked,
            )?)
        }

        fn links(
            &self,
            index: usize,
        ) -> Result<impl ExactSizeIterator<Item = Result<SourceLink<'_>, Error>>, Error> {
            Ok((0..if index == self.count { self.count } else { 0 })
                .map(|index| Ok(source_link(format!("g{index:04}"), index))))
        }

        fn resolve(&self, path: &ObjectPathBuf) -> Result<usize, Error> {
            Err(FormatError::UnknownCommittedDatatype(path.to_string()).into())
        }
    }
    #[test]
    fn finish_to_writer_emits_matching_bytes_and_propagates_custom_writer_error() {
        #[derive(Debug, Eq, PartialEq)]
        struct CustomWriterError(usize);

        struct LimitedWriter {
            bytes: Vec<u8>,
            limit: Option<usize>,
        }

        impl ByteWriter for LimitedWriter {
            type Error = CustomWriterError;

            fn put(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
                if let Some(limit) = self.limit
                    && self.bytes.len().saturating_add(bytes.len()) > limit
                {
                    return Err(CustomWriterError(limit));
                }
                self.bytes.extend_from_slice(bytes);
                Ok(())
            }

            fn put_zeros(&mut self, n: usize) -> Result<(), Self::Error> {
                if let Some(limit) = self.limit
                    && self.bytes.len().saturating_add(n) > limit
                {
                    return Err(CustomWriterError(limit));
                }
                self.bytes.resize(self.bytes.len() + n, 0);
                Ok(())
            }

            fn position(&self) -> PhysicalAddress {
                PhysicalAddress::new(self.bytes.len() as u64)
            }
        }

        let make_plan = || {
            let source = ChunkSource {
                reads: Arc::new(Mutex::new(Vec::new())),
                loads: Arc::new(AtomicUsize::new(0)),
                encoded: false,
                unlimited: false,
                chunks: 2,
                chunk_elements: 4,
            };
            Plan::new(source, None, None, LibVer::V110).unwrap()
        };

        let expected = make_plan().finish().unwrap();
        let mut unbounded = LimitedWriter {
            bytes: Vec::new(),
            limit: None,
        };
        make_plan().finish_to_writer(&mut unbounded).unwrap();
        assert_eq!(unbounded.bytes, expected);

        let limit = expected.len() / 2;
        let mut bounded = LimitedWriter {
            bytes: Vec::new(),
            limit: Some(limit),
        };
        let error = make_plan().finish_to_writer(&mut bounded).unwrap_err();
        let SourceEmissionError::Writer(error) = error else {
            panic!("expected SourceEmissionError::Writer, got {error:?}");
        };
        assert_eq!(error, CustomWriterError(limit));
    }

    fn source_link(name: String, target: usize) -> SourceLink<'static> {
        SourceLink {
            link: Cow::Owned(
                OwnedLink::new(
                    name.into_bytes(),
                    CharacterSet::Ascii,
                    OwnedLinkTarget::Hard {
                        object_header_address: StoredAddress::ZERO,
                    },
                    None,
                )
                .unwrap(),
            ),
            target: Some(target),
        }
    }
}
