//! File framing and recorded capacity for one source phase.
//!
//! Local storage ranges and their completeness are independent of topology and references.
//! The caller establishes source freshness, allocation ownership, and retirement permission
//! separately.

use alloc::sync::Arc;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::TypedBody;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_space::__private::{AllocationClass, Extent, FreeClass, RetainedKind};

use super::AnalysisPhase;
use super::ReconstructionSource;
use crate::edit::WriteEngine;
use crate::error::FormatError;
use crate::file_space_info::FileSpaceInfo;
use crate::free_space_manager;
use crate::source::OriginalSource;
use crate::source::SourceReader;

pub(in crate::edit) mod claims;

impl AnalysisPhase<'_> {
    /// Collects local file framing and recorded capacity once in this source phase.
    ///
    /// Requires a reconstruction source from the same phase. The result retains known ranges
    /// even when local storage discovery is incomplete. The caller checks source freshness.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `source` belongs to another phase.
    pub(in crate::edit) fn physical_storage(
        &mut self,
        source: &ReconstructionSource,
    ) -> Result<&PhysicalStorage, FormatError> {
        if !self
            .identity
            .as_ref()
            .is_some_and(|identity| Arc::ptr_eq(identity, &source.identity))
        {
            return Err(FormatError::Internal(
                "physical storage query belongs to another source phase".into(),
            ));
        }
        let engine = self.engine;
        Ok(self
            .physical
            .get_or_insert_with(|| PhysicalStorage::read(engine)))
    }
}

/// Local file and allocator observations for one source phase.
///
/// Retains observed extension allocations when later message parsing fails. Topology completeness,
/// reference completeness, allocation ownership, and retirement permission require separate proofs.
pub(in crate::edit) struct PhysicalStorage {
    /// The source image length when these facts were collected.
    physical_size: u64,
    /// The end address recorded in the session's superblock.
    logical_eoa: u64,
    file: Vec<FileStorageRange>,
    /// Producer-recorded metadata capacity, resolved to physical coordinates.
    metadata_capacity: Vec<FileRange>,
    /// Reusable sections, retained PAGE ranges, and unused aggregate capacity.
    non_live: Vec<CapacityRange>,
    complete: bool,
}

impl PhysicalStorage {
    /// Collects file observations, metadata capacity, and allocator ranges independently.
    fn read(engine: &WriteEngine) -> Self {
        let mut storage = Self {
            physical_size: engine.image().len(),
            logical_eoa: engine.superblock().eof_address().get(),
            file: Vec::new(),
            metadata_capacity: Vec::new(),
            non_live: Vec::new(),
            complete: true,
        };
        storage.read_file(engine);
        storage.read_metadata_capacity(engine);
        storage.read_non_live(engine);
        storage
    }

    /// Returns the source image length observed when these facts were collected.
    pub(in crate::edit) fn physical_size(&self) -> u64 {
        self.physical_size
    }
    /// Returns the end address recorded in the session's superblock.
    pub(in crate::edit) fn logical_eoa(&self) -> u64 {
        self.logical_eoa
    }
    /// Returns observed file ranges, including ranges retained before a local failure.
    pub(in crate::edit) fn file(&self) -> &[FileStorageRange] {
        &self.file
    }
    /// Returns producer-recorded metadata capacity in physical coordinates.
    pub(in crate::edit) fn metadata_capacity(&self) -> &[FileRange] {
        &self.metadata_capacity
    }
    /// Borrows recorded allocator ranges with their capacity categories.
    ///
    /// Reusable sections precede retained PAGE ranges, followed by aggregate spare. Preserves
    /// original boundaries without sorting or coalescing.
    pub(in crate::edit) fn non_live(&self) -> &[CapacityRange] {
        &self.non_live
    }

    /// Returns whether all local storage observations were supported and complete.
    pub(in crate::edit) fn is_complete(&self) -> bool {
        self.complete
    }

    /// Reads framing and manager allocations, retaining earlier ranges on a later failure.
    fn read_file(&mut self, engine: &WriteEngine) {
        let (located, range) =
            match superblock::read_with_range(&SourceReader::new(&engine.image())) {
                Ok(parsed) => parsed,
                Err(_) => {
                    self.complete = false;
                    return;
                }
            };
        if located.address.get() > 0 {
            match FileRange::new(PhysicalAddress::new(0), located.address.get()) {
                Ok(range) => self.file.push(FileStorageRange {
                    range,
                    kind: FileStorageKind::Userblock,
                }),
                Err(_) => self.complete = false,
            }
        }
        self.file.push(FileStorageRange {
            range,
            kind: FileStorageKind::Superblock,
        });
        let current = engine.superblock();
        if located.address != engine.context.signature()
            || located.widths != engine.widths()
            || located.superblock.version() != current.version()
            || located.superblock.base_address() != current.base_address()
            || located.superblock.eof_address() != current.eof_address()
            || located.superblock.root_group_address() != current.root_group_address()
            || located.superblock.superblock_extension_address()
                != current.superblock_extension_address()
        {
            self.complete = false;
            return;
        }
        for address in [
            located.superblock.free_space_address(),
            located.superblock.driver_info_address(),
        ]
        .into_iter()
        .flatten()
        {
            if !address.is_undefined(engine.widths().offsets) {
                self.complete = false;
            }
        }
        let Some(extension) = current
            .superblock_extension_address()
            .filter(|address| !address.is_undefined(engine.widths().offsets))
        else {
            return;
        };
        let extension = match engine.address_map().to_physical(extension) {
            Ok(address) => address,
            Err(_) => {
                self.complete = false;
                return;
            }
        };
        let mut chunks = Vec::new();
        let parsed =
            hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
                &SourceReader::new(&engine.image()),
                AccessMode::ReadWrite,
                extension,
                engine.widths(),
                engine.address_map().effective_base(),
                MessageFilter::All,
                &mut |chunk| chunks.push(chunk.allocation()),
            );
        self.file
            .extend(chunks.into_iter().map(|range| FileStorageRange {
                range,
                kind: FileStorageKind::Extension,
            }));
        let header = match parsed {
            Ok(header) => header,
            Err(_) => {
                self.complete = false;
                return;
            }
        };
        let mut info = None;
        for (message, body) in header.message_bodies() {
            if message.flags.is_shared() {
                self.complete = false;
                continue;
            }
            match message.msg_type {
                MessageType::FILE_SPACE_INFO if info.is_none() => {
                    info = Some(
                        body.decode::<FileSpaceInfo>(engine.widths())
                            .map(TypedBody::into_value),
                    );
                }
                MessageType::NIL
                | MessageType::OBJECT_HEADER_CONTINUATION
                | MessageType::B_TREE_K_VALUES => {}
                _ => self.complete = false,
            }
        }
        if let Some(info) = info {
            match info {
                Ok(info) => self.read_managers(engine, info),
                Err(_) => self.complete = false,
            }
        }
    }

    /// Reads complete persistent-manager allocations and marks failed discovery incomplete.
    fn read_managers(&mut self, engine: &WriteEngine, info: FileSpaceInfo) {
        if !info.persist() {
            return;
        }
        match free_space_manager::read_persisted_allocations(
            engine.opened_source().physical_view(),
            info.manager_addrs(),
        ) {
            Ok(ranges) => self
                .file
                .extend(ranges.into_iter().map(|range| FileStorageRange {
                    range,
                    kind: FileStorageKind::Manager,
                })),
            Err(_) => self.complete = false,
        }
    }

    /// Resolves recorded metadata capacity and checks allocation-publication availability.
    fn read_metadata_capacity(&mut self, engine: &WriteEngine) {
        if let Some(persist) = &engine.persist {
            for extent in &persist.old_blocks {
                match Self::resolve(engine, *extent) {
                    Ok(range) => self.metadata_capacity.push(range),
                    Err(_) => self.complete = false,
                }
            }
        }
        if engine.context.allocations.available().is_err() {
            self.complete = false;
        }
    }

    /// Records reusable sections, retained PAGE extents, and aggregate spare.
    ///
    /// Traverses allocator records without source reads or page expansion. When address conversion
    /// fails, marks the result incomplete and continues collecting the other ranges.
    fn read_non_live(&mut self, engine: &WriteEngine) {
        let page = engine.space.is_paged();
        for (extent, class) in engine.space.admitted_snapshot().sections() {
            if page && class == FreeClass::Dead {
                continue;
            }
            self.record_capacity(engine, extent, CapacityKind::Reusable(class));
        }
        for retained in engine.space.retained_extents() {
            self.record_capacity(
                engine,
                retained.extent(),
                CapacityKind::Retained(retained.kind()),
            );
        }
        if let Some(aggregate) = engine.aggregation {
            for (extent, class) in aggregate.unused_with_class() {
                self.record_capacity(engine, extent, CapacityKind::Aggregate(class));
            }
        }
    }

    /// Records a checked physical range and its category or marks the result incomplete.
    fn record_capacity(&mut self, engine: &WriteEngine, extent: Extent, kind: CapacityKind) {
        match Self::resolve(engine, extent) {
            Ok(range) => self.non_live.push(CapacityRange { range, kind }),
            Err(_) => self.complete = false,
        }
    }

    /// Converts one complete stored extent to its checked physical range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if address conversion or the physical end overflows.
    fn resolve(engine: &WriteEngine, extent: Extent) -> Result<FileRange, FormatError> {
        FileRange::new(
            engine.address_map().to_physical(extent.start())?,
            extent.len().get(),
        )
    }
}

/// A physical file range classified by its framing or allocation kind.
///
/// Extension and manager ranges are complete allocations. Superblock ranges are parser framing,
/// and userblock ranges are the bytes before the signature. Ownership requires separate evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) struct FileStorageRange {
    pub(in crate::edit) range: FileRange,
    pub(in crate::edit) kind: FileStorageKind,
}

/// The file structure or prefix associated with an observed physical range.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum FileStorageKind {
    /// A complete superblock-extension header chunk or continuation allocation.
    Extension,
    /// A complete manager header or section-list allocation, including unused capacity.
    Manager,
    /// The physical bytes required for the superblock parse.
    Superblock,
    /// The bytes before the superblock signature.
    Userblock,
}

/// A recorded allocator extent in physical coordinates with its capacity category.
///
/// Original boundaries and the [`CapacityKind`] association are preserved. Source freshness,
/// allocation ownership, and permission to reuse storage require separate proofs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) struct CapacityRange {
    range: FileRange,
    kind: CapacityKind,
}

impl CapacityRange {
    /// Returns the complete recorded extent in physical coordinates.
    pub(in crate::edit) fn range(self) -> FileRange {
        self.range
    }

    /// Returns the recorded capacity category.
    pub(in crate::edit) fn kind(self) -> CapacityKind {
        self.kind
    }
}

/// The allocator category associated with a recorded capacity range.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::edit) enum CapacityKind {
    /// Spare within the metadata or raw-data aggregate.
    Aggregate(AllocationClass),
    /// A retained PAGE extent with its recorded kind.
    Retained(RetainedKind),
    /// An admitted reusable section with its recorded free class.
    Reusable(FreeClass),
}
