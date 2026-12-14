//! Bounded interpretation of residual compact groups for heap-parent qualification.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::Cell;

use hdf5_pure_core::__private::{FileRange, FileRegion, MetadataBytesExt, ReadAt};
use hdf5_pure_core::MessageType;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::MessageFilter;
use hdf5_pure_format::__private::Narrow;
use hdf5_pure_format::__private::{
    DecodeFrame, DecodePrefix, GroupInfo, LinkInfoMessage, ObjectHeaderVersion,
};
use hdf5_pure_metadata::__private::HardLink;
use hdf5_pure_metadata::__private::ObjectId;

use super::{DomainUnavailable, OwnerDomain};
use crate::edit::WriteEngine;
use crate::edit::allocation::AllocationSession;
use crate::edit::analysis::counts::OrdinaryCountSubject;
use crate::edit::analysis::physical::claims::PhysicalClaims;
use crate::edit::analysis::physical::claims::coverage::content::ResidualOutcome;
use crate::edit::analysis::{AnalysisPhase, ObjectLinks, ObjectReferences, ReconstructionSource};
use crate::error::{Error, FormatError};

impl AnalysisPhase<'_> {
    /// Returns the cached interpretation of residual compact groups, if available.
    ///
    /// Requires the supported owner domain's prerequisites except for zero residual content.
    /// Caches unavailable interpretations and checks the associations of successful ones.
    /// The caller establishes source freshness separately.
    ///
    /// # Errors
    ///
    /// Propagates the errors from [`Self::supported_owner_domain`], or returns
    /// [`FormatError::Internal`] for absent claims or incompatible cached evidence.
    pub(in crate::edit) fn residual_group_domain(
        &mut self,
        source: &ReconstructionSource,
    ) -> Result<Arc<Option<ResidualGroups>>, Error> {
        let cached = self.physical_claims(source)?.residual_groups.clone();
        let result = match cached {
            Some(cached) => cached,
            None => {
                let groups = if matches!(
                    self.supported_owner_domain(source)?,
                    OwnerDomain::Unavailable(DomainUnavailable::Residual)
                ) {
                    self.inspect_residual_groups(source)
                } else {
                    None
                };
                let result = Arc::new(groups);
                self.claims
                    .as_mut()
                    .ok_or_else(|| {
                        FormatError::Internal("physical claims were not retained".into())
                    })?
                    .residual_groups = Some(Arc::clone(&result));
                result
            }
        };
        if let Some(groups) = result.as_ref() {
            let engine = self.engine;
            if !groups.matches(engine, source, self.physical_claims(source)?) {
                return Err(FormatError::Internal(
                    "residual groups belong to another source phase or session".into(),
                )
                .into());
            }
        }
        Ok(result)
    }

    /// Parses nonzero residual intervals and follows their original descendants.
    fn inspect_residual_groups(&mut self, source: &ReconstructionSource) -> Option<ResidualGroups> {
        let intervals = self
            .residual_content(source)
            .ok()?
            .intervals()
            .iter()
            .filter_map(|interval| match interval.outcome() {
                ResidualOutcome::AllZero => None,
                ResidualOutcome::NonZero => Some(Some(interval.range())),
                ResidualOutcome::ReadFailed => Some(None),
            })
            .collect::<Option<Vec<_>>>()?;
        let mut remaining = MAX_RESIDUAL_BYTES;
        let mut groups = BTreeMap::new();
        let parse_budget = Cell::new(MAX_METADATA_BYTES);
        for range in intervals {
            let length = range.length().to_usize().ok()?;
            remaining = remaining.checked_sub(length)?;
            let bytes = self
                .engine
                .image()
                .read_exact_at(range.start().get(), length)
                .ok()?;
            let metadata = ResidualSource {
                region: FileRegion::new(range, &bytes).ok()?,
                remaining: &parse_budget,
            };
            let mut cursor = 0;
            while let Some(offset) = bytes
                .get(cursor..)
                .and_then(|bytes| bytes.iter().position(|&byte| byte != 0))
            {
                cursor += offset;
                if groups.len() == MAX_RESIDUAL_GROUPS {
                    return None;
                }
                let address = range.start().checked_add(cursor.to_u64()).ok()?;
                let (allocation, links) = metadata.parse_group(self.engine, address)?;
                groups.insert(ObjectId::new(address), links);
                cursor = (allocation.end().get() - range.start().get())
                    .to_usize()
                    .ok()?;
            }
        }
        let topology = self.topology()?;
        let roots = groups.keys().copied().collect::<BTreeSet<_>>();
        let mut objects = roots.clone();
        let mut pending = Vec::new();
        // Every parsed group contributes its links, so only original targets need traversal.
        for group in groups.values() {
            for link in &group.links {
                if topology.indices.contains_key(&link.target) {
                    pending.push(link.target);
                } else if !roots.contains(&link.target) {
                    return None;
                }
            }
        }
        while let Some(object) = pending.pop() {
            if objects.insert(object) {
                pending.extend(topology.children(object));
            }
        }
        let claims = self.physical_claims(source).ok()?;
        let root = claims.root()?;
        let physical_size = claims.physical_size();
        let logical_eoa = claims.logical_eoa();
        let source = self.reconstruction_source(self.engine, root).ok()?;
        for (object, links) in groups {
            self.links.insert(object, links);
            self.references.insert(
                object,
                ObjectReferences {
                    complete: true,
                    ..ObjectReferences::default()
                },
            );
        }
        Some(ResidualGroups {
            source,
            session: self.engine.context.allocations.session(),
            physical_size,
            logical_eoa,
            roots,
            objects,
        })
    }
}

/// Complete bounded interpretation of residual zero bytes and compact group headers.
///
/// Each group occupies one header chunk containing only unshared link, link-information, or
/// group-information records. Its hard links target objects reachable from the original root
/// or the start of another parsed residual group, including the group itself.
/// Retains the source, allocation session, and bounds for association checks.
/// Source freshness and storage reuse require separate evidence.
pub(in crate::edit) struct ResidualGroups {
    source: ReconstructionSource,
    session: AllocationSession,
    physical_size: u64,
    logical_eoa: u64,
    /// Original physical identities of the parsed residual groups.
    roots: BTreeSet<ObjectId>,
    /// Original objects reachable from those groups, including the groups themselves.
    objects: BTreeSet<ObjectId>,
}

impl ResidualGroups {
    /// Borrows the original root's source-phase association.
    pub(in crate::edit) fn source(&self) -> &ReconstructionSource {
        &self.source
    }

    /// Borrows the allocation session retained during interpretation.
    pub(in crate::edit) fn session(&self) -> &AllocationSession {
        &self.session
    }

    /// Borrows original residual-group identities for prospective root translation.
    pub(in crate::edit) fn roots(&self) -> &BTreeSet<ObjectId> {
        &self.roots
    }

    /// Borrows original identities requiring protection from retirement and reuse.
    pub(in crate::edit) fn objects(&self) -> &BTreeSet<ObjectId> {
        &self.objects
    }

    /// Returns whether the retained source phase, session, root, and bounds match.
    fn matches(
        &self,
        engine: &WriteEngine,
        source: &ReconstructionSource,
        claims: &PhysicalClaims,
    ) -> bool {
        let Self {
            source: original,
            session,
            physical_size,
            logical_eoa,
            roots: _,
            objects: _,
        } = self;
        session.same(&engine.context.allocations.session())
            && Arc::ptr_eq(&original.identity, &source.identity)
            && Some(original.object()) == claims.root()
            && *physical_size == claims.physical_size()
            && *logical_eoa == claims.logical_eoa()
            && *physical_size == engine.image().len()
            && *logical_eoa == engine.superblock().eof_address().get()
    }
}

/// A metadata view restricted to one physical residual interval and a shared read budget.
struct ResidualSource<'a> {
    region: FileRegion<'a>,
    remaining: &'a Cell<usize>,
}

impl ResidualSource<'_> {
    /// Reads one compact group with only hard links and a single header chunk.
    fn parse_group(
        &self,
        engine: &WriteEngine,
        address: PhysicalAddress,
    ) -> Option<(FileRange, ObjectLinks)> {
        let mut allocations = Vec::new();
        let header =
            hdf5_pure_metadata::__private::object_header::parse_from_source_with_chunk_observer(
                self,
                AccessMode::ReadWrite,
                address,
                engine.widths(),
                engine.address_map().effective_base(),
                MessageFilter::All,
                &mut |chunk| allocations.push(chunk.allocation()),
            )
            .ok()?;
        let [allocation] = allocations.as_slice() else {
            return None;
        };
        if header.version != ObjectHeaderVersion::Two
            || allocation.start() != address
            || allocation.length() == 0
            || !self.region.range().contains(*allocation)
        {
            return None;
        }
        let mut links = Vec::new();
        let mut group = false;
        for message in &header.messages {
            if message.flags.is_shared() {
                return None;
            }
            match message.msg_type {
                MessageType::LINK => {
                    let link = LinkMessage::parse(&message.data, engine.widths().offsets).ok()?;
                    let LinkTarget::Hard {
                        object_header_address,
                    } = link.link_target
                    else {
                        return None;
                    };
                    links.push(HardLink {
                        label: link.name,
                        target: ObjectId::resolve(engine.address_map(), object_header_address)
                            .ok()?,
                    });
                }
                MessageType::LINK_INFO => {
                    let info =
                        LinkInfoMessage::decode_prefix(&message.data, engine.widths().offsets)
                            .ok()?
                            .into_value();
                    if info.fractal_heap_address().is_some()
                        || info.btree_name_index_address().is_some()
                        || info.creation_order_index().defined_address().is_some()
                    {
                        return None;
                    }
                    group = true;
                }
                MessageType::GROUP_INFO => {
                    GroupInfo::decode_frame(&message.data, ()).ok()?;
                    group = true;
                }
                _ => return None,
            }
        }
        group.then(|| {
            (
                *allocation,
                ObjectLinks {
                    links,
                    topology_error: None,
                    count_subject: OrdinaryCountSubject::from_header(&header),
                },
            )
        })
    }
}

impl ReadAt<PhysicalAddress> for ResidualSource<'_> {
    fn len(&self) -> u64 {
        self.region.range().end().get()
    }

    fn read_into(&self, address: PhysicalAddress, bytes: &mut [u8]) -> Result<(), FormatError> {
        bytes.copy_from_slice(&self.read_metadata(address, bytes.len())?);
        Ok(())
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<Vec<u8>, FormatError> {
        Ok(self.read_metadata(address, length)?.into_vec())
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        length: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        let Self { region, remaining } = self;
        let selected = region.subregion(FileRange::new(address, length.to_u64())?)?;
        let available = remaining.get();
        let unused = available
            .checked_sub(length)
            .ok_or(FormatError::ResourceLimit {
                limit: MAX_METADATA_BYTES.to_u64(),
                required: (MAX_METADATA_BYTES - available)
                    .to_u64()
                    .saturating_add(length.to_u64()),
            })?;
        remaining.set(unused);
        Ok(MetadataBytes::from_region(selected))
    }
}

/// Maximum total bytes in residual intervals with nonzero content.
const MAX_RESIDUAL_BYTES: usize = 1_048_576;
/// Maximum total metadata bytes requested while parsing residual groups.
const MAX_METADATA_BYTES: usize = 2_097_152;
/// Maximum number of residual group headers.
const MAX_RESIDUAL_GROUPS: usize = 64;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
