//! Phase-scoped topology, object counts, and collection references.

use alloc::collections::btree_map::Entry;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::TraversalLimit;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ObjectHeader;
use hdf5_pure_metadata::__private::Expansion;
use hdf5_pure_metadata::__private::HardLink;
use hdf5_pure_metadata::__private::LinkIndex;
use hdf5_pure_metadata::__private::ObjectGraph;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_metadata::__private::ObjectIndex;
use hdf5_pure_metadata::__private::ObjectTraversal;
use hdf5_pure_metadata::__private::TraversalBudget;
use hdf5_pure_metadata::__private::global_heap::GlobalHeapId;
use hdf5_pure_metadata::__private::group::v1 as group_v1;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_space::__private::FreeClass;

use self::counts::CountObservation;
use self::counts::OrdinaryCountSubject;
use super::global_heap_liveness::{GlobalHeapLiveness, HeapReferenceError, HeapReferenceSink};
use super::reclaim::MAX_LINK_WALK_DEPTH;
use super::{MAX_LINK_GRAPH_NODES, WriteEngine};
use crate::error::{Error, FormatError};
use crate::object_path::ObjectPathBuf;
use crate::source::OriginalSource;
use crate::source::SourceReader;

pub(super) use deletions::CountPreflight;
pub(super) use deletions::CountProjectionIdentity;
pub(super) use deletions::{CountPreflightError, CountProtectionError, ProtectedCounts};

pub(super) use deletions::PlannedDeletion;
pub(super) use deletions::{CountHandoffError, NetCountError, NetCountPlan, OriginalOwnerFacts};

pub(super) mod counts;
mod deletions;

/// Lazy topology, object-count, and collection-reference queries for one source phase.
///
/// Queries borrow the engine for the phase. The caller establishes source consistency and starts
/// a new phase after relevant source writes. Owned count metadata can be retained after the phase
/// is dropped, with source freshness and write permissions established separately. Adjacency,
/// parsed count observations, and collection-reference facts are retained separately.
pub(super) struct AnalysisPhase<'a> {
    engine: &'a WriteEngine,
    /// Shared phase identity for reconstruction origins and topology.
    identity: Option<Arc<deletions::TopologyIdentity>>,
    topology: Option<Option<CompleteTopology<'a>>>,
    budget: TraversalBudget,
    links: BTreeMap<ObjectId, ObjectLinks>,
    /// Decoded collection identities, interpretation outcomes, and cached failures.
    references: BTreeMap<ObjectId, ObjectReferences>,
    /// Count observations, optional header allocation facts, and cached parse failures.
    counts: BTreeMap<ObjectId, Result<CountObservation, FormatError>>,
}

impl<'a> AnalysisPhase<'a> {
    pub(super) fn new(engine: &'a WriteEngine) -> Self {
        Self {
            engine,
            identity: None,
            topology: None,
            budget: TraversalBudget::new(MAX_LINK_GRAPH_NODES as usize, usize::MAX),
            links: BTreeMap::new(),
            references: BTreeMap::new(),
            counts: BTreeMap::new(),
        }
    }

    /// Associates the supplied physical object identity with this analysis phase.
    ///
    /// The caller supplies the source object for the rebuilt records. Shares the lazily
    /// allocated phase identity with topology discovery, without reading the source or
    /// discovering topology.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `engine` is not the engine borrowed by this phase.
    pub(in crate::edit) fn reconstruction_source(
        &mut self,
        engine: &WriteEngine,
        object: ObjectId,
    ) -> Result<ReconstructionSource, FormatError> {
        if !ptr::eq(self.engine, engine) {
            return Err(FormatError::Internal(
                "a reconstructed header belongs to another source engine".into(),
            ));
        }
        Ok(ReconstructionSource {
            identity: Arc::clone(
                self.identity
                    .get_or_insert_with(|| Arc::new(deletions::TopologyIdentity)),
            ),
            object,
        })
    }

    /// Returns complete topology, discovering it on the first query.
    ///
    /// Returns `None` if discovery fails, including on later queries in the same phase.
    pub(super) fn topology(&mut self) -> Option<&CompleteTopology<'a>> {
        let Self {
            engine,
            identity,
            topology,
            budget,
            links,
            references: _,
            counts: _,
        } = self;
        topology
            .get_or_insert_with(|| {
                let root = ObjectId::resolve(
                    engine.address_map(),
                    engine.superblock().root_group_address(),
                )
                .ok()?;
                let identity = Arc::clone(
                    identity.get_or_insert_with(|| Arc::new(deletions::TopologyIdentity)),
                );
                CompleteTopology::discover_cached(engine, root, *budget, links, identity).ok()
            })
            .as_ref()
    }

    /// Returns collection references reachable from the objects identified by `roots`.
    ///
    /// Reuses per-object adjacency and reference summaries. The completeness flag covers the
    /// supplied root set.
    ///
    /// # Errors
    ///
    /// Returns parsing and source-read errors from object headers, group links, and reference-bearing
    /// content.
    pub(super) fn collections_reachable_from(
        &mut self,
        roots: impl IntoIterator<Item = ObjectId>,
    ) -> Result<GlobalHeapLiveness, Error> {
        let mut referenced_collections = BTreeSet::new();
        let analysis_complete = self.scan_collections(roots, |_, references| {
            referenced_collections.extend(references.collections.iter().copied());
        })?;
        Ok(GlobalHeapLiveness {
            referenced_collections,
            analysis_complete,
        })
    }

    /// Visits reference summaries for each distinct object reachable from `roots`.
    ///
    /// Returns whether reference-bearing content and bounded traversal were complete. Calls
    /// `visit` with an available reference summary before returning its recorded error or an
    /// adjacency discovery error. Reference interpretation completeness is independent of
    /// traversal completeness.
    ///
    /// # Errors
    ///
    /// Returns parsing and source-read errors from object headers, group links, and reference-bearing
    /// content.
    fn scan_collections(
        &mut self,
        roots: impl IntoIterator<Item = ObjectId>,
        mut visit: impl FnMut(ObjectId, &ObjectReferences),
    ) -> Result<bool, Error> {
        let mut traversal = ObjectTraversal::new(roots, self.budget, MAX_LINK_WALK_DEPTH);
        let mut complete = true;
        while let Some((object, depth)) = traversal.next() {
            let references = match self.read_reference_facts(object, true) {
                Ok(references) => references,
                Err(error) => {
                    if let Some(references) = self.references.get(&object) {
                        visit(object, references);
                    }
                    return Err(error);
                }
            };
            complete &= references.complete;
            visit(object, references);
            if let Some(error) = &references.error {
                return Err(error.clone().into());
            }
            if let Some(Some(topology)) = &self.topology
                && topology.indices.contains_key(&object)
            {
                for child in topology.children(object) {
                    traversal.push_child(child, depth);
                }
            } else if let Some(links) = self.links.get(&object) {
                for link in &links.links {
                    traversal.push_child(link.target, depth);
                }
            }
        }
        Ok(complete && traversal.complete())
    }

    /// Collects descriptor identities once, with optional group-adjacency discovery.
    ///
    /// Caches reference results and initial header parsing failures. A local query can precede
    /// adjacency discovery without repeating descriptor decoding. Reference interpretation and
    /// adjacency completeness remain separate.
    ///
    /// # Errors
    ///
    /// Returns group-link parsing errors when discovery is requested, a header parsing or source
    /// error when enriching existing facts with adjacency, or [`FormatError::Internal`] if the
    /// facts cannot be retrieved. Other header and content failures are recorded in
    /// [`ObjectReferences::error`].
    fn read_reference_facts(
        &mut self,
        object: ObjectId,
        discover_links: bool,
    ) -> Result<&ObjectReferences, Error> {
        let Self {
            engine,
            identity: _,
            topology,
            budget: _,
            links,
            references,
            counts: _,
        } = self;
        let has_topology = topology
            .as_ref()
            .and_then(Option::as_ref)
            .is_some_and(|topology| topology.indices.contains_key(&object));
        let need_links = discover_links && !has_topology && !links.contains_key(&object);
        let failed = references
            .get(&object)
            .is_some_and(|facts| facts.error.is_some());
        if !failed && (need_links || !references.contains_key(&object)) {
            match hdf5_pure_metadata::__private::object_header::parse_from_source(
                &SourceReader::new(&engine.image()),
                AccessMode::ReadWrite,
                object.header_address().get(),
                engine.widths(),
                engine.address_map().effective_base(),
            ) {
                Ok(header) => {
                    if need_links {
                        links.insert(object, ObjectLinks::read(engine, &header)?);
                    }
                    if let Entry::Vacant(entry) = references.entry(object) {
                        let mut facts = ObjectReferences::default();
                        let outcome = engine.collect_object_collections(&header, &mut facts);
                        facts.complete = matches!(outcome, Ok(true));
                        facts.error = outcome.err();
                        entry.insert(facts);
                    }
                }
                Err(error) => {
                    if references.contains_key(&object) {
                        return Err(error.into());
                    }
                    references.insert(
                        object,
                        ObjectReferences {
                            error: Some(error.into()),
                            ..ObjectReferences::default()
                        },
                    );
                }
            }
        }
        references.get(&object).ok_or_else(|| {
            FormatError::Internal("object reference facts were not recorded".into()).into()
        })
    }
}

/// A physical object identity associated with one analysis phase.
///
/// Equality requires the same shared phase identity and the same [`ObjectId`]. The identity is
/// shared with any complete topology discovered in that phase. Source freshness, topology
/// completeness, allocation ownership, and permission to write require separate evidence.
#[derive(Clone, Debug)]
pub(in crate::edit) struct ReconstructionSource {
    identity: Arc<deletions::TopologyIdentity>,
    object: ObjectId,
}

impl ReconstructionSource {
    /// Returns the physical object-header identity supplied by the caller.
    pub(in crate::edit) fn object(&self) -> ObjectId {
        self.object
    }
}

impl Eq for ReconstructionSource {}

impl PartialEq for ReconstructionSource {
    fn eq(&self, other: &Self) -> bool {
        let Self { identity, object } = self;
        let Self {
            identity: other_identity,
            object: other_object,
        } = other;
        Arc::ptr_eq(identity, other_identity) && object == other_object
    }
}

/// The hard-link graph reachable from a phase root, with identities and incoming-link counts.
///
/// Each object is expanded once, and each hard-link edge is counted once. Link names are indexed
/// per owner. Payload-reference completeness and allocation ownership require separate proofs.
pub(super) struct CompleteTopology<'a> {
    identity: Arc<deletions::TopologyIdentity>,
    engine: &'a WriteEngine,
    graph: ObjectGraph<TopologyObject, ()>,
    indices: BTreeMap<ObjectId, ObjectIndex>,
    incoming: BTreeMap<ObjectId, u32>,
}

impl<'a> CompleteTopology<'a> {
    /// Discovers hard-link topology from the session's current root.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TraversalLimitExceeded`] if discovery exceeds its object or link budget,
    /// or an incoming-link count exceeds [`u32::MAX`]. Returns parsing and source-read errors
    /// encountered during discovery.
    #[cfg(all(test, feature = "std"))]
    pub(super) fn discover(engine: &'a WriteEngine) -> Result<Self, Error> {
        Self::discover_with_budget(
            engine,
            TraversalBudget::new(MAX_LINK_GRAPH_NODES as usize, usize::MAX),
        )
    }

    #[cfg(all(test, feature = "std"))]
    fn discover_with_budget(
        engine: &'a WriteEngine,
        budget: TraversalBudget,
    ) -> Result<Self, Error> {
        let root = ObjectId::resolve(
            engine.address_map(),
            engine.superblock().root_group_address(),
        )?;
        Self::discover_cached(
            engine,
            root,
            budget,
            &mut BTreeMap::new(),
            Arc::new(deletions::TopologyIdentity),
        )
    }

    /// Discovers topology under the supplied phase identity, reusing cached adjacency.
    ///
    /// The caller passes cached links and an identity from the same unchanged source phase.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TraversalLimitExceeded`] if discovery exceeds its object or link budget,
    /// or an incoming-link count exceeds [`u32::MAX`]. Returns parsing and source-read errors
    /// encountered during discovery.
    fn discover_cached(
        engine: &'a WriteEngine,
        root: ObjectId,
        budget: TraversalBudget,
        cached: &mut BTreeMap<ObjectId, ObjectLinks>,
        identity: Arc<deletions::TopologyIdentity>,
    ) -> Result<Self, Error> {
        let mut incoming = BTreeMap::new();
        let (graph, indices) = ObjectGraph::discover_indexed(budget, root, |id| {
            let ObjectLinks {
                links,
                topology_error,
                count_subject,
            } = match cached.get(&id).cloned() {
                Some(links) => links,
                None => {
                    let header = hdf5_pure_metadata::__private::object_header::parse_from_source(
                        &SourceReader::new(&engine.image()),
                        AccessMode::ReadWrite,
                        id.header_address().get(),
                        engine.widths(),
                        engine.address_map().effective_base(),
                    )?;
                    ObjectLinks::read(engine, &header)?
                }
            };
            if let Some(error) = topology_error {
                return Err(error.into());
            }
            for link in &links {
                let count = incoming.entry(link.target).or_insert(0_u32);
                *count = count.checked_add(1).ok_or(Error::TraversalLimitExceeded {
                    limit: TraversalLimit::Links,
                    maximum: u32::MAX as usize,
                })?;
            }
            let mut names = BTreeMap::new();
            let links = links
                .into_iter()
                .enumerate()
                .map(|(position, link)| {
                    let HardLink { label, target } = link;
                    names.entry(label).or_insert(position);
                    HardLink { label: (), target }
                })
                .collect();
            Ok::<_, Error>(Expansion {
                value: TopologyObject {
                    id,
                    names,
                    count_subject,
                },
                links,
            })
        })
        .map_err(Error::from)?;
        cached.retain(|id, _| !indices.contains_key(id));
        Ok(Self {
            identity,
            engine,
            graph,
            indices,
            incoming,
        })
    }

    /// Appends allocations selected by the session's reclamation policy.
    ///
    /// Uses the reclamation policy of [`WriteEngine::collect_free_spans`], starting at `depth`.
    pub(super) fn collect_free_spans(
        &self,
        address: ObjectId,
        depth: u32,
        out: &mut Vec<(FileRange, FreeClass)>,
    ) {
        self.engine.collect_free_spans(address, depth, self, out);
    }

    /// Returns the number of hard links targeting an object.
    ///
    /// Returns `None` if the topology contains no link to `address`.
    pub(super) fn incoming(&self, address: ObjectId) -> Option<u32> {
        self.incoming.get(&address).copied()
    }

    /// Returns child identities in the owner's link order.
    ///
    /// Includes repeated targets. Returns an empty iterator if `address` is absent.
    pub(super) fn children(&self, address: ObjectId) -> impl Iterator<Item = ObjectId> + '_ {
        self.indices
            .get(&address)
            .into_iter()
            .flat_map(|&index| &self.graph.object(index).links)
            .map(|link| self.graph.object(link.target).value.id)
    }

    /// Follows indexed link names from the root, returning the final edge and target identity.
    ///
    /// For repeated names in one owner, follows the first link. Returns `None` for an empty path
    /// or a missing component. Each component requires an ordered-map lookup in its owner's index.
    pub(super) fn find_link(&self, path: &ObjectPathBuf) -> Option<(LinkIndex, ObjectId)> {
        let mut index = ObjectIndex::ROOT;
        let mut found = None;
        for name in path.components() {
            let object = self.graph.object(index);
            let &position = object.value.names.get(name.as_str())?;
            let target = object.links.get(position)?.target;
            found = Some((
                LinkIndex::new(index, position),
                self.graph.object(target).value.id,
            ));
            index = target;
        }
        found
    }
}

struct TopologyObject {
    id: ObjectId,
    names: BTreeMap<String, usize>,
    count_subject: Option<OrdinaryCountSubject>,
}

/// Named hard links, a compact count-subject marker, and any undefined-target error.
#[derive(Clone)]
struct ObjectLinks {
    links: Vec<HardLink<String, ObjectId>>,
    topology_error: Option<FormatError>,
    count_subject: Option<OrdinaryCountSubject>,
}

impl ObjectLinks {
    fn read(engine: &WriteEngine, header: &ObjectHeader) -> Result<Self, Error> {
        let mut links = Vec::new();
        let mut topology_error = None;
        if header.is_group() {
            for entry in group_v2::resolve_group_entries(
                engine.opened_source().physical_view(),
                AccessMode::ReadWrite,
                header,
                group_v1::group_leaf_node_k(engine.superblock()),
                group_v2::GroupEntryProjection::Text,
            )? {
                if entry
                    .object_header_address
                    .is_undefined(engine.widths().offsets)
                {
                    topology_error = Some(FormatError::DefinedAddressIsUndefined {
                        address: entry.object_header_address.get(),
                        offset_size: engine.widths().offsets.get(),
                    });
                    continue;
                }
                links.push(HardLink {
                    label: entry.name,
                    target: ObjectId::resolve(engine.address_map(), entry.object_header_address)?,
                });
            }
        }
        Ok(Self {
            links,
            topology_error,
            count_subject: OrdinaryCountSubject::from_header(header),
        })
    }
}

#[derive(Clone, Default)]
struct ObjectReferences {
    collections: BTreeSet<u64>,
    complete: bool,
    error: Option<HeapReferenceError>,
}

impl HeapReferenceSink for ObjectReferences {
    fn record(&mut self, id: GlobalHeapId) {
        self.collections.insert(id.collection.get());
    }
}
