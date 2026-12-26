//! Immediate chunk appends and staged append inputs.
//!
//! The editor checks append policy and caches dataset metadata here.
//! [`chunk_index_inplace`] writes chunk data, updates the index, and publishes the extent.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::NonZeroByteLength;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::Dataspace;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::DatatypeByteOrder;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::MetadataBytes;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_data::__private::PaddingFill;
use hdf5_pure_data::__private::PrimitiveBytes as _;
use hdf5_pure_data::__private::StoredElement;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkedGeometry;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::DataspaceFormatExt as _;
use hdf5_pure_format::__private::DecodePrefix as _;
use hdf5_pure_format::__private::ExtensibleArrayInitialization;
use hdf5_pure_format::__private::FixedArrayHeader;
use hdf5_pure_format::__private::FixedArrayPlan;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::IndexSlots;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::Parsed;
use hdf5_pure_format::__private::read;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ObjectId;
use hdf5_pure_space::__private::AllocationClass;
use hdf5_pure_space::__private::Extent;
use hdf5_pure_space::__private::ReservationRequest;
use hdf5_pure_space::__private::{PageTransition, PageType};

use super::LOSSY_TAIL_REFUSAL;
use super::allocation::{AllocationPublication, ConfirmedPublication, ProvisionalAllocation};
use super::array::ArrayIndexPlanRef;
use super::dataset;
use super::object_header;
use super::staging::StagedOp;
use super::{SyncPolicy, WriteEngine};
use crate::chunk_index_inplace::FixedInitialization;
use crate::chunk_index_inplace::{self, AppendIndex, Located, RetiredChunk, Store};
use crate::error::{Error, FormatError};
use crate::filter_pipeline::FilterPipeline;
use crate::object_path::ObjectPathBuf;
use crate::source::OriginalSource as _;
use crate::source::SourceReader;

/// Options for immediate, staged, or buffered appends.
///
/// The default rejects re-encoding an existing partial tail stored with lossy filters.
/// [`with_lossy_tail_reencoding`](Self::with_lossy_tail_reencoding) changes that policy for
/// the append receiving these options. A [`BufferedAppender`](crate::BufferedAppender)
/// uses the supplied policy for every write during its lifetime. The options are not stored
/// in the file and do not affect other append calls, including calls made after reopening it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AppendOptions {
    lossy_tail_reencoding: LossyTailReencoding,
}

impl AppendOptions {
    /// Creates options with [`LossyTailReencoding::Reject`].
    pub const fn new() -> Self {
        Self {
            lossy_tail_reencoding: LossyTailReencoding::Reject,
        }
    }

    /// Sets whether the append may re-encode an existing lossy partial tail.
    ///
    /// [`LossyTailReencoding::Allow`] permits changes to previously published tail values.
    #[must_use]
    pub const fn with_lossy_tail_reencoding(mut self, reencoding: LossyTailReencoding) -> Self {
        self.lossy_tail_reencoding = reencoding;
        self
    }

    /// Returns the selected policy, initially [`LossyTailReencoding::Reject`].
    pub const fn lossy_tail_reencoding(self) -> LossyTailReencoding {
        self.lossy_tail_reencoding
    }
}

/// Controls re-encoding of a partial trailing chunk stored with lossy filters.
///
/// The writer decodes the existing tail and encodes it with the appended values. Each
/// rewrite can introduce additional quantization error in values already published in that
/// tail. Complete chunks preceding the tail are retained.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LossyTailReencoding {
    /// Permits re-encoding previously published values in a lossy partial tail.
    Allow,
    /// Rejects growth of a partial tail stored with lossy filters.
    #[default]
    Reject,
}

/// Accumulates elements for a staged append along the first dimension.
///
/// Repeated calls concatenate their values in call order. Typed calls record an element datatype,
/// which the commit compares with the dataset's datatype. Mixing element types is rejected with
/// [`Error::AppendUnsupported`]. [`Dataset::append_staged`](crate::Dataset::append_staged) supplies
/// this builder to its callback.
pub struct AppendBuilder {
    /// Element bytes in call order, with numeric leaves encoded little-endian.
    raw: Vec<u8>,
    /// The datatype of typed appends, or `None` for raw appends.
    elem_dt: Option<Datatype>,
    /// Whether typed calls used different element datatypes.
    dt_conflict: bool,
    /// The first element-encoding error recorded while accumulating input.
    error: Option<Box<FormatError>>,
    /// Policy retained through staging and copied append batches.
    options: AppendOptions,
}

impl AppendBuilder {
    /// Creates an empty append buffer.
    pub(crate) fn new() -> Self {
        Self::with_options(AppendOptions::new())
    }

    /// Creates an empty append buffer with the supplied policy.
    pub(crate) fn with_options(options: AppendOptions) -> Self {
        Self {
            raw: Vec::new(),
            elem_dt: None,
            dt_conflict: false,
            error: None,
            options,
        }
    }

    /// Removes and returns the first element-encoding error.
    pub(crate) fn take_error(&mut self) -> Option<FormatError> {
        self.error.take().map(|error| *error)
    }

    /// Records an element-encoding error if none has been recorded.
    pub(crate) fn set_error(&mut self, error: FormatError) {
        if self.error.is_none() {
            self.error = Some(Box::new(error));
        }
    }

    /// Returns the policy retained by this append buffer.
    pub(crate) fn options(&self) -> AppendOptions {
        self.options
    }

    /// Returns the accumulated element bytes.
    pub(crate) fn raw(&self) -> &[u8] {
        &self.raw
    }

    /// Returns the datatype recorded by typed appends.
    pub(crate) fn elem_dt(&self) -> Option<&Datatype> {
        self.elem_dt.as_ref()
    }

    /// Returns whether typed appends used different datatypes.
    pub(crate) fn dt_conflict(&self) -> bool {
        self.dt_conflict
    }

    /// Copies up to `byte_len` leading bytes with their datatype information and append policy.
    ///
    /// [`BufferedAppender`](crate::BufferedAppender) retains the original buffer until the write
    /// succeeds.
    pub(crate) fn head(&self, byte_len: usize) -> Self {
        let Self {
            raw,
            elem_dt,
            dt_conflict,
            error,
            options,
        } = self;
        Self {
            raw: raw[..byte_len.min(raw.len())].to_vec(),
            elem_dt: elem_dt.clone(),
            dt_conflict: *dt_conflict,
            error: error.clone(),
            options: *options,
        }
    }

    /// Removes up to `byte_len` leading bytes after a successful write.
    pub(crate) fn drop_front(&mut self, byte_len: usize) {
        self.raw.drain(..byte_len.min(self.raw.len()));
    }

    /// Returns the buffered bytes to
    /// [`BufferedAppender::discard`](crate::BufferedAppender::discard).
    pub(crate) fn into_raw(self) -> Vec<u8> {
        self.raw
    }

    /// Restores the buffer length after an append rejected before writing.
    pub(crate) fn truncate(&mut self, byte_len: usize) {
        self.raw.truncate(byte_len);
    }

    /// Records a typed append's datatype and any conflict with earlier calls.
    pub(crate) fn set_dt(&mut self, dt: Datatype) {
        match &self.elem_dt {
            Some(prev) if *prev != dt => self.dt_conflict = true,
            Some(_) => {}
            None => self.elem_dt = Some(dt),
        }
    }

    /// Returns the buffered raw element bytes for typed append encoding.
    pub(crate) fn raw_mut(&mut self) -> &mut Vec<u8> {
        &mut self.raw
    }

    /// Appends element bytes encoded in the dataset's on-disk datatype.
    ///
    /// The total byte length must be a multiple of the element size. Numeric fields, including
    /// native complex components, must be little-endian, except one-byte integers, whose byte
    /// order is immaterial. Variable-length and reference datatypes are rejected when the
    /// append is prepared.
    pub fn append_raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.raw.extend_from_slice(bytes);
        self
    }

    /// Copies typed elements into the buffer with their datatype.
    ///
    /// Supports the element types of [`H5Element`](crate::H5Element), including fixed byte
    /// arrays and [`FixedAscii`](hdf5_pure_core::FixedAscii) strings. The editor checks compatibility
    /// with the dataset when preparing the append, as described by
    /// [`Dataset::append`](crate::Dataset::append).
    ///
    /// # Panics
    ///
    /// Panics if the new buffer capacity exceeds [`isize::MAX`] bytes.
    pub fn append<T: crate::element::H5Element>(&mut self, data: &[T]) -> &mut Self {
        match <T as StoredElement>::stored_datatype() {
            Ok(datatype) => {
                self.set_dt(datatype);
                <T as StoredElement>::append_encoded(data, self.raw_mut());
            }
            Err(error) => self.set_error(error),
        }
        self
    }
}

impl fmt::Debug for AppendBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppendBuilder")
            .field("byte_len", &self.raw.len())
            .field("datatype", &self.elem_dt)
            .field("error", &self.error)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

/// Defines typed append methods that encode values little-endian.
macro_rules! append_typed {
    ($($method:ident, $ty:ty, $make:path;)*) => {
        impl AppendBuilder {
            $(
                #[doc = concat!(
                    "Appends [`",
                    stringify!($ty),
                    "`] values to the buffer.\n\nEquivalent to [`append::<",
                    stringify!($ty),
                    ">`](Self::append).\n\n# Panics\n\nPanics if the new buffer capacity exceeds [`isize::MAX`] bytes."
                )]
                #[deprecated(note = "use `AppendBuilder::append` instead")]
                pub fn $method(&mut self, data: &[$ty]) -> &mut Self {
                    self.set_dt($make());
                    <$ty>::append_le(data, &mut self.raw);
                    self
                }
            )*
        }
    };
}

append_typed! {
    append_f64, f64, Datatype::f64;
    append_f32, f32, Datatype::f32;
    append_i8, i8, Datatype::i8;
    append_i16, i16, Datatype::i16;
    append_i32, i32, Datatype::i32;
    append_i64, i64, Datatype::i64;
    append_u8, u8, Datatype::u8;
    append_u16, u16, Datatype::u16;
    append_u32, u32, Datatype::u32;
    append_u64, u64, Datatype::u64;
}

impl WriteEngine {
    /// Stages an append to a committed dataset for the next [`commit`](Self::commit).
    ///
    /// The commit checks the dataset's append geometry and storage. A lossy partial trailing
    /// chunk is rejected at staging when its geometry can be read and re-encoding is forbidden.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if a dataset creation is staged at `path` or a live
    /// buffered
    /// appender overlaps it. Returns [`Error::AppendUnsupported`] if a nonempty append would
    /// re-encode a partial trailing chunk through a lossy pipeline without permission.
    pub(crate) fn stage_dataset_append(
        &mut self,
        path: &ObjectPathBuf,
        builder: AppendBuilder,
    ) -> Result<(), Error> {
        self.refuse_if_claimed(path)?;
        if self.staged.dataset_at(path).is_some() {
            return Err(Error::EditUnsupported(
                "a dataset is staged at this path in the same commit, so an append through a \
                 handle onto the object the file holds there could only grow the object being \
                 replaced\n\
                 HINT: append through the handle that staged the creation, or commit first",
            ));
        }
        self.refuse_lossy_partial_tail(path, &builder)?;
        self.staged
            .push(StagedOp::AppendDataset(path.clone(), builder));
        Ok(())
    }

    /// Returns cached append geometry for `target` without mutating engine state, or `None` when
    /// its metadata is not cached.
    pub(crate) fn cached_append_geometry(
        &self,
        target: AppendTarget<'_>,
    ) -> Result<Option<AppendGeometry>, Error> {
        self.check_append_target(target)?;
        let oh_addr = match target {
            AppendTarget::Path(dataset) => match self.resolved.get(dataset) {
                Some(&addr) => addr,
                None => return Ok(None),
            },
            AppendTarget::Header(addr) => addr,
        };
        Ok(self
            .located
            .get(&oh_addr)
            .map(|state| self.build_append_geometry(state)))
    }

    /// Returns the geometry and batch size for an immediate append.
    ///
    /// The same target restrictions apply as in
    /// [`append_inplace_gathered`](Self::append_inplace_gathered).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendInPlaceUnsupported`] for an unsupported file or dataset or a
    /// conflicting staged edit, or [`Error::AppendUnsupported`] when finite-index inspection
    /// rejects the stored reference count or a local metadata overlap. Returns metadata read and
    /// parse errors.
    pub(crate) fn append_geometry(
        &mut self,
        target: AppendTarget<'_>,
    ) -> Result<AppendGeometry, Error> {
        let oh_addr = self.append_prepare(target)?;
        Ok(self.build_append_geometry(&self.located[&oh_addr]))
    }

    /// Builds an [`AppendGeometry`] from `state` and the engine's batch size.
    fn build_append_geometry(&self, state: &LocatedState) -> AppendGeometry {
        let chunk_elems = state.index.chunk_elems();
        AppendGeometry {
            chunk_elems,
            element_size: state.element_size,
            current_dim: state.index.current_dim(),
            maximum: state.index.maximum(),
            lossy_filters: state
                .pipeline
                .as_ref()
                .is_some_and(|p| !super::pipeline_lossless(p))
                && !state.index.flags().partial_edge_chunks_stored_unfiltered(),
            full_batch_elems: self.batch_elems(state.index.chunk_bytes(), chunk_elems),
        }
    }

    /// Applies an immediate append through the matching chunk-index writer.
    ///
    /// Bounded sessions limit the full-chunk portion of each batch with
    /// [`batch_elems`](Self::batch_elems).
    /// The first batch may also fill a partial trailing chunk. Intermediate batch boundaries are
    /// chunk-aligned, and the final batch may end within a chunk. Each batch publishes its extent
    /// after its data and index updates, with barriers governed by [`SyncPolicy`]. Predictable
    /// rejections, including growth beyond a finite maximum, are checked before writing.
    /// SWMR appends require an unfiltered Extensible Array and chunk-aligned input.
    ///
    /// For an empty Extensible Array with an undefined header address, prepares the first batch
    /// before initializing its index. Publishes ownership and EOF for the complete header and
    /// index block before linking the header from the layout message. Empty appends leave that
    /// storage unallocated.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendInPlaceUnsupported`] for conflicting element types, incompatible
    /// bytes, an unsupported target, or conflicting staged edits, or [`Error::AppendUnsupported`]
    /// when finite-index inspection rejects the stored reference count or a local metadata
    /// overlap. Returns [`Error::SwmrAppendUnsupported`] for filtered or unaligned SWMR appends.
    /// Returns metadata, allocation, encoding, and I/O errors.
    /// Returns [`Error::AllocationPublicationUncertain`] if an earlier editing outcome
    /// is uncertain.
    pub(crate) fn append_inplace_gathered(
        &mut self,
        target: AppendTarget<'_>,
        b: &AppendBuilder,
    ) -> Result<(), Error> {
        self.context.allocations.available()?;
        if b.dt_conflict() {
            return Err(Error::AppendInPlaceUnsupported(
                "one append mixes element types\n\
                 HINT: use one element type per append",
            ));
        }
        self.append_inplace_bytes(target, b.options(), b.elem_dt(), b.raw())
    }

    /// Writes append batches from `raw` without accumulating an [`AppendBuilder`].
    ///
    /// The writer checks `datatype` against the stored datatype when provided. Raw input
    /// without a datatype must satisfy [`datatype_is_raw_appendable`]. Batching, publication,
    /// and empty-index initialization follow
    /// [`append_inplace_gathered`](Self::append_inplace_gathered).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendInPlaceUnsupported`] for incompatible input, an unsupported
    /// target, or conflicting staged edits, or [`Error::AppendUnsupported`] when finite-index
    /// inspection rejects the stored reference count or a local metadata overlap. Returns
    /// [`Error::SwmrAppendUnsupported`] for filtered or unaligned SWMR appends, or
    /// [`Error::AllocationPublicationUncertain`] if an earlier editing outcome is uncertain.
    /// Propagates metadata, allocation, encoding, and I/O errors.
    pub(crate) fn append_inplace_bytes(
        &mut self,
        target: AppendTarget<'_>,
        options: AppendOptions,
        datatype: Option<&Datatype>,
        raw: &[u8],
    ) -> Result<(), Error> {
        self.context.allocations.available()?;
        let oh_addr = self.append_prepare(target)?;
        let new_elems = validate_append(&self.located[&oh_addr], datatype, raw)?;
        if new_elems == 0 {
            return Ok(());
        }
        let new_dimension = self.located[&oh_addr]
            .index
            .current_dim()
            .checked_add(new_elems)
            .ok_or(Error::AppendInPlaceUnsupported(
                "append would overflow the dataset dimension",
            ))?;
        hdf5_pure_format::__private::write_length_at(
            &mut [0; 8],
            0,
            new_dimension,
            self.context.widths().lengths,
        )?;
        if let Some(maximum) = self.located[&oh_addr].index.maximum().size()
            && new_dimension > maximum
        {
            return Err(Error::AppendInPlaceUnsupported(
                "append exceeds the dataset's maximum first dimension",
            ));
        }
        if self.swmr_mode
            && matches!(
                self.located[&oh_addr].index,
                AppendIndex::Fixed(_) | AppendIndex::Single(_)
            )
        {
            return Err(Error::SwmrAppendUnsupported(
                "SWMR append requires an Extensible Array index",
            ));
        }
        // SWMR appends leave visible chunks unchanged.
        if self.swmr_mode {
            let st = &self.located[&oh_addr];
            if st.pipeline.is_some() {
                return Err(Error::SwmrAppendUnsupported(
                    "filtered datasets are not supported for SWMR append",
                ));
            }
            let chunk_elems = st.index.chunk_elems();
            if !st.index.current_dim().is_multiple_of(chunk_elems)
                || !new_elems.is_multiple_of(chunk_elems)
            {
                return Err(Error::SwmrAppendUnsupported(
                    "SWMR append must be chunk-aligned: the current length and the appended \
                     length must both be whole multiples of the chunk length",
                ));
            }
        }

        let (chunk_elems, elem_bytes, full_batch_elems) = {
            let st = &self.located[&oh_addr];
            (
                st.index.chunk_elems(),
                st.element_size.get() as u64,
                self.batch_elems(st.index.chunk_bytes(), st.index.chunk_elems()),
            )
        };
        let grow_visible_tail = !self.swmr_mode;

        let mut done = 0u64;
        while done < new_elems {
            // Add the leading partial chunk's capacity to the full-chunk budget.
            let current_dim = self.located[&oh_addr].index.current_dim();
            let to_boundary = (chunk_elems - current_dim % chunk_elems) % chunk_elems;
            let take = (new_elems - done).min(to_boundary.saturating_add(full_batch_elems));
            let batch =
                &raw[(done * elem_bytes).to_usize()?..((done + take) * elem_bytes).to_usize()?];

            let plan_result = {
                let store = EditStore { engine: self };
                let st = &store.engine.located[&oh_addr];
                match &st.index {
                    AppendIndex::Allocated(index) => chunk_index_inplace::plan_ea_append(
                        &store,
                        index,
                        &st.datatype,
                        &st.spatial,
                        st.pipeline.as_ref(),
                        grow_visible_tail,
                        options.lossy_tail_reencoding(),
                        batch,
                        take,
                        st.fill.pattern(st.element_size),
                    )
                    .map(|plan| ImmediatePreparation::Publish(ImmediatePlan::Extensible(plan))),
                    AppendIndex::Unallocated(index) => chunk_index_inplace::plan_initial_ea_append(
                        index,
                        store.widths(),
                        &st.datatype,
                        &st.spatial,
                        st.pipeline.as_ref(),
                        batch,
                        take,
                        st.fill.pattern(st.element_size),
                    )
                    .map(
                        |(plan, initialization)| ImmediatePreparation::InitializeExtensible {
                            plan,
                            initialization,
                        },
                    ),
                    AppendIndex::Fixed(index) => index
                        .plan(
                            &store,
                            &st.datatype,
                            &st.spatial,
                            st.pipeline.as_ref(),
                            options.lossy_tail_reencoding(),
                            batch,
                            NonZeroU64::new(take).ok_or_else(|| {
                                FormatError::Internal("append batch is empty".into())
                            })?,
                            st.fill.pattern(st.element_size),
                        )
                        .map(|plan| ImmediatePreparation::Publish(ImmediatePlan::Fixed(plan))),
                    AppendIndex::Single(index) => index
                        .plan(
                            &store,
                            &st.datatype,
                            &st.spatial,
                            st.pipeline.as_ref(),
                            options.lossy_tail_reencoding(),
                            batch,
                            NonZeroU64::new(take).ok_or_else(|| {
                                FormatError::Internal("append batch is empty".into())
                            })?,
                            st.fill.pattern(st.element_size),
                        )
                        .map(|plan| ImmediatePreparation::Publish(ImmediatePlan::Single(plan))),
                }
            };
            let preparation = plan_result.map_err(as_inplace_error)?;
            self.synchronize_aggregates()?;
            let mut state = self.located.remove(&oh_addr).ok_or_else(|| {
                FormatError::Internal("prepared append dataset is absent from the session".into())
            })?;
            let result = (|| {
                let plan = match preparation {
                    ImmediatePreparation::Publish(plan) => plan,
                    ImmediatePreparation::InitializeExtensible {
                        plan,
                        initialization,
                    } => {
                        let AppendIndex::Unallocated(index) = &state.index else {
                            return Err(FormatError::Internal(
                                "initialization requires an unallocated index".into(),
                            )
                            .into());
                        };
                        state.index = AppendIndex::Allocated(self.initialize_append_index(
                            oh_addr,
                            index,
                            &initialization,
                        )?);
                        ImmediatePlan::Extensible(plan)
                    }
                };
                let mut store = EditStore { engine: self };
                match plan {
                    ImmediatePlan::Fixed(plan) => {
                        let AppendIndex::Fixed(index) = &mut state.index else {
                            return Err(FormatError::Internal(
                                "fixed-array plan has a different index kind".into(),
                            )
                            .into());
                        };
                        index.apply(&mut store, plan)
                    }
                    ImmediatePlan::Single(plan) => {
                        let AppendIndex::Single(index) = &mut state.index else {
                            return Err(FormatError::Internal(
                                "single-chunk append has a different index".into(),
                            )
                            .into());
                        };
                        index.apply(&mut store, plan)
                    }
                    ImmediatePlan::Extensible(plan) => chunk_index_inplace::apply_ea_append(
                        &mut store,
                        state.index.allocated_mut().map_err(as_inplace_error)?,
                        plan,
                    ),
                }
            })();
            if result.is_ok() {
                self.located.insert(oh_addr, state);
            } else if self.context.allocations.available().is_err()
                && let Some(aggregation) = &mut self.aggregation
            {
                aggregation.publication_confirmed = false;
            }
            result.map_err(as_inplace_error)?;
            self.maybe_sync_deferred_frees()?;
            done += take;
        }
        Ok(())
    }

    /// Publishes a complete empty index before adopting its allocated append state.
    ///
    /// Confirms ownership and EOF before updating the layout address and object-header checksum,
    /// then synchronizes that reference before reading the allocated index. A failed read after
    /// publication makes the session's allocation state uncertain.
    ///
    /// # Errors
    ///
    /// Propagates allocation, encoding, publication, synchronization, and metadata read errors.
    fn initialize_append_index(
        &mut self,
        oh_addr: ObjectId,
        index: &chunk_index_inplace::UnallocatedIndex,
        initialization: &ExtensibleArrayInitialization,
    ) -> Result<Located, Error> {
        chunk_index_inplace::initialize_ea_index(&mut self.store(), oh_addr, index, initialization)
    }

    /// Rejects `range` if it overlaps the superblock, superblock extension, persisted free-space
    /// manager blocks, session free space, or unused classic aggregates.
    fn require_disjoint_storage(&self, range: FileRange) -> Result<(), Error> {
        self.require_unreserved_storage(range)?;
        let stored_start = self.context.address_map().to_stored(range.start())?;
        if let Some(conflict) = Extent::new(stored_start, ByteLength::new(range.length()))
            .and_then(|extent| self.space.overlapping_tracked_or_deferred(extent))
        {
            return Err(self.storage_overlap_error(range, conflict)?);
        }
        Ok(())
    }

    /// Rejects `allocations` if one of them overlaps reserved storage or free space.
    pub(in crate::edit) fn require_disjoint_allocations(
        &self,
        allocations: impl IntoIterator<Item = FileRange>,
    ) -> Result<(), Error> {
        let addresses = self.context.address_map();
        let mut extents = Vec::new();
        for range in allocations {
            self.require_unreserved_storage(range)?;
            extents.extend(Extent::new(
                addresses.to_stored(range.start())?,
                ByteLength::new(range.length()),
            ));
        }
        if let Some((extent, conflict)) = self.space.find_overlapping_tracked_or_deferred(extents) {
            let range = FileRange::new(addresses.to_physical(extent.start())?, extent.len().get())?;
            return Err(self.storage_overlap_error(range, conflict)?);
        }
        Ok(())
    }

    /// Rejects `range` over the superblock, its extension, manager blocks, or unused aggregates.
    fn require_unreserved_storage(&self, range: FileRange) -> Result<(), Error> {
        let logical_size = self.context.superblock().eof_address().get();
        let superblock_len = format::superblock_encoded_len(
            self.context.superblock().version(),
            self.context.widths(),
        )
        .to_u64();
        let superblock_end = self
            .context
            .signature()
            .get()
            .checked_add(superblock_len)
            .ok_or(FormatError::OffsetOverflow {
                offset: self.context.signature().get(),
                length: superblock_len,
            })?;
        let superblock_range = FileRange::new(PhysicalAddress::ZERO, superblock_end)?;
        if range.overlaps(superblock_range) {
            return Err(Error::InvalidSpaceOwnershipExtent {
                address: range.start().get(),
                length: range.length(),
                previous_end: superblock_range.end().get(),
                logical_size,
            });
        }
        if let Some(conflict) = self
            .extension_chunks
            .iter()
            .copied()
            .find(|chunk| chunk.overlaps(range))
        {
            return Err(Error::InvalidSpaceOwnershipExtent {
                address: range.start().get(),
                length: range.length(),
                previous_end: conflict.end().get(),
                logical_size,
            });
        }
        let stored_start = self.context.address_map().to_stored(range.start())?;
        let Some(extent) = Extent::new(stored_start, ByteLength::new(range.length())) else {
            return Ok(());
        };
        if let Some(persist) = &self.persist
            && let Some(conflict) = persist
                .old_blocks
                .iter()
                .copied()
                .find(|block| block.overlaps(extent))
        {
            return Err(self.storage_overlap_error(range, conflict)?);
        }
        if let Some(aggregation) = &self.aggregation
            && let Some(conflict) = aggregation.unused().find(|unused| unused.overlaps(extent))
        {
            return Err(self.storage_overlap_error(range, conflict)?);
        }
        Ok(())
    }

    fn storage_overlap_error(
        &self,
        range: FileRange,
        conflict: Extent,
    ) -> Result<Error, FormatError> {
        Ok(Error::InvalidSpaceOwnershipExtent {
            address: range.start().get(),
            length: range.length(),
            previous_end: self
                .context
                .address_map()
                .to_physical(conflict.end())?
                .get(),
            logical_size: self.context.superblock().eof_address().get(),
        })
    }

    /// Checks whether an in-place append to `target` is allowed in the current session.
    fn check_append_target(&self, target: AppendTarget<'_>) -> Result<(), Error> {
        if !self.context.superblock().base_address().is_zero() {
            return Err(Error::AppendInPlaceUnsupported(
                "in-place append does not support a file with a userblock (non-zero base \
                 address)\n\
                 HINT: use append_staged",
            ));
        }
        // Non-persistent PAGE editing supports staged allocation in fresh typed pages.
        if self.space.is_paged() && self.persist.is_none() {
            return Err(Error::AppendInPlaceUnsupported(
                "in-place append is not supported on a paged file without persisted free space\n\
                 HINT: use append_staged, or create the file with persisted free space",
            ));
        }

        match target {
            AppendTarget::Path(dataset) => {
                if self.append_conflicts_with_pending(dataset) {
                    return Err(Error::AppendInPlaceUnsupported(
                        "the dataset or an ancestor has a staged edit pending in this session\n\
                         HINT: commit the staged edits first, or use append_staged",
                    ));
                }
            }
            AppendTarget::Header(_) if self.has_staged_edits() || self.committed => {
                return Err(Error::AppendInPlaceUnsupported(
                    "this append target was reached by object reference, so it names a dataset \
                     by object-header address, and this session has staged or committed edits \
                     that can move that header\n\
                     HINT: re-open the dataset by path to append to it",
                ));
            }
            AppendTarget::Header(_) => {}
        }
        Ok(())
    }

    /// Resolves an eligible append target and caches its metadata.
    ///
    /// The cache key is the object-header address, shared by every hard link to the dataset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendInPlaceUnsupported`] for a userblock, non-persistent PAGE storage,
    /// conflicting staged edits, or an unsupported dataset, or [`Error::AppendUnsupported`] when
    /// finite-index inspection rejects the stored reference count or a local metadata overlap.
    /// Returns metadata read and parse errors.
    pub(super) fn append_prepare(&mut self, target: AppendTarget<'_>) -> Result<ObjectId, Error> {
        self.check_append_target(target)?;

        let oh_addr = match target {
            AppendTarget::Path(dataset) => match self.resolved.get(dataset) {
                Some(&addr) => addr,
                None => {
                    let addr = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
                        self.opened_source().physical_view(),
                        AccessMode::ReadWrite,
                        self.context.superblock(),
                        &dataset.as_path(),
                    )?;
                    let addr = ObjectId::new(PhysicalAddress::new(addr));
                    self.resolved.insert(dataset.clone(), addr);
                    addr
                }
            },
            AppendTarget::Header(addr) => addr,
        };

        if !self.located.contains_key(&oh_addr) {
            let store = self.store();
            let state = locate_dataset_state(&store, oh_addr)?;
            self.located.insert(oh_addr, Box::new(state));
        }
        Ok(oh_addr)
    }

    /// Rejects an append that would re-encode a lossy partial tail without permission.
    ///
    /// Empty appends and explicit permission to re-encode the tail are accepted. If the
    /// committed geometry cannot be read, its validation is deferred to append preparation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] if a nonempty append would grow a rank-one
    /// dataset's filtered lossy partial tail without permission.
    pub(super) fn refuse_lossy_partial_tail(
        &self,
        path: &ObjectPathBuf,
        builder: &AppendBuilder,
    ) -> Result<(), Error> {
        if builder.raw().is_empty()
            || builder.options().lossy_tail_reencoding() == LossyTailReencoding::Allow
        {
            return Ok(());
        }
        if self.appends_onto_a_lossy_partial_tail(path) {
            return Err(Error::AppendUnsupported(LOSSY_TAIL_REFUSAL));
        }
        Ok(())
    }

    /// Returns whether readable rank-one geometry requires a lossy trailing-chunk rewrite.
    ///
    /// Returns `false` if any required metadata cannot be resolved or parsed.
    pub(super) fn appends_onto_a_lossy_partial_tail(&self, path: &ObjectPathBuf) -> bool {
        let Ok(addr) = hdf5_pure_metadata::__private::group::v2::resolve_path_any(
            self.opened_source().physical_view(),
            AccessMode::ReadWrite,
            self.context.superblock(),
            &path.as_path(),
        ) else {
            return false;
        };
        let Ok(chunks) = object_header::read_header_chunks(
            &self.image(),
            PhysicalAddress::new(addr),
            self.context.address_map(),
            self.context.widths(),
        ) else {
            return false;
        };
        let Ok(region) = chunks.to_region(self.context.widths()) else {
            return false;
        };
        let mut datatype: Option<(usize, usize)> = None;
        let mut dataspace: Option<(usize, usize)> = None;
        let mut layout: Option<(usize, usize)> = None;
        let mut filter: Option<(usize, usize)> = None;
        let mut p = 0;
        while let Ok(Some(record)) = region.next_record(p) {
            let body = record.body_range();
            match record.msg_type() {
                MessageType::DATATYPE => datatype = Some((body.start, body.end)),
                MessageType::DATASPACE => dataspace = Some((body.start, body.end)),
                MessageType::DATA_LAYOUT => layout = Some((body.start, body.end)),
                MessageType::FILTER_PIPELINE => filter = Some((body.start, body.end)),
                _ => {}
            }
            p = record.range().end;
        }
        let (Some((fb, fe)), Some((dt_b, dt_e)), Some((ds_b, ds_e)), Some((lb, le))) =
            (filter, datatype, dataspace, layout)
        else {
            return false;
        };
        let Ok(pipeline) =
            FilterPipeline::decode_prefix(&region[fb..fe], ()).map(Parsed::into_value)
        else {
            return false;
        };
        if super::pipeline_lossless(&pipeline) {
            return false;
        }
        let Ok(disk_dt) = read::Datatype::from_record(&region[dt_b..dt_e]) else {
            return false;
        };
        let disk_dt = disk_dt.into_datatype();
        let Ok(disk_ds) =
            Dataspace::from_record(&region[ds_b..ds_e], self.context.widths().lengths)
        else {
            return false;
        };
        let Ok(parsed) = DataLayout::decode_prefix(&region[lb..le], self.context.widths()) else {
            return false;
        };
        let dl = parsed.into_value().into_layout();
        if let DataLayout::Chunked { flags, .. } = &dl
            && flags.partial_edge_chunks_stored_unfiltered()
        {
            return false;
        }
        if disk_ds.dimensions().len() != 1 {
            return false;
        }
        let Ok(geometry) = ChunkedGeometry::with_offset_width(
            self.context.widths().offsets,
            &disk_dt,
            &disk_ds,
            &dl,
        ) else {
            return false;
        };
        match (geometry.spatial.first(), disk_ds.dimensions().first()) {
            (Some(&chunk_elems), Some(&dim0)) => dim0 % chunk_elems != 0,
            _ => false,
        }
    }

    /// Returns the whole-chunk element limit for an append batch.
    ///
    /// Bounded sessions allow up to [`APPEND_BATCH_BYTES`] of full-chunk data, with at least one
    /// chunk. The first batch may also include elements added to an existing partial chunk.
    /// Sessions without batching return [`u64::MAX`].
    pub(super) fn batch_elems(&self, chunk_bytes: usize, chunk_elems: u64) -> u64 {
        if !self.batched_appends {
            return u64::MAX;
        }
        (APPEND_BATCH_BYTES / (chunk_bytes as u64)).max(1) * chunk_elems
    }

    /// Borrows the session's image and allocation state for the shared append writer.
    pub(super) fn store(&mut self) -> EditStore<'_> {
        EditStore { engine: self }
    }
}

/// Identifies an immediate append target by path or object-header address.
///
/// Path targets allow conflict checks against individual staged edits. Address targets require
/// a session without staged or committed edits that could relocate the header.
#[derive(Clone, Copy)]
pub(crate) enum AppendTarget<'a> {
    Path(&'a ObjectPathBuf),
    Header(ObjectId),
}

/// Describes chunk-aligned batching without materializing append bytes.
#[derive(Debug)]
pub(crate) struct AppendGeometry {
    /// Elements per chunk along the first dimension.
    pub(crate) chunk_elems: u64,
    /// Bytes per on-disk element.
    pub(crate) element_size: NonZeroUsize,
    /// Current length along the first dimension.
    pub(crate) current_dim: u64,
    /// Finite or unlimited first-dimension bound for whole-call preflight.
    pub(crate) maximum: MaxExtent,
    /// Whether growing a partial trailing chunk would re-encode lossy data.
    pub(crate) lossy_filters: bool,
    /// Whole-chunk element limit, or [`u64::MAX`] when batching is disabled.
    pub(crate) full_batch_elems: u64,
}

/// Caches dataset metadata maintained across immediate appends.
pub(crate) struct LocatedState {
    /// Checked geometry for an Extensible Array, Fixed Array, or Single Chunk index.
    pub(crate) index: AppendIndex,
    /// The datatype used for append compatibility and filter context.
    pub(crate) datatype: Datatype,
    /// The rank-one spatial chunk dimensions.
    pub(crate) spatial: Vec<u64>,
    /// Bytes per element (datatype size), proven non-zero.
    pub(crate) element_size: NonZeroUsize,
    /// The filter pipeline, restricted to filters the writer can re-encode.
    pub(crate) pipeline: Option<FilterPipeline>,
    /// Padding for elements beyond the published extent.
    pub(crate) fill: PaddingFill,
}

/// Prepared append content, with deferred empty-array initialization where required.
enum ImmediatePreparation {
    InitializeExtensible {
        plan: chunk_index_inplace::AppendPlan,
        initialization: ExtensibleArrayInitialization,
    },
    Publish(ImmediatePlan),
}

/// Index-specific content ready for ordered publication.
enum ImmediatePlan {
    Extensible(chunk_index_inplace::AppendPlan),
    Fixed(chunk_index_inplace::FixedAppend),
    Single(chunk_index_inplace::SingleAppend),
}

/// Adapts session allocation and I/O to the shared immediate-append writers.
///
/// In persistent sessions, the editor publishes exact ownership through replacement free-space
/// managers. Without persistence, the editor tries reusable space before classic aggregates, with
/// raw aggregates for payloads and metadata aggregates for index blocks. In paged files, the editor
/// reserves complete metadata blocks for index initialization and growth, and raw pages for chunk
/// payloads.
pub(super) struct EditStore<'a> {
    engine: &'a mut WriteEngine,
}

impl EditStore<'_> {
    /// Reserves and writes the complete PAGE header and index block of an empty array.
    ///
    /// Uses the retained creation geometry and records both physical ranges as provisional
    /// allocations after complete emission. The caller publishes ownership before writing a
    /// reference to the header. On a reservation, emission, or provisioning error, restores the
    /// pending persistent allocator batch through [`WriteEngine::restore_append_allocation`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if publication is uncertain. Returns
    /// preparation, reservation, encoding, address-conversion, I/O, and allocator-restoration
    /// errors. Returns [`FormatError::Internal`] if the plan has an unexpected block count or
    /// incomplete emission.
    fn allocate_paged_initialization(
        &mut self,
        initialization: &ExtensibleArrayInitialization,
    ) -> Result<[ProvisionalAllocation; 2], Error> {
        self.engine.context.allocations.available()?;
        self.engine.prepare_append_allocation()?;
        let result = (|| {
            let array = ArrayIndexPlanRef::Extensible(initialization.plan());
            let requests = array.requests()?;
            let mut reservations = self.engine.plan_immediate_blocks(&requests)?;
            let [header, index] = reservations.reservations() else {
                return Err(FormatError::Internal(
                    "empty extensible array requires two complete blocks".into(),
                )
                .into());
            };
            let ranges = [header.range(), index.range()];
            array.write(&IndexSlots::dense(&[]), &mut reservations)?;
            reservations.finish()?;
            Ok([
                self.engine.context.allocations.provision(ranges[0])?,
                self.engine.context.allocations.provision(ranges[1])?,
            ])
        })();
        if result.is_err() {
            self.engine.restore_append_allocation()?;
        }
        result
    }

    /// Reserves PAGE metadata blocks separately and streams an empty data block into its range.
    ///
    /// Retains a source header when present. Provisions each complete emitted block only after
    /// the reservation plan finishes, restoring the persistent batch on failure.
    ///
    /// # Errors
    ///
    /// Propagates preparation, placement, emission, provisioning, and allocator-restoration errors.
    fn allocate_paged_fixed_initialization(
        &mut self,
        plan: &FixedArrayPlan,
        header: Option<FixedArrayHeader>,
    ) -> Result<FixedInitialization, Error> {
        self.engine.context.allocations.available()?;
        self.engine.prepare_append_allocation()?;
        let result = (|| {
            let requests = ArrayIndexPlanRef::Fixed(plan).requests()?;
            let requests = requests
                .get(usize::from(header.is_some())..)
                .ok_or(FormatError::InvalidFixedArrayGeometry)?;
            let mut reservations = self.engine.plan_immediate_blocks(requests)?;
            let addresses = reservations.address_map();
            let (header_range, block_range) = match reservations.reservations() {
                [block] if header.is_some() => (None, block.range()),
                [planned_header, block] if header.is_none() => {
                    (Some(planned_header.range()), block.range())
                }
                _ => {
                    return Err(FormatError::Internal(
                        "fixed-array initialization reservations differ from its blocks".into(),
                    )
                    .into());
                }
            };
            let placement = match header {
                Some(header) => {
                    header.initialization_at(addresses.to_stored(block_range.start())?)?
                }
                None => plan.place(
                    addresses.to_stored(
                        header_range
                            .ok_or(FormatError::InvalidFixedArrayGeometry)?
                            .start(),
                    )?,
                    addresses.to_stored(block_range.start())?,
                )?,
            };
            if header_range.is_some() {
                reservations.write_next(&placement.serialize_header()?)?;
            }
            reservations.write_next_with(|writer| {
                placement.emit_empty_data_block(|bytes| writer.write(bytes))
            })?;
            reservations.finish()?;
            let header = header_range
                .map(|range| self.engine.context.allocations.provision(range))
                .transpose()?;
            let block = self.engine.context.allocations.provision(block_range)?;
            FixedInitialization::from_blocks(addresses, placement, header, block)
        })();
        if result.is_err() {
            self.engine.restore_append_allocation()?;
        }
        result
    }

    /// Prepares bytes at their allocation address before padding and appending in raw PAGE space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if address conversion, PAGE geometry, or padding size is invalid.
    /// Returns the image error if appending the padding or bytes fails. Propagates preparation
    /// errors.
    fn append_into_raw_page<B: AsRef<[u8]>>(
        &mut self,
        length: u64,
        prepare: impl FnOnce(PhysicalAddress) -> Result<B, Error>,
    ) -> Result<u64, Error> {
        let eoa = self
            .engine
            .context
            .address_map()
            .to_stored(PhysicalAddress::new(self.engine.image.len()))?;
        let transition = self.engine.space.plan_transition(eoa, PageType::Raw)?;
        let padding = match transition {
            Some(PageTransition::Pad { extent, .. }) => extent.len(),
            _ => ByteLength::new(0),
        };
        let address = PhysicalAddress::new(self.engine.image.len()).checked_add(padding.get())?;
        let bytes = Self::prepare_allocation_bytes(length, address, prepare)?;
        if let Some(transition) = transition {
            if let PageTransition::Pad { extent, .. } = transition {
                self.engine.pad_page_extent(extent)?;
            }
            self.engine
                .space
                .record_transition(PageType::Raw, transition);
        }
        self.engine.image.append(bytes.as_ref())
    }

    /// Prepares and places bytes in reusable space, a classic aggregate, or at end-of-file.
    ///
    /// In paged files, reserves nonempty metadata as complete blocks in metadata pages and chunk
    /// payloads in raw pages. Uses [`append_into_raw_page`](Self::append_into_raw_page) for an
    /// empty
    /// allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if a nonempty allocation follows uncertain
    /// publication. Returns the placement, preparation, address-conversion, or I/O error.
    fn allocate_bytes<B: AsRef<[u8]>>(
        &mut self,
        length: u64,
        class: AllocationClass,
        prepare: impl FnOnce(PhysicalAddress) -> Result<B, Error>,
    ) -> Result<u64, Error> {
        let Some(size) = NonZeroByteLength::new(length) else {
            return self.append_into_raw_page(length, prepare);
        };
        let request = match class {
            AllocationClass::Metadata => ReservationRequest::new(size, class).for_block(),
            AllocationClass::Raw => ReservationRequest::new(size, class),
        };
        let mut plan = self.engine.plan_immediate_reservation(request)?;
        let address = plan.reservations()[0].range().start();
        let bytes = Self::prepare_allocation_bytes(length, address, prepare)?;
        plan.write_next(bytes.as_ref()).map(PhysicalAddress::get)
    }

    /// Prepares bytes for the chosen physical address and checks their complete allocation length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if the prepared length differs from `length`.
    /// Propagates preparation errors.
    fn prepare_allocation_bytes<B: AsRef<[u8]>>(
        length: u64,
        address: PhysicalAddress,
        prepare: impl FnOnce(PhysicalAddress) -> Result<B, Error>,
    ) -> Result<B, Error> {
        let bytes = prepare(address)?;
        if bytes.as_ref().len() as u64 != length {
            return Err(FormatError::Internal(
                "prepared allocation length differs from its reservation".into(),
            )
            .into());
        }
        Ok(bytes)
    }

    /// Writes address-dependent content and records its complete provisional allocation.
    ///
    /// Checks the image length before accepting ownership. In persistent sessions, restores the
    /// allocator snapshot after a known unpublished failure.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationPublicationUncertain`] if ownership is uncertain, or
    /// [`FormatError::TruncatedFile`] if the complete allocation extends past the image.
    /// Propagates preparation, placement, I/O, and allocator restoration errors.
    fn allocate_prepared<B: AsRef<[u8]>>(
        &mut self,
        length: u64,
        class: AllocationClass,
        prepare: impl FnOnce(PhysicalAddress) -> Result<B, Error>,
    ) -> Result<ProvisionalAllocation, Error> {
        self.engine.context.allocations.available()?;
        self.engine.prepare_append_allocation()?;
        let result = self
            .allocate_bytes(length, class, prepare)
            .and_then(|address| {
                let range = FileRange::new(PhysicalAddress::new(address), length)?;
                self.engine.context.require_range(range)?;
                let allocation = self.engine.context.allocations.provision(range)?;
                if allocation.range().end().get() > self.engine.image.len() {
                    return Err(FormatError::TruncatedFile {
                        expected_eof: allocation.range().end().get(),
                        actual_len: self.engine.image.len(),
                    }
                    .into());
                }
                Ok(allocation)
            });
        if result.is_err() {
            self.engine.restore_append_allocation()?;
        }
        result
    }
}

impl ReadAt<PhysicalAddress> for EditStore<'_> {
    fn len(&self) -> u64 {
        SourceReader::new(self.engine.image()).len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        SourceReader::new(self.engine.image()).read_into(address, buf)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        SourceReader::new(self.engine.image()).read_metadata_bytes(address, len)
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.engine.image.read_metadata(address.get(), len)
    }

    fn metadata_origin(&self) -> Result<PhysicalAddress, FormatError> {
        SourceReader::new(self.engine.image()).metadata_origin()
    }
}

impl Store for EditStore<'_> {
    fn widths(&self) -> FormatWidths {
        self.engine.context.widths()
    }

    fn address_map(&self) -> AddressMap {
        self.engine.context.address_map()
    }

    fn logical_end(&self) -> u64 {
        self.engine.context.superblock().eof_address().get()
    }

    fn require_disjoint_storage(&self, range: FileRange) -> Result<(), Error> {
        self.engine.require_disjoint_storage(range)
    }

    fn retire(&mut self, retirement: RetiredChunk) {
        let (extent, class) = retirement.into_extent();
        if self.engine.sync_policy == SyncPolicy::OnClose {
            self.engine.space.defer_freed(extent, class);
            return;
        }
        #[expect(
            clippy::expect_used,
            reason = "opening checks the base against the image length, and no truncation cuts below it"
        )]
        let eoa = self
            .engine
            .context
            .address_map()
            .to_stored(PhysicalAddress::new(self.engine.image.len()))
            .expect("the image includes its base address");
        self.engine.space.record_freed(eoa, extent, class);
        if self.engine.persist.is_some() {
            self.engine.fsm_dirty = true;
        }
    }

    fn allocation_publication(&self) -> &AllocationPublication {
        &self.engine.context.allocations
    }

    fn allocate_fixed_initialization(
        &mut self,
        plan: &FixedArrayPlan,
        header: Option<FixedArrayHeader>,
    ) -> Result<FixedInitialization, Error> {
        if self.engine.space.is_paged() {
            self.allocate_paged_fixed_initialization(plan, header)
        } else {
            FixedInitialization::allocate(self, plan, header)
        }
    }

    fn allocate_ea_initialization(
        &mut self,
        initialization: &ExtensibleArrayInitialization,
    ) -> Result<(ProvisionalAllocation, Option<ProvisionalAllocation>), Error> {
        if self.engine.space.is_paged() {
            let [header, index] = self.allocate_paged_initialization(initialization)?;
            Ok((header, Some(index)))
        } else {
            let addresses = self.address_map();
            self.allocate_encoded(
                initialization.allocation_len(),
                AllocationClass::Metadata,
                |address| {
                    initialization
                        .encode_at(addresses.to_stored(address)?)
                        .map_err(Error::Format)
                },
            )
            .map(|allocation| (allocation, None))
        }
    }

    fn allocate(
        &mut self,
        bytes: &[u8],
        class: AllocationClass,
    ) -> Result<ProvisionalAllocation, Error> {
        self.allocate_prepared(bytes.len() as u64, class, |_| Ok(bytes))
    }

    fn allocate_encoded<B: AsRef<[u8]>>(
        &mut self,
        length: u64,
        class: AllocationClass,
        prepare: impl FnOnce(PhysicalAddress) -> Result<B, Error>,
    ) -> Result<ProvisionalAllocation, Error> {
        let Some(length) = NonZeroByteLength::new(length) else {
            return EditStore::allocate_prepared(self, 0, class, prepare);
        };
        self.allocate_emitted(length, class, |address, emit| {
            let bytes = Self::prepare_allocation_bytes(length.get(), address, prepare)?;
            emit(bytes.as_ref())
        })
    }

    fn allocate_emitted(
        &mut self,
        length: NonZeroByteLength,
        class: AllocationClass,
        emit: impl FnOnce(
            PhysicalAddress,
            &mut dyn FnMut(&[u8]) -> Result<(), Error>,
        ) -> Result<(), Error>,
    ) -> Result<ProvisionalAllocation, Error> {
        self.engine.context.allocations.available()?;
        self.engine.prepare_append_allocation()?;
        let result = (|| {
            let request = match class {
                AllocationClass::Metadata => ReservationRequest::new(length, class).for_block(),
                AllocationClass::Raw => ReservationRequest::new(length, class),
            };
            let mut plan = self.engine.plan_immediate_reservation(request)?;
            let address = plan.reservations()[0].range().start();
            let address =
                plan.write_next_with(|writer| emit(address, &mut |bytes| writer.write(bytes)))?;
            plan.finish()?;
            let range = FileRange::new(address, length.get())?;
            self.engine.context.allocations.provision(range)
        })();
        if result.is_err() {
            self.engine.restore_append_allocation()?;
        }
        result
    }

    fn make_allocation_uncertain(&mut self) {
        self.engine.make_allocation_uncertain();
    }

    fn publish_allocations(&mut self) -> Result<ConfirmedPublication, Error> {
        self.engine.publish_append_allocations()
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.engine.context.allocations.before_reference()?;
        self.engine.object_changes += 1;
        let result = self.engine.image.write_at(offset, bytes);
        if result.is_err() {
            self.engine.make_allocation_uncertain();
        }
        result
    }

    fn sync(&mut self) -> Result<(), Error> {
        self.engine.context.allocations.before_reference()?;
        let result = match self.engine.sync_policy {
            SyncPolicy::Always => self.engine.image.sync_data(),
            SyncPolicy::OnClose => self.engine.image.flush(),
        };
        if result.is_err() {
            self.engine.make_allocation_uncertain();
        }
        result
    }
}

/// Converts a shared append rejection to the immediate-append error variant.
///
/// I/O and format errors are returned unchanged.
pub(crate) fn as_inplace_error(e: Error) -> Error {
    if let Error::AppendUnsupported(m) = e {
        Error::AppendInPlaceUnsupported(m)
    } else {
        e
    }
}

/// Returns the element count of bytes compatible with a located dataset.
///
/// Typed appends require compatible datatypes under [`datatypes_match`]. Raw appends require
/// a datatype accepted by [`datatype_is_raw_appendable`].
///
/// # Errors
///
/// Returns [`Error::AppendInPlaceUnsupported`] for an incomplete element, a datatype mismatch,
/// or an unsupported raw datatype.
fn validate_append(
    st: &LocatedState,
    datatype: Option<&Datatype>,
    raw: &[u8],
) -> Result<u64, Error> {
    if raw.len() % st.element_size != 0 {
        return Err(Error::AppendInPlaceUnsupported(
            "appended byte length is not a whole number of elements",
        ));
    }
    match datatype {
        Some(expected) if !datatypes_match(&st.datatype, expected) => {
            return Err(Error::AppendInPlaceUnsupported(
                "append datatype does not match the on-disk dataset (wrong element \
                 type or byte order)",
            ));
        }
        Some(_) => {}
        None => {
            if !datatype_is_raw_appendable(&st.datatype) {
                return Err(Error::AppendInPlaceUnsupported(
                    "a raw append to this dataset's datatype (non-little-endian, variable-length, \
                     or reference) could misencode the bytes\n\
                     HINT: use a typed append",
                ));
            }
        }
    }
    Ok((raw.len() / st.element_size) as u64)
}

/// Compares append datatypes, ignoring byte order for one-byte fixed-point leaves in arrays.
///
/// All other fields must match. Datatypes outside the array class are compared for equality.
pub(super) fn datatypes_match(stored: &Datatype, input: &Datatype) -> bool {
    match (stored, input) {
        (Datatype::Array { .. }, Datatype::Array { .. }) => {
            dataset::overwrite_datatypes_match(stored, input)
        }
        _ => stored == input,
    }
}

/// Reads checked geometry, the datatype, and encoding metadata for an immediate append.
///
/// The dataset must be rank one with an unlimited Extensible Array or a finite Single Chunk
/// or Fixed Array index. An empty array may have an undefined index-header address. The filter
/// pipeline must be
/// re-encodable. Finite-index lookup also requires a nonzero stored reference count on the
/// dataset's object header and local ranges disjoint from system metadata and session free space.
/// Unreadable fill metadata is rejected only when padding is needed. File storage remains
/// unchanged during lookup.
///
/// # Errors
///
/// Returns [`Error::AppendInPlaceUnsupported`] for unsupported geometry or filters,
/// [`Error::AppendUnsupported`] for finite-index reference-count or local metadata-overlap
/// rejections, [`Error::Format`] for malformed chunk geometry or inconsistent element sizes,
/// and metadata read and parse errors.
pub(crate) fn locate_dataset_state<F: Store>(
    file: &F,
    oh_addr: ObjectId,
) -> Result<LocatedState, Error> {
    let result = Located::locate_at(file, oh_addr, Error::AppendInPlaceUnsupported)?;
    let datatype = result.datatype;
    let element_size = result.located.element_size();
    let pipeline = match result.spans.filter {
        Some((fb, fsize)) => {
            let fp_bytes = file.read_metadata_bytes(PhysicalAddress::new(fb), fsize)?;
            let parsed = FilterPipeline::decode_prefix(&fp_bytes, ())
                .map_err(FormatError::from)?
                .into_value();
            if !super::pipeline_reencodable(&parsed) {
                return Err(Error::AppendInPlaceUnsupported(
                    "dataset uses a filter this engine cannot re-encode",
                ));
            }
            Some(parsed)
        }
        None => None,
    };
    if let AppendIndex::Unallocated(index) = &result.located {
        ExtensibleArrayInitialization::new(
            index.creation,
            index.chunk_bytes as u64,
            file.widths(),
            pipeline.is_some(),
        )?;
    }
    let spatial = vec![result.located.chunk_elems()];
    // Unreadable fill metadata is rejected only when a chunk needs padding.
    let fill = match result.spans.fill {
        Some((msg_type, off, size)) => file
            .read_metadata_bytes(PhysicalAddress::new(off), size)
            .map_or(PaddingFill::Unknown, |body| {
                PaddingFill::from_message(msg_type, &body)
            }),
        None => PaddingFill::Zero,
    };
    Ok(LocatedState {
        index: result.located,
        datatype,
        spatial,
        element_size,
        pipeline,
        fill,
    })
}

/// Returns whether a datatype can be appended as flat little-endian bytes.
///
/// Numeric leaves must be little-endian, except one-byte integers. Strings and opaque values
/// are byte arrays. Aggregate types require every nested type to qualify. Variable-length and
/// reference values require address resolution and are excluded.
pub(crate) fn datatype_is_raw_appendable(dt: &Datatype) -> bool {
    match dt {
        Datatype::FixedPoint(numeric) => {
            numeric.size().get() == 1 || numeric.byte_order() == DatatypeByteOrder::LittleEndian
        }
        Datatype::FloatingPoint(numeric) => numeric.byte_order() == DatatypeByteOrder::LittleEndian,
        Datatype::Complex(complex) => {
            complex.component().byte_order() == DatatypeByteOrder::LittleEndian
        }
        Datatype::Time(numeric) => numeric.byte_order() == DatatypeByteOrder::LittleEndian,
        Datatype::BitField(numeric) => numeric.byte_order() == DatatypeByteOrder::LittleEndian,
        Datatype::String(_) | Datatype::Opaque(_) => true,
        Datatype::Array(array) => datatype_is_raw_appendable(array.base_type()),
        Datatype::Enumeration(datatype) => datatype_is_raw_appendable(datatype.base_type()),
        Datatype::Compound(compound) => compound
            .members()
            .iter()
            .all(|m| datatype_is_raw_appendable(m.datatype())),
        Datatype::VariableLength(_) | Datatype::Reference(_) | _ => false,
    }
}

/// The full-chunk byte budget of a bounded append batch, subject to a minimum of one chunk.
///
/// The first batch may also include the elements needed to fill an existing partial chunk.
pub(super) const APPEND_BATCH_BYTES: u64 = 1 << 20;

#[cfg(test)]
#[cfg(feature = "std")]
mod tests;
