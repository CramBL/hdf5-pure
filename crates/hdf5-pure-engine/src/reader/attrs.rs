use alloc::boxed::Box;
#[cfg(test)]
use alloc::collections::BTreeMap;
#[cfg(test)]
use alloc::string::String;
use alloc::vec::IntoIter;
use alloc::vec::Vec;
use core::fmt;
use core::iter::FusedIterator;

#[cfg(test)]
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::{Datatype, FormatError, IterationOrder, MessageType, RelativeAddress};
use hdf5_pure_format::__private::{
    AttributeContext, AttributeInfoMessage, AttributeMessage, BorrowedBody, FormatWidths,
    HeaderMessage, ObjectHeader, ObjectHeaderVersion,
};
use hdf5_pure_metadata::__private::attribute::{
    self, DenseAttributeCursor, DenseAttributeOrder, StoredAttribute,
};
use hdf5_pure_metadata::__private::global_heap::CachedGlobalHeapCollection;
use hdf5_pure_metadata::__private::shared_message::SharedMessageCache;

use super::dataset_state::DatasetState;
use super::iter_epoch::IterEpoch;
use super::read_section::ReadSection;
use super::sync::{CachedState, Shared};
use super::{Attribute, Dataset, FileInner, Group};
use crate::creation_order::CreationOrder;
use crate::error::Error;
use crate::object_path::ObjectPathBuf;

/// Lazy iterator over the committed attributes of a [`Group`] or [`Dataset`].
///
/// [`Group::attrs`], [`Group::attrs_in_order`], [`Dataset::attrs`], and
/// [`Dataset::attrs_in_order`] return this iterator, which yields
/// `Result<`[`Attribute`]`, `[`Error`]`>` for each attribute on the object, including attributes
/// whose datatypes have no [`AttrValue`](hdf5_pure_core::AttrValue) representation.
///
/// Native-order iteration, creation-order iteration on compact or dense storage, and name-order
/// iteration on compact storage without shared attribute messages decode each attribute
/// incrementally as [`Iterator::next`] or [`DoubleEndedIterator::next_back`] advances. Other
/// combinations, such as name-order iteration on dense storage or creation-order iteration on
/// mixed compact and dense storage, decode and sort the attributes when opened.
///
/// [`File::refresh`](crate::File::refresh) returns [`Error::HandlesOutstanding`] while an `Attrs`
/// iterator is alive, because each iterator retains a handle to the open [`File`](crate::File).
/// `Attrs` implements [`DoubleEndedIterator`] and [`FusedIterator`]. It does not implement
/// [`ExactSizeIterator`] because a remaining attribute can fail to decode or an edit can
/// invalidate the iterator before [`Self::len`] steps complete, so [`Iterator::size_hint`] returns
/// `(0, Some(self.len()))`. After returning [`None`] or an error, subsequent calls to
/// [`Iterator::next`] and [`DoubleEndedIterator::next_back`] return [`None`].
///
/// Each step returns `Some(Err(...))` if reading or decoding the attribute fails, if the file was
/// closed with [`File::close`](crate::File::close) ([`Error::FileClosed`]), or if a
/// [`File::commit`](crate::File::commit) or a committing
/// [`File::close_weak`](crate::File::close_weak) invalidated the iterator
/// ([`Error::IteratorInvalidated`]). Staging edits,
/// [`File::discard_staged_edits`](crate::File::discard_staged_edits),
/// [`File::sync`](crate::File::sync), and immediate [`Dataset::append`] calls do not invalidate
/// active `Attrs` iterators.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{AttrValue, IterationOrder};
/// use hdf5_pure_engine::{Error, File, FileBuilder};
///
/// let mut builder = FileBuilder::new();
/// builder.set_attr("b", AttrValue::I32(2));
/// builder.set_attr("a", AttrValue::I32(1));
/// let file = File::from_bytes(builder.finish()?)?;
///
/// let mut attrs = file.root().attrs_in_order(IterationOrder::Name)?;
/// assert_eq!(attrs.len(), 2);
/// let first = attrs.next().transpose()?.unwrap();
/// let last = attrs.next_back().transpose()?.unwrap();
/// assert_eq!(first.name(), "a");
/// assert_eq!(first.value()?, AttrValue::I32(1));
/// assert_eq!(last.name(), "b");
/// assert_eq!(last.value()?, AttrValue::I32(2));
/// assert!(attrs.is_empty());
/// # Ok::<(), Error>(())
/// ```
pub struct Attrs {
    file: Shared<FileInner>,
    epoch: IterEpoch,
    global_heap_cache: Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
    state: AttrsState,
}

impl Attrs {
    pub(super) fn open_group(group: &Group, order: IterationOrder) -> Result<Self, Error> {
        group.file.try_with_read_section(|section| {
            let (_, header) = group.header_with_address_in(section)?;
            let header_version = header.version;
            let attr_info = section.messages(&header).attribute_info()?;
            let policy = if order == IterationOrder::CreationOrder {
                Some(
                    section
                        .messages(&header)
                        .attribute_creation_order_with_info(attr_info.as_ref())?,
                )
            } else {
                None
            };
            let compact = CompactInput::Owned(extract_compact_entries_owned(header));
            Self::open_from_parts(
                &group.file,
                section,
                header_version,
                compact,
                attr_info.as_ref(),
                policy,
                group.path.as_ref(),
                order,
            )
        })
    }

    pub(super) fn open_dataset(dataset: &Dataset, order: IterationOrder) -> Result<Self, Error> {
        dataset.with_state(|section, state| {
            let header = &state.header;
            let attr_info = section.messages(header).attribute_info()?;
            let policy = if order == IterationOrder::CreationOrder {
                Some(
                    section
                        .messages(header)
                        .attribute_creation_order_with_info(attr_info.as_ref())?,
                )
            } else {
                None
            };
            let header_version = header.version;
            let count = count_compact_entries(header);
            let compact = CompactInput::Dataset { state, count };
            Self::open_from_parts(
                &dataset.file,
                section,
                header_version,
                compact,
                attr_info.as_ref(),
                policy,
                dataset.path.as_ref(),
                order,
            )
        })
    }

    /// Returns the number of remaining attributes in this iterator.
    ///
    /// Because an error while stepping fuses the iterator, the number of [`Ok`] items yielded may
    /// be smaller than `len()` if decoding fails or the iterator is invalidated.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.set_attr("first", AttrValue::I32(1));
    /// builder.set_attr("second", AttrValue::I32(2));
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let mut attrs = file.root().attrs()?;
    /// assert_eq!(attrs.len(), 2);
    /// let _ = attrs.next().transpose()?;
    /// assert_eq!(attrs.len(), 1);
    /// # Ok::<(), Error>(())
    /// ```
    pub fn len(&self) -> usize {
        match &self.state {
            AttrsState::Compact { entries, .. } => entries.len(),
            AttrsState::Dense { cursor } => cursor.len(),
            AttrsState::Done => 0,
            AttrsState::Mixed { compact, dense, .. } => compact.len().saturating_add(dense.len()),
            AttrsState::Ready(attrs) => attrs.len(),
        }
    }

    /// Returns `true` if the iterator has no remaining attributes.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::AttrValue;
    /// use hdf5_pure_engine::{Error, File, FileBuilder};
    ///
    /// let mut builder = FileBuilder::new();
    /// builder.set_attr("only", AttrValue::I32(1));
    /// let file = File::from_bytes(builder.finish()?)?;
    ///
    /// let mut attrs = file.root().attrs()?;
    /// assert!(!attrs.is_empty());
    /// let _ = attrs.next().transpose()?;
    /// assert!(attrs.is_empty());
    /// # Ok::<(), Error>(())
    /// ```
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn open_from_parts(
        file: &Shared<FileInner>,
        section: &ReadSection<'_>,
        header_version: ObjectHeaderVersion,
        compact: CompactInput,
        attr_info: Option<&AttributeInfoMessage>,
        policy: Option<CreationOrder>,
        path: Option<&ObjectPathBuf>,
        order: IterationOrder,
    ) -> Result<Self, Error> {
        if policy == Some(CreationOrder::Untracked) {
            return Err(Error::CreationOrderNotTracked(super::reported_path(path)));
        }
        let epoch = IterEpoch::for_attrs(section);
        let dense =
            attr_info.and_then(|info| info.fractal_heap_address().map(|address| (info, address)));

        if compact.is_empty() && dense.is_none() {
            return Ok(Self {
                file: Shared::clone(file),
                epoch,
                global_heap_cache: None,
                state: AttrsState::Done,
            });
        }

        let mut global_heap_cache = None;
        let state = match (compact.is_empty(), dense) {
            (false, None) => build_compact_state(
                file,
                section,
                header_version,
                compact,
                order,
                epoch.revision(),
                &mut global_heap_cache,
            )?,
            (true, Some((info, heap_address))) => build_dense_state(
                file,
                section,
                info,
                heap_address,
                policy,
                order,
                epoch.revision(),
                &mut global_heap_cache,
            )?,
            (false, Some((info, heap_address))) => build_mixed_state(
                file,
                section,
                header_version,
                compact,
                info,
                heap_address,
                policy,
                order,
                epoch.revision(),
                &mut global_heap_cache,
            )?,
            (true, None) => AttrsState::Done,
        };
        if matches!(state, AttrsState::Done) {
            global_heap_cache = None;
        }
        Ok(Self {
            file: Shared::clone(file),
            epoch,
            global_heap_cache,
            state,
        })
    }

    fn step_and_fuse(&mut self, direction: StepDirection) -> Option<Result<Attribute, Error>> {
        if matches!(self.state, AttrsState::Done) {
            return None;
        }
        match self.step(direction) {
            Ok(Some(attr)) => {
                if self.is_empty() {
                    self.finish();
                }
                Some(Ok(attr))
            }
            Ok(None) => {
                self.finish();
                None
            }
            Err(error) => {
                self.finish();
                Some(Err(error))
            }
        }
    }

    fn step(&mut self, direction: StepDirection) -> Result<Option<Attribute>, Error> {
        let committed_revision = self.epoch.revision();
        let stored = match &mut self.state {
            AttrsState::Compact {
                entries,
                header_version,
                widths,
                shared_cache,
            } => entries.step_decode(
                direction,
                &self.file,
                self.epoch,
                *header_version,
                *widths,
                shared_cache,
            )?,
            AttrsState::Dense { cursor } => {
                step_dense_cursor(&self.file, self.epoch, cursor, direction)?
            }
            AttrsState::Done => return Ok(None),
            AttrsState::Mixed {
                compact,
                header_version,
                widths,
                shared_cache,
                dense,
            } => match direction {
                StepDirection::Front => {
                    if !compact.is_empty() {
                        compact.step_decode(
                            StepDirection::Front,
                            &self.file,
                            self.epoch,
                            *header_version,
                            *widths,
                            shared_cache,
                        )?
                    } else {
                        step_dense_cursor(&self.file, self.epoch, dense, StepDirection::Front)?
                    }
                }
                StepDirection::Back => {
                    if !dense.is_empty() {
                        step_dense_cursor(&self.file, self.epoch, dense, StepDirection::Back)?
                    } else {
                        compact.step_decode(
                            StepDirection::Back,
                            &self.file,
                            self.epoch,
                            *header_version,
                            *widths,
                            shared_cache,
                        )?
                    }
                }
            },
            AttrsState::Ready(attrs) => {
                self.epoch.require_in_memory(&self.file)?;
                return Ok(next_from_iter(attrs, direction));
            }
        };
        Ok(stored.map(|stored| {
            wrap_attribute(
                &self.file,
                stored,
                committed_revision,
                &mut self.global_heap_cache,
            )
        }))
    }

    fn finish(&mut self) {
        self.state = AttrsState::Done;
        self.global_heap_cache = None;
    }
}

impl Iterator for Attrs {
    type Item = Result<Attribute, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.step_and_fuse(StepDirection::Front)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.len()))
    }
}

impl DoubleEndedIterator for Attrs {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.step_and_fuse(StepDirection::Back)
    }
}

impl FusedIterator for Attrs {}

impl fmt::Debug for Attrs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let storage = match &self.state {
            AttrsState::Compact { .. } => "compact",
            AttrsState::Dense { .. } => "dense",
            AttrsState::Done => "done",
            AttrsState::Mixed { .. } => "mixed",
            AttrsState::Ready(_) => "buffered",
        };
        f.debug_struct("Attrs")
            .field("storage", &storage)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

enum AttrsState {
    Compact {
        entries: CompactSource,
        header_version: ObjectHeaderVersion,
        widths: FormatWidths,
        shared_cache: SharedMessageCache,
    },
    Dense {
        cursor: Box<DenseAttributeCursor>,
    },
    Done,
    Mixed {
        compact: CompactSource,
        header_version: ObjectHeaderVersion,
        widths: FormatWidths,
        shared_cache: SharedMessageCache,
        dense: Box<DenseAttributeCursor>,
    },
    Ready(IntoIter<Attribute>),
}

enum CompactInput {
    Dataset {
        state: Shared<DatasetState>,
        count: usize,
    },
    Owned(Vec<CompactAttrEntry>),
}

impl CompactInput {
    fn is_empty(&self) -> bool {
        match self {
            Self::Dataset { count, .. } => *count == 0,
            Self::Owned(entries) => entries.is_empty(),
        }
    }

    fn has_shared(&self) -> bool {
        match self {
            Self::Dataset { state, .. } => state
                .header
                .messages
                .iter()
                .filter(|msg| msg.msg_type == MessageType::ATTRIBUTE)
                .any(|msg| msg.flags.is_shared()),
            Self::Owned(entries) => entries.iter().any(|entry| entry.shared),
        }
    }

    fn require_creation_orders(&self) -> Result<(), FormatError> {
        match self {
            Self::Dataset { state, .. } => {
                for msg in state
                    .header
                    .messages
                    .iter()
                    .filter(|msg| msg.msg_type == MessageType::ATTRIBUTE)
                {
                    msg.creation_order
                        .ok_or(FormatError::MissingAttributeCreationOrder)?;
                }
            }
            Self::Owned(entries) => {
                for entry in entries {
                    entry
                        .creation_order
                        .ok_or(FormatError::MissingAttributeCreationOrder)?;
                }
            }
        }
        Ok(())
    }

    fn into_native_source(self) -> CompactSource {
        match self {
            Self::Dataset { state, count } => {
                let back = state.header.messages.len();
                CompactSource::DatasetNative {
                    state,
                    front: 0,
                    back,
                    remaining: count,
                }
            }
            Self::Owned(entries) => CompactSource::Owned(entries.into_iter()),
        }
    }

    fn into_creation_order_source(self) -> Result<CompactSource, FormatError> {
        self.require_creation_orders()?;
        Ok(match self {
            Self::Dataset { state, count } => {
                let mut indices = collect_dataset_attribute_indices(&state.header, count);
                indices.sort_by_key(|&index| state.header.messages[index].creation_order);
                CompactSource::DatasetIndexed {
                    state,
                    indices: indices.into_iter(),
                }
            }
            Self::Owned(mut entries) => {
                entries.sort_by_key(|entry| entry.creation_order);
                CompactSource::Owned(entries.into_iter())
            }
        })
    }

    fn into_name_order_source(self) -> Result<CompactSource, FormatError> {
        match self {
            Self::Dataset { state, count } => {
                let indices = sort_entries_by_name(
                    &state.header.messages,
                    collect_dataset_attribute_indices(&state.header, count),
                    |messages, &index| &messages[index].data,
                )?;
                Ok(CompactSource::DatasetIndexed {
                    state,
                    indices: indices.into_iter(),
                })
            }
            Self::Owned(entries) => Ok(CompactSource::Owned(
                sort_entries_by_name(&(), entries, |(), entry| &entry.bytes)?.into_iter(),
            )),
        }
    }
}

enum CompactSource {
    DatasetIndexed {
        state: Shared<DatasetState>,
        indices: IntoIter<usize>,
    },
    DatasetNative {
        state: Shared<DatasetState>,
        front: usize,
        back: usize,
        remaining: usize,
    },
    Owned(IntoIter<CompactAttrEntry>),
}

impl CompactSource {
    fn step_decode(
        &mut self,
        direction: StepDirection,
        file: &FileInner,
        epoch: IterEpoch,
        header_version: ObjectHeaderVersion,
        widths: FormatWidths,
        shared_cache: &mut SharedMessageCache,
    ) -> Result<Option<StoredAttribute>, Error> {
        match self {
            Self::DatasetIndexed { state, indices } => {
                let Some(index) = next_from_iter(indices, direction) else {
                    return Ok(None);
                };
                let msg = &state.header.messages[index];
                decode_compact_bytes(
                    file,
                    epoch,
                    &msg.data,
                    msg.flags.is_shared(),
                    msg.creation_order,
                    header_version,
                    widths,
                    shared_cache,
                )
                .map(Some)
            }
            Self::DatasetNative {
                state,
                front,
                back,
                remaining,
            } => {
                let Some(index) =
                    next_dataset_native_index(&state.header.messages, front, back, direction)
                else {
                    return Ok(None);
                };
                *remaining -= 1;
                let msg = &state.header.messages[index];
                decode_compact_bytes(
                    file,
                    epoch,
                    &msg.data,
                    msg.flags.is_shared(),
                    msg.creation_order,
                    header_version,
                    widths,
                    shared_cache,
                )
                .map(Some)
            }
            Self::Owned(entries) => {
                let Some(entry) = next_from_iter(entries, direction) else {
                    return Ok(None);
                };
                decode_compact_bytes(
                    file,
                    epoch,
                    &entry.bytes,
                    entry.shared,
                    entry.creation_order,
                    header_version,
                    widths,
                    shared_cache,
                )
                .map(Some)
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::DatasetIndexed { indices, .. } => indices.len(),
            Self::DatasetNative { remaining, .. } => *remaining,
            Self::Owned(entries) => entries.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

struct CompactAttrEntry {
    bytes: Vec<u8>,
    shared: bool,
    creation_order: Option<u16>,
}

#[derive(Clone, Copy)]
enum StepDirection {
    Back,
    Front,
}

fn next_from_iter<T>(iter: &mut IntoIter<T>, direction: StepDirection) -> Option<T> {
    match direction {
        StepDirection::Front => iter.next(),
        StepDirection::Back => iter.next_back(),
    }
}

fn next_dataset_native_index(
    messages: &[HeaderMessage],
    front: &mut usize,
    back: &mut usize,
    direction: StepDirection,
) -> Option<usize> {
    match direction {
        StepDirection::Front => {
            while *front < *back {
                let index = *front;
                *front += 1;
                if messages[index].msg_type == MessageType::ATTRIBUTE {
                    return Some(index);
                }
            }
            None
        }
        StepDirection::Back => {
            while *front < *back {
                *back -= 1;
                let index = *back;
                if messages[index].msg_type == MessageType::ATTRIBUTE {
                    return Some(index);
                }
            }
            None
        }
    }
}

fn build_mixed_state(
    file: &Shared<FileInner>,
    section: &ReadSection<'_>,
    header_version: ObjectHeaderVersion,
    compact: CompactInput,
    attr_info: &AttributeInfoMessage,
    heap_address: RelativeAddress,
    policy: Option<CreationOrder>,
    order: IterationOrder,
    committed_revision: u64,
    global_heap_cache: &mut Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
) -> Result<AttrsState, Error> {
    if order == IterationOrder::CreationOrder {
        compact.require_creation_orders()?;
    }
    let cursor_order = match order {
        IterationOrder::Native | IterationOrder::Name => DenseAttributeOrder::StorageOffset,
        IterationOrder::CreationOrder => DenseAttributeOrder::CreationOrder {
            indexed: policy == Some(CreationOrder::Indexed),
        },
    };
    let mut cursor = section.open_dense_attribute_cursor(attr_info, heap_address, cursor_order)?;
    if cursor.is_empty() {
        return build_compact_state(
            file,
            section,
            header_version,
            compact,
            order,
            committed_revision,
            global_heap_cache,
        );
    }
    match order {
        IterationOrder::Native => Ok(AttrsState::Mixed {
            compact: compact.into_native_source(),
            header_version,
            widths: section.format_widths(),
            shared_cache: SharedMessageCache::new(),
            dense: Box::new(cursor),
        }),
        IterationOrder::CreationOrder => {
            let mut attrs = decode_compact_entries_in_section(
                file,
                section,
                header_version,
                compact,
                committed_revision,
                global_heap_cache,
            )?;
            attrs.extend(drain_dense_cursor(
                file,
                section,
                &mut cursor,
                committed_revision,
                global_heap_cache,
            )?);
            attrs.sort_by_key(Attribute::creation_order);
            Ok(AttrsState::Ready(attrs.into_iter()))
        }
        IterationOrder::Name => {
            let mut attrs = decode_compact_entries_in_section(
                file,
                section,
                header_version,
                compact,
                committed_revision,
                global_heap_cache,
            )?;
            attrs.extend(drain_dense_cursor(
                file,
                section,
                &mut cursor,
                committed_revision,
                global_heap_cache,
            )?);
            attrs.sort_by(|left, right| left.name().cmp(right.name()));
            Ok(AttrsState::Ready(attrs.into_iter()))
        }
    }
}

fn build_compact_state(
    file: &Shared<FileInner>,
    section: &ReadSection<'_>,
    header_version: ObjectHeaderVersion,
    entries: CompactInput,
    order: IterationOrder,
    committed_revision: u64,
    global_heap_cache: &mut Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
) -> Result<AttrsState, Error> {
    let widths = section.format_widths();
    match order {
        IterationOrder::Native => Ok(AttrsState::Compact {
            entries: entries.into_native_source(),
            header_version,
            widths,
            shared_cache: SharedMessageCache::new(),
        }),
        IterationOrder::CreationOrder => Ok(AttrsState::Compact {
            entries: entries.into_creation_order_source()?,
            header_version,
            widths,
            shared_cache: SharedMessageCache::new(),
        }),
        IterationOrder::Name => {
            if entries.has_shared() {
                let mut attrs = decode_compact_entries_in_section(
                    file,
                    section,
                    header_version,
                    entries,
                    committed_revision,
                    global_heap_cache,
                )?;
                attrs.sort_by(|left, right| left.name().cmp(right.name()));
                return Ok(AttrsState::Ready(attrs.into_iter()));
            }
            Ok(AttrsState::Compact {
                entries: entries.into_name_order_source()?,
                header_version,
                widths,
                shared_cache: SharedMessageCache::new(),
            })
        }
    }
}

fn build_dense_state(
    file: &Shared<FileInner>,
    section: &ReadSection<'_>,
    attr_info: &AttributeInfoMessage,
    heap_address: RelativeAddress,
    policy: Option<CreationOrder>,
    order: IterationOrder,
    committed_revision: u64,
    global_heap_cache: &mut Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
) -> Result<AttrsState, Error> {
    let cursor_order = match order {
        IterationOrder::Native | IterationOrder::Name => DenseAttributeOrder::StorageOffset,
        IterationOrder::CreationOrder => DenseAttributeOrder::CreationOrder {
            indexed: policy == Some(CreationOrder::Indexed),
        },
    };
    let mut cursor = section.open_dense_attribute_cursor(attr_info, heap_address, cursor_order)?;
    if cursor.is_empty() {
        return Ok(AttrsState::Done);
    }
    match order {
        IterationOrder::Native | IterationOrder::CreationOrder => Ok(AttrsState::Dense {
            cursor: Box::new(cursor),
        }),
        IterationOrder::Name => {
            let mut attrs = drain_dense_cursor(
                file,
                section,
                &mut cursor,
                committed_revision,
                global_heap_cache,
            )?;
            attrs.sort_by(|left, right| left.name().cmp(right.name()));
            Ok(AttrsState::Ready(attrs.into_iter()))
        }
    }
}

fn sort_entries_by_name<C: ?Sized, T>(
    context: &C,
    mut items: Vec<T>,
    bytes_of: impl for<'a> Fn(&'a C, &'a T) -> &'a [u8],
) -> Result<Vec<T>, FormatError> {
    let mut all_utf8 = true;
    for item in &items {
        let name_bytes = AttributeMessage::name_bytes(bytes_of(context, item))?;
        if core::str::from_utf8(name_bytes).is_err() {
            all_utf8 = false;
        }
    }
    if all_utf8 {
        items.sort_by(|left, right| {
            AttributeMessage::name_bytes(bytes_of(context, left))
                .ok()
                .cmp(&AttributeMessage::name_bytes(bytes_of(context, right)).ok())
        });
        return Ok(items);
    }
    let mut keyed = items
        .into_iter()
        .map(|item| {
            let name = AttributeMessage::parse_name(bytes_of(context, &item))?.into_value();
            Ok::<_, FormatError>((name, item))
        })
        .collect::<Result<Vec<_>, _>>()?;
    keyed.sort_by(|(left, _), (right, _)| left.cmp(right));
    Ok(keyed.into_iter().map(|(_, item)| item).collect())
}

fn decode_compact_bytes(
    file: &FileInner,
    epoch: IterEpoch,
    bytes: &[u8],
    shared: bool,
    creation_order: Option<u16>,
    header_version: ObjectHeaderVersion,
    widths: FormatWidths,
    shared_cache: &mut SharedMessageCache,
) -> Result<StoredAttribute, Error> {
    let message = if shared || AttributeMessage::shares_a_field(bytes) {
        file.try_with_read_section(|section| {
            epoch.require_in_section(section)?;
            Ok(section.decode_compact_attribute(bytes, header_version, shared, shared_cache)?)
        })?
    } else {
        epoch.require_in_memory(file)?;
        attribute::decode_attribute(
            BorrowedBody::object_header_record(bytes, header_version),
            AttributeContext::without_resolver(widths),
        )?
    };
    Ok(StoredAttribute {
        message,
        creation_index: creation_order,
    })
}

fn decode_compact_entries_in_section(
    file: &Shared<FileInner>,
    section: &ReadSection<'_>,
    header_version: ObjectHeaderVersion,
    entries: CompactInput,
    committed_revision: u64,
    global_heap_cache: &mut Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
) -> Result<Vec<Attribute>, Error> {
    let widths = section.format_widths();
    let mut shared_cache = SharedMessageCache::new();
    let mut decode_one = |bytes: &[u8],
                          shared: bool,
                          creation_order: Option<u16>|
     -> Result<Attribute, Error> {
        let message = if shared || AttributeMessage::shares_a_field(bytes) {
            section.decode_compact_attribute(bytes, header_version, shared, &mut shared_cache)?
        } else {
            attribute::decode_attribute(
                BorrowedBody::object_header_record(bytes, header_version),
                AttributeContext::without_resolver(widths),
            )?
        };
        Ok(wrap_attribute(
            file,
            StoredAttribute {
                message,
                creation_index: creation_order,
            },
            committed_revision,
            global_heap_cache,
        ))
    };

    match entries {
        CompactInput::Dataset { state, count } => {
            let mut attrs = Vec::with_capacity(count);
            for msg in state
                .header
                .messages
                .iter()
                .filter(|msg| msg.msg_type == MessageType::ATTRIBUTE)
            {
                attrs.push(decode_one(
                    &msg.data,
                    msg.flags.is_shared(),
                    msg.creation_order,
                )?);
            }
            Ok(attrs)
        }
        CompactInput::Owned(entries) => {
            let mut attrs = Vec::with_capacity(entries.len());
            for entry in entries {
                attrs.push(decode_one(
                    &entry.bytes,
                    entry.shared,
                    entry.creation_order,
                )?);
            }
            Ok(attrs)
        }
    }
}

fn step_dense_cursor(
    file: &FileInner,
    epoch: IterEpoch,
    cursor: &mut DenseAttributeCursor,
    direction: StepDirection,
) -> Result<Option<StoredAttribute>, Error> {
    file.try_with_read_section(|section| {
        epoch.require_in_section(section)?;
        Ok(match direction {
            StepDirection::Front => section.next_dense_attribute(cursor)?,
            StepDirection::Back => section.next_back_dense_attribute(cursor)?,
        })
    })
}

fn drain_dense_cursor(
    file: &Shared<FileInner>,
    section: &ReadSection<'_>,
    cursor: &mut DenseAttributeCursor,
    committed_revision: u64,
    global_heap_cache: &mut Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
) -> Result<Vec<Attribute>, Error> {
    let mut attrs = Vec::with_capacity(cursor.len());
    while let Some(stored) = section.next_dense_attribute(cursor)? {
        attrs.push(wrap_attribute(
            file,
            stored,
            committed_revision,
            global_heap_cache,
        ));
    }
    Ok(attrs)
}

fn wrap_attribute(
    file: &Shared<FileInner>,
    stored: StoredAttribute,
    committed_revision: u64,
    global_heap_cache: &mut Option<Shared<CachedState<CachedGlobalHeapCollection>>>,
) -> Attribute {
    let cache = matches!(stored.message.datatype, Datatype::VariableLength(_)).then(|| {
        Shared::clone(global_heap_cache.get_or_insert_with(|| Shared::new(CachedState::empty())))
    });
    Attribute::with_global_heap_cache(Shared::clone(file), stored, committed_revision, cache)
}

fn count_compact_entries(header: &ObjectHeader) -> usize {
    header
        .messages
        .iter()
        .filter(|msg| msg.msg_type == MessageType::ATTRIBUTE)
        .count()
}

fn collect_dataset_attribute_indices(header: &ObjectHeader, count: usize) -> Vec<usize> {
    let mut indices = Vec::with_capacity(count);
    for (index, msg) in header.messages.iter().enumerate() {
        if msg.msg_type == MessageType::ATTRIBUTE {
            indices.push(index);
        }
    }
    indices
}

fn extract_compact_entries_owned(header: ObjectHeader) -> Vec<CompactAttrEntry> {
    header
        .messages
        .into_iter()
        .filter(|msg| msg.msg_type == MessageType::ATTRIBUTE)
        .map(|msg| CompactAttrEntry {
            bytes: msg.data,
            shared: msg.flags.is_shared(),
            creation_order: msg.creation_order,
        })
        .collect()
}

#[cfg(test)]
#[track_caller]
pub(crate) fn attrs_map(attrs: Attrs) -> BTreeMap<String, AttrValue> {
    collect_attrs(attrs).unwrap()
}

#[cfg(test)]
#[track_caller]
pub(crate) fn attr_datatypes_map(attrs: Attrs) -> BTreeMap<String, Datatype> {
    attrs
        .map(|attr| {
            let attr = attr?;
            Ok((String::from(attr.name()), attr.datatype().clone()))
        })
        .collect::<Result<_, Error>>()
        .unwrap()
}

#[cfg(test)]
pub(crate) fn collect_attrs(attrs: Attrs) -> Result<BTreeMap<String, AttrValue>, Error> {
    attrs
        .map(|attr| {
            let attr = attr?;
            let value = attr.value()?;
            Ok((String::from(attr.name()), value))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use hdf5_pure_core::{FormatError, MessageType};
    use hdf5_pure_format::__private::{
        HeaderMessage, MessageFlags, ObjectHeader, ObjectHeaderVersion,
    };

    #[cfg(feature = "std")]
    use super::Attrs;
    use super::{CompactAttrEntry, CompactInput};
    use crate::reader::Resolution;
    use crate::reader::dataset_state::DatasetState;
    use crate::reader::sync::Shared;

    #[cfg(feature = "std")]
    #[test]
    fn attrs_is_send_and_sync_under_std() {
        fn require_send_sync<T: Send + Sync>() {}
        require_send_sync::<Attrs>();
    }

    #[test]
    fn compact_creation_order_rejects_entries_without_creation_index() {
        let owned = CompactInput::Owned(vec![CompactAttrEntry {
            bytes: vec![],
            shared: false,
            creation_order: None,
        }]);
        assert_eq!(
            owned.into_creation_order_source().err(),
            Some(FormatError::MissingAttributeCreationOrder)
        );

        let header = ObjectHeader {
            version: ObjectHeaderVersion::Two,
            prefix: None,
            messages: vec![HeaderMessage {
                msg_type: MessageType::ATTRIBUTE,
                size: 0,
                flags: MessageFlags::NONE,
                creation_order: None,
                data: vec![],
            }],
            reference_count: None,
            flags: 0,
            access_time: None,
            modification_time: None,
            change_time: None,
            birth_time: None,
        };
        let state = Shared::new(DatasetState::new(
            Resolution {
                content_revision: 0,
                address_revision: 0,
                address: 0,
            },
            header,
        ));
        let dataset = CompactInput::Dataset { state, count: 1 };
        assert_eq!(
            dataset.into_creation_order_source().err(),
            Some(FormatError::MissingAttributeCreationOrder)
        );
    }
}
