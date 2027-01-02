use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::collections::VecDeque;
use alloc::vec::IntoIter;
use alloc::vec::Vec;
use core::fmt;
use core::iter::FusedIterator;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::{
    CharacterSet, FormatError, IterationOrder, Link, LinkName, LinkTarget, MessageType,
    OffsetWidth, RelativeAddress,
};
use hdf5_pure_format::__private::{
    LinkInfoMessage, LinkMessage, LinkMessageView, ObjectHeader, SymbolTableMessage,
};
use hdf5_pure_metadata::__private::group::v1::{self as group_v1, V1GroupLinkCursor};
use hdf5_pure_metadata::__private::group::v2::{DenseGroupLinkCursor, DenseLinkIndexKind};

use super::read_section::ReadSection;
use super::sync::Shared;
use super::{FileInner, Group, StagedChildren};
use crate::creation_order::CreationOrder;
use crate::error::Error;

/// Lazy iterator over the direct links of a [`Group`].
///
/// [`Group::links`] and [`Group::links_in_order`] return this iterator, which yields
/// `Result<`[`Link`]`, `[`Error`]`>` for each direct link in the group, including hard, soft,
/// external, and user-defined links as well as staged creations in the current editing session.
/// It inspects link metadata without opening target objects.
///
/// Native-order iteration on version 1 symbol-table groups and compact or dense version 2 groups,
/// name-order iteration on version 1 groups (and on compact version 2 groups without staged edits),
/// and creation-order iteration on indexed dense groups step through link records incrementally as
/// [`Iterator::next`] advances. Other combinations, such as name-order iteration on dense groups
/// or creation-order iteration without a creation-order index, collect and sort the group's links
/// when opened.
///
/// [`File::refresh`](crate::File::refresh) returns [`Error::HandlesOutstanding`] while a `Links`
/// iterator is alive, because each iterator retains a handle to the open [`File`](crate::File).
/// `Links` implements [`FusedIterator`], and after returning [`None`] or an error, subsequent calls
/// to [`Iterator::next`] return [`None`].
///
/// Each call to [`Iterator::next`] returns `Some(Err(...))` if reading or decoding the next link
/// fails, if the file was closed with [`File::close`](crate::File::close) ([`Error::FileClosed`]),
/// or if staging, committing, or discarding staged edits invalidated the group snapshot
/// ([`Error::IteratorInvalidated`]). Immediate [`Dataset::append`](crate::Dataset::append) calls do
/// not invalidate active iterators.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{Link, LinkTarget};
/// use hdf5_pure_engine::{Error, File, FileBuilder};
///
/// let mut builder = FileBuilder::new();
/// builder.create_dataset("first").with_data(&[1_i32]);
/// builder.create_group_with("sub", |_| {});
/// let file = File::from_bytes(builder.finish()?)?;
///
/// let mut links: Vec<Link> = file.root().links()?.collect::<Result<_, Error>>()?;
/// links.sort_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
/// assert_eq!(links.len(), 2);
/// assert_eq!(links[0].name().as_str(), Ok("first"));
/// assert_eq!(links[0].target(), &LinkTarget::Hard);
/// assert_eq!(links[1].name().as_str(), Ok("sub"));
/// # Ok::<(), Error>(())
/// ```
pub struct Links {
    file: Shared<FileInner>,
    epoch: LinkEpoch,
    state: LinksState,
}

impl Links {
    pub(super) fn open(group: &Group, order: IterationOrder) -> Result<Self, Error> {
        group.file.try_with_read_section(|section| {
            group.require_creation_in(section)?;
            let epoch = LinkEpoch::capture(section);
            let stored_group = match group.header_with_address_in(section) {
                Ok((address, header)) => {
                    if !header.is_group() {
                        return Err(Error::NotAGroup(super::reported_path(group.path.as_ref())));
                    }
                    Some((address, header))
                }
                Err(Error::NotCommitted(_)) => None,
                Err(error) => return Err(error),
            };
            let raw_staged = match (&group.path, &stored_group) {
                (Some(path), _) => section.staged_children(path),
                (None, Some((address, _))) => section.staged_children_at(*address),
                (None, None) => Vec::new(),
            };

            let state = match stored_group {
                None => build_uncommitted_state(group, order, raw_staged)?,
                Some((_, header)) if header.is_v1_group() => {
                    build_symbol_table_state(section, group, &header, order, raw_staged)?
                }
                Some((_, header)) => build_v2_state(section, group, header, order, raw_staged)?,
            };

            Ok(Self {
                file: Shared::clone(&group.file),
                epoch,
                state,
            })
        })
    }

    fn step(&mut self) -> Result<Option<Link>, Error> {
        match &mut self.state {
            LinksState::Compact {
                bodies,
                staged,
                suppressed,
                offset_width,
            } => {
                self.epoch.require_in_memory(&self.file)?;
                for body in bodies.by_ref() {
                    let link = LinkMessageView::parse_prefix(&body, *offset_width)?.to_link();
                    if !suppressed.contains(link.name()) {
                        return Ok(Some(link));
                    }
                }
                Ok(staged.next())
            }
            LinksState::Dense {
                cursor,
                staged,
                suppressed,
                require_creation_order,
                cursor_exhausted,
            } => {
                if *cursor_exhausted {
                    self.epoch.require_in_memory(&self.file)?;
                    return Ok(staged.next());
                }
                loop {
                    let stored = self.file.try_with_read_section(|section| {
                        self.epoch.require_in_section(section)?;
                        Ok(section.next_dense_link(cursor)?)
                    })?;
                    match stored {
                        Some(link) => {
                            if *require_creation_order && link.creation_order().is_none() {
                                return Err(FormatError::MissingLinkCreationOrder.into());
                            }
                            if suppressed.contains(link.name()) {
                                continue;
                            }
                            return Ok(Some(link));
                        }
                        None => {
                            *cursor_exhausted = true;
                            return Ok(staged.next());
                        }
                    }
                }
            }
            LinksState::Done => Ok(None),
            LinksState::Ready(links) => {
                self.epoch.require_in_memory(&self.file)?;
                Ok(links.next())
            }
            LinksState::SymbolTable {
                cursor,
                pending_stored,
                staged,
                suppressed,
                merge_by_name,
                cursor_exhausted,
            } => {
                if !*merge_by_name || (staged.is_empty() && pending_stored.is_none()) {
                    if *cursor_exhausted {
                        self.epoch.require_in_memory(&self.file)?;
                        return Ok(staged.pop_front());
                    }
                    let stored = next_stored_v1_link(&self.file, self.epoch, cursor, suppressed)?;
                    return match stored {
                        Some(link) => Ok(Some(link)),
                        None => {
                            *cursor_exhausted = true;
                            Ok(staged.pop_front())
                        }
                    };
                }

                if pending_stored.is_none() && !*cursor_exhausted {
                    match next_stored_v1_link(&self.file, self.epoch, cursor, suppressed)? {
                        Some(link) => *pending_stored = Some(link),
                        None => *cursor_exhausted = true,
                    }
                } else {
                    self.epoch.require_in_memory(&self.file)?;
                }

                Ok(match (pending_stored.as_ref(), staged.front()) {
                    (Some(stored), Some(staged_front)) => {
                        if staged_front.name().as_bytes() < stored.name().as_bytes() {
                            staged.pop_front()
                        } else {
                            pending_stored.take()
                        }
                    }
                    (Some(_), None) => pending_stored.take(),
                    (None, Some(_)) => staged.pop_front(),
                    (None, None) => None,
                })
            }
        }
    }
}

impl Iterator for Links {
    type Item = Result<Link, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if matches!(self.state, LinksState::Done) {
            return None;
        }
        match self.step() {
            Ok(Some(link)) => Some(Ok(link)),
            Ok(None) => {
                self.state = LinksState::Done;
                None
            }
            Err(error) => {
                self.state = LinksState::Done;
                Some(Err(error))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.state {
            LinksState::Compact {
                bodies,
                staged,
                suppressed,
                ..
            } => {
                let remaining = bodies.len().saturating_add(staged.len());
                if suppressed.is_empty() || bodies.len() == 0 {
                    (remaining, Some(remaining))
                } else {
                    (0, Some(remaining))
                }
            }
            LinksState::Dense {
                cursor,
                staged,
                suppressed,
                cursor_exhausted,
                ..
            } => {
                if *cursor_exhausted {
                    (staged.len(), Some(staged.len()))
                } else if !suppressed.is_empty() {
                    (0, None)
                } else {
                    (cursor.buffered_len().saturating_add(staged.len()), None)
                }
            }
            LinksState::Done => (0, Some(0)),
            LinksState::Ready(links) => (links.len(), Some(links.len())),
            LinksState::SymbolTable {
                cursor,
                pending_stored,
                staged,
                suppressed,
                cursor_exhausted,
                ..
            } => {
                let pending = usize::from(pending_stored.is_some());
                if *cursor_exhausted {
                    let remaining = pending.saturating_add(staged.len());
                    (remaining, Some(remaining))
                } else if !suppressed.is_empty() {
                    (0, None)
                } else {
                    (
                        cursor
                            .buffered_len()
                            .saturating_add(pending)
                            .saturating_add(staged.len()),
                        None,
                    )
                }
            }
        }
    }
}

impl FusedIterator for Links {}

impl fmt::Debug for Links {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let storage = match &self.state {
            LinksState::Compact { .. } => "compact",
            LinksState::Dense { .. } => "dense",
            LinksState::Done => "done",
            LinksState::Ready(_) => "buffered",
            LinksState::SymbolTable { .. } => "symbol_table",
        };
        f.debug_struct("Links")
            .field("storage", &storage)
            .field("size_hint", &self.size_hint())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LinkEpoch {
    address_revision: u64,
    expect_staged_edits: bool,
}

impl LinkEpoch {
    fn capture(section: &ReadSection<'_>) -> Self {
        Self {
            address_revision: section.revisions().address,
            expect_staged_edits: section.has_staged_edits(),
        }
    }

    fn require_in_section(self, section: &ReadSection<'_>) -> Result<(), Error> {
        if section.revisions().address != self.address_revision
            || (self.expect_staged_edits && !section.has_staged_edits())
        {
            return Err(Error::IteratorInvalidated);
        }
        Ok(())
    }

    fn require_in_memory(self, file: &FileInner) -> Result<(), Error> {
        if file.is_read_closed() {
            return Err(Error::FileClosed);
        }
        if file.address_revision() != self.address_revision {
            if file.is_read_closed() {
                return Err(Error::FileClosed);
            }
            return Err(Error::IteratorInvalidated);
        }
        if self.expect_staged_edits {
            file.with_read_section(|section| self.require_in_section(section))?;
        }
        Ok(())
    }
}

pub(super) fn staged_link(name: LinkName, target: LinkTarget) -> Link {
    core_private::link_from_parts(name, target, None, CharacterSet::Ascii)
}

enum LinksState {
    Compact {
        bodies: IntoIter<Vec<u8>>,
        staged: IntoIter<Link>,
        suppressed: BTreeSet<LinkName>,
        offset_width: OffsetWidth,
    },
    Dense {
        cursor: Box<DenseGroupLinkCursor>,
        staged: IntoIter<Link>,
        suppressed: BTreeSet<LinkName>,
        require_creation_order: bool,
        cursor_exhausted: bool,
    },
    Done,
    Ready(IntoIter<Link>),
    SymbolTable {
        cursor: Box<V1GroupLinkCursor>,
        pending_stored: Option<Link>,
        staged: VecDeque<Link>,
        suppressed: BTreeSet<LinkName>,
        merge_by_name: bool,
        cursor_exhausted: bool,
    },
}

fn build_uncommitted_state(
    group: &Group,
    order: IterationOrder,
    raw_staged: StagedChildren,
) -> Result<LinksState, Error> {
    if order == IterationOrder::CreationOrder {
        return Err(Error::NotCommitted(super::reported_path(
            group.path.as_ref(),
        )));
    }
    let mut links = Vec::with_capacity(raw_staged.len());
    for child in raw_staged {
        links.push(staged_link(
            LinkName::new(&child.name)?,
            child.target.to_link_target(),
        ));
    }
    if order == IterationOrder::Name {
        links.sort_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
    }
    Ok(LinksState::Ready(links.into_iter()))
}

fn build_symbol_table_state(
    section: &ReadSection<'_>,
    group: &Group,
    header: &ObjectHeader,
    order: IterationOrder,
    raw_staged: StagedChildren,
) -> Result<LinksState, Error> {
    if order == IterationOrder::CreationOrder {
        return Err(Error::CreationOrderNotTracked(super::reported_path(
            group.path.as_ref(),
        )));
    }
    let (_, body) = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::SYMBOL_TABLE)
        .ok_or(FormatError::ObjectHeaderNotAGroup)?;
    let table = body
        .decode::<SymbolTableMessage>(section.format_widths().offsets)?
        .into_value();
    let (suppressed, mut staged_links) = collect_staged_overlay(section, header, raw_staged)?;
    let merge_by_name = order == IterationOrder::Name;
    if merge_by_name {
        staged_links.sort_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
    }
    let cursor = V1GroupLinkCursor::new(
        table,
        section.format_widths(),
        group_v1::group_leaf_node_k(section.superblock()),
    );
    Ok(LinksState::SymbolTable {
        cursor: Box::new(cursor),
        pending_stored: None,
        staged: VecDeque::from(staged_links),
        suppressed,
        merge_by_name,
        cursor_exhausted: false,
    })
}

fn build_v2_state(
    section: &ReadSection<'_>,
    group: &Group,
    header: ObjectHeader,
    order: IterationOrder,
    raw_staged: StagedChildren,
) -> Result<LinksState, Error> {
    let link_info = section.messages(&header).link_info()?;
    if let Some(info) = &link_info
        && let Some(heap_address) = info.fractal_heap_address()
    {
        return build_dense_state(
            section,
            group,
            &header,
            info,
            heap_address,
            order,
            raw_staged,
        );
    }
    build_compact_state(
        section,
        group,
        header,
        link_info.as_ref(),
        order,
        raw_staged,
    )
}

fn build_compact_state(
    section: &ReadSection<'_>,
    group: &Group,
    header: ObjectHeader,
    link_info: Option<&LinkInfoMessage>,
    order: IterationOrder,
    raw_staged: StagedChildren,
) -> Result<LinksState, Error> {
    let offset_width = section.format_widths().offsets;
    match order {
        IterationOrder::CreationOrder => {
            let policy = match link_info {
                Some(info) => CreationOrder::from_link_info(info)?,
                None => CreationOrder::Untracked,
            };
            if policy == CreationOrder::Untracked {
                return Err(Error::CreationOrderNotTracked(super::reported_path(
                    group.path.as_ref(),
                )));
            }
            let (suppressed, staged_links) = collect_staged_overlay(section, &header, raw_staged)?;
            let link_count = header
                .messages
                .iter()
                .filter(|msg| msg.msg_type == MessageType::LINK)
                .count();
            let mut links = Vec::with_capacity(link_count.saturating_add(staged_links.len()));
            for msg in header.messages {
                if msg.msg_type != MessageType::LINK {
                    continue;
                }
                let link = LinkMessageView::parse_prefix(&msg.data, offset_width)?.to_link();
                link.creation_order()
                    .ok_or(FormatError::MissingLinkCreationOrder)?;
                if !suppressed.contains(link.name()) {
                    links.push(link);
                }
            }
            links.sort_by_key(Link::creation_order);
            links.extend(staged_links);
            Ok(LinksState::Ready(links.into_iter()))
        }
        IterationOrder::Name => {
            let (suppressed, staged_links) = collect_staged_overlay(section, &header, raw_staged)?;
            if staged_links.is_empty() && suppressed.is_empty() {
                let mut bodies = extract_compact_link_bodies(header);
                for body in &bodies {
                    LinkMessage::name_bytes(body)?;
                }
                bodies.sort_by(|left, right| {
                    LinkMessage::name_bytes(left)
                        .ok()
                        .cmp(&LinkMessage::name_bytes(right).ok())
                });
                Ok(LinksState::Compact {
                    bodies: bodies.into_iter(),
                    staged: Vec::new().into_iter(),
                    suppressed,
                    offset_width,
                })
            } else {
                let link_count = header
                    .messages
                    .iter()
                    .filter(|msg| msg.msg_type == MessageType::LINK)
                    .count();
                let mut links = Vec::with_capacity(link_count.saturating_add(staged_links.len()));
                for msg in header.messages {
                    if msg.msg_type != MessageType::LINK {
                        continue;
                    }
                    let link = LinkMessageView::parse_prefix(&msg.data, offset_width)?.to_link();
                    if !suppressed.contains(link.name()) {
                        links.push(link);
                    }
                }
                links.extend(staged_links);
                links.sort_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
                Ok(LinksState::Ready(links.into_iter()))
            }
        }
        IterationOrder::Native => {
            let (suppressed, staged_links) = collect_staged_overlay(section, &header, raw_staged)?;
            let bodies = extract_compact_link_bodies(header);
            Ok(LinksState::Compact {
                bodies: bodies.into_iter(),
                staged: staged_links.into_iter(),
                suppressed,
                offset_width,
            })
        }
    }
}

fn build_dense_state(
    section: &ReadSection<'_>,
    group: &Group,
    header: &ObjectHeader,
    link_info: &LinkInfoMessage,
    heap_address: RelativeAddress,
    order: IterationOrder,
    raw_staged: StagedChildren,
) -> Result<LinksState, Error> {
    match order {
        IterationOrder::CreationOrder => {
            let policy = CreationOrder::from_link_info(link_info)?;
            match policy {
                CreationOrder::Untracked => Err(Error::CreationOrderNotTracked(
                    super::reported_path(group.path.as_ref()),
                )),
                CreationOrder::Indexed => {
                    let btree_address = link_info
                        .creation_order_index()
                        .defined_address()
                        .ok_or(FormatError::MissingDenseLinkCreationOrderIndex)?;
                    let (suppressed, staged_links) =
                        collect_staged_overlay(section, header, raw_staged)?;
                    let cursor = section.open_dense_link_cursor(
                        heap_address,
                        btree_address,
                        DenseLinkIndexKind::CreationOrder,
                    )?;
                    Ok(LinksState::Dense {
                        cursor: Box::new(cursor),
                        staged: staged_links.into_iter(),
                        suppressed,
                        require_creation_order: true,
                        cursor_exhausted: false,
                    })
                }
                CreationOrder::Tracked => {
                    let btree_address = link_info
                        .btree_name_index_address()
                        .ok_or(FormatError::MissingDenseLinkNameIndex)?;
                    let (suppressed, staged_links) =
                        collect_staged_overlay(section, header, raw_staged)?;
                    let mut cursor = section.open_dense_link_cursor(
                        heap_address,
                        btree_address,
                        DenseLinkIndexKind::Name,
                    )?;
                    let mut links = Vec::new();
                    while let Some(link) = section.next_dense_link(&mut cursor)? {
                        link.creation_order()
                            .ok_or(FormatError::MissingLinkCreationOrder)?;
                        if !suppressed.contains(link.name()) {
                            links.push(link);
                        }
                    }
                    links.sort_by_key(Link::creation_order);
                    links.extend(staged_links);
                    Ok(LinksState::Ready(links.into_iter()))
                }
            }
        }
        IterationOrder::Name => {
            let btree_address = link_info
                .btree_name_index_address()
                .ok_or(FormatError::MissingDenseLinkNameIndex)?;
            let (suppressed, staged_links) = collect_staged_overlay(section, header, raw_staged)?;
            let mut cursor = section.open_dense_link_cursor(
                heap_address,
                btree_address,
                DenseLinkIndexKind::Name,
            )?;
            let mut links = Vec::new();
            while let Some(link) = section.next_dense_link(&mut cursor)? {
                if !suppressed.contains(link.name()) {
                    links.push(link);
                }
            }
            links.extend(staged_links);
            links.sort_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
            Ok(LinksState::Ready(links.into_iter()))
        }
        IterationOrder::Native => {
            let btree_address = link_info
                .btree_name_index_address()
                .ok_or(FormatError::MissingDenseLinkNameIndex)?;
            let (suppressed, staged_links) = collect_staged_overlay(section, header, raw_staged)?;
            let cursor = section.open_dense_link_cursor(
                heap_address,
                btree_address,
                DenseLinkIndexKind::Name,
            )?;
            Ok(LinksState::Dense {
                cursor: Box::new(cursor),
                staged: staged_links.into_iter(),
                suppressed,
                require_creation_order: false,
                cursor_exhausted: false,
            })
        }
    }
}

fn collect_staged_overlay(
    section: &ReadSection<'_>,
    header: &ObjectHeader,
    raw_staged: StagedChildren,
) -> Result<(BTreeSet<LinkName>, Vec<Link>), Error> {
    let mut suppressed = BTreeSet::new();
    let mut staged_links = Vec::with_capacity(raw_staged.len());
    for child in raw_staged {
        let link_name = LinkName::new(&child.name)?;
        let target = child.target.to_link_target();
        if child.replaces_link {
            suppressed.insert(link_name.clone());
            staged_links.push(staged_link(link_name, target));
        } else if section
            .find_group_link(header, link_name.as_bytes())?
            .is_none()
        {
            staged_links.push(staged_link(link_name, target));
        }
    }
    Ok((suppressed, staged_links))
}

fn extract_compact_link_bodies(header: ObjectHeader) -> Vec<Vec<u8>> {
    header
        .messages
        .into_iter()
        .filter(|msg| msg.msg_type == MessageType::LINK)
        .map(|msg| msg.data)
        .collect()
}

fn next_stored_v1_link(
    file: &FileInner,
    epoch: LinkEpoch,
    cursor: &mut V1GroupLinkCursor,
    suppressed: &BTreeSet<LinkName>,
) -> Result<Option<Link>, Error> {
    loop {
        let stored = file.try_with_read_section(|section| {
            epoch.require_in_section(section)?;
            Ok(section.next_v1_link(cursor)?)
        })?;
        match stored {
            Some(link) if suppressed.contains(link.name()) => {}
            other => return Ok(other),
        }
    }
}
