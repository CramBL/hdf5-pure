use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use hdf5_pure_core::__private as core_private;
use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::{
    BaseAddress, CharacterSet, FormatError, Link, LinkTarget as CoreLinkTarget, OffsetWidth,
    PhysicalAddress, RelativeAddress,
};
use hdf5_pure_format::__private::BTreeV1NodeHeader;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::LinkStorageError;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::Narrow as _;
use hdf5_pure_format::__private::OwnedLink;
use hdf5_pure_format::__private::OwnedLinkTarget;
use hdf5_pure_format::__private::SymbolTableEntry;
use hdf5_pure_format::__private::SymbolTableMessage;
use rstest::rstest;
use test_util::btree::v1 as btree_v1;
use test_util::image::Image;
use test_util::local_heap;
use test_util::symbol_table;
use test_util::widths::Widths;
use test_util_io::{FailRule, FailingReadAt};

use super::read::{self, CACHED_GROUP, LinkRef, SYMBOLIC_LINK};
use super::*;
use crate::address::{AddressMap, ImageFormat};
use crate::object_path::PathComponent;
use crate::placed_source::PlacedSource;
use crate::view::{PhysicalBytes, PhysicalView};

#[derive(Clone, Copy, Debug)]
enum DataSegment {
    FollowsHeader,
    AtTheEnd,
}

#[derive(Clone, Copy, Debug)]
enum Child {
    Uncached(&'static str, u64),
    CachedGroup(&'static str, u64),
    Soft(&'static str, &'static str),
}

impl Child {
    fn name(self) -> &'static str {
        match self {
            Self::Uncached(name, _) | Self::CachedGroup(name, _) | Self::Soft(name, _) => name,
        }
    }

    fn soft_target(self) -> Option<&'static str> {
        match self {
            Self::Uncached(..) | Self::CachedGroup(..) => None,
            Self::Soft(_, target) => Some(target),
        }
    }

    fn link_target(self) -> LinkTarget {
        match self {
            Self::Uncached(_, address) | Self::CachedGroup(_, address) => LinkTarget::Hard {
                object_header_address: RelativeAddress::new(address),
            },
            Self::Soft(_, target) => LinkTarget::soft(String::from(target)),
        }
    }

    fn link(self) -> (String, LinkTarget) {
        (String::from(self.name()), self.link_target())
    }

    fn owned_link(self) -> OwnedLink {
        let target = match self {
            Self::Uncached(_, address) | Self::CachedGroup(_, address) => OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(address),
            },
            Self::Soft(_, target) => OwnedLinkTarget::soft(target.as_bytes().to_vec()),
        };
        OwnedLink::new(
            self.name().as_bytes().to_vec(),
            CharacterSet::Ascii,
            target,
            None,
        )
        .unwrap()
    }

    fn entry(
        self,
        widths: Widths,
        name_offset: u64,
        target_offset: impl FnOnce() -> u64,
    ) -> symbol_table::Entry {
        match self {
            Self::Uncached(_, address) => symbol_table::Entry::new(name_offset, address),
            Self::CachedGroup(_, address) => symbol_table::Entry {
                cache_type: CACHED_GROUP,
                ..symbol_table::Entry::new(name_offset, address)
            },
            Self::Soft(..) => {
                let mut scratch_pad = [0; symbol_table::SCRATCH_PAD];
                scratch_pad[..4]
                    .copy_from_slice(&u32::try_from(target_offset()).unwrap().to_le_bytes());
                symbol_table::Entry {
                    cache_type: SYMBOLIC_LINK,
                    scratch_pad,
                    ..symbol_table::Entry::new(name_offset, u64::MAX >> (64 - 8 * widths.offset))
                }
            }
        }
    }
}

struct Group {
    bytes: Vec<u8>,
    message: SymbolTableMessage,
    heap_header_len: usize,
    data_segment: (u64, usize),
    btree: (u64, usize),
    nodes: Vec<(u64, usize)>,
}

impl Group {
    fn file(&self, base: u64) -> Vec<u8> {
        let mut file = vec![0; usize::try_from(base).unwrap()];
        file.extend_from_slice(&self.bytes);
        file
    }

    fn set_entry_field(&mut self, entry: usize, field_at: usize, value: u32) {
        let at = usize::try_from(self.nodes[0].0).unwrap()
            + symbol_table::NODE_PREFIX
            + entry * symbol_table::Entry::encoded_len(Widths::EIGHT)
            + field_at;
        test_util::bytes::set_uint_at(&mut self.bytes, at, 4, value.into());
    }

    fn reads(&self, base: u64, widths: Widths) -> Vec<(u64, usize)> {
        let Self {
            bytes: _,
            message: _,
            heap_header_len,
            data_segment,
            btree: (btree_at, btree_len),
            nodes,
        } = self;
        [
            (0, *heap_header_len),
            *data_segment,
            (
                *btree_at,
                BTreeV1NodeHeader::encoded_len(
                    OffsetWidth::try_from(u8::try_from(widths.offset).unwrap()).unwrap(),
                ),
            ),
            (*btree_at, *btree_len),
        ]
        .into_iter()
        .chain(
            nodes
                .iter()
                .flat_map(|&(at, len)| [(at, 8), (at + 8, len - 8)]),
        )
        .map(|(at, len)| (base + at, len))
        .collect()
    }
}

fn group(nodes: &[&[Child]], widths: Widths, data_segment: DataSegment) -> Group {
    let children: Vec<Child> = nodes
        .iter()
        .flat_map(|children| children.iter().copied())
        .collect();
    let names: Vec<&str> = core::iter::once("")
        .chain(children.iter().map(|child| child.name()))
        .chain(children.iter().filter_map(|child| child.soft_target()))
        .collect();
    let segment = local_heap::Segment::of_names(0, &names);
    let header_len = local_heap::header_len(widths);
    let mut image = Image::new();
    image.place(0, &vec![0; header_len]);
    if matches!(data_segment, DataSegment::FollowsHeader) {
        image.append(&segment.bytes);
    }

    let btree = |keys: &[u64], node_addresses: &[u64]| {
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, keys, node_addresses, widths)
    };
    let btree_len = btree(&vec![0; nodes.len() + 1], &vec![0; nodes.len()]).len();
    let btree_at = image.append_aligned(&vec![0; btree_len], 8);

    let mut name_offsets = (1..=children.len()).map(|index| segment.offset_of(index));
    let mut target_offsets =
        (children.len() + 1..names.len()).map(|index| segment.offset_of(index));
    let mut keys = vec![0];
    let nodes: Vec<(u64, usize)> = nodes
        .iter()
        .map(|children| {
            let entries: Vec<_> = children
                .iter()
                .map(|child| {
                    child.entry(widths, name_offsets.next().unwrap(), || {
                        target_offsets.next().unwrap()
                    })
                })
                .collect();
            keys.push(entries.last().map_or(0, |entry| entry.link_name_offset));
            let node = symbol_table::node(&entries, widths);
            (image.append_aligned(&node, 8) as u64, node.len())
        })
        .collect();
    image.place(
        btree_at,
        &btree(&keys, &nodes.iter().map(|&(at, _)| at).collect::<Vec<_>>()),
    );

    let segment_at = match data_segment {
        DataSegment::FollowsHeader => header_len,
        DataSegment::AtTheEnd => image.append_aligned(&segment.bytes, 8),
    } as u64;
    image.place(
        0,
        &local_heap::Segment::of_names(segment_at, &names).header(widths),
    );
    Group {
        bytes: image.build(),
        message: SymbolTableMessage {
            btree_address: RelativeAddress::new(btree_at as u64),
            local_heap_address: RelativeAddress::ZERO,
        },
        heap_header_len: header_len,
        data_segment: (segment_at, segment.bytes.len()),
        btree: (btree_at as u64, btree_len),
        nodes,
    }
}

fn format_widths(Widths { offset, length }: Widths) -> FormatWidths {
    FormatWidths::from_sizes(offset.try_into().unwrap(), length.try_into().unwrap()).unwrap()
}

fn addresses(base: u64) -> AddressMap {
    AddressMap::from_effective_base(BaseAddress::new(base))
}

fn k(k: u16) -> Option<NonZeroU16> {
    NonZeroU16::new(k)
}

fn listed(entries: Vec<GroupEntry>) -> Vec<(String, RelativeAddress)> {
    entries
        .into_iter()
        .map(|entry| (entry.name, entry.object_header_address))
        .collect()
}

fn hard_children(nodes: &[&[Child]]) -> Vec<(String, RelativeAddress)> {
    nodes
        .iter()
        .flat_map(|children| children.iter())
        .filter_map(|child| match *child {
            Child::Uncached(name, address) | Child::CachedGroup(name, address) => {
                Some((String::from(name), RelativeAddress::new(address)))
            }
            Child::Soft(..) => None,
        })
        .collect()
}

fn read_both(
    group: &Group,
    widths: Widths,
    base: u64,
    group_leaf_node_k: Option<NonZeroU16>,
) -> [Result<Vec<(String, RelativeAddress)>, FormatError>; 2] {
    let widths = format_widths(widths);
    [
        resolve_v1_group_entries_from_bytes(
            PhysicalBytes::new(&group.file(base), addresses(base)),
            &group.message,
            widths,
            group_leaf_node_k,
        )
        .map(listed),
        resolve_v1_group_entries(
            PlacedSource::new(base, group.bytes.clone()).physical(widths),
            &group.message,
            group_leaf_node_k,
        )
        .map(listed),
    ]
}

fn read_links_both(
    group: &Group,
    widths: Widths,
    base: u64,
) -> [Result<Vec<(String, LinkTarget)>, FormatError>; 2] {
    let widths = format_widths(widths);
    let mut buffered = Vec::new();
    let mut streaming = Vec::new();
    [
        read::visit_v1_group_links_from_bytes(
            PhysicalBytes::new(&group.file(base), addresses(base)),
            &group.message,
            widths,
            k(2),
            |link| {
                buffered.push(owned(link)?);
                Ok(())
            },
        )
        .map(|()| buffered),
        read::visit_v1_group_links(
            PlacedSource::new(base, group.bytes.clone()).physical(widths),
            &group.message,
            k(2),
            |link| {
                streaming.push(owned(link)?);
                Ok(())
            },
        )
        .map(|()| streaming),
    ]
}

fn owned(link: LinkRef<'_>) -> Result<(String, LinkTarget), FormatError> {
    Ok((String::from(link.name), link.target.to_link_target()?))
}

fn look_up_both(
    group: &Group,
    widths: Widths,
    base: u64,
    name: &str,
) -> [Result<Option<LinkTarget>, FormatError>; 2] {
    let widths = format_widths(widths);
    let name = PathComponent::new(name).unwrap();
    [
        find_link_from_bytes(
            PhysicalBytes::new(&group.file(base), addresses(base)),
            &group.message,
            widths,
            k(2),
            name,
        ),
        find_link(
            PlacedSource::new(base, group.bytes.clone()).physical(widths),
            &group.message,
            k(2),
            name,
        ),
    ]
}

fn owned_links_both(
    group: &Group,
    widths: Widths,
    base: u64,
) -> [Result<Vec<OwnedLink>, LinkStorageError>; 2] {
    let widths = format_widths(widths);
    [
        resolve_v1_group_links_from_bytes(
            PhysicalBytes::new(&group.file(base), addresses(base)),
            &group.message,
            widths,
            k(2),
        ),
        resolve_v1_group_links(
            PlacedSource::new(base, group.bytes.clone()).physical(widths),
            &group.message,
            k(2),
        ),
    ]
}

fn owned_links(nodes: &[&[Child]]) -> Vec<OwnedLink> {
    nodes
        .iter()
        .flat_map(|children| children.iter())
        .map(|child| child.owned_link())
        .collect()
}

#[track_caller]
fn assert_the_listings_and_the_lookup_reject(group: &Group, name: &str, expected: &FormatError) {
    assert_eq!(
        read_links_both(group, Widths::EIGHT, 0),
        [Err(expected.clone()), Err(expected.clone())]
    );
    assert_eq!(
        read_both(group, Widths::EIGHT, 0, k(2)),
        [Err(expected.clone()), Err(expected.clone())]
    );
    assert_eq!(
        look_up_both(group, Widths::EIGHT, 0, name),
        [Err(expected.clone()), Err(expected.clone())]
    );
    let expected = LinkStorageError::Format(expected.clone());
    assert_eq!(
        owned_links_both(group, Widths::EIGHT, 0),
        [Err(expected.clone()), Err(expected)]
    );
}

#[rstest]
#[case::uncached(Child::Uncached("data", 0x1000))]
#[case::cached_group(Child::CachedGroup("group", 0x2000))]
#[case::absolute_soft_link(Child::Soft("absolute", "/group/data"))]
#[case::relative_soft_link(Child::Soft("relative", "data"))]
#[case::dangling_soft_link(Child::Soft("dangling", "missing"))]
fn both_readers_read_each_link_as_its_typed_record(
    #[case] child: Child,
    #[values(Widths::new(2, 2), Widths::FOUR, Widths::new(8, 2), Widths::EIGHT)] widths: Widths,
    #[values(0, 512)] base: u64,
) {
    let nodes: &[&[Child]] = &[&[child, Child::Uncached("sibling", 0x300)]];
    let group = group(nodes, widths, DataSegment::AtTheEnd);
    let expected = vec![child.link(), Child::Uncached("sibling", 0x300).link()];
    assert_eq!(
        read_links_both(&group, widths, base),
        [Ok(expected.clone()), Ok(expected)]
    );
    let expected = Some(child.link_target());
    assert_eq!(
        look_up_both(&group, widths, base, child.name()),
        [Ok(expected.clone()), Ok(expected)]
    );
    let expected = hard_children(nodes);
    assert_eq!(
        read_both(&group, widths, base, k(2)),
        [Ok(expected.clone()), Ok(expected)]
    );
    let expected = owned_links(nodes);
    assert_eq!(
        owned_links_both(&group, widths, base),
        [Ok(expected.clone()), Ok(expected)]
    );
}

#[rstest]
fn resolving_the_links_rejects_a_hard_link_to_the_undefined_address(
    #[values(Widths::new(2, 2), Widths::FOUR, Widths::EIGHT)] widths: Widths,
) {
    let undefined = u64::MAX >> (64 - 8 * widths.offset);
    let group = group(
        &[&[
            Child::Uncached("child", 0x100),
            Child::Uncached("undefined", undefined),
        ]],
        widths,
        DataSegment::FollowsHeader,
    );
    assert_eq!(
        owned_links_both(&group, widths, 0),
        [
            Err(LinkStorageError::UndefinedAddress),
            Err(LinkStorageError::UndefinedAddress)
        ]
    );
}

#[rstest]
#[case::first_unknown_type(3)]
#[case::maximum_cache_type(u32::MAX)]
fn every_read_rejects_an_unknown_symbol_table_cache_type(#[case] cache_type: u32) {
    let mut group = group(
        &[&[
            Child::Uncached("child", 0x100),
            Child::Uncached("other", 0x200),
        ]],
        Widths::EIGHT,
        DataSegment::FollowsHeader,
    );
    group.set_entry_field(
        1,
        symbol_table::Entry::cache_type_at(Widths::EIGHT),
        cache_type,
    );
    assert_the_listings_and_the_lookup_reject(
        &group,
        "other",
        &FormatError::InvalidSymbolTableCacheType(cache_type),
    );
    assert_the_sibling_lookup_succeeds(&group);
}

#[rstest]
#[case::at_the_end_of_the_data_segment(None)]
#[case::maximum_offset(Some(u32::MAX))]
fn a_soft_link_value_outside_the_local_heap_is_rejected_where_it_is_read(
    #[case] offset: Option<u32>,
) {
    let mut group = group(
        &[&[
            Child::Uncached("child", 0x100),
            Child::Soft("soft", "/child"),
        ]],
        Widths::EIGHT,
        DataSegment::FollowsHeader,
    );
    let data_segment_size = group.data_segment.1.to_u64();
    let offset = offset.unwrap_or(u32::try_from(data_segment_size).unwrap());
    group.set_entry_field(
        1,
        symbol_table::Entry::scratch_pad_at(Widths::EIGHT),
        offset,
    );
    assert_the_listings_and_the_lookup_reject(
        &group,
        "soft",
        &FormatError::InvalidLocalHeapNameOffset {
            offset: offset.into(),
            data_segment_size,
        },
    );
    assert_the_sibling_lookup_succeeds(&group);
}

#[test]
fn a_soft_link_value_that_is_not_utf8_is_rejected_where_it_is_read() {
    let mut group = group(
        &[&[
            Child::Uncached("child", 0x100),
            Child::Soft("soft", "/child"),
        ]],
        Widths::EIGHT,
        DataSegment::FollowsHeader,
    );
    let segment_at = usize::try_from(group.data_segment.0).unwrap();
    let value_at =
        test_util::bytes::find_signature(&group.bytes[segment_at..], b"/child\0").unwrap();
    let value = segment_at + value_at..segment_at + value_at + "/child".len();
    group.bytes[value.start + 1] = 0xFF;
    let source = core::str::from_utf8(&group.bytes[value]).unwrap_err();
    assert_eq!(source.valid_up_to(), 1);
    assert_the_listings_and_the_lookup_reject(
        &group,
        "soft",
        &FormatError::InvalidLocalHeapName {
            offset: value_at.to_u64(),
            source,
        },
    );
    assert_the_sibling_lookup_succeeds(&group);
}

#[track_caller]
fn assert_the_sibling_lookup_succeeds(group: &Group) {
    let hard = Some(Child::Uncached("child", 0x100).link_target());
    assert_eq!(
        look_up_both(group, Widths::EIGHT, 0, "child"),
        [Ok(hard.clone()), Ok(hard)]
    );
}

const CHILDREN: &[Child] = &[
    Child::Uncached("alpha", 0x1000),
    Child::CachedGroup("beta", 0x2000),
];

const THREE_NODES: &[&[Child]] = &[
    &[
        Child::Uncached("a", 0x100),
        Child::Uncached("b", 0x200),
        Child::CachedGroup("c", 0x300),
        Child::Uncached("d", 0x400),
    ],
    &[Child::Uncached("e", 0x500), Child::Uncached("f", 0x600)],
    &[
        Child::CachedGroup("g", 0x700),
        Child::Soft("s", "/a"),
        Child::Uncached("h", 0x800),
        Child::Uncached("i", 0x900),
    ],
];

#[rstest]
fn both_readers_list_every_child(
    #[values(
        Widths::new(2, 2),
        Widths::new(2, 8),
        Widths::FOUR,
        Widths::new(8, 2),
        Widths::EIGHT
    )]
    widths: Widths,
    #[values(0, 512)] base: u64,
    #[values(DataSegment::FollowsHeader, DataSegment::AtTheEnd)] data_segment: DataSegment,
    #[values(&[CHILDREN][..], THREE_NODES)] nodes: &[&[Child]],
) {
    let group = group(nodes, widths, data_segment);
    let expected = hard_children(nodes);
    assert_eq!(
        read_both(&group, widths, base, k(2)),
        [Ok(expected.clone()), Ok(expected)]
    );
}

#[rstest]
fn the_streaming_reader_reads_the_heap_header_its_data_segment_and_each_node(
    #[values(0, 512, 5 << 32)] base: u64,
    #[values(DataSegment::FollowsHeader, DataSegment::AtTheEnd)] data_segment: DataSegment,
) {
    let group = group(THREE_NODES, Widths::EIGHT, data_segment);
    let source = PlacedSource::new(base, group.bytes.clone());
    let entries = resolve_v1_group_entries(
        source.physical(format_widths(Widths::EIGHT)),
        &group.message,
        k(2),
    )
    .unwrap();
    assert_eq!(listed(entries), hard_children(THREE_NODES));
    assert_eq!(source.reads.into_inner(), group.reads(base, Widths::EIGHT));
}

#[rstest]
#[case::data_segment(DataSegment::AtTheEnd)]
#[case::node(DataSegment::FollowsHeader)]
fn a_structure_past_the_end_of_the_file_is_rejected(#[case] data_segment: DataSegment) {
    let mut group = group(&[CHILDREN], Widths::EIGHT, data_segment);
    let (at, len) = match data_segment {
        DataSegment::AtTheEnd => group.data_segment,
        DataSegment::FollowsHeader => group.nodes[0],
    };
    assert_eq!(usize::try_from(at).unwrap() + len, group.bytes.len());
    let end = usize::try_from(at).unwrap() + len;
    group.bytes.truncate(end - 1);
    let expected = Err(FormatError::UnexpectedSourceEof {
        expected: end.to_u64(),
        available: (end - 1).to_u64(),
    });
    assert_eq!(
        read_both(&group, Widths::EIGHT, 0, k(2)),
        [expected.clone(), expected]
    );
}

#[rstest]
#[case::heap_signature(0, b'X', FormatError::InvalidLocalHeapSignature)]
#[case::heap_version(4, 1, FormatError::InvalidLocalHeapVersion(1))]
fn a_malformed_local_heap_is_rejected(
    #[case] at: usize,
    #[case] byte: u8,
    #[case] expected: FormatError,
) {
    let mut group = group(&[CHILDREN], Widths::EIGHT, DataSegment::FollowsHeader);
    group.bytes[at] = byte;
    assert_eq!(
        read_both(&group, Widths::EIGHT, 0, k(2)),
        [Err(expected.clone()), Err(expected)]
    );
}

#[rstest]
#[case::signature(0, b'X', FormatError::InvalidSymbolTableNodeSignature)]
#[case::version(4, 2, FormatError::InvalidSymbolTableNodeVersion(2))]
#[case::symbols(6, 5, FormatError::InvalidSymbolTableNodeSymbolCount { symbols: 5, capacity: 4 })]
fn a_malformed_symbol_table_node_is_rejected(
    #[case] at: usize,
    #[case] byte: u8,
    #[case] expected: FormatError,
) {
    let mut group = group(THREE_NODES, Widths::EIGHT, DataSegment::FollowsHeader);
    let node_at = usize::try_from(group.nodes[1].0).unwrap();
    group.bytes[node_at + at] = byte;
    assert_eq!(
        read_both(&group, Widths::EIGHT, 0, k(2)),
        [Err(expected.clone()), Err(expected)]
    );
}

#[rstest]
#[case::at_capacity(k(2), Ok(hard_children(THREE_NODES)))]
#[case::above_capacity(
    k(1),
    Err(FormatError::InvalidSymbolTableNodeSymbolCount { symbols: 4, capacity: 2 })
)]
#[case::unknown_capacity(None, Ok(hard_children(THREE_NODES)))]
fn a_node_holds_at_most_twice_the_group_leaf_node_k(
    #[case] group_leaf_node_k: Option<NonZeroU16>,
    #[case] expected: Result<Vec<(String, RelativeAddress)>, FormatError>,
) {
    let group = group(THREE_NODES, Widths::EIGHT, DataSegment::FollowsHeader);
    assert_eq!(
        read_both(&group, Widths::EIGHT, 0, group_leaf_node_k),
        [expected.clone(), expected]
    );
}

#[rstest]
#[case::past_the_data_segment(15, FormatError::InvalidLocalHeapNameOffset {
    offset: 15,
    data_segment_size: 15,
})]
#[case::without_a_terminator(12, FormatError::UnterminatedLocalHeapName { offset: 12 })]
fn a_name_that_runs_past_the_data_segment_is_rejected(
    #[case] offset: u64,
    #[case] expected: FormatError,
) {
    let mut group = group(&[CHILDREN], Widths::EIGHT, DataSegment::AtTheEnd);
    let (segment_at, len) = group.data_segment;
    let segment_at = usize::try_from(segment_at).unwrap();
    group.bytes.splice(segment_at + len.., *b"xyz");
    test_util::bytes::set_uint_at(&mut group.bytes, 8, 8, 15);
    let node_at = usize::try_from(group.nodes[0].0).unwrap();
    test_util::bytes::set_uint_at(&mut group.bytes, node_at + 8, 8, offset);
    assert_eq!(
        read_both(&group, Widths::EIGHT, 0, k(2)),
        [Err(expected.clone()), Err(expected)]
    );
}

#[rstest]
#[case::heap_header(0)]
#[case::data_segment(1)]
#[case::node_prefix(4)]
#[case::node_entries(5)]
fn a_failed_read_reports_the_source_error(#[case] failing_read: usize) {
    let group = group(&[CHILDREN], Widths::EIGHT, DataSegment::AtTheEnd);
    let (offset, length) = group.reads(512, Widths::EIGHT)[failing_read];
    let source = FailingReadAt::with_source_error(
        PlacedSource::new(512, group.bytes.clone()),
        FailRule::ExactRange(offset, length),
        "injected read failure",
    )
    .metadata_only();
    assert_eq!(
        resolve_v1_group_entries(
            PhysicalView::with_format(
                &source,
                ImageFormat::new(format_widths(Widths::EIGHT), addresses(512)),
            ),
            &group.message,
            k(2),
        )
        .unwrap_err(),
        FormatError::Source(String::from("injected read failure"))
    );
}

#[rstest]
#[case::soft_link(&[
    Child::Uncached("data", 0x1000),
    Child::Soft("pointer", "data"),
    Child::CachedGroup("group", 0x2000),
])]
#[case::hard_links_only(CHILDREN)]
fn the_listing_passes_over_symbolic_links_and_resolving_the_links_includes_them(
    #[case] children: &[Child],
) {
    let group = group(&[children], Widths::EIGHT, DataSegment::FollowsHeader);
    let expected = hard_children(&[children]);
    assert_eq!(
        read_both(&group, Widths::EIGHT, 0, k(2)),
        [Ok(expected.clone()), Ok(expected)]
    );
    let expected = owned_links(&[children]);
    assert_eq!(
        owned_links_both(&group, Widths::EIGHT, 0),
        [Ok(expected.clone()), Ok(expected)]
    );
}

#[rstest]
fn resolving_with_storage_collects_heap_btree_and_snod_ranges_across_widths(
    #[values(Widths::new(2, 2), Widths::FOUR, Widths::new(4, 8), Widths::EIGHT)] widths: Widths,
    #[values(0, 512)] base: u64,
    #[values(DataSegment::FollowsHeader, DataSegment::AtTheEnd)] segment: DataSegment,
) {
    let nodes: &[&[Child]] = &[
        &[
            Child::Uncached("alpha", 0x1000),
            Child::Soft("alias", "alpha"),
        ],
        &[Child::CachedGroup("beta", 0x2000)],
    ];
    let group = group(nodes, widths, segment);
    let fmt_widths = format_widths(widths);
    let expected_ranges = vec![
        FileRange::new(
            PhysicalAddress::new(base + group.message.local_heap_address.get()),
            group.heap_header_len.to_u64(),
        )
        .unwrap(),
        FileRange::new(
            PhysicalAddress::new(base + group.data_segment.0),
            group.data_segment.1.to_u64(),
        )
        .unwrap(),
        FileRange::new(
            PhysicalAddress::new(base + group.btree.0),
            group.btree.1.to_u64(),
        )
        .unwrap(),
        FileRange::new(
            PhysicalAddress::new(base + group.nodes[0].0),
            group.nodes[0].1.to_u64(),
        )
        .unwrap(),
        FileRange::new(
            PhysicalAddress::new(base + group.nodes[1].0),
            group.nodes[1].1.to_u64(),
        )
        .unwrap(),
    ];

    let (entries_bytes, storage_bytes) = resolve_v1_group_entries_with_storage_from_bytes(
        PhysicalBytes::new(&group.file(base), addresses(base)),
        &group.message,
        fmt_widths,
        k(2),
    )
    .unwrap();
    let (entries_src, storage_src) = resolve_v1_group_entries_with_storage(
        PlacedSource::new(base, group.bytes.clone()).physical(fmt_widths),
        &group.message,
        k(2),
    )
    .unwrap();
    assert_eq!(listed(entries_bytes), hard_children(nodes));
    assert_eq!(listed(entries_src), hard_children(nodes));
    assert_eq!(storage_bytes, expected_ranges);
    assert_eq!(storage_src, expected_ranges);

    let (links_bytes, link_storage_bytes) = resolve_v1_group_links_with_storage_from_bytes(
        PhysicalBytes::new(&group.file(base), addresses(base)),
        &group.message,
        fmt_widths,
        k(2),
    )
    .unwrap();
    let (links_src, link_storage_src) = resolve_v1_group_links_with_storage(
        PlacedSource::new(base, group.bytes.clone()).physical(fmt_widths),
        &group.message,
        k(2),
    )
    .unwrap();
    assert_eq!(links_bytes, owned_links(nodes));
    assert_eq!(links_src, owned_links(nodes));
    assert_eq!(link_storage_bytes, expected_ranges);
    assert_eq!(link_storage_src, expected_ranges);
}

#[rstest]
fn locating_entry_reports_exact_tail_range_for_hard_links_and_distinguishes_soft_and_missing(
    #[values(Widths::new(2, 2), Widths::FOUR, Widths::new(4, 8), Widths::EIGHT)] widths: Widths,
    #[values(0, 512)] base: u64,
) {
    let nodes: &[&[Child]] = &[
        &[
            Child::Uncached("alpha", 0x1000),
            Child::Soft("alias", "alpha"),
        ],
        &[Child::CachedGroup("beta", 0x2000)],
    ];
    let group = group(nodes, widths, DataSegment::FollowsHeader);
    let fmt_widths = format_widths(widths);
    let tail_offset = SymbolTableEntry::tail_offset(fmt_widths).to_u64();

    let expected_beta = LocatedSymbolTableEntry::Hard(SymbolTableEntryLocation {
        object_header_address: RelativeAddress::new(0x2000),
        cache_type: CACHED_GROUP,
        scratch_pad: [0; 16],
        tail_range: FileRange::new(
            PhysicalAddress::new(
                base + group.nodes[1].0 + symbol_table::NODE_PREFIX.to_u64() + tail_offset,
            ),
            SymbolTableEntry::TAIL_LEN.to_u64(),
        )
        .unwrap(),
    });

    for (name, expected) in [
        ("beta", Some(expected_beta)),
        ("alias", Some(LocatedSymbolTableEntry::Soft)),
        ("missing", None),
    ] {
        let link = PathComponent::new(name).unwrap();
        let from_bytes = locate_v1_group_entry_from_bytes(
            PhysicalBytes::new(&group.file(base), addresses(base)),
            &group.message,
            fmt_widths,
            k(2),
            link,
        )
        .unwrap();
        let from_source = locate_v1_group_entry(
            PlacedSource::new(base, group.bytes.clone()).physical(fmt_widths),
            &group.message,
            k(2),
            link,
        )
        .unwrap();
        assert_eq!(from_bytes, expected);
        assert_eq!(from_source, expected);
    }
}

#[derive(Clone, Debug)]
enum RawChild {
    Uncached(Vec<u8>, u64),
    CachedGroup(Vec<u8>, u64),
    Soft(Vec<u8>, Vec<u8>),
}

impl RawChild {
    fn name(&self) -> &[u8] {
        match self {
            Self::Uncached(name, _) | Self::CachedGroup(name, _) | Self::Soft(name, _) => name,
        }
    }

    fn soft_target(&self) -> Option<&[u8]> {
        match self {
            Self::Uncached(..) | Self::CachedGroup(..) => None,
            Self::Soft(_, target) => Some(target),
        }
    }

    fn entry(
        &self,
        widths: Widths,
        name_offset: u64,
        target_offset: impl FnOnce() -> u64,
    ) -> symbol_table::Entry {
        match *self {
            Self::Uncached(_, address) => symbol_table::Entry::new(name_offset, address),
            Self::CachedGroup(_, address) => symbol_table::Entry {
                cache_type: CACHED_GROUP,
                ..symbol_table::Entry::new(name_offset, address)
            },
            Self::Soft(..) => {
                let mut scratch_pad = [0; symbol_table::SCRATCH_PAD];
                scratch_pad[..4]
                    .copy_from_slice(&u32::try_from(target_offset()).unwrap().to_le_bytes());
                symbol_table::Entry {
                    cache_type: SYMBOLIC_LINK,
                    scratch_pad,
                    ..symbol_table::Entry::new(name_offset, u64::MAX >> (64 - 8 * widths.offset))
                }
            }
        }
    }

    fn core_link(&self) -> Link {
        let name = core_private::link_name_from_bytes(self.name()).unwrap();
        let target = match self {
            Self::Uncached(..) | Self::CachedGroup(..) => CoreLinkTarget::Hard,
            Self::Soft(_, target) => {
                CoreLinkTarget::Soft(core_private::soft_link_from_bytes(target).unwrap())
            }
        };
        core_private::link_from_parts(name, target, None, CharacterSet::Ascii)
    }

    fn link_target(&self) -> LinkTarget {
        match self {
            Self::Uncached(_, address) | Self::CachedGroup(_, address) => LinkTarget::Hard {
                object_header_address: RelativeAddress::new(*address),
            },
            Self::Soft(_, target) => {
                LinkTarget::soft(String::from(core::str::from_utf8(target).unwrap()))
            }
        }
    }
}

struct MultiLevelGroup {
    bytes: Vec<u8>,
    message: SymbolTableMessage,
    depth: usize,
    btree_addresses: Vec<u64>,
    snod_addresses: Vec<u64>,
}

impl MultiLevelGroup {
    fn file(&self, base: u64) -> Vec<u8> {
        let mut file = vec![0; usize::try_from(base).unwrap()];
        file.extend_from_slice(&self.bytes);
        file
    }
}

fn build_multilevel_group(
    snod_groups: &[&[RawChild]],
    btree_fanout: usize,
    widths: Widths,
) -> MultiLevelGroup {
    assert!(btree_fanout >= 1);
    let mut heap_bytes = vec![0u8];
    let mut push_heap_bytes = |raw: &[u8]| -> u64 {
        let offset = heap_bytes.len().to_u64();
        heap_bytes.extend_from_slice(raw);
        heap_bytes.push(0);
        offset
    };

    let header_len = local_heap::header_len(widths);
    let mut image = Image::new();
    image.place(0, &vec![0; header_len]);

    let mut snod_addresses = Vec::new();
    let mut current_level: Vec<(u64, u64, u64)> = Vec::new();
    let mut prev_right_key = 0u64;
    for children in snod_groups {
        let mut entries = Vec::with_capacity(children.len());
        for child in *children {
            let name_offset = push_heap_bytes(child.name());
            let entry = child.entry(widths, name_offset, || {
                push_heap_bytes(child.soft_target().unwrap())
            });
            entries.push(entry);
        }
        let right_key = entries
            .last()
            .map_or(prev_right_key, |entry| entry.link_name_offset);
        let node = symbol_table::node(&entries, widths);
        let addr = image.append_aligned(&node, 8).to_u64();
        snod_addresses.push(addr);
        current_level.push((prev_right_key, right_key, addr));
        prev_right_key = right_key;
    }

    let mut btree_addresses = Vec::new();
    let (btree_root, depth) = if current_level.is_empty() {
        let root_node =
            btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0], &[], widths);
        let root_addr = image.append_aligned(&root_node, 8).to_u64();
        btree_addresses.push(root_addr);
        (root_addr, 1)
    } else {
        let mut level = 0u8;
        loop {
            let mut next_level = Vec::new();
            for chunk in current_level.chunks(btree_fanout) {
                let mut keys = Vec::with_capacity(chunk.len() + 1);
                keys.push(chunk[0].0);
                let mut children = Vec::with_capacity(chunk.len());
                for &(_, right_key, addr) in chunk {
                    keys.push(right_key);
                    children.push(addr);
                }
                let node = btree_v1::node_with_group_keys(
                    btree_v1::NodeType::GROUP,
                    level,
                    &keys,
                    &children,
                    widths,
                );
                let addr = image.append_aligned(&node, 8).to_u64();
                btree_addresses.push(addr);
                next_level.push((chunk[0].0, chunk.last().unwrap().1, addr));
            }
            current_level = next_level;
            if current_level.len() == 1 {
                break (current_level[0].2, usize::from(level) + 1);
            }
            level += 1;
        }
    };

    let segment_at = image.append_aligned(&heap_bytes, 8).to_u64();
    let mut segment = local_heap::Segment::of_names(segment_at, &[]);
    segment.bytes = heap_bytes;
    image.place(0, &segment.header(widths));

    MultiLevelGroup {
        bytes: image.build(),
        message: SymbolTableMessage {
            btree_address: RelativeAddress::new(btree_root),
            local_heap_address: RelativeAddress::ZERO,
        },
        depth,
        btree_addresses,
        snod_addresses,
    }
}

fn sixty_four_children_in_sixteen_snods() -> (Vec<Vec<RawChild>>, MultiLevelGroup) {
    let snods: Vec<Vec<RawChild>> = (0..16)
        .map(|snod_index| {
            (0..4)
                .map(|slot| {
                    let index = snod_index * 4 + slot;
                    let name = format!("item_{index:03}").into_bytes();
                    match index % 5 {
                        0 => RawChild::Soft(name, format!("/target_{index:03}").into_bytes()),
                        1 => RawChild::CachedGroup(name, 0x1000 + (index as u64) * 0x40),
                        _ => RawChild::Uncached(name, 0x1000 + (index as u64) * 0x40),
                    }
                })
                .collect()
        })
        .collect();
    let slices: Vec<&[RawChild]> = snods.iter().map(Vec::as_slice).collect();
    let group = build_multilevel_group(&slices, 3, Widths::EIGHT);
    assert_eq!(group.depth, 3);
    assert_eq!(group.snod_addresses.len(), 16);
    assert_eq!(group.btree_addresses.len(), 9);
    (snods, group)
}

#[rstest]
fn multilevel_lookup_finds_every_present_key_and_reads_only_one_path(#[values(0, 512)] base: u64) {
    let (snods, group) = sixty_four_children_in_sixteen_snods();
    let widths = format_widths(Widths::EIGHT);
    let resident = group.file(base);
    let physical = PhysicalBytes::new(&resident, addresses(base));

    for child in snods.iter().flatten() {
        let name_str = core::str::from_utf8(child.name()).unwrap();
        let component = PathComponent::new(name_str).unwrap();
        let expected_target = Some(child.link_target());
        let expected_link = Some(child.core_link());

        assert_eq!(
            find_link_from_bytes(physical, &group.message, widths, k(2), component).unwrap(),
            expected_target,
            "resident find_link for {name_str}",
        );
        assert_eq!(
            find_v1_group_link_from_bytes(physical, &group.message, widths, k(2), child.name())
                .unwrap(),
            expected_link,
            "resident find_v1_group_link for {name_str}",
        );

        let source = PlacedSource::new(base, group.bytes.clone());
        assert_eq!(
            find_link(source.physical(widths), &group.message, k(2), component).unwrap(),
            expected_target,
            "streaming find_link for {name_str}",
        );
        let reads = source.reads.into_inner();
        assert_eq!(
            reads.len(),
            2 + 2 * group.depth + 2,
            "expected heap(2) + btree(2*depth) + 1 snod(2) reads for {name_str}, got {reads:?}",
        );
        let snod_reads = reads
            .iter()
            .filter(|&&(addr, _)| group.snod_addresses.contains(&(addr - base)))
            .count();
        assert_eq!(snod_reads, 1, "expected 1 SNOD prefix read for {name_str}");
        let btree_reads = reads
            .iter()
            .filter(|&&(addr, _)| group.btree_addresses.contains(&(addr - base)))
            .count();
        assert_eq!(
            btree_reads,
            2 * group.depth,
            "expected 2*depth B-tree reads for {name_str}",
        );

        let link_source = PlacedSource::new(base, group.bytes.clone());
        assert_eq!(
            find_v1_group_link(
                link_source.physical(widths),
                &group.message,
                k(2),
                child.name()
            )
            .unwrap(),
            expected_link,
            "streaming find_v1_group_link for {name_str}",
        );
        assert_eq!(
            link_source.reads.into_inner().len(),
            2 + 2 * group.depth + 2
        );
    }
}

#[rstest]
#[case::before_first("item_00", 1)]
#[case::inside_first_snod("item_001a", 1)]
#[case::between_snods("item_003a", 1)]
#[case::between_internal_subtrees("item_035a", 1)]
#[case::after_last("item_999", 0)]
fn multilevel_lookup_returns_none_for_absent_keys_without_scanning(
    #[case] missing: &str,
    #[case] expected_snod_reads: usize,
) {
    let (_, group) = sixty_four_children_in_sixteen_snods();
    let widths = format_widths(Widths::EIGHT);
    let component = PathComponent::new(missing).unwrap();
    let physical = PhysicalBytes::new(&group.bytes, addresses(0));

    assert_eq!(
        find_link_from_bytes(physical, &group.message, widths, k(2), component).unwrap(),
        None
    );
    assert_eq!(
        find_v1_group_link_from_bytes(physical, &group.message, widths, k(2), missing.as_bytes())
            .unwrap(),
        None
    );

    let source = PlacedSource::new(0, group.bytes.clone());
    assert_eq!(
        find_link(source.physical(widths), &group.message, k(2), component).unwrap(),
        None
    );
    let reads = source.reads.into_inner();
    let snod_reads = reads
        .iter()
        .filter(|&&(addr, _)| group.snod_addresses.contains(&addr))
        .count();
    assert_eq!(snod_reads, expected_snod_reads);
    if expected_snod_reads == 0 {
        assert_eq!(reads.len(), 4);
    } else {
        assert_eq!(reads.len(), 2 + 2 * group.depth + 2);
    }
}

#[test]
fn lookup_at_or_below_root_left_key_returns_none_without_reading_snods() {
    let (_, group) = sixty_four_children_in_sixteen_snods();
    let widths = format_widths(Widths::EIGHT);
    let physical = PhysicalBytes::new(&group.bytes, addresses(0));

    assert_eq!(
        find_v1_group_link_from_bytes(physical, &group.message, widths, k(2), b"").unwrap(),
        None
    );
    let empty_source = PlacedSource::new(0, group.bytes.clone());
    assert_eq!(
        find_v1_group_link(empty_source.physical(widths), &group.message, k(2), b"").unwrap(),
        None
    );
    assert_eq!(empty_source.reads.into_inner().len(), 4);

    let mut image = Image::new();
    let header_len = local_heap::header_len(Widths::EIGHT);
    image.place(0, &vec![0; header_len]);
    let segment_data = local_heap::Segment::of_names(0, &["b", "c", "d"]);
    let snod = symbol_table::node(
        &[
            symbol_table::Entry::new(segment_data.offset_of(1), 0x100),
            symbol_table::Entry::new(segment_data.offset_of(2), 0x200),
        ],
        Widths::EIGHT,
    );
    let snod_at = image.append_aligned(&snod, 8).to_u64();
    let root = btree_v1::node_with_group_keys(
        btree_v1::NodeType::GROUP,
        0,
        &[segment_data.offset_of(0), segment_data.offset_of(2)],
        &[snod_at],
        Widths::EIGHT,
    );
    let root_at = image.append_aligned(&root, 8).to_u64();
    let segment_at = image.append_aligned(&segment_data.bytes, 8).to_u64();
    image.place(
        0,
        &local_heap::Segment::of_names(segment_at, &["b", "c", "d"]).header(Widths::EIGHT),
    );
    let bytes = image.build();
    let message = SymbolTableMessage {
        btree_address: RelativeAddress::new(root_at),
        local_heap_address: RelativeAddress::ZERO,
    };
    let lower_physical = PhysicalBytes::new(&bytes, addresses(0));

    for target in ["a", "b"] {
        let component = PathComponent::new(target).unwrap();
        assert_eq!(
            find_link_from_bytes(lower_physical, &message, widths, k(2), component).unwrap(),
            None
        );
        let source = PlacedSource::new(0, bytes.clone());
        assert_eq!(
            find_link(source.physical(widths), &message, k(2), component).unwrap(),
            None
        );
        assert_eq!(source.reads.into_inner().len(), 4);
    }
}

#[test]
fn lookup_in_empty_group_returns_none() {
    let group = build_multilevel_group(&[], 2, Widths::EIGHT);
    let widths = format_widths(Widths::EIGHT);
    let component = PathComponent::new("anything").unwrap();
    let physical = PhysicalBytes::new(&group.bytes, addresses(0));

    assert_eq!(
        find_link_from_bytes(physical, &group.message, widths, k(2), component).unwrap(),
        None
    );
    assert_eq!(
        find_link(
            PlacedSource::new(0, group.bytes.clone()).physical(widths),
            &group.message,
            k(2),
            component,
        )
        .unwrap(),
        None
    );
    assert_eq!(
        find_v1_group_link_from_bytes(physical, &group.message, widths, k(2), b"anything").unwrap(),
        None
    );
    assert_eq!(
        find_v1_group_link(
            PlacedSource::new(0, group.bytes.clone()).physical(widths),
            &group.message,
            k(2),
            b"anything",
        )
        .unwrap(),
        None
    );

    let mut image = Image::new();
    let header_len = local_heap::header_len(Widths::EIGHT);
    image.place(0, &vec![0; header_len]);
    let segment_at = image.append_aligned(&[], 8).to_u64();
    let mut segment = local_heap::Segment::of_names(segment_at, &[]);
    segment.bytes = Vec::new();
    image.place(0, &segment.header(Widths::EIGHT));
    let root =
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[99], &[], Widths::EIGHT);
    let root_at = image.append_aligned(&root, 8).to_u64();
    let empty_heap_bytes = image.build();
    let empty_heap_msg = SymbolTableMessage {
        btree_address: RelativeAddress::new(root_at),
        local_heap_address: RelativeAddress::ZERO,
    };
    assert_eq!(
        find_link_from_bytes(
            PhysicalBytes::new(&empty_heap_bytes, addresses(0)),
            &empty_heap_msg,
            widths,
            k(2),
            component,
        )
        .unwrap(),
        None
    );
}

#[test]
fn find_v1_group_link_preserves_non_utf8_names_and_soft_targets() {
    let snod0 = [
        RawChild::Uncached(b"alpha".to_vec(), 0x100),
        RawChild::CachedGroup(b"mid\xffname".to_vec(), 0x200),
    ];
    let snod1 = [
        RawChild::Soft(b"soft\xfe".to_vec(), b"/dir/\x80target".to_vec()),
        RawChild::Uncached(b"zeta".to_vec(), 0x300),
    ];
    let group = build_multilevel_group(&[&snod0, &snod1], 2, Widths::EIGHT);
    let widths = format_widths(Widths::EIGHT);
    let physical = PhysicalBytes::new(&group.bytes, addresses(0));

    for child in snod0.iter().chain(snod1.iter()) {
        let expected = Some(child.core_link());
        assert_eq!(
            find_v1_group_link_from_bytes(physical, &group.message, widths, k(2), child.name())
                .unwrap(),
            expected
        );
        assert_eq!(
            find_v1_group_link(
                PlacedSource::new(0, group.bytes.clone()).physical(widths),
                &group.message,
                k(2),
                child.name(),
            )
            .unwrap(),
            expected
        );
    }

    assert_eq!(
        find_v1_group_link_from_bytes(physical, &group.message, widths, k(2), b"mid\xfe").unwrap(),
        None
    );

    let alpha = PathComponent::new("alpha").unwrap();
    let zeta = PathComponent::new("zeta").unwrap();
    assert_eq!(
        find_link_from_bytes(physical, &group.message, widths, k(2), alpha).unwrap(),
        Some(LinkTarget::Hard {
            object_header_address: RelativeAddress::new(0x100),
        })
    );
    assert_eq!(
        find_link(
            PlacedSource::new(0, group.bytes.clone()).physical(widths),
            &group.message,
            k(2),
            zeta,
        )
        .unwrap(),
        Some(LinkTarget::Hard {
            object_header_address: RelativeAddress::new(0x300),
        })
    );
}

#[test]
fn find_v1_group_link_rejects_invalid_matched_entry() {
    let widths = Widths::EIGHT;
    let fmt_widths = format_widths(widths);

    let undefined_group = build_multilevel_group(
        &[&[RawChild::Uncached(b"bad".to_vec(), u64::MAX)]],
        2,
        widths,
    );
    let expected = FormatError::DefinedAddressIsUndefined {
        address: u64::MAX,
        offset_size: 8,
    };
    assert_eq!(
        find_v1_group_link_from_bytes(
            PhysicalBytes::new(&undefined_group.bytes, addresses(0)),
            &undefined_group.message,
            fmt_widths,
            k(2),
            b"bad",
        )
        .unwrap_err(),
        expected
    );
    assert_eq!(
        find_v1_group_link(
            PlacedSource::new(0, undefined_group.bytes.clone()).physical(fmt_widths),
            &undefined_group.message,
            k(2),
            b"bad",
        )
        .unwrap_err(),
        expected
    );

    let empty_soft_group = build_multilevel_group(
        &[&[RawChild::Soft(b"empty_soft".to_vec(), Vec::new())]],
        2,
        widths,
    );
    assert_eq!(
        find_v1_group_link_from_bytes(
            PhysicalBytes::new(&empty_soft_group.bytes, addresses(0)),
            &empty_soft_group.message,
            fmt_widths,
            k(2),
            b"empty_soft",
        )
        .unwrap_err(),
        FormatError::InvalidLinkTarget
    );

    let slash_name_group =
        build_multilevel_group(&[&[RawChild::Uncached(b"a/b".to_vec(), 0x100)]], 2, widths);
    assert_eq!(
        find_v1_group_link_from_bytes(
            PhysicalBytes::new(&slash_name_group.bytes, addresses(0)),
            &slash_name_group.message,
            fmt_widths,
            k(2),
            b"a/b",
        )
        .unwrap_err(),
        FormatError::InvalidLinkNameBytes(b"a/b".to_vec())
    );

    let mut bad_entry_offset = build_multilevel_group(
        &[&[RawChild::Uncached(b"entry".to_vec(), 0x100)]],
        2,
        widths,
    );
    let snod_at = usize::try_from(bad_entry_offset.snod_addresses[0]).unwrap();
    test_util::bytes::set_uint_at(&mut bad_entry_offset.bytes, snod_at + 8, 8, 999);
    assert_eq!(
        find_v1_group_link_from_bytes(
            PhysicalBytes::new(&bad_entry_offset.bytes, addresses(0)),
            &bad_entry_offset.message,
            fmt_widths,
            k(2),
            b"entry",
        )
        .unwrap_err(),
        FormatError::InvalidLocalHeapNameOffset {
            offset: 999,
            data_segment_size: 7,
        }
    );
}

#[derive(Clone, Copy, Debug)]
enum LookupBTreeCorruption {
    AncestorCycle,
    KeyOffsetOutOfBounds,
    KeyUnterminated,
    SelfLoop,
    UndefinedChild,
    WrongChildLevel,
    WrongNodeType,
}

fn build_corrupted_btree_group(corruption: LookupBTreeCorruption) -> (Vec<u8>, SymbolTableMessage) {
    let widths = Widths::EIGHT;
    let mut heap_bytes = match corruption {
        LookupBTreeCorruption::KeyUnterminated => b"\0zz".to_vec(),
        LookupBTreeCorruption::SelfLoop
        | LookupBTreeCorruption::AncestorCycle
        | LookupBTreeCorruption::WrongChildLevel
        | LookupBTreeCorruption::UndefinedChild
        | LookupBTreeCorruption::WrongNodeType
        | LookupBTreeCorruption::KeyOffsetOutOfBounds => b"\0z\0".to_vec(),
    };
    let mut image = Image::new();
    let header_len = local_heap::header_len(widths);
    image.place(0, &vec![0; header_len]);
    let segment_at = image.append_aligned(&heap_bytes, 8).to_u64();
    let mut segment = local_heap::Segment::of_names(segment_at, &[]);
    segment.bytes = core::mem::take(&mut heap_bytes);
    image.place(0, &segment.header(widths));

    let root_at = image.as_bytes().len().next_multiple_of(8).to_u64();
    match corruption {
        LookupBTreeCorruption::SelfLoop => {
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                1,
                &[0, 1],
                &[root_at],
                widths,
            );
            assert_eq!(image.append_aligned(&root, 8).to_u64(), root_at);
        }
        LookupBTreeCorruption::AncestorCycle => {
            let mid_at = root_at + 128;
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                2,
                &[0, 1],
                &[mid_at],
                widths,
            );
            let mid = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                1,
                &[0, 1],
                &[root_at],
                widths,
            );
            image.place(usize::try_from(root_at).unwrap(), &root);
            image.place(usize::try_from(mid_at).unwrap(), &mid);
        }
        LookupBTreeCorruption::WrongChildLevel => {
            let child_at = root_at + 128;
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                2,
                &[0, 1],
                &[child_at],
                widths,
            );
            let child = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                0,
                &[0, 1],
                &[0x1000],
                widths,
            );
            image.place(usize::try_from(root_at).unwrap(), &root);
            image.place(usize::try_from(child_at).unwrap(), &child);
        }
        LookupBTreeCorruption::UndefinedChild => {
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                1,
                &[0, 1],
                &[u64::MAX],
                widths,
            );
            assert_eq!(image.append_aligned(&root, 8).to_u64(), root_at);
        }
        LookupBTreeCorruption::WrongNodeType => {
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::CHUNK,
                0,
                &[0, 1],
                &[0x1000],
                widths,
            );
            assert_eq!(image.append_aligned(&root, 8).to_u64(), root_at);
        }
        LookupBTreeCorruption::KeyOffsetOutOfBounds => {
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                0,
                &[0, 99],
                &[0x1000],
                widths,
            );
            assert_eq!(image.append_aligned(&root, 8).to_u64(), root_at);
        }
        LookupBTreeCorruption::KeyUnterminated => {
            let root = btree_v1::node_with_group_keys(
                btree_v1::NodeType::GROUP,
                0,
                &[0, 1],
                &[0x1000],
                widths,
            );
            assert_eq!(image.append_aligned(&root, 8).to_u64(), root_at);
        }
    }

    (
        image.build(),
        SymbolTableMessage {
            btree_address: RelativeAddress::new(root_at),
            local_heap_address: RelativeAddress::ZERO,
        },
    )
}

#[rstest]
#[case::self_loop(LookupBTreeCorruption::SelfLoop, FormatError::InvalidBTreeSignature)]
#[case::ancestor_cycle(
    LookupBTreeCorruption::AncestorCycle,
    FormatError::InvalidBTreeSignature
)]
#[case::wrong_child_level(
    LookupBTreeCorruption::WrongChildLevel,
    FormatError::InvalidBTreeSignature
)]
#[case::undefined_child(
    LookupBTreeCorruption::UndefinedChild,
    FormatError::InvalidBTreeSignature
)]
#[case::wrong_node_type(
    LookupBTreeCorruption::WrongNodeType,
    FormatError::InvalidBTreeNodeType(1)
)]
#[case::key_offset_out_of_bounds(
    LookupBTreeCorruption::KeyOffsetOutOfBounds,
    FormatError::InvalidLocalHeapNameOffset {
        offset: 99,
        data_segment_size: 3,
    }
)]
#[case::key_unterminated(
    LookupBTreeCorruption::KeyUnterminated,
    FormatError::UnterminatedLocalHeapName { offset: 1 }
)]
fn lookup_rejects_malformed_and_cyclic_btrees(
    #[case] corruption: LookupBTreeCorruption,
    #[case] expected: FormatError,
) {
    let fmt_widths = format_widths(Widths::EIGHT);
    let (bytes, message) = build_corrupted_btree_group(corruption);
    let target = PathComponent::new("a").unwrap();
    assert_eq!(
        find_link_from_bytes(
            PhysicalBytes::new(&bytes, addresses(0)),
            &message,
            fmt_widths,
            k(2),
            target,
        )
        .unwrap_err(),
        expected
    );
    let source = PlacedSource::new(0, bytes);
    assert_eq!(
        find_link(source.physical(fmt_widths), &message, k(2), target).unwrap_err(),
        expected
    );
    if matches!(corruption, LookupBTreeCorruption::SelfLoop) {
        assert_eq!(source.reads.into_inner().len(), 4);
    }
}

const _: fn() = || {
    fn require_owned_send_sync<T: Send + Sync + 'static>() {}
    require_owned_send_sync::<V1GroupLinkCursor>();
};

#[rstest]
fn cursor_streams_multilevel_links_in_sorted_order_and_stops_lazily(#[values(0, 512)] base: u64) {
    let (snods, group) = sixty_four_children_in_sixteen_snods();
    let expected: Vec<Link> = snods.iter().flatten().map(RawChild::core_link).collect();
    let widths = format_widths(Widths::EIGHT);

    let early_source = PlacedSource::new(base, group.bytes.clone());
    let mut early = V1GroupLinkCursor::new(group.message, widths, k(2));
    assert_eq!(early_source.reads.borrow().len(), 0);

    let first = early
        .next_link(early_source.physical(widths))
        .unwrap()
        .unwrap();
    assert_eq!(first, expected[0]);
    assert_eq!(first.creation_order(), None);
    assert_eq!(first.charset(), CharacterSet::Ascii);
    let first_reads = early_source.reads.borrow().len();
    assert_eq!(first_reads, 2 + 2 * group.depth + 2);
    let snod_reads = early_source
        .reads
        .borrow()
        .iter()
        .filter(|&&(addr, _)| group.snod_addresses.contains(&(addr - base)))
        .count();
    assert_eq!(snod_reads, 1);

    for expected_link in &expected[1..4] {
        assert_eq!(
            early
                .next_link(early_source.physical(widths))
                .unwrap()
                .unwrap(),
            *expected_link
        );
    }
    assert_eq!(early_source.reads.borrow().len(), first_reads);

    assert_eq!(
        early
            .next_link(early_source.physical(widths))
            .unwrap()
            .unwrap(),
        expected[4]
    );
    assert_eq!(early_source.reads.borrow().len(), first_reads + 2);

    let full_source = PlacedSource::new(base, group.bytes.clone());
    let mut streaming = V1GroupLinkCursor::new(group.message, widths, k(2));
    let mut actual_streaming = Vec::new();
    while let Some(link) = streaming.next_link(full_source.physical(widths)).unwrap() {
        actual_streaming.push(link);
    }
    assert_eq!(actual_streaming, expected);
    let final_reads = full_source.reads.borrow().len();
    assert_eq!(
        streaming.next_link(full_source.physical(widths)).unwrap(),
        None
    );
    assert_eq!(full_source.reads.borrow().len(), final_reads);

    let resident = group.file(base);
    let physical = PhysicalBytes::new(&resident, addresses(base));
    let mut buffered = V1GroupLinkCursor::new(group.message, widths, k(2));
    let mut actual_buffered = Vec::new();
    while let Some(link) = buffered.next_link_from_bytes(physical).unwrap() {
        actual_buffered.push(link);
    }
    assert_eq!(actual_buffered, expected);
    assert_eq!(buffered.next_link_from_bytes(physical).unwrap(), None);
}

#[test]
fn cursor_preserves_non_utf8_names_and_soft_targets_and_skips_empty_snods() {
    let snod0: [RawChild; 0] = [];
    let snod1 = [
        RawChild::Uncached(b"a\xff".to_vec(), 0x100),
        RawChild::Soft(b"b\xfe".to_vec(), b"/dir/\x80target".to_vec()),
    ];
    let snod2 = [RawChild::CachedGroup(b"c".to_vec(), 0x200)];
    let group = build_multilevel_group(&[&snod0, &snod1, &snod2], 2, Widths::EIGHT);
    let expected: Vec<Link> = snod1
        .iter()
        .chain(snod2.iter())
        .map(RawChild::core_link)
        .collect();
    let widths = format_widths(Widths::EIGHT);

    let source = PlacedSource::new(0, group.bytes.clone());
    let mut streaming = V1GroupLinkCursor::new(group.message, widths, k(2));
    let mut actual_streaming = Vec::new();
    while let Some(link) = streaming.next_link(source.physical(widths)).unwrap() {
        actual_streaming.push(link);
    }
    assert_eq!(actual_streaming, expected);

    let physical = PhysicalBytes::new(&group.bytes, addresses(0));
    let mut buffered = V1GroupLinkCursor::new(group.message, widths, k(2));
    let mut actual_buffered = Vec::new();
    while let Some(link) = buffered.next_link_from_bytes(physical).unwrap() {
        actual_buffered.push(link);
    }
    assert_eq!(actual_buffered, expected);
}

#[test]
fn cursor_returns_none_for_empty_group() {
    let group = build_multilevel_group(&[], 2, Widths::EIGHT);
    let widths = format_widths(Widths::EIGHT);
    let source = PlacedSource::new(0, group.bytes.clone());
    let mut streaming = V1GroupLinkCursor::new(group.message, widths, k(2));
    assert_eq!(streaming.next_link(source.physical(widths)).unwrap(), None);
    let reads_after_eof = source.reads.borrow().len();
    assert_eq!(streaming.next_link(source.physical(widths)).unwrap(), None);
    assert_eq!(source.reads.borrow().len(), reads_after_eof);

    let physical = PhysicalBytes::new(&group.bytes, addresses(0));
    let mut buffered = V1GroupLinkCursor::new(group.message, widths, k(2));
    assert_eq!(buffered.next_link_from_bytes(physical).unwrap(), None);
    assert_eq!(buffered.next_link_from_bytes(physical).unwrap(), None);
}

#[rstest]
#[case::self_loop(LookupBTreeCorruption::SelfLoop, FormatError::InvalidBTreeSignature)]
#[case::ancestor_cycle(
    LookupBTreeCorruption::AncestorCycle,
    FormatError::InvalidBTreeSignature
)]
#[case::wrong_child_level(
    LookupBTreeCorruption::WrongChildLevel,
    FormatError::InvalidBTreeSignature
)]
#[case::undefined_child(
    LookupBTreeCorruption::UndefinedChild,
    FormatError::InvalidBTreeSignature
)]
#[case::wrong_node_type(
    LookupBTreeCorruption::WrongNodeType,
    FormatError::InvalidBTreeNodeType(1)
)]
fn cursor_rejects_cyclic_and_malformed_btrees_and_stops_after_error(
    #[case] corruption: LookupBTreeCorruption,
    #[case] expected: FormatError,
) {
    let fmt_widths = format_widths(Widths::EIGHT);
    let (bytes, message) = build_corrupted_btree_group(corruption);

    let source = PlacedSource::new(0, bytes.clone());
    let mut streaming = V1GroupLinkCursor::new(message, fmt_widths, k(2));
    assert_eq!(
        streaming
            .next_link(source.physical(fmt_widths))
            .unwrap_err(),
        expected
    );
    let reads_after_err = source.reads.borrow().len();
    assert_eq!(
        streaming.next_link(source.physical(fmt_widths)).unwrap(),
        None
    );
    assert_eq!(source.reads.borrow().len(), reads_after_err);

    let physical = PhysicalBytes::new(&bytes, addresses(0));
    let mut buffered = V1GroupLinkCursor::new(message, fmt_widths, k(2));
    assert_eq!(
        buffered.next_link_from_bytes(physical).unwrap_err(),
        expected
    );
    assert_eq!(buffered.next_link_from_bytes(physical).unwrap(), None);
}

#[test]
fn cursor_enforces_work_limit() {
    let (_, group) = sixty_four_children_in_sixteen_snods();
    let widths = format_widths(Widths::EIGHT);
    let source = PlacedSource::new(0, group.bytes.clone());
    let mut cursor = V1GroupLinkCursor::with_work_limit(group.message, widths, k(2), 1);
    assert_eq!(
        cursor.next_link(source.physical(widths)).unwrap_err(),
        FormatError::ResourceLimit {
            limit: 1,
            required: 2,
        }
    );
    let reads_after_err = source.reads.borrow().len();
    assert_eq!(cursor.next_link(source.physical(widths)).unwrap(), None);
    assert_eq!(source.reads.borrow().len(), reads_after_err);
}

#[test]
fn cursor_buffered_len_reports_active_snod_entries_and_zero_after_finish_or_error() {
    let (_, group) = sixty_four_children_in_sixteen_snods();
    let widths = format_widths(Widths::EIGHT);
    let physical = PhysicalBytes::new(&group.bytes, addresses(0));
    let mut cursor = V1GroupLinkCursor::new(group.message, widths, k(2));
    assert_eq!(cursor.buffered_len(), 0);

    for snod_index in 0..16 {
        for remaining in (0..4).rev() {
            assert!(
                cursor.next_link_from_bytes(physical).unwrap().is_some(),
                "snod {snod_index}, remaining {remaining}"
            );
            assert_eq!(cursor.buffered_len(), remaining);
        }
    }
    assert_eq!(cursor.next_link_from_bytes(physical).unwrap(), None);
    assert_eq!(cursor.buffered_len(), 0);

    let (snods, mut bad_group) = sixty_four_children_in_sixteen_snods();
    assert_eq!(snods[0].len(), 4);
    let first_snod_offset = usize::try_from(bad_group.snod_addresses[0]).unwrap();
    let second_entry_offset = first_snod_offset
        + symbol_table::NODE_PREFIX
        + symbol_table::Entry::encoded_len(Widths::EIGHT);
    bad_group.bytes[second_entry_offset..second_entry_offset + Widths::EIGHT.length]
        .copy_from_slice(&u64::MAX.to_le_bytes());
    let bad_physical = PhysicalBytes::new(&bad_group.bytes, addresses(0));
    let mut failing = V1GroupLinkCursor::new(bad_group.message, widths, k(2));
    assert!(
        failing
            .next_link_from_bytes(bad_physical)
            .unwrap()
            .is_some()
    );
    assert_eq!(failing.buffered_len(), 3);
    let err = failing.next_link_from_bytes(bad_physical).unwrap_err();
    assert!(
        matches!(
            err,
            FormatError::InvalidLocalHeapNameOffset {
                offset: u64::MAX,
                ..
            }
        ),
        "{err:?}"
    );
    assert_eq!(failing.buffered_len(), 0);
}
