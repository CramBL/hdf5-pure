use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::{FileRange, ReadAt};
use hdf5_pure_core::{
    BaseAddress, CharacterSet, FormatError, OffsetWidth, PhysicalAddress, RelativeAddress,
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

use super::read::{self, CACHED_GROUP, LinkRef, SYMBOLIC_LINK};
use super::*;
use crate::address::{AddressMap, ImageFormat};
use crate::object_path::LinkName;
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
    let names: Vec<&str> = children
        .iter()
        .map(|child| child.name())
        .chain(children.iter().filter_map(|child| child.soft_target()))
        .collect();
    let segment = local_heap::Segment::of_names(0, &names);
    let header_len = local_heap::header_len(widths);
    let mut image = Image::new();
    image.place(0, &vec![0; header_len]);
    if matches!(data_segment, DataSegment::FollowsHeader) {
        image.append(&segment.bytes);
    }

    let btree = |node_addresses: &[u64]| {
        btree_v1::node_with_group_keys(
            btree_v1::NodeType::GROUP,
            0,
            &vec![0; node_addresses.len() + 1],
            node_addresses,
            widths,
        )
    };
    let btree_len = btree(&vec![0; nodes.len()]).len();
    let btree_at = image.append_aligned(&vec![0; btree_len], 8);

    let mut name_offsets = (0..children.len()).map(|index| segment.offset_of(index));
    let mut target_offsets = (children.len()..names.len()).map(|index| segment.offset_of(index));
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
            let node = symbol_table::node(&entries, widths);
            (image.append_aligned(&node, 8) as u64, node.len())
        })
        .collect();
    image.place(
        btree_at,
        &btree(&nodes.iter().map(|&(at, _)| at).collect::<Vec<_>>()),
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
    let name = LinkName::new(name).unwrap();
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
    let nodes: &[&[Child]] = &[&[Child::Uncached("sibling", 0x300), child]];
    let group = group(nodes, widths, DataSegment::AtTheEnd);
    let expected = vec![Child::Uncached("sibling", 0x300).link(), child.link()];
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
        "child",
        &FormatError::InvalidSymbolTableCacheType(cache_type),
    );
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
#[case::past_the_data_segment(14, FormatError::InvalidLocalHeapNameOffset {
    offset: 14,
    data_segment_size: 14,
})]
#[case::without_a_terminator(11, FormatError::UnterminatedLocalHeapName { offset: 11 })]
fn a_name_that_runs_past_the_data_segment_is_rejected(
    #[case] offset: u64,
    #[case] expected: FormatError,
) {
    let mut group = group(&[CHILDREN], Widths::EIGHT, DataSegment::AtTheEnd);
    let (segment_at, len) = group.data_segment;
    let segment_at = usize::try_from(segment_at).unwrap();
    group.bytes.splice(segment_at + len.., *b"xyz");
    test_util::bytes::set_uint_at(&mut group.bytes, 8, 8, 14);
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
    let source = FailingSource {
        inner: PlacedSource::new(512, group.bytes.clone()),
        failing_read: group.reads(512, Widths::EIGHT)[failing_read],
    };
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

struct FailingSource {
    inner: PlacedSource,
    failing_read: (u64, usize),
}

impl ReadAt<PhysicalAddress> for FailingSource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_into(address, buf)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        if (address.get(), len) == self.failing_read {
            return Err(FormatError::Source(String::from("injected read failure")));
        }
        self.inner.read_metadata_bytes(address, len)
    }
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
        let link = LinkName::new(name).unwrap();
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
