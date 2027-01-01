//! Serialized storage extents and free-space assertions for controlled fixtures.
//!
//! Offsets are absolute byte positions. Each byte slice contains a complete file image,
//! including any userblock.

use alloc::collections::BTreeSet;

use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::DecodedRelativeAddress;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_engine::Error;
use hdf5_pure_engine::File;
use hdf5_pure_engine::FreeSection;
use hdf5_pure_format::__private as format;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::ExtensibleArrayHeaderLocator;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FreeSpaceManagerHeaderFrame;
use hdf5_pure_format::__private::GroupLinkStorage;
use hdf5_pure_format::__private::LinkMessage;
use hdf5_pure_format::__private::LinkTarget;
use hdf5_pure_format::__private::ObjectHeaderChunkFrame;
use hdf5_pure_format::__private::ObjectHeaderContinuation;
use hdf5_pure_format::__private::ParsedObjectHeaderPrefix;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::ImageFormat;
use hdf5_pure_metadata::__private::ObjectPath;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::PhysicalView;
use hdf5_pure_metadata::__private::group;
use hdf5_pure_metadata::__private::object_header as metadata_object_header;
use hdf5_pure_metadata::__private::superblock;
use test_util::bytes;
use test_util::checksum;
use test_util::object_header;

/// Returns allocations for the superblock, root and extension headers, and free-space managers.
///
/// Object headers must use version 2. Child objects are inspected separately with
/// [`header_extents`].
///
/// # Panics
///
/// Panics if an address is outside `bytes`, a structure cannot be parsed, or an allocation size
/// cannot be represented.
pub fn file_metadata_extents(file: &File, bytes: &[u8]) -> Vec<AddressRange<PhysicalAddress>> {
    let sb = file.superblock();
    let mut extents = manager_extents(file, bytes);
    extents.push(
        AddressRange::new(
            file.resolve_address(RelativeAddress::ZERO).unwrap(),
            u64::try_from(format::write::Superblock::new(sb).unwrap().encoded_size()).unwrap(),
        )
        .unwrap(),
    );
    extents.extend(header_extents(
        file,
        bytes,
        file.resolve_address(sb.root_group_address()).unwrap(),
    ));
    extents.extend(extension_extents(file, bytes));
    extents
}

/// Returns manager allocations and all chunks of the superblock extension.
///
/// Includes complete section-list capacity. Extension headers must use version 2.
///
/// # Panics
///
/// Panics if metadata cannot be read from `bytes`, a continuation address is repeated, or an
/// address or allocation size cannot be represented.
pub fn manager_and_extension_extents(
    file: &File,
    bytes: &[u8],
) -> Vec<AddressRange<PhysicalAddress>> {
    let mut extents = manager_extents(file, bytes);
    extents.extend(extension_extents(file, bytes));
    extents
}

/// Returns all chunks of a present version 2 superblock extension.
///
/// Returns an empty vector if the extension address is absent or undefined.
///
/// # Panics
///
/// Panics if the extension cannot be read from `bytes`, a continuation address is repeated, or
/// an address or allocation size cannot be represented.
fn extension_extents(file: &File, bytes: &[u8]) -> Vec<AddressRange<PhysicalAddress>> {
    let sb = file.superblock();
    if let Some(extension) = sb.superblock_extension_address()
        && !extension.is_undefined(sb.offset_size())
    {
        return header_extents(file, bytes, file.resolve_address(extension).unwrap());
    }
    Vec::new()
}

/// Returns each persisted manager's header and complete section-list allocation.
///
/// # Panics
///
/// Panics if a manager header cannot be read from `bytes` or an address cannot be represented.
pub fn manager_extents(file: &File, bytes: &[u8]) -> Vec<AddressRange<PhysicalAddress>> {
    let Some(info) = file.file_space_info().unwrap() else {
        return Vec::new();
    };
    let superblock = file.superblock();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    info.manager_addrs()
        .iter()
        .filter_map(|address| match address {
            DecodedRelativeAddress::Defined(address) => Some(*address),
            DecodedRelativeAddress::Undefined => None,
        })
        .flat_map(|address| {
            let at = file.resolve_address(address).unwrap();
            let header = FreeSpaceManagerHeaderFrame::parse(
                widths,
                &bytes[usize::try_from(at.get()).unwrap()..],
            )
            .unwrap();
            let mut extents =
                vec![AddressRange::new(at, format::free_space_manager_header_len(widths)).unwrap()];
            if let DecodedRelativeAddress::Defined(address) = header.section_list_addr() {
                extents.push(
                    AddressRange::new(
                        file.resolve_address(address).unwrap(),
                        header.section_list_allocated(),
                    )
                    .unwrap(),
                );
            }
            extents
        })
        .collect()
}

/// Returns the sorted allocations of a version 2 object header and its continuation blocks.
///
/// Uses the widths and effective address base of `file`.
///
/// The first allocation includes the checksum following chunk 0, as defined in "Version 2 Data
/// Object Header Prefix" of the [format specification, version 4.0][spec].
///
/// # Panics
///
/// Panics if a header or continuation block cannot be read, a continuation address is repeated,
/// or an address or size cannot be represented.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
pub fn header_extents(
    file: &File,
    bytes: &[u8],
    address: PhysicalAddress,
) -> Vec<AddressRange<PhysicalAddress>> {
    let superblock = file.superblock();
    let widths = FormatWidths {
        offsets: superblock.offset_size(),
        lengths: superblock.length_size(),
    };
    let at = usize::try_from(address.get()).unwrap();
    let prefix = ParsedObjectHeaderPrefix::parse_prefix(&bytes[at..]).unwrap();
    let chunk0_end = at + prefix.consumed() + usize::try_from(prefix.chunk0_size()).unwrap();
    let mut extents = vec![
        AddressRange::new(
            address,
            u64::try_from(chunk0_end + checksum::CHECKSUM - at).unwrap(),
        )
        .unwrap(),
    ];
    let mut regions = core::iter::once(at + prefix.consumed()..chunk0_end).collect::<Vec<_>>();
    let mut seen = BTreeSet::from([address]);
    while let Some(region) = regions.pop() {
        let records = &bytes[region];
        let mut pos = 0;
        while let Some(record) = prefix.prefix().layout.next_message(records, pos).unwrap() {
            pos = record.body_range().end;
            if record.msg_type() != MessageType::OBJECT_HEADER_CONTINUATION {
                continue;
            }
            let continuation = ObjectHeaderContinuation::decode(record.body_with_origin(), widths)
                .unwrap()
                .into_value();
            let at = file.resolve_address(continuation.address()).unwrap();
            assert!(seen.insert(at), "header continuation cycle at {at:?}");
            let len = continuation.length();
            let start = usize::try_from(at.get()).unwrap();
            let end = start + usize::try_from(len).unwrap();
            let messages = ObjectHeaderChunkFrame::parse_continuation(
                &bytes[start..end],
                prefix.prefix().layout,
            )
            .unwrap()
            .records_range();
            regions.push(start + messages.start..start + messages.end);
            extents.push(AddressRange::new(at, len).unwrap());
        }
    }
    extents.sort_unstable();
    extents
}

/// Returns the object header address of a compact hard link in the root group.
///
/// # Panics
///
/// Panics if the root header or a link cannot be parsed, an address cannot be represented, or
/// `link_name` does not identify a compact hard link.
pub fn root_object_address(file: &File, bytes: &[u8], link_name: &str) -> PhysicalAddress {
    let sb = file.superblock();
    let root = hdf5_pure_metadata::__private::object_header::parse_with_base(
        bytes,
        AccessMode::ReadOnly,
        usize::try_from(file.resolve_address(sb.root_group_address()).unwrap().get()).unwrap(),
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
        BaseAddress::new(file.resolve_address(RelativeAddress::ZERO).unwrap().get()),
    )
    .unwrap();
    root.messages
        .iter()
        .filter(|message| message.msg_type == MessageType::LINK)
        .map(|message| LinkMessage::parse(&message.data, sb.offset_size()).unwrap())
        .find_map(|link| match link.link_target {
            LinkTarget::Hard {
                object_header_address,
            } if link.name == link_name => {
                Some(file.resolve_address(object_header_address).unwrap())
            }
            LinkTarget::Hard { .. } | LinkTarget::Indirect(_) => None,
        })
        .unwrap_or_else(|| panic!("missing compact root hard link {link_name:?}"))
}

/// Returns the complete header and index-block ranges of one empty Extensible Array.
///
/// Scans version 2 object-header signatures in `bytes`, which must contain the controlled image
/// opened as `file` and exactly one defined Extensible Array layout. Its index block must be
/// defined, with no occupied slots or referenced data or secondary blocks. The returned ranges
/// use physical coordinates, with the header first.
///
/// # Panics
///
/// Panics if the fixture premise fails, metadata cannot be parsed, or a range cannot index `bytes`.
pub fn empty_extensible_array_extents(
    file: &File,
    bytes: &[u8],
) -> Vec<AddressRange<PhysicalAddress>> {
    let sb = file.superblock();
    let widths = FormatWidths {
        offsets: sb.offset_size(),
        lengths: sb.length_size(),
    };
    let base = BaseAddress::new(file.resolve_address(RelativeAddress::ZERO).unwrap().get());
    let addresses: Vec<_> = bytes::signature_offsets(bytes, object_header::v2::SIGNATURE)
        .into_iter()
        .flat_map(|at| {
            hdf5_pure_metadata::__private::object_header::parse_with_base(
                bytes,
                AccessMode::ReadOnly,
                at,
                widths,
                base,
            )
            .unwrap()
            .messages
        })
        .filter(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .filter_map(|message| {
            match DataLayout::decode_prefix(&message.data, widths)
                .unwrap()
                .into_value()
                .into_layout()
            {
                DataLayout::Chunked {
                    index:
                        ChunkIndexLayout::ExtensibleArray {
                            address: Some(address),
                            ..
                        },
                    ..
                } => Some(address),
                DataLayout::Compact { .. }
                | DataLayout::Contiguous { .. }
                | DataLayout::Chunked { .. }
                | DataLayout::Virtual => None,
            }
        })
        .collect();
    assert_eq!(addresses.len(), 1);
    let locator = ExtensibleArrayHeaderLocator::new(widths, base, addresses[0]);
    let range = locator.parse_range().unwrap();
    let header = locator
        .parse(
            FileRegion::new(
                range,
                &bytes[usize::try_from(range.start().get()).unwrap()
                    ..usize::try_from(range.end().get()).unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(header.header().stored_statistics().max_idx_set, 0);
    let index = header.index_block().unwrap();
    let range = index.range();
    let parsed = index
        .parse(
            FileRegion::new(
                range,
                &bytes[usize::try_from(range.start().get()).unwrap()
                    ..usize::try_from(range.end().get()).unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(parsed.data_blocks().count(), 0);
    assert_eq!(parsed.super_blocks().count(), 0);
    [header.range(), range]
        .into_iter()
        .map(|range| AddressRange::new(range.start(), range.length()).unwrap())
        .collect()
}

/// Asserts that allocated extents are disjoint and outside the userblock and reusable free space.
///
/// Uses [`File::reusable_free_sections`] for writable files and [`File::persisted_free_sections`]
/// for read-only files, translating stored addresses to absolute file offsets.
///
/// # Panics
///
/// Panics if free space cannot be read, an extent is empty or exceeds the physical file length,
/// an extent overlaps the userblock or another extent, or an allocated byte is reusable.
pub fn assert_unavailable(file: &File, extents: &[AddressRange<PhysicalAddress>]) {
    let free = match file.reusable_free_sections() {
        Ok(sections) => sections
            .sections()
            .iter()
            .map(FreeSection::range)
            .collect::<Vec<_>>(),
        Err(Error::ReadOnly) => file
            .persisted_free_sections()
            .unwrap()
            .as_ref()
            .map(|report| {
                report
                    .sections()
                    .map(|section| {
                        AddressRange::new(
                            file.resolve_address(section.address()).unwrap(),
                            section.length().get(),
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .unwrap_or_default(),
        Err(error) => panic!("free-space inspection failed: {error:?}"),
    };
    let mut sorted = extents.to_vec();
    sorted.sort_unstable();
    let mut end = file.resolve_address(RelativeAddress::ZERO).unwrap();
    for range in sorted {
        assert!(!range.is_empty());
        assert!(
            range.start() >= end,
            "allocated ranges overlap or enter the userblock at {:?}, previous end {end:?}",
            range.start()
        );
        end = range.end();
        assert!(end.get() <= file.file_size());
        assert!(
            free.iter().all(|free| !range.overlaps(*free)),
            "live range {range:?} overlaps free space {free:?}"
        );
    }
}

/// Asserts that recorded manager addresses are undefined and persisted sections are empty.
///
/// Checks an editing handle for unsupported persisted-section inspection.
///
/// # Panics
///
/// Panics if metadata cannot be read, a manager address is defined, a persisted section is present,
/// or inspection support differs from the handle mode.
pub fn assert_no_managers(file: &File) {
    let info = file.file_space_info().unwrap();
    if let Some(info) = &info {
        assert!(
            info.manager_addrs()
                .iter()
                .all(|address| *address == DecodedRelativeAddress::Undefined)
        );
    }
    match file.reusable_space_stats() {
        Ok(_) => {
            let error = file.persisted_free_sections().unwrap_err();
            assert!(
                matches!(error, Error::FreeSectionInspectionUnsupported),
                "{error:?}"
            );
        }
        Err(Error::ReadOnly) => {
            let report = file.persisted_free_sections().unwrap();
            assert_eq!(report.is_some(), info.is_some_and(|info| info.persist()));
            if let Some(report) = report {
                assert_eq!(report.section_count(), 0);
                assert_eq!(report.free_bytes(), 0);
            }
        }
        Err(error) => panic!("free-space inspection failed: {error:?}"),
    }
}

/// Reads the link storage metadata for the group at `path` in `bytes`.
///
/// # Panics
///
/// Panics if `path` is not a valid object path, `path` cannot be resolved in `bytes`, an address
/// cannot be represented, or the superblock, object header, or link storage metadata cannot be
/// read.
pub fn group_link_storage(bytes: &[u8], path: &str) -> GroupLinkStorage {
    let sb = superblock::read(bytes).unwrap().superblock;
    let widths = FormatWidths {
        offsets: sb.offset_size(),
        lengths: sb.length_size(),
    };
    let map = AddressMap::from_effective_base(sb.base_address());
    let physical = PhysicalBytes::new(bytes, map);
    let address = group::v2::resolve_path_any_from_bytes(
        physical,
        AccessMode::ReadOnly,
        &sb,
        widths,
        &ObjectPath::parse(path).unwrap(),
    )
    .unwrap();
    let header = metadata_object_header::parse(
        bytes,
        AccessMode::ReadOnly,
        usize::try_from(address).unwrap(),
        widths,
    )
    .unwrap();
    group::v2::storage::inspect_group_links(
        PhysicalView::with_format(bytes, ImageFormat::new(widths, map)),
        AccessMode::ReadOnly,
        &header,
        None,
        None,
    )
    .unwrap()
    .storage
}
