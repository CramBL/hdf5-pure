use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::{FormatError, Link, OffsetWidth, RelativeAddress};
use hdf5_pure_format::__private::{
    AccessMode, BTREE_V2_LINK_CREATION_ORDER, BTREE_V2_LINK_NAME, BTreeV2Header, BTreeV2Layout,
    BTreeV2LinkRecordContext, FormatWidths, FractalHeapHeader, FractalHeapIdLayout,
    LinkMessageView, Narrow as _,
};

use crate::btree_v2::{BTreeV2Cursor, BTreeV2ReadPolicy, BTreeV2Source};
use crate::fractal_heap::{self, HeapObjectState, HeapSource};
use crate::view::StoredBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseLinkIndexKind {
    CreationOrder,
    Name,
}

impl DenseLinkIndexKind {
    fn expected_tree_type(self) -> u8 {
        match self {
            Self::CreationOrder => BTREE_V2_LINK_CREATION_ORDER,
            Self::Name => BTREE_V2_LINK_NAME,
        }
    }
}

#[derive(Debug)]
pub struct DenseGroupLinkCursor {
    btree: BTreeV2Cursor,
    records: BTreeV2LinkRecordContext,
    heap: HeapObjectState,
    id_layout: FractalHeapIdLayout,
    offset_width: OffsetWidth,
}

impl DenseGroupLinkCursor {
    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn open(
        source: &dyn ReadAt<RelativeAddress>,
        access_mode: AccessMode,
        widths: FormatWidths,
        heap_address: RelativeAddress,
        btree_address: RelativeAddress,
        index_kind: DenseLinkIndexKind,
    ) -> Result<Self, FormatError> {
        let heap_source = HeapSource::new(source);
        let (heap_header, _) =
            fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
        let btree_header =
            BTreeV2Header::parse_from_source(&BTreeV2Source::new(source), btree_address, widths)?;
        Self::from_headers(
            access_mode,
            widths,
            heap_header,
            heap_address,
            &btree_header,
            index_kind,
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn open_from_bytes(
        source: StoredBytes<'_>,
        access_mode: AccessMode,
        widths: FormatWidths,
        heap_address: RelativeAddress,
        btree_address: RelativeAddress,
        index_kind: DenseLinkIndexKind,
    ) -> Result<Self, FormatError> {
        let heap_source = HeapSource::resident(source);
        let (heap_header, _) =
            fractal_heap::read_header_and_range_from_source(&heap_source, heap_address, widths)?;
        let btree_header = BTreeV2Header::parse_at(
            source.metadata_frame().bytes(),
            btree_address.get().to_usize()?,
            widths,
        )?;
        Self::from_headers(
            access_mode,
            widths,
            heap_header,
            heap_address,
            &btree_header,
            index_kind,
        )
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn from_headers(
        access_mode: AccessMode,
        widths: FormatWidths,
        heap_header: FractalHeapHeader,
        heap_address: RelativeAddress,
        btree_header: &BTreeV2Header,
        index_kind: DenseLinkIndexKind,
    ) -> Result<Self, FormatError> {
        if btree_header.tree_type != index_kind.expected_tree_type() {
            return Err(FormatError::InvalidBTreeNodeType(btree_header.tree_type));
        }
        let records =
            BTreeV2LinkRecordContext::new(btree_header.tree_type, heap_header.heap_id_length)?;
        records.require_record_size(btree_header.record_size)?;
        let layout = BTreeV2Layout::for_collection(btree_header, widths.offsets)?;
        let btree = BTreeV2Cursor::new(layout, BTreeV2ReadPolicy::ClampedNodeSize);
        let id_layout = FractalHeapIdLayout::new(&heap_header, widths.offsets, widths.lengths);
        let heap = HeapObjectState::new(heap_header, heap_address, access_mode, widths)
            .with_direct_block_cache();
        Ok(Self {
            btree,
            records,
            heap,
            id_layout,
            offset_width: widths.offsets,
        })
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_link(
        &mut self,
        source: &dyn ReadAt<RelativeAddress>,
    ) -> Result<Option<Link>, FormatError> {
        let Some(record) = self.btree.peek_record(&BTreeV2Source::new(source))? else {
            return Ok(None);
        };
        let id_bytes = self.records.record(record)?.heap_id();
        let id = self.id_layout.parse(id_bytes)?;
        let heap_source = HeapSource::new(source);
        let link_bytes = self.heap.read(&heap_source, id)?;
        let link = LinkMessageView::parse_prefix(&link_bytes, self.offset_width)?.to_link();
        self.btree.advance();
        Ok(Some(link))
    }

    #[expect(
        clippy::missing_errors_doc,
        reason = "workspace-private dense group link cursor behind #[doc(hidden)] __private"
    )]
    pub fn next_link_from_bytes(
        &mut self,
        source: StoredBytes<'_>,
    ) -> Result<Option<Link>, FormatError> {
        let Some(record) = self.btree.peek_record_from_bytes(source)? else {
            return Ok(None);
        };
        let id_bytes = self.records.record(record)?.heap_id();
        let id = self.id_layout.parse(id_bytes)?;
        let heap_source = HeapSource::resident(source);
        let link_bytes = self.heap.read(&heap_source, id)?;
        let link = LinkMessageView::parse_prefix(&link_bytes, self.offset_width)?.to_link();
        self.btree.advance();
        Ok(Some(link))
    }

    pub fn buffered_len(&self) -> usize {
        self.btree.buffered_len()
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use hdf5_pure_core::__private::{BaseAddressExt as _, FileRegion};
    use hdf5_pure_core::{
        BaseAddress, CharacterSet, LinkTarget, OffsetWidth, RelativeAddress, UserLinkKind,
    };
    use hdf5_pure_format::__private as format;
    use hdf5_pure_format::__private::{
        BTreeV2Header, BTreeV2Layout, DecodePrefix as _, DenseLinkPlan, FractalHeapBlock,
        FractalHeapBlockLayout, GroupLinkStorage, LinkInfoMessage, OwnedLink, OwnedLinkTarget,
    };
    use rstest::rstest;
    use test_util::link_message;
    use test_util_io::{
        CorruptOnceReadAt, CountingReadAt, FailRule, FailingReadAt, NonResidentBytes,
        ObservedReadAt,
    };

    use super::*;
    use crate::address::{AddressMap, ImageFormat};
    use crate::view::{PhysicalBytes, PhysicalView};

    #[rstest]
    #[case::name_index(DenseLinkIndexKind::Name)]
    #[case::creation_order_index(DenseLinkIndexKind::CreationOrder)]
    fn dense_cursor_walks_multilevel_indexes_lazily_and_caches_direct_blocks(
        #[case] index_kind: DenseLinkIndexKind,
        #[values(0, 512)] base: u64,
        #[values(false, true)] resident: bool,
    ) {
        fn assert_owned_send_sync<T: Send + Sync + 'static>() {}
        assert_owned_send_sync::<DenseGroupLinkCursor>();

        let count = 60usize;
        let fixture = build_multilevel_dense_group(count, base);
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
        let btree_address = match index_kind {
            DenseLinkIndexKind::Name => fixture.name_btree_address,
            DenseLinkIndexKind::CreationOrder => fixture.creation_btree_address,
        };
        let btree_header = BTreeV2Header::parse_at(
            &fixture.bytes[base.to_usize().unwrap()..],
            btree_address.get().to_usize().unwrap(),
            FormatWidths::EIGHT,
        )
        .unwrap();
        assert!(btree_header.depth >= 1);

        let observed =
            ObservedReadAt::new(NonResidentBytes::new(&fixture.bytes).with_owned_metadata());
        let stored_view =
            PhysicalView::with_format(&observed, ImageFormat::new(FormatWidths::EIGHT, addresses))
                .stored();
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();

        let mut cursor = if resident {
            DenseGroupLinkCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                fixture.heap_address,
                btree_address,
                index_kind,
            )
            .unwrap()
        } else {
            DenseGroupLinkCursor::open(
                &stored_view,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                fixture.heap_address,
                btree_address,
                index_kind,
            )
            .unwrap()
        };
        assert_eq!(cursor.buffered_len(), 0);

        let mut links = Vec::with_capacity(count);
        let mut max_buffered = 0usize;
        loop {
            let next = if resident {
                cursor.next_link_from_bytes(resident_bytes).unwrap()
            } else {
                cursor.next_link(&stored_view).unwrap()
            };
            let Some(link) = next else {
                break;
            };
            max_buffered = max_buffered.max(cursor.buffered_len());
            assert!(cursor.buffered_len() < count);
            links.push(link);
        }
        assert!(max_buffered > 1);
        assert_eq!(cursor.buffered_len(), 0);
        assert_eq!(links.len(), count);
        match index_kind {
            DenseLinkIndexKind::CreationOrder => {
                let orders: Vec<_> = links
                    .iter()
                    .map(|link| link.creation_order().unwrap())
                    .collect();
                assert_eq!(orders, (0..count as u64).collect::<Vec<_>>());
            }
            DenseLinkIndexKind::Name => {
                let keys: Vec<_> = links
                    .iter()
                    .map(|link| {
                        (
                            format::jenkins_lookup3(link.name().as_bytes()),
                            link.name().as_bytes().to_vec(),
                        )
                    })
                    .collect();
                assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
            }
        }

        if !resident {
            assert!(fixture.direct_block_addresses.len() >= 2);
            for direct_address in &fixture.direct_block_addresses {
                let direct_physical = base + direct_address.get();
                assert_eq!(observed.reads_at(direct_physical), 1);
            }

            let full_reads = observed.read_count();
            let counting =
                CountingReadAt::new(NonResidentBytes::new(&fixture.bytes).with_owned_metadata());
            let counting_view = PhysicalView::with_format(
                &counting,
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            )
            .stored();
            let mut early = DenseGroupLinkCursor::open(
                &counting_view,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                fixture.heap_address,
                btree_address,
                index_kind,
            )
            .unwrap();
            assert!(early.next_link(&counting_view).unwrap().is_some());
            assert!(early.buffered_len() > 0);
            assert!(counting.read_count() < full_reads);
        }
    }

    #[rstest]
    #[case::name_index(DenseLinkIndexKind::Name)]
    #[case::creation_order_index(DenseLinkIndexKind::CreationOrder)]
    fn dense_cursor_preserves_non_utf8_names_and_hard_soft_external_targets(
        #[case] index_kind: DenseLinkIndexKind,
        #[values(false, true)] resident: bool,
    ) {
        let links = vec![
            OwnedLink::new(
                b"hard_\xff\xfe".to_vec(),
                CharacterSet::Ascii,
                OwnedLinkTarget::Hard {
                    object_header_address: RelativeAddress::new(0x1000),
                },
                Some(10),
            )
            .unwrap(),
            OwnedLink::new(
                b"soft_\x80".to_vec(),
                CharacterSet::Utf8,
                OwnedLinkTarget::soft(b"/dir/\xff/leaf".to_vec()),
                Some(20),
            )
            .unwrap(),
            OwnedLink::new(
                b"ext_\xc0".to_vec(),
                CharacterSet::Ascii,
                OwnedLinkTarget::external(b"other_\xff.h5".to_vec(), b"/obj/\xfe".to_vec()),
                Some(30),
            )
            .unwrap(),
        ];
        let info = LinkInfoMessage::compact(OffsetWidth::Eight, Some(31), true);
        let storage = GroupLinkStorage::new(&info, links).unwrap();
        let plan = DenseLinkPlan::new(&storage, FormatWidths::EIGHT.lengths).unwrap();
        let heap_address = RelativeAddress::new(0x100);
        let image = plan.serialize(heap_address).unwrap();
        let mut bytes = vec![0u8; 0x100];
        bytes.extend_from_slice(&image.bytes);

        let btree_address = match index_kind {
            DenseLinkIndexKind::Name => image.info.btree_name_index_address().unwrap(),
            DenseLinkIndexKind::CreationOrder => {
                image.info.creation_order_index().defined_address().unwrap()
            }
        };
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&bytes, addresses).stored().unwrap();
        let streaming = NonResidentBytes::new(&bytes).with_owned_metadata();
        let stored_view =
            PhysicalView::with_format(&streaming, ImageFormat::new(FormatWidths::EIGHT, addresses))
                .stored();

        let mut cursor = if resident {
            DenseGroupLinkCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                heap_address,
                btree_address,
                index_kind,
            )
            .unwrap()
        } else {
            DenseGroupLinkCursor::open(
                &stored_view,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                heap_address,
                btree_address,
                index_kind,
            )
            .unwrap()
        };
        let mut collected = Vec::new();
        while let Some(link) = if resident {
            cursor.next_link_from_bytes(resident_bytes).unwrap()
        } else {
            cursor.next_link(&stored_view).unwrap()
        } {
            collected.push(link);
        }
        collected.sort_by_key(Link::creation_order);
        assert_eq!(collected.len(), 3);

        assert_eq!(collected[0].name().as_bytes(), b"hard_\xff\xfe");
        assert_eq!(collected[0].target(), &LinkTarget::Hard);
        assert_eq!(collected[0].creation_order(), Some(10));
        assert_eq!(collected[0].charset(), CharacterSet::Ascii);

        assert_eq!(collected[1].name().as_bytes(), b"soft_\x80");
        let LinkTarget::Soft(soft) = collected[1].target() else {
            panic!("expected soft link, got {:?}", collected[1].target());
        };
        assert_eq!(soft.as_bytes(), b"/dir/\xff/leaf");
        assert_eq!(collected[1].creation_order(), Some(20));
        assert_eq!(collected[1].charset(), CharacterSet::Utf8);

        assert_eq!(collected[2].name().as_bytes(), b"ext_\xc0");
        let LinkTarget::External(external) = collected[2].target() else {
            panic!("expected external link, got {:?}", collected[2].target());
        };
        assert_eq!(external.filename_bytes(), b"other_\xff.h5");
        assert_eq!(external.object_path_bytes(), b"/obj/\xfe");
        assert_eq!(collected[2].creation_order(), Some(30));
        assert_eq!(collected[2].charset(), CharacterSet::Ascii);
    }

    #[rstest]
    fn dense_cursor_preserves_user_defined_links(#[values(false, true)] resident: bool) {
        let name = b"ud_\xfe";
        let payload = b"\x01\x02\x00\xff";
        let body = link_message::UserDefinedLink::new(name, 65, payload)
            .unwrap()
            .build();
        let (bytes, info_bytes) = link_message::dense_storage(name, &body);
        let info = LinkInfoMessage::decode_prefix(&info_bytes, OffsetWidth::Eight)
            .unwrap()
            .into_value();
        let heap_address = info.fractal_heap_address().unwrap();
        let btree_address = info.btree_name_index_address().unwrap();
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&bytes, addresses).stored().unwrap();
        let streaming = NonResidentBytes::new(&bytes).with_owned_metadata();
        let stored_view =
            PhysicalView::with_format(&streaming, ImageFormat::new(FormatWidths::EIGHT, addresses))
                .stored();

        let mut cursor = if resident {
            DenseGroupLinkCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                heap_address,
                btree_address,
                DenseLinkIndexKind::Name,
            )
            .unwrap()
        } else {
            DenseGroupLinkCursor::open(
                &stored_view,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                heap_address,
                btree_address,
                DenseLinkIndexKind::Name,
            )
            .unwrap()
        };
        let link = if resident {
            cursor.next_link_from_bytes(resident_bytes).unwrap()
        } else {
            cursor.next_link(&stored_view).unwrap()
        }
        .unwrap();
        assert_eq!(link.name().as_bytes(), name);
        let LinkTarget::UserDefined(user_defined) = link.target() else {
            panic!("expected user-defined link, got {:?}", link.target());
        };
        assert_eq!(user_defined.kind(), UserLinkKind::new(65).unwrap());
        assert_eq!(user_defined.as_bytes(), payload);
        assert_eq!(link.creation_order(), None);
        assert_eq!(link.charset(), CharacterSet::Ascii);
        assert_eq!(
            if resident {
                cursor.next_link_from_bytes(resident_bytes).unwrap()
            } else {
                cursor.next_link(&stored_view).unwrap()
            },
            None
        );
    }

    #[test]
    fn dense_cursor_rejects_mismatched_index_kind_and_handles_empty_tree() {
        let fixture = build_multilevel_dense_group(60, 0);
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();

        assert_eq!(
            DenseGroupLinkCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                fixture.heap_address,
                fixture.creation_btree_address,
                DenseLinkIndexKind::Name,
            )
            .unwrap_err(),
            FormatError::InvalidBTreeNodeType(BTREE_V2_LINK_CREATION_ORDER)
        );
        assert_eq!(
            DenseGroupLinkCursor::open_from_bytes(
                resident_bytes,
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                fixture.heap_address,
                fixture.name_btree_address,
                DenseLinkIndexKind::CreationOrder,
            )
            .unwrap_err(),
            FormatError::InvalidBTreeNodeType(BTREE_V2_LINK_NAME)
        );

        let (heap_header, _) = fractal_heap::read_header_and_range_from_source(
            &HeapSource::resident(resident_bytes),
            fixture.heap_address,
            FormatWidths::EIGHT,
        )
        .unwrap();
        let mut short_btree = BTreeV2Header::parse_at(
            &fixture.bytes,
            fixture.name_btree_address.get().to_usize().unwrap(),
            FormatWidths::EIGHT,
        )
        .unwrap();
        short_btree.record_size = 10;
        assert_eq!(
            DenseGroupLinkCursor::from_headers(
                AccessMode::ReadOnly,
                FormatWidths::EIGHT,
                heap_header.clone(),
                fixture.heap_address,
                &short_btree,
                DenseLinkIndexKind::Name,
            )
            .unwrap_err(),
            FormatError::InvalidBTreeV2Signature
        );

        let empty_btree = BTreeV2Header {
            tree_type: BTREE_V2_LINK_NAME,
            node_size: 512,
            record_size: 11,
            depth: 0,
            root_node_address: RelativeAddress::undefined(OffsetWidth::Eight),
            num_records_in_root: 0,
            total_records: 0,
        };
        let mut empty_cursor = DenseGroupLinkCursor::from_headers(
            AccessMode::ReadOnly,
            FormatWidths::EIGHT,
            heap_header,
            fixture.heap_address,
            &empty_btree,
            DenseLinkIndexKind::Name,
        )
        .unwrap();
        assert_eq!(empty_cursor.buffered_len(), 0);
        let counting =
            CountingReadAt::new(NonResidentBytes::new(&fixture.bytes).with_owned_metadata());
        let stored =
            PhysicalView::with_format(&counting, ImageFormat::new(FormatWidths::EIGHT, addresses))
                .stored();
        assert_eq!(empty_cursor.next_link(&stored).unwrap(), None);
        assert_eq!(counting.read_count(), 0);
    }

    #[rstest]
    #[case::btree_internal(DenseFaultTarget::BTreeInternal)]
    #[case::btree_leaf(DenseFaultTarget::BTreeLeaf)]
    #[case::heap_direct_block(DenseFaultTarget::HeapDirectBlock)]
    fn dense_cursor_retries_cleanly_after_transient_checksum_and_read_failures(
        #[case] target: DenseFaultTarget,
    ) {
        let count = 60usize;
        let fixture = build_multilevel_dense_group(count, 0);
        let addresses = AddressMap::from_effective_base(BaseAddress::ZERO);
        let btree_address = fixture.creation_btree_address;
        let btree_header = BTreeV2Header::parse_at(
            &fixture.bytes,
            btree_address.get().to_usize().unwrap(),
            FormatWidths::EIGHT,
        )
        .unwrap();
        let layout = BTreeV2Layout::new(&btree_header, OffsetWidth::Eight).unwrap();
        let root_node = layout.root().unwrap();
        let root_addr = root_node.address().get();
        let root_encoded_len = root_node.encoded_len().unwrap();
        let root_view = root_node
            .parse(&fixture.bytes[root_addr.to_usize().unwrap()..])
            .unwrap();
        let leaf_node = root_view.child(0).unwrap().unwrap();
        let leaf_addr = leaf_node.address().get();
        let leaf_encoded_len = leaf_node.encoded_len().unwrap();

        let (flip_offset, fail_attempt) = match target {
            DenseFaultTarget::BTreeInternal => (root_addr + root_encoded_len.to_u64() - 1, 0),
            DenseFaultTarget::BTreeLeaf => (leaf_addr + leaf_encoded_len.to_u64() - 1, 1),
            DenseFaultTarget::HeapDirectBlock => {
                let first_direct_read = ObservedReadAt::new(
                    NonResidentBytes::new(&fixture.bytes).with_owned_metadata(),
                );
                let probe_view = PhysicalView::with_format(
                    &first_direct_read,
                    ImageFormat::new(FormatWidths::EIGHT, addresses),
                )
                .stored();
                let mut probe = DenseGroupLinkCursor::open(
                    &probe_view,
                    AccessMode::ReadWrite,
                    FormatWidths::EIGHT,
                    fixture.heap_address,
                    btree_address,
                    DenseLinkIndexKind::CreationOrder,
                )
                .unwrap();
                first_direct_read.clear();
                probe.next_link(&probe_view).unwrap().unwrap();
                let step_reads = first_direct_read.reads();
                let direct_attempt = 2 + usize::from(fixture.heap_uses_indirect_root);
                let (direct_offset, _) = step_reads[direct_attempt];
                assert!(
                    fixture
                        .direct_block_addresses
                        .contains(&RelativeAddress::new(direct_offset))
                );
                (direct_offset + 20, direct_attempt)
            }
        };
        let resident_bytes = PhysicalBytes::new(&fixture.bytes, addresses)
            .stored()
            .unwrap();
        let (heap_header, _) = fractal_heap::read_header_and_range_from_source(
            &HeapSource::resident(resident_bytes),
            fixture.heap_address,
            FormatWidths::EIGHT,
        )
        .unwrap();

        {
            let corrupt = CorruptOnceReadAt::new(
                NonResidentBytes::new(&fixture.bytes).with_owned_metadata(),
                flip_offset,
            );
            let stored = PhysicalView::with_format(
                &corrupt,
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            )
            .stored();
            let mut cursor = DenseGroupLinkCursor::from_headers(
                AccessMode::ReadWrite,
                FormatWidths::EIGHT,
                heap_header.clone(),
                fixture.heap_address,
                &btree_header,
                DenseLinkIndexKind::CreationOrder,
            )
            .unwrap();
            let error = cursor.next_link(&stored).unwrap_err();
            assert!(
                matches!(error, FormatError::ChecksumMismatch { .. }),
                "{error:?}"
            );
            assert!(corrupt.flipped());
            let mut orders = Vec::with_capacity(count);
            while let Some(link) = cursor.next_link(&stored).unwrap() {
                orders.push(link.creation_order().unwrap());
            }
            assert_eq!(orders, (0..count as u64).collect::<Vec<_>>());
        }

        {
            let failing = FailingReadAt::with_source_error(
                NonResidentBytes::new(&fixture.bytes).with_owned_metadata(),
                FailRule::Attempt(fail_attempt),
                "transient dense read error",
            );
            let stored = PhysicalView::with_format(
                &failing,
                ImageFormat::new(FormatWidths::EIGHT, addresses),
            )
            .stored();
            let mut cursor = DenseGroupLinkCursor::from_headers(
                AccessMode::ReadWrite,
                FormatWidths::EIGHT,
                heap_header,
                fixture.heap_address,
                &btree_header,
                DenseLinkIndexKind::CreationOrder,
            )
            .unwrap();
            let error = cursor.next_link(&stored).unwrap_err();
            assert_eq!(
                error,
                FormatError::Source("transient dense read error".into())
            );
            let mut orders = Vec::with_capacity(count);
            while let Some(link) = cursor.next_link(&stored).unwrap() {
                orders.push(link.creation_order().unwrap());
            }
            assert_eq!(orders, (0..count as u64).collect::<Vec<_>>());
        }
    }

    #[derive(Clone, Copy)]
    enum DenseFaultTarget {
        BTreeInternal,
        BTreeLeaf,
        HeapDirectBlock,
    }

    struct DenseGroupFixture {
        bytes: Vec<u8>,
        heap_address: RelativeAddress,
        name_btree_address: RelativeAddress,
        creation_btree_address: RelativeAddress,
        direct_block_addresses: Vec<RelativeAddress>,
        heap_uses_indirect_root: bool,
    }

    fn build_multilevel_dense_group(count: usize, base: u64) -> DenseGroupFixture {
        let mut links = Vec::with_capacity(count);
        for index in 0..count {
            let creation_order = (count - 1 - index) as u64;
            links.push(
                OwnedLink::new(
                    format!("link_{index:03}").into_bytes(),
                    CharacterSet::Utf8,
                    OwnedLinkTarget::Hard {
                        object_header_address: RelativeAddress::new(0x10_000 + index as u64 * 64),
                    },
                    Some(creation_order),
                )
                .unwrap(),
            );
        }
        let info = LinkInfoMessage::compact(OffsetWidth::Eight, Some(count as u64), true);
        let storage = GroupLinkStorage::new(&info, links).unwrap();
        let plan = DenseLinkPlan::new(&storage, FormatWidths::EIGHT.lengths).unwrap();
        let heap_address = RelativeAddress::new(0x100);
        let image = plan.serialize(heap_address).unwrap();
        let mut bytes = vec![0u8; base.to_usize().unwrap() + 0x100];
        bytes.extend_from_slice(&image.bytes);
        let stored = PhysicalBytes::new(
            &bytes,
            AddressMap::from_effective_base(BaseAddress::new(base)),
        )
        .stored()
        .unwrap();
        let (heap_header, _) = fractal_heap::read_header_and_range_from_source(
            &HeapSource::resident(stored),
            heap_address,
            FormatWidths::EIGHT,
        )
        .unwrap();
        let block_layout = FractalHeapBlockLayout::new(
            &heap_header,
            FormatWidths::EIGHT.offsets,
            FormatWidths::EIGHT.lengths,
            heap_address,
        )
        .unwrap();
        let origin = BaseAddress::new(base);
        let (direct_block_addresses, heap_uses_indirect_root) =
            match block_layout.root().unwrap().unwrap() {
                FractalHeapBlock::Direct(direct) => (vec![direct.address()], false),
                FractalHeapBlock::Indirect(indirect) => {
                    let reference = indirect
                        .at(origin.resolve(indirect.address()).unwrap())
                        .unwrap();
                    let range = reference.parse_range();
                    let start = range.start().get().to_usize().unwrap();
                    let end = start + range.length().to_usize().unwrap();
                    let view = reference
                        .parse(FileRegion::new(range, &bytes[start..end]).unwrap())
                        .unwrap();
                    let addresses = view
                        .children()
                        .filter_map(|child| match child.unwrap() {
                            FractalHeapBlock::Direct(direct) => Some(direct.address()),
                            FractalHeapBlock::Indirect(_) => None,
                        })
                        .collect();
                    (addresses, true)
                }
            };
        DenseGroupFixture {
            bytes,
            heap_address,
            name_btree_address: image.info.btree_name_index_address().unwrap(),
            creation_btree_address: image.info.creation_order_index().defined_address().unwrap(),
            direct_block_addresses,
            heap_uses_indirect_root,
        }
    }
}
