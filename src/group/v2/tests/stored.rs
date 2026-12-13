use core::cell::Cell;

use hdf5_pure_core::__private::ReadAt;
use rstest::rstest;
use test_util::btree::v2 as btree_v2;

use crate::access_mode::AccessMode;
use crate::address::AddressMap;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::address::ImageFormat;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::group::v2 as group_v2;
use crate::link_info::LinkInfoMessage;
use crate::message_type::MessageType;
use crate::object_header::ObjectHeader;
use crate::source::BytesSource;
use crate::source::MetadataCacheConfig;
use crate::source::MetadataCachingSource;
use crate::source::OpenedSource;
use crate::source::OriginalSource;
use crate::source::Source;
use crate::width::FormatWidths;

#[rstest]
#[case::borrowed(false)]
#[case::owned(true)]
fn dense_group_reads_preserve_metadata_ownership_and_cache_admission(
    #[case] owned: bool,
    #[values(0, 512)] base: u64,
) {
    let (image, _, info, widths) = dense_image();
    let mut physical = vec![0; base.to_usize().unwrap()];
    physical.extend_from_slice(&image);
    let borrowed = BytesSource::new(&physical);
    let allocating = CountingSource {
        inner: BytesSource::new(physical.clone()),
        reads: Cell::new(0),
        origin: 37,
    };
    let source: &dyn Source = if owned { &allocating } else { &borrowed };
    let cached = MetadataCachingSource::new(source, MetadataCacheConfig::new(8192));
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let opened = OpenedSource::from_source(&cached, ImageFormat::new(widths, addresses));
    let stored = opened.physical_view().stored();
    let first = group_v2::resolve_dense_entries_from_source(
        &stored,
        AccessMode::ReadOnly,
        &info,
        info.fractal_heap_address().unwrap(),
        widths,
        group_v2::GroupEntryProjection::Text,
    )
    .unwrap();
    let before = cached.metadata_cache_stats().unwrap();
    let reads = allocating.reads.get();
    let second = group_v2::resolve_dense_entries_from_source(
        &stored,
        AccessMode::ReadOnly,
        &info,
        info.fractal_heap_address().unwrap(),
        widths,
        group_v2::GroupEntryProjection::Text,
    )
    .unwrap();
    assert_eq!(
        first
            .iter()
            .map(|entry| (&entry.name, entry.object_header_address))
            .collect::<Vec<_>>(),
        second
            .iter()
            .map(|entry| (&entry.name, entry.object_header_address))
            .collect::<Vec<_>>()
    );
    assert_eq!(first.len(), 20);
    let after = cached.metadata_cache_stats().unwrap();
    if owned {
        assert!(before.entries() > 0);
        assert!(after.hits() > before.hits());
        assert_eq!(after.misses(), before.misses());
        assert_eq!(allocating.reads.get(), reads);
    } else {
        assert_eq!((after.hits(), after.entries(), after.bytes()), (0, 0, 0));
        assert_eq!(after.misses(), 2 * before.misses());
    }
    let address = info.btree_name_index_address().unwrap();
    let metadata = stored
        .read_metadata(address, btree_v2::SIGNATURE.len())
        .unwrap();
    assert_eq!(metadata.as_ref(), btree_v2::SIGNATURE);
    assert_eq!(
        metadata.offset(),
        base + address.get() + if owned { 37 } else { 0 }
    );
    assert_eq!(metadata.shared().is_some(), owned);
    if !owned {
        assert_eq!(
            metadata.as_ptr(),
            physical[(base + address.get()).to_usize().unwrap()..].as_ptr()
        );
    }
    let retained = metadata.shared();
    drop(metadata);
    drop(cached);
    if let Some(retained) = retained {
        assert_eq!(retained.as_ref(), btree_v2::SIGNATURE);
        assert_eq!(retained.offset(), base + address.get() + 37);
    }
}

fn dense_image() -> (Vec<u8>, ObjectHeader, LinkInfoMessage, FormatWidths) {
    let image = test_util::modern::v2_many_links();
    let superblock = crate::superblock::read(image.as_slice())
        .unwrap()
        .superblock;
    let widths = FormatWidths::from_sizes(8, 8).unwrap();
    let header = crate::object_header::parse(
        &image,
        AccessMode::ReadOnly,
        superblock.root_group_address.get().to_usize().unwrap(),
        widths,
    )
    .unwrap();
    let (_, body) = header
        .message_bodies()
        .find(|(msg, _)| msg.msg_type == MessageType::LINK_INFO)
        .unwrap();
    let info = body
        .decode::<LinkInfoMessage>(widths.offsets)
        .unwrap()
        .into_value();
    assert!(info.fractal_heap_address().is_some());
    assert!(info.btree_name_index_address().is_some());
    (image, header, info, widths)
}

struct CountingSource {
    inner: BytesSource<Vec<u8>>,
    reads: Cell<u64>,
    origin: u64,
}

impl Source for CountingSource {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin)
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        self.reads.set(self.reads.get() + 1);
        self.inner.read_at(offset, buffer)
    }
}
