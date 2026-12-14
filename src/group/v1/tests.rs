use hdf5_pure_data::__private as data_read;
use hdf5_pure_data::__private::{FillPattern, RawReadSpec};
use hdf5_pure_engine::__private::data_read as engine_data_read;
use hdf5_pure_format::__private::DataspaceFormatExt;
use hdf5_pure_format::__private::read;

use super::*;
use crate::access_mode::AccessMode;
use crate::address::AddressMap;
use crate::address::BaseAddress;
use crate::convert::Narrow;
use crate::data_layout::DataLayout;
use crate::dataspace::Dataspace;
use crate::datatype::Datatype;
use crate::error::FormatError;
use crate::message_type::MessageType;
use crate::source;
use crate::source::PhysicalBytes;
use crate::symbol_table::SymbolTableMessage;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

fn addresses(base: u64) -> AddressMap {
    AddressMap::from_effective_base(BaseAddress::new(base))
}

#[cfg(feature = "std")]
#[rstest::rstest]
#[case::borrowed(false)]
#[case::owned(true)]
fn group_reads_preserve_metadata_ownership_and_cache_admission(
    #[case] owned: bool,
    #[values(0, 512)] base: u64,
) {
    use core::cell::Cell;
    use core::num::NonZeroU16;

    use hdf5_pure_core::__private::ReadAt;
    use hdf5_pure_format::__private::{OwnedLink, OwnedLinkTarget};
    use test_util::btree::v1 as btree_v1;
    use test_util::image::Image;
    use test_util::local_heap;
    use test_util::symbol_table;
    use test_util::widths::Widths;

    use crate::address::{ImageFormat, RelativeAddress};
    use crate::datatype::CharacterSet;
    use crate::error::FormatError;
    use crate::source::{self, BytesSource, MetadataCacheConfig, MetadataCachingSource, Source};

    struct CountingSource {
        inner: BytesSource<Vec<u8>>,
        reads: Cell<u64>,
    }

    impl Source for CountingSource {
        fn len(&self) -> u64 {
            self.inner.len()
        }
        fn metadata_origin(&self) -> Result<u64, FormatError> {
            Ok(37)
        }
        fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
            self.reads.set(self.reads.get() + 1);
            self.inner.read_at(offset, buffer)
        }
    }

    let widths = Widths::EIGHT;
    let names = ["alpha", "beta"];
    let segment = local_heap::Segment::of_names(0, &names);
    let header_len = local_heap::header_len(widths);
    let mut image = Image::new();
    image.place(0, &vec![0; header_len]);
    let btree_len =
        btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0, 0], &[0], widths).len();
    let btree_at = image.append_aligned(&vec![0; btree_len], 8);
    let entries = [
        symbol_table::Entry::new(segment.offset_of(0), 0x1000),
        symbol_table::Entry {
            cache_type: 1,
            ..symbol_table::Entry::new(segment.offset_of(1), 0x2000)
        },
    ];
    let node = symbol_table::node(&entries, widths);
    let node_at = image.append_aligned(&node, 8) as u64;
    image.place(
        btree_at,
        &btree_v1::node_with_group_keys(btree_v1::NodeType::GROUP, 0, &[0, 0], &[node_at], widths),
    );
    let segment_at = image.append_aligned(&segment.bytes, 8) as u64;
    image.place(
        0,
        &local_heap::Segment::of_names(segment_at, &names).header(widths),
    );
    let message = SymbolTableMessage {
        btree_address: RelativeAddress::new(btree_at as u64),
        local_heap_address: RelativeAddress::ZERO,
    };
    let mut file = vec![0; usize::try_from(base).unwrap()];
    file.extend_from_slice(&image.build());

    let expected = vec![
        OwnedLink::new(
            b"alpha".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x1000),
            },
            None,
        )
        .unwrap(),
        OwnedLink::new(
            b"beta".to_vec(),
            CharacterSet::Ascii,
            OwnedLinkTarget::Hard {
                object_header_address: RelativeAddress::new(0x2000),
            },
            None,
        )
        .unwrap(),
    ];

    let borrowed = BytesSource::new(&file);
    let allocating = CountingSource {
        inner: BytesSource::new(file.clone()),
        reads: Cell::new(0),
    };
    let source: &dyn Source = if owned { &allocating } else { &borrowed };
    let cached = MetadataCachingSource::new(source, MetadataCacheConfig::new(8192));
    let format_widths = FormatWidths::from_sizes(8, 8).unwrap();
    let physical = source::physical_view(&cached, ImageFormat::new(format_widths, addresses(base)));
    let k = NonZeroU16::new(2);
    let first = resolve_v1_group_links(physical, &message, k).unwrap();
    assert_eq!(first, expected);
    let before = cached.metadata_cache_stats().unwrap();
    let reads = allocating.reads.get();
    let second = resolve_v1_group_links(physical, &message, k).unwrap();
    assert_eq!(second, first);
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
    let stored = physical.stored();
    let address = message.btree_address;
    let metadata = stored
        .read_metadata(address, btree_v1::SIGNATURE.len())
        .unwrap();
    assert_eq!(metadata.as_ref(), btree_v1::SIGNATURE);
    assert_eq!(
        metadata.offset(),
        base + address.get() + if owned { 37 } else { 0 }
    );
    assert_eq!(metadata.shared().is_some(), owned);
    if !owned {
        assert_eq!(
            metadata.as_ptr(),
            file[(base + address.get()).to_usize().unwrap()..].as_ptr()
        );
    }
    let retained = metadata.shared();
    drop(metadata);
    drop(cached);
    if let Some(retained) = retained {
        assert_eq!(retained.as_ref(), btree_v1::SIGNATURE);
        assert_eq!(retained.offset(), base + address.get() + 37);
    }
}

// Helper to extract dataset components from an object header
fn extract_dataset(
    _file_data: &[u8],
    hdr: &crate::object_header::ObjectHeader,
    widths: FormatWidths,
) -> (
    crate::datatype::Datatype,
    crate::dataspace::Dataspace,
    crate::data_layout::DataLayout,
) {
    let dt_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATATYPE)
        .unwrap()
        .data;
    let ds_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATASPACE)
        .unwrap()
        .data;
    let dl_data = &hdr
        .messages
        .iter()
        .find(|m| m.msg_type == MessageType::DATA_LAYOUT)
        .unwrap()
        .data;
    let dt = read::Datatype::from_record(dt_data)
        .unwrap()
        .into_datatype();
    let ds = crate::dataspace::Dataspace::from_record(ds_data, widths.lengths).unwrap();
    let dl = crate::data_layout::DataLayout::decode_prefix(dl_data, widths)
        .unwrap()
        .into_value()
        .into_layout();
    (dt, ds, dl)
}

fn get_root_sym_table(file_data: &[u8], sb: &crate::superblock::Superblock) -> SymbolTableMessage {
    let root_header = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        AddressMap::from_effective_base(sb.base_address())
            .to_physical(sb.root_group_address())
            .unwrap()
            .get()
            .to_usize()
            .unwrap(),
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (_, body) = root_header
        .message_bodies()
        .find(|(m, _)| m.msg_type == MessageType::SYMBOL_TABLE)
        .unwrap();
    body.decode::<SymbolTableMessage>(sb.offset_size())
        .unwrap()
        .into_value()
}

// Integration tests with real HDF5 files

#[test]
fn integration_simple_dataset_full_traversal() {
    let bytes = test_util::legacy::simple_dataset();
    let file_data = bytes.as_slice();
    let sb = crate::superblock::read(file_data).unwrap().superblock;
    let root_sym = get_root_sym_table(file_data, &sb);

    let entries = resolve_v1_group_entries_from_bytes(
        PhysicalBytes::new(file_data, addresses(0)),
        &root_sym,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
        group_leaf_node_k(&sb),
    )
    .unwrap();
    let data_entry = entries
        .iter()
        .find(|e| e.name == "data")
        .expect("should have 'data'");

    let hdr = crate::object_header::parse(
        file_data,
        AccessMode::ReadOnly,
        data_entry.object_header_address.get() as usize,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    )
    .unwrap();
    let (dt, ds, dl) = extract_dataset(
        file_data,
        &hdr,
        FormatWidths {
            offsets: sb.offset_size(),
            lengths: sb.length_size(),
        },
    );
    let raw = read_raw_data(file_data, &dl, &ds, &dt).unwrap();
    let values = data_read::read_as_f64(&raw, &dt).unwrap();
    assert_eq!(values, vec![1.0, 2.0, 3.0]);
}

fn read_raw_data(
    file_data: &[u8],
    layout: &DataLayout,
    dataspace: &Dataspace,
    datatype: &Datatype,
) -> Result<Vec<u8>, FormatError> {
    engine_data_read::read_raw_data_full(
        source::zero_base_bytes(file_data),
        RawReadSpec::parse(layout, dataspace, datatype, None, FillPattern::ZERO)?,
        TEST_WIDTHS,
    )
}

const TEST_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
