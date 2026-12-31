use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "std")]
use hdf5_pure_core::__private::{FileRange, MetadataBytesExt as _};
#[cfg(feature = "std")]
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::{FractalHeapHeader, FractalHeapIdLayout, FractalHeapIdView};
#[cfg(feature = "std")]
use rstest::rstest;
#[cfg(feature = "std")]
use test_util::fractal_heap;
#[cfg(feature = "std")]
use test_util::widths::Widths;

use super::test_source::ObservedSource;
use super::*;
use crate::access_mode::AccessMode;
use crate::address::RelativeAddress;
#[cfg(feature = "std")]
use crate::address::{AddressMap, BaseAddress};
#[cfg(feature = "std")]
use crate::convert::Narrow as _;
#[cfg(feature = "std")]
use crate::error::FormatError;
use crate::source;
#[cfg(feature = "std")]
use crate::source::{
    BytesSource, MetadataCacheConfig, MetadataCachingSource, PhysicalBytes, ReadSeekSource, Source,
};
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};

fn parse_id<'a>(header: &FractalHeapHeader, bytes: &'a [u8]) -> FractalHeapIdView<'a> {
    FractalHeapIdLayout::new(header, OffsetWidth::Eight, LengthWidth::Eight)
        .parse(bytes)
        .unwrap()
}

#[cfg(feature = "std")]
#[rstest]
#[case::resident(true, false, false)]
#[case::borrowed(false, false, false)]
#[case::cached_borrowed(false, false, true)]
#[case::owned(false, true, false)]
#[case::cached_owned(false, true, true)]
fn metadata_reads_preserve_physical_ranges_borrowing_and_cache_owners(
    #[case] resident: bool,
    #[case] owned: bool,
    #[case] cache: bool,
    #[values(0, 512)] base: u64,
) {
    let bytes = vec![23; base.to_usize().unwrap() + 64];
    let borrowed = BytesSource::new(&bytes);
    let allocating = AllocatingSource {
        bytes: &bytes,
        origin: 37,
    };
    let source: &dyn Source = if owned { &allocating } else { &borrowed };
    let cached = MetadataCachingSource::new(
        source,
        if cache {
            MetadataCacheConfig::new(64)
        } else {
            MetadataCacheConfig::disabled()
        },
    );
    let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
    let stored = source::stored_view(&cached, addresses);
    let source = if resident {
        HeapSource::resident(PhysicalBytes::new(&bytes, addresses).stored().unwrap())
    } else {
        HeapSource::new(&stored)
    };
    let range = FileRange::new(
        PhysicalAddress::new(base + 13 + if owned { 37 } else { 0 }),
        3,
    )
    .unwrap();
    let first = source.read_range(range).unwrap();
    let second = source.read_range(range).unwrap();
    assert_eq!(first.range(), range);
    assert_eq!(second.range(), range);
    assert_eq!(first.as_ref(), [23; 3]);
    assert_eq!(second.as_ref(), [23; 3]);
    assert_eq!(first.shared().is_some(), owned);
    if !owned {
        assert_eq!(
            first.as_ptr(),
            bytes[base.to_usize().unwrap() + 13..].as_ptr()
        );
    } else if cache {
        assert_eq!(first.as_ptr(), second.as_ptr());
    }
    if cache {
        let stats = cached.metadata_cache_stats().unwrap();
        assert_eq!(
            (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
            if owned { (1, 1, 1, 3) } else { (0, 2, 0, 0) },
        );
    } else {
        assert_eq!(cached.metadata_cache_stats(), None);
    }
    let retained = first.shared();
    drop(first);
    drop(second);
    drop(cached);
    if let Some(retained) = retained {
        assert_eq!(retained.as_ref(), [23; 3]);
        assert_eq!(retained.range(), range);
    }
}

#[cfg(feature = "std")]
struct AllocatingSource<'a> {
    bytes: &'a [u8],
    origin: u64,
}

#[cfg(feature = "std")]
impl Source for AllocatingSource<'_> {
    fn len(&self) -> u64 {
        self.bytes.len().to_u64()
    }
    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin)
    }
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FormatError> {
        BytesSource::new(self.bytes).read_at(offset, buffer)
    }
}

#[cfg(feature = "std")]
#[test]
fn streaming_managed_object_matches_buffered() {
    let file_data = fractal_heap::heap_with_one_object(b"Hello, World!", Widths::EIGHT);

    let hdr = FractalHeapHeader::parse_at(&file_data, 0, FORMAT_WIDTHS).unwrap();
    let dblock_header_size = 5 + 8 + (hdr.max_heap_size as usize).div_ceil(8);
    let payload = (dblock_header_size as u64) | (13u64 << hdr.max_heap_size);
    let mut id = vec![0u8; 7];
    for i in 0..6 {
        id[1 + i] = ((payload >> (i * 8)) & 0xFF) as u8;
    }

    let buffered = HeapObjectReader::new(
        HeapSource::resident(source::zero_base_bytes(&file_data)),
        hdr.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .read(parse_id(&hdr, &id))
    .unwrap();

    let mem = BytesSource::new(&file_data);
    let stored_mem = source::zero_base_source(&mem);
    let (hdr_mem, _) = read_header_and_range_from_source(
        &HeapSource::new(&stored_mem),
        RelativeAddress::ZERO,
        FORMAT_WIDTHS,
    )
    .unwrap();
    let from_mem = HeapObjectReader::new(
        HeapSource::new(&stored_mem),
        hdr_mem.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .read(parse_id(&hdr_mem, &id))
    .unwrap();

    let seek = ReadSeekSource::new(std::io::Cursor::new(file_data)).unwrap();
    let stored_seek = source::zero_base_source(&seek);
    let (hdr_seek, _) = read_header_and_range_from_source(
        &HeapSource::new(&stored_seek),
        RelativeAddress::ZERO,
        FORMAT_WIDTHS,
    )
    .unwrap();
    let from_seek = HeapObjectReader::new(
        HeapSource::new(&stored_seek),
        hdr_seek.clone(),
        RelativeAddress::ZERO,
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    )
    .read(parse_id(&hdr_seek, &id))
    .unwrap();

    assert_eq!(buffered, b"Hello, World!");
    assert_eq!(from_mem, buffered);
    assert_eq!(from_seek, buffered);
}

#[test]
fn a_reader_requests_the_huge_index_once_per_batch() {
    const COUNT: u64 = 5;

    let mut builder = crate::FileBuilder::new();
    for i in 0..COUNT {
        builder.set_attr(
            &format!("a{i}"),
            crate::AttrValue::StringArray(vec![format!("{i:0700}"); 100]),
        );
    }
    builder.create_dataset("x").with_data::<f64>(&[1.0]);
    let bytes = builder.finish().unwrap();

    let frhp = bytes
        .windows(4)
        .position(|w| w == b"FRHP")
        .expect("dense storage writes a fractal heap");
    let heap = FractalHeapHeader::parse_at(&bytes, frhp, FORMAT_WIDTHS).unwrap();

    let heap_id = |id: u64| {
        let mut bytes = vec![0u8; heap.heap_id_length as usize];
        bytes[0] = 0x10;
        for (i, slot) in bytes[1..].iter_mut().take(8).enumerate() {
            *slot = ((id >> (i * 8)) & 0xFF) as u8;
        }
        bytes
    };
    let ids: Vec<Vec<u8>> = (1..=COUNT).map(heap_id).collect();

    let mut reader = HeapObjectReader::new(
        HeapSource::resident(source::zero_base_bytes(&bytes)),
        heap.clone(),
        RelativeAddress::new(frhp as u64),
        AccessMode::ReadOnly,
        FORMAT_WIDTHS,
    );
    let buffered: Vec<Vec<u8>> = ids
        .iter()
        .map(|id| reader.read(parse_id(&heap, id)).unwrap())
        .collect();
    let source = ObservedSource::new(&bytes);
    let stored = source::zero_base_source(&source);
    let open = || {
        HeapObjectReader::new(
            HeapSource::new(&stored),
            heap.clone(),
            RelativeAddress::new(frhp as u64),
            AccessMode::ReadOnly,
            FORMAT_WIDTHS,
        )
    };
    let mut reader = open();
    let streamed: Vec<Vec<u8>> = ids
        .iter()
        .map(|id| reader.read(parse_id(&heap, id)).unwrap())
        .collect();
    assert_eq!(heap.huge_objects_count, COUNT);
    let tracker = heap.btree_huge_objects_address.get();
    assert_eq!(source.reads_at(tracker), 1);

    source.reads.borrow_mut().clear();
    for (id, expected) in ids.iter().zip(&streamed) {
        assert_eq!(open().read(parse_id(&heap, id)).unwrap(), *expected);
    }
    assert_eq!(source.reads_at(tracker), COUNT as usize);
    assert_eq!(streamed, buffered);
}
