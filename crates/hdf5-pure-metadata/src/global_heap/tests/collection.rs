use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::{FileRegion, ReadAt};
use hdf5_pure_core::{FormatError, LengthWidth, PhysicalAddress};
use hdf5_pure_format::__private::GlobalHeapCollectionLocator;
use test_util::global_heap as test_global_heap;
use test_util::widths::Widths;

use crate::global_heap::collection::WINDOW;
use crate::global_heap::{CachedGlobalHeapCollection, GlobalHeapId, GlobalHeapReader};

#[test]
fn the_walk_reads_object_headers_as_metadata() {
    // The collection header, the first object header, and one window from the second on.
    let source = walk_for_the_last(&[b"hello", b"world"]);
    assert_eq!(
        (source.metadata_reads.get(), source.raw_reads.get()),
        (3, 1)
    );
}

#[test]
fn the_walk_reads_512_small_object_headers_in_at_most_32_reads() {
    // 512 objects of 8 bytes: 512 * (16 + 8) = 12,288 bytes of headers and data, three
    // windows' worth.
    let small = [0u8; 8];
    let payloads = vec![small.as_slice(); 512];
    let source = walk_for_the_last(&payloads);
    let reads = source.metadata_reads.get();
    assert!(
        reads <= 512 / 16,
        "walking 512 objects took {reads} reads, which scales with the object count rather \
         than the {} bytes of collection it covers",
        source.bytes.len()
    );
}

#[test]
fn the_walk_reads_at_most_a_window_and_32_bytes_a_header_between_large_objects() {
    // 64 objects of 5,000 bytes, each stride wider than a window.
    let large = vec![0u8; 5000];
    let payloads = vec![large.as_slice(); 64];
    let source = walk_for_the_last(&payloads);
    let read = source.metadata_bytes.get();
    let ceiling = WINDOW as usize + (64 + 2) * 32;
    assert!(
        read <= ceiling,
        "walking 64 objects of 5,000 bytes read {read} bytes of a {}-byte collection, \
         above the {ceiling} a header apiece costs",
        source.bytes.len()
    );
}

#[test]
fn the_walk_reads_at_most_a_window_and_32_bytes_a_header_between_alternating_objects() {
    // Alternating 8-byte and 5,000-byte objects, so half the strides fit in a window.
    let small = [0u8; 8];
    let large = vec![0u8; 5000];
    let payloads: Vec<&[u8]> = (1..=256)
        .map(|i| if i % 2 == 0 { &large[..] } else { &small[..] })
        .collect();
    let source = walk_for_the_last(&payloads);
    let read = source.metadata_bytes.get();
    let ceiling = WINDOW as usize + (256 + 2) * 32;
    assert!(
        read <= ceiling,
        "walking 256 alternating objects read {read} bytes of a {}-byte collection, \
         above the {ceiling} a header apiece costs",
        source.bytes.len()
    );
}

#[test]
fn cached_collection_matches_global_heap_reader_and_rejects_duplicate_indices() {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<CachedGlobalHeapCollection>();

    let collection_bytes = test_global_heap::collection(
        &[
            test_global_heap::Object::new(3, b"third"),
            test_global_heap::Object::new(1, b"first"),
            test_global_heap::Object::new(2, b"second"),
        ],
        Widths::EIGHT,
    );
    let address = PhysicalAddress::new(0);
    let cached =
        CachedGlobalHeapCollection::read(&collection_bytes.as_slice(), LengthWidth::Eight, address)
            .unwrap();
    assert_eq!(cached.address(), address);

    let ids: Vec<_> = [1u16, 2, 3]
        .into_iter()
        .map(|index| GlobalHeapId {
            collection: address,
            index: NonZeroU16::new(index).unwrap(),
        })
        .collect();
    let collection_slice = collection_bytes.as_slice();
    let mut reader = GlobalHeapReader::new(&collection_slice, LengthWidth::Eight, ids.clone());

    for (id, expected) in ids
        .into_iter()
        .zip([b"first".as_slice(), b"second", b"third"])
    {
        let payload_ref = cached.lookup(id.index).unwrap();
        let cached_bytes = collection_bytes
            .as_slice()
            .read_bytes(
                payload_ref.range().start(),
                usize::try_from(payload_ref.range().length()).unwrap(),
            )
            .unwrap();
        let reader_bytes = reader.read(id, expected.len() as u64).unwrap();
        assert_eq!(cached_bytes, expected);
        assert_eq!(cached_bytes, reader_bytes);
    }

    assert_eq!(
        cached.lookup(NonZeroU16::new(9).unwrap()).unwrap_err(),
        FormatError::GlobalHeapObjectNotFound {
            collection_address: 0,
            index: 9,
        }
    );

    let duplicate_bytes = test_global_heap::collection(
        &[
            test_global_heap::Object::new(1, b"first"),
            test_global_heap::Object::new(1, b"second"),
        ],
        Widths::EIGHT,
    );
    let duplicate_slice = duplicate_bytes.as_slice();
    let dup_id = GlobalHeapId {
        collection: address,
        index: NonZeroU16::new(1).unwrap(),
    };
    let expected = FormatError::DuplicateGlobalHeapObjectIndex {
        collection_address: 0,
        index: 1,
    };
    assert_eq!(
        CachedGlobalHeapCollection::read(&duplicate_slice, LengthWidth::Eight, address)
            .unwrap_err(),
        expected
    );
    assert_eq!(
        GlobalHeapReader::new(&duplicate_slice, LengthWidth::Eight, [dup_id])
            .read(dup_id, 5)
            .unwrap_err(),
        expected
    );
}

#[test]
fn cached_collection_from_entries_deduplicates_duplicate_indices_with_last_wins() {
    let collection_bytes = test_global_heap::collection(
        &[
            test_global_heap::Object::new(1, b"first"),
            test_global_heap::Object::new(2, b"second"),
            test_global_heap::Object::new(3, b"third"),
        ],
        Widths::EIGHT,
    );
    let address = PhysicalAddress::new(0);
    let locator = GlobalHeapCollectionLocator::new(address, LengthWidth::Eight);
    let header_range = locator.parse_range().unwrap();
    let collection = locator
        .parse(
            FileRegion::new(
                header_range,
                &collection_bytes[..usize::try_from(header_range.length()).unwrap()],
            )
            .unwrap(),
        )
        .unwrap();
    let mut walk = collection.walk();
    let mut refs = Vec::new();
    while let Some(range) = walk.parse_range() {
        let start = usize::try_from(range.start().get()).unwrap();
        let end = usize::try_from(range.end().get()).unwrap();
        if let Some(object) = walk
            .parse(FileRegion::new(range, &collection_bytes[start..end]).unwrap())
            .unwrap()
        {
            refs.push(object.payload());
        }
    }
    let idx1 = NonZeroU16::new(1).unwrap();
    let idx2 = NonZeroU16::new(2).unwrap();
    let cached = CachedGlobalHeapCollection::from_entries(
        address,
        vec![
            (idx2, refs[0]),
            (idx1, refs[0]),
            (idx1, refs[1]),
            (idx2, refs[2]),
            (idx1, refs[2]),
        ],
    );
    assert_eq!(cached.lookup(idx1).unwrap().range(), refs[2].range());
    assert_eq!(cached.lookup(idx2).unwrap().range(), refs[2].range());
}

/// Reads the last of `payloads` from a collection that holds them at the indices 1, 2, and so
/// on, and returns the source with its counts of the reads.
fn walk_for_the_last(payloads: &[&[u8]]) -> CountingSource {
    let objects: Vec<_> = (1..)
        .zip(payloads)
        .map(|(index, data)| test_global_heap::Object::new(index, data))
        .collect();
    let source = CountingSource {
        bytes: test_global_heap::collection(&objects, Widths::EIGHT),
        metadata_reads: Cell::new(0),
        metadata_bytes: Cell::new(0),
        raw_reads: Cell::new(0),
    };
    let last = GlobalHeapId {
        collection: PhysicalAddress::new(0),
        index: NonZeroU16::new(u16::try_from(payloads.len()).unwrap()).unwrap(),
    };
    let last_payload = payloads[payloads.len() - 1];
    assert_eq!(
        GlobalHeapReader::new(&source, LengthWidth::Eight, [last])
            .read(last, last_payload.len() as u64)
            .unwrap(),
        last_payload
    );
    source
}

/// A source over `bytes` that counts its reads.
struct CountingSource {
    bytes: Vec<u8>,
    metadata_reads: Cell<usize>,
    metadata_bytes: Cell<usize>,
    raw_reads: Cell<usize>,
}

impl ReadAt<PhysicalAddress> for CountingSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.raw_reads.set(self.raw_reads.get() + 1);
        self.bytes.as_slice().read_into(address, buf)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        self.metadata_reads.set(self.metadata_reads.get() + 1);
        self.metadata_bytes.set(self.metadata_bytes.get() + len);
        self.bytes.as_slice().read_bytes(address, len)
    }
}
