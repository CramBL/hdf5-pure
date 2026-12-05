use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::PhysicalAddress;
use rstest::rstest;
use test_util::global_heap as test_global_heap;
use test_util::widths::Widths;

use crate::error::FormatError;
use crate::global_heap::collection::WINDOW;
use crate::global_heap::{self, GlobalHeapId, GlobalHeapReader};
use crate::width::LengthWidth;

#[rstest]
#[case::two(LengthWidth::Two)]
#[case::four(LengthWidth::Four)]
#[case::eight(LengthWidth::Eight)]
fn collected_members_preserve_walk_framing_and_reads(#[case] lengths: LengthWidth) {
    let source = CountingSource {
        bytes: test_global_heap::collection(
            &[
                test_global_heap::Object::new(7, b"first"),
                test_global_heap::Object {
                    index: u16::MAX,
                    reference_count: u16::MAX,
                    data: b"last",
                },
            ],
            Widths::new(8, usize::from(lengths.get())),
        ),
        metadata_reads: Cell::new(0),
        metadata_bytes: Cell::new(0),
        raw_reads: Cell::new(0),
    };
    let address = PhysicalAddress::new(0);
    let mut walked = Vec::new();
    let range =
        global_heap::walk_collection(&source, lengths, address, |object| walked.push(object))
            .unwrap();
    let reads = source.metadata_reads.replace(0);
    let bytes = source.metadata_bytes.replace(0);
    let collected = global_heap::collect_members(&source, lengths, address, |_| {}).unwrap();
    assert_eq!(collected.range(), range);
    assert_eq!(collected.members(), walked);
    assert_eq!(
        collected
            .members()
            .iter()
            .map(|member| (
                member.index().get(),
                member.reference_count(),
                member.range().start().get(),
                member.range().length(),
                member.payload().range().start().get(),
                member.payload().range().length(),
            ))
            .collect::<Vec<_>>(),
        [(7, 1, 16, 24, 32, 5), (u16::MAX, u16::MAX, 40, 24, 56, 4)]
    );
    assert_eq!(source.metadata_reads.get(), reads);
    assert_eq!(source.metadata_bytes.get(), bytes);
    assert_eq!(source.raw_reads.get(), 0);
}

#[rstest]
#[case::explicit_free_header(0)]
#[case::implied_free_tail(4056)]
fn member_collection_requires_the_complete_source_allocation(
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
    #[case] payload_len: usize,
) {
    let payload = vec![9; payload_len];
    let mut bytes = test_global_heap::collection_of_size(
        &[test_global_heap::Object::new(1, &payload)],
        Widths::new(8, usize::from(lengths.get())),
        4096,
    );
    let expected = u64::try_from(bytes.len()).unwrap();
    bytes.pop();
    let source = CountingSource {
        bytes,
        metadata_reads: Cell::new(0),
        metadata_bytes: Cell::new(0),
        raw_reads: Cell::new(0),
    };
    let error = global_heap::collect_members(&source, lengths, PhysicalAddress::new(0), |_| {})
        .err()
        .unwrap();
    assert_eq!(
        error,
        FormatError::UnexpectedSourceEof {
            expected,
            available: expected - 1,
        }
    );
    assert_eq!(source.metadata_reads.get(), 1);
    assert_eq!(source.raw_reads.get(), 0);
}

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
    let source = walk_for_the_last(&[[0u8; 8].as_slice(); 512]);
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
    let source = walk_for_the_last(&[[0u8; 5000].as_slice(); 64]);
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
    let large = [0u8; 5000];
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
