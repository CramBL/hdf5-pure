//! Coalesced reads of adjacent chunks.
//!
//! A [`ChunkSpanReader`] merges adjacent or overlapping chunks into spans, reads each span in one
//! [`ReadAt::read_into`] call, and serves each chunk's bytes from the buffered span. A span of
//! multiple chunks is at most [`MAX_SPAN_BYTES`] bytes long, and the reader buffers one span at a
//! time.
//!
//! The caller plans spans over only the chunks it fetches, because the reader reads every byte of
//! each planned span, including any skipped chunk inside it. When the caller requests chunks in
//! ascending address order, the reader reads each span once. For out-of-order requests, the reader
//! returns the same bytes and rereads any span it already evicted.

use alloc::vec::Vec;

use hdf5_pure_core::__private::AddressRangeExt as _;
use hdf5_pure_core::__private::ByteLength;
use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::AddressRange;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::RelativeAddress;

/// The longest span of more than one chunk that a [`ChunkSpanReader`] reads in one call.
///
/// The limit bounds the memory of a read of a dataset whose chunks lie end to end, such as one of
/// 4 KiB chunks written in one pass.
pub const MAX_SPAN_BYTES: u64 = 256 * 1024;

/// Serves a planned set of chunks from coalesced reads.
///
/// Construct the reader with [`Self::new`] from the chunks the caller fetches (see the module
/// documentation), then request each chunk with [`Self::chunk_bytes`] in ascending address order.
/// If the chunk lies in the buffered span, the reader serves it from memory. Otherwise, the reader
/// reads its containing span first.
#[derive(Debug)]
pub struct ChunkSpanReader {
    /// Sorted by `start`, and non-overlapping by construction.
    spans: Vec<AddressRange<RelativeAddress>>,
    /// The span currently buffered in `buf`, or `None` when `buf` is empty or stale.
    held: Option<AddressRange<RelativeAddress>>,
    buf: Vec<u8>,
    /// Buffers a chunk outside every planned span, so serving it does not evict `held`.
    scratch: Vec<u8>,
}

impl ChunkSpanReader {
    /// Plans shared reads for adjacent or overlapping chunks in stored-address coordinates.
    ///
    /// Returns `None` if no chunks can share a read or a chunk's exclusive end exceeds
    /// [`u64::MAX`]. The caller reads each chunk directly in that case.
    pub fn new<I, N>(chunks: I) -> Option<Self>
    where
        I: IntoIterator<Item = (RelativeAddress, N)>,
        N: Into<u64>,
    {
        let mut ranges: Vec<_> = chunks
            .into_iter()
            .map(|(address, size)| AddressRange::new(address, size.into()))
            .collect::<Result<_, _>>()
            .ok()?;
        if ranges.len() < 2 {
            return None;
        }
        ranges.sort_unstable_by_key(|s| s.start());

        let mut spans: Vec<AddressRange<RelativeAddress>> = Vec::new();
        for range in ranges.iter().copied() {
            match spans.last_mut() {
                // Adjacent to the span being built (`start == last.end`) or
                // overlapping it, and within the budget measured from that span's
                // start. The bound is `last.end`: one byte more would bridge a
                // one-byte gap and read a byte outside every chunk.
                Some(last)
                    if range.start() <= last.end()
                        && range
                            .end()
                            .checked_distance_from(last.start())
                            .is_some_and(|length| length <= MAX_SPAN_BYTES) =>
                {
                    *last = AddressRange::new(
                        last.start(),
                        last.end()
                            .max(range.end())
                            .checked_distance_from(last.start())?,
                    )
                    .ok()?;
                }
                _ => spans.push(range),
            }
        }

        // Nothing merged, so every span is one chunk and there is nothing here
        // the direct path does not already do.
        if spans.len() == ranges.len() {
            return None;
        }
        Some(Self {
            spans,
            held: None,
            buf: Vec::new(),
            scratch: Vec::new(),
        })
    }

    /// Returns a chunk's bytes, reading its containing span if it is not buffered.
    ///
    /// The caller supplies a stored-coordinate view of the opened image used to plan the chunks.
    /// Checks that the span fits within `source` before reserving buffer space.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the chunk's exclusive end exceeds [`u64::MAX`],
    /// [`FormatError::UnexpectedSourceEof`] if the span extends past the length of `source`,
    /// [`FormatError::ValueTooLargeForPlatform`] if a span's length exceeds [`usize::MAX`], and
    /// [`FormatError::AllocationFailed`] if reserving the span buffer fails. Propagates source
    /// read errors.
    pub fn chunk_bytes<S: ReadAt<RelativeAddress> + ?Sized>(
        &mut self,
        source: &S,
        address: RelativeAddress,
        len: usize,
    ) -> Result<&[u8], FormatError> {
        let required = AddressRange::new(address, len as u64)?;

        let span = match self.held {
            Some(span) if span.contains(required) => span,
            _ => {
                let Some(span) = self.span_containing(required) else {
                    // Outside every planned span. Read it directly without evicting
                    // the buffered span.
                    self.scratch = source.read_bytes(address, len)?;
                    return Ok(&self.scratch);
                };
                // Reuse the buffer in place so peak memory stays at one span. Clear
                // `held` before reading so a failed read cannot leave stale bytes
                // marked as valid.
                self.held = None;
                span.require_within(source.len())?;
                let span_len = ByteLength::new(span.length()).to_usize()?;
                self.buf
                    .try_reserve(span_len.saturating_sub(self.buf.len()))
                    .map_err(|source| FormatError::AllocationFailed {
                        values: span_len,
                        source,
                    })?;
                self.buf.resize(span_len, 0);
                source.read_into(span.start(), &mut self.buf)?;
                self.held = Some(span);
                span
            }
        };

        let lo = ByteLength::new(
            address
                .checked_distance_from(span.start())
                .ok_or_else(|| FormatError::Internal("a held chunk precedes its span".into()))?,
        )
        .to_usize()?;
        lo.checked_add(len)
            .and_then(|hi| self.buf.get(lo..hi))
            .ok_or(FormatError::UnexpectedEof {
                expected: lo.saturating_add(len),
                available: self.buf.len(),
            })
    }

    fn span_containing(
        &self,
        required: AddressRange<RelativeAddress>,
    ) -> Option<AddressRange<RelativeAddress>> {
        let idx = match self
            .spans
            .binary_search_by_key(&required.start(), |s| s.start())
        {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        self.spans
            .get(idx)
            .copied()
            .filter(|s| s.contains(required))
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;

    use hdf5_pure_core::__private::ByteLength;
    use hdf5_pure_core::__private::ReadAt;
    use hdf5_pure_core::AddressRange;
    use hdf5_pure_core::FormatError;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_core::RelativeAddress;
    use rstest::rstest;

    use super::{ChunkSpanReader, MAX_SPAN_BYTES};

    /// A source that records every read it serves.
    struct CountingSource {
        bytes: Vec<u8>,
        reads: Cell<usize>,
        bytes_read: Cell<usize>,
        largest: Cell<usize>,
    }

    impl CountingSource {
        fn new(len: usize) -> Self {
            Self {
                bytes: (0..len).map(|i| i as u8).collect(),
                reads: Cell::new(0),
                bytes_read: Cell::new(0),
                largest: Cell::new(0),
            }
        }
    }

    impl ReadAt<RelativeAddress> for CountingSource {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_into(&self, address: RelativeAddress, buf: &mut [u8]) -> Result<(), FormatError> {
            self.reads.set(self.reads.get() + 1);
            self.bytes_read.set(self.bytes_read.get() + buf.len());
            self.largest.set(self.largest.get().max(buf.len()));
            ReadAt::read_into(
                self.bytes.as_slice(),
                PhysicalAddress::new(address.get()),
                buf,
            )
        }
    }

    /// Returns `count` contiguous chunks of `size` bytes starting at `start`.
    fn run(start: u64, size: u32, count: usize) -> Vec<(RelativeAddress, u32)> {
        (0..count)
            .map(|i| {
                (
                    RelativeAddress::new(start + i as u64 * u64::from(size)),
                    size,
                )
            })
            .collect()
    }

    #[test]
    fn one_read_serves_a_whole_run_of_chunks() {
        let chunks = run(16, 8, 100);
        let source = CountingSource::new(4096);
        let mut reader = ChunkSpanReader::new(chunks.clone()).expect("a run of chunks coalesces");

        for &(address, _) in &chunks {
            let bytes = reader.chunk_bytes(&source, address, 8).unwrap();
            let expected: Vec<u8> = (address.get()..address.get() + 8)
                .map(|b| b as u8)
                .collect();
            assert_eq!(bytes, &expected[..], "chunk at {address:?}");
        }

        // One read for the whole run, and not a byte beyond it.
        assert_eq!(source.reads.get(), 1);
        assert_eq!(source.bytes_read.get(), 800);
    }

    #[test]
    fn a_long_run_is_split_at_the_budget() {
        // 40 chunks of 8 KiB (320 KiB) split at the 256 KiB budget into spans of 32 and 8 chunks.
        let chunks = run(0, 8192, 40);
        let source = CountingSource::new(40 * 8192);
        let mut reader = ChunkSpanReader::new(chunks.clone()).expect("adjacent chunks coalesce");

        for &(address, size) in &chunks {
            let bytes = reader.chunk_bytes(&source, address, size as usize).unwrap();
            assert_eq!(bytes.len(), 8192);
            assert_eq!(bytes[0], address.get() as u8);
        }

        assert_eq!(source.reads.get(), 2, "320 KiB of chunks is two spans");
        assert_eq!(source.largest.get(), 32 * 8192, "the first span is full");
        assert_eq!(source.bytes_read.get(), 40 * 8192);
    }

    #[test]
    fn chunks_that_are_not_adjacent_are_left_to_the_direct_path() {
        let scattered: Vec<(RelativeAddress, u32)> = (0..16)
            .map(|i| (RelativeAddress::new(i * 4096), 8))
            .collect();
        assert!(ChunkSpanReader::new(scattered).is_none());
    }

    #[test]
    fn a_one_byte_gap_is_not_bridged() {
        let gapped: Vec<(RelativeAddress, u32)> = (0..16)
            .map(|i| (RelativeAddress::new(i * 33), 32))
            .collect();
        assert!(
            ChunkSpanReader::new(gapped).is_none(),
            "chunks one byte apart are not adjacent"
        );

        // Four adjacent chunks, a one-byte gap, and four more split into two spans.
        let mut mixed = run(0, 32, 4);
        mixed.extend(run(4 * 32 + 1, 32, 4));
        let source = CountingSource::new(1024);
        let mut reader = ChunkSpanReader::new(mixed.clone()).expect("the runs coalesce");
        for &(address, size) in &mixed {
            reader.chunk_bytes(&source, address, size as usize).unwrap();
        }
        assert_eq!(source.reads.get(), 2, "the gap splits the run");
        assert_eq!(
            source.bytes_read.get(),
            8 * 32,
            "the byte between the runs was not read"
        );
    }

    #[test]
    fn a_single_chunk_is_left_to_the_direct_path() {
        assert!(ChunkSpanReader::new(run(0, 64, 1)).is_none());
    }

    #[test]
    fn a_partly_adjacent_layout_still_coalesces_its_runs() {
        // Two runs of four, far apart: two spans, so two reads for eight chunks.
        let mut chunks = run(0, 32, 4);
        chunks.extend(run(100_000, 32, 4));
        let source = CountingSource::new(200_000);
        let mut reader = ChunkSpanReader::new(chunks.clone()).expect("two runs coalesce");

        for &(address, _) in &chunks {
            reader.chunk_bytes(&source, address, 32).unwrap();
        }
        assert_eq!(source.reads.get(), 2);
        assert_eq!(source.bytes_read.get(), 8 * 32);
    }

    #[test]
    fn a_chunk_outside_every_span_is_read_directly() {
        let chunks = run(0, 32, 8);
        let source = CountingSource::new(200_000);
        let mut reader = ChunkSpanReader::new(chunks).expect("adjacent chunks coalesce");

        reader
            .chunk_bytes(&source, RelativeAddress::new(0), 32)
            .unwrap();
        assert_eq!(source.reads.get(), 1);

        // Read a chunk outside every planned span directly.
        let stray = reader
            .chunk_bytes(&source, RelativeAddress::new(100_000), 4)
            .unwrap()
            .to_vec();
        assert_eq!(stray, vec![160u8, 161, 162, 163]);
        assert_eq!(source.reads.get(), 2);

        // The reader serves the remaining chunks from the buffered span without another read.
        reader
            .chunk_bytes(&source, RelativeAddress::new(224), 32)
            .unwrap();
        assert_eq!(source.reads.get(), 2);
    }

    #[test]
    fn a_chunk_larger_than_the_budget_is_read_on_its_own() {
        // Read one over-budget chunk alone, then eight 64-byte chunks in one span.
        let big = MAX_SPAN_BYTES + 40 * 1024;
        let big_usize = ByteLength::new(big).to_usize().unwrap();
        let mut chunks = vec![(RelativeAddress::new(0), u32::try_from(big).unwrap())];
        chunks.extend(run(big, 64, 8));

        let source = CountingSource::new(big_usize + 8 * 64);
        let mut reader = ChunkSpanReader::new(chunks.clone()).expect("the small chunks coalesce");

        assert_eq!(
            reader
                .chunk_bytes(&source, RelativeAddress::new(0), big_usize)
                .unwrap()
                .len(),
            big_usize
        );
        assert_eq!(source.largest.get(), big_usize, "the big chunk read alone");

        for &(address, _) in &chunks[1..] {
            reader.chunk_bytes(&source, address, 64).unwrap();
        }
        // The big chunk, then one span over the eight small ones.
        assert_eq!(source.reads.get(), 2);
        assert_eq!(source.bytes_read.get(), big_usize + 8 * 64);
    }

    #[test]
    fn chunks_are_served_whatever_order_they_are_asked_for() {
        let chunks = run(64, 16, 8);
        let source = CountingSource::new(1024);
        let mut reader = ChunkSpanReader::new(chunks.clone()).expect("adjacent chunks coalesce");

        for &(address, _) in chunks.iter().rev() {
            let bytes = reader.chunk_bytes(&source, address, 16).unwrap();
            assert_eq!(bytes[0], address.get() as u8);
        }
        assert_eq!(source.reads.get(), 1, "one span serves both directions");
    }

    #[test]
    fn a_short_span_reads_its_own_length_after_a_longer_one() {
        let mut chunks = run(0, 64, 8); // 512 bytes
        chunks.extend(run(100_000, 8, 2)); // 16 bytes, far away
        let source = CountingSource::new(200_000);
        let mut reader = ChunkSpanReader::new(chunks).expect("two runs coalesce");

        reader
            .chunk_bytes(&source, RelativeAddress::new(0), 64)
            .unwrap();
        let before = source.bytes_read.get();
        let short = reader
            .chunk_bytes(&source, RelativeAddress::new(100_000), 8)
            .unwrap();
        assert_eq!(short, &[160u8, 161, 162, 163, 164, 165, 166, 167]);
        assert_eq!(source.bytes_read.get() - before, 16, "the short span's own");
    }

    #[rstest]
    #[case::maximum_end(u64::MAX - 16, 8, true)]
    #[case::overflow(u64::MAX - 15, 8, false)]
    fn span_planning_requires_representable_ends(
        #[case] start: u64,
        #[case] size: u64,
        #[case] expected: bool,
    ) {
        let chunks = [
            (RelativeAddress::new(start), size),
            (RelativeAddress::new(start + size), size),
        ];
        let reader = ChunkSpanReader::new(chunks);
        assert_eq!(reader.is_some(), expected);
        if let Some(reader) = reader {
            assert_eq!(
                reader.spans,
                vec![AddressRange::new(RelativeAddress::new(start), 16).unwrap()]
            );
        }
    }

    #[test]
    fn chunk_reads_reject_overflow_before_reading_the_source() {
        let mut reader = ChunkSpanReader::new(run(0, 8, 2)).unwrap();
        let source = CountingSource::new(16);
        assert_eq!(
            reader
                .chunk_bytes(&source, RelativeAddress::new(u64::MAX), 1)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1
            }
        );
        assert_eq!(source.reads.get(), 0);
    }

    #[test]
    fn chunk_reads_reject_out_of_bounds_span_before_allocating() {
        let huge = usize::try_from(u32::MAX).unwrap();
        let mut chunks = run(0, 8, 2);
        chunks.push((RelativeAddress::new(64), u32::MAX));
        let mut reader = ChunkSpanReader::new(chunks).unwrap();
        let source = CountingSource::new(128);
        assert_eq!(
            reader
                .chunk_bytes(&source, RelativeAddress::new(64), huge)
                .unwrap_err(),
            FormatError::UnexpectedSourceEof {
                expected: 64 + u64::from(u32::MAX),
                available: 128,
            }
        );
        assert_eq!(reader.buf.capacity(), 0);
        assert_eq!(source.reads.get(), 0);
    }
}
