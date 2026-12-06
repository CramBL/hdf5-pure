//! Measures version 1 chunk-node reads from borrowed input and shared metadata allocations.
//!
//! Parameters are node-body lengths in bytes. Each timed iteration reads a fixed population.
//! Fixture construction, shared-entry setup, and decoded-value checks run outside timing.
//!
//! Allocation measurements run after timing with positive controls that allocate a node body.
//! `node_allocation` rows report the source mode, body length, allocation count, allocated bytes,
//! peak bytes, live bytes, and bytes returned through vector metadata reads.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint;

use criterion::{BenchmarkId, Criterion, Throughput};
use hdf5_pure_core::__private::{FileRange, ReadAt, StoredAddressExt};
use hdf5_pure_core::{FormatError, MetadataBytes, OffsetWidth, PhysicalAddress, StoredAddress};
use hdf5_pure_format::__private::{
    BTreeV1ChunkNode, BTreeV1ChunkNodeBytes, BTreeV1NodeHeader, Narrow,
};
use test_util::allocation;
use test_util::btree::v1 as btree_v1;
use test_util::widths::Widths;

#[global_allocator]
static ALLOC: heapscope::Alloc = heapscope::Alloc::system();

fn main() {
    let fixtures: Vec<_> = [1, 32, 512, 2048].map(Fixture::new).into();
    let mut criterion = Criterion::default().configure_from_args();
    for fixture in &fixtures {
        fixture.time_reads(&mut criterion);
    }
    criterion.final_summary();
    for fixture in &fixtures {
        fixture.measure_reads();
    }
}

struct Fixture {
    entries: u16,
    node_len: usize,
    offsets: Vec<u64>,
    borrowed: Vec<u8>,
    shared: SharedNodeReader,
}

impl Fixture {
    fn new(entries: u16) -> Self {
        let keys: Vec<_> = (0..=entries)
            .map(|index| btree_v1::chunk_key(4, 0, &[u64::from(index), 0]))
            .collect();
        let children: Vec<_> = (0..entries)
            .map(|index| 0x1000 + u64::from(index) * 4)
            .collect();
        let node = btree_v1::node(
            btree_v1::NodeType::CHUNK,
            0,
            &keys,
            &children,
            Widths::EIGHT,
        );
        let node_len = node.len();
        let image = node.repeat(POPULATION);
        let offsets: Vec<_> = (0..POPULATION)
            .map(|index| (index * node_len).to_u64())
            .collect();
        let header_len = BTreeV1NodeHeader::encoded_len(OffsetWidth::Eight);
        let body_len = node_len - header_len;
        let shared = SharedNodeReader::new(&image, &offsets, header_len, body_len);
        let fixture = Self {
            entries,
            node_len,
            offsets,
            borrowed: image,
            shared,
        };
        for &offset in &fixture.offsets {
            fixture.check_read(fixture.borrowed.as_slice(), offset);
            fixture.check_read(&fixture.shared, offset);
        }
        fixture.check_shared((2 * POPULATION).to_u64(), 0);
        fixture.shared.reset_counters();
        fixture
    }

    fn time_reads(&self, criterion: &mut Criterion) {
        self.time_source(criterion, SourceMode::Borrowed, self.borrowed.as_slice());
        self.time_source(criterion, SourceMode::Shared, &self.shared);
    }

    fn time_source(
        &self,
        criterion: &mut Criterion,
        mode: SourceMode,
        reader: &(impl ReadAt<PhysicalAddress> + ?Sized),
    ) {
        for &offset in &self.offsets {
            self.check_read(reader, offset);
        }
        self.shared.reset_counters();
        let mut group =
            criterion.benchmark_group(format!("metadata_node_acquisition/{}", mode.label()));
        group.throughput(Throughput::Elements(POPULATION.to_u64()));
        group.bench_function(
            BenchmarkId::from_parameter(self.node_len - NODE_PREFIX_LEN),
            |bench| {
                bench.iter(|| {
                    for &offset in &self.offsets {
                        hint::black_box(
                            BTreeV1ChunkNodeBytes::read_from_source(
                                reader,
                                PhysicalAddress::new(hint::black_box(offset)),
                                OffsetWidth::Eight,
                                2,
                            )
                            .unwrap(),
                        );
                    }
                });
            },
        );
        group.finish();
        match mode {
            SourceMode::Borrowed => self.check_shared(0, 0),
            SourceMode::Shared => self.check_shared((2 * POPULATION).to_u64(), 0),
        }
    }

    fn measure_reads(&self) {
        self.measure_source(SourceMode::Borrowed, self.borrowed.as_slice());
        self.measure_source(SourceMode::Shared, &self.shared);
    }

    fn measure_source(&self, mode: SourceMode, reader: &(impl ReadAt<PhysicalAddress> + ?Sized)) {
        let label = mode.label();
        let name = format!("metadata_node_{label}_{}", self.node_len - NODE_PREFIX_LEN);
        let (control, positive) = allocation::measure(&format!("{name}_control"), || {
            hint::black_box(vec![0u8; self.node_len - NODE_PREFIX_LEN])
        });
        assert!(positive.blocks > 0, "{positive}");
        assert!(
            positive.bytes >= (self.node_len - NODE_PREFIX_LEN).to_u64(),
            "{positive}"
        );
        assert_eq!(control, vec![0u8; self.node_len - NODE_PREFIX_LEN]);
        drop(control);
        self.shared.reset_counters();
        let traced = VectorReads {
            inner: reader,
            bytes: Cell::new(0),
        };
        let (holder, measured) = allocation::measure(&name, || {
            BTreeV1ChunkNodeBytes::read_from_source(
                &traced,
                PhysicalAddress::new(0),
                OffsetWidth::Eight,
                2,
            )
            .unwrap()
        });
        self.check_node(holder.node());
        println!(
            "node_allocation,{label},{},{},{},{},{},{}",
            self.node_len - NODE_PREFIX_LEN,
            measured.blocks,
            measured.bytes,
            measured.peak_bytes,
            measured.live_bytes,
            traced.bytes.get(),
        );
        match mode {
            SourceMode::Borrowed => self.check_shared(0, 0),
            SourceMode::Shared => self.check_shared(2, 0),
        }
    }

    fn check_read(&self, reader: &(impl ReadAt<PhysicalAddress> + ?Sized), offset: u64) {
        let holder = BTreeV1ChunkNodeBytes::read_from_source(
            reader,
            PhysicalAddress::new(offset),
            OffsetWidth::Eight,
            2,
        )
        .unwrap();
        self.check_node(holder.node());
    }

    fn check_node(&self, node: BTreeV1ChunkNode<'_>) {
        assert_eq!(node.node_level(), 0);
        assert_eq!(node.entries_used(), self.entries);
        assert_eq!(node.stored_len(), self.node_len);
        let mut count = 0;
        for (index, entry) in node.entries().enumerate() {
            let (key, child) = entry.unwrap();
            assert_eq!(key.chunk_size, 4);
            assert_eq!(key.filter_mask, 0);
            assert_eq!(key.offsets().collect::<Vec<_>>(), [index.to_u64(), 0]);
            assert_eq!(child, StoredAddress::new(0x1000 + index.to_u64() * 4));
            count += 1;
        }
        assert_eq!(count, usize::from(self.entries));
    }

    fn check_shared(&self, expected_min_hits: u64, expected_misses: u64) {
        assert_eq!(self.shared.entries.len(), 2 * POPULATION);
        assert!(self.shared.hits.get() >= expected_min_hits);
        assert_eq!(self.shared.misses.get(), expected_misses);
    }
}

#[derive(Clone, Copy)]
enum SourceMode {
    Borrowed,
    Shared,
}

impl SourceMode {
    const fn label(self) -> &'static str {
        match self {
            Self::Borrowed => "borrowed",
            Self::Shared => "shared",
        }
    }
}

struct SharedNodeReader {
    image: Vec<u8>,
    entries: BTreeMap<(u64, usize), MetadataBytes<'static>>,
    hits: Cell<u64>,
    misses: Cell<u64>,
}

impl SharedNodeReader {
    fn new(image: &[u8], offsets: &[u64], header_len: usize, body_len: usize) -> Self {
        let mut entries = BTreeMap::new();
        for &offset in offsets {
            let start = usize::try_from(offset).unwrap();
            let header =
                MetadataBytes::from_vec(offset, image[start..start + header_len].to_vec()).unwrap();
            entries.insert((offset, header_len), header);
            let body_offset = offset + header_len.to_u64();
            let body_start = start + header_len;
            let body = MetadataBytes::from_vec(
                body_offset,
                image[body_start..body_start + body_len].to_vec(),
            )
            .unwrap();
            entries.insert((body_offset, body_len), body);
        }
        Self {
            image: image.to_vec(),
            entries,
            hits: Cell::new(0),
            misses: Cell::new(0),
        }
    }

    fn reset_counters(&self) {
        self.hits.set(0);
        self.misses.set(0);
    }
}

impl ReadAt<PhysicalAddress> for SharedNodeReader {
    fn len(&self) -> u64 {
        self.image.len().to_u64()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        let range = FileRange::new(address, buf.len().to_u64())?;
        buf.copy_from_slice(range.slice(&self.image)?);
        Ok(())
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        if let Some(entry) = self.entries.get(&(address.get(), len)) {
            self.hits.set(self.hits.get() + 1);
            return Ok(entry.clone());
        }
        self.misses.set(self.misses.get() + 1);
        let range = FileRange::new(address, len.to_u64())?;
        MetadataBytes::from_vec(address.get(), range.slice(&self.image)?.to_vec())
    }
}

struct VectorReads<'a, R: ?Sized> {
    inner: &'a R,
    bytes: Cell<usize>,
}

impl<R: ReadAt<PhysicalAddress> + ?Sized> ReadAt<PhysicalAddress> for VectorReads<'_, R> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_into(&self, address: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_into(address, buf)
    }

    fn read_metadata(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<MetadataBytes<'_>, FormatError> {
        self.inner.read_metadata(address, len)
    }

    fn read_metadata_bytes(
        &self,
        address: PhysicalAddress,
        len: usize,
    ) -> Result<Vec<u8>, FormatError> {
        let bytes = self.inner.read_metadata_bytes(address, len)?;
        self.bytes.set(self.bytes.get() + bytes.len());
        Ok(bytes)
    }
}

/// The length of the signature, node type, level, and entry count, in bytes.
///
/// Defined in "Version 1 B-trees" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v1
const NODE_PREFIX_LEN: usize = 8;

const POPULATION: usize = 64;
