use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::num::NonZeroU64;

use hdf5_pure_core::__private::{NonEmptyRange, ReadAt};
use hdf5_pure_core::{MetadataBytes, PhysicalAddress};
use hdf5_pure_format::__private::{
    self, FormatWidths, FractalHeapFiltering, FractalHeapHeader, FractalHeapLayout,
    FractalHeapSectionClass,
};
use test_util::fractal_heap;
use test_util::free_space;

use crate::address::{
    AddressMap, BaseAddress, BaseAddressExt, RelativeAddress, RelativeAddressExt,
};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::fractal_heap_storage::{self, FractalHeapAllocation};
use crate::source::{self, MetadataCacheConfig, MetadataCachingSource, Source};
use crate::width::{LengthWidth, OffsetWidth};

const FORMAT_WIDTHS: FormatWidths = FormatWidths {
    offsets: OffsetWidth::Eight,
    lengths: LengthWidth::Eight,
};
const STORAGE_HEAP_AT: u64 = 0x100;
const STORAGE_ROOT_AT: u64 = 0x400;
const MANAGED_FSM_AT: u64 = 0x600;
const MANAGED_FSSE_AT: u64 = 0x700;
const FSM_VERSION: u8 = 0;
const FRACTAL_HEAP_FSM_CLIENT_ID: u8 = 0;
const FRACTAL_HEAP_SECTION_CLASSES: u16 = 4;
const FSM_SHRINK_PERCENT: u16 = 80;
const FSM_EXPAND_PERCENT: u16 = 120;

fn allocation(
    start: u64,
    len: u64,
    kind: FractalHeapAllocation,
) -> (NonEmptyRange<RelativeAddress>, FractalHeapAllocation) {
    (
        NonEmptyRange::new(RelativeAddress::new(start), NonZeroU64::new(len).unwrap()).unwrap(),
        kind,
    )
}

fn storage_header() -> FractalHeapHeader {
    FractalHeapHeader {
        heap_id_length: 7,
        flags: 0,
        max_managed_object_size: 64,
        next_huge_object_id: 0,
        btree_huge_objects_address: RelativeAddress::new(u64::MAX),
        free_space_in_managed_blocks: 0,
        managed_block_free_space_manager_address: RelativeAddress::new(u64::MAX),
        managed_space: 0,
        allocated_managed_space: 0,
        direct_block_allocation_iterator_offset: 0,
        managed_objects_count: 0,
        huge_objects_size: 0,
        huge_objects_count: 0,
        tiny_objects_size: 0,
        tiny_objects_count: 0,
        table_width: 4,
        starting_block_size: 128,
        max_direct_block_size: 1024,
        max_heap_size: 16,
        start_root_rows: 2,
        root_block_address: RelativeAddress::new(u64::MAX),
        current_rows_in_root_indirect_block: 0,
        filtering: FractalHeapFiltering::Unfiltered,
    }
}

fn place(file: &mut [u8], at: u64, bytes: &[u8]) {
    let at = usize::try_from(at).unwrap();
    file[at..at + bytes.len()].copy_from_slice(bytes);
}

fn place_storage_header(file: &mut [u8], header: &FractalHeapHeader) {
    let bytes = header
        .serialize(OffsetWidth::Eight, LengthWidth::Eight)
        .unwrap();
    place(file, STORAGE_HEAP_AT, &bytes);
}

fn managed_prefix(signature: &[u8; 4], heap_offset: u64) -> Vec<u8> {
    let mut block = signature.to_vec();
    block.push(fractal_heap::BLOCK_VERSION);
    block.extend_from_slice(&STORAGE_HEAP_AT.to_le_bytes());
    block.extend_from_slice(&heap_offset.to_le_bytes()[..2]);
    block
}

fn direct_block(heap_offset: u64, size: usize) -> Vec<u8> {
    let mut block = managed_prefix(fractal_heap::DIRECT_BLOCK_SIGNATURE, heap_offset);
    block.resize(size, 0);
    block
}

fn indirect_block(
    header: &FractalHeapHeader,
    heap_offset: u64,
    nrows: u16,
    children: &[(usize, u64)],
) -> Vec<u8> {
    let layout = FractalHeapLayout::new(header, OffsetWidth::Eight, LengthWidth::Eight).unwrap();
    let mut block = managed_prefix(fractal_heap::INDIRECT_BLOCK_SIGNATURE, heap_offset);
    for entry in 0..usize::from(nrows) * layout.table_width() {
        let address = children
            .iter()
            .find_map(|&(at, address)| (at == entry).then_some(address))
            .unwrap_or(u64::MAX);
        block.extend_from_slice(&address.to_le_bytes());
    }
    block.extend_from_slice(&[0; 4]);
    let len = block.len();
    crate::checksum::stamp_trailing(&mut block, 0, len);
    block
}

fn managed_fsm_image(spare: u64) -> (Vec<u8>, u64) {
    let header = FractalHeapHeader {
        managed_block_free_space_manager_address: RelativeAddress::new(MANAGED_FSM_AT),
        root_block_address: RelativeAddress::new(STORAGE_ROOT_AT),
        managed_space: 128,
        allocated_managed_space: 128,
        free_space_in_managed_blocks: 16,
        managed_objects_count: 1,
        ..storage_header()
    };
    let mut list = free_space::SECTIONS_SIGNATURE.to_vec();
    list.push(FSM_VERSION);
    list.extend_from_slice(&MANAGED_FSM_AT.to_le_bytes());
    list.push(1);
    list.extend_from_slice(&16u16.to_le_bytes());
    list.extend_from_slice(&18u16.to_le_bytes());
    list.push(FractalHeapSectionClass::Single as u8);
    list.extend_from_slice(&crate::checksum::jenkins_lookup3(&list).to_le_bytes());
    let used = u64::try_from(list.len()).unwrap();
    let mut manager = free_space::SIGNATURE.to_vec();
    manager.extend_from_slice(&[FSM_VERSION, FRACTAL_HEAP_FSM_CLIENT_ID]);
    for value in [16u64, 1, 1, 0] {
        manager.extend_from_slice(&value.to_le_bytes());
    }
    for value in [
        FRACTAL_HEAP_SECTION_CLASSES,
        FSM_SHRINK_PERCENT,
        FSM_EXPAND_PERCENT,
        16,
    ] {
        manager.extend_from_slice(&value.to_le_bytes());
    }
    manager.extend_from_slice(&1024u64.to_le_bytes());
    manager.extend_from_slice(&MANAGED_FSSE_AT.to_le_bytes());
    manager.extend_from_slice(&used.to_le_bytes());
    manager.extend_from_slice(&(used + spare).to_le_bytes());
    manager.extend_from_slice(&crate::checksum::jenkins_lookup3(&manager).to_le_bytes());
    let mut file = vec![0; 0x1000];
    place_storage_header(&mut file, &header);
    place(&mut file, STORAGE_ROOT_AT, &direct_block(0, 128));
    place(&mut file, MANAGED_FSM_AT, &manager);
    place(&mut file, MANAGED_FSSE_AT, &list);
    (file, used)
}

struct StorageSource<'a> {
    bytes: &'a [u8],
    origin: u64,
    owned: bool,
    reads: RefCell<Vec<(u64, usize)>>,
}

impl Source for StorageSource<'_> {
    fn len(&self) -> u64 {
        self.bytes.len().to_u64()
    }
    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(self.origin)
    }
    fn read_at(&self, _offset: u64, _bytes: &mut [u8]) -> Result<(), FormatError> {
        Err(FormatError::Source("unexpected payload read".into()))
    }
    fn read_metadata_at(&self, _offset: u64, _length: usize) -> Result<Vec<u8>, FormatError> {
        Err(FormatError::Source(
            "unexpected vector metadata read".into(),
        ))
    }
    fn read_metadata(&self, offset: u64, length: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.reads.borrow_mut().push((offset, length));
        let range = crate::convert::slice_range(offset, length.to_u64())?;
        let bytes = self
            .bytes
            .get(range)
            .ok_or(FormatError::UnexpectedSourceEof {
                expected: offset + length.to_u64(),
                available: self.len(),
            })?;
        let start = PhysicalAddress::new(self.origin).checked_add(offset)?;
        if self.owned {
            MetadataBytes::from_vec(start.get(), bytes.to_vec())
        } else {
            MetadataBytes::from_slice(start.get(), bytes)
        }
    }
}

#[rstest::rstest]
#[case::borrowed(false)]
#[case::owned(true)]
fn storage_reads_preserve_metadata_ownership_and_cache_admission(
    #[case] owned: bool,
    #[values(0, 512)] base: u64,
    #[values(0, 37)] origin: u64,
) {
    const DIRECT: u64 = 0x500;
    let (mut image, used) = managed_fsm_image(64);
    let mut header =
        FractalHeapHeader::parse_at(&image, STORAGE_HEAP_AT.to_usize().unwrap(), FORMAT_WIDTHS)
            .unwrap();
    header.current_rows_in_root_indirect_block = 2;
    header.managed_space = 1024;
    place_storage_header(&mut image, &header);
    let indirect = indirect_block(&header, 0, 2, &[(0, DIRECT)]);
    place(&mut image, STORAGE_ROOT_AT, &indirect);
    let direct = direct_block(0, 128);
    place(&mut image, DIRECT, &direct);
    let header_length = FractalHeapHeader::serialized_size(OffsetWidth::Eight, LengthWidth::Eight);
    let expected = vec![
        allocation(
            STORAGE_HEAP_AT,
            header_length.to_u64(),
            FractalHeapAllocation::Header,
        ),
        allocation(
            STORAGE_ROOT_AT,
            indirect.len().to_u64(),
            FractalHeapAllocation::IndirectBlock,
        ),
        allocation(
            DIRECT,
            direct.len().to_u64(),
            FractalHeapAllocation::DirectBlock,
        ),
        allocation(
            MANAGED_FSM_AT,
            __private::free_space_manager_header_len(FORMAT_WIDTHS),
            FractalHeapAllocation::ManagedFsmHeader,
        ),
        allocation(
            MANAGED_FSSE_AT,
            used + 64,
            FractalHeapAllocation::ManagedFsmSectionList,
        ),
    ];
    let mut physical = vec![0; base.to_usize().unwrap()];
    physical.extend_from_slice(&image);
    let source = StorageSource {
        bytes: &physical,
        origin,
        owned,
        reads: RefCell::new(Vec::new()),
    };
    let retained = {
        let cached = MetadataCachingSource::new(&source, MetadataCacheConfig::new(8192));
        let stored = source::stored_view(
            &cached,
            AddressMap::from_effective_base(BaseAddress::new(base)),
        );
        let first = fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &stored,
            RelativeAddress::new(STORAGE_HEAP_AT),
            FORMAT_WIDTHS,
        )
        .unwrap();
        assert_eq!(first.allocations(), expected);
        let requests = source.reads.borrow().clone();
        assert_eq!(requests.len(), 6);
        assert_eq!(requests[2], (base + STORAGE_ROOT_AT, indirect.len()));
        assert_eq!(
            requests[3],
            (
                base + DIRECT,
                managed_prefix(fractal_heap::DIRECT_BLOCK_SIGNATURE, 0).len()
            )
        );
        let before = cached.metadata_cache_stats().unwrap();
        let second = fractal_heap_storage::collect_fractal_heap_storage_from_source(
            &stored,
            RelativeAddress::new(STORAGE_HEAP_AT),
            FORMAT_WIDTHS,
        )
        .unwrap();
        assert_eq!(second.allocations(), expected);
        let after = cached.metadata_cache_stats().unwrap();
        if owned {
            assert_eq!(*source.reads.borrow(), requests);
            assert_eq!(before.entries(), requests.len());
            assert_eq!(after.hits() - before.hits(), requests.len().to_u64());
        } else {
            assert_eq!(source.reads.borrow().len(), requests.len() * 2);
            assert_eq!((after.entries(), after.bytes(), after.hits()), (0, 0, 0));
        }
        let metadata = stored
            .read_metadata(RelativeAddress::new(STORAGE_HEAP_AT), header_length)
            .unwrap();
        let expected_bytes =
            &physical[(base + STORAGE_HEAP_AT).to_usize().unwrap()..][..header_length];
        assert_eq!(metadata.as_ref(), expected_bytes);
        assert_eq!(metadata.offset(), origin + base + STORAGE_HEAP_AT);
        assert_eq!(metadata.shared().is_some(), owned);
        if !owned {
            assert_eq!(metadata.as_ptr(), expected_bytes.as_ptr());
        }
        metadata.shared()
    };
    if let Some(retained) = retained {
        assert_eq!(
            retained.as_ref(),
            &image[STORAGE_HEAP_AT.to_usize().unwrap()..][..header_length]
        );
        assert_eq!(retained.offset(), origin + base + STORAGE_HEAP_AT);
    }
}
