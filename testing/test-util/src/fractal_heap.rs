//! Fractal heaps, which hold a dense group's links and a dense object's
//! attributes: section `subsec_fmt4_infra_fractalheap`, version 4.0.

use crate::bytes;
use crate::checksum::{self, CorruptedChecksum};
use crate::image::Image;
use crate::widths::Widths;

/// The bytes of a fractal heap's header, checksum included.
///
/// The counts and sizes the header keeps of its own contents are what a reader
/// reports about how the heap stored an object, so each is settable and every
/// one defaults to an empty heap.
#[derive(Clone, Debug)]
pub struct Header {
    heap_id_len: u16,
    flags: u8,
    max_managed_object_size: u32,
    next_huge_object_id: u64,
    huge_object_btree_address: Option<u64>,
    free_space: u64,
    free_space_manager_address: Option<u64>,
    managed_space: u64,
    allocated_managed_space: u64,
    allocation_iterator: u64,
    managed_object_count: u64,
    huge_object_bytes: u64,
    huge_object_count: u64,
    tiny_object_bytes: u64,
    tiny_object_count: u64,
    table_width: u16,
    starting_block_size: u64,
    max_direct_block_size: u64,
    max_heap_size: u16,
    starting_root_rows: u16,
    root_block_address: u64,
    root_indirect_rows: u16,
    filtered_root_size: u64,
    root_filter_mask: u32,
    filter_pipeline: Vec<u8>,
}

impl Header {
    /// A heap whose root is the single direct block at `root_block_address`.
    pub fn new(root_block_address: u64) -> Self {
        Self {
            heap_id_len: 7,
            flags: 0,
            max_managed_object_size: 64,
            next_huge_object_id: 0,
            huge_object_btree_address: None,
            free_space: 0,
            free_space_manager_address: None,
            managed_space: 0,
            allocated_managed_space: 0,
            allocation_iterator: 0,
            managed_object_count: 0,
            huge_object_bytes: 0,
            huge_object_count: 0,
            tiny_object_bytes: 0,
            tiny_object_count: 0,
            table_width: 4,
            starting_block_size: 128,
            max_direct_block_size: 1024,
            max_heap_size: 16,
            starting_root_rows: 2,
            root_block_address,
            root_indirect_rows: 0,
            filtered_root_size: 0,
            root_filter_mask: 0,
            filter_pipeline: Vec::new(),
        }
    }

    /// Sets the encoded heap-ID length in bytes.
    #[must_use]
    pub fn heap_id_length(mut self, length: u16) -> Self {
        self.heap_id_len = length;
        self
    }

    #[must_use]
    pub fn flags(mut self, flags: u8) -> Self {
        self.flags = flags;
        self
    }

    #[must_use]
    pub fn direct_blocks_checksummed(mut self, checksummed: bool) -> Self {
        if checksummed {
            self.flags |= DIRECT_BLOCKS_CHECKSUMMED;
        } else {
            self.flags &= !DIRECT_BLOCKS_CHECKSUMMED;
        }
        self
    }

    #[must_use]
    pub fn max_managed_object_size(mut self, size: u32) -> Self {
        self.max_managed_object_size = size;
        self
    }

    #[must_use]
    pub fn huge_object_btree_address(mut self, address: u64) -> Self {
        self.huge_object_btree_address = Some(address);
        self
    }

    #[must_use]
    pub fn managed_space(mut self, bytes: u64) -> Self {
        self.managed_space = bytes;
        self
    }

    #[must_use]
    pub fn allocated_managed_space(mut self, bytes: u64) -> Self {
        self.allocated_managed_space = bytes;
        self
    }

    #[must_use]
    pub fn managed_object_count(mut self, count: u64) -> Self {
        self.managed_object_count = count;
        self
    }

    #[must_use]
    pub fn table_width(mut self, width: u16) -> Self {
        self.table_width = width;
        self
    }

    #[must_use]
    pub fn starting_block_size(mut self, size: u64) -> Self {
        self.starting_block_size = size;
        self
    }

    #[must_use]
    pub fn max_direct_block_size(mut self, size: u64) -> Self {
        self.max_direct_block_size = size;
        self
    }

    #[must_use]
    pub fn max_heap_size(mut self, bits: u16) -> Self {
        self.max_heap_size = bits;
        self
    }

    #[must_use]
    pub fn starting_root_rows(mut self, rows: u16) -> Self {
        self.starting_root_rows = rows;
        self
    }

    #[must_use]
    pub fn root_indirect_rows(mut self, rows: u16) -> Self {
        self.root_indirect_rows = rows;
        self
    }

    /// Sets the optional root filter fields and encoded pipeline bytes.
    ///
    /// `root_size` is the size in bytes of the root direct block after filtering, and `mask`
    /// identifies the skipped filters. An empty `pipeline` produces an unfiltered header.
    #[must_use]
    pub fn filtering(mut self, root_size: u64, mask: u32, pipeline: Vec<u8>) -> Self {
        self.filtered_root_size = root_size;
        self.root_filter_mask = mask;
        self.filter_pipeline = pipeline;
        self
    }

    /// Returns the encoded header, including its checksum.
    ///
    /// # Panics
    ///
    /// Panics if the encoded filter pipeline exceeds [`u16::MAX`] bytes, a field width is
    /// outside `1..=8`, or a value does not fit its field.
    pub fn build(&self, widths: Widths) -> Vec<u8> {
        let mut header = SIGNATURE.to_vec();
        header.push(VERSION);
        header.extend_from_slice(&self.heap_id_len.to_le_bytes());
        // "Fractal Heap", format specification version 4.0, defines a two-byte pipeline length.
        assert!(
            u16::try_from(self.filter_pipeline.len()).is_ok(),
            "fixture pipeline fits u16"
        );
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the assertion bounds the pipeline length by u16::MAX"
        )]
        let encoded_len = self.filter_pipeline.len() as u16;
        header.extend_from_slice(&encoded_len.to_le_bytes());
        header.push(self.flags);
        header.extend_from_slice(&self.max_managed_object_size.to_le_bytes());
        bytes::push_uint(&mut header, self.next_huge_object_id, widths.length);
        bytes::push_address(&mut header, self.huge_object_btree_address, widths.offset);
        bytes::push_uint(&mut header, self.free_space, widths.length);
        bytes::push_address(&mut header, self.free_space_manager_address, widths.offset);
        for count in [
            self.managed_space,
            self.allocated_managed_space,
            self.allocation_iterator,
            self.managed_object_count,
            self.huge_object_bytes,
            self.huge_object_count,
            self.tiny_object_bytes,
            self.tiny_object_count,
        ] {
            bytes::push_uint(&mut header, count, widths.length);
        }
        header.extend_from_slice(&self.table_width.to_le_bytes());
        bytes::push_uint(&mut header, self.starting_block_size, widths.length);
        bytes::push_uint(&mut header, self.max_direct_block_size, widths.length);
        header.extend_from_slice(&self.max_heap_size.to_le_bytes());
        header.extend_from_slice(&self.starting_root_rows.to_le_bytes());
        bytes::push_uint(&mut header, self.root_block_address, widths.offset);
        header.extend_from_slice(&self.root_indirect_rows.to_le_bytes());
        if !self.filter_pipeline.is_empty() {
            bytes::push_uint(&mut header, self.filtered_root_size, widths.length);
            header.extend_from_slice(&self.root_filter_mask.to_le_bytes());
            header.extend_from_slice(&self.filter_pipeline);
        }
        checksum::append(&mut header);
        header
    }

    /// Returns a direct block with `objects` immediately after its prefix, when the direct-block
    /// checksum flag is clear.
    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn direct_block(&self, heap_address: u64, objects: &[u8], widths: Widths) -> Vec<u8> {
        assert!(
            !self.has_direct_block_checksums(),
            "checksummed direct blocks require a full block size; use DirectBlock"
        );
        let mut block = Vec::with_capacity(self.direct_block_prefix_len(widths) + objects.len());
        block.extend_from_slice(DIRECT_BLOCK_SIGNATURE);
        block.push(VERSION);
        bytes::push_uint(&mut block, heap_address, widths.offset);
        bytes::push_uint(&mut block, 0, self.block_offset_width());
        block.extend_from_slice(objects);
        block
    }

    /// Returns the length in bytes of a direct block's prefix before its objects, including the
    /// checksum when enabled.
    pub fn direct_block_prefix_len(&self, widths: Widths) -> usize {
        self.direct_block_header_len(widths)
            + if self.has_direct_block_checksums() {
                checksum::CHECKSUM
            } else {
                0
            }
    }

    /// Encodes a managed heap ID from a `u16` offset and `u8` length using this header's field and
    /// ID widths.
    pub fn managed_id(&self, offset: u16, length: u8) -> Vec<u8> {
        self.encode_managed_id(u64::from(offset), u64::from(length))
    }

    /// Encodes a managed heap ID using this header's field and ID widths.
    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn encode_managed_id(&self, heap_offset: u64, length: u64) -> Vec<u8> {
        assert!(
            (1..=64).contains(&self.max_heap_size),
            "max_heap_size must be in 1..=64, got {}",
            self.max_heap_size
        );
        let offset_bits = u32::from(self.max_heap_size);
        assert!(
            heap_offset
                .checked_shr(offset_bits)
                .is_none_or(|high| high == 0),
            "heap offset {heap_offset} does not fit {offset_bits}-bit max_heap_size"
        );
        assert!(
            length <= u64::from(self.max_managed_object_size),
            "managed object length {length} exceeds max_managed_object_size {}",
            self.max_managed_object_size
        );
        let offset_width = self.block_offset_width();
        let length_width = self.managed_id_length_width();
        let mut id = Vec::with_capacity(usize::from(self.heap_id_len));
        id.push(MANAGED_ID);
        bytes::push_uint(&mut id, heap_offset, offset_width);
        bytes::push_uint(&mut id, length, length_width);
        assert!(
            id.len() <= usize::from(self.heap_id_len),
            "managed ID requires {} bytes but heap_id_len is {}",
            id.len(),
            self.heap_id_len
        );
        id.resize(usize::from(self.heap_id_len), 0);
        id
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn encode_direct_huge_id(&self, address: u64, length: u64, widths: Widths) -> Vec<u8> {
        let mut id = Vec::with_capacity(usize::from(self.heap_id_len));
        id.push(HUGE_ID);
        bytes::push_uint(&mut id, address, widths.offset);
        bytes::push_uint(&mut id, length, widths.length);
        assert!(
            id.len() <= usize::from(self.heap_id_len),
            "direct huge ID requires {} bytes but heap_id_len is {}",
            id.len(),
            self.heap_id_len
        );
        id.resize(usize::from(self.heap_id_len), 0);
        id
    }

    /// Returns the starting direct-block size encoded in the doubling-table parameters.
    pub fn direct_block_size(&self) -> u64 {
        self.starting_block_size
    }

    fn has_direct_block_checksums(&self) -> bool {
        self.flags & DIRECT_BLOCKS_CHECKSUMMED != 0
    }

    fn direct_block_header_len(&self, widths: Widths) -> usize {
        DIRECT_BLOCK_SIGNATURE.len()
            + size_of_val(&VERSION)
            + widths.offset
            + self.block_offset_width()
    }

    fn block_offset_width(&self) -> usize {
        usize::from(self.max_heap_size).div_ceil(8)
    }

    // `H5HF_hdr_finish_init_phase1` in `H5HFhdr.c`, HDF5 1.10.11, bounds the managed-ID length
    // field width by the smaller of the direct-block offset width and the encoded width of
    // `max_managed_object_size`.
    fn managed_id_length_width(&self) -> usize {
        assert!(
            self.max_direct_block_size.is_power_of_two(),
            "max_direct_block_size must be a power of two, got {}",
            self.max_direct_block_size
        );
        assert!(
            self.max_managed_object_size > 0,
            "max_managed_object_size must be non-zero"
        );
        let direct_bits = self.max_direct_block_size.trailing_zeros();
        let managed_bits = u32::BITS - self.max_managed_object_size.leading_zeros();
        let width = usize::try_from(direct_bits.div_ceil(8).min(managed_bits.div_ceil(8))).unwrap();
        assert!(
            width > 0,
            "managed ID length width must be at least one byte"
        );
        width
    }
}

/// A builder for a full-size fractal-heap direct block, zero-padded and optionally checksummed.
#[derive(Clone, Debug)]
pub struct DirectBlock<'a> {
    header: &'a Header,
    heap_address: u64,
    block_offset: u64,
    block_size: usize,
    objects: Vec<&'a [u8]>,
    placed: Vec<(usize, &'a [u8])>,
}

impl<'a> DirectBlock<'a> {
    pub fn new(header: &'a Header, heap_address: u64, block_size: usize) -> Self {
        Self {
            header,
            heap_address,
            block_offset: 0,
            block_size,
            objects: Vec::new(),
            placed: Vec::new(),
        }
    }

    #[must_use]
    pub fn block_offset(mut self, offset: u64) -> Self {
        self.block_offset = offset;
        self
    }

    /// Appends `bytes` after the prefix and any earlier sequential objects.
    #[must_use]
    pub fn object(mut self, bytes: &'a [u8]) -> Self {
        self.objects.push(bytes);
        self
    }

    /// Writes `bytes` at `local_offset` from the start of the block.
    #[must_use]
    pub fn object_at(mut self, local_offset: usize, bytes: &'a [u8]) -> Self {
        self.placed.push((local_offset, bytes));
        self
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn build(&self, widths: Widths) -> Vec<u8> {
        let header_len = self.header.direct_block_header_len(widths);
        let prefix_len = self.header.direct_block_prefix_len(widths);
        let sequential_len = self
            .objects
            .iter()
            .try_fold(0usize, |total, object| total.checked_add(object.len()))
            .expect("direct block objects length fits usize");
        let sequential_end = prefix_len
            .checked_add(sequential_len)
            .expect("direct block content length fits usize");
        assert!(
            sequential_end <= self.block_size,
            "direct block prefix ({prefix_len}) and objects ({sequential_len}) exceed block size {}",
            self.block_size
        );
        let mut block = Vec::with_capacity(self.block_size);
        block.extend_from_slice(DIRECT_BLOCK_SIGNATURE);
        block.push(VERSION);
        bytes::push_uint(&mut block, self.heap_address, widths.offset);
        bytes::push_uint(
            &mut block,
            self.block_offset,
            self.header.block_offset_width(),
        );
        if self.header.has_direct_block_checksums() {
            block.extend_from_slice(&[0; checksum::CHECKSUM]);
        }
        for object in &self.objects {
            block.extend_from_slice(object);
        }
        block.resize(self.block_size, 0);
        for &(local_offset, object) in &self.placed {
            assert!(
                local_offset >= prefix_len,
                "object at local offset {local_offset} overlaps the {prefix_len}-byte direct-block prefix"
            );
            assert!(
                local_offset
                    .checked_add(object.len())
                    .is_some_and(|end| end <= self.block_size),
                "object of {} bytes at local offset {local_offset} exceeds direct block size {}",
                object.len(),
                self.block_size
            );
            bytes::set_slice_at(&mut block, local_offset, object);
        }
        if self.header.has_direct_block_checksums() {
            checksum::restamp_embedded(&mut block, header_len);
        }
        block
    }
}

/// A builder for an unfiltered fractal-heap indirect block.
#[derive(Clone, Debug)]
pub struct IndirectBlock<'a> {
    header: &'a Header,
    heap_address: u64,
    block_offset: u64,
    rows: Option<u16>,
    children: Vec<Option<u64>>,
}

impl<'a> IndirectBlock<'a> {
    pub fn new(header: &'a Header, heap_address: u64) -> Self {
        Self {
            header,
            heap_address,
            block_offset: 0,
            rows: None,
            children: Vec::new(),
        }
    }

    #[must_use]
    pub fn block_offset(mut self, offset: u64) -> Self {
        self.block_offset = offset;
        self
    }

    /// Sets the number of doubling-table rows, padding remaining slots with undefined addresses.
    #[must_use]
    pub fn rows(mut self, rows: u16) -> Self {
        self.rows = Some(rows);
        self
    }

    #[must_use]
    pub fn children(mut self, addresses: impl IntoIterator<Item = Option<u64>>) -> Self {
        self.children.extend(addresses);
        self
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn build(&self, widths: Widths) -> Vec<u8> {
        assert!(
            self.header.filter_pipeline.is_empty(),
            "IndirectBlock builds unfiltered indirect blocks; header has a filter pipeline"
        );
        let slot_count = match self.rows {
            Some(rows) => {
                let expected = usize::from(rows) * usize::from(self.header.table_width);
                assert!(
                    self.children.len() <= expected,
                    "indirect block has {} children for {} slots ({rows} rows * width {})",
                    self.children.len(),
                    expected,
                    self.header.table_width
                );
                expected
            }
            None => self.children.len(),
        };
        let mut block = Vec::with_capacity(
            INDIRECT_BLOCK_SIGNATURE.len()
                + size_of_val(&VERSION)
                + widths.offset
                + self.header.block_offset_width()
                + slot_count * widths.offset
                + checksum::CHECKSUM,
        );
        block.extend_from_slice(INDIRECT_BLOCK_SIGNATURE);
        block.push(VERSION);
        bytes::push_uint(&mut block, self.heap_address, widths.offset);
        bytes::push_uint(
            &mut block,
            self.block_offset,
            self.header.block_offset_width(),
        );
        for &child in &self.children {
            bytes::push_address(&mut block, child, widths.offset);
        }
        for _ in self.children.len()..slot_count {
            bytes::push_undefined_address(&mut block, widths.offset);
        }
        checksum::append(&mut block);
        block
    }
}

#[derive(Clone, Debug)]
pub struct ChecksummedDirectBlockHeap {
    header: Header,
    header_len: usize,
    image: Vec<u8>,
    indirect_block_address: Option<u64>,
    indirect_block_len: usize,
    direct_block_address: u64,
    direct_block_size: u64,
    direct_block_prefix_len: usize,
    direct_block_checksum_offset: usize,
}

impl ChecksummedDirectBlockHeap {
    pub fn builder<'a>(block_size: u64) -> ChecksummedDirectBlockHeapBuilder<'a> {
        ChecksummedDirectBlockHeapBuilder::new(block_size)
    }

    pub fn image_mut(&mut self) -> &mut [u8] {
        &mut self.image
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn direct_block_bytes_mut(&mut self) -> &mut [u8] {
        let start = usize::try_from(self.direct_block_address).unwrap();
        let len = usize::try_from(self.direct_block_size).unwrap();
        &mut self.image[start..start + len]
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn corrupt_direct_block_byte(&mut self, local_offset: usize) -> CorruptedChecksum {
        let checksum_offset = self.direct_block_checksum_offset;
        checksum::corrupt_embedded(self.direct_block_bytes_mut(), checksum_offset, |block| {
            assert!(
                local_offset < block.len(),
                "local offset {local_offset} exceeds direct block size {}",
                block.len()
            );
            block[local_offset] ^= 1;
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn header_bytes(&self) -> &[u8] {
        &self.image[..self.header_len]
    }

    pub fn image(&self) -> &[u8] {
        &self.image
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn direct_block_bytes(&self) -> &[u8] {
        let start = usize::try_from(self.direct_block_address).unwrap();
        let len = usize::try_from(self.direct_block_size).unwrap();
        &self.image[start..start + len]
    }

    pub fn indirect_block_address(&self) -> Option<u64> {
        self.indirect_block_address
    }

    pub fn indirect_block_len(&self) -> usize {
        self.indirect_block_len
    }

    pub fn direct_block_address(&self) -> u64 {
        self.direct_block_address
    }

    pub fn direct_block_size(&self) -> u64 {
        self.direct_block_size
    }

    pub fn direct_block_prefix_len(&self) -> usize {
        self.direct_block_prefix_len
    }

    pub fn direct_block_checksum_offset(&self) -> usize {
        self.direct_block_checksum_offset
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn data_offset(&self) -> u64 {
        u64::try_from(self.direct_block_prefix_len).unwrap()
    }

    pub fn encode_managed_id(&self, heap_offset: u64, length: u64) -> Vec<u8> {
        self.header.encode_managed_id(heap_offset, length)
    }
}

#[derive(Clone, Debug)]
pub struct ChecksummedDirectBlockHeapBuilder<'a> {
    block_size: u64,
    indirect_root: bool,
    indirect_block_address: u64,
    direct_block_address: u64,
    table_width: u16,
    objects: Vec<&'a [u8]>,
    placed: Vec<(usize, &'a [u8])>,
}

impl<'a> ChecksummedDirectBlockHeapBuilder<'a> {
    pub fn new(block_size: u64) -> Self {
        Self {
            block_size,
            indirect_root: false,
            indirect_block_address: 0x100,
            direct_block_address: 0x200,
            table_width: 2,
            objects: Vec::new(),
            placed: Vec::new(),
        }
    }

    #[must_use]
    pub fn indirect_root(mut self, indirect: bool) -> Self {
        self.indirect_root = indirect;
        self
    }

    #[must_use]
    pub fn indirect_block_address(mut self, address: u64) -> Self {
        self.indirect_block_address = address;
        self
    }

    #[must_use]
    pub fn direct_block_address(mut self, address: u64) -> Self {
        self.direct_block_address = address;
        self
    }

    #[must_use]
    pub fn table_width(mut self, width: u16) -> Self {
        self.table_width = width;
        self
    }

    #[must_use]
    pub fn object(mut self, bytes: &'a [u8]) -> Self {
        self.objects.push(bytes);
        self
    }

    #[must_use]
    pub fn object_at(mut self, local_offset: usize, bytes: &'a [u8]) -> Self {
        self.placed.push((local_offset, bytes));
        self
    }

    #[expect(
        clippy::missing_panics_doc,
        reason = "this unpublished test helper is called only by workspace tests"
    )]
    pub fn build(&self, widths: Widths) -> ChecksummedDirectBlockHeap {
        assert!(
            self.block_size.is_power_of_two(),
            "direct block size must be a power of two, got {}",
            self.block_size
        );
        assert!(
            self.table_width.is_power_of_two(),
            "table width must be a power of two, got {}",
            self.table_width
        );
        let block_size_usize =
            usize::try_from(self.block_size).expect("direct block size fits usize");
        let max_managed_object_size =
            u32::try_from(self.block_size).expect("direct block size fits u32");
        let first_row_bits =
            self.block_size.trailing_zeros() + u64::from(self.table_width).trailing_zeros();
        let max_heap_size = u16::try_from(first_row_bits.max(16)).unwrap();

        let indirect_block_address = self.indirect_root.then_some(self.indirect_block_address);
        let root_address = indirect_block_address.unwrap_or(self.direct_block_address);
        let managed_space = if self.indirect_root {
            self.block_size
                .checked_mul(u64::from(self.table_width))
                .expect("managed space fits u64")
        } else {
            self.block_size
        };
        let object_count = u64::try_from(self.objects.len() + self.placed.len()).unwrap();

        let mut header = Header::new(root_address)
            .direct_blocks_checksummed(true)
            .max_managed_object_size(max_managed_object_size)
            .managed_space(managed_space)
            .allocated_managed_space(self.block_size)
            .managed_object_count(object_count)
            .table_width(self.table_width)
            .starting_block_size(self.block_size)
            .max_direct_block_size(self.block_size)
            .max_heap_size(max_heap_size)
            .starting_root_rows(1);
        let heap_id_len = u16::try_from(
            (1 + header.block_offset_width() + header.managed_id_length_width()).max(7),
        )
        .unwrap();
        header = header.heap_id_length(heap_id_len);
        if self.indirect_root {
            header = header.root_indirect_rows(1);
        }
        let header_bytes = header.build(widths);
        let header_len = header_bytes.len();
        let direct_block_prefix_len = header.direct_block_prefix_len(widths);
        let direct_block_checksum_offset = direct_block_prefix_len - checksum::CHECKSUM;

        let mut direct_block = DirectBlock::new(&header, 0, block_size_usize);
        for &object in &self.objects {
            direct_block = direct_block.object(object);
        }
        for &(local_offset, object) in &self.placed {
            direct_block = direct_block.object_at(local_offset, object);
        }
        let direct_block_bytes = direct_block.build(widths);

        let direct_start =
            usize::try_from(self.direct_block_address).expect("direct block address fits usize");
        let direct_end = direct_start
            .checked_add(direct_block_bytes.len())
            .expect("direct block range fits usize");
        assert!(
            direct_start >= header_len,
            "direct block at {direct_start} overlaps the {header_len}-byte heap header"
        );

        let mut image = Image::starting_with(&header_bytes);
        let indirect_block_len = if let Some(address) = indirect_block_address {
            let indirect_bytes = IndirectBlock::new(&header, 0)
                .rows(1)
                .children([Some(self.direct_block_address)])
                .build(widths);
            let indirect_start =
                usize::try_from(address).expect("indirect block address fits usize");
            let indirect_end = indirect_start
                .checked_add(indirect_bytes.len())
                .expect("indirect block range fits usize");
            assert!(
                indirect_start >= header_len,
                "indirect block at {indirect_start} overlaps the {header_len}-byte heap header"
            );
            assert!(
                indirect_end <= direct_start || direct_end <= indirect_start,
                "indirect block ({indirect_start}..{indirect_end}) overlaps direct block ({direct_start}..{direct_end})"
            );
            image.place(indirect_start, &indirect_bytes);
            indirect_bytes.len()
        } else {
            0
        };
        image.place(direct_start, &direct_block_bytes);

        ChecksummedDirectBlockHeap {
            header,
            header_len,
            image: image.build(),
            indirect_block_address,
            indirect_block_len,
            direct_block_address: self.direct_block_address,
            direct_block_size: self.block_size,
            direct_block_prefix_len,
            direct_block_checksum_offset,
        }
    }
}

/// A normal or extended tiny fractal-heap ID fixture with a borrowed payload.
#[derive(Clone, Copy, Debug)]
pub struct TinyId<'a> {
    id_width: usize,
    prefix: [u8; 2],
    prefix_len: usize,
    payload: &'a [u8],
}

impl<'a> TinyId<'a> {
    /// Prepares a fixture with a nonempty payload at `id_width` bytes.
    ///
    /// Returns [`None`] if the payload is empty or exceeds the selected form's length
    /// field or the space after its prefix.
    pub fn new(id_width: u16, payload: &'a [u8]) -> Option<Self> {
        let id_width = usize::from(id_width);
        let encoded_length = payload.len().checked_sub(1)?;
        let (prefix, prefix_len) = if id_width <= NORMAL_TINY_ID_MAX_LEN {
            if encoded_length >= NORMAL_TINY_LENGTH_VALUES {
                return None;
            }
            ([TINY_ID_TAG + u8::try_from(encoded_length).ok()?, 0], 1)
        } else {
            let high = encoded_length / EXTENDED_TINY_LOW_BYTE_VALUES;
            if high >= NORMAL_TINY_LENGTH_VALUES {
                return None;
            }
            let low = encoded_length % EXTENDED_TINY_LOW_BYTE_VALUES;
            (
                [
                    TINY_ID_TAG + u8::try_from(high).ok()?,
                    u8::try_from(low).ok()?,
                ],
                2,
            )
        };
        if prefix_len + payload.len() > id_width {
            return None;
        }
        Some(Self {
            id_width,
            prefix,
            prefix_len,
            payload,
        })
    }

    /// Builds the exact-width ID with zero padding after the payload.
    pub fn build(&self) -> Vec<u8> {
        let mut id = Vec::with_capacity(self.id_width);
        id.extend_from_slice(&self.prefix[..self.prefix_len]);
        id.extend_from_slice(self.payload);
        id.resize(self.id_width, 0);
        id
    }
}

/// Returns the fractal-heap header from a dense-link deletion fixture.
///
/// The fixture uses 8-byte offsets and lengths. The crosscheck generates the metadata with
/// each supported HDF5 release and compares the complete bytes.
pub fn dense_link_free_space_header() -> Vec<u8> {
    bytes::decode_hex(
        "46524850000700000002001000000000000000000000ffffffffffffffffd2b80300000000007b050000000000000000040000000000006000000000000000a000000000000096000000000000000000000000000000000000000000000000000000000000000000000000000000040000020000000000000000010000000000200001001b14000000000000080099fa2d63",
    )
}

/// Returns the free-space manager header from a dense-link deletion fixture.
///
/// The fixture uses 8-byte offsets and lengths. The crosscheck generates the metadata with
/// each supported HDF5 release and compares the complete bytes.
pub fn dense_link_free_space_manager() -> Vec<u8> {
    bytes::decode_hex(
        "465348440000b52a0000000000000a000000000000000700000000000000030000000000000004005000780020000000010000000000cd130000000000004e000000000000004e00000000000000e9a83146",
    )
}

/// Returns the used free-space section-list bytes from a dense-link deletion fixture.
///
/// The fixture uses 8-byte offsets and lengths. The crosscheck generates the metadata with
/// each supported HDF5 release and compares the complete bytes.
pub fn dense_link_free_space_sections() -> Vec<u8> {
    bytes::decode_hex(
        "46535345007b05000000000000046100009f4f0000009f5f0000009f6f0000009f7f00000001eb0100000000000100000000000000001000013a08001540000000014b1100b58e000000bf37b83d",
    )
}

/// Returns a heap header with root filter metadata and an updated checksum.
///
/// The filter metadata holds the encoded length of `pipeline`, the root direct block's filtered
/// size `root_size`, its filter mask `mask`, and the encoded `pipeline` bytes.
///
/// # Panics
///
/// Panics if `header` is too short for its checksum or filter metadata, if `pipeline` exceeds
/// [`u16::MAX`] bytes, or if `root_size` does not fit the file's length width.
pub fn with_filtering(
    header: &[u8],
    widths: Widths,
    root_size: u64,
    mask: u32,
    pipeline: &[u8],
) -> Vec<u8> {
    let mut filtered = header[..header.len() - checksum::CHECKSUM].to_vec();
    let encoded_len = u16::try_from(pipeline.len()).expect("fixture pipeline fits u16");
    filtered[FILTER_INFO_LEN_AT..FILTER_INFO_LEN_AT + 2]
        .copy_from_slice(&encoded_len.to_le_bytes());
    bytes::push_uint(&mut filtered, root_size, widths.length);
    filtered.extend_from_slice(&mask.to_le_bytes());
    filtered.extend_from_slice(pipeline);
    checksum::append(&mut filtered);
    filtered
}

/// Returns a file image with a fractal heap of one managed object: the header at offset 0, and
/// the root direct block at offset 256, with `object` after the prefix of the block.
///
/// The image has 64 bytes past the end of the block.
pub fn heap_with_one_object(object: &[u8], widths: Widths) -> Vec<u8> {
    const BLOCK_AT: usize = 256;

    let heap = Header::new(BLOCK_AT as u64).managed_object_count(1);
    let mut image = Image::starting_with(&heap.build(widths));
    image.place(BLOCK_AT, &heap.direct_block(0, object, widths));
    image.append(&[0; 64]);
    image.build()
}

/// Whether the file contains a fractal heap at all, which is the signature of
/// dense storage.
pub fn has_fractal_heap(bytes: &[u8]) -> bool {
    bytes::find_signature(bytes, SIGNATURE).is_some()
}

/// Offsets of every fractal-heap header in `bytes`, in file order.
pub fn header_offsets(bytes: &[u8]) -> Vec<usize> {
    bytes::signature_offsets(bytes, SIGNATURE)
}

/// Offset of the first fractal-heap header in `bytes`.
///
/// Panics if there is none, since a caller that reads heap storage has already
/// decided the file should have one.
#[track_caller]
fn header_at(bytes: &[u8]) -> usize {
    bytes::find_signature(bytes, SIGNATURE)
        .expect("a dense attribute or link set has a fractal heap header")
}

/// Read a `u64` field from the fractal-heap header at `frhp`, `fields` 8-byte
/// fields past the fixed prefix: signature(4) + version(1) + heap ID length(2) +
/// I/O filter length(2) + flags(1) + maximum managed object size(4).
#[track_caller]
fn u64_at(bytes: &[u8], header: usize, fields: usize) -> u64 {
    bytes::u64_at(bytes, header + 4 + 1 + 2 + 2 + 1 + 4 + fields * LENGTH)
}

/// Read a `u64` field from the first fractal-heap header in `bytes`.
#[track_caller]
fn u64_field(bytes: &[u8], fields: usize) -> u64 {
    u64_at(bytes, header_at(bytes), fields)
}

/// How many objects the heap stores as fractal-heap *huge* objects, held
/// outside the managed direct blocks and indexed by the huge-objects v2
/// B-tree.
///
/// The header's field order is next huge object ID, huge B-tree address, free
/// space, free-space manager address, managed space, allocated managed space,
/// allocation iterator, managed object count, huge objects size, then this.
#[track_caller]
pub fn huge_object_count(bytes: &[u8]) -> u64 {
    u64_field(bytes, 9)
}

/// [`huge_object_count`] for every heap in the file, in file order, for
/// asserting what a *copy's* heap chose, which the first-heap reader cannot
/// see.
#[track_caller]
pub fn huge_object_counts(bytes: &[u8]) -> Vec<u64> {
    header_offsets(bytes)
        .into_iter()
        .map(|at| u64_at(bytes, at, 9))
        .collect()
}

/// How many objects the heap stores as managed objects, inside its direct blocks.
#[track_caller]
pub fn managed_object_count(bytes: &[u8]) -> u64 {
    u64_field(bytes, 7)
}

/// The total byte size the heap declares for its huge objects.
#[track_caller]
pub fn huge_object_bytes(bytes: &[u8]) -> u64 {
    u64_field(bytes, 8)
}

/// The heap's "current # of rows in root indirect block": 0 when the root is a
/// single direct block, and otherwise how many doubling-table rows the root
/// indirect block spans.
///
/// Past the twelve 8-byte heap fields come the doubling-table
/// fields: table width(2), starting block size(8), maximum direct block
/// size(8), maximum heap size(2), starting root rows(2), then the root block
/// address(8) and this.
#[track_caller]
pub fn root_indirect_rows(bytes: &[u8]) -> u16 {
    bytes::u16_at(
        bytes,
        header_at(bytes)
            + 4
            + 1
            + 2
            + 2
            + 1
            + 4
            + 12 * LENGTH
            + 2
            + LENGTH
            + LENGTH
            + 2
            + 2
            + LENGTH,
    )
}

/// Returns the length of the heap header at `header` in `bytes`, with its filter fields when it
/// stores them.
///
/// # Panics
///
/// Panics if `bytes` ends before the filter length field.
pub fn encoded_header_len(bytes: &[u8], header: usize) -> u64 {
    let filter_info_len = usize::from(bytes::u16_at(bytes, header + FILTER_INFO_LEN_AT));
    let filter_fields_len = if filter_info_len == 0 {
        0
    } else {
        LENGTH + FILTER_MASK_LEN + filter_info_len
    };
    u64::try_from(ROOT_ROWS_AT + 2 + filter_fields_len + checksum::CHECKSUM).unwrap()
}

/// Returns the root indirect block of the filtered heap whose header is at `header` in `bytes`,
/// then the direct children of the root, each as an address and a length.
///
/// The length of a direct block is its filtered size.
///
/// # Panics
///
/// Panics if the root is a direct block or has an indirect child.
pub fn filtered_indirect_root_blocks(bytes: &[u8], header: usize) -> Vec<(u64, u64)> {
    let table_width = usize::from(bytes::u16_at(bytes, header + TABLE_WIDTH_AT));
    let starting_block_size = bytes::u64_at(bytes, header + TABLE_WIDTH_AT + 2);
    let max_direct_block_size = bytes::u64_at(bytes, header + TABLE_WIDTH_AT + 2 + LENGTH);
    let max_heap_size = usize::from(bytes::u16_at(
        bytes,
        header + TABLE_WIDTH_AT + 2 + 2 * LENGTH,
    ));
    let root = usize::try_from(bytes::u64_at(bytes, header + ROOT_ROWS_AT - LENGTH)).unwrap();
    let rows = usize::from(bytes::u16_at(bytes, header + ROOT_ROWS_AT));
    assert_ne!(rows, 0, "the heap's root is an indirect block");
    assert_eq!(
        bytes::slice_at(bytes, root, INDIRECT_BLOCK_SIGNATURE.len()),
        INDIRECT_BLOCK_SIGNATURE
    );
    let direct_rows = usize::try_from(
        max_direct_block_size.trailing_zeros() - starting_block_size.trailing_zeros() + 2,
    )
    .unwrap();
    let mut at = root + INDIRECT_BLOCK_SIGNATURE.len() + 1 + LENGTH + max_heap_size.div_ceil(8);
    let mut children = Vec::new();
    for row in 0..rows {
        for _ in 0..table_width {
            let address = bytes::u64_at(bytes, at);
            at += LENGTH;
            if row >= direct_rows {
                assert_eq!(address, u64::MAX, "the fixture nests no indirect block");
                continue;
            }
            let filtered_size = bytes::u64_at(bytes, at);
            at += LENGTH + FILTER_MASK_LEN;
            if address != u64::MAX {
                children.push((address, filtered_size));
            }
        }
    }
    let root_len = u64::try_from(at + checksum::CHECKSUM - root).unwrap();
    children.insert(0, (u64::try_from(root).unwrap(), root_len));
    children
}

/// How many fractal-heap indirect blocks the file holds. More than one means the
/// root's own row of them filled up and the table nested.
pub fn indirect_block_count(bytes: &[u8]) -> usize {
    bytes::signature_offsets(bytes, INDIRECT_BLOCK_SIGNATURE).len()
}

pub const SIGNATURE: &[u8; 4] = b"FRHP";

pub const DIRECT_BLOCK_SIGNATURE: &[u8; 4] = b"FHDB";

pub const INDIRECT_BLOCK_SIGNATURE: &[u8; 4] = b"FHIB";

pub const HUGE_OBJECT_IDS_WRAPPED: u8 = 0x01;

pub const DIRECT_BLOCKS_CHECKSUMMED: u8 = 0x02;

const VERSION: u8 = 0;

/// The version of a fractal heap direct block, as defined in "Fractal Heap" of the format
/// specification, version 4.0.
pub const BLOCK_VERSION: u8 = VERSION;

/// The position of the owning heap's address in an `FHDB` direct block.
pub const DIRECT_BLOCK_OWNER_AT: usize = DIRECT_BLOCK_SIGNATURE.len() + 1;
/// The position of the checksum in fixture direct blocks with eight-byte addresses and
/// two-byte block offsets.
pub const DIRECT_BLOCK_CHECKSUM_AT: usize = DIRECT_BLOCK_OWNER_AT + 8 + 2;
/// The position of the payload in a direct block with a checksum, eight-byte addresses,
/// and two-byte block offsets.
pub const DIRECT_BLOCK_DATA_AT: usize = DIRECT_BLOCK_CHECKSUM_AT + checksum::CHECKSUM;

/// Byte offsets below are for the eight-byte lengths every file these readers
/// are pointed at carries.
const LENGTH: usize = 8;

/// The offset of the "I/O Filters' Encoded Length" field in a heap header, after the signature,
/// the version, and the heap ID length.
pub const FILTER_INFO_LEN_AT: usize = SIGNATURE.len() + 1 + 2;
// "Fractal Heap" of the format specification, version 4.0, defines the twelve eight-byte length
// and address fields of the version 0 heap header after the flags and the maximum managed object
// size. The table width, the starting and maximum direct block sizes, the maximum heap size, the
// starting root rows and the root block address precede the current root rows.
const TABLE_WIDTH_AT: usize = FILTER_INFO_LEN_AT + 2 + 1 + 4 + 12 * LENGTH;
const ROOT_ROWS_AT: usize = TABLE_WIDTH_AT + 2 + 2 * LENGTH + 2 + 2 + LENGTH;
const FILTER_MASK_LEN: usize = 4;

/// The version 0 managed heap-ID prefix, with type and reserved bits set to zero.
///
/// Defined in "Fractal Heap" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_fractalheap
const MANAGED_ID: u8 = 0;

// "Fractal Heap" of the format specification, version 4.0, encodes version 0 huge-object ID type
// 1 in bits 4 and 5.
const HUGE_ID: u8 = 0x10;

// "Fractal Heap" of the format specification, version 4.0, defines the normal width limit,
// four length bits in the first byte, eight more in the extended form, and type 2 in bits 4 and 5.
const NORMAL_TINY_ID_MAX_LEN: usize = 18;
const NORMAL_TINY_LENGTH_VALUES: usize = 16;
const EXTENDED_TINY_LOW_BYTE_VALUES: usize = 256;
const TINY_ID_TAG: u8 = 0x20;

#[cfg(test)]
mod tests {
    use crate::bytes;
    use crate::checksum;
    use crate::fractal_heap::{
        self, BLOCK_VERSION, ChecksummedDirectBlockHeap, DIRECT_BLOCK_SIGNATURE,
        DIRECT_BLOCKS_CHECKSUMMED, DirectBlock, HUGE_OBJECT_IDS_WRAPPED, Header,
        INDIRECT_BLOCK_SIGNATURE, IndirectBlock, SIGNATURE,
    };
    use crate::widths::Widths;

    #[test]
    fn header_encodes_configured_doubling_table_and_flags() {
        let encoded = Header::new(0x100)
            .flags(HUGE_OBJECT_IDS_WRAPPED)
            .direct_blocks_checksummed(true)
            .max_managed_object_size(65_536)
            .managed_space(65_536 * 8)
            .allocated_managed_space(65_536 * 5)
            .table_width(4)
            .starting_block_size(65_536)
            .max_direct_block_size(65_536)
            .max_heap_size(19)
            .starting_root_rows(2)
            .root_indirect_rows(2)
            .build(Widths::EIGHT);

        assert_eq!(&encoded[..4], SIGNATURE);
        assert_eq!(
            bytes::u8_at(&encoded, 9),
            HUGE_OBJECT_IDS_WRAPPED | DIRECT_BLOCKS_CHECKSUMMED
        );
        assert_eq!(bytes::u32_at(&encoded, 10), 65_536);
        assert_eq!(bytes::u64_at(&encoded, 14 + 4 * 8), 65_536 * 8);
        assert_eq!(bytes::u64_at(&encoded, 14 + 5 * 8), 65_536 * 5);
        let table_at = 14 + 12 * 8;
        assert_eq!(bytes::u16_at(&encoded, table_at), 4);
        assert_eq!(bytes::u64_at(&encoded, table_at + 2), 65_536);
        assert_eq!(bytes::u64_at(&encoded, table_at + 10), 65_536);
        assert_eq!(bytes::u16_at(&encoded, table_at + 18), 19);
        assert_eq!(bytes::u16_at(&encoded, table_at + 20), 2);
        assert_eq!(bytes::u64_at(&encoded, table_at + 22), 0x100);
        assert_eq!(fractal_heap::root_indirect_rows(&encoded), 2);
        assert_eq!(
            bytes::u32_at(&encoded, encoded.len() - checksum::CHECKSUM),
            checksum::lookup3(&encoded[..encoded.len() - checksum::CHECKSUM])
        );

        let cleared = Header::new(0x100)
            .flags(HUGE_OBJECT_IDS_WRAPPED | DIRECT_BLOCKS_CHECKSUMMED)
            .direct_blocks_checksummed(false)
            .build(Widths::EIGHT);
        assert_eq!(bytes::u8_at(&cleared, 9), HUGE_OBJECT_IDS_WRAPPED);
    }

    #[test]
    fn direct_block_pads_and_checksums_according_to_header_flags() {
        let checksummed_header = Header::new(0x200)
            .direct_blocks_checksummed(true)
            .max_heap_size(19);
        assert_eq!(
            checksummed_header.direct_block_prefix_len(Widths::EIGHT),
            20
        );

        let block = DirectBlock::new(&checksummed_header, 0x40, 128)
            .block_offset(0x01_0000)
            .object(b"aaa")
            .object(b"bbbb")
            .object_at(124, b"tail")
            .build(Widths::EIGHT);
        assert_eq!(block.len(), 128);
        assert_eq!(&block[..4], DIRECT_BLOCK_SIGNATURE);
        assert_eq!(block[4], BLOCK_VERSION);
        assert_eq!(bytes::u64_at(&block, 5), 0x40);
        assert_eq!(bytes::uint_at(&block, 13, 3), 0x01_0000);
        assert_eq!(&block[20..27], b"aaabbbb");
        assert_eq!(&block[27..124], &[0u8; 97]);
        assert_eq!(&block[124..128], b"tail");

        let stored_checksum = bytes::u32_at(&block, 16);
        let mut zeroed = block.clone();
        zeroed[16..20].fill(0);
        assert_eq!(stored_checksum, checksum::lookup3(&zeroed));

        let unchecksummed_header = Header::new(0x200).max_heap_size(16);
        assert_eq!(
            unchecksummed_header.direct_block_prefix_len(Widths::EIGHT),
            15
        );
        let unchecksummed = DirectBlock::new(&unchecksummed_header, 0, 64)
            .block_offset(128)
            .object(b"xyz")
            .build(Widths::EIGHT);
        assert_eq!(unchecksummed.len(), 64);
        assert_eq!(bytes::u16_at(&unchecksummed, 13), 128);
        assert_eq!(&unchecksummed[15..18], b"xyz");
        assert_eq!(&unchecksummed[18..], &[0u8; 46]);
    }

    #[test]
    fn indirect_block_encodes_children_undefined_padding_and_checksum() {
        let header = Header::new(0x100)
            .table_width(4)
            .max_heap_size(19)
            .root_indirect_rows(2);
        let block = IndirectBlock::new(&header, 0x20)
            .block_offset(0x02_0000)
            .rows(2)
            .children([Some(0x400), None, Some(0x800)])
            .build(Widths::EIGHT);

        assert_eq!(block.len(), 4 + 1 + 8 + 3 + 8 * 8 + checksum::CHECKSUM);
        assert_eq!(&block[..4], INDIRECT_BLOCK_SIGNATURE);
        assert_eq!(block[4], BLOCK_VERSION);
        assert_eq!(bytes::u64_at(&block, 5), 0x20);
        assert_eq!(bytes::uint_at(&block, 13, 3), 0x02_0000);
        assert_eq!(bytes::u64_at(&block, 16), 0x400);
        assert_eq!(bytes::u64_at(&block, 24), u64::MAX);
        assert_eq!(bytes::u64_at(&block, 32), 0x800);
        for slot in 3..8 {
            assert_eq!(bytes::u64_at(&block, 16 + slot * 8), u64::MAX);
        }
        assert_eq!(
            bytes::u32_at(&block, block.len() - checksum::CHECKSUM),
            checksum::lookup3(&block[..block.len() - checksum::CHECKSUM])
        );
    }

    #[test]
    fn encode_managed_id_uses_header_offset_and_length_widths() {
        let wide = Header::new(0x100)
            .max_heap_size(19)
            .max_direct_block_size(65_536)
            .max_managed_object_size(65_536);
        assert_eq!(
            wide.encode_managed_id(0x04_0014, 0x0103),
            vec![0, 0x14, 0x00, 0x04, 0x03, 0x01, 0]
        );

        let three_byte_length = Header::new(0x200)
            .max_heap_size(20)
            .max_direct_block_size(512 * 1024)
            .max_managed_object_size(512 * 1024);
        assert_eq!(
            three_byte_length.encode_managed_id(0x08_0014, 0x01_0203),
            vec![0, 0x14, 0x00, 0x08, 0x03, 0x02, 0x01]
        );

        let default_header = Header::new(0x200);
        assert_eq!(
            default_header.managed_id(15, 3),
            default_header.encode_managed_id(15, 3)
        );
        assert_eq!(default_header.managed_id(15, 3), vec![0, 15, 0, 3, 0, 0, 0]);
    }

    #[test]
    #[should_panic(expected = "checksummed direct blocks require a full block size")]
    fn direct_block_rejects_checksummed_header() {
        let header = Header::new(0x200).direct_blocks_checksummed(true);
        header.direct_block(0, b"abc", Widths::EIGHT);
    }

    #[test]
    #[should_panic(expected = "overlaps the 20-byte direct-block prefix")]
    fn direct_block_rejects_object_overlapping_prefix() {
        let header = Header::new(0x200)
            .direct_blocks_checksummed(true)
            .max_heap_size(19);
        DirectBlock::new(&header, 0, 128)
            .object_at(19, b"a")
            .build(Widths::EIGHT);
    }

    #[test]
    #[should_panic(expected = "IndirectBlock builds unfiltered indirect blocks")]
    fn indirect_block_rejects_filtered_header() {
        let header = Header::new(0x100).filtering(64, 0, vec![2, 0]);
        IndirectBlock::new(&header, 0).build(Widths::EIGHT);
    }

    #[test]
    #[should_panic(expected = "indirect block has 5 children for 4 slots")]
    fn indirect_block_rejects_children_exceeding_row_slots() {
        let header = Header::new(0x100).table_width(4);
        IndirectBlock::new(&header, 0)
            .rows(1)
            .children([Some(0x100); 5])
            .build(Widths::EIGHT);
    }

    #[test]
    #[should_panic(expected = "does not fit 14-bit max_heap_size")]
    fn encode_managed_id_rejects_offset_above_max_heap_size() {
        let header = Header::new(0x100).max_heap_size(14);
        header.encode_managed_id(1 << 14, 3);
    }

    #[test]
    #[should_panic(expected = "exceeds max_managed_object_size 64")]
    fn encode_managed_id_rejects_length_above_max_managed_object_size() {
        let header = Header::new(0x100);
        header.encode_managed_id(15, 65);
    }

    #[test]
    fn checksummed_direct_block_heap_builds_direct_and_indirect_roots_and_corrupts_bytes() {
        let mut direct = ChecksummedDirectBlockHeap::builder(512 * 1024)
            .object(b"xyz")
            .object_at(512 * 1024 - 4, b"tail")
            .build(Widths::EIGHT);
        assert_eq!(direct.indirect_block_address(), None);
        assert_eq!(direct.indirect_block_len(), 0);
        assert_eq!(direct.direct_block_address(), 0x200);
        assert_eq!(direct.direct_block_size(), 512 * 1024);
        assert_eq!(direct.direct_block_prefix_len(), 20);
        assert_eq!(direct.direct_block_checksum_offset(), 16);
        assert_eq!(direct.data_offset(), 20);
        assert_eq!(&direct.header_bytes()[..4], SIGNATURE);
        assert_eq!(fractal_heap::root_indirect_rows(direct.header_bytes()), 0);
        assert_eq!(&direct.direct_block_bytes()[..4], DIRECT_BLOCK_SIGNATURE);
        assert_eq!(&direct.direct_block_bytes()[20..23], b"xyz");
        assert_eq!(&direct.direct_block_bytes()[512 * 1024 - 4..], b"tail");
        assert_eq!(
            direct.encode_managed_id(direct.data_offset(), 3),
            vec![0, 20, 0, 0, 3, 0, 0]
        );

        let corrupted = direct.corrupt_direct_block_byte(512 * 1024 - 1);
        assert_ne!(corrupted.stored, corrupted.computed);
        assert_eq!(
            bytes::u32_at(
                direct.direct_block_bytes(),
                direct.direct_block_checksum_offset()
            ),
            corrupted.stored
        );

        let indirect = ChecksummedDirectBlockHeap::builder(2 * 1024 * 1024)
            .indirect_root(true)
            .indirect_block_address(0x180)
            .direct_block_address(0x300)
            .table_width(4)
            .object(b"abc")
            .build(Widths::EIGHT);
        assert_eq!(indirect.indirect_block_address(), Some(0x180));
        assert_eq!(indirect.direct_block_address(), 0x300);
        assert_eq!(indirect.direct_block_size(), 2 * 1024 * 1024);
        assert_eq!(fractal_heap::root_indirect_rows(indirect.header_bytes()), 1);
        assert_eq!(&indirect.image()[0x180..0x184], INDIRECT_BLOCK_SIGNATURE);
        assert_eq!(
            bytes::u64_at(indirect.image(), 0x180 + 4 + 1 + 8 + 3),
            0x300
        );
        assert_eq!(
            bytes::u64_at(indirect.image(), 0x180 + 4 + 1 + 8 + 3 + 8),
            u64::MAX
        );
        assert_eq!(
            indirect.encode_managed_id(indirect.data_offset(), 3).len(),
            7
        );
    }

    #[test]
    #[should_panic(expected = "overlaps direct block")]
    fn checksummed_direct_block_heap_rejects_overlapping_indirect_and_direct_blocks() {
        ChecksummedDirectBlockHeap::builder(128)
            .indirect_root(true)
            .indirect_block_address(0x100)
            .direct_block_address(0x110)
            .build(Widths::EIGHT);
    }
}
