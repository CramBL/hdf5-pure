//! Entry-window patches, checked checksums, and batched page initialization references.

use alloc::vec::Vec;
use core::iter::Peekable;
use core::num::NonZeroU8;
use core::num::NonZeroUsize;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_format::__private::ChunkRecord;
use hdf5_pure_format::__private::FixedArrayDataBlockRef;
use hdf5_pure_format::__private::FixedArrayEntryWindow;
use hdf5_pure_format::__private::FixedArrayPageRef;
use hdf5_pure_format::__private::JenkinsLookup3;
use hdf5_pure_format::__private::Narrow;

use super::super::FiniteGeometry;
use super::super::RetiredChunk;
use super::super::Store;
use super::super::metadata;
use crate::bytes;
use crate::edit::retirement::ChunkAllocation;
use crate::error::Error;
use crate::error::FormatError;

/// A retained source window or an uninitialized page, with predecessor allocation facts.
pub(super) struct EntryPatch {
    first: u64,
    window: FixedArrayEntryWindow,
    target: Target,
    original: Vec<u8>,
    predecessors: Vec<ChunkAllocation>,
}

impl EntryPatch {
    /// Syncs emitted page bodies, writes their initialization bits and checksum, and syncs.
    pub(super) fn publish_initializations(
        file: &mut impl Store,
        patches: &[Self],
    ) -> Result<(), Error> {
        let bitmaps = patches.iter().filter_map(|patch| match patch.target {
            Target::Initialize { bitmap, .. } => Some(bitmap),
            _ => None,
        });
        let Some(first) = bitmaps.clone().next() else {
            return Ok(());
        };
        file.sync()?;
        first.prefix.patch_bits(file, bitmaps)?;
        file.sync()
    }

    /// Reads affected entry windows and captures disjoint existing predecessor ranges.
    ///
    /// Verifies checksummed bodies, retains original bytes only for initialized windows, and
    /// checks captured chunks against EOF, one another, the target header, the index blocks, and
    /// system and session free space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] if captured chunks overlap each other, the target
    /// header, or the Fixed Array index. Propagates source, range, checksum, overlap, and
    /// allocation-capture errors.
    pub(super) fn read(
        file: &impl Store,
        block: FixedArrayDataBlockRef,
        geometry: &FiniteGeometry,
        header_chunks: &[FileRange],
        header_range: FileRange,
        first: u64,
        end: u64,
    ) -> Result<(Vec<Self>, Option<ChunkRecord>), Error> {
        metadata::require_range(file, block.range())?;
        let prefix = block.prefix_range()?;
        let bytes = file.read_metadata_bytes(prefix.start(), prefix.length().to_usize()?)?;
        block.parse_prefix(FileRegion::new(prefix, &bytes)?)?;
        let checksum =
            ChecksumTarget::read(file, block.checksummed_range()?, block.checksum_range()?)?;
        let unpaged = block
            .unpaged_prefix_range()?
            .map(|_| block.parse_unpaged_prefix(FileRegion::new(prefix, &bytes)?))
            .transpose()?;
        let mut patches = Vec::new();
        let mut captured_ranges = Vec::new();
        let mut slot = first;
        let mut tail = None;
        while slot < end {
            let maximum = NonZeroUsize::new((end - slot).to_usize()?)
                .ok_or(FormatError::InvalidFixedArrayGeometry)?;
            let (window, target, initialized) = match unpaged {
                Some(unpaged) => (
                    unpaged
                        .window(slot, maximum)?
                        .ok_or(FormatError::InvalidFixedArrayGeometry)?,
                    Target::Existing {
                        checksum,
                        bitmap: None,
                    },
                    true,
                ),
                None => {
                    let page = block
                        .page_for_slot(slot)?
                        .ok_or(FormatError::InvalidFixedArrayGeometry)?;
                    metadata::require_range(file, page.parse_range())?;
                    let (bitmap, mask) = block
                        .page_bitmap_byte(slot)?
                        .ok_or(FormatError::InvalidFixedArrayGeometry)?;
                    let mut value = [0];
                    file.read_into(bitmap.start(), &mut value)?;
                    let initialized = value[0] & mask.get() != 0;
                    let bitmap = PageBitmap {
                        prefix: checksum,
                        field: bitmap,
                        mask,
                    };
                    let target = if initialized {
                        Target::Existing {
                            checksum: ChecksumTarget::read(
                                file,
                                page.checksummed_range()?,
                                page.checksum_range()?,
                            )?,
                            bitmap: Some(bitmap),
                        }
                    } else {
                        Target::Initialize { page, bitmap }
                    };
                    (
                        page.window(slot, maximum)?
                            .ok_or(FormatError::InvalidFixedArrayGeometry)?,
                        target,
                        initialized,
                    )
                }
            };
            let mut predecessors = Vec::new();
            let original = if initialized {
                let range = window.parse_range();
                let bytes = file.read_bytes(range.start(), range.length().to_usize()?)?;
                for entry in window
                    .parse(FileRegion::new(range, &bytes)?)?
                    .records(geometry.chunk_bytes.to_u64())
                {
                    let (entry, record) = entry?;
                    if entry == first {
                        tail = Some(record);
                    }
                    let allocation = ChunkAllocation::capture(
                        file.address_map(),
                        &super::chunk_info(record, entry, geometry)?,
                    )?;
                    let chunk_range = allocation.range();
                    metadata::require_range(file, chunk_range)?;
                    if header_chunks
                        .iter()
                        .any(|&chunk| chunk.overlaps(chunk_range))
                    {
                        return Err(Error::AppendUnsupported(
                            "chunk storage overlaps its dataset's object header",
                        ));
                    }
                    if chunk_range.overlaps(header_range) || chunk_range.overlaps(block.range()) {
                        return Err(Error::AppendUnsupported(
                            "chunk storage overlaps its fixed-array index",
                        ));
                    }
                    file.require_disjoint_storage(chunk_range)?;
                    captured_ranges.push(chunk_range);
                    predecessors.push(allocation);
                }
                bytes
            } else {
                Vec::new()
            };
            patches.push(Self {
                first: slot,
                window,
                target,
                original,
                predecessors,
            });
            slot = window.end_slot();
        }
        if captured_ranges.len() > 1 {
            captured_ranges.sort_unstable_by_key(|range| range.start());
            if captured_ranges
                .windows(2)
                .any(|pair| pair[0].overlaps(pair[1]))
            {
                return Err(Error::AppendUnsupported(
                    "fixed-array entries overlap in the append window",
                ));
            }
        }
        Ok((patches, tail))
    }

    /// Checks the retained checksum, bitmap state, and original window bytes before mutation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AppendUnsupported`] for changed metadata. Propagates source and range
    /// errors.
    pub(super) fn require_current(&self, file: &impl Store) -> Result<(), Error> {
        match self.target {
            Target::Existing { checksum, bitmap } => {
                if let Some(bitmap) = bitmap {
                    bitmap.require_current(file, true)?;
                }
                checksum.require_current(file)?;
                let range = self.window.parse_range();
                let mut scratch = [0; IO_WINDOW_BYTES];
                let mut offset = 0;
                while offset < self.original.len() {
                    let length = (self.original.len() - offset).min(scratch.len());
                    file.read_into(
                        range.start().checked_add(offset.to_u64())?,
                        &mut scratch[..length],
                    )?;
                    if scratch[..length] != self.original[offset..offset + length] {
                        return Err(Error::AppendUnsupported(
                            "fixed-array entries changed after append planning",
                        ));
                    }
                    offset += length;
                }
            }
            Target::Initialize { bitmap, .. } => bitmap.require_current(file, false)?,
        }
        Ok(())
    }

    pub(super) fn require_disjoint_predecessors(&self, file: &impl Store) -> Result<(), Error> {
        for allocation in &self.predecessors {
            file.require_disjoint_storage(allocation.range())?;
        }
        Ok(())
    }

    /// Writes a checked entry patch or complete page and retires confirmed predecessors.
    ///
    /// Existing entries are synchronized before retirement. New pages have no captured
    /// predecessors, and their initialization bits are published by
    /// [`Self::publish_initializations`].
    ///
    /// # Errors
    ///
    /// Propagates encoding, source, checksum, publication, and synchronization errors.
    pub(super) fn publish(
        &mut self,
        file: &mut impl Store,
        records: &[ChunkRecord],
    ) -> Result<(), Error> {
        let Self {
            first: _,
            window,
            target,
            original,
            predecessors,
        } = self;
        let records = records.iter().copied().map(Some).collect::<Vec<_>>();
        match target {
            Target::Existing { checksum, .. } => {
                window.encode_records(original, &records)?;
                checksum.patch(file, window.parse_range(), original)?;
                file.sync()?;
            }
            Target::Initialize { page, .. } => {
                let mut position = page.parse_range().start();
                page.emit_records(window, &records, |bytes| {
                    file.write_at(position.get(), bytes)?;
                    position = position.checked_add(bytes.len().to_u64())?;
                    Ok::<(), Error>(())
                })?;
                if position != page.parse_range().end() {
                    return Err(FormatError::Internal(
                        "fixed-array page emission differs from its range".into(),
                    )
                    .into());
                }
            }
        }
        for allocation in predecessors.drain(..) {
            file.retire(RetiredChunk { allocation });
        }
        Ok(())
    }

    /// Returns the first logical slot covered by the patch.
    pub(super) fn first_slot(&self) -> u64 {
        self.first
    }

    /// Returns the entry count as a bounded host length.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if the count exceeds [`usize::MAX`].
    pub(super) fn entries(&self) -> Result<usize, FormatError> {
        (self.window.end_slot() - self.first).to_usize()
    }
}

#[derive(Clone, Copy)]
/// Existing checked bytes or a page body whose initialization bit is clear.
enum Target {
    Existing {
        checksum: ChecksumTarget,
        bitmap: Option<PageBitmap>,
    },
    Initialize {
        page: FixedArrayPageRef,
        bitmap: PageBitmap,
    },
}

#[derive(Clone, Copy)]
/// One page bit within a shared checksummed data-block prefix.
struct PageBitmap {
    prefix: ChecksumTarget,
    field: FileRange,
    mask: NonZeroU8,
}

impl PageBitmap {
    fn apply(
        pending: &mut Peekable<impl Iterator<Item = Self>>,
        position: PhysicalAddress,
        bytes: &mut [u8],
    ) -> Result<(), Error> {
        let end = position.checked_add(bytes.len().to_u64())?;
        while let Some(bitmap) = pending.peek() {
            if bitmap.field.start() >= end {
                break;
            }
            let offset = bitmap
                .field
                .start()
                .get()
                .checked_sub(position.get())
                .ok_or(FormatError::InvalidFixedArrayGeometry)?
                .to_usize()?;
            let value = bytes
                .get_mut(offset)
                .ok_or(FormatError::InvalidFixedArrayGeometry)?;
            if *value & bitmap.mask.get() != 0 {
                return Err(Error::AppendUnsupported(
                    "fixed-array page was initialized before its publication",
                ));
            }
            *value |= bitmap.mask.get();
            pending.next();
        }
        Ok(())
    }

    fn require_current(&self, file: &impl Store, initialized: bool) -> Result<(), Error> {
        self.prefix.require_current(file)?;
        let mut value = [0];
        file.read_into(self.field.start(), &mut value)?;
        if (value[0] & self.mask.get() != 0) != initialized {
            return Err(Error::AppendUnsupported(
                "fixed-array page initialization changed after append planning",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
/// Checked body and checksum ranges with the checksum observed during planning.
struct ChecksumTarget {
    body: FileRange,
    checksum: FileRange,
    expected: u32,
}

impl ChecksumTarget {
    fn read(file: &impl Store, body: FileRange, checksum: FileRange) -> Result<Self, Error> {
        if body.end() != checksum.start()
            || checksum.length() != core::mem::size_of::<u32>().to_u64()
        {
            return Err(FormatError::InvalidFixedArrayGeometry.into());
        }
        let range = FileRange::new(
            body.start(),
            body.length()
                .checked_add(checksum.length())
                .ok_or(FormatError::InvalidFixedArrayGeometry)?,
        )?;
        metadata::verify_range(file, range)?;
        let mut bytes = [0; core::mem::size_of::<u32>()];
        file.read_into(checksum.start(), &mut bytes)?;
        Ok(Self {
            body,
            checksum,
            expected: u32::from_le_bytes(bytes),
        })
    }

    fn require_current(&self, file: &impl Store) -> Result<(), Error> {
        let mut bytes = [0; core::mem::size_of::<u32>()];
        file.read_into(self.checksum.start(), &mut bytes)?;
        if u32::from_le_bytes(bytes) != self.expected {
            return Err(Error::AppendUnsupported(
                "fixed-array checksum changed after append planning",
            ));
        }
        Ok(())
    }

    /// Verifies the checksum, sets ordered page bits, and writes through the trailing checksum.
    fn patch_bits(
        &self,
        file: &mut impl Store,
        bitmaps: impl Iterator<Item = PageBitmap> + Clone,
    ) -> Result<(), Error> {
        let mut first = None;
        let mut last = None;
        for bitmap in bitmaps.clone() {
            if bitmap.prefix.body != self.body
                || bitmap.prefix.checksum != self.checksum
                || bitmap.prefix.expected != self.expected
                || bitmap.field.start() < self.body.start()
                || bitmap.field.end() > self.body.end()
                || bitmap.field.length() != 1
                || last.is_some_and(|last| bitmap.field.start() < last)
            {
                return Err(FormatError::InvalidFixedArrayGeometry.into());
            }
            first.get_or_insert(bitmap.field.start());
            last = Some(bitmap.field.start());
        }
        let Some(first) = first else {
            return Ok(());
        };
        let mut pending = bitmaps.peekable();
        self.patch_suffix(file, first, |position, window| {
            PageBitmap::apply(&mut pending, position, window)
        })
    }

    /// Verifies the checksum, replaces `field` with `bytes`, and writes through the trailing checksum.
    fn patch(&self, file: &mut impl Store, field: FileRange, bytes: &[u8]) -> Result<(), Error> {
        if field.start() < self.body.start()
            || field.end() > self.body.end()
            || field.length() != bytes.len().to_u64()
        {
            return Err(Error::AppendUnsupported(
                "a fixed-array field lies outside its checksummed body",
            ));
        }
        self.patch_suffix(file, field.start(), |position, window| {
            let end = position.checked_add(window.len().to_u64())?;
            let stop = end.min(field.end());
            if position < stop {
                let source = (position.get() - field.start().get()).to_usize()?;
                let count = (stop.get() - position.get()).to_usize()?;
                window
                    .get_mut(..count)
                    .ok_or(FormatError::InvalidFixedArrayGeometry)?
                    .copy_from_slice(
                        bytes
                            .get(source..source + count)
                            .ok_or(FormatError::InvalidFixedArrayGeometry)?,
                    );
            }
            Ok(())
        })
    }

    /// Reads the body in bounded windows, verifies the checksum, and writes the suffix in one call.
    fn patch_suffix(
        &self,
        file: &mut impl Store,
        first: PhysicalAddress,
        mut patch_window: impl FnMut(PhysicalAddress, &mut [u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if first < self.body.start() || first > self.body.end() {
            return Err(FormatError::InvalidFixedArrayGeometry.into());
        }
        self.require_current(file)?;
        let mut original = JenkinsLookup3::new(self.body.length());
        let mut replacement = JenkinsLookup3::new(self.body.length());
        let mut position = self.body.start();
        if position < first {
            let mut scratch = [0; IO_WINDOW_BYTES];
            while position < first {
                let length = (first.get() - position.get())
                    .min(scratch.len().to_u64())
                    .to_usize()?;
                file.read_into(position, &mut scratch[..length])?;
                original.update(&scratch[..length])?;
                replacement.update(&scratch[..length])?;
                position = position.checked_add(length.to_u64())?;
            }
        }
        let body_tail = (self.body.end().get() - first.get()).to_usize()?;
        let total = (self.checksum.end().get() - first.get()).to_usize()?;
        let mut suffix = Vec::new();
        bytes::resize_buffer(&mut suffix, total)?;
        let mut offset = 0;
        while position < self.body.end() {
            let length = (self.body.end().get() - position.get())
                .min(IO_WINDOW_BYTES.to_u64())
                .to_usize()?;
            let window = suffix
                .get_mut(offset..offset + length)
                .ok_or(FormatError::InvalidFixedArrayGeometry)?;
            file.read_into(position, window)?;
            original.update(window)?;
            patch_window(position, window)?;
            replacement.update(window)?;
            position = position.checked_add(length.to_u64())?;
            offset += length;
        }
        let computed = original.finish()?;
        if computed != self.expected {
            return Err(FormatError::ChecksumMismatch {
                expected: self.expected,
                computed,
            }
            .into());
        }
        let checksum = replacement.finish()?;
        suffix
            .get_mut(body_tail..)
            .filter(|slice| slice.len() == core::mem::size_of::<u32>())
            .ok_or(FormatError::InvalidFixedArrayGeometry)?
            .copy_from_slice(&checksum.to_le_bytes());
        file.write_at(first.get(), &suffix)
    }
}

const IO_WINDOW_BYTES: usize = 4_096;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;
    use core::num::NonZeroU8;

    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::__private::NonZeroByteLength;
    use hdf5_pure_core::__private::ReadAt;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::PhysicalAddress;
    use hdf5_pure_format::__private as format;
    use hdf5_pure_format::__private::FormatWidths;
    use hdf5_pure_metadata::__private::AddressMap;
    use hdf5_pure_space::__private::AllocationClass;
    use rstest::rstest;

    use super::ChecksumTarget;
    use super::IO_WINDOW_BYTES;
    use super::PageBitmap;
    use super::RetiredChunk;
    use super::Store;
    use crate::edit::allocation::AllocationPublication;
    use crate::edit::allocation::ConfirmedPublication;
    use crate::edit::allocation::ProvisionalAllocation;
    use crate::error::Error;
    use crate::error::FormatError;

    struct PatchStore {
        bytes: Vec<u8>,
        publication: AllocationPublication,
        max_read: Cell<usize>,
        writes: Vec<(u64, usize)>,
    }

    impl PatchStore {
        fn with_checksummed_body(body_offset: usize, body_len: usize) -> (Self, ChecksumTarget) {
            let mut bytes = vec![0u8; body_offset + body_len + 4];
            for (index, byte) in bytes[body_offset..body_offset + body_len]
                .iter_mut()
                .enumerate()
            {
                *byte = u8::try_from(index % 251).unwrap();
            }
            let expected = format::jenkins_lookup3(&bytes[body_offset..body_offset + body_len]);
            bytes[body_offset + body_len..].copy_from_slice(&expected.to_le_bytes());
            let store = Self {
                bytes,
                publication: AllocationPublication::new(),
                max_read: Cell::new(0),
                writes: Vec::new(),
            };
            let body =
                FileRange::new(PhysicalAddress::new(body_offset as u64), body_len as u64).unwrap();
            let checksum =
                FileRange::new(PhysicalAddress::new((body_offset + body_len) as u64), 4).unwrap();
            let target = ChecksumTarget::read(&store, body, checksum).unwrap();
            store.max_read.set(0);
            (store, target)
        }

        fn with_zero_bitmap_body(body_len: usize) -> (Self, ChecksumTarget) {
            let mut bytes = vec![0u8; body_len + 4];
            bytes[..14].copy_from_slice(b"FADB0012345678");
            let expected = format::jenkins_lookup3(&bytes[..body_len]);
            bytes[body_len..].copy_from_slice(&expected.to_le_bytes());
            let store = Self {
                bytes,
                publication: AllocationPublication::new(),
                max_read: Cell::new(0),
                writes: Vec::new(),
            };
            let body = FileRange::new(PhysicalAddress::ZERO, body_len as u64).unwrap();
            let checksum = FileRange::new(PhysicalAddress::new(body_len as u64), 4).unwrap();
            let target = ChecksumTarget::read(&store, body, checksum).unwrap();
            store.max_read.set(0);
            (store, target)
        }

        fn verify_checksum(&self, body_offset: usize, body_len: usize) {
            let checksum_offset = body_offset + body_len;
            let stored = u32::from_le_bytes(
                self.bytes[checksum_offset..checksum_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            let computed = format::jenkins_lookup3(&self.bytes[body_offset..checksum_offset]);
            assert_eq!(stored, computed);
        }
    }

    impl ReadAt<PhysicalAddress> for PatchStore {
        fn len(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_into(&self, offset: PhysicalAddress, buf: &mut [u8]) -> Result<(), FormatError> {
            self.max_read.set(self.max_read.get().max(buf.len()));
            let start = usize::try_from(offset.get()).unwrap();
            let end = start + buf.len();
            let slice = self
                .bytes
                .get(start..end)
                .ok_or(FormatError::UnexpectedSourceEof {
                    expected: end as u64,
                    available: self.bytes.len() as u64,
                })?;
            buf.copy_from_slice(slice);
            Ok(())
        }
    }

    impl Store for PatchStore {
        fn widths(&self) -> FormatWidths {
            FormatWidths {
                offsets: OffsetWidth::Eight,
                lengths: LengthWidth::Eight,
            }
        }

        fn address_map(&self) -> AddressMap {
            AddressMap::from_effective_base(BaseAddress::ZERO)
        }

        fn logical_end(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn require_disjoint_storage(&self, _range: FileRange) -> Result<(), Error> {
            Ok(())
        }

        fn retire(&mut self, _retirement: RetiredChunk) {}

        fn allocation_publication(&self) -> &AllocationPublication {
            &self.publication
        }

        fn publish_allocations(&mut self) -> Result<ConfirmedPublication, Error> {
            Err(FormatError::Internal("patch test store does not allocate".into()).into())
        }

        fn allocate(
            &mut self,
            _bytes: &[u8],
            _class: AllocationClass,
        ) -> Result<ProvisionalAllocation, Error> {
            Err(FormatError::Internal("patch test store does not allocate".into()).into())
        }

        fn allocate_encoded<B: AsRef<[u8]>>(
            &mut self,
            _length: u64,
            _class: AllocationClass,
            _prepare: impl FnOnce(PhysicalAddress) -> Result<B, Error>,
        ) -> Result<ProvisionalAllocation, Error> {
            Err(FormatError::Internal("patch test store does not allocate".into()).into())
        }

        fn allocate_emitted(
            &mut self,
            _length: NonZeroByteLength,
            _class: AllocationClass,
            _emit: impl FnOnce(
                PhysicalAddress,
                &mut dyn FnMut(&[u8]) -> Result<(), Error>,
            ) -> Result<(), Error>,
        ) -> Result<ProvisionalAllocation, Error> {
            Err(FormatError::Internal("patch test store does not allocate".into()).into())
        }

        fn make_allocation_uncertain(&mut self) {}

        fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
            let start = usize::try_from(offset).unwrap();
            let end = start + bytes.len();
            self.bytes[start..end].copy_from_slice(bytes);
            self.writes.push((offset, bytes.len()));
            Ok(())
        }

        fn sync(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }

    #[rstest]
    #[case::narrow_field(100, 16)]
    #[case::multi_window_field(500, 5_000)]
    fn patch_writes_field_through_checksum_in_one_call_across_windows(
        #[case] field_offset: usize,
        #[case] field_len: usize,
    ) {
        let body_len = 9_000;
        let (mut store, target) = PatchStore::with_checksummed_body(0, body_len);
        let original = store.bytes.clone();
        let field =
            FileRange::new(PhysicalAddress::new(field_offset as u64), field_len as u64).unwrap();
        let replacement = vec![0x5Au8; field_len];
        target.patch(&mut store, field, &replacement).unwrap();
        assert_eq!(
            store.writes,
            [(field_offset as u64, body_len - field_offset + 4)]
        );
        assert!(store.max_read.get() <= IO_WINDOW_BYTES);
        assert_eq!(&store.bytes[..field_offset], &original[..field_offset]);
        assert_eq!(
            &store.bytes[field_offset..field_offset + field_len],
            replacement.as_slice()
        );
        assert_eq!(
            &store.bytes[field_offset + field_len..body_len],
            &original[field_offset + field_len..body_len]
        );
        store.verify_checksum(0, body_len);
    }

    #[rstest]
    #[case::before_start(60, 8, 8)]
    #[case::past_end(5_060, 8, 8)]
    #[case::length_mismatch(80, 8, 4)]
    fn patch_rejects_out_of_bounds_or_length_mismatched_field_without_writing(
        #[case] field_offset: u64,
        #[case] field_len: u64,
        #[case] slice_len: usize,
    ) {
        let (mut store, target) = PatchStore::with_checksummed_body(64, 5_000);
        let field = FileRange::new(PhysicalAddress::new(field_offset), field_len).unwrap();
        let bytes = vec![1u8; slice_len];
        let error = target.patch(&mut store, field, &bytes).unwrap_err();
        assert!(
            matches!(
                error,
                Error::AppendUnsupported("a fixed-array field lies outside its checksummed body")
            ),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }

    #[test]
    fn patch_rejects_changed_checksum_without_writing() {
        let body_len = 5_000;
        let (mut store, target) = PatchStore::with_checksummed_body(0, body_len);
        store.bytes[body_len] ^= 0xFF;
        let field = FileRange::new(PhysicalAddress::new(16), 8).unwrap();
        let error = target.patch(&mut store, field, &[1; 8]).unwrap_err();
        assert!(
            matches!(
                error,
                Error::AppendUnsupported("fixed-array checksum changed after append planning")
            ),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }

    #[test]
    fn patch_rejects_corrupted_body_without_writing() {
        let body_len = 5_000;
        let (mut store, target) = PatchStore::with_checksummed_body(0, body_len);
        store.bytes[2_500] ^= 0x01;
        let computed = format::jenkins_lookup3(&store.bytes[..body_len]);
        let field = FileRange::new(PhysicalAddress::new(16), 8).unwrap();
        let error = target.patch(&mut store, field, &[1; 8]).unwrap_err();
        assert!(
            matches!(
                error,
                Error::Format(FormatError::ChecksumMismatch {
                    expected,
                    computed: actual,
                }) if expected == target.expected && actual == computed
            ),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }

    #[test]
    fn patch_bits_writes_bitmap_through_checksum_in_one_call_across_windows() {
        let body_len = 5_000;
        let (mut store, target) = PatchStore::with_zero_bitmap_body(body_len);
        let bitmaps = [
            PageBitmap {
                prefix: target,
                field: FileRange::new(PhysicalAddress::new(14), 1).unwrap(),
                mask: NonZeroU8::new(0x80).unwrap(),
            },
            PageBitmap {
                prefix: target,
                field: FileRange::new(PhysicalAddress::new(14), 1).unwrap(),
                mask: NonZeroU8::new(0x40).unwrap(),
            },
            PageBitmap {
                prefix: target,
                field: FileRange::new(PhysicalAddress::new(4_500), 1).unwrap(),
                mask: NonZeroU8::new(0x01).unwrap(),
            },
        ];
        target.patch_bits(&mut store, bitmaps.into_iter()).unwrap();
        assert_eq!(store.writes, [(14, body_len - 14 + 4)]);
        assert!(store.max_read.get() <= IO_WINDOW_BYTES);
        assert_eq!(store.bytes[14], 0xC0);
        assert_eq!(store.bytes[4_500], 0x01);
        assert!(store.bytes[15..4_500].iter().all(|&byte| byte == 0));
        assert!(store.bytes[4_501..body_len].iter().all(|&byte| byte == 0));
        store.verify_checksum(0, body_len);
    }

    #[rstest]
    #[case::unordered(&[30, 25])]
    #[case::outside_body(&[5_000])]
    fn patch_bits_rejects_invalid_geometry_without_writing(#[case] offsets: &[u64]) {
        let (mut store, target) = PatchStore::with_zero_bitmap_body(5_000);
        let bitmaps = offsets.iter().map(|&offset| PageBitmap {
            prefix: target,
            field: FileRange::new(PhysicalAddress::new(offset), 1).unwrap(),
            mask: NonZeroU8::new(0x80).unwrap(),
        });
        let error = target.patch_bits(&mut store, bitmaps).unwrap_err();
        assert!(
            matches!(error, Error::Format(FormatError::InvalidFixedArrayGeometry)),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }

    #[test]
    fn patch_bits_rejects_initialized_page_without_writing() {
        let body_len = 5_000;
        let (mut store, target) = PatchStore::with_zero_bitmap_body(body_len);
        store.bytes[20] = 0x80;
        let expected = format::jenkins_lookup3(&store.bytes[..body_len]);
        store.bytes[body_len..].copy_from_slice(&expected.to_le_bytes());
        let target = ChecksumTarget::read(&store, target.body, target.checksum).unwrap();
        let bitmaps = [PageBitmap {
            prefix: target,
            field: FileRange::new(PhysicalAddress::new(20), 1).unwrap(),
            mask: NonZeroU8::new(0x80).unwrap(),
        }];
        let error = target
            .patch_bits(&mut store, bitmaps.into_iter())
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::AppendUnsupported("fixed-array page was initialized before its publication")
            ),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }

    #[test]
    fn patch_bits_rejects_changed_checksum_without_writing() {
        let body_len = 5_000;
        let (mut store, target) = PatchStore::with_zero_bitmap_body(body_len);
        store.bytes[body_len] ^= 0xFF;
        let bitmaps = [PageBitmap {
            prefix: target,
            field: FileRange::new(PhysicalAddress::new(21), 1).unwrap(),
            mask: NonZeroU8::new(0x80).unwrap(),
        }];
        let error = target
            .patch_bits(&mut store, bitmaps.into_iter())
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::AppendUnsupported("fixed-array checksum changed after append planning")
            ),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }

    #[test]
    fn patch_bits_rejects_corrupted_body_without_writing() {
        let body_len = 5_000;
        let (mut store, target) = PatchStore::with_zero_bitmap_body(body_len);
        store.bytes[4_500] ^= 0x01;
        let computed = format::jenkins_lookup3(&store.bytes[..body_len]);
        let bitmaps = [PageBitmap {
            prefix: target,
            field: FileRange::new(PhysicalAddress::new(21), 1).unwrap(),
            mask: NonZeroU8::new(0x80).unwrap(),
        }];
        let error = target
            .patch_bits(&mut store, bitmaps.into_iter())
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::Format(FormatError::ChecksumMismatch {
                    expected: actual_expected,
                    computed: actual_computed,
                }) if actual_expected == target.expected && actual_computed == computed
            ),
            "{error:?}"
        );
        assert!(store.writes.is_empty());
    }
}
