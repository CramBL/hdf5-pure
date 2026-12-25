use alloc::vec::Vec;

use hdf5_pure_core::__private::ReadAt;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::BTreeV2Header;
use hdf5_pure_format::__private::DecodeFrame as _;
use hdf5_pure_format::__private::FHEAP_ID_LEN;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::FractalHeapIdLayout;
use hdf5_pure_format::__private::SharedMessageTableMessage;
use hdf5_pure_format::__private::SohmIndexHeader;
use hdf5_pure_format::__private::SohmIndexKind;
use hdf5_pure_format::__private::SohmList;
use hdf5_pure_format::__private::SohmListContext;
use hdf5_pure_format::__private::SohmRecord;
use hdf5_pure_format::__private::SohmTable;

use crate::btree_v2;
use crate::btree_v2::BTreeV2Source;
use crate::fractal_heap;
use crate::fractal_heap::HeapObjectReader;
use crate::fractal_heap::HeapSource;
use crate::view::StoredBytes;

/// B-tree v2 type of a shared-message index (`H5B2_SOHM_INDEX_ID`).
const BTREE_SOHM_INDEX_TYPE: u8 = 7;

/// Reads every record of a shared-message list or B-tree index.
///
/// Returns an empty vector if `index` has no allocated address. Metadata reads use stored
/// addresses through [`ReadAt::read_metadata`]. For a B-tree, checks the client type and
/// record size after parsing the header and before reading the nodes.
///
/// # Errors
///
/// Returns [`FormatError::InvalidSohmBTreeType`] if a B-tree has the wrong client type, or
/// [`FormatError::DataSizeMismatch`] if its record size differs from [`SohmRecord::encoded_len`].
/// Propagates source and parser errors while reading the index and its records.
pub fn read_index_records_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    index: &SohmIndexHeader,
    widths: FormatWidths,
) -> Result<Vec<SohmRecord>, FormatError> {
    let Some(address) = index.index_address else {
        return Ok(Vec::new());
    };
    match index.kind {
        SohmIndexKind::List => {
            let context = SohmListContext::new(index.message_count, widths.offsets);
            let image = source.read_metadata(address, context.encoded_len())?;
            Ok(SohmList::decode_frame(&image, context)?.records)
        }
        SohmIndexKind::BTree => {
            let header = BTreeV2Header::parse_from_source(source, address, widths)?;
            SohmBTreeIndex::new(header, widths.offsets)?.read_records(source)
        }
    }
}

/// Reads the master table named by `message` through stored-address metadata reads.
///
/// # Errors
///
/// Returns errors from [`SohmTable::read_from_source`].
pub fn read_table_from_source(
    source: &(impl ReadAt<RelativeAddress> + ?Sized),
    message: &SharedMessageTableMessage,
    offset_width: OffsetWidth,
) -> Result<SohmTable, FormatError> {
    SohmTable::read_from_source(source, message, offset_width)
}

/// Reads a message body from the shared-message heap for `message_type`.
///
/// The caller can parse the returned bytes as an object header message of `message_type`.
/// Borrows resident heap metadata through `source`. Read-write access requires complete
/// validation of checksummed direct blocks before reading a managed heap object.
///
/// # Errors
///
/// Returns [`FormatError::SohmIndexMissing`] if `table` has no allocated heap for `message_type`,
/// [`FormatError::InvalidFractalHeapIdLength`] if the heap's declared ID length differs from
/// [`FHEAP_ID_LEN`], and errors from
/// [`read_header_and_range_from_source`](crate::fractal_heap::read_header_and_range_from_source),
/// [`FractalHeapIdLayout::parse`], or [`HeapObjectReader::read`].
pub(crate) fn read_heap_message(
    source: StoredBytes<'_>,
    access_mode: AccessMode,
    table: &SohmTable,
    message_type: MessageType,
    heap_id: &[u8; FHEAP_ID_LEN],
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    read_heap_message_with(
        HeapSource::resident(source),
        access_mode,
        table,
        message_type,
        heap_id,
        widths,
    )
}

/// Reads a shared message body through stored-address metadata reads.
///
/// # Errors
///
/// Returns the errors of [`read_heap_message`], and source errors if a read fails.
pub(crate) fn read_heap_message_from_source(
    source: &dyn ReadAt<RelativeAddress>,
    access_mode: AccessMode,
    table: &SohmTable,
    message_type: MessageType,
    heap_id: &[u8; FHEAP_ID_LEN],
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    read_heap_message_with(
        HeapSource::new(source),
        access_mode,
        table,
        message_type,
        heap_id,
        widths,
    )
}

fn read_heap_message_with(
    source: HeapSource<'_>,
    access_mode: AccessMode,
    table: &SohmTable,
    message_type: MessageType,
    heap_id: &[u8; FHEAP_ID_LEN],
    widths: FormatWidths,
) -> Result<Vec<u8>, FormatError> {
    let (_, heap_address) = index_for_read(table, message_type)?;
    let (heap, _) = fractal_heap::read_header_and_range_from_source(&source, heap_address, widths)?;
    let layout = FractalHeapIdLayout::new(&heap, widths.offsets, widths.lengths);
    let id = layout.parse(heap_id)?;
    HeapObjectReader::new(source, &heap, heap_address, access_mode, widths).read(id)
}

/// A shared-message B-tree header with a checked client type and record size.
struct SohmBTreeIndex {
    header: BTreeV2Header,
    offset_width: OffsetWidth,
}

impl SohmBTreeIndex {
    /// Checks the header at the address width used to read the records.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidSohmBTreeType`] if the client type is not 7, or
    /// [`FormatError::DataSizeMismatch`] if the record size differs from [`SohmRecord::encoded_len`].
    fn new(header: BTreeV2Header, offset_width: OffsetWidth) -> Result<Self, FormatError> {
        if header.tree_type != BTREE_SOHM_INDEX_TYPE {
            return Err(FormatError::InvalidSohmBTreeType(header.tree_type));
        }
        let expected = SohmRecord::encoded_len(offset_width);
        let actual = usize::from(header.record_size);
        if actual != expected {
            return Err(FormatError::DataSizeMismatch { expected, actual });
        }
        Ok(Self {
            header,
            offset_width,
        })
    }

    /// Collects the tree's records and decodes their shared-message locations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`btree_v2::collect_btree_v2_records_from_source`] and
    /// [`SohmRecord::decode_frame`].
    fn read_records(
        &self,
        source: &(impl ReadAt<RelativeAddress> + ?Sized),
    ) -> Result<Vec<SohmRecord>, FormatError> {
        let Self {
            header,
            offset_width,
        } = self;
        let records = btree_v2::collect_btree_v2_records_from_source(
            &BTreeV2Source::new(source),
            header,
            *offset_width,
        )?;
        records
            .iter()
            .map(|record| SohmRecord::decode_frame(&record.data, *offset_width))
            .collect()
    }
}

/// Returns the index for `message_type` and its allocated heap address.
///
/// # Errors
///
/// Returns [`FormatError::SohmIndexMissing`] if the index or its heap address is absent.
pub(super) fn index_for_read(
    table: &SohmTable,
    message_type: MessageType,
) -> Result<(&SohmIndexHeader, RelativeAddress), FormatError> {
    let index = table
        .index_for(message_type)
        .ok_or(FormatError::SohmIndexMissing(message_type.to_u16()))?;
    let heap = index
        .heap_address
        .ok_or(FormatError::SohmIndexMissing(message_type.to_u16()))?;
    Ok((index, heap))
}
