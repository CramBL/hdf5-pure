//! The chunk records of the Fixed Array and Extensible Array chunk indexes, and the element
//! encoding the two share.
//!
//! Both indexes store one element per slot: the address of the chunk, and for a filtered dataset
//! its stored size and filter mask. A slot no chunk occupies stores the undefined address. The
//! elements are defined in "[The Fixed Array Index][fixed]" and "[The Extensible Array
//! Index][extensible]" of the format specification, version 4.0.
//!
//! [fixed]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_fixedarr
//! [extensible]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_extarr

use alloc::format;
use alloc::vec::Vec;
use core::num::NonZeroU8;

use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
#[cfg(test)]
use crate::address::StoredAddressExt;
use crate::bytes;
use crate::bytes::UnexpectedEof;
use crate::codec;
use crate::codec::DecodeFrame;
use crate::codec::DecodePrefix;
use crate::codec::Encode;
use crate::codec::Parsed;
use crate::codec::Sealed;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::width::OffsetWidth;

/// The address, stored size, and filter mask of one chunk, as an element of a chunk index
/// records them.
///
/// A reader of a Fixed Array or an Extensible Array reports one record per occupied slot, and a
/// writer encodes one per chunk it places.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkRecord {
    /// The address of the chunk in the file.
    pub address: StoredAddress,
    /// The size of the chunk in the file in bytes, after its filters.
    ///
    /// The element of an unfiltered index omits the size, and a reader of one sets the size of a
    /// whole chunk.
    pub stored_size: u64,
    /// The filters skipped for the chunk: bit `i` is set where filter `i` of the pipeline was not
    /// applied.
    pub filter_mask: u32,
}

/// One slot of a Fixed Array or an Extensible Array chunk index.
///
/// An occupied slot stores a [`ChunkRecord`]. An unallocated slot stores the undefined address
/// for the file's offset width, followed by zero bytes for the size and filter mask of a
/// filtered index.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::__private::StoredAddressExt;
/// use hdf5_pure_core::{FormatError, OffsetWidth, StoredAddress};
/// use hdf5_pure_format::__private::{
///     ChunkElement, ChunkElementEncoding, ChunkRecord, DecodeFrame, Encode,
/// };
///
/// let encoding = ChunkElementEncoding::filtered(OffsetWidth::Four, 2)?;
/// let record = ChunkRecord {
///     address: StoredAddress::new(0x1000),
///     stored_size: 512,
///     filter_mask: 1,
/// };
/// let prepared = encoding.prepare(ChunkElement::Occupied(record))?;
/// let mut bytes = vec![0; prepared.encoded_len()];
/// prepared.encode_into(&mut bytes)?;
///
/// let decoded = ChunkElement::decode_frame(&bytes, encoding.decode_context(4_096))?;
/// assert_eq!(decoded, ChunkElement::Occupied(record));
/// # Ok::<(), FormatError>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkElement {
    /// An allocated slot storing a chunk's record.
    Occupied(ChunkRecord),
    /// An empty slot storing the undefined address.
    Unallocated,
}

impl ChunkElement {
    /// Converts an optional [`ChunkRecord`] into a [`ChunkElement`].
    pub const fn from_record(record: Option<ChunkRecord>) -> Self {
        match record {
            Some(record) => Self::Occupied(record),
            None => Self::Unallocated,
        }
    }

    /// Returns the [`ChunkRecord`] of an occupied slot, or `None` if unallocated.
    pub const fn record(self) -> Option<ChunkRecord> {
        match self {
            Self::Occupied(record) => Some(record),
            Self::Unallocated => None,
        }
    }
}

impl DecodePrefix<'_> for ChunkElement {
    type Context = ChunkElementContext;
    type Error = FormatError;

    /// Decodes one element at the start of `input` under `context` and returns it with the
    /// element's byte width.
    ///
    /// Reads the full element stride even when the address is undefined, ignoring any remaining
    /// fields of an unallocated filtered slot.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the element width.
    fn decode_prefix(input: &[u8], context: Self::Context) -> Result<Parsed<Self>, Self::Error> {
        let encoding = context.encoding;
        let element = bytes::ByteCursor::new(input).take(encoding.element_size())?;
        let mut cursor = bytes::ByteCursor::new(element);
        let DecodedStoredAddress::Defined(address) = cursor.decoded_address(encoding.offsets)?
        else {
            return Ok(Parsed::from_prefix(Self::Unallocated, element));
        };
        let record = match encoding.client {
            ArrayClient::Chunks => ChunkRecord {
                address,
                stored_size: context.chunk_byte_size,
                filter_mask: 0,
            },
            ArrayClient::FilteredChunks { chunk_size_len } => ChunkRecord {
                address,
                stored_size: cursor.uint(usize::from(chunk_size_len))?,
                filter_mask: cursor.u32()?,
            },
        };
        Ok(Parsed::from_prefix(Self::Occupied(record), element))
    }
}

impl DecodeFrame<'_> for ChunkElement {
    type Context = ChunkElementContext;
    type Error = FormatError;

    /// Decodes one element from an exact-length `frame` under `context`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `frame` is shorter than the element width, or
    /// [`FormatError::TrailingMetadataBytes`] if bytes follow the element.
    fn decode_frame(frame: &[u8], context: Self::Context) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, context)?)
    }
}

impl Sealed for ChunkElement {}

/// The decoding context for [`ChunkElement`]: its element encoding and unfiltered chunk byte
/// size.
///
/// An unfiltered index omits chunk sizes on disk, so the decoder populates
/// [`ChunkRecord::stored_size`] from `chunk_byte_size`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkElementContext {
    encoding: ChunkElementEncoding,
    chunk_byte_size: u64,
}

impl ChunkElementContext {
    /// Creates a decoding context from `encoding` and the unfiltered `chunk_byte_size`.
    pub const fn new(encoding: ChunkElementEncoding, chunk_byte_size: u64) -> Self {
        Self {
            encoding,
            chunk_byte_size,
        }
    }

    /// Returns the element encoding.
    pub const fn encoding(self) -> ChunkElementEncoding {
        self.encoding
    }

    /// Returns the unfiltered chunk size in bytes used for unfiltered elements.
    pub const fn chunk_byte_size(self) -> u64 {
        self.chunk_byte_size
    }
}

/// The encoding of one element of a Fixed Array or an Extensible Array chunk index.
///
/// The two arrays encode an element the same way, and the specification defines the same client
/// IDs for both.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkElementEncoding {
    offsets: OffsetWidth,
    client: ArrayClient,
    stride: NonZeroU8,
}

impl ChunkElementEncoding {
    /// Returns the encoding of an unfiltered chunk element for `offsets`.
    pub const fn unfiltered(offsets: OffsetWidth) -> Self {
        Self {
            offsets,
            client: ArrayClient::Chunks,
            stride: address_stride(offsets),
        }
    }

    /// Returns the encoding of a filtered chunk element for `offsets` and a
    /// `chunk_size_len`-byte chunk size field.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InvalidChunkGeometry`] if `chunk_size_len` is not in `1..=8`.
    pub fn filtered(offsets: OffsetWidth, chunk_size_len: u8) -> Result<Self, FormatError> {
        if !(1..=MAX_CHUNK_SIZE_LEN).contains(&chunk_size_len) {
            return Err(FormatError::InvalidChunkGeometry(
                "filtered chunk size field width must be in 1..=8 bytes",
            ));
        }
        Ok(Self {
            offsets,
            client: ArrayClient::FilteredChunks { chunk_size_len },
            stride: address_stride(offsets).saturating_add(chunk_size_len + FILTER_MASK_LEN),
        })
    }

    /// Derives the element encoding for chunks of `chunk_bytes` unfiltered bytes at `offsets`.
    ///
    /// For filtered chunks, selects one byte more than the fewest bytes needed for `chunk_bytes`,
    /// capped at 8 bytes, matching layout message version 4 in "The Fixed Array Index" of the
    /// [format specification, version 4.0][spec]. libhdf5 computes the same width in
    /// `H5D_FARRAY_FILT_COMPUTE_CHUNK_SIZE_LEN` (`H5Dfarray.c`, HDF5 2.2.0).
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_appendixc_fixedarr
    pub fn for_chunks(chunk_bytes: u64, offsets: OffsetWidth, has_filters: bool) -> Self {
        if !has_filters {
            return Self::unfiltered(offsets);
        }
        let chunk_size_len = filtered_chunk_size_len(chunk_bytes);
        Self {
            offsets,
            client: ArrayClient::FilteredChunks { chunk_size_len },
            stride: address_stride(offsets).saturating_add(chunk_size_len + FILTER_MASK_LEN),
        }
    }

    /// Returns the address width in bytes.
    pub const fn offsets(self) -> OffsetWidth {
        self.offsets
    }

    /// Returns the encoded element width in bytes.
    pub const fn stride(self) -> NonZeroU8 {
        self.stride
    }

    /// Returns the encoded element width in bytes as a `usize`.
    pub const fn element_size(self) -> usize {
        self.stride.get() as usize
    }

    /// Returns the chunk size field width in bytes, or `0` for an unfiltered index.
    pub const fn chunk_size_len(self) -> u8 {
        match self.client {
            ArrayClient::Chunks => 0,
            ArrayClient::FilteredChunks { chunk_size_len } => chunk_size_len,
        }
    }

    /// Returns the array client ID: `0` for unfiltered chunks and `1` for filtered chunks.
    pub const fn client_id(self) -> u8 {
        self.client.id()
    }

    /// Returns `true` if elements store chunk size and filter mask fields.
    pub const fn is_filtered(self) -> bool {
        matches!(self.client, ArrayClient::FilteredChunks { .. })
    }

    /// Returns whether the chunk size field of an element is wide enough for `stored_size`.
    ///
    /// An unfiltered index has no size field, and only a stored size of 0 fits it.
    pub fn holds_stored_size(self, stored_size: u64) -> bool {
        low_bytes(
            &stored_size.to_le_bytes(),
            usize::from(self.chunk_size_len()),
        )
        .is_some()
    }

    /// Creates a [`ChunkElementContext`] pairing this encoding with `chunk_byte_size`.
    pub const fn decode_context(self, chunk_byte_size: u64) -> ChunkElementContext {
        ChunkElementContext::new(self, chunk_byte_size)
    }

    /// Checks `element` against this encoding and prepares its wire bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if an occupied address exceeds [`Self::offsets`],
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals the undefined address marker, or
    /// [`FormatError::LengthTooLarge`] if the encoding is filtered and the chunk's stored size
    /// exceeds [`Self::chunk_size_len`].
    pub fn prepare(self, element: ChunkElement) -> Result<PreparedChunkElement, FormatError> {
        PreparedChunkElement::new(self, element)
    }

    /// Checks that `record` fits the address and chunk size widths of this encoding.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `record.address` exceeds [`Self::offsets`],
    /// [`FormatError::DefinedAddressIsUndefined`] if it equals the undefined address marker, or
    /// [`FormatError::LengthTooLarge`] if the encoding is filtered and `record.stored_size`
    /// exceeds [`Self::chunk_size_len`].
    pub fn require_record_fits(self, record: &ChunkRecord) -> Result<(), FormatError> {
        DecodedStoredAddress::Defined(record.address).to_stored(self.offsets)?;
        if let ArrayClient::FilteredChunks { chunk_size_len } = self.client {
            low_bytes(
                &record.stored_size.to_le_bytes(),
                usize::from(chunk_size_len),
            )
            .ok_or(FormatError::LengthTooLarge {
                length: record.stored_size,
                length_size: chunk_size_len,
            })?;
        }
        Ok(())
    }

    /// Returns an iterator over every slot in `bytes`, numbered from `first_slot`.
    ///
    /// If `bytes.len()` is not a multiple of [`Self::element_size`], the iterator yields
    /// [`FormatError::TrailingMetadataBytes`] and stops.
    pub fn elements<'a>(
        self,
        bytes: &'a [u8],
        first_slot: u64,
        chunk_byte_size: u64,
    ) -> ChunkElementSequence<'a> {
        ChunkElementSequence {
            remaining: bytes,
            frame_len: bytes.len(),
            context: self.decode_context(chunk_byte_size),
            next_slot: first_slot,
        }
    }

    /// Returns an iterator over the occupied slots in `bytes`, numbered from `first_slot`.
    ///
    /// Skips [`ChunkElement::Unallocated`] slots and forwards any [`FormatError`] from
    /// [`Self::elements`].
    pub fn records<'a>(
        self,
        bytes: &'a [u8],
        first_slot: u64,
        chunk_byte_size: u64,
    ) -> impl Iterator<Item = Result<(u64, ChunkRecord), FormatError>> + 'a {
        self.elements(bytes, first_slot, chunk_byte_size)
            .filter_map(|item| match item {
                Ok((slot, ChunkElement::Occupied(record))) => Some(Ok((slot, record))),
                Ok((_, ChunkElement::Unallocated)) => None,
                Err(error) => Some(Err(error)),
            })
    }

    pub(crate) fn from_header(
        offsets: OffsetWidth,
        client_id: u8,
        entry_size: u8,
    ) -> Result<Self, InvalidElementEncoding> {
        Ok(match client_id {
            CLIENT_CHUNKS => Self::unfiltered(offsets),
            CLIENT_FILTERED_CHUNKS => Self {
                offsets,
                client: ArrayClient::FilteredChunks {
                    chunk_size_len: entry_size
                        .checked_sub(offsets.get() + FILTER_MASK_LEN)
                        .filter(|&len| len <= MAX_CHUNK_SIZE_LEN)
                        .ok_or(InvalidElementEncoding::EntrySize)?,
                },
                stride: NonZeroU8::new(entry_size).ok_or(InvalidElementEncoding::EntrySize)?,
            },
            id => return Err(InvalidElementEncoding::Client(id)),
        })
    }

    pub(crate) const fn client(self) -> ArrayClient {
        self.client
    }

    pub(crate) fn write_checked_element(self, output: &mut [u8], element: ChunkElement) {
        let Self {
            offsets,
            client,
            stride: _,
        } = self;
        let record = element.record();
        let (address, fields) = output.split_at_mut(usize::from(offsets.get()));
        let stored =
            record.map_or_else(|| StoredAddress::undefined(offsets), |chunk| chunk.address);
        address.copy_from_slice(&stored.get().to_le_bytes()[..address.len()]);
        if let ArrayClient::FilteredChunks { chunk_size_len } = client {
            let (size, mask) = fields.split_at_mut(usize::from(chunk_size_len));
            size.copy_from_slice(
                &record.map_or(0, |chunk| chunk.stored_size).to_le_bytes()[..size.len()],
            );
            mask.copy_from_slice(&record.map_or(0, |chunk| chunk.filter_mask).to_le_bytes());
        }
    }
}

/// A checked [`ChunkElement`] serialized in a fixed-size inline buffer for [`Encode`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedChunkElement {
    bytes: [u8; MAX_ELEMENT_LEN],
    length: NonZeroU8,
}

impl PreparedChunkElement {
    /// Checks `element` against `encoding` and serializes its wire bytes.
    ///
    /// An unallocated slot encodes the undefined address, followed by zero bytes for the size and
    /// filter mask of a filtered index.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if an occupied address exceeds
    /// `encoding.offsets()`, [`FormatError::DefinedAddressIsUndefined`] if it equals the
    /// undefined address marker, or [`FormatError::LengthTooLarge`] if `encoding` is filtered
    /// and the chunk's stored size exceeds `encoding.chunk_size_len()`.
    pub fn new(encoding: ChunkElementEncoding, element: ChunkElement) -> Result<Self, FormatError> {
        if let ChunkElement::Occupied(record) = &element {
            encoding.require_record_fits(record)?;
        }
        let mut prepared = Self {
            bytes: [0; MAX_ELEMENT_LEN],
            length: encoding.stride,
        };
        encoding.write_checked_element(
            &mut prepared.bytes[..usize::from(encoding.stride.get())],
            element,
        );
        Ok(prepared)
    }

    /// Returns the encoded element bytes.
    pub fn as_bytes(&self) -> &[u8] {
        let Self { bytes, length } = self;
        &bytes[..usize::from(length.get())]
    }
}

impl Encode for PreparedChunkElement {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        usize::from(self.length.get())
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let bytes = self.as_bytes();
        let available = output.len();
        let target = output
            .get_mut(..bytes.len())
            .ok_or_else(|| UnexpectedEof::new(bytes.len(), available))?;
        target.copy_from_slice(bytes);
        Ok(bytes.len())
    }
}

impl Sealed for PreparedChunkElement {}

/// An iterator that decodes consecutive [`ChunkElement`] slots from a byte slice.
///
/// Created by [`ChunkElementEncoding::elements`]. Each item pairs a logical slot index with its
/// decoded [`ChunkElement`]. If the slice length is not a multiple of the element stride, the
/// iterator yields [`FormatError::TrailingMetadataBytes`] and stops.
#[derive(Clone, Copy, Debug)]
pub struct ChunkElementSequence<'a> {
    remaining: &'a [u8],
    frame_len: usize,
    context: ChunkElementContext,
    next_slot: u64,
}

impl Iterator for ChunkElementSequence<'_> {
    type Item = Result<(u64, ChunkElement), FormatError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }
        let stride = self.context.encoding.element_size();
        if !self.remaining.len().is_multiple_of(stride) {
            let consumed = self.frame_len - self.remaining.len() % stride;
            self.remaining = &[];
            return Some(Err(FormatError::TrailingMetadataBytes {
                consumed,
                frame_len: self.frame_len,
            }));
        }
        let parsed = match ChunkElement::decode_prefix(self.remaining, self.context) {
            Ok(parsed) => parsed,
            Err(error) => {
                self.remaining = &[];
                return Some(Err(error));
            }
        };
        let (element, consumed) = parsed.into_parts();
        self.remaining = self.remaining.get(consumed..).unwrap_or_default();
        let slot = self.next_slot;
        self.next_slot = self.next_slot.wrapping_add(1);
        Some(Ok((slot, element)))
    }
}

/// The slots of a chunk index, and the chunk at each occupied one.
///
/// A Fixed Array or an Extensible Array stores its elements by position, and the caller numbers
/// the positions over the chunk grid of the dataset's maximum shape. A dataset that can grow
/// leaves slots between its chunks unoccupied, and a Fixed Array spans slots it has no chunk for.
///
/// The slots borrow the chunks. A table of scattered slots is built only where the chunks do
/// not fill slots `0..n` in order.
pub struct IndexSlots<'a> {
    chunks: &'a [ChunkRecord],
    /// The `(slot, index into chunks)` pairs, ascending by slot, or empty where chunk `i`
    /// occupies slot `i`.
    scattered: Vec<(usize, usize)>,
    len: usize,
}

impl<'a> IndexSlots<'a> {
    /// Creates the slots of an index that spans `len` slots, with `chunks[i]` at slot
    /// `slot_of[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::Internal`] if `slot_of` and `chunks` differ in length, a slot is
    /// past `len`, or two chunks share a slot, and [`FormatError::ValueTooLargeForPlatform`] if
    /// `len` or a slot does not fit a `usize`.
    pub fn new(chunks: &'a [ChunkRecord], slot_of: &[u64], len: u64) -> Result<Self, FormatError> {
        if chunks.len() != slot_of.len() {
            return Err(FormatError::Internal(format!(
                "{} chunks were given {} index slots",
                chunks.len(),
                slot_of.len()
            )));
        }
        let len = len.to_usize()?;
        // Chunks already in slot order need no table.
        if len == chunks.len() && slot_of.iter().enumerate().all(|(i, &s)| s == i as u64) {
            return Ok(Self {
                chunks,
                scattered: Vec::new(),
                len,
            });
        }
        let mut scattered = Vec::with_capacity(chunks.len());
        for (i, &slot) in slot_of.iter().enumerate() {
            scattered.push((slot.to_usize()?, i));
        }
        scattered.sort_unstable();
        if let Some(&(slot, _)) = scattered.last().filter(|&&(slot, _)| slot >= len) {
            return Err(FormatError::Internal(format!(
                "a chunk occupies slot {slot} of an index spanning {len} slots"
            )));
        }
        if let Some(pair) = scattered.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(FormatError::Internal(format!(
                "two chunks occupy slot {} of the index",
                pair[0].0
            )));
        }
        Ok(Self {
            chunks,
            scattered,
            len,
        })
    }

    /// Creates the slots of an index whose chunks occupy slots `0..chunks.len()` in order.
    pub fn dense(chunks: &'a [ChunkRecord]) -> Self {
        Self {
            len: chunks.len(),
            chunks,
            scattered: Vec::new(),
        }
    }

    /// Returns the number of slots the index spans, occupied or not.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Returns occupied records in the caller's original chunk order.
    ///
    /// The order may differ from logical slot order for scattered chunks.
    pub(crate) fn records(&self) -> impl Iterator<Item = &ChunkRecord> {
        self.chunks.iter()
    }

    /// Returns the first occupied slot at or after `start`.
    ///
    /// Uses the ordered slot table for scattered chunks. A start beyond [`usize::MAX`] is past
    /// every slot in this materialized index.
    pub(crate) fn next_occupied(&self, start: u64) -> Option<u64> {
        let start = usize::try_from(start).ok()?;
        if self.scattered.is_empty() {
            return (start < self.chunks.len()).then_some(start.to_u64());
        }
        let from = self.scattered.partition_point(|&(slot, _)| slot < start);
        self.scattered.get(from).map(|&(slot, _)| slot.to_u64())
    }

    /// Returns the chunk at `slot`, or `None` where no chunk occupies it.
    pub(crate) fn at(&self, slot: usize) -> Option<&ChunkRecord> {
        if self.scattered.is_empty() {
            return self.chunks.get(slot);
        }
        self.scattered
            .binary_search_by_key(&slot, |&(s, _)| s)
            .ok()
            .map(|i| &self.chunks[self.scattered[i].1])
    }
}

/// The client of a Fixed Array or an Extensible Array, the "Client ID" field of its header and of
/// its blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ArrayClient {
    /// Client 0, unfiltered chunks.
    Chunks,
    /// Client 1, filtered chunks.
    FilteredChunks {
        /// The width in bytes of an element's "Chunk Size" field.
        chunk_size_len: u8,
    },
}

impl ArrayClient {
    pub(crate) const fn id(self) -> u8 {
        match self {
            Self::Chunks => CLIENT_CHUNKS,
            Self::FilteredChunks { .. } => CLIENT_FILTERED_CHUNKS,
        }
    }
}

/// The field of an array header that [`ChunkElementEncoding::from_header`] rejects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InvalidElementEncoding {
    /// A reserved client ID, 2 or more.
    Client(u8),
    /// A filtered entry size shorter than an address and a filter mask, or with a chunk size wider
    /// than 8 bytes.
    EntrySize,
}

pub(crate) fn page_initialized(bitmap: &[u8], page: u64) -> bool {
    usize::try_from(page / 8)
        .ok()
        .and_then(|byte| bitmap.get(byte))
        .is_some_and(|&byte| byte & page_bit_mask(page) != 0)
}

// Page 0 is the most significant bit of the first byte, as `H5VM_bit_get` reads it
// (`H5VMprivate.h`, HDF5 2.2.0).
pub(crate) const fn page_bit_mask(page: u64) -> u8 {
    FIRST_PAGE_BIT >> (page % 8)
}

// `H5D_FARRAY_FILT_COMPUTE_CHUNK_SIZE_LEN` (`H5Dfarray.c`, HDF5 2.2.0) chooses one byte more than
// the fewest bytes holding `chunk_bytes`, capped at 8 bytes.
fn filtered_chunk_size_len(chunk_bytes: u64) -> u8 {
    let log2_val = if chunk_bytes <= 1 {
        0
    } else {
        63 - chunk_bytes.leading_zeros()
    };
    let len = (1 + (log2_val + 8) / 8).min(u32::from(MAX_CHUNK_SIZE_LEN));
    u8::try_from(len).unwrap_or(MAX_CHUNK_SIZE_LEN)
}

fn low_bytes(bytes: &[u8; 8], field_bytes: usize) -> Option<&[u8]> {
    let (low, high) = bytes.split_at_checked(field_bytes)?;
    high.iter().all(|&byte| byte == 0).then_some(low)
}

const fn address_stride(offsets: OffsetWidth) -> NonZeroU8 {
    match offsets {
        OffsetWidth::Two => const { NonZeroU8::new(OffsetWidth::Two.get()).unwrap() },
        OffsetWidth::Four => const { NonZeroU8::new(OffsetWidth::Four.get()).unwrap() },
        OffsetWidth::Eight => const { NonZeroU8::new(OffsetWidth::Eight.get()).unwrap() },
    }
}

// "The Fixed Array Index", format specification version 4.0, defines the address, variable
// size, and mask of a filtered entry for layout version 4.
const MAX_ELEMENT_LEN: usize =
    OffsetWidth::Eight.get() as usize + MAX_CHUNK_SIZE_LEN as usize + FILTER_MASK_LEN as usize;

const FIRST_PAGE_BIT: u8 = 0x80;

// The client IDs and the element fields are defined in "The Fixed Array Index" and "The Extensible
// Array Index" of the format specification, version 4.0.
const CLIENT_CHUNKS: u8 = 0;
const CLIENT_FILTERED_CHUNKS: u8 = 1;
const FILTER_MASK_LEN: u8 = 4;
const MAX_CHUNK_SIZE_LEN: u8 = 8;

/// Chunk sizes before filtering that select four different chunk size field widths, for the
/// length tests of both arrays.
///
/// `extensible_array_len_matches_what_it_builds` asserts that the four widths differ.
#[cfg(test)]
pub(crate) const CHUNK_BYTES: [u64; 4] = [8, 300, 100_000, 1 << 32];

/// Returns `n` records 8 bytes apart from address 0x100, of `chunk_bytes` each or, where
/// `has_filters` is set, of stored sizes and filter masks that vary.
#[cfg(test)]
pub(crate) fn chunks(chunk_bytes: u64, n: u64, has_filters: bool) -> Vec<ChunkRecord> {
    (0..n)
        .map(|i| ChunkRecord {
            address: StoredAddress::new(0x100 + i * 8),
            stored_size: if has_filters {
                chunk_bytes - i % 7
            } else {
                chunk_bytes
            },
            filter_mask: if has_filters {
                u32::from(i % 3 == 0)
            } else {
                0
            },
        })
        .collect()
}

/// Pairs each record with its index in `chunks` as its slot.
#[cfg(test)]
pub(crate) fn slotted(chunks: Vec<ChunkRecord>) -> Vec<(u64, ChunkRecord)> {
    (0..).zip(chunks).collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn record(address: u64) -> ChunkRecord {
        ChunkRecord {
            address: StoredAddress::new(address),
            stored_size: 8,
            filter_mask: 0,
        }
    }

    #[test]
    fn scattered_slots_hold_their_chunks() {
        let chunks = [record(0x100), record(0x200)];
        let slots = IndexSlots::new(&chunks, &[3, 1], 4).unwrap();
        assert_eq!(slots.len(), 4);
        assert_eq!(
            (0..4).map(|slot| slots.at(slot)).collect::<Vec<_>>(),
            vec![None, Some(&chunks[1]), None, Some(&chunks[0])]
        );
    }

    #[rstest]
    #[case::dense_start(&[0, 1], 2, 0, Some(0))]
    #[case::dense_next(&[0, 1], 2, 1, Some(1))]
    #[case::dense_end(&[0, 1], 2, 2, None)]
    #[case::scattered_start(&[7, 2], 10, 0, Some(2))]
    #[case::scattered_gap(&[7, 2], 10, 3, Some(7))]
    #[case::scattered_end(&[7, 2], 10, 8, None)]
    #[case::past_local_span(&[7, 2], 10, 1_u64 << 32, None)]
    fn next_occupied_slot_uses_the_ordered_slot_index(
        #[case] slot_of: &[u64],
        #[case] len: u64,
        #[case] start: u64,
        #[case] expected: Option<u64>,
    ) {
        let chunks = [record(0x100), record(0x200)];
        let slots = IndexSlots::new(&chunks, slot_of, len).unwrap();
        assert_eq!(slots.next_occupied(start), expected);
    }

    #[test]
    fn an_empty_index_has_no_next_occupied_slot() {
        let slots = IndexSlots::new(&[], &[], 10).unwrap();
        assert_eq!(slots.next_occupied(0), None);
    }

    #[rstest]
    #[case::a_slot_short(&[0], 2, "2 chunks were given 1 index slots")]
    #[case::a_slot_past_the_span(&[0, 2], 2, "a chunk occupies slot 2 of an index spanning 2 slots")]
    #[case::a_shared_slot(&[1, 1], 2, "two chunks occupy slot 1 of the index")]
    fn slots_that_misplace_a_chunk_are_an_internal_error(
        #[case] slot_of: &[u64],
        #[case] len: u64,
        #[case] expected: &str,
    ) {
        let chunks = [record(0x100), record(0x200)];
        let err = IndexSlots::new(&chunks, slot_of, len).err().unwrap();
        let FormatError::Internal(detail) = &err else {
            panic!("expected Internal, got {err:?}");
        };
        assert_eq!(detail, expected);
    }
}
