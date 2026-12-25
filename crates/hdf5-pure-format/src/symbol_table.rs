//! The symbol table message and the symbol table node, the structures of a group that stores its
//! links in a symbol table.
//!
//! The message in the group's object header holds the addresses of a version 1 B-tree and of a
//! local heap. The leaves of the B-tree point to symbol table nodes, and each entry of a node
//! holds the offset of a link name in the heap and the address of the object the link points to.
//!
//! [`SymbolTableNodeLocator`] parses a node's prefix from the region of the file the caller reads,
//! and the [`SymbolTableEntriesRef`] it returns parses the entries in use from a second region.

use alloc::format;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::num::NonZeroU16;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;

use crate::address::BaseAddress;
use crate::address::BaseAddressExt as _;
use crate::address::RelativeAddress;
use crate::bytes;
use crate::bytes::UnexpectedEof;
use crate::codec::{self, DecodeFrame, DecodePrefix, Encode, Parsed, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::width::{FormatWidths, OffsetWidth};

/// A symbol table message (type 0x0011), which locates the B-tree and the local heap of a group
/// that stores its links in a symbol table.
///
/// The message is defined in "The Symbol Table Message" of the [format specification, version
/// 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_stmgroup
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolTableMessage {
    /// The address of the group's version 1 B-tree, of node type 0.
    pub btree_address: RelativeAddress,
    /// The address of the local heap that holds the group's link names.
    pub local_heap_address: RelativeAddress,
}

impl SymbolTableMessage {
    /// Writes both addresses as little-endian integers and returns the number of bytes written.
    ///
    /// Each address occupies `offset_width` bytes. Preserves stored address bits, including
    /// zero and the selected width's all-ones undefined address. Any output suffix remains
    /// unchanged, and an error leaves the entire output unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if either address exceeds the largest unsigned
    /// integer representable in `offset_width` bytes, checking the B-tree address first.
    /// Returns [`FormatError::UnexpectedEof`] if `output` is shorter than two addresses.
    /// Address errors take precedence over destination capacity errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::RelativeAddress;
    /// use hdf5_pure_format::__private::SymbolTableMessage;
    /// use hdf5_pure_format::{FormatError, OffsetWidth};
    ///
    /// let message = SymbolTableMessage {
    ///     btree_address: RelativeAddress::new(0x1234),
    ///     local_heap_address: RelativeAddress::undefined(OffsetWidth::Two),
    /// };
    /// let mut output = [0xaa; 6];
    /// assert_eq!(message.write_into(&mut output, OffsetWidth::Two)?, 4);
    /// assert_eq!(output, [0x34, 0x12, 0xff, 0xff, 0xaa, 0xaa]);
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn write_into(
        &self,
        output: &mut [u8],
        offset_width: OffsetWidth,
    ) -> Result<usize, FormatError> {
        Ok(SymbolTableEncoder::new(self, offset_width)?.encode_into(output)?)
    }

    /// Reads the B-tree and local heap addresses in wire order.
    ///
    /// # Errors
    ///
    /// Returns [`bytes::UnexpectedEof`] if an address is incomplete, relative to `record`.
    #[inline]
    fn read_fields(record: &[u8], offsets: OffsetWidth) -> Result<Self, UnexpectedEof> {
        let mut cursor = bytes::ByteCursor::new(record);
        Ok(match offsets {
            OffsetWidth::Two => Self {
                btree_address: RelativeAddress::new(u64::from(u16::from_le_bytes(
                    *cursor.take_array()?,
                ))),
                local_heap_address: RelativeAddress::new(u64::from(u16::from_le_bytes(
                    *cursor.take_array()?,
                ))),
            },
            OffsetWidth::Four => Self {
                btree_address: RelativeAddress::new(u64::from(u32::from_le_bytes(
                    *cursor.take_array()?,
                ))),
                local_heap_address: RelativeAddress::new(u64::from(u32::from_le_bytes(
                    *cursor.take_array()?,
                ))),
            },
            OffsetWidth::Eight => Self {
                btree_address: RelativeAddress::new(u64::from_le_bytes(*cursor.take_array()?)),
                local_heap_address: RelativeAddress::new(u64::from_le_bytes(*cursor.take_array()?)),
            },
        })
    }
}

impl DecodePrefix<'_> for SymbolTableMessage {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes the B-tree and local heap addresses at the start of `input`.
    ///
    /// Reads two little-endian addresses of `offsets` bytes each, returns the decoded message
    /// with a consumed count of twice `offsets`, and ignores trailing bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than two addresses.
    fn decode_prefix(input: &[u8], offsets: OffsetWidth) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = bytes::ByteCursor::new(input);
        let value = match offsets {
            OffsetWidth::Two => Self::read_fields(cursor.take_array::<4>()?, offsets)?,
            OffsetWidth::Four => Self::read_fields(cursor.take_array::<8>()?, offsets)?,
            OffsetWidth::Eight => Self::read_fields(cursor.take_array::<16>()?, offsets)?,
        };
        Ok(Parsed::from_cursor(value, &cursor))
    }
}

impl DecodeFrame<'_> for SymbolTableMessage {
    type Context = OffsetWidth;
    type Error = FormatError;

    /// Decodes a symbol table message that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the two addresses in `frame`.
    fn decode_frame(frame: &[u8], offsets: OffsetWidth) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, offsets)?)
    }
}

impl Sealed for SymbolTableMessage {}

/// An encoder for a borrowed [`SymbolTableMessage`] whose stored addresses fit the selected width.
///
/// The encoder reads the checked addresses through an immutable borrow.
/// A caller can encode the borrowed message repeatedly.
struct SymbolTableEncoder<'a> {
    message: &'a SymbolTableMessage,
    offsets: OffsetWidth,
}

impl<'a> SymbolTableEncoder<'a> {
    /// Borrows a message after checking both addresses against `offsets`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if either address exceeds the width, checking the
    /// B-tree address first.
    fn new(message: &'a SymbolTableMessage, offsets: OffsetWidth) -> Result<Self, FormatError> {
        let SymbolTableMessage {
            btree_address,
            local_heap_address,
        } = message;
        let undefined = RelativeAddress::undefined(offsets);
        for address in [*btree_address, *local_heap_address] {
            if address > undefined {
                return Err(FormatError::AddressTooLarge {
                    address: address.get(),
                    offset_size: offsets.get(),
                });
            }
        }
        Ok(Self { message, offsets })
    }
}

impl Encode for SymbolTableEncoder<'_> {
    type Error = UnexpectedEof;

    /// Returns twice the retained address width.
    #[inline]
    fn encoded_len(&self) -> usize {
        2 * usize::from(self.offsets.get())
    }

    /// Acquires both address destinations before writing at the checked width.
    ///
    /// Writes little-endian addresses, preserves the output suffix, and returns the bytes written.
    ///
    /// # Errors
    ///
    /// Returns [`bytes::UnexpectedEof`] if `output` is shorter than two addresses, leaving
    /// the entire output unchanged.
    #[inline]
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let Self { message, offsets } = *self;
        let SymbolTableMessage {
            btree_address,
            local_heap_address,
        } = *message;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "both addresses fit the width retained by the encoder"
        )]
        match offsets {
            OffsetWidth::Two => {
                let record = bytes::ByteCursorMut::new(output).take_array::<4>()?;
                let mut cursor = bytes::ByteCursorMut::new(record);
                let btree_bytes = cursor.take_array::<2>()?;
                let heap_bytes = cursor.take_array::<2>()?;
                *btree_bytes = (btree_address.get() as u16).to_le_bytes();
                *heap_bytes = (local_heap_address.get() as u16).to_le_bytes();
            }
            OffsetWidth::Four => {
                let record = bytes::ByteCursorMut::new(output).take_array::<8>()?;
                let mut cursor = bytes::ByteCursorMut::new(record);
                let btree_bytes = cursor.take_array::<4>()?;
                let heap_bytes = cursor.take_array::<4>()?;
                *btree_bytes = (btree_address.get() as u32).to_le_bytes();
                *heap_bytes = (local_heap_address.get() as u32).to_le_bytes();
            }
            OffsetWidth::Eight => {
                let record = bytes::ByteCursorMut::new(output).take_array::<16>()?;
                let mut cursor = bytes::ByteCursorMut::new(record);
                let btree_bytes = cursor.take_array::<8>()?;
                let heap_bytes = cursor.take_array::<8>()?;
                *btree_bytes = btree_address.get().to_le_bytes();
                *heap_bytes = local_heap_address.get().to_le_bytes();
            }
        }
        Ok(self.encoded_len())
    }
}

impl Sealed for SymbolTableEncoder<'_> {}

/// The address of a symbol table node, from a leaf of a group's version 1 B-tree.
///
/// A caller reads the bytes of [`parse_range`](Self::parse_range), the node's prefix, and passes
/// them to [`parse`](Self::parse), which returns the [`SymbolTableEntriesRef`] of the entries in
/// use. The node is defined in "Group Symbol Table Nodes" of the [format specification, version
/// 4.0][spec].
///
/// # Examples
///
/// ```
/// # use core::num::NonZeroU16;
/// # use hdf5_pure_core::__private::{BaseAddressExt, FileRange, FileRegion};
/// # use hdf5_pure_core::PhysicalAddress;
/// # use hdf5_pure_core::{BaseAddress, RelativeAddress};
/// # use hdf5_pure_format::__private::{FormatWidths, SymbolTableNodeLocator};
/// # use hdf5_pure_format::FormatError;
/// # use test_util::symbol_table::{self, Entry};
/// # use test_util::widths::Widths;
/// # let bytes = symbol_table::node(&[Entry::new(0, 0x800), Entry::new(6, 0x900)], Widths::EIGHT);
/// # let range = FileRange::new(PhysicalAddress::new(512 + 0x400), bytes.len() as u64)?;
/// # let file = FileRegion::new(range, &bytes)?;
/// let widths = FormatWidths::from_sizes(8, 8)?;
/// let k = NonZeroU16::new(4);
/// let locator =
///     SymbolTableNodeLocator::new(widths, BaseAddress::new(512), RelativeAddress::new(0x400), k);
/// let entries = locator.parse(file.subregion(locator.parse_range()?)?)?;
/// let node = entries.parse(file.subregion(entries.parse_range())?)?;
///
/// let offsets: Vec<u64> = node.entries.iter().map(|entry| entry.link_name_offset).collect();
/// assert_eq!(offsets, [0, 6]);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltable
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolTableNodeLocator {
    widths: FormatWidths,
    base: BaseAddress,
    address: RelativeAddress,
    group_leaf_node_k: Option<NonZeroU16>,
}

impl SymbolTableNodeLocator {
    /// Creates the locator of the node at the base-relative `address`.
    ///
    /// `group_leaf_node_k` is the "Group Leaf Node K" a version 0 or 1 superblock stores.
    /// [`parse`](Self::parse) checks the node's symbol count against twice its value, and skips
    /// the check where it is `None`.
    pub const fn new(
        widths: FormatWidths,
        base: BaseAddress,
        address: RelativeAddress,
        group_leaf_node_k: Option<NonZeroU16>,
    ) -> Self {
        Self {
            widths,
            base,
            address,
            group_leaf_node_k,
        }
    }

    /// Parses the node prefix in `region` and returns the reference to the entries in use.
    ///
    /// The parser ignores the reserved byte.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain
    /// [`parse_range`](Self::parse_range), [`FormatError::InvalidSymbolTableNodeSignature`] if the
    /// bytes do not start with `SNOD`, [`FormatError::InvalidSymbolTableNodeVersion`] if the
    /// version is not 1, and [`FormatError::InvalidSymbolTableNodeSymbolCount`] if the node stores
    /// more than twice `group_leaf_node_k` symbols. Returns [`FormatError::OffsetOverflow`] if the
    /// base address plus the node's address, or the end of the prefix or of the entries in use, is
    /// past [`u64::MAX`].
    pub fn parse(&self, region: FileRegion<'_>) -> Result<SymbolTableEntriesRef, FormatError> {
        let Self {
            widths,
            base: _,
            address: _,
            group_leaf_node_k,
        } = *self;
        let range = self.parse_range()?;
        let prefix = SymbolTableNodePrefix::decode_frame(
            region.subregion(range)?.bytes(),
            group_leaf_node_k,
        )?;
        Ok(SymbolTableEntriesRef {
            range: FileRange::new(
                range.end(),
                u64::from(prefix.symbol_count()) * entry_len(widths),
            )?,
            widths,
            prefix,
        })
    }

    /// Returns the range a caller reads for [`parse`](Self::parse), the node's prefix: the
    /// signature, the version, a reserved byte, and the number of symbols.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the base address plus the node's address, or the
    /// end of the prefix, is past [`u64::MAX`].
    pub fn parse_range(&self) -> Result<FileRange, FormatError> {
        let Self {
            widths: _,
            base,
            address,
            group_leaf_node_k: _,
        } = *self;
        FileRange::new(base.resolve(address)?, NODE_PREFIX_LEN)
    }
}

/// The range of the entries a symbol table node holds in use, from
/// [`SymbolTableNodeLocator::parse`].
///
/// Every node has room for twice the superblock's "Group Leaf Node K" entries, and the range spans
/// the ones in use, as many as the node's "Number of Symbols" field. A caller reads the bytes of
/// [`parse_range`](Self::parse_range) and passes them to [`parse`](Self::parse).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolTableEntriesRef {
    range: FileRange,
    widths: FormatWidths,
    prefix: SymbolTableNodePrefix,
}

impl SymbolTableEntriesRef {
    /// Parses the entries in use from `region` and returns the node.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain
    /// [`parse_range`](Self::parse_range).
    pub fn parse(&self, region: FileRegion<'_>) -> Result<SymbolTableNode, FormatError> {
        let Self {
            range,
            widths,
            prefix,
        } = *self;
        SymbolTableNode::decode_frame(
            region.subregion(range)?.bytes(),
            SymbolTableNodeContext::new(widths, prefix),
        )
    }

    /// Returns the range a caller reads for [`parse`](Self::parse), the entries in use.
    pub const fn parse_range(&self) -> FileRange {
        self.range
    }
}

/// The decoded 8-byte prefix of a version 1 symbol table node.
///
/// The prefix holds the signature, version, reserved byte, and number of symbols in use, as
/// defined in "Group Symbol Table Nodes" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltable
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolTableNodePrefix {
    symbol_count: u16,
}

impl SymbolTableNodePrefix {
    /// Returns the number of entries in use, from the node's "Number of Symbols" field.
    pub const fn symbol_count(&self) -> u16 {
        self.symbol_count
    }
}

impl DecodePrefix<'_> for SymbolTableNodePrefix {
    type Context = Option<NonZeroU16>;
    type Error = FormatError;

    /// Decodes a version 1 symbol table node prefix at the start of `input`.
    ///
    /// Reads the 8-byte prefix, ignoring the reserved byte, and returns the decoded prefix with a
    /// consumed count of 8 while ignoring trailing bytes. When `group_leaf_node_k` is `Some`,
    /// checks that the symbol count is at most twice its value.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than 8 bytes,
    /// [`FormatError::InvalidSymbolTableNodeSignature`] if the bytes do not start with `SNOD`,
    /// [`FormatError::InvalidSymbolTableNodeVersion`] if the version is not 1, and
    /// [`FormatError::InvalidSymbolTableNodeSymbolCount`] if `group_leaf_node_k` is `Some` and
    /// the node stores more than twice its value.
    fn decode_prefix(
        input: &[u8],
        group_leaf_node_k: Option<NonZeroU16>,
    ) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = bytes::ByteCursor::new(input);
        if cursor.array::<{ NODE_SIGNATURE.len() }>()? != NODE_SIGNATURE {
            return Err(FormatError::InvalidSymbolTableNodeSignature);
        }
        let version = cursor.u8()?;
        if version != NODE_VERSION {
            return Err(FormatError::InvalidSymbolTableNodeVersion(version));
        }
        cursor.u8()?;
        let symbol_count = cursor.u16()?;
        if let Some(capacity) = group_leaf_node_k.map(|k| 2 * u32::from(k.get()))
            && u32::from(symbol_count) > capacity
        {
            return Err(FormatError::InvalidSymbolTableNodeSymbolCount {
                symbols: symbol_count,
                capacity,
            });
        }
        Ok(Parsed::from_cursor(Self { symbol_count }, &cursor))
    }
}

impl DecodeFrame<'_> for SymbolTableNodePrefix {
    type Context = Option<NonZeroU16>;
    type Error = FormatError;

    /// Decodes a version 1 symbol table node prefix that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the 8-byte prefix in `frame`.
    fn decode_frame(
        frame: &[u8],
        group_leaf_node_k: Option<NonZeroU16>,
    ) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, group_leaf_node_k)?)
    }
}

impl Sealed for SymbolTableNodePrefix {}

/// The widths and decoded prefix required to decode the entries of a [`SymbolTableNode`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolTableNodeContext {
    widths: FormatWidths,
    prefix: SymbolTableNodePrefix,
}

impl SymbolTableNodeContext {
    /// Creates a decoding context from the file's `widths` and a decoded node `prefix`.
    pub const fn new(widths: FormatWidths, prefix: SymbolTableNodePrefix) -> Self {
        Self { widths, prefix }
    }

    /// Returns the offset and length widths used to decode each entry.
    pub const fn widths(&self) -> FormatWidths {
        self.widths
    }

    /// Returns the decoded node prefix supplying the entry count.
    pub const fn prefix(&self) -> SymbolTableNodePrefix {
        self.prefix
    }
}

/// A symbol table node, which holds entries of a group that stores its links in a symbol table.
///
/// The leaves of the group's version 1 B-tree point to its symbol table nodes. The node is defined
/// in "Group Symbol Table Nodes" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltable
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolTableNode {
    /// The entries in use, as many as the node's "Number of Symbols" field.
    pub entries: Vec<SymbolTableEntry>,
}

impl DecodeFrame<'_> for SymbolTableNode {
    type Context = SymbolTableNodeContext;
    type Error = FormatError;

    /// Decodes the entries in use of a symbol table node from `frame`.
    ///
    /// Decodes `context.prefix().symbol_count()` packed entries sequentially with
    /// [`SymbolTableEntry::decode_prefix`] at `context.widths()`. `frame` covers only the entries
    /// in use after the 8-byte prefix, excluding unused capacity slots.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `frame` is shorter than the byte length of the
    /// counted entries, or [`FormatError::TrailingMetadataBytes`] if bytes follow those entries
    /// in `frame`.
    fn decode_frame(frame: &[u8], context: Self::Context) -> Result<Self, Self::Error> {
        let SymbolTableNodeContext { widths, prefix } = context;
        let symbol_count = usize::from(prefix.symbol_count());
        let expected_len = symbol_count
            .checked_mul(entry_len_usize(widths))
            .ok_or_else(|| UnexpectedEof::new(usize::MAX, frame.len()))?;
        match frame.len().cmp(&expected_len) {
            Ordering::Less => {
                return Err(UnexpectedEof::new(expected_len, frame.len()).into());
            }
            Ordering::Greater => {
                return Err(FormatError::TrailingMetadataBytes {
                    consumed: expected_len,
                    frame_len: frame.len(),
                });
            }
            Ordering::Equal => {}
        }
        let mut cursor = bytes::ByteCursor::new(frame);
        let mut entries = Vec::with_capacity(symbol_count);
        for _ in 0..symbol_count {
            let (entry, consumed) =
                SymbolTableEntry::decode_prefix(cursor.remaining(), widths)?.into_parts();
            cursor.take(consumed)?;
            entries.push(entry);
        }
        if cursor.position() != frame.len() {
            return Err(FormatError::Internal(format!(
                "the symbol table node reader consumed {} of its {} bytes",
                cursor.position(),
                frame.len()
            )));
        }
        Ok(Self { entries })
    }
}

impl Sealed for SymbolTableNode {}

/// One entry of a symbol table node: the offset of a link name, the address of the object the
/// link points to, and what the entry caches.
///
/// The entry is defined in "Symbol Table Entry" of the [format specification, version 4.0][spec].
/// The specification gives the link name offset the width of an address, and
/// [`Self::decode_prefix`] reads it at the width of a length. `H5G_ent_decode` reads it
/// the same way (`H5Gent.c`, HDF5 2.2.0).
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltableentry
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolTableEntry {
    /// The offset of the link name in the data segment of the group's local heap.
    pub link_name_offset: u64,
    /// The address of the object header of the object the link points to, and the undefined
    /// address in the entry of a symbolic link.
    pub object_header_address: RelativeAddress,
    /// What the scratch pad caches: 0 for nothing, 1 for the B-tree and local heap addresses of a
    /// group, and 2 for the local heap offset of a symbolic link's value.
    pub cache_type: u32,
    /// The 16-byte scratch-pad space, laid out as [`cache_type`](Self::cache_type) selects.
    pub scratch_pad: [u8; 16],
}

impl SymbolTableEntry {
    pub const fn tail_offset(FormatWidths { offsets, lengths }: FormatWidths) -> usize {
        lengths.get() as usize + offsets.get() as usize
    }

    pub const fn encoded_len(widths: FormatWidths) -> usize {
        entry_len_usize(widths)
    }

    // Section `subsec_fmt4_infra_symboltableentry`, version 4.0: cache type (4 B), reserved
    // (4 B), and scratch-pad space (16 B) form a contiguous 24-byte tail after the link-name
    // offset and object-header address.
    pub const CACHE_TYPE_LEN: usize = 4;
    pub const SCRATCH_PAD_OFFSET_IN_TAIL: usize = Self::CACHE_TYPE_LEN + ENTRY_RESERVED_LEN;
    pub const SCRATCH_PAD_LEN: usize = SCRATCH_PAD_LEN;
    pub const TAIL_LEN: usize = ENTRY_FIXED_LEN;
}

impl DecodePrefix<'_> for SymbolTableEntry {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes one symbol table entry at the start of `input`.
    ///
    /// Reads the link name offset at `widths.lengths`, the raw object header address at
    /// `widths.offsets`, the 4-byte cache type, four ignored reserved bytes, and the 16-byte
    /// scratch-pad space, returning the entry with its consumed byte count and ignoring trailing
    /// bytes. Preserves undefined addresses and uninterpreted scratch-pad bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than one entry for `widths`.
    fn decode_prefix(input: &[u8], widths: FormatWidths) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = bytes::ByteCursor::new(input);
        // The specification lists the link name offset at offset width, while H5G_ent_decode
        // (H5Gent.c, HDF5 2.2.0) reads it at length width.
        let link_name_offset = cursor.length(widths.lengths)?;
        let object_header_address = cursor.address(widths.offsets)?;
        let cache_type = cursor.u32()?;
        cursor.array::<ENTRY_RESERVED_LEN>()?;
        let scratch_pad = cursor.array::<SCRATCH_PAD_LEN>()?;
        Ok(Parsed::from_cursor(
            Self {
                link_name_offset,
                object_header_address,
                cache_type,
                scratch_pad,
            },
            &cursor,
        ))
    }
}

impl DecodeFrame<'_> for SymbolTableEntry {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes one symbol table entry that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the entry in `frame`.
    fn decode_frame(frame: &[u8], widths: FormatWidths) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, widths)?)
    }
}

impl Sealed for SymbolTableEntry {}

fn entry_len(widths: FormatWidths) -> u64 {
    entry_len_usize(widths).to_u64()
}

const fn entry_len_usize(FormatWidths { offsets, lengths }: FormatWidths) -> usize {
    lengths.get() as usize + offsets.get() as usize + ENTRY_FIXED_LEN
}

const NODE_SIGNATURE: [u8; 4] = *b"SNOD";

const NODE_VERSION: u8 = 1;

const NODE_PREFIX_LEN: u64 = 8;

const ENTRY_RESERVED_LEN: usize = 4;

const SCRATCH_PAD_LEN: usize = 16;

const ENTRY_FIXED_LEN: usize =
    SymbolTableEntry::CACHE_TYPE_LEN + ENTRY_RESERVED_LEN + SCRATCH_PAD_LEN;

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use test_util::symbol_table;
    use test_util::widths::Widths;

    use super::*;
    use crate::fixture;

    #[rstest]
    #[case::two(OffsetWidth::Two, &[0x34, 0x12, 0xff, 0xff])]
    #[case::four(OffsetWidth::Four, &[0x34, 0x12, 0, 0, 0xff, 0xff, 0xff, 0xff])]
    #[case::eight(OffsetWidth::Eight, &[0x34, 0x12, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff])]
    fn symbol_table_encoder_encodes_after_failure_and_repeated_success(
        #[case] offsets: OffsetWidth,
        #[case] expected: &[u8],
    ) {
        let message = SymbolTableMessage {
            btree_address: RelativeAddress::new(0x1234),
            local_heap_address: RelativeAddress::undefined(offsets),
        };
        let encoder = SymbolTableEncoder::new(&message, offsets).unwrap();
        let length = encoder.encoded_len();
        assert_eq!(length, expected.len());
        let mut output = [0xab; 18];
        assert_eq!(
            encoder.encode_into(&mut output[1..length]).unwrap_err(),
            UnexpectedEof {
                expected: expected.len(),
                available: length - 1,
            },
        );
        assert_eq!(output, [0xab; 18]);
        assert_eq!(
            encoder.encode_into(&mut output[1..]).unwrap(),
            expected.len()
        );
        let mut expected_output = [0xab; 18];
        expected_output[1..length + 1].copy_from_slice(expected);
        assert_eq!(output, expected_output);
        let mut repeated_output = [0xcd; 18];
        assert_eq!(
            encoder.encode_into(&mut repeated_output[1..]).unwrap(),
            expected.len(),
        );
        let mut repeated_expected = [0xcd; 18];
        repeated_expected[1..length + 1].copy_from_slice(expected);
        assert_eq!(repeated_output, repeated_expected);
    }

    fn locator(widths: Widths, base: u64, address: u64, k: Option<u16>) -> SymbolTableNodeLocator {
        SymbolTableNodeLocator::new(
            fixture::format_widths(widths),
            BaseAddress::new(base),
            RelativeAddress::new(address),
            k.map(|k| NonZeroU16::new(k).unwrap()),
        )
    }

    fn entries(n: u64) -> Vec<symbol_table::Entry> {
        (0..n)
            .map(|i| symbol_table::Entry {
                cache_type: u32::try_from(i % 3).unwrap(),
                scratch_pad: [u8::try_from(i).unwrap(); symbol_table::SCRATCH_PAD],
                ..symbol_table::Entry::new(8 * i, 0x100 + 0x40 * i)
            })
            .collect()
    }

    fn expected(n: u64) -> SymbolTableNode {
        SymbolTableNode {
            entries: (0..n)
                .map(|i| SymbolTableEntry {
                    link_name_offset: 8 * i,
                    object_header_address: RelativeAddress::new(0x100 + 0x40 * i),
                    cache_type: u32::try_from(i % 3).unwrap(),
                    scratch_pad: [u8::try_from(i).unwrap(); 16],
                })
                .collect(),
        }
    }

    fn parse(locator: SymbolTableNodeLocator, node: &[u8]) -> Result<SymbolTableNode, FormatError> {
        let start = locator.parse_range()?.start().get();
        let file = fixture::region(start, node);
        let entries = locator.parse(file)?;
        entries.parse(file)
    }

    #[rstest]
    fn a_node_is_parsed_from_its_prefix_and_then_its_entries_in_use(
        #[values(
            Widths::new(2, 2),
            Widths::new(2, 8),
            Widths::FOUR,
            Widths::new(8, 4),
            Widths::EIGHT
        )]
        widths: Widths,
        #[values(0, 512, 5 << 32)] base: u64,
        #[values(0, 1, 8)] n: u64,
    ) {
        let node = symbol_table::node(&entries(n), widths);
        let locator = locator(widths, base, 0x200, Some(4));
        let prefix = locator.parse_range().unwrap();
        assert_eq!((prefix.start().get(), prefix.length()), (base + 0x200, 8));
        let entries = locator
            .parse(fixture::region(base + 0x200, &node[..8]))
            .unwrap();
        let range = entries.parse_range();
        let entry_len = (widths.offset + widths.length + 24) as u64;
        assert_eq!(
            (range.start().get(), range.length()),
            (base + 0x208, n * entry_len)
        );
        assert_eq!(
            entries
                .parse(fixture::region(base + 0x208, &node[8..]))
                .unwrap(),
            expected(n)
        );
    }

    #[rstest]
    #[case::signature(0, b'X', FormatError::InvalidSymbolTableNodeSignature)]
    #[case::version(4, 2, FormatError::InvalidSymbolTableNodeVersion(2))]
    fn a_malformed_node_is_rejected(
        #[case] at: usize,
        #[case] byte: u8,
        #[case] expected: FormatError,
    ) {
        let mut node = symbol_table::node(&entries(2), Widths::EIGHT);
        node[at] = byte;
        assert_eq!(
            parse(locator(Widths::EIGHT, 0, 0, Some(4)), &node).unwrap_err(),
            expected
        );
    }

    #[rstest]
    #[case::at_capacity(Some(2), 4, Ok(expected(4)))]
    #[case::above_capacity(
        Some(2),
        5,
        Err(FormatError::InvalidSymbolTableNodeSymbolCount { symbols: 5, capacity: 4 })
    )]
    #[case::capacity_past_u16_max(Some(u16::MAX), 9, Ok(expected(9)))]
    #[case::unknown_capacity(None, 9, Ok(expected(9)))]
    fn the_symbol_count_is_at_most_twice_the_group_leaf_node_k(
        #[case] k: Option<u16>,
        #[case] n: u64,
        #[case] expected: Result<SymbolTableNode, FormatError>,
    ) {
        let node = symbol_table::node(&entries(n), Widths::EIGHT);
        assert_eq!(parse(locator(Widths::EIGHT, 0, 0, k), &node), expected);
    }

    #[test]
    fn a_region_short_of_the_prefix_is_rejected() {
        let node = symbol_table::node(&entries(2), Widths::EIGHT);
        assert_eq!(
            locator(Widths::EIGHT, 512, 0x40, Some(4))
                .parse(fixture::region(512 + 0x40, &node[..7]))
                .unwrap_err(),
            FormatError::InsufficientRegion {
                required_start: 512 + 0x40,
                required_length: 8,
                provided_start: 512 + 0x40,
                provided_length: 7,
            }
        );
    }

    #[test]
    fn a_region_short_of_the_entries_in_use_is_rejected() {
        let node = symbol_table::node(&entries(2), Widths::EIGHT);
        let entries = locator(Widths::EIGHT, 0, 0x40, Some(4))
            .parse(fixture::region(0x40, &node))
            .unwrap();
        assert_eq!(
            entries
                .parse(fixture::region(0x48, &node[8..node.len() - 1]))
                .unwrap_err(),
            FormatError::InsufficientRegion {
                required_start: 0x48,
                required_length: 80,
                provided_start: 0x48,
                provided_length: 79,
            }
        );
    }

    #[rstest]
    #[case::base(512, u64::MAX - 8, FormatError::OffsetOverflow { offset: u64::MAX - 8, length: 512 })]
    #[case::prefix_end(0, u64::MAX - 4, FormatError::OffsetOverflow { offset: u64::MAX - 4, length: 8 })]
    fn a_prefix_past_u64_max_is_rejected(
        #[case] base: u64,
        #[case] address: u64,
        #[case] expected: FormatError,
    ) {
        assert_eq!(
            locator(Widths::EIGHT, base, address, Some(4))
                .parse_range()
                .unwrap_err(),
            expected
        );
    }

    #[test]
    fn entries_past_u64_max_are_rejected() {
        let node = symbol_table::node(&entries(1), Widths::EIGHT);
        assert_eq!(
            locator(Widths::EIGHT, 0, u64::MAX - 8, Some(4))
                .parse(fixture::region(u64::MAX - 8, &node[..8]))
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 40,
            }
        );
    }
}
