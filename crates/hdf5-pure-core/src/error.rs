use alloc::boxed::Box;
use alloc::collections::TryReserveError;
use alloc::string::String;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;
use core::num::NonZeroU64;
use core::num::NonZeroUsize;
use core::ops::Bound;
use core::str::Utf8Error;

use crate::display::QuotedBytes;
use crate::{
    Datatype, DatatypeByteOrder, DatatypeMemberName, FileSpacePageSize, FilterId,
    FloatingPointField, FloatingPointLayout, NumericDatatypeProperty,
};

/// Reports format, filter, and runtime failures through the `hdf5-pure` API.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// An absolute file position lies below the base used for address conversion.
    AddressBelowBase {
        /// The absolute file position that could not be made base-relative.
        address: u64,
        /// The address base used for the conversion.
        base: u64,
    },
    /// An address is too large for an address field of `offset_size` bytes.
    AddressTooLarge {
        /// The address that does not fit the field.
        address: u64,
        /// The address field's width in bytes.
        offset_size: u8,
    },
    /// A buffer capacity reservation failed.
    AllocationFailed {
        /// The number of buffer elements requested.
        values: usize,
        /// The reason the capacity reservation failed.
        source: TryReserveError,
    },
    /// An Attribute Info message enables creation-order indexing without tracking creation order.
    ///
    /// Bit 1 of the Attribute Info flags requires bit 0 to be set. Both flags are defined in "The
    /// Attribute Info Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
    AttributeCreationOrderIndexedWithoutTracking,
    /// An object header stores attribute creation-order flags that differ from those in its
    /// Attribute Info message.
    ///
    /// Both the version 2 object header flags (bits 2 and 3), in "Version 2 Data Object Header
    /// Prefix" of the [format specification, version 4.0][hdr], and the Attribute Info flags
    /// (bits 0 and 1), in "The Attribute Info Message" of the [same version][info], record
    /// tracking and indexing state.
    ///
    /// [hdr]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
    /// [info]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
    AttributeCreationOrderMetadataMismatch,
    /// A dense attribute record stores a creation order above [`u16::MAX`].
    ///
    /// Type 8 and type 9 version 2 B-tree records store a 4-byte creation order, defined in
    /// "Version 2 B-trees" of the [format specification, version 4.0][btree]. Object-header
    /// creation indexes are 2 bytes wide, defined in "Version 2 Data Object Header Prefix" of the
    /// [same version][hdr]. Contains the stored 4-byte creation order.
    ///
    /// [btree]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_infra_btrees_v2
    /// [hdr]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
    AttributeCreationOrderOutOfRange(u32),
    /// An attribute's name, datatype, or dataspace exceeds its 2-byte length
    /// field in the attribute message. The bound applies to the attribute's
    /// description. Attribute data may be stored in dense storage as a
    /// fractal-heap huge object. The `field` value identifies the length field.
    AttributeFieldTooLong {
        /// The attribute's name.
        name: String,
        /// Which 2-byte length field overflowed: `"name"`, `"datatype"`, or
        /// `"dataspace"`.
        field: &'static str,
        /// That field's encoded length in bytes.
        size: usize,
        /// The largest length the message can describe, in bytes.
        limit: usize,
    },
    /// An attribute's serialized message exceeds the version 2 object header's
    /// 2-byte message-size field. The writer rejects an attribute that cannot
    /// fit in compact storage. The fields hold the attribute name and its
    /// serialized message size. The limit is 65,535 bytes ([`u16::MAX`]).
    AttributeMessageTooLarge {
        /// The attribute's name.
        name: String,
        /// The attribute message's serialized size in bytes.
        size: usize,
    },
    /// An attribute needs a later Attribute message version than the one selected.
    ///
    /// Version 1 has no flags to mark a shared datatype or dataspace, and only version 3 stores
    /// the character set of a non-ASCII name.
    AttributeVersionTooOld {
        /// The attribute's name.
        name: String,
        /// The selected message version.
        version: u8,
        /// The earliest message version that stores the attribute.
        required: u8,
    },
    /// Attributes prepared for one dense set have different address or length widths.
    AttributeWidthsMismatch {
        /// The first prepared attribute's address width in bytes.
        expected_offset_size: u8,
        /// The first prepared attribute's length width in bytes.
        expected_length_size: u8,
        /// The conflicting attribute's address width in bytes.
        actual_offset_size: u8,
        /// The conflicting attribute's length width in bytes.
        actual_length_size: u8,
    },
    /// A version 1 chunk B-tree node stores a child's left key greater than or equal to its right
    /// key.
    BTreeV1ChunkKeyOrder,
    /// The number of supplied node addresses differs from the version 2 B-tree plan.
    BTreeV2NodeCount {
        /// The number of nodes in the plan.
        expected: usize,
        /// The number of supplied addresses.
        actual: usize,
    },
    /// Two complete version 2 B-tree node ranges overlap.
    BTreeV2NodeOverlap {
        /// The index in the supplied address list of the first overlapping node in address order.
        first: usize,
        /// The index in the supplied address list of the other node.
        second: usize,
    },
    /// Jenkins lookup3 metadata checksum mismatch.
    ChecksumMismatch {
        /// The checksum stored in the file.
        expected: u32,
        /// The checksum we computed.
        computed: u32,
    },
    /// A chunked dataset's layout stores an element size other than the size of its datatype.
    ChunkElementSizeMismatch {
        /// The size of the datatype in bytes.
        datatype: usize,
        /// The element size the layout stores, in bytes.
        layout: usize,
    },
    /// Chunked dataset read error.
    ChunkedReadError(String),
    /// A dataset or attribute's declared datatype differs from the committed datatype
    /// at `path`. Comparison includes the stored datatype encoding.
    CommittedDatatypeMismatch {
        /// Path of the referenced committed datatype object.
        path: String,
        /// Name of the dataset or attribute that named it.
        user: String,
    },
    /// Twice a complex component's byte size exceeds [`u32::MAX`].
    ComplexSizeOverflow {
        /// The byte size of one floating-point component.
        component_size: u32,
    },
    /// A version 1 compound member's array size exceeds [`u32::MAX`].
    CompoundArraySizeOverflow {
        /// The accumulated byte size before multiplying by `extent`.
        size: u32,
        /// The dimension size that causes the overflow.
        extent: u32,
    },
    /// A named compound field was not present.
    CompoundFieldMissing(String),
    /// A compound field extends past the declared compound size.
    CompoundFieldOutOfBounds {
        /// Field name.
        name: DatatypeMemberName,
        /// Field byte offset.
        offset: u64,
        /// Field size in bytes.
        field_size: u32,
        /// Declared compound size in bytes.
        compound_size: u32,
    },
    /// Two compound fields overlap.
    CompoundFieldOverlap {
        /// Earlier field in byte order.
        first: DatatypeMemberName,
        /// Later field in byte order.
        second: DatatypeMemberName,
    },
    /// A compound field has an incompatible datatype.
    CompoundFieldTypeMismatch(String),
    /// More than one storage source is supplied, or unallocated storage is combined with data.
    ConflictingDatasetStorage,
    /// An object header stores both version 2 prefix timestamps and an Object Modification Time
    /// message.
    ///
    /// Prefix timestamps are defined in "Version 2 Data Object Header Prefix" of the
    /// [format specification, version 4.0][prefix], and legacy modification times in "The Object
    /// Modification Time Message" ([same version][new]) and "The Object Modification Time (Old)
    /// Message" ([same version][old]).
    ///
    /// [prefix]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
    /// [new]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_mod
    /// [old]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_omodified
    ConflictingObjectTimestamps,
    /// A soft link's target contains a missing path component.
    DanglingSoftLink {
        /// The root-relative path of the soft link.
        path: String,
        /// The parsed target path, relative to the containing group or absolute.
        target: String,
    },
    /// Data size mismatch.
    DataSizeMismatch {
        /// Expected size in bytes.
        expected: usize,
        /// Actual size in bytes.
        actual: usize,
    },
    /// A dataset's current shape includes [`u64::MAX`].
    DatasetDimensionUnlimited {
        /// The zero-based index of the current dimension set to [`u64::MAX`].
        dimension: usize,
    },
    /// Dataset is missing data.
    DatasetMissingData,
    /// A dataset has no declared datatype.
    DatasetMissingDatatype,
    /// Dataset is missing shape.
    DatasetMissingShape,
    /// A dataset data producer is staged with a datatype containing a variable-length or reference
    /// element.
    DatasetProducerDatatypeUnsupported,
    /// An element checksum is configured for a producer-backed dataset.
    DatasetProducerProvenanceUnsupported,
    /// Chunking, filters, or a maximum shape is configured for a producer-backed dataset.
    DatasetProducerRequiresContiguousStorage,
    /// A dataset's datatype or shape differs from the plan staged for its data producer.
    DatasetProducerSchemaMismatch,
    /// An element checksum is configured for a nonempty unallocated dataset.
    DatasetProvenanceRequiresData,
    /// A dataset's rank exceeds the supported maximum.
    DatasetRankUnsupported {
        /// The rank supplied by the caller.
        rank: usize,
        /// The largest supported rank.
        maximum: u8,
    },
    /// A dataset staged on a `FileBuilder` has raw element bytes and a datatype that contains
    /// variable-length data or references.
    DatasetRawDataDatatypeUnsupported,
    /// A dataset staged through `DatasetBuilder::with_path_references` has a datatype whose
    /// 8-byte object references are not at the positions of the staged addresses.
    DatasetReferenceTargetMismatch,
    /// A dataset's logical byte extent exceeds the range of a 64-bit unsigned integer.
    DatasetSizeOverflow {
        /// The byte extent accumulated before multiplication by `dimension`.
        size: u64,
        /// The dimension whose multiplication would overflow.
        dimension: u64,
    },
    /// `DatasetBuilder::with_dtype` set a datatype that does not fit the strings staged through
    /// `DatasetBuilder::with_vlen_strings` or `DatasetBuilder::with_vlen_ascii_strings`. A
    /// datatype fits if it is made up entirely of variable-length datatypes with a 1-byte base
    /// type.
    DatasetVariableLengthDatatypeMismatch {
        /// The rejected datatype.
        datatype: Box<Datatype>,
    },
    /// The product of the current dataspace dimensions exceeds [`u64::MAX`].
    DataspaceElementCountOverflow {
        /// The product of the preceding dimensions.
        count: u64,
        /// The size of the next dimension in the product.
        dimension: u64,
    },
    /// A dimension update was requested for a scalar or null dataspace.
    DataspaceHasNoDimensions {
        /// The dataspace type byte.
        space_type: u8,
    },
    /// A finite maximum is smaller than the current dimension.
    DataspaceMaximumTooSmall {
        /// The zero-based dimension index.
        dimension: usize,
        /// The current dimension size.
        current: u64,
        /// The finite maximum size.
        maximum: u64,
    },
    /// A containing datatype message has a lower version than one of its children.
    DatatypeChildVersion {
        /// The containing datatype's class code.
        class: u8,
        /// The containing message's version.
        version: u8,
        /// The child message's version.
        child_version: u8,
    },
    /// The supplied datatype member name contains a NUL byte.
    DatatypeMemberNameContainsNul {
        /// The zero-based index of the first NUL byte.
        index: usize,
    },
    /// A decoder's output exceeds the bound derived from the declared decoded payload size.
    ///
    /// The minimum describes this filter's output stream, which can include bytes removed by
    /// subsequent decoding steps.
    DecodedSizeLimitExceeded {
        /// The payload's declared final decoded length in bytes.
        expected_decoded_size: u64,
        /// The identifier of the filter whose decoder exceeded its output bound.
        filter_id: u16,
        /// The bound on this filter's output stream in bytes.
        output_limit: u64,
        /// The observed lower bound on this filter's output length in bytes.
        minimum_output_size: u64,
    },
    /// Supplied decoded bytes have a different length from the expected payload size.
    DecodedSizeMismatch {
        /// The expected decoded length in bytes.
        expected: u64,
        /// The supplied decoded length in bytes.
        actual: u64,
    },
    /// A defined address equals the undefined sentinel value for an address field of `offset_size` bytes.
    DefinedAddressIsUndefined {
        /// The defined address that matches the sentinel value.
        address: u64,
        /// The address field's width in bytes.
        offset_size: u8,
    },
    /// The number of supplied block addresses differs from the dense-attribute plan.
    DenseAttributeBlockCount {
        /// The number of planned heap blocks, index blocks, and huge objects.
        expected: usize,
        /// The number of addresses supplied by the caller.
        actual: usize,
    },
    /// Two complete dense-attribute blocks overlap.
    DenseAttributeBlockOverlap {
        /// The input index of the first overlapping block in address order.
        first: usize,
        /// The input index of the second overlapping block in address order.
        second: usize,
    },
    /// An object's attributes need more space than a dense attribute heap can
    /// address: its offsets are 40 bits wide, so the blocks holding the
    /// attributes cannot span more than `limit` bytes between them. Reaching this
    /// takes about a terabyte of attributes on a single object.
    ///
    /// A set that exceeds the host's address range reports
    /// [`FormatError::ValueTooLargeForPlatform`].
    DenseAttributeHeapTooLarge {
        /// The heap address space, in bytes.
        limit: u64,
    },
    /// The number of supplied block addresses differs from the dense-link plan.
    DenseLinkBlockCount {
        /// The number of planned heap and index headers and blocks.
        expected: usize,
        /// The number of addresses supplied by the caller.
        actual: usize,
    },
    /// Two complete dense-link metadata blocks overlap.
    DenseLinkBlockOverlap {
        /// The input index of the first overlapping block in address order.
        first: usize,
        /// The input index of the second overlapping block in address order.
        second: usize,
    },
    /// An encoded link exceeds the managed-object size limit for dense link storage.
    DenseLinkObjectTooLarge {
        /// The encoded link size in bytes.
        size: u64,
        /// The maximum managed-object size in bytes.
        limit: u64,
    },
    /// A group's dense link heap or indexes exceed their supported size.
    DenseLinkStorageTooLarge,
    /// An attribute set contains the same creation index more than once.
    DuplicateAttributeCreationIndex(u32),
    /// An object header contains more than one Attribute Info message.
    ///
    /// "The Attribute Info Message" of the [format specification, version 4.0][spec] specifies
    /// that an object header may contain at most one Attribute Info message.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
    DuplicateAttributeInfo,
    /// An attribute set contains the same name more than once.
    DuplicateAttributeName(String),
    /// A compound datatype contains the same field name more than once.
    DuplicateCompoundField(DatatypeMemberName),
    /// An enumeration datatype contains the same member name more than once.
    DuplicateEnumMemberName(DatatypeMemberName),
    /// Two enumeration members have identical stored value bytes.
    DuplicateEnumMemberValue {
        /// The earlier member's name in declaration order.
        first: DatatypeMemberName,
        /// The later member's name in declaration order.
        second: DatatypeMemberName,
    },
    /// Supplied members of an unplaced global heap collection share an index.
    DuplicateGlobalHeapMemberIndex {
        /// The repeated nonzero member index.
        index: u16,
    },
    /// A global heap collection holds two objects at the same index.
    DuplicateGlobalHeapObjectIndex {
        /// The physical address of the collection.
        collection_address: u64,
        /// The index of the second object.
        index: u16,
    },
    /// An object header contains more than one Group Info message.
    DuplicateGroupInfo,
    /// An object header contains more than one Link Info message.
    DuplicateLinkInfo,
    /// A group contains the same link name more than once.
    DuplicateLinkName(String),
    /// An object header contains more than one Object Modification Time message.
    ///
    /// "The Object Modification Time Message" of the [format specification, version 4.0][new]
    /// and "The Object Modification Time (Old) Message" of the [same version][old] state that
    /// an object header may contain at most one modification time message.
    ///
    /// [new]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_mod
    /// [old]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_omodified
    DuplicateObjectModificationTime,
    /// A compound datatype contains no fields.
    EmptyCompoundType,
    /// An enumeration datatype contains an empty member name.
    EmptyEnumMemberName {
        /// The zero-based member index in declaration order.
        index: usize,
    },
    /// A tiny heap ID needs a nonempty payload.
    EmptyTinyHeapIdPayload,
    /// The supplied base datatype for enumeration construction is not fixed point.
    EnumBaseNotInteger,
    /// A descriptor in an enumeration's base uses a different offset width than the destination.
    EnumBaseOffsetWidthMismatch {
        /// The descriptor's offset width in bytes.
        source_offset_size: u8,
        /// The destination file's offset width in bytes.
        destination_offset_size: u8,
    },
    /// An enumeration's element size differs from its base type's element size.
    EnumBaseSizeMismatch {
        /// The enumeration's element size in bytes.
        size: u32,
        /// The base type's element size in bytes.
        base_size: u32,
    },
    /// An enumeration member's integer value does not fit in the base type:
    /// `(member name, value, base size in bytes)`.
    EnumMemberValueRange(DatatypeMemberName, Box<i128>, u32),
    /// An enumeration member's value does not occupy exactly the base type's
    /// size: `(member name, expected bytes, actual bytes)`.
    EnumMemberValueSize(DatatypeMemberName, u32, usize),
    /// Relocating the encoded end-of-file address would place it below zero.
    EofRelocationUnderflow {
        /// The end-of-file address encoded in the superblock.
        stored_eof: u64,
        /// The number of bytes by which the HDF5 image moved earlier in the file.
        shift: u64,
    },
    /// The supplied address count differs from the Extensible Array's planned block count.
    ExtensibleArrayBlockCount {
        /// The number of planned complete blocks.
        expected: usize,
        /// The number of supplied addresses.
        actual: usize,
    },
    /// Two complete planned Extensible Array block ranges overlap.
    ExtensibleArrayBlockOverlap {
        /// The input index of the first overlapping block in address order.
        first: usize,
        /// The input index of the second overlapping block in address order.
        second: usize,
    },
    /// An occupied Extensible Array slot is outside the declared span.
    ExtensibleArraySlotBounds {
        /// The occupied slot at or past the declared count.
        slot: u64,
        /// The number of declared slots.
        slots: u64,
    },
    /// A sparse Extensible Array index's span differs from the declared slot count.
    ExtensibleArraySlotCount {
        /// The number of declared slots.
        expected: u64,
        /// The sparse index's slot count, including unoccupied slots.
        actual: u64,
    },
    /// Explicit occupied Extensible Array slots are not strictly increasing.
    ExtensibleArraySlotOrder {
        /// The earlier slot in the pair.
        previous: u64,
        /// The slot that does not exceed `previous`.
        current: u64,
    },
    /// An occupied Extensible Array slot has no planned storage.
    ExtensibleArrayUnplannedSlot {
        /// The occupied slot outside the planned data blocks.
        slot: u64,
    },
    /// Path resolution encountered an external link, which cannot be followed.
    ExternalLinkUnsupported {
        /// The root-relative path of the external link.
        path: String,
        /// The target file name stored in the link.
        filename: String,
        /// The target object path stored in the link.
        object_path: String,
    },
    /// The supplied byte count differs from the declared physical range length.
    FileRegionLengthMismatch {
        /// The declared range length in bytes.
        range_length: u64,
        /// The supplied buffer length in bytes.
        bytes_length: u64,
    },
    /// A fill value's storage encoding is incompatible with the dataset datatype.
    ///
    /// The fill value has the correct byte width for one element.
    FillValueDatatypeMismatch,
    /// A user-supplied fill value's byte width does not match the dataset's
    /// datatype element size (for example a `u8` fill value on an `i32`
    /// dataset).
    FillValueSizeMismatch {
        /// The dataset datatype's element size in bytes.
        expected: usize,
        /// The supplied fill value's size in bytes.
        actual: usize,
    },
    /// Filter processing failed.
    ///
    /// The string describes the filter and the failure.
    FilterError(String),
    /// Two complete planned Fixed Array block ranges overlap.
    FixedArrayBlockOverlap {
        /// The header's stored start address.
        header: u64,
        /// The data block's stored start address.
        data_block: u64,
    },
    /// The supplied Fixed Array slot count differs from the planned count.
    FixedArrayEntryCount {
        /// The number of planned slots, including unallocated slots.
        expected: u64,
        /// The number of supplied slots, including unallocated slots.
        actual: u64,
    },
    /// An element passed to a fixed-width string dataset or attribute exceeds
    /// its declared width. The writer rejects the element.
    FixedStringTooLong {
        /// Position of the offending element among the values passed. Zero for
        /// a scalar attribute, which holds one value.
        index: usize,
        /// That element's length in bytes.
        len: usize,
        /// The declared width, in bytes.
        width: u32,
    },
    /// Fletcher32 checksum mismatch.
    Fletcher32Mismatch {
        /// Expected checksum.
        expected: u32,
        /// Computed checksum.
        computed: u32,
    },
    /// The number of supplied block addresses differs from the managed fractal-heap plan.
    FractalHeapBlockCount {
        /// The number of planned direct and indirect blocks.
        expected: usize,
        /// The number of addresses supplied by the caller.
        actual: usize,
    },
    /// Two complete managed fractal-heap blocks overlap.
    FractalHeapBlockOverlap {
        /// The input index of the first overlapping block in address order.
        first: usize,
        /// The input index of the second overlapping block in address order.
        second: usize,
    },
    /// The allocation for a free-space section list is smaller than its encoding.
    FreeSpaceSectionListAllocationTooSmall {
        /// The encoded length of the section list, including its checksum, in bytes.
        required: u64,
        /// The allocation length in bytes.
        allocated: u64,
    },
    /// The total size of the free sections exceeds [`u64::MAX`].
    FreeSpaceSectionSizeOverflow {
        /// The sum of the preceding section sizes in bytes.
        total: u64,
        /// The size in bytes of the section that caused the overflow.
        size: u64,
    },
    /// A global heap collection's members exceed its requested allocation size.
    GlobalHeapCapacityExceeded {
        /// The capacity passed to preparation, in bytes.
        capacity: u64,
        /// The bytes required by the collection header, member headers, and padded payloads.
        required: u64,
    },
    /// A requested global heap capacity is smaller than the format's minimum allocation.
    GlobalHeapCapacityTooSmall {
        /// The capacity passed to preparation, in bytes.
        capacity: u64,
        /// The minimum collection capacity in bytes.
        minimum: u64,
    },
    /// A global heap collection is smaller than 4096 bytes, the minimum collection size.
    GlobalHeapCollectionTooSmall {
        /// The physical address of the collection.
        collection_address: u64,
        /// The collection size its header stores, in bytes.
        size: u64,
    },
    /// Global heap object not found.
    GlobalHeapObjectNotFound {
        /// Address of the collection.
        collection_address: u64,
        /// Index that was not found.
        index: u16,
    },
    /// A global heap object, or the object header of one, runs past the end of its collection.
    GlobalHeapObjectOutsideCollection {
        /// The physical address of the object header.
        address: u64,
        /// The index the object header stores.
        index: u16,
        /// The physical address of the first byte past the collection.
        collection_end: u64,
    },
    /// A fractal-heap "huge" object's heap ID referenced a B-tree key that is
    /// not present in the heap's huge-objects v2 B-tree.
    HugeObjectNotFound(u64),
    /// An Attribute Info message ends before a required field is complete.
    IncompleteAttributeInfo {
        /// The byte length of the required prefix or complete body, excluding padding.
        expected: usize,
        /// The length of the supplied body slice in bytes.
        available: usize,
        /// The first incomplete field.
        field: AttributeInfoField,
        /// The zero-based byte offset of the field from the start of the body.
        field_offset: usize,
        /// The length of the complete field in bytes.
        field_size: usize,
        /// The number of bytes supplied for the field.
        field_available: usize,
    },
    /// The supplied physical region does not contain the required range.
    ///
    /// This reports insufficient caller-supplied bytes for a valid range. A short storage read
    /// is reported by the source layer.
    InsufficientRegion {
        /// The required range's absolute start position.
        required_start: u64,
        /// The required range length in bytes.
        required_length: u64,
        /// The supplied region's absolute start position.
        provided_start: u64,
        /// The supplied region length in bytes.
        provided_length: u64,
    },
    /// An internal error, a condition that only a bug in `hdf5-pure` can produce.
    ///
    /// The string describes the condition.
    Internal(String),
    /// An array datatype has an invalid rank.
    InvalidArrayRank {
        /// The supplied rank.
        rank: usize,
    },
    /// A byte is outside the ASCII character set.
    InvalidAscii {
        /// The zero-based offset in the byte slice being validated.
        index: usize,
        /// The non-ASCII byte.
        byte: u8,
    },
    /// An attribute's creation index is at or above the counter for the next index.
    InvalidAttributeCreationCounter {
        /// The attribute's creation index.
        index: u16,
        /// The counter for the next creation index.
        next: u16,
    },
    /// An attribute message's flags byte set a bit the format does not define.
    /// Only bit 0 (shared datatype) and bit 1 (shared dataspace) exist, so any
    /// other bit means the message is not what it claims to be.
    InvalidAttributeFlags(u8),
    /// Invalid Attribute Info message version.
    InvalidAttributeInfoVersion(u8),
    /// An Attribute Info flags byte with a reserved bit set.
    InvalidAttributeInfoFlags(u8),
    /// An attribute name is empty or contains a null byte.
    InvalidAttributeName {
        /// The attribute name.
        name: String,
    },
    /// A version 1 attribute message has a nonzero byte in the padding after its name, datatype,
    /// or dataspace field.
    InvalidAttributePadding {
        /// The offset of the byte from the start of the message.
        offset: usize,
        /// The nonzero byte.
        byte: u8,
    },
    /// An object's minimum dense attribute count exceeds its maximum compact count.
    InvalidAttributePhaseChange {
        /// The stored maximum compact attribute count.
        max_compact: u16,
        /// The stored minimum dense attribute count.
        min_dense: u16,
    },
    /// Invalid attribute message version.
    InvalidAttributeVersion(u8),
    /// A B-tree K Values message stores a version other than 0.
    InvalidBTreeKValuesVersion(u8),
    /// Invalid B-tree node type.
    InvalidBTreeNodeType(u8),
    /// Invalid B-tree v1 signature.
    InvalidBTreeSignature,
    /// Invalid B-tree v2 signature.
    InvalidBTreeV2Signature,
    /// Invalid B-tree v2 version.
    InvalidBTreeV2Version(u8),
    /// Invalid byte order.
    InvalidByteOrder(u8),
    /// Invalid character set.
    InvalidCharacterSet(u8),
    /// A chunked, filtered, or extensible dataset's chunk geometry is invalid: for
    /// example chunk dimensions whose rank disagrees with the shape, a zero chunk
    /// dimension, a maximum shape whose rank disagrees with the shape or that is
    /// smaller than the current shape, or chunking requested on a scalar dataset.
    /// The writer rejects malformed geometry before splitting chunks. The payload
    /// is a human-readable reason.
    InvalidChunkGeometry(&'static str),
    /// A chunked layout's chunk indexing type is outside the five the Chunk
    /// Indexing Type table of "The Data Layout Message" defines, in the [format
    /// specification, version 4.0][spec]: Single Chunk (1), Implicit (2), Fixed
    /// Array (3), Extensible Array (4), and version 2 B-tree (5).
    /// `H5O__layout_decode` rejects the same bytes (`H5Olayout.c`, HDF5
    /// 1.14.6).
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_layout
    InvalidChunkIndexType(u8),
    /// A native complex datatype has nonzero reserved bits in its class bit field.
    ///
    /// Contains the complete 24-bit class bit field.
    InvalidComplexFlags(u32),
    /// A native complex datatype's parent is not a floating-point datatype.
    InvalidComplexParent {
        /// The parent's datatype class code.
        class: u8,
    },
    /// A native complex datatype's floating-point parent has reserved class bits or byte order.
    InvalidComplexParentFlags {
        /// The parent's datatype message version.
        version: u8,
        /// The parent's complete 24-bit class bit field.
        flags: u32,
    },
    /// A native complex datatype's declared size differs from twice its component size.
    InvalidComplexSize {
        /// The declared complex element size, in bytes.
        size: u32,
        /// The byte size of one floating-point component.
        component_size: u32,
    },
    /// A compound datatype has no members.
    InvalidCompoundMemberCount {
        /// The supplied member count.
        count: usize,
    },
    /// A compound datatype has a zero total size.
    InvalidCompoundSize,
    /// A version 1 compound member has a zero extent in an active dimension.
    InvalidCompoundV1Extent {
        /// The zero-based dimension index.
        dimension: u8,
    },
    /// A version 1 compound member declares more than four dimensions.
    ///
    /// Contains the declared dimensionality.
    InvalidCompoundV1Rank(u8),
    /// A version 1 compound member has a nonzero reserved byte in its dimension block.
    InvalidCompoundV1ReservedByte {
        /// The byte offset from the start of the parser input, including for nested descriptions.
        offset: usize,
        /// The value of the reserved byte.
        byte: u8,
    },
    /// A custom filter identifier has a named filter variant.
    InvalidCustomFilterId {
        /// The identifier of the named filter.
        id: u16,
    },
    /// The number of current or maximum dimensions differs from the dataspace rank.
    InvalidDataspaceDimensionCount {
        /// The rank supplied for the dataspace.
        rank: u8,
        /// The number of current dimensions supplied.
        dimensions: usize,
        /// The number of maximum dimensions supplied, if present.
        maximum_dimensions: Option<usize>,
    },
    /// A simple dataspace has rank zero or a scalar or null dataspace has a positive rank.
    InvalidDataspaceRank {
        /// The version 2 dataspace type code.
        space_type: u8,
        /// The rank supplied for the dataspace.
        rank: u8,
    },
    /// Invalid dataspace type.
    InvalidDataspaceType(u8),
    /// Invalid dataspace version.
    InvalidDataspaceVersion(u8),
    /// Invalid datatype class.
    InvalidDatatypeClass(u8),
    /// A datatype message has reserved class bits set.
    InvalidDatatypeFlags {
        /// The datatype class code.
        class: u8,
        /// The message version.
        version: u8,
        /// The complete 24-bit class bit field.
        flags: u32,
    },
    /// A datatype message version is outside 1 through 5.
    ///
    /// Contains the rejected version number.
    InvalidDatatypeMessageVersion(u8),
    /// A datatype's declared element size differs from the size derived from its properties.
    InvalidDatatypeSize {
        /// The datatype class code.
        class: u8,
        /// The declared element size, in bytes.
        size: u32,
        /// The element size derived from the properties, in bytes.
        expected: u32,
    },
    /// Invalid datatype version for a given class.
    InvalidDatatypeVersion {
        /// The type class.
        class: u8,
        /// The version found.
        version: u8,
    },
    /// A Deflate compression level is outside `0..=9`.
    InvalidDeflateLevel {
        /// The compression level that exceeds `9`.
        level: u32,
    },
    /// An enumeration datatype has no members.
    InvalidEnumerationMemberCount {
        /// The supplied member count.
        count: usize,
    },
    /// An Extensible Array index block, super block, or data block whose client ID differs from
    /// its header's.
    InvalidExtensibleArrayBlockClient {
        /// The client ID the header stores.
        expected: u8,
        /// The client ID the block stores.
        actual: u8,
    },
    /// An Extensible Array super block or data block whose block offset differs from its position
    /// in the array.
    InvalidExtensibleArrayBlockOffset {
        /// The block's position in the array, the number of elements before it that the index
        /// block does not hold.
        expected: u64,
        /// The block offset the block stores.
        actual: u64,
    },
    /// An Extensible Array index block, super block, or data block whose header address differs
    /// from the address of the array's header.
    InvalidExtensibleArrayBlockOwner {
        /// The address of the header.
        expected: u64,
        /// The header address the block stores, in the coordinates of `expected`.
        actual: u64,
    },
    /// A reserved client ID in an Extensible Array header, 2 or more.
    InvalidExtensibleArrayClient(u8),
    /// An Extensible Array header's element size or creation parameters are out of range, or a
    /// length or a slot the parser derives from them is past `u64::MAX`.
    ///
    /// The parser returns it for a header with:
    ///
    /// - a filtered element size shorter than an address and a filter mask, or with a chunk size
    ///   wider than 8 bytes
    /// - a maximum element bit count outside `1..=64`
    /// - a minimum data block element count that is not a power of two
    /// - a minimum data block pointer count of a super block that is not a power of two, or is 1
    /// - a page bit count past the maximum element bit count or past 63
    /// - creation parameters whose blocks do not fit the maximum element count, or that page a
    ///   data block whose address the index block holds
    InvalidExtensibleArrayGeometry,
    /// An Extensible Array header that does not start with `EAHD`, or an index block, super block,
    /// or data block that does not start with `EAIB`, `EASB`, or `EADB`.
    InvalidExtensibleArraySignature,
    /// An Extensible Array header or block version other than 0, the only version the format
    /// defines.
    InvalidExtensibleArrayVersion(u8),
    /// An external-link value lacks its version and flags byte, the filename terminator,
    /// or the object path terminator.
    InvalidExternalLinkValue,
    /// An external-link value has an unsupported version or flag bit set.
    ///
    /// Contains the complete version and flags byte.
    InvalidExternalLinkVersionFlags(u8),
    /// A file space page size is outside 512 bytes to 1 GiB, the range of [`FileSpacePageSize`].
    InvalidFileSpacePageSize(u64),
    /// Invalid file-space management strategy code in a File Space Info message.
    InvalidFileSpaceStrategy(u8),
    /// A fill value write time code that the format does not define.
    InvalidFillTime(u8),
    /// A fill value defined indicator byte that the format does not define.
    InvalidFillValueDefined(u8),
    /// A version 3 fill value flags byte with reserved bits set or conflicting defined flags.
    InvalidFillValueFlags(u8),
    /// An object header message type that is not a fill value message type.
    InvalidFillValueMessageType(u16),
    /// A version 1 filter has nonzero bytes after an odd number of client data values.
    InvalidFilterClientDataPadding {
        /// The identifier of the filter with nonzero padding.
        filter_id: u16,
        /// The four padding bytes.
        padding: [u8; 4],
    },
    /// A filter has a flag set in bits 8 through 15.
    InvalidFilterFlags {
        /// The identifier of the filter with the invalid flags.
        filter_id: u16,
        /// The complete flags field.
        flags: u16,
    },
    /// The filter identifier is zero, which is reserved.
    InvalidFilterId {
        /// The reserved identifier.
        id: u16,
    },

    /// A stored filter name violates the pipeline's name encoding.
    InvalidFilterName {
        /// The identifier of the filter with the malformed name.
        filter_id: u16,
        /// The name constraint that failed.
        reason: &'static str,
    },
    /// A filter's client data has a different number of values than required.
    InvalidFilterParameterCount {
        /// The filter whose parameter count is invalid.
        filter_id: u16,
        /// The required number of client-data values.
        expected: usize,
        /// The number of client-data values read.
        actual: usize,
    },
    /// A filter pipeline field exceeds its format limit.
    InvalidFilterPipelineField {
        /// The field whose value exceeds the limit.
        field: &'static str,
        /// The value read from the field.
        value: usize,
        /// The largest value the format permits for the field.
        maximum: usize,
    },
    /// The six reserved bytes in a version 1 Filter Pipeline header include a nonzero byte.
    InvalidFilterPipelineReservedBytes([u8; 6]),
    /// Invalid filter pipeline version.
    InvalidFilterPipelineVersion(u8),
    /// A Fixed Array data block's client ID differs from its header's.
    InvalidFixedArrayBlockClient {
        /// The client ID the header stores.
        expected: u8,
        /// The client ID the data block stores.
        actual: u8,
    },
    /// A Fixed Array data block's header address differs from the address of the header that
    /// points at it.
    InvalidFixedArrayBlockOwner {
        /// The address of the header.
        expected: u64,
        /// The header address the data block stores, in the coordinates of `expected`.
        actual: u64,
    },
    /// A reserved client ID in a Fixed Array header, 2 or more.
    InvalidFixedArrayClient(u8),
    /// A Fixed Array header's page bits, entry size, or entry count is out of range.
    ///
    /// The parser returns it for page bits of 64 or more, for a filtered entry size shorter than
    /// an address and a filter mask or with a chunk size wider than 8 bytes, and for an entry
    /// count that makes the data block longer than `u64::MAX` bytes.
    InvalidFixedArrayGeometry,
    /// A Fixed Array header that does not start with `FAHD`, or a data block that does not start
    /// with `FADB`.
    InvalidFixedArraySignature,
    /// A Fixed Array header or data block version other than 0, the only version the format
    /// defines.
    InvalidFixedArrayVersion(u8),
    /// A fixed-point bit range is empty or extends past the element width.
    InvalidFixedPointRange {
        /// The element size in bytes.
        size: u32,
        /// The first significant bit within the element.
        bit_offset: u16,
        /// The number of significant bits.
        bit_precision: u16,
    },
    /// A floating-point field is empty or extends outside the significant bit range.
    InvalidFloatingPointField {
        /// The field whose range is invalid.
        field: FloatingPointField,
        /// The field's first bit, counting from the least significant bit.
        location: u8,
        /// The field's size in bits.
        size: u8,
        /// The first significant bit within the element.
        bit_offset: u16,
        /// The number of significant bits.
        bit_precision: u16,
    },
    /// A floating-point bit range is empty or extends past the element width.
    InvalidFloatingPointRange {
        /// The element size in bytes.
        size: u32,
        /// The first significant bit within the element.
        bit_offset: u16,
        /// The number of significant bits.
        bit_precision: u16,
    },
    /// A fractal-heap block's stored offset differs from its position in the doubling table.
    InvalidFractalHeapBlockOffset {
        /// The block's expected offset in the heap's managed address space, in bytes.
        expected: u64,
        /// The block offset read from its prefix, in bytes.
        actual: u64,
    },
    /// A fractal-heap block's header address differs from the expected heap owner.
    InvalidFractalHeapBlockOwner {
        /// The owning heap header's base-relative address.
        expected: u64,
        /// The heap header's base-relative address read from the block prefix.
        actual: u64,
    },
    /// A fractal heap's doubling table, block extent, or filter metadata is invalid.
    InvalidFractalHeapGeometry,
    /// A managed or huge fractal heap ID has reserved bits set in its first byte.
    ///
    /// Contains the set bits in positions 0 through 3.
    InvalidFractalHeapIdFlags(u8),
    /// A supplied heap ID has a different length from the heap header's declared ID length.
    InvalidFractalHeapIdLength {
        /// The declared heap ID length in bytes.
        expected: usize,
        /// The supplied heap ID length in bytes.
        actual: usize,
    },
    /// Invalid fractal heap signature.
    InvalidFractalHeapSignature,
    /// Invalid fractal heap version.
    InvalidFractalHeapVersion(u8),
    /// A free-space manager block (`FSHD` or `FSSE`) is malformed or past the end of the file, or a
    /// free section is too large for a manager at the file's length width.
    ///
    /// The string describes the condition.
    InvalidFreeSpaceManager(String),
    /// A file free-space section has an unsupported class.
    InvalidFreeSpaceSectionClass {
        /// The start of the section record, in bytes from the start of the section list.
        offset: usize,
        /// The stored section class ID.
        class_id: u8,
    },
    /// The number of size groups is inconsistent with the number of sections.
    ///
    /// Both counts must be zero, or both must be positive with at most one group per section.
    InvalidFreeSpaceSectionCounts {
        /// The supplied number of section records.
        sections: u64,
        /// The supplied number of distinct section lengths.
        size_groups: u64,
    },
    /// A file free-space section group's count is zero or exceeds the remaining section count.
    InvalidFreeSpaceSectionGroupCount {
        /// The start of the group, in bytes from the start of the section list.
        offset: usize,
        /// The stored number of sections in the group.
        count: u64,
        /// The header's section count minus the sections read from earlier groups.
        remaining: u64,
    },
    /// A file free-space section group declares a section size of zero bytes.
    InvalidFreeSpaceSectionGroupSize {
        /// The start of the group, in bytes from the start of the section list.
        offset: usize,
    },
    /// A free-space section size is zero or exceeds the maximum for the length width.
    InvalidFreeSpaceSectionSize {
        /// The supplied section size in bytes.
        size: u64,
        /// The largest supported section size in bytes.
        maximum: u64,
    },
    /// The file free-space section sizes do not sum to the total in the manager header.
    InvalidFreeSpaceSectionSizeSum {
        /// The total free space in bytes from the manager header.
        expected: u64,
        /// The sum of the decoded section sizes in bytes.
        actual: Box<u128>,
    },
    /// Invalid global heap collection signature.
    InvalidGlobalHeapSignature,
    /// Invalid global heap version.
    InvalidGlobalHeapVersion(u8),
    /// Reserved bits are set in a Group Info message's flags byte.
    ///
    /// Contains the stored flags byte.
    InvalidGroupInfoFlags(u8),
    /// A Group Info message's byte count differs from the length required by its flags.
    InvalidGroupInfoLength {
        /// The required message length, in bytes.
        expected: usize,
        /// The supplied message length, in bytes.
        actual: usize,
    },
    /// A Group Info message's minimum dense link count exceeds its maximum compact count.
    InvalidGroupInfoThresholds {
        /// The stored maximum compact link count.
        max_compact: u16,
        /// The stored minimum dense link count.
        min_dense: u16,
    },
    /// A Group Info message has a version other than zero.
    ///
    /// Contains the stored version byte.
    InvalidGroupInfoVersion(u8),
    /// A version 0 or 1 superblock stores 0 in its "Group Leaf Node K" field. The field is
    /// defined in "Format Signature and Superblock" of the [format specification, version
    /// 4.0][spec], which requires a value greater than zero.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
    InvalidGroupLeafNodeK,
    /// Invalid heap ID type.
    InvalidHeapIdType(u8),
    /// A group header writer received inline links for a group with a dense link heap.
    InlineLinksWithDenseStorage {
        /// The heap's stored address.
        heap_address: u64,
    },
    /// Invalid data layout class.
    InvalidLayoutClass(u8),
    /// Invalid data layout version.
    InvalidLayoutVersion(u8),
    /// An Object Modification Time (Old) message or [`LegacyUtcTimestamp`](crate::LegacyUtcTimestamp)
    /// contains bytes outside `'0'..='9'` or an invalid UTC calendar date or time.
    ///
    /// The 14-byte ASCII UTC format (`YYYYMMDDhhmmss`) is defined in "The Object Modification
    /// Time (Old) Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_omodified
    InvalidLegacyModificationTime,
    /// Invalid length size (must be 2, 4, or 8).
    InvalidLengthSize(u8),
    /// A Link Info message stores a creation-order counter that exceeds the supported maximum.
    ///
    /// libhdf5 decodes the "Maximum Creation Index" field as a signed 64-bit integer and rejects
    /// negative values (`H5O__linfo_decode` in `H5Olinfo.c`, HDF5 2.2.0).
    InvalidLinkCreationOrderCounter {
        /// The stored creation-order counter.
        next: u64,
        /// The largest supported counter.
        maximum: u64,
    },
    /// A Link message sets reserved flag bits.
    ///
    /// Contains the complete flags byte.
    InvalidLinkFlags(u8),
    /// A Link Info message sets reserved bits in its flags byte.
    ///
    /// Contains the complete flags byte.
    InvalidLinkInfoFlags(u8),
    /// Invalid Link Info message version.
    InvalidLinkInfoVersion(u8),
    /// A link name is empty, equals `.`, or contains a NUL byte or `/`.
    ///
    /// Returned by [`LinkName::new`](crate::LinkName::new) and by builders and link writers
    /// that require one component of an object path. Contains the rejected name.
    InvalidLinkName(String),
    /// A Link message's name is empty, is `.`, or contains a NUL or slash.
    ///
    /// Contains the stored name bytes.
    InvalidLinkNameBytes(Vec<u8>),
    /// A symbolic target has an empty path, a NUL within its path, or an empty external filename.
    InvalidLinkTarget,
    /// Invalid link type code.
    InvalidLinkType(u8),
    /// Invalid Link message version.
    InvalidLinkVersion(u8),
    /// A Link Info message enables creation-order indexing without tracking creation order.
    ///
    /// Bit 1 of the Link Info flags requires bit 0 to be set. Both flags are defined in "The Link
    /// Info Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
    LinkCreationOrderIndexedWithoutTracking,
    /// The complete Link body length exceeds [`usize::MAX`].
    LinkMessageLengthOverflow,
    /// A prepared hard link's address width differs from its group's offset width.
    LinkOffsetWidthMismatch {
        /// The offset width retained by the group's Link Info, in bytes.
        group_width: u8,
        /// The width of the hard link's target address, in bytes.
        link_width: u8,
    },
    /// The supplemental records for a group header include Link, Link Info, Group Info, or
    /// Symbol Table.
    ///
    /// Contains the raw message type.
    QueuedGroupLinkMessage(u16),
    /// A link name in a group's local heap is not UTF-8. A version 1 group
    /// stores the names of its links in a local heap, defined in "Local Heaps"
    /// of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_localheap
    InvalidLocalHeapName {
        /// The name's offset within the heap's data segment.
        offset: u64,
        /// The decode failure.
        source: Utf8Error,
    },
    /// A link name offset at or past the end of the data segment of a group's local heap.
    InvalidLocalHeapNameOffset {
        /// The name's offset within the heap's data segment.
        offset: u64,
        /// The size of the data segment the heap header stores, in bytes.
        data_segment_size: u64,
    },
    /// Invalid local heap signature.
    InvalidLocalHeapSignature,
    /// Invalid local heap version.
    InvalidLocalHeapVersion(u8),
    /// A floating-point mantissa normalization code is reserved.
    ///
    /// Contains the reserved two-bit code.
    InvalidMantissaNormalization(u8),
    /// A finite dataspace maximum passed to [`MaxExtent::fixed`](crate::MaxExtent::fixed) equals [`u64::MAX`].
    InvalidMaxExtent,
    /// A time or bit-field datatype's significant bit range is empty or exceeds its element width.
    InvalidNumericBitRange {
        /// The datatype class code.
        class: u8,
        /// The element size in bytes.
        size: u32,
        /// The first significant bit within the element, or zero for a time datatype.
        bit_offset: u16,
        /// The number of significant bits.
        bit_precision: u16,
    },
    /// A fixed-point, time, or bit-field datatype has VAX byte order.
    InvalidNumericByteOrder {
        /// The datatype class code.
        class: u8,
        /// The byte order supplied for this class.
        byte_order: DatatypeByteOrder,
    },
    /// An object-header chunk cannot represent its records in the supplied length.
    InvalidObjectHeaderChunkLength {
        /// The zero-based chunk index, with chunk 0 first.
        index: usize,
        /// The complete chunk length in bytes, or zero for a missing chunk 0.
        length: u64,
    },
    /// A version 1 object-header message has a data size that is not a multiple of eight.
    ///
    /// Contains the declared message data size.
    InvalidObjectHeaderMessageSize(u16),
    /// Invalid object header signature.
    InvalidObjectHeaderSignature,
    /// Invalid object header version.
    InvalidObjectHeaderVersion(u8),
    /// An Object Modification Time message stores a version byte other than `1`.
    ///
    /// Contains the stored version byte. Version 1 is defined in "The Object Modification Time
    /// Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_mod
    InvalidObjectModificationTimeVersion(u8),
    /// An HDF5 object reference (`H5R_OBJECT`) is invalid or targets an unsupported object kind.
    ///
    /// Contains the stored base-relative address when it is zero, at or above the file's
    /// undefined address (`HADDR_UNDEF`), or when the object header at that address is not a
    /// group, dataset, or committed datatype.
    InvalidObjectReference(u64),
    /// Invalid offset size (must be 2, 4, or 8).
    InvalidOffsetSize(u8),
    /// An opaque datatype has nonzero reserved class bits.
    InvalidOpaqueReservedBits {
        /// The reserved bits, with bit 8 of the class bit field at bit 0.
        bits: u16,
    },
    /// A caller-supplied opaque tag contains a NUL byte.
    InvalidOpaqueTagByte {
        /// The byte offset within the logical tag.
        offset: usize,
        /// The invalid byte.
        byte: u8,
    },
    /// An opaque tag property has a recorded length that is not a multiple of eight.
    InvalidOpaqueTagLength {
        /// The recorded property length, in bytes.
        length: u8,
    },
    /// An opaque tag property contains a nonzero byte after its first NUL.
    InvalidOpaqueTagPadding {
        /// The byte offset within the tag property.
        offset: usize,
        /// The nonzero padding byte.
        byte: u8,
    },
    /// Invalid reference type.
    InvalidReferenceType(u8),
    /// A dataset region or row selection has an inverted or overflowing range.
    InvalidRegionRange {
        /// Zero-based index of the dimension.
        dimension: usize,
        /// Lower bound supplied by the caller.
        start: Bound<u64>,
        /// Upper bound supplied by the caller.
        end: Bound<u64>,
    },
    /// A scale-offset byte-order code is neither little endian nor big endian.
    InvalidScaleOffsetByteOrder {
        /// The encoded byte-order code.
        order: u32,
    },
    /// The element count of a scale-offset filter is zero.
    InvalidScaleOffsetElementCount {
        /// The recorded element count.
        count: u32,
    },
    /// A scale-offset element size is outside `1..=8` bytes.
    InvalidScaleOffsetElementSize {
        /// The recorded element size in bytes.
        size: u32,
    },
    /// A scale-offset fill-value availability flag is neither 0 nor 1.
    InvalidScaleOffsetFillAvailability {
        /// The encoded fill-value availability flag.
        value: u32,
    },
    /// The element size of a floating-point scale-offset filter is neither 4 nor 8 bytes.
    InvalidScaleOffsetFloatSize {
        /// The recorded element size in bytes.
        size: u32,
    },
    /// An integer scale-offset precision exceeds the element's bit width.
    InvalidScaleOffsetIntegerPrecision {
        /// The recorded minimum number of bits per element.
        bits: u32,
        /// The recorded element size in bytes.
        element_size: u32,
    },
    /// An integer scale-offset sign code is neither unsigned nor two's complement.
    InvalidScaleOffsetIntegerSign {
        /// The encoded integer sign code.
        sign: u32,
    },
    /// A scale-offset mode is incompatible with the scalar datatype class.
    InvalidScaleOffsetMode {
        /// The encoded scaling mode.
        mode: u32,
        /// The encoded scalar datatype class.
        class: u32,
    },
    /// Invalid shared message version.
    InvalidSharedMessageVersion(u8),
    /// The element size of a shuffle filter is zero.
    InvalidShuffleElementSize {
        /// The recorded element size in bytes.
        size: u32,
    },
    /// A soft link's target bytes are not valid UTF-8.
    InvalidSoftLinkEncoding {
        /// The UTF-8 decoding error.
        source: Utf8Error,
    },
    /// A soft link's target is empty or contains a null byte. Contains the target string.
    InvalidSoftLinkTarget(String),
    /// A shared-message index refers to a version 2 B-tree with a type other
    /// than shared-message index (type 7). Contains the B-tree type.
    InvalidSohmBTreeType(u8),
    /// A Shared Message Table message declares no indexes, or more than the
    /// eight the format allows. The count sizes the table's own read, so a
    /// wrong one reads neighbouring bytes as index headers.
    InvalidSohmIndexCount(u8),
    /// A shared-message index header declares a storage kind that is neither a
    /// list (0) nor a version 2 B-tree (1).
    InvalidSohmIndexKind(u8),
    /// A shared-message list index does not start with its `SMLI` signature.
    InvalidSohmListSignature,
    /// A shared-message index record identifies a storage location that is neither
    /// the heap (0) nor an object header (1).
    InvalidSohmRecordLocation(u8),
    /// The shared-message table does not start with its `SMTB` signature.
    InvalidSohmTableSignature,
    /// A file's shared-message table, or a Shared Message Table message identifying
    /// it, declares a version this format does not define.
    InvalidSohmTableVersion(u8),
    /// A space allocation time code that the format does not define.
    InvalidSpaceAllocationTime(u8),
    /// Invalid string padding type.
    InvalidStringPadding(u8),
    /// A symbol table entry has a cache type other than 0, 1, or 2. Contains the stored type.
    InvalidSymbolTableCacheType(u32),
    /// Invalid symbol table node signature.
    InvalidSymbolTableNodeSignature,
    /// A symbol table node stores more symbols than the 2K entries of a node, where K is the
    /// superblock's "Group Leaf Node K". The node is defined in "Group Symbol Table Nodes" of the
    /// [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_symboltable
    InvalidSymbolTableNodeSymbolCount {
        /// The number of symbols the node stores.
        symbols: u16,
        /// The number of entries in a node, twice the superblock's "Group Leaf Node K".
        capacity: u32,
    },
    /// Invalid symbol table node version.
    InvalidSymbolTableNodeVersion(u8),
    /// A userblock size is nonzero and either smaller than 512 bytes or not a power of two.
    ///
    /// Contains the rejected byte count.
    InvalidUserblockSize(u64),
    /// A variable-length datatype's class bit field has reserved bits set.
    ///
    /// Contains the set bits in positions 12 through 23 of the class bit field.
    InvalidVariableLengthReservedBits(u32),
    /// A variable-length sequence has nonzero string padding or character-set metadata.
    InvalidVariableLengthSequenceMetadata {
        /// The encoded padding code.
        padding: u8,
        /// The encoded character-set code.
        charset: u8,
    },
    /// A variable-length datatype descriptor has a size other than 10, 12, or 16 bytes.
    InvalidVariableLengthSize {
        /// The descriptor size from the datatype message header, in bytes.
        size: u32,
    },
    /// A variable-length datatype has a subtype other than sequence (0) or string (1).
    ///
    /// Contains the encoded subtype.
    InvalidVariableLengthSubtype(u8),
    /// The ZFP block budget is below one bit at the chunk's rank.
    InvalidZfpBitBudget {
        /// The rate's representation from [`f64::to_bits`].
        rate_bits: u64,
        /// The number of chunk dimensions.
        rank: u32,
    },
    /// A requested ZFP rate is outside the finite range greater than zero through 64.
    InvalidZfpRate {
        /// The rejected rate's representation from [`f64::to_bits`].
        rate_bits: u64,
    },
    /// A requested ZFP rate exceeds the dataset's scalar width.
    InvalidZfpRateForScalar {
        /// The rejected rate's representation from [`f64::to_bits`].
        rate_bits: u64,
        /// The scalar width in bits.
        scalar_bits: u32,
    },
    /// A length is too large for a length field of `length_size` bytes.
    LengthTooLarge {
        /// The length that does not fit the field.
        length: u64,
        /// The length field's width in bytes.
        length_size: u8,
    },
    /// The library-version bounds passed to `FileBuilder::with_libver_bounds`
    /// admit no format the writer produces. The writer supports the 1.8 and 1.10
    /// formats, so an upper bound older than 1.8, or one below the lower bound,
    /// is unsatisfiable. The fields hold the default format and the bounds as
    /// library-version labels.
    LibverBoundsUnsatisfiable {
        /// The library-version label of the format this crate writes by default.
        writes: &'static str,
        /// The lower bound.
        requested_low: &'static str,
        /// The upper bound.
        requested_high: &'static str,
    },
    /// The file's content needs a newer on-disk format than its library-version
    /// bounds allow. `content` identifies the feature that requires the newer
    /// format, and `needs` holds the required library-version label.
    LibverTooOldForContent {
        /// What in the file requires a newer format, e.g. `"a chunked dataset"`.
        content: &'static str,
        /// The library-version label of the format that content requires.
        needs: &'static str,
        /// The explicit upper bound's library-version label.
        writing: &'static str,
    },
    /// A dataset's storage extent differs from its logical byte length.
    ///
    /// The byte counts are independent of the host pointer width.
    LogicalDataSizeMismatch {
        /// The byte length implied by the dataspace and datatype.
        expected: u64,
        /// The declared storage extent or compact payload length, in bytes.
        actual: u64,
    },
    /// A dataset's shape requires a different byte count from the supplied data.
    ///
    /// The byte counts are independent of the host pointer width.
    LogicalShapeDataMismatch {
        /// The required byte count, saturated at [`u64::MAX`].
        expected: u64,
        /// The supplied data length, in bytes.
        actual: u64,
        /// The datatype's element size in bytes, used to report element counts.
        element_size: NonZeroU64,
    },
    /// The free space object of a global heap collection does not span the rest of the
    /// collection.
    MisplacedGlobalHeapFreeSpace {
        /// The physical address of the free space object's header.
        address: u64,
        /// The size the free space object stores, its header included, in bytes.
        size: u64,
        /// The physical address of the first byte past the collection.
        collection_end: u64,
    },
    /// An Attribute message record in an object tracking creation order omits its creation index.
    ///
    /// In a version 2 object header with flag bit 2 set, each header message record stores a
    /// `Creation Order` field, defined in "Version 2 Data Object Header Prefix" of the [format
    /// specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_prefix_two
    MissingAttributeCreationOrder,
    /// A dense object's Attribute Info message does not store a version 2 B-tree attribute
    /// creation-order index address.
    ///
    /// The Attribute Info message either omits creation-order indexing or stores the undefined
    /// address in its "Attribute Creation Order v2 B-tree Address" field, defined in "The
    /// Attribute Info Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
    MissingDenseAttributeCreationOrderIndex,
    /// A dense object's Attribute Info message does not store a version 2 B-tree attribute name
    /// index address.
    ///
    /// The Attribute Info message stores the undefined address in its "Attribute Name v2 B-tree
    /// Address" field, defined in "The Attribute Info Message" of the [format specification,
    /// version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
    MissingDenseAttributeNameIndex,
    /// A dense group's Link Info message does not store a version 2 B-tree link creation-order
    /// index address.
    ///
    /// The Link Info message enables creation-order indexing and stores a fractal heap address
    /// while its "Address of v2 B-tree for Creation Order Index" field stores the undefined
    /// address. Both fields are defined in "The Link Info Message" of the [format specification,
    /// version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
    MissingDenseLinkCreationOrderIndex,
    /// A dense group's Link Info message does not store a version 2 B-tree link name index address.
    ///
    /// The Link Info message stores a fractal heap address while its "Address of v2 B-tree for
    /// Name Index" field holds the undefined address. Both fields are defined in "The Link Info
    /// Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_linkinfo
    MissingDenseLinkNameIndex,
    /// A managed fractal-heap object has no allocated block at its heap offset.
    MissingFractalHeapBlock {
        /// The object's byte offset in the heap's managed address space.
        heap_offset: u64,
        /// The object's length in bytes.
        object_length: u64,
    },
    /// A Link message in a group that tracks creation order omits its Creation Order field.
    ///
    /// Defined in "The Link Message" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_link
    MissingLinkCreationOrder,
    /// A required property was omitted from a numeric datatype builder.
    MissingNumericDatatypeProperty {
        /// The datatype class code.
        class: u8,
        /// The required property that was omitted.
        property: NumericDatatypeProperty,
    },
    /// Maximum nesting/continuation depth exceeded (malformed data protection).
    NestingDepthExceeded,
    /// A numeric element in a file is wider than the 64-bit word the typed
    /// numeric readers model an element as.
    ///
    /// Typed numeric readers assemble an element from its leading eight bytes.
    /// They reject wider elements because those bytes hold only part of a value.
    /// Raw dataset reads remain available, and attribute datatype reads report
    /// the stored type.
    NumericElementTooWide {
        /// Storage width of one element, in bytes.
        size: usize,
    },
    /// The sum of the object-header chunk lengths differs from the supplied allocation length.
    ObjectHeaderAllocationLengthMismatch {
        /// The supplied allocation length in bytes.
        expected: u64,
        /// The sum of the complete chunk lengths in bytes.
        actual: u64,
    },
    /// Two complete version 2 object-header chunk allocations overlap.
    ///
    /// Chunk indexes count from zero in continuation order, beginning with chunk 0.
    ObjectHeaderChunkOverlap {
        /// The index of the first overlapping allocation in stored-address order.
        first: usize,
        /// The index of the overlapping allocation that follows it in stored-address order.
        second: usize,
    },
    /// An object-header message exceeds the version 2 object header's 2-byte
    /// message-size field. The whole-file writer reports the message type code
    /// and the serialized size. The in-place editor reports `Error::EditUnsupported`
    /// for the same condition. The limit is 65,535 bytes ([`u16::MAX`]).
    ObjectHeaderMessageTooLarge {
        /// The header message's type code (see the HDF5 message type table).
        message_type: u16,
        /// The message's serialized size in bytes.
        size: usize,
    },
    /// A typed replacement body has a different message type from the selected record.
    ObjectHeaderMessageTypeMismatch {
        /// The replacement body's message type code.
        expected: u16,
        /// The selected record's stored message type code.
        actual: u16,
    },
    /// A version 2 object header message type exceeds its one-byte field.
    ObjectHeaderMessageTypeTooLarge(u16),
    /// An object header does not describe a group.
    ///
    /// Resolving group entries requires a
    /// [`MessageType::SYMBOL_TABLE`](crate::MessageType::SYMBOL_TABLE),
    /// [`MessageType::LINK_INFO`](crate::MessageType::LINK_INFO), or
    /// [`MessageType::LINK`](crate::MessageType::LINK) message in the object header.
    ObjectHeaderNotAGroup,
    /// Address or size arithmetic exceeded the range of its integer type.
    OffsetOverflow {
        /// First operand (typically the base offset/address).
        offset: u64,
        /// Second operand (typically the length/size).
        length: u64,
    },
    /// An opaque tag exceeds the logical-length limit.
    OpaqueTagTooLong {
        /// The logical tag length, in bytes.
        length: usize,
    },
    /// Two floating-point fields occupy at least one common bit.
    OverlappingFloatingPointFields {
        /// The first field in the overlapping pair.
        first: FloatingPointField,
        /// The first field's starting bit, counting from the least significant bit.
        first_location: u8,
        /// The first field's size in bits.
        first_size: u8,
        /// The second field in the overlapping pair.
        second: FloatingPointField,
        /// The second field's starting bit, counting from the least significant bit.
        second_location: u8,
        /// The second field's size in bits.
        second_size: u8,
    },
    /// A dataset stored contiguous is set to skip the filter pipeline for its partial edge
    /// chunks, which only a chunked layout has.
    PartialEdgeSkipRequiresChunking,
    /// Path not found during group traversal.
    PathNotFound(String),
    /// Object or dataset-region reference creation requires eight-byte addresses.
    ReferenceWidthUnsupported {
        /// The selected address width in bytes.
        offset_size: u8,
    },
    /// A dataset region extends past a dimension's current extent.
    RegionOutOfBounds {
        /// Zero-based index of the dimension.
        dimension: usize,
        /// Requested starting coordinate in that dimension.
        start: u64,
        /// Requested number of elements in that dimension.
        count: u64,
        /// Current extent of that dimension.
        extent: u64,
    },
    /// A dataset region has a different number of coordinates from the dataset's rank.
    RegionRankMismatch {
        /// Number of dataset dimensions.
        rank: usize,
        /// Number of starting coordinates supplied by the caller.
        start: usize,
        /// Number of element counts supplied by the caller.
        count: usize,
    },
    /// A dataset region has a different number of strides from the dataset's rank.
    RegionStrideRankMismatch {
        /// Number of dataset dimensions.
        rank: usize,
        /// Number of strides supplied by the caller.
        stride: usize,
    },
    /// A read or traversal requires more resources than the caller permits.
    ResourceLimit {
        /// The caller's maximum count for the resource.
        limit: u64,
        /// The count required by the operation.
        required: u64,
    },
    /// Serialization error.
    SerializationError(String),
    /// The dataset's element count implied by its shape does not match the
    /// amount of data supplied (`shape.product() * element_size != data.len()`).
    ShapeDataMismatch {
        /// Number of data bytes the shape requires (`product(shape) * element_size`).
        expected: usize,
        /// Number of data bytes actually supplied.
        actual: usize,
        /// Size in bytes of one element (the dataset's datatype size), used to
        /// report the mismatch in elements as well as bytes. Non-zero by type,
        /// so the division in the message is well defined.
        element_size: NonZeroUsize,
    },
    /// An inline object header message has the shared-message flag set.
    SharedFlagForInlineMessage {
        /// The inline body's message type.
        message_type: u16,
        /// The complete record flags byte.
        flags: u8,
    },
    /// A record that holds a shared message reference sets the flag that forbids sharing.
    SharedMessageForbidsSharing {
        /// The record's message type.
        message_type: u16,
        /// The flags the caller passed for the record.
        flags: u8,
    },
    /// A shared message reference identifies an object header without a message
    /// of the referenced type.
    SharedMessageMissing {
        /// Address of the object header identified by the reference.
        object_header_address: u64,
        /// Raw type ID of the message the reference stood in for.
        message_type: u16,
    },
    /// The HDF5 magic signature was not found at any valid offset.
    SignatureNotFound,
    /// Path resolution would exceed the maximum number of soft link traversals.
    SoftLinkTraversalLimit {
        /// The root-relative path of the link at which resolution stopped.
        path: String,
        /// The maximum number of soft links followed during one resolution.
        limit: u32,
    },
    /// A message body references the shared-message heap without a matching
    /// index that covers its type and has an allocated heap. Contains the raw
    /// type ID of the referenced message.
    SohmIndexMissing(u16),
    /// A random-access byte source failed to supply bytes.
    ///
    /// The string describes the backend-specific failure.
    Source(String),
    /// A strided dataset region extends past a dimension's current extent.
    StridedRegionOutOfBounds {
        /// Zero-based index of the dimension.
        dimension: usize,
        /// Requested starting coordinate in that dimension.
        start: u64,
        /// Requested number of elements in that dimension.
        count: u64,
        /// Requested element stride in that dimension.
        stride: u64,
        /// Current extent of that dimension.
        extent: u64,
    },
    /// The status flags exceed the one-byte field of a version 2 or 3 superblock.
    SuperblockStatusFlagsTooWide {
        /// The flags that exceed the field width.
        bits: u32,
    },
    /// The system clock is unavailable when recording tracked object timestamps.
    TimestampClockUnavailable,
    /// A tiny object's payload exceeds the space after the ID prefix.
    TinyHeapIdPayloadExceedsCapacity {
        /// The supplied payload length in bytes.
        length: usize,
        /// The space after the ID prefix in bytes.
        capacity: usize,
    },
    /// A tiny object's payload exceeds the length field's limit.
    TinyHeapIdPayloadLengthTooLarge {
        /// The supplied payload length in bytes.
        length: usize,
        /// The maximum payload length representable by the length field, in bytes.
        maximum: usize,
    },
    /// The declared heap ID width is less than two bytes, the minimum for a tiny object.
    TinyHeapIdWidthTooSmall(u16),
    /// A complete metadata value occupies only the first part of its frame.
    TrailingMetadataBytes {
        /// The number of bytes read for the value.
        consumed: usize,
        /// The length of the supplied frame in bytes.
        frame_len: usize,
    },
    /// The physical file is shorter than its recorded end-of-file position after relocation.
    TruncatedFile {
        /// The physical end-of-file position derived from the superblock and signature location.
        expected_eof: u64,
        /// The physical backing-store length in bytes.
        actual_len: u64,
    },
    /// Type mismatch when reading data.
    TypeMismatch {
        /// Expected type description.
        expected: &'static str,
        /// Actual type description.
        actual: &'static str,
    },
    /// A requested global heap capacity is not a multiple of the required byte alignment.
    UnalignedGlobalHeapCapacity {
        /// The capacity passed to preparation, in bytes.
        capacity: u64,
        /// The required collection alignment in bytes.
        alignment: u64,
    },
    /// The size of a global heap collection is not a multiple of 8 bytes.
    UnalignedGlobalHeapCollection {
        /// The physical address of the collection.
        collection_address: u64,
        /// The collection size its header stores, in bytes.
        size: u64,
    },
    /// An Object Header Continuation message stores the undefined address, all bits set, as the
    /// address of its continuation block.
    UndefinedContinuationAddress,
    /// A local heap header stores the undefined address, all bits set, as the address of its data
    /// segment.
    UndefinedLocalHeapDataSegment,
    /// A byte buffer is shorter than required.
    UnexpectedEof {
        /// The required length or end position within the buffer, in bytes.
        expected: usize,
        /// The available buffer length in bytes.
        available: usize,
    },
    /// A huge-object tracker has an unexpected B-tree type or record size.
    UnexpectedHugeObjectBTree {
        /// The record type the B-tree declares.
        tree_type: u8,
        /// The declared record size or supplied record length, in bytes.
        record_size: usize,
        /// The expected encoded record length in bytes.
        required: usize,
    },
    /// A read or write requires bytes past the source's extent.
    ///
    /// Both positions are measured from the same source origin and retain their full
    /// [`u64`] range on every platform.
    UnexpectedSourceEof {
        /// The exclusive end position required by the request, in bytes.
        expected: u64,
        /// The source's extent in bytes.
        available: u64,
    },
    /// Occurs when a path does not identify a committed datatype in the file being written.
    UnknownCommittedDatatype(String),
    /// The dataset's Fill Value message could not be parsed, and a read needed
    /// it: part of the dataset's storage was never allocated, so what those
    /// elements read as is undetermined. A dataset whose storage is fully
    /// allocated reads normally regardless of this message.
    UnreadableFillValue,
    /// A shared-message reference could not be resolved without access to its source file.
    ///
    /// Contains the raw type ID of the referenced message.
    UnresolvedSharedMessage(u16),
    /// A native complex datatype is heterogeneous or uses a form other than rectangular.
    UnsupportedComplexForm {
        /// Whether the homogeneous flag is set.
        homogeneous: bool,
        /// The encoded form: rectangular (0), polar (1), exponential (2), or reserved (3).
        form: u8,
    },
    /// A version 1 compound member has a nonzero dimension permutation.
    ///
    /// Contains the raw permutation field.
    UnsupportedCompoundV1Permutation(u32),
    /// A deprecated variant for a version 1 dataspace whose stored permutation index differs from
    /// its dimension number.
    ///
    /// Version 1 permutation indices are read and do not affect the shape.
    #[deprecated(note = "no read path produces this variant")]
    UnsupportedDataspacePermutation {
        /// The first zero-based dimension whose stored index differs from its position.
        dimension: u8,
        /// The permutation index stored for that dimension.
        index: u64,
    },
    /// A dataset's element bytes live in files outside this one
    /// (`H5Pset_external`, the External Data Files header message). Its layout
    /// message is contiguous with an undefined data address, the same encoding
    /// used by an unwritten dataset. The reader rejects external storage because
    /// it cannot follow the external files.
    UnsupportedExternalStorage,
    /// Unsupported File Space Info message version: the parser reads versions 0 and 1.
    UnsupportedFileSpaceInfoVersion(u8),
    /// A Fill Value message (`0x0005`) has an on-disk version this crate does
    /// not recognize (only 1, 2, and 3 are defined). The payload is the version
    /// byte found.
    UnsupportedFillValueVersion(u8),
    /// A filter in a pipeline has no available encoder or decoder.
    UnsupportedFilter {
        /// The identifier of the unsupported filter.
        id: FilterId,
        /// The filter name recorded in the pipeline message, if present.
        name: Option<String>,
    },
    /// A filtered fractal heap holds an object or structure that this crate does not decode or
    /// encode, such as a huge object.
    UnsupportedFilteredHeapObject,
    /// Numeric decoding requires IEEE 754 binary32 or binary64, with matching element size.
    UnsupportedFloatingPointLayout {
        /// The element size in bytes.
        size: usize,
        /// The stored floating-point bit fields.
        layout: FloatingPointLayout,
    },
    /// A fractal heap ID has a version other than 0.
    ///
    /// Contains the version read from bits 6 and 7 of its first byte.
    UnsupportedFractalHeapIdVersion(u8),
    /// Unknown message type that is marked as must-understand.
    UnsupportedMessage(u16),
    /// A serialized free-space section class is unsupported for its manager client.
    ///
    /// Fractal-heap classes 2 and 3 are defined in "Free-space Index" of the [format
    /// specification, version 4.0][spec]. Parsing supports their reconstructed geometry.
    /// Serialized records of these classes and reserved classes report this error.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
    UnsupportedSerializedSectionClass {
        /// The client identifier read from the free-space manager header.
        client_id: u8,
        /// The unsupported class identifier read from the serialized section record.
        class_id: u8,
    },
    /// A message body references the shared object header message (SOHM) heap,
    /// but parsing lacks a shared-message table. The superblock extension may
    /// omit the table, the table may be unreadable, or the caller may parse a
    /// message body without its file. A committed (`H5Tcommit`) datatype
    /// references another object header and is resolved separately.
    UnsupportedSohmReference,
    /// Numeric decoding does not support VAX byte order.
    UnsupportedVaxByteOrder,
    /// The superblock version is not supported.
    UnsupportedVersion(u8),
    /// A dataset uses the Virtual (VDS) data layout, which maps its elements to
    /// regions of other datasets, possibly in other files. The reader rejects a
    /// dataset whose virtual mappings it cannot resolve.
    UnsupportedVirtualLayout,
    /// ZFP filter configuration is invalid (e.g. missing element type, rank out of range).
    UnsupportedZfp(String),
    /// A link name in a group's local heap has no NUL terminator before the end of the data
    /// segment.
    UnterminatedLocalHeapName {
        /// The name's offset within the heap's data segment.
        offset: u64,
    },
    /// More userblock content was supplied than the userblock region holds. The
    /// overflow would displace the superblock, so the writer rejects the content.
    UserblockContentTooLarge {
        /// Bytes supplied.
        content: u64,
        /// Bytes the userblock region holds.
        userblock: u64,
    },
    /// A paged file-space strategy was requested alongside a userblock that is
    /// not a whole number of pages. File-space pages are measured from the file
    /// base, so the two boundaries coincide only when the userblock divides by
    /// the page size: `(userblock bytes, page size)`.
    UserblockNotPageAligned(u64, u64),
    /// An integer exceeds the range of a host-sized target type.
    ///
    /// On a 32-bit host, a conversion to [`usize`] reports this error for values above
    /// [`u32::MAX`].
    ValueTooLargeForPlatform {
        /// The original value before conversion.
        value: u64,
        /// The host-sized target type, such as `"usize"`.
        target: &'static str,
    },
    /// An integer exceeds the range of a fixed-width target type.
    ///
    /// The limit is independent of the host pointer width.
    ValueTooLargeForRepresentation {
        /// The original value before conversion.
        value: u64,
        /// The fixed-width target type, such as `"u32"`.
        target: &'static str,
    },
    /// A variable-length read exceeded its configured payload-byte limit.
    VariableLengthByteLimitExceeded {
        /// Maximum number of payload bytes permitted by the caller.
        limit: usize,
        /// Number of payload bytes required by the selected data.
        required: u64,
    },
    /// A variable-length read exceeded its configured element limit.
    VariableLengthElementLimitExceeded {
        /// Maximum number of elements permitted by the caller.
        limit: usize,
        /// Number of elements present in the selected data.
        actual: u64,
    },
    /// Variable-length data providers require eight-byte addresses.
    VariableLengthProviderUnsupported {
        /// The selected address width in bytes.
        offset_size: u8,
    },
    /// Variable-length data error.
    VlDataError(String),
    /// A reference belongs to an independently constructed layout.
    WrongLayout,
    /// A B-tree K Values message stores zero in a K field.
    ZeroBTreeKValue {
        /// The offset of the K field from the start of the message body, in bytes.
        field_offset: usize,
    },
    /// A caller passed zero as the declared width of a fixed-width string.
    ///
    /// HDF5 string datatypes require a positive width. Explicitly sized dataset
    /// and attribute strings can report this error. A width derived from empty
    /// values is one byte.
    ZeroFixedStringWidth,
    /// A dataset region has a zero stride along a dimension.
    ZeroRegionStride {
        /// Zero-based index of the dimension.
        dimension: usize,
    },
    /// A parsed datatype occupies zero bytes per element.
    ZeroSizedDatatype {
        /// The type class that declared it.
        class: u8,
    },
}

/// The maximum serialized size of an object header message in bytes, matching the 2-byte
/// message-size field ([`u16::MAX`]).
///
/// Workspace crates import this constant from the hidden `__private` module, outside the supported
/// public API.
pub const OBJECT_HEADER_MESSAGE_MAX: usize = u16::MAX as usize;

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ResourceLimit { limit, required } => {
                write!(f, "resource requires {required}, above limit {limit}")
            }
            Self::WrongLayout => write!(f, "reference belongs to another layout"),
            Self::DecodedSizeLimitExceeded {
                expected_decoded_size,
                filter_id,
                output_limit,
                minimum_output_size,
            } => write!(
                f,
                "filter {filter_id} output needs at least {minimum_output_size} bytes, above limit {output_limit} for a payload expected to decode to {expected_decoded_size} bytes"
            ),
            Self::DecodedSizeMismatch { expected, actual } => {
                write!(f, "decoded payload has {actual} bytes, expected {expected}")
            }
            Self::InvalidZfpBitBudget { rate_bits, rank } => write!(
                f,
                "ZFP rate {} gives zero bits per {rank}D block",
                f64::from_bits(*rate_bits)
            ),
            Self::InvalidZfpRate { rate_bits } => write!(
                f,
                "ZFP rate {} is outside the finite range (0, 64]",
                f64::from_bits(*rate_bits)
            ),
            Self::InvalidZfpRateForScalar {
                rate_bits,
                scalar_bits,
            } => write!(
                f,
                "ZFP rate {} exceeds the {scalar_bits}-bit scalar width",
                f64::from_bits(*rate_bits)
            ),
            Self::ReferenceWidthUnsupported { offset_size } => write!(
                f,
                "object and dataset-region reference creation does not support {offset_size}-byte offsets"
            ),
            Self::RegionOutOfBounds {
                dimension,
                start,
                count,
                extent,
            } => write!(
                f,
                "region dimension {dimension} starts at {start} with count {count}, beyond extent {extent}"
            ),
            Self::RegionRankMismatch { rank, start, count } => write!(
                f,
                "region rank {rank} requires {rank} starts and counts, got {start} starts and {count} counts"
            ),
            Self::RegionStrideRankMismatch { rank, stride } => write!(
                f,
                "region rank {rank} requires {rank} strides, got {stride}"
            ),
            Self::StridedRegionOutOfBounds {
                dimension,
                start,
                count,
                stride,
                extent,
            } => write!(
                f,
                "region dimension {dimension} starts at {start} with count {count} and stride {stride}, beyond extent {extent}"
            ),
            Self::ZeroRegionStride { dimension } => {
                write!(f, "region dimension {dimension} has zero stride")
            }

            Self::FileRegionLengthMismatch {
                range_length,
                bytes_length,
            } => write!(
                f,
                "file region length is {range_length} bytes, supplied buffer has {bytes_length} bytes"
            ),
            Self::InsufficientRegion {
                required_start,
                required_length,
                provided_start,
                provided_length,
            } => write!(
                f,
                "required file range at {required_start} with length {required_length} is outside \
                 supplied region at {provided_start} with length {provided_length}"
            ),
            Self::SignatureNotFound => {
                write!(f, "HDF5 signature not found at any valid offset")
            }
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported superblock version: {v}")
            }
            Self::TrailingMetadataBytes {
                consumed,
                frame_len,
            } => {
                write!(
                    f,
                    "metadata occupies {consumed} bytes of a {frame_len}-byte frame"
                )
            }
            Self::TruncatedFile {
                expected_eof,
                actual_len,
            } => write!(
                f,
                "truncated file: recorded EOF is {expected_eof}, physical length is {actual_len}"
            ),
            Self::MissingAttributeCreationOrder => {
                write!(
                    f,
                    "attribute in an object tracking creation order has no creation order"
                )
            }
            Self::MissingDenseAttributeCreationOrderIndex => {
                write!(
                    f,
                    "Attribute Info message for dense attributes has no version 2 B-tree attribute creation-order index address"
                )
            }
            Self::MissingDenseAttributeNameIndex => {
                write!(
                    f,
                    "Attribute Info message for dense attributes has no version 2 B-tree attribute name index address"
                )
            }
            Self::MissingDenseLinkCreationOrderIndex => {
                write!(
                    f,
                    "dense group Link Info message has no version 2 B-tree link creation-order index address"
                )
            }
            Self::MissingDenseLinkNameIndex => {
                write!(
                    f,
                    "dense group Link Info message has no version 2 B-tree link name index address"
                )
            }
            Self::MissingFractalHeapBlock {
                heap_offset,
                object_length,
            } => write!(
                f,
                "no allocated fractal heap block contains object at heap offset {heap_offset} with length {object_length}"
            ),
            Self::MissingLinkCreationOrder => {
                write!(
                    f,
                    "link in a group tracking creation order has no creation order"
                )
            }
            Self::MissingNumericDatatypeProperty { class, property } => {
                write!(f, "datatype class {class} requires the {property} property")
            }
            Self::UnexpectedSourceEof {
                expected,
                available,
            } => write!(
                f,
                "unexpected source EOF: need end position {expected}, source extent is {available}"
            ),
            Self::UnexpectedEof {
                expected,
                available,
            } => {
                write!(f, "unexpected EOF: need {expected} bytes, have {available}")
            }
            Self::InvalidOffsetSize(s) => {
                write!(f, "invalid offset size: {s} (must be 2, 4, or 8)")
            }
            Self::InvalidLengthSize(s) => {
                write!(f, "invalid length size: {s} (must be 2, 4, or 8)")
            }
            Self::AddressTooLarge {
                address,
                offset_size,
            } => {
                write!(
                    f,
                    "address {address:#x} does not fit a {offset_size}-byte address field"
                )
            }
            Self::DefinedAddressIsUndefined {
                address,
                offset_size,
            } => {
                write!(
                    f,
                    "defined address {address:#x} equals the undefined sentinel for a {offset_size}-byte address field"
                )
            }
            Self::LengthTooLarge {
                length,
                length_size,
            } => {
                write!(
                    f,
                    "length {length} does not fit a {length_size}-byte length field"
                )
            }
            Self::InvalidObjectHeaderChunkLength { index, length } => {
                write!(
                    f,
                    "object-header chunk {index} cannot represent its records in {length} bytes"
                )
            }
            Self::ObjectHeaderAllocationLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "object-header chunks cover {actual} bytes, expected {expected}"
                )
            }
            Self::ObjectHeaderChunkOverlap { first, second } => {
                write!(f, "object-header chunks {first} and {second} overlap")
            }
            Self::InvalidObjectHeaderSignature => {
                write!(f, "invalid object header signature")
            }
            Self::InvalidObjectHeaderVersion(v) => {
                write!(f, "invalid object header version: {v}")
            }
            Self::InvalidObjectModificationTimeVersion(v) => {
                write!(f, "invalid Object Modification Time message version: {v}")
            }
            Self::InvalidLegacyModificationTime => {
                write!(f, "invalid legacy Object Modification Time message")
            }
            Self::DuplicateObjectModificationTime => {
                write!(f, "duplicate Object Modification Time message")
            }
            Self::ConflictingObjectTimestamps => {
                write!(
                    f,
                    "object header stores both version 2 prefix timestamps and a legacy \
                     modification time message"
                )
            }
            Self::TimestampClockUnavailable => {
                write!(
                    f,
                    "system clock is unavailable for tracked object timestamps"
                )
            }
            Self::InvalidObjectHeaderMessageSize(size) => {
                write!(
                    f,
                    "invalid version 1 object-header message size {size}: size must be a multiple of eight"
                )
            }
            Self::UndefinedContinuationAddress => {
                write!(
                    f,
                    "object header continuation message stores the undefined address"
                )
            }
            Self::UnsupportedMessage(id) => {
                write!(
                    f,
                    "unsupported message type {id:#06x} marked as must-understand"
                )
            }
            Self::InvalidOpaqueReservedBits { bits } => {
                write!(f, "opaque datatype has reserved bits {bits:#06x}")
            }
            Self::InvalidOpaqueTagByte { offset, byte } => {
                write!(
                    f,
                    "opaque tag has invalid byte {byte:#04x} at offset {offset}"
                )
            }
            Self::InvalidOpaqueTagLength { length } => {
                write!(
                    f,
                    "opaque tag property length {length} is not a multiple of eight"
                )
            }
            Self::InvalidOpaqueTagPadding { offset, byte } => {
                write!(
                    f,
                    "opaque tag padding has nonzero byte {byte:#04x} at offset {offset}"
                )
            }
            Self::OpaqueTagTooLong { length } => {
                write!(f, "opaque tag length {length} exceeds 247 bytes")
            }
            Self::InvalidDatatypeClass(c) => {
                write!(f, "invalid datatype class: {c}")
            }
            Self::ComplexSizeOverflow { component_size } => {
                write!(
                    f,
                    "complex component size {component_size} exceeds half the datatype size limit"
                )
            }
            Self::InvalidComplexFlags(flags) => {
                write!(f, "complex datatype has reserved flags {flags:#08x}")
            }
            Self::InvalidComplexParent { class } => {
                write!(
                    f,
                    "complex parent datatype has class {class}, expected floating-point"
                )
            }
            Self::InvalidComplexParentFlags { version, flags } => {
                write!(
                    f,
                    "complex parent datatype version {version} has reserved flags {flags:#08x}"
                )
            }
            Self::InvalidComplexSize {
                size,
                component_size,
            } => {
                write!(
                    f,
                    "complex datatype size {size} differs from twice its component size {component_size}"
                )
            }
            Self::UnsupportedComplexForm { homogeneous, form } => {
                write!(
                    f,
                    "unsupported complex datatype form {form} with homogeneous={homogeneous}"
                )
            }
            Self::InvalidDatatypeFlags {
                class,
                version,
                flags,
            } => {
                write!(
                    f,
                    "invalid datatype flags {flags:#08x} for class {class} version {version}"
                )
            }
            Self::DatatypeMemberNameContainsNul { index } => {
                write!(
                    f,
                    "datatype member name contains a NUL byte at index {index}"
                )
            }
            Self::InvalidDatatypeMessageVersion(version) => {
                write!(f, "invalid datatype message version {version}")
            }
            Self::DatatypeChildVersion {
                class,
                version,
                child_version,
            } => {
                write!(
                    f,
                    "datatype class {class} version {version} is below child version {child_version}"
                )
            }
            Self::InvalidDatatypeSize {
                class,
                size,
                expected,
            } => {
                write!(
                    f,
                    "datatype class {class} size {size} differs from its property size {expected}"
                )
            }
            Self::InvalidDatatypeVersion { class, version } => {
                write!(f, "invalid datatype version {version} for class {class}")
            }
            Self::ZeroSizedDatatype { class } => {
                write!(
                    f,
                    "datatype class {class} declares a zero-byte element size"
                )
            }
            Self::InvalidStringPadding(p) => {
                write!(f, "invalid string padding type: {p}")
            }
            Self::InvalidCharacterSet(c) => {
                write!(f, "invalid character set: {c}")
            }
            Self::InvalidByteOrder(b) => {
                write!(f, "invalid byte order: {b}")
            }
            Self::InvalidReferenceType(r) => {
                write!(f, "invalid reference type: {r}")
            }
            Self::InvalidRegionRange {
                dimension,
                start,
                end,
            } => {
                write!(f, "region dimension {dimension} has invalid range ")?;
                write_region_range(f, *start, *end)
            }
            Self::InvalidFileSpaceStrategy(s) => {
                write!(f, "invalid file-space strategy code: {s}")
            }
            Self::UnsupportedFileSpaceInfoVersion(v) => {
                write!(f, "unsupported File Space Info message version: {v}")
            }
            Self::InvalidFileSpacePageSize(p) => {
                write!(
                    f,
                    "invalid file-space page size {p}: must be from {} to {} bytes",
                    FileSpacePageSize::MIN.get(),
                    FileSpacePageSize::MAX.get(),
                )
            }
            Self::InvalidFillTime(t) => {
                write!(f, "invalid fill value write time: {t}")
            }
            Self::InvalidFillValueDefined(d) => {
                write!(f, "invalid fill value defined indicator: {d}")
            }
            Self::InvalidFillValueFlags(flags) => {
                write!(f, "invalid fill value flags: {flags:#04x}")
            }
            Self::InvalidFillValueMessageType(t) => {
                write!(f, "invalid message type for fill value: {t:#06x}")
            }
            Self::UserblockNotPageAligned(userblock, page_size) => {
                write!(
                    f,
                    "userblock of {userblock} bytes is not a whole number of {page_size}-byte \
                     file-space pages: a paged file measures its pages from the file base, so \
                     the userblock must be a multiple of the page size (or zero)"
                )
            }
            Self::InvalidUserblockSize(size) => {
                write!(
                    f,
                    "invalid userblock size {size}: must be zero or a power of two >= 512"
                )
            }
            Self::UserblockContentTooLarge { content, userblock } => {
                write!(
                    f,
                    "{content} bytes of userblock content do not fit a userblock of {userblock} \
                     bytes"
                )
            }
            Self::UnsupportedSerializedSectionClass {
                client_id,
                class_id,
            } => {
                write!(
                    f,
                    "unsupported serialized free-space section class {class_id} for client {client_id}"
                )
            }
            Self::InvalidFreeSpaceManager(reason) => {
                write!(f, "invalid free-space manager: {reason}")
            }
            Self::FreeSpaceSectionListAllocationTooSmall {
                required,
                allocated,
            } => write!(
                f,
                "the section list uses {required} bytes, more than the {allocated} bytes allocated to it"
            ),
            Self::FreeSpaceSectionSizeOverflow { total, size } => write!(
                f,
                "adding a free section of {size} bytes to {total} tracked bytes exceeds the 8-byte total space field"
            ),
            Self::InvalidFreeSpaceSectionClass { offset, class_id } => write!(
                f,
                "unsupported file free-space section class {class_id} at byte {offset} of the section list"
            ),
            Self::InvalidFreeSpaceSectionCounts {
                sections,
                size_groups,
            } => {
                write!(
                    f,
                    "a section list with {sections} sections cannot have {size_groups} size groups"
                )
            }
            Self::InvalidFreeSpaceSectionGroupCount {
                offset,
                count,
                remaining,
            } => write!(
                f,
                "a free-space section group at byte {offset} has {count} records, \
                 outside the range 1 to {remaining}"
            ),
            Self::InvalidFreeSpaceSectionGroupSize { offset } => {
                write!(
                    f,
                    "a free-space section group at byte {offset} has zero section size"
                )
            }
            Self::InvalidFreeSpaceSectionSize { size, maximum } => write!(
                f,
                "free-space section size {size} is outside the range 1..={maximum} bytes"
            ),
            Self::InvalidFreeSpaceSectionSizeSum { expected, actual } => write!(
                f,
                "the free-space section sizes sum to {actual} bytes, expected {expected}"
            ),
            Self::DuplicateEnumMemberName(name) => {
                write!(f, "duplicate enumeration member name {name:?}")
            }
            Self::DuplicateEnumMemberValue { first, second } => write!(
                f,
                "enumeration members {first:?} and {second:?} have the same stored value"
            ),
            Self::EmptyEnumMemberName { index } => {
                write!(f, "enumeration member {index} has an empty name")
            }
            Self::InvalidEnumerationMemberCount { count } => {
                write!(f, "invalid enumeration member count {count}")
            }
            Self::EnumBaseNotInteger => {
                write!(
                    f,
                    "an enumeration's base type must be an integer (fixed-point) type"
                )
            }
            Self::EnumBaseOffsetWidthMismatch {
                source_offset_size,
                destination_offset_size,
            } => write!(
                f,
                "cannot write enumeration values with {source_offset_size}-byte base datatype \
                 offsets to a destination that uses {destination_offset_size}-byte offsets"
            ),
            Self::EnumBaseSizeMismatch { size, base_size } => write!(
                f,
                "enumeration element size {size} differs from its {base_size}-byte base type"
            ),
            Self::EnumMemberValueSize(name, expected, actual) => {
                write!(
                    f,
                    "enumeration member {name:?} has a {actual}-byte value, but its base type is \
                     {expected} bytes"
                )
            }
            Self::EnumMemberValueRange(name, value, size) => {
                write!(
                    f,
                    "enumeration member {name:?} value {value} does not fit in its \
                     {size}-byte base type"
                )
            }
            Self::CompoundArraySizeOverflow { size, extent } => write!(
                f,
                "compound member array size {size} times extent {extent} exceeds u32"
            ),
            Self::InvalidArrayRank { rank } => {
                write!(f, "invalid array datatype rank {rank}")
            }
            Self::InvalidCompoundV1Extent { dimension } => write!(
                f,
                "version 1 compound member dimension {dimension} has zero extent"
            ),
            Self::InvalidCompoundV1Rank(rank) => {
                write!(f, "version 1 compound member rank {rank} exceeds four")
            }
            Self::InvalidCompoundV1ReservedByte { offset, byte } => write!(
                f,
                "version 1 compound member has reserved byte {byte:#04x} at byte {offset}"
            ),
            #[expect(
                deprecated,
                reason = "the display implementation formats every FormatError variant"
            )]
            Self::UnsupportedDataspacePermutation { dimension, index } => write!(
                f,
                "unsupported dataspace permutation index {index} for dimension {dimension}"
            ),
            Self::UnsupportedCompoundV1Permutation(permutation) => write!(
                f,
                "version 1 compound member has unsupported permutation {permutation:#x}"
            ),
            Self::InvalidCompoundMemberCount { count } => {
                write!(f, "invalid compound datatype member count {count}")
            }
            Self::InvalidCompoundSize => {
                write!(f, "compound datatype size must be greater than zero")
            }
            Self::EmptyCompoundType => {
                write!(f, "compound datatype must contain at least one field")
            }
            Self::DuplicateCompoundField(name) => {
                write!(f, "duplicate compound field name: {name:?}")
            }
            Self::CompoundFieldOutOfBounds {
                name,
                offset,
                field_size,
                compound_size,
            } => {
                write!(
                    f,
                    "compound field {name:?} at offset {offset} with size {field_size} \
                     exceeds compound size {compound_size}"
                )
            }
            Self::CompoundFieldOverlap { first, second } => {
                write!(f, "compound fields {first:?} and {second:?} overlap")
            }
            Self::CompoundFieldMissing(name) => {
                write!(f, "compound field {name:?} is missing")
            }
            Self::CompoundFieldTypeMismatch(name) => {
                write!(f, "compound field {name:?} has an incompatible datatype")
            }
            Self::InvalidDataspaceDimensionCount {
                rank,
                dimensions,
                maximum_dimensions,
            } => {
                write!(
                    f,
                    "dataspace of rank {rank} has {dimensions} dimensions and "
                )?;
                match maximum_dimensions {
                    Some(count) => write!(f, "{count} maximum dimensions"),
                    None => f.write_str("no maximum dimensions"),
                }
            }
            Self::InvalidDataspaceRank { space_type, rank } => {
                write!(f, "invalid rank {rank} for dataspace type {space_type}")
            }
            Self::InvalidDataspaceVersion(v) => {
                write!(f, "invalid dataspace version: {v}")
            }
            Self::InvalidDataspaceType(t) => {
                write!(f, "invalid dataspace type: {t}")
            }
            Self::InvalidLayoutVersion(v) => {
                write!(f, "invalid data layout version: {v}")
            }
            Self::InvalidLayoutClass(c) => {
                write!(f, "invalid data layout class: {c}")
            }
            Self::InvalidChunkIndexType(t) => {
                write!(f, "invalid chunk index type: {t}")
            }
            Self::UnreadableFillValue => write!(
                f,
                "the dataset's fill value message could not be parsed, and part of its \
                 storage was never allocated, so those elements have no determined value"
            ),
            Self::TypeMismatch { expected, actual } => {
                write!(f, "type mismatch: expected {expected}, got {actual}")
            }
            Self::DataSizeMismatch { expected, actual } => {
                write!(
                    f,
                    "data size mismatch: expected {expected} bytes, got {actual} bytes"
                )
            }
            Self::LogicalDataSizeMismatch { expected, actual } => {
                write!(
                    f,
                    "data size mismatch: expected {expected} bytes, got {actual} bytes"
                )
            }
            Self::LogicalShapeDataMismatch {
                expected,
                actual,
                element_size,
            } => {
                write!(
                    f,
                    "shape/data mismatch: shape requires {} elements ({expected} bytes), \
                     but {} elements ({actual} bytes) were supplied",
                    expected / element_size.get(),
                    actual / element_size.get(),
                )
            }
            Self::InvalidLocalHeapSignature => {
                write!(f, "invalid local heap signature")
            }
            Self::InvalidLocalHeapVersion(v) => {
                write!(f, "invalid local heap version: {v}")
            }
            Self::InvalidLocalHeapNameOffset {
                offset,
                data_segment_size,
            } => {
                write!(
                    f,
                    "local heap name offset {offset} lies outside the {data_segment_size}-byte data segment"
                )
            }
            Self::UnterminatedLocalHeapName { offset } => {
                write!(
                    f,
                    "the local heap name at data segment offset {offset} has no NUL terminator in the data segment"
                )
            }
            Self::UndefinedLocalHeapDataSegment => {
                write!(
                    f,
                    "local heap header stores the undefined address as its data segment address"
                )
            }
            Self::InvalidLocalHeapName { offset, source } => {
                write!(
                    f,
                    "the local heap name at data segment offset {offset} is not UTF-8: {source}"
                )
            }
            Self::InvalidBTreeKValuesVersion(version) => {
                write!(f, "unsupported B-tree K Values message version: {version}")
            }
            Self::ZeroBTreeKValue { field_offset } => {
                write!(f, "zero B-tree K value at byte {field_offset}")
            }
            Self::InvalidBTreeSignature => {
                write!(f, "invalid B-tree v1 signature")
            }
            Self::InvalidBTreeNodeType(t) => {
                write!(f, "invalid B-tree node type: {t}")
            }
            Self::InvalidSymbolTableCacheType(cache_type) => {
                write!(f, "invalid symbol table cache type: {cache_type}")
            }
            Self::InvalidSymbolTableNodeSignature => {
                write!(f, "invalid symbol table node signature")
            }
            Self::DuplicateGroupInfo => write!(f, "duplicate Group Info message"),
            Self::DuplicateLinkInfo => write!(f, "duplicate Link Info message"),
            Self::InvalidGroupInfoFlags(flags) => {
                write!(f, "reserved bits in Group Info flags: {flags:#04x}")
            }
            Self::InvalidGroupInfoLength { expected, actual } => {
                write!(
                    f,
                    "Group Info message has {actual} bytes, expected {expected}"
                )
            }
            Self::InvalidGroupInfoThresholds {
                max_compact,
                min_dense,
            } => {
                write!(
                    f,
                    "Group Info minimum dense count {min_dense} exceeds maximum compact count {max_compact}"
                )
            }
            Self::InvalidGroupInfoVersion(version) => {
                write!(f, "unsupported Group Info version: {version}")
            }
            Self::InvalidGroupLeafNodeK => {
                write!(
                    f,
                    "superblock stores a Group Leaf Node K of 0, and the value must be greater than zero"
                )
            }
            Self::InvalidSymbolTableNodeSymbolCount { symbols, capacity } => {
                write!(
                    f,
                    "symbol table node holds {symbols} symbols, more than its capacity of {capacity}"
                )
            }
            Self::InvalidSymbolTableNodeVersion(v) => {
                write!(f, "invalid symbol table node version: {v}")
            }
            Self::DanglingSoftLink { path, target } => {
                write!(f, "soft link {path:?} has a missing target {target:?}")
            }
            Self::ExternalLinkUnsupported {
                path,
                filename,
                object_path,
            } => {
                write!(
                    f,
                    "external link {path:?} targets unsupported file {filename:?}, object {object_path:?}"
                )
            }
            Self::InvalidSoftLinkEncoding { source } => {
                write!(f, "soft link target is not UTF-8: {source}")
            }
            Self::InvalidSoftLinkTarget(target) => {
                write!(f, "invalid soft link target: {target:?}")
            }
            Self::SoftLinkTraversalLimit { path, limit } => {
                write!(
                    f,
                    "path {path:?} exceeds the limit of {limit} soft link traversals"
                )
            }
            Self::PathNotFound(p) => {
                write!(f, "path not found: {p:?}")
            }
            Self::InvalidLinkVersion(v) => {
                write!(f, "invalid link message version: {v}")
            }
            Self::LinkMessageLengthOverflow => {
                write!(f, "Link message length does not fit the current platform")
            }
            Self::LinkOffsetWidthMismatch {
                group_width,
                link_width,
            } => write!(
                f,
                "hard link uses a {link_width}-byte offset in a group with {group_width}-byte offsets"
            ),
            Self::InlineLinksWithDenseStorage { heap_address } => {
                write!(
                    f,
                    "inline links in a group with a dense link heap at {heap_address:#x}"
                )
            }
            Self::QueuedGroupLinkMessage(message_type) => {
                write!(
                    f,
                    "queued group link message {message_type:#06x} in checked group header"
                )
            }
            Self::InvalidLinkType(t) => {
                write!(f, "invalid link type: {t}")
            }
            Self::InvalidLinkFlags(flags) => {
                write!(f, "reserved bits in Link flags: {flags:#04x}")
            }
            Self::InvalidLinkNameBytes(name) => {
                write!(f, "invalid link name bytes: {}", QuotedBytes(name))
            }
            Self::InvalidLinkTarget => {
                write!(f, "symbolic link target is empty or contains a null byte")
            }
            Self::InvalidExternalLinkValue => {
                write!(
                    f,
                    "external link value lacks its version, separator, or terminator"
                )
            }
            Self::InvalidExternalLinkVersionFlags(flags) => {
                write!(
                    f,
                    "unsupported external link version or flags: {flags:#04x}"
                )
            }
            Self::InvalidLinkCreationOrderCounter { next, maximum } => {
                write!(
                    f,
                    "Link Info creation-order counter {next} exceeds maximum {maximum}"
                )
            }
            Self::InvalidLinkInfoFlags(flags) => {
                write!(f, "reserved bits in Link Info flags: {flags:#04x}")
            }
            Self::InvalidLinkInfoVersion(v) => {
                write!(f, "invalid link info message version: {v}")
            }
            Self::LinkCreationOrderIndexedWithoutTracking => {
                write!(
                    f,
                    "Link Info message enables creation-order indexing without tracking"
                )
            }
            Self::InvalidBTreeV2Signature => {
                write!(f, "invalid B-tree v2 signature")
            }
            Self::InvalidBTreeV2Version(v) => {
                write!(f, "invalid B-tree v2 version: {v}")
            }
            Self::InvalidExtensibleArrayBlockClient { expected, actual } => {
                write!(
                    f,
                    "invalid extensible array block client ID: expected {expected}, got {actual}"
                )
            }
            Self::InvalidExtensibleArrayBlockOffset { expected, actual } => {
                write!(
                    f,
                    "invalid extensible array block offset: expected {expected}, got {actual}"
                )
            }
            Self::InvalidExtensibleArrayBlockOwner { expected, actual } => {
                write!(
                    f,
                    "invalid extensible array block header address: expected {expected}, got \
                     {actual}"
                )
            }
            Self::InvalidExtensibleArrayClient(id) => {
                write!(f, "invalid extensible array client ID: {id}")
            }
            Self::InvalidExtensibleArrayGeometry => {
                write!(f, "invalid extensible array geometry")
            }
            Self::InvalidExtensibleArraySignature => {
                write!(f, "invalid extensible array signature")
            }
            Self::InvalidExtensibleArrayVersion(v) => {
                write!(f, "invalid extensible array version: {v}")
            }
            Self::InvalidFixedArrayBlockClient { expected, actual } => {
                write!(
                    f,
                    "invalid fixed array data block client ID: expected {expected}, got {actual}"
                )
            }
            Self::InvalidFixedArrayBlockOwner { expected, actual } => {
                write!(
                    f,
                    "invalid fixed array data block header address: expected {expected}, got \
                     {actual}"
                )
            }
            Self::InvalidFixedArrayClient(id) => {
                write!(f, "invalid fixed array client ID: {id}")
            }
            Self::InvalidFixedArrayGeometry => {
                write!(f, "invalid fixed array geometry")
            }
            Self::InvalidFixedArraySignature => {
                write!(f, "invalid fixed array signature")
            }
            Self::InvalidFixedArrayVersion(v) => {
                write!(f, "invalid fixed array version: {v}")
            }
            Self::BTreeV1ChunkKeyOrder => {
                write!(f, "version 1 chunk B-tree keys are not in ascending order")
            }
            Self::BTreeV2NodeCount { expected, actual } => {
                write!(
                    f,
                    "B-tree placement requires {expected} nodes, got {actual}"
                )
            }
            Self::BTreeV2NodeOverlap { first, second } => {
                write!(f, "B-tree nodes {first} and {second} overlap")
            }
            Self::ExtensibleArrayBlockCount { expected, actual } => write!(
                f,
                "Extensible Array requires {expected} block addresses, got {actual}"
            ),
            Self::ExtensibleArrayBlockOverlap { first, second } => {
                write!(f, "Extensible Array blocks {first} and {second} overlap")
            }
            Self::ExtensibleArraySlotBounds { slot, slots } => write!(
                f,
                "slot {slot} is outside an Extensible Array of {slots} slots"
            ),
            Self::ExtensibleArraySlotCount { expected, actual } => write!(
                f,
                "Extensible Array requires {expected} slots, got {actual}"
            ),
            Self::ExtensibleArraySlotOrder { previous, current } => write!(
                f,
                "Extensible Array slot {current} does not follow slot {previous}"
            ),
            Self::ExtensibleArrayUnplannedSlot { slot } => {
                write!(f, "Extensible Array slot {slot} has no planned data block")
            }
            Self::FixedArrayBlockOverlap { header, data_block } => write!(
                f,
                "Fixed Array header at {header:#x} overlaps data block at {data_block:#x}"
            ),
            Self::FixedArrayEntryCount { expected, actual } => {
                write!(f, "Fixed Array requires {expected} entries, got {actual}")
            }
            Self::FractalHeapBlockCount { expected, actual } => {
                write!(
                    f,
                    "fractal heap placement requires {expected} blocks, got {actual}"
                )
            }
            Self::FractalHeapBlockOverlap { first, second } => {
                write!(f, "fractal heap blocks {first} and {second} overlap")
            }
            Self::InvalidFractalHeapBlockOffset { expected, actual } => {
                write!(
                    f,
                    "invalid fractal heap block offset: expected {expected}, got {actual}"
                )
            }
            Self::InvalidFractalHeapBlockOwner { expected, actual } => {
                write!(
                    f,
                    "invalid fractal heap block owner: expected {expected}, got {actual}"
                )
            }
            Self::InvalidFractalHeapGeometry => {
                write!(f, "invalid fractal heap geometry")
            }
            Self::InvalidFractalHeapIdFlags(flags) => {
                write!(f, "reserved bits in fractal heap ID: {flags:#04x}")
            }
            Self::InvalidFractalHeapIdLength { expected, actual } => {
                write!(
                    f,
                    "invalid fractal heap ID length: expected {expected} bytes, got {actual}"
                )
            }
            Self::InvalidFractalHeapSignature => {
                write!(f, "invalid fractal heap signature")
            }
            Self::InvalidFractalHeapVersion(v) => {
                write!(f, "invalid fractal heap version: {v}")
            }
            Self::InvalidHeapIdType(t) => {
                write!(f, "invalid heap ID type: {t}")
            }
            Self::EmptyTinyHeapIdPayload => f.write_str("a tiny heap ID requires a payload"),
            Self::TinyHeapIdPayloadExceedsCapacity { length, capacity } => {
                write!(
                    f,
                    "a {length}-byte payload exceeds the tiny heap ID's {capacity}-byte capacity"
                )
            }
            Self::TinyHeapIdPayloadLengthTooLarge { length, maximum } => {
                write!(
                    f,
                    "a {length}-byte payload exceeds the {maximum}-byte limit of the tiny heap ID length field"
                )
            }
            Self::TinyHeapIdWidthTooSmall(width) => {
                write!(f, "a {width}-byte heap ID cannot store a tiny object")
            }
            Self::HugeObjectNotFound(id) => {
                write!(f, "fractal-heap huge object {id} not found in B-tree")
            }
            Self::UnexpectedHugeObjectBTree {
                tree_type,
                record_size,
                required,
            } => {
                write!(
                    f,
                    "fractal-heap huge-object B-tree has an unexpected type or record size: \
                     type {tree_type}, records of {record_size} bytes (expected {required} bytes)"
                )
            }
            Self::UnsupportedFractalHeapIdVersion(version) => {
                write!(f, "unsupported fractal heap ID version: {version}")
            }
            Self::UnsupportedFilteredHeapObject => {
                write!(f, "filtered fractal-heap objects are not supported")
            }
            Self::UnsupportedVirtualLayout => {
                write!(f, "virtual (VDS) data layout is not supported")
            }
            Self::UnsupportedExternalStorage => {
                write!(
                    f,
                    "dataset stores its elements in external files, which this reader does not \
                     follow"
                )
            }
            Self::InvalidAttributeVersion(v) => {
                write!(f, "invalid attribute message version: {v}")
            }
            Self::InvalidAttributeInfoVersion(v) => {
                write!(f, "invalid attribute info message version: {v}")
            }
            Self::InvalidAttributeInfoFlags(flags) => {
                write!(f, "invalid attribute info message flags: {flags:#04x}")
            }
            Self::IncompleteAttributeInfo {
                expected,
                available,
                field,
                field_offset,
                field_size,
                field_available,
            } => write!(
                f,
                "incomplete Attribute Info {field} at byte {field_offset} \
                 (field needs {field_size} bytes, has {field_available}, \
                 acquisition needs {expected} bytes, has {available})"
            ),
            Self::InvalidSharedMessageVersion(v) => {
                write!(f, "invalid shared message version: {v}")
            }
            Self::InvalidAttributeFlags(v) => {
                write!(f, "undefined flag bits in attribute message: {v:#04x}")
            }
            Self::UnsupportedSohmReference => {
                write!(
                    f,
                    "a message references the shared object header message (SOHM) heap, and no readable shared message table was found for it"
                )
            }
            Self::InvalidSohmTableVersion(v) => {
                write!(f, "invalid shared message table version: {v}")
            }
            Self::InvalidSpaceAllocationTime(t) => {
                write!(f, "invalid space allocation time: {t}")
            }
            Self::InvalidSohmIndexCount(n) => {
                write!(f, "invalid shared message index count: {n}")
            }
            Self::InvalidSohmTableSignature => {
                write!(f, "invalid shared message table signature")
            }
            Self::InvalidSohmListSignature => {
                write!(f, "invalid shared message list signature")
            }
            Self::InvalidSohmIndexKind(v) => {
                write!(f, "invalid shared message index storage kind: {v}")
            }
            Self::InvalidSohmBTreeType(v) => {
                write!(
                    f,
                    "a shared message index names a v2 B-tree of type {v}, not a shared message index"
                )
            }
            Self::InvalidSohmRecordLocation(v) => {
                write!(f, "invalid shared message record location: {v}")
            }
            Self::SohmIndexMissing(t) => {
                write!(f, "no shared message index holds messages of type {t:#06x}")
            }
            Self::SharedFlagForInlineMessage {
                message_type,
                flags,
            } => write!(
                f,
                "inline object header message {message_type:#06x} uses shared flags {flags:#04x}"
            ),
            Self::SharedMessageMissing {
                object_header_address,
                message_type,
            } => {
                write!(
                    f,
                    "object header at {object_header_address} holds no message of type {message_type:#06x} for a shared reference to it"
                )
            }
            Self::SharedMessageForbidsSharing {
                message_type,
                flags,
            } => {
                write!(
                    f,
                    "shared object header message {message_type:#06x} has flags {flags:#04x}, \
                     which forbid sharing it"
                )
            }
            Self::UnresolvedSharedMessage(t) => {
                write!(
                    f,
                    "a reference to a shared message of type {t:#06x} cannot be resolved without the file that holds it"
                )
            }
            Self::UnknownCommittedDatatype(path) => {
                write!(f, "no committed datatype is written at path {path:?}")
            }
            Self::CommittedDatatypeMismatch { path, user } => {
                write!(
                    f,
                    "{user} names the committed datatype {path:?} but declares a different type"
                )
            }
            Self::InvalidGlobalHeapSignature => {
                write!(f, "invalid global heap collection signature")
            }
            Self::InvalidGlobalHeapVersion(v) => {
                write!(f, "invalid global heap version: {v}")
            }
            Self::GlobalHeapObjectNotFound {
                collection_address,
                index,
            } => {
                write!(
                    f,
                    "global heap object not found: collection {collection_address:#x}, index {index}"
                )
            }
            Self::DuplicateGlobalHeapMemberIndex { index } => {
                write!(f, "global heap members hold index {index} more than once")
            }
            Self::GlobalHeapCapacityExceeded { capacity, required } => {
                write!(
                    f,
                    "global heap members require {required} bytes, beyond capacity {capacity}"
                )
            }
            Self::GlobalHeapCapacityTooSmall { capacity, minimum } => {
                write!(
                    f,
                    "global heap capacity {capacity} is below the minimum {minimum}"
                )
            }
            Self::UnalignedGlobalHeapCapacity {
                capacity,
                alignment,
            } => {
                write!(
                    f,
                    "global heap capacity {capacity} is not aligned to {alignment} bytes"
                )
            }
            Self::DuplicateGlobalHeapObjectIndex {
                collection_address,
                index,
            } => {
                write!(
                    f,
                    "global heap collection {collection_address:#x} holds index {index} more than once"
                )
            }
            Self::GlobalHeapCollectionTooSmall {
                collection_address,
                size,
            } => {
                write!(
                    f,
                    "global heap collection {collection_address:#x} is {size} bytes, below the \
                     minimum"
                )
            }
            Self::UnalignedGlobalHeapCollection {
                collection_address,
                size,
            } => {
                write!(
                    f,
                    "global heap collection {collection_address:#x} is {size} bytes, which \
                     breaks the collection's alignment"
                )
            }
            Self::GlobalHeapObjectOutsideCollection {
                address,
                index,
                collection_end,
            } => {
                write!(
                    f,
                    "global heap object {index} at {address:#x} runs past the collection end \
                     {collection_end:#x}"
                )
            }
            Self::MisplacedGlobalHeapFreeSpace {
                address,
                size,
                collection_end,
            } => {
                write!(
                    f,
                    "global heap free space at {address:#x} spans {size} bytes and does not end \
                     at the collection end {collection_end:#x}"
                )
            }
            Self::VlDataError(msg) => {
                write!(f, "variable-length data error: {msg}")
            }
            Self::InvalidVariableLengthReservedBits(bits) => {
                write!(
                    f,
                    "variable-length datatype sets reserved bits: {bits:#08x}"
                )
            }
            Self::InvalidVariableLengthSequenceMetadata { padding, charset } => {
                write!(
                    f,
                    "variable-length sequence has string metadata: padding {padding}, character set {charset}"
                )
            }
            Self::InvalidVariableLengthSize { size } => {
                write!(f, "invalid variable-length datatype descriptor size {size}")
            }
            Self::InvalidVariableLengthSubtype(subtype) => {
                write!(f, "unsupported variable-length datatype subtype: {subtype}")
            }
            Self::VariableLengthProviderUnsupported { offset_size } => {
                write!(
                    f,
                    "variable-length providers do not support {offset_size}-byte offsets"
                )
            }
            Self::VariableLengthElementLimitExceeded { limit, actual } => {
                write!(
                    f,
                    "variable-length element limit exceeded: limit is {limit}, data contains {actual}"
                )
            }
            Self::VariableLengthByteLimitExceeded { limit, required } => {
                write!(
                    f,
                    "variable-length payload limit exceeded: limit is {limit} bytes, \
                     data requires {required} bytes"
                )
            }
            Self::SerializationError(msg) => {
                write!(f, "serialization error: {msg}")
            }
            Self::InvalidAttributeName { name } => {
                write!(
                    f,
                    "attribute name {name:?} is empty or contains a null byte"
                )
            }
            Self::InvalidLinkName(name) => {
                write!(
                    f,
                    "invalid link name {name:?}: a link name is one component of an object \
                     path, so it is not empty, is not \".\", and contains neither NUL nor \"/\""
                )
            }
            Self::ConflictingDatasetStorage => {
                write!(f, "dataset requests conflicting storage sources")
            }
            Self::DataspaceElementCountOverflow { count, dimension } => write!(
                f,
                "dataspace element count {count} times dimension {dimension} exceeds u64"
            ),
            Self::DataspaceHasNoDimensions { space_type } => {
                write!(f, "dataspace type {space_type} has no dimensions")
            }
            Self::DataspaceMaximumTooSmall {
                dimension,
                current,
                maximum,
            } => write!(
                f,
                "dataspace dimension {dimension} has size {current} exceeding its maximum {maximum}"
            ),
            Self::InvalidMaxExtent => {
                write!(f, "finite maximum extent equals the unlimited marker")
            }
            Self::DatasetDimensionUnlimited { dimension } => {
                write!(
                    f,
                    "dataset dimension {dimension} has an unlimited current size"
                )
            }
            Self::DatasetProvenanceRequiresData => {
                write!(
                    f,
                    "dataset provenance requires element data for a nonempty dataspace"
                )
            }
            Self::DatasetRankUnsupported { rank, maximum } => {
                write!(
                    f,
                    "dataset rank {rank} exceeds the supported maximum of {maximum}"
                )
            }
            Self::DatasetRawDataDatatypeUnsupported => {
                write!(
                    f,
                    "raw dataset bytes cannot supply variable-length data or references, whose addresses are valid only in the file that contains them"
                )
            }
            Self::DatasetReferenceTargetMismatch => {
                write!(
                    f,
                    "dataset reference targets are not at the positions of the object references in its datatype"
                )
            }
            Self::DatasetSizeOverflow { size, dimension } => {
                write!(
                    f,
                    "dataset byte size {size} times dimension {dimension} exceeds u64"
                )
            }
            Self::DatasetVariableLengthDatatypeMismatch { datatype } => {
                write!(
                    f,
                    "staged variable-length strings do not fit the dataset datatype {datatype}"
                )
            }
            Self::DatasetMissingDatatype => {
                write!(f, "dataset is missing its datatype")
            }
            Self::DatasetMissingData => {
                write!(f, "dataset is missing data")
            }
            Self::DatasetMissingShape => {
                write!(f, "dataset is missing shape")
            }
            Self::DatasetProducerDatatypeUnsupported => {
                write!(
                    f,
                    "dataset data producer requires a fixed-size, self-contained datatype without variable-length or reference elements"
                )
            }
            Self::DatasetProducerProvenanceUnsupported => {
                write!(
                    f,
                    "dataset data producer does not support provenance hashing"
                )
            }
            Self::DatasetProducerRequiresContiguousStorage => {
                write!(
                    f,
                    "dataset data producer requires contiguous, unfiltered storage with fixed geometry"
                )
            }
            Self::DatasetProducerSchemaMismatch => {
                write!(
                    f,
                    "dataset datatype or shape changed after staging a data producer"
                )
            }
            Self::ShapeDataMismatch {
                expected,
                actual,
                element_size,
            } => {
                write!(
                    f,
                    "shape/data mismatch: shape requires {} elements ({expected} bytes), \
                     but {} elements ({actual} bytes) were supplied",
                    expected / element_size.get(),
                    actual / element_size.get(),
                )
            }
            Self::InvalidChunkGeometry(reason) => {
                write!(f, "invalid chunk geometry: {reason}")
            }
            Self::InvalidDeflateLevel { level } => {
                write!(f, "deflate level {level} is outside 0..=9")
            }
            Self::InvalidFilterClientDataPadding { filter_id, padding } => {
                write!(
                    f,
                    "nonzero client data padding for filter {filter_id}: {padding:02x?}"
                )
            }
            Self::InvalidFilterFlags { filter_id, flags } => {
                write!(f, "invalid flags {flags:#06x} for filter {filter_id}")
            }
            Self::InvalidFilterId { id } => write!(f, "reserved filter identifier {id}"),
            Self::InvalidCustomFilterId { id } => {
                write!(f, "filter identifier {id} belongs to a known filter")
            }
            Self::InvalidFilterParameterCount {
                filter_id,
                expected,
                actual,
            } => write!(
                f,
                "filter {filter_id} requires {expected} parameters, got {actual}"
            ),
            Self::InvalidScaleOffsetByteOrder { order } => {
                write!(f, "invalid scale-offset byte order {order}")
            }
            Self::InvalidScaleOffsetElementCount { count } => {
                write!(f, "invalid scale-offset element count {count}")
            }
            Self::InvalidScaleOffsetElementSize { size } => {
                write!(f, "invalid scale-offset element size {size}")
            }
            Self::InvalidScaleOffsetFillAvailability { value } => {
                write!(f, "invalid scale-offset fill availability {value}")
            }
            Self::InvalidScaleOffsetFloatSize { size } => {
                write!(f, "invalid scale-offset float size {size}")
            }
            Self::InvalidScaleOffsetIntegerPrecision { bits, element_size } => write!(
                f,
                "scale-offset integer precision {bits} exceeds the width of a {element_size}-byte element"
            ),
            Self::InvalidScaleOffsetIntegerSign { sign } => {
                write!(f, "invalid scale-offset integer sign {sign}")
            }
            Self::InvalidScaleOffsetMode { mode, class } => write!(
                f,
                "scale-offset mode {mode} does not match scalar class {class}"
            ),
            Self::InvalidShuffleElementSize { size } => {
                write!(f, "invalid shuffle element size {size}")
            }
            Self::InvalidFilterName { filter_id, reason } => {
                write!(f, "invalid name for filter {filter_id}: {reason}")
            }
            Self::InvalidFilterPipelineField {
                field,
                value,
                maximum,
            } => {
                write!(
                    f,
                    "filter pipeline {field} is {value}, above maximum {maximum}"
                )
            }
            Self::InvalidFilterPipelineReservedBytes(bytes) => {
                write!(
                    f,
                    "nonzero reserved filter pipeline header bytes: {bytes:02x?}"
                )
            }
            Self::InvalidFilterPipelineVersion(v) => {
                write!(f, "invalid filter pipeline version: {v}")
            }
            Self::UnsupportedFilter { id, name } => match id.name() {
                Some(known) => write!(f, "unsupported filter: {known} (id {})", id.get()),
                None => match name.as_deref().filter(|s| !s.is_empty()) {
                    Some(recorded) => {
                        write!(f, "unsupported filter: {recorded:?} (id {})", id.get())
                    }
                    None => write!(f, "unsupported filter: {}", id.get()),
                },
            },
            Self::FilterError(msg) => {
                write!(f, "filter error: {msg}")
            }
            Self::Fletcher32Mismatch { expected, computed } => {
                write!(
                    f,
                    "fletcher32 mismatch: expected {expected:#010x}, computed {computed:#010x}"
                )
            }
            Self::ChunkedReadError(msg) => {
                write!(f, "chunked read error: {msg}")
            }
            Self::ChecksumMismatch { expected, computed } => {
                write!(
                    f,
                    "checksum mismatch: expected {expected:#010x}, computed {computed:#010x}"
                )
            }
            Self::ChunkElementSizeMismatch { datatype, layout } => write!(
                f,
                "chunked layout stores a {layout}-byte element for a {datatype}-byte datatype"
            ),
            Self::NestingDepthExceeded => {
                write!(f, "maximum nesting/continuation depth exceeded")
            }
            Self::UnsupportedZfp(msg) => {
                write!(f, "unsupported ZFP configuration: {msg}")
            }
            Self::ValueTooLargeForPlatform { value, target } => {
                write!(f, "value {value} does not fit in {target} on this platform")
            }
            Self::ValueTooLargeForRepresentation { value, target } => {
                write!(f, "value {value} does not fit in {target}")
            }
            Self::EofRelocationUnderflow { stored_eof, shift } => {
                write!(
                    f,
                    "EOF relocation underflow: {stored_eof} - {shift} is below zero"
                )
            }
            Self::PartialEdgeSkipRequiresChunking => {
                f.write_str("skipping the filters of partial edge chunks requires a chunked layout")
            }
            Self::OffsetOverflow { offset, length } => {
                write!(
                    f,
                    "offset arithmetic overflow: {offset} + {length} exceeds u64"
                )
            }
            Self::AddressBelowBase { address, base } => {
                write!(
                    f,
                    "file address {address} is below the superblock base address \
                     {base}, so it names no stored (base-relative) position"
                )
            }
            Self::AllocationFailed { values, source } => {
                write!(f, "cannot reserve room for {values} values: {source}")
            }
            Self::Source(msg) => {
                write!(f, "byte source error: {msg}")
            }
            Self::LibverBoundsUnsatisfiable {
                writes,
                requested_low,
                requested_high,
            } => {
                write!(
                    f,
                    "requested library-version bounds [{requested_low}, {requested_high}] \
                     cannot be satisfied: this crate writes the v1.8 and {writes} formats"
                )
            }
            Self::LibverTooOldForContent {
                content,
                needs,
                writing,
            } => {
                write!(
                    f,
                    "{content} requires the {needs} format, but the requested \
                     library-version bounds allow at most {writing}"
                )
            }
            Self::InvalidObjectReference(addr) => {
                write!(
                    f,
                    "invalid HDF5 object reference: address {addr:#x} is null/undefined \
                     or does not point at a group or dataset"
                )
            }
            Self::UnsupportedFillValueVersion(v) => {
                write!(f, "unsupported fill value message version: {v}")
            }
            Self::FillValueDatatypeMismatch => {
                write!(
                    f,
                    "fill value storage datatype does not match the dataset datatype"
                )
            }
            Self::FillValueSizeMismatch { expected, actual } => {
                write!(
                    f,
                    "fill value size {actual} bytes does not match the dataset datatype \
                     element size of {expected} bytes"
                )
            }
            Self::AttributeWidthsMismatch {
                expected_offset_size,
                expected_length_size,
                actual_offset_size,
                actual_length_size,
            } => write!(
                f,
                "attribute offset/length widths {actual_offset_size}/{actual_length_size} do not match {expected_offset_size}/{expected_length_size}"
            ),
            Self::AttributeMessageTooLarge { name, size } => {
                write!(
                    f,
                    "attribute {name:?} serializes to {size} bytes, past the \
                     {OBJECT_HEADER_MESSAGE_MAX}-byte limit of the object header's \
                     message size field"
                )
            }
            Self::ObjectHeaderMessageTooLarge { message_type, size } => {
                write!(
                    f,
                    "object header message {message_type:#06x} is {size} bytes, past the \
                     {OBJECT_HEADER_MESSAGE_MAX}-byte limit of the object header's \
                     message size field"
                )
            }
            Self::ObjectHeaderMessageTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "object header message type {actual:#06x} does not match replacement type \
                     {expected:#06x}"
                )
            }
            Self::ObjectHeaderMessageTypeTooLarge(message_type) => {
                write!(
                    f,
                    "object header message type {message_type:#06x} exceeds one byte"
                )
            }
            Self::ObjectHeaderNotAGroup => {
                write!(f, "object header does not describe a group")
            }
            Self::AttributeFieldTooLong {
                name,
                field,
                size,
                limit,
            } => {
                write!(
                    f,
                    "attribute {name:?} has a {size}-byte {field}, past the {limit}-byte limit of \
                     the attribute message's {field} size field"
                )
            }
            Self::AttributeVersionTooOld {
                name,
                version,
                required,
            } => {
                write!(
                    f,
                    "attribute {name:?} needs attribute message version {required} or later, not \
                     version {version}"
                )
            }
            Self::DenseAttributeBlockCount { expected, actual } => {
                write!(
                    f,
                    "dense attribute placement requires {expected} blocks, got {actual}"
                )
            }
            Self::DenseAttributeBlockOverlap { first, second } => {
                write!(f, "dense attribute blocks {first} and {second} overlap")
            }
            Self::DenseAttributeHeapTooLarge { limit } => {
                write!(
                    f,
                    "these attributes need more than the {limit}-byte address space of a dense \
                     attribute heap"
                )
            }
            Self::DenseLinkBlockCount { expected, actual } => {
                write!(
                    f,
                    "dense link placement requires {expected} blocks, got {actual}"
                )
            }
            Self::DenseLinkBlockOverlap { first, second } => {
                write!(f, "dense link blocks {first} and {second} overlap")
            }
            Self::DenseLinkObjectTooLarge { size, limit } => {
                write!(
                    f,
                    "a {size}-byte link exceeds the {limit}-byte dense link object limit"
                )
            }
            Self::DenseLinkStorageTooLarge => {
                write!(f, "group links exceed the dense storage address space")
            }
            Self::AttributeCreationOrderIndexedWithoutTracking => {
                write!(
                    f,
                    "Attribute Info message enables creation-order indexing without tracking"
                )
            }
            Self::AttributeCreationOrderMetadataMismatch => {
                write!(
                    f,
                    "object header attribute creation-order flags disagree with Attribute Info message"
                )
            }
            Self::AttributeCreationOrderOutOfRange(order) => {
                write!(
                    f,
                    "dense attribute creation order {order} exceeds maximum {}",
                    u16::MAX
                )
            }
            Self::DuplicateAttributeCreationIndex(index) => {
                write!(f, "duplicate attribute creation index {index}")
            }
            Self::DuplicateAttributeInfo => write!(f, "duplicate Attribute Info message"),
            Self::DuplicateAttributeName(name) => write!(f, "duplicate attribute name {name:?}"),
            Self::InvalidAscii { index, byte } => {
                write!(f, "non-ASCII byte {byte:#04x} at byte offset {index}")
            }
            Self::InvalidAttributeCreationCounter { index, next } => {
                write!(
                    f,
                    "attribute creation index {index} is not below the next index {next}"
                )
            }
            Self::InvalidAttributePadding { offset, byte } => {
                write!(
                    f,
                    "attribute field padding has nonzero byte {byte:#04x} at offset {offset}"
                )
            }
            Self::InvalidAttributePhaseChange {
                max_compact,
                min_dense,
            } => {
                write!(
                    f,
                    "attribute minimum dense count {min_dense} exceeds maximum compact count {max_compact}"
                )
            }
            Self::DuplicateLinkName(name) => write!(f, "duplicate link name {name:?}"),
            Self::ZeroFixedStringWidth => {
                write!(
                    f,
                    "a fixed-width string datatype must be at least one byte wide"
                )
            }
            Self::FixedStringTooLong { index, len, width } => {
                write!(
                    f,
                    "string element {index} is {len} bytes, past the declared {width}-byte width"
                )
            }
            Self::NumericElementTooWide { size } => {
                write!(
                    f,
                    "a {size}-byte numeric element is wider than the 64-bit values these readers \
                     decode into"
                )
            }
            Self::InvalidFixedPointRange {
                size,
                bit_offset,
                bit_precision,
            } => write!(
                f,
                "fixed-point bit offset {bit_offset} and precision {bit_precision} do not describe a nonempty range within a {size}-byte element"
            ),
            Self::InvalidFloatingPointRange {
                size,
                bit_offset,
                bit_precision,
            } => write!(
                f,
                "floating-point bit offset {bit_offset} and precision {bit_precision} do not describe a nonempty range within a {size}-byte element"
            ),
            Self::InvalidFloatingPointField {
                field,
                location,
                size,
                bit_offset,
                bit_precision,
            } => write!(
                f,
                "floating-point {} field at bit {location} with size {size} is outside the significant range at offset {bit_offset} with precision {bit_precision}",
                field.label()
            ),
            Self::OverlappingFloatingPointFields {
                first,
                first_location,
                first_size,
                second,
                second_location,
                second_size,
            } => write!(
                f,
                "floating-point {} field at bit {first_location} with size {first_size} overlaps {} field at bit {second_location} with size {second_size}",
                first.label(),
                second.label()
            ),
            Self::InvalidMantissaNormalization(value) => {
                write!(f, "invalid floating-point mantissa normalization {value}")
            }
            Self::InvalidNumericByteOrder { class, byte_order } => write!(
                f,
                "datatype class {class} does not support {byte_order} byte order"
            ),
            Self::InvalidNumericBitRange {
                class,
                size,
                bit_offset,
                bit_precision,
            } => write!(
                f,
                "datatype class {class} bit offset {bit_offset} and precision {bit_precision} do not describe a nonempty range within a {size}-byte element"
            ),
            Self::UnsupportedFloatingPointLayout { size, layout } => write!(
                f,
                "unsupported {size}-byte floating-point layout: {} bits at offset {}, sign at bit {}, \
                 exponent at bits {}..{} with bias {}, mantissa at bits {}..{}, {}",
                layout.bit_precision(),
                layout.bit_offset(),
                layout.sign_location(),
                layout.exponent_location(),
                u16::from(layout.exponent_location()) + u16::from(layout.exponent_size()),
                layout.exponent_bias(),
                layout.mantissa_location(),
                u16::from(layout.mantissa_location()) + u16::from(layout.mantissa_size()),
                layout.mantissa_normalization().label()
            ),
            Self::UnsupportedVaxByteOrder => {
                write!(f, "numeric decoding does not support VAX byte order")
            }
            Self::SuperblockStatusFlagsTooWide { bits } => write!(
                f,
                "superblock status flags {bits:#x} do not fit their 1-byte field"
            ),
            Self::Internal(detail) => write!(f, "internal error in hdf5-pure: {detail}"),
        }
    }
}

impl Error for FormatError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::AllocationFailed { source, .. } => Some(source),
            Self::InvalidLocalHeapName { source, .. }
            | Self::InvalidSoftLinkEncoding { source } => Some(source),
            #[expect(
                deprecated,
                reason = "the source implementation classifies every FormatError variant"
            )]
            Self::AddressBelowBase { .. }
            | Self::AddressTooLarge { .. }
            | Self::AttributeCreationOrderIndexedWithoutTracking
            | Self::AttributeCreationOrderMetadataMismatch
            | Self::AttributeCreationOrderOutOfRange(..)
            | Self::AttributeFieldTooLong { .. }
            | Self::AttributeMessageTooLarge { .. }
            | Self::AttributeVersionTooOld { .. }
            | Self::AttributeWidthsMismatch { .. }
            | Self::BTreeV1ChunkKeyOrder
            | Self::BTreeV2NodeCount { .. }
            | Self::BTreeV2NodeOverlap { .. }
            | Self::ChecksumMismatch { .. }
            | Self::ChunkElementSizeMismatch { .. }
            | Self::ChunkedReadError(..)
            | Self::CommittedDatatypeMismatch { .. }
            | Self::ComplexSizeOverflow { .. }
            | Self::CompoundArraySizeOverflow { .. }
            | Self::CompoundFieldMissing(..)
            | Self::CompoundFieldOutOfBounds { .. }
            | Self::CompoundFieldOverlap { .. }
            | Self::CompoundFieldTypeMismatch(..)
            | Self::ConflictingDatasetStorage
            | Self::ConflictingObjectTimestamps
            | Self::DanglingSoftLink { .. }
            | Self::DataSizeMismatch { .. }
            | Self::DatasetDimensionUnlimited { .. }
            | Self::DatasetMissingData
            | Self::DatasetMissingDatatype
            | Self::DatasetMissingShape
            | Self::DatasetProducerDatatypeUnsupported
            | Self::DatasetProducerProvenanceUnsupported
            | Self::DatasetProducerRequiresContiguousStorage
            | Self::DatasetProducerSchemaMismatch
            | Self::DatasetProvenanceRequiresData
            | Self::DatasetRankUnsupported { .. }
            | Self::DatasetRawDataDatatypeUnsupported
            | Self::DatasetReferenceTargetMismatch
            | Self::DatasetSizeOverflow { .. }
            | Self::DatasetVariableLengthDatatypeMismatch { .. }
            | Self::DataspaceElementCountOverflow { .. }
            | Self::DataspaceHasNoDimensions { .. }
            | Self::DataspaceMaximumTooSmall { .. }
            | Self::DatatypeChildVersion { .. }
            | Self::DatatypeMemberNameContainsNul { .. }
            | Self::DecodedSizeLimitExceeded { .. }
            | Self::DecodedSizeMismatch { .. }
            | Self::DefinedAddressIsUndefined { .. }
            | Self::DenseAttributeBlockCount { .. }
            | Self::DenseAttributeBlockOverlap { .. }
            | Self::DenseAttributeHeapTooLarge { .. }
            | Self::DenseLinkBlockCount { .. }
            | Self::DenseLinkBlockOverlap { .. }
            | Self::DenseLinkObjectTooLarge { .. }
            | Self::DenseLinkStorageTooLarge
            | Self::DuplicateAttributeCreationIndex(..)
            | Self::DuplicateAttributeInfo
            | Self::DuplicateAttributeName(..)
            | Self::DuplicateCompoundField(..)
            | Self::DuplicateEnumMemberName(..)
            | Self::DuplicateEnumMemberValue { .. }
            | Self::DuplicateGlobalHeapMemberIndex { .. }
            | Self::DuplicateGlobalHeapObjectIndex { .. }
            | Self::DuplicateGroupInfo
            | Self::DuplicateLinkInfo
            | Self::DuplicateLinkName(..)
            | Self::DuplicateObjectModificationTime
            | Self::EmptyCompoundType
            | Self::EmptyEnumMemberName { .. }
            | Self::EmptyTinyHeapIdPayload
            | Self::EnumBaseNotInteger
            | Self::EnumBaseOffsetWidthMismatch { .. }
            | Self::EnumBaseSizeMismatch { .. }
            | Self::EnumMemberValueRange(..)
            | Self::EnumMemberValueSize(..)
            | Self::EofRelocationUnderflow { .. }
            | Self::ExtensibleArrayBlockCount { .. }
            | Self::ExtensibleArrayBlockOverlap { .. }
            | Self::ExtensibleArraySlotBounds { .. }
            | Self::ExtensibleArraySlotCount { .. }
            | Self::ExtensibleArraySlotOrder { .. }
            | Self::ExtensibleArrayUnplannedSlot { .. }
            | Self::ExternalLinkUnsupported { .. }
            | Self::FileRegionLengthMismatch { .. }
            | Self::FillValueDatatypeMismatch
            | Self::FillValueSizeMismatch { .. }
            | Self::FilterError(..)
            | Self::FixedArrayBlockOverlap { .. }
            | Self::FixedArrayEntryCount { .. }
            | Self::FixedStringTooLong { .. }
            | Self::Fletcher32Mismatch { .. }
            | Self::FractalHeapBlockCount { .. }
            | Self::FractalHeapBlockOverlap { .. }
            | Self::FreeSpaceSectionListAllocationTooSmall { .. }
            | Self::FreeSpaceSectionSizeOverflow { .. }
            | Self::GlobalHeapCapacityExceeded { .. }
            | Self::GlobalHeapCapacityTooSmall { .. }
            | Self::GlobalHeapCollectionTooSmall { .. }
            | Self::GlobalHeapObjectNotFound { .. }
            | Self::GlobalHeapObjectOutsideCollection { .. }
            | Self::HugeObjectNotFound(..)
            | Self::IncompleteAttributeInfo { .. }
            | Self::InsufficientRegion { .. }
            | Self::Internal(..)
            | Self::InvalidAscii { .. }
            | Self::InvalidAttributeCreationCounter { .. }
            | Self::InvalidAttributeFlags(..)
            | Self::InvalidAttributeInfoVersion(..)
            | Self::InvalidAttributeInfoFlags(..)
            | Self::InvalidAttributeName { .. }
            | Self::InvalidAttributePadding { .. }
            | Self::InvalidAttributePhaseChange { .. }
            | Self::InvalidAttributeVersion(..)
            | Self::InvalidArrayRank { .. }
            | Self::InvalidBTreeKValuesVersion(..)
            | Self::InvalidBTreeNodeType(..)
            | Self::InvalidBTreeSignature
            | Self::InvalidBTreeV2Signature
            | Self::InvalidBTreeV2Version(..)
            | Self::InvalidByteOrder(..)
            | Self::InvalidCharacterSet(..)
            | Self::InvalidChunkGeometry(..)
            | Self::InvalidChunkIndexType(..)
            | Self::InvalidComplexFlags(..)
            | Self::InvalidComplexParent { .. }
            | Self::InvalidComplexParentFlags { .. }
            | Self::InvalidComplexSize { .. }
            | Self::InvalidCompoundMemberCount { .. }
            | Self::InvalidCompoundSize
            | Self::InvalidCompoundV1Extent { .. }
            | Self::InvalidCompoundV1Rank(..)
            | Self::InvalidCompoundV1ReservedByte { .. }
            | Self::InvalidCustomFilterId { .. }
            | Self::InvalidDataspaceDimensionCount { .. }
            | Self::InvalidDataspaceRank { .. }
            | Self::InvalidDataspaceType(..)
            | Self::InvalidDataspaceVersion(..)
            | Self::InvalidDatatypeClass(..)
            | Self::InvalidDatatypeFlags { .. }
            | Self::InvalidDatatypeMessageVersion(..)
            | Self::InvalidDatatypeSize { .. }
            | Self::InvalidDatatypeVersion { .. }
            | Self::InvalidDeflateLevel { .. }
            | Self::InvalidEnumerationMemberCount { .. }
            | Self::InvalidExtensibleArrayBlockClient { .. }
            | Self::InvalidExtensibleArrayBlockOffset { .. }
            | Self::InvalidExtensibleArrayBlockOwner { .. }
            | Self::InvalidExtensibleArrayClient(..)
            | Self::InvalidExtensibleArrayGeometry
            | Self::InvalidExtensibleArraySignature
            | Self::InvalidExtensibleArrayVersion(..)
            | Self::InvalidExternalLinkValue
            | Self::InvalidExternalLinkVersionFlags(..)
            | Self::InvalidFileSpacePageSize(..)
            | Self::InvalidFileSpaceStrategy(..)
            | Self::InvalidFillTime(..)
            | Self::InvalidFillValueDefined(..)
            | Self::InvalidFillValueFlags(..)
            | Self::InvalidFillValueMessageType(..)
            | Self::InvalidFilterClientDataPadding { .. }
            | Self::InvalidFilterFlags { .. }
            | Self::InvalidFilterId { .. }
            | Self::InvalidFilterName { .. }
            | Self::InvalidFilterParameterCount { .. }
            | Self::InvalidFilterPipelineField { .. }
            | Self::InvalidFilterPipelineReservedBytes(..)
            | Self::InvalidFilterPipelineVersion(..)
            | Self::InvalidFixedArrayBlockClient { .. }
            | Self::InvalidFixedArrayBlockOwner { .. }
            | Self::InvalidFixedArrayClient(..)
            | Self::InvalidFixedArrayGeometry
            | Self::InvalidFixedArraySignature
            | Self::InvalidFixedArrayVersion(..)
            | Self::InvalidFixedPointRange { .. }
            | Self::InvalidFloatingPointField { .. }
            | Self::InvalidFloatingPointRange { .. }
            | Self::InvalidFractalHeapBlockOffset { .. }
            | Self::InvalidFractalHeapBlockOwner { .. }
            | Self::InvalidFractalHeapGeometry
            | Self::InvalidFractalHeapIdFlags(..)
            | Self::InvalidFractalHeapIdLength { .. }
            | Self::InvalidFractalHeapSignature
            | Self::InvalidFractalHeapVersion(..)
            | Self::InvalidFreeSpaceManager(..)
            | Self::InvalidFreeSpaceSectionClass { .. }
            | Self::InvalidFreeSpaceSectionCounts { .. }
            | Self::InvalidFreeSpaceSectionGroupCount { .. }
            | Self::InvalidFreeSpaceSectionGroupSize { .. }
            | Self::InvalidFreeSpaceSectionSize { .. }
            | Self::InvalidFreeSpaceSectionSizeSum { .. }
            | Self::InvalidGlobalHeapSignature
            | Self::InvalidGlobalHeapVersion(..)
            | Self::InvalidGroupInfoFlags(..)
            | Self::InvalidGroupInfoLength { .. }
            | Self::InvalidGroupInfoThresholds { .. }
            | Self::InvalidGroupInfoVersion(..)
            | Self::InvalidGroupLeafNodeK
            | Self::InvalidHeapIdType(..)
            | Self::InlineLinksWithDenseStorage { .. }
            | Self::InvalidLayoutClass(..)
            | Self::InvalidLayoutVersion(..)
            | Self::InvalidLegacyModificationTime
            | Self::InvalidLengthSize(..)
            | Self::InvalidLinkCreationOrderCounter { .. }
            | Self::InvalidLinkFlags(..)
            | Self::InvalidLinkInfoFlags(..)
            | Self::InvalidLinkInfoVersion(..)
            | Self::InvalidLinkName(..)
            | Self::InvalidLinkNameBytes(..)
            | Self::InvalidLinkTarget
            | Self::InvalidLinkType(..)
            | Self::InvalidLinkVersion(..)
            | Self::LinkCreationOrderIndexedWithoutTracking
            | Self::LinkMessageLengthOverflow
            | Self::LinkOffsetWidthMismatch { .. }
            | Self::QueuedGroupLinkMessage(..)
            | Self::InvalidLocalHeapNameOffset { .. }
            | Self::InvalidLocalHeapSignature
            | Self::InvalidLocalHeapVersion(..)
            | Self::InvalidMantissaNormalization(..)
            | Self::InvalidMaxExtent
            | Self::InvalidNumericBitRange { .. }
            | Self::InvalidNumericByteOrder { .. }
            | Self::InvalidObjectHeaderChunkLength { .. }
            | Self::InvalidObjectHeaderMessageSize(..)
            | Self::InvalidObjectHeaderSignature
            | Self::InvalidObjectHeaderVersion(..)
            | Self::InvalidObjectModificationTimeVersion(..)
            | Self::InvalidObjectReference(..)
            | Self::InvalidOffsetSize(..)
            | Self::InvalidOpaqueReservedBits { .. }
            | Self::InvalidOpaqueTagByte { .. }
            | Self::InvalidOpaqueTagLength { .. }
            | Self::InvalidOpaqueTagPadding { .. }
            | Self::InvalidReferenceType(..)
            | Self::InvalidRegionRange { .. }
            | Self::InvalidScaleOffsetByteOrder { .. }
            | Self::InvalidScaleOffsetElementCount { .. }
            | Self::InvalidScaleOffsetElementSize { .. }
            | Self::InvalidScaleOffsetFillAvailability { .. }
            | Self::InvalidScaleOffsetFloatSize { .. }
            | Self::InvalidScaleOffsetIntegerPrecision { .. }
            | Self::InvalidScaleOffsetIntegerSign { .. }
            | Self::InvalidScaleOffsetMode { .. }
            | Self::InvalidSharedMessageVersion(..)
            | Self::InvalidShuffleElementSize { .. }
            | Self::InvalidSoftLinkTarget(..)
            | Self::InvalidSohmBTreeType(..)
            | Self::InvalidSohmIndexCount(..)
            | Self::InvalidSohmIndexKind(..)
            | Self::InvalidSohmListSignature
            | Self::InvalidSohmRecordLocation(..)
            | Self::InvalidSohmTableSignature
            | Self::InvalidSohmTableVersion(..)
            | Self::InvalidSpaceAllocationTime(..)
            | Self::InvalidStringPadding(..)
            | Self::InvalidSymbolTableCacheType(..)
            | Self::InvalidSymbolTableNodeSignature
            | Self::InvalidSymbolTableNodeSymbolCount { .. }
            | Self::InvalidSymbolTableNodeVersion(..)
            | Self::InvalidUserblockSize(..)
            | Self::InvalidVariableLengthReservedBits(..)
            | Self::InvalidVariableLengthSequenceMetadata { .. }
            | Self::InvalidVariableLengthSize { .. }
            | Self::InvalidVariableLengthSubtype(..)
            | Self::InvalidZfpBitBudget { .. }
            | Self::InvalidZfpRate { .. }
            | Self::InvalidZfpRateForScalar { .. }
            | Self::LengthTooLarge { .. }
            | Self::LibverBoundsUnsatisfiable { .. }
            | Self::LibverTooOldForContent { .. }
            | Self::LogicalDataSizeMismatch { .. }
            | Self::LogicalShapeDataMismatch { .. }
            | Self::MisplacedGlobalHeapFreeSpace { .. }
            | Self::MissingAttributeCreationOrder
            | Self::MissingDenseAttributeCreationOrderIndex
            | Self::MissingDenseAttributeNameIndex
            | Self::MissingDenseLinkCreationOrderIndex
            | Self::MissingDenseLinkNameIndex
            | Self::MissingFractalHeapBlock { .. }
            | Self::MissingLinkCreationOrder
            | Self::MissingNumericDatatypeProperty { .. }
            | Self::NestingDepthExceeded
            | Self::NumericElementTooWide { .. }
            | Self::ObjectHeaderAllocationLengthMismatch { .. }
            | Self::ObjectHeaderChunkOverlap { .. }
            | Self::ObjectHeaderMessageTooLarge { .. }
            | Self::ObjectHeaderMessageTypeMismatch { .. }
            | Self::ObjectHeaderMessageTypeTooLarge(..)
            | Self::ObjectHeaderNotAGroup
            | Self::OffsetOverflow { .. }
            | Self::OpaqueTagTooLong { .. }
            | Self::OverlappingFloatingPointFields { .. }
            | Self::PartialEdgeSkipRequiresChunking
            | Self::PathNotFound(..)
            | Self::ReferenceWidthUnsupported { .. }
            | Self::RegionOutOfBounds { .. }
            | Self::RegionRankMismatch { .. }
            | Self::RegionStrideRankMismatch { .. }
            | Self::ResourceLimit { .. }
            | Self::SerializationError(..)
            | Self::ShapeDataMismatch { .. }
            | Self::SharedFlagForInlineMessage { .. }
            | Self::SharedMessageForbidsSharing { .. }
            | Self::SharedMessageMissing { .. }
            | Self::SignatureNotFound
            | Self::SoftLinkTraversalLimit { .. }
            | Self::SohmIndexMissing(..)
            | Self::Source(..)
            | Self::StridedRegionOutOfBounds { .. }
            | Self::SuperblockStatusFlagsTooWide { .. }
            | Self::TimestampClockUnavailable
            | Self::TinyHeapIdPayloadExceedsCapacity { .. }
            | Self::TinyHeapIdPayloadLengthTooLarge { .. }
            | Self::TinyHeapIdWidthTooSmall(..)
            | Self::TrailingMetadataBytes { .. }
            | Self::TruncatedFile { .. }
            | Self::TypeMismatch { .. }
            | Self::UnalignedGlobalHeapCapacity { .. }
            | Self::UnalignedGlobalHeapCollection { .. }
            | Self::UndefinedContinuationAddress
            | Self::UndefinedLocalHeapDataSegment
            | Self::UnexpectedEof { .. }
            | Self::UnexpectedHugeObjectBTree { .. }
            | Self::UnexpectedSourceEof { .. }
            | Self::UnknownCommittedDatatype(..)
            | Self::UnreadableFillValue
            | Self::UnresolvedSharedMessage(..)
            | Self::UnsupportedComplexForm { .. }
            | Self::UnsupportedCompoundV1Permutation(..)
            | Self::UnsupportedDataspacePermutation { .. }
            | Self::UnsupportedExternalStorage
            | Self::UnsupportedFileSpaceInfoVersion(..)
            | Self::UnsupportedFillValueVersion(..)
            | Self::UnsupportedFilter { .. }
            | Self::UnsupportedFilteredHeapObject
            | Self::UnsupportedFloatingPointLayout { .. }
            | Self::UnsupportedFractalHeapIdVersion(..)
            | Self::UnsupportedMessage(..)
            | Self::UnsupportedSerializedSectionClass { .. }
            | Self::UnsupportedSohmReference
            | Self::UnsupportedVaxByteOrder
            | Self::UnsupportedVersion(..)
            | Self::UnsupportedVirtualLayout
            | Self::UnsupportedZfp(..)
            | Self::UnterminatedLocalHeapName { .. }
            | Self::UserblockContentTooLarge { .. }
            | Self::UserblockNotPageAligned(..)
            | Self::ValueTooLargeForPlatform { .. }
            | Self::ValueTooLargeForRepresentation { .. }
            | Self::VariableLengthByteLimitExceeded { .. }
            | Self::VariableLengthElementLimitExceeded { .. }
            | Self::VariableLengthProviderUnsupported { .. }
            | Self::VlDataError(..)
            | Self::WrongLayout
            | Self::ZeroBTreeKValue { .. }
            | Self::ZeroFixedStringWidth
            | Self::ZeroRegionStride { .. }
            | Self::ZeroSizedDatatype { .. } => None,
        }
    }
}

/// A field in an [`FormatError::IncompleteAttributeInfo`] diagnostic.
///
/// "The Attribute Info Message" of the [format specification, version 4.0][spec] defines
/// these version 0 fields.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_attrinfo
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttributeInfoField {
    /// The version byte at the start of the body.
    Version,
    /// The flags byte for tracking and indexing creation order.
    Flags,
    /// The maximum creation index, present when the object tracks creation order.
    MaximumCreationIndex,
    /// The address of the fractal heap for dense attribute messages.
    FractalHeapAddress,
    /// The address of the version 2 B-tree for attribute names.
    NameIndexAddress,
    /// The address of the version 2 B-tree for creation order, present when indexing is enabled.
    CreationOrderIndexAddress,
}

impl fmt::Display for AttributeInfoField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Version => "version",
            Self::Flags => "flags",
            Self::MaximumCreationIndex => "maximum creation index",
            Self::FractalHeapAddress => "fractal heap address",
            Self::NameIndexAddress => "name index address",
            Self::CreationOrderIndexAddress => "creation-order index address",
        })
    }
}

fn write_region_range(
    formatter: &mut fmt::Formatter<'_>,
    start: Bound<u64>,
    end: Bound<u64>,
) -> fmt::Result {
    match start {
        Bound::Unbounded => {}
        Bound::Included(value) => write!(formatter, "{value}")?,
        Bound::Excluded(value) => write!(formatter, "({value})")?,
    }
    match end {
        Bound::Unbounded => formatter.write_str(".."),
        Bound::Excluded(value) => write!(formatter, "..{value}"),
        Bound::Included(value) => write!(formatter, "..={value}"),
    }
}
