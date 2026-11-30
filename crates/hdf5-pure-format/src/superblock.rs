//! The superblock parser and writer.
//!
//! A caller reads the bytes of each range the parser returns and passes them back to it.
//! [`SuperblockLocator`] returns the range of each candidate address, [`SuperblockSignature`] the
//! range of the fields that fix the superblock's length, and [`SuperblockRef`] the range of the
//! whole superblock.
//!
//! The superblock is defined in "Format Signature and Superblock" of the [format specification,
//! version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::__private::{self, SuperblockFields};
use hdf5_pure_core::PhysicalAddress;
pub(crate) use hdf5_pure_core::Superblock;
use hdf5_pure_core::{SuperblockStatus, SuperblockVersion};

use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::bytes;
use crate::checksum;
use crate::codec::{Encode, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::signature::HDF5_SIGNATURE;
use crate::width::FormatWidths;
use crate::width::OffsetWidth;

/// The address and length widths of a version 2 or 3 superblock.
///
/// The writer records both widths and uses the address width for all four address fields.
/// These fields are defined in "Format Signature and Superblock" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModernSuperblockLayout {
    widths: FormatWidths,
}

impl ModernSuperblockLayout {
    /// Selects the file widths for size planning and encoding.
    pub const fn new(widths: FormatWidths) -> Self {
        Self { widths }
    }

    /// Checks the fields needed to write a version 2 or 3 superblock.
    ///
    /// Preserves the version and all eight consistency flag bits. The base and end-of-file
    /// addresses are absolute file addresses. The root and extension addresses are stored
    /// relative to `base`.
    /// For `extension`, [`None`], the offset width's undefined marker, and [`u64::MAX`]
    /// all represent an absent extension.
    ///
    /// Checks the version first, then the base, extension, end-of-file, and root addresses
    /// in their stored order.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedVersion`] for version 0 or 1,
    /// [`FormatError::AddressTooLarge`] if a required address or defined extension exceeds the
    /// offset width, or [`FormatError::DefinedAddressIsUndefined`] if the base, end-of-file, or
    /// root address equals that width's undefined marker.
    ///
    /// # Examples
    ///
    /// See [`PreparedSuperblock::write_into`] for an example with independent widths and a
    /// nonzero base address.
    pub fn prepare(
        self,
        status: SuperblockStatus,
        base: BaseAddress,
        extension: Option<StoredAddress>,
        eof: PhysicalAddress,
        root: StoredAddress,
    ) -> Result<PreparedSuperblock, FormatError> {
        let flags = match status {
            SuperblockStatus::Two(flags) | SuperblockStatus::Three(flags) => flags,
            SuperblockStatus::Zero(_) | SuperblockStatus::One(_) => {
                return Err(FormatError::UnsupportedVersion(status.version().get()));
            }
        };
        let width = self.widths.offsets;
        bytes::require_defined_offset(base.get(), width)?;
        let extension = match extension {
            None => DecodedStoredAddress::Undefined,
            Some(address) if address.is_undefined(width) || address.get() == u64::MAX => {
                DecodedStoredAddress::Undefined
            }
            Some(address) => DecodedStoredAddress::Defined(address),
        }
        .to_stored(width)?;
        bytes::require_defined_offset(eof.get(), width)?;
        bytes::require_defined_offset(root.get(), width)?;
        Ok(PreparedSuperblock {
            layout: self,
            version: status.version().get(),
            flags,
            addresses: [base.get(), extension.get(), eof.get(), root.get()],
        })
    }

    /// Returns the complete encoded length including the checksum.
    ///
    /// The signature, version, widths, flags, and checksum occupy 16 bytes. Each of the four
    /// addresses occupies the selected offset width.
    pub const fn encoded_size(self) -> usize {
        modern_superblock_size(self.widths.offsets)
    }
}

/// A version 2 or 3 superblock with checked fields ready for encoding.
///
/// Preparation retains the fields by value and checks the addresses once. Repeated calls to
/// [`Self::write_into`] allocate no memory.
#[derive(Debug)]
pub struct PreparedSuperblock {
    layout: ModernSuperblockLayout,
    version: u8,
    flags: u8,
    addresses: [u64; ADDRESS_COUNT],
}

impl PreparedSuperblock {
    /// Prepares the modern fields of `superblock` for bounded encoding.
    ///
    /// # Errors
    ///
    /// Propagates version and address errors from [`ModernSuperblockLayout::prepare`].
    pub fn new(superblock: &Superblock) -> Result<Self, FormatError> {
        ModernSuperblockLayout::new(FormatWidths {
            offsets: superblock.offset_size,
            lengths: superblock.length_size,
        })
        .prepare(
            superblock.status(),
            superblock.base_address,
            superblock.superblock_extension_address,
            PhysicalAddress::new(superblock.eof_address),
            superblock.root_group_address,
        )
    }

    /// Returns the exact byte count required to write this superblock, including its checksum.
    pub fn encoded_size(&self) -> usize {
        self.encoded_len()
    }

    /// Writes the superblock at the start of `output` and returns its encoded length.
    ///
    /// Always writes the Jenkins lookup3 checksum over the preceding bytes. Leaves bytes after
    /// the superblock unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `output` is shorter than [`Self::encoded_size`].
    /// The error reports the encoded length as `expected` and `output.len()` as `available`.
    /// Leaves the destination unchanged on error.
    ///
    /// # Examples
    ///
    /// Writes a version 3 superblock with two-byte addresses and four-byte lengths.
    ///
    /// ```
    /// use hdf5_pure_core::__private::{BaseAddressExt, StoredAddressExt};
    /// use hdf5_pure_core::{BaseAddress, PhysicalAddress, StoredAddress, SuperblockStatus};
    /// use hdf5_pure_format::FormatError;
    /// use hdf5_pure_format::__private::{FormatWidths, ModernSuperblockLayout, PreparedSuperblock};
    ///
    /// let layout = ModernSuperblockLayout::new(FormatWidths::from_sizes(2, 4)?);
    /// let prepared = layout.prepare(
    ///     SuperblockStatus::Three(0),
    ///     BaseAddress::new(512),
    ///     None,
    ///     PhysicalAddress::new(640),
    ///     StoredAddress::new(24),
    /// )?;
    /// let mut output = [0xa5; PreparedSuperblock::MAX_ENCODED_SIZE];
    /// let written = prepared.write_into(&mut output)?;
    /// assert_eq!(written, layout.encoded_size());
    /// let expected = [
    ///     0x89, b'H', b'D', b'F', b'\r', b'\n', 0x1a, b'\n',
    ///     3, 2, 4, 0,
    ///     0, 2, 0xff, 0xff, 0x80, 2, 24, 0,
    ///     0xd7, 0x50, 0x50, 0x81,
    /// ];
    /// assert_eq!(&output[..written], &expected);
    /// assert!(output[written..].iter().all(|&byte| byte == 0xa5));
    /// # Ok::<(), FormatError>(())
    /// ```
    pub fn write_into(&self, output: &mut [u8]) -> Result<usize, FormatError> {
        Ok(self.encode_into(output)?)
    }

    /// Writes the fields and checksum into a slice of exactly [`Self::encoded_size`] bytes.
    ///
    /// # Panics
    ///
    /// Panics if `output` is shorter than the fixed prefix and checksum.
    fn write_superblock(&self, output: &mut [u8]) {
        let (content, checksum_field) = output.split_at_mut(output.len() - CHECKSUM_LEN);
        let (prefix, addresses) = content.split_at_mut(V2_V3_FIXED_LEN);
        let (signature, fields) = prefix.split_at_mut(HDF5_SIGNATURE.len());
        let widths = self.layout.widths;
        signature.copy_from_slice(&HDF5_SIGNATURE);
        fields.copy_from_slice(&[
            self.version,
            widths.offsets.get(),
            widths.lengths.get(),
            self.flags,
        ]);
        let width = usize::from(widths.offsets.get());
        for (field, address) in addresses.chunks_exact_mut(width).zip(self.addresses) {
            field.copy_from_slice(&address.to_le_bytes()[..width]);
        }
        checksum_field.copy_from_slice(&checksum::jenkins_lookup3(content).to_le_bytes());
    }

    /// The complete encoded length of a superblock with eight-byte addresses.
    pub const MAX_ENCODED_SIZE: usize = modern_superblock_size(OffsetWidth::Eight);
}

impl Encode for PreparedSuperblock {
    type Error = bytes::UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.layout.encoded_size()
    }

    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let required = self.encoded_len();
        let available = output.len();
        let superblock = output
            .get_mut(..required)
            .ok_or_else(|| bytes::UnexpectedEof::new(required, available))?;
        self.write_superblock(superblock);
        Ok(required)
    }
}

impl Sealed for PreparedSuperblock {}

/// Encodes a version 2 or 3 superblock into an owned buffer, including its checksum.
///
/// # Errors
///
/// Propagates version and address errors from [`PreparedSuperblock::new`].
pub fn serialize_superblock(superblock: &Superblock) -> Result<Vec<u8>, FormatError> {
    let prepared = PreparedSuperblock::new(superblock)?;
    let mut bytes = vec![0; prepared.encoded_size()];
    prepared.write_superblock(&mut bytes);
    Ok(bytes)
}

// Section `subsec_fmt4_boot_super`, version 4.0, specifies four offset-width addresses.
const fn modern_superblock_size(offsets: OffsetWidth) -> usize {
    V2_V3_FIXED_LEN + ADDRESS_COUNT * offsets.get() as usize + CHECKSUM_LEN
}

/// A candidate address in the search for the superblock signature.
///
/// The candidates are byte 0, byte 512, and then each address twice the previous one, the
/// addresses defined in "Format Signature and Superblock" of the [format specification, version
/// 4.0][spec]. The last candidate is 2^63, the largest power of two a `u64` holds. A caller reads
/// the bytes of [`parse_range`](Self::parse_range) and passes them to [`parse`](Self::parse),
/// which returns the locator of the next candidate while the signature is absent.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SuperblockLocator {
    candidate: PhysicalAddress,
}

impl SuperblockLocator {
    /// Creates the locator of the first candidate, byte 0.
    pub const fn new() -> Self {
        Self {
            candidate: PhysicalAddress::new(FIRST_CANDIDATE),
        }
    }

    /// Parses the bytes a caller read for this candidate.
    ///
    /// Returns one of:
    ///
    /// - [`SuperblockCandidate::Present`] if the bytes start with the signature
    /// - [`SuperblockCandidate::Exhausted`] if the signature is absent and the source ends before
    ///   the end of this candidate's range, or this candidate is the last
    /// - [`SuperblockCandidate::Absent`] with the locator of the next candidate otherwise
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if the region of a
    /// [`SuperblockCandidateRead::Bytes`] read does not contain [`parse_range`](Self::parse_range),
    /// or the region of a [`SuperblockCandidateRead::EndOfSource`] read starts after the candidate
    /// or ends before it.
    pub fn parse(
        self,
        read: SuperblockCandidateRead<'_>,
    ) -> Result<SuperblockCandidate, FormatError> {
        let range = self.parse_range()?;
        let (bytes, next) = match read {
            SuperblockCandidateRead::Bytes(region) => {
                (region.subregion(range)?.bytes(), self.next())
            }
            SuperblockCandidateRead::EndOfSource(region) => {
                let end = region.range().end().min(range.end());
                let held =
                    FileRange::new(range.start(), end.get().saturating_sub(range.start().get()))?;
                (region.subregion(held)?.bytes(), None)
            }
            SuperblockCandidateRead::PastExtent => return Ok(SuperblockCandidate::Exhausted),
        };
        Ok(if bytes.starts_with(&HDF5_SIGNATURE) {
            SuperblockCandidate::Present(SuperblockSignature {
                address: self.candidate,
            })
        } else {
            next.map_or(SuperblockCandidate::Exhausted, SuperblockCandidate::Absent)
        })
    }

    /// Returns the range a caller reads for this candidate, the
    /// [`CANDIDATE_LEN`](Self::CANDIDATE_LEN) bytes at the candidate address.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the range ends past [`u64::MAX`]. The range of
    /// every candidate ends below it.
    pub fn parse_range(&self) -> Result<FileRange, FormatError> {
        FileRange::new(self.candidate, Self::CANDIDATE_LEN.to_u64())
    }

    fn next(&self) -> Option<Self> {
        let candidate = match self.candidate.get() {
            FIRST_CANDIDATE => SECOND_CANDIDATE,
            candidate => candidate.checked_mul(2)?,
        };
        Some(Self {
            candidate: PhysicalAddress::new(candidate),
        })
    }

    /// The length in bytes of a candidate's range, which contains the signature, the version and
    /// the two width fields of every superblock version.
    ///
    /// Versions 0 and 1 store the free-space, root group entry and shared header versions and a
    /// reserved byte between the version and the widths, which fill the last two of the 15 bytes.
    /// Versions 2 and 3 store the widths right after the version. Both layouts are defined in
    /// "Format Signature and Superblock" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
    pub const CANDIDATE_LEN: usize = 15;
}

impl Default for SuperblockLocator {
    fn default() -> Self {
        Self::new()
    }
}

/// The bytes a caller read for a candidate of the superblock search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SuperblockCandidateRead<'a> {
    /// The source extends through the candidate's range, and the region contains that range.
    Bytes(FileRegion<'a>),
    /// The source ends inside the candidate's range, and the region contains the bytes from the
    /// candidate to the end of the source.
    EndOfSource(FileRegion<'a>),
    /// The candidate starts at or past the end of the source.
    PastExtent,
}

/// The result of parsing one candidate of the superblock search.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SuperblockCandidate {
    /// The signature is absent from the candidate, and the locator is the next candidate's.
    Absent(SuperblockLocator),
    /// The search ends without a signature.
    Exhausted,
    /// The signature starts at the candidate.
    Present(SuperblockSignature),
}

/// The address of a superblock signature, from a [`SuperblockCandidate::Present`].
///
/// A caller reads the bytes of [`parse_range`](Self::parse_range) and passes them to
/// [`parse`](Self::parse), which returns the range of the whole superblock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SuperblockSignature {
    address: PhysicalAddress,
}

impl SuperblockSignature {
    /// Parses the version and the two widths at the signature, and returns the superblock's range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain
    /// [`parse_range`](Self::parse_range), [`FormatError::SignatureNotFound`] if the bytes at the
    /// address do not start with the signature, [`FormatError::UnsupportedVersion`] if the version
    /// is above 3, and [`FormatError::InvalidOffsetSize`] or [`FormatError::InvalidLengthSize`] if
    /// a width is not 2, 4, or 8.
    pub fn parse(&self, region: FileRegion<'_>) -> Result<SuperblockRef, FormatError> {
        let candidate =
            SuperblockCandidateFields::parse(region.subregion(self.parse_range()?)?.bytes())?;
        Ok(SuperblockRef {
            range: FileRange::new(self.address, candidate.encoded_len().to_u64())?,
        })
    }

    /// Returns the physical address of the signature's first byte.
    pub const fn address(&self) -> PhysicalAddress {
        self.address
    }

    /// Returns the range a caller reads for [`parse`](Self::parse), the
    /// [`SuperblockLocator::CANDIDATE_LEN`] bytes at the signature.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the range ends past [`u64::MAX`]. The range at
    /// every address a [`SuperblockLocator`] returns ends below it.
    pub fn parse_range(&self) -> Result<FileRange, FormatError> {
        FileRange::new(self.address, SuperblockLocator::CANDIDATE_LEN.to_u64())
    }
}

/// The range of a superblock, from its signature to its last field.
///
/// A caller reads the bytes of [`parse_range`](Self::parse_range) and passes them to
/// [`parse`](Self::parse).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SuperblockRef {
    range: FileRange,
}

impl SuperblockRef {
    /// Parses the superblock in `region` and returns its fields and its validated widths.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain
    /// [`parse_range`](Self::parse_range), or if the version and the widths in `region` give a
    /// longer superblock than that range. Returns the errors [`SuperblockSignature::parse`]
    /// returns for the signature, the version and the widths,
    /// [`FormatError::InvalidGroupLeafNodeK`] if a version 0 or 1 superblock stores 0 in its "Group
    /// Leaf Node K" field, and, under the `checksum` feature, [`FormatError::ChecksumMismatch`] if
    /// the checksum of a version 2 or 3 superblock does not match its bytes.
    pub fn parse(&self, region: FileRegion<'_>) -> Result<(Superblock, FormatWidths), FormatError> {
        let Self { range } = *self;
        let held = region.subregion(range)?;
        let mut cursor = bytes::ByteCursor::new(held.bytes());
        let candidate = SuperblockCandidateFields::read(&mut cursor)?;
        let required = FileRange::new(range.start(), candidate.encoded_len().to_u64())?;
        let bytes = held.subregion(required)?.bytes();
        let superblock = match candidate.version {
            SuperblockVersion::Zero | SuperblockVersion::One => {
                candidate.read_v0_or_v1(&mut cursor)?
            }
            SuperblockVersion::Two | SuperblockVersion::Three => {
                checksum::verify_trailing(bytes)?;
                candidate.read_v2_or_v3(&mut cursor)?
            }
        };
        if cursor.position() != bytes.len() {
            return Err(FormatError::Internal(format!(
                "the version {} superblock reader consumed {} of its {} bytes",
                candidate.version.get(),
                cursor.position(),
                bytes.len()
            )));
        }
        Ok((superblock, candidate.widths))
    }

    /// Returns the range a caller reads for [`parse`](Self::parse), the whole superblock.
    pub const fn parse_range(&self) -> FileRange {
        self.range
    }
}

/// The version and the two widths of a superblock, which a candidate's range contains and which
/// fix the superblock's length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SuperblockCandidateFields {
    version: SuperblockVersion,
    widths: FormatWidths,
}

impl SuperblockCandidateFields {
    fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::read(&mut bytes::ByteCursor::new(bytes))
    }

    fn read(cursor: &mut bytes::ByteCursor<'_>) -> Result<Self, FormatError> {
        if cursor.array::<{ HDF5_SIGNATURE.len() }>()? != HDF5_SIGNATURE {
            return Err(FormatError::SignatureNotFound);
        }
        let version = SuperblockVersion::try_from(cursor.u8()?)?;
        if matches!(version, SuperblockVersion::Zero | SuperblockVersion::One) {
            cursor.array::<V0_V1_VERSION_FIELDS_LEN>()?;
        }
        let offset_size = cursor.u8()?;
        let length_size = cursor.u8()?;
        Ok(Self {
            version,
            widths: FormatWidths::from_sizes(offset_size, length_size)?,
        })
    }

    fn encoded_len(self) -> usize {
        let offset = usize::from(self.widths.offsets.get());
        let length = usize::from(self.widths.lengths.get());
        let addresses = ADDRESS_COUNT * offset;
        // The root group symbol table entry stores its link name offset at the length width, as
        // `H5G_ent_decode` in `H5Gent.c` reads it (HDF5 1.8.23 and 2.2.0).
        let root_entry = length + offset + ROOT_ENTRY_TAIL_LEN;
        match self.version {
            SuperblockVersion::Zero => V0_V1_FIXED_LEN + addresses + root_entry,
            SuperblockVersion::One => V0_V1_FIXED_LEN + V1_FIELDS_LEN + addresses + root_entry,
            SuperblockVersion::Two | SuperblockVersion::Three => {
                modern_superblock_size(self.widths.offsets)
            }
        }
    }

    fn read_v0_or_v1(self, cursor: &mut bytes::ByteCursor<'_>) -> Result<Superblock, FormatError> {
        let Self { version, widths } = self;
        let FormatWidths { offsets, lengths } = widths;
        cursor.u8()?;
        let group_leaf_node_k = cursor.u16()?;
        if group_leaf_node_k == 0 {
            return Err(FormatError::InvalidGroupLeafNodeK);
        }
        let group_internal_node_k = cursor.u16()?;
        let status =
            SuperblockStatus::new(version, __private::superblock_status_flags(cursor.u32()?))?;
        let indexed_storage_internal_node_k = match version {
            SuperblockVersion::One => {
                let k = cursor.u16()?;
                cursor.u16()?;
                Some(k)
            }
            SuperblockVersion::Zero | SuperblockVersion::Two | SuperblockVersion::Three => None,
        };
        let base_address = BaseAddress::new(cursor.offset(offsets)?);
        let free_space_address = cursor.address(offsets)?;
        let eof_address = cursor.offset(offsets)?;
        let driver_info_address = cursor.address(offsets)?;
        cursor.length(lengths)?;
        let root_group_address = cursor.address(offsets)?;
        cursor.array::<ROOT_ENTRY_TAIL_LEN>()?;
        Ok(SuperblockFields {
            status,
            offset_size: offsets,
            length_size: lengths,
            base_address,
            eof_address,
            root_group_address,
            group_leaf_node_k: Some(group_leaf_node_k),
            group_internal_node_k: Some(group_internal_node_k),
            indexed_storage_internal_node_k,
            free_space_address: Some(free_space_address),
            driver_info_address: Some(driver_info_address),
            superblock_extension_address: None,
            checksum: None,
        }
        .build())
    }

    fn read_v2_or_v3(self, cursor: &mut bytes::ByteCursor<'_>) -> Result<Superblock, FormatError> {
        let Self { version, widths } = self;
        let FormatWidths { offsets, lengths } = widths;
        let status = SuperblockStatus::new(
            version,
            __private::superblock_status_flags(u32::from(cursor.u8()?)),
        )?;
        let base_address = BaseAddress::new(cursor.offset(offsets)?);
        let superblock_extension_address = cursor.address(offsets)?;
        let eof_address = cursor.offset(offsets)?;
        let root_group_address = cursor.address(offsets)?;
        let checksum = cursor.u32()?;
        Ok(SuperblockFields {
            status,
            offset_size: offsets,
            length_size: lengths,
            base_address,
            eof_address,
            root_group_address,
            group_leaf_node_k: None,
            group_internal_node_k: None,
            indexed_storage_internal_node_k: None,
            free_space_address: None,
            driver_info_address: None,
            superblock_extension_address: Some(superblock_extension_address),
            checksum: Some(checksum),
        }
        .build())
    }
}

const FIRST_CANDIDATE: u64 = 0;
const SECOND_CANDIDATE: u64 = 512;

const V0_V1_VERSION_FIELDS_LEN: usize = 4;

// The fields before the base address, of versions 0 and 1 and of versions 2 and 3, and the
// indexed storage K and its reserved bytes that version 1 adds: "Format Signature and
// Superblock", format specification version 4.0.
const V0_V1_FIXED_LEN: usize = 24;
const V1_FIELDS_LEN: usize = 4;
const V2_V3_FIXED_LEN: usize = 12;

// Base, free-space or superblock extension, end-of-file, and driver information or root group
// addresses: "Format Signature and Superblock", format specification version 4.0.
const ADDRESS_COUNT: usize = 4;

// The cache type, the reserved bytes and the scratch pad after the root group symbol table
// entry's object header address: "Symbol Table Entry", format specification version 4.0.
const ROOT_ENTRY_TAIL_LEN: usize = 24;

// The checksum of versions 2 and 3: "Format Signature and Superblock", format specification
// version 4.0.
const CHECKSUM_LEN: usize = 4;

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use test_util::superblock::v0;
    use test_util::superblock::v2;
    use test_util::widths::Widths;

    use super::*;
    use crate::address::StoredAddressExt;
    use crate::width::LengthWidth;

    #[rstest]
    #[case::at_0(0, &[0])]
    #[case::at_512(512, &[0, 512])]
    #[case::at_1024(1024, &[0, 512, 1024])]
    #[case::at_2048(2048, &[0, 512, 1024, 2048])]
    #[case::at_4096(4096, &[0, 512, 1024, 2048, 4096])]
    fn the_search_reads_each_candidate_up_to_the_signature(
        #[case] signature_at: u64,
        #[case] expected: &[u64],
    ) {
        let (visited, candidate) = search(signature_at + 4096, |start| {
            candidate_bytes(start == signature_at)
        });
        assert_eq!(visited, expected);
        assert_eq!(candidate, present(signature_at));
    }

    #[rstest]
    #[case::at_4_gib(1 << 32)]
    #[case::at_8_gib(1 << 33)]
    #[case::at_the_last_candidate(1 << 63)]
    fn the_search_reaches_a_candidate_past_32_bits(#[case] signature_at: u64) {
        let (visited, candidate) = search(u64::MAX, |start| candidate_bytes(start == signature_at));
        let doublings = signature_at.trailing_zeros() - SECOND_CANDIDATE.trailing_zeros();
        let expected: Vec<u64> = core::iter::once(FIRST_CANDIDATE)
            .chain((0..=doublings).map(|doubling| SECOND_CANDIDATE << doubling))
            .collect();
        assert_eq!(visited, expected);
        assert_eq!(candidate, present(signature_at));
    }

    #[test]
    fn a_search_without_a_signature_ends_at_the_first_candidate_past_the_extent() {
        let (visited, candidate) = search(5000, |_| candidate_bytes(false));
        assert_eq!(visited, [0, 512, 1024, 2048, 4096, 8192]);
        assert_eq!(candidate, SuperblockCandidate::Exhausted);
    }

    #[test]
    fn a_search_without_a_signature_ends_after_the_last_candidate() {
        let (visited, candidate) = search(u64::MAX, |_| candidate_bytes(false));
        // Byte 0 and the 55 powers of two from 2^9 to 2^63.
        assert_eq!(visited.len(), 56);
        assert_eq!(visited.last(), Some(&(1 << 63)));
        assert_eq!(candidate, SuperblockCandidate::Exhausted);
    }

    #[rstest]
    #[case::empty_source(0, &[0], SuperblockCandidate::Exhausted)]
    #[case::short_of_the_signature(515, &[0, 512], SuperblockCandidate::Exhausted)]
    #[case::short_of_the_version(520, &[0, 512], present(512))]
    fn a_source_that_ends_inside_a_candidate_ends_the_search(
        #[case] extent: u64,
        #[case] expected: &[u64],
        #[case] outcome: SuperblockCandidate,
    ) {
        let (visited, candidate) = search(extent, |start| candidate_bytes(start == 512));
        assert_eq!(visited, expected);
        assert_eq!(candidate, outcome);
    }

    #[test]
    fn a_signature_off_the_candidates_is_not_found() {
        let mut image = vec![0; 1024];
        image[100..108].copy_from_slice(&HDF5_SIGNATURE);
        assert_eq!(locate(&image), Err(FormatError::SignatureNotFound));
    }

    #[test]
    fn the_search_returns_the_earliest_signature() {
        let mut image = vec![0; 1024];
        image[..8].copy_from_slice(&HDF5_SIGNATURE);
        image[512..520].copy_from_slice(&HDF5_SIGNATURE);
        assert_eq!(locate(&image).unwrap().address(), PhysicalAddress::new(0));
    }

    #[rstest]
    #[case::bytes_short_of_the_candidate(false, 0, 14)]
    #[case::bytes_after_the_candidate_start(false, 1, 15)]
    #[case::end_of_source_after_the_candidate_start(true, 1, 15)]
    fn a_candidate_outside_the_region_returns_insufficient_region(
        #[case] end_of_source: bool,
        #[case] start: u64,
        #[case] length: u64,
    ) {
        let bytes = vec![0; usize::try_from(length).unwrap()];
        let region = FileRegion::new(
            FileRange::new(PhysicalAddress::new(start), length).unwrap(),
            &bytes,
        )
        .unwrap();
        let read = if end_of_source {
            SuperblockCandidateRead::EndOfSource(region)
        } else {
            SuperblockCandidateRead::Bytes(region)
        };
        assert_eq!(
            SuperblockLocator::new().parse(read),
            Err(FormatError::InsufficientRegion {
                required_start: 0,
                required_length: SuperblockLocator::CANDIDATE_LEN.to_u64(),
                provided_start: start,
                provided_length: length,
            })
        );
    }

    #[rstest]
    #[case::two_byte_fields(OffsetWidth::Two, LengthWidth::Two)]
    #[case::four_byte_fields(OffsetWidth::Four, LengthWidth::Four)]
    #[case::eight_byte_fields(OffsetWidth::Eight, LengthWidth::Eight)]
    fn a_version_0_or_1_superblock_of_every_width_parses_at_its_candidate(
        #[values(SuperblockVersion::Zero, SuperblockVersion::One)] version: SuperblockVersion,
        #[case] offsets: OffsetWidth,
        #[case] lengths: LengthWidth,
        #[values(0, 512, 1 << 33)] address: u64,
    ) {
        assert_parses_at(version, offsets, lengths, address);
    }

    #[rstest]
    fn a_version_2_or_3_superblock_of_every_width_parses_at_its_candidate(
        #[values(SuperblockVersion::Two, SuperblockVersion::Three)] version: SuperblockVersion,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
        #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
        #[values(0, 512, 1 << 33)] address: u64,
    ) {
        assert_parses_at(version, offsets, lengths, address);
    }

    // The width bytes are at 13 and 14 in versions 0 and 1, and at 9 and 10 in versions 2 and 3.
    #[rstest]
    #[case::version_0_offsets(SuperblockVersion::Zero, 13, 3, FormatError::InvalidOffsetSize(3))]
    #[case::version_1_offsets(SuperblockVersion::One, 13, 16, FormatError::InvalidOffsetSize(16))]
    #[case::version_1_lengths(SuperblockVersion::One, 14, 0, FormatError::InvalidLengthSize(0))]
    #[case::version_2_lengths(SuperblockVersion::Two, 10, 3, FormatError::InvalidLengthSize(3))]
    #[case::version_0_lengths(SuperblockVersion::Zero, 14, 16, FormatError::InvalidLengthSize(16))]
    #[case::version_2_offsets(SuperblockVersion::Two, 9, 0, FormatError::InvalidOffsetSize(0))]
    #[case::version_3_lengths(SuperblockVersion::Three, 10, 5, FormatError::InvalidLengthSize(5))]
    fn a_candidate_with_an_invalid_width_returns_its_width_error(
        #[case] version: SuperblockVersion,
        #[case] at: usize,
        #[case] width: u8,
        #[case] expected: FormatError,
    ) {
        let mut encoded = build(version, OffsetWidth::Eight, LengthWidth::Eight);
        encoded[at] = width;
        assert_eq!(
            locate(&encoded).unwrap().parse(region(&encoded)),
            Err(expected)
        );
    }

    #[rstest]
    #[case::version_4(4)]
    #[case::version_255(255)]
    fn a_candidate_of_an_unknown_version_returns_unsupported_version(#[case] version: u8) {
        let mut encoded = build(
            SuperblockVersion::Two,
            OffsetWidth::Eight,
            LengthWidth::Eight,
        );
        encoded[HDF5_SIGNATURE.len()] = version;
        assert_eq!(
            locate(&encoded).unwrap().parse(region(&encoded)),
            Err(FormatError::UnsupportedVersion(version))
        );
    }

    #[cfg(feature = "checksum")]
    #[rstest]
    #[case::version_2(SuperblockVersion::Two)]
    #[case::version_3(SuperblockVersion::Three)]
    fn a_superblock_whose_checksum_differs_returns_checksum_mismatch(
        #[case] version: SuperblockVersion,
    ) {
        let mut encoded = build(version, OffsetWidth::Eight, LengthWidth::Eight);
        let computed = u32::from_le_bytes(*encoded.last_chunk().unwrap());
        *encoded.last_mut().unwrap() ^= 0xFF;
        let region = region(&encoded);
        let superblock = locate(&encoded).unwrap().parse(region).unwrap();
        assert_eq!(
            superblock.parse(region),
            Err(FormatError::ChecksumMismatch {
                expected: computed ^ 0xFF00_0000,
                computed,
            })
        );
    }

    #[rstest]
    #[case::one_byte_short(0, SuperblockLocator::CANDIDATE_LEN - 1)]
    #[case::past_the_region(512, SuperblockLocator::CANDIDATE_LEN)]
    fn a_signature_region_short_of_the_candidate_returns_insufficient_region(
        #[case] address: u64,
        #[case] len: usize,
    ) {
        let encoded = build(
            SuperblockVersion::Two,
            OffsetWidth::Eight,
            LengthWidth::Eight,
        );
        let signature = SuperblockSignature {
            address: PhysicalAddress::new(address),
        };
        assert_eq!(
            signature.parse(region(&encoded[..len])),
            Err(FormatError::InsufficientRegion {
                required_start: address,
                required_length: SuperblockLocator::CANDIDATE_LEN.to_u64(),
                provided_start: 0,
                provided_length: len.to_u64(),
            })
        );
    }

    #[test]
    fn a_region_short_of_the_superblock_returns_insufficient_region() {
        let encoded = build(
            SuperblockVersion::Two,
            OffsetWidth::Eight,
            LengthWidth::Eight,
        );
        let superblock = locate(&encoded).unwrap().parse(region(&encoded)).unwrap();
        let short = &encoded[..encoded.len() - 1];
        assert_eq!(
            superblock.parse(region(short)),
            Err(FormatError::InsufficientRegion {
                required_start: 0,
                required_length: encoded.len() as u64,
                provided_start: 0,
                provided_length: short.len() as u64,
            })
        );
    }

    #[test]
    fn a_superblock_whose_version_changed_to_a_longer_one_returns_insufficient_region() {
        let encoded = build(
            SuperblockVersion::Zero,
            OffsetWidth::Eight,
            LengthWidth::Eight,
        );
        let superblock = locate(&encoded).unwrap().parse(region(&encoded)).unwrap();
        let mut changed = encoded.clone();
        changed[HDF5_SIGNATURE.len()] = SuperblockVersion::One.get();
        assert_eq!(
            superblock.parse(region(&changed)),
            Err(FormatError::InsufficientRegion {
                required_start: 0,
                required_length: (encoded.len() + V1_FIELDS_LEN) as u64,
                provided_start: 0,
                provided_length: encoded.len() as u64,
            })
        );
    }

    #[rstest]
    #[case::v0_optional_absent(SuperblockVersion::Zero, false)]
    #[case::v0_optional_defined(SuperblockVersion::Zero, true)]
    #[case::v1_optional_absent(SuperblockVersion::One, false)]
    #[case::v1_optional_defined(SuperblockVersion::One, true)]
    fn legacy_address_fields_reencode_in_stored_coordinates(
        #[case] version: SuperblockVersion,
        #[case] defined: bool,
        #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] width: OffsetWidth,
    ) {
        let widths = Widths::new(usize::from(width.get()), usize::from(width.get()));
        let builder = v0::Superblock::new(widths)
            .base_address(512)
            .eof_address(2048)
            .root_group(0, 96);
        let mut data = if version == SuperblockVersion::One {
            builder.version_1()
        } else {
            builder
        }
        .build();
        let fields = v0::Fields::read(&data, 0);
        let width_bytes = usize::from(width.get());
        if defined {
            let free_space_at = fields.eof_address_at - width_bytes;
            data[free_space_at..free_space_at + width_bytes]
                .copy_from_slice(&64u64.to_le_bytes()[..width_bytes]);
            let driver_at = fields.eof_address_at + width_bytes;
            data[driver_at..driver_at + width_bytes]
                .copy_from_slice(&128u64.to_le_bytes()[..width_bytes]);
        }
        let parsed = parse(&data);
        assert_eq!(parsed.base_address.get(), 512);
        assert_eq!(parsed.eof_address, 2048);
        assert_eq!(parsed.root_group_address.get(), 96);
        assert_eq!(
            parsed.free_space_address,
            Some(if defined {
                StoredAddress::new(64)
            } else {
                StoredAddress::undefined(width)
            })
        );
        assert_eq!(
            parsed.driver_info_address,
            Some(if defined {
                StoredAddress::new(128)
            } else {
                StoredAddress::undefined(width)
            })
        );
        assert_eq!(parsed.superblock_extension_address, None);
        let root_at = fields.eof_address_at + LEGACY_ROOT_FIELDS_AFTER_EOF * width_bytes;
        let mut encoded = Vec::new();
        bytes::try_write_defined_offset(&mut encoded, parsed.root_group_address.get(), width)
            .unwrap();
        assert_eq!(encoded, data[root_at..root_at + width_bytes]);
        encoded.clear();
        bytes::try_write_defined_offset(&mut encoded, parsed.eof_address, width).unwrap();
        assert_eq!(
            encoded,
            data[fields.eof_address_at..fields.eof_address_at + width_bytes]
        );
    }

    #[rstest]
    fn a_group_leaf_node_k_of_zero_is_rejected(
        #[values(SuperblockVersion::Zero, SuperblockVersion::One)] version: SuperblockVersion,
    ) {
        let builder = v0::Superblock::new(Widths::EIGHT).group_leaf_node_k(0);
        let data = match version {
            SuperblockVersion::One => builder.version_1(),
            _ => builder,
        }
        .build();
        let image = region(&data);
        let superblock = SuperblockSignature {
            address: PhysicalAddress::new(0),
        }
        .parse(image)
        .unwrap();
        assert_eq!(
            superblock.parse(image).unwrap_err(),
            FormatError::InvalidGroupLeafNodeK
        );
    }

    // HDF5 1.8.23 wrote the file with `H5Pset_sym_k(8, 16)` and `H5Pset_istore_k(64)`.
    #[test]
    fn parse_v1_against_a_c_written_superblock() {
        let data: &[u8] = include_bytes!("../../../tests/data/c/1.8/v1_superblock.h5");
        let sb = parse(data);

        assert_eq!(sb.version(), SuperblockVersion::One);
        assert_eq!(sb.offset_size, OffsetWidth::Eight);
        assert_eq!(sb.length_size, LengthWidth::Eight);

        // `H5Pset_sym_k(fcpl, 8, 16)` is (internal, leaf), the C library's
        // argument order, which is the reverse of the on-disk order. Version 0
        // also defines these two. The chunk B-tree K below is the one field
        // the version 1 layout adds, and the only one whose non-default value
        // makes the C library write a version 1 superblock at all.
        assert_eq!(sb.group_leaf_node_k, Some(16));
        assert_eq!(sb.group_internal_node_k, Some(8));
        assert_eq!(sb.indexed_storage_internal_node_k, Some(64));

        // The file was closed cleanly, so no status bit is set. Asserted beside
        // the K values because the chunk B-tree K directly follows this field:
        // this field is what every `File::open` consults on a version 3
        // superblock, so a parser that confuses the two passes a wrong value to
        // the open path. It cannot reach a rejection *here*:
        // `file_lock::check_status_flags` returns early below version 3, which is
        // why this asserts what was parsed, and not that the file opens.
        assert_eq!(sb.consistency_flags().bits(), 0);

        assert_eq!(sb.base_address, BaseAddress::ZERO);
        assert_eq!(sb.eof_address, data.len() as u64);
    }

    #[rstest]
    #[case::above_byte_limit(0x100)]
    #[case::swmr_with_high_bit(0x8000_0004)]
    #[case::all_bits(u32::MAX)]
    fn modern_superblocks_reject_status_flags_wider_than_one_byte(
        #[case] bits: u32,
        #[values(SuperblockVersion::Two, SuperblockVersion::Three)] version: SuperblockVersion,
    ) {
        let legacy = v0::Superblock::new(Widths::EIGHT)
            .consistency_flags(bits)
            .build();
        let mut modern = parse(&build(version, OffsetWidth::Eight, LengthWidth::Eight));
        let before = modern.clone();
        assert_eq!(
            modern.set_consistency_flags(parse(&legacy).consistency_flags()),
            Err(FormatError::SuperblockStatusFlagsTooWide { bits })
        );
        assert_eq!(modern, before);
    }

    #[rstest]
    #[case::clear(0, 0)]
    #[case::write_mark(1, 0)]
    #[case::swmr_mark(4, 0)]
    #[case::write_and_swmr_marks(5, 0)]
    #[case::swmr_with_high_bit(0x8000_0004, 0x8000_0000)]
    #[case::all_bits(u32::MAX, 0xFFFF_FFFA)]
    fn legacy_status_flags_preserve_every_observed_bit(
        #[case] bits: u32,
        #[case] unknown: u32,
        #[values(SuperblockVersion::Zero, SuperblockVersion::One)] version: SuperblockVersion,
    ) {
        let builder = v0::Superblock::new(Widths::EIGHT).consistency_flags(bits);
        let data = if version == SuperblockVersion::One {
            builder.version_1()
        } else {
            builder
        }
        .build();
        let flags = parse(&data).consistency_flags();
        assert_eq!((flags.bits(), flags.unknown_bits()), (bits, unknown));
    }

    #[rstest]
    fn modern_status_flags_round_trip_every_observed_bit(
        #[values(SuperblockVersion::Two, SuperblockVersion::Three)] version: SuperblockVersion,
    ) {
        for bits in 0..=u8::MAX {
            let data = v2::Superblock::new(Widths::EIGHT)
                .version(version.get())
                .consistency_flags(bits)
                .build();
            let parsed = try_parse(&data)
                .unwrap_or_else(|err| panic!("{version:?} status byte {bits:#04x}: {err:?}"));
            assert_eq!(
                (
                    parsed.consistency_flags().bits(),
                    parsed.consistency_flags().unknown_bits()
                ),
                (u32::from(bits), u32::from(bits & RESERVED_STATUS_BITS)),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                serialize_superblock(&parsed).as_ref(),
                Ok(&data),
                "{version:?} status byte {bits:#04x}",
            );
            let mut updated = parsed.clone();
            assert_eq!(
                updated.set_consistency_flags(SuperblockStatus::Three(0).flags()),
                Ok(()),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                (updated.version(), updated.consistency_flags().bits()),
                (version, 0),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                updated.set_consistency_flags(parsed.consistency_flags()),
                Ok(()),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                (updated.version(), updated.consistency_flags().bits()),
                (version, u32::from(bits)),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                updated.set_version(SuperblockVersion::Zero),
                Ok(()),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                updated.status(),
                SuperblockStatus::Zero(u32::from(bits)),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(
                updated.set_version(version),
                Ok(()),
                "{version:?} status byte {bits:#04x}",
            );
            assert_eq!(updated, parsed, "{version:?} status byte {bits:#04x}");
            assert_eq!(
                serialize_superblock(&updated).as_ref(),
                Ok(&data),
                "{version:?} status byte {bits:#04x}",
            );
        }
    }

    fn assert_parses_at(
        version: SuperblockVersion,
        offsets: OffsetWidth,
        lengths: LengthWidth,
        address: u64,
    ) {
        let encoded = build(version, offsets, lengths);
        let region = FileRegion::new(
            FileRange::new(PhysicalAddress::new(address), encoded.len() as u64).unwrap(),
            &encoded,
        )
        .unwrap();
        let mut locator = SuperblockLocator::new();
        let signature = loop {
            let range = locator.parse_range().unwrap();
            let read = if range.start() == region.range().start() {
                SuperblockCandidateRead::Bytes(region)
            } else {
                SuperblockCandidateRead::Bytes(
                    FileRegion::new(range, &[0; SuperblockLocator::CANDIDATE_LEN]).unwrap(),
                )
            };
            match locator.parse(read).unwrap() {
                SuperblockCandidate::Absent(next) => locator = next,
                SuperblockCandidate::Present(signature) => break signature,
                SuperblockCandidate::Exhausted => panic!("no signature at {address}"),
            }
        };
        let superblock = signature.parse(region).unwrap();
        assert_eq!(superblock.parse_range(), region.range());
        let (parsed, widths) = superblock.parse(region).unwrap();

        assert_eq!(widths, FormatWidths { offsets, lengths });
        assert_eq!(parsed.version(), version);
        assert_eq!(parsed.offset_size, offsets);
        assert_eq!(parsed.length_size, lengths);
        assert_eq!(parsed.base_address, BaseAddress::ZERO);
        assert_eq!(parsed.eof_address, 4096);
        assert_eq!(parsed.root_group_address.get(), 96);
        match version {
            SuperblockVersion::Zero | SuperblockVersion::One => {
                assert_eq!(parsed.group_leaf_node_k, Some(4));
                assert_eq!(parsed.group_internal_node_k, Some(16));
                assert_eq!(
                    parsed.indexed_storage_internal_node_k,
                    (version == SuperblockVersion::One).then_some(64)
                );
                assert_eq!(parsed.consistency_flags().bits(), 1);
                assert_eq!(parsed.checksum, None);
            }
            _ => {
                assert_eq!(parsed.group_leaf_node_k, None);
                assert_eq!(parsed.consistency_flags().bits(), 1);
                assert_eq!(
                    parsed.checksum,
                    Some(u32::from_le_bytes(*encoded.last_chunk().unwrap()))
                );
                assert_eq!(serialize_superblock(&parsed).unwrap(), encoded);
            }
        }
    }

    fn search(
        extent: u64,
        candidate: impl Fn(u64) -> [u8; SuperblockLocator::CANDIDATE_LEN],
    ) -> (Vec<u64>, SuperblockCandidate) {
        let mut locator = SuperblockLocator::new();
        let mut visited = Vec::new();
        loop {
            let range = locator.parse_range().unwrap();
            let start = range.start().get();
            visited.push(start);
            let bytes = candidate(start);
            let read = if start >= extent {
                SuperblockCandidateRead::PastExtent
            } else if range.end().get() > extent {
                let held = FileRange::new(range.start(), extent - start).unwrap();
                SuperblockCandidateRead::EndOfSource(
                    FileRegion::new(held, &bytes[..usize::try_from(extent - start).unwrap()])
                        .unwrap(),
                )
            } else {
                SuperblockCandidateRead::Bytes(FileRegion::new(range, &bytes).unwrap())
            };
            match locator.parse(read).unwrap() {
                SuperblockCandidate::Absent(next) => locator = next,
                outcome => return (visited, outcome),
            }
        }
    }

    fn candidate_bytes(signed: bool) -> [u8; SuperblockLocator::CANDIDATE_LEN] {
        let mut bytes = [0; SuperblockLocator::CANDIDATE_LEN];
        if signed {
            bytes[..HDF5_SIGNATURE.len()].copy_from_slice(&HDF5_SIGNATURE);
        }
        bytes
    }

    const fn present(address: u64) -> SuperblockCandidate {
        SuperblockCandidate::Present(SuperblockSignature {
            address: PhysicalAddress::new(address),
        })
    }

    fn locate(image: &[u8]) -> Result<SuperblockSignature, FormatError> {
        let image = region(image);
        let extent = image.range().end();
        let mut locator = SuperblockLocator::new();
        loop {
            let range = locator.parse_range()?;
            let read = if range.start() >= extent {
                SuperblockCandidateRead::PastExtent
            } else if range.end() > extent {
                SuperblockCandidateRead::EndOfSource(image)
            } else {
                SuperblockCandidateRead::Bytes(image)
            };
            match locator.parse(read)? {
                SuperblockCandidate::Absent(next) => locator = next,
                SuperblockCandidate::Exhausted => return Err(FormatError::SignatureNotFound),
                SuperblockCandidate::Present(signature) => return Ok(signature),
            }
        }
    }

    fn parse(image: &[u8]) -> Superblock {
        try_parse(image).unwrap()
    }

    fn try_parse(image: &[u8]) -> Result<Superblock, FormatError> {
        let image = region(image);
        let superblock = SuperblockSignature {
            address: PhysicalAddress::new(0),
        }
        .parse(image)?;
        Ok(superblock.parse(image)?.0)
    }

    fn region(bytes: &[u8]) -> FileRegion<'_> {
        FileRegion::new(
            FileRange::new(PhysicalAddress::new(0), bytes.len() as u64).unwrap(),
            bytes,
        )
        .unwrap()
    }

    fn build(version: SuperblockVersion, offsets: OffsetWidth, lengths: LengthWidth) -> Vec<u8> {
        let widths = Widths::new(usize::from(offsets.get()), usize::from(lengths.get()));
        match version {
            SuperblockVersion::Zero | SuperblockVersion::One => {
                let builder = v0::Superblock::new(widths)
                    .consistency_flags(1)
                    .indexed_storage_internal_node_k(64)
                    .eof_address(4096)
                    .root_group(0, 96);
                match version {
                    SuperblockVersion::One => builder.version_1(),
                    _ => builder,
                }
                .build()
            }
            _ => v2::Superblock::new(widths)
                .version(version.get())
                .consistency_flags(1)
                .eof_address(4096)
                .root_header_address(96)
                .build(),
        }
    }

    // EOF, driver information and link name precede the root header: sections
    // `subsec_fmt4_boot_super` and `subsec_fmt4_infra_symboltableentry`, version 4.0.
    const LEGACY_ROOT_FIELDS_AFTER_EOF: usize = 3;
    /// The reserved bits of the version 3 file consistency field, defined in "Format Signature
    /// and Superblock" of the [format specification, version 4.0][spec].
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
    const RESERVED_STATUS_BITS: u8 = 0xFA;
}
