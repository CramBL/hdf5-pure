use alloc::format;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::__private::{self, SuperblockFields, SuperblockStatus};
use hdf5_pure_core::EofAddress;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::SuperblockVersion;

use super::write::{self, ADDRESS_COUNT};
use crate::address::BaseAddress;
use crate::bytes;
use crate::checksum;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::signature::HDF5_SIGNATURE;
use crate::width::FormatWidths;

/// A candidate address in the search for the superblock signature.
///
/// The candidates are byte 0, byte 512, and then each address twice the previous one, the
/// addresses defined in "Format Signature and Superblock" of the [format specification, version
/// 4.0][spec]. The last candidate is 2^63, the largest power of two a `u64` holds. A caller reads
/// the bytes of [`parse_range`](Self::parse_range) and passes them to [`parse`](Self::parse),
/// which returns the locator of the next candidate while the signature is absent.
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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
    pub(super) address: PhysicalAddress,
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
    /// Leaf Node K" field, and [`FormatError::ChecksumMismatch`] if the checksum of a version 2 or
    /// 3 superblock does not match its bytes.
    pub fn parse(&self, region: FileRegion<'_>) -> Result<(Superblock, FormatWidths), FormatError> {
        let Self { range } = *self;
        let held = region.subregion(range)?;
        let superblock = match Superblock::decode_prefix(held.bytes(), ()) {
            Ok(parsed) => parsed.into_value(),
            Err(FormatError::UnexpectedEof { expected, .. }) => {
                let required = FileRange::new(range.start(), expected.to_u64())?;
                held.subregion(required)?;
                return Err(FormatError::UnexpectedEof {
                    expected,
                    available: held.bytes().len(),
                });
            }
            Err(err) => return Err(err),
        };
        let widths = FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        };
        Ok((superblock, widths))
    }

    /// Returns the range a caller reads for [`parse`](Self::parse), the whole superblock.
    pub const fn parse_range(&self) -> FileRange {
        self.range
    }
}

impl DecodePrefix<'_> for Superblock {
    type Context = ();
    type Error = FormatError;

    /// Decodes a version 0, 1, 2, or 3 superblock at the start of `input`.
    ///
    /// Reads the signature, version, and offset and length widths to determine the superblock's
    /// encoded length, then parses every field of that version and returns the superblock with
    /// its consumed byte count, ignoring trailing bytes. For versions 2 and 3, the decoder
    /// includes the trailing four-byte checksum in the consumed length and verifies it against the
    /// preceding bytes, and [`Superblock::checksum`] returns it.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the prefix fields or the
    /// encoded superblock length, with extents relative to the start of `input`,
    /// [`FormatError::SignatureNotFound`] if `input` does not start with the HDF5 signature,
    /// [`FormatError::UnsupportedVersion`] if the version is above 3,
    /// [`FormatError::InvalidOffsetSize`] or [`FormatError::InvalidLengthSize`] if a width is not
    /// 2, 4, or 8, [`FormatError::InvalidGroupLeafNodeK`] if a version 0 or 1 superblock stores 0
    /// in its "Group Leaf Node K" field, and [`FormatError::ChecksumMismatch`] if the checksum of
    /// a version 2 or 3 superblock does not match its preceding bytes.
    fn decode_prefix(input: &[u8], (): ()) -> Result<Parsed<Self>, Self::Error> {
        let mut cursor = bytes::ByteCursor::new(input);
        let candidate = SuperblockCandidateFields::read(&mut cursor)?;
        let encoded_len = candidate.encoded_len();
        let bytes = input
            .get(..encoded_len)
            .ok_or_else(|| bytes::UnexpectedEof::new(encoded_len, input.len()))?;
        let mut body = bytes::ByteCursor::with_position(bytes, cursor.position())?;
        let superblock = match candidate.version {
            SuperblockVersion::Zero | SuperblockVersion::One => {
                candidate.read_v0_or_v1(&mut body)?
            }
            SuperblockVersion::Two | SuperblockVersion::Three => {
                checksum::verify_trailing(bytes)?;
                candidate.read_v2_or_v3(&mut body)?
            }
        };
        if body.position() != bytes.len() {
            return Err(FormatError::Internal(format!(
                "the version {} superblock reader consumed {} of its {} bytes",
                candidate.version.get(),
                body.position(),
                bytes.len()
            )));
        }
        Ok(Parsed::from_prefix(superblock, bytes))
    }
}

impl DecodeFrame<'_> for Superblock {
    type Context = ();
    type Error = FormatError;

    /// Decodes a version 0, 1, 2, or 3 superblock that occupies all of `frame`.
    ///
    /// For versions 2 and 3, the decoder includes the trailing four-byte checksum in the frame and
    /// verifies it against the preceding bytes, and [`Superblock::checksum`] returns it.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the superblock in `frame`.
    #[inline]
    fn decode_frame(frame: &[u8], (): ()) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, ())?)
    }
}

impl Sealed for Superblock {}

/// Returns the encoded byte length of a version 0, 1, 2, or 3 superblock for `widths`.
pub fn superblock_encoded_len(version: SuperblockVersion, widths: FormatWidths) -> usize {
    SuperblockCandidateFields { version, widths }.encoded_len()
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
                write::modern_superblock_size(self.widths.offsets)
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
        let eof_address = EofAddress::new(cursor.offset(offsets)?);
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
        let eof_address = EofAddress::new(cursor.offset(offsets)?);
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

pub(super) const FIRST_CANDIDATE: u64 = 0;
pub(super) const SECOND_CANDIDATE: u64 = 512;

const V0_V1_VERSION_FIELDS_LEN: usize = 4;

// The fields before the base address, of versions 0 and 1 and of versions 2 and 3, and the
// indexed storage K and its reserved bytes that version 1 adds: "Format Signature and
// Superblock", format specification version 4.0.
const V0_V1_FIXED_LEN: usize = 24;
pub(super) const V1_FIELDS_LEN: usize = 4;

// The cache type, the reserved bytes and the scratch pad after the root group symbol table
// entry's object header address: "Symbol Table Entry", format specification version 4.0.
const ROOT_ENTRY_TAIL_LEN: usize = 24;
