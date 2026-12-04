use alloc::format;
use core::cmp::Ordering;

use hdf5_pure_core::__private::{DecodedStoredAddress, FileRange, FileRegion};
use hdf5_pure_core::PhysicalAddress;

use crate::address::StoredAddress;
use crate::bytes;
use crate::codec::{DecodeFrame, Sealed};
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::width::{FormatWidths, OffsetWidth};

use super::header::{CHECKSUM_LEN, FreeSpaceManagerChecksumPolicy, FreeSpaceManagerHeaderFrame};

/// A physical reference to a version 0 free-space section list.
///
/// The complete allocation may be longer than the used bytes required for parsing. A
/// successful parse validates common framing and the header address. Client-specific record
/// validation and storage ownership are separate checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FreeSpaceManagerSectionListRef {
    range: FileRange,
    parse_range: FileRange,
    widths: FormatWidths,
    owner: StoredAddress,
}

impl FreeSpaceManagerSectionListRef {
    pub(super) fn new(
        frame: &FreeSpaceManagerHeaderFrame,
        header_addr: StoredAddress,
        address: PhysicalAddress,
    ) -> Result<Self, FormatError> {
        if frame.section_list_addr() == DecodedStoredAddress::Undefined {
            return Err(FormatError::InvalidFreeSpaceManager(
                "the header stores no section list address".into(),
            ));
        }
        let context = FreeSpaceManagerSectionListContext::new(
            frame.widths(),
            header_addr,
            frame.section_list_used(),
            FreeSpaceManagerChecksumPolicy::FeatureControlled,
        )?;
        Ok(Self {
            range: FileRange::new(address, frame.section_list_allocated())?,
            parse_range: FileRange::new(address, context.used_len())?,
            widths: context.widths(),
            owner: context.owner(),
        })
    }

    /// Borrows the record bytes after validating common section-list framing.
    ///
    /// Checks the signature, version, and stored header address. With the `checksum` feature,
    /// verifies the checksum at the end of [`parse_range`](Self::parse_range). Bytes in the
    /// allocation after that range are ignored. Client-specific records are not decoded.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::InsufficientRegion`] if `region` does not contain
    /// [`parse_range`](Self::parse_range), [`FormatError::ChecksumMismatch`] if the checksum
    /// differs with the `checksum` feature enabled, [`FormatError::UnsupportedVersion`] if
    /// the version is not 0, or [`FormatError::InvalidFreeSpaceManager`] if the signature or
    /// header address is invalid.
    pub fn parse<'a>(
        &self,
        region: FileRegion<'a>,
    ) -> Result<FreeSpaceManagerSectionListView<'a>, FormatError> {
        FreeSpaceManagerSectionListView::decode_frame(
            region.subregion(self.parse_range)?.bytes(),
            self.context(FreeSpaceManagerChecksumPolicy::FeatureControlled),
        )
    }

    /// Borrows the record bytes after validating framing and the trailing checksum.
    ///
    /// Checksum verification is required regardless of the `checksum` feature. Bytes after
    /// [`parse_range`](Self::parse_range) are excluded from the checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ChecksumMismatch`] if the stored checksum differs from the
    /// computed one. Other failures are the errors of [`parse`](Self::parse).
    pub fn parse_checked<'a>(
        &self,
        region: FileRegion<'a>,
    ) -> Result<FreeSpaceManagerSectionListView<'a>, FormatError> {
        FreeSpaceManagerSectionListView::decode_frame(
            region.subregion(self.parse_range)?.bytes(),
            self.context(FreeSpaceManagerChecksumPolicy::Required),
        )
    }

    /// Builds the decoding context for this section list with `checksum_policy`.
    ///
    /// Pass the returned context to [`FreeSpaceManagerSectionListView::decode_frame`] to decode
    /// the used section-list bytes.
    pub const fn context(
        &self,
        checksum_policy: FreeSpaceManagerChecksumPolicy,
    ) -> FreeSpaceManagerSectionListContext {
        FreeSpaceManagerSectionListContext {
            widths: self.widths,
            owner: self.owner,
            used_len: self.parse_range.length(),
            checksum_policy,
        }
    }

    /// Returns the complete physical allocation, including unused capacity.
    pub const fn range(&self) -> FileRange {
        self.range
    }

    /// Returns the used physical bytes, including the prefix and trailing checksum.
    pub const fn parse_range(&self) -> FileRange {
        self.parse_range
    }
}

/// Borrowed section-record bytes with validated common framing.
///
/// The prefix and checksum are excluded. The bytes may include padding and require
/// client-specific decoding before their section offsets or sizes are used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FreeSpaceManagerSectionListView<'a> {
    records: &'a [u8],
}

impl<'a> FreeSpaceManagerSectionListView<'a> {
    /// Returns the borrowed bytes between the prefix and checksum.
    pub const fn records(&self) -> &'a [u8] {
        self.records
    }
}

impl<'a> DecodeFrame<'a> for FreeSpaceManagerSectionListView<'a> {
    type Context = FreeSpaceManagerSectionListContext;
    type Error = FormatError;

    /// Decodes a version 0 free-space section list from an exact-length `frame`.
    ///
    /// `frame` holds the used section-list bytes, including the prefix and trailing four-byte
    /// checksum, and must be [`FreeSpaceManagerSectionListContext::used_len`] bytes long. Checks
    /// the `FSSE` signature, version 0, trailing checksum according to
    /// `context.checksum_policy()`, and owning header address. Borrows the record bytes between
    /// the prefix and checksum without decoding client-specific section records or trailing
    /// padding.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::ValueTooLargeForPlatform`] if `context.used_len()` exceeds
    /// [`usize::MAX`], [`FormatError::UnexpectedEof`] if `frame` is shorter than
    /// `context.used_len()`, or [`FormatError::TrailingMetadataBytes`] if bytes follow the used
    /// section list in `frame`. Returns [`FormatError::ChecksumMismatch`] if checksum
    /// verification fails under `context.checksum_policy()`, [`FormatError::UnsupportedVersion`]
    /// if the version is not 0, or [`FormatError::InvalidFreeSpaceManager`] if the signature is
    /// not `FSSE` or the stored header address differs from `context.owner()`.
    fn decode_frame(
        frame: &'a [u8],
        context: FreeSpaceManagerSectionListContext,
    ) -> Result<Self, FormatError> {
        let FreeSpaceManagerSectionListContext {
            widths,
            owner,
            used_len,
            checksum_policy,
        } = context;
        let used = used_len.to_usize()?;
        match frame.len().cmp(&used) {
            Ordering::Less => {
                return Err(FormatError::UnexpectedEof {
                    expected: used,
                    available: frame.len(),
                });
            }
            Ordering::Greater => {
                return Err(FormatError::TrailingMetadataBytes {
                    consumed: used,
                    frame_len: frame.len(),
                });
            }
            Ordering::Equal => {}
        }
        let offsets = widths.offsets;
        let prefix_len = section_list_prefix_len(offsets);
        let mut cursor = bytes::ByteCursor::new(frame);
        let signature = cursor.array::<{ FSSE_SIGNATURE.len() }>()?;
        if &signature != FSSE_SIGNATURE {
            return Err(FormatError::InvalidFreeSpaceManager(format!(
                "the section list signature is b\"{}\", not b\"{}\"",
                signature.escape_ascii(),
                FSSE_SIGNATURE.escape_ascii()
            )));
        }
        checksum_policy.verify_trailing(frame)?;
        let version = cursor.u8()?;
        if version != FSSE_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let owner_addr =
            match crate::width::decode_stored_address(offsets, frame, cursor.position())? {
                DecodedStoredAddress::Defined(addr) => addr,
                DecodedStoredAddress::Undefined => StoredAddress::undefined(offsets),
            };
        if owner_addr != owner {
            return Err(FormatError::InvalidFreeSpaceManager(format!(
                "the section list belongs to the header at {}, not to the header at {}",
                owner_addr.get(),
                owner.get()
            )));
        }
        Ok(Self {
            records: frame
                .get(prefix_len..frame.len() - CHECKSUM_LEN)
                .ok_or_else(|| {
                    FormatError::Internal("a parsed section list has no record range".into())
                })?,
        })
    }
}

impl Sealed for FreeSpaceManagerSectionListView<'_> {}

/// Checked structural parameters for decoding a version 0 free-space section list.
///
/// Constructed by [`FreeSpaceManagerSectionListRef::context`] or
/// [`FreeSpaceManagerSectionListContext::new`], and passed to
/// [`FreeSpaceManagerSectionListView::decode_frame`]. The section-list fields are defined in
/// "Free-space Index" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_infra_freespaceindex
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FreeSpaceManagerSectionListContext {
    widths: FormatWidths,
    owner: StoredAddress,
    used_len: u64,
    checksum_policy: FreeSpaceManagerChecksumPolicy,
}

impl FreeSpaceManagerSectionListContext {
    /// Validates section-list framing parameters and constructs a decoding context.
    ///
    /// `owner` is the owning manager header's base-relative address, and `used_len` is the used
    /// section-list length in bytes, including the prefix and trailing four-byte checksum.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if `owner` exceeds `widths.offsets`, or
    /// [`FormatError::InvalidFreeSpaceManager`] if `owner` is undefined at `widths.offsets` or
    /// `used_len` is shorter than the prefix and trailing checksum.
    pub fn new(
        widths: FormatWidths,
        owner: StoredAddress,
        used_len: u64,
        checksum_policy: FreeSpaceManagerChecksumPolicy,
    ) -> Result<Self, FormatError> {
        if owner.get() > StoredAddress::undefined(widths.offsets).get() {
            return Err(FormatError::AddressTooLarge {
                address: owner.get(),
                offset_size: widths.offsets.get(),
            });
        }
        if owner.is_undefined(widths.offsets) {
            return Err(FormatError::InvalidFreeSpaceManager(
                "the section list's expected header address is undefined".into(),
            ));
        }
        let minimum = (section_list_prefix_len(widths.offsets) + CHECKSUM_LEN).to_u64();
        if used_len < minimum {
            return Err(FormatError::InvalidFreeSpaceManager(format!(
                "the section list uses {used_len} bytes, fewer than its {minimum}-byte prefix and checksum"
            )));
        }
        Ok(Self {
            widths,
            owner,
            used_len,
            checksum_policy,
        })
    }

    /// Returns a copy of this context with `checksum_policy`.
    pub const fn with_checksum_policy(
        mut self,
        checksum_policy: FreeSpaceManagerChecksumPolicy,
    ) -> Self {
        self.checksum_policy = checksum_policy;
        self
    }

    /// Returns the file's offset and length widths.
    pub const fn widths(&self) -> FormatWidths {
        self.widths
    }

    /// Returns the owning manager header's base-relative address.
    pub const fn owner(&self) -> StoredAddress {
        self.owner
    }

    /// Returns the expected used section-list length in bytes, including the prefix and checksum.
    pub const fn used_len(&self) -> u64 {
        self.used_len
    }

    /// Returns the checksum verification policy applied to the trailing checksum.
    pub const fn checksum_policy(&self) -> FreeSpaceManagerChecksumPolicy {
        self.checksum_policy
    }

    /// Returns the length in bytes of the section-list prefix before the record bytes.
    pub const fn prefix_len(&self) -> usize {
        section_list_prefix_len(self.widths.offsets)
    }
}

/// Returns the length in bytes of the fields of a section list before its first set: the
/// signature, the version, and the header address.
pub(super) const fn section_list_prefix_len(offsets: OffsetWidth) -> usize {
    FSSE_SIGNATURE.len() + 1 + offsets.get() as usize
}

pub(super) const FSSE_SIGNATURE: &[u8; 4] = b"FSSE";

/// The version of a section list, the one version the format specification describes.
pub(super) const FSSE_VERSION: u8 = 0;
