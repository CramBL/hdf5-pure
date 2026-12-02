//! Checked encoder for version 2 and 3 superblocks.

use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_core::SuperblockStatus;

use crate::address::BaseAddress;
use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::bytes;
use crate::checksum;
use crate::codec::{Encode, Sealed};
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
pub(super) const fn modern_superblock_size(offsets: OffsetWidth) -> usize {
    V2_V3_FIXED_LEN + ADDRESS_COUNT * offsets.get() as usize + CHECKSUM_LEN
}

// The fields before the base address of versions 2 and 3: "Format Signature and Superblock",
// format specification version 4.0.
const V2_V3_FIXED_LEN: usize = 12;

// Base, free-space or superblock extension, end-of-file, and driver information or root group
// addresses: "Format Signature and Superblock", format specification version 4.0.
pub(super) const ADDRESS_COUNT: usize = 4;

// The checksum of versions 2 and 3: "Format Signature and Superblock", format specification
// version 4.0.
const CHECKSUM_LEN: usize = 4;
