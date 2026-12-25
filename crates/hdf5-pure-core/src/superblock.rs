use crate::address::BaseAddress;
use crate::address::EofAddress;
use crate::address::RelativeAddress;
use crate::error::FormatError;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;

/// The values encoded in a file's superblock.
///
/// [`base_address`](Self::base_address) and [`eof_address`](Self::eof_address) return absolute
/// file addresses. The other address accessors return base-relative [`RelativeAddress`] values,
/// which the reader interprets in the opened image's address context when locating metadata in
/// the physical source. For a relocated image, the reader derives the effective base and
/// end-of-file position by applying the displacement from the encoded base to the physical
/// signature position.
///
/// An accessor for a field absent from this superblock version returns `None`. When an optional
/// address field is present in the layout, its accessor returns `Some`, including when the
/// encoded address is undefined.
///
/// The superblock is defined in "Format Signature and Superblock" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[expect(
    missing_copy_implementations,
    reason = "`Copy` would rule out a later field that owns memory"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Superblock {
    status: SuperblockStatus,
    offset_size: OffsetWidth,
    length_size: LengthWidth,
    base_address: BaseAddress,
    eof_address: EofAddress,
    root_group_address: RelativeAddress,
    group_leaf_node_k: Option<u16>,
    group_internal_node_k: Option<u16>,
    indexed_storage_internal_node_k: Option<u16>,
    free_space_address: Option<RelativeAddress>,
    driver_info_address: Option<RelativeAddress>,
    superblock_extension_address: Option<RelativeAddress>,
    checksum: Option<u32>,
}

impl Superblock {
    /// Returns the superblock's encoding version.
    #[must_use]
    pub const fn version(&self) -> SuperblockVersion {
        self.status.version()
    }

    /// Returns every stored flag bit, including reserved bits.
    #[must_use]
    pub const fn consistency_flags(&self) -> SuperblockStatusFlags {
        self.status.flags()
    }

    /// Returns the width of file addresses, the "Size of Offsets" field.
    #[must_use]
    pub const fn offset_size(&self) -> OffsetWidth {
        self.offset_size
    }

    /// Returns the width of object sizes and other lengths, the "Size of Lengths" field.
    #[must_use]
    pub const fn length_size(&self) -> LengthWidth {
        self.length_size
    }

    /// Returns the absolute file address of the first byte of HDF5 data, as encoded in the
    /// superblock.
    ///
    /// When opening a relocated image, the reader uses the physical signature position as the
    /// effective base while preserving the encoded value returned here.
    #[must_use]
    pub const fn base_address(&self) -> BaseAddress {
        self.base_address
    }

    /// Returns the absolute file address of the first byte past the HDF5 data, as encoded in the
    /// superblock.
    ///
    /// For a relocated image, the reader shifts this encoded address by the base displacement to
    /// derive the effective physical position.
    #[must_use]
    pub const fn eof_address(&self) -> EofAddress {
        self.eof_address
    }

    /// Returns the root group object-header address relative to the HDF5 base address.
    ///
    /// Versions 0 and 1 store this address in the root group symbol-table entry. Versions 2 and 3
    /// store it directly in the superblock. [`RelativeAddress::get`] returns the encoded value.
    #[must_use]
    pub const fn root_group_address(&self) -> RelativeAddress {
        self.root_group_address
    }

    /// Returns the "Group Leaf Node K" value in versions 0 and 1, or `None` in versions 2 and 3.
    #[must_use]
    pub const fn group_leaf_node_k(&self) -> Option<u16> {
        self.group_leaf_node_k
    }

    /// Returns the "Group Internal Node K" value in versions 0 and 1, or `None` in versions 2 and
    /// 3.
    #[must_use]
    pub const fn group_internal_node_k(&self) -> Option<u16> {
        self.group_internal_node_k
    }

    /// Returns the "Indexed Storage Internal Node K" value in version 1, or `None` in other
    /// versions.
    #[must_use]
    pub const fn indexed_storage_internal_node_k(&self) -> Option<u16> {
        self.indexed_storage_internal_node_k
    }

    /// Returns the base-relative file free-space address in versions 0 and 1, or `None` in
    /// versions 2 and 3.
    #[must_use]
    pub const fn free_space_address(&self) -> Option<RelativeAddress> {
        self.free_space_address
    }

    /// Returns the base-relative driver information block address in versions 0 and 1, or `None`
    /// in versions 2 and 3.
    #[must_use]
    pub const fn driver_info_address(&self) -> Option<RelativeAddress> {
        self.driver_info_address
    }

    /// Returns the base-relative superblock extension address in versions 2 and 3, or `None` in
    /// versions 0 and 1.
    #[must_use]
    pub const fn superblock_extension_address(&self) -> Option<RelativeAddress> {
        self.superblock_extension_address
    }

    /// Returns the Jenkins lookup3 checksum in versions 2 and 3, or `None` in versions 0 and 1.
    #[must_use]
    pub const fn checksum(&self) -> Option<u32> {
        self.checksum
    }
}

/// The internal [`Superblock`] accessor and setters that the workspace crates share.
///
/// The trait's items are not part of the public API of [`Superblock`]. The workspace crates
/// import the trait from the hidden `__private` module.
pub trait SuperblockExt {
    /// Changes the encoding version while preserving the file consistency flags.
    ///
    /// Other superblock fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SuperblockStatusFlagsTooWide`] if `version` is 2 or 3 and the
    /// current flags contain any bit above bit 7. The superblock is unchanged on error.
    fn set_version(&mut self, version: SuperblockVersion) -> Result<(), FormatError>;

    /// Replaces the file consistency flags while preserving the superblock version.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SuperblockStatusFlagsTooWide`] if the version is 2 or 3 and `flags`
    /// contains any bit above bit 7. The superblock is unchanged on error.
    fn set_consistency_flags(&mut self, flags: SuperblockStatusFlags) -> Result<(), FormatError>;

    /// Replaces the stored address width.
    fn set_offset_size(&mut self, offset_size: OffsetWidth);

    /// Replaces the stored length width.
    fn set_length_size(&mut self, length_size: LengthWidth);

    /// Replaces the encoded base address.
    fn set_base_address(&mut self, base_address: BaseAddress);

    /// Replaces the encoded end-of-file address.
    fn set_eof_address(&mut self, eof_address: EofAddress);

    /// Replaces the encoded base-relative root group address.
    fn set_root_group_address(&mut self, root_group_address: RelativeAddress);

    /// Replaces the encoded base-relative superblock extension address.
    fn set_superblock_extension_address(
        &mut self,
        superblock_extension_address: Option<RelativeAddress>,
    );

    /// Replaces the stored superblock checksum.
    fn set_checksum(&mut self, checksum: Option<u32>);

    /// Returns the version and its consistency flags at their encoded width.
    #[must_use]
    fn status(&self) -> SuperblockStatus;
}

#[doc(hidden)]
impl SuperblockExt for Superblock {
    fn set_version(&mut self, version: SuperblockVersion) -> Result<(), FormatError> {
        self.status = SuperblockStatus::new(version, self.consistency_flags())?;
        Ok(())
    }

    fn set_consistency_flags(&mut self, flags: SuperblockStatusFlags) -> Result<(), FormatError> {
        self.status = SuperblockStatus::new(self.version(), flags)?;
        Ok(())
    }

    fn set_offset_size(&mut self, offset_size: OffsetWidth) {
        self.offset_size = offset_size;
    }

    fn set_length_size(&mut self, length_size: LengthWidth) {
        self.length_size = length_size;
    }

    fn set_base_address(&mut self, base_address: BaseAddress) {
        self.base_address = base_address;
    }

    fn set_eof_address(&mut self, eof_address: EofAddress) {
        self.eof_address = eof_address;
    }

    fn set_root_group_address(&mut self, root_group_address: RelativeAddress) {
        self.root_group_address = root_group_address;
    }

    fn set_superblock_extension_address(
        &mut self,
        superblock_extension_address: Option<RelativeAddress>,
    ) {
        self.superblock_extension_address = superblock_extension_address;
    }

    fn set_checksum(&mut self, checksum: Option<u32>) {
        self.checksum = checksum;
    }

    fn status(&self) -> SuperblockStatus {
        self.status
    }
}

/// The fields a workspace crate supplies to construct a [`Superblock`].
///
/// Supply the version and its width-checked consistency flags together in [`SuperblockStatus`].
/// The base and end-of-file addresses are absolute, and the other addresses are base-relative.
/// Use `None` for fields absent from the selected version.
#[derive(Clone, Copy, Debug)]
pub struct SuperblockFields {
    pub status: SuperblockStatus,
    /// The width of file addresses in bytes.
    pub offset_size: OffsetWidth,
    /// The width of lengths in bytes.
    pub length_size: LengthWidth,
    pub base_address: BaseAddress,
    /// The address of the first byte past the HDF5 data.
    pub eof_address: EofAddress,
    /// The address of the root group's object header.
    pub root_group_address: RelativeAddress,
    /// The group leaf node K for versions 0 and 1.
    pub group_leaf_node_k: Option<u16>,
    /// The group internal node K for versions 0 and 1.
    pub group_internal_node_k: Option<u16>,
    /// The indexed storage internal node K for version 1.
    pub indexed_storage_internal_node_k: Option<u16>,
    /// The free-space address for versions 0 and 1.
    pub free_space_address: Option<RelativeAddress>,
    /// The driver information block address for versions 0 and 1.
    pub driver_info_address: Option<RelativeAddress>,
    /// The superblock extension address for versions 2 and 3.
    pub superblock_extension_address: Option<RelativeAddress>,
    /// The Jenkins lookup3 checksum for versions 2 and 3.
    pub checksum: Option<u32>,
}

impl SuperblockFields {
    /// Constructs a [`Superblock`], preserving the supplied version, flag bits, and addresses.
    #[must_use]
    pub const fn build(self) -> Superblock {
        let Self {
            status,
            offset_size,
            length_size,
            base_address,
            eof_address,
            root_group_address,
            group_leaf_node_k,
            group_internal_node_k,
            indexed_storage_internal_node_k,
            free_space_address,
            driver_info_address,
            superblock_extension_address,
            checksum,
        } = self;
        Superblock {
            status,
            offset_size,
            length_size,
            base_address,
            eof_address,
            root_group_address,
            group_leaf_node_k,
            group_internal_node_k,
            indexed_storage_internal_node_k,
            free_space_address,
            driver_info_address,
            superblock_extension_address,
            checksum,
        }
    }
}

/// The encoding version of a [`Superblock`].
///
/// The superblock stores this value in its "Version Number of the Superblock" field, defined in
/// "Format Signature and Superblock" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SuperblockVersion {
    /// Version 0, with a root group symbol-table entry.
    Zero,
    /// Version 1, with an indexed storage internal node K field.
    One,
    /// Version 2, with a checksum and a superblock extension address.
    Two,
    /// Version 3, with file locking flags.
    Three,
}

impl SuperblockVersion {
    /// Returns the version byte stored in the superblock.
    #[must_use]
    pub const fn get(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
        }
    }
}

impl TryFrom<u8> for SuperblockVersion {
    type Error = FormatError;

    /// Parses the superblock's version byte.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedVersion`] if `version` is not 0, 1, 2, or 3.
    fn try_from(version: u8) -> Result<Self, FormatError> {
        Ok(match version {
            0 => Self::Zero,
            1 => Self::One,
            2 => Self::Two,
            3 => Self::Three,
            version => return Err(FormatError::UnsupportedVersion(version)),
        })
    }
}

/// The version and file consistency flags of a superblock.
///
/// The superblock stores this field in four bytes in versions 0 and 1 and in one byte in
/// versions 2 and 3. Every stored bit is preserved, including reserved bits and inconsistent
/// access flags. The field is defined in "Format Signature and Superblock" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SuperblockStatus {
    /// Version 0, with a four-byte file consistency field.
    Zero(u32),
    /// Version 1, with a four-byte file consistency field.
    One(u32),
    /// Version 2, with a one-byte file consistency field.
    Two(u8),
    /// Version 3, with a one-byte file consistency field.
    Three(u8),
}

impl SuperblockStatus {
    /// Creates status flags at the width of `version`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SuperblockStatusFlagsTooWide`] if `version` is 2 or 3 and `flags`
    /// contains any bit above bit 7.
    pub fn new(
        version: SuperblockVersion,
        flags: SuperblockStatusFlags,
    ) -> Result<Self, FormatError> {
        Ok(match version {
            SuperblockVersion::Zero => Self::Zero(flags.bits()),
            SuperblockVersion::One => Self::One(flags.bits()),
            SuperblockVersion::Two => Self::Two(u8::try_from(flags)?),
            SuperblockVersion::Three => Self::Three(u8::try_from(flags)?),
        })
    }

    /// Returns the version whose field width is used.
    pub const fn version(self) -> SuperblockVersion {
        match self {
            Self::Zero(_) => SuperblockVersion::Zero,
            Self::One(_) => SuperblockVersion::One,
            Self::Two(_) => SuperblockVersion::Two,
            Self::Three(_) => SuperblockVersion::Three,
        }
    }

    /// Returns every flag bit, including reserved bits.
    pub const fn flags(self) -> SuperblockStatusFlags {
        let bits = match self {
            Self::Zero(bits) | Self::One(bits) => bits,
            Self::Two(bits) | Self::Three(bits) => bits as u32,
        };
        superblock_status_flags(bits)
    }
}

/// The file consistency flags of a [`Superblock`].
///
/// The reader preserves every stored bit, including reserved bits and an SWMR write mark
/// without a write mark. [`is_inconsistent`](Self::is_inconsistent) identifies that combination.
///
/// The superblock stores this field in four bytes in versions 0 and 1, and in one byte in versions
/// 2 and 3. Version 3 uses the access flags for file locking, as defined in "Format Signature and
/// Superblock" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SuperblockStatusFlags {
    bits: u32,
}

impl SuperblockStatusFlags {
    /// Creates empty status flags.
    #[must_use]
    pub const fn new() -> Self {
        Self { bits: 0 }
    }

    /// Returns `true` if every status bit is clear.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    /// Returns `true` if `flag` is set.
    #[must_use]
    pub const fn contains(self, flag: SuperblockStatusFlag) -> bool {
        self.bits & flag.mask() != 0
    }

    /// Returns `true` if SWMR write access is marked without write access.
    #[must_use]
    pub const fn is_inconsistent(self) -> bool {
        self.contains(SuperblockStatusFlag::SwmrWriteAccess)
            && !self.contains(SuperblockStatusFlag::WriteAccess)
    }

    /// Returns every stored bit, including reserved bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    /// Returns all bits except [`WriteAccess`](SuperblockStatusFlag::WriteAccess) and
    /// [`SwmrWriteAccess`](SuperblockStatusFlag::SwmrWriteAccess).
    #[must_use]
    pub const fn unknown_bits(self) -> u32 {
        self.bits
            & !(SuperblockStatusFlag::WriteAccess.mask()
                | SuperblockStatusFlag::SwmrWriteAccess.mask())
    }
}

/// The internal [`SuperblockStatusFlags`] constructors that the workspace crates share.
///
/// The trait's items are not part of the public API of [`SuperblockStatusFlags`]. The workspace
/// crates import the trait from the hidden `__private` module.
pub trait SuperblockStatusFlagsExt {
    /// Creates status flags with write access marked.
    #[must_use]
    fn write_marked() -> Self;

    /// Creates status flags with both write access and SWMR write access marked.
    #[must_use]
    fn swmr_write_marked() -> Self;
}

#[doc(hidden)]
impl SuperblockStatusFlagsExt for SuperblockStatusFlags {
    fn write_marked() -> Self {
        Self {
            bits: SuperblockStatusFlag::WriteAccess.mask(),
        }
    }

    fn swmr_write_marked() -> Self {
        Self {
            bits: SuperblockStatusFlag::WriteAccess.mask()
                | SuperblockStatusFlag::SwmrWriteAccess.mask(),
        }
    }
}

impl TryFrom<SuperblockStatusFlags> for u8 {
    type Error = FormatError;

    /// Encodes the status flags for a version 2 or 3 superblock.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::SuperblockStatusFlagsTooWide`] if any bit above bit 7 is set.
    fn try_from(flags: SuperblockStatusFlags) -> Result<Self, Self::Error> {
        Self::try_from(flags.bits)
            .map_err(|_error| FormatError::SuperblockStatusFlagsTooWide { bits: flags.bits })
    }
}

/// Creates status flags from an encoded field, preserving every bit.
///
/// Use [`SuperblockStatus::new`] to check that the flags fit the field for a particular version.
pub const fn superblock_status_flags(bits: u32) -> SuperblockStatusFlags {
    SuperblockStatusFlags { bits }
}

/// An access flag in a version 3 superblock's [`SuperblockStatusFlags`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SuperblockStatusFlag {
    /// The file is open for write access.
    WriteAccess,
    /// The file is open for single-writer/multiple-reader write access.
    SwmrWriteAccess,
}

impl SuperblockStatusFlag {
    // "Format Signature and Superblock" of the format specification, version 4.0, defines
    // write access at bit 0 and SWMR write access at bit 2 of the file consistency flags.
    const fn mask(self) -> u32 {
        match self {
            Self::WriteAccess => 0x01,
            Self::SwmrWriteAccess => 0x04,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::version_zero_high_flags(
        SuperblockStatus::Zero(0x8000_0004),
        SuperblockVersion::Zero,
        0x8000_0004
    )]
    #[case::one_all_flags(SuperblockStatus::One(u32::MAX), SuperblockVersion::One, u32::MAX)]
    #[case::version_two_unknown_flags(SuperblockStatus::Two(0x84), SuperblockVersion::Two, 0x84)]
    #[case::version_three_swmr_only(SuperblockStatus::Three(0x04), SuperblockVersion::Three, 0x04)]
    fn construction_preserves_the_typed_status(
        #[case] status: SuperblockStatus,
        #[case] version: SuperblockVersion,
        #[case] bits: u32,
    ) {
        let superblock = superblock(status);
        assert_eq!(superblock.status(), status);
        assert_eq!(superblock.version(), version);
        assert_eq!(superblock.consistency_flags().bits(), bits);
    }

    #[rstest]
    #[case::version_zero_all_flags(SuperblockStatus::Zero(0), SuperblockStatus::Zero(u32::MAX))]
    #[case::version_one_high_flags(SuperblockStatus::One(0), SuperblockStatus::One(0x8000_0004))]
    #[case::version_two_unknown_flags(SuperblockStatus::Two(0), SuperblockStatus::Two(0x84))]
    #[case::version_three_swmr_only(SuperblockStatus::Three(0), SuperblockStatus::Three(0x04))]
    fn changing_flags_preserves_version_and_other_fields(
        #[case] initial: SuperblockStatus,
        #[case] expected: SuperblockStatus,
    ) {
        let mut superblock = superblock(initial);
        let mut before = superblock.clone();
        superblock.set_consistency_flags(expected.flags()).unwrap();
        before.status = expected;
        assert_eq!(superblock, before);
        assert_eq!(superblock.version(), initial.version());
    }

    #[rstest]
    #[case::zero_to_one(
        SuperblockStatus::Zero(0x8000_0004),
        SuperblockStatus::One(0x8000_0004)
    )]
    #[case::one_to_zero(SuperblockStatus::One(u32::MAX), SuperblockStatus::Zero(u32::MAX))]
    #[case::zero_to_two(SuperblockStatus::Zero(0x84), SuperblockStatus::Two(0x84))]
    #[case::one_to_three(SuperblockStatus::One(0x04), SuperblockStatus::Three(0x04))]
    #[case::two_to_zero(SuperblockStatus::Two(0xFF), SuperblockStatus::Zero(0xFF))]
    #[case::three_to_one(SuperblockStatus::Three(0x84), SuperblockStatus::One(0x84))]
    #[case::two_to_three(SuperblockStatus::Two(0x01), SuperblockStatus::Three(0x01))]
    #[case::three_to_two(SuperblockStatus::Three(0x04), SuperblockStatus::Two(0x04))]
    fn changing_version_preserves_flags_and_other_fields(
        #[case] initial: SuperblockStatus,
        #[case] expected: SuperblockStatus,
    ) {
        let mut superblock = superblock(initial);
        let mut before = superblock.clone();
        superblock.set_version(expected.version()).unwrap();
        before.status = expected;
        assert_eq!(superblock, before);
        assert_eq!(superblock.consistency_flags(), initial.flags());
    }

    #[rstest]
    #[case::first_bit_above_byte(0x100)]
    #[case::high_bit_and_swmr(0x8000_0004)]
    #[case::all_bits(u32::MAX)]
    fn rejected_version_narrowing_preserves_the_superblock(
        #[case] bits: u32,
        #[values(SuperblockVersion::Zero, SuperblockVersion::One)] legacy: SuperblockVersion,
        #[values(SuperblockVersion::Two, SuperblockVersion::Three)] modern: SuperblockVersion,
    ) {
        let mut superblock =
            superblock(SuperblockStatus::new(legacy, superblock_status_flags(bits)).unwrap());
        let before = superblock.clone();
        assert_eq!(
            superblock.set_version(modern),
            Err(FormatError::SuperblockStatusFlagsTooWide { bits })
        );
        assert_eq!(superblock, before);
    }

    #[rstest]
    #[case::first_bit_above_byte(0x100)]
    #[case::high_bit_and_swmr(0x8000_0004)]
    #[case::all_bits(u32::MAX)]
    fn rejected_wide_flags_preserve_the_superblock(
        #[case] bits: u32,
        #[values(SuperblockStatus::Two(0x84), SuperblockStatus::Three(0x04))]
        status: SuperblockStatus,
    ) {
        let mut superblock = superblock(status);
        let before = superblock.clone();
        assert_eq!(
            superblock.set_consistency_flags(superblock_status_flags(bits)),
            Err(FormatError::SuperblockStatusFlagsTooWide { bits })
        );
        assert_eq!(superblock, before);
    }

    #[rstest]
    #[case::version_zero_high_flags(
        SuperblockStatus::Zero(0x8000_0004),
        SuperblockVersion::Zero,
        0x8000_0004
    )]
    #[case::one_all_flags(SuperblockStatus::One(u32::MAX), SuperblockVersion::One, u32::MAX)]
    #[case::version_two_unknown_flags(SuperblockStatus::Two(0x84), SuperblockVersion::Two, 0x84)]
    #[case::version_three_swmr_only(SuperblockStatus::Three(0x04), SuperblockVersion::Three, 0x04)]
    fn status_preserves_its_version_and_encoded_bits(
        #[case] status: SuperblockStatus,
        #[case] version: SuperblockVersion,
        #[case] bits: u32,
    ) {
        assert_eq!(status.version(), version);
        assert_eq!(status.flags().bits(), bits);
        assert_eq!(
            SuperblockStatus::new(version, status.flags()).unwrap(),
            status
        );
    }

    #[rstest]
    #[case::first_bit_above_byte(0x100)]
    #[case::high_bit_and_swmr(0x8000_0004)]
    #[case::all_bits(u32::MAX)]
    fn modern_status_rejects_bits_wider_than_its_field(
        #[case] bits: u32,
        #[values(SuperblockVersion::Two, SuperblockVersion::Three)] version: SuperblockVersion,
    ) {
        assert_eq!(
            SuperblockStatus::new(version, superblock_status_flags(bits)),
            Err(FormatError::SuperblockStatusFlagsTooWide { bits })
        );
    }

    #[rstest]
    #[case::version_zero(0, SuperblockVersion::Zero)]
    #[case::version_one(1, SuperblockVersion::One)]
    #[case::version_two(2, SuperblockVersion::Two)]
    #[case::version_three(3, SuperblockVersion::Three)]
    fn a_version_preserves_its_byte(#[case] byte: u8, #[case] version: SuperblockVersion) {
        assert_eq!(SuperblockVersion::try_from(byte), Ok(version));
        assert_eq!(version.get(), byte);
    }

    #[rstest]
    #[case::first_unsupported_version(4)]
    #[case::version_sixteen(16)]
    #[case::maximum_byte(255)]
    fn an_unknown_version_is_rejected(#[case] byte: u8) {
        assert_eq!(
            SuperblockVersion::try_from(byte),
            Err(FormatError::UnsupportedVersion(byte))
        );
    }

    #[rstest]
    #[case::empty(0x00, (true, false, false, false, 0))]
    #[case::write_only(0x01, (false, true, false, false, 0))]
    #[case::swmr_only(0x04, (false, false, true, true, 0))]
    #[case::write_and_swmr(0x05, (false, true, true, false, 0))]
    #[case::unknown_low_bit(0x02, (false, false, false, false, 0x02))]
    #[case::high_bit_and_swmr(0x8000_0004, (false, false, true, true, 0x8000_0000))]
    #[case::all_bits(u32::MAX, (false, true, true, false, 0xFFFF_FFFA))]
    fn observed_status_flags_preserve_unknown_and_inconsistent_bits(
        #[case] bits: u32,
        #[case] expected: (bool, bool, bool, bool, u32),
    ) {
        let flags = superblock_status_flags(bits);
        assert_eq!(flags.bits(), bits);
        assert_eq!(
            (
                flags.is_empty(),
                flags.contains(SuperblockStatusFlag::WriteAccess),
                flags.contains(SuperblockStatusFlag::SwmrWriteAccess),
                flags.is_inconsistent(),
                flags.unknown_bits()
            ),
            expected,
        );
    }
    fn superblock(status: SuperblockStatus) -> Superblock {
        SuperblockFields {
            status,
            offset_size: OffsetWidth::Eight,
            length_size: LengthWidth::Eight,
            base_address: BaseAddress::ZERO,
            eof_address: EofAddress::new(4096),
            root_group_address: RelativeAddress::ZERO,
            group_leaf_node_k: None,
            group_internal_node_k: None,
            indexed_storage_internal_node_k: None,
            free_space_address: None,
            driver_info_address: None,
            superblock_extension_address: None,
            checksum: None,
        }
        .build()
    }
}
