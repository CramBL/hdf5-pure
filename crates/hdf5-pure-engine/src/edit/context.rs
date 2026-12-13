//! File-format state for an editing session.

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::OffsetWidth;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::StoredAddress;
use hdf5_pure_core::Superblock;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::write;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::superblock;
use hdf5_pure_metadata::__private::superblock::LocatedSuperblock;

use super::allocation::AllocationPublication;
use crate::error::{Error, FormatError};

/// The superblock, address domain, and allocation publication state of an editable file.
///
/// Address and length widths are independently 2, 4, or 8 bytes. The superblock must be located at
/// its base address. The editor derives both widths, the address mapping, and the signature
/// position from the superblock and preserves that format throughout the session.
pub(super) struct FileContext {
    superblock: Superblock,
    widths: FormatWidths,
    pub(super) allocations: AllocationPublication,
}

impl FileContext {
    /// Requires the superblock to be located at its encoded base address.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the superblock's physical position differs from its
    /// encoded base address.
    pub(super) fn new(located: LocatedSuperblock) -> Result<Self, Error> {
        let LocatedSuperblock {
            address,
            superblock,
            widths,
        } = located;
        if superblock.base_address.get() != address.get() {
            return Err(Error::EditUnsupported(
                "a file whose superblock is not located at its base address is not editable in place",
            ));
        }
        Ok(Self {
            superblock,
            widths,
            allocations: AllocationPublication::new(),
        })
    }

    /// Replaces the session's superblock with a checked proposal.
    ///
    /// The caller completes the applicable publication or recovery steps before adoption.
    /// Rechecks the proposal's format and address domain against this context.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the proposal's base address, widths, or superblock
    /// version differ from the opened file's values.
    pub(super) fn adopt(&mut self, proposed: ProposedSuperblock) -> Result<(), Error> {
        self.require_format(&proposed.superblock)?;
        self.superblock = proposed.superblock;
        Ok(())
    }

    /// Checks a replacement superblock against the opened format and address domain.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if the proposed base address, widths, or superblock
    /// version differ from the opened file's values.
    pub(super) fn propose(&self, superblock: Superblock) -> Result<ProposedSuperblock, Error> {
        self.require_format(&superblock)?;
        Ok(ProposedSuperblock { superblock })
    }

    /// Parses the published superblock for PAGE recovery.
    ///
    /// The caller compares `published` with the accepted file image before recovery. Only the
    /// root and end-of-file addresses may change.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EditUnsupported`] if other encoded fields differ from the session's
    /// superblock. Returns [`Error::Format`] if parsing or serialization fails.
    pub(super) fn recover(&self, published: &[u8]) -> Result<ProposedSuperblock, Error> {
        let recovered = superblock::read(published)?.superblock;
        let mut expected = self.superblock.clone();
        expected.root_group_address = recovered.root_group_address;
        expected.eof_address = recovered.eof_address;
        let mut bytes = [0; write::Superblock::MAX_ENCODED_SIZE];
        let len = write::Superblock::new(&expected)?.write_into(&mut bytes)?;
        if bytes[..len] != *published {
            return Err(Error::EditUnsupported(
                "PAGE superblock framing changed after a failed publication; \
                 close and reopen the file before editing again",
            ));
        }
        self.propose(recovered)
    }

    /// Returns the session's superblock with encoded address values.
    pub(super) const fn superblock(&self) -> &Superblock {
        &self.superblock
    }

    /// Returns the offset and length widths stored in the superblock.
    pub(super) const fn widths(&self) -> FormatWidths {
        self.widths
    }

    /// Returns the mapping between stored addresses and physical file positions.
    pub(super) const fn address_map(&self) -> AddressMap {
        AddressMap::from_effective_base(self.superblock.base_address)
    }

    /// Returns the physical position of the superblock signature.
    pub(super) const fn signature(&self) -> PhysicalAddress {
        PhysicalAddress::new(self.superblock.base_address.get())
    }

    /// Checks a physical range against the session's address width and base.
    ///
    /// Checks both endpoints, including the exclusive end, as defined stored and physical
    /// addresses. Checks the single position of a zero-length range.
    ///
    /// # Errors
    ///
    /// Returns the address errors from [`require_range`].
    pub(super) fn require_range(&self, range: FileRange) -> Result<(), FormatError> {
        require_range(self.widths.offsets, self.address_map(), range)
    }

    fn require_format(&self, superblock: &Superblock) -> Result<(), Error> {
        if superblock.base_address != self.superblock.base_address
            || superblock.offset_size != self.superblock.offset_size
            || superblock.length_size != self.superblock.length_size
            || superblock.version() != self.superblock.version()
        {
            return Err(Error::EditUnsupported(
                "a proposed superblock changes the opened file's format or address domain",
            ));
        }
        Ok(())
    }
}

/// Checks both endpoints of a physical range in stored and physical coordinates.
///
/// The exclusive end must fit as a defined address, including for an empty range.
///
/// # Errors
///
/// Returns [`FormatError::AddressBelowBase`] if an endpoint precedes the effective base,
/// [`FormatError::AddressTooLarge`] if either coordinate exceeds `offsets`, or
/// [`FormatError::DefinedAddressIsUndefined`] if either coordinate equals its undefined marker.
pub(super) fn require_range(
    offsets: OffsetWidth,
    addresses: AddressMap,
    range: FileRange,
) -> Result<(), FormatError> {
    for physical in [range.start(), range.end()] {
        require_address(offsets, addresses.to_stored(physical)?.get())?;
        require_address(offsets, physical.get())?;
    }
    Ok(())
}

/// Checks that `address` fits below the undefined marker at `offsets`.
///
/// # Errors
///
/// Returns [`FormatError::AddressTooLarge`] if `address` exceeds the width, or
/// [`FormatError::DefinedAddressIsUndefined`] if it equals the undefined marker.
fn require_address(offsets: OffsetWidth, address: u64) -> Result<(), FormatError> {
    let undefined = StoredAddress::undefined(offsets).get();
    if address > undefined {
        return Err(FormatError::AddressTooLarge {
            address,
            offset_size: offsets.get(),
        });
    }
    if address == undefined {
        return Err(FormatError::DefinedAddressIsUndefined {
            address,
            offset_size: offsets.get(),
        });
    }
    Ok(())
}

/// A superblock with its base address, widths, and version checked against a file context.
///
/// [`FileContext::adopt`] rechecks these fields against the destination context.
#[derive(Debug)]
pub(super) struct ProposedSuperblock {
    superblock: Superblock,
}

impl ProposedSuperblock {
    /// Serializes the checked superblock for a publication write.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the superblock cannot be encoded.
    pub(super) fn encode(self) -> Result<SuperblockPublication, Error> {
        let encoded = EncodedSuperblock::encode(&self.superblock)?;
        Ok(SuperblockPublication {
            proposed: self,
            encoded,
        })
    }
}

/// A checked superblock paired with its serialized bytes.
pub(super) struct SuperblockPublication {
    proposed: ProposedSuperblock,
    encoded: EncodedSuperblock,
}

impl SuperblockPublication {
    /// Discards the serialized bytes and returns the checked superblock.
    pub(super) fn into_proposed(self) -> ProposedSuperblock {
        self.proposed
    }

    /// Returns the complete serialized superblock for a publication write.
    pub(super) fn bytes(&self) -> &[u8] {
        self.encoded.bytes()
    }

    /// Returns the encoded superblock as a copyable fixed-size buffer.
    pub(super) fn encoded(&self) -> EncodedSuperblock {
        self.encoded
    }
}

/// Serialized bytes of a superblock stored in a fixed-size stack buffer.
#[derive(Clone, Copy)]
pub(super) struct EncodedSuperblock {
    bytes: [u8; write::Superblock::MAX_ENCODED_SIZE],
    len: usize,
}

impl EncodedSuperblock {
    /// Serializes `superblock` into a fixed-size buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if `superblock` cannot be serialized.
    pub(super) fn encode(superblock: &Superblock) -> Result<Self, Error> {
        let mut bytes = [0; write::Superblock::MAX_ENCODED_SIZE];
        let len = write::Superblock::new(superblock)?.write_into(&mut bytes)?;
        Ok(Self { bytes, len })
    }

    /// Returns the serialized superblock bytes.
    pub(super) fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use hdf5_pure_core::__private::BaseAddressExt;
    use hdf5_pure_core::__private::FileRange;
    use hdf5_pure_core::__private::StoredAddressExt;
    use hdf5_pure_core::BaseAddress;
    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_core::StoredAddress;
    use hdf5_pure_core::SuperblockStatusFlags;
    use hdf5_pure_core::SuperblockVersion;
    use hdf5_pure_format::__private::Encode;
    use hdf5_pure_metadata::__private::AddressMap;
    use hdf5_pure_metadata::__private::superblock;
    use rstest::rstest;
    use test_util::superblock::v2;
    use test_util::widths::Widths;

    use super::{Error, FileContext, LocatedSuperblock, PhysicalAddress};
    use crate::error::FormatError;

    #[rstest]
    #[case::two(OffsetWidth::Two, 65_535)]
    #[case::four(OffsetWidth::Four, 4_294_967_295)]
    #[case::eight(OffsetWidth::Eight, u64::MAX)]
    fn reserved_ranges_reject_undefined_and_overflowing_ends(
        #[case] offsets: OffsetWidth,
        #[case] undefined: u64,
        #[values(0, 512)] base: u64,
    ) {
        let addresses = AddressMap::from_effective_base(BaseAddress::new(base));
        let range = |start, length| FileRange::new(PhysicalAddress::new(start), length).unwrap();
        super::require_range(offsets, addresses, range(undefined - 2, 1)).unwrap();
        assert_eq!(
            super::require_range(offsets, addresses, range(undefined - 2, 2)),
            Err(FormatError::DefinedAddressIsUndefined {
                address: undefined,
                offset_size: offsets.get(),
            })
        );
        if let Some(end) = undefined.checked_add(1) {
            assert_eq!(
                super::require_range(offsets, addresses, range(undefined - 2, 3)),
                Err(FormatError::AddressTooLarge {
                    address: end,
                    offset_size: offsets.get(),
                })
            );
        }
    }

    #[rstest]
    #[case::two_two(Widths::new(2, 2))]
    #[case::two_four(Widths::new(2, 4))]
    #[case::two_eight(Widths::new(2, 8))]
    #[case::four_two(Widths::new(4, 2))]
    #[case::four_four(Widths::new(4, 4))]
    #[case::four_eight(Widths::new(4, 8))]
    #[case::eight_two(Widths::new(8, 2))]
    #[case::eight_four(Widths::new(8, 4))]
    #[case::eight_eight(Widths::new(8, 8))]
    fn context_derives_the_opened_address_domain(
        #[case] widths: Widths,
        #[values(0, 512)] base: u64,
    ) {
        let context = FileContext::new(located(base, widths)).unwrap();
        assert_eq!(context.signature().get(), base);
        assert_eq!(usize::from(context.widths().offsets.get()), widths.offset);
        assert_eq!(usize::from(context.widths().lengths.get()), widths.length);
        assert_eq!(context.superblock().base_address.get(), base);
        let physical = context
            .address_map()
            .to_physical(StoredAddress::new(96))
            .unwrap();
        assert_eq!(physical.get(), base + 96);
        assert_eq!(context.address_map().to_stored(physical).unwrap().get(), 96);
    }

    #[test]
    fn context_rejects_a_relocated_superblock() {
        let mut located = located(512, Widths::new(8, 8));
        located.address = PhysicalAddress::new(1024);
        let Err(Error::EditUnsupported(reason)) = FileContext::new(located) else {
            panic!("expected unsupported relocated superblock");
        };
        assert_eq!(
            reason,
            "a file whose superblock is not located at its base address is not editable in place"
        );
    }

    #[rstest]
    #[case::base(Some(BaseAddress::ZERO), None, None, None)]
    #[case::offset_width(None, Some(OffsetWidth::Four), None, None)]
    #[case::length_width(None, None, Some(LengthWidth::Four), None)]
    #[case::version(None, None, None, Some(SuperblockVersion::Three))]
    fn proposals_preserve_the_opened_format(
        #[case] base: Option<BaseAddress>,
        #[case] offsets: Option<OffsetWidth>,
        #[case] lengths: Option<LengthWidth>,
        #[case] version: Option<SuperblockVersion>,
    ) {
        let context = FileContext::new(located(512, Widths::new(8, 8))).unwrap();
        let before = context.superblock().clone();
        let mut proposed = before.clone();
        proposed.base_address = base.unwrap_or(proposed.base_address);
        proposed.offset_size = offsets.unwrap_or(proposed.offset_size);
        proposed.length_size = lengths.unwrap_or(proposed.length_size);
        proposed
            .set_version(version.unwrap_or(proposed.version()))
            .unwrap();
        let Error::EditUnsupported(reason) = context.propose(proposed).unwrap_err() else {
            panic!("expected incompatible publication format");
        };
        assert_eq!(
            reason,
            "a proposed superblock changes the opened file's format or address domain"
        );
        assert_eq!(context.superblock(), &before);
        assert_eq!(context.signature().get(), 512);
    }

    #[test]
    fn adoption_preserves_address_conversion_errors() {
        let mut context = FileContext::new(located(512, Widths::new(8, 8))).unwrap();
        let mut proposed = context.superblock().clone();
        proposed.root_group_address = StoredAddress::new(128);
        proposed.eof_address = 4096;
        let proposed = context.propose(proposed).unwrap();
        context.adopt(proposed).unwrap();
        assert_eq!(
            context
                .address_map()
                .to_physical(context.superblock().root_group_address)
                .unwrap()
                .get(),
            640
        );
        assert_eq!(context.superblock().eof_address, 4096);
        assert_eq!(
            context
                .address_map()
                .to_stored(PhysicalAddress::new(511))
                .unwrap_err(),
            FormatError::AddressBelowBase {
                address: 511,
                base: 512
            }
        );
        assert_eq!(
            context
                .address_map()
                .to_physical(StoredAddress::new(u64::MAX))
                .map(PhysicalAddress::get)
                .unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 512
            }
        );
    }

    #[test]
    fn encoding_preserves_context_until_adoption() {
        let mut context = FileContext::new(located(512, Widths::EIGHT)).unwrap();
        let before = context.superblock().clone();
        let mut proposed = before.clone();
        proposed.root_group_address = StoredAddress::new(192);
        proposed.eof_address = 8192;
        proposed
            .set_consistency_flags(SuperblockStatusFlags::write_marked())
            .unwrap();
        let publication = context.propose(proposed.clone()).unwrap().encode().unwrap();
        assert_eq!(context.superblock(), &before);
        assert_eq!(
            publication.bytes(),
            v2::Superblock::new(Widths::EIGHT)
                .base_address(512)
                .root_header_address(192)
                .eof_address(8192)
                .consistency_flags(
                    SuperblockStatusFlags::write_marked()
                        .bits()
                        .try_into()
                        .unwrap()
                )
                .build()
        );
        context.adopt(publication.into_proposed()).unwrap();
        assert_eq!(context.superblock(), &proposed);
        assert_eq!(
            context
                .address_map()
                .to_physical(proposed.root_group_address)
                .unwrap()
                .get(),
            704
        );
    }

    #[test]
    fn adoption_rejects_a_proposal_from_another_address_domain() {
        let source = FileContext::new(located(512, Widths::EIGHT)).unwrap();
        let proposed = source.propose(source.superblock().clone()).unwrap();
        let mut target = FileContext::new(located(0, Widths::EIGHT)).unwrap();
        let before = target.superblock().clone();
        let Error::EditUnsupported(reason) = target.adopt(proposed).unwrap_err() else {
            panic!("expected incompatible publication format");
        };
        assert_eq!(
            reason,
            "a proposed superblock changes the opened file's format or address domain"
        );
        assert_eq!(target.superblock(), &before);
    }

    #[rstest]
    #[case::root_and_eof(None, None, None, None, false, false)]
    #[case::base(Some(BaseAddress::ZERO), None, None, None, false, false)]
    #[case::offset_width(None, Some(OffsetWidth::Four), None, None, false, false)]
    #[case::length_width(None, None, Some(LengthWidth::Four), None, false, false)]
    #[case::version(None, None, None, Some(SuperblockVersion::Three), false, false)]
    #[case::flags(None, None, None, None, true, false)]
    #[case::extension(None, None, None, None, false, true)]
    fn recovery_adopts_only_root_and_eof_changes(
        #[case] base: Option<BaseAddress>,
        #[case] offsets: Option<OffsetWidth>,
        #[case] lengths: Option<LengthWidth>,
        #[case] version: Option<SuperblockVersion>,
        #[case] flags: bool,
        #[case] extension: bool,
    ) {
        let mut context = FileContext::new(located(512, Widths::EIGHT)).unwrap();
        let before = context.superblock().clone();
        let mut recovered = before.clone();
        recovered.root_group_address = StoredAddress::new(192);
        recovered.eof_address = 8192;
        recovered.base_address = base.unwrap_or(recovered.base_address);
        recovered.offset_size = offsets.unwrap_or(recovered.offset_size);
        recovered.length_size = lengths.unwrap_or(recovered.length_size);
        recovered
            .set_version(version.unwrap_or(recovered.version()))
            .unwrap();
        if flags {
            recovered
                .set_consistency_flags(SuperblockStatusFlags::write_marked())
                .unwrap();
        }
        if extension {
            recovered.superblock_extension_address = Some(StoredAddress::new(256));
        }
        let published = hdf5_pure_format::__private::write::Superblock::new(&recovered)
            .unwrap()
            .to_bytes()
            .unwrap();
        let result = context.recover(&published);
        assert_eq!(context.superblock(), &before);
        if base.is_some()
            || offsets.is_some()
            || lengths.is_some()
            || version.is_some()
            || flags
            || extension
        {
            let Error::EditUnsupported(reason) = result.unwrap_err() else {
                panic!("expected changed publication framing");
            };
            assert_eq!(
                reason,
                "PAGE superblock framing changed after a failed publication; close and reopen the file before editing again"
            );
            assert_eq!(context.superblock(), &before);
        } else {
            context.adopt(result.unwrap()).unwrap();
            recovered.checksum = Some(u32::from_le_bytes(*published.last_chunk().unwrap()));
            assert_eq!(context.superblock(), &recovered);
            assert_eq!(context.signature().get(), 512);
        }
    }

    #[rstest]
    #[case::missing_signature(Some((0, 0)), 48, FormatError::SignatureNotFound)]
    #[case::version(Some((8, 4)), 48, FormatError::UnsupportedVersion(4))]
    #[case::offset_width(Some((9, 3)), 48, FormatError::InvalidOffsetSize(3))]
    #[case::length_width(Some((10, 5)), 48, FormatError::InvalidLengthSize(5))]
    #[case::candidate_truncated(
        None,
        10,
        FormatError::UnexpectedSourceEof { expected: 15, available: 10 }
    )]
    #[case::superblock_truncated(
        None,
        47,
        FormatError::UnexpectedSourceEof { expected: 48, available: 47 }
    )]
    fn recovery_preserves_parsing_errors(
        #[case] changed: Option<(usize, u8)>,
        #[case] len: usize,
        #[case] expected: FormatError,
    ) {
        let context = FileContext::new(located(512, Widths::EIGHT)).unwrap();
        let before = context.superblock().clone();
        let mut published = v2::Superblock::new(Widths::EIGHT)
            .base_address(512)
            .root_header_address(192)
            .eof_address(8192)
            .build();
        if let Some((at, value)) = changed {
            published[at] = value;
        }
        published.truncate(len);
        let Error::Format(error) = context.recover(&published).unwrap_err() else {
            panic!("expected superblock parsing error");
        };
        assert_eq!(error, expected);
        assert_eq!(context.superblock(), &before);
    }

    #[test]
    fn recovery_rejects_a_checksum_mismatch() {
        let context = FileContext::new(located(512, Widths::EIGHT)).unwrap();
        let before = context.superblock().clone();
        let mut published = v2::Superblock::new(Widths::EIGHT)
            .base_address(512)
            .root_header_address(192)
            .eof_address(8192)
            .build();
        #[cfg(feature = "checksum")]
        let computed = u32::from_le_bytes(*published.last_chunk().unwrap());
        *published.last_mut().unwrap() ^= 0xFF;
        let error = context.recover(&published).unwrap_err();
        #[cfg(feature = "checksum")]
        {
            let Error::Format(error) = error else {
                panic!("expected superblock checksum mismatch");
            };
            assert_eq!(
                error,
                FormatError::ChecksumMismatch {
                    expected: computed ^ 0xFF00_0000,
                    computed,
                }
            );
        }
        #[cfg(not(feature = "checksum"))]
        {
            let Error::EditUnsupported(reason) = error else {
                panic!("expected changed publication framing");
            };
            assert_eq!(
                reason,
                "PAGE superblock framing changed after a failed publication; close and reopen the file before editing again"
            );
        }
        assert_eq!(context.superblock(), &before);
    }

    fn located(base: u64, widths: Widths) -> LocatedSuperblock {
        let bytes = v2::Superblock::new(widths)
            .base_address(base)
            .eof_address(4096)
            .root_header_address(96)
            .build();
        let mut located = superblock::read(bytes.as_slice()).unwrap();
        located.address = PhysicalAddress::new(base);
        located
    }
}
