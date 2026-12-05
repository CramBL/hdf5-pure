//! Address interpretation for an opened HDF5 image.

pub(crate) use hdf5_pure_core::__private::BaseAddressExt;
use hdf5_pure_core::__private::FileRange;
pub(crate) use hdf5_pure_core::__private::StoredAddressExt;
use hdf5_pure_core::AddressRange;
pub use hdf5_pure_core::BaseAddress;
pub use hdf5_pure_core::DecodedStoredAddress;
use hdf5_pure_core::PhysicalAddress;
pub use hdf5_pure_core::StoredAddress;
use hdf5_pure_format::__private::FormatWidths;

use crate::error::FormatError;

/// The effective base and end-of-file position of an opened HDF5 image.
///
/// The reader derives both positions by applying the displacement from the encoded base to the
/// physical superblock signature position. The parsed superblock stores the encoded values.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OpenedImageContext {
    addresses: AddressContext,
    /// The physical position of the encoded end-of-file address after relocation.
    effective_eof: u64,
}

impl OpenedImageContext {
    /// Derives the effective base and end-of-file position from the physical signature position.
    ///
    /// The reader applies the same displacement to both encoded positions, as defined in
    /// "Format Signature and Superblock" of the [format specification, version 4.0][spec].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if forward relocation exceeds [`u64::MAX`], or
    /// [`FormatError::EofRelocationUnderflow`] if backward relocation places EOF below zero.
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
    pub(crate) fn reconcile(
        stored_base: BaseAddress,
        stored_eof: u64,
        signature_offset: u64,
    ) -> Result<Self, FormatError> {
        let shift = signature_offset.abs_diff(stored_base.get());
        let effective_eof = if signature_offset >= stored_base.get() {
            stored_eof
                .checked_add(shift)
                .ok_or(FormatError::OffsetOverflow {
                    offset: stored_eof,
                    length: shift,
                })?
        } else {
            stored_eof
                .checked_sub(shift)
                .ok_or(FormatError::EofRelocationUnderflow { stored_eof, shift })?
        };
        Ok(Self {
            addresses: AddressContext::from_effective_base(BaseAddress::new(signature_offset)),
            effective_eof,
        })
    }

    /// Requires the physical source to extend through the relocated end-of-file position.
    ///
    /// Bytes after that position are permitted. `H5F__super_read` applies the same EOF check at
    /// ordinary file open (`H5Fsuper.c`, HDF5 2.2.0).
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TruncatedFile`] if `actual_len` is less than the effective EOF.
    pub(crate) fn require_complete(self, actual_len: u64) -> Result<(), FormatError> {
        if actual_len < self.effective_eof {
            return Err(FormatError::TruncatedFile {
                expected_eof: self.effective_eof,
                actual_len,
            });
        }
        Ok(())
    }

    /// Returns the stored-address mapping for the reconciled physical base.
    pub(crate) const fn addresses(self) -> AddressContext {
        self.addresses
    }
}

/// The format widths and address mapping of an opened HDF5 image.
///
/// Pairs [`FormatWidths`] with an [`AddressContext`] so metadata parsers can decode addresses and
/// lengths and convert between stored and physical coordinates without a file session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MetadataContext {
    widths: FormatWidths,
    addresses: AddressContext,
}

impl MetadataContext {
    /// Creates a metadata context from format widths and an address mapping.
    pub(crate) const fn new(widths: FormatWidths, addresses: AddressContext) -> Self {
        Self { widths, addresses }
    }

    /// Returns the file's offset and length widths.
    pub(crate) const fn widths(self) -> FormatWidths {
        self.widths
    }

    /// Returns the mapping between stored addresses and physical positions.
    pub(crate) const fn addresses(self) -> AddressContext {
        self.addresses
    }

    /// Returns the effective base used to interpret stored addresses.
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "effective_base accessor currently exercised only in unit tests"
        )
    )]
    pub(crate) const fn effective_base(self) -> BaseAddress {
        self.addresses.effective_base()
    }

    /// Resolves a stored address to a physical position using the effective base.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds [`u64::MAX`].
    pub(crate) fn resolve(self, stored: StoredAddress) -> Result<PhysicalAddress, FormatError> {
        self.addresses.resolve(stored)
    }

    /// Converts a physical position to a stored address relative to the effective base.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if `physical` is below the effective base.
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "relative address conversion currently exercised only in unit tests"
        )
    )]
    pub(crate) fn relative(self, physical: PhysicalAddress) -> Result<StoredAddress, FormatError> {
        self.addresses.relative(physical)
    }

    /// Resolves a stored-coordinate range to a physical file range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the resolved start or end exceeds [`u64::MAX`].
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "stored range resolution currently exercised only in unit tests"
        )
    )]
    pub(crate) fn resolve_range(
        self,
        range: AddressRange<StoredAddress>,
    ) -> Result<FileRange, FormatError> {
        FileRange::new(self.resolve(range.start())?, range.length())
    }

    /// Converts a physical file range to a stored-coordinate range.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if the range start is below the effective base.
    #[cfg_attr(
        all(feature = "std", not(test)),
        expect(
            dead_code,
            reason = "relative range conversion currently exercised only in unit tests"
        )
    )]
    pub(crate) fn relative_range(
        self,
        range: FileRange,
    ) -> Result<AddressRange<StoredAddress>, FormatError> {
        AddressRange::new(self.relative(range.start())?, range.length())
    }
}

/// The mapping between stored addresses and physical positions in an opened image.
///
/// The reader adds the effective base to a [`StoredAddress`] to locate metadata in the source.
/// The editor subtracts it when encoding a physical position in metadata.
/// For a relocated image, the effective base differs from the encoded superblock base.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AddressContext {
    /// The physical position corresponding to stored address zero.
    effective_base: BaseAddress,
}

impl AddressContext {
    /// Creates an address context with the supplied effective base.
    pub(crate) const fn from_effective_base(effective_base: BaseAddress) -> Self {
        Self { effective_base }
    }

    /// Resolves a stored address using the opened image's effective base.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds [`u64::MAX`].
    pub(crate) fn resolve(self, stored: StoredAddress) -> Result<PhysicalAddress, FormatError> {
        self.effective_base.resolve(stored)
    }

    /// Returns the stored address corresponding to a physical position in this image.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if the physical position is below the effective
    /// base.
    pub(crate) fn relative(self, absolute: PhysicalAddress) -> Result<StoredAddress, FormatError> {
        self.effective_base.relative(absolute)
    }

    /// Returns the base used to interpret metadata addresses in this image.
    pub(crate) const fn effective_base(self) -> BaseAddress {
        self.effective_base
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::AddressContext;
    use super::AddressRange;
    use super::BaseAddress;
    use super::BaseAddressExt;
    use super::FileRange;
    use super::FormatError;
    use super::FormatWidths;
    use super::MetadataContext;
    use super::OpenedImageContext;
    use super::PhysicalAddress;
    use super::StoredAddress;
    use super::StoredAddressExt;

    #[rstest]
    #[case::plain(0, 0, 96, 96)]
    #[case::userblock(512, 512, 96, 608)]
    #[case::forward_relocation(512, 1024, 96, 1120)]
    #[case::backward_relocation(512, 0, 96, 96)]
    fn resolution_uses_the_effective_base_once(
        #[case] encoded_base: u64,
        #[case] signature: u64,
        #[case] stored: u64,
        #[case] expected: u64,
    ) {
        let context =
            OpenedImageContext::reconcile(BaseAddress::new(encoded_base), 4096, signature)
                .unwrap()
                .addresses();
        let physical = context.resolve(StoredAddress::new(stored)).unwrap();
        assert_eq!(physical.get(), expected);
        assert_eq!(context.relative(physical).unwrap().get(), stored);
    }

    #[test]
    fn resolution_rejects_physical_address_overflow() {
        let context = AddressContext::from_effective_base(BaseAddress::new(512));
        assert_eq!(
            context.resolve(StoredAddress::new(u64::MAX)).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 512
            }
        );
    }

    #[rstest]
    #[case::short(4_096, 4_095)]
    #[case::equal(4_096, 4_096)]
    #[case::trailing(4_096, 4_608)]
    #[case::large_short(u64::MAX, u64::MAX - 1)]
    #[case::large_equal(u64::MAX, u64::MAX)]
    fn completeness_uses_physical_u64_length(#[case] expected_eof: u64, #[case] actual_len: u64) {
        let opened = OpenedImageContext::reconcile(BaseAddress::ZERO, expected_eof, 0).unwrap();
        if actual_len < expected_eof {
            assert_eq!(
                opened.require_complete(actual_len).unwrap_err(),
                FormatError::TruncatedFile {
                    expected_eof,
                    actual_len
                }
            );
        } else {
            opened.require_complete(actual_len).unwrap();
        }
    }

    #[rstest]
    #[case::plain(0, 0, 4096, 4096)]
    #[case::userblock(512, 512, 4096, 4096)]
    #[case::jammed(0, 512, 4096, 4608)]
    #[case::unjammed(512, 0, 4096, 3584)]
    #[case::large_shift(0, 1 << 63, 0, 1 << 63)]
    #[case::large_backward_shift(1 << 63, 0, u64::MAX, u64::MAX / 2)]
    fn reconciliation_moves_base_and_eof_together(
        #[case] stored_base: u64,
        #[case] signature_offset: u64,
        #[case] stored_eof: u64,
        #[case] effective_eof: u64,
    ) {
        let opened = OpenedImageContext::reconcile(
            BaseAddress::new(stored_base),
            stored_eof,
            signature_offset,
        )
        .unwrap();
        assert_eq!(opened.addresses().effective_base().get(), signature_offset);
        assert_eq!(opened.effective_eof, effective_eof);
        assert_eq!(
            opened
                .addresses()
                .resolve(StoredAddress::new(16))
                .unwrap()
                .get(),
            signature_offset + 16
        );
    }

    #[rstest]
    #[case::overflow(
        0, u64::MAX, 512,
        FormatError::OffsetOverflow { offset: u64::MAX, length: 512 }
    )]
    #[case::underflow(
        512, 511, 0,
        FormatError::EofRelocationUnderflow { stored_eof: 511, shift: 512 }
    )]
    fn reconciliation_rejects_eof_arithmetic_outside_u64(
        #[case] stored_base: u64,
        #[case] stored_eof: u64,
        #[case] signature_offset: u64,
        #[case] expected: FormatError,
    ) {
        assert_eq!(
            OpenedImageContext::reconcile(
                BaseAddress::new(stored_base),
                stored_eof,
                signature_offset,
            )
            .unwrap_err(),
            expected
        );
    }

    #[rstest]
    #[case::plain_2_2(2, 2, 0, 0, 96, 24)]
    #[case::userblock_4_2(4, 2, 512, 512, 96, 24)]
    #[case::forward_relocation_8_4(8, 4, 512, 1024, 96, 24)]
    #[case::backward_relocation_8_8(8, 8, 512, 0, 96, 24)]
    fn metadata_context_preserves_widths_and_reconciled_base_across_conversions(
        #[case] offset_size: u8,
        #[case] length_size: u8,
        #[case] encoded_base: u64,
        #[case] signature: u64,
        #[case] stored_start: u64,
        #[case] length: u64,
    ) {
        let widths = FormatWidths::from_sizes(offset_size, length_size).unwrap();
        let addresses =
            OpenedImageContext::reconcile(BaseAddress::new(encoded_base), 4096, signature)
                .unwrap()
                .addresses();
        let context = MetadataContext::new(widths, addresses);

        assert_eq!(context.widths(), widths);
        assert_eq!(context.addresses(), addresses);
        assert_eq!(context.effective_base(), BaseAddress::new(signature));

        let stored = StoredAddress::new(stored_start);
        let physical = context.resolve(stored).unwrap();
        assert_eq!(physical, PhysicalAddress::new(signature + stored_start));
        assert_eq!(context.relative(physical).unwrap(), stored);

        let stored_range = AddressRange::new(stored, length).unwrap();
        let physical_range = context.resolve_range(stored_range).unwrap();
        assert_eq!(
            physical_range,
            FileRange::new(PhysicalAddress::new(signature + stored_start), length).unwrap()
        );
        assert_eq!(
            context.relative_range(physical_range).unwrap(),
            stored_range
        );
    }

    #[test]
    fn metadata_context_rejects_range_overflow_and_positions_below_base() {
        let widths = FormatWidths::from_sizes(8, 8).unwrap();
        let context = MetadataContext::new(
            widths,
            AddressContext::from_effective_base(BaseAddress::new(512)),
        );

        let overflowing_start = AddressRange::new(StoredAddress::new(u64::MAX), 0).unwrap();
        assert_eq!(
            context.resolve_range(overflowing_start).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 512,
            }
        );

        let overflowing_end = AddressRange::new(StoredAddress::new(u64::MAX - 512), 1).unwrap();
        assert_eq!(
            context.resolve_range(overflowing_end).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );

        let below_base = FileRange::new(PhysicalAddress::new(511), 4).unwrap();
        assert_eq!(
            context.relative_range(below_base).unwrap_err(),
            FormatError::AddressBelowBase {
                address: 511,
                base: 512,
            }
        );
    }
}
