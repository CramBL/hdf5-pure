//! Base addresses for translating relative HDF5 addresses into file positions.
//!
//! A [`RelativeAddress`] is relative to an address base. The superblock stores the encoded base,
//! and the reader selects an effective base from the physical signature position when opening
//! the image. The workspace crates use [`BaseAddressExt`] for checked address conversions.
//!
//! The base address is defined in "Format Signature and Superblock" of the [format specification,
//! version 4.0][spec].
//!
//! [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super

use crate::error::FormatError;
use crate::width::OffsetWidth;

/// A byte position in a physical source.
///
/// Offsets count bytes from the beginning of the opened source, including any userblock prefix.
/// The reader resolves a [`RelativeAddress`] against the opened image's effective base to obtain
/// a physical position. Physical positions are represented as [`u64`] on every platform.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::PhysicalAddress;
///
/// let start = PhysicalAddress::new(512);
/// let end = start.checked_add(32)?;
/// assert_eq!(end.get(), 544);
/// # Ok::<(), hdf5_pure_core::FormatError>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PhysicalAddress(u64);

impl PhysicalAddress {
    /// Creates a position from an absolute byte offset.
    #[must_use]
    pub const fn new(address: u64) -> Self {
        Self(address)
    }

    /// Returns the absolute byte offset.
    #[expect(
        clippy::same_name_method,
        reason = "the public const inherent method returns the same value as the sealed Address supertrait's get method"
    )]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the position `length` bytes after this one.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds [`u64::MAX`].
    #[inline]
    pub fn checked_add(self, length: u64) -> Result<Self, FormatError> {
        Address::checked_add(self, length)
    }

    /// Returns the position `length` bytes before this one, or `None` if it would be below zero.
    #[inline]
    #[must_use]
    pub fn checked_sub(self, length: u64) -> Option<Self> {
        Address::checked_sub(self, length)
    }

    /// Returns the byte distance from `earlier` to this position, or `None` if `earlier` is
    /// greater.
    ///
    /// Equal positions have a distance of zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::PhysicalAddress;
    ///
    /// let start = PhysicalAddress::new(512);
    /// let end = PhysicalAddress::new(608);
    /// assert_eq!(end.checked_distance_from(start), Some(96));
    /// assert_eq!(start.checked_distance_from(end), None);
    /// assert_eq!(start.checked_distance_from(start), Some(0));
    /// ```
    #[inline]
    #[must_use]
    pub fn checked_distance_from(self, earlier: Self) -> Option<u64> {
        Address::distance_from(self, earlier)
    }

    /// The physical position at byte offset zero, the beginning of the source.
    pub const ZERO: Self = Self(0);
}

/// An encoded address classified at the width of its field.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum DecodedRelativeAddress {
    /// A base-relative address whose encoded bits are not all set.
    Defined(RelativeAddress),
    /// The undefined address encoded with every bit of its field set.
    Undefined,
}

impl DecodedRelativeAddress {
    /// Returns the relative address bits for a field of `width` bytes.
    ///
    /// For [`Self::Undefined`], returns [`RelativeAddress::undefined`] at `width`. For
    /// [`Self::Defined`], returns the address unchanged. Callers retain `width` separately from
    /// the returned [`RelativeAddress`].
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressTooLarge`] if a defined address exceeds the range of
    /// `width`, or [`FormatError::DefinedAddressIsUndefined`] if it equals that width's
    /// undefined marker.
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::{DecodedRelativeAddress, FormatError, OffsetWidth};
    ///
    /// let marker = DecodedRelativeAddress::Undefined.to_relative(OffsetWidth::Two)?;
    /// assert_eq!(marker.get(), 0xffff);
    ///
    /// let defined = DecodedRelativeAddress::Defined(marker);
    /// assert_eq!(defined.to_relative(OffsetWidth::Four)?, marker);
    /// assert_eq!(
    ///     defined.to_relative(OffsetWidth::Two).unwrap_err(),
    ///     FormatError::DefinedAddressIsUndefined {
    ///         address: 0xffff,
    ///         offset_size: 2,
    ///     },
    /// );
    /// # Ok::<(), FormatError>(())
    /// ```
    #[inline]
    pub fn to_relative(self, width: OffsetWidth) -> Result<RelativeAddress, FormatError> {
        let undefined = RelativeAddress::undefined(width);
        match self {
            Self::Undefined => Ok(undefined),
            Self::Defined(address) => {
                if address > undefined {
                    return Err(FormatError::AddressTooLarge {
                        address: address.get(),
                        offset_size: width.get(),
                    });
                }
                if address == undefined {
                    return Err(FormatError::DefinedAddressIsUndefined {
                        address: address.get(),
                        offset_size: width.get(),
                    });
                }
                Ok(address)
            }
        }
    }
}

/// A deprecated alias for [`DecodedRelativeAddress`].
#[deprecated(note = "use `DecodedRelativeAddress` instead")]
pub type DecodedStoredAddress = DecodedRelativeAddress;

/// An absolute address used as the base for relative HDF5 addresses.
///
/// [`Superblock::base_address`](crate::Superblock::base_address) returns the encoded Base Address.
/// In a newly created file, this is the physical superblock position: zero for a plain file and
/// the userblock size for a file with a userblock. For a relocated image, the reader uses the
/// physical signature position as the effective base when interpreting [`RelativeAddress`] values.
///
/// libhdf5 sets the size of the userblock with `H5Pset_userblock`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BaseAddress(u64);

impl BaseAddress {
    /// Creates a base address from an absolute byte offset.
    #[must_use]
    pub const fn new(base: u64) -> Self {
        Self(base)
    }

    /// Returns the base as a plain integer.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns `true` if this base is at byte offset zero, where a [`RelativeAddress`] and its
    /// [`PhysicalAddress`] have the same offset.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// The base address at byte offset zero, where a [`RelativeAddress`] and its
    /// [`PhysicalAddress`] have the same offset.
    pub const ZERO: Self = Self(0);
}

/// The address conversions of a [`BaseAddress`] that the workspace crates share.
///
/// The trait's items are not part of the public API of [`BaseAddress`]. The workspace crates
/// import the trait from the hidden `__private` module.
///
/// The caller classifies undefined markers at the field's [`OffsetWidth`] before converting a
/// defined address.
pub trait BaseAddressExt {
    /// Resolves a relative address against this base.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds [`u64::MAX`].
    fn resolve(self, stored: RelativeAddress) -> Result<PhysicalAddress, FormatError>;

    /// Returns the address of a physical position relative to this base.
    ///
    /// A writer stores this value in the metadata that refers to `at`.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::AddressBelowBase`] if `at` lies below the base, inside the
    /// userblock, where no HDF5 structure lives.
    fn relative(self, at: PhysicalAddress) -> Result<RelativeAddress, FormatError>;
}

#[doc(hidden)]
impl BaseAddressExt for BaseAddress {
    #[inline]
    fn resolve(self, stored: RelativeAddress) -> Result<PhysicalAddress, FormatError> {
        stored
            .get()
            .checked_add(self.0)
            .map(PhysicalAddress::new)
            .ok_or(FormatError::OffsetOverflow {
                offset: stored.get(),
                length: self.0,
            })
    }

    #[inline]
    fn relative(self, at: PhysicalAddress) -> Result<RelativeAddress, FormatError> {
        at.get()
            .checked_sub(self.0)
            .map(RelativeAddress::new)
            .ok_or(FormatError::AddressBelowBase {
                address: at.get(),
                base: self.0,
            })
    }
}

/// The absolute file address of the first byte past the HDF5 data.
///
/// [`Superblock::eof_address`](crate::Superblock::eof_address) returns the encoded End of File
/// Address. For a relocated image, the reader shifts this value by the displacement from the
/// encoded base address to the physical signature position to obtain the effective end-of-file
/// position.
///
/// The End of File Address is defined in "Format Signature and Superblock" of the [format
/// specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EofAddress(u64);

impl EofAddress {
    /// Creates an end-of-file address from an absolute byte offset.
    #[must_use]
    pub const fn new(address: u64) -> Self {
        Self(address)
    }

    /// Returns the absolute byte offset.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// An HDF5 metadata address relative to the file's address base.
///
/// The numeric value returned by [`get`](Self::get) is the encoded address. The reader adds the
/// opened image's effective base when locating metadata in a physical source. A relative address
/// may be the undefined address, which [`is_undefined`](Self::is_undefined) recognizes at the
/// file's offset width.
///
/// File addresses are defined in "Format Signature and Superblock" of the [format specification,
/// version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RelativeAddress(u64);

impl RelativeAddress {
    /// Creates a relative address from an encoded base-relative value.
    #[must_use]
    pub const fn new(address: u64) -> Self {
        Self(address)
    }

    /// Returns the undefined address of a file whose addresses are `offset_width` bytes wide.
    ///
    /// The undefined address has every bit of the address field set, so the width fixes which
    /// value it is: `0xFFFF` is undefined in a file with 2-byte addresses and an ordinary
    /// address in a file with 8-byte ones. Metadata stores it in an address field whose structure
    /// has no storage allocated, such as the section-info address of a free-space manager that
    /// tracks nothing.
    ///
    /// The undefined address is defined in "Appendix A: Definitions" of the [format
    /// specification, version 4.0][spec].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::OffsetWidth;
    /// use hdf5_pure_core::RelativeAddress;
    ///
    /// let addr = RelativeAddress::undefined(OffsetWidth::Two);
    /// assert_eq!(addr.get(), 0xFFFF);
    /// assert!(addr.is_undefined(OffsetWidth::Two));
    /// ```
    ///
    /// ```compile_fail
    /// use hdf5_pure_core::LengthWidth;
    /// use hdf5_pure_core::RelativeAddress;
    ///
    /// let _ = RelativeAddress::undefined(LengthWidth::Two);
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#sec_fmt4_appendixa
    #[must_use]
    pub const fn undefined(offset_width: OffsetWidth) -> Self {
        Self(match offset_width {
            OffsetWidth::Two => 0xFFFF,
            OffsetWidth::Four => 0xFFFF_FFFF,
            OffsetWidth::Eight => u64::MAX,
        })
    }

    /// Returns the encoded base-relative value.
    #[expect(
        clippy::same_name_method,
        reason = "the public const inherent method returns the same value as the sealed Address supertrait's get method"
    )]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns the encoded address `length` bytes after this one.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds [`u64::MAX`].
    #[inline]
    pub fn checked_add(self, length: u64) -> Result<Self, FormatError> {
        Address::checked_add(self, length)
    }

    /// Returns the encoded address `length` bytes before this one, or `None` if it would be below
    /// zero.
    #[inline]
    #[must_use]
    pub fn checked_sub(self, length: u64) -> Option<Self> {
        Address::checked_sub(self, length)
    }

    /// Returns the byte distance from `earlier` to this address, or `None` if `earlier` is greater.
    ///
    /// Equal addresses have a distance of zero. Both addresses use relative coordinates.
    ///
    /// # Examples
    ///
    /// ```compile_fail,E0308
    /// use hdf5_pure_core::{PhysicalAddress, RelativeAddress};
    ///
    /// fn distance(end: RelativeAddress, start: PhysicalAddress) -> Option<u64> {
    ///     end.checked_distance_from(start)
    /// }
    /// ```
    #[inline]
    #[must_use]
    pub fn checked_distance_from(self, earlier: Self) -> Option<u64> {
        Address::distance_from(self, earlier)
    }

    /// Returns `true` if this is the undefined address of a file whose addresses are
    /// `offset_width` bytes wide.
    ///
    /// The undefined address has every bit of the address field set, so the width fixes which
    /// value it is: `0xFFFF_FFFF` is undefined in a file with 4-byte addresses and an ordinary
    /// address in a file with 8-byte ones. Metadata stores it in an address field whose structure
    /// has no storage allocated, such as the section-info address of a free-space manager that
    /// tracks nothing.
    ///
    /// The undefined address is defined in "Appendix A: Definitions" of the [format
    /// specification, version 4.0][spec].
    ///
    /// # Examples
    ///
    /// ```
    /// use hdf5_pure_core::OffsetWidth;
    /// use hdf5_pure_core::RelativeAddress;
    ///
    /// let addr = RelativeAddress::undefined(OffsetWidth::Two);
    /// assert!(addr.is_undefined(OffsetWidth::Two));
    /// assert!(!addr.is_undefined(OffsetWidth::Four));
    /// ```
    ///
    /// ```compile_fail
    /// use hdf5_pure_core::LengthWidth;
    /// use hdf5_pure_core::OffsetWidth;
    /// use hdf5_pure_core::RelativeAddress;
    ///
    /// let addr = RelativeAddress::undefined(OffsetWidth::Two);
    /// let _ = addr.is_undefined(LengthWidth::Two);
    /// ```
    ///
    /// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#sec_fmt4_appendixa
    #[must_use]
    pub const fn is_undefined(self, offset_width: OffsetWidth) -> bool {
        self.0 == Self::undefined(offset_width).0
    }

    /// The relative address at the file's address base.
    pub const ZERO: Self = Self(0);
}

/// A deprecated alias for [`RelativeAddress`].
#[deprecated(note = "use `RelativeAddress` instead")]
pub type StoredAddress = RelativeAddress;

/// Checked byte arithmetic within one address coordinate system.
///
/// Callers bound a type parameter on this trait to write functions generic over
/// [`PhysicalAddress`], [`RelativeAddress`], or [`AddressRange`](crate::AddressRange) without
/// mixing coordinate systems.
///
/// This trait is sealed and implemented only for [`PhysicalAddress`] and [`RelativeAddress`].
/// Downstream crates cannot implement it for other types.
///
/// # Examples
///
/// ```
/// use hdf5_pure_core::{Address, AddressRange, FormatError, PhysicalAddress};
///
/// fn next_range<A: Address>(start: A, length: u64) -> Result<AddressRange<A>, FormatError> {
///     let shifted = start.checked_add(length)?;
///     AddressRange::new(shifted, length)
/// }
///
/// let range = next_range(PhysicalAddress::new(512), 64)?;
/// assert_eq!(range.start(), PhysicalAddress::new(576));
/// assert_eq!(range.end().distance_from(range.start()), Some(64));
/// # Ok::<(), FormatError>(())
/// ```
pub trait Address: sealed::AddressRepresentation {
    /// Returns the position `length` bytes after this one.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if the sum exceeds [`u64::MAX`].
    fn checked_add(self, length: u64) -> Result<Self, FormatError>;

    /// Returns the position `length` bytes before this one, or `None` if it would be below zero.
    #[must_use]
    fn checked_sub(self, length: u64) -> Option<Self>;

    /// Returns the byte distance from `earlier` to this position, or `None` if `earlier` is
    /// greater.
    #[must_use]
    fn distance_from(self, earlier: Self) -> Option<u64>;
}

impl<T: sealed::AddressRepresentation> Address for T {
    fn checked_add(self, length: u64) -> Result<Self, FormatError> {
        self.get()
            .checked_add(length)
            .map(Self::from_u64)
            .ok_or(FormatError::OffsetOverflow {
                offset: self.get(),
                length,
            })
    }

    fn checked_sub(self, length: u64) -> Option<Self> {
        self.get().checked_sub(length).map(Self::from_u64)
    }

    fn distance_from(self, earlier: Self) -> Option<u64> {
        self.get().checked_sub(earlier.get())
    }
}

mod sealed {
    /// An address with a lossless [`u64`] representation and matching numeric ordering.
    ///
    /// Implementations must preserve every [`u64`] value in both directions. Address equality
    /// and ordering must match equality and ordering of the represented values.
    #[expect(
        unnameable_types,
        reason = "the private supertrait prevents implementations outside the supported address types"
    )]
    pub trait AddressRepresentation: Copy + Ord {
        /// Returns the byte position in this address's coordinate system.
        fn get(self) -> u64;

        /// Creates an address whose represented byte position equals `value`.
        fn from_u64(value: u64) -> Self;
    }

    impl AddressRepresentation for super::RelativeAddress {
        fn get(self) -> u64 {
            self.0
        }

        fn from_u64(value: u64) -> Self {
            Self(value)
        }
    }

    impl AddressRepresentation for super::PhysicalAddress {
        fn get(self) -> u64 {
            self.0
        }

        fn from_u64(value: u64) -> Self {
            Self(value)
        }
    }
}

const _: () = {
    assert!(size_of::<RelativeAddress>() == 8);
    assert!(size_of::<PhysicalAddress>() == 8);
    assert!(size_of::<BaseAddress>() == 8);
    assert!(size_of::<EofAddress>() == 8);
};

#[cfg(test)]
mod tests {
    use core::fmt::Debug;

    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::stored(RelativeAddress::new)]
    #[case::physical(PhysicalAddress::new)]
    fn generic_address_arithmetic_preserves_coordinates<A: Address + Debug>(
        #[case] address: fn(u64) -> A,
    ) {
        assert_eq!(address(512).checked_add(96).unwrap(), address(608));
        assert_eq!(address(608).checked_sub(96), Some(address(512)));
        assert_eq!(address(608).distance_from(address(512)), Some(96));
        assert_eq!(address(512).distance_from(address(608)), None);
        assert_eq!(address(0).checked_sub(1), None);
        assert_eq!(
            address(u64::MAX).checked_add(1).unwrap_err(),
            FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 1,
            }
        );
    }

    #[rstest]
    #[case::zero(0, 0)]
    #[case::underflow(0, 1)]
    #[case::maximum(u64::MAX, 0)]
    #[case::maximum_sum(u64::MAX - 1, 1)]
    #[case::overflow(u64::MAX, 1)]
    #[case::maximum_displacement(u64::MAX, u64::MAX)]
    #[case::large_low_address(12_345_678_901, 9_876_543_210)]
    #[case::large_high_address(17_654_321_098_765_432_100, 987_654_321_012_345_678)]
    #[case::large_underflow(987_654_321_012_345_678, 17_654_321_098_765_432_100)]
    fn shared_address_arithmetic_matches_checked_integers<A: Address + Debug>(
        #[case] position: u64,
        #[case] displacement: u64,
        #[values(RelativeAddress::new, PhysicalAddress::new)] address: fn(u64) -> A,
    ) {
        assert_eq!(
            address(position).checked_add(displacement),
            position
                .checked_add(displacement)
                .map(address)
                .ok_or(FormatError::OffsetOverflow {
                    offset: position,
                    length: displacement,
                })
        );
        assert_eq!(
            address(position).checked_sub(displacement),
            position.checked_sub(displacement).map(address)
        );
        assert_eq!(
            address(position).distance_from(address(displacement)),
            position.checked_sub(displacement)
        );
        assert_eq!(
            address(displacement).distance_from(address(position)),
            displacement.checked_sub(position)
        );
        assert_eq!(address(position).distance_from(address(position)), Some(0));
        assert_eq!(
            address(position).cmp(&address(displacement)),
            position.cmp(&displacement)
        );
    }

    #[rstest]
    #[case::plain(0)]
    #[case::userblock(512)]
    fn the_two_conversions_invert_each_other(
        #[case] base: u64,
        #[values(0, 1, 4096, u64::from(u32::MAX))] stored: u64,
    ) {
        let base = BaseAddress::new(base);
        let stored = RelativeAddress::new(stored);
        let physical = base.resolve(stored).unwrap();
        assert_eq!(physical, PhysicalAddress::new(base.get() + stored.get()));
        assert_eq!(base.relative(physical).unwrap(), stored);
    }

    #[test]
    fn a_zero_base_is_the_identity() {
        assert!(BaseAddress::ZERO.is_zero());
        assert_eq!(
            BaseAddress::ZERO
                .resolve(RelativeAddress::new(1234))
                .unwrap()
                .get(),
            1234
        );
        assert_eq!(
            BaseAddress::ZERO
                .relative(PhysicalAddress::new(1234))
                .unwrap()
                .get(),
            1234
        );
    }

    #[test]
    fn a_userblock_shifts_by_its_size() {
        let base = BaseAddress::new(512);
        assert!(!base.is_zero());
        assert_eq!(base.resolve(RelativeAddress::new(96)).unwrap().get(), 608);
        assert_eq!(base.relative(PhysicalAddress::new(608)).unwrap().get(), 96);
    }

    #[test]
    fn an_overflowing_sum_is_reported_not_wrapped() {
        let base = BaseAddress::new(512);
        assert_eq!(
            base.resolve(RelativeAddress::new(u64::MAX))
                .map(PhysicalAddress::get),
            Err(FormatError::OffsetOverflow {
                offset: u64::MAX,
                length: 512,
            })
        );
    }

    #[test]
    fn an_address_below_the_base_returns_address_below_base() {
        let base = BaseAddress::new(512);
        assert_eq!(
            base.relative(PhysicalAddress::new(511)),
            Err(FormatError::AddressBelowBase {
                address: 511,
                base: 512,
            })
        );
        // The base itself is the image's first byte, whose relative address is zero.
        assert_eq!(base.relative(PhysicalAddress::new(512)).unwrap().get(), 0);
    }

    #[rstest]
    #[case::two(OffsetWidth::Two, 0xFFFF)]
    #[case::four(OffsetWidth::Four, 0xFFFF_FFFF)]
    #[case::eight(OffsetWidth::Eight, u64::MAX)]
    fn the_undefined_address_sentinel_is_as_wide_as_the_offset_field(
        #[case] width: OffsetWidth,
        #[case] sentinel: u64,
    ) {
        assert_eq!(
            RelativeAddress::undefined(width),
            RelativeAddress::new(sentinel),
        );
        assert!(RelativeAddress::new(sentinel).is_undefined(width));
        assert!(!RelativeAddress::new(sentinel - 1).is_undefined(width));
        assert_eq!(
            RelativeAddress::new(u64::MAX).is_undefined(width),
            width == OffsetWidth::Eight,
        );
        assert_eq!(
            DecodedRelativeAddress::Undefined.to_relative(width),
            Ok(RelativeAddress::new(sentinel)),
        );
        assert_eq!(
            DecodedRelativeAddress::Defined(RelativeAddress::new(0)).to_relative(width),
            Ok(RelativeAddress::new(0)),
        );
        assert_eq!(
            DecodedRelativeAddress::Defined(RelativeAddress::new(sentinel - 1)).to_relative(width),
            Ok(RelativeAddress::new(sentinel - 1)),
        );
        assert_eq!(
            DecodedRelativeAddress::Defined(RelativeAddress::new(sentinel)).to_relative(width),
            Err(FormatError::DefinedAddressIsUndefined {
                address: sentinel,
                offset_size: width.get(),
            }),
        );
        if width != OffsetWidth::Eight {
            assert_eq!(
                DecodedRelativeAddress::Defined(RelativeAddress::new(sentinel + 1))
                    .to_relative(width),
                Err(FormatError::AddressTooLarge {
                    address: sentinel + 1,
                    offset_size: width.get(),
                }),
            );
            assert_eq!(
                DecodedRelativeAddress::Defined(RelativeAddress::new(u64::MAX)).to_relative(width),
                Err(FormatError::AddressTooLarge {
                    address: u64::MAX,
                    offset_size: width.get(),
                }),
            );
        }
    }

    #[rstest]
    #[case::two_under_two(OffsetWidth::Two, OffsetWidth::Two, true)]
    #[case::two_under_four(OffsetWidth::Two, OffsetWidth::Four, false)]
    #[case::two_under_eight(OffsetWidth::Two, OffsetWidth::Eight, false)]
    #[case::four_under_two(OffsetWidth::Four, OffsetWidth::Two, false)]
    #[case::four_under_four(OffsetWidth::Four, OffsetWidth::Four, true)]
    #[case::four_under_eight(OffsetWidth::Four, OffsetWidth::Eight, false)]
    #[case::eight_under_two(OffsetWidth::Eight, OffsetWidth::Two, false)]
    #[case::eight_under_four(OffsetWidth::Eight, OffsetWidth::Four, false)]
    #[case::eight_under_eight(OffsetWidth::Eight, OffsetWidth::Eight, true)]
    fn undefined_sentinel_matches_only_its_own_width(
        #[case] sentinel_width: OffsetWidth,
        #[case] query_width: OffsetWidth,
        #[case] expected: bool,
    ) {
        let addr = RelativeAddress::undefined(sentinel_width);
        assert_eq!(addr.is_undefined(query_width), expected);
    }
}
