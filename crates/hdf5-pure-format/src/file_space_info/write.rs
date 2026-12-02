//! Checked encoder for version 1 File Space Info messages.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::FileSpaceInfo as FileSpaceInfoValue;

use super::message::{self, NUM_FILE_FSM_MANAGERS, VERSION_0, VERSION_1};
use crate::address::{DecodedStoredAddress, StoredAddress};
use crate::bytes::{self, UnexpectedEof};
use crate::codec::{Encode, Sealed};
use crate::error::FormatError;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

/// A version 1 File Space Info message body with checked fields and an exact encoded length.
///
/// [`FileSpaceInfo::new`] borrows a [`FileSpaceInfo`][core_info] and checks that its fields fit
/// the selected [`FormatWidths`]. Pass a value or reference to [`HeaderMessage::new`][header] to
/// compose a version 2 object header message of type [`MessageType::FILE_SPACE_INFO`][msg_type].
///
/// The message is defined in "The File Space Info Message" of the [format specification,
/// version 4.0][spec].
///
/// # Examples
///
/// ```
/// use hdf5_pure_format::__private::{
///     DecodeFrame, FormatWidths, LengthWidth, OffsetWidth, write,
/// };
/// use hdf5_pure_format::{FileSpaceInfo, FormatError};
///
/// let widths = FormatWidths {
///     offsets: OffsetWidth::Four,
///     lengths: LengthWidth::Two,
/// };
/// // Version 1, Page strategy (1), non-persisting (0), threshold 16, page size 512,
/// // page-end metadata threshold 0, undefined EOA (0xFFFF_FFFF).
/// let raw = [1, 1, 0, 16, 0, 0, 2, 0, 0, 0xff, 0xff, 0xff, 0xff];
/// let info = FileSpaceInfo::decode_frame(&raw, widths)?;
/// let body = write::FileSpaceInfo::new(widths, &info)?;
/// assert_eq!(body.to_bytes(), raw);
/// # Ok::<(), FormatError>(())
/// ```
///
/// [core_info]: crate::FileSpaceInfo
/// [header]: crate::object_header::v2::HeaderMessage::new
/// [msg_type]: crate::message_type::MessageType::FILE_SPACE_INFO
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsubsec_fmt4_dataobject_hdr_msg_fsinfo
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileSpaceInfo<'a> {
    widths: FormatWidths,
    info: &'a FileSpaceInfoValue,
    eoa: StoredAddress,
    managers: Option<&'a [DecodedStoredAddress; NUM_FILE_FSM_MANAGERS]>,
    encoded_len: usize,
}

impl<'a> FileSpaceInfo<'a> {
    /// Prepares a version 1 File Space Info message body at `widths`.
    ///
    /// Borrows `info` and checks its version, manager count, lengths, and addresses in that order.
    /// When `info.persist` is false, ignores `info.manager_addrs` and omits the manager list.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedFileSpaceInfoVersion`] if `info.eoa_pre_fsm` is `None`
    /// (a version 0 message that has not been normalized), [`FormatError::InvalidFreeSpaceManager`]
    /// if `info.persist` is true and `info.manager_addrs` does not have [`NUM_FILE_FSM_MANAGERS`]
    /// entries, [`FormatError::LengthTooLarge`] if `info.threshold` or `info.page_size` does not
    /// fit `widths.lengths`, [`FormatError::AddressTooLarge`] if `info.eoa_pre_fsm` or a persisted
    /// manager address does not fit `widths.offsets`, or [`FormatError::DefinedAddressIsUndefined`]
    /// if a defined address equals the undefined address at `widths.offsets`.
    pub fn new(widths: FormatWidths, info: &'a FileSpaceInfoValue) -> Result<Self, FormatError> {
        let FormatWidths { offsets, lengths } = widths;
        let FileSpaceInfoValue {
            persist,
            threshold,
            page_size,
            eoa_pre_fsm,
            manager_addrs,
            ..
        } = info;
        let Some(eoa_pre_fsm) = *eoa_pre_fsm else {
            return Err(FormatError::UnsupportedFileSpaceInfoVersion(VERSION_0));
        };
        let managers: Option<&[DecodedStoredAddress; NUM_FILE_FSM_MANAGERS]> = if *persist {
            let Ok(managers) = manager_addrs.as_slice().try_into() else {
                return Err(invalid_manager_count(manager_addrs.len()));
            };
            Some(managers)
        } else {
            None
        };
        bytes::require_length(*threshold, lengths)?;
        if lengths == LengthWidth::Two {
            bytes::require_length(page_size.get(), lengths)?;
        }
        let eoa = eoa_pre_fsm.to_stored(offsets)?;
        if let Some(managers) = managers {
            for &address in managers {
                address.to_stored(offsets)?;
            }
        }
        let manager_bytes = managers.map_or(0, |values| values.len() * usize::from(offsets.get()));
        let encoded_len = message::v1_prefix_len(widths) + manager_bytes;
        Ok(Self {
            widths,
            info,
            eoa,
            managers,
            encoded_len,
        })
    }

    /// Writes the File Space Info message body to a newly allocated vector of
    /// [`encoded_len`](Encode::encoded_len) bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.encoded_len()];
        assert!(
            self.encode_into(&mut bytes).is_ok(),
            "allocated buffer matches encoded_len"
        );
        bytes
    }
}

impl Encode for FileSpaceInfo<'_> {
    type Error = UnexpectedEof;

    fn encoded_len(&self) -> usize {
        self.encoded_len
    }

    /// Writes the version 1 File Space Info body at the start of `output`.
    ///
    /// Leaves bytes beyond [`Self::encoded_len`] unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`UnexpectedEof`] if `output` is shorter than [`Self::encoded_len`], leaving
    /// `output` unchanged.
    fn encode_into(&self, output: &mut [u8]) -> Result<usize, Self::Error> {
        let expected = self.encoded_len;
        let available = output.len();
        let body = output
            .get_mut(..expected)
            .ok_or_else(|| UnexpectedEof::new(expected, available))?;
        let Self {
            widths: FormatWidths { offsets, lengths },
            info,
            eoa,
            managers,
            ..
        } = *self;
        let FileSpaceInfoValue {
            strategy,
            persist,
            threshold,
            page_size,
            page_end_meta_threshold,
            ..
        } = *info;

        let (header, rest) = body.split_at_mut(3);
        header.copy_from_slice(&[
            VERSION_1,
            message::encode_strategy_v1(strategy),
            u8::from(persist),
        ]);

        let length_bytes = usize::from(lengths.get());
        let (threshold_bytes, rest) = rest.split_at_mut(length_bytes);
        let (page_size_bytes, rest) = rest.split_at_mut(length_bytes);
        write_checked_length(threshold_bytes, threshold, lengths);
        write_checked_length(page_size_bytes, page_size.get(), lengths);

        let (pgend_bytes, rest) = rest.split_at_mut(2);
        pgend_bytes.copy_from_slice(&page_end_meta_threshold.to_le_bytes());

        let offset_bytes = usize::from(offsets.get());
        let (eoa_bytes, manager_bytes) = rest.split_at_mut(offset_bytes);
        write_checked_address(eoa_bytes, eoa.get(), offsets);

        if let Some(managers) = managers {
            match offsets {
                OffsetWidth::Two => {
                    let (records, _) = manager_bytes.as_chunks_mut::<2>();
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "defined addresses fit the two-byte offset width and truncation selects its undefined marker"
                    )]
                    for (record, &address) in records.iter_mut().zip(managers) {
                        *record = (checked_address_bits(address) as u16).to_le_bytes();
                    }
                }
                OffsetWidth::Four => {
                    let (records, _) = manager_bytes.as_chunks_mut::<4>();
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "defined addresses fit the four-byte offset width and truncation selects its undefined marker"
                    )]
                    for (record, &address) in records.iter_mut().zip(managers) {
                        *record = (checked_address_bits(address) as u32).to_le_bytes();
                    }
                }
                OffsetWidth::Eight => {
                    let (records, _) = manager_bytes.as_chunks_mut::<8>();
                    for (record, &address) in records.iter_mut().zip(managers) {
                        *record = checked_address_bits(address).to_le_bytes();
                    }
                }
            }
        }

        Ok(expected)
    }
}

impl Sealed for FileSpaceInfo<'_> {}

fn write_checked_length(destination: &mut [u8], value: u64, width: LengthWidth) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the value fits the length width checked at construction"
    )]
    match width {
        LengthWidth::Two => destination.copy_from_slice(&(value as u16).to_le_bytes()),
        LengthWidth::Four => destination.copy_from_slice(&(value as u32).to_le_bytes()),
        LengthWidth::Eight => destination.copy_from_slice(&value.to_le_bytes()),
    }
}

fn write_checked_address(destination: &mut [u8], value: u64, width: OffsetWidth) {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "defined addresses fit the offset width checked at construction and truncation selects its undefined marker"
    )]
    match width {
        OffsetWidth::Two => destination.copy_from_slice(&(value as u16).to_le_bytes()),
        OffsetWidth::Four => destination.copy_from_slice(&(value as u32).to_le_bytes()),
        OffsetWidth::Eight => destination.copy_from_slice(&value.to_le_bytes()),
    }
}

fn checked_address_bits(address: DecodedStoredAddress) -> u64 {
    match address {
        DecodedStoredAddress::Undefined => u64::MAX,
        DecodedStoredAddress::Defined(address) => address.get(),
    }
}

fn invalid_manager_count(count: usize) -> FormatError {
    FormatError::InvalidFreeSpaceManager(format!(
        "a persisting version 1 message requires {} manager addresses, but {} were provided",
        message::NUM_FILE_FSM_MANAGERS,
        count
    ))
}
