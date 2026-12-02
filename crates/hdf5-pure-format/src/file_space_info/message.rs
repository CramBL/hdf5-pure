use alloc::vec::Vec;

use hdf5_pure_core::__private::FileSpaceInfoFields;
use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::FileSpacePageSize;
use hdf5_pure_core::FileSpaceStrategy;

use crate::address::DecodedStoredAddress;
use crate::address::StoredAddress;
use crate::address::StoredAddressExt;
use crate::bytes;
use crate::codec::{self, DecodeFrame, DecodePrefix, Parsed, Sealed};
use crate::error::FormatError;
use crate::width;
use crate::width::FormatWidths;
use crate::width::LengthWidth;
use crate::width::OffsetWidth;

/// Serializes the body of a version 1 File Space Info message, without the object header message
/// prefix.
///
/// Writes the threshold and the page size at the length width of `widths` and every address at its
/// offset width, and writes the free-space manager addresses only if [`persist`] is set.
///
/// # Errors
///
/// Returns [`FormatError::UnsupportedFileSpaceInfoVersion`] if `info.eoa_pre_fsm` is `None`
/// (version 0 state that has not been normalized), [`FormatError::InvalidFreeSpaceManager`] if
/// `info.persist` is set and `info.manager_addrs.len() != NUM_FILE_FSM_MANAGERS`,
/// [`FormatError::LengthTooLarge`] if the threshold or page size does not fit the length width,
/// [`FormatError::AddressTooLarge`] if an address does not fit the offset width, or
/// [`FormatError::DefinedAddressIsUndefined`] if a defined
/// address equals the undefined sentinel value at the offset width.
///
/// [`persist`]: FileSpaceInfo::persist
pub fn serialize_file_space_info_v1(
    widths: FormatWidths,
    info: &FileSpaceInfo,
) -> Result<Vec<u8>, FormatError> {
    Ok(PreparedV1::new(widths, info)?.encode()?)
}

/// Normalizes a parsed or constructed [`FileSpaceInfo`] into version 1 format.
///
/// If `info` is already a version 1 message (`eoa_pre_fsm.is_some()`), returns `info` unchanged.
/// If `info` is a version 0 message (`eoa_pre_fsm.is_none()`):
/// - when `persist` is true: sets `eoa_pre_fsm` to `Some(DecodedStoredAddress::Defined(eoa))`
///   and pads the 6 version 0 manager addresses to 12 with [`DecodedStoredAddress::Undefined`].
/// - when `persist` is false: sets `eoa_pre_fsm` to `Some(DecodedStoredAddress::Undefined)`
///   and keeps 0 manager addresses.
pub fn normalize_file_space_info_to_v1(info: &FileSpaceInfo, eoa: StoredAddress) -> FileSpaceInfo {
    if info.eoa_pre_fsm.is_some() {
        return info.clone();
    }
    let (eoa_pre_fsm, manager_addrs) = if info.persist {
        let mut addrs = info.manager_addrs.clone();
        addrs.resize(NUM_FILE_FSM_MANAGERS, DecodedStoredAddress::Undefined);
        (Some(DecodedStoredAddress::Defined(eoa)), addrs)
    } else {
        (Some(DecodedStoredAddress::Undefined), Vec::new())
    };
    FileSpaceInfoFields {
        strategy: info.strategy,
        persist: info.persist,
        threshold: info.threshold,
        page_size: info.page_size,
        page_end_meta_threshold: info.page_end_meta_threshold,
        eoa_pre_fsm,
        manager_addrs,
    }
    .build()
}

/// Parses the body of a version 0 or 1 File Space Info message.
///
/// Reads every length at the length width of `widths` and every address at its offset width.
///
/// A version 0 message stores a strategy, a threshold, and, if it persists free space, six
/// free-space manager addresses. The parser returns it with `eoa_pre_fsm: None`.
///
/// A version 1 message stores an end-of-allocation address and, if it persists free space, twelve
/// manager addresses. The parser returns each address decoded into a [`DecodedStoredAddress`].
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if the message is incomplete,
/// [`FormatError::UnsupportedFileSpaceInfoVersion`] if the version is not 0 or 1,
/// [`FormatError::InvalidFileSpaceStrategy`] if the version does not define the strategy code, and
/// [`FormatError::InvalidFileSpacePageSize`] if a version 1 page size is outside 512 bytes to 1 GiB.
/// EOF extents are relative to the start of `data`.
#[inline]
pub fn parse_file_space_info(
    widths: FormatWidths,
    data: &[u8],
) -> Result<FileSpaceInfo, FormatError> {
    FileSpaceInfo::decode_prefix(data, widths).map(Parsed::into_value)
}

impl DecodePrefix<'_> for FileSpaceInfo {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes a version 0 or 1 File Space Info body at the start of `input`.
    ///
    /// Reads lengths at `widths.lengths` and addresses at `widths.offsets`, returning the decoded
    /// message with its consumed byte count and ignoring trailing bytes. For version 0,
    /// `eoa_pre_fsm` is `None` and a persisting message stores six manager addresses. For version
    /// 1, `eoa_pre_fsm` is `Some` and a persisting message stores twelve manager addresses.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnexpectedEof`] if `input` is shorter than the message prefix or
    /// its manager address list, with extents relative to the start of `input`,
    /// [`FormatError::UnsupportedFileSpaceInfoVersion`] if the version byte is not 0 or 1,
    /// [`FormatError::InvalidFileSpaceStrategy`] if the version does not define the strategy code,
    /// or [`FormatError::InvalidFileSpacePageSize`] if a version 1 page size is outside 512 bytes
    /// to 1 GiB.
    #[inline]
    fn decode_prefix(input: &[u8], widths: FormatWidths) -> Result<Parsed<Self>, Self::Error> {
        match bytes::ByteCursor::new(input).u8()? {
            VERSION_0 => parse_version_0(widths, input),
            VERSION_1 => parse_version_1(widths, input),
            version => Err(FormatError::UnsupportedFileSpaceInfoVersion(version)),
        }
    }
}

impl DecodeFrame<'_> for FileSpaceInfo {
    type Context = FormatWidths;
    type Error = FormatError;

    /// Decodes a version 0 or 1 File Space Info body that occupies all of `frame`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::decode_prefix`], or [`FormatError::TrailingMetadataBytes`]
    /// if bytes follow the message in `frame`.
    #[inline]
    fn decode_frame(frame: &[u8], widths: FormatWidths) -> Result<Self, Self::Error> {
        Ok(codec::decode_exact::<Self>(frame, widths)?)
    }
}

impl Sealed for FileSpaceInfo {}

/// Parses a version 0 message into source-faithful fields.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if the prefix or manager list is incomplete, with
/// coordinates relative to the original body, or [`FormatError::InvalidFileSpaceStrategy`] if
/// the strategy code is undefined.
fn parse_version_0(
    FormatWidths { offsets, lengths }: FormatWidths,
    data: &[u8],
) -> Result<Parsed<FileSpaceInfo>, FormatError> {
    let mut cursor = bytes::ByteCursor::new(data);
    let head = cursor.take(VERSION_0_FIXED_BYTES + usize::from(lengths.get()))?;
    let mut prefix = bytes::ByteCursor::with_position(head, 1)?;
    let strategy_code = prefix.u8()?;
    let threshold = prefix.length(lengths)?;
    let defaults = FileSpaceInfoFields {
        strategy: FileSpaceStrategy::FsmAggr,
        persist: false,
        threshold: DEFAULT_THRESHOLD,
        page_size: FileSpacePageSize::DEFAULT,
        page_end_meta_threshold: DEFAULT_PAGE_END_META_THRESHOLD,
        eoa_pre_fsm: None,
        manager_addrs: Vec::new(),
    };
    let fields = match strategy_code {
        FILE_SPACE_ALL_PERSIST => FileSpaceInfoFields {
            persist: true,
            threshold,
            manager_addrs: read_managers(&mut cursor, offsets, VERSION_0_MANAGERS)?,
            ..defaults
        },
        FILE_SPACE_ALL => FileSpaceInfoFields {
            threshold,
            ..defaults
        },
        FILE_SPACE_AGGR_VFD => FileSpaceInfoFields {
            strategy: FileSpaceStrategy::Aggr,
            ..defaults
        },
        FILE_SPACE_VFD => FileSpaceInfoFields {
            strategy: FileSpaceStrategy::None,
            ..defaults
        },
        other => return Err(FormatError::InvalidFileSpaceStrategy(other)),
    };
    Ok(Parsed::from_cursor(fields.build(), &cursor))
}

/// Parses the fixed prefix before reading optional manager addresses.
///
/// # Errors
///
/// Returns [`FormatError::UnexpectedEof`] if the prefix or manager list is incomplete,
/// [`FormatError::InvalidFileSpaceStrategy`] if the strategy code is undefined, or
/// [`FormatError::InvalidFileSpacePageSize`] if the page size is outside its range.
/// EOF extents are relative to the start of `data`.
fn parse_version_1(
    widths: FormatWidths,
    data: &[u8],
) -> Result<Parsed<FileSpaceInfo>, FormatError> {
    let FormatWidths { offsets, lengths } = widths;
    let mut cursor = bytes::ByteCursor::new(data);
    let head = cursor.take(v1_prefix_len(widths))?;
    let mut prefix = bytes::ByteCursor::with_position(head, 1)?;
    let strategy = decode_strategy_v1(prefix.u8()?)?;
    let persist = prefix.u8()? != 0;
    let threshold = prefix.length(lengths)?;
    let page_size = FileSpacePageSize::try_from(prefix.length(lengths)?)?;
    let page_end_meta_threshold = prefix.u16()?;
    let eoa_pre_fsm = prefix.decoded_address(offsets)?;
    let manager_addrs = if persist {
        read_managers(&mut cursor, offsets, NUM_FILE_FSM_MANAGERS)?
    } else {
        Vec::new()
    };
    let info = FileSpaceInfoFields {
        strategy,
        persist,
        threshold,
        page_size,
        page_end_meta_threshold,
        eoa_pre_fsm: Some(eoa_pre_fsm),
        manager_addrs,
    }
    .build();
    Ok(Parsed::from_cursor(info, &cursor))
}

/// Acquires the complete manager list before decoding its addresses.
///
/// Decodes the width's all-ones address as [`DecodedStoredAddress::Undefined`].
///
/// # Errors
///
/// Returns the errors of [`bytes::ByteCursor::take_arrays`], leaving the cursor unchanged.
fn read_managers(
    cursor: &mut bytes::ByteCursor<'_>,
    offsets: OffsetWidth,
    count: usize,
) -> Result<Vec<DecodedStoredAddress>, bytes::UnexpectedEof> {
    let undefined = width::offset_width_max(offsets);
    let decoded = |bits| {
        if bits == undefined {
            DecodedStoredAddress::Undefined
        } else {
            DecodedStoredAddress::Defined(StoredAddress::new(bits))
        }
    };
    Ok(match offsets {
        OffsetWidth::Two => cursor
            .take_arrays::<2>(count)?
            .iter()
            .map(|&raw| decoded(u64::from(u16::from_le_bytes(raw))))
            .collect(),
        OffsetWidth::Four => cursor
            .take_arrays::<4>(count)?
            .iter()
            .map(|&raw| decoded(u64::from(u32::from_le_bytes(raw))))
            .collect(),
        OffsetWidth::Eight => cursor
            .take_arrays::<8>(count)?
            .iter()
            .map(|&raw| decoded(u64::from_le_bytes(raw)))
            .collect(),
    })
}

/// A version 1 message borrowed for encoding at checked field widths.
///
/// The encoder reads the checked fields through an immutable borrow. Persistent messages have
/// exactly [`NUM_FILE_FSM_MANAGERS`] manager addresses.
struct PreparedV1<'a> {
    widths: FormatWidths,
    info: &'a FileSpaceInfo,
    /// The end-of-allocation address converted at the retained offset width.
    eoa: StoredAddress,
    /// The manager addresses when free space is persisted.
    managers: Option<&'a [DecodedStoredAddress; NUM_FILE_FSM_MANAGERS]>,
}

impl<'a> PreparedV1<'a> {
    /// Borrows version 1 fields after checking their shape and encoding widths.
    ///
    /// Ignores unused manager addresses when persistence is disabled.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::UnsupportedFileSpaceInfoVersion`] if the end-of-allocation address
    /// is absent, [`FormatError::InvalidFreeSpaceManager`] if a persistent manager list has a
    /// length other than [`NUM_FILE_FSM_MANAGERS`], [`FormatError::LengthTooLarge`] if the
    /// threshold or page size exceeds the length width, [`FormatError::AddressTooLarge`] if an
    /// address exceeds the address width, or [`FormatError::DefinedAddressIsUndefined`] if a
    /// defined address equals that width's undefined marker. Checks the version, manager count,
    /// threshold, page size, end-of-allocation address, and manager addresses in that order.
    fn new(widths: FormatWidths, info: &'a FileSpaceInfo) -> Result<Self, FormatError> {
        let FormatWidths { offsets, lengths } = widths;
        let FileSpaceInfo {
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
        // `FileSpacePageSize` is at most 1 GiB, so four- and eight-byte lengths always fit.
        if lengths == LengthWidth::Two {
            bytes::require_length(page_size.get(), lengths)?;
        }
        let eoa = eoa_pre_fsm.to_stored(offsets)?;
        if let Some(managers) = managers {
            for &address in managers {
                address.to_stored(offsets)?;
            }
        }
        Ok(Self {
            widths,
            info,
            eoa,
            managers,
        })
    }

    /// Writes the checked fields into one result buffer.
    ///
    /// # Errors
    ///
    /// Returns [`bytes::UnexpectedEof`] if the manager-address destination cannot be acquired.
    fn encode(self) -> Result<Vec<u8>, bytes::UnexpectedEof> {
        let Self {
            widths,
            info,
            eoa,
            managers,
        } = self;
        let FormatWidths { offsets, lengths } = widths;
        let FileSpaceInfo {
            strategy,
            persist,
            threshold,
            page_size,
            page_end_meta_threshold,
            ..
        } = info;
        let manager_count = managers.map_or(0, |values| values.len());
        let capacity = v1_prefix_len(widths)
            .saturating_add(manager_count.saturating_mul(usize::from(offsets.get())));
        let mut output = Vec::with_capacity(capacity);
        output.extend_from_slice(&[VERSION_1, encode_strategy_v1(*strategy), u8::from(*persist)]);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the threshold and page size fit the length width retained by the prepared message"
        )]
        match lengths {
            LengthWidth::Two => {
                output.extend_from_slice(&(*threshold as u16).to_le_bytes());
                output.extend_from_slice(&(page_size.get() as u16).to_le_bytes());
            }
            LengthWidth::Four => {
                output.extend_from_slice(&(*threshold as u32).to_le_bytes());
                output.extend_from_slice(&(page_size.get() as u32).to_le_bytes());
            }
            LengthWidth::Eight => {
                output.extend_from_slice(&threshold.to_le_bytes());
                output.extend_from_slice(&page_size.get().to_le_bytes());
            }
        }
        output.extend_from_slice(&page_end_meta_threshold.to_le_bytes());
        #[expect(
            clippy::cast_possible_truncation,
            reason = "defined addresses fit the retained offset width and truncation selects its undefined marker"
        )]
        match offsets {
            OffsetWidth::Two => {
                output.extend_from_slice(&(eoa.get() as u16).to_le_bytes());
                if let Some(managers) = managers {
                    let start = output.len();
                    output.resize(start.saturating_add(2 * NUM_FILE_FSM_MANAGERS), 0);
                    let tail =
                        bytes::array_at_mut::<{ 2 * NUM_FILE_FSM_MANAGERS }>(&mut output, start)?;
                    let (records, _) = tail.as_chunks_mut::<2>();
                    for (record, &address) in records.iter_mut().zip(managers) {
                        *record = (prepared_address_bits(address) as u16).to_le_bytes();
                    }
                }
            }
            OffsetWidth::Four => {
                output.extend_from_slice(&(eoa.get() as u32).to_le_bytes());
                if let Some(managers) = managers {
                    let start = output.len();
                    output.resize(start.saturating_add(4 * NUM_FILE_FSM_MANAGERS), 0);
                    let tail =
                        bytes::array_at_mut::<{ 4 * NUM_FILE_FSM_MANAGERS }>(&mut output, start)?;
                    let (records, _) = tail.as_chunks_mut::<4>();
                    for (record, &address) in records.iter_mut().zip(managers) {
                        *record = (prepared_address_bits(address) as u32).to_le_bytes();
                    }
                }
            }
            OffsetWidth::Eight => {
                output.extend_from_slice(&eoa.get().to_le_bytes());
                if let Some(managers) = managers {
                    let start = output.len();
                    output.resize(start.saturating_add(8 * NUM_FILE_FSM_MANAGERS), 0);
                    let tail =
                        bytes::array_at_mut::<{ 8 * NUM_FILE_FSM_MANAGERS }>(&mut output, start)?;
                    let (records, _) = tail.as_chunks_mut::<8>();
                    for (record, &address) in records.iter_mut().zip(managers) {
                        *record = prepared_address_bits(address).to_le_bytes();
                    }
                }
            }
        }
        Ok(output)
    }
}

/// Returns address bits, using all ones for an undefined address.
///
/// The encoder writes the low bytes at the offset width checked by [`PreparedV1::new`].
fn prepared_address_bits(address: DecodedStoredAddress) -> u64 {
    match address {
        DecodedStoredAddress::Undefined => u64::MAX,
        DecodedStoredAddress::Defined(address) => address.get(),
    }
}

/// Returns the version 1 body size before optional manager addresses.
fn v1_prefix_len(FormatWidths { offsets, lengths }: FormatWidths) -> usize {
    VERSION_1_FIXED_BYTES + 2 * usize::from(lengths.get()) + usize::from(offsets.get())
}

/// Parses a version 1 strategy code.
///
/// # Errors
///
/// Returns [`FormatError::InvalidFileSpaceStrategy`] if `code` is not 0, 1, 2, or 3.
fn decode_strategy_v1(code: u8) -> Result<FileSpaceStrategy, FormatError> {
    match code {
        FSM_AGGR => Ok(FileSpaceStrategy::FsmAggr),
        PAGE => Ok(FileSpaceStrategy::Page),
        AGGR => Ok(FileSpaceStrategy::Aggr),
        NONE => Ok(FileSpaceStrategy::None),
        other => Err(FormatError::InvalidFileSpaceStrategy(other)),
    }
}

/// Returns the version 1 code for a file-space strategy.
fn encode_strategy_v1(strategy: FileSpaceStrategy) -> u8 {
    match strategy {
        FileSpaceStrategy::FsmAggr => FSM_AGGR,
        FileSpaceStrategy::Page => PAGE,
        FileSpaceStrategy::Aggr => AGGR,
        FileSpaceStrategy::None => NONE,
    }
}

/// Reports an incorrect persistent manager count for version 1 encoding.
fn invalid_manager_count(count: usize) -> FormatError {
    FormatError::InvalidFreeSpaceManager(alloc::format!(
        "a persisting version 1 message requires {} manager addresses, but {} were provided",
        NUM_FILE_FSM_MANAGERS,
        count
    ))
}

// `H5O__fsinfo_decode` in `H5Ofsinfo.c`, HDF5 2.2.0, reads these fixed prefix bytes and strategy
// codes.
/// The version and strategy bytes in a version 0 prefix.
const VERSION_0_FIXED_BYTES: usize = 2;
/// The bytes in a version 1 prefix other than its address and length fields.
const VERSION_1_FIXED_BYTES: usize = 5;
const FSM_AGGR: u8 = 0;
const PAGE: u8 = 1;
const AGGR: u8 = 2;
const NONE: u8 = 3;

/// The version of the message that HDF5 1.10.0 writes.
pub(super) const VERSION_0: u8 = 0;

/// The version of the message that HDF5 1.10.1 and later write, and the one the writer writes.
pub(super) const VERSION_1: u8 = 1;

// The strategy codes of a version 0 message. libhdf5 names their type
// `H5F_file_space_type_t`.
const FILE_SPACE_ALL_PERSIST: u8 = 1;
const FILE_SPACE_ALL: u8 = 2;
const FILE_SPACE_AGGR_VFD: u8 = 3;
const FILE_SPACE_VFD: u8 = 4;

/// The number of free-space manager addresses a persisting version 0 message stores, one per
/// allocation type from `H5FD_MEM_SUPER` to `H5FD_MEM_OHDR`.
const VERSION_0_MANAGERS: usize = 6;

/// The page-end metadata threshold of a version 0 message mapped to version 1.
///
/// libhdf5 sets it to `H5F_FILE_SPACE_PGEND_META_THRES` (`H5Fprivate.h`, HDF5 2.2.0).
const DEFAULT_PAGE_END_META_THRESHOLD: u16 = 0;

/// The default free-space section threshold.
///
/// libhdf5 calls this value `H5F_FREE_SPACE_THRESHOLD_DEF`.
pub const DEFAULT_THRESHOLD: u64 = 1;

/// The number of free-space manager addresses a persisting version 1 message stores, the addresses
/// of a small-sized and a large-sized manager for each of six allocation types.
pub const NUM_FILE_FSM_MANAGERS: usize = 12;
