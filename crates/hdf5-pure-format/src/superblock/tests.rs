use alloc::vec;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{FileRange, FileRegion, SuperblockExt as _, SuperblockStatus};
use hdf5_pure_core::{PhysicalAddress, Superblock, SuperblockVersion};
use rstest::rstest;
use test_util::superblock::v0;
use test_util::superblock::v2;
use test_util::widths::Widths;

use super::parse::{FIRST_CANDIDATE, SECOND_CANDIDATE, V1_FIELDS_LEN};
use super::*;
use crate::address::{BaseAddress, RelativeAddress};
use crate::bytes;
use crate::codec::Encode as _;
use crate::convert::Narrow as _;
use crate::error::FormatError;
use crate::signature::HDF5_SIGNATURE;
use crate::width::{FormatWidths, LengthWidth, OffsetWidth};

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
    assert_eq!(parsed.base_address().get(), 512);
    assert_eq!(parsed.eof_address().get(), 2048);
    assert_eq!(parsed.root_group_address().get(), 96);
    assert_eq!(
        parsed.free_space_address(),
        Some(if defined {
            RelativeAddress::new(64)
        } else {
            RelativeAddress::undefined(width)
        })
    );
    assert_eq!(
        parsed.driver_info_address(),
        Some(if defined {
            RelativeAddress::new(128)
        } else {
            RelativeAddress::undefined(width)
        })
    );
    assert_eq!(parsed.superblock_extension_address(), None);
    let root_at = fields.eof_address_at + LEGACY_ROOT_FIELDS_AFTER_EOF * width_bytes;
    let mut encoded = Vec::new();
    bytes::try_write_defined_offset(&mut encoded, parsed.root_group_address().get(), width)
        .unwrap();
    assert_eq!(encoded, data[root_at..root_at + width_bytes]);
    encoded.clear();
    bytes::try_write_defined_offset(&mut encoded, parsed.eof_address().get(), width).unwrap();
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
    let data = if version == SuperblockVersion::One {
        builder.version_1()
    } else {
        builder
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
    let data: &[u8] = include_bytes!("../../../../tests/data/c/1.8/v1_superblock.h5");
    let sb = parse(data);

    assert_eq!(sb.version(), SuperblockVersion::One);
    assert_eq!(sb.offset_size(), OffsetWidth::Eight);
    assert_eq!(sb.length_size(), LengthWidth::Eight);

    // `H5Pset_sym_k(fcpl, 8, 16)` is (internal, leaf), the C library's
    // argument order, which is the reverse of the on-disk order. Version 0
    // also defines these two. The chunk B-tree K below is the one field
    // the version 1 layout adds, and the only one whose non-default value
    // makes the C library write a version 1 superblock at all.
    assert_eq!(sb.group_leaf_node_k(), Some(16));
    assert_eq!(sb.group_internal_node_k(), Some(8));
    assert_eq!(sb.indexed_storage_internal_node_k(), Some(64));

    // The file was closed cleanly, so no status bit is set. Asserted beside
    // the K values because the chunk B-tree K directly follows this field:
    // this field is what every `File::open` consults on a version 3
    // superblock, so a parser that confuses the two passes a wrong value to
    // the open path. It cannot reach a rejection *here*:
    // `file_lock::check_status_flags` returns early below version 3, which is
    // why this asserts what was parsed, and not that the file opens.
    assert_eq!(sb.consistency_flags().bits(), 0);

    assert_eq!(sb.base_address(), BaseAddress::ZERO);
    assert_eq!(sb.eof_address().get(), data.len() as u64);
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
            write::Superblock::new(&parsed).and_then(|encoder| encoder.to_bytes()),
            Ok(data.clone()),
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
            write::Superblock::new(&updated).and_then(|encoder| encoder.to_bytes()),
            Ok(data),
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
    assert_eq!(parsed.offset_size(), offsets);
    assert_eq!(parsed.length_size(), lengths);
    assert_eq!(parsed.base_address(), BaseAddress::ZERO);
    assert_eq!(parsed.eof_address().get(), 4096);
    assert_eq!(parsed.root_group_address().get(), 96);
    match version {
        SuperblockVersion::Zero | SuperblockVersion::One => {
            assert_eq!(parsed.group_leaf_node_k(), Some(4));
            assert_eq!(parsed.group_internal_node_k(), Some(16));
            assert_eq!(
                parsed.indexed_storage_internal_node_k(),
                (version == SuperblockVersion::One).then_some(64)
            );
            assert_eq!(parsed.consistency_flags().bits(), 1);
            assert_eq!(parsed.checksum(), None);
        }
        SuperblockVersion::Two | SuperblockVersion::Three => {
            assert_eq!(parsed.group_leaf_node_k(), None);
            assert_eq!(parsed.consistency_flags().bits(), 1);
            assert_eq!(
                parsed.checksum(),
                Some(u32::from_le_bytes(*encoded.last_chunk().unwrap()))
            );
            assert_eq!(
                write::Superblock::new(&parsed).unwrap().to_bytes().unwrap(),
                encoded
            );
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
                FileRegion::new(held, &bytes[..usize::try_from(extent - start).unwrap()]).unwrap(),
            )
        } else {
            SuperblockCandidateRead::Bytes(FileRegion::new(range, &bytes).unwrap())
        };
        match locator.parse(read).unwrap() {
            SuperblockCandidate::Absent(next) => locator = next,
            outcome @ (SuperblockCandidate::Exhausted | SuperblockCandidate::Present(_)) => {
                return (visited, outcome);
            }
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
            let builder = if version == SuperblockVersion::One {
                builder.version_1()
            } else {
                builder
            };
            builder.build()
        }
        SuperblockVersion::Two | SuperblockVersion::Three => v2::Superblock::new(widths)
            .version(version.get())
            .consistency_flags(1)
            .eof_address(4096)
            .root_header_address(96)
            .build(),
    }
}

#[rstest]
fn superblock_encoded_len_matches_built_superblocks_for_all_versions(
    #[values(
        SuperblockVersion::Zero,
        SuperblockVersion::One,
        SuperblockVersion::Two,
        SuperblockVersion::Three
    )]
    version: SuperblockVersion,
    #[values(OffsetWidth::Two, OffsetWidth::Four, OffsetWidth::Eight)] offsets: OffsetWidth,
    #[values(LengthWidth::Two, LengthWidth::Four, LengthWidth::Eight)] lengths: LengthWidth,
) {
    let widths = FormatWidths { offsets, lengths };
    let bytes = build(version, offsets, lengths);
    assert_eq!(superblock_encoded_len(version, widths), bytes.len());
}

// EOF, driver information and link name precede the root header: sections
// `subsec_fmt4_boot_super` and `subsec_fmt4_infra_symboltableentry`, version 4.0.
const LEGACY_ROOT_FIELDS_AFTER_EOF: usize = 3;
/// The reserved bits of the version 3 file consistency field, defined in "Format Signature
/// and Superblock" of the [format specification, version 4.0][spec].
///
/// [spec]: https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t4.html#subsec_fmt4_boot_super
const RESERVED_STATUS_BITS: u8 = 0xFA;
