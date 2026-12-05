use hdf5_pure_core::PhysicalAddress;
use rstest::rstest;
use test_util::superblock::v0;
use test_util::superblock::v2;
use test_util::widths::Widths;

use super::LocatedSuperblock;
use crate::SuperblockVersion;
use crate::address::BaseAddress;
use crate::address::BaseAddressExt;
use crate::convert::Narrow;
use crate::error::FormatError;
use crate::source::BytesSource;
use crate::source::ReadSeekSource;
use crate::source::SourceReader;
use crate::width::FormatWidths;

#[rstest]
fn every_reader_locates_the_superblock_at_its_candidate(
    #[values(0, 512, 1024, 4096)] signature_at: usize,
    #[values(false, true)] version_0: bool,
    #[values(Reader::Slice, Reader::Bytes, Reader::ReadSeek)] reader: Reader,
) {
    let image = image_at(
        signature_at,
        &superblock_bytes(version_0, signature_at as u64),
    );
    let LocatedSuperblock {
        address,
        superblock,
        widths,
    } = reader.read(&image).unwrap();
    assert_eq!(address.get(), signature_at as u64);
    assert_eq!(
        superblock.version(),
        if version_0 {
            SuperblockVersion::Zero
        } else {
            SuperblockVersion::Two
        }
    );
    assert_eq!(
        superblock.base_address,
        BaseAddress::new(signature_at as u64)
    );
    assert_eq!(superblock.root_group_address.get(), 48);
    assert_eq!(widths, FormatWidths::from_sizes(8, 8).unwrap());
    assert_eq!(
        reader.find_signature(&image).unwrap(),
        Some(PhysicalAddress::new(signature_at as u64))
    );
}

#[rstest]
fn every_reader_reads_a_userblock_file_libhdf5_wrote(
    #[values(Reader::Slice, Reader::Bytes, Reader::ReadSeek)] reader: Reader,
) {
    let image = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/matlab/test_enum_v73.mat"
    ));
    let LocatedSuperblock {
        address,
        superblock,
        ..
    } = reader.read(image).unwrap();
    assert_eq!(address.get(), 512);
    assert_eq!(superblock.version(), SuperblockVersion::Zero);
    assert_eq!(superblock.base_address, BaseAddress::new(512));
    assert_eq!(superblock.eof_address, image.len() as u64);
}

#[rstest]
#[case::empty(0)]
#[case::short_of_a_signature(7)]
#[case::past_the_last_candidate(5000)]
fn every_reader_reports_a_missing_signature(
    #[case] len: usize,
    #[values(Reader::Slice, Reader::Bytes, Reader::ReadSeek)] reader: Reader,
) {
    let image = vec![0; len];
    assert!(
        matches!(reader.read(&image), Err(FormatError::SignatureNotFound)),
        "{:?}",
        reader.read(&image).err()
    );
    assert_eq!(reader.find_signature(&image).unwrap(), None);
}

// The candidate at the signature is 15 bytes, and a version 2 superblock of 8-byte widths 48.
#[rstest]
#[case::inside_the_candidate(10, 15)]
#[case::inside_the_superblock(30, 48)]
fn every_reader_reports_a_superblock_the_source_ends_inside(
    #[case] len: usize,
    #[case] expected: usize,
    #[values(Reader::Slice, Reader::Bytes, Reader::ReadSeek)] reader: Reader,
) {
    let mut image = superblock_bytes(false, 0);
    image.truncate(len);
    assert_eq!(
        reader.read(&image).err(),
        Some(FormatError::UnexpectedSourceEof {
            expected: expected.to_u64(),
            available: len.to_u64(),
        })
    );
    assert_eq!(
        reader.find_signature(&image).unwrap(),
        Some(PhysicalAddress::new(0))
    );
}

// The version byte is at 8, and the width bytes of version 2 are at 9 and 10.
#[rstest]
#[case::unknown_version(8, 9, FormatError::UnsupportedVersion(9))]
#[case::invalid_offset_width(9, 3, FormatError::InvalidOffsetSize(3))]
#[case::invalid_length_width(10, 5, FormatError::InvalidLengthSize(5))]
fn a_malformed_superblock_at_the_first_signature_fails_the_read(
    #[case] at: usize,
    #[case] value: u8,
    #[case] expected: FormatError,
    #[values(Reader::Slice, Reader::Bytes, Reader::ReadSeek)] reader: Reader,
) {
    let mut image = image_at(512, &superblock_bytes(false, 512));
    let malformed = superblock_bytes(false, 0);
    image[..malformed.len()].copy_from_slice(&malformed);
    image[at] = value;
    assert_eq!(reader.read(&image).err(), Some(expected));
}

#[cfg(feature = "checksum")]
#[rstest]
fn a_checksum_mismatch_at_the_first_signature_fails_the_read(
    #[values(Reader::Slice, Reader::Bytes, Reader::ReadSeek)] reader: Reader,
) {
    let mut image = image_at(512, &superblock_bytes(false, 512));
    let malformed = superblock_bytes(false, 0);
    let computed = u32::from_le_bytes(*malformed.last_chunk().unwrap());
    image[..malformed.len()].copy_from_slice(&malformed);
    image[malformed.len() - 1] ^= 0xFF;
    assert_eq!(
        reader.read(&image).err(),
        Some(FormatError::ChecksumMismatch {
            expected: computed ^ 0xFF00_0000,
            computed,
        })
    );
}

#[derive(Clone, Copy, Debug)]
enum Reader {
    Slice,
    Bytes,
    ReadSeek,
}

impl Reader {
    fn read(self, image: &[u8]) -> Result<LocatedSuperblock, FormatError> {
        match self {
            Self::Slice => super::read(image),
            Self::Bytes => super::read(&SourceReader::new(&BytesSource::new(image))),
            Self::ReadSeek => super::read(&SourceReader::new(
                &ReadSeekSource::new(std::io::Cursor::new(image)).unwrap(),
            )),
        }
    }

    fn find_signature(self, image: &[u8]) -> Result<Option<PhysicalAddress>, FormatError> {
        match self {
            Self::Slice => super::find_signature(image),
            Self::Bytes => super::find_signature(&SourceReader::new(&BytesSource::new(image))),
            Self::ReadSeek => super::find_signature(&SourceReader::new(
                &ReadSeekSource::new(std::io::Cursor::new(image)).unwrap(),
            )),
        }
    }
}

fn image_at(signature_at: usize, superblock: &[u8]) -> Vec<u8> {
    let mut image = vec![0; signature_at + 4096];
    image[signature_at..signature_at + superblock.len()].copy_from_slice(superblock);
    image
}

fn superblock_bytes(version_0: bool, base_address: u64) -> Vec<u8> {
    let version = if version_0 {
        SuperblockVersion::Zero
    } else {
        SuperblockVersion::Two
    };
    match version {
        SuperblockVersion::Zero | SuperblockVersion::One => v0::Superblock::new(Widths::EIGHT)
            .base_address(base_address)
            .eof_address(4_096)
            .root_group(0, 48)
            .build(),
        SuperblockVersion::Two | SuperblockVersion::Three => v2::Superblock::new(Widths::EIGHT)
            .version(version.get())
            .base_address(base_address)
            .eof_address(4_096)
            .root_header_address(48)
            .build(),
    }
}
