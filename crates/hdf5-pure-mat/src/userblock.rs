//! MATLAB v7.3 512-byte userblock header writing and verification.
//!
//! A MAT v7.3 file begins with a 512-byte HDF5 userblock ahead of the superblock:
//!
//! - bytes `0..124`: space-padded ASCII description text starting with `"MATLAB"`
//! - bytes `124..126`: format version `0x0200`, encoded in the byte order of bytes `126..128`
//! - bytes `126..128`: endian indicator (`"IM"` for little-endian or `"MI"` for big-endian)
//! - bytes `128..512`: zero padding before the HDF5 superblock at offset 512

use crate::error::MatError;

/// Byte length of a MAT v7.3 userblock (512 bytes).
pub const USERBLOCK_SIZE: u64 = USERBLOCK_LEN as u64;
/// Default ASCII description written into bytes `0..124` of a MAT v7.3 userblock.
pub const DEFAULT_DESCRIPTION: &str = "MATLAB 7.3 MAT-file, Platform: hdf5-pure (Rust)";

/// Writes a little-endian MAT v7.3 userblock header into the first 128 bytes of `file_bytes`.
///
/// Writes `description` into bytes `0..124`, replacing NUL and non-ASCII bytes with `b'?'`,
/// truncating past 124 bytes, and padding shorter descriptions with ASCII spaces. Writes version
/// `0x0200` and `"IM"` into bytes `124..128`, leaving bytes `128..` unchanged.
///
/// # Panics
///
/// Panics if `file_bytes.len()` is less than [`USERBLOCK_SIZE`] (512 bytes).
pub fn write_header(file_bytes: &mut [u8], description: &str) {
    assert!(
        file_bytes.len() >= USERBLOCK_LEN,
        "userblock requires at least {USERBLOCK_LEN} bytes, got {}",
        file_bytes.len()
    );

    file_bytes[..DESCRIPTION_LEN].fill(b' ');
    let bytes = description.as_bytes();
    let count = bytes.len().min(DESCRIPTION_LEN);
    for (dst, &src) in file_bytes[..count].iter_mut().zip(&bytes[..count]) {
        *dst = if src.is_ascii() && src != 0 {
            src
        } else {
            b'?'
        };
    }

    file_bytes[VERSION_OFFSET..ENDIAN_OFFSET].copy_from_slice(&VERSION_V73.to_le_bytes());
    file_bytes[ENDIAN_OFFSET..HEADER_LEN].copy_from_slice(&ENDIAN_LITTLE);
}

/// Builds a zero-padded 512-byte MAT v7.3 userblock containing `description`.
///
/// # Examples
///
/// ```
/// use hdf5_pure_mat::userblock::{DEFAULT_DESCRIPTION, header_block, verify_header};
///
/// let block = header_block(DEFAULT_DESCRIPTION);
/// verify_header(&block)?;
/// # Ok::<(), hdf5_pure_mat::MatError>(())
/// ```
pub fn header_block(description: &str) -> [u8; USERBLOCK_LEN] {
    let mut block = [0u8; USERBLOCK_LEN];
    write_header(&mut block, description);
    block
}

/// Verifies that `file_bytes` starts with a valid MAT v7.3 userblock header.
///
/// Checks that `file_bytes` is at least [`USERBLOCK_SIZE`] bytes long, starts with an ASCII
/// case-insensitive `"MATLAB"` prefix, stores `"IM"` or `"MI"` at bytes `126..128`, and stores
/// version `0x0200` at bytes `124..126` in that byte order.
///
/// # Errors
///
/// Returns [`MatError::InvalidUserblock`] if `file_bytes` is too short or any header field is
/// invalid.
pub fn verify_header(file_bytes: &[u8]) -> Result<(), MatError> {
    if file_bytes.len() < USERBLOCK_LEN {
        return Err(MatError::InvalidUserblock(
            "file too short for MAT v7.3 userblock",
        ));
    }

    let Some(signature) = file_bytes.get(..SIGNATURE_PREFIX.len()) else {
        return Err(MatError::InvalidUserblock(
            "file too short for MAT v7.3 userblock",
        ));
    };
    if !signature.eq_ignore_ascii_case(SIGNATURE_PREFIX) {
        return Err(MatError::InvalidUserblock(
            "missing \"MATLAB\" signature at byte 0",
        ));
    }

    let version_bytes: [u8; 2] = file_bytes
        .get(VERSION_OFFSET..ENDIAN_OFFSET)
        .and_then(|slice| slice.try_into().ok())
        .ok_or(MatError::InvalidUserblock(
            "file too short for MAT v7.3 userblock",
        ))?;
    let endian_bytes: [u8; 2] = file_bytes
        .get(ENDIAN_OFFSET..HEADER_LEN)
        .and_then(|slice| slice.try_into().ok())
        .ok_or(MatError::InvalidUserblock(
            "file too short for MAT v7.3 userblock",
        ))?;

    let version = match endian_bytes {
        ENDIAN_LITTLE => u16::from_le_bytes(version_bytes),
        ENDIAN_BIG => u16::from_be_bytes(version_bytes),
        _ => {
            return Err(MatError::InvalidUserblock(
                "invalid endian indicator at bytes 126 and 127; expected \"IM\" or \"MI\"",
            ));
        }
    };

    if version != VERSION_V73 {
        return Err(MatError::InvalidUserblock(
            "unsupported MAT version at bytes 124 and 125; expected 0x0200 (v7.3)",
        ));
    }

    Ok(())
}

const USERBLOCK_LEN: usize = 512;
const DESCRIPTION_LEN: usize = 124;
const HEADER_LEN: usize = 128;
const SIGNATURE_PREFIX: &[u8; 6] = b"MATLAB";
const VERSION_OFFSET: usize = 124;
const ENDIAN_OFFSET: usize = 126;
const VERSION_V73: u16 = 0x0200;
const ENDIAN_LITTLE: [u8; 2] = *b"IM";
const ENDIAN_BIG: [u8; 2] = *b"MI";

#[cfg(test)]
mod tests {
    use alloc::format;

    use rstest::rstest;

    use super::*;

    #[test]
    fn default_header_passes_verification() {
        let mut buf = [0u8; 1024];
        write_header(&mut buf, DEFAULT_DESCRIPTION);
        verify_header(&buf).unwrap();

        assert_eq!(&buf[..6], b"MATLAB");
        assert_eq!(&buf[124..128], &[0x00, 0x02, b'I', b'M']);
        assert_eq!(buf[200], 0);
    }

    #[test]
    fn header_block_produces_valid_512_byte_userblock() {
        let block = header_block(DEFAULT_DESCRIPTION);
        assert_eq!(block.len() as u64, USERBLOCK_SIZE);
        verify_header(&block).unwrap();
    }

    #[test]
    fn big_endian_v73_header_passes_verification() {
        let mut block = header_block(DEFAULT_DESCRIPTION);
        block[VERSION_OFFSET..ENDIAN_OFFSET].copy_from_slice(&VERSION_V73.to_be_bytes());
        block[ENDIAN_OFFSET..HEADER_LEN].copy_from_slice(&ENDIAN_BIG);
        verify_header(&block).unwrap();
    }

    #[test]
    fn truncated_description_fills_first_124_bytes() {
        let mut buf = [0u8; 512];
        let long = format!("MATLAB 7.3 MAT-file, {}", "x".repeat(500));
        write_header(&mut buf, &long);
        verify_header(&buf).unwrap();
        assert_eq!(&buf[..6], b"MATLAB");
        assert_eq!(buf[123], b'x');
        assert_eq!(&buf[124..128], &[0x00, 0x02, b'I', b'M']);
    }

    #[rstest]
    #[case::empty(0)]
    #[case::header_only(128)]
    #[case::one_byte_short(511)]
    fn verify_header_rejects_truncated_buffer(#[case] len: usize) {
        let buf = header_block(DEFAULT_DESCRIPTION);
        let err = verify_header(&buf[..len]).unwrap_err();
        let MatError::InvalidUserblock(reason) = err else {
            panic!("expected InvalidUserblock, got {err:?}");
        };
        assert_eq!(reason, "file too short for MAT v7.3 userblock");
    }

    #[test]
    fn verify_header_rejects_wrong_signature() {
        let mut buf = header_block(DEFAULT_DESCRIPTION);
        buf[..6].copy_from_slice(b"HDF5  ");
        let err = verify_header(&buf).unwrap_err();
        let MatError::InvalidUserblock(reason) = err else {
            panic!("expected InvalidUserblock, got {err:?}");
        };
        assert_eq!(reason, "missing \"MATLAB\" signature at byte 0");
    }

    #[rstest]
    #[case::v5_little_endian([0x00, 0x01], *b"IM")]
    #[case::v5_big_endian([0x01, 0x00], *b"MI")]
    #[case::zero_version([0x00, 0x00], *b"IM")]
    #[case::swapped_version_for_big_endian([0x00, 0x02], *b"MI")]
    fn verify_header_rejects_non_v73_version_bytes(
        #[case] version: [u8; 2],
        #[case] endian: [u8; 2],
    ) {
        let mut buf = header_block(DEFAULT_DESCRIPTION);
        buf[VERSION_OFFSET..ENDIAN_OFFSET].copy_from_slice(&version);
        buf[ENDIAN_OFFSET..HEADER_LEN].copy_from_slice(&endian);
        let err = verify_header(&buf).unwrap_err();
        let MatError::InvalidUserblock(reason) = err else {
            panic!("expected InvalidUserblock, got {err:?}");
        };
        assert_eq!(
            reason,
            "unsupported MAT version at bytes 124 and 125; expected 0x0200 (v7.3)"
        );
    }

    #[rstest]
    #[case::zero_endian([0x00, 0x00])]
    #[case::ascii_mismatch(*b"XY")]
    #[case::lowercase_im(*b"im")]
    fn verify_header_rejects_invalid_endian_indicator(#[case] endian: [u8; 2]) {
        let mut buf = header_block(DEFAULT_DESCRIPTION);
        buf[ENDIAN_OFFSET..HEADER_LEN].copy_from_slice(&endian);
        let err = verify_header(&buf).unwrap_err();
        let MatError::InvalidUserblock(reason) = err else {
            panic!("expected InvalidUserblock, got {err:?}");
        };
        assert_eq!(
            reason,
            "invalid endian indicator at bytes 126 and 127; expected \"IM\" or \"MI\""
        );
    }
}
