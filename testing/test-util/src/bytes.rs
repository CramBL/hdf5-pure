use core::fmt::Debug;
use core::ops::{Deref, DerefMut};

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Aligned<const N: usize>([u8; N]);

impl<const N: usize> Aligned<N> {
    pub const fn new(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    pub const fn filled(byte: u8) -> Self {
        Self([byte; N])
    }

    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }

    pub const fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl<const N: usize> Deref for Aligned<N> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl<const N: usize> DerefMut for Aligned<N> {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl<const N: usize> AsRef<[u8]> for Aligned<N> {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl<const N: usize> AsMut<[u8]> for Aligned<N> {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

#[track_caller]
pub fn u8_at(bytes: &[u8], at: usize) -> u8 {
    u8::from_le_bytes(field(bytes, at))
}

#[track_caller]
pub fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(field(bytes, at))
}

#[track_caller]
pub fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(field(bytes, at))
}

#[track_caller]
pub fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(field(bytes, at))
}

/// The little-endian unsigned integer `width` bytes wide at `at`, for the
/// offset and length fields whose width a file's superblock chooses.
#[track_caller]
pub fn uint_at(bytes: &[u8], at: usize, width: usize) -> u64 {
    assert_width(width);
    slice_at(bytes, at, width)
        .iter()
        .rev()
        .fold(0, |value, &byte| (value << 8) | u64::from(byte))
}

/// Returns the `len` bytes of `bytes` that start at `at`.
///
/// # Panics
///
/// Panics if the field ends past the end of `bytes`.
#[track_caller]
pub fn slice_at(bytes: &[u8], at: usize, len: usize) -> &[u8] {
    let available = bytes.len();
    bytes
        .get(at..)
        .and_then(|rest| rest.get(..len))
        .unwrap_or_else(|| {
            panic!("a {len}-byte field at offset {at} runs past the end of {available} bytes")
        })
}

#[track_caller]
pub fn set_u8_at(bytes: &mut [u8], at: usize, value: u8) {
    set_slice_at(bytes, at, &value.to_le_bytes());
}

#[track_caller]
pub fn set_u16_at(bytes: &mut [u8], at: usize, value: u16) {
    set_slice_at(bytes, at, &value.to_le_bytes());
}

/// Overwrites the little-endian unsigned integer `width` bytes wide at `at`.
#[track_caller]
pub fn set_uint_at(bytes: &mut [u8], at: usize, width: usize, value: u64) {
    set_slice_at(bytes, at, &uint_field(value, width)[..width]);
}

/// Overwrites the bytes of `bytes` that start at `at` with `values`.
///
/// # Panics
///
/// Panics if the field ends past the end of `bytes`.
#[track_caller]
pub fn set_slice_at(bytes: &mut [u8], at: usize, values: &[u8]) {
    let available = bytes.len();
    bytes
        .get_mut(at..)
        .and_then(|rest| rest.get_mut(..values.len()))
        .unwrap_or_else(|| {
            panic!(
                "a {}-byte field at offset {at} runs past the end of {available} bytes",
                values.len()
            )
        })
        .copy_from_slice(values);
}

/// Parses `digits` as hexadecimal, two digits per byte.
pub(crate) fn decode_hex(digits: &str) -> Vec<u8> {
    let (pairs, []) = digits.as_bytes().as_chunks::<2>() else {
        panic!("an odd number of hexadecimal digits: {digits:?}");
    };
    pairs
        .iter()
        .map(|pair| u8::from_str_radix(str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

/// Appends `value` as a little-endian unsigned integer `width` bytes wide.
#[track_caller]
pub fn push_uint(bytes: &mut Vec<u8>, value: u64, width: usize) {
    bytes.extend_from_slice(&uint_field(value, width)[..width]);
}

/// Appends a `width`-byte address field, left undefined where there is no
/// address.
#[track_caller]
pub fn push_address(bytes: &mut Vec<u8>, address: Option<u64>, width: usize) {
    match address {
        Some(address) => push_uint(bytes, address, width),
        None => push_undefined_address(bytes, width),
    }
}

/// Appends a `width`-byte address field left undefined.
#[track_caller]
pub fn push_undefined_address(bytes: &mut Vec<u8>, width: usize) {
    assert_width(width);
    bytes.extend_from_slice(&[UNDEFINED_ADDRESS_BYTE; 8][..width]);
}

/// The offset of the first occurrence of `signature`, which is a structure's
/// four-byte signature or the file's own eight-byte one.
pub fn find_signature<const N: usize>(bytes: &[u8], signature: &[u8; N]) -> Option<usize> {
    bytes.windows(N).position(|w| w == signature)
}

pub fn signature_offsets<const N: usize>(bytes: &[u8], signature: &[u8; N]) -> Vec<usize> {
    bytes
        .windows(N)
        .enumerate()
        .filter(|&(_, w)| w == signature)
        .map(|(at, _)| at)
        .collect()
}

/// Returns the offset of the only occurrence of `signature`.
///
/// # Panics
///
/// Panics unless `signature` occurs exactly once in `bytes`.
#[track_caller]
pub fn sole_signature<const N: usize>(bytes: &[u8], signature: &[u8; N]) -> usize {
    let offsets = signature_offsets(bytes, signature);
    let &[sole] = &offsets[..] else {
        panic!(
            "expected one {} in the file, found {}",
            String::from_utf8_lossy(signature),
            offsets.len()
        );
    };
    sole
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished assertion helper is called only by workspace tests"
)]
#[track_caller]
pub fn assert_truncated_prefixes<'a, T, E>(
    valid: &'a [u8],
    parse: impl FnMut(&'a [u8]) -> Result<T, E>,
    assert_error: impl FnMut(usize, E),
) where
    T: Debug,
{
    assert!(!valid.is_empty(), "valid input must not be empty");
    assert_truncated_prefixes_in(valid, 0..valid.len(), parse, assert_error);
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished assertion helper is called only by workspace tests"
)]
#[track_caller]
pub fn assert_truncated_prefixes_in<'a, T, E>(
    valid: &'a [u8],
    lengths: impl IntoIterator<Item = usize>,
    mut parse: impl FnMut(&'a [u8]) -> Result<T, E>,
    mut assert_error: impl FnMut(usize, E),
) where
    T: Debug,
{
    let mut checked = 0usize;
    for len in lengths {
        assert!(
            len < valid.len(),
            "prefix length {len} must be less than valid length {}",
            valid.len()
        );
        match parse(&valid[..len]) {
            Ok(value) => panic!(
                "expected truncation failure at prefix length {len} of {}, got Ok({value:?})",
                valid.len()
            ),
            Err(error) => assert_error(len, error),
        }
        checked += 1;
    }
    assert!(checked > 0, "prefix length iterator must not be empty");
}

#[track_caller]
fn field<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    // `slice_at` returns `N` bytes or panics before this.
    slice_at(bytes, at, N)
        .try_into()
        .expect("a slice of the requested length")
}

// The whole eight bytes, of which a caller takes the low `width` as the field.
#[track_caller]
fn uint_field(value: u64, width: usize) -> [u8; 8] {
    assert_width(width);
    assert!(
        width == 8 || value >> (width * 8) == 0,
        "{value:#x} does not fit a {width}-byte field"
    );
    value.to_le_bytes()
}

#[track_caller]
fn assert_width(width: usize) {
    assert!(
        (1..=8).contains(&width),
        "a format field is one to eight bytes wide, not {width}"
    );
}

// Every bit of an address field is set when the address is undefined: section
// `subsec_fmt4_boot_super`, version 4.0.
const UNDEFINED_ADDRESS_BYTE: u8 = 0xFF;

#[cfg(test)]
mod tests {
    use crate::bytes;

    const FIELDS: [u8; 15] = [
        0xAB, 0x34, 0x12, 0x78, 0x56, 0x34, 0x12, 0xF0, 0xDE, 0xBC, 0x9A, 0x78, 0x56, 0x34, 0x12,
    ];

    #[test]
    fn reads_and_writes_a_field_of_each_width() {
        assert_eq!(bytes::u8_at(&FIELDS, 0), 0xAB);
        assert_eq!(bytes::u16_at(&FIELDS, 1), 0x1234);
        assert_eq!(bytes::u32_at(&FIELDS, 3), 0x1234_5678);
        assert_eq!(bytes::u64_at(&FIELDS, 7), 0x1234_5678_9ABC_DEF0);
        assert_eq!(bytes::slice_at(&FIELDS, 1, 2), &FIELDS[1..3]);

        let mut written = [0u8; 15];
        bytes::set_u8_at(&mut written, 0, 0xAB);
        bytes::set_slice_at(&mut written, 1, &FIELDS[1..]);
        assert_eq!(written, FIELDS);
    }

    #[test]
    fn reads_and_writes_a_field_of_a_chosen_width() {
        let mut written = Vec::new();
        bytes::push_uint(&mut written, 0x1234, 2);
        bytes::push_uint(&mut written, 0x1234_5678, 4);
        bytes::push_undefined_address(&mut written, 2);
        assert_eq!(written, [0x34, 0x12, 0x78, 0x56, 0x34, 0x12, 0xFF, 0xFF]);
        assert_eq!(bytes::uint_at(&written, 2, 4), 0x1234_5678);

        bytes::set_uint_at(&mut written, 2, 3, 0xAB_CDEF);
        bytes::set_u16_at(&mut written, 0, 0x5678);
        assert_eq!(written, [0x78, 0x56, 0xEF, 0xCD, 0xAB, 0x12, 0xFF, 0xFF]);
    }

    #[test]
    #[should_panic(expected = "runs past the end of 15 bytes")]
    fn refuses_a_field_that_does_not_fit() {
        bytes::u32_at(&FIELDS, 12);
    }

    #[test]
    #[should_panic(expected = "0x1234 does not fit a 1-byte field")]
    fn refuses_a_value_too_wide_for_its_field() {
        bytes::push_uint(&mut Vec::new(), 0x1234, 1);
    }

    #[test]
    fn finds_every_occurrence_of_a_signature() {
        let file = b"__EAHD__EAHD";
        assert_eq!(bytes::find_signature(file, b"EAHD"), Some(2));
        assert_eq!(bytes::signature_offsets(file, b"EAHD"), vec![2, 8]);
        assert_eq!(bytes::find_signature(file, b"FRHP"), None);
        assert_eq!(bytes::sole_signature(b"__EAHD", b"EAHD"), 2);
    }

    #[test]
    #[should_panic(expected = "expected one EAHD in the file, found 2")]
    fn refuses_a_signature_that_is_not_sole() {
        bytes::sole_signature(b"EAHDEAHD", b"EAHD");
    }

    #[test]
    fn aligned_buffer_is_eight_byte_aligned_and_sliceable() {
        let mut buffer = bytes::Aligned::<16>::filled(0xA5);
        assert_eq!(buffer.as_ptr().addr() % 8, 0);
        assert_eq!(buffer[1..].as_ptr().addr() % 8, 1);
        assert_eq!(buffer.as_slice(), &[0xA5; 16]);

        buffer[1..5].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(buffer[0], 0xA5);
        assert_eq!(&buffer[1..5], &[1, 2, 3, 4]);
        assert_eq!(&buffer[5..], &[0xA5; 11]);

        let constructed = bytes::Aligned::new([7u8; 8]);
        assert_eq!(constructed.as_ptr().addr() % 8, 0);
        assert_eq!(constructed.as_ref(), &[7u8; 8]);
    }

    #[test]
    fn assert_truncated_prefixes_checks_every_prefix_length() {
        let valid = [1u8, 2, 3, 4];
        let mut observed = Vec::new();
        bytes::assert_truncated_prefixes(
            &valid,
            |prefix| {
                if prefix.len() == valid.len() {
                    Ok(prefix.len())
                } else {
                    Err(prefix.len())
                }
            },
            |len, err| {
                assert_eq!(err, len);
                observed.push(len);
            },
        );
        assert_eq!(observed, vec![0, 1, 2, 3]);
    }

    #[test]
    fn assert_truncated_prefixes_in_checks_selected_lengths() {
        let valid = [1u8, 2, 3, 4, 5];
        let mut observed = Vec::new();
        bytes::assert_truncated_prefixes_in(
            &valid,
            2..5,
            |prefix| Err::<(), usize>(prefix.len()),
            |len, err| {
                assert_eq!(err, len);
                observed.push(len);
            },
        );
        assert_eq!(observed, vec![2, 3, 4]);
    }

    #[test]
    #[should_panic(expected = "expected truncation failure at prefix length 2 of 4, got Ok(2)")]
    fn assert_truncated_prefixes_panics_when_parser_accepts_a_prefix() {
        let valid = [1u8, 2, 3, 4];
        bytes::assert_truncated_prefixes(
            &valid,
            |prefix| {
                if prefix.len() == 2 {
                    Ok(2usize)
                } else {
                    Err(prefix.len())
                }
            },
            |_, _| {},
        );
    }

    #[test]
    #[should_panic(expected = "valid input must not be empty")]
    fn assert_truncated_prefixes_rejects_empty_input() {
        bytes::assert_truncated_prefixes(&[], |_| Err::<(), ()>(()), |_, ()| {});
    }

    #[test]
    #[should_panic(expected = "prefix length 4 must be less than valid length 4")]
    fn assert_truncated_prefixes_in_rejects_full_length() {
        bytes::assert_truncated_prefixes_in(&[1, 2, 3, 4], [4], |_| Err::<(), ()>(()), |_, ()| {});
    }

    #[test]
    #[should_panic(expected = "prefix length iterator must not be empty")]
    fn assert_truncated_prefixes_in_rejects_empty_lengths() {
        bytes::assert_truncated_prefixes_in(&[1, 2, 3, 4], [], |_| Err::<(), ()>(()), |_, ()| {});
    }
}
