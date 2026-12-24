//! On-disk MCOS layout helpers for MATLAB `string` objects.
//!
//! MATLAB stores `string` objects through three linked structures:
//!
//! - a `uint32` metadata array on the variable dataset with `MATLAB_class = "string"` and
//!   `MATLAB_object_decode = 3`
//! - a `uint64` `saveobj` payload under `#refs#` storing the version, dimensions, per-string
//!   UTF-16 lengths, and packed UTF-16 code units
//! - a `FileWrapper__` metadata blob referenced from `#subsystem#/MCOS`

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::MatError;

/// Leading magic word in a MATLAB `string` object metadata header.
pub(crate) const MCOS_MAGIC_NUMBER: u32 = 0xDD00_0000;
/// Format version stored in the first word of a `FileWrapper__` blob.
pub(crate) const FILEWRAPPER_VERSION: u32 = 4;
/// Format version stored in the first word of a `string` `saveobj` payload.
pub(crate) const MATLAB_STRING_SAVEOBJ_VERSION: u64 = 1;
/// Value of the `MATLAB_object_decode` attribute on opaque-class datasets.
pub(crate) const MATLAB_OBJECT_DECODE_OPAQUE: i32 = 3;
/// Value of `MATLAB_class` on a MATLAB `string` dataset.
pub(crate) const MATLAB_CLASS_STRING: &str = "string";
/// Value of `MATLAB_class` on the `#subsystem#/MCOS` dataset.
pub(crate) const MATLAB_CLASS_FILEWRAPPER: &str = "FileWrapper__";

/// Builds the 6-element `uint32` metadata header for a scalar MATLAB `string` dataset.
pub(crate) fn create_string_object_metadata(object_id: u32) -> [u32; 6] {
    [MCOS_MAGIC_NUMBER, 2, 1, 1, object_id, 1]
}

/// Encodes `values` and `matlab_dims` into a `uint64` `saveobj` payload.
///
/// Writes `[version, rank, dims..., lengths..., utf16_words...]`, packing four UTF-16 code units
/// per little-endian `u64` word and zero-padding the final word.
///
/// # Errors
///
/// Returns [`MatError::Custom`] if the product of `matlab_dims` overflows `usize` or does not
/// equal `values.len()`.
pub(crate) fn encode_string_saveobj_payload(
    values: &[String],
    matlab_dims: &[usize],
) -> Result<Vec<u64>, MatError> {
    let expected = product(matlab_dims).ok_or_else(|| {
        MatError::Custom(String::from(
            "string saveobj dimensions overflow the address space",
        ))
    })?;
    if expected != values.len() {
        return Err(MatError::Custom(format!(
            "string payload length {} does not match product of dimensions {expected}",
            values.len(),
        )));
    }

    let max_utf16_units: usize = values.iter().map(String::len).sum();
    let header_count = 2 + matlab_dims.len() + values.len();

    let mut payload = Vec::with_capacity(header_count + max_utf16_units.div_ceil(4));
    payload.push(MATLAB_STRING_SAVEOBJ_VERSION);
    payload.push(matlab_dims.len() as u64);
    payload.extend(matlab_dims.iter().map(|&dim| dim as u64));

    let mut units: Vec<u16> = Vec::with_capacity(max_utf16_units);
    for value in values {
        let before = units.len();
        units.extend(value.encode_utf16());
        payload.push((units.len() - before) as u64);
    }
    units.resize(units.len().next_multiple_of(4), 0);

    for chunk in units.as_chunks::<4>().0 {
        let word = u64::from(chunk[0])
            | (u64::from(chunk[1]) << 16)
            | (u64::from(chunk[2]) << 32)
            | (u64::from(chunk[3]) << 48);
        payload.push(word);
    }
    Ok(payload)
}

/// Encodes the `FileWrapper__` metadata blob for `object_count` MATLAB `string` objects.
pub(crate) fn build_string_filewrapper_metadata(object_count: usize) -> Vec<u8> {
    let mut names_bytes = b"any\0string\0".to_vec();
    while !names_bytes.len().is_multiple_of(8) {
        names_bytes.push(0);
    }

    let mut region_offsets = [0u32; 8];
    let mut regions = Vec::new();

    let version = u32_bytes(&[FILEWRAPPER_VERSION]);
    let num_names = u32_bytes(&[2]);
    let class_id_metadata = u32_bytes(&[0, 0, 0, 0, 0, 2, 0, 0]);

    let mut saveobj_metadata = Vec::with_capacity(2 + object_count * 4);
    saveobj_metadata.extend_from_slice(&[0, 0]);
    for idx in 0..object_count {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "object index is written into a 4-byte on-disk saveobj field and MAT files hold fewer than u32::MAX objects"
        )]
        saveobj_metadata.extend_from_slice(&[1, 1, 1, idx as u32]);
    }
    let saveobj_metadata = u32_bytes(&saveobj_metadata);

    let mut object_id_metadata = Vec::with_capacity(6 + object_count * 6);
    object_id_metadata.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "object count bounds a 4-byte on-disk object-id field and MAT files hold fewer than u32::MAX objects"
    )]
    for id in 1..=object_count as u32 {
        object_id_metadata.extend_from_slice(&[1, 0, 0, id, 0, id]);
    }
    let object_id_metadata = u32_bytes(&object_id_metadata);

    let nobj_metadata = u32_bytes(&[0, 0]);

    let mut dynprop_metadata = Vec::with_capacity(2 + object_count * 2);
    dynprop_metadata.extend_from_slice(&[0, 0]);
    for _ in 0..object_count {
        dynprop_metadata.extend_from_slice(&[0, 0]);
    }
    let dynprop_metadata = u32_bytes(&dynprop_metadata);

    let region6 = Vec::new();
    let region7 = vec![0u8; 8];

    #[expect(
        clippy::cast_possible_truncation,
        reason = "region lengths are accumulated into 4-byte on-disk filewrapper offsets and metadata regions are smaller than u32::MAX"
    )]
    {
        let mut offset = FILEWRAPPER_HEADER_LEN + names_bytes.len() as u32;
        region_offsets[0] = offset;
        offset += class_id_metadata.len() as u32;
        region_offsets[1] = offset;
        offset += saveobj_metadata.len() as u32;
        region_offsets[2] = offset;
        offset += object_id_metadata.len() as u32;
        region_offsets[3] = offset;
        offset += nobj_metadata.len() as u32;
        region_offsets[4] = offset;
        offset += dynprop_metadata.len() as u32;
        region_offsets[5] = offset;
        offset += region6.len() as u32;
        region_offsets[6] = offset;
        offset += region7.len() as u32;
        region_offsets[7] = offset;
    }

    regions.extend_from_slice(&version);
    regions.extend_from_slice(&num_names);
    regions.extend_from_slice(&u32_bytes(&region_offsets));
    regions.extend_from_slice(&names_bytes);
    regions.extend_from_slice(&class_id_metadata);
    regions.extend_from_slice(&saveobj_metadata);
    regions.extend_from_slice(&object_id_metadata);
    regions.extend_from_slice(&nobj_metadata);
    regions.extend_from_slice(&dynprop_metadata);
    regions.extend_from_slice(&region6);
    regions.extend_from_slice(&region7);
    regions
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn product(extents: &[usize]) -> Option<usize> {
    extents
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
}

/// Byte length of the fixed `FileWrapper__` header (version, name count, and 8 region offsets).
const FILEWRAPPER_HEADER_LEN: u32 = 40;

#[cfg(test)]
mod tests {
    use alloc::string::String;

    use super::*;

    #[test]
    fn metadata_constants_and_header_match_mcos_layout() {
        assert_eq!(MATLAB_OBJECT_DECODE_OPAQUE, 3);
        assert_eq!(MATLAB_CLASS_STRING, "string");
        assert_eq!(MATLAB_CLASS_FILEWRAPPER, "FileWrapper__");
        assert_eq!(
            create_string_object_metadata(7),
            [MCOS_MAGIC_NUMBER, 2, 1, 1, 7, 1]
        );
    }

    #[test]
    fn saveobj_encodes_header_and_utf16_words() {
        let payload = encode_string_saveobj_payload(&[String::from("hello")], &[1, 1]).unwrap();
        assert_eq!(&payload[..5], &[MATLAB_STRING_SAVEOBJ_VERSION, 2, 1, 1, 5]);
        assert_eq!(payload.len(), 7);
        assert_eq!(
            payload[5],
            u64::from(b'h')
                | (u64::from(b'e') << 16)
                | (u64::from(b'l') << 32)
                | (u64::from(b'l') << 48)
        );
        assert_eq!(payload[6], u64::from(b'o'));
    }

    #[test]
    fn saveobj_rejects_mismatched_dimension_product() {
        let err = encode_string_saveobj_payload(&[String::from("a"), String::from("b")], &[3, 1])
            .unwrap_err();
        let MatError::Custom(message) = err else {
            panic!("expected Custom, got {err:?}");
        };
        assert_eq!(
            message,
            "string payload length 2 does not match product of dimensions 3"
        );
    }

    #[test]
    fn filewrapper_metadata_records_version_and_final_offset() {
        let bytes = build_string_filewrapper_metadata(2);
        assert_eq!(
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            FILEWRAPPER_VERSION
        );
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        let final_offset = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
        assert_eq!(final_offset, bytes.len());
    }
}
