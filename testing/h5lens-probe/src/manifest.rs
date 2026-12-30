use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use serde::Serialize;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct ProbeOutput {
    schema_version: u32,
    #[serde(flatten)]
    report: ProbeReport,
}

impl ProbeOutput {
    pub(crate) const fn new(report: ProbeReport) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            report,
        }
    }
}

const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ProbeReport {
    Ok {
        summary: ProbeSummary,
        #[serde(skip_serializing_if = "Option::is_none")]
        manifest: Option<Manifest>,
    },
    OpenError(String),
    WalkError(String),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub(crate) struct ProbeSummary {
    pub(crate) groups: usize,
    pub(crate) datasets: usize,
    pub(crate) attributes: usize,
    pub(crate) bytes_read: u64,
    pub(crate) truncated: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub(crate) struct Manifest {
    pub(crate) groups: BTreeSet<String>,
    pub(crate) datasets: BTreeMap<String, DatasetEntry>,
    pub(crate) attributes: BTreeMap<String, BTreeMap<String, AttributeEntry>>,
    pub(crate) truncated: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct DatasetEntry {
    pub(crate) shape: Vec<u64>,
    pub(crate) datatype_class: DatatypeClass,
    pub(crate) element_size: Option<u64>,
    pub(crate) logical_bytes: Option<u64>,
    pub(crate) content: DatasetContent,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum DatasetContent {
    Raw { len: u64, digest: String },
    Skipped { reason: SkipReason },
    VlenStrings { values: Vec<String> },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SkipReason {
    ExceedsReadCap,
    VlenSequence,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct AttributeEntry {
    pub(crate) shape: Vec<u64>,
    pub(crate) datatype_class: DatatypeClass,
    pub(crate) value: AttributeManifestValue,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", content = "values", rename_all = "snake_case")]
pub(crate) enum AttributeManifestValue {
    FloatBits(Vec<u64>),
    Opaque,
    Signed(Vec<i64>),
    Strings(Vec<String>),
    Unsigned(Vec<u64>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DatatypeClass {
    Array,
    Bitfield,
    Complex,
    Compound,
    Enumeration,
    FixedPoint,
    FloatingPoint,
    Opaque,
    Reference,
    String,
    Time,
    Unknown,
    Vlen,
    VlenString,
}

pub(crate) fn canonical_f64_bits(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

pub(crate) fn fnv1a_128_hex(bytes: &[u8]) -> String {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash = (hash ^ u128::from(byte)).wrapping_mul(FNV_PRIME);
    }
    format!("{hash:032x}")
}

const FNV_OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

#[cfg(test)]
mod tests {
    #[test]
    fn canonical_f64_bits_normalizes_nan_and_preserves_signed_zero() {
        assert_eq!(
            super::canonical_f64_bits(f64::from_bits(0x7ff8_0000_0000_0001)),
            f64::NAN.to_bits()
        );
        assert_eq!(
            super::canonical_f64_bits(f64::from_bits(0xfff8_0000_0000_0003)),
            f64::NAN.to_bits()
        );
        assert_eq!(
            super::canonical_f64_bits(f64::from_bits(0x7ff0_0000_0000_0001)),
            f64::NAN.to_bits()
        );
        assert_ne!(
            super::canonical_f64_bits(0.0),
            super::canonical_f64_bits(-0.0)
        );
    }

    #[test]
    fn fnv1a_128_hex_matches_standard_vectors() {
        assert_eq!(
            super::fnv1a_128_hex(b""),
            "6c62272e07bb014262b821756295c58d"
        );
        assert_eq!(
            super::fnv1a_128_hex(b"a"),
            "d228cb696f1a8caf78912b704e4a8964"
        );
        assert_eq!(
            super::fnv1a_128_hex(b"foobar"),
            "343e1662793c64bf6f0d3597ba446f18"
        );
    }
}
