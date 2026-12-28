use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use hdf5_pure_core::AttrValue;
use proptest::bool as prop_bool;
use proptest::collection;
use proptest::prelude::BoxedStrategy;
use proptest::prelude::Strategy as _;
use proptest::prop_oneof;
use proptest::sample;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AttrTarget {
    Path(String),
    Root,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DatasetLayout {
    Chunked {
        chunk_len: u64,
        deflate_level: Option<u8>,
        shuffle: bool,
        unlimited: bool,
    },
    Contiguous,
}

impl DatasetLayout {
    pub const fn is_unlimited_chunked(self) -> bool {
        matches!(
            self,
            Self::Chunked {
                unlimited: true,
                ..
            }
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DatasetValues {
    F64(Vec<f64>),
    FixedAscii {
        width: NonZeroUsize,
        values: Vec<String>,
    },
    I32(Vec<i32>),
    VarLenStrings(Vec<String>),
}

impl DatasetValues {
    pub fn len(&self) -> usize {
        match self {
            Self::F64(values) => values.len(),
            Self::FixedAscii { values, .. } | Self::VarLenStrings(values) => values.len(),
            Self::I32(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub const fn is_fixed_size(&self) -> bool {
        !matches!(self, Self::VarLenStrings(_))
    }

    #[must_use]
    pub fn synthesize_overwrite(&self, payload: OverwritePayload) -> Self {
        let len = self.len();
        match self {
            Self::I32(_) => Self::I32(synthesize_i32(len, payload.seed, payload.compressible)),
            Self::F64(_) => Self::F64(synthesize_f64(len, payload.seed, payload.compressible)),
            Self::FixedAscii { width, .. } => Self::FixedAscii {
                width: *width,
                values: synthesize_fixed_ascii(len, *width, payload.seed, payload.string_len_class),
            },
            Self::VarLenStrings(_) => Self::VarLenStrings(synthesize_vlen_strings(
                len,
                payload.seed,
                payload.string_len_class,
            )),
        }
    }

    pub fn synthesize_append(&self, payload: AppendPayload) -> Option<Self> {
        let count = usize::from(payload.count);
        match self {
            Self::I32(_) => Some(Self::I32(synthesize_i32(
                count,
                payload.seed,
                payload.compressible,
            ))),
            Self::F64(_) => Some(Self::F64(synthesize_f64(
                count,
                payload.seed,
                payload.compressible,
            ))),
            Self::FixedAscii { width, .. } => Some(Self::FixedAscii {
                width: *width,
                values: synthesize_fixed_ascii(count, *width, payload.seed, 1),
            }),
            Self::VarLenStrings(_) => None,
        }
    }

    pub fn extend_from(&mut self, tail: &Self) -> bool {
        match (self, tail) {
            (Self::I32(lhs), Self::I32(rhs)) => {
                lhs.extend_from_slice(rhs);
                true
            }
            (Self::F64(lhs), Self::F64(rhs)) => {
                lhs.extend_from_slice(rhs);
                true
            }
            (
                Self::FixedAscii {
                    width: lhs_width,
                    values: lhs,
                },
                Self::FixedAscii {
                    width: rhs_width,
                    values: rhs,
                },
            ) if lhs_width == rhs_width => {
                lhs.extend(rhs.iter().cloned());
                true
            }
            _ => false,
        }
    }

    pub fn encode_fixed_ascii_raw(width: NonZeroUsize, values: &[String]) -> Vec<u8> {
        let stride = width.get();
        let mut raw = vec![0_u8; values.len() * stride];
        for (index, value) in values.iter().enumerate() {
            let bytes = value.as_bytes();
            let offset = index * stride;
            raw[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        raw
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ModelAttrValue {
    F64(f64),
    I32(i32),
    I32Array(Vec<i32>),
    String(String),
    VarLenString(String),
}

impl ModelAttrValue {
    pub fn to_attr_value(&self) -> AttrValue {
        match self {
            Self::F64(value) => AttrValue::F64(*value),
            Self::I32(value) => AttrValue::I32(*value),
            Self::I32Array(values) => AttrValue::I32Array(values.clone()),
            Self::String(value) => AttrValue::String(value.clone()),
            Self::VarLenString(value) => AttrValue::VarLenString(value.clone()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OverwritePayload {
    pub compressible: bool,
    pub seed: u32,
    pub string_len_class: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AppendPayload {
    pub compressible: bool,
    pub count: u8,
    pub seed: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EditOp {
    AppendImmediate {
        path: String,
        payload: AppendPayload,
    },
    AppendStaged {
        path: String,
        payload: AppendPayload,
    },
    CloseAndReopen,
    Commit,
    Copy {
        dst: String,
        src: String,
    },
    CreateDataset {
        attrs: Vec<(String, ModelAttrValue)>,
        layout: DatasetLayout,
        path: String,
        values: DatasetValues,
    },
    CreateGroup {
        path: String,
    },
    Delete {
        path: String,
    },
    DeleteAttr {
        name: String,
        target: AttrTarget,
    },
    DeleteAttrBatch {
        count: u8,
        target: AttrTarget,
    },
    DiscardStaged,
    Overwrite {
        path: String,
        payload: OverwritePayload,
    },
    Repack,
    SetAttr {
        name: String,
        target: AttrTarget,
        value: ModelAttrValue,
    },
    SetAttrBatch {
        count: u8,
        target: AttrTarget,
    },
    Sync,
}

pub fn edit_sequence_strategy(
    allow_deflate: bool,
    len_range: core::ops::RangeInclusive<usize>,
) -> BoxedStrategy<Vec<EditOp>> {
    collection::vec(edit_op_strategy(allow_deflate), len_range).boxed()
}

pub fn edit_op_strategy(allow_deflate: bool) -> BoxedStrategy<EditOp> {
    prop_oneof![
        3 => path_strategy().prop_map(|path| EditOp::CreateGroup { path }),
        5 => create_dataset_strategy(allow_deflate),
        3 => (path_strategy(), append_payload_strategy())
            .prop_map(|(path, payload)| EditOp::AppendStaged { path, payload }),
        2 => (path_strategy(), append_payload_strategy())
            .prop_map(|(path, payload)| EditOp::AppendImmediate { path, payload }),
        3 => (path_strategy(), overwrite_payload_strategy())
            .prop_map(|(path, payload)| EditOp::Overwrite { path, payload }),
        3 => (attr_target_strategy(), attr_name_strategy(), attr_value_strategy())
            .prop_map(|(target, name, value)| EditOp::SetAttr { name, target, value }),
        2 => (attr_target_strategy(), attr_name_strategy())
            .prop_map(|(target, name)| EditOp::DeleteAttr { name, target }),
        2 => (attr_target_strategy(), 9_u8..=12_u8)
            .prop_map(|(target, count)| EditOp::SetAttrBatch { count, target }),
        2 => (attr_target_strategy(), 5_u8..=8_u8)
            .prop_map(|(target, count)| EditOp::DeleteAttrBatch { count, target }),
        2 => (path_strategy(), path_strategy())
            .prop_map(|(src, dst)| EditOp::Copy { dst, src }),
        3 => path_strategy().prop_map(|path| EditOp::Delete { path }),
        4 => proptest::strategy::Just(EditOp::Commit),
        1 => proptest::strategy::Just(EditOp::DiscardStaged),
        2 => proptest::strategy::Just(EditOp::Sync),
        2 => proptest::strategy::Just(EditOp::CloseAndReopen),
        2 => proptest::strategy::Just(EditOp::Repack),
    ]
    .boxed()
}

fn path_strategy() -> BoxedStrategy<String> {
    let segment = sample::select(OBJECT_NAMES.to_vec());
    prop_oneof![
        4 => segment.clone().prop_map(String::from),
        2 => (segment.clone(), segment.clone()).prop_map(|(a, b)| format!("{a}/{b}")),
        1 => (segment.clone(), segment.clone(), segment)
            .prop_map(|(a, b, c)| format!("{a}/{b}/{c}")),
    ]
    .boxed()
}

fn attr_target_strategy() -> BoxedStrategy<AttrTarget> {
    prop_oneof![
        2 => proptest::strategy::Just(AttrTarget::Root),
        3 => path_strategy().prop_map(AttrTarget::Path),
    ]
    .boxed()
}

fn attr_name_strategy() -> BoxedStrategy<String> {
    sample::select(ATTR_NAMES.to_vec())
        .prop_map(String::from)
        .boxed()
}

fn attr_value_strategy() -> BoxedStrategy<ModelAttrValue> {
    prop_oneof![
        (-1_000_i32..=1_000_i32).prop_map(ModelAttrValue::I32),
        (-200_i32..=200_i32).prop_map(|n| ModelAttrValue::F64(f64::from(n) * 0.5)),
        collection::vec(-100_i32..=100_i32, 1..=6).prop_map(ModelAttrValue::I32Array),
        (0_u32..64_u32).prop_map(|n| ModelAttrValue::String(format!("s{n}"))),
        (0_u32..64_u32, 0_u8..=2_u8).prop_map(|(n, class)| {
            let value = match class {
                0 => String::new(),
                1 => format!("vl-{n}"),
                _ => format!("vlen-{n}-{}", "x".repeat(24)),
            };
            ModelAttrValue::VarLenString(value)
        }),
    ]
    .boxed()
}

fn create_dataset_strategy(allow_deflate: bool) -> BoxedStrategy<EditOp> {
    let attrs = collection::vec((attr_name_strategy(), attr_value_strategy()), 0..=3);
    (
        path_strategy(),
        dataset_values_strategy(),
        fixed_dataset_layout_strategy(allow_deflate),
        attrs,
    )
        .prop_map(|(path, values, layout, attrs)| {
            let layout = if values.is_fixed_size() {
                layout
            } else {
                DatasetLayout::Contiguous
            };
            EditOp::CreateDataset {
                attrs,
                layout,
                path,
                values,
            }
        })
        .boxed()
}

fn fixed_dataset_layout_strategy(allow_deflate: bool) -> BoxedStrategy<DatasetLayout> {
    let deflate = if allow_deflate {
        sample::select(vec![None, Some(1), Some(6)])
    } else {
        sample::select(vec![None])
    };
    prop_oneof![
        2 => proptest::strategy::Just(DatasetLayout::Contiguous),
        3 => (1_u64..=8_u64, prop_bool::ANY, prop_bool::ANY, deflate).prop_map(
            |(chunk_len, unlimited, shuffle, deflate_level)| DatasetLayout::Chunked {
                chunk_len,
                deflate_level,
                shuffle,
                unlimited,
            },
        ),
    ]
    .boxed()
}

fn dataset_values_strategy() -> BoxedStrategy<DatasetValues> {
    prop_oneof![
        3 => collection::vec(-500_i32..=500_i32, 1..=16).prop_map(DatasetValues::I32),
        2 => collection::vec(-200_i32..=200_i32, 1..=16)
            .prop_map(|vals| DatasetValues::F64(vals.into_iter().map(|n| f64::from(n) * 0.5).collect())),
        2 => (1_usize..=12_usize, 0_u32..1_000_u32, 0_u8..=2_u8).prop_map(|(len, seed, class)| {
            DatasetValues::FixedAscii {
                width: FIXED_ASCII_WIDTH,
                values: synthesize_fixed_ascii(len, FIXED_ASCII_WIDTH, seed, class),
            }
        }),
        2 => (1_usize..=10_usize, 0_u32..1_000_u32, 0_u8..=3_u8).prop_map(|(len, seed, class)| {
            DatasetValues::VarLenStrings(synthesize_vlen_strings(len, seed, class))
        }),
    ]
    .boxed()
}

fn overwrite_payload_strategy() -> BoxedStrategy<OverwritePayload> {
    (prop_bool::ANY, 0_u32..10_000_u32, 0_u8..=3_u8)
        .prop_map(|(compressible, seed, string_len_class)| OverwritePayload {
            compressible,
            seed,
            string_len_class,
        })
        .boxed()
}

fn append_payload_strategy() -> BoxedStrategy<AppendPayload> {
    (prop_bool::ANY, 1_u8..=6_u8, 0_u32..10_000_u32)
        .prop_map(|(compressible, count, seed)| AppendPayload {
            compressible,
            count,
            seed,
        })
        .boxed()
}

fn synthesize_i32(len: usize, seed: u32, compressible: bool) -> Vec<i32> {
    (0..len)
        .map(|index| {
            let offset = if compressible {
                0
            } else {
                u32::try_from(index).unwrap_or(0).wrapping_mul(17)
            };
            (seed.wrapping_add(offset) % 10_000).cast_signed() - 5_000
        })
        .collect()
}

fn synthesize_f64(len: usize, seed: u32, compressible: bool) -> Vec<f64> {
    let base = f64::from((seed % 400).cast_signed() - 200) * 0.5;
    (0..len)
        .map(|index| {
            if compressible {
                base
            } else {
                base + f64::from(u16::try_from(index).unwrap_or(0)) * 0.25
            }
        })
        .collect()
}

fn synthesize_fixed_ascii(
    len: usize,
    width: NonZeroUsize,
    seed: u32,
    len_class: u8,
) -> Vec<String> {
    let max_len = width.get();
    (0..len)
        .map(|index| {
            let raw = format!(
                "v{}",
                seed.wrapping_add(u32::try_from(index).unwrap_or(0)) % 997
            );
            match len_class {
                0 => String::new(),
                1 => raw.chars().take(max_len.min(4)).collect(),
                _ => raw.chars().take(max_len).collect(),
            }
        })
        .collect()
}

fn synthesize_vlen_strings(len: usize, seed: u32, len_class: u8) -> Vec<String> {
    (0..len)
        .map(|index| {
            let id = seed.wrapping_add(u32::try_from(index).unwrap_or(0));
            match len_class {
                0 => String::new(),
                1 => format!("s{id}"),
                2 => format!("mid-{id}-{}", "a".repeat(24)),
                _ => format!("long-{id}-{}", "z".repeat(96)),
            }
        })
        .collect()
}

pub const OBJECT_NAMES: [&str; 6] = ["a", "b", "c", "d", "e", "f"];
pub const ATTR_NAMES: [&str; 12] = [
    "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11",
];

const FIXED_ASCII_WIDTH: NonZeroUsize = NonZeroUsize::new(8).unwrap();

#[cfg(test)]
mod tests {
    use proptest::prelude::Strategy as _;
    use proptest::test_runner::TestRunner;

    use super::DatasetLayout;
    use super::EditOp;

    #[test]
    fn edit_op_strategy_respects_allow_deflate_and_vlen_layout_constraint() {
        let mut runner = TestRunner::deterministic();
        let no_deflate = super::edit_sequence_strategy(false, 20..=20);
        for _ in 0..8 {
            let ops = no_deflate.new_tree(&mut runner).unwrap().current();
            for op in ops {
                if let EditOp::CreateDataset { layout, values, .. } = op {
                    if let DatasetLayout::Chunked { deflate_level, .. } = layout {
                        assert_eq!(deflate_level, None);
                    }
                    if !values.is_fixed_size() {
                        assert_eq!(layout, DatasetLayout::Contiguous);
                    }
                }
            }
        }
    }
}
