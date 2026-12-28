use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use libhdf5::Location;
use libhdf5::types::FixedAscii;
use libhdf5::types::FixedUnicode;
use libhdf5::types::FloatSize;
use libhdf5::types::IntSize;
use libhdf5::types::TypeDescriptor;
use libhdf5::types::VarLenUnicode;

#[cfg(feature = "__libhdf5-1.10")]
use crate::file_space::oracle;

use super::model::AbstractModel;
use super::model::DatasetState;
use super::model::TreeState;
use super::op::DatasetValues;

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test oracle panics when libhdf5 disagrees with the model"
)]
#[track_caller]
pub fn assert_native_checkpoint(path: &Path, model: &AbstractModel) {
    let file = libhdf5::File::open(path).unwrap();
    assert_native_tree_state(&file, model.committed());
    file.close().unwrap();

    #[cfg(feature = "__libhdf5-1.10")]
    if model.file_space().is_persistent() {
        oracle::assert_persisted_sections(path);
    }
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test oracle panics when libhdf5 tree state diverges from the model"
)]
#[track_caller]
pub fn assert_native_tree_state(file: &libhdf5::File, expected: &TreeState) {
    for (path, expected_group) in &expected.groups {
        let mut expected_members = expected.child_groups(path);
        expected_members.extend(expected.child_datasets(path));
        expected_members.sort();

        if path.is_empty() {
            let mut actual_members = file.member_names().unwrap();
            actual_members.sort();
            assert_eq!(actual_members, expected_members, "members of root group");
            assert_native_attrs(file, &expected_group.attrs, "");
        } else {
            let group = file.group(path).unwrap();
            let mut actual_members = group.member_names().unwrap();
            actual_members.sort();
            assert_eq!(
                actual_members, expected_members,
                "members of group {path:?}"
            );
            assert_native_attrs(&group, &expected_group.attrs, path);
        }
    }

    for (path, expected_dataset) in &expected.datasets {
        assert_native_dataset_state(file, path, expected_dataset);
    }
}

#[track_caller]
fn assert_native_dataset_state(file: &libhdf5::File, path: &str, expected: &DatasetState) {
    let dataset = file.dataset(path).unwrap();
    assert_eq!(
        dataset.shape(),
        [expected.values.len()],
        "shape of dataset {path:?}"
    );
    let expected_maxdims = if expected.layout.is_unlimited_chunked() {
        [None]
    } else {
        [Some(expected.values.len())]
    };
    assert_eq!(
        dataset.space().unwrap().maxdims(),
        expected_maxdims,
        "maxdims of dataset {path:?}"
    );
    let descriptor = dataset.dtype().unwrap().to_descriptor().unwrap();
    match &expected.values {
        DatasetValues::I32(values) => {
            assert_eq!(
                descriptor,
                TypeDescriptor::Integer(IntSize::U4),
                "datatype of dataset {path:?}"
            );
            assert_eq!(
                dataset.read_raw::<i32>().unwrap(),
                *values,
                "i32 values of dataset {path:?}"
            );
        }
        DatasetValues::F64(values) => {
            assert_eq!(
                descriptor,
                TypeDescriptor::Float(FloatSize::U8),
                "datatype of dataset {path:?}"
            );
            assert_eq!(
                dataset.read_raw::<f64>().unwrap(),
                *values,
                "f64 values of dataset {path:?}"
            );
        }
        DatasetValues::FixedAscii { width, values } => {
            assert_eq!(
                descriptor,
                TypeDescriptor::FixedAscii(width.get()),
                "datatype of dataset {path:?}"
            );
            let actual = read_fixed_ascii_dataset(&dataset, width.get());
            assert_eq!(actual, *values, "fixed ascii values of dataset {path:?}");
        }
        DatasetValues::VarLenStrings(values) => {
            assert_eq!(
                descriptor,
                TypeDescriptor::VarLenUnicode,
                "datatype of dataset {path:?}"
            );
            let actual: Vec<VarLenUnicode> = dataset.read_raw().unwrap();
            let actual_strings: Vec<&str> = actual.iter().map(VarLenUnicode::as_str).collect();
            assert_eq!(
                actual_strings, *values,
                "vlen string values of dataset {path:?}"
            );
        }
    }
    assert_native_attrs(&dataset, &expected.attrs, path);
}

#[track_caller]
fn assert_native_attrs(location: &Location, expected: &BTreeMap<String, AttrValue>, owner: &str) {
    let mut actual_names = location.attr_names().unwrap();
    actual_names.sort();
    let expected_names: Vec<String> = expected.keys().cloned().collect();
    assert_eq!(actual_names, expected_names, "attribute names of {owner:?}");

    for (name, expected_value) in expected {
        let attr = location.attr(name).unwrap();
        let descriptor = attr.dtype().unwrap().to_descriptor().unwrap();
        #[expect(
            clippy::wildcard_enum_match_arm,
            reason = "ModelAttrValue only constructs the five AttrValue variants handled above"
        )]
        match expected_value {
            AttrValue::F64(value) => {
                assert_eq!(
                    descriptor,
                    TypeDescriptor::Float(FloatSize::U8),
                    "datatype of attribute {name:?} on {owner:?}"
                );
                assert_eq!(attr.ndim(), 0, "ndim of attribute {name:?} on {owner:?}");
                assert_eq!(
                    attr.read_scalar::<f64>().unwrap(),
                    *value,
                    "f64 attribute {name:?} on {owner:?}"
                );
            }
            AttrValue::I32(value) => {
                assert_eq!(
                    descriptor,
                    TypeDescriptor::Integer(IntSize::U4),
                    "datatype of attribute {name:?} on {owner:?}"
                );
                assert_eq!(attr.ndim(), 0, "ndim of attribute {name:?} on {owner:?}");
                assert_eq!(
                    attr.read_scalar::<i32>().unwrap(),
                    *value,
                    "i32 attribute {name:?} on {owner:?}"
                );
            }
            AttrValue::I32Array(values) => {
                assert_eq!(
                    descriptor,
                    TypeDescriptor::Integer(IntSize::U4),
                    "datatype of attribute {name:?} on {owner:?}"
                );
                assert_eq!(
                    attr.shape(),
                    [values.len()],
                    "shape of attribute {name:?} on {owner:?}"
                );
                assert_eq!(
                    attr.read_raw::<i32>().unwrap(),
                    *values,
                    "i32 array attribute {name:?} on {owner:?}"
                );
            }
            AttrValue::String(value) => {
                let expected_width = value.len().max(1);
                assert_eq!(
                    descriptor,
                    TypeDescriptor::FixedUnicode(expected_width),
                    "datatype of attribute {name:?} on {owner:?}"
                );
                assert_eq!(attr.ndim(), 0, "ndim of attribute {name:?} on {owner:?}");
                let actual = read_fixed_unicode_attr(&attr, expected_width);
                assert_eq!(
                    actual, *value,
                    "fixed string attribute {name:?} on {owner:?}"
                );
            }
            AttrValue::VarLenString(value) => {
                assert_eq!(
                    descriptor,
                    TypeDescriptor::VarLenUnicode,
                    "datatype of attribute {name:?} on {owner:?}"
                );
                assert_eq!(attr.ndim(), 0, "ndim of attribute {name:?} on {owner:?}");
                assert_eq!(
                    attr.read_scalar::<VarLenUnicode>().unwrap().as_str(),
                    value.as_str(),
                    "vlen string attribute {name:?} on {owner:?}"
                );
            }
            other => {
                panic!("unsupported model attribute value {other:?} for {name:?} on {owner:?}")
            }
        }
    }
}

fn read_fixed_ascii_dataset(dataset: &libhdf5::Dataset, width: usize) -> Vec<String> {
    if width <= 64 {
        let values: Vec<FixedAscii<64>> = dataset.read_raw().unwrap();
        return values.into_iter().map(|s| s.as_str().to_owned()).collect();
    }
    if width <= 256 {
        let values: Vec<FixedAscii<256>> = dataset.read_raw().unwrap();
        return values.into_iter().map(|s| s.as_str().to_owned()).collect();
    }
    panic!("fixed ASCII width {width} exceeds native oracle buffer limit of 256 bytes");
}

fn read_fixed_unicode_attr(attr: &libhdf5::Attribute, width: usize) -> String {
    if width <= 64 {
        return attr
            .read_scalar::<FixedUnicode<64>>()
            .unwrap()
            .as_str()
            .to_owned();
    }
    if width <= 256 {
        return attr
            .read_scalar::<FixedUnicode<256>>()
            .unwrap()
            .as_str()
            .to_owned();
    }
    panic!("fixed UTF-8 attribute width {width} exceeds native oracle buffer limit of 256 bytes");
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::num::NonZeroUsize;

    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_engine::LibVer;

    use crate::edit_model::config::FileSpacePreset;
    use crate::edit_model::config::InitialConfig;
    use crate::edit_model::config::LOW_LINK_PHASE_CHANGE;
    use crate::edit_model::op::AttrTarget;
    use crate::edit_model::op::DatasetLayout;
    use crate::edit_model::op::DatasetValues;
    use crate::edit_model::op::EditOp;
    use crate::edit_model::op::ModelAttrValue;
    use crate::edit_model::runner::EditRunner;

    #[test]
    fn native_oracle_verifies_all_model_datatypes_and_attributes() {
        let config = InitialConfig {
            file_space: FileSpacePreset::Default,
            libver_low: LibVer::V18,
            offset_width: OffsetWidth::Eight,
            length_width: LengthWidth::Eight,
            userblock_size: None,
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        };
        let mut runner = EditRunner::new("native_oracle_types.h5", &config);
        let ops = vec![
            EditOp::CreateGroup { path: "g".into() },
            EditOp::CreateGroup {
                path: "g/sub".into(),
            },
            EditOp::CreateDataset {
                attrs: vec![
                    ("a0".into(), ModelAttrValue::I32(-42)),
                    ("a1".into(), ModelAttrValue::F64(3.25)),
                    ("a2".into(), ModelAttrValue::I32Array(vec![1, -2, 3])),
                    ("a3".into(), ModelAttrValue::String(String::new())),
                    ("a4".into(), ModelAttrValue::String("short".into())),
                    ("a5".into(), ModelAttrValue::String("x".repeat(80))),
                    ("a6".into(), ModelAttrValue::VarLenString(String::new())),
                    ("a7".into(), ModelAttrValue::VarLenString("mètre".into())),
                ],
                layout: DatasetLayout::Contiguous,
                path: "g/nums".into(),
                values: DatasetValues::I32(vec![10, 20, 30]),
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "g/sub/floats".into(),
                values: DatasetValues::F64(vec![-1.5, 0.0, 2.5]),
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "ascii_8".into(),
                values: DatasetValues::FixedAscii {
                    width: NonZeroUsize::new(8).unwrap(),
                    values: vec![String::new(), "ab".into(), "12345678".into()],
                },
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "ascii_12".into(),
                values: DatasetValues::FixedAscii {
                    width: NonZeroUsize::new(12).unwrap(),
                    values: vec!["wide".into(), "twelve_chars".into()],
                },
            },
            EditOp::CreateDataset {
                attrs: Vec::new(),
                layout: DatasetLayout::Contiguous,
                path: "vlen".into(),
                values: DatasetValues::VarLenStrings(vec![
                    String::new(),
                    "hello".into(),
                    "café".into(),
                ]),
            },
            EditOp::Commit,
            EditOp::SetAttr {
                name: "root_str".into(),
                target: AttrTarget::Root,
                value: ModelAttrValue::String("root".into()),
            },
            EditOp::SetAttr {
                name: "grp_vl".into(),
                target: AttrTarget::Path("g".into()),
                value: ModelAttrValue::VarLenString("group-note".into()),
            },
        ];
        assert_eq!(runner.apply_all(&ops), ops.len());
        runner.finish_with_checkpoint(|_, path, model| {
            super::assert_native_checkpoint(path, model);
        });
    }

    #[cfg(feature = "__libhdf5-1.10")]
    #[test]
    fn native_oracle_verifies_persisted_free_space_and_unlimited_chunked_repack() {
        for file_space in [
            FileSpacePreset::FsmAggrPersistent,
            FileSpacePreset::PagePersistent,
        ] {
            let config = InitialConfig {
                file_space,
                libver_low: LibVer::V110,
                offset_width: OffsetWidth::Eight,
                length_width: LengthWidth::Eight,
                userblock_size: None,
                root_link_phase_change: LOW_LINK_PHASE_CHANGE,
            };
            let mut runner = EditRunner::new("native_oracle_persisted.h5", &config);
            let ops = vec![
                EditOp::CreateDataset {
                    attrs: Vec::new(),
                    layout: DatasetLayout::Chunked {
                        chunk_len: 2,
                        deflate_level: Some(1),
                        shuffle: true,
                        unlimited: true,
                    },
                    path: "grow".into(),
                    values: DatasetValues::I32(vec![1, 2, 3]),
                },
                EditOp::CreateDataset {
                    attrs: Vec::new(),
                    layout: DatasetLayout::Contiguous,
                    path: "drop_me".into(),
                    values: DatasetValues::F64(vec![1.0, 2.0, 3.0, 4.0]),
                },
                EditOp::Commit,
                EditOp::Delete {
                    path: "drop_me".into(),
                },
                EditOp::CloseAndReopen,
                EditOp::Repack,
            ];
            let mut checkpoints = 0usize;
            assert_eq!(
                runner.apply_all_with_checkpoint(&ops, |_, path, model| {
                    super::assert_native_checkpoint(path, model);
                    checkpoints += 1;
                }),
                ops.len()
            );
            runner.finish_with_checkpoint(|_, path, model| {
                super::assert_native_checkpoint(path, model);
                checkpoints += 1;
            });
            assert_eq!(checkpoints, 3);
        }
    }
}
