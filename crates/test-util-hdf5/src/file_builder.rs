//! File-builder fixtures reopened through `hdf5-pure`'s reader.

use alloc::collections::BTreeMap;
use std::path::Path;

use hdf5_pure_core::{AttrValue, FileSpaceSettings};
use hdf5_pure_engine::{File, FileBuilder};

#[derive(Clone, Copy, Debug)]
pub struct MultiObjectTree<'a> {
    group_count: usize,
    datasets_per_group: usize,
    dataset_values: &'a [f64],
    file_space: Option<FileSpaceSettings>,
    payload_attribute: Option<&'a [u8]>,
}

impl<'a> MultiObjectTree<'a> {
    pub fn group_name(index: usize) -> String {
        format!("group_{index:03}")
    }

    pub fn dataset_name(index: usize) -> String {
        format!("dataset_{index}")
    }

    pub fn dataset_path(group_index: usize, dataset_index: usize) -> String {
        format!(
            "{}/{}",
            Self::group_name(group_index),
            Self::dataset_name(dataset_index),
        )
    }

    pub const fn new(
        group_count: usize,
        datasets_per_group: usize,
        dataset_values: &'a [f64],
    ) -> Self {
        Self {
            group_count,
            datasets_per_group,
            dataset_values,
            file_space: None,
            payload_attribute: None,
        }
    }

    #[must_use]
    pub const fn with_file_space_settings(mut self, settings: FileSpaceSettings) -> Self {
        self.file_space = Some(settings);
        self
    }

    #[must_use]
    pub const fn with_payload_attribute(mut self, payload: &'a [u8]) -> Self {
        self.payload_attribute = Some(payload);
        self
    }

    pub const fn group_count(&self) -> usize {
        self.group_count
    }

    pub const fn datasets_per_group(&self) -> usize {
        self.datasets_per_group
    }

    /// Returns the number of datasets over all groups.
    ///
    /// # Panics
    ///
    /// Panics if the count exceeds [`usize::MAX`].
    pub const fn dataset_count(&self) -> usize {
        self.group_count
            .checked_mul(self.datasets_per_group)
            .expect("multi-object dataset count fits usize")
    }

    /// Returns the number of groups and datasets, excluding the root group.
    ///
    /// # Panics
    ///
    /// Panics if the count exceeds [`usize::MAX`].
    pub const fn object_count(&self) -> usize {
        self.group_count
            .checked_add(self.dataset_count())
            .expect("multi-object count fits usize")
    }

    /// Stages every group, dataset and attribute of the tree in a new [`FileBuilder`].
    ///
    /// # Panics
    ///
    /// Panics if a group cannot be built or an index exceeds [`i64::MAX`].
    pub fn build(&self) -> FileBuilder {
        let mut builder = FileBuilder::new();
        if let Some(settings) = self.file_space {
            builder.with_file_space_settings(settings);
        }
        for group_index in 0..self.group_count {
            builder
                .create_group_with(&Self::group_name(group_index), |group| {
                    group.set_attr(
                        Self::GROUP_INDEX_ATTRIBUTE,
                        AttrValue::I64(i64::try_from(group_index).unwrap()),
                    );
                    if let Some(payload) = self.payload_attribute {
                        group.set_attr(
                            Self::PAYLOAD_ATTRIBUTE,
                            AttrValue::U8Array(payload.to_vec()),
                        );
                    }
                    for dataset_index in 0..self.datasets_per_group {
                        let dataset = group
                            .create_dataset(&Self::dataset_name(dataset_index))
                            .with_data(self.dataset_values);
                        dataset.set_attr(
                            Self::COUNTER_ATTRIBUTE,
                            AttrValue::I64(Self::INITIAL_COUNTER),
                        );
                        dataset.set_attr(
                            Self::DATASET_INDEX_ATTRIBUTE,
                            AttrValue::I64(i64::try_from(dataset_index).unwrap()),
                        );
                        if let Some(payload) = self.payload_attribute {
                            dataset.set_attr(
                                Self::PAYLOAD_ATTRIBUTE,
                                AttrValue::U8Array(payload.to_vec()),
                            );
                        }
                    }
                    Ok(())
                })
                .unwrap();
        }
        builder
    }

    /// Asserts that `file` matches what [`build`](Self::build) stages.
    ///
    /// # Panics
    ///
    /// Panics if `file` cannot be read or its contents differ from the ones this builds.
    #[track_caller]
    pub fn assert_contents(&self, file: &File, context: &str) {
        if let Some(expected_settings) = self.file_space {
            assert_eq!(
                file.file_space_settings().unwrap(),
                Some(expected_settings),
                "{context} file space settings",
            );
        }
        let expected_groups: Vec<String> = (0..self.group_count).map(Self::group_name).collect();
        let mut actual_groups = file.root().groups().unwrap();
        actual_groups.sort();
        assert_eq!(actual_groups, expected_groups, "{context} groups");

        let expected_datasets: Vec<String> = (0..self.datasets_per_group)
            .map(Self::dataset_name)
            .collect();
        for group_index in 0..self.group_count {
            let group = file.group(&Self::group_name(group_index)).unwrap();
            let mut expected_group_attrs = BTreeMap::from([(
                String::from(Self::GROUP_INDEX_ATTRIBUTE),
                AttrValue::I64(i64::try_from(group_index).unwrap()),
            )]);
            if let Some(payload) = self.payload_attribute {
                expected_group_attrs.insert(
                    String::from(Self::PAYLOAD_ATTRIBUTE),
                    AttrValue::U8Array(payload.to_vec()),
                );
            }
            assert_eq!(
                group.attrs().unwrap(),
                expected_group_attrs,
                "{context} group {group_index} attributes",
            );

            let mut actual_datasets = group.datasets().unwrap();
            actual_datasets.sort();
            assert_eq!(
                actual_datasets, expected_datasets,
                "{context} group {group_index} datasets",
            );
            for dataset_index in 0..self.datasets_per_group {
                let dataset = group.dataset(&Self::dataset_name(dataset_index)).unwrap();
                let mut expected_dataset_attrs = BTreeMap::from([
                    (
                        String::from(Self::COUNTER_ATTRIBUTE),
                        AttrValue::I64(Self::INITIAL_COUNTER),
                    ),
                    (
                        String::from(Self::DATASET_INDEX_ATTRIBUTE),
                        AttrValue::I64(i64::try_from(dataset_index).unwrap()),
                    ),
                ]);
                if let Some(payload) = self.payload_attribute {
                    expected_dataset_attrs.insert(
                        String::from(Self::PAYLOAD_ATTRIBUTE),
                        AttrValue::U8Array(payload.to_vec()),
                    );
                }
                assert_eq!(
                    dataset.attrs().unwrap(),
                    expected_dataset_attrs,
                    "{context} group {group_index} dataset {dataset_index} attributes",
                );
                assert_eq!(
                    dataset.read::<f64>().unwrap(),
                    self.dataset_values,
                    "{context} group {group_index} dataset {dataset_index} values",
                );
            }
        }
    }

    pub const GROUP_INDEX_ATTRIBUTE: &str = "group_index";
    pub const DATASET_INDEX_ATTRIBUTE: &str = "dataset_index";
    pub const COUNTER_ATTRIBUTE: &str = "counter";
    pub const PAYLOAD_ATTRIBUTE: &str = "payload";
    pub const INITIAL_COUNTER: i64 = 1;
}

/// Builds a file with `build`, serializes it, and opens the serialized bytes through the reader.
///
/// # Panics
///
/// Panics if the file cannot be serialized or opened.
#[track_caller]
pub fn build_and_open(build: impl FnOnce(&mut FileBuilder)) -> File {
    let mut builder = FileBuilder::new();
    build(&mut builder);
    let bytes = builder
        .finish()
        .unwrap_or_else(|e| panic!("finish test file: {e}"));
    File::from_bytes(bytes).unwrap_or_else(|e| panic!("open serialized test file: {e}"))
}

/// Sets `per_object` variable-length string attributes `a0`, `a1`, and so on, of `strings_each`
/// strings on the root, on group `g` and on dataset `g/d`, and returns every value set, keyed by
/// object path and attribute name.
///
/// The strings are `s0`, `s1`, and so on, distinct across the file.
pub fn set_string_attrs(
    builder: &mut FileBuilder,
    per_object: usize,
    strings_each: usize,
) -> Vec<(&'static str, String, Vec<String>)> {
    let mut expected = Vec::new();
    let mut next = 0;
    let mut values = || {
        let values: Vec<String> = (next..next + strings_each)
            .map(|i| format!("s{i}"))
            .collect();
        next += strings_each;
        values
    };
    for i in 0..per_object {
        let value = values();
        builder.set_attr(
            &format!("a{i}"),
            AttrValue::VarLenStringArray(value.clone()),
        );
        expected.push(("/", format!("a{i}"), value));
    }
    let mut group = builder.create_group("g");
    for i in 0..per_object {
        let value = values();
        group.set_attr(
            &format!("a{i}"),
            AttrValue::VarLenStringArray(value.clone()),
        );
        expected.push(("g", format!("a{i}"), value));
    }
    let dataset = group.create_dataset("d");
    dataset.with_data::<f64>(&[1.0]);
    for i in 0..per_object {
        let value = values();
        dataset.set_attr(
            &format!("a{i}"),
            AttrValue::VarLenStringArray(value.clone()),
        );
        expected.push(("g/d", format!("a{i}"), value));
    }
    builder.add_group(group.finish());
    expected
}

/// Writes a one-dimensional `i32` dataset to `path`.
///
/// # Panics
///
/// Panics if the file cannot be written.
#[track_caller]
pub fn write_i32_dataset(path: &Path, dataset_name: &str, data: &[i32]) {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset(dataset_name)
        .with_data::<i32>(data)
        .with_shape(&[data.len() as u64]);
    builder
        .write(path)
        .unwrap_or_else(|e| panic!("write test file {path:?}: {e}"));
}
