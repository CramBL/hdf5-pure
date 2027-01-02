use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure_core::AddressRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpaceInfo;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::StringType;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_engine::File;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_metadata::__private::AddressMap;
use hdf5_pure_metadata::__private::PhysicalBytes;
use hdf5_pure_metadata::__private::group::v2 as group_v2;
use hdf5_pure_metadata::__private::group::v2::GroupEntryProjection;
use hdf5_pure_metadata::__private::object_header;

use crate::file_space;
use crate::reader::ReadBackend;
use crate::storage;

use super::model::AbstractModel;
use super::model::DatasetState;
use super::model::TreeState;
use super::op::DatasetValues;

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test oracle panics when a read-only checkpoint fails verification"
)]
#[track_caller]
pub fn assert_read_only_checkpoint(path: &Path, model: &AbstractModel) {
    let bytes = std::fs::read(path).unwrap();

    let streaming = ReadBackend::Streaming.open(path).unwrap();
    assert_tree_state(&streaming, model.committed());
    assert_read_only_storage(&streaming, &bytes, path, model);
    streaming.close().unwrap();

    let in_memory = ReadBackend::Bytes.open_image(bytes).unwrap();
    assert_tree_state(&in_memory, model.committed());
    in_memory.close().unwrap();
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test oracle panics when file contents diverge from the model"
)]
#[track_caller]
pub fn assert_tree_state(file: &File, expected: &TreeState) {
    for (path, expected_group) in &expected.groups {
        let group = if path.is_empty() {
            file.root()
        } else {
            file.group(path).unwrap()
        };
        let mut actual_groups = group.groups().unwrap();
        actual_groups.sort();
        assert_eq!(
            actual_groups,
            expected.child_groups(path),
            "child groups of {path:?}"
        );

        let mut actual_datasets = group.datasets().unwrap();
        actual_datasets.sort();
        assert_eq!(
            actual_datasets,
            expected.child_datasets(path),
            "child datasets of {path:?}"
        );

        assert_eq!(
            crate::attr::attrs_map(group.attrs().unwrap()),
            expected_group.attrs,
            "attributes of group {path:?}"
        );
    }

    for (path, expected_dataset) in &expected.datasets {
        assert_dataset_state(file, path, expected_dataset);
    }
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test oracle panics when reusable free sections are inconsistent"
)]
#[track_caller]
pub fn assert_active_session_storage(session: &File) {
    let stats = session.reusable_space_stats().unwrap();
    let reusable = session.reusable_free_sections().unwrap();
    crate::assert_free_sections_consistent!(&stats, &reusable, PhysicalAddress);
}

#[expect(
    clippy::missing_panics_doc,
    reason = "this unpublished test oracle panics when read-only storage invariants fail"
)]
#[track_caller]
pub fn assert_read_only_storage(file: &File, bytes: &[u8], path: &Path, model: &AbstractModel) {
    if let Some(userblock) = model.userblock() {
        userblock.assert_unchanged(path);
    }
    assert_eq!(file.superblock().offset_size(), model.widths().0);
    assert_eq!(file.superblock().length_size(), model.widths().1);

    let expected_persistent = model.file_space().is_persistent();
    assert_eq!(
        file.file_space_settings().unwrap(),
        model.file_space().settings(),
        "file-space settings"
    );
    assert_eq!(
        file.file_space_info()
            .unwrap()
            .as_ref()
            .is_some_and(FileSpaceInfo::persist),
        expected_persistent,
        "file-space info persistence"
    );
    assert_eq!(
        file.persisted_free_sections().unwrap().is_some(),
        expected_persistent,
        "persisted free sections presence"
    );

    let mut allocated = storage::file_metadata_extents(file, bytes);
    allocated.extend(collect_child_header_extents(file, bytes));
    for dataset_path in model.committed().datasets.keys() {
        allocated.extend(
            file_space::raw_extents(file, dataset_path)
                .into_iter()
                .map(|range| {
                    AddressRange::new(PhysicalAddress::new(range.start), range.end - range.start)
                        .unwrap()
                }),
        );
    }
    storage::assert_unavailable(file, &allocated);
}

#[track_caller]
fn assert_dataset_state(file: &File, path: &str, expected: &DatasetState) {
    let dataset = file.dataset(path).unwrap();
    assert_eq!(
        dataset.shape().unwrap(),
        [expected.values.len() as u64],
        "shape of dataset {path:?}"
    );
    let expected_maxshape = expected
        .layout
        .is_unlimited_chunked()
        .then(|| vec![MaxExtent::unlimited()]);
    assert_eq!(
        dataset.maxshape().unwrap(),
        expected_maxshape,
        "maxshape of dataset {path:?}"
    );
    assert_eq!(
        dataset.datatype().unwrap(),
        expected_datatype(&expected.values),
        "datatype of dataset {path:?}"
    );
    match &expected.values {
        DatasetValues::I32(values) => {
            assert_eq!(
                dataset.read::<i32>().unwrap(),
                *values,
                "i32 values of dataset {path:?}"
            );
        }
        DatasetValues::F64(values) => {
            assert_eq!(
                dataset.read::<f64>().unwrap(),
                *values,
                "f64 values of dataset {path:?}"
            );
        }
        DatasetValues::FixedAscii { values, .. } | DatasetValues::VarLenStrings(values) => {
            assert_eq!(
                dataset.read_string().unwrap(),
                *values,
                "string values of dataset {path:?}"
            );
        }
    }
    assert_eq!(
        crate::attr::attrs_map(dataset.attrs().unwrap()),
        expected.attrs,
        "attributes of dataset {path:?}"
    );
}

fn expected_datatype(values: &DatasetValues) -> Datatype {
    match values {
        DatasetValues::I32(_) => Datatype::i32(),
        DatasetValues::F64(_) => Datatype::f64(),
        DatasetValues::FixedAscii { width, .. } => {
            let size = NonZeroU32::new(u32::try_from(width.get()).unwrap()).unwrap();
            Datatype::String(StringType::new(
                size,
                StringPadding::NullPad,
                CharacterSet::Ascii,
            ))
        }
        DatasetValues::VarLenStrings(_) => Datatype::VariableLength(VariableLengthType::string(
            StringPadding::NullTerminate,
            CharacterSet::Utf8,
        )),
    }
}

fn collect_child_header_extents(file: &File, bytes: &[u8]) -> Vec<AddressRange<PhysicalAddress>> {
    let sb = file.superblock();
    let widths = FormatWidths {
        offsets: sb.offset_size(),
        lengths: sb.length_size(),
    };
    let base = BaseAddress::new(file.resolve_address(RelativeAddress::ZERO).unwrap().get());
    let physical = PhysicalBytes::new(bytes, AddressMap::from_effective_base(base));
    let root_addr = file.resolve_address(sb.root_group_address()).unwrap();

    let mut visited = BTreeSet::from([root_addr]);
    let mut pending_groups = vec![root_addr];
    let mut extents = Vec::new();
    while let Some(group_addr) = pending_groups.pop() {
        let header = object_header::parse_with_base(
            bytes,
            AccessMode::ReadOnly,
            usize::try_from(group_addr.get()).unwrap(),
            widths,
            base,
        )
        .unwrap();
        let entries = group_v2::resolve_group_entries_from_bytes(
            physical,
            AccessMode::ReadOnly,
            &header,
            widths,
            None,
            GroupEntryProjection::Text,
        )
        .unwrap();
        for entry in entries {
            let child_addr = file.resolve_address(entry.object_header_address).unwrap();
            if !visited.insert(child_addr) {
                continue;
            }
            extents.extend(storage::header_extents(file, bytes, child_addr));
            let child_header = object_header::parse_with_base(
                bytes,
                AccessMode::ReadOnly,
                usize::try_from(child_addr.get()).unwrap(),
                widths,
                base,
            )
            .unwrap();
            if child_header.is_v2_group() {
                pending_groups.push(child_addr);
            }
        }
    }
    extents
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use core::panic::AssertUnwindSafe;
    use std::panic;

    use hdf5_pure_core::LengthWidth;
    use hdf5_pure_core::OffsetWidth;
    use hdf5_pure_engine::LibVer;
    use rstest::rstest;

    use crate::edit_model::config::FileSpacePreset;
    use crate::edit_model::config::InitialConfig;
    use crate::edit_model::config::LOW_LINK_PHASE_CHANGE;
    use crate::edit_model::model::AbstractModel;

    #[test]
    fn assert_read_only_checkpoint_accepts_every_matching_file_space_preset() {
        for preset in FileSpacePreset::ALL {
            let config = initial_config(preset);
            let (fixture, userblock) = config.write_fixture("oracle_matching_preset.h5");
            let model = AbstractModel::new(&config, userblock);
            super::assert_read_only_checkpoint(fixture.path(), &model);
        }
    }

    #[rstest]
    #[case::missing_file_space_info_when_persistent_expected(
        FileSpacePreset::Default,
        FileSpacePreset::FsmAggrPersistent
    )]
    #[case::non_persistent_file_when_persistent_expected(
        FileSpacePreset::FsmAggrNonPersistent,
        FileSpacePreset::FsmAggrPersistent
    )]
    #[case::persistent_file_when_non_persistent_expected(
        FileSpacePreset::FsmAggrPersistent,
        FileSpacePreset::FsmAggrNonPersistent
    )]
    #[case::paged_non_persistent_when_paged_persistent_expected(
        FileSpacePreset::PageNonPersistent,
        FileSpacePreset::PagePersistent
    )]
    #[case::strategy_mismatch_with_matching_persistence(
        FileSpacePreset::FsmAggrNonPersistent,
        FileSpacePreset::PageNonPersistent
    )]
    #[case::explicit_settings_when_default_expected(
        FileSpacePreset::FsmAggrNonPersistent,
        FileSpacePreset::Default
    )]
    fn assert_read_only_storage_panics_on_mismatched_file_space_preset(
        #[case] actual: FileSpacePreset,
        #[case] expected: FileSpacePreset,
    ) {
        let actual_config = initial_config(actual);
        let expected_config = initial_config(expected);
        let (fixture, userblock) = actual_config.write_fixture("oracle_mismatch.h5");
        let model = AbstractModel::new(&expected_config, userblock);
        let bytes = std::fs::read(fixture.path()).unwrap();
        let file = fixture.reopen();

        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            super::assert_read_only_storage(&file, &bytes, fixture.path(), &model);
        }));
        file.close().unwrap();

        let payload = result.expect_err("mismatched file-space preset must panic");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            message.contains("file-space settings"),
            "unexpected panic message for actual {actual:?} vs expected {expected:?}: {message:?}"
        );
    }

    fn initial_config(file_space: FileSpacePreset) -> InitialConfig {
        InitialConfig {
            file_space,
            libver_low: if file_space == FileSpacePreset::Default {
                LibVer::V18
            } else {
                LibVer::V110
            },
            offset_width: OffsetWidth::Eight,
            length_width: LengthWidth::Eight,
            userblock_size: None,
            root_link_phase_change: LOW_LINK_PHASE_CHANGE,
        }
    }
}
