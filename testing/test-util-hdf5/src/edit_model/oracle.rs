use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use std::path::Path;

use hdf5_pure_core::AddressRange;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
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

    let in_memory = ReadBackend::Bytes.open(path).unwrap();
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
            group.attrs().unwrap(),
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

    let persisted = file.persisted_free_sections().unwrap();
    let expects_persisted = file
        .file_space_info()
        .unwrap()
        .is_some_and(|info| info.persist());
    assert_eq!(persisted.is_some(), expects_persisted);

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
        dataset.attrs().unwrap(),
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
