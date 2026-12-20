#![cfg(feature = "__libhdf5-1.10")]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use hdf5_pure::AttrValue;
use hdf5_pure::File;
use hdf5_pure::FileAccessProperties;
use hdf5_pure::FileSpacePageSize;
use hdf5_pure::FileSpaceStrategy;
use hdf5_pure::MessageType;
use hdf5_pure::PersistedFreeSpacePolicy;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::AttributeInfoMessage;
use hdf5_pure_format::__private::FormatWidths;
use rstest::rstest;
use test_util::global_heap;
use test_util::snapshot::text::Report;
use test_util::snapshot::text::Value;
use test_util::widths::Widths;
use test_util_hdf5::file_space::persisted::PersistedStrategy;
use test_util_hdf5::file_space_oracle;
use test_util_hdf5::global_heap::attributes as fixture;
use test_util_hdf5::global_heap::attributes::Edit;
use test_util_hdf5::global_heap::attributes::Label;
use test_util_hdf5::global_heap::attributes::Owner;
use test_util_hdf5::global_heap::attributes::Storage;
use test_util_hdf5::storage;

use crate::test_util::file_space;

#[rstest]
#[case::compact(Storage::Compact)]
#[case::dense(Storage::Dense)]
fn native_attribute_edits_retire_complete_original_collections(
    #[case] storage: Storage,
    #[values(Owner::Dataset, Owner::Group, Owner::Root)] owner: Owner,
    #[values(Edit::Numeric, Edit::Remove, Edit::Variable)] edit: Edit,
) {
    let path = test_util::temp::temp_path("native-attribute-collection.h5");
    fixture::write(&path, owner, storage);
    let original = std::fs::read(&path).unwrap();
    let ranges = global_heap::collection_ranges(&original, Widths::EIGHT);
    let [collection] = ranges.as_slice() else {
        panic!("expected one original collection: {ranges:?}");
    };
    assert!(collection.end < u64::try_from(original.len()).unwrap());
    assert_storage(&path, owner, storage);
    let file = File::open_rw(&path).unwrap();
    stage_guard_rewrite(&file);
    match edit {
        Edit::Numeric => set(&file, owner, AttrValue::I64(19)),
        Edit::Remove => remove(&file, owner),
        Edit::Variable => set(&file, owner, AttrValue::VarLenAsciiString("after".into())),
    }
    file.commit().unwrap();
    assert!(!file.has_staged_edits());
    let free = file.reusable_free_sections().unwrap();
    assert!(
        free.sections().iter().any(|section| {
            section.address().get() <= collection.start
                && collection.end <= section.end_address().get()
        }),
        "original collection {collection:?} is not reusable in {free:?}"
    );
    file.close().unwrap();
    fixture::assert_values(&path, owner, storage, edit);
}

#[rstest]
fn attribute_collection_cycles_reuse_storage_through_persistent_reopen(
    #[values(PersistedStrategy::FsmAggr, PersistedStrategy::Page)] strategy: PersistedStrategy,
    #[values(Owner::Dataset, Owner::Group, Owner::Root)] owner: Owner,
    #[values(Storage::Compact, Storage::Dense)] storage: Storage,
) {
    let path = test_util::temp::temp_path("attribute-collection-cycles.h5");
    fixture::write_persisted(&path, owner, storage, strategy);
    fixture::assert_contents(&path, owner, storage, Label::Ascii("before"));
    assert_storage(&path, owner, storage);
    let mut file = File::open_rw_with_options(&path, access_properties()).unwrap();
    let settings = file.file_space_settings().unwrap().unwrap();
    assert_eq!(settings.threshold(), 1);
    assert!(settings.persist());
    assert_eq!(
        settings.strategy(),
        match strategy {
            PersistedStrategy::FsmAggr => FileSpaceStrategy::FsmAggr,
            PersistedStrategy::Page => FileSpaceStrategy::Page,
        }
    );
    let mut checkpoints = vec![Checkpoint::read("native fixture", &file)];
    let mut sizes = Vec::new();
    let mut complements = Vec::new();
    for round in 0..REPLACEMENTS {
        let value = payload(round);
        stage_guard_rewrite(&file);
        set(&file, owner, AttrValue::VarLenAsciiString(value.clone()));
        file.commit().unwrap();
        assert_eq!(
            attributes(&file, owner)["label"],
            AttrValue::VarLenAsciiString(value.clone())
        );
        let state = Checkpoint::read("replacement", &file);
        assert!(state.file_bytes - state.reusable_bytes >= u64::try_from(PAYLOAD_BYTES).unwrap());
        sizes.push(state.file_bytes);
        complements.push(state.file_bytes - state.reusable_bytes);
        if round == 3 {
            checkpoints.push(Checkpoint::read("four replacements", &file));
        }
        if round == 5 {
            file.close().unwrap();
            file_space_oracle::assert_persisted_sections(&path);
            fixture::assert_contents(&path, owner, storage, Label::Ascii(&value));
            file = File::open_rw_with_options(&path, access_properties()).unwrap();
            checkpoints.push(Checkpoint::read("six and reopen", &file));
        }
    }
    let early_peak = sizes[..4].iter().copied().max().unwrap();
    let late_peak = sizes[4..].iter().copied().max().unwrap();
    assert!(
        late_peak <= early_peak + 2 * u64::try_from(PAYLOAD_BYTES).unwrap() + 4 * PAGE_BYTES,
        "file sizes: {sizes:?}"
    );
    let late_complements = &complements[4..];
    assert!(
        late_complements.iter().max().unwrap() - late_complements.iter().min().unwrap()
            <= 4 * PAGE_BYTES,
        "nonfree-byte observations: {complements:?}"
    );
    checkpoints.push(Checkpoint::read("twelve replacements", &file));
    stage_guard_rewrite(&file);
    remove(&file, owner);
    file.commit().unwrap();
    assert!(!attributes(&file, owner).contains_key("label"));
    checkpoints.push(Checkpoint::read("removed", &file));
    file.close().unwrap();
    file_space_oracle::assert_persisted_sections(&path);
    fixture::assert_contents(&path, owner, storage, Label::Missing);
    let file = File::open_rw_with_options(&path, access_properties()).unwrap();
    stage_guard_rewrite(&file);
    set(
        &file,
        owner,
        AttrValue::VarLenAsciiString(payload(REPLACEMENTS)),
    );
    file.commit().unwrap();
    checkpoints.push(Checkpoint::read("restored after reopen", &file));
    let final_size = file.file_size();
    assert!(final_size <= late_peak + u64::try_from(PAYLOAD_BYTES).unwrap() + 4 * PAGE_BYTES);
    file.close().unwrap();
    fixture::assert_contents(&path, owner, storage, Label::Ascii(&payload(REPLACEMENTS)));
    let observation = file_space_oracle::observe(&path, "attribute collection reuse", "restored");
    if let Some(name) = snapshot_name(strategy, owner, storage) {
        let mut report = Report::new();
        report.table(
            "Configuration",
            ["Property", "Value"],
            [
                [
                    Value::text("Attribute owner"),
                    Value::text(format!("{owner:?}")),
                ],
                [
                    Value::text("Initial attribute storage"),
                    Value::text(format!("{storage:?}")),
                ],
            ],
        );
        report.metrics(
            "Workload",
            "Value",
            [
                ("Replacement commits", u64::try_from(REPLACEMENTS).unwrap()),
                (
                    "Payload bytes per replacement",
                    u64::try_from(PAYLOAD_BYTES).unwrap(),
                ),
                ("Guard bytes", u64::try_from(fixture::GUARD_BYTES).unwrap()),
            ],
        );
        report.table(
            "Confirmed session state",
            ["Phase", "File bytes", "Reusable bytes", "Reusable extents"],
            checkpoints.iter().map(|row| {
                [
                    Value::text(row.phase),
                    Value::Number(row.file_bytes),
                    Value::Number(row.reusable_bytes),
                    Value::Number(row.reusable_extents),
                ]
            }),
        );
        file_space::snapshot(
            name,
            &format!("{}\n\n{}", report.finish(), observation.render()),
        );
    }
}

struct Checkpoint {
    phase: &'static str,
    file_bytes: u64,
    reusable_bytes: u64,
    reusable_extents: u64,
}

impl Checkpoint {
    fn read(phase: &'static str, file: &File) -> Self {
        let stats = file.reusable_space_stats().unwrap();
        let reusable = file.reusable_free_sections().unwrap();
        test_util_hdf5::assert_free_sections_consistent!(
            &stats,
            &reusable,
            hdf5_pure::PhysicalAddress
        );
        Self {
            phase,
            file_bytes: stats.logical_size(),
            reusable_bytes: stats.reusable_free_bytes(),
            reusable_extents: u64::try_from(reusable.section_count()).unwrap(),
        }
    }
}

fn stage_guard_rewrite(file: &File) {
    if file.group("legacy_trigger").is_ok() {
        if file.dataset("legacy_trigger_copy").is_ok() {
            file.root().delete("legacy_trigger_copy").unwrap();
        }
        file.root().delete("legacy_trigger").unwrap();
    } else {
        file.copy("guard", "legacy_trigger_copy").unwrap();
    }
    file.root().create_group("legacy_trigger").unwrap();
    file.root().create_group("legacy_trigger/child").unwrap();
}

fn access_properties() -> FileAccessProperties {
    FileAccessProperties::new().with_persisted_free_space_policy(PersistedFreeSpacePolicy::Strict)
}

fn snapshot_name(
    strategy: PersistedStrategy,
    owner: Owner,
    storage: Storage,
) -> Option<&'static str> {
    match (strategy, owner, storage) {
        (PersistedStrategy::FsmAggr, Owner::Root, Storage::Compact) => {
            Some("attribute_reuse_fsm_root_compact")
        }
        (PersistedStrategy::FsmAggr, Owner::Dataset, Storage::Dense) => {
            Some("attribute_reuse_fsm_dataset_dense")
        }
        (PersistedStrategy::Page, Owner::Group, Storage::Dense) => {
            Some("attribute_reuse_page_group_dense")
        }
        (PersistedStrategy::Page, Owner::Root, Storage::Compact) => {
            Some("attribute_reuse_page_root_compact")
        }
        _ => None,
    }
}

fn assert_storage(path: &Path, owner: Owner, storage: Storage) {
    let bytes = fs::read(path).unwrap();
    let file = File::open(path).unwrap();
    let superblock = file.superblock();
    let address = match owner {
        Owner::Root => file
            .resolve_address(superblock.root_group_address())
            .unwrap(),
        Owner::Dataset | Owner::Group => storage::root_object_address(&file, &bytes, owner.path()),
    };
    let header = hdf5_pure_metadata::__private::object_header::parse_with_base(
        &bytes,
        AccessMode::ReadOnly,
        usize::try_from(address.get()).unwrap(),
        FormatWidths {
            offsets: superblock.offset_size(),
            lengths: superblock.length_size(),
        },
        superblock.base_address(),
    )
    .unwrap();
    let info = header
        .message_bodies()
        .find(|(message, _)| message.msg_type == MessageType::ATTRIBUTE_INFO)
        .map(|(_, body)| {
            body.decode::<AttributeInfoMessage>(superblock.offset_size())
                .unwrap()
                .into_value()
        });
    let dense = matches!(storage, Storage::Dense);
    assert_eq!(
        info.as_ref()
            .is_some_and(|info| info.fractal_heap_address().is_some()),
        dense
    );
    assert_eq!(
        info.as_ref()
            .is_some_and(|info| info.btree_name_index_address().is_some()),
        dense
    );
    assert_eq!(
        header
            .messages
            .iter()
            .filter(|message| message.msg_type == MessageType::ATTRIBUTE)
            .count(),
        usize::from(!dense)
    );
    file.close().unwrap();
}

fn set(file: &File, owner: Owner, value: AttrValue) {
    match owner {
        Owner::Dataset => file
            .dataset(owner.path())
            .unwrap()
            .set_attr("label", value)
            .unwrap(),
        Owner::Group => file
            .group(owner.path())
            .unwrap()
            .set_attr("label", value)
            .unwrap(),
        Owner::Root => file.root().set_attr("label", value).unwrap(),
    }
}

fn remove(file: &File, owner: Owner) {
    match owner {
        Owner::Dataset => file
            .dataset(owner.path())
            .unwrap()
            .remove_attr("label")
            .unwrap(),
        Owner::Group => file
            .group(owner.path())
            .unwrap()
            .remove_attr("label")
            .unwrap(),
        Owner::Root => file.root().remove_attr("label").unwrap(),
    }
}

fn attributes(file: &File, owner: Owner) -> BTreeMap<String, AttrValue> {
    match owner {
        Owner::Dataset => file.dataset(owner.path()).unwrap().attrs().unwrap(),
        Owner::Group => file.group(owner.path()).unwrap().attrs().unwrap(),
        Owner::Root => file.root().attrs().unwrap(),
    }
}

fn payload(round: usize) -> String {
    let prefix = format!("round {round}: ");
    format!("{prefix}{}", "x".repeat(PAYLOAD_BYTES - prefix.len()))
}

const REPLACEMENTS: usize = 12;
const PAYLOAD_BYTES: usize = 24_000;
const PAGE_BYTES: u64 = FileSpacePageSize::DEFAULT.get();
