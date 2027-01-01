use std::fs;
use std::path::Path;

use hdf5_pure_core::AttrValue;
use hdf5_pure_core::Link;
use hdf5_pure_core::MaxExtent;
use rstest::rstest;

use super::{CreationState, StagedGroupCreation, StagedKind, StagedOp};
use crate::creation_order::CreationOrder;
use crate::edit::{AppendBuilder, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_lock::FileLocking;
use crate::link_phase_change::LinkPhaseChange;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _};
use crate::writer::FileBuilder;

#[test]
fn failed_batch_restores_every_staged_operation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edits.h5");
    let source_path = dir.path().join("source.h5");
    let mut engine = open_session(&path);
    let source = source_file(&source_path);
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("retained").unwrap(), dataset(&[8]))
        .unwrap();
    let mark = engine.staged.mark();

    let err = engine
        .stage_atomically(|session| {
            session.stage_operations(&source)?;
            Err::<(), Error>(Error::EditUnsupported("batch failed"))
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::EditUnsupported("batch failed")),
        "{err:?}"
    );
    assert_eq!(engine.staged.mark(), mark);
    assert_eq!(
        engine
            .staged_object(&ObjectPathBuf::parse("retained").unwrap())
            .unwrap()
            .kind,
        StagedKind::Dataset
    );
    assert!(
        engine
            .staged_object(&ObjectPathBuf::parse("created").unwrap())
            .is_none()
    );
    assert!(
        engine
            .staged_object(&ObjectPathBuf::parse("group").unwrap())
            .is_none()
    );
    assert_eq!(
        engine
            .staged_children(&ObjectPathBuf::root())
            .into_iter()
            .map(|child| (child.name, child.kind, child.replaces_link))
            .collect::<Vec<_>>(),
        vec![("retained".to_owned(), StagedKind::Dataset, false)]
    );

    engine.stage_operations(&source).unwrap();
    engine.commit().unwrap();
    assert!(engine.staged.is_empty());
    drop(engine);
    assert_contents(&path);
    assert_eq!(
        File::open(&path)
            .unwrap()
            .dataset("retained")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        vec![8]
    );
}

#[test]
fn rejected_commit_discards_every_staged_operation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("edits.h5");
    let source_path = dir.path().join("source.h5");
    let mut engine = open_session(&path);
    let source = source_file(&source_path);
    engine.stage_operations(&source).unwrap();
    engine
        .stage_created_dataset(
            &ObjectPathBuf::parse("missing/pending").unwrap(),
            dataset(&[9]),
        )
        .unwrap();
    let before = engine.page_publication_snapshot().unwrap();

    let err = engine.commit().unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "missing");
    assert_eq!(engine.page_publication_snapshot().unwrap(), before);
    assert_eq!(
        fs::metadata(&path).unwrap().len(),
        u64::try_from(before.len()).unwrap()
    );
    assert!(engine.staged.is_empty());
    assert!(
        engine
            .staged_dataset_meta(&ObjectPathBuf::parse("created").unwrap())
            .is_none()
    );
    assert!(
        engine
            .staged_object(&ObjectPathBuf::parse("group").unwrap())
            .is_none()
    );
    assert!(engine.staged_children(&ObjectPathBuf::root()).is_empty());

    engine.stage_operations(&source).unwrap();
    engine.commit().unwrap();
    assert!(engine.staged.is_empty());
    drop(engine);
    assert_contents(&path);
}

#[rstest]
#[case::retain_outer(true)]
#[case::rollback_outer(false)]
fn nested_batches_restore_indexes_and_keep_the_outer_guard(#[case] retain_outer: bool) {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = open_session(&dir.path().join("edits.h5"));
    let outer_path = ObjectPathBuf::parse("outer").unwrap();
    let inner_path = ObjectPathBuf::parse("inner").unwrap();
    let result = engine.stage_atomically(|outer| {
        outer.create_group(&outer_path)?;
        let err = outer
            .stage_atomically(|inner| {
                inner.create_group(&inner_path)?;
                inner.stage_created_dataset(
                    &ObjectPathBuf::parse("inner/pending").unwrap(),
                    dataset(&[1]),
                )?;
                Err::<(), Error>(Error::EditUnsupported("inner failed"))
            })
            .unwrap_err();
        assert!(
            matches!(err, Error::EditUnsupported("inner failed")),
            "{err:?}"
        );
        let err = outer.delete(&outer_path).unwrap_err();
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "an edit that changes or discards an already-staged object cannot be made \
                 inside an atomic staging batch, whose undo drops additions only"
                )
            ),
            "{err:?}"
        );
        if retain_outer {
            Ok(())
        } else {
            Err(Error::EditUnsupported("outer failed"))
        }
    });
    if retain_outer {
        result.unwrap();
        assert_eq!(
            engine.staged_object(&outer_path).unwrap().kind,
            StagedKind::Group
        );
        engine.delete(&outer_path).unwrap();
    } else {
        let err = result.unwrap_err();
        assert!(
            matches!(err, Error::EditUnsupported("outer failed")),
            "{err:?}"
        );
        assert!(engine.staged_object(&outer_path).is_none());
    }
    assert!(engine.staged.is_empty());
    assert!(engine.staged_object(&inner_path).is_none());
    assert!(
        engine
            .staged_object(&ObjectPathBuf::parse("inner/pending").unwrap())
            .is_none()
    );
    engine.create_group(&inner_path).unwrap();
    engine
        .stage_created_dataset(
            &ObjectPathBuf::parse("inner/pending").unwrap(),
            dataset(&[2]),
        )
        .unwrap();
    assert_eq!(
        engine
            .staged_dataset_meta(&ObjectPathBuf::parse("inner/pending").unwrap())
            .unwrap()
            .dimensions,
        vec![1]
    );
    engine.commit().unwrap();
    drop(engine);
    dir.close().unwrap();
}

#[test]
fn create_group_defaults_properties_and_preserves_repeated_identity_across_rollback_and_discard() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("groups.h5");
    let mut engine = open_session(&path);
    let alpha = ObjectPathBuf::parse("alpha").unwrap();
    let beta = ObjectPathBuf::parse("beta").unwrap();
    let child = ObjectPathBuf::parse("alpha/child").unwrap();
    let default_group = ObjectPathBuf::parse("default_group").unwrap();

    let alpha_id = engine.create_group(&alpha).unwrap();
    let staged_alpha = engine.staged_object(&alpha).unwrap();
    assert_eq!(staged_alpha.kind, StagedKind::Group);
    assert_eq!(staged_alpha.creation, alpha_id);

    let err = engine
        .stage_atomically(|session| {
            let repeated = session.create_group(&alpha)?;
            assert_eq!(repeated, alpha_id);
            session.create_group(&beta)?;
            Err::<(), Error>(Error::EditUnsupported("rollback groups"))
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::EditUnsupported("rollback groups")),
        "{err:?}"
    );
    assert_eq!(engine.staged_object(&alpha).unwrap().creation, alpha_id);
    assert!(engine.staged_object(&beta).is_none());
    assert_eq!(
        engine
            .staged_children(&ObjectPathBuf::root())
            .into_iter()
            .map(|entry| (entry.name, entry.creation))
            .collect::<Vec<_>>(),
        vec![("alpha".to_owned(), alpha_id)]
    );

    let repeated = engine.create_group(&alpha).unwrap();
    assert_eq!(repeated, alpha_id);
    let child_id = engine.create_group(&child).unwrap();
    assert_eq!(
        engine
            .staged_children(&ObjectPathBuf::root())
            .into_iter()
            .map(|entry| (entry.name, entry.creation))
            .collect::<Vec<_>>(),
        vec![("alpha".to_owned(), alpha_id)]
    );

    engine.delete(&alpha).unwrap();
    assert_eq!(engine.creation_state(alpha_id), CreationState::Discarded);
    assert_eq!(engine.creation_state(child_id), CreationState::Discarded);
    assert!(engine.staged_object(&alpha).is_none());
    assert!(engine.staged_object(&child).is_none());
    assert!(engine.staged_children(&ObjectPathBuf::root()).is_empty());
    assert!(!engine.has_staged_edits());

    engine.create_group(&default_group).unwrap();
    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let group = file.group("default_group").unwrap();
    assert_eq!(
        group.link_phase_change().unwrap(),
        LinkPhaseChange::default()
    );
    assert_eq!(
        group.link_creation_order().unwrap(),
        CreationOrder::Untracked
    );
    drop(file);
    dir.close().unwrap();
}

#[rstest]
#[case::default_thresholds(LinkPhaseChange::default())]
#[case::always_dense(LinkPhaseChange::AlwaysDense)]
#[case::custom_thresholds(LinkPhaseChange::from_constants::<1, 1>())]
fn staged_group_creation_properties_propagate_through_commit(
    #[case] phase_change: LinkPhaseChange,
    #[values(
        CreationOrder::Untracked,
        CreationOrder::Tracked,
        CreationOrder::Indexed
    )]
    creation_order: CreationOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group_props.h5");
    let mut engine = open_session(&path);
    let group_path = ObjectPathBuf::parse("configured").unwrap();
    let creation = engine.creations.issue();
    engine
        .staged
        .push(StagedOp::CreateGroup(StagedGroupCreation {
            path: group_path.clone(),
            creation,
            link_phase_change: phase_change,
            link_creation_order: creation_order,
        }));
    engine
        .stage_created_dataset(
            &ObjectPathBuf::parse("configured/first").unwrap(),
            dataset(&[1]),
        )
        .unwrap();
    engine
        .stage_created_dataset(
            &ObjectPathBuf::parse("configured/second").unwrap(),
            dataset(&[2]),
        )
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let group = file.group("configured").unwrap();
    assert_eq!(group.link_phase_change().unwrap(), phase_change);
    assert_eq!(group.link_creation_order().unwrap(), creation_order);
    let links: Vec<Link> = group
        .links()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(links.len(), 2);
    let orders: Vec<Option<u64>> = links.iter().map(Link::creation_order).collect();
    if matches!(creation_order, CreationOrder::Untracked) {
        assert_eq!(orders, vec![None, None]);
    } else {
        let mut sorted = orders;
        sorted.sort();
        assert_eq!(sorted, vec![Some(0), Some(1)]);
    }
    assert_eq!(group.dataset("first").unwrap().read::<i32>().unwrap(), [1]);
    assert_eq!(group.dataset("second").unwrap().read::<i32>().unwrap(), [2]);
    drop(file);
    dir.close().unwrap();
}

#[test]
fn staged_children_under_matching_parents_resolves_group_parents() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("alias_parents.h5");
    let mut builder = FileBuilder::new();
    builder.create_group("existing");
    builder.write(&path).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let existing = ObjectPathBuf::parse("existing").unwrap();
    let sub = ObjectPathBuf::parse("existing/sub").unwrap();
    let nested = ObjectPathBuf::parse("existing/sub/nested").unwrap();
    let sub_id = engine.create_group(&sub).unwrap();
    engine.create_group(&nested).unwrap();

    let children = engine.staged_children_under_matching_parents(|parent| parent == &existing);
    assert_eq!(
        children
            .into_iter()
            .map(|child| (child.name, child.path, child.kind, child.creation))
            .collect::<Vec<_>>(),
        vec![("sub".to_owned(), sub, StagedKind::Group, sub_id)]
    );
    drop(engine);
    dir.close().unwrap();
}

#[test]
fn discarding_first_staged_group_preserves_unrelated_appends_and_reindexes_remaining_groups() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("discard_reindex.h5");
    let mut engine = open_session(&path);

    let mut append = AppendBuilder::new();
    append.append::<i32>(&[3]);
    engine
        .stage_dataset_append(&ObjectPathBuf::parse("appendable").unwrap(), append)
        .unwrap();
    let first = ObjectPathBuf::parse("first").unwrap();
    let second = ObjectPathBuf::parse("second").unwrap();
    engine.create_group(&first).unwrap();
    let second_id = engine.create_group(&second).unwrap();

    engine.delete(&first).unwrap();
    assert!(engine.staged_object(&first).is_none());
    let surviving = engine.staged_object(&second).unwrap();
    assert_eq!(surviving.kind, StagedKind::Group);
    assert_eq!(surviving.creation, second_id);

    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("appendable").unwrap().read::<i32>().unwrap(),
        [1, 3]
    );
    assert!(file.group("second").unwrap().datasets().unwrap().is_empty());
    let err = file.group("first").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "first");
    drop(file);
    dir.close().unwrap();
}

fn open_session(path: &Path) -> WriteEngine {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("appendable")
        .with_data::<i32>(&[1])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[1]);
    builder.create_dataset("overwritten").with_data::<i32>(&[1]);
    builder.create_dataset("attributed").with_data::<i32>(&[1]);
    builder.create_dataset("deleted").with_data::<i32>(&[1]);
    builder.write(path).unwrap();
    WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap()
}

fn source_file(path: &Path) -> File {
    let mut builder = FileBuilder::new();
    builder.create_dataset("source").with_data::<i32>(&[4]);
    builder.write(path).unwrap();
    File::open(path).unwrap()
}

impl WriteEngine {
    fn stage_operations(&mut self, source: &File) -> Result<(), Error> {
        self.stage_created_dataset(&ObjectPathBuf::parse("created").unwrap(), dataset(&[7]))?;
        self.stage_dataset_write(&ObjectPathBuf::parse("overwritten").unwrap(), dataset(&[2]))?;
        let mut append = AppendBuilder::new();
        append.append::<i32>(&[3]);
        self.stage_dataset_append(&ObjectPathBuf::parse("appendable").unwrap(), append)?;
        self.create_group(&ObjectPathBuf::parse("group").unwrap())?;
        self.set_group_attr(&ObjectPathBuf::root(), "label", AttrValue::I32(5))?;
        self.set_dataset_attr(
            &ObjectPathBuf::parse("attributed").unwrap(),
            "label",
            AttrValue::I32(6),
        )?;
        self.delete(&ObjectPathBuf::parse("deleted").unwrap())?;
        self.copy(
            &ObjectPathBuf::parse("overwritten").unwrap(),
            &ObjectPathBuf::parse("copied").unwrap(),
        )?;
        self.copy_from(
            source,
            &ObjectPathBuf::parse("source").unwrap(),
            &ObjectPathBuf::parse("foreign").unwrap(),
        )?;
        Ok(())
    }
}

fn dataset(values: &[i32]) -> DatasetBuilder {
    let mut builder = DatasetBuilder::new("");
    builder.with_data::<i32>(values);
    builder
}

fn assert_contents(path: &Path) {
    let file = File::open(path).unwrap();
    assert_eq!(
        file.dataset("created").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
    assert_eq!(
        file.dataset("overwritten").unwrap().read::<i32>().unwrap(),
        vec![2]
    );
    assert_eq!(
        file.dataset("appendable").unwrap().read::<i32>().unwrap(),
        vec![1, 3]
    );
    assert_eq!(
        file.dataset("copied").unwrap().read::<i32>().unwrap(),
        vec![1]
    );
    assert_eq!(
        file.dataset("foreign").unwrap().read::<i32>().unwrap(),
        vec![4]
    );
    assert!(file.group("group").unwrap().datasets().unwrap().is_empty());
    assert_eq!(
        file.root().attrs().unwrap().get("label"),
        Some(&AttrValue::I32(5))
    );
    assert_eq!(
        file.dataset("attributed")
            .unwrap()
            .attrs()
            .unwrap()
            .get("label"),
        Some(&AttrValue::I32(6))
    );
    let err = file.dataset("deleted").unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "deleted");
}
