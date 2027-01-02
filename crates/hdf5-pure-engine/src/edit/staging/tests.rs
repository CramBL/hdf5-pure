use std::fs;
use std::path::Path;

use hdf5_pure_core::ArrayType;
use hdf5_pure_core::AttrValue;
use hdf5_pure_core::CharacterSet;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::ExternalLink;
use hdf5_pure_core::IterationOrder;
use hdf5_pure_core::Link;
use hdf5_pure_core::LinkTarget;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::SoftLink;
use hdf5_pure_core::StringPadding;
use hdf5_pure_core::VariableLengthType;
use hdf5_pure_format::__private::write;
use rstest::rstest;
use test_util::group_info::GroupInfo as WireGroupInfo;
use test_util::image::Image;
use test_util::legacy;
use test_util::link_info::{Body as LinkInfoBody, CreationIndex, Width as LinkInfoWidth};
use test_util::link_message::{HardLink, UserDefinedLink};
use test_util::object_header::{Message, MessageType, v2};
use test_util::superblock::v2::Superblock;
use test_util::widths::Widths;
use test_util_hdf5::storage;

use super::{CreationState, StagedKind, StagedTarget};
use crate::creation_order::CreationOrder;
use crate::edit::{AppendBuilder, WriteEngine};
use crate::error::{Error, FormatError};
use crate::file_lock::FileLocking;
use crate::link_phase_change::LinkPhaseChange;
use crate::object_path::ObjectPathBuf;
use crate::reader::File;
use crate::type_builders::{DatasetBuilder, DatasetBuilderExt as _, StagedSymbolicTarget};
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
    assert!(matches!(
        engine
            .staged_object(&ObjectPathBuf::parse("retained").unwrap())
            .unwrap()
            .target,
        StagedTarget::Creation {
            kind: StagedKind::Dataset,
            ..
        }
    ));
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
    assert!(
        engine
            .staged_object(&ObjectPathBuf::parse("soft").unwrap())
            .is_none()
    );
    assert!(
        engine
            .staged_object(&ObjectPathBuf::parse("external").unwrap())
            .is_none()
    );
    assert_eq!(
        engine
            .staged_children(&ObjectPathBuf::root())
            .into_iter()
            .map(|child| (
                child.name,
                child.target.to_link_target(),
                child.replaces_link
            ))
            .collect::<Vec<_>>(),
        vec![("retained".to_owned(), LinkTarget::Hard, false)]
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
        assert!(matches!(
            engine.staged_object(&outer_path).unwrap().target,
            StagedTarget::Creation {
                kind: StagedKind::Group,
                ..
            }
        ));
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
    assert_eq!(
        staged_alpha.target,
        StagedTarget::Creation {
            kind: StagedKind::Group,
            creation: alpha_id,
        }
    );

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
    assert_eq!(
        engine.staged_object(&alpha).unwrap().target,
        StagedTarget::Creation {
            kind: StagedKind::Group,
            creation: alpha_id,
        }
    );
    assert!(engine.staged_object(&beta).is_none());
    assert_eq!(
        engine
            .staged_children(&ObjectPathBuf::root())
            .into_iter()
            .map(|entry| (entry.name, entry.target))
            .collect::<Vec<_>>(),
        vec![(
            "alpha".to_owned(),
            StagedTarget::Creation {
                kind: StagedKind::Group,
                creation: alpha_id,
            }
        )]
    );

    let repeated = engine.create_group(&alpha).unwrap();
    assert_eq!(repeated, alpha_id);
    let child_id = engine.create_group(&child).unwrap();
    assert_eq!(
        engine
            .staged_children(&ObjectPathBuf::root())
            .into_iter()
            .map(|entry| (entry.name, entry.target))
            .collect::<Vec<_>>(),
        vec![(
            "alpha".to_owned(),
            StagedTarget::Creation {
                kind: StagedKind::Group,
                creation: alpha_id,
            }
        )]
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
    engine
        .create_group_with_properties(&group_path, Some(phase_change), Some(creation_order))
        .unwrap();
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

    let bytes = fs::read(&path).unwrap();
    assert_eq!(
        storage::group_link_storage(&bytes, "configured")
            .info()
            .fractal_heap_address()
            .is_some(),
        2 > usize::from(phase_change.max_compact())
    );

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
            .map(|child| (child.name, child.path, child.target))
            .collect::<Vec<_>>(),
        vec![(
            "sub".to_owned(),
            sub,
            StagedTarget::Creation {
                kind: StagedKind::Group,
                creation: sub_id,
            }
        )]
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
    assert_eq!(
        surviving.target,
        StagedTarget::Creation {
            kind: StagedKind::Group,
            creation: second_id,
        }
    );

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

#[test]
fn discarding_staged_group_preserves_unrelated_writes_attrs_and_copies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("discard_preserve.h5");
    let source_path = dir.path().join("source.h5");
    let mut engine = open_session(&path);
    let source = source_file(&source_path);

    engine
        .stage_dataset_write(&ObjectPathBuf::parse("overwritten").unwrap(), dataset(&[2]))
        .unwrap();
    engine
        .set_dataset_attr(
            &ObjectPathBuf::parse("attributed").unwrap(),
            "label",
            AttrValue::I32(6),
        )
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("overwritten").unwrap(),
            &ObjectPathBuf::parse("copied").unwrap(),
        )
        .unwrap();
    engine
        .copy_from(
            &source,
            &ObjectPathBuf::parse("source").unwrap(),
            &ObjectPathBuf::parse("foreign").unwrap(),
        )
        .unwrap();
    let discarded = ObjectPathBuf::parse("discarded").unwrap();
    engine.create_group(&discarded).unwrap();
    engine.delete(&discarded).unwrap();
    engine.commit().unwrap();
    drop((source, engine));

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("overwritten").unwrap().read::<i32>().unwrap(),
        [2]
    );
    assert_eq!(
        file.dataset("attributed")
            .unwrap()
            .attrs()
            .unwrap()
            .get("label"),
        Some(&AttrValue::I32(6))
    );
    assert_eq!(file.dataset("copied").unwrap().read::<i32>().unwrap(), [1]);
    assert_eq!(file.dataset("foreign").unwrap().read::<i32>().unwrap(), [4]);
    file.close().unwrap();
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
        self.create_soft_link(
            &ObjectPathBuf::parse("soft").unwrap(),
            SoftLink::new("/created").unwrap(),
        )?;
        self.create_external_link(
            &ObjectPathBuf::parse("external").unwrap(),
            ExternalLink::new("source.h5", "/source").unwrap(),
        )?;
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
        file.root().link("soft").unwrap().unwrap().target(),
        &LinkTarget::Soft(SoftLink::new("/created").unwrap())
    );
    assert_eq!(
        file.root().link("external").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("source.h5", "/source").unwrap())
    );
    assert_eq!(
        file.dataset("soft").unwrap().read::<i32>().unwrap(),
        vec![7]
    );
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

#[rstest]
#[case::empty("")]
#[case::root("/")]
#[case::dot(".")]
fn symbolic_link_creation_rejects_root_paths(#[case] spelling: &str) {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = open_session(&dir.path().join("root_sym.h5"));
    let root_path = ObjectPathBuf::parse(spelling).unwrap();

    let soft_err = engine
        .create_soft_link(&root_path, SoftLink::new("/created").unwrap())
        .unwrap_err();
    assert!(
        matches!(
            soft_err,
            Error::EditUnsupported("cannot create a symbolic link at the root group")
        ),
        "{soft_err:?}"
    );
    let ext_err = engine
        .create_external_link(&root_path, ExternalLink::new("f.h5", "/d").unwrap())
        .unwrap_err();
    assert!(
        matches!(
            ext_err,
            Error::EditUnsupported("cannot create a symbolic link at the root group")
        ),
        "{ext_err:?}"
    );
    assert!(!engine.has_staged_edits());
    assert!(!engine.has_staged_creations());
    drop(engine);
    dir.close().unwrap();
}

#[test]
fn symbolic_link_staging_rejects_collisions_descendants_ancestors_and_active_appenders() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("collisions.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("appendable")
        .with_data::<i32>(&[1])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[1]);
    builder.create_dataset("hard_ds").with_data::<i32>(&[2]);
    builder.create_soft_link("committed_soft", SoftLink::new("/hard_ds").unwrap());
    builder.create_soft_link("committed_dangling", SoftLink::new("/missing").unwrap());
    builder.create_external_link(
        "committed_ext",
        ExternalLink::new("other.h5", "/d").unwrap(),
    );
    builder.create_group_with("dense", |group| {
        group.with_link_phase_change(LinkPhaseChange::AlwaysDense);
        group.create_soft_link("dense_soft", SoftLink::new("/hard_ds").unwrap());
    });
    builder.write(&path).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();

    for existing in [
        "hard_ds",
        "committed_soft",
        "committed_dangling",
        "committed_ext",
        "dense/dense_soft",
    ] {
        let target_path = ObjectPathBuf::parse(existing).unwrap();
        let err = engine
            .create_soft_link(&target_path, SoftLink::new("/other").unwrap())
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::EditUnsupported("a link with this name already exists in the target group")
            ),
            "{existing}: {err:?}"
        );
    }

    engine
        .create_group(&ObjectPathBuf::parse("staged_group").unwrap())
        .unwrap();
    engine
        .stage_created_dataset(&ObjectPathBuf::parse("staged_ds").unwrap(), dataset(&[5]))
        .unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("staged_soft").unwrap(),
            SoftLink::new("/hard_ds").unwrap(),
        )
        .unwrap();
    engine
        .create_external_link(
            &ObjectPathBuf::parse("staged_ext").unwrap(),
            ExternalLink::new("other.h5", "/d").unwrap(),
        )
        .unwrap();

    for occupied in ["staged_group", "staged_ds", "staged_soft", "staged_ext"] {
        let p = ObjectPathBuf::parse(occupied).unwrap();
        let err = engine
            .create_soft_link(&p, SoftLink::new("/x").unwrap())
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "this session already stages an object with this name in the target group\n\
                     HINT: delete it to discard that creation before staging another in its place"
                )
            ),
            "{occupied}: {err:?}"
        );
    }

    for sym in ["staged_soft", "staged_ext"] {
        let p = ObjectPathBuf::parse(sym).unwrap();
        let grp_err = engine.create_group(&p).unwrap_err();
        assert!(
            matches!(
                grp_err,
                Error::EditUnsupported(
                    "this session already stages an object with this name in the target group\n\
                     HINT: delete it to discard that creation before staging another in its place"
                )
            ),
            "{grp_err:?}"
        );
        let ds_err = engine.stage_created_dataset(&p, dataset(&[1])).unwrap_err();
        assert!(
            matches!(
                ds_err,
                Error::EditUnsupported(
                    "this session already stages an object with this name in the target group\n\
                     HINT: delete it to discard that creation before staging another in its place"
                )
            ),
            "{ds_err:?}"
        );

        let child = ObjectPathBuf::parse(&format!("{sym}/child")).unwrap();
        for err in [
            engine.create_group(&child).unwrap_err(),
            engine
                .stage_created_dataset(&child, dataset(&[1]))
                .unwrap_err(),
            engine
                .create_soft_link(&child, SoftLink::new("/x").unwrap())
                .unwrap_err(),
        ] {
            assert!(
                matches!(
                    err,
                    Error::EditUnsupported("cannot stage a child under a staged symbolic link")
                ),
                "{err:?}"
            );
        }
    }

    engine
        .create_group(&ObjectPathBuf::parse("parent_g/child_g").unwrap())
        .unwrap();
    engine
        .stage_created_dataset(
            &ObjectPathBuf::parse("parent_d/child_d").unwrap(),
            dataset(&[1]),
        )
        .unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("parent_s/child_s").unwrap(),
            SoftLink::new("/x").unwrap(),
        )
        .unwrap();
    for ancestor in ["parent_g", "parent_d", "parent_s"] {
        let err = engine
            .create_soft_link(
                &ObjectPathBuf::parse(ancestor).unwrap(),
                SoftLink::new("/x").unwrap(),
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::EditUnsupported(
                    "cannot stage a symbolic link at a path that already has staged children"
                )
            ),
            "{ancestor}: {err:?}"
        );
    }

    engine.discard_staged_edits();
    let claim = engine
        .claim_for_appender(Some(&ObjectPathBuf::parse("appendable").unwrap()))
        .unwrap();
    let claim_err = engine
        .create_soft_link(
            &ObjectPathBuf::parse("appendable").unwrap(),
            SoftLink::new("/x").unwrap(),
        )
        .unwrap_err();
    assert!(
        matches!(
            claim_err,
            Error::EditUnsupported(
                "this dataset has a live buffered appender holding elements only its own flush \
                 can write, and this edit would stop that flush\n\
                 HINT: finish or discard the appender first"
            )
        ),
        "{claim_err:?}"
    );
    engine.release_appender_claim(claim);
    drop(engine);
    dir.close().unwrap();
}

#[test]
fn symbolic_link_collision_detects_committed_symbol_table_and_user_defined_links() {
    let dir = tempfile::tempdir().unwrap();

    let v1_path = dir.path().join("legacy.h5");
    fs::write(&v1_path, legacy::nested_groups()).unwrap();
    let mut v1_engine = WriteEngine::open_with_locking(&v1_path, FileLocking::Enabled).unwrap();
    let v1_err = v1_engine
        .create_soft_link(
            &ObjectPathBuf::parse("a").unwrap(),
            SoftLink::new("/other").unwrap(),
        )
        .unwrap_err();
    assert!(
        matches!(
            v1_err,
            Error::EditUnsupported("a link with this name already exists in the target group")
        ),
        "{v1_err:?}"
    );
    drop(v1_engine);

    let ud_path = dir.path().join("udl.h5");
    let mut image = Image::starting_with(&[0; 48]);
    let child_addr = image.append(&v2::Header::new().build()) as u64;
    let ud_body = UserDefinedLink::new(b"ud", 187, b"opaque").unwrap().build();
    let hard_body = HardLink::new("sub", child_addr).build(Widths::EIGHT);
    let root_addr = image.append(
        &v2::Header::new()
            .message(Message::new(MessageType::LINK, &hard_body))
            .message(Message::new(MessageType::LINK, &ud_body))
            .build(),
    ) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&ud_path, image.build()).unwrap();

    let mut ud_engine = WriteEngine::open_with_locking(&ud_path, FileLocking::Enabled).unwrap();
    let ud_err = ud_engine
        .create_soft_link(
            &ObjectPathBuf::parse("ud").unwrap(),
            SoftLink::new("/sub").unwrap(),
        )
        .unwrap_err();
    assert!(
        matches!(
            ud_err,
            Error::EditUnsupported("a link with this name already exists in the target group")
        ),
        "{ud_err:?}"
    );
    drop(ud_engine);
    dir.close().unwrap();
}

#[test]
fn discarding_staged_symbolic_links_reindexes_siblings_and_preserves_committed_deletions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("discard_sym.h5");
    let mut builder = FileBuilder::new();
    builder.create_soft_link("committed_soft", SoftLink::new("/a").unwrap());
    builder.create_group("existing");
    builder.write(&path).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    let first = ObjectPathBuf::parse("first_sym").unwrap();
    let second = ObjectPathBuf::parse("second_sym").unwrap();
    let committed = ObjectPathBuf::parse("committed_soft").unwrap();
    let nested_group = ObjectPathBuf::parse("staged_grp").unwrap();
    let nested_sym = ObjectPathBuf::parse("staged_grp/nested_sym").unwrap();

    engine
        .create_soft_link(&first, SoftLink::new("/one").unwrap())
        .unwrap();
    assert!(engine.has_staged_creations());
    assert!(engine.has_staged_edits());
    engine
        .create_external_link(&second, ExternalLink::new("f.h5", "/two").unwrap())
        .unwrap();
    engine.create_group(&nested_group).unwrap();
    engine
        .create_soft_link(&nested_sym, SoftLink::new("/three").unwrap())
        .unwrap();

    let mid_batch_err = engine
        .stage_atomically(|session| session.delete(&first))
        .unwrap_err();
    assert!(
        matches!(
            mid_batch_err,
            Error::EditUnsupported(
                "an edit that changes or discards an already-staged object cannot be made \
                 inside an atomic staging batch, whose undo drops additions only"
            )
        ),
        "{mid_batch_err:?}"
    );

    engine.delete(&first).unwrap();
    assert!(engine.staged_object(&first).is_none());
    assert_eq!(
        engine.staged_object(&second).unwrap().target,
        StagedTarget::SymbolicLink(StagedSymbolicTarget::External(
            ExternalLink::new("f.h5", "/two").unwrap()
        ))
    );

    engine.delete(&nested_group).unwrap();
    assert!(engine.staged_object(&nested_sym).is_none());

    engine.delete(&committed).unwrap();
    engine
        .create_soft_link(&committed, SoftLink::new("/replaced").unwrap())
        .unwrap();
    assert!(engine.staged_object(&committed).unwrap().replaces_link);
    engine.delete(&committed).unwrap();
    assert!(engine.staged_object(&committed).is_none());

    let under_existing = ObjectPathBuf::parse("existing/child_sym").unwrap();
    engine
        .create_soft_link(&under_existing, SoftLink::new("/x").unwrap())
        .unwrap();
    let root_children = engine.staged_children(&ObjectPathBuf::root());
    assert_eq!(root_children.len(), 1);
    assert_eq!(root_children[0].name, "second_sym");
    assert!(!root_children[0].replaces_link);

    engine
        .create_soft_link(&committed, SoftLink::new("/replaced_again").unwrap())
        .unwrap();
    let replaced_root_children = engine.staged_children(&ObjectPathBuf::root());
    assert_eq!(replaced_root_children.len(), 2);
    let replaced_entry = replaced_root_children
        .iter()
        .find(|child| child.name == "committed_soft")
        .unwrap();
    assert!(replaced_entry.replaces_link);
    engine.delete(&committed).unwrap();

    let matching = engine.staged_children_under_matching_parents(|parent| {
        parent == &ObjectPathBuf::parse("existing").unwrap()
    });
    assert_eq!(matching.len(), 1);
    assert_eq!(matching[0].name, "child_sym");
    assert_eq!(
        matching[0].target,
        StagedTarget::SymbolicLink(StagedSymbolicTarget::Soft(SoftLink::new("/x").unwrap()))
    );

    let batch_sym = ObjectPathBuf::parse("batch_sym").unwrap();
    let other_sym = ObjectPathBuf::parse("other_sym").unwrap();
    let rollback_err = engine
        .stage_atomically(|session| {
            session.create_soft_link(&batch_sym, SoftLink::new("/rolled_back").unwrap())?;
            Err::<(), Error>(Error::EditUnsupported("undo symbolic link"))
        })
        .unwrap_err();
    assert!(
        matches!(rollback_err, Error::EditUnsupported("undo symbolic link")),
        "{rollback_err:?}"
    );
    engine
        .create_soft_link(&other_sym, SoftLink::new("/other").unwrap())
        .unwrap();
    engine
        .create_soft_link(&batch_sym, SoftLink::new("/restaged").unwrap())
        .unwrap();
    assert_eq!(
        engine.staged_object(&batch_sym).unwrap().target,
        StagedTarget::SymbolicLink(StagedSymbolicTarget::Soft(
            SoftLink::new("/restaged").unwrap()
        ))
    );
    engine.delete(&other_sym).unwrap();
    engine.delete(&batch_sym).unwrap();

    assert_eq!(
        engine.staged_symbolic_link_ancestor(&ObjectPathBuf::parse("second_sym/sub").unwrap()),
        Some(second.clone())
    );
    assert_eq!(engine.staged_symbolic_link_ancestor(&second), None);

    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert!(file.root().link("first_sym").unwrap().is_none());
    assert!(file.root().link("committed_soft").unwrap().is_none());
    assert_eq!(
        file.root().link("second_sym").unwrap().unwrap().target(),
        &LinkTarget::External(ExternalLink::new("f.h5", "/two").unwrap())
    );
    assert_eq!(
        file.group("existing")
            .unwrap()
            .link("child_sym")
            .unwrap()
            .unwrap()
            .target(),
        &LinkTarget::Soft(SoftLink::new("/x").unwrap())
    );
    drop(file);
    dir.close().unwrap();
}

#[test]
fn replacement_and_copy_collisions_with_staged_symbolic_links_are_rejected_at_commit() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_conflicts.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group("g")
        .create_group("sub")
        .create_dataset("d")
        .with_data::<i32>(&[1]);
    builder.create_group("unrelated");
    builder.create_dataset("src").with_data::<i32>(&[9]);
    builder.write(&path).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("g").unwrap())
        .unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("g/sub/alias").unwrap(),
            SoftLink::new("/src").unwrap(),
        )
        .unwrap();
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "a staged edit names a group at or under a replaced path that this \
                 commit does not itself create\n\
                 HINT: create it in the same commit, or use separate commits"
            )
        ),
        "{err:?}"
    );

    engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("g/alias").unwrap(),
            SoftLink::new("/src").unwrap(),
        )
        .unwrap();
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "a deletion overlaps an addition in the same commit\n\
                 HINT: replace the path instead, or use separate commits"
            )
        ),
        "{err:?}"
    );

    engine
        .create_soft_link(
            &ObjectPathBuf::parse("dup_existing").unwrap(),
            SoftLink::new("/src").unwrap(),
        )
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("src").unwrap(),
            &ObjectPathBuf::parse("dup_existing").unwrap(),
        )
        .unwrap();
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("a link with this name already exists in the target group")
        ),
        "{err:?}"
    );

    engine
        .create_group(&ObjectPathBuf::parse("fresh").unwrap())
        .unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("fresh/dup_new").unwrap(),
            SoftLink::new("/src").unwrap(),
        )
        .unwrap();
    engine
        .copy(
            &ObjectPathBuf::parse("src").unwrap(),
            &ObjectPathBuf::parse("fresh/dup_new").unwrap(),
        )
        .unwrap();
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("a link with this name already exists in the target group")
        ),
        "{err:?}"
    );

    let aliased_path = dir.path().join("aliased_group.h5");
    let link_info = LinkInfoBody::new(
        LinkInfoWidth::Eight,
        None,
        None,
        None,
        CreationIndex::Absent,
    )
    .unwrap()
    .build();
    let group_info = WireGroupInfo {
        phase_change: None,
        estimates: None,
    }
    .build();
    let mut image = Image::starting_with(&[0; 48]);
    let shared_addr = image.append(
        &v2::Header::new()
            .message(Message::new(MessageType::LINK_INFO, &link_info))
            .message(Message::new(MessageType::GROUP_INFO, &group_info))
            .build(),
    ) as u64;
    let alias_a = HardLink::new("alias_a", shared_addr).build(Widths::EIGHT);
    let alias_b = HardLink::new("alias_b", shared_addr).build(Widths::EIGHT);
    let root_addr = image.append(
        &v2::Header::new()
            .message(Message::new(MessageType::LINK_INFO, &link_info))
            .message(Message::new(MessageType::GROUP_INFO, &group_info))
            .message(Message::new(MessageType::LINK, &alias_a))
            .message(Message::new(MessageType::LINK, &alias_b))
            .build(),
    ) as u64;
    let eof = image.as_bytes().len() as u64;
    let sb = Superblock::new(Widths::EIGHT)
        .root_header_address(root_addr)
        .eof_address(eof)
        .build();
    image.place(0, &sb);
    fs::write(&aliased_path, image.build()).unwrap();

    let mut aliased_engine =
        WriteEngine::open_with_locking(&aliased_path, FileLocking::Enabled).unwrap();
    aliased_engine
        .create_soft_link(
            &ObjectPathBuf::parse("alias_a/dup").unwrap(),
            SoftLink::new("/alias_a").unwrap(),
        )
        .unwrap();
    aliased_engine
        .create_soft_link(
            &ObjectPathBuf::parse("alias_b/dup").unwrap(),
            SoftLink::new("/alias_b").unwrap(),
        )
        .unwrap();
    let err = aliased_engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("a link with this name already exists in the target group")
        ),
        "{err:?}"
    );
    drop(aliased_engine);

    let g_path = ObjectPathBuf::parse("g").unwrap();
    engine.delete(&g_path).unwrap();
    engine.create_group(&g_path).unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("g/rebuilt_sym").unwrap(),
            SoftLink::new("/src").unwrap(),
        )
        .unwrap();
    let rebuilt_children = engine.staged_children(&g_path);
    assert_eq!(rebuilt_children.len(), 1);
    assert_eq!(rebuilt_children[0].name, "rebuilt_sym");
    assert!(rebuilt_children[0].replaces_link);
    assert!(
        engine
            .staged_children_under_matching_parents(|parent| parent == &g_path)
            .is_empty()
    );
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("unrelated/side_sym").unwrap(),
            SoftLink::new("/src").unwrap(),
        )
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    assert_eq!(
        file.dataset("g/rebuilt_sym")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [9]
    );
    assert_eq!(
        file.dataset("unrelated/side_sym")
            .unwrap()
            .read::<i32>()
            .unwrap(),
        [9]
    );
    file.close().unwrap();
    dir.close().unwrap();
}

#[rstest]
#[case::always_dense(LinkPhaseChange::AlwaysDense)]
#[case::compact(LinkPhaseChange::default())]
fn newly_staged_group_with_only_symbolic_links_honors_phase_change_and_creation_order(
    #[case] phase_change: LinkPhaseChange,
    #[values(
        CreationOrder::Untracked,
        CreationOrder::Tracked,
        CreationOrder::Indexed
    )]
    creation_order: CreationOrder,
) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("new_sym_group.h5");
    let mut engine = open_session(&path);
    let group_path = ObjectPathBuf::parse("sym_only").unwrap();
    engine
        .create_group_with_properties(&group_path, Some(phase_change), Some(creation_order))
        .unwrap();
    engine
        .create_soft_link(
            &ObjectPathBuf::parse("sym_only/first_soft").unwrap(),
            SoftLink::new("/overwritten").unwrap(),
        )
        .unwrap();
    engine
        .create_external_link(
            &ObjectPathBuf::parse("sym_only/second_ext").unwrap(),
            ExternalLink::new("other.h5", "/data").unwrap(),
        )
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let bytes = fs::read(&path).unwrap();
    assert_eq!(
        storage::group_link_storage(&bytes, "sym_only")
            .info()
            .fractal_heap_address()
            .is_some(),
        2 > usize::from(phase_change.max_compact())
    );

    let file = File::open(&path).unwrap();
    let group = file.group("sym_only").unwrap();
    assert_eq!(group.link_phase_change().unwrap(), phase_change);
    assert_eq!(group.link_creation_order().unwrap(), creation_order);
    let order = if matches!(creation_order, CreationOrder::Untracked) {
        IterationOrder::Name
    } else {
        IterationOrder::CreationOrder
    };
    let links: Vec<Link> = group
        .links_in_order(order)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(links.len(), 2);
    assert_eq!(links[0].name().as_str(), Ok("first_soft"));
    assert_eq!(
        links[0].target(),
        &LinkTarget::Soft(SoftLink::new("/overwritten").unwrap())
    );
    assert_eq!(links[1].name().as_str(), Ok("second_ext"));
    assert_eq!(
        links[1].target(),
        &LinkTarget::External(ExternalLink::new("other.h5", "/data").unwrap())
    );
    if matches!(creation_order, CreationOrder::Untracked) {
        assert_eq!(links[0].creation_order(), None);
        assert_eq!(links[1].creation_order(), None);
    } else {
        assert_eq!(links[0].creation_order(), Some(0));
        assert_eq!(links[1].creation_order(), Some(1));
    }
    drop(file);
    dir.close().unwrap();
}

#[test]
fn create_group_with_properties_preserves_overrides_and_rolls_back_without_mutating_pre_mark() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("group_prop_merge.h5");
    let mut engine = open_session(&path);
    let group_path = ObjectPathBuf::parse("merged").unwrap();
    let custom = LinkPhaseChange::from_constants::<3, 2>();

    let err = engine
        .create_group_with_properties(
            &ObjectPathBuf::root(),
            Some(LinkPhaseChange::AlwaysDense),
            Some(CreationOrder::Indexed),
        )
        .unwrap_err();
    let Error::EditUnsupported(reason) = err else {
        panic!("expected EditUnsupported, got {err:?}");
    };
    assert_eq!(reason, "cannot create the root group");

    let first_id = engine
        .create_group_with_properties(
            &group_path,
            Some(LinkPhaseChange::AlwaysDense),
            Some(CreationOrder::Indexed),
        )
        .unwrap();
    let second_id = engine.create_group(&group_path).unwrap();
    assert_eq!(second_id, first_id);

    let batch_err = engine
        .stage_atomically(|session| {
            session.create_group_with_properties(
                &group_path,
                Some(LinkPhaseChange::default()),
                Some(CreationOrder::Untracked),
            )?;
            Err::<(), _>(Error::EditUnsupported("forced rollback"))
        })
        .unwrap_err();
    assert!(
        matches!(batch_err, Error::EditUnsupported("forced rollback")),
        "{batch_err:?}"
    );

    let third_id = engine
        .create_group_with_properties(&group_path, Some(custom), None)
        .unwrap();
    assert_eq!(third_id, first_id);
    engine.commit().unwrap();
    drop(engine);

    let file = File::open(&path).unwrap();
    let group = file.group("merged").unwrap();
    assert_eq!(group.link_phase_change().unwrap(), custom);
    assert_eq!(group.link_creation_order().unwrap(), CreationOrder::Indexed);
    file.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn append_conflicts_with_pending_detects_staged_same_file_and_cross_file_copies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("copy_conflict.h5");
    let source_path = dir.path().join("source.h5");
    let mut engine = open_session(&path);
    let source = source_file(&source_path);
    let copied = ObjectPathBuf::parse("copied").unwrap();
    let foreign = ObjectPathBuf::parse("foreign").unwrap();
    let unrelated = ObjectPathBuf::parse("unrelated").unwrap();

    engine
        .copy(&ObjectPathBuf::parse("overwritten").unwrap(), &copied)
        .unwrap();
    assert!(engine.append_conflicts_with_pending(&copied));
    assert!(!engine.append_conflicts_with_pending(&unrelated));

    engine.discard_staged_edits();
    engine
        .copy_from(&source, &ObjectPathBuf::parse("source").unwrap(), &foreign)
        .unwrap();
    assert!(engine.append_conflicts_with_pending(&foreign));
    assert!(!engine.append_conflicts_with_pending(&unrelated));

    drop(engine);
    source.close().unwrap();
    dir.close().unwrap();
}

#[test]
fn committed_datatype_staging_enforces_collisions_descendants_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed_dt_staging.h5");
    let mut engine = open_session(&path);

    let err = engine
        .commit_datatype(&ObjectPathBuf::root(), Datatype::i32())
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("cannot commit a datatype at the root group")
        ),
        "{err:?}"
    );

    let dt_path = ObjectPathBuf::parse("mytype").unwrap();
    engine.commit_datatype(&dt_path, Datatype::i32()).unwrap();
    assert!(engine.has_staged_creations());
    assert!(engine.append_conflicts_with_pending(&dt_path));
    assert_eq!(
        engine.staged_object(&dt_path).unwrap().target,
        StagedTarget::CommittedDatatype(Datatype::i32())
    );
    assert_eq!(
        engine.staged_committed_datatype_ancestor(&ObjectPathBuf::parse("mytype/child").unwrap()),
        Some(dt_path.clone())
    );
    assert_eq!(engine.staged_committed_datatype_ancestor(&dt_path), None);

    for (label, result) in [
        (
            "group under committed datatype",
            engine
                .create_group(&ObjectPathBuf::parse("mytype/sub").unwrap())
                .map(|_| ()),
        ),
        (
            "dataset under committed datatype",
            engine
                .stage_created_dataset(&ObjectPathBuf::parse("mytype/ds").unwrap(), dataset(&[1]))
                .map(|_| ()),
        ),
        (
            "soft link under committed datatype",
            engine.create_soft_link(
                &ObjectPathBuf::parse("mytype/sym").unwrap(),
                SoftLink::new("/overwritten").unwrap(),
            ),
        ),
        (
            "committed datatype under committed datatype",
            engine.commit_datatype(
                &ObjectPathBuf::parse("mytype/nested").unwrap(),
                Datatype::f64(),
            ),
        ),
    ] {
        let err = result.unwrap_err();
        assert!(
            matches!(
                err,
                Error::EditUnsupported("cannot stage a child under a staged committed datatype")
            ),
            "{label}: {err:?}"
        );
    }

    let err = engine
        .commit_datatype(&dt_path, Datatype::f64())
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "this session already stages an object with this name in the target group\n\
                 HINT: delete it to discard that creation before staging another in its place"
            )
        ),
        "{err:?}"
    );

    engine
        .create_group(&ObjectPathBuf::parse("parent").unwrap())
        .unwrap();
    engine
        .commit_datatype(
            &ObjectPathBuf::parse("parent/child").unwrap(),
            Datatype::i32(),
        )
        .unwrap();
    engine
        .delete(&ObjectPathBuf::parse("parent").unwrap())
        .unwrap();
    assert!(
        !engine
            .staged
            .has_committed_datatype_at(&ObjectPathBuf::parse("parent/child").unwrap())
    );

    engine
        .create_group(&ObjectPathBuf::parse("holder/leaf").unwrap())
        .unwrap();
    let err = engine
        .commit_datatype(&ObjectPathBuf::parse("holder").unwrap(), Datatype::i32())
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "cannot stage a committed datatype at a path that already has staged children"
            )
        ),
        "{err:?}"
    );

    let err = engine
        .commit_datatype(
            &ObjectPathBuf::parse("overwritten").unwrap(),
            Datatype::i32(),
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported("a link with this name already exists in the target group")
        ),
        "{err:?}"
    );

    let sample_name = "a".repeat(300);
    let link_overhead = write::Link::hard(
        engine.widths().offsets,
        &sample_name,
        RelativeAddress::ZERO,
        Some(0),
        CharacterSet::Ascii,
    )
    .unwrap()
    .encoded_size()
        - sample_name.len();
    let max_link_name = "x".repeat(super::OBJECT_HEADER_MESSAGE_MAX - link_overhead);
    assert_eq!(
        write::Link::hard(
            engine.widths().offsets,
            &max_link_name,
            RelativeAddress::ZERO,
            Some(0),
            CharacterSet::Ascii,
        )
        .unwrap()
        .encoded_size(),
        super::OBJECT_HEADER_MESSAGE_MAX
    );
    let max_link_path = ObjectPathBuf::parse(&max_link_name).unwrap();
    engine
        .commit_datatype(&max_link_path, Datatype::i32())
        .unwrap();
    engine.delete(&max_link_path).unwrap();

    let err = engine
        .commit_datatype(
            &ObjectPathBuf::parse(&format!("{max_link_name}x")).unwrap(),
            Datatype::i32(),
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "committed datatype name is too long to encode as a link message"
            )
        ),
        "{err:?}"
    );

    let vlen_string = Datatype::from(VariableLengthType::string(
        StringPadding::NullTerminate,
        CharacterSet::Utf8,
    ));
    let oversized_array = Datatype::Array(ArrayType::new(vlen_string, vec![300_000_000]).unwrap());
    let err = engine
        .commit_datatype(
            &ObjectPathBuf::parse("overflow_dt").unwrap(),
            oversized_array,
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Format(FormatError::LengthTooLarge { length_size: 4, .. })
        ),
        "{err:?}"
    );

    let rollback_path = ObjectPathBuf::parse("rolled_back").unwrap();
    let batch_err = engine
        .stage_atomically(|session| {
            session.commit_datatype(&rollback_path, Datatype::f64())?;
            Err::<(), _>(Error::EditUnsupported("forced rollback"))
        })
        .unwrap_err();
    assert!(
        matches!(batch_err, Error::EditUnsupported("forced rollback")),
        "{batch_err:?}"
    );
    assert!(engine.staged_object(&rollback_path).is_none());
    assert!(!engine.staged.creation_at.contains_key(&rollback_path));

    engine.delete(&dt_path).unwrap();
    assert!(engine.staged_object(&dt_path).is_none());
    assert!(engine.staged.rare.is_none());

    let rollback_only_path = ObjectPathBuf::parse("rolled_back_only").unwrap();
    let err = engine
        .stage_atomically(|session| {
            session.commit_datatype(&rollback_only_path, Datatype::f64())?;
            assert!(session.staged.rare.is_some());
            Err::<(), _>(Error::EditUnsupported("forced rollback"))
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::EditUnsupported("forced rollback")),
        "{err:?}"
    );
    assert!(engine.staged.rare.is_none());
    drop(engine);
    dir.close().unwrap();
}

#[test]
fn shares_heap_references_detects_staged_copies_and_cross_copies() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("target.h5");
    let source_path = dir.path().join("source.h5");
    let mut engine = open_session(&path);
    let source = source_file(&source_path);

    assert!(!engine.staged.shares_heap_references());

    engine
        .copy(
            &ObjectPathBuf::parse("overwritten").unwrap(),
            &ObjectPathBuf::parse("same_file_copy").unwrap(),
        )
        .unwrap();
    assert!(engine.staged.shares_heap_references());
    engine.discard_staged_edits();
    assert!(!engine.staged.shares_heap_references());

    engine
        .copy_from(
            &source,
            &ObjectPathBuf::parse("source").unwrap(),
            &ObjectPathBuf::parse("cross_file_copy").unwrap(),
        )
        .unwrap();
    assert!(engine.staged.shares_heap_references());
    drop(engine);
    drop(source);
    dir.close().unwrap();
}

#[test]
fn replacement_conflicts_for_staged_committed_datatypes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("replace_committed_dt_conflicts.h5");
    let mut builder = FileBuilder::new();
    builder
        .create_group("g")
        .create_group("sub")
        .create_dataset("d")
        .with_data::<i32>(&[1]);
    builder.create_group("unrelated");
    builder.write(&path).unwrap();

    let mut engine = WriteEngine::open_with_locking(&path, FileLocking::Enabled).unwrap();
    engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("g").unwrap())
        .unwrap();
    engine
        .commit_datatype(&ObjectPathBuf::parse("g/sub/t").unwrap(), Datatype::i32())
        .unwrap();
    let err = engine.commit().unwrap_err();
    assert!(
        matches!(
            err,
            Error::EditUnsupported(
                "a staged edit names a group at or under a replaced path that this \
                 commit does not itself create\n\
                 HINT: create it in the same commit, or use separate commits"
            )
        ),
        "{err:?}"
    );
    engine.discard_staged_edits();

    engine.delete(&ObjectPathBuf::parse("g").unwrap()).unwrap();
    engine
        .create_group(&ObjectPathBuf::parse("g").unwrap())
        .unwrap();
    engine
        .commit_datatype(&ObjectPathBuf::parse("g/t").unwrap(), Datatype::i32())
        .unwrap();
    engine
        .commit_datatype(
            &ObjectPathBuf::parse("unrelated/t").unwrap(),
            Datatype::f64(),
        )
        .unwrap();
    engine.commit().unwrap();
    drop(engine);

    let reopened = File::open(&path).unwrap();
    assert_eq!(
        reopened.root().named_datatype("g/t").unwrap(),
        Datatype::i32()
    );
    assert_eq!(
        reopened.root().named_datatype("unrelated/t").unwrap(),
        Datatype::f64()
    );
    reopened.close().unwrap();
    dir.close().unwrap();
}
