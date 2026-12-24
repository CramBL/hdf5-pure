use super::*;
use crate::reader::session_observer;

#[test]
fn a_link_phase_change_query_returns_the_policy_of_an_edit_before_its_only_session_acquisition() {
    assert_query_returns_edited_version(
        |builder| {
            for (name, policy) in [
                ("group", LinkPhaseChange::default()),
                (
                    "replacement",
                    LinkPhaseChange::builder()
                        .max_compact::<12>()
                        .min_dense::<8>()
                        .build(),
                ),
            ] {
                builder
                    .create_group_with(name, |group| {
                        group.with_link_phase_change(policy);
                        Ok(())
                    })
                    .unwrap();
            }
        },
        |file| {
            file.root().delete("group").unwrap();
            file.copy("replacement", "group").unwrap();
        },
        |file| file.group("group").unwrap(),
        |group| format!("{:?}", group.link_phase_change().unwrap()),
    );
}

#[test]
fn a_named_datatype_query_returns_path_not_found_for_a_type_deleted_before_its_only_acquisition() {
    let path = temp::temp_path("deleted-datatype.h5");
    let mut builder = FileBuilder::new();
    builder.commit_datatype("type", Datatype::i32());
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let root = file.root();
    assert_eq!(root.named_datatype("type").unwrap(), Datatype::i32());

    let editor = file.clone();
    let (result, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                editor.root().delete("type").unwrap();
                editor.commit().unwrap();
            }
        },
        || root.named_datatype("type"),
    );
    let err = result.unwrap_err();
    let Error::Format(FormatError::PathNotFound(missing)) = &err else {
        panic!("expected PathNotFound, got {err:?}");
    };
    assert_eq!(missing, "type");
    assert_eq!(acquisitions, 1);
}

#[test]
fn a_reference_count_query_returns_the_count_of_an_edit_before_its_only_session_acquisition() {
    assert_query_returns_edited_version(
        |builder| {
            builder.commit_datatype("type", Datatype::i32());
            builder
                .create_dataset("values")
                .with_data(&[1i32])
                .with_committed_datatype("type");
        },
        |file| file.copy("values", "copy").unwrap(),
        File::root,
        |root| root.named_datatype_references("type").unwrap().to_string(),
    );
}

#[track_caller]
fn assert_query_returns_edited_version<H>(
    write: fn(&mut FileBuilder),
    edit: fn(&File),
    open: fn(&File) -> H,
    query: fn(&H) -> String,
) {
    let path = temp::temp_path("edited-object.h5");
    let mut builder = FileBuilder::new();
    write(&mut builder);
    builder.write(&path).unwrap();
    let file = File::open_rw(&path).unwrap();
    let handle = open(&file);
    let original = query(&handle);

    let editor = file.clone();
    let (value, acquisitions) = session_observer::observe_acquisitions(
        move |acquisition| {
            if acquisition == 0 {
                edit(&editor);
                editor.commit().unwrap();
                // The new dataset can take the storage that the edit released.
                editor
                    .root()
                    .create_dataset("other", |builder| {
                        builder.with_data(&[7u8; 4096]);
                    })
                    .unwrap();
                editor.commit().unwrap();
            }
        },
        || query(&handle),
    );
    assert_ne!(value, original);
    assert_eq!(value, query(&open(&file)));
    assert_eq!(acquisitions, 1);
}
