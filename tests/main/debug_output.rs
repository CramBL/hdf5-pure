use std::io::Cursor;

use hdf5_pure::{AttrValue, File, FileBuilder, MaxExtent, ReadSeekSource};
use test_util_hdf5::session;

#[test]
fn file_builder_debug_counts_root_children() {
    let mut builder = FileBuilder::new();
    builder.create_dataset("a").with_data(&[1.5_f64; 64]);
    builder.create_dataset("b").with_data(&[2_i32; 64]);
    let group = builder.create_group("g").finish();
    builder.add_group(group);
    builder.set_attr("units", AttrValue::String("m".into()));

    assert_eq!(
        format!("{builder:?}"),
        "FileBuilder { datasets: 2, groups: 1, named_datatypes: 0, attributes: 1, \
         userblock_size: UserblockSize(0), libver_bounds: None, file_space_settings: None, .. }"
    );
}

#[test]
fn dataset_builder_debug_excludes_element_data() {
    let mut builder = FileBuilder::new();
    let dataset = builder
        .create_dataset("values")
        .with_data(&[1.5_f64; 64])
        .with_shape(&[8, 8])
        .with_chunks(&[4, 8]);
    dataset.set_attr("units", AttrValue::String("m".into()));

    assert_eq!(
        format!("{dataset:?}"),
        "DatasetBuilder { name: \"values\", shape: Some([8, 8]), maxshape: None, \
         chunk_dims: Some([4, 8]), attributes: 1, .. }"
    );
}

#[test]
fn group_builder_debug_counts_children() {
    let mut builder = FileBuilder::new();
    let mut group = builder.create_group("g");
    group.create_dataset("a").with_data(&[1_i32; 64]);
    let fields = "name: Ok(PathComponentBuf(\"g\")), datasets: 1, groups: 0, named_datatypes: 0, \
                  attributes: 0, ..";

    assert_eq!(format!("{group:?}"), format!("GroupBuilder {{ {fields} }}"));
    assert_eq!(
        format!("{:?}", group.finish()),
        format!("FinishedGroup {{ {fields} }}")
    );
}

#[test]
fn append_builder_debug_excludes_element_data() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[0_i32; 4])
        .with_shape(&[4])
        .with_maxshape(&[MaxExtent::unlimited()])
        .with_chunks(&[4]);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("values.h5");
    builder.write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut output = String::new();

    file.dataset("values")
        .unwrap()
        .append_staged(|append| {
            append.append_raw(&[7; 16]);
            output = format!("{append:?}");
        })
        .unwrap();

    assert_eq!(
        output,
        "AppendBuilder { byte_len: 16, datatype: None, error: None, \
         options: AppendOptions { lossy_tail_reencoding: Reject }, .. }"
    );
}

#[test]
fn staged_group_debug_shows_path() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("group.h5");
    FileBuilder::new().write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();
    let mut output = String::new();

    file.root()
        .create_group_with("g", |group| output = format!("{group:?}"))
        .unwrap();

    assert_eq!(
        output,
        "StagedGroup { path: ObjectPathBuf { components: [PathComponentBuf(\"g\")] }, .. }"
    );
}

#[test]
fn read_seek_source_debug_excludes_reader() {
    let source = ReadSeekSource::new(Cursor::new(vec![7; 1024])).unwrap();

    assert_eq!(format!("{source:?}"), "ReadSeekSource { len: 1024, .. }");
}

#[test]
fn committed_handle_debug_excludes_element_data() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("values")
        .with_data(&[1.5_f64; 64])
        .set_attr("order", AttrValue::I32(7));
    let group = builder.create_group("g").finish();
    builder.add_group(group);
    let bytes = builder.finish().unwrap();
    let len = bytes.len();
    let file = File::from_bytes(bytes).unwrap();
    let dataset = file.dataset("values").unwrap();
    let attribute = dataset.attr("order").unwrap().unwrap();

    assert_eq!(
        format!("{file:?}"),
        format!("File {{ size: {len}, superblock_version: Three, .. }}")
    );
    assert_eq!(
        format!("{:?}", file.group("g").unwrap()),
        "Group { path: Some(ObjectPathBuf { components: [PathComponentBuf(\"g\")] }), \
         staged: false, .. }"
    );
    assert_eq!(format!("{dataset:?}"), "Dataset { messages: 6, .. }");
    assert_eq!(
        format!("{attribute:?}"),
        format!(
            "Attribute {{ name: \"order\", datatype: {:?}, dataspace: {:?}, .. }}",
            attribute.datatype(),
            attribute.dataspace()
        )
    );
}

#[test]
fn staged_handle_debug_shows_staged() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("staged.h5");
    FileBuilder::new().write(&path).unwrap();
    let file = session::open_rw(&path).unwrap();

    let group = file.root().create_group("g").unwrap();
    let dataset = group
        .create_dataset("values", |dataset| {
            dataset.with_data(&[1.5_f64; 64]);
        })
        .unwrap();

    assert_eq!(
        format!("{group:?}"),
        "Group { path: Some(ObjectPathBuf { components: [PathComponentBuf(\"g\")] }), \
         staged: true, .. }"
    );
    assert_eq!(format!("{dataset:?}"), "Dataset { staged: true, .. }");
}
