use super::super::*;
use super::support;
use crate::FileBuilder;
use crate::reader::test_util as reader_test_util;

/// Checks identical observations from an in-memory read-only open and a read-write session.
fn assert_both_read_paths_agree(bytes: &[u8], what: &str) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("both.h5");
    std::fs::write(&path, bytes).unwrap();

    let via_memory = {
        let f = File::from_bytes(bytes.to_vec()).unwrap();
        support::read_everything(&f)
    };
    let via_source = {
        let f = reader_test_util::open_rw(&path).unwrap();
        support::read_everything(&f)
    };

    assert_eq!(
        via_memory.len(),
        via_source.len(),
        "{what}: the two read paths produced different numbers of results"
    );
    for (m, s) in via_memory.iter().zip(&via_source) {
        assert_eq!(m, s, "{what}: slice and Source read paths disagree");
    }
    // Guard the guard: a helper that read nothing would make the comparison
    // vacuous, and a file whose datasets all failed to open would too.
    assert!(
        via_memory.iter().any(|r| r.contains("all Ok(")),
        "{what}: no dataset read succeeded, so this compared nothing"
    );
}

/// Builds plain, nested, and dense-attribute datasets with an optional user block.
fn both_paths_file_bytes(userblock: Option<u64>) -> Vec<u8> {
    let mut b = FileBuilder::new();
    if let Some(ub) = userblock {
        b.with_userblock(UserblockSize::try_from(ub).unwrap());
    }
    b.create_dataset("plain")
        .with_data::<i32>(&(0..24).collect::<Vec<i32>>())
        .with_shape(&[6, 4])
        .set_attr("units", AttrValue::String("m".into()));
    // Well past the eight-attribute compact limit, so the header converts to
    // the dense layout and the dense extraction path is the one that runs.
    {
        let ds = b
            .create_dataset("many_attrs")
            .with_data::<i32>(&(0..8).collect::<Vec<i32>>());
        for i in 0..24 {
            ds.set_attr(&format!("attr_{i:02}"), AttrValue::I64(i));
        }
    }
    let mut g = b.create_group("g");
    g.create_dataset("nested")
        .with_data::<i32>(&(100..112).collect::<Vec<i32>>())
        .with_shape(&[3, 4]);
    b.add_group(g.finish());
    b.finish().unwrap()
}

#[test]
fn both_read_paths_agree() {
    assert_both_read_paths_agree(&both_paths_file_bytes(None), "no userblock");
}

// The user block sets a nonzero source base for both read paths.
#[test]
fn both_read_paths_agree_with_a_userblock() {
    assert_both_read_paths_agree(&both_paths_file_bytes(Some(512)), "512-byte userblock");
}
