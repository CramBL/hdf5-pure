use rstest::rstest;
use test_util::disk_log;

use super::support::{self, CountFile};
use crate::{File, FileAccessProperties, FileLocking};

#[rstest]
#[case::increase(2, false, false, 3)]
#[case::decrease(1, true, false, 2)]
#[case::balanced(1, false, false, 2)]
#[case::removed_dataset_user(1, false, true, 2)]
fn public_commits_order_source_counts_around_tree_publication(
    #[case] copies: usize,
    #[case] extra_alias: bool,
    #[case] remove_source: bool,
    #[case] count: u32,
) {
    let path = test_util::temp::temp_path("public-count-ordering.h5");
    let original = if extra_alias { 3 } else { 2 };
    let fixture = CountFile::write(&path, original, extra_alias);
    let file = File::open_rw_with_options(
        &path,
        FileAccessProperties::new()
            .with_locking(FileLocking::Disabled)
            .with_page_buffer_size(0),
    )
    .unwrap();
    let before = file.disk_bytes().unwrap();
    fixture.assert_header(&before, original);
    assert_eq!(
        file.dataset("source").unwrap().read::<f64>().unwrap(),
        [17.0]
    );
    support::stage(&file, copies, extra_alias, remove_source);
    disk_log::start();
    file.commit().unwrap();
    let recording = disk_log::finish();
    assert!(!file.has_staged_edits());
    let after = file.disk_bytes().unwrap();
    fixture.assert_publication(&before, &recording.operations, &after, count);
    let sections = file.reusable_free_sections().unwrap();
    assert!(sections.sections().iter().all(|section| {
        section.end_address().get() <= fixture.target
            || section.address().get() >= fixture.target + support::type_header(count).len() as u64
    }));
    assert!(sections.sections().iter().any(|section| {
        section.address().get() <= fixture.removed.start
            && section.end_address().get() >= fixture.removed.end
    }));
    support::assert_values(&file, copies, remove_source);
    file.close().unwrap();
    let file = File::open(&path).unwrap();
    support::assert_values(&file, copies, remove_source);
    file.close().unwrap();
    fixture.assert_header(&std::fs::read(&path).unwrap(), count);
}
