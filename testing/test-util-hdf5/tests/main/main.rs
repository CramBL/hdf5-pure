#![cfg(test)]

use hdf5_pure_core::__private::SuperblockStatusFlagsExt as _;
use hdf5_pure_core::SuperblockStatusFlags;
use test_util_hdf5::assertion::StatusOpen;

mod file_builder;
mod locking_environment;
mod reader;

#[test]
fn a_source_read_message_reports_the_complete_snapshot_recovery() {
    assert_eq!(
        StatusOpen::SourceRead.message(SuperblockStatusFlags::write_marked()),
        "a byte source: the superblock marks the file as open for write (status flags 0x01), so a snapshot read is not safe\nHINT: allow snapshot reads once the writer has synced the file, or read the bytes as they stand with from_bytes"
    );
}
