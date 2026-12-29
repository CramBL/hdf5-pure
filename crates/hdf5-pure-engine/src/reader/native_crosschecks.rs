//! Dataset and free-space crosschecks against libhdf5.

#![cfg(test)]
use alloc::sync::Arc;
use std::path::Path;

use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::FormatError;
use hdf5_pure_core::MessageType;
use hdf5_pure_core::PhysicalAddress;
use hdf5_pure_core::RelativeAddress;
use hdf5_pure_core::UserblockSize;
use rstest::rstest;
use test_util::temp;
use test_util_hdf5::file_space;
use test_util_hdf5::file_space::persisted::PersistedStrategy;
use test_util_hdf5::reader::ReadBackend;

use crate::Error;
use crate::File;
use crate::FileAccessProperties;
use crate::FreeSection;
use crate::PersistedFreeSections;
use crate::chunk_cache::ChunkCacheConfig;
use crate::reader::dataset_state::DatasetState;
use crate::reader::test_util as reader_test_util;

#[rstest]
#[case::plain(0)]
#[case::userblock(4096)]
fn native_reusable_free_sections_match_persisted_coordinates(
    #[case] encoded_base: usize,
    #[values(PersistedStrategy::FsmAggr, PersistedStrategy::Page)] strategy: PersistedStrategy,
) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("native-free-sections.h5");
    let expected = file_space::write_native_persisted_sections(
        &path,
        strategy,
        UserblockSize::try_from(u64::try_from(encoded_base).unwrap()).unwrap(),
    );
    let persisted =
        read_and_assert_persisted_sections(&path, ReadBackend::Buffered, strategy, &expected);
    let session = reader_test_util::open_rw(&path).unwrap();
    let reusable = session.reusable_free_sections().unwrap();
    assert_eq!(reusable.section_count(), expected.len());
    assert_eq!(reusable.free_bytes(), persisted.free_bytes());
    assert_eq!(
        reusable.free_bytes(),
        session
            .reusable_space_stats()
            .unwrap()
            .reusable_free_bytes()
    );
    for (section, &(address, length)) in reusable.sections().iter().zip(&expected) {
        let stored = RelativeAddress::new(address);
        let physical: PhysicalAddress = section.address();
        let end: PhysicalAddress = section.end_address();
        assert_eq!(physical, session.resolve_address(stored).unwrap());
        assert_eq!(
            physical.get(),
            u64::try_from(encoded_base)
                .unwrap()
                .checked_add(address)
                .unwrap()
        );
        assert_eq!(
            end,
            session
                .resolve_address(stored.checked_add(length).unwrap())
                .unwrap()
        );
        assert_eq!(section.length().get(), length);
    }
    session.close().unwrap();
}

#[rstest]
#[case::plain(0, 0)]
#[case::userblock(4096, 4096)]
#[case::inserted_userblock(0, 4096)]
#[case::forward_relocation(4096, 8192)]
#[case::removed_userblock(4096, 0)]
fn native_persisted_sections_preserve_stored_and_physical_coordinates(
    #[case] encoded_base: usize,
    #[case] signature: usize,
    #[values(PersistedStrategy::FsmAggr, PersistedStrategy::Page)] strategy: PersistedStrategy,
    #[values(ReadBackend::Buffered, ReadBackend::Streaming)] backend: ReadBackend,
) {
    let directory = tempfile::tempdir().unwrap();
    let original_path = directory.path().join("native-free-sections.h5");
    let relocated_path = directory.path().join("relocated-native-free-sections.h5");
    let expected = file_space::write_native_persisted_sections(
        &original_path,
        strategy,
        UserblockSize::try_from(u64::try_from(encoded_base).unwrap()).unwrap(),
    );
    let bytes = std::fs::read(&original_path).unwrap();
    let persisted =
        read_and_assert_persisted_sections(&original_path, backend, strategy, &expected);
    let mut relocated = vec![0; signature];
    relocated.extend_from_slice(&bytes[encoded_base..]);
    std::fs::write(&relocated_path, &relocated).unwrap();
    let reader = reader_test_util::open(&relocated_path, backend).unwrap();
    let report = reader.persisted_free_sections().unwrap().unwrap();
    assert_eq!(
        reader.superblock().base_address().get(),
        u64::try_from(encoded_base).unwrap()
    );
    assert_eq!(
        reader.resolve_address(RelativeAddress::ZERO).unwrap().get(),
        u64::try_from(signature).unwrap()
    );
    assert_eq!(report, persisted);
    assert!(report.manager_metadata_bytes() > 0);
    assert_eq!(report.section_count(), expected.len());
    assert_eq!(
        report.free_bytes(),
        report
            .managers()
            .iter()
            .map(|manager| manager.free_sections().free_bytes())
            .sum::<u64>()
    );
    assert_eq!(
        report.section_count(),
        report
            .managers()
            .iter()
            .map(|manager| manager.free_sections().section_count())
            .sum::<usize>()
    );
    let mut report_sections: Vec<_> = report.sections().copied().collect();
    report_sections.sort_by_key(FreeSection::address);
    for (section, &(address, length)) in report_sections.iter().zip(&expected) {
        let stored: RelativeAddress = section.address();
        let end: RelativeAddress = section.end_address();
        assert_eq!(stored.get(), address);
        assert_eq!(end.get(), address.checked_add(length).unwrap());
        let physical = reader.resolve_address(stored).unwrap();
        let physical_end = reader.resolve_address(end).unwrap();
        assert_eq!(
            physical.get(),
            u64::try_from(signature)
                .unwrap()
                .checked_add(address)
                .unwrap()
        );
        assert_eq!(physical.checked_add(length).unwrap(), physical_end);
        assert_eq!(reader.relative_address(physical).unwrap(), stored);
        assert_eq!(reader.relative_address(physical_end).unwrap(), end);
        assert_eq!(section.length().get(), length);
        assert!(physical_end.get() <= u64::try_from(relocated.len()).unwrap());
    }
    assert_eq!(
        reader.dataset("a").unwrap().read::<i32>().unwrap(),
        [1; 100]
    );
    assert_eq!(
        reader.dataset("c").unwrap().read::<i32>().unwrap(),
        [3; 100]
    );
    reader.close().unwrap();
    assert_eq!(std::fs::read(&relocated_path).unwrap(), relocated);
}

#[rstest]
#[case::dense(false, false)]
#[case::dense_unknown(false, true)]
#[case::sparse(true, false)]
#[case::sparse_unknown(true, true)]
fn typed_sweeps_read_reference_chunks_without_retaining_indexes(
    #[case] sparse: bool,
    #[case] unknown: bool,
    #[values(false, true)] streaming: bool,
) {
    let path = temp::temp_path("sweep.h5");
    let rows = 180_005;
    let expected = test_util_hdf5::native::numeric::write_chunked_sweep(&path, rows, sparse);
    let options = FileAccessProperties::new().with_chunk_cache(ChunkCacheConfig::disabled());
    let file = if streaming {
        File::open_with_options(&path, options).unwrap()
    } else {
        File::from_bytes_with_options(std::fs::read(&path).unwrap(), options).unwrap()
    };
    let dataset = file.dataset("values").unwrap();
    assert_eq!(dataset.shape().unwrap(), [rows as u64, 3]);
    let descriptors = dataset.chunks().unwrap().len();
    assert!(descriptors > 0);
    if unknown {
        let current = dataset.state.load().unwrap();
        let DatasetState { at, header, .. } = current.as_ref();
        let mut header = header.clone();
        let fill = header
            .messages
            .iter_mut()
            .find(|message| message.msg_type == MessageType::FILL_VALUE)
            .unwrap();
        fill.data = vec![u8::MAX];
        dataset.state.store_if_current_or_newer(
            at.content_revision,
            Arc::new(DatasetState::new(*at, header)),
        );
    }
    if sparse && unknown {
        let error = dataset.read::<i32>().unwrap_err();
        assert!(
            matches!(error, Error::Format(FormatError::UnreadableFillValue)),
            "{error:?}"
        );
    } else {
        assert_eq!(dataset.read::<i32>().unwrap(), expected);
        let stats = dataset.chunk_cache_stats();
        assert_eq!(stats.misses(), descriptors as u64);
        assert_eq!(stats.hits(), 0);
    }
    assert!(!dataset.chunk_cache_stats().index_loaded());
    assert_eq!(dataset.chunk_cache_stats().cached_chunks(), 0);
    drop(dataset);
    file.close().unwrap();
}

fn read_and_assert_persisted_sections(
    path: &Path,
    backend: ReadBackend,
    strategy: PersistedStrategy,
    expected: &[(u64, u64)],
) -> PersistedFreeSections {
    let original = reader_test_util::open(path, backend).unwrap();
    assert_eq!(
        original.file_space_settings().unwrap().unwrap(),
        match strategy {
            PersistedStrategy::FsmAggr => FileSpaceSettings::fsm_aggr(),
            PersistedStrategy::Page => FileSpaceSettings::page(),
        }
        .with_persistence(true)
        .build()
    );
    let persisted = original.persisted_free_sections().unwrap().unwrap();
    let mut persisted_pairs: Vec<_> = persisted
        .sections()
        .map(|section| (section.address().get(), section.length().get()))
        .collect();
    persisted_pairs.sort_unstable();
    assert_eq!(persisted_pairs, expected);
    assert_eq!(
        persisted.free_bytes(),
        expected.iter().map(|(_, length)| length).sum::<u64>()
    );
    original.close().unwrap();
    persisted
}
