use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use hdf5_pure_core::__private::MetadataCacheStatsFields;
use hdf5_pure_core::{FormatError, MetadataBytes, MetadataCacheStats, Source};
use rstest::rstest;

use super::{
    CountingSource, FailingSource, MemorySource, OriginSource, RecordingSource, SharedSource,
};
use crate::FailRule;

#[rstest]
#[case::payload(ReadMethod::Payload)]
#[case::exact(ReadMethod::Exact)]
#[case::metadata_at(ReadMethod::MetadataAt)]
#[case::metadata(ReadMethod::Metadata)]
fn source_wrappers_observe_each_read_once_and_advance_after_rule_once(#[case] method: ReadMethod) {
    let source = RecordingSource::new(CountingSource::new(FailingSource::new(
        MemorySource::new([1, 2, 3, 4]),
        FailRule::After(1),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    )));
    assert_eq!(method.read(&source, 1, 2).unwrap(), [2, 3]);
    assert_eq!(source.reads().as_slice(), [(1, 2)]);
    assert_eq!(source.inner().read_count(), 1);
    assert_eq!(source.inner().bytes_read(), 2);
    assert_eq!(
        method.read(&source, 1, 2).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3
        }
    );
    assert_eq!(source.reads().as_slice(), [(1, 2), (1, 2)]);
    assert_eq!(source.inner().read_count(), 2);
    assert_eq!(source.inner().bytes_read(), 4);
    source.clear();
    source.inner().reset();
    assert_eq!(source.read_count(), 0);
    assert_eq!(source.inner().read_count(), 0);
    assert_eq!(source.inner().bytes_read(), 0);
    assert_eq!(source.inner().inner().inner().inner(), &[1, 2, 3, 4]);
}

#[rstest]
#[case::bounds(4, 1, FormatError::UnexpectedSourceEof { expected: 5, available: 4 })]
#[case::overflow(u64::MAX, 1, FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
fn exact_read_preflight_preserves_observations_and_failure_attempts(
    #[case] offset: u64,
    #[case] len: usize,
    #[case] error: FormatError,
) {
    let source = RecordingSource::new(CountingSource::new(FailingSource::new(
        MemorySource::new([1, 2, 3, 4]),
        FailRule::After(1),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    )));
    assert_eq!(source.read_exact_at(offset, len).unwrap_err(), error);
    assert_eq!(source.read_count(), 0);
    assert_eq!(source.inner().read_count(), 0);
    assert_eq!(source.inner().bytes_read(), 0);
    assert_eq!(source.read_exact_at(0, 1).unwrap(), [1]);
    assert_eq!(
        source.read_exact_at(0, 1).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3
        }
    );
}

#[rstest]
#[case::payload(ReadMethod::Payload)]
#[case::exact(ReadMethod::Exact)]
#[case::metadata_at(ReadMethod::MetadataAt)]
#[case::metadata(ReadMethod::Metadata)]
fn memory_source_reads_bytes_and_rejects_out_of_bounds_and_overflow(#[case] method: ReadMethod) {
    let source = MemorySource::new([1, 2, 3, 4]);
    assert_eq!(method.read(&source, 1, 2).unwrap(), [2, 3]);
    assert_eq!(method.read(&source, 4, 0).unwrap(), []);
    assert_eq!(
        method.read(&source, 4, 1).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 5,
            available: 4
        }
    );
    assert_eq!(
        method.read(&source, u64::MAX, 1).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1
        }
    );
}

#[test]
fn memory_source_metadata_owns_bytes_independently_of_input() {
    let data = [1, 2, 3, 4];
    let source = MemorySource::new(&data);
    let bytes = source.read_metadata(1, 2).unwrap();
    assert_eq!(bytes.as_ref(), [2, 3]);
    assert_eq!(bytes.offset(), 1);
    assert_ne!(bytes.as_ptr(), data[1..].as_ptr());
    let retained = bytes.shared().unwrap();
    assert_eq!(retained.as_ptr(), bytes.as_ptr());
}

#[rstest]
#[case::payload(ReadMethod::Payload)]
#[case::exact(ReadMethod::Exact)]
#[case::metadata_at(ReadMethod::MetadataAt)]
#[case::metadata(ReadMethod::Metadata)]
fn failing_source_arm_and_disarm_control_reads(#[case] method: ReadMethod) {
    let source = FailingSource::new(
        CountingSource::new(MemorySource::new([1, 2, 3, 4])),
        FailRule::Always,
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    );
    assert!(source.is_failing());
    assert_eq!(
        method.read(&source, 1, 2).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3
        }
    );
    assert_eq!(source.inner().read_count(), 0);
    source.set_failing(false);
    assert!(!source.is_failing());
    assert_eq!(method.read(&source, 1, 2).unwrap(), [2, 3]);
    source.set_failing(true);
    assert_eq!(
        method.read(&source, 1, 2).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3
        }
    );
    assert_eq!(source.inner().read_count(), 1);
}

#[rstest]
#[case::payload(ReadMethod::Payload)]
#[case::exact(ReadMethod::Exact)]
#[case::metadata_at(ReadMethod::MetadataAt)]
#[case::metadata(ReadMethod::Metadata)]
fn failing_source_static_message_rejects_matching_reads_and_allows_disarmed_reads(
    #[case] method: ReadMethod,
) {
    let source = FailingSource::with_source_error(
        MemorySource::new([1, 2, 3, 4]),
        FailRule::AtOffset(1),
        "unreadable metadata",
    );
    assert_eq!(method.read(&source, 0, 1).unwrap(), [1]);
    assert_eq!(
        method.read(&source, 1, 2).unwrap_err(),
        FormatError::Source("unreadable metadata".into())
    );
    source.set_failing(false);
    assert_eq!(method.read(&source, 1, 2).unwrap(), [2, 3]);
    source.set_failing(true);
    assert_eq!(
        method.read(&source, 1, 2).unwrap_err(),
        FormatError::Source("unreadable metadata".into())
    );
}

#[rstest]
#[case::offset(FailRule::AtOffset(1))]
#[case::range(FailRule::ExactRange(1, 2))]
fn failing_source_rules_match_offsets_and_lengths(#[case] rule: FailRule) {
    let source = FailingSource::new(
        MemorySource::new([1, 2, 3, 4]),
        rule,
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    );
    assert_eq!(source.read_exact_at(0, 2).unwrap(), [1, 2]);
    assert_eq!(
        source.read_metadata_at(1, 2).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3
        }
    );
}

#[test]
fn failing_source_exact_range_allows_a_different_length() {
    let source = FailingSource::new(
        MemorySource::new([1, 2, 3, 4]),
        FailRule::ExactRange(1, 2),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    );
    assert_eq!(source.read_metadata(1, 1).unwrap().as_ref(), [2]);
}

#[test]
fn disarmed_reads_preserve_after_attempt_count() {
    let source = FailingSource::new(
        MemorySource::new([1, 2, 3, 4]),
        FailRule::After(1),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    );
    source.set_failing(false);
    assert_eq!(source.read_metadata_at(0, 1).unwrap(), [1]);
    source.set_failing(true);
    assert_eq!(source.read_metadata(0, 1).unwrap().as_ref(), [1]);
    assert_eq!(
        source.read_exact_at(0, 1).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3
        }
    );
}

#[test]
fn recording_source_into_reads_preserves_allocation() {
    let source = RecordingSource::new(MemorySource::new([1, 2, 3, 4]));
    assert_eq!(source.read_metadata_at(1, 2).unwrap(), [2, 3]);
    let pointer = source.with_read_log(|reads| reads.as_ptr());
    let reads = source.into_reads();
    assert_eq!(reads, [(1, 2)]);
    assert_eq!(reads.as_ptr(), pointer);
}

#[test]
fn recording_source_snapshot_allows_subsequent_reads_and_clear() {
    let source = SharedSource::new(RecordingSource::new(MemorySource::new([1, 2, 3, 4])));
    assert_eq!(source.read_metadata_at(1, 2).unwrap(), [2, 3]);
    let before: Vec<(u64, usize)> = source.reads();
    assert_eq!(source.read_exact_at(0, 1).unwrap(), [1]);
    assert_eq!(source.reads(), [(1, 2), (0, 1)]);
    source.clear();
    assert_eq!(source.read_count(), 0);
    assert_eq!(before, [(1, 2)]);
}

#[test]
fn shared_source_clones_share_failure_state_read_counts_and_recording() {
    let source = SharedSource::new(FailingSource::new(
        CountingSource::new(RecordingSource::new(MemorySource::new([1, 2, 3, 4]))),
        FailRule::Always,
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    ));
    let other = source.clone();
    other.set_failing(false);
    assert!(!source.is_failing());
    assert_eq!(other.read_exact_at(1, 2).unwrap(), [2, 3]);
    assert_eq!(source.inner().inner().read_count(), 1);
    assert_eq!(source.inner().inner().inner().reads().as_slice(), [(1, 2)]);
    source.inner().inner().reset();
    source.inner().inner().inner().clear();
    assert_eq!(other.inner().inner().read_count(), 0);
    assert_eq!(other.inner().inner().inner().read_count(), 0);
}

#[rstest]
#[case::borrowed(false)]
#[case::shared(true)]
fn origin_source_preserves_metadata_pointer_and_backing(#[case] shared: bool) {
    let data = [2, 3];
    let bytes = if shared {
        MetadataBytes::from_vec(1, data.to_vec()).unwrap()
    } else {
        MetadataBytes::from_slice(1, &data).unwrap()
    };
    let pointer = bytes.as_ptr();
    let source = OriginSource::new(
        RecordingSource::new(CountingSource::new(FailingSource::new(
            MetadataSource {
                bytes,
                resets: AtomicUsize::new(0),
            },
            FailRule::After(1),
            FormatError::OffsetOverflow {
                offset: 9,
                length: 3,
            },
        ))),
        Ok(0x1_0000_0000),
    );
    let shifted = source.read_metadata(1, 2).unwrap();
    assert_eq!(shifted.as_ref(), [2, 3]);
    assert_eq!(shifted.offset(), 0x1_0000_0001);
    assert_eq!(shifted.as_ptr(), pointer);
    assert_eq!(shifted.shared().is_some(), shared);
    assert_eq!(source.inner().reads().as_slice(), [(1, 2)]);
    assert_eq!(source.inner().inner().read_count(), 1);
    assert_eq!(source.inner().inner().bytes_read(), 2);
    assert_eq!(source.metadata_origin().unwrap(), 0x1_0000_0000);
    assert_eq!(source.len(), 4);
    assert_eq!(source.metadata_cache_stats().unwrap().hits(), 7);
    source.reset_metadata_cache_stats();
    assert_eq!(
        source
            .inner()
            .inner()
            .inner()
            .inner()
            .resets
            .load(Ordering::Relaxed),
        1
    );
    if shared {
        let retained = shifted.shared().unwrap();
        drop(source);
        assert_eq!(retained.as_ref(), [2, 3]);
        assert_eq!(retained.as_ptr(), pointer);
        assert_eq!(retained.offset(), 0x1_0000_0001);
    }
}

#[rstest]
#[case::origin_error(Err(FormatError::OffsetOverflow { offset: 9, length: 3 }), 0, 1,
    FormatError::OffsetOverflow { offset: 9, length: 3 })]
#[case::start_overflow(Ok(u64::MAX), 1, 0,
    FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
#[case::end_overflow(Ok(u64::MAX), 0, 1,
    FormatError::OffsetOverflow { offset: u64::MAX, length: 1 })]
fn origin_source_rejects_invalid_ranges_before_delegating(
    #[case] origin: Result<u64, FormatError>,
    #[case] offset: u64,
    #[case] len: usize,
    #[case] error: FormatError,
) {
    let source = OriginSource::new(CountingSource::new(MemorySource::new([1, 2])), origin);
    assert_eq!(source.read_metadata(offset, len).unwrap_err(), error);
    assert_eq!(source.inner().read_count(), 0);
}

#[test]
fn shared_source_forwards_exact_override_origin_and_cache_statistics() {
    let source = SharedSource::new(MetadataSource {
        bytes: MetadataBytes::from_vec(1, vec![2, 3]).unwrap(),
        resets: AtomicUsize::new(0),
    });
    assert_eq!(source.read_exact_at(1, 2).unwrap(), [77, 77]);
    assert_eq!(source.read_metadata_at(1, 2).unwrap(), [77, 77]);
    assert_eq!(source.read_metadata(1, 2).unwrap().as_ref(), [2, 3]);
    let mut payload = [0; 2];
    source.read_at(1, &mut payload).unwrap();
    assert_eq!(payload, [88, 88]);
    assert_eq!(source.len(), 4);
    assert_eq!(source.metadata_origin().unwrap(), 512);
    assert_eq!(source.metadata_cache_stats().unwrap().hits(), 7);
    source.reset_metadata_cache_stats();
    assert_eq!(source.resets.load(Ordering::Relaxed), 1);
}

#[cfg(feature = "std")]
#[test]
fn synchronized_composed_sources_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<
        SharedSource<
            OriginSource<FailingSource<CountingSource<RecordingSource<MemorySource<Vec<u8>>>>>>,
        >,
    >();
}

#[test]
fn source_wrappers_forward_metadata_override_origin_and_cache_statistics() {
    let source = RecordingSource::new(CountingSource::new(FailingSource::new(
        MetadataSource {
            bytes: MetadataBytes::from_vec(1, vec![2, 3]).unwrap(),
            resets: AtomicUsize::new(0),
        },
        FailRule::After(1),
        FormatError::OffsetOverflow {
            offset: 9,
            length: 3,
        },
    )));
    assert_eq!(source.read_metadata_at(1, 2).unwrap(), [77, 77]);
    assert_eq!(source.reads().as_slice(), [(1, 2)]);
    assert_eq!(source.inner().read_count(), 1);
    assert_eq!(source.len(), 4);
    assert_eq!(source.metadata_origin().unwrap(), 512);
    assert_eq!(source.metadata_cache_stats().unwrap().hits(), 7);
    source.reset_metadata_cache_stats();
    assert_eq!(
        source
            .inner()
            .inner()
            .inner()
            .resets
            .load(Ordering::Relaxed),
        1
    );
}

#[derive(Clone, Copy, Debug)]
enum ReadMethod {
    Exact,
    Metadata,
    MetadataAt,
    Payload,
}

impl ReadMethod {
    fn read(self, source: &impl Source, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        match self {
            Self::Exact => source.read_exact_at(offset, len),
            Self::Metadata => source
                .read_metadata(offset, len)
                .map(|bytes| bytes.to_vec()),
            Self::MetadataAt => source.read_metadata_at(offset, len),
            Self::Payload => {
                let mut bytes = vec![0; len];
                source.read_at(offset, &mut bytes)?;
                Ok(bytes)
            }
        }
    }
}

#[derive(Debug)]
struct MetadataSource<'a> {
    bytes: MetadataBytes<'a>,
    resets: AtomicUsize,
}

impl Source for MetadataSource<'_> {
    fn len(&self) -> u64 {
        4
    }

    fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        buf.fill(88);
        Ok(())
    }

    fn read_exact_at(&self, _offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        Ok(vec![77; len])
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        Ok(512)
    }

    fn read_metadata(&self, _offset: u64, _len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        Ok(self.bytes.clone())
    }

    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        Some(
            MetadataCacheStatsFields {
                hits: 7,
                ..Default::default()
            }
            .build(),
        )
    }

    fn reset_metadata_cache_stats(&self) {
        self.resets.fetch_add(1, Ordering::Relaxed);
    }
}
