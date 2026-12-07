use core::cell::Cell;

use rstest::rstest;

use hdf5_pure_core::__private::{MetadataCacheStatsFields, MetadataFrame};
use hdf5_pure_core::{
    FormatError, MetadataBytes, MetadataCacheConfig, MetadataCacheStats, PhysicalAddress, Source,
};

#[rstest]
#[case::zero(0, 0, false)]
#[case::below_default_entry_cap(4_096, 4_096, true)]
#[case::at_default_entry_cap(65_536, 65_536, true)]
#[case::above_default_entry_cap(1_048_576, 65_536, true)]
fn metadata_cache_config_caps_default_entry_size_at_64_kib(
    #[case] max_bytes: usize,
    #[case] expected_entry_bytes: usize,
    #[case] expected_enabled: bool,
) {
    let config = MetadataCacheConfig::new(max_bytes);
    assert_eq!(config.max_bytes(), max_bytes);
    assert_eq!(config.max_entry_bytes(), expected_entry_bytes);
    assert_eq!(config.is_enabled(), expected_enabled);
}

#[test]
fn metadata_cache_config_disabled_and_zero_limits_disable_caching() {
    const DISABLED: MetadataCacheConfig = MetadataCacheConfig::disabled();
    const ZERO_ENTRY: MetadataCacheConfig = MetadataCacheConfig::new(4_096).with_max_entry_bytes(0);
    const ZERO_BUDGET: MetadataCacheConfig =
        MetadataCacheConfig::new(0).with_max_entry_bytes(1_024);
    const CUSTOM: MetadataCacheConfig =
        MetadataCacheConfig::new(16_384).with_max_entry_bytes(2_048);

    assert_eq!(MetadataCacheConfig::default(), DISABLED);
    assert!(!DISABLED.is_enabled());
    assert_eq!((DISABLED.max_bytes(), DISABLED.max_entry_bytes()), (0, 0));
    assert!(!ZERO_ENTRY.is_enabled());
    assert!(!ZERO_BUDGET.is_enabled());
    assert!(CUSTOM.is_enabled());
    assert_eq!(
        (CUSTOM.max_bytes(), CUSTOM.max_entry_bytes()),
        (16_384, 2_048)
    );
}

#[test]
fn metadata_cache_stats_accessors_preserve_fields_and_saturate_reads() {
    assert_eq!(
        MetadataCacheStats::default(),
        MetadataCacheStatsFields::default().build()
    );

    let stats = MetadataCacheStatsFields {
        hits: 3,
        misses: 5,
        oversize_reads: 7,
        evictions: 2,
        invalidations: 4,
        entries: 6,
        bytes: 96,
    }
    .build();
    assert_eq!(stats.hits(), 3);
    assert_eq!(stats.misses(), 5);
    assert_eq!(stats.oversize_reads(), 7);
    assert_eq!(stats.evictions(), 2);
    assert_eq!(stats.invalidations(), 4);
    assert_eq!(stats.entries(), 6);
    assert_eq!(stats.bytes(), 96);
    assert_eq!(stats.reads(), 15);

    let saturated = MetadataCacheStatsFields {
        hits: u64::MAX,
        misses: 10,
        oversize_reads: 20,
        evictions: 0,
        invalidations: 0,
        entries: 0,
        bytes: 0,
    }
    .build();
    assert_eq!(saturated.reads(), u64::MAX);
}

#[rstest]
#[case::empty(0, 0, 0, None)]
#[case::oversize_only(0, 0, 4, None)]
#[case::all_misses(0, 3, 2, Some(0.0))]
#[case::half_hits_with_oversize(2, 2, 10, Some(0.5))]
#[case::all_hits(4, 0, 1, Some(1.0))]
fn metadata_cache_stats_hit_rate_excludes_oversize_reads(
    #[case] hits: u64,
    #[case] misses: u64,
    #[case] oversize_reads: u64,
    #[case] expected: Option<f64>,
) {
    let stats = MetadataCacheStatsFields {
        hits,
        misses,
        oversize_reads,
        evictions: 0,
        invalidations: 0,
        entries: 0,
        bytes: 0,
    }
    .build();
    assert_eq!(stats.hit_rate(), expected);
}

#[test]
fn source_defaults_read_bytes_and_metadata_with_zero_origin() {
    struct SliceSource<'a>(&'a [u8]);

    impl Source for SliceSource<'_> {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            let start = usize::try_from(offset)
                .ok()
                .ok_or(FormatError::UnexpectedSourceEof {
                    expected: offset.saturating_add(buf.len() as u64),
                    available: self.len(),
                })?;
            let end = start
                .checked_add(buf.len())
                .ok_or(FormatError::OffsetOverflow {
                    offset,
                    length: buf.len() as u64,
                })?;
            let slice = self
                .0
                .get(start..end)
                .ok_or(FormatError::UnexpectedSourceEof {
                    expected: end as u64,
                    available: self.len(),
                })?;
            buf.copy_from_slice(slice);
            Ok(())
        }
    }

    let source = SliceSource(&[10, 20, 30, 40, 50]);
    assert_eq!(source.read_exact_at(1, 3).unwrap(), vec![20, 30, 40]);
    assert_eq!(source.read_metadata_at(2, 2).unwrap(), vec![30, 40]);
    assert_eq!(source.metadata_origin().unwrap(), 0);
    let metadata = source.read_metadata(1, 2).unwrap();
    assert_eq!(metadata.as_ref(), &[20, 30]);
    assert_eq!(metadata.offset(), 1);
    assert!(metadata.shared().is_some());
    assert_eq!(source.metadata_cache_stats(), None);
    source.reset_metadata_cache_stats();
}

#[test]
fn source_default_read_metadata_rejects_mismatched_length_and_origin_overflow() {
    struct MismatchedLengthSource;

    impl Source for MismatchedLengthSource {
        fn len(&self) -> u64 {
            16
        }

        fn read_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), FormatError> {
            Err(FormatError::Source("unexpected read_at".into()))
        }

        fn read_metadata_at(&self, _offset: u64, _len: usize) -> Result<Vec<u8>, FormatError> {
            Ok(vec![1, 2])
        }
    }

    struct HighOriginSource;

    impl Source for HighOriginSource {
        fn len(&self) -> u64 {
            16
        }

        fn read_at(&self, _offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            buf.fill(9);
            Ok(())
        }

        fn metadata_origin(&self) -> Result<u64, FormatError> {
            Ok(u64::MAX)
        }
    }

    assert_eq!(
        MismatchedLengthSource.read_metadata(4, 3).unwrap_err(),
        FormatError::Source("the source returned 2 bytes for a 3-byte read at offset 4".into())
    );
    assert_eq!(
        HighOriginSource.read_metadata(1, 2).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        }
    );
}

#[test]
fn source_reference_and_box_forward_every_method() {
    struct RecordingSource {
        data: Vec<u8>,
        origin: u64,
        resets: Cell<u32>,
        stats: MetadataCacheStats,
        bad_metadata_len: bool,
    }

    impl Source for RecordingSource {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            let start = offset as usize;
            buf.copy_from_slice(&self.data[start..start + buf.len()]);
            Ok(())
        }

        fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
            let start = offset as usize;
            Ok(self.data[start..start + len].to_vec())
        }

        fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
            let start = offset as usize;
            Ok(self.data[start..start + len]
                .iter()
                .map(|b| b ^ 0xFF)
                .collect())
        }

        fn metadata_origin(&self) -> Result<u64, FormatError> {
            Ok(self.origin)
        }

        fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
            if self.bad_metadata_len {
                return MetadataBytes::from_vec(self.origin + offset, vec![0; len + 1]);
            }
            let start = offset as usize;
            MetadataBytes::from_slice(self.origin + offset, &self.data[start..start + len])
        }

        fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
            Some(self.stats)
        }

        fn reset_metadata_cache_stats(&self) {
            self.resets.set(self.resets.get() + 1);
        }
    }

    let stats = MetadataCacheStatsFields {
        hits: 2,
        misses: 1,
        oversize_reads: 0,
        evictions: 0,
        invalidations: 0,
        entries: 1,
        bytes: 4,
    }
    .build();
    let base = RecordingSource {
        data: vec![1, 2, 3, 4, 5],
        origin: 512,
        resets: Cell::new(0),
        stats,
        bad_metadata_len: false,
    };

    let borrowed: &dyn Source = &base;
    let boxed: Box<dyn Source + '_> = Box::new(borrowed);
    let sources: [&dyn Source; 2] = [&borrowed, &boxed];

    for source in sources {
        assert_eq!(source.len(), 5);
        let mut buf = [0u8; 2];
        source.read_at(1, &mut buf).unwrap();
        assert_eq!(buf, [2, 3]);
        assert_eq!(source.read_exact_at(2, 3).unwrap(), vec![3, 4, 5]);
        assert_eq!(source.read_metadata_at(0, 2).unwrap(), vec![!1, !2]);
        assert_eq!(source.metadata_origin().unwrap(), 512);
        let metadata = source.read_metadata(1, 2).unwrap();
        assert_eq!(metadata.offset(), 513);
        assert_eq!(metadata.as_ref(), &[2, 3]);
        assert_eq!(metadata.as_ptr(), base.data[1..].as_ptr());
        assert_eq!(source.metadata_cache_stats(), Some(stats));
        source.reset_metadata_cache_stats();
    }
    assert_eq!(base.resets.get(), 2);

    let mismatched = RecordingSource {
        data: vec![1, 2, 3, 4],
        origin: 64,
        resets: Cell::new(0),
        stats,
        bad_metadata_len: true,
    };
    let expected =
        FormatError::Source("the source returned 3 bytes for a 2-byte read at offset 1".into());
    let mismatched_ref: &RecordingSource = &mismatched;
    assert_eq!(
        Source::read_metadata(&mismatched_ref, 1, 2).unwrap_err(),
        expected
    );
    assert_eq!(
        Source::read_metadata(&Box::new(mismatched), 1, 2).unwrap_err(),
        expected
    );
}

#[test]
fn metadata_frame_source_borrows_metadata_and_checks_bounds() {
    let data = [10u8, 20, 30, 40, 50, 60];
    let frame = MetadataFrame::new(PhysicalAddress::new(512), &data[1..5]).unwrap();

    assert_eq!(Source::len(&frame), 4);
    assert_eq!(Source::metadata_origin(&frame).unwrap(), 512);

    let mut buf = [0u8; 2];
    Source::read_at(&frame, 1, &mut buf).unwrap();
    assert_eq!(buf, [30, 40]);
    Source::read_at(&frame, 4, &mut []).unwrap();
    assert_eq!(
        Source::read_at(&frame, 3, &mut buf).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 5,
            available: 4,
        }
    );
    assert_eq!(
        Source::read_at(&frame, u64::MAX, &mut buf[..1]).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: u64::MAX,
            length: 1,
        }
    );

    let metadata = Source::read_metadata(&frame, 1, 2).unwrap();
    assert_eq!(metadata.offset(), 513);
    assert_eq!(metadata.as_ref(), &[30, 40]);
    assert_eq!(metadata.as_ptr(), data[2..].as_ptr());
    assert!(metadata.shared().is_none());

    assert_eq!(
        Source::read_metadata(&frame, 3, 2).unwrap_err(),
        FormatError::UnexpectedSourceEof {
            expected: 5,
            available: 4,
        }
    );
    assert_eq!(
        Source::read_metadata(&frame, u64::MAX, 1).unwrap_err(),
        FormatError::OffsetOverflow {
            offset: 512,
            length: u64::MAX,
        }
    );
}
