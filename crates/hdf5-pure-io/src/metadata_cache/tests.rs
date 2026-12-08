use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
use core::hint;
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "std")]
use std::io::Cursor;

use hdf5_pure_core::__private::{
    BaseAddressExt, FileRange, FileRegion, MetadataBytesExt, MetadataCacheStatsFields, ReadAt,
};
use hdf5_pure_core::{
    BaseAddress, FormatError, MetadataBytes, MetadataCacheConfig, MetadataCacheStats,
    PhysicalAddress, Source,
};
use rstest::rstest;

use super::{LockedMetadataCache, MetadataCachingSource, MetadataReadCache};
#[cfg(feature = "std")]
use crate::source::ReadSeekSource;
use crate::source::{BaseOffsetSource, BytesSource, SourceReader, ValidatedSource};

#[test]
fn borrowed_metadata_owners_are_returned_without_admission() {
    let data = [1, 2, 3, 4];
    let source = MetadataCachingSource::new(
        BytesSource::new(data.as_slice()),
        MetadataCacheConfig::new(16),
    );
    let first = source.read_metadata(1, 2).unwrap();
    let second = source.read_metadata(1, 2).unwrap();
    assert_eq!(first.as_ref(), &[2, 3]);
    assert_eq!(second.as_ref(), first.as_ref());
    assert_eq!(first.as_ptr(), data[1..].as_ptr());
    assert_eq!(second.as_ptr(), first.as_ptr());
    assert_eq!(first.offset(), 1);
    assert_eq!(second.offset(), 1);
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        stats,
        MetadataCacheStatsFields {
            hits: 0,
            misses: 2,
            oversize_reads: 0,
            evictions: 0,
            invalidations: 0,
            entries: 0,
            bytes: 0,
        }
        .build()
    );
}

#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[rstest]
#[case::one_mib(
    1_048_576,
    "borrowed_metadata_one_mib",
    "borrowed_metadata_one_mib_control"
)]
#[case::four_mib(
    4_194_304,
    "borrowed_metadata_four_mib",
    "borrowed_metadata_four_mib_control"
)]
fn borrowed_metadata_reads_bypass_retention_without_allocating(
    #[case] length: usize,
    #[case] region: &str,
    #[case] control: &str,
) {
    let data = vec![7; length + 1];
    let source = MetadataCachingSource::new(
        BytesSource::new(data.as_slice()),
        MetadataCacheConfig::new(length * 2).with_max_entry_bytes(length),
    );
    assert_eq!(
        source.metadata_cache_stats().unwrap(),
        MetadataCacheStats::default()
    );
    let expected = &data[1..];
    let (copy, positive) =
        test_util::allocation::measure(control, || hint::black_box(expected.to_vec()));
    assert_eq!(copy, expected);
    assert!(positive.blocks > 0, "{positive}");
    assert!(positive.bytes >= length as u64, "{positive}");
    drop(copy);
    let ((first, second), measured) = test_util::allocation::measure(region, || {
        (
            source.read_metadata(1, length).unwrap(),
            source.read_metadata(1, length).unwrap(),
        )
    });
    assert_eq!(first.as_ref(), expected);
    assert_eq!(second.as_ref(), expected);
    assert_eq!(first.as_ptr(), expected.as_ptr());
    assert_eq!(second.as_ptr(), expected.as_ptr());
    assert_eq!(measured.blocks, 0, "{measured}");
    assert_eq!(measured.bytes, 0, "{measured}");
    assert_eq!(measured.peak_bytes, 0, "{measured}");
    assert_eq!(measured.live_bytes, 0, "{measured}");
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
        (0, 2, 0, 0)
    );
}

#[test]
fn metadata_cache_admission_and_forwarding_share_the_payload() {
    let source = MetadataCachingSource::new(
        OwnedBytesSource(vec![1, 2, 3, 4]),
        MetadataCacheConfig::new(16),
    );
    let cold = source.read_metadata(1, 2).unwrap();
    let shared: &dyn Source = &source;
    let boxed: Box<dyn Source + '_> = Box::new(shared);
    let warm = boxed.read_metadata(1, 2).unwrap();
    assert_eq!(cold.as_ref(), &[2, 3]);
    assert_eq!(warm.as_ref(), cold.as_ref());
    assert_eq!(cold.as_ptr(), warm.as_ptr());
    assert_eq!(warm.offset(), 1);
    assert_cache_unlocked(&source.cache);
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.bytes(), stats.entries()),
        (1, 1, 2, 1)
    );
}

#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[rstest]
#[case::one_mib(
    1_048_576,
    "shared_metadata_cold_one",
    "shared_metadata_warm_one",
    "shared_metadata_control_one"
)]
#[case::four_mib(
    4_194_304,
    "shared_metadata_cold_four",
    "shared_metadata_warm_four",
    "shared_metadata_control_four"
)]
fn shared_metadata_admission_and_hits_allocate_no_second_payload(
    #[case] length: usize,
    #[case] cold_region: &str,
    #[case] warm_region: &str,
    #[case] control_region: &str,
) {
    let expected = vec![23; length];
    let source = MetadataCachingSource::new(
        ReadSeekSource::new(Cursor::new(expected.clone())).unwrap(),
        MetadataCacheConfig::new(length).with_max_entry_bytes(length),
    );
    let (copy, control) =
        test_util::allocation::measure(control_region, || hint::black_box(expected.clone()));
    assert_eq!(copy, expected);
    assert!(control.blocks > 0, "{control}");
    assert!(control.bytes >= length as u64, "{control}");
    drop(copy);
    let (cold, admission) =
        test_util::allocation::measure(cold_region, || source.read_metadata(0, length).unwrap());
    assert_eq!(cold.as_ref(), expected);
    assert!(admission.bytes >= length as u64, "{admission}");
    assert!(admission.bytes < length as u64 + 16_384, "{admission}");
    assert!(admission.peak_bytes < length as u64 + 16_384, "{admission}");
    let ((first, second), warm) = test_util::allocation::measure(warm_region, || {
        (
            source.read_metadata(0, length).unwrap(),
            source.read_metadata(0, length).unwrap(),
        )
    });
    assert_eq!(first.as_ref(), expected);
    assert_eq!(second.as_ref(), expected);
    assert_eq!(first.as_ptr(), cold.as_ptr());
    assert_eq!(second.as_ptr(), cold.as_ptr());
    assert!(warm.bytes < 16_384, "{warm}");
    assert!(warm.peak_bytes < 16_384, "{warm}");
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (stats.hits(), stats.misses(), stats.entries(), stats.bytes()),
        (2, 1, 1, length)
    );
    eprintln!("payload={length} admission={admission}; warm={warm}; control={control}");
}

#[test]
fn evicted_metadata_owners_retain_their_bytes_without_retaining_cache_entries() {
    let source = MetadataCachingSource::new(
        OwnedBytesSource(b"abcdefgh".to_vec()),
        MetadataCacheConfig::new(4),
    );
    let first = source.read_metadata(0, 4).unwrap().shared().unwrap();
    let second = source.read_metadata(4, 4).unwrap().shared().unwrap();
    assert_eq!(first.as_ref(), b"abcd");
    assert_eq!(second.as_ref(), b"efgh");
    assert_eq!((first.offset(), second.offset()), (0, 4));
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (
            stats.misses(),
            stats.evictions(),
            stats.entries(),
            stats.bytes()
        ),
        (2, 1, 1, 4)
    );
    let reloaded = source.read_metadata(0, 4).unwrap().shared().unwrap();
    assert_eq!(reloaded.as_ref(), first.as_ref());
    assert_ne!(reloaded.as_ptr(), first.as_ptr());
    assert_ne!(reloaded.as_ptr(), second.as_ptr());
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(
        (
            stats.hits(),
            stats.misses(),
            stats.evictions(),
            stats.bytes()
        ),
        (0, 3, 2, 4)
    );
    drop(source);
    assert_eq!(first.as_ref(), b"abcd");
    assert_eq!(second.as_ref(), b"efgh");
    assert_eq!(reloaded.as_ref(), b"abcd");
}

#[test]
fn cached_metadata_keeps_high_physical_origins_across_nested_frames() {
    struct PositionedSource<'a> {
        last_read: &'a Cell<Option<u64>>,
    }

    impl Source for PositionedSource<'_> {
        fn len(&self) -> u64 {
            65_536
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            self.last_read.set(Some(offset));
            buf.fill(37);
            Ok(())
        }

        fn metadata_origin(&self) -> Result<u64, FormatError> {
            Ok(0x1_0000_0000)
        }
    }

    let last_read = Cell::new(None);
    let source = MetadataCachingSource::new(
        ValidatedSource::new(PositionedSource {
            last_read: &last_read,
        }),
        MetadataCacheConfig::new(32),
    );
    let outer = BaseOffsetSource {
        inner: &source,
        base: BaseAddress::new(512),
    };
    let inner = BaseOffsetSource {
        inner: &outer,
        base: BaseAddress::new(4096),
    };
    let range = FileRange::new(PhysicalAddress::new(17), 4).unwrap();

    let reader = SourceReader::new(&inner);
    let first = reader.read_metadata(range.start(), 4).unwrap();
    let second = reader.read_metadata(range.start(), 4).unwrap();
    assert_eq!(first.as_ref(), &[37; 4]);
    assert_eq!(second.as_ref(), first.as_ref());
    assert_eq!(first.offset(), 0x1_0000_1211);
    assert_eq!(second.offset(), first.offset());
    assert_eq!(first.as_ptr(), second.as_ptr());
    assert_eq!(last_read.get(), Some(4625));
    let region = first.region();
    assert_eq!(region.range().start().get(), 0x1_0000_1211);
    let legacy = FileRegion::new(range, &first).unwrap();
    assert_eq!(legacy.range(), range);
    assert_eq!(legacy.bytes().as_ptr(), first.as_ptr());
    assert_cache_unlocked(&source.cache);
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!((stats.hits(), stats.misses(), stats.bytes()), (1, 1, 4));
}

#[rstest]
#[case::exact_backing(4, 4, 1, 4)]
#[case::retained_capacity_exceeds_budget(32, 4, 0, 0)]
#[case::admitted_spare_capacity_counts_toward_budget(4, 2, 1, 4)]
fn metadata_cache_admission_accounts_for_retained_backing(
    #[case] capacity: usize,
    #[case] len: usize,
    #[case] entries: usize,
    #[case] retained: usize,
) {
    let cache = LockedMetadataCache::new(MetadataCacheConfig::new(4));
    let mut payload = Vec::with_capacity(capacity);
    payload.resize(len, 1);
    let owner = MetadataBytes::from_vec(0, payload).unwrap();
    let pointer = owner.as_ptr();
    let bytes = cache.read_through(0, len, || Ok(owner)).unwrap();
    assert_eq!(bytes.as_ref(), vec![1; len]);
    assert_eq!(bytes.as_ptr(), pointer);
    let stats = cache.stats().unwrap();
    assert_eq!(
        (stats.entries(), stats.bytes(), stats.misses()),
        (entries, retained, 1)
    );
}

#[test]
fn metadata_cache_releases_its_lock_during_a_miss() {
    let cache = LockedMetadataCache::new(MetadataCacheConfig::new(16));
    let bytes = cache
        .read_through(1, 2, || {
            assert_cache_unlocked(&cache);
            MetadataBytes::from_vec(1, vec![2, 3])
        })
        .unwrap();
    assert_eq!(bytes.as_ref(), &[2, 3]);
    assert_cache_unlocked(&cache);
    assert_eq!(
        cache
            .with_cache(|inner| inner.lookup(1, 2))
            .unwrap()
            .as_ptr(),
        bytes.as_ptr()
    );
}

#[test]
fn metadata_cache_caches_only_metadata_reads() {
    struct CountingSource {
        data: Vec<u8>,
        reads: Arc<AtomicUsize>,
    }

    impl Source for CountingSource {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            BytesSource::new(&self.data).read_at(offset, buf)
        }
    }

    let reads = Arc::new(AtomicUsize::new(0));
    let source = MetadataCachingSource::new(
        CountingSource {
            data: (0u8..16).collect(),
            reads: Arc::clone(&reads),
        },
        MetadataCacheConfig::new(16),
    );

    assert_eq!(source.read_metadata_at(4, 4).unwrap(), vec![4, 5, 6, 7]);
    assert_eq!(source.read_metadata_at(4, 4).unwrap(), vec![4, 5, 6, 7]);
    assert_eq!(reads.load(Ordering::SeqCst), 1);

    assert_eq!(source.read_exact_at(4, 4).unwrap(), vec![4, 5, 6, 7]);
    assert_eq!(source.read_exact_at(4, 4).unwrap(), vec![4, 5, 6, 7]);
    assert_eq!(reads.load(Ordering::SeqCst), 3);
}

#[cfg(feature = "std")]
#[test]
fn std_sources_and_locked_metadata_cache_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReadSeekSource<Cursor<Vec<u8>>>>();
    assert_send_sync::<ValidatedSource<BytesSource<Vec<u8>>>>();
    assert_send_sync::<LockedMetadataCache>();
    assert_send_sync::<MetadataCachingSource<BytesSource<Vec<u8>>>>();
}

#[test]
fn cache_eviction_uses_last_access_order() {
    let budget = 30;
    let mut cache = MetadataReadCache::new();
    admit_vec(&mut cache, 0, vec![0u8; 10], budget);
    admit_vec(&mut cache, 100, vec![1u8; 10], budget);
    admit_vec(&mut cache, 200, vec![2u8; 10], budget);

    assert!(cache.lookup(0, 10).is_some());
    admit_vec(&mut cache, 300, vec![3u8; 10], budget);

    assert!(
        cache.lookup(0, 10).is_some(),
        "read most recently, must survive"
    );
    assert!(
        cache.lookup(100, 10).is_none(),
        "least recently used, must go"
    );
    assert!(cache.lookup(200, 10).is_some());
    assert!(cache.lookup(300, 10).is_some());
}

#[test]
fn cache_invalidation_removes_overlapping_entries() {
    let budget = 1024;
    let mut cache = MetadataReadCache::new();
    for offset in [0u64, 10, 20, 30] {
        admit_vec(&mut cache, offset, vec![offset as u8; 10], budget);
    }
    admit_vec(&mut cache, 5, vec![9u8; 40], budget);

    cache.invalidate_overlapping(20, 5);

    assert!(
        cache.lookup(0, 10).is_some(),
        "ends at 10, short of the write"
    );
    assert!(
        cache.lookup(10, 10).is_some(),
        "ends exactly where the write starts, so it shares no byte with it"
    );
    assert!(cache.lookup(20, 10).is_none(), "the write lands inside it");
    assert!(
        cache.lookup(30, 10).is_some(),
        "starts after the write ends"
    );
    assert!(
        cache.lookup(5, 40).is_none(),
        "starts before the write and spans it, so a search beginning at the \
         write's own offset would walk straight past it"
    );
}

#[test]
fn cache_replacement_updates_payload_and_preserves_occupancy() {
    let budget = 20;
    let mut cache = MetadataReadCache::new();
    admit_vec(&mut cache, 0, vec![0u8; 10], budget);
    admit_vec(&mut cache, 0, vec![1u8; 10], budget);
    admit_vec(&mut cache, 100, vec![2u8; 10], budget);

    assert_eq!(
        cache.lookup(0, 10).as_deref(),
        Some(&[1u8; 10][..]),
        "the later value replaces the earlier one"
    );
    assert!(
        cache.lookup(100, 10).is_some(),
        "a replacement that was counted twice would have evicted to make room"
    );
}

#[test]
fn one_offset_at_two_lengths_holds_two_entries() {
    let budget = 1024;
    let mut cache = MetadataReadCache::new();
    admit_vec(&mut cache, 64, vec![1u8; 4], budget);
    admit_vec(&mut cache, 64, vec![2u8; 8], budget);

    assert_eq!(cache.lookup(64, 4).as_deref(), Some(&[1u8; 4][..]));
    assert_eq!(cache.lookup(64, 8).as_deref(), Some(&[2u8; 8][..]));
}

#[test]
fn cache_skips_ineligible_admissions_and_counts_oversize_reads() {
    let mut cache = MetadataReadCache::new();
    let config = MetadataCacheConfig::new(16).with_max_entry_bytes(8);

    cache.admit(
        0,
        MetadataBytes::from_vec(0, vec![1; 4]).unwrap(),
        MetadataCacheConfig::disabled(),
    );
    cache.admit(0, MetadataBytes::from_vec(0, Vec::new()).unwrap(), config);
    cache.admit(
        0,
        MetadataBytes::borrowed(
            FileRange::new(PhysicalAddress::new(0), 4).unwrap(),
            &[1, 2, 3, 4],
        )
        .unwrap(),
        config,
    );
    cache.admit(0, MetadataBytes::from_vec(0, vec![2; 12]).unwrap(), config);

    let mut spare = Vec::with_capacity(12);
    spare.resize(4, 3);
    cache.admit(0, MetadataBytes::from_vec(0, spare).unwrap(), config);

    assert_eq!(cache.stats(), MetadataCacheStats::default());
    cache.record_oversize_read();
    assert_eq!(cache.stats().oversize_reads(), 1);
}

#[test]
fn oversized_metadata_reads_increment_the_oversize_counter() {
    let config = MetadataCacheConfig::new(4096).with_max_entry_bytes(64);
    let source = MetadataCachingSource::new(ramp(4096), config);

    source.read_metadata_at(0, 64).unwrap();
    source.read_metadata_at(0, 64).unwrap();
    source.read_metadata_at(128, 256).unwrap();
    source.read_metadata_at(128, 256).unwrap();

    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(stats.hits(), 1);
    assert_eq!(stats.misses(), 1);
    assert_eq!(stats.oversize_reads(), 2);
    assert_eq!(stats.reads(), 4);
    assert_eq!(stats.hit_rate(), Some(0.5));

    let budget_below_entry_cap = MetadataCacheConfig::new(128).with_max_entry_bytes(512);
    let source = MetadataCachingSource::new(ramp(4096), budget_below_entry_cap);
    source.read_metadata_at(0, 256).unwrap();
    source.read_metadata_at(0, 256).unwrap();
    let stats = source.metadata_cache_stats().unwrap();
    assert_eq!(stats.oversize_reads(), 2);
    assert_eq!(stats.misses(), 0);
    assert_eq!(stats.hit_rate(), None);
}

#[test]
fn cache_hit_rate_requires_an_eligible_read() {
    let config = MetadataCacheConfig::new(4096).with_max_entry_bytes(64);
    let source = MetadataCachingSource::new(ramp(4096), config);

    let fresh = source.metadata_cache_stats().unwrap();
    assert_eq!(fresh.hit_rate(), None, "nothing has been read");

    source.read_metadata_at(0, 256).unwrap();
    assert_eq!(
        source.metadata_cache_stats().unwrap().hit_rate(),
        None,
        "a read the cache never saw does not make a rate out of it"
    );

    source.read_metadata_at(0, 64).unwrap();
    assert_eq!(
        source.metadata_cache_stats().unwrap().hit_rate(),
        Some(0.0),
        "one eligible read that missed is a rate"
    );
}

#[test]
fn cache_counts_evictions_and_invalidations_separately() {
    const BUDGET: usize = 128;
    let mut cache = MetadataReadCache::new();
    admit_vec(&mut cache, 0, vec![1u8; 64], BUDGET);
    admit_vec(&mut cache, 64, vec![2u8; 64], BUDGET);

    admit_vec(&mut cache, 0, vec![1u8; 64], BUDGET);
    let replaced = cache.stats();
    assert_eq!(replaced.entries(), 2);
    assert_eq!(replaced.evictions(), 0);
    assert_eq!(replaced.invalidations(), 0);

    admit_vec(&mut cache, 128, vec![3u8; 64], BUDGET);
    let evicted = cache.stats();
    assert_eq!(evicted.evictions(), 1, "the budget forced this one");
    assert_eq!(evicted.invalidations(), 0);
    assert_eq!(evicted.entries(), 2);

    cache.invalidate_overlapping(32, 128);
    let invalidated = cache.stats();
    assert_eq!(invalidated.invalidations(), 2, "the write overlapped both");
    assert_eq!(
        invalidated.evictions(),
        1,
        "a write is not the budget, and a caller told to raise the budget \
         because of one would be raising it for nothing"
    );
    assert_eq!(invalidated.entries(), 0);
    assert_eq!(invalidated.bytes(), 0);
}

#[test]
fn resetting_the_counters_keeps_the_entries() {
    const BUDGET: usize = 4096;
    let mut cache = MetadataReadCache::new();
    admit_vec(&mut cache, 0, vec![1u8; 64], BUDGET);
    assert!(cache.lookup(0, 64).is_some());
    assert!(cache.lookup(512, 64).is_none());

    cache.reset_stats();

    let stats = cache.stats();
    assert_eq!(stats.hits(), 0);
    assert_eq!(stats.misses(), 0);
    assert_eq!(stats.hit_rate(), None);
    assert_eq!(stats.entries(), 1);
    assert_eq!(stats.bytes(), 64);
    assert!(cache.lookup(0, 64).is_some(), "the entry is still servable");
}

#[test]
fn disabled_cache_statistics_are_none() {
    let source = MetadataCachingSource::new(ramp(4096), MetadataCacheConfig::disabled());
    assert_eq!(
        source.read_metadata_at(0, 64).unwrap(),
        (0..64u8).collect::<Vec<u8>>()
    );
    assert_eq!(
        source.metadata_cache_stats(),
        None,
        "an all-zero snapshot would read as a cache that is on and idle"
    );
    source.reset_metadata_cache_stats();
    assert_eq!(
        source.metadata_cache_stats(),
        None,
        "and resetting one there is nothing to reset does not conjure one"
    );
}

#[test]
fn base_offset_source_forwards_cache_statistics_and_resets() {
    let config = MetadataCacheConfig::new(4096);
    let source = MetadataCachingSource::new(ramp(4096), config);
    let framed = BaseOffsetSource {
        inner: &source,
        base: BaseAddress::new(512),
    };
    framed.read_metadata_at(0, 64).unwrap();
    framed.read_metadata_at(0, 64).unwrap();

    let stats = framed.metadata_cache_stats().expect("forwarded");
    assert_eq!((stats.hits(), stats.misses()), (1, 1));
    assert_eq!(stats, source.metadata_cache_stats().unwrap());

    framed.reset_metadata_cache_stats();
    assert_eq!(source.metadata_cache_stats().unwrap().hits(), 0);
    assert_eq!(
        source.metadata_cache_stats().unwrap().entries(),
        1,
        "reset through the view is a reset of counters, not a flush"
    );
}

#[test]
fn invalidate_all_clears_entries_counts_invalidations_and_preserves_other_counters() {
    let disabled = LockedMetadataCache::new(MetadataCacheConfig::disabled());
    disabled.invalidate_all();
    assert_eq!(disabled.stats(), None);

    let cache = LockedMetadataCache::new(MetadataCacheConfig::new(256));
    cache.invalidate_all();
    assert_eq!(cache.stats().unwrap(), MetadataCacheStats::default());

    let first = cache
        .read_through(0, 4, || MetadataBytes::from_vec(0, vec![1, 2, 3, 4]))
        .unwrap();
    assert_eq!(first.as_ref(), &[1, 2, 3, 4]);
    let second = cache
        .read_through(16, 4, || MetadataBytes::from_vec(16, vec![5, 6, 7, 8]))
        .unwrap();
    assert_eq!(second.as_ref(), &[5, 6, 7, 8]);
    let hit = cache
        .read_through(0, 4, || panic!("expected cached read"))
        .unwrap();
    assert_eq!(hit.as_ref(), &[1, 2, 3, 4]);

    let before = cache.stats().unwrap();
    assert_eq!(
        (
            before.hits(),
            before.misses(),
            before.invalidations(),
            before.entries(),
            before.bytes(),
        ),
        (1, 2, 0, 2, 8)
    );

    cache.invalidate_all();
    let after = cache.stats().unwrap();
    assert_eq!(
        (
            after.hits(),
            after.misses(),
            after.invalidations(),
            after.entries(),
            after.bytes(),
        ),
        (1, 2, 2, 0, 0)
    );

    cache.invalidate_all();
    assert_eq!(cache.stats().unwrap(), after);

    let reloaded = cache
        .read_through(0, 4, || MetadataBytes::from_vec(0, vec![9, 8, 7, 6]))
        .unwrap();
    assert_eq!(reloaded.as_ref(), &[9, 8, 7, 6]);
    let reloaded_stats = cache.stats().unwrap();
    assert_eq!(
        (
            reloaded_stats.hits(),
            reloaded_stats.misses(),
            reloaded_stats.invalidations(),
            reloaded_stats.entries(),
            reloaded_stats.bytes(),
        ),
        (1, 3, 2, 1, 4)
    );
}

fn assert_cache_unlocked(cache: &LockedMetadataCache) {
    #[cfg(feature = "std")]
    drop(cache.cache.try_lock().unwrap());
    #[cfg(not(feature = "std"))]
    drop(cache.cache.try_borrow_mut().unwrap());
}

fn admit_vec(cache: &mut MetadataReadCache, offset: u64, bytes: Vec<u8>, budget: usize) {
    let bytes = MetadataBytes::from_vec(offset, bytes).unwrap();
    cache.admit(offset, bytes, MetadataCacheConfig::new(budget));
}

struct OwnedBytesSource(Vec<u8>);

impl Source for OwnedBytesSource {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        BytesSource::new(&self.0).read_at(offset, buf)
    }
}

fn ramp(len: usize) -> OwnedBytesSource {
    OwnedBytesSource((0..len).map(|i| i as u8).collect())
}
