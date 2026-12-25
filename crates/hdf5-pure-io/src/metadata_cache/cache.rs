//! Metadata cache storage, interior-mutability wrapper, and caching [`Source`] adapter.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
use core::cell::RefCell;
#[cfg(feature = "std")]
use std::sync::{Mutex, PoisonError};

use hdf5_pure_core::__private::MetadataCacheStatsFields;
use hdf5_pure_core::{FormatError, MetadataBytes, MetadataCacheConfig, MetadataCacheStats, Source};

use crate::source;

/// A [`Source`] wrapper with a bounded cache for metadata reads.
///
/// Metadata reads borrow resident bytes or share owned allocations through
/// [`Source::read_metadata`]. Only owned backing allocations are admitted. Eligible borrowed
/// reads are counted as misses. The owned adapter,
/// [`Source::read_metadata_at`], returns a vector. Raw dataset payloads use
/// [`Source::read_exact_at`] and bypass this cache.
///
/// The configured byte budget covers retained payload capacity. An owner held outside the cache
/// may keep an allocation alive after eviction. Separate reads do not form an atomic snapshot.
///
/// This wrapper is available without the `std` feature. With `std`, it serializes cache access
/// with `std::sync::Mutex`, so it is `Sync` when `S` is `Sync`. Without `std`, it uses
/// [`core::cell::RefCell`] and is not `Sync`.
#[derive(Debug)]
pub struct MetadataCachingSource<S> {
    inner: S,
    pub(super) cache: LockedMetadataCache,
}

impl<S> MetadataCachingSource<S> {
    /// Wraps a source with the supplied metadata-cache configuration.
    pub fn new(inner: S, config: MetadataCacheConfig) -> Self {
        Self {
            inner,
            cache: LockedMetadataCache::new(config),
        }
    }
}

impl<S: Source> Source for MetadataCachingSource<S> {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        self.inner.read_at(offset, buf)
    }

    fn read_exact_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        self.inner.read_exact_at(offset, len)
    }

    fn read_metadata_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FormatError> {
        Ok(self.read_metadata(offset, len)?.into_vec())
    }

    fn metadata_origin(&self) -> Result<u64, FormatError> {
        self.inner.metadata_origin()
    }

    fn read_metadata(&self, offset: u64, len: usize) -> Result<MetadataBytes<'_>, FormatError> {
        self.cache
            .read_through(offset, len, || self.inner.read_metadata(offset, len))
    }

    /// Returns cache statistics, or `None` if the configuration disables caching.
    fn metadata_cache_stats(&self) -> Option<MetadataCacheStats> {
        self.cache.stats()
    }

    fn reset_metadata_cache_stats(&self) {
        self.cache.reset_stats();
    }
}

/// A [`MetadataReadCache`] paired with its [`MetadataCacheConfig`] and interior mutability.
///
/// With the `std` feature, this wrapper serializes cache access with `std::sync::Mutex`,
/// recovering the inner cache if poisoned, so it is `Send` and `Sync`. Without `std`, it borrows
/// a [`core::cell::RefCell`], so it is `Send` and not `Sync`.
#[derive(Debug)]
pub struct LockedMetadataCache {
    config: MetadataCacheConfig,
    #[cfg(feature = "std")]
    pub(super) cache: Mutex<MetadataReadCache>,
    #[cfg(not(feature = "std"))]
    pub(super) cache: RefCell<MetadataReadCache>,
}

impl LockedMetadataCache {
    /// Creates an empty metadata cache with the supplied `config`.
    pub fn new(config: MetadataCacheConfig) -> Self {
        let cache = MetadataReadCache::new();
        Self {
            config,
            #[cfg(feature = "std")]
            cache: Mutex::new(cache),
            #[cfg(not(feature = "std"))]
            cache: RefCell::new(cache),
        }
    }

    /// Serves a metadata read through the cache, calling `read` on a miss.
    ///
    /// Admission and hits share owned backing allocations. Borrowed bytes are returned without
    /// admission. The byte budget includes the backing vector's full capacity, and owners held
    /// outside the cache may keep that allocation alive after eviction.
    ///
    /// The cache guard (`std::sync::Mutex` lock or [`core::cell::RefCell`] borrow) is released
    /// before `read` runs and before returning the owner to a parser.
    ///
    /// # Errors
    ///
    /// Returns errors from `read`, and [`FormatError::Source`] if an eligible cache miss returns
    /// a byte count different from `len`.
    pub fn read_through<'a>(
        &self,
        offset: u64,
        len: usize,
        read: impl FnOnce() -> Result<MetadataBytes<'a>, FormatError>,
    ) -> Result<MetadataBytes<'a>, FormatError> {
        if len == 0 || !self.config.is_enabled() {
            return read();
        }
        if len > self.config.max_entry_bytes() || len > self.config.max_bytes() {
            self.with_cache(MetadataReadCache::record_oversize_read);
            return read();
        }
        if let Some(bytes) = self.with_cache(|cache| cache.lookup(offset, len)) {
            return Ok(bytes);
        }
        let bytes = read()?;
        source::require_metadata_length(offset, len, bytes.len())?;
        if let Some(shared) = bytes.shared()
            && shared.retained_bytes() <= self.config.max_entry_bytes()
            && shared.retained_bytes() <= self.config.max_bytes()
        {
            self.with_cache(|cache| cache.admit(offset, shared, self.config));
        }
        Ok(bytes)
    }

    /// Removes cached entries overlapping `[offset, offset + len)`.
    ///
    /// Skips cache access when `len` is zero or caching is disabled.
    pub fn invalidate_overlapping(&self, offset: u64, len: usize) {
        if len == 0 || !self.config.is_enabled() {
            return;
        }
        self.with_cache(|cache| cache.invalidate_overlapping(offset, len));
    }

    /// Removes all cached entries and adds the removed count to the invalidation counter.
    ///
    /// Skips cache access when caching is disabled.
    pub fn invalidate_all(&self) {
        if !self.config.is_enabled() {
            return;
        }
        self.with_cache(MetadataReadCache::invalidate_all);
    }

    /// Returns cache statistics, or `None` if caching is disabled.
    pub fn stats(&self) -> Option<MetadataCacheStats> {
        self.config
            .is_enabled()
            .then(|| self.with_cache(|cache| cache.stats()))
    }

    /// Resets cumulative cache counters while retaining cached entries.
    ///
    /// Skips cache access when caching is disabled.
    pub fn reset_stats(&self) {
        if self.config.is_enabled() {
            self.with_cache(MetadataReadCache::reset_stats);
        }
    }

    /// Runs `f` with mutable access to the inner [`MetadataReadCache`], releasing the guard
    /// before returning.
    ///
    /// Recovers the inner cache on a poisoned `std::sync::Mutex` under `std`, and borrows the
    /// [`core::cell::RefCell`] mutably without `std`.
    pub(super) fn with_cache<R>(&self, f: impl FnOnce(&mut MetadataReadCache) -> R) -> R {
        #[cfg(feature = "std")]
        {
            let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            f(&mut guard)
        }
        #[cfg(not(feature = "std"))]
        {
            let mut guard = self.cache.borrow_mut();
            f(&mut guard)
        }
    }
}

/// A bounded least-recently-used cache of owned metadata reads.
///
/// Entries are indexed by their requested range and access order. In-place writers invalidate
/// entries that overlap a write, and refreshing readers invalidate all entries.
#[derive(Debug)]
pub struct MetadataReadCache {
    entries: BTreeMap<(u64, usize), CachedMetadataRead>,
    by_access: BTreeMap<u64, (u64, usize)>,
    current_bytes: usize,
    tick: u64,
    longest_entry: usize,
    hits: u64,
    misses: u64,
    oversize_reads: u64,
    evictions: u64,
    invalidations: u64,
}

impl MetadataReadCache {
    /// Creates an empty cache with zeroed counters.
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            by_access: BTreeMap::new(),
            current_bytes: 0,
            tick: 0,
            longest_entry: 0,
            hits: 0,
            misses: 0,
            oversize_reads: 0,
            evictions: 0,
            invalidations: 0,
        }
    }

    /// Returns cached metadata bytes for `(offset, len)`, updating hit and miss counters.
    ///
    /// On a hit, refreshes the entry's access order, increments the hit counter, and returns a
    /// shared clone of its bytes. On a miss, increments the miss counter and returns `None`.
    pub fn lookup(&mut self, offset: u64, len: usize) -> Option<MetadataBytes<'static>> {
        let key = (offset, len);
        let tick = self.tick + 1;
        let Some(entry) = self.entries.get_mut(&key) else {
            self.misses += 1;
            return None;
        };
        let previous = core::mem::replace(&mut entry.last_access, tick);
        let bytes = entry.bytes.clone();
        self.tick = tick;
        self.hits += 1;
        self.by_access.remove(&previous);
        self.by_access.insert(tick, key);
        Some(bytes)
    }

    /// Increments the oversize-read counter for a read that exceeds the cache limits.
    pub fn record_oversize_read(&mut self) {
        self.oversize_reads += 1;
    }

    /// Inserts an eligible metadata read at `offset`, evicting least-recently-used entries to fit
    /// the configured byte budget.
    ///
    /// Skips admission when caching is disabled, when `bytes` is empty or has zero retained
    /// backing capacity (such as a borrowed slice), or when its length or retained capacity
    /// exceeds [`MetadataCacheConfig::max_entry_bytes`] or [`MetadataCacheConfig::max_bytes`].
    /// Replacing an existing entry at `(offset, bytes.len())` does not count the removed entry as
    /// an eviction.
    pub fn admit(
        &mut self,
        offset: u64,
        bytes: MetadataBytes<'static>,
        config: MetadataCacheConfig,
    ) {
        let len = bytes.len();
        let retained = bytes.retained_bytes();
        if !config.is_enabled()
            || len == 0
            || retained == 0
            || len > config.max_entry_bytes()
            || retained > config.max_entry_bytes()
            || retained > config.max_bytes()
        {
            return;
        }

        let key = (offset, len);
        self.remove(key);

        self.tick += 1;
        let tick = self.tick;
        self.longest_entry = self.longest_entry.max(len);
        self.current_bytes += retained;
        self.entries.insert(
            key,
            CachedMetadataRead {
                bytes,
                last_access: tick,
            },
        );
        self.by_access.insert(tick, key);
        debug_assert_eq!(
            self.entries.len(),
            self.by_access.len(),
            "every entry holds exactly one access row"
        );
        self.evict_to_budget(config.max_bytes());
    }

    /// Removes cached entries overlapping `[offset, offset + len)`.
    pub fn invalidate_overlapping(&mut self, offset: u64, len: usize) {
        if len == 0 {
            return;
        }
        let end = offset.saturating_add(len as u64);
        let first = offset.saturating_sub(self.longest_entry as u64);
        let overlapping_keys: Vec<(u64, usize)> = self
            .entries
            .range((first, 0)..(end, 0))
            .filter(|((entry_offset, entry_len), _)| {
                entry_offset.saturating_add(*entry_len as u64) > offset
            })
            .map(|(key, _)| *key)
            .collect();
        self.invalidations += overlapping_keys.len() as u64;
        for key in overlapping_keys {
            self.remove(key);
        }
    }

    /// Removes all cached entries and adds the removed count to the invalidation counter.
    ///
    /// Preserves hit, miss, oversize-read, and eviction counters.
    pub fn invalidate_all(&mut self) {
        let count = self.entries.len() as u64;
        if count == 0 {
            return;
        }
        self.invalidations += count;
        self.entries.clear();
        self.by_access.clear();
        self.current_bytes = 0;
        self.longest_entry = 0;
    }

    /// Resets cumulative counters, retaining cached entries and occupancy counts.
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.oversize_reads = 0;
        self.evictions = 0;
        self.invalidations = 0;
    }

    /// Returns cumulative counters and current occupancy.
    pub fn stats(&self) -> MetadataCacheStats {
        MetadataCacheStatsFields {
            hits: self.hits,
            misses: self.misses,
            oversize_reads: self.oversize_reads,
            evictions: self.evictions,
            invalidations: self.invalidations,
            entries: self.entries.len(),
            bytes: self.current_bytes,
        }
        .build()
    }

    fn remove(&mut self, key: (u64, usize)) {
        if let Some(entry) = self.entries.remove(&key) {
            self.by_access.remove(&entry.last_access);
            self.current_bytes -= entry.bytes.retained_bytes();
        }
        debug_assert_eq!(
            self.entries.len(),
            self.by_access.len(),
            "every entry holds exactly one access row"
        );
    }

    fn evict_to_budget(&mut self, max_bytes: usize) {
        while self.current_bytes > max_bytes {
            let Some((_, &key)) = self.by_access.first_key_value() else {
                break;
            };
            self.evictions += 1;
            self.remove(key);
        }
    }
}

impl Default for MetadataReadCache {
    /// Returns [`MetadataReadCache::new`], an empty cache with zeroed counters.
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct CachedMetadataRead {
    bytes: MetadataBytes<'static>,
    last_access: u64,
}
