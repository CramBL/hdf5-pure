//! The chunk cache of a dataset handle, which holds the dataset's parsed chunk index and its
//! decompressed chunks between reads.
//!
//! A [`ChunkCache`] that retains the [`ParsedChunkIndex`] the first read loads shares it with the
//! later reads through the same `Dataset` handle until [`ChunkCache::clear`], so
//! those reads list the chunks without reading the chunk index from the file. The cache keeps
//! decompressed chunks within the byte and slot budgets of a [`ChunkCacheConfig`].

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::Debug;
use core::ops::DerefMut;
use core::slice;

#[cfg(feature = "std")]
use std::sync::Mutex;
#[cfg(feature = "std")]
use std::sync::MutexGuard;
#[cfg(feature = "std")]
use std::sync::PoisonError;

#[cfg(doc)]
use hdf5_pure_core::MetadataCacheConfig;
use hdf5_pure_data::__private::ParsedChunkIndex;

#[cfg(not(feature = "std"))]
use crate::nosync::Mutex;

/// Coordinate key for a chunk, the N-dimensional offset vector.
pub(crate) type ChunkCoord = Vec<u64>;

/// Default maximum bytes of decompressed chunk data to cache.
const DEFAULT_CACHE_BYTES: usize = 1024 * 1024; // 1 MiB

/// Default maximum number of cached decompressed chunks.
const DEFAULT_MAX_SLOTS: usize = 16;

/// Configuration for a per-dataset chunk cache.
///
/// The byte and slot limits are the `hdf5-pure` counterpart of the
/// `rdcc_nbytes` and `rdcc_nslots` raw-data chunk-cache settings from HDF5's
/// `H5Pset_cache`. They apply to decompressed raw chunk data. The optional
/// chunk-index cache controls whether `hdf5-pure` retains the parsed chunk
/// address index between reads of the same `Dataset`. Disabling the
/// index cache lowers retained metadata memory at the cost of re-scanning the
/// on-disk chunk index for repeated reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkCacheConfig {
    max_bytes: usize,
    max_slots: usize,
    cache_index: bool,
}

impl ChunkCacheConfig {
    /// Creates a configuration with the default limits: 1 MiB of decompressed
    /// chunks, 16 slots, and retained parsed chunk indexes.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_bytes: DEFAULT_CACHE_BYTES,
            max_slots: DEFAULT_MAX_SLOTS,
            cache_index: true,
        }
    }

    /// Creates a configuration from HDF5 `H5Pset_cache` raw data chunk-cache values.
    ///
    /// `rdcc_nslots` maps to the maximum retained chunk slots and
    /// `rdcc_nbytes` maps to the maximum retained decompressed chunk bytes.
    /// Modern HDF5 ignores `H5Pset_cache`'s `mdc_nelmts`. Use
    /// [`MetadataCacheConfig`] for the metadata-cache budget.
    ///
    /// # Preemption weight (`rdcc_w0`)
    ///
    /// C's third field is a head start, in entries, for a rule that preempts only
    /// chunks the caller consumed *in full* before the unqualified rule joins the
    /// walk (`H5D__chunk_cache_prune`, discriminating on
    /// `H5D_rdcc_ent_t::rd_count` / `wr_count`). Nothing here corresponds to it. This
    /// cache holds decompressed data read from the file, so there is no dirty
    /// chunk for `wr_count` to describe. It records only whether a chunk is
    /// held, never how much of it a caller took, so the `rd_count` class it would
    /// sort by does not exist to be sorted.
    ///
    /// A whole read prevents scan self-eviction without a knob: once another
    /// chunk cannot fit alongside the pass's own retained chunks within the slot
    /// or byte budget, the cache rejects further offers from that pass without
    /// evicting those chunks, so no self-evicting prune occurs for a preemption
    /// policy to order. The field-by-field argument, including why a row window
    /// uses plain LRU eviction and why recency already keeps what it needs, is
    /// in the property-support reference on `FileAccessProperties`.
    #[must_use]
    pub const fn from_h5p_cache(rdcc_nslots: usize, rdcc_nbytes: usize) -> Self {
        Self {
            max_bytes: rdcc_nbytes,
            max_slots: rdcc_nslots,
            cache_index: true,
        }
    }

    /// Creates a configuration that disables retained decompressed chunks and parsed chunk indexes.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            max_bytes: 0,
            max_slots: 0,
            cache_index: false,
        }
    }

    /// Sets the maximum decompressed chunk bytes retained per dataset.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Sets the maximum number of decompressed chunk slots retained per dataset.
    #[must_use]
    pub const fn with_max_slots(mut self, max_slots: usize) -> Self {
        self.max_slots = max_slots;
        self
    }

    /// Enables or disables retaining the parsed chunk index between reads.
    #[must_use]
    pub const fn with_index_cache(mut self, enabled: bool) -> Self {
        self.cache_index = enabled;
        self
    }

    /// Returns the maximum decompressed chunk bytes retained per dataset.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the maximum decompressed chunk slots retained per dataset.
    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Returns whether parsed chunk indexes are retained between reads.
    #[must_use]
    pub const fn index_cache_enabled(&self) -> bool {
        self.cache_index
    }

    /// Returns `true` if either the decompressed chunk cache or the parsed chunk-index cache is
    /// enabled.
    ///
    /// The decompressed chunk cache is enabled when both [`max_bytes`](Self::max_bytes) and
    /// [`max_slots`](Self::max_slots) are nonzero.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        (self.max_bytes > 0 && self.max_slots > 0) || self.cache_index
    }
}

impl Default for ChunkCacheConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Occupancy and cumulative counters of a dataset's chunk cache.
///
/// Returned by `Dataset::chunk_cache_stats`.
/// [`index_loaded`](Self::index_loaded), [`cached_chunks`](Self::cached_chunks),
/// and [`cached_bytes`](Self::cached_bytes) report current occupancy. The
/// cumulative counters cover the lifetime of the handle since opening or since
/// the last `Dataset::reset_chunk_cache_stats`.
///
/// The reason to look is that [`ChunkCacheConfig`] is a budget chosen before a
/// single chunk has been read, and nothing else reports whether it was the right
/// one:
///
/// - [`hit_rate`](Self::hit_rate) measures cache reuse across repeated chunk lookups.
/// - [`rejections`](Self::rejections) and [`evictions`](Self::evictions)
///   together say whether the working set outgrew the budget. **Read both**:
///   which of the two moves depends on how the dataset is being read. A whole
///   read never evicts chunks it inserted or reused in the current pass, so
///   from an empty cache or on repeated whole reads it rejects without
///   evicting, though it evicts unused chunks left by earlier reads. A row
///   window ([`Dataset::read_rows`](crate::Dataset::read_rows),
///   [`Dataset::read_raw_rows`](crate::Dataset::read_raw_rows), and
///   [`Dataset::read_string_rows`](crate::Dataset::read_string_rows)) evicts by
///   plain LRU, so it evicts and never rejects. Either
///   one climbing while [`hit_rate`](Self::hit_rate) stays low is the same
///   finding.
/// - [`oversize_chunks`](Self::oversize_chunks) says whether a single chunk is
///   larger than the whole byte budget, in which case no slot count helps.
/// - [`invalidations`](Self::invalidations) says how many retained chunks a
///   commit in this session threw away.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChunkCacheStats {
    index_loaded: bool,
    cached_chunks: usize,
    cached_bytes: usize,
    counters: Counters,
}

impl ChunkCacheStats {
    /// Returns `true` if the parsed chunk index is retained in memory.
    #[must_use]
    pub const fn index_loaded(&self) -> bool {
        self.index_loaded
    }

    /// Returns the number of decompressed chunks currently retained.
    #[must_use]
    pub const fn cached_chunks(&self) -> usize {
        self.cached_chunks
    }

    /// Returns the total bytes of decompressed chunk data currently retained.
    #[must_use]
    pub const fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    /// Returns the number of chunk lookups served from retained decompressed data.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.counters.hits
    }

    /// Returns the number of chunk lookups that missed retained decompressed data.
    ///
    /// Excludes chunks counted in [`oversize_chunks`](Self::oversize_chunks).
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.counters.misses
    }

    /// Returns the number of retained chunks dropped to make room for another chunk.
    ///
    /// A *whole* read never evicts a chunk it placed or was served, so on that
    /// path this counts only what one read took from an earlier read's chunks
    /// that it did not itself use: zero for a dataset read the same way twice,
    /// and no evidence either way about the budget. See
    /// [`rejections`](Self::rejections) for that. A *row window* uses the
    /// plain LRU rule instead, since the chunk its successor needs is the one it
    /// finished on. There this is the budget signal and `rejections` is the
    /// figure that stays at zero.
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.counters.evictions
    }

    /// Returns the number of chunks offered and not retained because they could
    /// not fit alongside chunks already retained for the same read within the
    /// slot or byte budget.
    ///
    /// A whole read visits each of its chunks exactly once. Once an offered chunk
    /// cannot fit alongside the pass's own retained chunks within the slot or
    /// byte budget, evicting those chunks to insert a later one serves no
    /// subsequent lookup in the same pass, so the cache rejects the offer. That makes
    /// this the budget signal on that path. Whole reads protect chunks inserted or
    /// reused during the current pass, but can evict other cached chunks. From an
    /// initially empty cache sized to retain exactly one eighth of equally sized
    /// chunks, the read rejects the other seven eighths without evictions. A row
    /// window reverses the two: it evicts by plain LRU and never reaches this.
    ///
    /// Counted apart from [`oversize_chunks`](Self::oversize_chunks), which more
    /// slots would not fix.
    #[must_use]
    pub const fn rejections(&self) -> u64 {
        self.counters.rejections
    }

    /// Returns the number of offered chunks whose decompressed size exceeds
    /// [`ChunkCacheConfig::max_bytes`] while the data cache is enabled.
    ///
    /// Raising [`max_slots`](ChunkCacheConfig::max_slots) does nothing for these.
    /// Only a byte budget of at least one chunk admits them. Like
    /// [`rejections`](Self::rejections), this counts offers, so a chunk too large
    /// for the budget is counted again on every read that reaches it.
    ///
    /// Excluded from [`misses`](Self::misses), [`lookups`](Self::lookups), and
    /// [`hit_rate`](Self::hit_rate).
    #[must_use]
    pub const fn oversize_chunks(&self) -> u64 {
        self.counters.oversize_chunks
    }

    /// Returns the number of retained chunks dropped because a commit in this
    /// session may have made them stale.
    ///
    /// Session-wide, not handle-wide: a commit through *any* handle advances the
    /// file's content revision, and every dataset handle drops its chunks the
    /// next time it resolves. Only a read-write session invalidates. This stays
    /// zero on a read-only open. Invalidations approaching
    /// [`misses`](Self::misses) mean the session is rewriting the chunks it is
    /// caching, and a larger budget will not change that.
    #[must_use]
    pub const fn invalidations(&self) -> u64 {
        self.counters.invalidations
    }

    /// Returns the total number of chunk lookups, hits plus misses.
    ///
    /// Excludes chunks counted in [`oversize_chunks`](Self::oversize_chunks).
    #[must_use]
    pub const fn lookups(&self) -> u64 {
        self.counters.hits.saturating_add(self.counters.misses)
    }

    /// Returns the fraction of chunk lookups served from the cache, or `None` when
    /// [`lookups`](Self::lookups) is zero.
    ///
    /// Excludes chunks counted in [`oversize_chunks`](Self::oversize_chunks), so reading only
    /// oversize chunks returns `None`. After at least one lookup with data caching disabled,
    /// returns `Some(0.0)` because every lookup misses. See [`ChunkCacheConfig::is_enabled`].
    #[must_use]
    pub fn hit_rate(&self) -> Option<f64> {
        let lookups = self.lookups();
        if lookups == 0 {
            return None;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "a hit rate is a ratio; f64 holds these counts exactly far past any \
                      chunk count a process will reach"
        )]
        Some(self.counters.hits as f64 / lookups as f64)
    }
}

/// Cached decompressed chunk payload shared across read callers without copying.
#[derive(Clone, Debug)]
pub(crate) enum CachedBytes {
    Owned(Arc<Vec<u8>>),
    Shared(Arc<[u8]>),
}

impl CachedBytes {
    fn from_vec(bytes: Vec<u8>) -> Self {
        Self::Owned(Arc::new(bytes))
    }

    fn from_slice(bytes: &[u8]) -> Self {
        Self::Shared(Arc::from(bytes))
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes.as_slice(),
            Self::Shared(bytes) => bytes,
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Decompressed chunk payloads returned by a batch cache lookup.
#[derive(Debug)]
pub(crate) enum CachedChunks {
    Many(Vec<CachedBytes>),
    Single(CachedBytes),
}

impl CachedChunks {
    pub(crate) fn as_slice(&self) -> &[CachedBytes] {
        match self {
            Self::Many(chunks) => chunks.as_slice(),
            Self::Single(chunk) => slice::from_ref(chunk),
        }
    }
}

/// Initial state of a cached whole-dataset read acquired under one cache lock.
pub(crate) enum WholeReadStart {
    ColdIndex {
        pass: CachePass,
        has_cached_chunks: bool,
    },
    Hit {
        index: Arc<ParsedChunkIndex>,
        chunks: CachedChunks,
    },
    WarmIndex {
        index: Arc<ParsedChunkIndex>,
        pass: CachePass,
        cached_coords: Option<Vec<ChunkCoord>>,
    },
}

/// Initial state of a chunked region read acquired under one cache lock.
pub(crate) enum RegionReadStart {
    ColdIndex {
        pass: Option<CachePass>,
        has_cached_chunks: bool,
    },
    WarmIndex {
        index: Arc<ParsedChunkIndex>,
        pass: Option<CachePass>,
        has_cached_chunks: bool,
    },
}

/// Result of looking up every chunk in a selection under one cache lock.
pub(crate) enum BatchLookup {
    Hit(CachedChunks),
    Miss {
        cached_coords: Option<Vec<ChunkCoord>>,
    },
}

// ---------------------------------------------------------------------------
// LRU entry
// ---------------------------------------------------------------------------

struct CachedChunk {
    coord: ChunkCoord,
    data: CachedBytes,
    /// Monotonically increasing access counter for LRU ordering.
    last_access: u64,
    /// The read pass that stored it, so that pass cannot evict it again.
    stored_by: u64,
}

/// One read's pass over a set of chunks for cache admission.
///
/// Every read path in this crate visits each of its chunks once. Within one pass, evicting a
/// chunk to make room for another cannot serve a later lookup in that pass, because the
/// displaced chunk has already been placed and neither chunk is read again during the pass.
/// During one pass, the cache admits chunks while they fit alongside the pass's own retained
/// entries within the slot and byte budgets, then rejects offers that cannot fit and retains
/// the prefix of chunks reached first.
///
/// # Admission policy
///
/// Retaining the trailing chunks requires evicting earlier slots from the same read. A read that
/// benefits from retaining the tail uses [`CachePass::LRU`].
///
/// A whole-dataset read with data caching enabled and each chunk within the byte budget uses a real
/// pass because a repeated whole read starts at the beginning, where a retained prefix provides
/// hits without eviction churn. A standalone row window (`Dataset::read_raw_rows`) uses
/// [`CachePass::LRU`] because an adjacent follow-up window shares the boundary chunk at the end
/// of the current window. The windowed reader ([`ChunkRead`](crate::chunked_read::ChunkRead))
/// allocates one pass on its first nonempty read and reuses it across windows so a multi-window
/// sweep over a whole dataset shares one pass.
///
/// # Claiming served slots
///
/// A read claims any slot it is served from as well as any slot it inserts, preventing a repeat
/// read from evicting reused chunks with chunks read once. Claiming applies only to chunks
/// served to the read: a read whose chunks do not overlap the cache claims nothing and replaces
/// earlier entries, and a read with partial overlap keeps the reused half while replacing the
/// rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachePass(u64);

impl CachePass {
    /// Plain LRU admission where the cache may evict any slot, including slots inserted under `LRU`.
    ///
    /// The cache identifies this mode by equality against this constant. Zero lies outside the
    /// range of allocated pass identities, and checking for `LRU` ensures the cache does not
    /// treat earlier `LRU` slots as protected by the same pass.
    pub(crate) const LRU: Self = Self(0);
}

// ---------------------------------------------------------------------------
// ChunkCache
// ---------------------------------------------------------------------------

/// The cache of one dataset's parsed chunk index and decompressed chunks.
///
/// The first read loads the [`ParsedChunkIndex`], and the cache retains it for later reads if its
/// [`ChunkCacheConfig`] enables the index cache. Decompressed chunks are kept within the byte and
/// slot budgets of the configuration, by the admission rules [`CachePass`] describes.
///
/// A lock of type `L`, a [`CacheLock`], holds the cache state, so the methods that change it take
/// `&self`. With `std` the default lock is `std::sync::Mutex`, and the cache is `Sync`. Without
/// `std` it is a single-threaded mutex over a `RefCell`, and the cache is not `Sync`.
pub(crate) struct ChunkCache<L = Mutex<CacheInner>> {
    config: ChunkCacheConfig,
    inner: L,
}

/// The state of a [`ChunkCache`], which its lock holds.
pub(crate) struct CacheInner {
    /// The retained parsed chunk index, or `None` before a read loads one, after
    /// [`ChunkCache::clear`], and always if the configuration disables the index cache.
    index: Option<Arc<ParsedChunkIndex>>,

    /// LRU cache of decompressed chunk data.
    slots: Vec<CachedChunk>,

    /// Current total bytes of cached decompressed data.
    current_bytes: usize,

    /// Monotonic counter for LRU ordering.
    tick: u64,

    /// Monotonic counter handing out [`CachePass`] identities.
    pass: u64,

    /// Cumulative counters reported by [`ChunkCache::stats`].
    counters: Counters,
}

/// The cumulative half of [`ChunkCacheStats`], kept beside the slots it
/// describes so a snapshot is taken under one lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Counters {
    hits: u64,
    misses: u64,
    evictions: u64,
    rejections: u64,
    oversize_chunks: u64,
    invalidations: u64,
}

impl<L> ChunkCache<L> {
    pub(crate) const fn index_cache_enabled(&self) -> bool {
        self.config.cache_index
    }

    pub(crate) const fn data_cache_enabled(&self) -> bool {
        self.config.max_bytes > 0 && self.config.max_slots > 0
    }

    pub(crate) const fn max_bytes(&self) -> usize {
        self.config.max_bytes
    }

    pub(crate) const fn max_slots(&self) -> usize {
        self.config.max_slots
    }

    pub(crate) const fn is_oversize(&self, chunk_bytes: usize) -> bool {
        self.data_cache_enabled() && chunk_bytes > self.config.max_bytes
    }
}

impl<L: CacheLock<CacheInner>> ChunkCache<L> {
    /// Creates a chunk cache with the default limits (1 MiB, 16 slots).
    pub(crate) fn new() -> Self {
        Self::with_capacity(DEFAULT_CACHE_BYTES, DEFAULT_MAX_SLOTS)
    }

    /// Creates a chunk cache with byte budget `max_bytes` and slot limit `max_slots`.
    pub(crate) fn with_capacity(max_bytes: usize, max_slots: usize) -> Self {
        Self::with_config(
            ChunkCacheConfig::new()
                .with_max_bytes(max_bytes)
                .with_max_slots(max_slots),
        )
    }

    /// Creates a chunk cache from `config`.
    pub(crate) fn with_config(config: ChunkCacheConfig) -> Self {
        Self {
            config,
            inner: L::new(CacheInner {
                index: None,
                slots: Vec::with_capacity(config.max_slots.min(64)),
                current_bytes: 0,
                tick: 0,
                pass: 0,
                counters: Counters::default(),
            }),
        }
    }

    /// Returns a snapshot of the cache's occupancy and cumulative counters.
    ///
    /// Locks the cache briefly to read a consistent snapshot.
    pub(crate) fn stats(&self) -> ChunkCacheStats {
        let inner = self.lock();
        ChunkCacheStats {
            index_loaded: inner.index.is_some(),
            cached_chunks: inner.slots.len(),
            cached_bytes: inner.current_bytes,
            counters: inner.counters,
        }
    }

    /// Resets the cumulative counters to zero, leaving the retained index and chunks intact.
    ///
    /// Occupancy is unaffected, so a caller can measure one read without the reads that
    /// warmed the cache for it.
    pub(crate) fn reset_stats(&self) {
        let mut inner = self.lock();
        inner.counters = Counters::default();
    }

    /// Starts a whole-dataset read under one lock, returning cached chunks on a full hit or the pass
    /// and optional cached coordinates.
    pub(crate) fn begin_whole_read(
        &self,
        chunk_bytes: usize,
        can_batch: bool,
        snapshot_coords: bool,
    ) -> WholeReadStart {
        let data_enabled = self.data_cache_enabled();
        let fits_budget = data_enabled && chunk_bytes <= self.config.max_bytes;
        if !self.config.cache_index && !data_enabled {
            return WholeReadStart::ColdIndex {
                pass: CachePass::LRU,
                has_cached_chunks: false,
            };
        }
        let mut inner = self.lock();
        let pass = if fits_budget {
            inner.pass += 1;
            CachePass(inner.pass)
        } else {
            CachePass::LRU
        };
        if let Some(index) = inner.index.clone() {
            if can_batch
                && fits_budget
                && !index.descriptors().is_empty()
                && index.descriptors().len() <= inner.slots.len()
                && let Some(chunks) = Self::take_all_inner(&mut inner, pass, || {
                    index.chunks().map(|chunk| chunk.coord)
                })
            {
                return WholeReadStart::Hit { index, chunks };
            }
            let cached_coords = (snapshot_coords && fits_budget && !inner.slots.is_empty())
                .then(|| inner.slots.iter().map(|slot| slot.coord.clone()).collect());
            return WholeReadStart::WarmIndex {
                index,
                pass,
                cached_coords,
            };
        }
        let has_cached_chunks = fits_budget && !inner.slots.is_empty();
        WholeReadStart::ColdIndex {
            pass,
            has_cached_chunks,
        }
    }

    pub(crate) fn take_whole_read_hit(
        &self,
        chunk_bytes: usize,
    ) -> Option<(Arc<ParsedChunkIndex>, CachedChunks)> {
        if !self.config.cache_index
            || !self.data_cache_enabled()
            || chunk_bytes > self.config.max_bytes
        {
            return None;
        }
        let mut inner = self.lock();
        let next_pass = inner.pass + 1;
        let index = inner.index.as_ref()?;
        if index.descriptors().is_empty() || index.descriptors().len() > inner.slots.len() {
            return None;
        }
        let index = Arc::clone(index);
        let chunks = Self::take_all_inner(&mut inner, CachePass(next_pass), || {
            index.chunks().map(|chunk| chunk.coord)
        })?;
        inner.pass = next_pass;
        Some((index, chunks))
    }

    /// Starts a region read under one lock, returning any retained index, an optional pass, and
    /// whether cached chunks exist.
    pub(crate) fn begin_region_read(&self, need_pass: bool) -> RegionReadStart {
        let data_enabled = self.data_cache_enabled();
        if !self.config.cache_index && !data_enabled {
            return RegionReadStart::ColdIndex {
                pass: need_pass.then_some(CachePass::LRU),
                has_cached_chunks: false,
            };
        }
        let mut inner = self.lock();
        let pass = need_pass.then(|| {
            if data_enabled {
                inner.pass += 1;
                CachePass(inner.pass)
            } else {
                CachePass::LRU
            }
        });
        let has_cached_chunks = data_enabled && !inner.slots.is_empty();
        match inner.index.clone() {
            Some(index) => RegionReadStart::WarmIndex {
                index,
                pass,
                has_cached_chunks,
            },
            None => RegionReadStart::ColdIndex {
                pass,
                has_cached_chunks,
            },
        }
    }

    /// Retains `index` when index caching is enabled and returns the shared [`ParsedChunkIndex`].
    pub(crate) fn store_parsed_index(&self, index: ParsedChunkIndex) -> Arc<ParsedChunkIndex> {
        let index = Arc::new(index);
        if !self.config.cache_index {
            return index;
        }
        let mut inner = self.lock();
        Arc::clone(inner.index.get_or_insert(index))
    }

    /// Retains `index` when index caching is enabled and returns it with cached chunk coordinates
    /// when `chunk_bytes` fits the budget.
    pub(crate) fn store_parsed_index_with_coords(
        &self,
        index: ParsedChunkIndex,
        had_cached_chunks: bool,
        chunk_bytes: usize,
    ) -> (Arc<ParsedChunkIndex>, Option<Vec<ChunkCoord>>) {
        let fits_budget = self.data_cache_enabled() && chunk_bytes <= self.config.max_bytes;
        let index = Arc::new(index);
        if !self.config.cache_index {
            let coords = (had_cached_chunks && fits_budget)
                .then(|| self.cached_coords_if_nonempty())
                .flatten();
            return (index, coords);
        }
        let mut inner = self.lock();
        let stored = Arc::clone(inner.index.get_or_insert(index));
        let coords = (fits_budget && !inner.slots.is_empty())
            .then(|| inner.slots.iter().map(|slot| slot.coord.clone()).collect());
        (stored, coords)
    }

    /// Retains `index` when index caching is enabled and reports whether any cached chunks exist.
    pub(crate) fn store_parsed_index_reporting_slots(
        &self,
        index: ParsedChunkIndex,
        had_cached_chunks: bool,
    ) -> (Arc<ParsedChunkIndex>, bool) {
        let index = Arc::new(index);
        if !self.config.cache_index {
            return (index, had_cached_chunks && self.data_cache_enabled());
        }
        let mut inner = self.lock();
        let stored = Arc::clone(inner.index.get_or_insert(index));
        let has_cached_chunks = self.data_cache_enabled() && !inner.slots.is_empty();
        (stored, has_cached_chunks)
    }

    /// Returns all requested chunks on a complete hit under one lock, or the currently cached
    /// coordinates on a miss.
    pub(crate) fn take_all_or_cached_coords<'a, I>(
        &self,
        pass: CachePass,
        chunk_bytes: usize,
        make_coords: impl Fn() -> I,
    ) -> BatchLookup
    where
        I: ExactSizeIterator<Item = &'a [u64]>,
    {
        if !self.data_cache_enabled() || chunk_bytes > self.config.max_bytes {
            return BatchLookup::Miss {
                cached_coords: None,
            };
        }
        let mut inner = self.lock();
        if let Some(chunks) = Self::take_all_inner(&mut inner, pass, make_coords) {
            return BatchLookup::Hit(chunks);
        }
        let cached_coords = (!inner.slots.is_empty())
            .then(|| inner.slots.iter().map(|slot| slot.coord.clone()).collect());
        BatchLookup::Miss { cached_coords }
    }

    /// Looks up a decompressed chunk by `coord`, claiming its slot for `pass` on a hit.
    pub(crate) fn get_decompressed(
        &self,
        pass: CachePass,
        coord: &[u64],
        chunk_bytes: usize,
    ) -> Option<CachedBytes> {
        if self.is_oversize(chunk_bytes) {
            return None;
        }
        let mut guard = self.lock();
        let inner = &mut *guard;
        if !self.data_cache_enabled() {
            inner.counters.misses += 1;
            return None;
        }
        inner.tick += 1;
        let tick = inner.tick;
        for slot in &mut inner.slots {
            if slot.coord.as_slice() == coord {
                slot.last_access = tick;
                if pass != CachePass::LRU {
                    slot.stored_by = pass.0;
                }
                inner.counters.hits += 1;
                return Some(slot.data.clone());
            }
        }
        inner.counters.misses += 1;
        None
    }

    /// Adds `misses` and `oversize_chunks` to the cumulative counters in one lock acquisition.
    pub(crate) fn record_uncached_stats(&self, misses: u64, oversize_chunks: u64) {
        if misses == 0 && oversize_chunks == 0 {
            return;
        }
        let mut inner = self.lock();
        inner.counters.misses += misses;
        inner.counters.oversize_chunks += oversize_chunks;
    }

    #[cfg(test)]
    pub(crate) fn begin_pass(&self) -> CachePass {
        let mut inner = self.lock();
        inner.pass += 1;
        CachePass(inner.pass)
    }

    fn take_all_inner<'a, I>(
        inner: &mut CacheInner,
        pass: CachePass,
        make_coords: impl Fn() -> I,
    ) -> Option<CachedChunks>
    where
        I: ExactSizeIterator<Item = &'a [u64]>,
    {
        let mut coords = make_coords();
        let count = coords.len();
        if count == 0 || count > inner.slots.len() {
            return None;
        }
        if count == 1 {
            let coord = coords.next()?;
            let slot = inner
                .slots
                .iter_mut()
                .find(|slot| slot.coord.as_slice() == coord)?;
            inner.tick += 1;
            slot.last_access = inner.tick;
            if pass != CachePass::LRU {
                slot.stored_by = pass.0;
            }
            inner.counters.hits += 1;
            return Some(CachedChunks::Single(slot.data.clone()));
        }
        if !coords.all(|coord| {
            inner
                .slots
                .iter()
                .any(|slot| slot.coord.as_slice() == coord)
        }) {
            return None;
        }
        let mut chunks = Vec::with_capacity(count);
        for coord in make_coords() {
            if let Some(slot) = inner
                .slots
                .iter_mut()
                .find(|slot| slot.coord.as_slice() == coord)
            {
                inner.tick += 1;
                slot.last_access = inner.tick;
                if pass != CachePass::LRU {
                    slot.stored_by = pass.0;
                }
                inner.counters.hits += 1;
                chunks.push(slot.data.clone());
            }
        }
        debug_assert_eq!(chunks.len(), count);
        Some(CachedChunks::Many(chunks))
    }

    /// Makes room for a `data_len`-byte chunk at `coord`, reporting whether the
    /// caller should go on to store it.
    ///
    /// The single place the admission policy lives, so the owned and borrowed
    /// entry points below cannot drift, and so the borrowed one learns it has
    /// nowhere to put the chunk *before* copying it.
    ///
    /// **On `true` the caller must push a slot**: the byte total has already been
    /// charged for it, and a caller that returned instead would leave the cache
    /// believing it holds bytes nothing occupies. On `false` nothing was changed
    /// beyond the LRU tick.
    fn reserve(
        inner: &mut CacheInner,
        config: ChunkCacheConfig,
        pass: CachePass,
        coord: &[u64],
        data_len: usize,
    ) -> bool {
        // A disabled cache skips admission and leaves all budget counters unchanged.
        if config.max_bytes == 0 || config.max_slots == 0 {
            return false;
        }
        // A chunk larger than the whole budget can never be retained, at any slot
        // count, so it is counted apart from the chunks that merely did not fit.
        if data_len > config.max_bytes {
            inner.counters.oversize_chunks += 1;
            return false;
        }

        // Check if already present
        inner.tick += 1;
        let tick = inner.tick;
        for slot in &mut inner.slots {
            if slot.coord == coord {
                slot.last_access = tick;
                return false; // already cached
            }
        }

        // A chunk this same pass stored is not taken back: that trades a chunk
        // nobody will read again for another one nobody will read again.
        //
        // Unless this is [`CachePass::LRU`], which uses the plain rule and
        // must therefore be allowed to evict what it stored itself. Testing that
        // by identity avoids relying on `LRU`'s number:
        // every `LRU` insert records the same `stored_by`, so an identity
        // comparison alone would make the second one see the first as its own and
        // reject it, turning the plain rule into fill-once for the life of the
        // cache.
        let evicts_its_own = pass == CachePass::LRU;
        let reclaimable = |slot: &&CachedChunk| evicts_its_own || slot.stored_by != pass.0;

        // Whether the reclaimable slots can make room *at all*, decided before
        // anything is removed. Evicting some and then finding the rest untouchable
        // would leave the cache holding less and storing nothing, dropping a chunk
        // when nothing replaces it. Removing every reclaimable slot is the most room there is
        // to be had, so the test is the loop's own exit condition evaluated
        // against that state.
        let (freed_slots, freed_bytes) = inner
            .slots
            .iter()
            .filter(reclaimable)
            .fold((0usize, 0usize), |(n, b), slot| {
                (n + 1, b + slot.data.len())
            });
        let (least_slots, least_bytes) = (
            inner.slots.len() - freed_slots,
            inner.current_bytes - freed_bytes,
        );
        if least_slots >= config.max_slots
            || (least_bytes + data_len > config.max_bytes && least_slots > 0)
        {
            inner.counters.rejections += 1;
            return false;
        }

        // Evict in LRU order until there is room. The check above proves a
        // reclaimable slot exists for as long as this condition holds, so the
        // `else` below cannot be reached. It returns without storing over
        // budget in case that reasoning is ever made false.
        while inner.slots.len() >= config.max_slots
            || (inner.current_bytes + data_len > config.max_bytes && !inner.slots.is_empty())
        {
            // The LRU slot among those an earlier pass stored.
            let lru_idx = inner
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| reclaimable(s))
                .min_by_key(|(_, s)| s.last_access)
                .map(|(i, _)| i);
            let Some(lru_idx) = lru_idx else {
                debug_assert!(
                    false,
                    "the feasibility check above admitted a chunk this pass cannot make room for"
                );
                return false;
            };
            let removed = inner.slots.swap_remove(lru_idx);
            inner.current_bytes -= removed.data.len();
            inner.counters.evictions += 1;
        }

        inner.current_bytes += data_len;
        true
    }

    /// Inserts decompressed chunk data into the LRU cache, taking ownership of `data`.
    ///
    /// Drops `data` without storing it if the cache is disabled, if `data` exceeds
    /// the byte budget, or if `data` cannot fit alongside this pass's retained
    /// chunks within the slot or byte budget. `coord` is borrowed and copied only
    /// on the path that stores it, so a caller in a loop needs no owned coordinate
    /// per chunk.
    pub(crate) fn put_decompressed(&self, pass: CachePass, coord: &[u64], data: Vec<u8>) {
        if !self.data_cache_enabled() {
            return;
        }
        let mut inner = self.lock();
        if !Self::reserve(&mut inner, self.config, pass, coord, data.len()) {
            return;
        }
        let last_access = inner.tick;
        inner.slots.push(CachedChunk {
            coord: coord.to_vec(),
            data: CachedBytes::from_vec(data),
            last_access,
            stored_by: pass.0,
        });
    }

    /// Returns the coordinates of all cached chunks, or `None` when none are cached.
    pub(crate) fn cached_coords_if_nonempty(&self) -> Option<Vec<ChunkCoord>> {
        if !self.data_cache_enabled() {
            return None;
        }
        let inner = self.lock();
        (!inner.slots.is_empty())
            .then(|| inner.slots.iter().map(|slot| slot.coord.clone()).collect())
    }

    /// Inserts a copy of `data` into the LRU cache if the admission policy retains it.
    ///
    /// The unfiltered read path scatters directly from the file buffer and copies
    /// into the cache only when the cache retains the chunk, avoiding copies when
    /// caching is disabled, when `data` exceeds the byte budget, or when `data`
    /// cannot fit alongside this pass's retained chunks within the slot or byte
    /// budget.
    pub(crate) fn put_decompressed_slice(&self, pass: CachePass, coord: &[u64], data: &[u8]) {
        if !self.data_cache_enabled() {
            return;
        }
        let mut inner = self.lock();
        if !Self::reserve(&mut inner, self.config, pass, coord, data.len()) {
            return;
        }
        let last_access = inner.tick;
        inner.slots.push(CachedChunk {
            coord: coord.to_vec(),
            data: CachedBytes::from_slice(data),
            last_access,
            stored_by: pass.0,
        });
    }

    /// Clears the retained chunk index and all cached decompressed chunks.
    ///
    /// Called after a mutation through the owning `Dataset`
    /// handle: an append relocates the trailing chunk and adds new index
    /// entries, so both the cached chunk index and any retained decompressed
    /// chunks may be stale.
    pub(crate) fn clear(&self) {
        let mut inner = self.lock();
        inner.index = None;
        // Counted before the drop, per chunk: what a
        // caller compares against its miss count is how much retained
        // data a write threw away, not how many times a write happened.
        inner.counters.invalidations += inner.slots.len() as u64;
        inner.slots.clear();
        inner.current_bytes = 0;
        inner.tick = 0;
    }

    /// Locks the cache state until the returned guard drops.
    ///
    /// # Panics
    ///
    /// Panics if [`CacheLock::lock`] returns an error.
    #[expect(
        clippy::expect_used,
        reason = "no method locks the cache while it holds a guard"
    )]
    fn lock(&self) -> L::Guard<'_> {
        // No method of the cache locks it while holding a guard, so the lock is free here.
        // With `std::sync::Mutex`, only a panic under a guard poisons the lock, and such a panic is
        // a bug in the crate.
        self.inner
            .lock()
            .expect("the chunk cache is locked by one guard at a time")
    }
}

impl<L: CacheLock<CacheInner>> Default for ChunkCache<L> {
    fn default() -> Self {
        Self::new()
    }
}

/// A lock that holds the state of a [`ChunkCache`].
///
/// The tests run a cache over each implementation.
pub(crate) trait CacheLock<T> {
    /// The guard [`lock`](CacheLock::lock) returns, which gives access to the value until it
    /// drops.
    type Guard<'a>: DerefMut<Target = T>
    where
        Self: 'a;

    /// The error [`lock`](CacheLock::lock) returns, which a [`ChunkCache`] formats into its panic
    /// message.
    type Error<'a>: Debug
    where
        Self: 'a;

    /// Creates an unlocked lock that holds `value`.
    fn new(value: T) -> Self;

    /// Locks the value until the returned guard drops.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if the value cannot be locked: for `std::sync::Mutex` if a panic
    /// under a guard poisoned the lock, and for the single-threaded mutex if a guard is live.
    fn lock(&self) -> Result<Self::Guard<'_>, Self::Error<'_>>;
}

#[cfg(feature = "std")]
impl<T> CacheLock<T> for Mutex<T> {
    type Guard<'a>
        = MutexGuard<'a, T>
    where
        T: 'a;
    type Error<'a>
        = PoisonError<MutexGuard<'a, T>>
    where
        T: 'a;

    fn new(value: T) -> Self {
        Self::new(value)
    }

    fn lock(&self) -> Result<MutexGuard<'_, T>, PoisonError<MutexGuard<'_, T>>> {
        Self::lock(self)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::cell::Cell;
    use core::marker::PhantomData;

    use hdf5_pure_core::FormatError;
    use hdf5_pure_core::RelativeAddress;
    use hdf5_pure_metadata::__private::chunk_index::ChunkInfo;
    use hdf5_pure_metadata::__private::chunk_index::StoredChunkSize;
    use rstest::rstest;

    use super::*;
    use crate::nosync;

    struct CountingLock<T> {
        inner: nosync::Mutex<T>,
        locks: Cell<usize>,
    }

    impl<T> CountingLock<T> {
        fn lock_count(&self) -> usize {
            self.locks.get()
        }

        fn reset_lock_count(&self) {
            self.locks.set(0);
        }
    }

    impl<T> CacheLock<T> for CountingLock<T> {
        type Guard<'a>
            = <nosync::Mutex<T> as CacheLock<T>>::Guard<'a>
        where
            T: 'a;
        type Error<'a>
            = <nosync::Mutex<T> as CacheLock<T>>::Error<'a>
        where
            T: 'a;

        fn new(value: T) -> Self {
            Self {
                inner: nosync::Mutex::new(value),
                locks: Cell::new(0),
            }
        }

        fn lock(&self) -> Result<Self::Guard<'_>, Self::Error<'_>> {
            self.locks.set(self.locks.get() + 1);
            self.inner.lock()
        }
    }

    fn one_chunk_index() -> Result<ParsedChunkIndex, FormatError> {
        ParsedChunkIndex::new(
            vec![ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(80),
                filter_mask: 0,
                offsets: vec![0, 0],
                address: RelativeAddress::new(0x1000),
            }],
            &[10],
            &[10],
        )
    }

    fn two_chunk_index() -> Result<ParsedChunkIndex, FormatError> {
        ParsedChunkIndex::new(
            vec![
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(80),
                    filter_mask: 0,
                    offsets: vec![0, 0],
                    address: RelativeAddress::new(0x1000),
                },
                ChunkInfo {
                    chunk_size: StoredChunkSize::btree_v1(80),
                    filter_mask: 0,
                    offsets: vec![10, 0],
                    address: RelativeAddress::new(0x2000),
                },
            ],
            &[10],
            &[20],
        )
    }

    fn load_or_retain_index<L: CacheLock<CacheInner>>(
        cache: &ChunkCache<L>,
        load: impl FnOnce() -> Result<ParsedChunkIndex, FormatError>,
    ) -> Result<Arc<ParsedChunkIndex>, FormatError> {
        match cache.begin_region_read(false) {
            RegionReadStart::WarmIndex { index, .. } => Ok(index),
            RegionReadStart::ColdIndex { .. } => Ok(cache.store_parsed_index(load()?)),
        }
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn a_retained_index_serves_later_reads_without_a_load<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::new();

        let first = load_or_retain_index(&cache, one_chunk_index).unwrap();
        assert!(cache.stats().index_loaded());
        let second =
            load_or_retain_index(&cache, || panic!("a retained index is not loaded again"))
                .unwrap();

        assert!(Arc::ptr_eq(&first, &second));
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn a_failed_load_retains_no_index<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::new();

        let err =
            load_or_retain_index(&cache, || Err(FormatError::InvalidBTreeNodeType(7))).unwrap_err();

        assert_eq!(err, FormatError::InvalidBTreeNodeType(7));
        assert!(!cache.stats().index_loaded());
        load_or_retain_index(&cache, one_chunk_index).unwrap();
        assert!(cache.stats().index_loaded());
    }

    fn get_decompressed(
        cache: &ChunkCache<impl CacheLock<CacheInner>>,
        coord: &[u64],
    ) -> Option<Vec<u8>> {
        cache
            .get_decompressed(CachePass::LRU, coord, 0)
            .map(|bytes| bytes.as_slice().to_vec())
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn decompressed_cache_hit<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::new();
        cache.put_decompressed(cache.begin_pass(), &[0, 0], vec![1, 2, 3, 4]);
        let got = get_decompressed(&cache, &[0, 0]).unwrap();
        assert_eq!(got, vec![1, 2, 3, 4]);
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn lru_eviction_by_slots<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::with_capacity(1024 * 1024, 2); // max 2 slots

        cache.put_decompressed(cache.begin_pass(), &[0], vec![1; 10]);
        cache.put_decompressed(cache.begin_pass(), &[1], vec![2; 10]);
        assert_eq!(cache.stats().cached_chunks(), 2);

        // Access slot 0 to make it more recent
        get_decompressed(&cache, &[0]);

        // Insert slot 2 to evict slot 1 (LRU).
        cache.put_decompressed(cache.begin_pass(), &[2], vec![3; 10]);
        assert_eq!(cache.stats().cached_chunks(), 2);

        assert!(get_decompressed(&cache, &[0]).is_some());
        assert!(get_decompressed(&cache, &[1]).is_none()); // evicted
        assert!(get_decompressed(&cache, &[2]).is_some());
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn lru_eviction_by_bytes<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::with_capacity(50, 100); // 50 bytes max

        cache.put_decompressed(cache.begin_pass(), &[0], vec![0; 20]);
        cache.put_decompressed(cache.begin_pass(), &[1], vec![0; 20]);
        assert_eq!(cache.stats().cached_bytes(), 40);

        // This needs 20 bytes while only 10 are free, evicting LRU.
        cache.put_decompressed(cache.begin_pass(), &[2], vec![0; 20]);
        assert!(cache.stats().cached_bytes() <= 50);
        assert!(get_decompressed(&cache, &[0]).is_none()); // evicted (LRU)
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn put_decompressed_slice_only_copies_when_admitted<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        // Disabled cache: the slice is not copied or stored.
        let cache = ChunkCache::<L>::with_config(ChunkCacheConfig::disabled());
        cache.put_decompressed_slice(cache.begin_pass(), &[0], &[1, 2, 3]);
        assert_eq!(cache.stats().cached_chunks(), 0);

        // Enabled cache within budget: stored.
        let cache = ChunkCache::<L>::with_capacity(1024, 16);
        cache.put_decompressed_slice(cache.begin_pass(), &[0], &[1, 2, 3, 4]);
        assert_eq!(get_decompressed(&cache, &[0]).unwrap(), vec![1, 2, 3, 4]);

        // Over the per-chunk budget: not stored.
        let cache = ChunkCache::<L>::with_capacity(2, 16);
        cache.put_decompressed_slice(cache.begin_pass(), &[0], &[1, 2, 3, 4]);
        assert_eq!(cache.stats().cached_chunks(), 0);
    }

    /// Once a pass fills the cache, further offers from that pass are rejected
    /// without evicting what it stored. A later pass may replace those slots.
    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn a_pass_fills_the_cache_and_then_stops_evicting_itself<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_capacity(1024 * 1024, 2);

        // One pass over four chunks, as a read of a four-chunk dataset makes.
        let pass = cache.begin_pass();
        for c in 0..4u64 {
            cache.put_decompressed(pass, &[c], vec![c as u8; 10]);
        }

        // The two it reached first are the two it kept: chunks 2 and 3 were
        // rejected, and chunks 0 and 1 were not evicted to make room for them.
        assert_eq!(cache.stats().cached_chunks(), 2);
        assert!(get_decompressed(&cache, &[0]).is_some());
        assert!(get_decompressed(&cache, &[1]).is_some());
        assert!(get_decompressed(&cache, &[2]).is_none());
        assert!(get_decompressed(&cache, &[3]).is_none());

        // A second read is a second pass, and it may take both slots back.
        let next = cache.begin_pass();
        cache.put_decompressed(next, &[9], vec![9; 10]);
        cache.put_decompressed(next, &[8], vec![8; 10]);
        assert_eq!(cache.stats().cached_chunks(), 2);
        assert!(get_decompressed(&cache, &[9]).is_some());
        assert!(get_decompressed(&cache, &[8]).is_some());
    }

    /// One eviction is counted per chunk dropped, not per admission that had to
    /// drop something.
    ///
    /// Only the byte budget can force an admission to drop more than one chunk,
    /// and only when chunks differ in size, which a real dataset's do not, since
    /// every chunk decompresses to the same length. So this exercises the cache
    /// directly: two small chunks, then one that needs the room of both.
    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn evictions_count_chunks_dropped_not_admissions_that_dropped_them<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_capacity(250, 8);
        let first = cache.begin_pass();
        cache.put_decompressed(first, &[0], vec![0u8; 100]);
        cache.put_decompressed(first, &[1], vec![0u8; 100]);
        assert_eq!(cache.stats().cached_chunks(), 2);
        assert_eq!(cache.stats().evictions(), 0);

        // 200 held, 250 allowed: a 200-byte chunk needs both slots gone.
        let second = cache.begin_pass();
        cache.put_decompressed(second, &[2], vec![0u8; 200]);

        let stats = cache.stats();
        assert_eq!(stats.cached_chunks(), 1);
        assert_eq!(stats.evictions(), 2);
    }

    /// A pass keeps what it was served even if a windowed read is served the same
    /// chunk in between.
    ///
    /// [`CachePass::LRU`] is entitled to give up its own chunks, so it must not
    /// stamp its identity onto a slot a real pass owns, which would hand the
    /// chunk back to the very pass that is relying on keeping it. Two live passes
    /// are what it takes to see this, which no single read produces. The cache
    /// API hands them out directly, so this needs no threads.
    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn an_lru_hit_does_not_release_a_chunk_of_another_pass_to_it<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_capacity(1024 * 1024, 2);
        let reader = cache.begin_pass();
        cache.put_decompressed(reader, &[0], vec![0u8; 100]);
        cache.put_decompressed(reader, &[1], vec![0u8; 100]);

        // A row window, elsewhere, is served the chunk `reader` placed.
        assert!(cache.get_decompressed(CachePass::LRU, &[0], 100).is_some());

        // `reader` offers a third chunk. Both slots remain its own, so there
        // is nothing it may take, and the offer is rejected.
        cache.put_decompressed(reader, &[2], vec![0u8; 100]);

        assert_eq!(cache.stats().cached_chunks(), 2);
        assert!(get_decompressed(&cache, &[0]).is_some());
        assert!(get_decompressed(&cache, &[1]).is_some());
    }

    /// [`CachePass::LRU`] is a reserved pass value: it works only because a real pass is
    /// never numbered zero. A `begin_pass` that started counting at zero would
    /// silently turn the windowed reader's plain-LRU admission into fill-once and
    /// lose it the boundary chunk its successor window needs.
    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn a_pass_marked_lru_evicts_its_own_chunks<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_capacity(1024 * 1024, 2);

        for c in 0..4u64 {
            cache.put_decompressed(CachePass::LRU, &[c], vec![c as u8; 10]);
        }

        // The last two, where a fill-once pass would have kept the first two.
        assert_eq!(cache.stats().cached_chunks(), 2);
        assert!(get_decompressed(&cache, &[2]).is_some());
        assert!(get_decompressed(&cache, &[3]).is_some());
        assert!(get_decompressed(&cache, &[0]).is_none());

        // The property that keeps the reserved value distinct, asserted directly:
        // no real pass can collide with it.
        assert_ne!(cache.begin_pass(), CachePass::LRU);
    }

    /// A pass that gives up must not have taken anything with it. Reclaiming some
    /// slots and then finding the rest untouchable would leave the cache holding
    /// less and storing nothing, dropping a chunk when nothing replaces it.
    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn a_pass_that_cannot_make_room_evicts_nothing<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        // 100 bytes, plenty of slots: only the byte budget can bite.
        let cache = ChunkCache::<L>::with_capacity(100, 16);

        let first = cache.begin_pass();
        cache.put_decompressed(first, &[0], vec![0; 10]);

        let second = cache.begin_pass();
        cache.put_decompressed(second, &[1], vec![1; 80]);
        assert_eq!(cache.stats().cached_chunks(), 2);

        // 80 bytes more will not fit even with the 10-byte chunk from `first`
        // reclaimed, and the 80-byte one belongs to this pass, so the cache
        // rejects the chunk without evicting the reclaimable slot.
        cache.put_decompressed(second, &[2], vec![2; 80]);
        assert_eq!(cache.stats().cached_chunks(), 2);
        assert_eq!(cache.stats().cached_bytes(), 90);
        assert!(get_decompressed(&cache, &[0]).is_some());
    }

    /// Checks fill-once admission on `put_decompressed_slice`, where a full pass
    /// rejects the chunk without copying it.
    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn a_full_pass_does_not_copy_the_chunk_it_cannot_store<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_capacity(1024 * 1024, 1);
        let pass = cache.begin_pass();

        cache.put_decompressed_slice(pass, &[0], &[1; 10]);
        cache.put_decompressed_slice(pass, &[1], &[2; 10]);

        assert_eq!(cache.stats().cached_chunks(), 1);
        assert_eq!(cache.stats().cached_bytes(), 10);
        assert!(get_decompressed(&cache, &[0]).is_some());
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn oversized_chunk_not_cached<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::with_capacity(10, 16);
        cache.put_decompressed(cache.begin_pass(), &[0], vec![0; 100]); // too big
        assert_eq!(cache.stats().cached_chunks(), 0);
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn disabled_cache_retains_no_index_or_chunks<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_config(ChunkCacheConfig::disabled());
        let mut loads = 0;
        let mut load = || {
            loads += 1;
            one_chunk_index()
        };
        let first = load_or_retain_index(&cache, &mut load).unwrap();
        let second = load_or_retain_index(&cache, &mut load).unwrap();
        assert_eq!(loads, 2);
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(!cache.stats().index_loaded());

        cache.put_decompressed(cache.begin_pass(), &[0], vec![1, 2, 3]);
        assert_eq!(cache.stats().cached_chunks(), 0);
        assert_eq!(cache.stats().cached_bytes(), 0);
    }

    #[test]
    fn h5p_cache_constructor_maps_raw_data_chunk_settings() {
        let config = ChunkCacheConfig::from_h5p_cache(521, 2 * 1024 * 1024);
        assert_eq!(config.max_slots(), 521);
        assert_eq!(config.max_bytes(), 2 * 1024 * 1024);
        assert!(config.index_cache_enabled());
    }

    #[rstest]
    #[case::default(ChunkCacheConfig::new(), true)]
    #[case::disabled(ChunkCacheConfig::disabled(), false)]
    #[case::data_only(ChunkCacheConfig::new().with_index_cache(false), true)]
    #[case::index_only_zero_bytes(ChunkCacheConfig::new().with_max_bytes(0), true)]
    #[case::index_only_zero_slots(ChunkCacheConfig::new().with_max_slots(0), true)]
    #[case::zero_bytes_no_index(
        ChunkCacheConfig::new().with_max_bytes(0).with_index_cache(false),
        false
    )]
    #[case::zero_slots_no_index(
        ChunkCacheConfig::new().with_max_slots(0).with_index_cache(false),
        false
    )]
    fn chunk_cache_config_is_enabled_matches_data_and_index_settings(
        #[case] config: ChunkCacheConfig,
        #[case] expected: bool,
    ) {
        assert_eq!(config.is_enabled(), expected);
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn oversize_chunks_are_excluded_from_misses_and_hit_rate<L: CacheLock<CacheInner>>(
        #[case] _lock: PhantomData<L>,
    ) {
        let cache = ChunkCache::<L>::with_capacity(64, 4);
        let pass = cache.begin_pass();

        assert!(cache.get_decompressed(pass, &[0], 128).is_none());
        cache.put_decompressed(pass, &[0], vec![0; 128]);
        let stats = cache.stats();
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.misses(), 0);
        assert_eq!(stats.lookups(), 0);
        assert_eq!(stats.hit_rate(), None);
        assert_eq!(stats.oversize_chunks(), 1);

        assert!(cache.get_decompressed(pass, &[1], 32).is_none());
        cache.put_decompressed(pass, &[1], vec![1; 32]);
        assert!(cache.get_decompressed(pass, &[1], 32).is_some());
        assert!(cache.get_decompressed(pass, &[2], 128).is_none());
        cache.put_decompressed(pass, &[2], vec![2; 128]);

        let stats = cache.stats();
        assert_eq!(stats.hits(), 1);
        assert_eq!(stats.misses(), 1);
        assert_eq!(stats.lookups(), 2);
        assert_eq!(stats.hit_rate(), Some(0.5));
        assert_eq!(stats.oversize_chunks(), 2);
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn clear_resets_everything<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::new();
        let before = load_or_retain_index(&cache, one_chunk_index).unwrap();
        cache.put_decompressed(cache.begin_pass(), &[0], vec![1, 2, 3]);

        cache.clear();
        assert!(!cache.stats().index_loaded());
        assert_eq!(cache.stats().cached_chunks(), 0);
        assert_eq!(cache.stats().cached_bytes(), 0);
        let after = load_or_retain_index(&cache, one_chunk_index).unwrap();
        assert!(!Arc::ptr_eq(&before, &after));
    }

    #[rstest]
    #[cfg_attr(feature = "std", case::std_mutex(STD_MUTEX))]
    #[case::nosync_mutex(NOSYNC_MUTEX)]
    fn duplicate_insert_is_noop<L: CacheLock<CacheInner>>(#[case] _lock: PhantomData<L>) {
        let cache = ChunkCache::<L>::new();
        cache.put_decompressed(cache.begin_pass(), &[0], vec![1, 2, 3]);
        cache.put_decompressed(cache.begin_pass(), &[0], vec![1, 2, 3]); // duplicate
        assert_eq!(cache.stats().cached_chunks(), 1);
        assert_eq!(cache.stats().cached_bytes(), 3);
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_cache_over_the_std_mutex_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<ChunkCache<Mutex<CacheInner>>>();
    }

    #[test]
    fn the_cache_over_the_nosync_mutex_is_send_and_not_sync() {
        trait AmbiguousIfSync<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        struct IsSync;
        impl<T: ?Sized + Sync> AmbiguousIfSync<IsSync> for T {}
        fn assert_send<T: Send>() {}

        assert_send::<ChunkCache<nosync::Mutex<CacheInner>>>();
        // The call is ambiguous, and fails to compile, if the cache implements `Sync`.
        <ChunkCache<nosync::Mutex<CacheInner>> as AmbiguousIfSync<_>>::check();
    }

    #[test]
    fn config_predicates_and_disabled_operations_do_not_lock() {
        let disabled =
            ChunkCache::<CountingLock<CacheInner>>::with_config(ChunkCacheConfig::disabled());
        assert!(!disabled.index_cache_enabled());
        assert!(!disabled.data_cache_enabled());
        assert_eq!(disabled.max_bytes(), 0);
        assert_eq!(disabled.max_slots(), 0);
        assert!(!disabled.is_oversize(64));
        disabled.put_decompressed(CachePass::LRU, &[0], vec![1, 2, 3, 4]);
        disabled.put_decompressed_slice(CachePass::LRU, &[0], &[1, 2, 3, 4]);
        assert!(disabled.cached_coords_if_nonempty().is_none());
        assert!(matches!(
            disabled.begin_whole_read(64, true, true),
            WholeReadStart::ColdIndex {
                has_cached_chunks: false,
                ..
            }
        ));
        assert!(matches!(
            disabled.begin_region_read(true),
            RegionReadStart::ColdIndex {
                pass: Some(CachePass::LRU),
                has_cached_chunks: false,
            }
        ));
        disabled.record_uncached_stats(0, 0);
        assert_eq!(disabled.inner.lock_count(), 0);

        disabled.record_uncached_stats(3, 0);
        assert_eq!(disabled.inner.lock_count(), 1);
        assert_eq!(disabled.stats().misses(), 3);

        let sized = ChunkCache::<CountingLock<CacheInner>>::with_capacity(64, 4);
        assert!(sized.is_oversize(128));
        assert!(sized.get_decompressed(CachePass::LRU, &[0], 128).is_none());
        assert_eq!(sized.inner.lock_count(), 0);
    }

    #[test]
    fn warm_whole_read_hits_in_one_lock_for_single_and_multi_chunk_indexes() {
        let single_cache = ChunkCache::<CountingLock<CacheInner>>::new();
        single_cache.store_parsed_index(one_chunk_index().unwrap());
        single_cache.put_decompressed(single_cache.begin_pass(), &[0], vec![7; 80]);
        single_cache.reset_stats();
        single_cache.inner.reset_lock_count();

        let start = single_cache.begin_whole_read(80, true, true);
        assert_eq!(single_cache.inner.lock_count(), 1);
        let WholeReadStart::Hit { chunks, .. } = start else {
            panic!("expected warm single-chunk hit");
        };
        assert!(matches!(chunks, CachedChunks::Single(_)));
        assert_eq!(chunks.as_slice().len(), 1);
        assert_eq!(chunks.as_slice()[0].as_slice(), &[7; 80]);
        assert_eq!(single_cache.stats().hits(), 1);
        assert_eq!(single_cache.stats().misses(), 0);

        let multi_cache = ChunkCache::<CountingLock<CacheInner>>::new();
        multi_cache.store_parsed_index(two_chunk_index().unwrap());
        let pass = multi_cache.begin_pass();
        multi_cache.put_decompressed(pass, &[0], vec![1; 80]);
        multi_cache.put_decompressed_slice(pass, &[10], &[2; 80]);
        multi_cache.reset_stats();
        multi_cache.inner.reset_lock_count();

        let start = multi_cache.begin_whole_read(80, true, true);
        assert_eq!(multi_cache.inner.lock_count(), 1);
        let WholeReadStart::Hit { chunks, .. } = start else {
            panic!("expected warm multi-chunk hit");
        };
        assert!(matches!(chunks, CachedChunks::Many(_)));
        assert_eq!(chunks.as_slice().len(), 2);
        assert_eq!(chunks.as_slice()[0].as_slice(), &[1; 80]);
        assert_eq!(chunks.as_slice()[1].as_slice(), &[2; 80]);
        assert_eq!(multi_cache.stats().hits(), 2);
        assert_eq!(multi_cache.stats().misses(), 0);
    }

    #[test]
    fn partial_batch_lookup_leaves_stats_and_lru_order_unchanged() {
        let cache = ChunkCache::<CountingLock<CacheInner>>::with_capacity(1024, 2);
        cache.store_parsed_index(two_chunk_index().unwrap());
        cache.put_decompressed(CachePass::LRU, &[10], vec![10; 80]);
        cache.put_decompressed(CachePass::LRU, &[20], vec![20; 80]);
        cache.reset_stats();
        cache.inner.reset_lock_count();

        let start = cache.begin_whole_read(80, true, true);
        assert_eq!(cache.inner.lock_count(), 1);
        let WholeReadStart::WarmIndex {
            cached_coords: Some(coords),
            ..
        } = start
        else {
            panic!("expected WarmIndex with cached_coords on partial hit");
        };
        assert_eq!(coords.len(), 2);
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);

        cache.inner.reset_lock_count();
        let wanted: [&[u64]; 2] = [&[0], &[10]];
        let lookup = cache.take_all_or_cached_coords(CachePass::LRU, 80, || wanted.into_iter());
        assert_eq!(cache.inner.lock_count(), 1);
        let BatchLookup::Miss {
            cached_coords: Some(coords),
        } = lookup
        else {
            panic!("expected BatchLookup::Miss with cached_coords");
        };
        assert_eq!(coords.len(), 2);
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);

        cache.put_decompressed(CachePass::LRU, &[0], vec![0; 80]);
        assert!(get_decompressed(&cache, &[10]).is_none());
        assert!(get_decompressed(&cache, &[20]).is_some());
        assert!(get_decompressed(&cache, &[0]).is_some());
    }

    #[test]
    fn begin_whole_read_skips_batch_hit_when_can_batch_is_false() {
        let cache = ChunkCache::<CountingLock<CacheInner>>::new();
        cache.store_parsed_index(one_chunk_index().unwrap());
        cache.put_decompressed(cache.begin_pass(), &[0], vec![5; 80]);
        cache.reset_stats();
        cache.inner.reset_lock_count();

        let start = cache.begin_whole_read(80, false, false);
        assert_eq!(cache.inner.lock_count(), 1);
        assert!(matches!(
            start,
            WholeReadStart::WarmIndex {
                cached_coords: None,
                ..
            }
        ));
        assert_eq!(cache.stats().hits(), 0);
        assert_eq!(cache.stats().misses(), 0);
    }

    #[test]
    fn take_whole_read_hit_returns_chunks_and_advances_pass_and_hits() {
        let single_cache = ChunkCache::<CountingLock<CacheInner>>::new();
        let single_index = single_cache.store_parsed_index(one_chunk_index().unwrap());
        let first_pass = single_cache.begin_pass();
        single_cache.put_decompressed(first_pass, &[0], vec![7; 80]);
        single_cache.reset_stats();
        single_cache.inner.reset_lock_count();

        let (index, chunks) = single_cache.take_whole_read_hit(80).unwrap();
        assert_eq!(single_cache.inner.lock_count(), 1);
        assert!(Arc::ptr_eq(&index, &single_index));
        assert!(matches!(chunks, CachedChunks::Single(_)));
        assert_eq!(chunks.as_slice().len(), 1);
        assert_eq!(chunks.as_slice()[0].as_slice(), &[7; 80]);
        assert_eq!(single_cache.stats().hits(), 1);
        assert_eq!(single_cache.stats().misses(), 0);
        assert_eq!(single_cache.begin_pass(), CachePass(first_pass.0 + 2));

        let multi_cache = ChunkCache::<CountingLock<CacheInner>>::new();
        let multi_index = multi_cache.store_parsed_index(two_chunk_index().unwrap());
        let pass = multi_cache.begin_pass();
        multi_cache.put_decompressed(pass, &[0], vec![1; 80]);
        multi_cache.put_decompressed_slice(pass, &[10], &[2; 80]);
        multi_cache.reset_stats();
        multi_cache.inner.reset_lock_count();

        let (index, chunks) = multi_cache.take_whole_read_hit(80).unwrap();
        assert_eq!(multi_cache.inner.lock_count(), 1);
        assert!(Arc::ptr_eq(&index, &multi_index));
        assert!(matches!(chunks, CachedChunks::Many(_)));
        assert_eq!(chunks.as_slice().len(), 2);
        assert_eq!(chunks.as_slice()[0].as_slice(), &[1; 80]);
        assert_eq!(chunks.as_slice()[1].as_slice(), &[2; 80]);
        assert_eq!(multi_cache.stats().hits(), 2);
        assert_eq!(multi_cache.stats().misses(), 0);
        assert_eq!(multi_cache.begin_pass(), CachePass(pass.0 + 2));
    }

    #[test]
    fn take_whole_read_hit_leaves_state_unchanged_when_disabled_or_incomplete() {
        for config in [
            ChunkCacheConfig::disabled(),
            ChunkCacheConfig::new().with_index_cache(false),
            ChunkCacheConfig::new().with_max_bytes(0),
            ChunkCacheConfig::new().with_max_slots(0),
            ChunkCacheConfig::new().with_max_bytes(40),
        ] {
            let cache = ChunkCache::<CountingLock<CacheInner>>::with_config(config);
            assert!(cache.take_whole_read_hit(80).is_none());
            assert_eq!(cache.inner.lock_count(), 0);
            assert_eq!(cache.stats().hits(), 0);
            assert_eq!(cache.stats().misses(), 0);
        }

        let cold_index = ChunkCache::<CountingLock<CacheInner>>::new();
        cold_index.put_decompressed(CachePass::LRU, &[0], vec![1; 80]);
        cold_index.reset_stats();
        assert!(cold_index.take_whole_read_hit(80).is_none());
        assert_eq!(cold_index.stats().hits(), 0);
        assert_eq!(cold_index.stats().misses(), 0);
        assert_eq!(cold_index.begin_pass(), CachePass(1));

        let empty_index = ChunkCache::<CountingLock<CacheInner>>::new();
        empty_index.store_parsed_index(ParsedChunkIndex::new(Vec::new(), &[10], &[10]).unwrap());
        empty_index.put_decompressed(CachePass::LRU, &[0], vec![1; 80]);
        empty_index.reset_stats();
        assert!(empty_index.take_whole_read_hit(80).is_none());
        assert_eq!(empty_index.stats().hits(), 0);
        assert_eq!(empty_index.stats().misses(), 0);
        assert_eq!(empty_index.begin_pass(), CachePass(1));

        let partial = ChunkCache::<CountingLock<CacheInner>>::with_capacity(1024, 2);
        partial.store_parsed_index(two_chunk_index().unwrap());
        partial.put_decompressed(CachePass::LRU, &[10], vec![10; 80]);
        partial.put_decompressed(CachePass::LRU, &[20], vec![20; 80]);
        partial.reset_stats();
        assert!(partial.take_whole_read_hit(80).is_none());
        assert_eq!(partial.stats().hits(), 0);
        assert_eq!(partial.stats().misses(), 0);
        assert_eq!(partial.begin_pass(), CachePass(1));

        partial.put_decompressed(CachePass::LRU, &[0], vec![0; 80]);
        assert!(get_decompressed(&partial, &[10]).is_none());
        assert!(get_decompressed(&partial, &[20]).is_some());
        assert!(get_decompressed(&partial, &[0]).is_some());
    }

    #[cfg(feature = "std")]
    const STD_MUTEX: PhantomData<Mutex<CacheInner>> = PhantomData;
    const NOSYNC_MUTEX: PhantomData<nosync::Mutex<CacheInner>> = PhantomData;
}
