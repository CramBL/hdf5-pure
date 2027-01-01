//! Page-based write buffering over a [`StorageBackend`].

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use hdf5_pure_core::__private::{self as core_private, ByteLength};
use hdf5_pure_core::FormatError;

use super::storage::{self, StorageBackend, StorageError};

/// Policy for buffering writes before issuing them to a [`StorageBackend`].
///
/// [`BufferedWrites::sync_data`] and [`BufferedWrites::sync_all`] flush pending writes before
/// synchronizing, preserving durability against power loss. Callers choose a mode to trade which
/// intermediate states another reader can observe and, for [`Session`](Self::Session), the order
/// in which writes reach the store.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteBuffering {
    /// Issues every write to the backing store immediately in call order.
    ///
    /// Lock-free SWMR sessions use this mode because concurrent readers depend on the exact order
    /// in which writes become visible.
    Unbuffered,
    /// Buffers dirty bytes until the next ordering barrier or until `max_bytes` accumulate.
    ///
    /// Every commit and in-place append ends with an ordering barrier, so buffered writes reach
    /// the store before the operation returns. Ordering barriers keep new content ahead of the
    /// publish points that reference it, hiding intermediate states between two barriers of one
    /// operation.
    ///
    /// Structures requiring atomic checksum updates are emitted in a single write by the edit
    /// engine, independently of the page size.
    Operation { page_size: u64, max_bytes: usize },
    /// Retains dirty bytes across general ordering barriers.
    ///
    /// Pending runs drain when the byte budget is exceeded, when [`BufferedWrites::flush`] or a
    /// synchronization method runs, or when the buffer is dropped. Callers using this mode defer
    /// durability until session close and track session-lifetime recovery at a higher layer,
    /// because dirty bytes can remain buffered after an operation returns.
    Session { page_size: u64, max_bytes: usize },
}

impl WriteBuffering {
    /// Returns the merge page size and byte budget, or `None` when buffering is disabled.
    const fn budget(self) -> Option<(u64, usize)> {
        match self {
            Self::Unbuffered => None,
            Self::Operation {
                page_size,
                max_bytes,
            }
            | Self::Session {
                page_size,
                max_bytes,
            } => Some((page_size, max_bytes)),
        }
    }
}

/// An open byte store and its pending writes.
///
/// Pending writes are stored as disjoint byte runs and merged when they touch or overlap.
/// Flushing joins runs within each dirty page, reading clean bytes between them before issuing
/// the combined write.
///
/// Exceeding the byte budget drains every pending run. Operation buffering also drains at
/// general ordering barriers. Session buffering retains bytes at those barriers, while append
/// publication and explicit synchronization drain both modes.
#[derive(Debug)]
pub struct BufferedWrites<S: StorageBackend> {
    store: S,
    mode: WriteBuffering,
    pending: PendingWrites,
    /// The store's real length, moved by every write this issues and by
    /// [`set_len`](Self::set_len), and by nothing else.
    ///
    /// A flush reads the clean bytes between two runs sharing a page, and that
    /// read must not fall past the end of the actual store. That length trails the
    /// image's logical end-of-file whenever an append is still pending.
    stored_len: u64,
}

impl<S: StorageBackend> BufferedWrites<S> {
    /// Wraps `store`, whose current length is `stored_len`, starting in
    /// [`WriteBuffering::Unbuffered`].
    pub fn new(store: S, stored_len: u64) -> Self {
        Self {
            store,
            mode: WriteBuffering::Unbuffered,
            pending: PendingWrites::new(),
            stored_len,
        }
    }

    /// Reads the complete store at the length reported by the backing store.
    ///
    /// Pending writes remain buffered.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if reading the length or bytes fails, or
    /// [`StorageError::Format`] if the length exceeds [`usize::MAX`] or allocating the buffer
    /// fails.
    pub fn disk_bytes(&self) -> Result<Vec<u8>, StorageError<S::Error>> {
        let length = self.store.len().map_err(StorageError::Backend)?;
        let mut bytes = core_private::zeroed_bytes(ByteLength::new(length).to_usize()?)?;
        storage::read_bounded(&self.store, length, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Returns a shared reference to the backing store.
    pub fn store(&self) -> &S {
        &self.store
    }

    /// Returns the store's recorded physical length after all issued writes and resizes.
    pub fn stored_len(&self) -> u64 {
        self.stored_len
    }

    /// Reads bytes directly from the backing store within [`stored_len`](Self::stored_len).
    ///
    /// Pending writes remain buffered and are not overlaid.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::OffsetOverflow`] if `offset + buf.len()` overflows `u64`,
    /// [`FormatError::UnexpectedSourceEof`] if the range exceeds [`stored_len`](Self::stored_len),
    /// or [`FormatError::Source`] if reading from the store fails.
    pub fn read_stored_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
        storage::read_bounded(&self.store, self.stored_len, offset, buf)
            .map_err(StorageError::into_format_error)
    }

    /// Returns the total byte length of all pending writes.
    pub fn pending_bytes(&self) -> usize {
        self.pending.pending_bytes()
    }

    /// Returns the length in bytes of the pending run starting at `offset`.
    ///
    /// Returns `None` if `offset` is not the start of a pending run.
    pub fn run_len(&self, offset: u64) -> Option<usize> {
        self.pending.run_len(offset)
    }

    /// Switches to `mode`, flushing pending writes first.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if flushing pending writes fails, or [`StorageError::Format`]
    /// if reserving buffer capacity or reading or representing a clean gap between pending writes
    /// fails.
    pub fn set_mode(&mut self, mode: WriteBuffering) -> Result<(), StorageError<S::Error>> {
        self.flush()?;
        self.mode = mode;
        Ok(())
    }

    /// Queues or issues a write of `bytes` at `offset` according to the active buffering mode.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if issuing writes fails, or [`StorageError::Format`] if
    /// `offset + bytes.len()` overflows `u64`, a merged run exceeds [`usize::MAX`], reserving
    /// buffer capacity fails, or reading or representing a clean gap between pending writes fails.
    pub fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StorageError<S::Error>> {
        // Above the mode check: an empty write is a no-op under every mode,
        // so returning early avoids a redundant seek and write.
        if bytes.is_empty() {
            return Ok(());
        }
        let Some((_, max_bytes)) = self.mode.budget() else {
            return self.issue(offset, bytes);
        };
        // A write at least as large as `max_bytes` bypasses this buffer. Flush
        // pending writes first, then issue the new write directly. This avoids
        // copying the new payload into the buffer.
        //
        // The threshold is the **budget**, not the page. `H5PB_write` bypasses at
        // `size >= page_size`, and the difference is what the two are for: the C
        // page buffer is a cache, and its rule keeps data that will not be re-read
        // from evicting data that will. This is a coalescer, and a write between
        // one page and the budget is precisely the kind that still merges with its
        // neighbours. Bypassing it would forfeit the merge that reduces write
        // count. A chunked dataset with 8 KiB chunks would go from adjacent
        // chunks joined into one issue to one issue per chunk.
        //
        // Bypassing at the page size would avoid no cache pollution, because
        // this engine's writes are far smaller than a page. Measured on a
        // page-buffered session, incoming sizes: 32 chunk appends into eight
        // datasets are 184 writes with a median of 60 bytes and a maximum of
        // 256, none of them a page. One 4 MiB append is 32,912 writes with a
        // median of 256 bytes, of which 34 (0.1% of the writes and 0.5% of the
        // bytes) reach 4 KiB. What looks like one long run at the dataset level
        // arrives here as tens of thousands of small writes, and merging them
        // into that run is this type's whole job (issue #357).
        if bytes.len() >= max_bytes {
            self.flush()?;
            return self.issue(offset, bytes);
        }
        self.pending.insert(offset, bytes)?;
        if self.pending.pending_bytes() > max_bytes {
            self.flush()?;
        }
        Ok(())
    }

    /// Selects direct emission for a nonempty request at least as large as the byte budget.
    ///
    /// Drains pending writes once before returning `true`. Returns `false` for empty, unbuffered,
    /// or smaller-than-budget requests, which [`write_zero_chunk`](Self::write_zero_chunk) passes
    /// to [`write_at`](Self::write_at).
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if issuing pending writes fails, or [`StorageError::Format`]
    /// if reserving buffer capacity or reading or representing a clean gap between pending writes
    /// fails.
    pub(super) fn begin_zero_range(&mut self, length: u64) -> Result<bool, StorageError<S::Error>> {
        let bypass = length != 0
            && self
                .mode
                .budget()
                .is_some_and(|(_, budget)| length >= budget as u64);
        if bypass {
            self.flush()?;
        }
        Ok(bypass)
    }

    /// Issues a batch directly when `bypass` is true, otherwise applies the write-buffer policy.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if writing fails, or [`StorageError::Format`] if reserving
    /// buffer capacity or reading or representing a clean gap between pending writes fails.
    pub(super) fn write_zero_chunk(
        &mut self,
        offset: u64,
        bytes: &[u8],
        bypass: bool,
    ) -> Result<(), StorageError<S::Error>> {
        if bypass {
            self.issue(offset, bytes)
        } else {
            self.write_at(offset, bytes)
        }
    }

    pub(super) fn covers(&self, offset: u64, end: u64) -> bool {
        self.pending.covers(offset, end)
    }

    /// Overlays pending writes onto `buf`, which holds bytes read starting at `offset`.
    ///
    /// An image whose reads go to the backing store calls this so reads observe buffered writes.
    pub fn overlay(&self, offset: u64, buf: &mut [u8]) {
        self.pending.overlay(offset, buf);
    }

    /// Drains operation buffering while retaining session buffering.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if issuing gathered writes fails, or [`StorageError::Format`]
    /// if reserving buffer capacity or reading or representing a clean gap between pending ranges
    /// fails.
    pub fn ordering_barrier(&mut self) -> Result<(), StorageError<S::Error>> {
        match self.mode {
            WriteBuffering::Unbuffered | WriteBuffering::Session { .. } => Ok(()),
            WriteBuffering::Operation { .. } => self.flush(),
        }
    }

    /// Issues every pending run, joining those that share a page into one write.
    ///
    /// Removes each run from the pending map only after its write succeeds. If a clean-gap read
    /// or write fails, restores the unissued run so a later flush can retry or report the
    /// unwritten bytes.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if issuing writes fails, or [`StorageError::Format`] if
    /// reserving buffer capacity or reading or representing a clean gap between pending ranges
    /// fails.
    pub fn flush(&mut self) -> Result<(), StorageError<S::Error>> {
        // A flush is where the page size is spent. An unbuffered image never
        // reaches here with runs, and a mode change flushes under the old size.
        let page_size = self.mode.budget().map_or(1, |(p, _)| p).max(1);
        while let Some((start, mut bytes)) = self.pending.pop_first() {
            // Join every following run sharing a page with this one's last byte,
            // reading back the clean bytes between them so the join is one write
            // with accurate neighbor bytes.
            while let Some(next) = self.pending.next_page_offset(
                start + bytes.len() as u64,
                page_size,
                self.stored_len,
            ) {
                let gap_at = start + bytes.len() as u64;
                let filled = bytes.len();
                if gap_at < next {
                    // The one length here not bounded by a buffer already in
                    // memory: it is the hole between two runs sharing a page, so
                    // it is bounded by the page size, which is the file's to
                    // choose. Checked explicitly for that reason.
                    let resized = match ByteLength::new(next - start).to_usize() {
                        Ok(resized) => resized,
                        Err(e) => {
                            self.pending.restore(start, bytes);
                            return Err(StorageError::Format(e));
                        }
                    };
                    if let Err(e) = core_private::resize_vec(&mut bytes, resized, 0) {
                        self.pending.restore(start, bytes);
                        return Err(StorageError::Format(e));
                    }
                    if let Err(e) = storage::read_bounded(
                        &self.store,
                        self.stored_len,
                        gap_at,
                        &mut bytes[filled..],
                    ) {
                        // Give back the run as it stood before the gap read, so it
                        // still ends short of `next` and the runs stay disjoint.
                        bytes.truncate(filled);
                        self.pending.restore(start, bytes);
                        return Err(StorageError::Format(e.into_format_error()));
                    }
                }
                if let Err(e) = self.pending.append_first(&mut bytes) {
                    bytes.truncate(filled);
                    self.pending.restore(start, bytes);
                    return Err(StorageError::Format(e));
                }
            }
            if let Err(e) = self.issue(start, &bytes) {
                self.pending.restore(start, bytes);
                return Err(e);
            }
        }
        Ok(())
    }

    /// Removes every queued write without changing the store or its recorded length.
    pub fn discard_pending_writes(&mut self) {
        self.pending.clear();
    }

    /// Discards queued writes without issuing them under [`WriteBuffering::Operation`].
    pub fn discard_operation_writes(&mut self) {
        if matches!(self.mode, WriteBuffering::Operation { .. }) {
            self.pending.clear();
        }
    }

    /// Writes `bytes` at `offset` directly to the backing store and updates `stored_len`.
    fn issue(&mut self, offset: u64, bytes: &[u8]) -> Result<(), StorageError<S::Error>> {
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: bytes.len() as u64,
            })?;
        self.store
            .write_all_at(offset, bytes)
            .map_err(StorageError::Backend)?;
        self.stored_len = self.stored_len.max(end);
        Ok(())
    }

    /// Resizes the store to `len`, discards pending writes beyond the new length, and flushes
    /// remaining writes.
    ///
    /// The operations run in order:
    ///
    /// 1. [`StorageBackend::set_len`] resizes the store. A resize failure leaves pending writes
    ///    unchanged.
    /// 2. Pending bytes beyond `len` are discarded, trimming any crossing run.
    /// 3. [`flush`](Self::flush) writes surviving runs within range. A flush failure leaves
    ///    unwritten in-range bytes queued.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if resizing fails. Propagates errors from flushing queued
    /// writes.
    pub fn set_len(&mut self, len: u64) -> Result<(), StorageError<S::Error>> {
        self.store.set_len(len).map_err(StorageError::Backend)?;
        self.pending.discard_from(len);
        self.stored_len = len;
        self.flush()?;
        Ok(())
    }

    /// Flushes pending writes and synchronizes store data to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if flushing or synchronizing fails, or
    /// [`StorageError::Format`] if reserving buffer capacity or reading or representing a clean gap
    /// between pending writes fails.
    pub fn sync_data(&mut self) -> Result<(), StorageError<S::Error>> {
        self.flush()?;
        self.store.sync_data().map_err(StorageError::Backend)
    }

    /// Flushes pending writes and synchronizes store data and metadata to durable storage.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Backend`] if flushing or synchronizing fails, or
    /// [`StorageError::Format`] if reserving buffer capacity or reading or representing a clean gap
    /// between pending writes fails.
    pub fn sync_all(&mut self) -> Result<(), StorageError<S::Error>> {
        self.flush()?;
        self.store.sync_all().map_err(StorageError::Backend)
    }
}

impl<S: StorageBackend> Drop for BufferedWrites<S> {
    /// Attempts to issue any remaining queued writes.
    ///
    /// The editor discards queued writes after uncertain allocation publication, excluding them
    /// from this flush.
    fn drop(&mut self) {
        self.flush().ok();
    }
}

/// Disjoint, nonempty pending byte runs queued for [`BufferedWrites`].
///
/// Adjacent and overlapping inserts merge into one run, keeping every stored run separated by at
/// least one byte. `pending_bytes` equals the total byte length of all runs in `runs`.
#[derive(Debug)]
struct PendingWrites {
    runs: BTreeMap<u64, Vec<u8>>,
    pending_bytes: usize,
}

impl PendingWrites {
    fn new() -> Self {
        Self {
            runs: BTreeMap::new(),
            pending_bytes: 0,
        }
    }

    fn insert(&mut self, offset: u64, bytes: &[u8]) -> Result<(), FormatError> {
        let mut lo = offset;
        let mut hi = offset
            .checked_add(bytes.len() as u64)
            .ok_or(FormatError::OffsetOverflow {
                offset,
                length: bytes.len() as u64,
            })?;
        if let Some((&k, run)) = self.runs.range_mut(..=offset).next_back()
            && k + run.len() as u64 >= hi
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "k <= offset and k + run.len() >= offset + bytes.len(), so this \
                          indexes into a resident buffer whose length fits in usize"
            )]
            let at = (offset - k) as usize;
            run[at..at + bytes.len()].copy_from_slice(bytes);
            return Ok(());
        }
        if self.runs.range(offset..=hi).next().is_none()
            && let Some((&k, run)) = self.runs.range_mut(..offset).next_back()
            && k + run.len() as u64 == offset
        {
            core_private::extend_vec_from_slice(run, bytes)?;
            self.pending_bytes += bytes.len();
            debug_assert!(self.invariants_hold(), "insert: extension path");
            return Ok(());
        }
        if let Some((&k, v)) = self.runs.range(..lo).next_back() {
            let end = k + v.len() as u64;
            if end >= lo {
                lo = k;
                hi = hi.max(end);
            }
        }
        let mut absorbed: Vec<u64> = Vec::new();
        for (&k, v) in self.runs.range(lo..) {
            if k > hi {
                break;
            }
            hi = hi.max(k + v.len() as u64);
            core_private::push_vec(&mut absorbed, k)?;
        }
        debug_assert!(
            lo <= offset && hi >= offset + bytes.len() as u64,
            "the merged span must contain the write that caused it"
        );
        let span = ByteLength::new(hi - lo).to_usize()?;
        let mut merged = core_private::zeroed_bytes(span)?;
        for k in absorbed {
            if let Some(old) = self.runs.remove(&k) {
                self.pending_bytes -= old.len();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "every absorbed run starts within [lo, hi), which `merged` spans, \
                              so this indexes `merged`"
                )]
                let at = (k - lo) as usize;
                merged[at..at + old.len()].copy_from_slice(&old);
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "lo <= offset, asserted above, and `merged` spans [lo, hi) which \
                      contains the write"
        )]
        let at = (offset - lo) as usize;
        merged[at..at + bytes.len()].copy_from_slice(bytes);
        self.pending_bytes += merged.len();
        self.runs.insert(lo, merged);
        debug_assert!(self.invariants_hold(), "insert: general merge");
        Ok(())
    }

    fn pop_first(&mut self) -> Option<(u64, Vec<u8>)> {
        let (start, bytes) = self.runs.pop_first()?;
        self.pending_bytes -= bytes.len();
        Some((start, bytes))
    }

    fn append_first(&mut self, bytes: &mut Vec<u8>) -> Result<(), FormatError> {
        let Some((_, tail)) = self.runs.first_key_value() else {
            return Ok(());
        };
        core_private::reserve_vec(bytes, tail.len())?;
        if let Some((_, tail)) = self.runs.pop_first() {
            self.pending_bytes -= tail.len();
            bytes.extend_from_slice(&tail);
        }
        Ok(())
    }

    fn restore(&mut self, start: u64, bytes: Vec<u8>) {
        self.pending_bytes += bytes.len();
        self.runs.insert(start, bytes);
    }

    fn discard_from(&mut self, len: u64) {
        let doomed = self.runs.split_off(&len);
        for v in doomed.into_values() {
            self.pending_bytes -= v.len();
        }
        if let Some((&k, v)) = self.runs.range_mut(..len).next_back() {
            let keep = ByteLength::new(len - k).to_usize().unwrap_or(usize::MAX);
            if keep < v.len() {
                self.pending_bytes -= v.len() - keep;
                v.truncate(keep);
            }
        }
        debug_assert!(self.invariants_hold(), "discard_from");
    }

    fn clear(&mut self) {
        self.runs.clear();
        self.pending_bytes = 0;
    }

    fn pending_bytes(&self) -> usize {
        self.pending_bytes
    }

    fn run_len(&self, offset: u64) -> Option<usize> {
        self.runs.get(&offset).map(Vec::len)
    }

    fn next_page_offset(&self, run_end: u64, page_size: u64, stored_len: u64) -> Option<u64> {
        let (&next, _) = self.runs.first_key_value()?;
        (next <= stored_len && same_page(run_end - 1, next, page_size)).then_some(next)
    }

    fn covers(&self, offset: u64, end: u64) -> bool {
        let mut at = offset;
        for (&k, v) in self.runs.range(self.walk_from(offset)..) {
            if at >= end {
                return true;
            }
            if k > at {
                return false;
            }
            at = at.max(k + v.len() as u64);
        }
        at >= end
    }

    fn overlay(&self, offset: u64, buf: &mut [u8]) {
        if self.runs.is_empty() || buf.is_empty() {
            return;
        }
        let end = offset.saturating_add(buf.len() as u64);
        for (&k, v) in self.runs.range(self.walk_from(offset)..) {
            if k >= end {
                break;
            }
            let run_end = k + v.len() as u64;
            if run_end <= offset {
                continue;
            }
            let from = k.max(offset);
            let to = run_end.min(end);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "from and to are clamped to both the read window and the run, so \
                          each delta is at most buf.len() or v.len() — lengths of buffers \
                          already in memory"
            )]
            let (buf_from, buf_to, run_from, run_to) = (
                (from - offset) as usize,
                (to - offset) as usize,
                (from - k) as usize,
                (to - k) as usize,
            );
            buf[buf_from..buf_to].copy_from_slice(&v[run_from..run_to]);
        }
    }

    fn invariants_hold(&self) -> bool {
        let mut total = 0usize;
        let mut prev_end: Option<u64> = None;
        for (&k, v) in &self.runs {
            if v.is_empty() {
                return false;
            }
            if prev_end.is_some_and(|end| k <= end) {
                return false;
            }
            total += v.len();
            prev_end = Some(k + v.len() as u64);
        }
        total == self.pending_bytes
    }

    fn walk_from(&self, offset: u64) -> u64 {
        self.runs
            .range(..=offset)
            .next_back()
            .map_or(offset, |(&k, _)| k)
    }
}

/// Whether two file offsets fall in the same `page_size`-aligned page.
const fn same_page(a: u64, b: u64, page_size: u64) -> bool {
    a / page_size == b / page_size
}
