use std::collections::BTreeMap;
use std::fs;
use std::io::{Seek, SeekFrom, Write};

#[cfg(test)]
use test_util::disk_log;

use crate::convert::Narrow;
use crate::error::Error;

use super::persisted;

/// How long a write may sit in memory before it must reach the operating system.
///
/// An `fsync` always flushes first, so nothing here weakens durability against
/// *power* loss. What each mode trades is which intermediate states another
/// process can observe, and — for [`Session`](Self::Session) alone — the order
/// they become observable in, which is what decides whether a failed write
/// leaves the previous file or a broken one. Each variant states its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteBuffering {
    /// Every write reaches the operating system as it is made, in the order the
    /// engine issued it.
    ///
    /// This is what a lock-free session takes. A SWMR writer's ordered phases are
    /// read *concurrently*, so the order in which its writes become visible is
    /// part of the format's contract with the reader, not an implementation
    /// detail free to be coalesced away.
    Unbuffered,
    /// Dirty bytes live until the next ordering barrier, or until `max_bytes` of
    /// them accumulate, whichever comes first. Every commit and every in-place
    /// append ends with a barrier, so this also means: until the operation that
    /// wrote them finishes.
    ///
    /// This is the default for a locked session, and it leaves the ordering the
    /// engine already had: the barriers still separate content from the publish
    /// points that reach it, so a failed write leaves what it left before this
    /// gathering existed. What it stops making visible are the intermediate states
    /// *between* two barriers of one operation — which no reader outside SWMR has
    /// a contract to see, and a read-write session is normally alone with the file
    /// anyway.
    ///
    /// "Normally" because the exclusive lock is not guaranteed: `FileLocking::Disabled`,
    /// `HDF5_USE_FILE_LOCKING=FALSE`, and `BestEffort` on a filesystem that cannot
    /// lock all reach this mode without one. That costs nothing here — hiding
    /// *more* intermediate states cannot break a reader that was never promised
    /// them — but it is why the argument above rests on the contract rather than
    /// on the lock.
    ///
    /// It is not what makes a publish point atomic, and was never able to be. A
    /// value and the checksum covering it, written separately, would join here
    /// only when both landed in one page; a structure wider than that published
    /// the new value under the old checksum whichever mode was in force. That was
    /// issue #307, and the fix was to write such a structure once from the engine
    /// rather than to widen what this merges — so the guarantee now holds under
    /// [`Unbuffered`](WriteBuffering::Unbuffered) too.
    Operation { page_size: u64, max_bytes: usize },
    /// Retains dirty bytes across general editor ordering barriers.
    ///
    /// The buffer is drained when its budget is reached, when synchronization is requested, or
    /// when the session closes. Immediate appends also drain it at allocation and reference
    /// publication boundaries. Staged commits can retain bytes after returning.
    ///
    /// The engine requires [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose) and marks the
    /// superblock for the session's lifetime. The requirements and recovery limits are described
    /// by [`FileAccessProperties::with_page_buffer_size`](crate::FileAccessProperties::with_page_buffer_size).
    Session { page_size: u64, max_bytes: usize },
}

impl WriteBuffering {
    /// The page a write is rounded to when deciding what to merge, and the byte
    /// budget; `None` when nothing is buffered at all.
    const fn budget(self) -> Option<(u64, usize)> {
        match self {
            WriteBuffering::Unbuffered => None,
            WriteBuffering::Operation {
                page_size,
                max_bytes,
            }
            | WriteBuffering::Session {
                page_size,
                max_bytes,
            } => Some((page_size, max_bytes)),
        }
    }
}

/// An open file handle and its pending writes.
///
/// Pending writes are stored as disjoint byte runs and merged when they touch or overlap.
/// Flushing joins runs within each dirty page, reading clean bytes between them before issuing
/// the combined write. The same implementation is used by mirrored and bounded images.
///
/// Exceeding the byte budget drains every pending run. Operation buffering also drains at
/// general ordering barriers. Session buffering retains bytes at those barriers, while append
/// publication and explicit synchronization drain both modes.
pub(crate) struct BufferedWrites {
    handle: fs::File,
    mode: WriteBuffering,
    /// Pending writes keyed by start offset. Disjoint and non-touching: two runs
    /// that met would have been merged when the second was inserted, which is
    /// what lets a flush walk them in order and lets [`overlay`](Self::overlay)
    /// stop at the first run past its range.
    pub(super) runs: BTreeMap<u64, Vec<u8>>,
    /// The total length of every pending run, maintained by hand at each site
    /// that inserts, extends, merges or drops one.
    ///
    /// Under-counting already fails loudly: `flush` subtracts a run's length
    /// from this, so too small a value underflows a `usize` and panics. Over-
    /// counting is silent, and what it costs is the budget in
    /// [`set_mode`](Self::set_mode) firing early — this gatherer quietly
    /// reverting toward one write per patch, which no byte comparison and no
    /// write-count ratio in the suite is tight enough to see. That asymmetry is
    /// why [`invariants_hold`](Self::invariants_hold) exists.
    pub(super) pending_bytes: usize,
    /// The file's real length on disk, moved by every write this issues and by
    /// [`set_len`](Self::set_len), and by nothing else.
    ///
    /// A flush reads the clean bytes between two runs sharing a page, and that
    /// read must not fall past the end of the actual file — which trails the
    /// image's logical end-of-file whenever an append is still pending.
    on_disk_len: u64,
}

impl BufferedWrites {
    /// Wrap `handle`, whose length on disk is `on_disk_len`. Buffers nothing
    /// until [`set_mode`](Self::set_mode) says otherwise.
    pub(crate) fn new(handle: fs::File, on_disk_len: u64) -> Self {
        Self {
            handle,
            mode: WriteBuffering::Unbuffered,
            runs: BTreeMap::new(),
            pending_bytes: 0,
            on_disk_len,
        }
    }

    /// Reads the complete file at the length reported by the retained handle.
    ///
    /// Pending writes remain buffered, and the session lock remains held.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if reading the length or bytes fails, or [`Error::Format`] if the
    /// length exceeds [`usize::MAX`].
    #[cfg(test)]
    pub(super) fn disk_bytes(&self) -> Result<Vec<u8>, Error> {
        let length = self.handle.metadata()?.len();
        let mut bytes = vec![0; length.to_usize()?];
        persisted::read_at_handle_io(&self.handle, length, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// The handle, for the positioned reads an image serves from it.
    pub(crate) fn handle(&self) -> &fs::File {
        &self.handle
    }

    /// The file's current length on disk, which is short of the image's logical
    /// end-of-file by exactly the appends still pending.
    pub(crate) fn on_disk_len(&self) -> u64 {
        self.on_disk_len
    }

    /// Adopt `mode`, flushing first so nothing gathered under the old rules
    /// outlives them.
    pub(crate) fn set_mode(&mut self, mode: WriteBuffering) -> Result<(), Error> {
        self.flush()?;
        self.mode = mode;
        Ok(())
    }

    /// Record (or issue) a write of `bytes` at `offset`.
    pub(crate) fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        // Above the mode check: an empty write is nothing to do under any of
        // them, and issuing one costs a `seek` and a `write_all` to change no
        // byte.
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
        // neighbours — bypassing it would forfeit the merge that earns the
        // reduction. A chunked dataset with 8 KiB chunks would go from adjacent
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
        self.absorb(offset, bytes);
        if self.pending_bytes > max_bytes {
            self.flush()?;
        }
        Ok(())
    }

    /// Selects direct emission for a nonempty request at least as large as the byte budget.
    ///
    /// Drains pending writes once before returning `true`. Returns `false` for unbuffered
    /// requests, which the writer issues through [`write_at`](Self::write_at).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if issuing pending writes fails, or [`Error::Format`] if reading
    /// or representing a clean gap between pending writes fails.
    pub(super) fn begin_zero_range(&mut self, length: u64) -> Result<bool, Error> {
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
    /// Returns [`Error::Io`] if writing fails, or [`Error::Format`] if reading or representing
    /// a clean gap between pending writes fails.
    pub(super) fn write_zero_chunk(
        &mut self,
        offset: u64,
        bytes: &[u8],
        bypass: bool,
    ) -> Result<(), Error> {
        if bypass {
            self.issue(offset, bytes)
        } else {
            self.write_at(offset, bytes)
        }
    }

    /// Every run is non-empty, the runs are disjoint *and* non-touching in
    /// address order, and [`pending_bytes`](Self::pending_bytes) is exactly their
    /// total length.
    ///
    /// Not gated on `cfg(debug_assertions)`, because `debug_assert!` type-checks
    /// its argument in every profile: a gated helper called from one compiles in
    /// debug and fails every release build, which is the trap the `Check
    /// (release)` CI job exists to catch.
    fn invariants_hold(&self) -> bool {
        let mut total = 0usize;
        let mut prev_end: Option<u64> = None;
        for (&k, v) in &self.runs {
            if v.is_empty() {
                return false;
            }
            // Touching is a violation, not just overlapping: two runs that meet
            // exactly should have been merged into one by `absorb`.
            if prev_end.is_some_and(|end| k <= end) {
                return false;
            }
            total += v.len();
            prev_end = Some(k + v.len() as u64);
        }
        total == self.pending_bytes
    }

    /// Merge `bytes` at `offset` into the pending runs, joining every run it
    /// touches or overlaps into one.
    ///
    /// The two fast paths below are not tuning. The general merge allocates a
    /// buffer the size of the whole joined span and copies the old runs into it,
    /// so without them the gathering is **quadratic in the writes it holds**,
    /// against a run grown to the byte budget.
    ///
    /// The extension path is the one an operation reaches by itself, and the
    /// expensive one to lose: measured on a four-megabyte append, whose batches
    /// each grow a run at end-of-file to the budget, disabling it costs 553 MB of
    /// copying against 22 MB with it.
    ///
    /// The containment path costs almost nothing in that same append, because the
    /// patches land in the header and index runs rather than in the long one at
    /// end-of-file. It is reached instead by a buffer held *across* operations —
    /// [`WriteBuffering::Session`] — where a patch lands inside a run already
    /// grown to the budget: measured over 256 appends into a one-megabyte page
    /// buffer, 407 MB of copying against 7.7 MB, to write one megabyte.
    ///
    /// One test per path, each through the one configuration that reaches it:
    /// `gathering_writes_does_not_recopy_what_it_holds` bounds the extension
    /// path, and `a_page_buffer_does_not_recopy_what_it_holds_across_operations`
    /// the containment path — the only test in the suite that fails when that
    /// one is disabled.
    fn absorb(&mut self, offset: u64, bytes: &[u8]) {
        let mut lo = offset;
        let mut hi = offset + bytes.len() as u64;
        // A write wholly inside a run already held — an index element patched
        // into a block this same operation appended, a superblock rewritten a
        // second time — is that run's own bytes changing.
        if let Some(k) = self.run_containing(offset, hi) {
            let run = self.runs.get_mut(&k).expect("just enumerated");
            #[expect(
                clippy::cast_possible_truncation,
                reason = "run_containing proved k <= offset and that the run reaches \
                          offset + bytes.len(), so this is an index into a buffer already \
                          resident, and a resident buffer's length is a usize"
            )]
            let at = (offset - k) as usize;
            run[at..at + bytes.len()].copy_from_slice(bytes);
            return;
        }
        // A write that continues the run before it and reaches no run after it is
        // what a sequence of appends at end-of-file is.
        if let Some(k) = self.run_ending_at(offset, hi) {
            let run = self.runs.get_mut(&k).expect("just enumerated");
            run.extend_from_slice(bytes);
            self.pending_bytes += bytes.len();
            debug_assert!(self.invariants_hold(), "absorb: extension path");
            return;
        }
        // The run that starts before this write and may reach it. Taking its end
        // into `hi` matters for a write that lands wholly inside a longer run.
        if let Some((&k, v)) = self.runs.range(..lo).next_back() {
            let end = k + v.len() as u64;
            if end >= lo {
                lo = k;
                hi = hi.max(end);
            }
        }
        // Runs starting at or after `lo`, in order, while each still touches what
        // has been gathered. They are disjoint, so one pass settles `hi`.
        let mut absorbed: Vec<u64> = Vec::new();
        for (&k, v) in self.runs.range(lo..) {
            if k > hi {
                break;
            }
            hi = hi.max(k + v.len() as u64);
            absorbed.push(k);
        }
        debug_assert!(
            lo <= offset && hi >= offset + bytes.len() as u64,
            "the merged span must contain the write that caused it"
        );
        // `[lo, hi)` is the union of the new write and the runs it touches, all of
        // which are already resident, so its length is the sum of some `usize`
        // lengths and cannot fail to be one.
        let span = (hi - lo)
            .to_usize()
            .expect("a merged run is the union of buffers already in memory");
        let mut merged = vec![0u8; span];
        for k in absorbed {
            let old = self.runs.remove(&k).expect("just enumerated");
            self.pending_bytes -= old.len();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "every absorbed run starts within [lo, hi), which `merged` spans, \
                          so this indexes `merged`"
            )]
            let at = (k - lo) as usize;
            merged[at..at + old.len()].copy_from_slice(&old);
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
        debug_assert!(self.invariants_hold(), "absorb: general merge");
    }

    /// The start offset of the pending run that wholly contains `[offset, end)`,
    /// so the write can be patched into it in place.
    fn run_containing(&self, offset: u64, end: u64) -> Option<u64> {
        let (&k, v) = self.runs.range(..=offset).next_back()?;
        (k + v.len() as u64 >= end).then_some(k)
    }

    /// The start offset of the pending run that ends exactly at `offset` when
    /// `[offset, end)` touches nothing after it, so the write can be appended to
    /// that run in place rather than merged into a fresh one.
    fn run_ending_at(&self, offset: u64, end: u64) -> Option<u64> {
        let (&k, v) = self.runs.range(..offset).next_back()?;
        (k + v.len() as u64 == offset && self.runs.range(offset..=end).next().is_none())
            .then_some(k)
    }

    /// Where a walk that must see every run reaching `offset` has to start: the
    /// run before it can still reach into the window, and a walk from `offset`
    /// would step over it.
    fn walk_from(&self, offset: u64) -> u64 {
        self.runs
            .range(..=offset)
            .next_back()
            .map_or(offset, |(&k, _)| k)
    }

    /// Whether the pending runs wholly cover `[offset, end)`.
    ///
    /// Only a debug assertion asks this. It is the one way a buffered read can
    /// go wrong *quietly*: an address past the file's real length reads as zeros
    /// and is then patched by the overlay, so a range the overlay does not reach
    /// returns zeros rather than an error, and zeros parse.
    ///
    /// Not `cfg(debug_assertions)`: `debug_assert!` type-checks its argument in
    /// every profile and only skips *running* it, so gating this would compile in
    /// a debug build and fail every release one.
    pub(super) fn covers(&self, offset: u64, end: u64) -> bool {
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

    /// Patch pending bytes over `buf`, which the caller filled from `offset` on
    /// disk. An image whose reads go to the disk must call this or read stale
    /// bytes; one that reads from its own current mirror must not need to.
    pub(crate) fn overlay(&self, offset: u64, buf: &mut [u8]) {
        if self.runs.is_empty() || buf.is_empty() {
            return;
        }
        let end = offset + buf.len() as u64;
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

    /// Drains operation buffering while retaining session buffering.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if issuing gathered writes fails, or [`Error::Format`] if reading
    /// or representing a clean gap between pending ranges fails.
    pub(crate) fn ordering_barrier(&mut self) -> Result<(), Error> {
        match self.mode {
            WriteBuffering::Unbuffered | WriteBuffering::Session { .. } => Ok(()),
            WriteBuffering::Operation { .. } => self.flush(),
        }
    }

    /// Issues every pending run, joining those that share a page into one write.
    ///
    /// A run is removed from the map only once it has been issued, and a run that
    /// cannot be is put back. Taking the whole map up front and returning on the
    /// first error would drop everything not yet written *and* leave
    /// `pending_bytes` at zero, so the next flush — including the one
    /// [`File::close`](crate::File::close) makes — would find an empty buffer and
    /// report success over a batch it had silently lost. An error here means the
    /// writes are still pending and the caller may retry or report; it never
    /// means they are gone.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if issuing writes fails, or [`Error::Format`] if reading or
    /// representing a clean gap between pending ranges fails.
    pub(crate) fn flush(&mut self) -> Result<(), Error> {
        // A flush is where the page size is spent; an unbuffered image never
        // reaches here with runs, and a mode change flushes under the old size.
        let page_size = self.mode.budget().map_or(1, |(p, _)| p).max(1);
        while let Some((start, mut bytes)) = self.runs.pop_first() {
            self.pending_bytes -= bytes.len();
            // Join every following run sharing a page with this one's last byte,
            // reading back the clean bytes between them so the join is one write
            // rather than a lie.
            while let Some((&next, _)) = self.runs.first_key_value() {
                if next > self.on_disk_len
                    || !same_page(start + bytes.len() as u64 - 1, next, page_size)
                {
                    break;
                }
                let gap_at = start + bytes.len() as u64;
                if gap_at < next {
                    let filled = bytes.len();
                    // The one length here not bounded by a buffer already in
                    // memory: it is the hole between two runs sharing a page, so
                    // it is bounded by the page size, which is the file's to
                    // choose. Checked rather than asserted for that reason.
                    let gap = match (next - gap_at).to_usize() {
                        Ok(gap) => gap,
                        Err(e) => {
                            self.restore(start, bytes);
                            return Err(Error::Format(e));
                        }
                    };
                    bytes.resize(filled + gap, 0);
                    if let Err(e) = persisted::read_at_handle(
                        &self.handle,
                        self.on_disk_len,
                        gap_at,
                        &mut bytes[filled..],
                    ) {
                        // Give back the run as it stood before the gap read, so it
                        // still ends short of `next` and the runs stay disjoint.
                        bytes.truncate(filled);
                        self.restore(start, bytes);
                        return Err(Error::Format(e));
                    }
                }
                let (_, tail) = self.runs.pop_first().expect("just peeked");
                self.pending_bytes -= tail.len();
                bytes.extend_from_slice(&tail);
            }
            if let Err(e) = self.issue(start, &bytes) {
                self.restore(start, bytes);
                return Err(e);
            }
        }
        Ok(())
    }

    /// Removes every queued write without changing the file or its recorded length.
    pub(crate) fn discard_pending_writes(&mut self) {
        self.runs.clear();
        self.pending_bytes = 0;
    }

    /// Put a run that could not be issued back in the map, pending again.
    fn restore(&mut self, start: u64, bytes: Vec<u8>) {
        self.pending_bytes += bytes.len();
        self.runs.insert(start, bytes);
    }

    /// Write `bytes` at `offset` through to the operating system now.
    fn issue(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.handle
            .seek(SeekFrom::Start(offset))
            .map_err(Error::Io)?;
        #[cfg(not(test))]
        self.handle.write_all(bytes).map_err(Error::Io)?;
        #[cfg(test)]
        disk_log::write_all(&mut self.handle, offset, bytes).map_err(Error::Io)?;
        self.on_disk_len = self.on_disk_len.max(offset + bytes.len() as u64);
        Ok(())
    }

    /// Resizes the file to `len`, discards pending writes beyond the new length, and flushes remaining writes.
    ///
    /// The operations run in order:
    ///
    /// 1. `set_len` resizes the file. A resize failure leaves pending writes unchanged.
    /// 2. Discard pending bytes beyond the new end of file, trimming a crossing run.
    /// 3. `flush` writes surviving runs within range. A flush failure leaves unwritten in-range bytes queued.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] if resizing the file fails. Propagates errors from flushing
    /// queued writes.
    pub(crate) fn set_len(&mut self, len: u64) -> Result<(), Error> {
        #[cfg(not(test))]
        self.handle.set_len(len).map_err(Error::Io)?;
        #[cfg(test)]
        disk_log::set_len(&self.handle, len).map_err(Error::Io)?;
        self.discard_from(len);
        self.on_disk_len = len;
        self.flush()?;
        Ok(())
    }

    /// Discards every pending byte at or past `len`, trimming a run that crosses the boundary.
    fn discard_from(&mut self, len: u64) {
        let doomed: Vec<u64> = self.runs.range(len..).map(|(&k, _)| k).collect();
        for k in doomed {
            let v = self.runs.remove(&k).expect("just enumerated");
            self.pending_bytes -= v.len();
        }
        if let Some((&k, _)) = self.runs.range(..len).next_back() {
            let v = self.runs.get_mut(&k).expect("just enumerated");
            // Saturating rather than `as`: a gap wider than this platform's
            // `usize` cannot be shorter than the run, so saturation keeps the run
            // whole, which is the answer. Truncating would trim — or at an exact
            // multiple of the word size empty — a run that must be kept.
            let keep = (len - k).to_usize().unwrap_or(usize::MAX);
            if keep < v.len() {
                self.pending_bytes -= v.len() - keep;
                v.truncate(keep);
            }
        }
        debug_assert!(self.invariants_hold(), "discard_from");
    }

    /// Flush, then force the file's data to durable storage.
    pub(crate) fn sync_data(&mut self) -> Result<(), Error> {
        self.flush()?;
        self.handle.flush().map_err(Error::Io)?;
        #[cfg(not(test))]
        self.handle.sync_data().map_err(Error::Io)?;
        #[cfg(test)]
        disk_log::synchronize(&self.handle, disk_log::Synchronization::Data).map_err(Error::Io)?;
        Ok(())
    }

    /// Flush, then force the file's data and metadata to durable storage.
    pub(crate) fn sync_all(&mut self) -> Result<(), Error> {
        self.flush()?;
        self.handle.flush().map_err(Error::Io)?;
        #[cfg(not(test))]
        self.handle.sync_all().map_err(Error::Io)?;
        #[cfg(test)]
        disk_log::synchronize(&self.handle, disk_log::Synchronization::All).map_err(Error::Io)?;
        Ok(())
    }
}

impl Drop for BufferedWrites {
    /// Attempts to issue any remaining queued writes.
    ///
    /// The editor discards queued writes after uncertain allocation publication, excluding them
    /// from this flush.
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

/// Whether two file offsets fall in the same `page_size`-aligned page.
const fn same_page(a: u64, b: u64, page_size: u64) -> bool {
    a / page_size == b / page_size
}
