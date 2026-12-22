use std::path::Path;

use hdf5_pure_core::__private::FileRange;
use hdf5_pure_core::__private::FileRegion;
use hdf5_pure_core::BaseAddress;
use hdf5_pure_core::Datatype;
use hdf5_pure_core::FileSpaceSettings;
use hdf5_pure_core::MaxExtent;
use hdf5_pure_core::MessageType;
use hdf5_pure_format::__private::AccessMode;
use hdf5_pure_format::__private::ChunkIndexLayout;
use hdf5_pure_format::__private::DataLayout;
use hdf5_pure_format::__private::ExtensibleArrayHeaderLocator;
use hdf5_pure_format::__private::FormatWidths;
use hdf5_pure_format::__private::ObjectHeaderRootChunk;
use test_util::checksum;
use test_util::disk_log::{self, DiskOp};
use test_util::object_header::v2;
use test_util_hdf5::file_space;

use crate::chunk_index_inplace::test_allocations::BlockAllocations;
use crate::edit::{AppendBuilder, AppendTarget, SyncPolicy, WriteEngine};
use crate::error::Error;
use crate::file_lock::FileLocking;
use crate::file_space_info::FileSpacePageSize;
use crate::file_space_info::FileSpaceStrategy;
use crate::object_path::ObjectPathBuf;
use crate::type_builders::DatasetBuilder;
use crate::writer::FileBuilder;

/// The outcome of reading and checking one replayed prefix.
pub(super) enum Verdict {
    /// Reading the prefix succeeded with an allowed state.
    Clean,
    /// Reading the prefix returned an error.
    ///
    /// [`Tally::assert_sound`] fails on any [`Self::Loud`] prefix because the swept operations
    /// keep the prior committed state readable.
    Loud(String),
    /// Reading the prefix succeeded with unexpected state or data.
    Silent(String),
}

impl Verdict {
    /// Classifies a read result into a [`Verdict`].
    ///
    /// Returns [`Verdict::Loud`] for `Err`, [`Verdict::Clean`] if `judge` returns `Ok(())`, and
    /// [`Verdict::Silent`] if `judge` returns `Err`.
    pub(super) fn of<T>(
        read: Result<T, Error>,
        judge: impl FnOnce(T) -> Result<(), String>,
    ) -> Self {
        match read {
            Err(e) => Self::Loud(std::format!("{e:?}")),
            Ok(v) => match judge(v) {
                Ok(()) => Self::Clean,
                Err(why) => Self::Silent(why),
            },
        }
    }
}

/// Recorded disk operations for one session together with its starting bytes and output path.
pub(super) struct Recording {
    label: String,
    /// File bytes captured before the recorded session opens the path, avoiding lock conflicts.
    pub(super) base: Vec<u8>,
    /// Path written by the recorded session, used to verify full-log replay.
    real: std::path::PathBuf,
    ops: Vec<DiskOp>,
}

impl Recording {
    /// Records every disk operation performed by `work` on `path`.
    ///
    /// `work` must open and close its own session inside the closure so teardown writes enter the
    /// log.
    pub(super) fn of(label: &str, path: &Path, work: impl FnOnce(&Path)) -> Self {
        let base = std::fs::read(path).expect("the starting file");
        disk_log::start();
        work(path);
        let ops = disk_log::take();
        if std::env::var_os("CRASH_REPLAY_OPS").is_some() {
            for (i, op) in ops.iter().enumerate() {
                std::eprintln!("OP {i} {}", op.describe());
            }
        }
        assert!(
            !ops.is_empty(),
            "{label}: recorded nothing, so there is no crash point to replay"
        );
        Self {
            label: label.to_string(),
            base,
            real: path.to_path_buf(),
            ops,
        }
    }

    /// Asserts that the recording allocated index blocks and spans at least [`MIN_PAGES`] pages.
    ///
    /// Both conditions keep block-allocation ordering observable during prefix replay: the
    /// recorded session must allocate at least `data_blocks` new data blocks and `super_blocks`
    /// new super blocks, and end-of-file must sit far enough from the index that a block write and
    /// its pointer write cannot coalesce into one gathered write.
    pub(super) fn assert_positioned(
        &self,
        data_blocks: usize,
        super_blocks: usize,
    ) -> BlockAllocations {
        let before = BlockAllocations::read(&self.base, "d");
        let bytes = std::fs::read(&self.real).unwrap();
        let allocated = BlockAllocations::read(&bytes, "d").new_since(&before);
        assert!(
            allocated.data.len() >= data_blocks && allocated.super_blocks.len() >= super_blocks,
            "{}: expected at least {data_blocks} new data blocks and {super_blocks} new super \
             blocks, got {allocated:?}",
            self.label
        );
        allocated.assert_issued(&self.ops);
        let pages = bytes.len() as u64 / GATHER_PAGE;
        assert!(
            pages >= MIN_PAGES,
            "{}: the file spans {pages} gather pages of {GATHER_PAGE} bytes, under the \
             {MIN_PAGES} this needs. Below that, a publish point near the front of the \
             file and the block it names at end-of-file merge into one gathered write, \
             which is atomic, and no replayed prefix can fall between them.",
            self.label
        );
        allocated
    }

    /// Asserts that a recorded write crosses a gather-page boundary.
    ///
    /// This verifies that the padded object header spans a gather-page boundary so gathering
    /// cannot merge its dimension and checksum writes into one page.
    pub(super) fn assert_publishes_across_a_gather_page(&self) {
        let crossing = self.ops.iter().any(|op| match *op {
            DiskOp::Write { offset, ref bytes } if !bytes.is_empty() => {
                let end = offset + bytes.len() as u64;
                offset / GATHER_PAGE != (end - 1) / GATHER_PAGE
            }
            DiskOp::Write { .. } | DiskOp::SetLen(_) => false,
        });
        assert!(
            crossing,
            "{}: no write crosses a {GATHER_PAGE}-byte gather page boundary, so the header \
             this sweep publishes into fits in one page and every publish is atomic whatever \
             the engine does. The fixture needs a wider object header.",
            self.label
        );
    }

    pub(super) fn assert_single_write_covering(&self, range: FileRange) {
        let mut overlapping = 0usize;
        let mut covers = false;
        for op in &self.ops {
            let DiskOp::Write { offset, bytes } = op else {
                continue;
            };
            let end = offset + bytes.len() as u64;
            if *offset < range.end().get() && end > range.start().get() {
                overlapping += 1;
                covers |= *offset <= range.start().get() && end >= range.end().get();
            }
        }
        assert!(
            overlapping == 1 && covers,
            "{}: expected one write covering {range:?}, found {overlapping} overlapping writes",
            self.label
        );
    }

    /// Replays every operation prefix, passing each to `check` and the final state to `finished`.
    ///
    /// The final prefix must match the file on disk and satisfy `finished` so a no-op workload
    /// cannot pass by leaving the starting file intact. Calls [`Tally::assert_sound`] before
    /// returning.
    pub(super) fn replay_every_prefix(
        &self,
        dir: &Path,
        check: impl Fn(&Path) -> Verdict,
        finished: impl Fn(&Path) -> Result<(), String>,
    ) -> Tally {
        let path = dir.join(std::format!("{}.replay.h5", self.label));
        let mut image = self.base.clone();
        let mut tally = Tally {
            total: self.ops.len() + 1,
            clean: 0,
            loud: Vec::new(),
            silent: Vec::new(),
        };

        for k in 0..=self.ops.len() {
            if k > 0 {
                self.ops[k - 1].apply(&mut image);
            }
            std::fs::write(&path, &image).unwrap();
            if k == self.ops.len() {
                assert_eq!(
                    image,
                    std::fs::read(&self.real).unwrap(),
                    "{}: replaying every recorded operation does not reproduce the \
                     file the session left, so the log is not everything that \
                     reached the disk",
                    self.label
                );
                if let Err(why) = finished(&path) {
                    panic!(
                        "{}: the completed workload did not reach the state this \
                         sweep is judging interruptions of: {why}",
                        self.label
                    );
                }
            }
            let after = if k == 0 {
                "the starting file".to_string()
            } else {
                self.ops[k - 1].describe()
            };
            match check(&path) {
                Verdict::Clean => tally.clean += 1,
                Verdict::Loud(why) => tally
                    .loud
                    .push(std::format!("after op {k} ({after}): {why}")),
                Verdict::Silent(why) => tally
                    .silent
                    .push(std::format!("after op {k} ({after}): {why}")),
            }
        }
        std::fs::remove_file(&path).ok();
        if std::env::var_os("CRASH_REPLAY_STATS").is_some() {
            std::eprintln!(
                "{}: {} prefixes, {} clean, {} loud, {} silent",
                self.label,
                tally.total,
                tally.clean,
                tally.loud.len(),
                tally.silent.len()
            );
        }
        tally.assert_sound(&self.label);
        tally
    }
}

/// Summary counts and failure diagnostics from replaying one [`Recording`].
pub(super) struct Tally {
    pub(super) total: usize,
    clean: usize,
    /// Diagnostics for prefixes where reading failed.
    loud: Vec<String>,
    /// Diagnostics for prefixes where reading returned unexpected state or data.
    silent: Vec<String>,
}

impl Tally {
    /// Asserts that every replayed prefix produced [`Verdict::Clean`].
    ///
    /// Every prefix must remain readable and return an allowed state. Ordering barriers between
    /// writing a fresh data block and publishing its pointer prevent unreadable prefixes, and
    /// barriers between writing a fresh super block and publishing its pointer prevent readable
    /// prefixes whose index fails on a later append.
    fn assert_sound(&self, label: &str) {
        assert!(
            self.silent.is_empty(),
            "{label}: {} of {} replayed prefixes read cleanly and returned the wrong data:\n  {}",
            self.silent.len(),
            self.total,
            self.silent.join("\n  ")
        );
        assert!(
            self.loud.is_empty(),
            "{label}: {} of {} replayed prefixes refused to read, though every one \
             of them is a crash during an operation that leaves the previous value \
             in place and readable:\n  {}",
            self.loud.len(),
            self.total,
            self.loud.join("\n  ")
        );
    }
}

/// Builds a file with unallocated dataset `d` and returns its version 2 object header offset.
pub(super) fn deferred_base(path: &Path, filtered: bool, paged: bool) -> usize {
    deferred_base_with_creation(path, filtered, paged, false)
}

/// Builds a file with unallocated dataset `d` and returns its version 2 object header offset.
///
/// Creates `d` in a staged commit when `staged_creation` is `true`, or through [`FileBuilder`]
/// when `false`.
pub(super) fn deferred_base_with_creation(
    path: &Path,
    filtered: bool,
    paged: bool,
    staged_creation: bool,
) -> usize {
    let mut builder = FileBuilder::new();
    builder.with_file_space_settings(
        if paged {
            FileSpaceSettings::page()
        } else {
            FileSpaceSettings::fsm_aggr()
        }
        .with_persistence(true),
    );
    let configure = |dataset: &mut DatasetBuilder| {
        dataset
            .with_unallocated_storage(Datatype::i32(), &[0])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[4]);
        if filtered {
            dataset.with_fletcher32();
        }
    };
    if staged_creation {
        builder.write(path).unwrap();
        let file = crate::File::open_rw_with_options(
            path,
            crate::FileAccessProperties::new().with_sync_policy(SyncPolicy::OnClose),
        )
        .unwrap();
        file.root().create_dataset("d", configure).unwrap();
        file.commit().unwrap();
        file.close().unwrap();
    } else {
        configure(builder.create_dataset("d"));
        builder.write(path).unwrap();
    }
    let bytes = std::fs::read(path).unwrap();
    let (header, layout) = test_util::bytes::signature_offsets(&bytes, v2::SIGNATURE)
        .into_iter()
        .find_map(|at| {
            hdf5_pure_metadata::__private::object_header::parse(
                &bytes,
                AccessMode::ReadOnly,
                at,
                crate::file_writer::WIDTHS,
            )
            .unwrap()
            .messages
            .into_iter()
            .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
            .map(|message| (at, message.data))
        })
        .unwrap();
    assert!(matches!(
        DataLayout::decode_prefix(&layout, crate::file_writer::WIDTHS)
            .unwrap()
            .into_value()
            .into_layout(),
        DataLayout::Chunked {
            index: ChunkIndexLayout::ExtensibleArray { address: None, .. },
            ..
        }
    ));
    assert!(!inspect_deferred_pair(path, header).unwrap());
    header
}

/// Inspects the deferred Extensible Array header and index block of dataset `d`.
///
/// Returns `Ok(false)` when the layout address is undefined, and `Ok(true)` when both structures
/// are allocated, parse within EOF, do not overlap persisted free sections, and satisfy the file's
/// page strategy.
///
/// # Errors
///
/// Returns `Err` if reading or parsing the file or Extensible Array metadata fails, if the layout
/// is not an Extensible Array, or if header or index placement violates EOF, free-section, or
/// page-isolation invariants.
pub(super) fn inspect_deferred_pair(path: &Path, header: usize) -> Result<bool, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let object = hdf5_pure_metadata::__private::object_header::parse(
        &bytes,
        AccessMode::ReadOnly,
        header,
        crate::file_writer::WIDTHS,
    )
    .map_err(|error| error.to_string())?;
    let layout = object
        .messages
        .iter()
        .find(|message| message.msg_type == MessageType::DATA_LAYOUT)
        .unwrap();
    let DataLayout::Chunked {
        index: ChunkIndexLayout::ExtensibleArray { address, .. },
        ..
    } = DataLayout::decode_prefix(&layout.data, crate::file_writer::WIDTHS)
        .map_err(|error| error.to_string())?
        .into_value()
        .into_layout()
    else {
        return Err("expected Extensible Array layout".into());
    };
    let Some(address) = address else {
        return Ok(false);
    };
    let locator = ExtensibleArrayHeaderLocator::new(
        FormatWidths::from_sizes(8, 8).map_err(|error| error.to_string())?,
        BaseAddress::new(0),
        address,
    );
    let header_range = locator.parse_range().map_err(|error| error.to_string())?;
    let array = locator
        .parse(
            FileRegion::new(
                header_range,
                &bytes[usize::try_from(header_range.start().get()).unwrap()
                    ..usize::try_from(header_range.end().get()).unwrap()],
            )
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
    let index = array
        .index_block()
        .expect("a published header has its complete index block");
    let range = index.range();
    index
        .parse(
            FileRegion::new(
                range,
                &bytes[usize::try_from(range.start().get()).unwrap()
                    ..usize::try_from(range.end().get()).unwrap()],
            )
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
    let file = crate::File::open(path).map_err(|error| error.to_string())?;
    let page = file
        .file_space_settings()
        .map_err(|error| error.to_string())?
        .filter(|settings| settings.strategy() == FileSpaceStrategy::Page)
        .map(|settings| settings.page_size().get());
    if header_range.overlaps(range) {
        return Err(format!("header {header_range:?} overlaps index {range:?}"));
    }
    if page.is_none() && header_range.end() != range.start() {
        return Err(format!(
            "index {range:?} does not follow header {header_range:?}"
        ));
    }
    let sections = file
        .persisted_free_sections()
        .map_err(|error| error.to_string())?
        .unwrap();
    let chunks = file
        .dataset("d")
        .and_then(|dataset| dataset.chunks())
        .map_err(|error| error.to_string())?;
    for allocation in [header_range, range] {
        if allocation.end().get() > file.superblock().eof_address().get() {
            return Err(format!(
                "allocation {allocation:?} exceeds EOF {}",
                file.superblock().eof_address().get()
            ));
        }
        for section in sections.sections() {
            if section.address().get() < allocation.end().get()
                && allocation.start().get() < section.end_address().get()
            {
                return Err(format!("allocation {allocation:?} overlaps {section:?}"));
            }
        }
        if let Some(page) = page {
            let start = allocation.start().get();
            let last = allocation.end().get() - 1;
            if (allocation.length() < page && start / page != last / page)
                || (allocation.length() >= page && start % page != 0)
            {
                return Err(format!(
                    "allocation {allocation:?} has invalid metadata page placement"
                ));
            }
            for chunk in &chunks {
                let raw_last = chunk.address().get() + chunk.storage_size() - 1;
                if start / page <= raw_last / page && chunk.address().get() / page <= last / page {
                    return Err(format!(
                        "allocation {allocation:?} shares a page with {chunk:?}"
                    ));
                }
            }
        }
    }
    file.close().map_err(|error| error.to_string())?;
    Ok(true)
}

/// Builds a chunked, unlimited `i32` dataset `d` warmed by appending up to [`WARMUP`] elements.
///
/// Growing the dataset by repeated appends builds the Extensible Array block layout produced by
/// incremental appends.
pub(super) fn warmed_base(path: &Path, paged: bool) {
    warmed_base_padded(path, paged, 0, None);
}

/// Builds a warmed baseline dataset with optional object-header attribute padding and strategy.
///
/// Padding widens chunk 0 of the object header so the dataspace dimension and chunk checksum can
/// sit in separate [`GATHER_PAGE`]-byte gather pages.
pub(super) fn warmed_base_padded(
    path: &Path,
    paged: bool,
    pad: usize,
    strategy: Option<FileSpaceStrategy>,
) {
    let mut b = FileBuilder::new();
    if paged {
        b.with_file_space_settings(
            FileSpaceSettings::page()
                .with_persistence(true)
                .with_page_size(FileSpacePageSize::DEFAULT),
        );
    } else if let Some(strategy) = strategy {
        b.with_file_space_settings(file_space::build_settings(strategy, |managed| managed));
    }
    {
        let d = b.create_dataset("d");
        d.with_data::<i32>(&[0i32])
            .with_shape(&[1])
            .with_maxshape(&[MaxExtent::unlimited()])
            .with_chunks(&[CHUNK]);
        if pad > 0 {
            d.set_attr(
                "pad",
                hdf5_pure_core::AttrValue::AsciiString("x".repeat(pad)),
            );
        }
    }
    b.write(path).unwrap();
    if pad > 0 {
        move_dataspace_before_padding(path, "d");
    }

    let mut s = WriteEngine::open_with_locking(path, FileLocking::Enabled).unwrap();
    s.set_sync_policy(SyncPolicy::OnClose);
    let mut n = 1i32;
    while n < WARMUP {
        let take = ROUND.min(WARMUP - n);
        append(&mut s, n, take);
        n += take;
    }
    drop(s);
}

fn move_dataspace_before_padding(path: &Path, dataset: &str) {
    let mut bytes = std::fs::read(path).unwrap();
    let header_addr = {
        let file = crate::File::open(path).unwrap();
        let addr = file.dataset(dataset).unwrap().header_address().unwrap();
        file.close().unwrap();
        usize::try_from(addr).unwrap()
    };
    let (root, chunk_len) = ObjectHeaderRootChunk::parse_prefix(&bytes[header_addr..]).unwrap();
    let prefix_len = root.prefix().consumed();
    let msg_start = header_addr + prefix_len;
    let msg_end = header_addr + chunk_len - checksum::CHECKSUM;
    let layout = root.prefix().prefix().layout;
    let mut dataspace = None;
    let mut others = Vec::with_capacity(msg_end - msg_start);
    let mut nil_records = Vec::new();
    let mut pos = 0;
    let msg_slice = &bytes[msg_start..msg_end];
    while let Some(record) = layout.next_message(msg_slice, pos).unwrap() {
        let range = record.range();
        pos = range.end;
        match record.msg_type() {
            MessageType::DATASPACE if dataspace.is_none() => {
                dataspace = Some(msg_slice[range].to_vec());
            }
            MessageType::NIL => nil_records.extend_from_slice(&msg_slice[range]),
            _ => others.extend_from_slice(&msg_slice[range]),
        }
    }
    let dataspace = dataspace.expect("dataset header must contain DATASPACE");
    let mut reordered = Vec::with_capacity(msg_end - msg_start);
    reordered.extend_from_slice(&dataspace);
    reordered.extend_from_slice(&others);
    reordered.extend_from_slice(&nil_records);
    assert_eq!(reordered.len(), msg_end - msg_start);
    bytes[msg_start..msg_end].copy_from_slice(&reordered);
    checksum::restamp(&mut bytes, header_addr, chunk_len);
    std::fs::write(path, &bytes).unwrap();
}

/// Appends `count` consecutive `i32` elements starting at `from` to dataset `d`.
pub(super) fn append(s: &mut WriteEngine, from: i32, count: i32) {
    let mut b = AppendBuilder::new();
    b.append::<i32>(&(from..from + count).collect::<Vec<_>>());
    s.append_inplace_gathered(AppendTarget::Path(&ObjectPathBuf::parse("d")), &b)
        .unwrap();
}

/// Checks that the superblock EOF fits in the file and `d` contains `0..n` for `lo <= n <= hi`.
///
/// Each element `i` stores `i`, so stale bytes or unexpected fill values fail the value check
/// while shorter prefixes in `lo..=hi` represent crashes before later appends published.
pub(super) fn appended_prefix_is_intact(path: &Path, lo: i32, hi: i32) -> Verdict {
    if let Err(why) = recorded_eof_covers_the_file(path) {
        return Verdict::Silent(why);
    }
    let read = crate::reader::File::open(path).and_then(|f| f.dataset("d")?.read::<i32>());
    Verdict::of(read, |data| {
        let n = data.len() as i32;
        if !(lo..=hi).contains(&n) {
            return Err(std::format!(
                "length {n} is outside the {lo}..={hi} this crash point can produce"
            ));
        }
        if let Some(i) = (0..data.len()).find(|&i| data[i] != i as i32) {
            return Err(std::format!(
                "element {i} is {} rather than {i} (length {n})",
                data[i]
            ));
        }
        Ok(())
    })
}

/// Checks that the superblock's stored `eof_address` does not exceed the file byte length.
///
/// Reads the superblock directly before opening the file so callers classify an oversized
/// `eof_address` as [`Verdict::Silent`] with a diagnostic. Returns `Ok(())` when the superblock
/// does not parse so the caller's open classifies it as [`Verdict::Loud`].
///
/// # Errors
///
/// Returns `Err` if reading `path` fails or if the parsed superblock's `eof_address` exceeds the
/// file byte length.
pub(super) fn recorded_eof_covers_the_file(path: &Path) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| std::format!("reading the file back: {e}"))?;
    let Ok(hdf5_pure_metadata::__private::superblock::LocatedSuperblock { superblock: sb, .. }) =
        hdf5_pure_metadata::__private::superblock::read(bytes.as_slice())
    else {
        return Ok(());
    };
    if sb.eof_address().get() > bytes.len() as u64 {
        return Err(std::format!(
            "the superblock records end-of-file at {} but the file is {} bytes: \
             every byte between is one a later session would allocate from and \
             never find",
            sb.eof_address().get(),
            bytes.len()
        ));
    }
    Ok(())
}

/// Checks that dataset `d` in the completed file has exactly `hi` elements.
///
/// # Errors
///
/// Returns `Err` if opening or reading `d` fails, or if its length differs from `hi`.
pub(super) fn appended_all_the_way(path: &Path, hi: i32) -> Result<(), String> {
    let data = crate::reader::File::open(path)
        .and_then(|f| f.dataset("d")?.read::<i32>())
        .map_err(|e| std::format!("the finished file does not read: {e:?}"))?;
    if data.len() as i32 != hi {
        return Err(std::format!(
            "it holds {} elements rather than the {hi} the workload appended",
            data.len()
        ));
    }
    Ok(())
}

/// Checks that persisted free sections exclude every chunk of `d`.
///
/// Each replay prefix is inspected before any writer can reuse its free sections.
///
/// Returns [`Verdict::Loud`] if a manager does not parse, and [`Verdict::Silent`] if a free
/// region overlaps a chunk.
pub(super) fn persisted_free_space_holds_nothing_live(path: &Path) -> Verdict {
    let Ok(f) = crate::reader::File::open(path) else {
        // Leave unreadable files to the caller's dataset read so they become `Verdict::Loud`.
        return Verdict::Clean;
    };
    let Ok(chunks) = f.dataset("d").and_then(|d| d.chunks()) else {
        return Verdict::Clean;
    };
    Verdict::of(f.persisted_free_sections(), |report| {
        let Some(report) = report else {
            return Ok(());
        };
        for c in chunks {
            let (lo, hi) = (c.address().get(), c.address().get() + c.storage_size());
            for section in report.sections() {
                let (addr, end) = (section.address().get(), section.end_address().get());
                if addr < hi && lo < end {
                    return Err(std::format!(
                        "the managers advertise [{addr}, {}) as free, which overlaps a live \
                         chunk of `d` at [{lo}, {hi})",
                        end
                    ));
                }
            }
        }
        Ok(())
    })
}

/// Write-gathering page size in bytes for a locked session.
pub(super) const GATHER_PAGE: u64 = FileSpacePageSize::DEFAULT.get();

/// Minimum gather pages a positioned fixture must span. See [`Recording::assert_positioned`].
const MIN_PAGES: u64 = 8;

/// Elements per chunk.
///
/// Extensible Array block allocation counts chunks, so 64-element chunks keep end-of-file far
/// enough from index blocks to span multiple gather pages without shifting allocation rounds.
pub(super) const CHUNK: u64 = 64;

/// Elements appended per recorded round, equal to one chunk.
pub(super) const ROUND: i32 = CHUNK as i32;

/// Chunks present in the baseline file before recording starts.
///
/// Under default Extensible Array parameters, the array allocates data blocks at chunks 4, 20, 52,
/// 84, 116, 180, 244, and 308, and allocates a super block at chunk 244. Recording 90 chunks
/// starting at chunk 230 crosses two data-block allocations and one super-block allocation.
const WARMUP_ROUNDS: i32 = 230;

/// Number of chunks appended during a positioned recording window.
pub(super) const ROUNDS: i32 = 90;

/// Elements present in the baseline file before recording starts.
pub(super) const WARMUP: i32 = WARMUP_ROUNDS * ROUND;
