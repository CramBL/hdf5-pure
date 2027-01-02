SWMR lets a single process append to an unlimited dataset in place while other processes read it concurrently, and it interoperates with the reference HDF5 C library and h5py in both directions. This page covers how to lay out a SWMR-capable dataset, append to it durably, follow it from a reader, and recover a file left flagged by a writer that exited uncleanly.

A complete single-process demonstration lives in [`examples/swmr.rs`](https://github.com/hdf5-pure/hdf5-pure/blob/master/examples/swmr.rs). Run it with:

```console
$ cargo run --example swmr
```

It writes and then reads in one process to show the mechanics. In practice the writer and reader are separate processes.

## How it works

The writer appends chunks and flushes them in dependency order, child structures before the parent metadata that references them, with a durability barrier after each step. The dataset's authoritative size (its dataspace dimension) is published last, as the single commit point: before it a reader sees the old length, after it the new one, and never a torn view. A reader therefore only ever observes a consistent prefix of the data. To observe newly appended data, a reader refreshes with [`refresh()`](#following-a-growing-file).

Because the on-disk format is standard HDF5, a reader opened by this crate can follow a file being written by libhdf5 or h5py in SWMR mode, and vice versa.

A SWMR writer honors [`SyncPolicy`](crate::SyncPolicy) like any other read-write session, as [choosing the fsync cadence](crate::_guide::editing#choosing-the-fsync-cadence) sets out. A reader **on the same machine** is unaffected: what it sees is the operating system's view of the file, which every write reaches as it is made, in the order it was made. The `fsync` barriers carry that order across power loss, not across processes. [`SyncPolicy::OnClose`](crate::SyncPolicy::OnClose) therefore drops the per-append barriers, as the reference library's SWMR path does, while keeping the one at teardown that clears the flag below. One caveat comes with it: a reader on *another host* over NFS may not see writes a client is holding until a flush.

## Laying out the dataset

A SWMR-capable dataset must have one unlimited dimension and be chunked. The latest format indexes such a dataset with an Extensible Array, which is selected automatically. Create it with the usual [writing](crate::_guide::writing) builder: set the initial extent with [`with_shape`](crate::DatasetBuilder::with_shape), mark the dimension unlimited with [`with_maxshape`](crate::DatasetBuilder::with_maxshape) and [`MaxExtent::unlimited()`](crate::MaxExtent::unlimited), and pick a chunk shape with [`with_chunks`](crate::DatasetBuilder::with_chunks).

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("stream.h5");
use hdf5_pure::{FileBuilder, MaxExtent};

let mut builder = FileBuilder::new();
builder
    .create_dataset("log")
    .with_data(&[0, 1, 2])   // initial rows
    .with_shape(&[3])
    .with_maxshape(&[MaxExtent::unlimited()])  // one unlimited dimension
    .with_chunks(&[1]);
builder.write(&path)?;
# assert_eq!(hdf5_pure::File::open(&path)?.dataset("log")?.shape()?, vec![3]);
# Ok::<(), hdf5_pure::Error>(())
```

## Appending in place

Open the existing file with [`File::open_swmr_writer`](crate::File::open_swmr_writer) and append through a [`Dataset`](crate::Dataset) handle. The writer uses bounded positioned I/O without buffering the whole file, and [`File::open_swmr_writer_with_options`](crate::File::open_swmr_writer_with_options) applies configured metadata and chunk caches. Each append call flushes durably under the default [`SyncPolicy::Always`](crate::SyncPolicy::Always), leaving the file valid for any concurrent reader throughout.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("stream.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder
#     .create_dataset("log")
#     .with_data(&[0, 1, 2])
#     .with_shape(&[3])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[1]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

let writer = File::open_swmr_writer(&path)?;
let mut log = writer.dataset("log")?;
log.append(&[3i32, 4, 5])?;
log.append(&[6i32, 7])?;
drop(log);
writer.close()?; // clears the SWMR flag; or just drop the file
# assert_eq!(File::open(&path)?.dataset("log")?.read::<i32>()?, vec![0, 1, 2, 3, 4, 5, 6, 7]);
# Ok::<(), hdf5_pure::Error>(())
```

[`close()`](crate::File::close) clears the file's SWMR-write flag and flushes, marking the file cleanly closed. Prefer calling it over relying on `Drop`, so the rare flush error surfaces. Dropping the writer also clears the flag.

The append helpers are:

| Method | Appends |
| --- | --- |
| [`Dataset::append(&[T])`](crate::Dataset::append) | values of any [`H5Element`](crate::H5Element) type (`i32`, `f64`, …) |
| [`Dataset::append_raw(&[u8])`](crate::Dataset::append_raw) | raw little-endian element bytes |

[`append`](crate::Dataset::append) encodes its values as little-endian bytes and forwards to [`append_raw`](crate::Dataset::append_raw). With any of them, the appended length must be a whole number of chunks and the dataset's current length must already be chunk-aligned.

**Appends must be chunk-aligned.** Both the dataset's current length and each appended length must be multiples of the chunk length. An append that is not chunk-aligned, or whose byte length is not a whole number of elements, returns an error before writing, so the session stays valid and a reader sees the prior consistent prefix.

## Following a growing file

Open the file for reading with [`File::open_swmr`](crate::File::open_swmr), which reads metadata and dataset storage on demand with positioned I/O without buffering the whole file and retains a live filesystem handle. Call [`refresh()`](crate::File::refresh) after the writer appends to update the cached file length and superblock and invalidate any cached metadata.

The SWMR writer and [`File::open_swmr`](crate::File::open_swmr) run without an OS [lock](crate::_guide::reading#locking). Close or drop every [`File::open`](crate::File::open) reader of the file before the writer starts: such a reader holds a shared lock, which on Windows blocks the writes of the writer.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("stream.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder
#     .create_dataset("log")
#     .with_data(&[0, 1, 2])
#     .with_shape(&[3])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[1]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

let mut file = File::open_swmr(&path)?;
let n = file.dataset("log")?.shape()?[0];
# assert_eq!(n, 3);
# {
#     let writer = File::open_swmr_writer(&path)?;
#     let mut log = writer.dataset("log")?;
#     log.append(&[3i32, 4, 5])?;
#     drop(log);
#     writer.close()?;
# }
// ... later, after the writer appends ...
file.refresh()?;                         // refresh superblock and metadata
let ds = file.dataset("log")?;
println!("now {} rows", ds.shape()?[0]);
# assert_eq!(ds.shape()?[0], 6);
# Ok::<(), hdf5_pure::Error>(())
```

[`refresh()`](crate::File::refresh) is the SWMR reader's refresh primitive, the counterpart of the C library's `H5Drefresh` and h5py's `Dataset.refresh()`. After it returns, newly fetched [`Dataset`](crate::Dataset) and [`Group`](crate::Group) handles observe the appended chunks and extended dimensions. [`refresh()`](crate::File::refresh) needs exclusive access because handles and iterators retain references to the open file: drop any outstanding [`Dataset`](crate::Dataset), [`Group`](crate::Group), [`Attribute`](crate::Attribute), [`Attrs`](crate::Attrs), or [`Links`](crate::Links) handle, any active [`Group::iter_datasets`](crate::Group::iter_datasets) iterator, and any [`File`](crate::File) clone before calling it, then re-fetch the handles afterward, as shown above. With one still outstanding it returns [`Error::HandlesOutstanding`](crate::Error::HandlesOutstanding). See [Reading files](crate::_guide::reading) for the dataset access APIs used here.

Each [`refresh()`](crate::File::refresh) queries the updated file length, re-validates the superblock checksum through positioned I/O without re-reading dataset storage, and invalidates any cached metadata configured through [`File::open_swmr_with_options`](crate::File::open_swmr_with_options). A transient parse failure from catching a writer mid-flush is retried a bounded number of times. If refreshing fails, the reader retains its previous length, superblock, and cached metadata. [`refresh()`](crate::File::refresh) returns [`Error::SwmrUnsupported`](crate::Error::SwmrUnsupported) if the file was not opened with [`File::open_swmr`](crate::File::open_swmr) or [`File::open_swmr_with_options`](crate::File::open_swmr_with_options).

During open and subsequent reads, the reader also retries metadata reads that fail with [`FormatError::ChecksumMismatch`](crate::FormatError::ChecksumMismatch) a bounded number of times, invalidating any cached metadata on each mismatch.

## Recovering a flagged file

While a [`File::open_swmr_writer`](crate::File::open_swmr_writer) is open, the file's superblock carries an active-SWMR-writer flag (matching libhdf5 and h5py) so concurrent readers may open it accordingly. [`close()`](crate::File::close) or dropping the writer clears it. If a writer process exits without a clean close, the file is left flagged.

Clearing that flag is durable under every [`SyncPolicy`](crate::SyncPolicy).
[`File::close`](crate::File::close) and `drop` synchronize it even when other writes defer their
barriers. While the flags are set, plain reads, editing opens, and a second SWMR writer return
[`Error::FileMarkedInUse`](crate::Error::FileMarkedInUse). [`File::open_swmr`](crate::File::open_swmr)
follows the flagged file. [`File::from_bytes`](crate::File::from_bytes) skips this check because
its caller supplies a snapshot of the bytes.

A page-buffered writer raises bit 0 of the same byte *without* the SWMR bit, and a SWMR reader rejects a file setting bit 0 without bit 2. That mark has a reader of its own: [`FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot)`](crate::FileAccessProperties::with_write_mark_policy), which admits a snapshot read of it and never of a SWMR pair. See [Reading files](crate::_guide::reading).

[`File::clear_status_flags`](crate::File::clear_status_flags) clears status flags left by an
interrupted ordinary or SWMR writer, including a page-buffered session. It is equivalent to
`h5clear --status` (`h5clear -s`). It leaves metadata cache images and the file size unchanged.
Use it only after the writer has stopped:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("stream.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder
#     .create_dataset("log")
#     .with_data(&[0, 1, 2])
#     .with_shape(&[3])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[1]);
# builder.write(&path)?;
# use hdf5_pure::MaxExtent;
use hdf5_pure::File;

File::clear_status_flags(&path)?;
# assert_eq!(File::open(&path)?.dataset("log")?.shape()?, vec![3]);
# Ok::<(), hdf5_pure::Error>(())
```

Clearing flags does not repair corruption, validate data integrity, or guarantee that writing
can safely continue. An interrupted page-buffer flush can leave silently incorrect data even
when every checksum verifies, including fill values or bytes from a deleted object.

With locking enabled, the method attempts to acquire an exclusive OS lock. A live SWMR writer
runs without a lock, so the caller must ensure that the writer has stopped. A file whose flags
are already clear is unchanged.

The check applies to version-3 superblocks, which is where the C library applies it and the only version this crate's SWMR writer accepts.

## Supported subset and requirements

SWMR append supports the following subset, distinct from the general [editing](crate::_guide::editing) and writing paths:

| Requirement | Detail |
| --- | --- |
| Dimensionality | exactly one unlimited dimension |
| Storage | chunked (Extensible Array index, latest format) |
| Filters | unfiltered (no compression on the appended dataset). [`File::open_rw`](crate::File::open_rw) takes filtered ones |
| Append granularity | chunk-aligned appends |
| File layout | no userblock (zero base address), latest-format v3 superblock |
| Growth | unbounded |
| Build | requires `std` (the default), and the in-memory/WASM path cannot refresh |

[`File::open_swmr_writer`](crate::File::open_swmr_writer) rejects files that fall outside this subset, returning [`Error::SwmrAppendUnsupported`](crate::Error::SwmrAppendUnsupported) for a non-latest-format superblock or a userblock file before performing any mutating write.

If you don't need concurrent readers, two paths append to an unlimited dataset in place with fewer restrictions than the SWMR writer, and both accept **filtered** (compressed) datasets and appends of any length. [`Dataset::append_staged`](crate::Dataset::append_staged) is the general one-off path, which [appending to an unlimited dataset](crate::_guide::editing#appending-to-an-unlimited-dataset) covers. [`File::open_rw`](crate::File::open_rw) plus [`Dataset::append`](crate::Dataset::append) is the throughput path that stays open across many appends and grows the index in place at amortized `O(1)` cost, which [streaming appends](crate::_guide::editing#streaming-appends) covers. Reach for SWMR only when a separate process must read the dataset while it grows.
