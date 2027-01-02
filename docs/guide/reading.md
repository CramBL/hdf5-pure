This page covers opening HDF5 files, navigating their group hierarchy, and reading datasets and attributes back into Rust. The reading API is the same regardless of how a file is opened, so the patterns here apply equally to in-memory, on-disk, streaming, and SWMR reads.

The [`quickstart`](https://github.com/hdf5-pure/hdf5-pure/blob/master/examples/quickstart.rs) example builds a file in memory and reads it back, doubling as a self-check. Run it with:

```console
$ cargo run --example quickstart
```

The [`groups_and_attributes`](https://github.com/hdf5-pure/hdf5-pure/blob/master/examples/groups_and_attributes.rs) example walks a nested hierarchy. Run it with `cargo run --example groups_and_attributes`.

## Opening a file

[`File`](crate::File) is the entry point for reading. These constructors produce one, and each returns a value with an identical reading API:

| Constructor | Source | Notes |
|---|---|---|
| [`File::open(path)`](crate::File::open) | A file on disk | Reads metadata and dataset chunks on demand with positioned I/O without buffering the whole file, under a shared [lock](#locking). Requires the `std` filesystem. See [Streaming](crate::_guide::streaming). |
| [`File::from_bytes(bytes)`](crate::File::from_bytes) | An in-memory `Vec<u8>` | The in-memory path, for WebAssembly and anywhere else without a filesystem. |
| [`File::open_swmr(path)`](crate::File::open_swmr) | A file being appended to | Reads on demand with positioned I/O and refreshes with [`refresh()`](crate::File::refresh) to observe appended data, the reader half of SWMR. |
| [`File::from_source(source)`](crate::File::from_source) | Any [`Source`](crate::Source), bytes with no path | The streaming reader over an object store, a sandboxed host, anything that reports a length and returns the bytes at an offset. See [Streaming](crate::_guide::streaming). |

[`File::open`](crate::File::open) and [`File::from_source`](crate::File::from_source) reject a file whose superblock marks it as held by a writer, with [`Error::FileMarkedInUse`](crate::Error::FileMarkedInUse). `H5Fopen` checks the same byte. Which reader gets at such a file depends on which mark it carries:

- **both bits, a SWMR writer**: follow it with [`File::open_swmr`](crate::File::open_swmr), which also picks up what the writer appends later.
- **write-access bit 0 set and SWMR-write bit 2 clear**, which is what a [page-buffered](crate::_guide::editing#letting-pages-live-longer) writer leaves: [`File::open_swmr`](crate::File::open_swmr) rejects this combination. Read a snapshot under [`FileAccessProperties::with_write_mark_policy(WriteMarkPolicy::AllowSnapshot)`](crate::FileAccessProperties::with_write_mark_policy), which accepts write-access alone and rejects files with SWMR-write set. The caller must ensure the writer has flushed (via [`File::sync`](crate::File::sync) or closure). The snapshot open does not check this. While that writer is open, [`File::open`](crate::File::open) returns [`Error::FileLocked`](crate::Error::FileLocked), because the writer holds its exclusive [lock](#locking).

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("live.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# builder.write(&path)?;
use hdf5_pure::{File, FileAccessProperties, WriteMarkPolicy};

let props = FileAccessProperties::new().with_write_mark_policy(WriteMarkPolicy::AllowSnapshot);
let file = File::open_with_options(&path, props)?;
# assert_eq!(file.dataset("temperature")?.shape()?, vec![3]);
# Ok::<(), hdf5_pure::Error>(())
```

The open skips [locking](#locking) unless [`FileAccessProperties::with_locking`](crate::FileAccessProperties::with_locking) or `HDF5_USE_FILE_LOCKING` sets a policy, so [`File::open_rw`](crate::File::open_rw) can change an unmarked file while the snapshot reader has it open.

The opt-in admits no other mark: a SWMR pair still belongs to [`File::open_swmr`](crate::File::open_swmr), and [`File::open_rw`](crate::File::open_rw) rejects such a file whatever it says. [`File::from_bytes`](crate::File::from_bytes) does not consult the byte at all, at the cost of a copy of the file. After the writer has stopped, [`File::clear_status_flags`](crate::File::clear_status_flags)
clears its status flags without guaranteeing data integrity. See the
[SWMR guide](crate::_guide::swmr#recovering-a-flagged-file) for recovery limits.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open(&path)?;
let ds = file.dataset("temperature")?;

println!("shape: {:?}", ds.shape()?);    // [3]
println!("data:  {:?}", ds.read::<f64>()?);  // [22.5, 23.1, 21.8]
# Ok::<(), hdf5_pure::Error>(())
```

To read from bytes that were never written to disk, for example the output of [`FileBuilder::finish`](crate::FileBuilder::finish) (see [Writing Files](crate::_guide::writing)):

```rust
use hdf5_pure::{File, FileBuilder};

let mut builder = FileBuilder::new();
builder.create_dataset("x").with_data(&[1.0, 2.0]);
let bytes = builder.finish()?;

let file = File::from_bytes(bytes)?;
let x = file.dataset("x")?.read::<f64>()?;
# assert_eq!(x, vec![1.0, 2.0]);
# Ok::<(), hdf5_pure::Error>(())
```

[`File::open_with_options`](crate::File::open_with_options), [`File::from_bytes_with_options`](crate::File::from_bytes_with_options), [`File::from_source_with_options`](crate::File::from_source_with_options), and [`File::open_swmr_with_options`](crate::File::open_swmr_with_options) accept a [`FileAccessProperties`](crate::FileAccessProperties) whose chunk-cache budget bounds the decompressed chunks a dataset retains. [`File::open_with_options`](crate::File::open_with_options), [`File::open_swmr_with_options`](crate::File::open_swmr_with_options), and [`File::from_source_with_options`](crate::File::from_source_with_options) also apply the metadata-cache budget because they read metadata on demand. See [Streaming](crate::_guide::streaming) for [`MetadataCacheConfig`](crate::MetadataCacheConfig) and [`ChunkCacheConfig`](crate::ChunkCacheConfig).

### Locking

[`File::open`](crate::File::open) takes a shared OS lock and holds it until [`File::close`](crate::File::close) is called, or until the last handle is dropped (including a [`Dataset`](crate::Dataset) or [`Group`](crate::Group) that outlives [`File::close_weak`](crate::File::close_weak)). Any number of readers can hold the lock at once. While one does, [`File::open_rw`](crate::File::open_rw), [`File::create`](crate::File::create), [`FileBuilder::write`](crate::FileBuilder::write), a [`repack`](crate::repack()) onto the file, and the MATLAB writers return [`Error::FileLocked`](crate::Error::FileLocked), also within one process. While an editor holds the file, `File::open` returns `FileLocked`.

To edit a file after reading it, close the [`File`](crate::File) or drop every handle first. To read and edit at once, open it with `File::open_rw` and read through that `File`, which threads can share.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# builder.write(&path)?;
use hdf5_pure::{Error, File};

let reader = File::open(&path)?;
let temperature = reader.dataset("temperature")?;
drop(reader);
// The dataset handle keeps the shared lock.
assert!(matches!(File::open_rw(&path), Err(Error::FileLocked(_))));
drop(temperature);

let editor = File::open_rw(&path)?;
editor.dataset("temperature")?.write(&[20.0, 21.0, 22.0])?;
editor.commit()?;
assert_eq!(editor.dataset("temperature")?.read::<f64>()?, [20.0, 21.0, 22.0]);
# Ok::<(), hdf5_pure::Error>(())
```

[`File::open_swmr`](crate::File::open_swmr), [`File::from_source`](crate::File::from_source), and, by default, a snapshot open under [`WriteMarkPolicy::AllowSnapshot`](crate::WriteMarkPolicy::AllowSnapshot) run without a lock. On a filesystem without locks, `File::open` proceeds without one. [`FileAccessProperties::with_locking`](crate::FileAccessProperties::with_locking) and the `HDF5_USE_FILE_LOCKING` environment variable change the [policy](crate::FileLocking).

## Opening datasets

[`File::dataset(path)`](crate::File::dataset) resolves a dataset by its full path from the root, returning a [`Dataset`](crate::Dataset):

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# let sensors = builder.create_group("sensors");
# let imu = sensors.create_group("imu");
# imu.create_dataset("accel").with_data(&[0.0, 0.0, 9.81]);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open(&path)?;
let accel = file.dataset("sensors/imu/accel")?;
# assert_eq!(accel.read::<f64>()?, vec![0.0, 0.0, 9.81]);
# Ok::<(), hdf5_pure::Error>(())
```

A dataset can also be opened by a path relative to its parent group via [`Group::dataset(path)`](crate::Group::dataset) (see [Navigating groups](#navigating-groups-and-attributes) below). To override the chunk cache for a single dataset, use [`File::dataset_with_options(path, DatasetAccessProperties)`](crate::File::dataset_with_options).

### Inspecting shape and datatype

[`Dataset::shape()`](crate::Dataset::shape) returns the dimensions as a `Vec<u64>`, and [`Dataset::datatype()`](crate::Dataset::datatype) returns the full [`Datatype`](crate::Datatype) with exact field offsets and layout. Call [`Datatype::numeric_kind()`](crate::Datatype::numeric_kind) to classify a standard numeric scalar, or match [`Datatype`](crate::Datatype) variants directly for structured types as the [compound types](crate::_guide::compound_types) guide shows.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# builder.write(&path)?;
use hdf5_pure::{File, NumericKind};

let file = File::open(&path)?;
let ds = file.dataset("temperature")?;

let datatype = ds.datatype()?;
println!("shape: {:?}", ds.shape()?);
println!("datatype: {datatype}");
assert_eq!(datatype.numeric_kind(), Some(NumericKind::F64));
# Ok::<(), hdf5_pure::Error>(())
```

### Numeric datatypes

The numeric variants of [`Datatype`](crate::Datatype) use immutable payloads in place of public
size and layout fields. Construct a payload with its type's constructors, then match the variant
and read its accessors:

```rust
use hdf5_pure::{Datatype, DatatypeByteOrder, FixedPointType, FloatingPointType};

let integer = FixedPointType::new(2, DatatypeByteOrder::BigEndian, true, 4, 12)?;
assert_eq!(integer.size().get(), 2);
assert_eq!(integer.byte_order(), DatatypeByteOrder::BigEndian);
assert!(integer.signed());
assert_eq!(integer.layout().bit_offset(), 4);
assert_eq!(integer.layout().bit_precision().get(), 12);

let fixed = Datatype::FixedPoint(integer);
let signed = Datatype::FixedPoint(FixedPointType::i32());
let floating = Datatype::FloatingPoint(FloatingPointType::f64());

fn significant_bits(datatype: &Datatype) -> Option<u16> {
    match datatype {
        Datatype::FixedPoint(integer) => Some(integer.layout().bit_precision().get()),
        Datatype::FloatingPoint(floating) => Some(floating.layout().bit_precision().get()),
        _ => None,
    }
}

assert_eq!(significant_bits(&fixed), Some(12));
assert_eq!(significant_bits(&signed), Some(32));
assert_eq!(significant_bits(&floating), Some(64));
# Ok::<(), hdf5_pure::FormatError>(())
```

Metadata inspection supports elements wider than eight bytes and non-IEEE or VAX floating-point
encodings. Numeric value conversions have separate limits on element size, byte order, and encoding.

### Chunking, filters, and append eligibility

Four accessors describe a dataset's storage layout without reading any data. They also report whether a dataset can be grown in place with [`Dataset::append_staged`](crate::Dataset::append_staged) or a [streaming append](crate::_guide::editing#streaming-appends) before you attempt the append:

| Method | Returns |
|---|---|
| [`Dataset::is_chunked()`](crate::Dataset::is_chunked) | `bool`, `true` for chunked storage. A filtered dataset is always chunked |
| [`Dataset::maxshape()`](crate::Dataset::maxshape) | `Option<Vec<MaxExtent>>`, the maximum dimensions, with a dimension that grows without bound reported as [`MaxExtent::unlimited()`](crate::MaxExtent::unlimited). `None` for a fixed-shape dataset |
| [`Dataset::chunk_shape()`](crate::Dataset::chunk_shape) | `Option<Vec<u64>>`, the chunk dimensions, one per rank. `None` for a dataset that is not chunked |
| [`Dataset::filters()`](crate::Dataset::filters) | `Result<Vec<FilterId>, Error>`, the typed filter identifiers in pipeline order. Empty for an unfiltered dataset |

[`Dataset::layout`](crate::Dataset::layout) classifies storage as compact, contiguous, chunked, or
virtual through [`Layout`](crate::Layout). [`Layout::Contiguous`](crate::Layout::Contiguous)
reports backing storage through [`ContiguousStorage`](crate::ContiguousStorage):
[`ContiguousStorage::Allocated`](crate::ContiguousStorage::Allocated) with a
[`PhysicalAddress`](crate::PhysicalAddress),
[`ContiguousStorage::External`](crate::ContiguousStorage::External) for external data files, or
[`ContiguousStorage::Unallocated`](crate::ContiguousStorage::Unallocated).
[`Layout::Chunked`](crate::Layout::Chunked) reports the chunk shape, the
[`ChunkIndex`](crate::ChunkIndex) (also available through
[`Dataset::chunk_index`](crate::Dataset::chunk_index)), and the
[`PartialEdgeFiltering`](crate::PartialEdgeFiltering) policy. Staged datasets report their planned
layout, chunk shape, and chunk index before [`File::commit`](crate::File::commit), with
[`ContiguousStorage::Unallocated`](crate::ContiguousStorage::Unallocated) for staged contiguous
datasets.

[`Dataset::filter_pipeline`](crate::Dataset::filter_pipeline) returns immutable
[`Filter`](crate::Filter) inspection results in pipeline order. Read the recorded identifier
through [`Filter::id`](crate::Filter::id) and the pipeline message's recorded name through
[`Filter::recorded_name`](crate::Filter::recorded_name). [`FilterId::name`](crate::FilterId::name)
returns the canonical name of a named variant. [`Filter::is_optional`](crate::Filter::is_optional)
reflects bit 0 of the recorded flags, and [`Filter::parameters`](crate::Filter::parameters)
returns an interpretation of the recorded client data as a
[`FilterParameters`](crate::FilterParameters) value. Empty Deflate client data parses as
[`DeflateLevel::Six`](crate::DeflateLevel::Six). LZF entries report
[`FilterParameters::Lzf`](crate::FilterParameters::Lzf), fixed-rate ZFP entries report
[`FilterParameters::Zfp`](crate::FilterParameters::Zfp), and interpreted Scale-Offset entries
report [`FilterParameters::ScaleOffset`](crate::FilterParameters::ScaleOffset).
[`Dataset::filter_pipeline`](crate::Dataset::filter_pipeline) validates Deflate, Shuffle,
Fletcher32, and Scale-Offset client data during introspection.
[`Dataset::filters`](crate::Dataset::filters) reads only the filter identifiers.

[`Filter::flags`](crate::Filter::flags) preserves every recorded bit, and
[`Filter::client_data`](crate::Filter::client_data) preserves the complete encoded parameter vector,
including values outside the interpretation. For
[`FilterParameters::Opaque`](crate::FilterParameters::Opaque) filters, such as custom filters or
non-rate ZFP modes, inspect that vector directly.
Staged datasets report their configured [`FilterParameters`](crate::FilterParameters)
with no recorded name and empty client data until serialization. Inspect the pipeline again after
[`File::commit`](crate::File::commit) for the encoded client data. Configure filters for writing
through [`DatasetBuilder`](crate::DatasetBuilder).

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("log.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples")
#     .with_data(&[1, 2, 3])
#     .with_maxshape(&[MaxExtent::unlimited()])
#     .with_chunks(&[512]);
# builder.write(&path)?;
use hdf5_pure::{File, MaxExtent};

let file = File::open(&path)?;
let ds = file.dataset("samples")?;

// Check chunked storage and an unlimited first dimension here. The editing
// guide lists the complete requirements for each append path.
let appendable = ds.is_chunked()
    && matches!(ds.maxshape()?.as_deref(), Some([first, ..]) if first.is_unlimited());
# assert!(appendable);
# Ok::<(), hdf5_pure::Error>(())
```

[`Dataset::chunks`](crate::Dataset::chunks) returns each allocated [`Chunk`](crate::Chunk) with
its originating pipeline. Read a chunk's coordinates, file location, and stored byte count through
[`Chunk::offset`](crate::Chunk::offset), [`Chunk::address`](crate::Chunk::address), and
[`Chunk::storage_size`](crate::Chunk::storage_size). Use [`Chunk::filters`](crate::Chunk::filters)
to inspect applied, skipped, and bypassed filters in application order. Skip bits refer to
positions in that order, independently of filter identifiers. A partial edge chunk stored
unfiltered bypasses every filter even when its recorded mask is zero.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("chunks.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("samples").with_data(&[1, 2, 3, 4])
#     .with_chunks(&[2]).with_shuffle().with_fletcher32();
# builder.write(&path)?;
use hdf5_pure::{File, FilterDisposition};

let dataset = File::open(&path)?.dataset("samples")?;
for chunk in dataset.chunks()? {
    println!(
        "chunk {:?}: {} bytes at 0x{:x}",
        chunk.offset(),
        chunk.storage_size(),
        chunk.address().get(),
    );
    for (filter, disposition) in chunk.filters().dispositions() {
        match disposition {
            FilterDisposition::Applied => println!("{:?} applied", filter.id()),
            FilterDisposition::Skipped => println!("{:?} skipped", filter.id()),
            FilterDisposition::PipelineBypassed => println!("{:?} bypassed", filter.id()),
        }
    }
}
# Ok::<(), hdf5_pure::Error>(())
```

[`ChunkFilterView`](crate::ChunkFilterView) implements `Copy`, and its inspection methods take
`self` by value. [`ChunkFilterView::filter`](crate::ChunkFilterView::filter) returns `None` for a
position outside the pipeline. [`Chunk::filter_mask`](crate::Chunk::filter_mask) and
[`FilterMask::raw_bits`](crate::FilterMask::raw_bits) expose the recorded mask for low-level
inspection. Bits outside the pipeline are preserved and ignored during decoding, and are
available separately through
[`ChunkFilterView::uninterpreted_bits`](crate::ChunkFilterView::uninterpreted_bits).

## Reading dataset data

### Typed reads

[`Dataset::read::<T>`](crate::Dataset::read) delivers a dataset's elements as a flat `Vec<T>` for any [`H5Element`](crate::H5Element) type. For numeric scalar types, the reader converts the stored values to `T`, so a call says how you want the data delivered and asserts nothing about the stored datatype.

| Method | Result |
|---|---|
| [`read::<T>`](crate::Dataset::read) (`f64`, `f32`, signed and unsigned 8/16/32/64-bit integers) | `Vec<T>` of decoded numeric scalars |
| [`read::<T>`](crate::Dataset::read) (`[u8; N]`, [`FixedAscii`](crate::FixedAscii)) | `Vec<T>` of fixed byte arrays or ASCII strings |
| [`read_string`](crate::Dataset::read_string) | `Vec<String>` (fixed- and variable-length) |
| [`read_raw`](crate::Dataset::read_raw) | `Vec<u8>` of the complete unfiltered record bytes |

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5, 23.1, 21.8]);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open(&path)?;
let values = file.dataset("temperature")?.read::<f64>()?;
# assert_eq!(values, vec![22.5, 23.1, 21.8]);
# Ok::<(), hdf5_pure::Error>(())
```

A typed read allocates the returned `Vec<T>` and decodes the dataset using a normal 1 MiB row-window target. A row or chunk band wider than 1 MiB may exceed this target because windows align to whole rows and chunks. Additional memory includes backing storage, metadata and chunk caches, chunk decoding buffers, and a whole-read fallback buffer when stored and decoded element widths differ. [`read_raw`](crate::Dataset::read_raw) returns raw element bytes without numeric conversion. [`read::<u8>`](crate::Dataset::read) decodes numeric elements as `u8` values.

### Generic reads

[`Dataset::read::<T>()`](crate::Dataset::read) supports the numeric scalars, fixed byte arrays,
and [`FixedAscii`](crate::FixedAscii) strings that implement [`H5Element`](crate::H5Element).
Numeric conversions can lose precision. Byte arrays and ASCII strings require compatible
datatypes and matching element widths.

```rust
use hdf5_pure::{File, FileBuilder, H5Element, Error};

fn load<T: H5Element>(file: &File, name: &str) -> Result<Vec<T>, Error> {
    file.dataset(name)?.read::<T>()
}

let mut fb = FileBuilder::new();
fb.create_dataset("counts").with_data(&[1u32, 2, 3]);
let file = File::from_bytes(fb.finish()?)?;

let counts: Vec<u32> = load(&file, "counts")?;  // [1, 2, 3]
# assert_eq!(counts, vec![1, 2, 3]);
# Ok::<(), hdf5_pure::Error>(())
```

The [generic I/O](crate::_guide::generic_io) guide has the writing side. [`read_array`](crate::Dataset::read_array) and [`read_array_dyn`](crate::Dataset::read_array_dyn) deliver an N-dimensional dataset as an `ndarray` array under the `ndarray` feature, with the shapes and the feature gate in the [ndarray](crate::_guide::ndarray) guide.

### String reads

[`Dataset::read_string`](crate::Dataset::read_string) reads both fixed-length and variable-length HDF5 string datasets into a `Vec<String>`. To bound variable-length payload allocation before reading, or to consume strings one at a time, use [`read_vlen_strings(VlenStringReadOptions)`](crate::Dataset::read_vlen_strings) or [`visit_vlen_strings`](crate::Dataset::visit_vlen_strings). The bounding options are set out in the [variable-length strings](crate::_guide::vlen_strings) guide.

### Raw and compound reads

[`Dataset::read_raw`](crate::Dataset::read_raw) returns the complete unfiltered record bytes, and [`Dataset::read_compound::<T>()`](crate::Dataset::read_compound) decodes compound (struct-like) records. Their encodings are in the [compound types](crate::_guide::compound_types) guide and under [Reading](crate::Dataset#reading).

### Reading a region

[`Dataset::read_region::<T>`](crate::Dataset::read_region), [`Dataset::read_raw_region`](crate::Dataset::read_raw_region), and [`Dataset::read_string_region`](crate::Dataset::read_string_region) read a region along every dimension, with optional per-dimension strides. Each accepts any value that converts into [`Hyperslab`](crate::Hyperslab), storing up to 32 dimensions inline without heap allocation: a uniform range array (`[1..3, 1..4]`), a slice of ranges, a tuple of heterogeneous ranges (`(1..3, ..)`), `()` for a rank-zero dataspace, or [`Hyperslab::starting_at`](crate::Hyperslab::starting_at) paired with [`Hyperslab::with_count`](crate::Hyperslab::with_count) for runtime slices. Chain [`Hyperslab::with_stride`](crate::Hyperslab::with_stride) to step by more than one element per dimension. The deprecated typed numeric region methods ([`read_f64_region`](crate::Dataset::read_f64_region) through [`read_u64_region`](crate::Dataset::read_u64_region)) read unit-stride regions from explicit `start` and `count` slices.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("matrix.h5");
# let values: Vec<f64> = (0..20).map(f64::from).collect();
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("matrix").with_data(&values).with_shape(&[4, 5]);
# builder.write(&path)?;
use hdf5_pure::{File, Hyperslab};

let file = File::open(&path)?;
let ds = file.dataset("matrix")?;

// For shape [4, 5], rows 1..3 and columns 1..4 select two rows and three columns.
let sub = ds.read_region::<f64>([1..3, 1..4])?;
assert_eq!(sub, [6.0, 7.0, 8.0, 11.0, 12.0, 13.0]);

// The same selection from dynamic start and count slices:
let same = ds.read_region::<f64>(Hyperslab::starting_at(&[1, 1]).with_count(&[2, 3]))?;
assert_eq!(same, sub);

// Every second row and every second column from [0..4, 0..5]:
let strided = ds.read_region::<f64>(Hyperslab::new([0..4, 0..5]).with_stride(&[2, 2]))?;
assert_eq!(strided, [0.0, 2.0, 4.0, 10.0, 12.0, 14.0]);
# Ok::<(), hdf5_pure::Error>(())
```

The result is packed in row-major order, with the last dimension varying fastest. The typed and string region methods decode selected elements under the same rules as their whole-dataset counterparts.

The selection's axis count and stride count must match the dataset rank (up to 32 dimensions), every range must be valid, every stride must be positive, and every axis must fit its current extent. For a zero count in any dimension, the reader returns an empty vector after checking every axis, layout consistency, and datatype compatibility. For a scalar dataspace, pass `()` (or empty slices) to read its single element. For a null dataspace, pass `()` (or empty slices) to get an empty vector. The reader rejects zero strides, mismatched stride counts, and out-of-bounds, inverted, or overflowing ranges.

Contiguous reads fetch the selected byte runs, and chunked reads decode only chunks intersecting the selected coordinates. [`Dataset::read_region`](crate::Dataset::read_region) streams unit-stride selections covering complete leading-dimension rows in bounded row windows when stored and decoded element widths match, and raw region reads covering the whole dataset use the whole-dataset read path. These methods support both buffered and streaming opens. See [`Dataset::read_region`](crate::Dataset::read_region) and [`Dataset::read_raw_region`](crate::Dataset::read_raw_region) for the full error conditions.

### Reading a row window

The whole-dataset methods above deliver every element. A **row window**, a contiguous span of leading-dimension rows, is read without materializing the rest through [`Dataset::read_rows::<T>`](crate::Dataset::read_rows), [`Dataset::read_raw_rows`](crate::Dataset::read_raw_rows), and [`Dataset::read_string_rows`](crate::Dataset::read_string_rows), each taking any `RangeBounds<u64>` such as `100..150` or `100..`. The deprecated typed numeric row helpers ([`read_f64_rows`](crate::Dataset::read_f64_rows) through [`read_u64_rows`](crate::Dataset::read_u64_rows)) take `(start_row, num_rows)` arguments. Each method decodes under the same rules as its whole-dataset form, so a window matches that whole read sliced to the same rows.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("frames.h5");
# let rows: Vec<f64> = (0..200).map(f64::from).collect();
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("frames").with_data(&rows);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open(&path)?;
let ds = file.dataset("frames")?;
let window = ds.read_rows::<f64>(100..150)?;
assert_eq!(window.len(), 50);
assert_eq!(window[0], 100.0);
# Ok::<(), hdf5_pure::Error>(())
```

Only the storage the window touches is read: a single bounded sub-read for compact and contiguous layouts, and only the chunks whose first-dimension span overlaps the window for chunked layouts, so peak memory scales with the window (plus one chunk) and is independent of the full dataset size. [`read_rows`](crate::Dataset::read_rows), [`read_raw_rows`](crate::Dataset::read_raw_rows), and [`read_string_rows`](crate::Dataset::read_string_rows) enforce strict bounds against the leading dimension without clamping, returning [`FormatError::RegionOutOfBounds`](crate::FormatError::RegionOutOfBounds) or [`FormatError::InvalidRegionRange`](crate::FormatError::InvalidRegionRange) through [`Error::Format`](crate::Error::Format) for out-of-bounds, inverted, or overflowing ranges. The deprecated typed numeric row helpers ([`read_f64_rows`](crate::Dataset::read_f64_rows) through [`read_u64_rows`](crate::Dataset::read_u64_rows)) clamp the window to the leading dimension. Variable-length strings keep the memory bound too: [`read_string_rows`](crate::Dataset::read_string_rows) resolves only the window's heap references, and [`read_raw_rows`](crate::Dataset::read_raw_rows) reads those fixed-size references like any other element.

Combined with a [streaming open](crate::_guide::streaming#reading-a-large-dataset-a-window-at-a-time), this reads a dataset too large to hold in memory a fixed number of rows at a time.

### Datasets with unwritten storage

HDF5 allocates a dataset's storage lazily, so a dataset can exist with a shape and nothing behind it: created and never written, or written in part, which leaves some chunks of a chunked dataset allocated and others not. A read of those regions returns the dataset's **fill value**, the value [`with_fill_value`](crate::DatasetBuilder::with_fill_value) set, or the type's zero when none was set. libhdf5 does the same, so a dataset another tool created and has not filled in yet returns a full-size array of its fill value.

[`Dataset::fill_value::<T>()`](crate::Dataset::fill_value) reports the value itself, returning `None` when the dataset uses the library default.

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("schema.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("pending").with_data(&[1.0, 2.0]).with_fill_value(-1.0_f64);
# builder.create_dataset("plain").with_data(&[1.0, 2.0]);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open(&path)?;
assert_eq!(file.dataset("pending")?.fill_value::<f64>()?, Some(-1.0));
assert_eq!(file.dataset("plain")?.fill_value::<f64>()?, None);
# Ok::<(), hdf5_pure::Error>(())
```

## Navigating groups and attributes

[`File::root()`](crate::File::root) returns the root [`Group`](crate::Group), and [`File::group(path)`](crate::File::group) resolves a subgroup by path. A [`Group`](crate::Group) lists its children with [`groups()`](crate::Group::groups) and [`datasets()`](crate::Group::datasets) (each returning `Vec<String>` of names), opens a child dataset with [`dataset(name)`](crate::Group::dataset), and opens a child subgroup with [`group(name)`](crate::Group::group).

[`iter_groups()`](crate::Group::iter_groups) and [`iter_datasets()`](crate::Group::iter_datasets) walk the members, yielding `(String, Group)` and `(String, Dataset)` pairs and enumerating the group once for the whole walk. They are for taking every member: reaching one you can already name stays cheaper through [`dataset(name)`](crate::Group::dataset).

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# let sensors = builder.create_group("sensors");
# sensors.create_dataset("pressure").with_data(&[101.3_f32, 101.5]);
# builder.write(&path)?;
use hdf5_pure::File;

let file = File::open(&path)?;

let sensors = file.group("sensors")?;
println!("child groups: {:?}", sensors.groups()?);
println!("datasets:     {:?}", sensors.datasets()?);

let pressure = sensors.dataset("pressure")?;
# assert_eq!(pressure.read::<f32>()?, vec![101.3, 101.5]);
# Ok::<(), hdf5_pure::Error>(())
```

A single attribute is opened by name with [`attr(name)`](crate::Group::attr), and all attributes on a [`Group`](crate::Group) or [`Dataset`](crate::Dataset) are iterated lazily with [`attrs()`](crate::Group::attrs) and [`attrs_in_order(order)`](crate::Group::attrs_in_order), which return an [`Attrs`](crate::Attrs) iterator yielding [`Attribute`](crate::Attribute) handles:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature")
#     .with_data(&[22.5])
#     .set_attr("unit", AttrValue::AsciiString("degC".into()));
# builder.set_attr("version", AttrValue::I64(2));
# builder.write(&path)?;
use hdf5_pure::{AttrValue, File};

let file = File::open(&path)?;

let root_version = file
    .root()
    .attr("version")?
    .map(|attr| attr.value())
    .transpose()?;
println!("version: {root_version:?}");  // Some(I64(2))

let ds = file.dataset("temperature")?;
for attr in ds.attrs()? {
    let attr = attr?;
    println!("{}: {:?}", attr.name(), attr.value()?);
}
# assert_eq!(root_version, Some(AttrValue::I64(2)));
# assert_eq!(ds.attr("unit")?.unwrap().value()?, AttrValue::AsciiString("degC".into()));
# Ok::<(), hdf5_pure::Error>(())
```

The full [`AttrValue`](crate::AttrValue) set and the writing patterns are in the groups and attributes guide. Attributes read identically on every backend, a [streaming open](crate::_guide::streaming) included.

## Inspecting a file

Two free functions check whether bytes or a path look like an HDF5 file without fully opening it:

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5]);
# builder.write(&path)?;
# let bytes = std::fs::read(&path)?;
use hdf5_pure::{is_hdf5, is_hdf5_bytes};

let on_disk: bool = is_hdf5(&path)?;  // io::Result<bool>
let in_memory: bool = is_hdf5_bytes(&bytes);
# assert!(on_disk && in_memory);
# Ok::<(), hdf5_pure::Error>(())
```

[`File::superblock`](crate::File::superblock) returns the decoded [`Superblock`](crate::Superblock).
Its accessors return the version as [`SuperblockVersion`](crate::SuperblockVersion), the address
and length widths as [`OffsetWidth`](crate::OffsetWidth) and
[`LengthWidth`](crate::LengthWidth), and the encoded base and end-of-file addresses as
[`BaseAddress`](crate::BaseAddress) and [`EofAddress`](crate::EofAddress).
The reader preserves every consistency flag bit in
[`SuperblockStatusFlags`](crate::SuperblockStatusFlags), including reserved bits and an SWMR
write mark without a write mark.

An open [`File`](crate::File) reports its size and the format version it requires:

| Method | Returns |
|---|---|
| [`File::file_size()`](crate::File::file_size) | `u64` total byte length |
| [`File::libver_bound()`](crate::File::libver_bound) | [`LibVer`](crate::LibVer) low bound implied by the superblock version |

[`libver_bound()`](crate::File::libver_bound) returns the minimum library version needed to read the file, derived from its superblock version. `H5Fget_libver_bounds` reports the same low bound. The [`LibVer`](crate::LibVer) enum lists the release boundaries at which the on-disk format changed:

| Variant | HDF5 release |
|---|---|
| [`LibVer::Earliest`](crate::LibVer::Earliest) | 1.0+ (version 0/1 superblock, v1 symbol-table groups) |
| [`LibVer::V18`](crate::LibVer::V18) | 1.8 (version 2 superblock, new-style object headers) |
| [`LibVer::V110`](crate::LibVer::V110) | 1.10 (version 3 superblock, SWMR, extensible/fixed array indices) |
| [`LibVer::V112`](crate::LibVer::V112) | 1.12 |
| [`LibVer::V114`](crate::LibVer::V114) | 1.14 |
| [`LibVer::V200`](crate::LibVer::V200) | 2.0 (native complex datatype), the value of [`LibVer::LATEST`](crate::LibVer::LATEST) |

[`libver_bound()`](crate::File::libver_bound) never returns [`V112`](crate::LibVer::V112), [`V114`](crate::LibVer::V114) or [`V200`](crate::LibVer::V200): it derives from the superblock version, whose newest value is the version 3 of HDF5 1.10, so it caps at [`V110`](crate::LibVer::V110). They still matter to [`with_libver_bounds`](crate::FileBuilder::with_libver_bounds), where the writer writes the 1.10 format, the newest it emits, for a lower bound of [`V112`](crate::LibVer::V112), [`V114`](crate::LibVer::V114) or [`LATEST`](crate::LibVer::LATEST), and allows native complex datatypes under an upper bound of [`V200`](crate::LibVer::V200).

```rust
# let dir = tempfile::tempdir()?;
# let path = dir.path().join("output.h5");
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("temperature").with_data(&[22.5]);
# builder.write(&path)?;
use hdf5_pure::{File, LibVer};

let file = File::open(&path)?;
println!("{} bytes", file.file_size());
assert_eq!(file.libver_bound(), LibVer::V110);  // this crate's writer output
# Ok::<(), hdf5_pure::Error>(())
```
