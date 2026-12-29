<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="artwork/hdf5-pure-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="artwork/hdf5-pure-logo-light.svg" />
    <img alt="hdf5-pure" src="artwork/hdf5-pure-logo-light.svg" width="380" />
  </picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/hdf5-pure"><img src="https://img.shields.io/crates/v/hdf5-pure.svg" alt="crates.io" /></a>
  <a href="https://crates.io/crates/hdf5-pure"><img src="https://img.shields.io/crates/d/hdf5-pure" alt="downloads" /></a>
  <a href="https://docs.rs/hdf5-pure"><img src="https://img.shields.io/docsrs/hdf5-pure" alt="docs.rs" /></a>
  <a href="https://github.com/hdf5-pure/hdf5-pure/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/hdf5-pure/hdf5-pure/ci.yml?branch=master&label=CI" alt="CI" /></a>
  <a href="https://github.com/hdf5-pure/hdf5-pure/actions/workflows/interop.yml"><img src="https://img.shields.io/github/actions/workflow/status/hdf5-pure/hdf5-pure/interop.yml?branch=master&label=Interop" alt="Interop" /></a>
  <a href="https://app.codecov.io/gh/hdf5-pure/hdf5-pure"><img src="https://img.shields.io/codecov/c/github/hdf5-pure/hdf5-pure" alt="coverage" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/crates/msrv/hdf5-pure" alt="MSRV" /></a>
  <a href="#license"><img src="https://img.shields.io/crates/l/hdf5-pure" alt="License" /></a>
</p>

A pure-Rust implementation of HDF5 that reads, writes, and edits files in place, with no C
dependencies.

Try it in the browser with the [hdf5-pure web viewer](https://hdf5-pure.github.io/hdf5-pure-web/),
which runs the WebAssembly build.

hdf5-pure is sponsored by [Rerun](https://rerun.com) and [Connected Cars](https://connectedcars.io),
and runs in production on millions of devices.

> [!NOTE]
> Compatible with HDF5 1.8, 1.10, 1.12, 1.14, and 2.x. Checked in CI against `libhdf5`. See the
> [HDF5 compatibility matrix](docs/guide/compatibility.md) for feature-level
> read and write support.

> [!WARNING]
> Other Rust HDF5 implementations claim compatibility and data safety that they do not deliver.
> They overlook requirements of the HDF5 specification on filters, chunk storage, fill values and
> message flags, including flags that oblige a reader to reject what it does not support. Their
> tests pass on ordinary files written by libhdf5, while other files silently read back wrong
> values.
>
> hdf5-pure implements these requirements and checks values, metadata and file layouts against
> libhdf5 in CI.

## Features

- **[In-place editing](docs/guide/editing.md)** with staged commits, dataset overwrites, attribute
  updates, object creation and deletion, and copying within or between files. Eligible files support
  bounded-memory editing.
- **Crash-safe commits.** An edit's content is written before the superblock points at it, so an
  interrupted commit leaves the file in its previous state or its new one.
- **[SWMR](docs/guide/swmr.md)** for concurrent readers following an append-only writer, interoperable
  with libhdf5 and h5py. Writing supports unfiltered, chunk-aligned appends to 1-D unlimited datasets.
- **MATLAB v7.3 `.mat` files** with serde-based reading and writing of matrices, structs, cell arrays
  and complex values, alongside lower-level MATLAB convention helpers.
- **[Appending](docs/guide/editing.md#appending-to-an-unlimited-dataset)** with immediate, staged
  and buffered writes to growing datasets.
- **[Repacking](docs/guide/repack.md)** to compact files, omit selected objects, choose output
  allocation settings and preserve eligible compressed chunks without recompression.
- **[File-space management](docs/guide/file-space.md)** with configurable allocation strategies,
  persistent free-space reuse and inspection.
- **[Streaming and partial reads](docs/guide/streaming.md)** with on-demand I/O, custom sources,
  row windows and multidimensional region selection.
- **[Configurable caching](docs/guide/streaming.md)** for metadata, decoded chunks and parsed chunk
  indexes, with memory budgets and statistics.
- **Read and write HDF5** datasets, groups, attributes and nested hierarchies, with contiguous
  and chunked dataset storage.
- **Typed data** with numeric conversions, compound types, enumerations, array types, variable-length
  strings and complex datasets represented as compound `{real, imag}` values. Optional `ndarray`
  integration provides N-dimensional array I/O.
- **[Filters](docs/guide/compression.md)** including Deflate, shuffle, Fletcher32, LZF, scale-offset
  and optional ZFP.
- **Content verification** with SHA-256 hashes and creator metadata through the optional `provenance`
  feature.
- **No C dependencies** with WebAssembly support and portable in-memory and custom-source I/O on
  bare-metal targets through `no_std` with `alloc`.

## Examples

Runnable, self-checking examples live in [`examples/`](examples). The table highlights common workflows. See the directory for the complete set. Run any with `cargo run --example <name>`:

| Example                 | What it shows                                                            |
| ----------------------- | ------------------------------------------------------------------------ |
| `quickstart`            | Build a file in memory and read it back                                  |
| `generic_io`            | Read/write generically over the element type (`with_data` / `read::<T>`) |
| `groups_and_attributes` | Nested groups and attributes of several types                            |
| `compression`           | Deflate, shuffle, scale-offset, and LZF filters                          |
| `compound_types`        | Compound (struct-like) records and complex numbers                       |
| `ndarray_io`            | N-dimensional array I/O (needs `--features ndarray`)                     |
| `edit_in_place`         | Add, copy, and delete objects with `File::open_rw`                       |
| `repack`                | Shrink a file and drop objects with `repack`                             |
| `swmr`                  | Single-writer / multiple-reader append and refresh                       |
| `file_space`            | File-space strategy and persistent free-space reuse across sessions      |

The `matlab_fixtures` example in `crates/hdf5-pure-mat/examples/` (run with `cargo run -p hdf5-pure-mat --example matlab_fixtures --features fs,serde`) writes `.mat` v7.3 files for verification in MATLAB and Octave.

## Installation

```console
$ cargo add hdf5-pure
```

The default features, `std` and `deflate`, enable filesystem and `std::io` APIs and Deflate
compression. The [Cargo features](#cargo-features) section lists
the others, and the [changelog](CHANGELOG.md) records the changes in each release.

For WebAssembly, keep the default features and add the target:

```console
$ cargo build --target wasm32-unknown-unknown
```

A WASM build uses the in-memory API: `FileBuilder::finish` serializes the file into a `Vec<u8>` and `File::from_bytes` parses one.

## Quick start

### Writing

```rust,no_run
use hdf5_pure::{FileBuilder, AttrValue};

let mut builder = FileBuilder::new();
builder.create_dataset("temperature")
    .with_data(&[22.5, 23.1, 21.8])
    .with_shape(&[3]);

let mut grp = builder.create_group("sensors");
grp.create_dataset("pressure").with_data(&[101.3_f32, 101.5]);
grp.set_attr("location", AttrValue::AsciiString("lab_a".into()));
builder.add_group(grp.finish());

builder.set_attr("version", AttrValue::I64(2));

builder.write("output.h5").unwrap();
```

### Reading

```rust,no_run
use hdf5_pure::File;

let file = File::open("output.h5").unwrap();
let ds = file.dataset("temperature").unwrap();

println!("shape: {:?}", ds.shape().unwrap());    // [3]
println!("data:  {:?}", ds.read::<f64>().unwrap());  // [22.5, 23.1, 21.8]

let attrs = file.root().attrs().unwrap();
println!("version: {:?}", attrs.get("version"));  // Some(I64(2))
```

### Generic over the element type

`DatasetBuilder::with_data(&[T])` and `Dataset::read::<T>()` let code work over the
numeric scalar, fixed byte-array, and `FixedAscii` string types through the sealed `H5Element`
trait. Numeric reads can lose precision during conversion. Byte arrays and ASCII strings require
compatible datatypes and matching widths.

See the [generic element I/O guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/generic_io/index.html)
for supported element types, coercion behavior, and examples.

### Editing in place

`File::open_rw` opens an existing file for staged object edits and dataset appends without
rewriting the file from scratch. It uses bounded positioned I/O without buffering the whole
file in memory. It holds an exclusive OS lock, so it fails while `File::open` has the file open,
and `File::open` fails while the file is being edited. To do both, read through the editing `File`.

```rust,no_run
use hdf5_pure::File;

let file = File::open_rw("output.h5").unwrap();
let root = file.root();

let run2 = root.create_group("run2").unwrap();
run2.create_dataset("signal", |b| { b.with_data(&[1.0, 2.0, 3.0]); }).unwrap();
file.copy("temperature", "temperature_backup").unwrap();
root.delete("sensors/pressure").unwrap();

file.commit().unwrap();
```

The [editing guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/editing/index.html)
covers memory bounds, append modes, durability, locking, space reuse, and format-specific
rules. See the [compatibility matrix](docs/guide/compatibility.md) for the exact support status of
on-disk structures such as dense storage and chunk indexes.

### Reclaiming space (`repack`)

Deleting objects can make their storage reusable without making the file itself smaller.
`repack` writes the surviving objects into a fresh compact file, optionally dropping paths.

```rust,no_run
use hdf5_pure::{repack, RepackOptions};

let options = RepackOptions::new()
    .drop_path("scratch")
    .drop_path("runs/aborted");
repack("input.h5", "compact.h5", &options).unwrap();
```

The [repack guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/repack/index.html)
documents the fidelity guarantee, verbatim chunk-copy path, re-encoding fallbacks, reference
handling, and the cases that are rejected.

### File-space management

`FileSpaceSettings` combines the allocation strategy, persistence choice, free-space threshold,
and checked page size. Apply it with `FileBuilder::with_file_space_settings` or through
`FileCreateProperties`. Unset settings omit the File Space Info message, while an explicit default
value records it. `File::file_space_settings` reads the recorded configuration and reports
malformed metadata as an error.

Persistent paged files support staged edits. Immediate appends also require a file without a
userblock. Nonpersistent paged files support eligible staged edits through bounded positioned
I/O and reject immediate appends.

See the [file-space guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/file_space/index.html)
for strategy semantics, persisted free-space reuse, paged files, and editing behavior.

### Streaming large files

`File::open` reads metadata and dataset storage on demand with positioned I/O without buffering
the whole file in memory. It holds a shared OS lock until the last handle is dropped, so drop every
handle before editing or overwriting the file. Use `File::open_with_options` to set metadata and
chunk cache budgets.

```rust,no_run
use hdf5_pure::{File, FileAccessProperties, MetadataCacheConfig};

let access = FileAccessProperties::new()
    .with_metadata_cache(MetadataCacheConfig::new(8 * 1024 * 1024));
let file = File::open_with_options("huge.h5", access).unwrap();
let values = file.dataset("signal").unwrap().read::<f64>().unwrap();
```

The [streaming guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/streaming/index.html)
covers row-window reads, cache budgets, caller-supplied `Source` implementations, and the
bounded-memory read/write paths.

### In-memory (WASM)

```rust
use hdf5_pure::FileBuilder;

let mut builder = FileBuilder::new();
builder.create_dataset("x").with_data(&[1.0, 2.0]);

let bytes: Vec<u8> = builder.finish().unwrap();
```

### N-dimensional arrays (`ndarray` feature)

The `ndarray` feature adds rank-generic dataset I/O through the `ndarray` crate:

```rust
use hdf5_pure::{File, FileBuilder};
use ndarray::{array, Array2};

let a: Array2<f64> = array![[1.0, 2.0], [3.0, 4.0]];
let mut builder = FileBuilder::new();
builder.create_dataset("m").with_ndarray(&a);
let file = File::from_bytes(builder.finish().unwrap()).unwrap();
let back: Array2<f64> = file.dataset("m").unwrap().read_array().unwrap();
assert_eq!(a, back);
```

See the [N-dimensional array guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/ndarray/index.html)
for feature setup, memory order, dynamic-rank reads, and compression.

## SWMR (single writer, multiple readers)

SWMR lets one process append to an unlimited dataset while other processes follow it with
refreshing reads. It works with the reference HDF5 C library and h5py.

See the [SWMR guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/swmr/index.html) for dataset
layout requirements, writer and reader usage, durability, crash recovery, and the exact supported
subset. The [compatibility matrix](docs/guide/compatibility.md) records the support status.

## Supported data types

### Datasets

| Method                                                                                                  | HDF5 type                                 |
| ------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| `with_data` (`f32`, `f64`, signed and unsigned 8/16/32/64-bit integers, `[u8; N]`, and `FixedAscii<N>`) | Inferred from the element type            |
| `with_complex32_data`                                                                                   | Compound `{real: f32, imag: f32}`         |
| `with_complex64_data`                                                                                   | Compound `{real: f64, imag: f64}`         |
| `with_compound_data`                                                                                    | Arbitrary compound types                  |
| `with_compound_values`                                                                                  | Safely encoded compound values and tuples |
| `with_enum_i32_data` / `with_enum_u8_data`                                                              | Enumeration types                         |
| `with_array_data`                                                                                       | Fixed-size array types                    |
| `with_path_references`                                                                                  | Object references (resolved by path)      |
| `with_data` / `with_raw_data` with no elements, and `with_shape`                                        | Empty datasets                            |

### Compound types

Compound records, complex-number helpers, enumerations, fixed-size arrays, and object references
have dedicated builders and readers. See the [compound types guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/compound_types/index.html)
for layouts, tuple helpers, complex values, enumerations, arrays, and references.

### Variable-length string reads

`Dataset::read_string` reads fixed- and variable-length HDF5 string datasets. For large
variable-length datasets, the API also supports measuring payload size, applying allocation
limits, and visiting values one at a time.

See the [variable-length string guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/vlen_strings/index.html)
for the bounded and streaming read APIs.

### Attributes

| Variant                                                   | HDF5 encoding                                                  |
| --------------------------------------------------------- | -------------------------------------------------------------- |
| `AttrValue::F32` / `F64` (+ `…Array`)                     | Float scalar/array, at that width                              |
| `AttrValue::I8` / `I16` / `I32` / `I64` (+ `…Array`)      | Signed integer scalar/array, at that width                     |
| `AttrValue::U8` / `U16` / `U32` / `U64` (+ `…Array`)      | Unsigned integer scalar/array, at that width                   |
| `AttrValue::String` / `StringArray`                       | UTF-8 null-padded string                                       |
| `AttrValue::AsciiString`                                  | Fixed-length ASCII string                                      |
| `AttrValue::VarLenString` / `VarLenStringArray`           | Variable-length UTF-8 string, scalar or array (global heap)    |
| `AttrValue::VarLenAsciiString` / `VarLenAsciiStringArray` | The same, with `CSET = ASCII`                                  |
| `AttrValue::VarLenAsciiCharArray`                         | MATLAB's VLEN sequence of one-byte ASCII strings (global heap) |

## Compression

Dataset filters include Deflate, shuffle, Fletcher32, LZF, scale-offset, and optional ZFP.
Filters operate on chunked storage. Reads decode the configured pipeline automatically.

```rust
use hdf5_pure::{DeflateLevel, FileBuilder};

let data: Vec<f64> = (0..1000).map(|i| f64::from(i).sin()).collect();
let mut builder = FileBuilder::new();
builder.create_dataset("compressed")
    .with_data(&data)
    .with_chunks(&[100])
    .with_shuffle()
    .with_deflate(DeflateLevel::Six);
let bytes = builder.finish().unwrap();
```

See the [compression guide](https://docs.rs/hdf5-pure/latest/hdf5_pure/_guide/compression/index.html)
for filter semantics, chaining rules, scale-offset and ZFP behavior, feature flags, and
interoperability.

## Userblock (MATLAB v7.3)

With the `mat` feature, `hdf5_pure::mat::userblock` builds and verifies the 512-byte MAT v7.3
userblock header:

```rust
use hdf5_pure::{FileBuilder, UserblockSize};
use hdf5_pure::mat::userblock;

let mut builder = FileBuilder::new();
builder.with_userblock(UserblockSize::MIN);
builder.with_userblock_content(&userblock::header_block(userblock::DEFAULT_DESCRIPTION));
builder.create_dataset("data").with_data(&[1.0]);

let bytes = builder.finish().unwrap();
```

## MATLAB struct pattern

```rust
use hdf5_pure::{FileBuilder, AttrValue};

let mut builder = FileBuilder::new();
let mut grp = builder.create_group("my_struct");

let mut fields = Vec::new();
for (name, data) in [("x", vec![1.0, 2.0]), ("y", vec![3.0, 4.0])] {
    fields.push(name.to_string());
    grp.create_dataset(name).with_data(&data)
        .set_attr("MATLAB_class", AttrValue::AsciiString("double".into()));
}

grp.set_attr("MATLAB_class", AttrValue::AsciiString("struct".into()));
grp.set_attr("MATLAB_fields", AttrValue::VarLenAsciiCharArray(fields));
builder.add_group(grp.finish());
```

## MATLAB v7.3 `.mat` via serde

With the `mat` and `serde` features, Rust structs can be serialized directly to `.mat`
v7.3 files and back (`mat::to_file` and `mat::from_file` also require `std`, while
`mat::to_bytes` and `mat::from_bytes` work in `no_std` builds with `alloc`):

> These files are written in the HDF5 1.8 on-disk format, which every MATLAB
> release can open. A version 3 superblock is an HDF5 1.10 addition, and MATLAB
> used HDF5 1.8.12 before R2021b, so the newer format is unreadable there. Call
> `mat::Options::new().with_libver(LibVer::V110)` to opt into it, which compression
> requires. See the [`mat` module](https://docs.rs/hdf5-pure/latest/hdf5_pure/mat/).

```rust,no_run
use hdf5_pure::mat::{self, Complex64, Matrix};
use serde::{Serialize, Deserialize};

#[derive(Serialize, Deserialize, PartialEq, Debug)]
struct Experiment {
    name: String,
    trial: u32,
    samples: Vec<f64>,
    data: Matrix<f64>,
    waveform: Vec<Complex64>,
    config: Config,
}

#[derive(Serialize, Deserialize, PartialEq, Debug)]
struct Config { threshold: f64, tag: String }

let e = Experiment {
    name: "run1".into(), trial: 3,
    samples: vec![1.0, 2.0, 3.0],
    data: Matrix::from_row_major(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    waveform: vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)],
    config: Config { threshold: 0.5, tag: "prod".into() },
};

mat::to_file(&e, "experiment.mat").unwrap();
let back: Experiment = mat::from_file("experiment.mat").unwrap();
assert_eq!(back, e);
```

The top-level value must be a struct or a `HashMap<String, _>`, and each field becomes a MATLAB
variable. Mapping:

| Rust                                                    | HDF5 / MATLAB encoding                                                                                                      |
| ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `f64`, `f32`, `i*`, `u*`                                | scalar dataset `[1,1]`, `MATLAB_class = "double"` / `"single"` / `"int*"` / `"uint*"`                                       |
| `bool`                                                  | `uint8` scalar, `MATLAB_class = "logical"`                                                                                  |
| `String` / `&str`                                       | `uint16` `[1, N]` UTF-16LE, `MATLAB_class = "char"`                                                                         |
| `Vec<T>` of numeric `T`                                 | MATLAB `[N, 1]` column vector (HDF5 shape `[1, N]`) - `OneDimensionalMode::RowVector` makes it a MATLAB `[1, N]` row        |
| `Matrix<T>` or `Vec<Vec<T>>` of same length             | column-major 2-D dataset, HDF5 shape `[cols, rows]`                                                                         |
| `Complex64` / `Complex32` / `ComplexI16` / …            | compound `{real, imag}` dataset, `MATLAB_class` = the _component_ class                                                     |
| nested struct                                           | HDF5 group with `MATLAB_class = "struct"`, `MATLAB_fields`                                                                  |
| `Option<T>` (struct field)                              | `struct([])` if `None`, `NullPolicy::Omit` drops the field instead, `NullPolicy::Error` rejects it                          |
| `()`, unit struct, `serde_json::Value::Null`            | same as `None`, through `NullPolicy`                                                                                        |
| `None` / `()` / `Null` at the **root**                  | a valid file with no variables, byte-identical to what an empty root map writes, only `NullPolicy::Error` rejects it        |
| unit enum variant                                       | UTF-16 char dataset holding the variant name. `UnitVariantEncoding::Index` writes the declaration index as `uint32` instead |
| empty `Vec<T>`                                          | empty `double` (`[]`). `EmptySequencePolicy::Cell` writes `{}` instead                                                      |
| `Vec<Struct>` / `Vec<Option<T>>` / ragged `Vec<Vec<T>>` | cell array (`MATLAB_class = "cell"`, object references into `#refs#`). `None` slots become `struct([])`                     |

### Cell array pattern

Sequences that don't unify into a numeric matrix lower to a MATLAB cell array. Each element is interned under the conventional `#refs#` group and the parent dataset stores object references.

```rust
use serde::{Serialize, Deserialize};

#[derive(Serialize, Deserialize)]
struct Point { x: f64, y: f64 }

#[derive(Serialize, Deserialize)]
struct Capture {
    /// A cell array of structs.
    path: Vec<Point>,
    /// A cell array in which each `None` becomes `struct([])`.
    optionals: Vec<Option<Point>>,
    /// A cell array of cell arrays, one per row of records.
    grid: Vec<Vec<Option<Point>>>,
    /// Rows of different lengths also become a cell array.
    ragged: Vec<Vec<f64>>,
}
```

In MATLAB this loads as `iscell(path) == true`, `path{1}.x`, etc. Empty `None` slots load as `struct([])` (`isempty(fieldnames(...))`).

**Reader compatibility.** Cell arrays load correctly in MATLAB, libmatio (reference C library), Julia's `MAT.jl`, and Python via `pymatreader` / `hdf5storage`. GNU Octave 11's `load` does not yet follow object references for v7.3 cells (warns "unknown datatype"). Load such files with one of the readers above.

Reading provides `MatDatetime`, `MatDuration`, `MatCategorical`, `MatEnum`, `MatTable` and
`MatTimetable` views. MATLAB `containers.Map` values deserialize into Rust maps. Other opaque
classes retain their raw property maps.

Not supported for _writing_: non-unit enum variants, MATLAB objects (`classdef`),
datetime / duration / categorical types.

## Cargo features

The default feature set is `std` and `deflate`. Optional features are
`mat`, `serde`, `num-complex`, `fast-deflate`, `ndarray`, `provenance`, and `zfp`. The
[Cargo features section of the crate documentation](https://docs.rs/hdf5-pure/latest/hdf5_pure/#cargo-features)
is the canonical description of what each feature enables and which dependencies or other
features it implies.

For bare-metal `no_std`, disable default features:

```console
$ cargo add hdf5-pure --no-default-features
```

A `no_std` build with `alloc` exposes the portable `File`, `FileBuilder`, `Source`, and builder
APIs (`File::from_bytes`, `File::from_source`, `FileBuilder::finish`, `DatasetDataProducer`).
The `deflate`, `mat`, `serde`, `num-complex`, `provenance`, and `zfp` features also build without
`std`. Filesystem paths, in-place editing, `std::io` adapters, `repack`, and the writer and file
entry points of `mat` require `std`.

## Limitations

Unsupported and partially supported HDF5 file-format features are listed in the [HDF5 compatibility matrix](docs/guide/compatibility.md). Operations that cannot preserve data faithfully return a typed error.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The [AI policy](AI_POLICY.md) and the [code style](CODE_STYLE.md) apply to every contribution.

## History

Stephen Berry started hdf5-pure and developed it into a library that read and wrote most HDF5
files, then transferred the project to Marc König. Marc is a long-time HDF5 user and a contributor
to [hdf5-rust](https://github.com/metno/hdf5-rust) (`hdf5-metno`), and maintains hdf5-pure today.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

### Third-party code

- The scale-offset filter in `crates/hdf5-pure-filter/src/scaleoffset/mod.rs` is a port of `H5Zscaleoffset.c` from the HDF5 library, which The HDF Group licenses under the BSD 3-Clause license in [LICENSE-HDF5](LICENSE-HDF5). The crosscheck tests build that library to compare against, and nothing of it ships in the crate.
- The ZFP codec in `crates/hdf5-pure-filter/src/zfp.rs` is a port of the reference implementation by
  Lawrence Livermore National Security, LLC, under the BSD 3-Clause license in
  [LICENSE-ZFP](LICENSE-ZFP).
- The metadata checksum in `crates/hdf5-pure-format/src/checksum.rs` is Bob Jenkins' public-domain lookup3 hash.
- The HDF5 format parsing and low-level I/O modules are derived from rustyhdf5 by the RustyStack project, MIT licensed.
