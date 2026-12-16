`hdf5-pure` is pure Rust with no C dependencies and no build-time linkage to
libhdf5. It compiles to WebAssembly, it compiles for `no_std` targets with
`alloc`, and it writes the standard on-disk format, which the reference HDF5 C
library, `h5py` and MATLAB read. This page covers all three, including which
capabilities `std` gates.

## WebAssembly

`hdf5-pure` builds for `wasm32-unknown-unknown` with no extra toolchain. The
Rust `std` library is available on that target, so a WASM build can keep the
default features, including pure-Rust `deflate`. Disabling `std` keeps the
portable [`File`](crate::File) and [`FileBuilder`](crate::FileBuilder) APIs
(and in-memory [`mat`](crate::mat) operations when `mat` is enabled) and omits
filesystem and `std::io` entry points and [`repack`](crate::repack()).

```console
$ rustup target add wasm32-unknown-unknown
$ cargo build --target wasm32-unknown-unknown
```

In the browser the in-memory path is the one to use, since a browser has no
filesystem: [`FileBuilder::finish`](crate::FileBuilder::finish) returns the
complete file as a `Vec<u8>` to hand to JavaScript, and
[`File::from_bytes`](crate::File::from_bytes) parses the bytes that come back.
CI runs this round trip on `wasm32-unknown-unknown` under Node.

`just portability::check-wasm` checks compilation and lints the separate WASM
suite. `just portability::test-wasm` executes it under Node, with the
`wasm-bindgen-test-runner` version pinned by `Cargo.lock`.

```rust
use hdf5_pure::FileBuilder;

let mut builder = FileBuilder::new();
builder.create_dataset("x").with_f64_data(&[1.0, 2.0]);

let bytes: Vec<u8> = builder.finish()?; // in memory, no filesystem
# assert!(hdf5_pure::is_hdf5_bytes(&bytes));
# Ok::<(), hdf5_pure::Error>(())
```

Reading is symmetric:

```rust
# let mut builder = hdf5_pure::FileBuilder::new();
# builder.create_dataset("x").with_f64_data(&[1.0, 2.0]);
# let bytes = builder.finish()?;
use hdf5_pure::File;

let file = File::from_bytes(bytes)?;
let values = file.dataset("x")?.read_f64()?;
# assert_eq!(values, vec![1.0, 2.0]);
# Ok::<(), hdf5_pure::Error>(())
```

The path-based entry points ([`File::open`](crate::File::open),
[`FileBuilder::write`](crate::FileBuilder::write),
[`File::open_rw`](crate::File::open_rw),
[`File::open_swmr_writer`](crate::File::open_swmr_writer)) compile for WASM, and
in the browser they have no filesystem to reach at runtime. WASM code is built
around [`finish`](crate::FileBuilder::finish) and
[`from_bytes`](crate::File::from_bytes).

[`from_bytes`](crate::File::from_bytes) needs the whole file in memory, and a
large file does not fit. Where the host can serve byte ranges, through a `fetch`
with a `Range` header or a WASI import, implement [`Source`](crate::Source) over
it and open the file with [`File::from_source`](crate::File::from_source):
metadata and chunks are then read on demand, and peak memory tracks what the
reader took. See [Streaming large
files](crate::_guide::streaming#streaming-from-something-that-is-not-a-path).

Trimming the build: `deflate` is on by default, and its backend is pure Rust, so
it compiles to WASM. A build that handles only uncompressed datasets drops it
with `default-features = false`, adding `std` only if it needs `std::io`
adapters, filesystem entry points, or [`repack`](crate::repack()).

## `no_std` with `alloc`

With the default features off, the crate is `#![no_std]` and relies on `alloc`
alone: it allocates `Vec`s and similar without a system call. It compiles for
freestanding targets, and CI builds `thumbv7em-none-eabi` to keep that honest.

A `no_std` build (`--no-default-features`) exposes the portable reader, writer,
and format surface: [`File`](crate::File) ([`File::from_bytes`](crate::File::from_bytes)
and [`File::from_source`](crate::File::from_source)),
[`Group`](crate::Group), [`Dataset`](crate::Dataset), [`Source`](crate::Source),
[`FileBuilder`](crate::FileBuilder) ([`FileBuilder::finish`](crate::FileBuilder::finish)),
[`DatasetBuilder`](crate::DatasetBuilder), [`GroupBuilder`](crate::GroupBuilder),
[`DatasetDataProducer`](crate::DatasetDataProducer),
[`DatasetBlock`](crate::DatasetBlock), [`H5Element`](crate::H5Element),
[`ScaleOffset`](crate::ScaleOffset), [`ZfpRate`](crate::ZfpRate), the scalar datatype constructors
([`Datatype::f64`](crate::Datatype::f64) and its siblings), and the format
primitives. Six public features also build without `std`:

- `deflate`: Deflate compression and decompression through
  [`DatasetBuilder::with_deflate`](crate::DatasetBuilder::with_deflate),
  [`DeflateLevel`](crate::DeflateLevel), and the reader
- `mat`: in-memory MATLAB v7.3 conventions, builders, and block producers
  through [`mat::MatBuilder`](crate::mat::MatBuilder),
  [`mat::DataProducer`](crate::mat::DataProducer), and
  [`mat::userblock`](crate::mat::userblock)
- `serde`: `serde` support for [`LibVer`](crate::LibVer) and, with `mat`,
  in-memory `.mat` serialization and deserialization through
  [`mat::to_bytes`](crate::mat::to_bytes) and
  [`mat::from_bytes`](crate::mat::from_bytes)
- `num-complex`: [`mat::ComplexElement`](crate::mat::ComplexElement)
  implementations for `num_complex::Complex<T>` (implies `mat` and `serde`)
- `provenance`: SHA-256 dataset verification through
  [`DatasetBuilder::with_provenance`](crate::DatasetBuilder::with_provenance),
  [`Dataset::verify_provenance`](crate::Dataset::verify_provenance), and
  [`VerifyResult`](crate::VerifyResult)
- `zfp`: ZFP compression and decompression through
  [`DatasetBuilder::with_zfp`](crate::DatasetBuilder::with_zfp) and the reader

The `std` feature gates filesystem paths, in-place editing, `std::io` adapters
([`FileBuilder::finish_to`](crate::FileBuilder::finish_to),
[`ReadSeekSource`](crate::ReadSeekSource),
[`repack_into`](crate::repack_into)), [`repack`](crate::repack()),
[`is_hdf5`](crate::is_hdf5), and the `std::io` and file entry points of
[`mat`](crate::mat)
([`MatBuilder::finish_to`](crate::mat::MatBuilder::finish_to),
[`MatBuilder::write`](crate::mat::MatBuilder::write),
[`mat::to_writer`](crate::mat::to_writer),
[`mat::to_file`](crate::mat::to_file), and
[`mat::from_file`](crate::mat::from_file)).

| Capability | API | Requires `std` |
|---|---|:---:|
| Datatype and builder primitives | [`Datatype`](crate::Datatype), [`DatasetBuilder`](crate::DatasetBuilder), [`GroupBuilder`](crate::GroupBuilder), [`ScaleOffset`](crate::ScaleOffset), [`ZfpRate`](crate::ZfpRate) | no (`alloc` only) |
| Build a whole file in memory | [`FileBuilder::new`](crate::FileBuilder::new), [`FileBuilder::finish`](crate::FileBuilder::finish), [`DatasetDataProducer`](crate::DatasetDataProducer) | no (`alloc` only) |
| Parse a file from memory | [`File::from_bytes`](crate::File::from_bytes) | no (`alloc` only) |
| Streaming read from host-served byte ranges | [`File::from_source`](crate::File::from_source), [`Source`](crate::Source) | no (`alloc` only) |
| Deflate compression and decompression | [`DatasetBuilder::with_deflate`](crate::DatasetBuilder::with_deflate), [`DeflateLevel`](crate::DeflateLevel) | no (`alloc`, `deflate`) |
| MATLAB `.mat` builders and conventions in memory | [`MatBuilder::finish`](crate::mat::MatBuilder::finish), [`mat::userblock`](crate::mat::userblock) | no (`alloc`, `mat`) |
| MATLAB `.mat` via `serde` in memory | [`mat::to_bytes`](crate::mat::to_bytes), [`mat::from_bytes`](crate::mat::from_bytes) | no (`alloc`, `mat`, `serde`) |
| SHA-256 dataset verification | [`DatasetBuilder::with_provenance`](crate::DatasetBuilder::with_provenance), [`Dataset::verify_provenance`](crate::Dataset::verify_provenance) | no (`alloc`, `provenance`) |
| ZFP compression and decompression | [`DatasetBuilder::with_zfp`](crate::DatasetBuilder::with_zfp) | no (`alloc`, `zfp`) |
| Write a file to an `io::Write` sink | [`FileBuilder::finish_to`](crate::FileBuilder::finish_to) | yes |
| Open a file by path (positioned I/O) | [`File::open`](crate::File::open) | yes |
| SWMR follow read by path | [`File::open_swmr`](crate::File::open_swmr) | yes |
| Write a file to a path | [`FileBuilder::write`](crate::FileBuilder::write) | yes |
| Edit a file in place | [`File::open_rw`](crate::File::open_rw) | yes |
| Append in SWMR mode | [`File::open_swmr_writer`](crate::File::open_swmr_writer) | yes |
| Append in place (non-SWMR) | [`File::open_rw`](crate::File::open_rw) + [`Dataset::append`](crate::Dataset::append) | yes |
| Compact a file | [`repack`](crate::repack()) | yes |
| MATLAB `.mat` writers and file I/O | [`MatBuilder::finish_to`](crate::mat::MatBuilder::finish_to), [`MatBuilder::write`](crate::mat::MatBuilder::write), [`mat::to_writer`](crate::mat::to_writer), [`mat::to_file`](crate::mat::to_file), [`mat::from_file`](crate::mat::from_file) | yes (`mat`, plus `serde` for `to_writer`, `to_file`, and `from_file`) |
| N-dimensional array I/O | [`with_ndarray`](crate::DatasetBuilder::with_ndarray) / [`read_array`](crate::Dataset::read_array) | yes (`ndarray`) |

The `ndarray` feature implies this crate's `std` feature. The `fast-deflate`
feature does not imply `std`, and its `flate2` (`zlib-ng`) backend requires the
Rust standard library.
[Cargo features](crate#cargo-features) has the full feature matrix, and
the [Installation section of the README](https://github.com/CramBL/hdf5-pure#installation)
covers dependency setup.

## Reference-library interoperability

`hdf5-pure` writes and reads the standard on-disk format, and defines no dialect
of its own. The reference HDF5 C library and `h5py` read the files this crate
writes, and this crate reads the files those tools produce. That holds for the
format features the crate supports: multiple superblock versions, object header
layouts, contiguous and chunked storage, the built-in deflate, shuffle, and
scale-offset filters, and h5py's LZF.

MATLAB takes one more paragraph, since which HDF5 library it links has changed
across releases and decides whether it opens a file at all. It was 1.8.12 before
R2021b, 1.10.7 in R2021b, 1.10.x through R2024a, and 1.14.4.3 since R2024b. A
version 3 superblock is a 1.10 addition, so MATLAB before R2021b cannot open a
file in this crate's older default. The `mat` writer therefore emits the HDF5
1.8 format by default ([`mat::Options::libver`](crate::mat::Options::libver)), which
every one of those releases reads, and
[`FileBuilder::with_libver_bounds`](crate::FileBuilder::with_libver_bounds)
reaches the same format for a plain `.h5` file destined for an old reader, with a lower
bound of [`LibVer::V18`](crate::LibVer::V18).
Around R2021b MathWorks also shipped two libraries at once, keeping 1.8.12 on
the MAT v7.3 path while `h5read` and `h5disp` used 1.10.7, the split behind the
odd symptom of a file `h5disp` prints and `load` rejects. R2021b is not alone in
it: R2023a reports HDF5 1.10.8 and its `load` still rejects a version 3
superblock, so the linked library version does not identify the formats `load`
accepts (see [`mat::Options::with_libver`](crate::mat::Options::with_libver)).
MATLAB itself writes an
older format still: a version 0 superblock with v1 symbol-table groups, which
this crate reads and does not produce.

Byte-level crosscheck tests check the interoperability. They compare the bytes
this crate emits against fixtures the reference toolchain produced, so a
regression in the on-disk layout fails the test suite. The same discipline backs
the optional [ZFP filter](crate::_guide::compression), where
`src/filters/tests/zfp_reference.rs` compares against `h5py` with `hdf5plugin`, and the
MATLAB `.mat` path. The [`mat` module](crate::mat) has the cross-tool detail.

The 1.8 output format is the one claim those tests cannot make, since every
library they link is 1.10 or newer and reads both formats.
`crates/crosscheck/tests/main/libver_matrix.rs` covers it against every release the
interop workflow builds, 1.8.23 included: the 1.10 format cannot be opened at
all before 1.10, and the 1.8 format reads completely everywhere. Every release opens a 1.8
file that also holds a chunked or native complex dataset and reads every other object in it. Only the
chunked dataset is out of reach in 1.8, and only the native complex one before 2.0. That measures
the format boundary, which is a different thing from a particular MathWorks
build. Only MATLAB itself confirms one, and
`crates/hdf5-pure-mat/examples/octave/check_format.m` runs that check under it.

The [LZF filter](crate::_guide::compression) has independent decoder vectors
from h5py. `src/filters/tests/lzf_reference.rs` checks their decoded bytes and compares writer
pipeline parameters with the recorded metadata. The native interoperability
suite reads fresh writer output through liblzf, checks values and pipeline
metadata, and rewrites incompressible data. After checked flush and close, it
reopens the file and verifies the raw chunks and their filter masks. LZF has
multiple valid encodings of the same data, so write conformance is checked
through decoded values and pipeline metadata.

### Host-independent output

No property of the machine doing the writing, its architecture, pointer width,
or cache-line size, reaches the file. The same input written on `aarch64` and on
`x86_64` produces the same bytes, and the platform that wrote a file does not
change its size. Chunks in particular are stored back to back, with no alignment
padding. A workload that needs cache-line-aligned data aligns its own buffers,
since the file carries no padding to inherit.

This is a claim about the *host*, and it holds at a fixed feature set. Two
things sit outside it:

- Output depends on the order the data is handed over. Serializing a `.mat`
  from a `HashMap` writes its fields in that map's iteration order, which the
  standard library randomizes per map, so two equal `HashMap`s can produce
  different files on one machine in one run. Use a `BTreeMap`, or a struct,
  when the field order has to be stable.
- The `fast-deflate` feature swaps the Rust deflate backend for zlib-ng, which
  dispatches on runtime CPU features. Compressed bytes are then a property of
  the machine after all. The default `deflate` backend is pure Rust and does
  not have this behavior.

### 32-bit safety

The same crosscheck discipline extends to 32-bit hosts. Every offset and length
read out of a file is narrowed through a checked conversion, so a 64-bit value
that does not fit a 32-bit `usize` produces an error where a cast would
truncate. [`File::open`](crate::File::open) reads files on demand with positioned I/O, so
a file larger than the 32-bit address space can be read without buffering it in
memory, as [Streaming large files](crate::_guide::streaming) covers. CI
runs the suite as `i686` binaries on an x86_64 host.

### Memory safety

The default and `no_std` builds include unsafe numeric byte copies and dense
chunk assembly. With `mat`, `hdf5-pure-mat` transfers producer errors across an
atomic pointer slot, and with `mat` and `serde`, it writes through raw pointers
for tiled row-major to column-major transposition while the
[`mat::complex`](crate::mat::complex) array helpers read complex slices as bytes.
CI exercises selected boundaries under Miri with `-Zmiri-strict-provenance`.

| Test family | Boundary coverage |
|---|---|
| `producer::tests::error_slot` (`hdf5-pure-mat`) | Atomic pointer ownership transfers for producer error reporting |
| `complex::` (`hdf5-pure-mat`) | Empty and populated complex slices, including every supported `num_complex::Complex<T>` component type |
| `transpose::` (`hdf5-pure-mat`) | Tiled transposition into uninitialized capacity |
| `nosync` (`hdf5-pure-engine`) | Single-threaded cache guards and successive borrows |
| `read_execution::tests::dense_assembly` (`hdf5-pure-data`) | Complete initialization, clipped chunks, and failed assembly |
| `primitive_bytes::tests` (`hdf5-pure-data`) | Little-endian and native-endian primitive byte copies |
| `primitive::tests` (`hdf5-pure-data`) | Native byte copies and converted primitive reads |

`just soundness::miri` runs three library-test batches with artifacts isolated by
the pinned nightly. `just soundness::miri-selection` executes each family
separately with native nextest and fails on an empty selection. The native
checks establish discovery with the same feature profiles and families as
Miri. Actual Miri execution checks the selected memory operations and
`cfg(miri)` paths. `scripts/soundness.just` defines the family selectors and
feature profiles for both commands.

The [Memory safety](#memory-safety) and [32-bit safety](#32-bit-safety) sections above
cover the safety and robustness guarantees in more detail.
