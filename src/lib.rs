//! A pure-Rust implementation of HDF5 that reads, writes, and edits files in place, with no C
//! dependencies.
//!
//! hdf5-pure is sponsored by [Rerun](https://rerun.com) and
//! [Connected Cars](https://connectedcars.io), and runs in production on millions of devices. It is
//! compatible with HDF5 1.8, 1.10, 1.12, 1.14, and 2.x, and checked in CI against libhdf5.
//!
//! # Design goals
//!
//! - **Zero C dependencies.** The HDF5 binary format is implemented directly in
//!   Rust. There is no `libhdf5`, no `build.rs` linking step, and no system
//!   package to install.
//! - **Portable.** The crate compiles to `wasm32-unknown-unknown` and to bare-metal
//!   `no_std` targets (with `alloc`). The high-level filesystem API is `std`-gated.
//!   The in-memory parsing and serialization machinery is not.
//! - **Interoperable.** Files this crate writes are read by the reference HDF5 C
//!   library, h5py, and MATLAB, and vice versa. Interop is verified by crosscheck
//!   tests against fixtures produced by those tools. See the
//!   [compatibility guide](crate::_guide::compatibility) for feature-level support.
//! - **Faithful or nothing.** Operations preserve data unless lossy encoding is explicitly
//!   requested, or return a named error. See [Fidelity](#fidelity-faithful-or-nothing) below.
//!
//! # Fidelity: faithful or nothing
//!
//! A [`File::open_rw`] session rejects unsupported objects with [`Error::EditUnsupported`].
//! An append that explicitly permits lossy re-encoding through [`AppendOptions`] may change
//! previously published tail values. [`repack`](fn@repack) rejects unsupported objects with
//! [`Error::RepackUnsupported`], which identifies the object, before it writes a byte to the
//! destination.
//!
//! # Writing files
//!
//! ```rust
//! use hdf5_pure::{AttrValue, FileBuilder};
//!
//! let mut builder = FileBuilder::new();
//! builder.create_dataset("data")
//!     .with_data(&[1.0, 2.0, 3.0])
//!     .with_shape(&[3])
//!     .set_attr("unit", AttrValue::String("m/s".into()));
//! builder.set_attr("version", AttrValue::I64(2));
//! let bytes = builder.finish()?;
//! # assert!(hdf5_pure::is_hdf5_bytes(&bytes));
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! [`FileBuilder::finish`] serializes the file into a `Vec<u8>`, for a WASM build or a caller
//! that sends the bytes on, and [`FileBuilder::write`] serializes the same file to a path.
//!
//! # Reading files
//!
//! ```rust
//! # let dir = tempfile::tempdir()?;
//! # let path = dir.path().join("data.h5");
//! # let mut builder = hdf5_pure::FileBuilder::new();
//! # builder.create_dataset("data")
//! #     .with_data(&[1.0, 2.0, 3.0])
//! #     .set_attr("unit", AttrValue::String("m/s".into()));
//! # builder.set_attr("version", AttrValue::I64(2));
//! # builder.write(&path)?;
//! use hdf5_pure::{AttrValue, File};
//!
//! let file = File::open(&path)?;
//! let dataset = file.dataset("data")?;
//!
//! assert_eq!(dataset.shape()?, vec![3]);
//! assert_eq!(dataset.read::<f64>()?, vec![1.0, 2.0, 3.0]);
//! assert_eq!(dataset.attr("unit")?.unwrap().value()?, AttrValue::String("m/s".into()));
//! assert_eq!(file.root().attr("version")?.unwrap().value()?, AttrValue::I64(2));
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! [`File::from_bytes`] reads the same file from a `Vec<u8>` the caller already holds.
//!
//! # Generic over the element type
//!
//! [`H5Element`] is the element bound for [`DatasetBuilder::with_data`] and [`Dataset::read`].
//! These methods support numeric scalars, fixed byte arrays, and [`FixedAscii`] strings. Numeric
//! reads convert stored values to the output element type. Byte arrays and ASCII strings
//! retain their datatypes and element widths.
//!
//! ```rust
//! use hdf5_pure::{File, FileBuilder, H5Element};
//!
//! fn store<T: H5Element>(fb: &mut FileBuilder, name: &str, values: &[T]) {
//!     fb.create_dataset(name).with_data(values);
//! }
//!
//! let mut fb = FileBuilder::new();
//! store(&mut fb, "counts", &[1u32, 2, 3]);
//! store(&mut fb, "bytes", &[[0u8, 255], [128, 42]]);
//! let file = File::from_bytes(fb.finish()?)?;
//! let counts: Vec<u32> = file.dataset("counts")?.read()?;
//! assert_eq!(counts, vec![1, 2, 3]);
//! assert_eq!(file.dataset("bytes")?.read::<[u8; 2]>()?, [[0, 255], [128, 42]]);
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! # Editing files in place
//!
//! Open an existing file for reading **and** writing with [`File::open_rw`] and
//! reach every object by name through owned [`Dataset`] and [`Group`] handles
//! that add, delete, copy, or overwrite objects without rewriting the file from
//! scratch. New data, new objects, continuation chunks, and relocated undersized
//! headers are allocated according to the file-space strategy, while object headers
//! whose chunk 0 is large enough for an Object Header Continuation message are updated at
//! their existing addresses. It edits files
//! written by this crate, the reference HDF5 C library, and h5py across all of
//! their on-disk formats. [`File::open_rw`] selects bounded positioned I/O by default for every
//! file supported for editing, including files with a pre-v2 superblock, a userblock, or
//! nonpersistent [`FileSpaceStrategy::Page`] allocation. Address and length widths are independently 2, 4, or
//! 8 bytes and are preserved during editing. Space reuse and tail truncation follow the allocation strategy:
//! under persistent managers, tail truncation and manager rewriting coexist, while
//! nonpersistent [`FileSpaceStrategy::Aggr`] and [`FileSpaceStrategy::None`]
//! discard freed interior space without truncation.
//! Durability guarantees depend on publication ordering, synchronization policy,
//! page buffering, lossy-tail settings, and uncertain outcomes: an interrupted write
//! can leave preceding allocations unreferenced or yield an unreadable file when torn
//! metadata writes occur, though this crate keeps an extensible chunked dataset's
//! dataspace dimension fields and trailing checksum within one 512-byte physical
//! sector in version 2 object headers it emits or rewrites.
//!
//! ```rust
//! # let dir = tempfile::tempdir()?;
//! # let path = dir.path().join("data.h5");
//! # let mut builder = hdf5_pure::FileBuilder::new();
//! # builder.create_dataset("data").with_data(&[1.0, 2.0, 3.0]);
//! # builder.create_dataset("old").with_data(&[0]);
//! # builder.write(&path)?;
//! use hdf5_pure::File;
//!
//! let file = File::open_rw(&path)?;
//! let root = file.root();
//! root.create_dataset("extra", |b| { b.with_data(&[4.0, 5.0]); })?;
//! file.dataset("data")?.write(&[7.0, 8.0, 9.0])?; // H5Dwrite (overwrite)
//! root.delete("old")?;                            // H5Ldelete
//! file.commit()?;                                 // apply staged edits
//! # drop(root);
//! # drop(file);
//! # let reopened = File::open(&path)?;
//! # assert_eq!(reopened.root().datasets()?, vec!["data", "extra"]);
//! # assert_eq!(reopened.dataset("data")?.read::<f64>()?, vec![7.0, 8.0, 9.0]);
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! A value overwrite ([`Dataset::write`]) must match the on-disk datatype and
//! shape (it is a value write, not a reshape/retype); a same-length contiguous
//! overwrite is applied straight into the existing data block without rewriting
//! any header. Immediate, amortized-`O(1)` row appends use [`Dataset::append`]
//! and need no commit.
//!
//! # Streaming large files
//!
//! [`File::open`] reads metadata and dataset storage from disk on demand with
//! positioned I/O without buffering the whole file in memory, so a host can read
//! a file larger than its address space (such as a multi-gigabyte file on a
//! 32-bit host). Contiguous, compact, and every chunked layout read through the
//! same API, as do both group forms and attributes. Use
//! [`File::open_with_options`] to configure metadata and chunk cache budgets.
//!
//! ```rust
//! # let dir = tempfile::tempdir()?;
//! # let path = dir.path().join("signals.h5");
//! # let mut builder = hdf5_pure::FileBuilder::new();
//! # builder.create_dataset("signal").with_data(&[1.0, 2.0, 3.0]);
//! # builder.write(&path)?;
//! use hdf5_pure::{File, FileAccessProperties, MetadataCacheConfig};
//!
//! let props = FileAccessProperties::new()
//!     .with_metadata_cache(MetadataCacheConfig::new(8 << 20));
//! let file = File::open_with_options(&path, props)?;
//! let values = file.dataset("signal")?.read::<f64>()?;
//! # assert_eq!(values, vec![1.0, 2.0, 3.0]);
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! When the bytes are not a path at all — an object store addressed by range
//! request, a sandboxed guest handed byte ranges by its host — implement
//! [`Source`] over them and open with [`File::from_source`], which is the same
//! lazy backing store fed from somewhere else.
//!
//! # N-dimensional arrays (`ndarray` feature)
//!
//! With the `ndarray` feature, datasets can be written from and read back into
//! [`ndarray`] arrays of any rank, in row-major (C) order:
//!
//! ```rust
//! # #[cfg(feature = "ndarray")] {
//! use hdf5_pure::{File, FileBuilder};
//! use ndarray::{array, Array2};
//!
//! let a: Array2<f64> = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
//! let mut fb = FileBuilder::new();
//! fb.create_dataset("m").with_ndarray(&a);
//! let bytes = fb.finish()?;
//!
//! let file = File::from_bytes(bytes)?;
//! let back: Array2<f64> = file.dataset("m")?.read_array()?;
//! assert_eq!(a, back);
//! # }
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! # Cargo features
//!
//! The crate is split into Cargo features, so a build compiles the parts it uses. The defaults
//! cover filesystem I/O with the high-level reader and writer, and the optional features add
//! MATLAB `.mat` support, a second compression backend, N-dimensional array I/O, and data
//! provenance. The [Installation section of the README][readme-install] shows how to declare them
//! in `Cargo.toml`.
//!
//! | Feature | Default | Pulls in | Implies | Description |
//! |---|---|---|---|---|
//! | `std` | yes | nothing | nothing | filesystem and `std::io` APIs, in-place editing, and [`repack`](fn@repack) |
//! | `deflate` | yes | `miniz_oxide` | nothing | deflate (zlib) compression, pure-Rust `no_std` backend |
//! | `mat` | no | `hdf5-pure-mat` | nothing | MATLAB v7.3 (`.mat`) conventions, builders, and streaming producers in the [`mat`] module |
//! | `serde` | no | `serde` | nothing | `serde` support for [`LibVer`] and, with `mat`, MATLAB v7.3 `.mat` files |
//! | `fast-deflate` | no | `flate2` (`zlib-ng`) | nothing | deflate (zlib) compression through the native zlib-ng backend (requires the Rust standard library) |
//! | `ndarray` | no | the `ndarray` crate | `std` | N-dimensional array I/O through the [`ndarray`](https://docs.rs/ndarray) crate |
//! | `num-complex` | no | `num-complex` | `mat`, `serde` | [`mat::ComplexElement`] for `num_complex::Complex<T>`, for the bulk complex-array helpers |
//! | `provenance` | no | `sha2` | nothing | SHA-256 data provenance tracking |
//! | `zfp` | no | nothing | nothing | ZFP fixed-rate compression (HDF5 filter 32013), `f32`, `f64`, `i32`, and `i64` in ranks 1 to 4 |
//!
//! The default feature set is `std` and `deflate`. `ndarray` implies `std`, and `num-complex`
//! implies `mat` and `serde`.
//!
//! ## `std`
//!
//! Enables standard-library support, filesystem access, and `std::io` adapters:
//! [`File::open`], [`File::open_rw`], [`File::open_swmr`], [`File::open_swmr_writer`],
//! [`File::create`], [`FileBuilder::write`], [`FileBuilder::finish_to`], [`ReadSeekSource`],
//! [`is_hdf5`], [`repack`](fn@repack), [`repack_into`], and [`repack_to_path`]. When `mat` is
//! enabled, `std` also adds `std::io` and filesystem entry points to [`mat`].
//!
//! With `std` disabled, the crate compiles as `#![no_std]` with `alloc` and keeps the portable
//! reader and writer API: [`File`], [`Group`], [`Dataset`], [`Attribute`], [`FileBuilder`],
//! [`DatasetBuilder`], [`DatasetDataProducer`], [`Source`], [`H5Element`], [`is_hdf5_bytes`],
//! [`File::from_bytes`], [`File::from_source`], and [`FileBuilder::finish`]. `std` is available on
//! `wasm32-unknown-unknown`, as [Platform support](#platform-support) covers.
//!
//! ## `deflate`
//!
//! Enables Deflate (zlib) compression and decompression through the pure-Rust `miniz_oxide`
//! backend, without requiring `std`. This is the default backend for
//! [`DatasetBuilder::with_deflate`]. See the [compression guide](crate::_guide::compression) for
//! usage.
//!
//! ## `mat`
//!
//! Re-exports `hdf5-pure-mat` as the [`mat`] module for MATLAB v7.3 (`.mat`) conventions,
//! builders, and streaming producers: [`mat::MatBuilder`], [`mat::StructWriter`],
//! [`mat::CellWriter`], [`mat::DataProducer`], [`mat::Options`], [`mat::MatClass`],
//! [`mat::MatError`], and [`mat::userblock`].
//!
//! Builds in `no_std` with `alloc` for in-memory output through [`mat::MatBuilder::finish`].
//! Enabling `std` adds [`mat::MatBuilder::finish_to`] and [`mat::MatBuilder::write`], and
//! enabling `serde` adds `serde`-based serialization, deserialization, and typed views.
//!
//! In the workspace `hdf5-pure-mat` crate, the `mat_streaming` example requires `fs`
//! (`cargo run -p hdf5-pure-mat --example mat_streaming --features fs`), and the
//! `matlab_fixtures` example requires `fs` and `serde`
//! (`cargo run -p hdf5-pure-mat --example matlab_fixtures --features fs,serde`).
//!
//! ## `serde`
//!
//! Enables `serde` support for [`LibVer`] without requiring `std` or `mat`. When `mat` is also
//! enabled, it adds `serde`-based serialization and deserialization of MATLAB v7.3 `.mat` files
//! ([`mat::to_bytes`], [`mat::from_bytes`], [`Matrix`](crate::mat::Matrix),
//! [`Complex32`](crate::mat::Complex32), [`Complex64`](crate::mat::Complex64), and decoded MCOS
//! and table views). Combining `mat`, `serde`, and `std` adds [`mat::to_writer`],
//! [`mat::to_file`], and [`mat::from_file`].
//!
//! Only the `serde`-driven entry points and typed views require `serde`. [`mat::MatBuilder`] and
//! [`mat::DataProducer`] require only `mat` (plus `std` for [`mat::MatBuilder::finish_to`] and
//! [`mat::MatBuilder::write`]), so a caller building `.mat` files directly does not pull in
//! `serde`.
//!
//! ## `fast-deflate`
//!
//! Enables Deflate (zlib) compression and decompression through `flate2` with the native zlib-ng
//! backend, without compiling `miniz_oxide` when `deflate` is disabled. When both `deflate` and
//! `fast-deflate` are enabled, `fast-deflate` takes precedence. Because `flate2` with native
//! zlib-ng requires the Rust standard library and a native toolchain, this feature is for native
//! builds. Use the pure-Rust `deflate` backend on WASM and `no_std` targets.
//!
//! ## `ndarray`
//!
//! Adds ergonomic N-dimensional array I/O via the [`ndarray`](https://docs.rs/ndarray) crate:
//! [`DatasetBuilder::with_ndarray`] to write and [`Dataset::read_array`] /
//! [`Dataset::read_array_dyn`] to read. Shape and datatype come from the array, and data is stored
//! row-major (C order). It pulls in the `ndarray` crate and implies `std`. See the
//! [ndarray guide](crate::_guide::ndarray).
//!
//! The `ndarray_io` example requires this feature and runs with `cargo run --example ndarray_io
//! --features ndarray`.
//!
//! ## `num-complex`
//!
//! Implements [`mat::ComplexElement`] for `num_complex::Complex<T>`, so a caller can pass a slice
//! of `num_complex::Complex<T>` to the bulk array helpers in [`mat::complex`] (such as
//! [`mat::complex::i16_array`]) without a conversion pass. It implies `mat` and `serde` and
//! builds without `std`.
//!
//! [`mat::ComplexElement`] is `unsafe` and requires a matching memory layout. Because the orphan
//! rule allows an implementation only from a crate that owns one of the two types, these
//! implementations ship in `hdf5-pure-mat`. A caller with its own complex type can implement
//! [`mat::ComplexElement`] directly without this feature.
//!
//! ## `provenance`
//!
//! Adds SHA-256 data provenance tracking, pulling in `sha2`.
//! [`DatasetBuilder::with_provenance(creator, timestamp, source)`](DatasetBuilder::with_provenance)
//! stores the SHA-256 digest of the data beside a dataset, together with the creator, the
//! timestamp and, where the caller passes one, the source, and [`Dataset::verify_provenance`]
//! recomputes the digest and returns a [`VerifyResult`]. The attributes have conventional names:
//! `_provenance_sha256`, `_provenance_creator`, `_provenance_timestamp` and `_provenance_source`.
//!
//! ```rust
//! # #[cfg(feature = "provenance")] {
//! use hdf5_pure::{File, FileBuilder};
//!
//! let mut builder = FileBuilder::new();
//! builder.create_dataset("measurements")
//!     .with_data(&[1.0, 2.0, 3.0])
//!     .with_provenance("acquisition-rig", "2026-06-16T00:00:00Z", None);
//! let bytes = builder.finish().unwrap();
//!
//! let file = File::from_bytes(bytes).unwrap();
//! let result = file.dataset("measurements").unwrap().verify_provenance().unwrap();
//! # assert_eq!(result, hdf5_pure::VerifyResult::Ok);
//! # }
//! ```
//!
//! ## `zfp`
//!
//! Enables a pure-Rust fixed-rate port of the LLNL/zfp codec, registered as HDF5 filter ID 32013,
//! exposed through [`DatasetBuilder::with_zfp(rate)`](DatasetBuilder::with_zfp). It supports `f32`,
//! `f64`, `i32`, and `i64` datasets in ranks 1D through 4D in fixed-rate mode. Files written with
//! it are byte-for-byte interoperable with the reference H5Z-ZFP plugin (`h5py` + `hdf5plugin`). It
//! has no extra crate dependency. See the [compression guide](crate::_guide::compression).
//!
//! [`ZfpRate`] accepts finite, positive requests of at most 64 compressed bits per scalar.
//! The writer checks the scalar-specific maximum and the block budget when resolving chunk
//! geometry. Low rates may be insufficient for floating-point headers, depending on the data.
//!
//! ```rust
//! # #[cfg(feature = "zfp")] {
//! use hdf5_pure::ZfpRate;
//! # let (ny, nx) = (16usize, 16usize);
//! # let data: Vec<f32> = (0..ny * nx).map(|i| i as f32).collect();
//! let mut builder = hdf5_pure::FileBuilder::new();
//! builder.create_dataset("temperature")
//!     .with_data(&data)
//!     .with_shape(&[ny as u64, nx as u64])
//!     .with_chunks(&[ny as u64, nx as u64])
//!     .with_zfp(ZfpRate::try_from(16.0)?);  // 16 bits per value
//! # let bytes = builder.finish().unwrap();
//! # let file = hdf5_pure::File::from_bytes(bytes).unwrap();
//! # assert_eq!(file.dataset("temperature").unwrap().shape().unwrap(), vec![16, 16]);
//! # }
//! # Ok::<(), hdf5_pure::Error>(())
//! ```
//!
//! # Platform support
//!
//! The crate builds for `wasm32-unknown-unknown` with no C dependencies. `std` is available on
//! that target, so a WASM build can keep the default features (including pure-Rust `deflate`) or
//! disable `std` if it uses only the portable API.
//!
//! In the browser, use the in-memory and custom-source entry points: [`FileBuilder::finish`],
//! which returns a `Vec<u8>`, [`File::from_bytes`], and [`File::from_source`]. With `std` enabled,
//! the path-based entry points also compile, though a browser provides no filesystem at runtime.
//!
//! For `no_std`, disable the default features:
//!
//! ```toml
//! [dependencies]
//! hdf5-pure = { version = "0.47.0", default-features = false }
//! ```
//!
//! The crate then compiles as `#![no_std]` with `alloc` alone and exposes the portable reader and
//! writer API: [`File::from_bytes`], [`File::from_source`], [`FileBuilder::finish`],
//! [`DatasetDataProducer`], [`Source`], and the datatype and builder primitives. The `deflate`,
//! `mat`, `serde`, `num-complex`, `provenance`, and `zfp` features also build without `std`.
//! Filesystem paths, in-place editing, `std::io` adapters, [`repack`](fn@repack), and the
//! writer and file entry points of [`mat`] require `std`. `fast-deflate` uses the native zlib-ng
//! backend and is for native builds. The pure-Rust `deflate` backend works on `no_std` and WASM
//! targets. See the [portability guide](crate::_guide::portability) for the full per-target
//! breakdown.
//!
//! # Write paths
//!
//! Three paths put bytes on disk, with different cost models:
//!
//! | Path | Entry point | What it writes |
//! |---|---|---|
//! | **Whole-file writer** | [`FileBuilder`] | Serializes a brand-new file from scratch |
//! | **In-place editor** | [`File::open_rw`] | Appends new bytes to the existing file and patches a small, fixed set of locations |
//! | **Repack** | [`repack`](fn@repack) | Reads a source file and writes a fresh, compact copy to a separate destination through `FileBuilder` |
//!
//! `File::open_rw` is an **append-and-patch** editor. It reads and patches every supported file
//! through bounded positioned I/O without buffering the whole file in memory, writing only the new
//! and patched bytes back. An immediate `Dataset::append` writes the new chunks, fills
//! Extensible-Array index slots, and publishes the grown dataspace dimension last under `fsync` barriers, so each append
//! is durable and crash-atomic before the call returns (`SyncPolicy::OnClose` keeps the order and
//! drops the barriers, leaving durability to `File::sync`). Every other edit is staged and applied
//! by one [`File::commit`]: the editor appends new data, new object headers, and metadata blocks
//! at the end of the file (or places them into space freed by earlier commits). On version 1 and
//! version 2 object headers, the editor updates headers whose chunk 0 is large enough for an
//! Object Header Continuation message at their existing addresses without rebuilding ancestor
//! groups, converts symbol-table groups on link changes behind their
//! existing headers when single-linked, and relocates only undersized single-link headers along
//! with their parent links (updating the superblock when the root itself is relocated).
//! For a same-length contiguous overwrite, it writes into the existing data allocation in place.
//! Space freed by deletions, overwrites, and relocations goes to a session free list for reuse. A
//! freed run reaching the end of the file is truncated, and on a file that persists its free space
//! the editor instead serializes the free list into on-disk free-space managers that survive
//! reopen.
//!
//! **The editor never re-serializes the whole file on commit.** The cost of a commit scales with
//! the edit, not with the file size: a staged append re-encodes at most the trailing partial chunk
//! and copies kept chunk records into the rebuilt index by metadata alone, and a commit leaves
//! untouched siblings and ancestors unread. A failure before live publication or in-place
//! mutation begins rolls back allocator state and truncates file growth, leaving the existing
//! object tree in place. A failure after live publication or in-place mutation begins returns
//! [`Error::CommitInterrupted`] and marks the session uncertain until close and reopen.
//!
//! Reads use positioned I/O through bounded caches (the read-write sibling of [`File::open`]),
//! `Dataset::append` reads and patches only the metadata windows it touches with the same
//! crash-atomicity (and under the same `SyncPolicy`), and `close()` rewrites the on-disk free-space
//! managers of a file that persists them, including the per-page-type managers of a paged file,
//! whose appends stay page-homogeneous. The staged edit surface builds what the edit needs without
//! copying the whole file. Every read-write open uses bounded positioned I/O, including on files
//! with a pre-v2 superblock, a userblock, or nonpersistent [`FileSpaceStrategy::Page`]
//! allocation, and preserves both widths.
//!
//! The SWMR writer also uses bounded positioned I/O and restricts the immediate append engine to
//! unfiltered, chunk-aligned appends so a concurrent reader never observes a torn view.
//!
//! `repack` is the one operation that rewrites a file from scratch, and it never does so in place:
//! it reads every surviving object and writes a fresh, compact copy at a separate destination path,
//! rejecting (`Error::RepackUnsupported`) anything it cannot reproduce faithfully.
//!
//! # Origins and licenses
//!
//! The crate is licensed under MIT or Apache-2.0, at your option, and parts of it come from other
//! projects. The scale-offset filter is a port of the HDF5 library's `H5Zscaleoffset.c` and the
//! ZFP codec a port of LLNL's reference implementation, both BSD 3-Clause, and the HDF5 format
//! parsing and low-level I/O modules come from rustyhdf5 by the RustyStack project, MIT licensed.
//! The README's License section links every license text.
//!
//! [readme-install]: https://github.com/hdf5-pure/hdf5-pure#installation

#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(
    all(
        doc,
        not(all(
            feature = "std",
            feature = "ndarray",
            feature = "mat",
            feature = "serde",
            feature = "provenance",
            feature = "zfp",
        )),
    ),
    expect(
        rustdoc::broken_intra_doc_links,
        reason = "crate-level documentation and guides link to items gated behind optional features"
    )
)]

extern crate alloc;

#[cfg(doc)]
pub mod _guide;

#[cfg(all(
    doctest,
    feature = "std",
    feature = "ndarray",
    feature = "mat",
    feature = "serde",
))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(test)]
pub(crate) mod access_mode;
#[cfg(test)]
pub(crate) mod address;
#[cfg(test)]
pub(crate) mod attribute;
#[cfg(test)]
pub(crate) mod attribute_info;
#[cfg(test)]
pub(crate) mod btree;
#[cfg(test)]
pub(crate) mod checksum;
#[cfg(test)]
pub(crate) mod convert;
#[cfg(test)]
pub(crate) mod data_layout;
#[cfg(test)]
pub(crate) mod dataspace;
#[cfg(test)]
pub(crate) mod datatype;
#[cfg(test)]
pub(crate) mod error;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
pub(crate) mod extension;
#[cfg(test)]
pub(crate) mod fill_value;
#[cfg(test)]
pub(crate) mod filter_pipeline;
#[cfg(test)]
pub(crate) mod filters;
#[cfg(test)]
pub(crate) mod fractal_heap;
#[cfg(test)]
pub(crate) mod fractal_heap_storage;
#[cfg(test)]
pub(crate) mod global_heap;
#[cfg(test)]
pub(crate) mod group;
#[cfg(test)]
pub(crate) mod link_info;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
pub(crate) mod link_message;
#[cfg(test)]
pub(crate) mod message_flags;
#[cfg(test)]
pub(crate) mod message_type;
#[cfg(test)]
pub(crate) mod object_header;
#[cfg(test)]
pub(crate) mod object_path;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
pub(crate) mod placed_source;
#[cfg(test)]
pub(crate) mod shared_message;
#[cfg(test)]
pub(crate) mod sohm;
#[cfg(test)]
pub(crate) mod source;
#[cfg(test)]
pub(crate) mod superblock;
#[cfg(test)]
pub(crate) mod symbol_table;
#[cfg(all(
    test,
    feature = "std",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod test_util;
#[cfg(test)]
pub(crate) mod width;

#[cfg(feature = "mat")]
#[doc(inline)]
pub use hdf5_pure_mat as mat;

#[doc(inline)]
pub use hdf5_pure_core::AttributeInfoField;
#[doc(inline)]
pub use hdf5_pure_core::EditStorageConflict;
#[doc(inline)]
pub use hdf5_pure_core::FormatError;
#[doc(inline)]
pub use hdf5_pure_core::TraversalLimit;
#[doc(inline)]
pub use hdf5_pure_engine::Error;
#[doc(inline)]
#[expect(
    deprecated,
    reason = "re-exports deprecated HeapCompactionState for compatibility"
)]
pub use hdf5_pure_engine::HeapCompactionState;

#[doc(inline)]
pub use hdf5_pure_core::Address;
#[doc(inline)]
pub use hdf5_pure_core::AddressRange;
#[doc(inline)]
pub use hdf5_pure_core::BaseAddress;
#[doc(inline)]
pub use hdf5_pure_core::DecodedRelativeAddress;
#[doc(inline)]
#[expect(
    deprecated,
    reason = "re-exports the deprecated DecodedStoredAddress alias for compatibility"
)]
pub use hdf5_pure_core::DecodedStoredAddress;
#[doc(inline)]
pub use hdf5_pure_core::EofAddress;
#[doc(inline)]
pub use hdf5_pure_core::LengthWidth;
#[doc(inline)]
pub use hdf5_pure_core::OffsetWidth;
#[doc(inline)]
pub use hdf5_pure_core::PhysicalAddress;
#[doc(inline)]
pub use hdf5_pure_core::RelativeAddress;
#[doc(inline)]
#[expect(
    deprecated,
    reason = "re-exports the deprecated StoredAddress alias for compatibility"
)]
pub use hdf5_pure_core::StoredAddress;

#[doc(inline)]
pub use hdf5_pure_core::FilterMask;
#[doc(inline)]
pub use hdf5_pure_core::MessageType;
#[doc(inline)]
pub use hdf5_pure_core::Superblock;
#[doc(inline)]
pub use hdf5_pure_core::SuperblockStatusFlag;
#[doc(inline)]
pub use hdf5_pure_core::SuperblockStatusFlags;
#[doc(inline)]
pub use hdf5_pure_core::SuperblockVersion;

#[doc(inline)]
pub use hdf5_pure_core::Hyperslab;
#[doc(inline)]
pub use hdf5_pure_core::IterationOrder;
#[doc(inline)]
pub use hdf5_pure_core::{
    ExternalLink, Link, LinkName, LinkTarget, SoftLink, UserDefinedLink, UserLinkKind,
};
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::is_hdf5;
#[doc(inline)]
pub use hdf5_pure_engine::{
    Attribute, Attrs, Dataset, DatasetAccessProperties, File, FileAccessProperties, Group, Links,
    Object, StagedGroup, is_hdf5_bytes,
};

#[doc(inline)]
pub use hdf5_pure_core::{CustomFilterId, FilterId};
#[doc(inline)]
pub use hdf5_pure_engine::{
    Chunk, ChunkFilterView, ChunkIndex, ContiguousStorage, Filter, FilterDisposition,
    FilterParameters, Layout,
};

#[doc(inline)]
pub use hdf5_pure_engine::{FileLocking, WriteMarkPolicy};

#[doc(inline)]
pub use hdf5_pure_engine::{ChunkCacheConfig, ChunkCacheStats};

#[doc(inline)]
pub use hdf5_pure_core::MetadataBytes;
#[doc(inline)]
pub use hdf5_pure_core::MetadataCacheConfig;
#[doc(inline)]
pub use hdf5_pure_core::MetadataCacheStats;
#[doc(inline)]
pub use hdf5_pure_core::Source;

// The `Read + Seek` backend, for a caller who has one but no path. Exported
// beside `Source` because without it every such caller reimplements the
// seek-and-read the crate already has.
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::ReadSeekSource;

#[doc(inline)]
pub use hdf5_pure_core::VlenStringReadOptions;

#[doc(inline)]
pub use hdf5_pure_engine::LibVer;

#[cfg(feature = "provenance")]
#[doc(inline)]
pub use hdf5_pure_engine::VerifyResult;

#[doc(inline)]
pub use hdf5_pure_core::AttrValue;
#[doc(inline)]
#[expect(deprecated, reason = "re-exports deprecated DType for compatibility")]
pub use hdf5_pure_engine::DType;

#[doc(inline)]
pub use hdf5_pure_engine::FileBuilder;

#[doc(inline)]
pub use hdf5_pure_engine::{BufferedAppender, OwnedBufferedAppender};

#[doc(inline)]
pub use hdf5_pure_engine::{
    AppendBuilder, AppendOptions, LossyTailReencoding, PersistedFreeSpacePolicy, SyncPolicy,
};

#[doc(inline)]
pub use hdf5_pure_engine::RepackOptions;
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::{repack, repack_into, repack_to_path};

#[doc(inline)]
pub use hdf5_pure_core::FixedAscii;
#[doc(inline)]
pub use hdf5_pure_core::H5Compound;
#[doc(inline)]
pub use hdf5_pure_core::H5CompoundField;
#[doc(inline)]
pub use hdf5_pure_engine::H5Element;

#[doc(inline)]
pub use hdf5_pure_core::ScaleOffset;

#[doc(inline)]
pub use hdf5_pure_core::DeflateLevel;
#[doc(inline)]
pub use hdf5_pure_core::FileSpaceInfo;
#[doc(inline)]
pub use hdf5_pure_core::FileSpacePageSize;
#[doc(inline)]
pub use hdf5_pure_core::FileSpaceSettings;
#[doc(inline)]
pub use hdf5_pure_core::FileSpaceStrategy;
#[doc(inline)]
pub use hdf5_pure_core::LegacyModificationTime;
#[doc(inline)]
pub use hdf5_pure_core::LegacyUtcTimestamp;
#[doc(inline)]
pub use hdf5_pure_core::ManagedFileSpaceSettings;
#[doc(inline)]
pub use hdf5_pure_core::ObjectTimes;
#[doc(inline)]
pub use hdf5_pure_core::ObjectTimestamps;
#[doc(inline)]
pub use hdf5_pure_core::TimestampTracking;
#[doc(inline)]
pub use hdf5_pure_core::UserblockSize;
#[doc(inline)]
pub use hdf5_pure_core::ZfpRate;
#[doc(inline)]
pub use hdf5_pure_engine::CreationOrder;
#[doc(inline)]
pub use hdf5_pure_engine::DatasetCreateProperties;
#[doc(inline)]
pub use hdf5_pure_engine::FileCreateProperties;
#[doc(inline)]
pub use hdf5_pure_engine::PartialEdgeFiltering;
#[doc(inline)]
pub use hdf5_pure_engine::ReusableSpaceStats;
#[doc(inline)]
pub use hdf5_pure_engine::{CompactReversion, LinkPhaseChange, LinkThresholds};
#[doc(inline)]
pub use hdf5_pure_engine::{
    FreeSection, FreeSections, FreeSpaceManagerRole, FreeSpaceManagerSections,
    PersistedFreeSections,
};

#[doc(inline)]
pub use hdf5_pure_core::ArrayType;
#[doc(inline)]
pub use hdf5_pure_core::BitFieldType;
#[doc(inline)]
pub use hdf5_pure_core::BitFieldTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::CharacterSet;
#[doc(inline)]
pub use hdf5_pure_core::ComplexType;
#[doc(inline)]
pub use hdf5_pure_core::CompoundMember;
#[doc(inline)]
pub use hdf5_pure_core::CompoundType;
#[doc(inline)]
pub use hdf5_pure_core::CompoundTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::Dataspace;
#[doc(inline)]
pub use hdf5_pure_core::DataspaceType;
#[doc(inline)]
pub use hdf5_pure_core::Datatype;
#[doc(inline)]
pub use hdf5_pure_core::DatatypeByteOrder;
#[doc(inline)]
pub use hdf5_pure_core::DatatypeMemberName;
#[doc(inline)]
pub use hdf5_pure_core::EnumMember;
#[doc(inline)]
pub use hdf5_pure_core::EnumTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::EnumerationType;
#[doc(inline)]
pub use hdf5_pure_core::ExplicitCompoundTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::FillTime;
#[doc(inline)]
pub use hdf5_pure_core::FixedPointLayout;
#[doc(inline)]
pub use hdf5_pure_core::FixedPointType;
#[doc(inline)]
pub use hdf5_pure_core::FixedPointTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::FloatingPointField;
#[doc(inline)]
pub use hdf5_pure_core::FloatingPointLayout;
#[doc(inline)]
pub use hdf5_pure_core::FloatingPointType;
#[doc(inline)]
pub use hdf5_pure_core::FloatingPointTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::MantissaNormalization;
#[doc(inline)]
pub use hdf5_pure_core::MaxExtent;
#[doc(inline)]
pub use hdf5_pure_core::NumericDatatypeProperty;
#[doc(inline)]
pub use hdf5_pure_core::NumericKind;
#[doc(inline)]
pub use hdf5_pure_core::OpaqueType;
#[doc(inline)]
pub use hdf5_pure_core::ReferenceKind;
#[doc(inline)]
pub use hdf5_pure_core::ReferenceType;
#[doc(inline)]
pub use hdf5_pure_core::StringPadding;
#[doc(inline)]
pub use hdf5_pure_core::StringType;
#[doc(inline)]
pub use hdf5_pure_core::TimeType;
#[doc(inline)]
pub use hdf5_pure_core::VariableLengthSequenceType;
#[doc(inline)]
pub use hdf5_pure_core::VariableLengthStringType;
#[doc(inline)]
pub use hdf5_pure_core::VariableLengthType;

#[doc(inline)]
pub use hdf5_pure_engine::{DatasetBlock, DatasetDataProducer};
#[doc(inline)]
pub use hdf5_pure_engine::{DatasetBuilder, GroupBuilder};
#[doc(inline)]
#[expect(
    deprecated,
    reason = "re-exports deprecated scalar datatype helper functions for compatibility"
)]
pub use hdf5_pure_engine::{
    make_f32_type, make_f64_type, make_i8_type, make_i16_type, make_i32_type, make_i64_type,
    make_u8_type, make_u16_type, make_u32_type, make_u64_type,
};
