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
//!     .with_f64_data(&[1.0, 2.0, 3.0])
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
//! #     .with_f64_data(&[1.0, 2.0, 3.0])
//! #     .set_attr("unit", AttrValue::String("m/s".into()));
//! # builder.set_attr("version", AttrValue::I64(2));
//! # builder.write(&path)?;
//! use hdf5_pure::{AttrValue, File};
//!
//! let file = File::open(&path)?;
//! let dataset = file.dataset("data")?;
//!
//! assert_eq!(dataset.shape()?, vec![3]);
//! assert_eq!(dataset.read_f64()?, vec![1.0, 2.0, 3.0]);
//! assert_eq!(dataset.attrs()?["unit"], AttrValue::String("m/s".into()));
//! assert_eq!(file.root().attrs()?["version"], AttrValue::I64(2));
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
//! scratch. New data and rebuilt object headers are allocated according to the
//! file-space strategy and the superblock is repointed last. It edits files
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
//! metadata writes occur.
//!
//! ```rust
//! # let dir = tempfile::tempdir()?;
//! # let path = dir.path().join("data.h5");
//! # let mut builder = hdf5_pure::FileBuilder::new();
//! # builder.create_dataset("data").with_f64_data(&[1.0, 2.0, 3.0]);
//! # builder.create_dataset("old").with_i32_data(&[0]);
//! # builder.write(&path)?;
//! use hdf5_pure::File;
//!
//! let file = File::open_rw(&path)?;
//! let root = file.root();
//! root.create_dataset("extra", |b| { b.with_f64_data(&[4.0, 5.0]); })?;
//! file.dataset("data")?.write(&[7.0, 8.0, 9.0])?; // H5Dwrite (overwrite)
//! root.delete("old")?;                            // H5Ldelete
//! file.commit()?;                                 // apply staged edits
//! # drop(root);
//! # drop(file);
//! # let reopened = File::open(&path)?;
//! # assert_eq!(reopened.root().datasets()?, vec!["data", "extra"]);
//! # assert_eq!(reopened.dataset("data")?.read_f64()?, vec![7.0, 8.0, 9.0]);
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
//! # builder.create_dataset("signal").with_f64_data(&[1.0, 2.0, 3.0]);
//! # builder.write(&path)?;
//! use hdf5_pure::{File, FileAccessProperties, MetadataCacheConfig};
//!
//! let props = FileAccessProperties::new()
//!     .with_metadata_cache(MetadataCacheConfig::new(8 << 20));
//! let file = File::open_with_options(&path, props)?;
//! let values = file.dataset("signal")?.read_f64()?;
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
//! | `std` | yes | nothing | nothing | file I/O and the high-level reader and writer API |
//! | `checksum` | yes | nothing | nothing | the Jenkins hash that validates checksummed metadata |
//! | `deflate` | yes | `flate2` (pure Rust) | nothing | deflate (zlib) compression, pure-Rust backend |
//! | `serde` | no | `serde` | `std` | serialization of MATLAB v7.3 `.mat` files through serde |
//! | `fast-deflate` | no | `zlib-ng` | `deflate` | the zlib-ng backend for deflate |
//! | `ndarray` | no | the `ndarray` crate | `std` | N-dimensional array I/O through the [`ndarray`](https://docs.rs/ndarray) crate |
//! | `num-complex` | no | `num-complex` | `serde` | [`mat::ComplexElement`] for `num_complex::Complex<T>`, for the bulk complex-array helpers |
//! | `provenance` | no | `sha2` | nothing | SHA-256 data provenance tracking |
//! | `zfp` | no | nothing | nothing | ZFP fixed-rate compression (HDF5 filter 32013), `f32`, `f64`, `i32` and `i64` in ranks 1 to 4 |
//!
//! The default feature set is `std`, `checksum`, and `deflate`. `serde` and `ndarray` both imply
//! `std`, since they build on the [`File`], [`Group`], and [`Dataset`] reader APIs and the
//! [`FileBuilder`] writer, which require the standard library. Enabling either one enables `std`.
//!
//! ## `std`
//!
//! Enables the standard library, and with it the whole high-level reader and writer surface:
//! [`File`], [`FileBuilder`], [`Group`], [`Dataset`], [`File::open_rw`],
//! [`File::open_swmr_writer`], [`Dataset::append`], [`repack`](fn@repack), the [`mat`] module, and
//! the in-memory, filesystem, and caller-supplied-source entry points ([`FileBuilder::finish`],
//! [`File::from_bytes`], [`File::open`], [`File::from_source`],
//! [`FileBuilder::write`]). The whole high-level API is `std`-gated: with `std` disabled the crate
//! is `no_std` and exposes the lower-level datatype and builder primitives alone. `std` is
//! available on `wasm32-unknown-unknown`, so a WASM build keeps it, which [Platform
//! support](#platform-support) covers.
//!
//! ## `checksum`
//!
//! Enables the Jenkins lookup3 hash used to validate and emit the checksums HDF5 puts on its
//! metadata: version 2 and later object headers, the superblock, version 2 B-tree nodes, fractal
//! heaps, and the Extensible-Array and Fixed-Array chunk indexes. It has no extra dependency. Keep
//! it enabled for broad compatibility with the files the reference HDF5 C library and h5py
//! produce. Keep it on a WASM target too, beside `std`.
//!
//! ## `deflate`
//!
//! Enables Deflate (zlib) compression and decompression through a pure-Rust backend (`flate2` with
//! its `rust_backend`). This is what backs [`DatasetBuilder::with_deflate`]. See the
//! [compression guide](crate::_guide::compression) for usage.
//!
//! ## `serde`
//!
//! Adds serde-based (de)serialization of MATLAB v7.3 `.mat` files through the [`mat`] module
//! ([`mat::to_file`], [`mat::to_writer`], [`mat::from_file`], [`Matrix`](crate::mat::Matrix),
//! [`Complex32`](crate::mat::Complex32), [`Complex64`](crate::mat::Complex64)). It pulls in the
//! `serde` dependency and implies `std`.
//!
//! Only the serde-driven entry points are gated. The mid-level [`mat::MatBuilder`], including
//! [`write_blocks`](crate::mat::MatBuilder::write_blocks),
//! [`finish_to`](crate::mat::MatBuilder::finish_to) and [`write`](crate::mat::MatBuilder::write),
//! needs `std` and not `serde`, so a writer that builds its `.mat` explicitly does not pay for the
//! dependency.
//!
//! The `matlab_fixtures` example requires this feature and runs with `cargo run --example
//! matlab_fixtures --features serde`. The `mat_streaming` example needs only the defaults: `cargo
//! run --example mat_streaming`.
//!
//! ## `fast-deflate`
//!
//! Enables `deflate` and selects its zlib-ng backend, including when default features are
//! disabled. zlib-ng is a native dependency, so this feature is for native builds. Use the
//! pure-Rust `deflate` backend on WASM.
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
//! Implements [`mat::ComplexElement`] for `num_complex::Complex<T>`, so a slice of the de-facto
//! standard Rust complex type can be handed to the bulk array helpers ([`mat::complex::i16_array`]
//! and friends) without a conversion pass. It implies `serde`. See
//! [large complex arrays](crate::mat#large-complex-arrays).
//!
//! `ComplexElement` is `unsafe` and asserts a memory layout, and the orphan rule allows an
//! implementation only from a crate that owns one of the two types, so these implementations ship
//! here. A complex type of the caller's own needs no feature: implement the trait for it directly.
//!
//! ## `provenance`
//!
//! Adds SHA-256 data provenance tracking, pulling in `sha2`.
//! [`DatasetBuilder::with_provenance(creator, timestamp, source)`](DatasetBuilder::with_provenance)
//! stores the SHA-256 digest of the data beside a dataset, together with the creator, the
//! timestamp and, where the caller passes one, the source, and [`Dataset::verify_provenance`]
//! recomputes the digest and returns a [`VerifyResult`]. The attributes have conventional names:
//! `_provenance_sha256`, `_provenance_creator`, `_provenance_timestamp` and `_provenance_source`.
//! `verify_provenance` and [`VerifyResult`] require `std` as well.
//!
//! ```rust
//! # #[cfg(feature = "provenance")] {
//! use hdf5_pure::{File, FileBuilder};
//!
//! let mut builder = FileBuilder::new();
//! builder.create_dataset("measurements")
//!     .with_f64_data(&[1.0, 2.0, 3.0])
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
//!     .with_f32_data(&data)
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
//! that target and the high-level API is `std`-gated, so a WASM build keeps the default features,
//! which include `std`. Turning them off compiles [`File`] and [`FileBuilder`] away.
//!
//! In the browser the in-memory entry points are the ones to use, [`FileBuilder::finish`], which
//! returns a `Vec<u8>`, and [`File::from_bytes`]. The path-based entry points compile, and a
//! browser gives them no filesystem to reach at runtime.
//!
//! For `no_std`, turn the default features off and keep `checksum`:
//!
//! ```toml
//! [dependencies]
//! hdf5-pure = { version = "0.47.0", default-features = false, features = ["checksum"] }
//! ```
//!
//! The crate then compiles as `#![no_std]` with `alloc` alone, and the `std`-gated [`File`] and
//! [`FileBuilder`] API is absent: a `no_std` build exposes the lower-level primitives, and
//! building or reading a whole file needs `std`. `fast-deflate` uses the native zlib-ng backend
//! and is for native builds, and the pure-Rust `deflate` backend is what a WASM target compiles.
//! See the [portability guide](crate::_guide::portability) for the full per-target breakdown.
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
//! by one `commit()`: new data and new object headers are appended at the end of the file (or
//! placed into space freed by earlier commits), a rewritten header for each touched group and its
//! ancestors up to the root is appended, and the superblock is repointed at the new root **last**,
//! as the single crash-atomic commit point. A same-length value overwrite patches the existing
//! bytes where they lie. Space freed by deletions and relocations goes to a session free list for
//! reuse. A freed run reaching the end of the file is truncated, and on a file that persists its
//! free space the free list is instead serialized into on-disk free-space managers that survive
//! reopen.
//!
//! **Nothing re-serializes the file on commit.** The cost of a commit is proportional to the edit,
//! not to the file size: a staged append re-encodes at most the trailing partial chunk and carries
//! every other kept chunk into the rebuilt index by metadata alone, and no existing object moves
//! except the object headers on the edited path. A failed or interrupted commit leaves the file
//! valid: structural changes become visible only at the superblock repoint, so a crash before it
//! leaves the old object tree in place. (Same-length value overwrites patch live data blocks
//! directly and are the one staged edit outside that gate.)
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
//! [readme-install]: https://github.com/CramBL/hdf5-pure#installation

#![cfg_attr(test, warn(clippy::tests_outside_test_module))]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(feature = "std"), allow(dead_code))]
#![deny(unnameable_types)]

extern crate alloc;

#[cfg(doc)]
pub mod _guide;

#[cfg(all(doctest, feature = "ndarray", feature = "serde"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(any(feature = "std", test))]
pub(crate) mod access_mode;
#[cfg(any(feature = "std", test))]
pub(crate) mod address;
#[cfg(any(feature = "std", test))]
pub(crate) mod attribute;
#[cfg(any(feature = "std", test))]
pub(crate) mod attribute_info;
#[cfg(any(feature = "std", test))]
mod attribute_policy;
pub(crate) mod attribute_request;
pub(crate) mod btree;
pub(crate) mod bytes;
#[cfg(any(feature = "std", test))]
pub(crate) mod checksum;
pub(crate) mod chunk_cache;
#[cfg(any(feature = "std", test))]
pub(crate) mod chunk_index;
pub(crate) mod chunked_read;
#[cfg(any(feature = "std", test))]
pub(crate) mod chunked_write;
#[cfg(any(feature = "std", test))]
pub(crate) mod convert;
#[cfg(feature = "std")]
pub(crate) mod data_geometry;
#[cfg(any(feature = "std", test))]
pub(crate) mod data_layout;
pub(crate) mod data_read;
pub(crate) mod dataset_request;
#[cfg(any(feature = "std", test))]
pub(crate) mod dataspace;
#[cfg(any(feature = "std", test))]
pub(crate) mod datatype;
pub(crate) mod encoded_chunk;
pub(crate) mod error;
#[cfg(feature = "std")]
pub(crate) mod extensible_array;
#[cfg(feature = "std")]
pub(crate) mod extension;
#[cfg(feature = "std")]
pub(crate) mod file_create_properties;
pub(crate) mod file_emission;
#[cfg(any(feature = "std", test))]
pub(crate) mod file_space_info;
pub(crate) mod file_writer;
#[cfg(any(feature = "std", test))]
pub(crate) mod fill_value;
#[cfg(any(feature = "std", test))]
pub(crate) mod filter_pipeline;
#[cfg(any(feature = "std", test))]
pub(crate) mod filters;
#[cfg(feature = "std")]
pub(crate) mod fixed_array;
pub(crate) mod fractal_heap;
pub(crate) mod fractal_heap_storage;
pub(crate) mod free_sections;
#[cfg(any(feature = "std", test))]
pub(crate) mod free_space_manager;
pub(crate) mod global_heap;
#[cfg(any(feature = "std", test))]
pub(crate) mod group;
pub(crate) mod layout_info;
#[cfg(feature = "std")]
pub(crate) mod libver;
#[cfg(any(feature = "std", test))]
pub(crate) mod link_info;
#[cfg(any(feature = "std", test))]
pub(crate) mod link_message;
#[cfg(any(feature = "std", test))]
mod link_phase_change;
#[cfg(any(feature = "std", test))]
pub(crate) mod message_flags;
#[cfg(any(feature = "std", test))]
pub(crate) mod message_type;
#[cfg(feature = "std")]
pub(crate) mod object_graph;
#[cfg(any(feature = "std", test))]
pub(crate) mod object_header;
#[cfg(any(feature = "std", test))]
pub(crate) mod object_path;
#[test_util_hdf5::hdf5_1_10_tests]
#[cfg(test)]
pub(crate) mod placed_source;
pub(crate) mod read_execution;
#[cfg(feature = "std")]
pub(crate) mod read_region;
pub(crate) mod read_spec;
#[cfg(feature = "std")]
pub(crate) mod scaleoffset;
#[cfg(any(feature = "std", test))]
pub(crate) mod shared_message;
#[cfg(any(feature = "std", test))]
pub(crate) mod sohm;
pub(crate) mod source;
#[cfg(any(feature = "std", test))]
pub(crate) mod superblock;
#[cfg(feature = "std")]
pub(crate) mod swmr_source;
#[cfg(any(feature = "std", test))]
pub(crate) mod symbol_table;
#[cfg(any(feature = "std", test))]
pub(crate) mod type_builders;
pub(crate) mod types;
pub(crate) mod width;

#[cfg(feature = "provenance")]
pub(crate) mod provenance;

#[cfg(feature = "std")]
pub(crate) mod appender;
#[cfg(feature = "std")]
pub(crate) mod chunk_index_inplace;
#[cfg(feature = "std")]
pub(crate) mod edit;
pub(crate) mod file_lock;
#[cfg(feature = "std")]
pub(crate) mod image;
#[cfg(all(test, feature = "std"))]
pub(crate) mod page_publication_failure;
#[cfg(feature = "std")]
pub(crate) mod reader;
#[cfg(feature = "std")]
pub(crate) mod reference_patch;
#[cfg(feature = "std")]
pub(crate) mod repack;
#[cfg(test)]
mod test_data;
#[cfg(all(
    test,
    feature = "std",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod test_util;
#[cfg(any(feature = "std", test))]
pub(crate) mod writer;

#[cfg(feature = "std")]
pub mod mat;

#[cfg(feature = "std")]
pub(crate) mod element;

#[cfg(feature = "ndarray")]
pub(crate) mod ndarray_support;

pub use hdf5_pure_core::AttributeInfoField;
pub use hdf5_pure_core::EditStorageConflict;
#[doc(inline)]
pub use hdf5_pure_core::FormatError;
pub use hdf5_pure_core::OBJECT_HEADER_MESSAGE_MAX;
#[cfg(feature = "std")]
pub use hdf5_pure_core::TraversalLimit;
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::{Error, HeapCompactionState};

#[doc(inline)]
pub use hdf5_pure_core::AddressRange;
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_core::BaseAddress;
#[doc(inline)]
pub use hdf5_pure_core::DecodedStoredAddress;
#[doc(inline)]
pub use hdf5_pure_core::LengthWidth;
#[doc(inline)]
pub use hdf5_pure_core::OffsetWidth;
#[doc(inline)]
pub use hdf5_pure_core::PhysicalAddress;
#[doc(inline)]
pub use hdf5_pure_core::StoredAddress;

#[doc(inline)]
pub use hdf5_pure_core::FilterMask;
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_core::MessageType;
pub use hdf5_pure_core::SuperblockStatus;
pub use hdf5_pure_core::SuperblockStatusFlag;
pub use hdf5_pure_core::SuperblockStatusFlags;
pub use hdf5_pure_core::SuperblockVersion;
#[cfg(feature = "std")]
pub use superblock::Superblock;

#[cfg(feature = "std")]
pub use reader::{
    Dataset, DatasetAccessProperties, File, FileAccessProperties, Group, Object, StagedGroup,
    is_hdf5, is_hdf5_bytes,
};

#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::{
    Chunk, ChunkFilterView, ChunkIndex, CustomFilterId, Filter, FilterDisposition, FilterId,
    FilterParameters, Layout, ScaleOffsetParameters,
};

#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::{FileLocking, WriteMarkPolicy};

#[doc(inline)]
pub use hdf5_pure_engine::{ChunkCacheConfig, ChunkCacheStats};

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

#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_core::VlenStringReadOptions;

#[doc(inline)]
pub use hdf5_pure_engine::LibVer;

#[cfg(all(feature = "std", feature = "provenance"))]
#[doc(inline)]
pub use hdf5_pure_engine::VerifyResult;

#[doc(inline)]
pub use hdf5_pure_core::AttrValue;
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::DType;

#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::FileBuilder;

#[cfg(feature = "std")]
pub use appender::{BufferedAppender, OwnedBufferedAppender};

#[cfg(feature = "std")]
pub use edit::{
    AppendBuilder, AppendOptions, LossyTailReencoding, PersistedFreeSpacePolicy, SyncPolicy,
};

#[cfg(feature = "std")]
pub use repack::{RepackOptions, repack, repack_into, repack_to_path};

#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_core::FixedAscii;
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::H5Element;

#[doc(inline)]
pub use hdf5_pure_engine::ScaleOffset;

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
pub use hdf5_pure_core::UserblockSize;
#[cfg(feature = "zfp")]
pub use hdf5_pure_core::ZfpRate;
#[doc(inline)]
pub use hdf5_pure_engine::DatasetCreateProperties;
#[doc(inline)]
pub use hdf5_pure_engine::FileCreateProperties;
#[doc(inline)]
pub use hdf5_pure_engine::PartialEdgeFiltering;
#[doc(inline)]
pub use hdf5_pure_engine::ReusableSpaceStats;
#[doc(inline)]
pub use hdf5_pure_engine::{
    CompactReversion, LinkPhaseChange, LinkPhaseChangeBuilder, LinkThresholds,
    LinkThresholdsBuilder,
};
#[doc(inline)]
pub use hdf5_pure_engine::{
    FreeSection, FreeSections, FreeSpaceManagerRole, FreeSpaceManagerSections,
    PersistedFreeSections,
};

#[doc(inline)]
pub use hdf5_pure_core::BitFieldType;
pub use hdf5_pure_core::BitFieldTypeBuilder;
#[doc(inline)]
pub use hdf5_pure_core::CharacterSet;
#[doc(inline)]
pub use hdf5_pure_core::ComplexType;
#[doc(inline)]
pub use hdf5_pure_core::CompoundField;
pub use hdf5_pure_core::CompoundMember;
#[doc(inline)]
pub use hdf5_pure_core::CompoundType;
#[doc(inline)]
pub use hdf5_pure_core::Datatype;
#[doc(inline)]
pub use hdf5_pure_core::DatatypeByteOrder;
#[doc(inline)]
pub use hdf5_pure_core::DatatypeMemberName;
pub use hdf5_pure_core::EnumMember;
pub use hdf5_pure_core::EnumerationType;
#[doc(inline)]
pub use hdf5_pure_core::FillTime;
#[doc(inline)]
pub use hdf5_pure_core::FixedPointLayout;
pub use hdf5_pure_core::FixedPointType;
pub use hdf5_pure_core::FixedPointTypeBuilder;
pub use hdf5_pure_core::FloatingPointField;
#[doc(inline)]
pub use hdf5_pure_core::FloatingPointLayout;
pub use hdf5_pure_core::FloatingPointType;
pub use hdf5_pure_core::FloatingPointTypeBuilder;
pub use hdf5_pure_core::MantissaNormalization;
#[doc(inline)]
pub use hdf5_pure_core::MaxExtent;
pub use hdf5_pure_core::NumericDatatypeProperty;
#[doc(inline)]
pub use hdf5_pure_core::ReferenceType;
#[doc(inline)]
pub use hdf5_pure_core::StringPadding;
pub use hdf5_pure_core::TimeType;
pub use hdf5_pure_core::VariableLengthStringType;
pub use hdf5_pure_core::VariableLengthType;

#[doc(inline)]
pub use hdf5_pure_engine::{
    CompoundTypeBuilder, DatasetBuilder, EnumTypeBuilder, ExplicitCompoundTypeBuilder,
    FinishedGroup, GroupBuilder, make_f32_type, make_f64_type, make_i8_type, make_i16_type,
    make_i32_type, make_i64_type, make_u8_type, make_u16_type, make_u32_type, make_u64_type,
};
#[cfg(feature = "std")]
#[doc(inline)]
pub use hdf5_pure_engine::{DatasetBlock, DatasetDataProducer};
