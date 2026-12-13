# hdf5-pure-engine

Implements portable HDF5 file reading, writing, in-place editing, and repacking for
[hdf5-pure][facade]. Lower layers provide shared types ([hdf5-pure-core][core]), file-space
allocation ([hdf5-pure-space][space]), wire parsers and encoders ([hdf5-pure-format][format]),
filter pipelines ([hdf5-pure-filter][filter]), metadata traversal ([hdf5-pure-metadata][metadata]),
stored-value processing ([hdf5-pure-data][data]), and portable storage I/O ([hdf5-pure-io][io]).
Operating-system file backends and locking belong to [hdf5-pure-fs][fs], enabled optionally
through the `fs` feature.

Use [hdf5-pure][facade] in applications. The crate root exports the public engine types that
[hdf5-pure][facade] re-exports, and internal workspace interfaces live in the hidden
[`__private`][private] module, which may change in any release.

## Scope

This crate builds with `no_std` and `alloc` and performs no filesystem I/O under its default
features. Its scope covers HDF5 file sessions over abstract storage backends: reading files,
creating new files, editing files in place, managing persisted free space and caches, and repacking
files. Optional `std` and `fs` features enable standard-library support and filesystem-backed file
operations through [hdf5-pure-fs][fs], alongside optional checksum, compression, `provenance`,
`ndarray`, and `serde` features.

## Shared requirements

- **Portability:** build with `no_std` and `alloc` by default, performing no filesystem I/O. Gate
  standard-library support behind `std` and filesystem operations behind `fs` through
  [hdf5-pure-fs][fs]. Expose workspace-only interfaces through [`__private`][private].
- **Checked state:** apply **parse, don't validate**. Establish format, layout, storage, and
  resource-limit invariants during construction or opening, and retain checked state for subsequent
  operations.
- **Durability and coordination:** keep synchronization, superblock publication, reclamation, and
  crash ordering explicit, and isolate operating-system file handles and locking in
  [hdf5-pure-fs][fs].
- **Errors:** preserve typed storage, format, metadata, filter, and locking failures with their
  causes. Construct diagnostic-only context on failure.

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[core]: ../hdf5-pure-core/README.md
[space]: ../hdf5-pure-space/README.md
[format]: ../hdf5-pure-format/README.md
[filter]: ../hdf5-pure-filter/README.md
[metadata]: ../hdf5-pure-metadata/README.md
[data]: ../hdf5-pure-data/README.md
[io]: ../hdf5-pure-io/README.md
[fs]: ../hdf5-pure-fs/README.md
[private]: src/__private/mod.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
