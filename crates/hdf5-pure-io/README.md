# hdf5-pure-io

Implements portable HDF5 storage I/O traits, read caching, sequential emission, and mutable byte
images for [hdf5-pure][facade]. Shared definitions come from [hdf5-pure-core][core]. Filesystem
storage, file locking, and crash-safe durability belong to [hdf5-pure-fs][fs].

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Scope

This crate defines random-access byte sources, bounded metadata caching, coalesced chunk reads,
sequential byte writers and emission, an in-memory storage backend, borrowed backend readers, and
mutable byte images with write buffering over abstract backing stores. It builds with `no_std` and
`alloc` by default, with an optional `std` feature for `std::io` adapters, and performs no
filesystem I/O.

## Shared requirements

- **Portability:** build with `no_std` and `alloc` by default, gating `std::io` adapters behind
  the `std` feature. Keep filesystem operations out of this crate and expose workspace-only
  interfaces through [`__private`][private].
- **Checked state:** apply **parse, don't validate**. Establish capacity, cache-budget, and
  offset invariants during construction, and retain checked state for subsequent operations.
- **Allocation and copying:** avoid unnecessary copies between storage backends, caches, and
  caller buffers, and bound retained cache memory explicitly.
- **Errors:** preserve typed I/O, bounds, and resource failures with their causes. Construct
  diagnostic-only context on failure.

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[core]: ../hdf5-pure-core/README.md
[fs]: ../hdf5-pure-fs/README.md
[private]: src/__private.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
