# hdf5-pure-fs

Implements operating-system file backends, deferred file creation, advisory file locking, and
file helpers for [hdf5-pure][facade]. Shared definitions come from [hdf5-pure-core][core], and
portable storage traits, caching, and mutable byte images come from [hdf5-pure-io][io].

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Scope

This crate requires `std` and performs operating-system file I/O. Its scope covers file-backed
storage backends and borrowed file readers, deferred file creation, non-blocking advisory file
locking, and file helpers for opening, reading, writing, and loading mirror images. HDF5 file
sessions, crash ordering, and format semantics stay in [hdf5-pure][facade] and the portable
implementation crates.

## Shared requirements

- **Platform boundary:** require `std` and isolate operating-system file, lock, and sync
  behavior here. Expose workspace-only interfaces through [`__private`][private].
- **Checked state:** apply **parse, don't validate**. Establish file-handle, length-bound, and
  lock-mode invariants during construction or parsing, and retain checked state for subsequent
  operations.
- **Handle lifecycle:** release file handles before destructive cleanup on platforms such as
  Windows, flush before syncing open handles, and leave deferred destinations untouched until the
  first write.
- **Errors:** preserve typed I/O and locking failures with their causes. Construct
  diagnostic-only context on failure.

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[core]: ../hdf5-pure-core/README.md
[io]: ../hdf5-pure-io/README.md
[private]: src/__private.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
