# hdf5-pure-fs

Implements HDF5 filesystem storage, file locking, and crash-safe durability for
[hdf5-pure][facade]. Shared definitions come from [hdf5-pure-core][core], and portable storage
traits, caching, and in-memory backends come from [hdf5-pure-io][io].

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Scope

This crate requires `std` and performs operating-system file I/O. Its scope covers file-backed
storage backends, platform file locking, atomic write and rename durability, directory sync, and
crash-ordered persistence primitives. High-level HDF5 file sessions and format semantics stay in
[hdf5-pure][facade] and the portable implementation crates.

## Shared requirements

- **Platform boundary:** require `std` and isolate operating-system file, lock, and sync
  behavior here. Expose workspace-only interfaces through [`__private`][private].
- **Checked state:** apply **parse, don't validate**. Establish file-handle, lock-guard, and
  staged-write invariants during construction, and retain checked state for subsequent operations.
- **Durability and cleanup:** release file handles before destructive cleanup or rename on
  platforms such as Windows, and preserve explicit sync ordering for crash safety.
- **Errors:** preserve typed I/O, locking, and durability failures with their causes. Construct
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
