# hdf5-pure-data

Implements HDF5 stored-value interpretation, encoding, selection, chunk planning, and output
assembly for [hdf5-pure][facade]. Shared definitions come from [hdf5-pure-core][core], wire
parsers and encoders from [hdf5-pure-format][format], filter execution from
[hdf5-pure-filter][filter], and metadata interpretation from [hdf5-pure-metadata][metadata]. File
access belongs to the facade.

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Scope

This crate processes HDF5 dataset and attribute payloads over caller-supplied bytes and checked
descriptors, returning decoded values, encoded payloads, and checked plans without performing file
I/O. Its scope covers value interpretation and encoding, checked selection and chunk planning,
fill-value behavior, chunk-payload preparation, and output assembly. File I/O, caching, placement,
edit orchestration, and durable publication stay in [hdf5-pure][facade].

## Shared requirements

- **Portability:** build with `no_std` and `alloc`, performing no file I/O. Expose
  workspace-only interfaces through [`__private`][private].
- **Checked state:** apply **parse, don't validate**. Establish datatype, dataspace, selection,
  encoding, and geometry relationships during construction, and retain checked state for
  subsequent operations.
- **Shared paths:** share core implementations across allocating and caller-supplied
  reusable-output paths.
- **Code size and dispatch:** keep generic adapters small. Place datatype, layout, and width
  dispatch outside element loops, and keep type-independent work in concrete helpers.
- **Storage and allocation:** borrow input and scratch views while their owners remain
  available, reuse caller-supplied buffers and scratch storage where useful, and retain
  allocations deliberately.
- **Errors:** preserve typed conversion, selection, filter, and resource failures with their
  causes. Construct diagnostic-only context on failure.

## Framing, progress, and output contracts

Define framing, progress, and initialized-output behavior for each operation:

- **Framing and output sizing:** specify whether an operation writes a known exact length,
  produces a variable-length payload (such as compressed chunks), or writes into a
  caller-supplied slice with explicit byte or element counts.
- **Incremental progress and initialized output:** specify how much of a caller-supplied output
  buffer is written and initialized on partial progress or failure. Compression and incremental
  assembly define progress and partial-output guarantees suited to their operations, whereas
  wire encoders keep output unchanged on error.
- **Fill and missing storage:** specify when an operation writes fill values for unallocated
  chunks, sparse selections, or empty dataspaces, and keep fill handling consistent across
  dataset and attribute paths.

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[core]: ../hdf5-pure-core/README.md
[format]: ../hdf5-pure-format/README.md
[filter]: ../hdf5-pure-filter/README.md
[metadata]: ../hdf5-pure-metadata/README.md
[private]: src/__private.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
