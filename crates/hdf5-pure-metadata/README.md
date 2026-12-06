# hdf5-pure-metadata

Implements HDF5 metadata interpretation, traversal, resolution, and pure structural planning for
[hdf5-pure][facade]. Shared definitions come from [hdf5-pure-core][core], wire parsers and
encoders from [hdf5-pure-format][format], and filter execution from [hdf5-pure-filter][filter].
File access belongs to the facade.

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Scope

This crate reads and interprets HDF5 metadata structures over caller-supplied bytes or
[`ReadAt`][read-at] readers, returning resolved metadata, structural traversals, and checked
ranges without performing file I/O. Its scope covers address translation and coordinate-typed
views, superblock and object-header interpretation, heap and index traversal, shared-message and
path resolution, and metadata storage policy. File I/O, caching, synchronization, and durable
publication stay in [hdf5-pure][facade].

## Shared requirements

- **Portability:** build with `no_std` and `alloc`, performing no file I/O. Expose
  workspace-only interfaces through [`__private`][private].
- **Checked state:** apply **parse, don't validate**. Establish widths, address interpretation,
  structural choices, and reference relationships during construction, and retain checked
  context and format distinctions for subsequent operations.
- **Shared paths:** share traversal and resolution implementations across resident and
  externally acquired bytes.
- **Code size:** keep generic acquisition and callback adapters small. Put type-independent
  traversal work, diagnostics, and result construction in concrete helpers.
- **Storage and allocation:** borrow views while their owners remain available, reuse prepared
  context and scratch storage where useful, and retain backing allocations deliberately while
  accounting for their full retained size.
- **Errors:** preserve typed acquisition, format, interpretation, and resource failures with
  their causes. Construct diagnostic-only context on failure.

## Progress and failure contracts

Define progress and failure behavior for each operation:

- **Explicit traversal accounting:** track node identity and work bounds during expansion,
  respecting the different semantics of object graphs and metadata trees.
- **Targeted work:** support targeted lookup and visitation, collecting retained results only
  when the caller requests them.
- **Typed failure separation:** distinguish acquisition failures, format or interpretation
  failures, and resource or work-limit failures.

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[core]: ../hdf5-pure-core/README.md
[format]: ../hdf5-pure-format/README.md
[filter]: ../hdf5-pure-filter/README.md
[read-at]: ../hdf5-pure-core/src/read_at.rs
[private]: src/__private/mod.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
