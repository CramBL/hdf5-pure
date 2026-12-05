# hdf5-pure-metadata

HDF5 metadata interpretation, traversal, resolution, and pure structural planning in
[hdf5-pure][facade].

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Responsibilities and boundaries

This crate is the workspace home for object-header collection, object and link lookup,
attribute metadata access, shared-message and heap-object resolution, index traversal,
chunk-location enumeration, metadata storage-range discovery, and pure structural planning
(such as compact or dense storage selection and object-graph transformations). Planning
operations return structural results and checked ranges to their callers.

| Neighbor | Boundary |
| --- | --- |
| [Core][core] (`hdf5-pure-core`) | Owns shared public definitions. Implementation-specific contexts and plans belong in this crate. |
| [Format][format] (`hdf5-pure-format`) | Owns wire layouts, parsers, encoders, locators, and checked references. |
| [Filter][filter] (`hdf5-pure-filter`) | Executes filter pipelines on filtered metadata blocks. |
| [Data][data] (`hdf5-pure-data`) | Owns stored-value processing, dataset selection, and output assembly. |
| Acquisition | Supplies metadata bytes through a portable boundary with no direct file I/O. Immutable interpretation context, mutable traversal state, and session ownership stay separate. |
| [Space][space] (`hdf5-pure-space`) | Owns file-space allocation and free-space policy. |
| File sessions ([`hdf5-pure`][facade]) | Own whole-file placement, edit orchestration, storage mutation, source revision consistency, mutation invalidation, publication, and reclamation. |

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
[data]: ../hdf5-pure-data/README.md
[space]: ../hdf5-pure-space/README.md
[private]: src/__private.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
