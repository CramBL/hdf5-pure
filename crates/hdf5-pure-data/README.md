# hdf5-pure-data

HDF5 stored-value interpretation, encoding, selection, chunk planning, and output assembly in
[hdf5-pure][facade].

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Responsibilities and boundaries

This crate is the workspace home for HDF5 stored-value processing for dataset and attribute
consumers. Its scope covers value interpretation and encoding, checked selection and chunk
planning, fill-value behavior, supplied-payload transformations, and output assembly.
Operations accept caller-supplied payloads and checked descriptors and return decoded values,
encoded payloads, or checked plans to their callers.

| Neighbor | Boundary |
| --- | --- |
| [Core][core] (`hdf5-pure-core`) | Owns shared public definitions. Implementation-specific plans, encoders, and value-processing contexts belong in this crate. |
| [Format][format] (`hdf5-pure-format`) | Owns wire layouts, parsers, encoders, locators, and checked references for HDF5 binary structures. |
| [Filter][filter] (`hdf5-pure-filter`) | Executes filter algorithms and pipelines on chunk payloads. |
| [Metadata][metadata] (`hdf5-pure-metadata`) | Owns object-header interpretation, index traversal, metadata resolution, chunk-location enumeration, and pure structural planning. |
| Acquisition | Supplies raw dataset and attribute payload bytes through a portable boundary with no direct file I/O. |
| [Space][space] (`hdf5-pure-space`) | Owns file-space allocation and free-space policy. |
| File sessions ([`hdf5-pure`][facade]) | Own whole-file placement, edit orchestration, storage I/O, caching, source revision consistency, publication, and reclamation. |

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
[space]: ../hdf5-pure-space/README.md
[private]: src/__private.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
