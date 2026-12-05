# hdf5-pure-metadata

HDF5 metadata interpretation, traversal, resolution, and pure structural planning in
[hdf5-pure][facade].

Use [hdf5-pure][facade] in applications. This package exports only the hidden
[`__private`][private] module, which is internal and may change in any release.

## Responsibilities and boundaries

This crate owns portable HDF5 metadata interpretation, traversal, resolution, and pure
structural planning, returning structural results and checked ranges to callers without file I/O.

Implemented in this crate:

- **Address interpretation ([`src/address.rs`][address]):** relocated base and end-of-file
  reconciliation and stored-address translation (`ImageBounds`, `ImageFormat`, `AddressMap`)
- **Object paths ([`src/object_path.rs`][object-path]):** HDF5 object path and soft link target
  parsing and normalization (`ObjectPath`, `ObjectPathBuf`, `LinkName`, `LinkNameBuf`,
  `SoftLinkPath`)
- **Object-graph traversal ([`src/object_graph.rs`][object-graph]):** iterative hard-link graph
  discovery, link pruning, and tree verification (`ObjectGraph`, `ObjectTree`, `ObjectTraversal`,
  `TraversalBudget`)
- **Attribute storage policy ([`src/attribute_policy.rs`][attribute-policy]):** compact and dense
  attribute storage selection from checked object-header thresholds (`AttributePolicy`,
  `AttributeStorage`)
- **Coordinate views ([`src/view/mod.rs`][view]):** physical- and stored-coordinate views over
  `ReadAt` readers and resident images, with checked range reads (`PhysicalView`, `StoredView`,
  `PhysicalBytes`, `StoredBytes`, `RangeReader`)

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
[private]: src/__private.rs
[address]: src/address.rs
[object-path]: src/object_path.rs
[object-graph]: src/object_graph.rs
[attribute-policy]: src/attribute_policy.rs
[view]: src/view/mod.rs
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
