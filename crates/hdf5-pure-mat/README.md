# hdf5-pure-mat

Implements portable MATLAB v7.3 (`.mat`) conventions on top of HDF5 for [hdf5-pure][facade].
Shared definitions come from [hdf5-pure-core][core] and HDF5 file operations from
[hdf5-pure-engine][engine].

Use [hdf5-pure][facade] in applications. This crate has no independent compatibility guarantee and
its API may change in any release.

## Scope

This crate builds with `no_std` and `alloc` and performs no filesystem I/O under its default
features. Its scope covers MATLAB v7.3 format conventions, builders, typed views, and `serde`
serialization and deserialization layered over HDF5: `MatBuilder`, `StructWriter`, `CellWriter`,
streaming `DataProducer` block writes, `MATLAB_class` values, 512-byte userblock headers, writer
options, error types, dimension mapping, identifier validation, UTF-16 helpers, MCOS string object
layouts, explicit 2-D `Matrix` and complex value wrappers, decoded MCOS opaque and table views, and
`serde`-based MAT v7.3 serialization and deserialization. Optional `std`, `fs`, `deflate`,
`fast-deflate`, `serde`, and `num-complex` features enable `std::io::Error` integration,
`std::io::Write` and file-path I/O, `serde` serialization, deserialization, and typed views,
`num_complex::Complex` bulk array support, and corresponding [hdf5-pure-engine][engine]
capabilities.

## Shared requirements

- **Portability:** build with `no_std` and `alloc` by default, performing no filesystem I/O. Gate
  standard-library support behind `std` and filesystem support behind `fs`.
- **Checked state:** apply **parse, don't validate**. Parse class names, userblock headers, and
  configuration invariants at boundaries so downstream code uses checked values.
- **Errors:** report format, configuration, and underlying HDF5 failures through typed errors with
  preserved causes.

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[core]: ../hdf5-pure-core/README.md
[engine]: ../hdf5-pure-engine/README.md
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
