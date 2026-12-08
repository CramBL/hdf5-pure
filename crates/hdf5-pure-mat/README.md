# hdf5-pure-mat

Provides MATLAB v7.3 (`.mat`) file conventions, layout helpers, and writers on top of
[hdf5-pure][facade], with optional `serde` serialization, deserialization, and typed value
models. Low-level HDF5 file reading and writing stay in the facade.

## Shared requirements

- **Compatibility:** emit on-disk structures that MATLAB's `load` accepts across supported
  releases, keeping format bounds conservative by default.
- **Checked conventions:** encode identifier rules, dimension ordering, string representations,
  and userblock headers in one place so writers produce consistent output.
- **Typed errors:** report format, shape, encoding, and caller failures through typed errors
  that preserve underlying causes.

## Performance and errors

| Concern        | Requirement                                                                                             |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| Allocation     | Avoid unnecessary allocation and copying on scalar and small-vector hot paths.                          |
| Representation | Keep configuration and metadata types compact and explicit.                                             |
| Errors         | Reject unsupported classes, mismatched shapes, and incompatible option combinations with typed errors.  |

For workspace-wide guidance, see [ARCHITECTURE.md][architecture], [CODE_STYLE.md][style],
and [TESTING.md][testing].

[facade]: ../../README.md
[architecture]: ../../ARCHITECTURE.md
[style]: ../../CODE_STYLE.md
[testing]: ../../TESTING.md
