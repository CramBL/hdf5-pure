# Written by libhdf5

[HDF5 1.8.23 compatibility files][historical] are retained as frozen reference evidence.
Their notice records the producer, consumers, layout premises, and retention rationale.

Native interoperability tests construct fresh files through
`testing/test-util-hdf5/src/native/fixtures.rs`, under the optional `__libhdf5-1.10`
capability. `testing/crosscheck/tests/main/native_fixtures.rs` checks those files
across reader backends.

[historical]: 1.8/NOTICE.md
