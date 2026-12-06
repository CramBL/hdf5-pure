# Architecture

## The pipeline

The workspace separates HDF5 semantic policy, byte representation, and file execution.
`hdf5-pure-core` owns shared types exposed through the `hdf5-pure` API.
`hdf5-pure-space` owns pure HDF5 file-space allocation and free-space policy.
`hdf5-pure-format` defines on-disk structures and their byte encodings.
`hdf5-pure-metadata` owns portable HDF5 metadata interpretation, traversal, resolution, and pure
structural planning.
`hdf5-pure-data` owns portable HDF5 stored-value processing, selection, chunk planning, and output
assembly.
`hdf5-pure` depends on the active implementation crates and retains the file API, storage
access, and crash-safe publication.

| Package | Responsibility |
|---|---|
| `hdf5-pure-core` | Shared public definitions, including `FormatError`, datatype types, maximum extents, message identifiers, base and stored addresses, the superblock, and the File Space Info message |
| `hdf5-pure-space` | Semantic file-space allocation policy, reusable-space state, PAGE rules, and semantic free-space manager planning |
| `hdf5-pure-format` | Checked byte reads, checksums, message flags, object headers and the version 2 object header writer, the Link Info message parser, and parsers and encoders for the superblock, for datatype, dataspace, layout, fill-value, filter-pipeline, link, attribute info, and File Space Info messages, and for shared message references |
| `hdf5-pure-filter` | Filter algorithms and execution primitives |
| `hdf5-pure-metadata` | Portable HDF5 metadata interpretation, heap and index traversal, reference and path resolution, and metadata storage planning |
| `hdf5-pure-data` | Portable HDF5 stored-value encoding, decoding, selection, chunk planning, and output assembly |
| `hdf5-pure` | File access, object navigation, chunk lookup, editing, caching, free-space manager I/O and durability, the public file API, and MATLAB v7.3 support |

`hdf5-pure-space` depends only on `hdf5-pure-core`. It decides which ranges are reusable, which
ranges satisfy allocations, how PAGE transitions and returned space change semantic state, and
which free extents belong to each HDF5 free-space manager. It is permanently portable and uses
`no_std` with `alloc`. It does not represent file access provided by the operating system and owns no file access,
locking, synchronization, or durability protocol.

`hdf5-pure-format` parses bytes supplied by its caller and encodes HDF5 binary structures. It owns
the FSHD and FSSE byte representation, including structural parsing, field widths, and checksums.
It does not decide allocation policy.

`hdf5-pure-metadata` builds on `hdf5-pure-core`, `hdf5-pure-format`, and `hdf5-pure-filter` with
`no_std` and `alloc` and performs no file I/O. It interprets HDF5 metadata structures over
caller-supplied bytes or `ReadAt` readers, covering address translation, superblock and
object-header resolution, heap and index traversal, shared-message and path resolution, and
metadata storage policy.

`hdf5-pure` bridges those layers. It obtains bytes from storage, converts persisted manager data to
semantic space state, assigns manager slots and block addresses, passes manager blocks to
`hdf5-pure-format` for encoding, writes them, and owns synchronization, superblock publication,
reclamation, and crash ordering.

Change workspace interfaces together with their callers when a safer or simpler design
warrants it. When a change breaks a supported public API, follow the versioning and changelog
rules in [RELEASES.md](RELEASES.md). Each package supports `no_std` with `alloc` for its portable
paths.

## API compatibility

| Package | Compatibility |
|---|---|
| `hdf5-pure` | The primary stable public facade |
| `hdf5-pure-core` | Stable: a small portable crate that owns the canonical shared public types |
| `hdf5-pure-data`, `hdf5-pure-filter`, `hdf5-pure-format`, `hdf5-pure-metadata`, and `hdf5-pure-space` | No independent compatibility guarantee at this time |

`hdf5-pure-data`, `hdf5-pure-filter`, `hdf5-pure-format`, `hdf5-pure-metadata`, and
`hdf5-pure-space` export their implementation surfaces to the other workspace crates through a
hidden `__private` module each. Besides that module, the format crate's root exports only
`hdf5-pure-core` items, and the data, filter, metadata, and space crate roots export nothing.

Public API exposed by `hdf5-pure` does not use types canonically owned by an
implementation crate. A shared type that needs a stable identity across crate
boundaries belongs in `hdf5-pure-core`, and the facade re-exports it directly
from there. Rust visibility, the `unnameable_types` lint and review keep to
this rule. The facade's re-exported types belong to its API even though
`hdf5-pure-core` owns their definitions.

`cargo-semver-checks` compares supported public APIs with their released versions
using the profiles in `scripts/api-profiles.toml`.

The first release containing the core crate compares against the last
release that defined those types in `hdf5-pure`. Three ownership-move lints are
downgraded for that baseline, and a rustdoc comparison checks the moved type
shapes and root paths. This bridge is temporary: after publishing the first
release containing `hdf5-pure-core`, the release maintainer removes it as
described in `RELEASES.md`. The checker rejects the bridge once the published
`hdf5-pure` baseline advances.

## Test helpers

`test-util` is independent of the implementation crates. It holds byte builders, malformed inputs,
fixture paths, temporary paths, and allocation measurement. Its byte builders provide independent
inputs for parser and layout tests.

`test-util-hdf5` depends on `test-util` and the implementation crates. It holds fixtures built through
the facade and helpers for comparing the facade with reference libraries. The native dependencies
are optional. The `libhdf5` and `__matio` features enable their respective helpers.
Release capability features gate helpers that need newer libhdf5 APIs.

The facade's tests and `crates/crosscheck` both use these helper packages. Cargo feature unification
can enable native helpers for facade unit tests in an interoperability run. The crosscheck package
is therefore one entry point for native tests, alongside owner-local `native_crosschecks` modules.
The attribute macros in `test-util-macros`, re-exported by `test-util-hdf5`, gate those modules
without adding native features to the facade's public API. Helpers that need access to private implementation details stay in
[owner-local test-only support](TESTING.md#test-organization).

[TESTING.md](TESTING.md) defines test ownership, independent evidence, and suite selection.
