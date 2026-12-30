# Architecture

## Layers

The workspace separates HDF5 semantics, byte representation, and file execution into layers listed
from bottom to top. Lower crates never depend upward. Every crate below `hdf5-pure` except
`hdf5-pure-fs` builds with `no_std` and `alloc` and performs no filesystem I/O under its default
features. `hdf5-pure-fs` requires `std` and performs filesystem I/O. See each crate's `Cargo.toml`
and README for exact dependencies, optional features, and crate scope.

| Package | Responsibility |
|---|---|
| `hdf5-pure-core` | Shared public types, such as `FormatError`, datatypes, addresses, and the superblock |
| `hdf5-pure-space` | File-space allocation and free-space policy |
| `hdf5-pure-format` | On-disk structures and their byte encodings |
| `hdf5-pure-filter` | Filter algorithms and pipelines |
| `hdf5-pure-metadata` | Metadata interpretation, traversal, resolution, and structural planning |
| `hdf5-pure-data` | Stored-value processing, selection, chunk planning, and output assembly |
| `hdf5-pure-io` | Portable storage I/O traits, caching, emission, and mutable byte images |
| `hdf5-pure-fs` | OS file backends, whole-file output, file identity, and advisory file locking |
| `hdf5-pure-engine` | Portable HDF5 file reading, writing, editing, caching, durability, and repacking engine |
| `hdf5-pure-mat` | Portable MATLAB v7.3 (`.mat`) conventions on top of HDF5 |
| `hdf5-pure` | The stable public facade |

`hdf5-pure-engine` bridges the layers. It reads bytes from storage, turns persisted free-space
managers into `hdf5-pure-space` state, has `hdf5-pure-format` encode what it writes, and owns
synchronization, superblock publication, reclamation, and crash ordering. Allocation decisions
belong to `hdf5-pure-space`, and `hdf5-pure-format` encodes the free-space managers that record
them. `hdf5-pure` re-exports the public API from `hdf5-pure-core`, `hdf5-pure-engine`, and
`hdf5-pure-mat`.

Change workspace interfaces together with their callers when a safer or simpler design warrants
it. A change that breaks a supported public API follows [RELEASES.md](RELEASES.md).

## API compatibility

`hdf5-pure` is the stable public facade, and `hdf5-pure-core` is stable because it owns the
shared types the facade re-exports. The other crates have no independent compatibility guarantee.
Types that `hdf5-pure` re-exports from `hdf5-pure-engine` and `hdf5-pure-mat` follow the facade's
compatibility policy. Every crate below `hdf5-pure` except `hdf5-pure-mat` exports its
workspace-internal interfaces through a hidden `__private` module. Apart from that module,
`hdf5-pure-core` exports shared public types, `hdf5-pure-engine` exports public engine types,
`hdf5-pure-mat` exports public MAT v7.3 types, `hdf5-pure-format` re-exports only
`hdf5-pure-core` items, and the other crate roots export nothing.

The public API of `hdf5-pure` never exposes a type owned by an internal implementation crate. A
shared type that needs a stable identity across crates belongs in `hdf5-pure-core`, engine
types belong in `hdf5-pure-engine`, and MATLAB v7.3 types belong in `hdf5-pure-mat`. The facade
re-exports all three. Rust visibility, the
`unnameable_types` lint, and review keep to this rule. `cargo-semver-checks` compares the stable
crates with their last release, using the profiles in `scripts/api-profiles.toml`.

## Test helpers

`test-util` is independent of the implementation crates. Its byte builders, malformed inputs,
fixture and temporary paths, and allocation measurement give parser and layout tests inputs that
the code under test did not produce.

`test-util-io` depends only on `hdf5-pure-core` and builds with `no_std` and `alloc` under its
default features. It holds portable `ReadAt` and `Source` test adapters for memory-backed reads,
shared ownership, read counting and recording, metadata-origin overrides, and failure injection.
Its `std` feature enables synchronized read recording.

`test-util-hdf5` depends on `test-util`, `hdf5-pure-engine`, and lower implementation crates,
not the root `hdf5-pure` facade. It holds fixtures built through `hdf5-pure-engine` and helpers
that compare `hdf5-pure-engine` with reference libraries. Its `libhdf5` and `__matio` features
enable the native helpers, and release capability features gate helpers that need newer libhdf5
APIs.

Native tests live in `testing/crosscheck` and in owner-local `native_crosschecks` modules. The
attribute macros of `test-util-macros`, re-exported by `test-util-hdf5`, gate those modules
without adding native features to the facade's public API. Helpers that need private
implementation details stay in [owner-local test-only support](TESTING.md#test-organization).

`testing/h5lens-probe` builds a pure-Rust single-file probe for `hdf5-pure` and holds the pinned
`HDFGroup/h5lens` corpus config (`h5lens.toml`). The `just h5lens::*` recipes run it via the
`h5p-lens` driver (see [testing/h5lens-probe/README.md](testing/h5lens-probe/README.md)).

[TESTING.md](TESTING.md) defines test ownership, independent evidence, and suite selection.
