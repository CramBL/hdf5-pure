# Architecture

## Layers

The workspace separates HDF5 semantics, byte representation, and file execution. Every portable
crate below the facade builds with `no_std` and `alloc` and performs no filesystem I/O under its
default features. `hdf5-pure-filter`, `hdf5-pure-io`, and `hdf5-pure-engine` define an optional
`std` feature, and `hdf5-pure-engine` defines an optional `fs` feature that enables
`hdf5-pure-fs`. `hdf5-pure-fs` requires `std` and performs filesystem I/O. Each crate's README
describes its scope in detail.

| Package | Responsibility | Depends on |
|---|---|---|
| `hdf5-pure-core` | Shared public types, such as `FormatError`, datatypes, addresses, and the superblock | Nothing |
| `hdf5-pure-space` | File-space allocation and free-space policy | core |
| `hdf5-pure-format` | On-disk structures and their byte encodings | core |
| `hdf5-pure-filter` | Filter algorithms and pipelines | core |
| `hdf5-pure-metadata` | Metadata interpretation, traversal, resolution, and structural planning | core, format, filter |
| `hdf5-pure-data` | Stored-value processing, selection, chunk planning, and output assembly | core, format, filter, metadata |
| `hdf5-pure-io` | Portable storage I/O traits, caching, emission, and mutable byte images | core |
| `hdf5-pure-fs` | OS file backends, deferred file creation, and advisory file locking | `hdf5-pure-core`, `hdf5-pure-io` |
| `hdf5-pure-engine` | Portable HDF5 file reading, writing, editing, and repacking engine | core, space, format, filter, metadata, data, `hdf5-pure-io`, optional `hdf5-pure-fs` |
| `hdf5-pure` | The public file API, storage access, editing, caching, durability, and MATLAB v7.3 support | core, space, format, filter, metadata, data, `hdf5-pure-io`, `hdf5-pure-fs` |

The facade bridges the layers. It reads bytes from storage, turns persisted free-space managers
into `hdf5-pure-space` state, has `hdf5-pure-format` encode what it writes, and owns
synchronization, superblock publication, reclamation, and crash ordering. Allocation decisions
belong to `hdf5-pure-space`, and `hdf5-pure-format` encodes the free-space managers that record
them.

Change workspace interfaces together with their callers when a safer or simpler design warrants
it. A change that breaks a supported public API follows [RELEASES.md](RELEASES.md).

## API compatibility

`hdf5-pure` is the stable public facade, and `hdf5-pure-core` is stable because it owns the
types the facade re-exports. The other crates carry no compatibility guarantee. Each exports its
implementation to the workspace through a hidden `__private` module. Apart from that module, the
format crate's root re-exports only `hdf5-pure-core` items, and the other crate roots export
nothing.

Public API of `hdf5-pure` never uses a type that an implementation crate owns. A shared type that
needs a stable identity across crates belongs in `hdf5-pure-core`, and the facade re-exports it
from there. Rust visibility, the `unnameable_types` lint, and review keep to this rule.
`cargo-semver-checks` compares the stable crates with their last release, using the profiles in
`scripts/api-profiles.toml`.

## Test helpers

`test-util` is independent of the implementation crates. Its byte builders, malformed inputs,
fixture and temporary paths, and allocation measurement give parser and layout tests inputs that
the code under test did not produce.

`test-util-hdf5` depends on `test-util`, the facade, and the implementation crates. It holds
fixtures built through the facade and helpers that compare the facade with reference libraries.
Its `libhdf5` and `__matio` features enable the native helpers, and release capability features
gate helpers that need newer libhdf5 APIs.

Native tests live in `crates/crosscheck` and in owner-local `native_crosschecks` modules. The
attribute macros of `test-util-macros`, re-exported by `test-util-hdf5`, gate those modules
without adding native features to the facade's public API. Helpers that need private
implementation details stay in [owner-local test-only support](TESTING.md#test-organization).

[TESTING.md](TESTING.md) defines test ownership, independent evidence, and suite selection.
