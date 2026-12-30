# hdf5-pure-h5lens-probe

Pure-Rust single-file probe binary and pinned corpus configuration for testing `hdf5-pure`
against the [HDFGroup/h5lens][upstream] corpus.

## Role in the `h5lens` workflow

The companion `h5p-lens` driver in [hdf5-pure/devtools][devtools] manages corpus checkouts,
fixture generation, process isolation, differential manifest comparison against `libhdf5`, and
upstream tool dispatch. This unpublished workspace crate stays in `hdf5-pure` so the probe
compiles directly against the branch under test without linking `libhdf5`.

- `h5lens-probe` opens one HDF5 file through `hdf5-pure` under bounded depth, object, attribute,
  and byte limits, then writes one `schema_version: 1` JSON line on stdout.
- [h5lens.toml][config] pins the upstream [HDFGroup/h5lens][upstream] commit, Python tool
  versions, per-file process limits, and expected-error or ignore entries for this repository.

## Usage

```bash
cargo run --locked -p hdf5-pure-h5lens-probe --bin h5lens-probe -- path/to/file.h5
cargo run --locked -p hdf5-pure-h5lens-probe --bin h5lens-probe -- --manifest path/to/file.h5
cargo nextest run --locked -p hdf5-pure-h5lens-probe
```

The workspace recipes (`just h5lens::sweep`, `just h5lens::compare`, and `just h5lens::info`)
build `h5lens-probe` and pass it with [h5lens.toml][config] to `h5p-lens`.

## Maintenance

- `[[expected_error]]` lists valid or policy fixtures that `hdf5-pure` rejects because of an
  unsupported HDF5 feature or an approved strictness divergence.
- `[[ignore]]` skips a fixture that crashes or hangs while an issue is open. Each entry records
  a `reason` and an `issue` reference.
- Stale entries fail the sweep. When a fixture is removed upstream or `hdf5-pure` begins to
  accept it, delete its entry from [h5lens.toml][config].
- To bump the pinned upstream corpus, update `commit` in [h5lens.toml][config] and run
  `just h5lens::sweep` to verify all fixtures and prune stale entries.

For workspace-wide testing guidance, see [ARCHITECTURE.md][architecture] and
[TESTING.md][testing].

[upstream]: https://github.com/HDFGroup/h5lens
[devtools]: https://github.com/hdf5-pure/devtools
[config]: h5lens.toml
[architecture]: ../../ARCHITECTURE.md
[testing]: ../../TESTING.md
