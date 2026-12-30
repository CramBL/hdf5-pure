# hdf5-pure-h5lens-probe

Single-file `hdf5-pure` probe and pinned config for the [HDFGroup/h5lens][upstream] corpus.
Driven by `h5p-lens` from [hdf5-pure/devtools][devtools].

## Usage

```bash
just h5lens::sweep
just h5lens::compare valid/complex_dataset.h5
just h5lens::info valid/attr_heap_ids.h5
```

## Files

- [h5lens.toml](h5lens.toml): pinned upstream commit, Python tool versions, limits, and expected
  errors.
- [scripts/h5lens.just](../../scripts/h5lens.just): workspace recipes that build `h5lens-probe`
  and run `h5p-lens`.
- [.github/workflows/interop.yml](../../.github/workflows/interop.yml): CI job that runs
  `just h5lens::sweep`.

[upstream]: https://github.com/HDFGroup/h5lens
[devtools]: https://github.com/hdf5-pure/devtools
