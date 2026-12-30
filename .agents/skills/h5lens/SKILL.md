---
name: h5lens
description: Inspect HDF5 files, triage corpus failures, audit files written by hdf5-pure, and compare against libhdf5 using the HDFGroup/h5lens toolchain.
---

# Using h5lens

The recipes live in `scripts/h5lens.just` and manage the `HDFGroup/h5lens`
checkout configured in `scripts/h5lens-corpus.toml`. Recipes taking `FILE`
accept any filesystem path and resolve relative corpus paths automatically.

## 1. Triage corpus failures

Run the full corpus sweep and differential check:

```bash
just h5lens::sweep
```

When a fixture fails or produces a differential mismatch:

1. Check its expectation, `h5cve` family, `libhdf5-evidence.yml` status, and
   any matching `registry/cases/*.yml` write-up:

   ```bash
   just h5lens::info valid/attr_heap_ids.h5
   ```

2. Compare `corpus_probe --manifest` and `h5py` manifests side by side:

   ```bash
   just h5lens::compare valid/simple_dataset.h5
   ```

3. Record unsupported features or intentional strictness divergences under
   `[[expected_error]]` in `scripts/h5lens-corpus.toml`. Fix or report actual
   bugs and mismatches.

## 2. Audit files written or edited by hdf5-pure

- Run `h5policy` (defaults to `--profile untrusted-strict`):

  ```bash
  just h5lens::policy /path/to/output.h5
  just h5lens::policy /path/to/output.h5 --profile forensic
  ```

- Inspect object headers, links, and byte offsets interactively or in batch
  mode:

  ```bash
  just h5lens::explain /path/to/output.h5 -b -c root -c ls
  ```

- Scan raw on-disk HDF5 signatures:

  ```bash
  just h5lens::markers /path/to/output.h5
  ```

## 3. Check libhdf5 behavior and evidence

- Probe a file against a `tmp/hdf5/<version>` build (defaults to the latest
  release in `scripts/hdf5-releases.toml`):

  ```bash
  just h5lens::libhdf5-probe valid/simple_dataset.h5 --exercise generic
  just h5lens::libhdf5-probe /path/to/file.h5 --hdf5-version 1.14
  ```

- Cross-check `h5policy` against `h5py`, `h5dump`, and `h5debug`:

  ```bash
  just h5lens::diff examples/file.h5
  just h5lens::diff --dir valid
  ```

- Search `registry/cases/*.yml` and `registry/libhdf5-evidence.yml` by fixture
  name, family, finding identifier, or keyword:

  ```bash
  just h5lens::info cache_image_dependency_graph
  ```

## 4. Generate format mutations

```bash
just h5lens::mutate list --seed valid/continuation_chunks.h5
just h5lens::mutate apply --seed valid/continuation_chunks.h5 --recipe cont_zero_size --out /tmp/mutant.h5
```

## 5. Refresh the checkout or corpus

```bash
just h5lens::fetch
just h5lens::corpus
```

Pass `--clean` to `fetch` to reset the checkout, or run `corpus` to regenerate
the fixtures.
