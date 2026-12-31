---
name: h5lens
description: Run HDFGroup/h5lens corpus sweeps, compare hdf5-pure against static libhdf5, inspect HDF5 files with h5lens tools, and triage corpus failures.
---

# `h5lens` corpus and inspection workflow

This repository pairs the pure-Rust probe binary in `testing/h5lens-probe/` with the prebuilt
`h5p-lens` driver from `hdf5-pure/devtools` and the pinned upstream `HDFGroup/h5lens` corpus.

## Components

- `testing/h5lens-probe/`: workspace crate that builds `h5lens-probe` to open one HDF5 file
  through `hdf5-pure` under bounded depth, object, attribute, and byte limits and write one JSON
  line on stdout.
- `testing/h5lens-probe/h5lens.toml`: pins the upstream `HDFGroup/h5lens` commit, Python tool
  versions (`python_version`, `h5py_version`, `numpy_version`, `pyyaml_version`), per-file
  timeout and memory limits, and `[[expected_error]]` or `[[ignore]]` entries.
- `h5p-lens`: prebuilt driver downloaded from `hdf5-pure/devtools` into
  `tmp/h5p-lens/<tag>/h5p-lens` with SHA256 verification. Set `H5P_LENS_BIN` to override the
  binary path and `H5LENS_DIR` (default `/tmp/h5lens`) to change the upstream checkout and
  corpus directory.

## Prerequisites

- **GNU `poke`** on `PATH`: required by `policy`, `explain`, and `diff`.
- **`cmake` and a C++17 compiler**: required on first use of `markers` to build `h5markers`.
- **`uv`**: required by `corpus`, `diff`, and `mutate` to run upstream Python tools with the
  versions pinned in `testing/h5lens-probe/h5lens.toml`.

## Core recipes

| Recipe | Purpose |
| --- | --- |
| `just h5lens::sweep [VERSION] [*ARGS]` | Build `h5lens-probe` in release mode and run the full corpus sweep with static libhdf5 differential checks against `VERSION` (default latest from `just interop::hdf5-versions`). |
| `just h5lens::compare FILE` | Build `h5lens-probe` and compare its output against the embedded static libhdf5 oracle on `FILE` without building `tmp/hdf5`. |
| `just h5lens::info QUERY` | Show upstream `h5lens` expectation, case, and libhdf5 evidence records matching `QUERY`. |
| `just h5lens::fetch [*ARGS]` | Clone or update the pinned upstream `HDFGroup/h5lens` checkout in `H5LENS_DIR`. |
| `just h5lens::corpus [VERSION] [*ARGS]` | Generate the `h5policy` test corpus using libhdf5 `VERSION` (default latest from `just interop::hdf5-versions`). |

### `sweep` vs `compare` pass/fail rules

- Upstream corpus fixtures are classified as `valid`, `corrupt` (`malformed/`, `cve/`), or
  `other`.
- `sweep` requires `valid` fixtures to return `ok` and match the static libhdf5 manifest oracle
  unless listed in `[[expected_error]]` or `[[ignore]]` in `h5lens.toml`. Stale
  `[[expected_error]]` or `[[ignore]]` entries fail the sweep. For `corrupt` fixtures, `sweep`
  enforces bounded, crash-free execution (no panic, timeout, OOM, or abnormal exit) and reports
  `corrupt_rejected` and `corrupt_accepted` counts without failing when `hdf5-pure` accepts a
  fixture that libhdf5 rejects.
- `compare` runs the single-file differential oracle unconditionally and exits non-zero whenever
  `hdf5-pure` and libhdf5 disagree, including `pure ok, oracle err` on a `corrupt` fixture.

## Local inspection shortcuts

All local inspection recipes dispatch through `h5p-lens`, which resolves `FILE` against disk
first, then `$H5LENS_DIR/<FILE>`, then `$H5LENS_DIR/h5policy/tests/<FILE>`, fetching
`$H5LENS_DIR` if absent.

| Recipe | Purpose |
| --- | --- |
| `just h5lens::markers FILE [*ARGS]` | Build `h5markers` with CMake if absent and scan `FILE` for HDF5 signatures and markers. |
| `just h5lens::policy FILE [*ARGS]` | Run upstream `h5policy` in GNU poke (defaults to `--profile untrusted-strict` unless `--profile` is passed). |
| `just h5lens::explain FILE [*ARGS]` | Inspect `FILE` interactively or in batch mode (`-c CMD` or piped stdin) with upstream `h5explain` in GNU poke. |
| `just h5lens::libhdf5-probe FILE [VERSION] [*ARGS]` | Run upstream `h5policy-probe` against `tmp/hdf5/<VERSION>` (default latest) with `LD_LIBRARY_PATH`. |
| `just h5lens::diff [*ARGS]` | Run upstream `h5policy-diff` via `uv` with the Python, `h5py`, `numpy`, and `pyyaml` versions pinned in `h5lens.toml`. |
| `just h5lens::mutate [*ARGS]` | Run upstream `h5mutate` via `uv` with the Python, `h5py`, `numpy`, and `pyyaml` versions pinned in `h5lens.toml`. |

### `h5policy` exit codes and profiles

`h5policy` encodes verdicts in its exit status: `0` (`accept`), `1` (`accept_with_warnings`),
`2` (`reject_corrupt`), `3` (`reject_policy`), `4` (`reject_resource`), `5`
(`unsupported_coverage_gap`), and `70` (`internal_error`). Non-zero exits `1` through `5` are
valid verdicts, not tool failures, even though `just` prints a recipe-failed line after the JSON
output. Pass `--profile forensic` or `--continue-after-rejection` to keep walking past the first
rejection.

### `h5explain` batch mode and core commands

Run `just h5lens::explain FILE` for the interactive REPL, or use repeatable `-c CMD` flags or
piped stdin (`printf '...\n' | just h5lens::explain FILE`) for batch mode. `ARGS` are forwarded
as `h5explain` options before `FILE`, so positional offset arguments do not apply here. Jump to
a byte offset with `go (0xADDR#B)`.

Core commands: `info` (decode primitive at cursor), `root`, `ls`, `cd ("PATH")`,
`go (0xADDR#B)`, `msgs` (list object-header messages), `explain (N)` (decode message `N`),
`check` / `check_all` (run `h5policy` filtered to cursor / whole file), `dump` (hex dump), and
`traverse` (recursively walk chunk indexes).

## Triaging failures and auditing files

1. Run `just h5lens::sweep` after HDF5 reader, format writer, or `h5lens` tooling changes.
2. When a fixture fails, inspect upstream expectations and diff output:
   ```bash
   just h5lens::info <fixture>
   just h5lens::compare <fixture>
   just h5lens::policy <fixture>
   ```
3. Use `just h5lens::markers <fixture>`, `just h5lens::explain <fixture> -c root -c 'cd ("d")' -c msgs`,
   or `just h5lens::libhdf5-probe <fixture> 2.3.1 --json` to examine on-disk structures or
   exact-build libhdf5 behavior.
4. When auditing an HDF5 file written by `hdf5-pure`, pass its path to `just h5lens::policy`,
   `just h5lens::compare`, and `just h5lens::markers`.
5. Update `testing/h5lens-probe/h5lens.toml` only for genuine unsupported HDF5 features or
   approved strictness divergences (`[[expected_error]]`), or temporary open-issue skips
   (`[[ignore]]` with `reason` and `issue`). Delete stale entries whenever `hdf5-pure` starts
   accepting a fixture or upstream removes it.
