# Testing

## Test design

Prefer integration tests through the owning crate's public API. Use unit tests for
focused coverage of internal algorithms and invariants.

Cover new or changed public behavior with tests.

Keep each test focused on one behavior or invariant. Use all the assertions
needed to establish it. Split tests that cover unrelated scenarios.

Use named `rstest` cases when inputs vary and the behavior and assertions stay
the same. Write separate tests when combining cases requires branches or
elaborate setup.

Assert specific error variants and fields using the [exact-error rules][errors].

### Test examples

- The [complex datatype tests][complex-tests] focus on one invariant at a time
  and use named `rstest` cases for component sizes and byte orders.
- The [object header continuation tests][continuation-tests] build malformed
  bytes at runtime and check the error through two read paths.
- The [dense attribute tests][dense-attribute-tests] check files written by
  libhdf5 and use libhdf5 to read independently constructed fixtures.

## Test organization

| Test | Location |
| --- | --- |
| Ordinary integration tests | One target per crate. Declare modules in `tests/main/main.rs`, for example `tests/main/append.rs` and `tests/main/edit_reference_counts.rs`. |
| Private unit tests | The owning module's `#[cfg(test)] mod tests`, inline or in a separate file. A `tests/mod.rs` follows the [module-index rule][modules]. |
| Native crosschecks | `testing/crosscheck/tests/main/` for external tests, or an owner-local `native_crosschecks` module with the existing [capability gate][architecture]. |

Keep separate targets for process-wide allocators, fixture binaries, WASM,
fuzzing, benchmarks, and [API-profile checks][profiles]. The API check selects
`format_reexports` by target name, including without `std`. Keep the
[`#[non_exhaustive]` checks][seals] outside the defining crate.

Before writing a local fixture builder, raw HDF5 structure encoder, or
`ReadAt`/`Source` test double, inspect `test-util`, `test-util-io`, and
`test-util-hdf5` and extend an existing shared helper to avoid duplicating it
locally. Keep a helper in the owning test module only when it needs private
access or is a one-test wrapper built on a shared helper. Follow the
[helper crate dependency rules][architecture].

### Test support in the library implementation

Keep test-only fields, reports, counters, and partial-execution modes out of
library algorithms. Keep allocation-ownership checks and resource accounting
that the operation requires.

When testing I/O failures, inject faults at the I/O boundary so the library
handles them through its usual path.

## Fixtures and format conformance

Generate ordinary regression fixtures at test runtime in Rust.

- Use `libhdf5` (the `hdf5-metno` package) to generate reference files. Put shared
  libhdf5 helpers in `test-util-hdf5`.
- Use `test-util` to construct raw HDF5 structures, unusual layouts, and
  malformed inputs.
- Use `test-util-io` for portable `ReadAt`/`Source` test doubles and I/O fault
  injection.
- Use hdf5-pure to generate files when testing its writing behavior.

Describe valid fixtures with checked types. Follow parse, don't validate. Use
raw bytes or explicit mutations for deliberate corruption.

When testing on-disk format conformance, compare against independently constructed
bytes or observations from libhdf5. A roundtrip through hdf5-pure alone may miss
shared reader/writer defects.

Do not add C generators, Python or h5py scripts, or committed HDF5 binaries for
ordinary regressions. Retain historical or externally produced fixtures when
their original bytes are needed to establish compatibility or reproduce a defect.
Record where each file came from and what it tests in the [fixture notices][fixtures]. Use
`test_util::data` or `copy_data` for runtime paths to committed fixtures.

## Specialized testing

Apply only the requirements for the testing methods your change needs.

| Category | Guidance | Reference |
| --- | --- | --- |
| Native interoperability | Compare against independent observations from libhdf5 or libmatio. Selected cases fail on missing prerequisites or protocol errors. Preserve the native locking contract. Verify nextest and CI selection when adding or moving cases. | [Interop recipes][interop], [native locking][locking], [interop profiles][nextest] |
| Unsafe code and portability | Exercise affected cases under Miri and in the target and feature configurations they depend on. | [Miri][soundness], [portability][portability] |
| Allocation testing | Assert resource bounds and verify allocation measurements. Justify and bound resource increases using comparable workloads and measurement intervals. | [Allocation measurements][allocation], [baseline recipes][soundness] |
| Property testing | Use bounded, shrinkable cases with explicit persistence paths. Preserve seeds and minimized regressions. | [Property tests][properties] |
| Differential fuzzing | Compare equivalent operations, including errors. Document permitted differences and bound traversal and resources. | [Differential target][differential] |
| Snapshots | Normalize irrelevant variation and inspect changes. Keep resource-bound assertions when updating snapshots. | [Free-space snapshots][snapshots] |
| Child processes | Bound fixture startup and execution. Clean up children and fail the parent on infrastructure errors. | [Fixture binary][child], [target declaration][targets], [interrupted writer test][child-example] |
| Mutation testing | Run diff-scoped mutation tests on changed library lines before opening a pull request. Record verified equivalent or looping exclusions with their rationale. | [Mutation config][mutants-config], [suites][mutants-suites], [mutants recipes][mutants], [mutants workflow][mutants-workflow] |
| Doctests | Prefer executable examples. Justify `no_run` beside the example. Preserve public API and diagnostic checks. | [Documentation style][docstyle], [API checks][api] |

## Extended tests

Use the extended suite for tests that would significantly increase ordinary suite
runtime, such as endurance tests. Prefix their names with `extended_` and keep
them alongside related tests.

CI runs these cases separately using the [nextest profiles][nextest] `extended`
and `extended-interop`.

## Benchmarks

Declare each target's entry point with `benchmark_util::benchmark_entry_point!`.
The [chunked dataset][chunked-dataset-bench] and [dataset append][append-bench]
benchmarks are the examples to follow.

- Measure through the public API of `hdf5-pure`, without widening visibility or
  importing `__private`.
- Generate values with `test_util::values`, and cover input the code predicts
  well and input it predicts poorly.
- Vary only the workload axes the change affects, and name cases with
  `benchmark_case_name!`.
- Assert each case's result before measuring it.
- Keep production code independent of benchmark workloads.

Commit the benchmark before the change and use that commit as the baseline. A
performance claim gives a before and after table for every case, with units.

## Running tests

Run from the repository root. Verify that focused selections execute the intended cases.

| Suite | Recipes |
| --- | --- |
| Ordinary workspace | `just test`, `just test-full` |
| Extended workspace | `just test-extended`, `just test-extended-full` |
| Doctests | `just doctest`, `just doctest-full` |
| Native interoperability | `just interop::test-bundled`, `just interop::test-hdf5 <version>` |
| Extended native interoperability | `just interop::test-extended-bundled`, `just interop::test-extended-hdf5 <version>` |
| Mutation testing | `just mutants::diff` |
| Benchmarks | `cargo bench --locked --bench <target>`, with `-- --test` to run each case once |

The `-full` recipes enable the full public feature profile. Use
`just --list <module>` for recipes in the specialized suites.
A recipe adds its arguments, such as a test-name filter, to its default
selection. `-p <package>` or `--workspace` replaces the selection, along with
the features a `-full` recipe adds.

[architecture]: ARCHITECTURE.md#test-helpers
[profiles]: .config/api-profiles.toml
[seals]: tests/main/seals.rs
[fixtures]: tests/data/NOTICE.md
[errors]: CODE_STYLE.md#assert-the-exact-error
[modules]: CODE_STYLE.md#modules
[complex-tests]: crates/hdf5-pure-core/tests/main/complex.rs
[continuation-tests]: tests/main/object_header_continuation.rs
[dense-attribute-tests]: testing/crosscheck/tests/main/dense_attributes.rs
[nextest]: .config/nextest.toml
[interop]: scripts/interop.just
[locking]: testing/test-util-hdf5/src/lock.rs
[soundness]: scripts/soundness.just
[mutants]: scripts/mutants.just
[mutants-config]: .cargo/mutants.toml
[mutants-suites]: .config/mutants-suites.toml
[mutants-workflow]: .github/workflows/mutants.yml
[portability]: scripts/portability.just
[allocation]: testing/test-util/src/allocation.rs
[properties]: crates/hdf5-pure-filter/src/scaleoffset/tests/properties.rs
[differential]: fuzz/streaming_differential.rs
[snapshots]: testing/crosscheck/tests/main/file_space_oracle.rs
[child]: testing/crosscheck/tests/fixtures/interrupted_writer.rs
[child-example]: testing/crosscheck/tests/main/owned_swmr.rs
[targets]: testing/crosscheck/Cargo.toml
[docstyle]: DOC_STYLE.md
[api]: scripts/api.just
[chunked-dataset-bench]: benches/chunked_dataset.rs
[append-bench]: benches/dataset_appends.rs
