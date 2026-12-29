---
name: benchmarking
description: Add, run, or review benchmarks in hdf5-pure, and measure a performance change against them.
---

# Benchmarking

The rules are in the Benchmarks section of `TESTING.md`. This skill is the
procedure that applies them.

## 1. Read first

- The Benchmarks section of `TESTING.md`.
- `benches/chunked_dataset.rs` and `benches/dataset_appends.rs`, the examples.
- `benches/benchmark-util/src/lib.rs`, for the entry point, `WorkloadAxis`, and
  `benchmark_case_name!`.
- `testing/test-util/src/values.rs`, for the value generators.

Extend an existing target when the change affects what it measures. Add a
target when the change affects an operation no target measures.

## 2. Choose the workload

- Name the operation the change affects, and the public API that reaches it.
- List the axes the change is sensitive to: for example the filter pipeline,
  the chunk layout and index, element width, the values, the batch lengths, or
  in-memory versus file storage. Keep the axes the change affects and leave out
  the rest.
- Pick a few cases per axis: a typical workload and the extreme the change
  targets. Include input the code predicts well and input it predicts poorly.
- Size the data so one iteration takes long enough to measure and short enough
  to repeat. Report `Throughput::Bytes` of the decoded data.

## 3. Write the benchmark commit

Write the benchmark on the commit before the change and commit it alone.
Follow the examples:

- Each axis is an enum implementing `WorkloadAxis`.
- Each case asserts its result, for example a round trip, before it is
  measured.
- Setup runs outside the measurement through `iter_batched`. A routine that
  returns a value whose drop is expensive returns it, so the drop also happens
  outside the measurement.
- The target is a `[[bench]]` entry in `Cargo.toml` with `harness = false`, its
  required features, and a one-line comment saying what it measures.

Check the commit:

```bash
just clippy-full
cargo bench --locked --bench <target> -- --test
```

The second command runs every case once, including its assertions.

## 4. Measure the change

```bash
git switch --detach <benchmark-commit>
cargo bench --locked --bench <target> -- --save-baseline before
git switch <branch>
cargo bench --locked --bench <target> -- --baseline before
```

- An adjustment to the benchmark goes into the benchmark commit as a `fixup!`.
  Then record the baseline again.
- Run both sides in the same session, with the same features and toolchain, on
  an otherwise idle machine.
- Before switching to the change, run the benchmark commit again with
  `--baseline before`. The code is the same, so the difference it reports for a
  case is that case's noise. If the noise is too large to show the effect you
  are looking for, record the baseline again.
- Pinning can save a long search when measurements stay noisy, above all on a
  hybrid CPU with performance (P) and efficiency (E) cores
  (`lscpu -e=CPU,CORE,MAXMHZ`). Build with `--no-run` first, then run both sides
  under `taskset -c ...`:
  - For single-threaded benchmarks, pin to one P-core (`taskset -c <cpu>`)
    other than core 0, which often handles interrupts and other system work.
  - For multi-threaded benchmarks on hybrid CPUs, pin to the P-core CPU mask
    (`taskset -c <p-core-mask>`, excluding E-cores) so worker threads stay on
    homogeneous fast cores and avoid slower E-cores. Do not pin a
    multi-threaded benchmark to a single core: that serializes its threads and
    measures something else.
  - When unsure on a homogeneous CPU, do not pin.
- Rerun a case that moves by more than its noise before trusting it. When it is
  still in doubt, record both sides again.
- Find which part of the change produces the gain, for example by reverting that
  part and measuring again.

## 5. Report

- The benchmarks that support the claim and the commands that reproduce it.
- What was measured and the conclusion, in a short paragraph.
- A table of every case with its before, after, and change, with units.
- The cases that got slower, and whether real workloads reach them.
