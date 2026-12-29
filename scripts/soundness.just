set lazy

import "constants.just"
set working-directory := ".."

# Features shared by native checks and the memory Miri batch.
MIRI_MEMORY_FEATURES := "std"
# Cache synchronization family in the memory Miri batch.
MIRI_MEMORY_FAMILIES := "nosync"
# Primitive byte-copy, conversion, and dense assembly tests in `hdf5-pure-data`.
MIRI_DATA_FAMILIES := "primitive_bytes::tests primitive::tests read_execution::tests::dense_assembly"
# Features enabled for the `hdf5-pure-mat` Miri batch.
MIRI_MAT_CRATE_FEATURES := "serde,num-complex"
# Producer error-slot, complex byte-view, and matrix transpose tests in `hdf5-pure-mat`.
MIRI_MAT_CRATE_FAMILIES := "producer::tests::error_slot complex:: transpose::"
# Packages covered by default in `mutants-diff`.
MUTANTS_DIFF_PACKAGES := "-p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine -p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-io -p hdf5-pure-metadata -p hdf5-pure-space"
# File globs covered by default in `mutants-diff`.
MUTANTS_DIFF_FILES := "-f 'crates/hdf5-pure-core/src/**/*.rs' -f 'crates/hdf5-pure-data/src/**/*.rs' -f 'crates/hdf5-pure-filter/src/**/*.rs' -f 'crates/hdf5-pure-format/src/**/*.rs' -f 'crates/hdf5-pure-io/src/**/*.rs' -f 'crates/hdf5-pure-metadata/src/**/*.rs' -f 'crates/hdf5-pure-space/src/**/*.rs' -f 'crates/hdf5-pure-engine/src/edit.rs' -f 'crates/hdf5-pure-engine/src/edit/**/*.rs'"
# Arguments that select files themselves, in place of the default `mutants-diff` globs.
MUTANTS_SELECTS_FILES := '(^|\s)(-f|--file)(\s|=|$)'

default: miri-selection miri allocation-coverage heap-baseline

# Execute each Miri family natively and fail if its selection is empty.
miri-selection CARGO_PROFILE="test":
    #!/usr/bin/env bash
    set -euo pipefail
    for family in {{ MIRI_MEMORY_FAMILIES }}; do
        cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-engine --no-default-features \
            --features {{ MIRI_MEMORY_FEATURES }} --lib --no-tests fail --ignore-default-filter \
            -E "test(/^$family/)"
    done
    for family in {{ MIRI_DATA_FAMILIES }}; do
        cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-data --no-default-features \
            --lib --no-tests fail --ignore-default-filter \
            -E "test(/^$family/)"
    done
    for family in {{ MIRI_MAT_CRATE_FAMILIES }}; do
        cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-mat --no-default-features \
            --features {{ MIRI_MAT_CRATE_FEATURES }} --lib --no-tests fail --ignore-default-filter \
            -E "test(/^$family/)"
    done

# Check MAT buffers, cache synchronization, dense assembly, and primitive byte operations with Miri.
miri $MIRIFLAGS="-Zmiri-strict-provenance": miri-toolchain
    # Miri artifacts contain compiler-specific metadata. Store them under the pinned nightly so
    # artifacts from another Miri toolchain cannot share this target directory. cargo-miri adds its
    # own `miri` subdirectory below this path.
    # Check the single-threaded cache lock in `hdf5-pure-engine`.
    CARGO_TARGET_DIR="target/{{ NIGHTLY }}" cargo +{{ NIGHTLY }} miri test --locked \
        -p hdf5-pure-engine --no-default-features --features {{ MIRI_MEMORY_FEATURES }} --lib -- \
        {{ MIRI_MEMORY_FAMILIES }}
    # Check primitive byte copies, numeric conversion, and dense assembly in `hdf5-pure-data`.
    CARGO_TARGET_DIR="target/{{ NIGHTLY }}" cargo +{{ NIGHTLY }} miri test --locked \
        -p hdf5-pure-data --no-default-features --lib -- \
        {{ MIRI_DATA_FAMILIES }}
    # Check producer error-slot ownership, complex byte views, and matrix transposes in `hdf5-pure-mat`.
    CARGO_TARGET_DIR="target/{{ NIGHTLY }}" cargo +{{ NIGHTLY }} miri test --locked \
        -p hdf5-pure-mat --no-default-features --features {{ MIRI_MAT_CRATE_FEATURES }} --lib -- \
        {{ MIRI_MAT_CRATE_FAMILIES }}

# Install the pinned nightly with Miri and the standard library sources it builds.
miri-toolchain:
    if [ -z "${MIRI_SYSROOT:-}" ]; then rustup toolchain install --no-self-update --profile minimal {{ NIGHTLY }} --component miri,rust-src; fi

# Compare the exact allocation figures with the recorded snapshots.
heap-baseline $INSTA_UPDATE="no":
    cargo nextest run --locked -p hdf5-pure --test allocation_baseline --run-ignored only --no-tests fail --no-fail-fast
    cargo nextest run --locked -p hdf5-pure --test allocation_bounds --run-ignored only --no-tests fail --no-fail-fast
    cargo nextest run --locked -p hdf5-pure-mat --features fs,serde --test allocation_bounds --run-ignored only --no-tests fail --no-fail-fast
    # Selecting the package alone keeps `std` off in the published crates.
    cargo nextest run --locked -p hdf5-pure-no-std-test --test no_std_allocation_bounds --run-ignored only --no-tests fail --no-fail-fast

# Record the exact allocation figures as snapshots.
heap-baseline-record: (heap-baseline "always")

heap-profile:
    cargo run --release --example heap_profile

# Profile metadata-heavy repacks or time them without allocation recording.
repack-profile MODE="memory" SUBTREES="512" ROUNDS="5":
    CARGO_PROFILE_RELEASE_DEBUG=line-tables-only cargo run --locked --release --example repack_profile -- {{ MODE }} {{ SUBTREES }} {{ ROUNDS }}

# Measure filtered creation and direct pipeline buffers.
filtered-chunk-memory CARGO_PROFILE="test":
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-engine --features std --lib --no-tests fail --ignore-default-filter --success-output immediate -E 'test(/^chunked_write::tests::allocation::/)'
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-filter --features deflate --lib --no-tests fail --ignore-default-filter --success-output immediate -E 'test(/^pipeline::tests::allocation::/)'

# Execute each allocation suite on std x86_64/aarch64 hosts and fail if its selection is empty.
allocation-coverage CARGO_PROFILE="test": (filtered-chunk-memory CARGO_PROFILE)
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure --features std --test allocation_bounds --no-tests fail --ignore-default-filter
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-engine --features fs --lib --no-tests fail --ignore-default-filter -E 'test(/^edit::object_header::tests::a_growing_extension_rewrite_keeps_the_allocation_count/)'
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-engine --features fs --lib --no-tests fail --ignore-default-filter --success-output immediate -E 'test(/^edit::copy::tests::allocation::/)'
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-engine --features std --lib --no-tests fail --ignore-default-filter -E 'test(/^file_writer::tests::allocation::/)'
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-engine --features std --lib --no-tests fail --ignore-default-filter -E 'test(/^chunked_read::tests::btree_v1_cached_acquisition_allocates_no_second_payload/)'
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-mat --features deflate,fs,serde --test allocation_bounds --no-tests fail --ignore-default-filter
    # Selecting the package alone keeps `std` off in the published crates.
    cargo nextest run --locked --cargo-profile {{ CARGO_PROFILE }} -p hdf5-pure-no-std-test --test no_std_allocation_bounds --no-tests fail --ignore-default-filter

# Run mutation tests with `cargo-mutants`.
[positional-arguments]
mutants *ARGS:
    cargo mutants "$@"

# Run mutation tests on lines changed since a base revision (default `origin/master`).
[positional-arguments]
mutants-diff *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "$#" -eq 0 || "$1" == -* ]]; then
        base="origin/master"
    else
        base="$1"
        shift
    fi
    diff_file="$(mktemp)"
    trap 'rm -f "$diff_file"' EXIT
    git diff "${base}...HEAD" > "$diff_file"
    if [ ! -s "$diff_file" ]; then
        echo "No diff against ${base}; skipping mutation tests." >&2
        exit 0
    fi
    cargo mutants \
        {{ if ARGS =~ SELECTS { "" } else { MUTANTS_DIFF_PACKAGES } }} \
        {{ if ARGS =~ SELECTS { "" } else if ARGS =~ SELECTS_FEATURES { "" } else { "--all-features" } }} \
        {{ if ARGS =~ SELECTS { "" } else if ARGS =~ MUTANTS_SELECTS_FILES { "" } else { MUTANTS_DIFF_FILES } }} \
        --in-diff "$diff_file" "$@"

# Run mutation tests on `hdf5-pure-space`.
[positional-arguments]
mutants-space *ARGS:
    cargo mutants -p hdf5-pure-space "$@"

# Run mutation tests on the core edit state-machine modules in `hdf5-pure-engine`.
[positional-arguments]
mutants-edit-core *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    selects_features=false
    for arg in "$@"; do
        case "$arg" in
            --) break ;;
            --features|--features=*|--all-features|--no-default-features) selects_features=true ;;
        esac
    done
    extra_args=()
    if [ "$selects_features" = false ]; then
        extra_args+=(--features fs,deflate)
    fi
    cargo mutants -p hdf5-pure-engine \
        "${extra_args[@]}" \
        -f crates/hdf5-pure-engine/src/edit/commit/mod.rs \
        -f crates/hdf5-pure-engine/src/edit/commit/publish.rs \
        -f crates/hdf5-pure-engine/src/edit/commit/rollback.rs \
        -f crates/hdf5-pure-engine/src/edit/paged_persistence.rs \
        -f crates/hdf5-pure-engine/src/edit/paged_persistence/layout.rs \
        -f crates/hdf5-pure-engine/src/edit/tail_recycling.rs \
        -f crates/hdf5-pure-engine/src/edit/aggregation.rs \
        -f crates/hdf5-pure-engine/src/edit/allocation.rs \
        -f crates/hdf5-pure-engine/src/edit/reclaim.rs \
        --cargo-test-arg=--lib \
        --cargo-test-arg=edit:: \
        "$@"
