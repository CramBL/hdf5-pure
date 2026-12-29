set lazy

import "constants.just"
set working-directory := ".."
set shell := ["bash", "-euo", "pipefail", "-c"]

uv := "uv run --project scripts/python --locked"
# The crosscheck features the libhdf5 recipes enable by default.
HDF5_FEATURES := "serde,ndarray,provenance"

# The whole matrix: every release, built under tmp/hdf5 on first use.
default PROFILE="test": (test-hdf5-all "serde,ndarray" PROFILE) (test-matio "--cargo-profile" PROFILE)

# Build libhdf5 VERSION, a series such as 1.14 or its release, and its tools under tmp/hdf5.
hdf5-build VERSION:
    {{ uv }} hdf5-build {{ VERSION }}

# For eval "$(just interop::hdf5-env 1.8.23)" && just interop::test-external-hdf5.
# Shell exports that make a build link the libhdf5 under tmp/hdf5/VERSION.
hdf5-env VERSION:
    @{{ uv }} hdf5-build {{ VERSION }} --env

# The crosscheck feature for the release series of libhdf5 VERSION, empty for 1.8.
hdf5-release-feature VERSION:
    @{{ uv }} hdf5-build {{ VERSION }} --feature

# Every release scripts/hdf5-releases.toml lists, oldest first, or with `--json` as a JSON array.
hdf5-versions *ARGS:
    @{{ uv }} hdf5-build --list {{ ARGS }}

# Tests every release with `FEATURES` and checks the bundled free-space snapshots.
test-hdf5-all FEATURES=HDF5_FEATURES PROFILE="test":
    #!/usr/bin/env bash
    set -euo pipefail
    for version in $({{ uv }} hdf5-build --list); do
        {{ quote(just_executable()) }} interop::test-hdf5 \
            "$version" {{ quote(FEATURES) }} \
            --cargo-profile {{ quote(PROFILE) }}
    done
    unset HDF5_DIR
    INSTA_UPDATE=no {{ quote(just_executable()) }} interop::test-bundled \
        --cargo-profile {{ quote(PROFILE) }} file_space reader::native_crosschecks fractal_heap_storage::native_crosschecks

# Cargo `COMMAND` with `FEATURES` and `ARGS`, linking libhdf5 `VERSION` and its release series.
[private]
cargo-hdf5 VERSION FEATURES COMMAND *ARGS: (hdf5-build VERSION)
    #!/usr/bin/env bash
    set -euo pipefail
    release_feature="$({{ quote(just_executable()) }} interop::hdf5-release-feature {{ VERSION }})"
    eval "$({{ quote(just_executable()) }} interop::hdf5-env {{ VERSION }})"
    if [ -z "$release_feature" ]; then export NEXTEST_NO_TESTS=pass; fi
    cargo {{ COMMAND }} --locked --features "libhdf5,{{ FEATURES }}${release_feature:+,$release_feature}" {{ if ARGS =~ SELECTS { "" } else { INTEROP } }} {{ ARGS }}

# Run cross tests on libhdf5 `VERSION` with `FEATURES` over the crates that link it, or over `ARGS`. Built under tmp/hdf5 on first use.
test-hdf5 VERSION FEATURES=HDF5_FEATURES *ARGS: (cargo-hdf5 VERSION FEATURES "nextest run --profile interop" ARGS)

# Run one configured nextest group against libhdf5 `VERSION`.
test-hdf5-group VERSION GROUP FEATURES=HDF5_FEATURES *ARGS: (test-hdf5 VERSION FEATURES "-E 'group(" + GROUP + ")'" ARGS)

test-extended-hdf5 VERSION FEATURES=HDF5_FEATURES *ARGS: (cargo-hdf5 VERSION FEATURES "nextest run --profile extended-interop" ARGS)

# Clippy over the crosschecks, linking libhdf5 VERSION.
lint-hdf5 VERSION FEATURES=HDF5_FEATURES *ARGS: (cargo-hdf5 VERSION FEATURES "clippy" ARGS "--all-targets -- -D warnings")

# The crosschecks linking the libhdf5 `hdf5-metno` bundles, built from source
# on first use. Needs no HDF5 on the host.
test-bundled *ARGS: (run "cargo nextest run --locked --profile interop --features __libhdf5-bundled,serde,ndarray" INTEROP ARGS)

test-extended-bundled *ARGS: (run "cargo nextest run --locked --profile extended-interop --features __libhdf5-bundled,serde,ndarray" INTEROP ARGS)

# The crosschecks linking the HDF5 installed under HDF5_DIR. Pass the feature
# for its release series, as in `--features __libhdf5-1.14`.
test-external-hdf5 *ARGS: (run "cargo nextest run --locked --profile interop --features libhdf5,serde,ndarray" INTEROP ARGS)

test-matio *ARGS:
    cargo nextest run --locked -p {{ CROSSCHECK }} --features serde,__matio {{ ARGS }}

# Sweep the reader against the pinned external HDFGroup/h5lens corpus.
h5lens-corpus *ARGS:
    {{ uv }} h5lens-corpus {{ ARGS }}

# The libhdf5 the crosschecks link when HDF5_DIR is unset.
hdf5-bundled-version:
    #!/usr/bin/env bash
    set -euo pipefail
    manifest=$(cargo metadata --locked --features {{ CROSSCHECK }}/__libhdf5-bundled --format-version 1 | jq -r '.packages[] | select(.name == "hdf5-metno-src") | .manifest_path')
    awk '/^#define H5_VERS_(MAJOR|MINOR|RELEASE) / { v[++n] = $3 } END { print v[1] "." v[2] "." v[3] }' "$(dirname "$manifest")/ext/hdf5/src/H5public.h"
