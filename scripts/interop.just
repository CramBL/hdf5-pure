set lazy

import "constants.just"
set working-directory := ".."
set shell := ["bash", "-euo", "pipefail", "-c"]

uv := "uv run --project scripts/python --locked"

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
test-hdf5-all FEATURES="serde,ndarray,provenance" PROFILE="test":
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

# Run cross tests on libhdf5 `VERSION` with `FEATURES` and `ARGS`. Built under tmp/hdf5 on first use.
test-hdf5 VERSION FEATURES="serde,ndarray,provenance" *ARGS: (hdf5-build VERSION)
    release_feature="$({{ quote(just_executable()) }} interop::hdf5-release-feature {{ VERSION }})" && \
    hdf5_env="$({{ quote(just_executable()) }} interop::hdf5-env {{ VERSION }})" && \
    eval "$hdf5_env" && \
    cargo nextest run --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --profile interop --features "libhdf5,{{ FEATURES }}${release_feature:+,$release_feature}" {{ ARGS }}

# Run one configured nextest group against libhdf5 `VERSION`.
test-hdf5-group VERSION GROUP FEATURES="serde,ndarray,provenance" *ARGS: (hdf5-build VERSION)
    release_feature="$({{ quote(just_executable()) }} interop::hdf5-release-feature {{ VERSION }})" && \
    hdf5_env="$({{ quote(just_executable()) }} interop::hdf5-env {{ VERSION }})" && \
    eval "$hdf5_env" && \
    if [ -z "$release_feature" ]; then export NEXTEST_NO_TESTS=pass; fi && \
    cargo nextest run --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --profile interop --features "libhdf5,{{ FEATURES }}${release_feature:+,$release_feature}" -E 'group({{ GROUP }})' {{ ARGS }}

test-extended-hdf5 VERSION FEATURES="serde,ndarray,provenance" *ARGS: (hdf5-build VERSION)
    release_feature="$({{ quote(just_executable()) }} interop::hdf5-release-feature {{ VERSION }})" && \
    hdf5_env="$({{ quote(just_executable()) }} interop::hdf5-env {{ VERSION }})" && \
    eval "$hdf5_env" && \
    if [ -z "$release_feature" ]; then export NEXTEST_NO_TESTS=pass; fi && \
    cargo nextest run --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine \
        --profile extended-interop \
        --features "libhdf5,{{ FEATURES }}${release_feature:+,$release_feature}" {{ ARGS }}

# Clippy over the crosschecks, linking libhdf5 VERSION.
lint-hdf5 VERSION FEATURES="serde,ndarray,provenance":
    release_feature="$({{ quote(just_executable()) }} interop::hdf5-release-feature {{ VERSION }})" && \
    hdf5_env="$({{ quote(just_executable()) }} interop::hdf5-env {{ VERSION }})" && \
    eval "$hdf5_env" && \
    cargo clippy --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --all-targets --features "libhdf5,{{ FEATURES }}${release_feature:+,$release_feature}" -- -D warnings

# The crosschecks linking the libhdf5 `hdf5-metno` bundles, built from source
# on first use. Needs no HDF5 on the host.
test-bundled *ARGS:
    cargo nextest run --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --profile interop --features __libhdf5-bundled,serde,ndarray {{ ARGS }}

test-extended-bundled *ARGS:
    cargo nextest run --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --profile extended-interop --features __libhdf5-bundled,serde,ndarray {{ ARGS }}

# The crosschecks linking the HDF5 installed under HDF5_DIR. Pass the feature
# for its release series, as in `--features __libhdf5-1.14`.
test-external-hdf5 *ARGS:
    cargo nextest run --locked -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --profile interop --features libhdf5,serde,ndarray {{ ARGS }}

test-matio *ARGS:
    cargo nextest run --locked -p {{ CROSSCHECK }} --features serde,__matio {{ ARGS }}

# The libhdf5 the crosschecks link when HDF5_DIR is unset.
hdf5-bundled-version:
    #!/usr/bin/env bash
    set -euo pipefail
    manifest=$(cargo metadata --locked --features {{ CROSSCHECK }}/__libhdf5-bundled --format-version 1 | jq -r '.packages[] | select(.name == "hdf5-metno-src") | .manifest_path')
    awk '/^#define H5_VERS_(MAJOR|MINOR|RELEASE) / { v[++n] = $3 } END { print v[1] "." v[2] "." v[3] }' "$(dirname "$manifest")/ext/hdf5/src/H5public.h"
