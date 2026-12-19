set lazy

import "scripts/constants.just"
import "scripts/ci.just"

# Test on 32-bit natively and on big-endian via QEMU
mod portability "scripts/portability.just"
# Check unsafe with miri, and allocations with heapscope
mod soundness "scripts/soundness.just"
# Check API with `semver` and `msrv`
mod api "scripts/api.just"
# Check for unused dependencies, typos, dead links, and bad GitHub actions usage
mod hygiene "scripts/hygiene.just"
mod fuzz "scripts/fuzz.just"
# Test the facade and external interoperability suite with libhdf5 and libmatio
mod interop "scripts/interop.just"
mod release "scripts/release.just"
# format, lint, test python scripts
mod python "scripts/python.just"
# Recreate the hdf5 test files
mod test-data "scripts/test-data.just"
# Lints prose in comments & commit messages, using vale
mod prose "scripts/prose.just"

[default]
_default:
    @{{ quote(just_executable()) }} --list

# Nextest over every workspace crate but the crosschecks, or over `ARGS`.
test *ARGS=WORKSPACE:
    cargo nextest run --locked {{ ARGS }}

# The same with the facade's full-public features.
test-full *ARGS=WORKSPACE_FULL: (test ARGS)

# The extended profile over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
test-extended *ARGS=WORKSPACE:
    cargo nextest run --locked {{ ARGS }} --profile extended

test-extended-full *ARGS=WORKSPACE_FULL: (test-extended ARGS)

# The facade's tests with each full-public feature beside the defaults.
test-each-feature *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    for features in {{ FEATURE_TEST_CONFIGURATIONS }}; do
        cargo hack -p hdf5-pure --features "$features" nextest run --locked --no-default-features {{ ARGS }}
    done

# The doctests of every workspace crate but the crosschecks, with `ARGS`.
doctest *ARGS=WORKSPACE:
    cargo test --locked --doc {{ ARGS }}

# The same with the facade's full-public features and `ARGS`.
doctest-full *ARGS=WORKSPACE_FULL: (doctest ARGS)

# The facade's doctests with each full-public feature beside the defaults.
doctest-each-feature *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    for features in {{ FEATURE_TEST_CONFIGURATIONS }}; do
        cargo hack -p hdf5-pure --features "$features" test --locked --doc --no-default-features {{ ARGS }}
    done

# Format every crate, or the packages `ARGS` selects.
fmt *ARGS="--all":
    cargo fmt {{ ARGS }}

# Check Rust formatting of every crate, or of the packages `ARGS` selects.
fmt-check *ARGS="--all":
    cargo fmt {{ ARGS }} -- --check

# Clippy over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
clippy *ARGS=WORKSPACE:
    cargo clippy --locked {{ ARGS }} --all-targets -- -D warnings

clippy-full *ARGS=WORKSPACE_FULL: (clippy ARGS)

# Pairwise Clippy over the facade's public features with defaults and dev-dependencies disabled.
clippy-feature-powerset *ARGS:
    cargo hack clippy -p hdf5-pure --feature-powerset --depth 2 --include-features {{ PUBLIC_FEATURES }} --exclude-features default --no-dev-deps --lib {{ ARGS }} -- -D warnings

# Full Clippy coverage of public feature combinations that remain `no_std` on bare metal.
clippy-no-std-feature-powerset *ARGS:
    cargo hack clippy -p hdf5-pure --target thumbv7em-none-eabi --feature-powerset --include-features {{ NO_STD_PUBLIC_FEATURES }} --exclude-features default --no-dev-deps --lib {{ ARGS }} -- -D warnings

# The published crates' documentation, then the same with the private items contributors read.
doc *ARGS=PUBLISHED_FULL:
    RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps {{ ARGS }}
    RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --document-private-items {{ ARGS }}

# The facade's documentation with its `[package.metadata.docs.rs]` settings, then the other published crates' with their defaults.
docs-rs *ARGS:
    RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +{{ NIGHTLY }} doc --locked -p hdf5-pure --no-deps --features provenance,zfp,ndarray,mat,serde,num-complex {{ ARGS }}
    RUSTDOCFLAGS="-D warnings" cargo +{{ NIGHTLY }} doc --locked -p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine -p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-fs -p hdf5-pure-io -p hdf5-pure-mat -p hdf5-pure-metadata -p hdf5-pure-space --no-deps {{ ARGS }}

# Cargo check over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
check *ARGS=WORKSPACE:
    cargo check --locked {{ ARGS }} --all-targets

check-release *ARGS=WORKSPACE_FULL:
    cargo check --locked {{ ARGS }} --release --all-targets

# Every example of every workspace package, each with the features it requires.
examples:
    #!/usr/bin/env bash
    set -euo pipefail
    command -v jq >/dev/null || { echo "requires 'jq'" >&2; exit 1; }
    cargo metadata --locked --no-deps --format-version 1 \
        | jq -r '.packages[] | .name as $package | .targets[] | select(.kind[] == "example") | [$package, .name, ((."required-features" // []) | join(","))] | @tsv' \
        | while IFS=$'\t' read -r package example features; do
            cargo run --locked -p "$package" --example "$example" ${features:+--features "$features"} </dev/null
        done

# Install the pinned nightly the docs.rs and fuzzing checks use.
nightly:
    rustup toolchain install --no-self-update --profile minimal {{ NIGHTLY }}

# Everything cargo built for the workspace.
clean:
    cargo clean

alias c := check
alias l := clippy
alias t := test
alias tf := test-full
alias e := examples
alias d := doc
