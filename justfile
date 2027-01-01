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
# Find untested code with `cargo-mutants`, in place and under a memory cap on Linux
mod mutants "scripts/mutants.just"
# Test the facade and external interoperability suite with libhdf5 and libmatio
mod interop "scripts/interop.just"
# Run the HDFGroup/h5lens corpus sweep, differential checks, and inspection tools
mod h5lens "scripts/h5lens.just"
mod release "scripts/release.just"
# Recreate the hdf5 test files
mod test-data "scripts/test-data.just"
# Lints prose in comments & commit messages, using vale
mod prose "scripts/prose.just"

[default]
_default:
    @just --list

# Nextest over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
test *ARGS: (run "cargo nextest run --locked" WORKSPACE ARGS)

# The same with the facade's full-public features.
test-full *ARGS: (run "cargo nextest run --locked" WORKSPACE_FULL ARGS)

# The extended profile over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
test-extended *ARGS: (run "cargo nextest run --locked --profile extended" WORKSPACE ARGS)

test-extended-full *ARGS: (run "cargo nextest run --locked --profile extended" WORKSPACE_FULL ARGS)

# The facade's tests with each full-public feature beside the defaults.
test-each-feature *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    for features in {{ FEATURE_TEST_CONFIGURATIONS }}; do
        cargo hack -p hdf5-pure --features "$features" nextest run --locked --no-default-features {{ ARGS }}
    done

# The doctests of every workspace crate but the crosschecks, with `ARGS`.
doctest *ARGS: (run "cargo test --locked --doc" WORKSPACE ARGS)

# The same with the facade's full-public features and `ARGS`.
doctest-full *ARGS: (run "cargo test --locked --doc" WORKSPACE_FULL ARGS)

# The facade's doctests with each full-public feature beside the defaults.
doctest-each-feature *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    for features in {{ FEATURE_TEST_CONFIGURATIONS }}; do
        cargo hack -p hdf5-pure --features "$features" test --locked --doc --no-default-features {{ ARGS }}
    done

# Format every crate, or the packages `ARGS` selects.
fmt *ARGS: (run "cargo fmt" "--all" ARGS)

# Check Rust formatting of every crate, or of the packages `ARGS` selects.
fmt-check *ARGS: (run "cargo fmt" "--all" ARGS "-- --check")

# Clippy over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
clippy *ARGS: (run "cargo clippy --locked --all-targets" WORKSPACE ARGS "-- -D warnings")

clippy-full *ARGS: (run "cargo clippy --locked --all-targets" WORKSPACE_FULL ARGS "-- -D warnings")

# Pairwise Clippy over the facade's public features with defaults and dev-dependencies disabled.
clippy-feature-powerset *ARGS:
    cargo hack clippy -p hdf5-pure --feature-powerset --depth 2 --include-features {{ PUBLIC_FEATURES }} --exclude-features default --no-dev-deps --lib {{ ARGS }} -- -D warnings

# Full Clippy coverage of public feature combinations that remain `no_std` on bare metal.
clippy-no-std-feature-powerset *ARGS:
    cargo hack clippy -p hdf5-pure --target thumbv7em-none-eabi --feature-powerset --include-features {{ NO_STD_PUBLIC_FEATURES }} --exclude-features default --no-dev-deps --lib {{ ARGS }} -- -D warnings

# The published crates' documentation, then the same with the private items contributors read.
doc *ARGS: (run 'RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps' PUBLISHED_FULL ARGS) (run 'RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --document-private-items' PUBLISHED_FULL ARGS)

# The facade's documentation with its `[package.metadata.docs.rs]` settings, then the other published crates' with their defaults.
docs-rs *ARGS:
    RUSTDOCFLAGS="--cfg docsrs -D warnings" cargo +{{ NIGHTLY }} doc --locked -p hdf5-pure --no-deps --features provenance,zfp,ndarray,mat,serde,num-complex {{ ARGS }}
    RUSTDOCFLAGS="-D warnings" cargo +{{ NIGHTLY }} doc --locked -p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine -p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-fs -p hdf5-pure-io -p hdf5-pure-mat -p hdf5-pure-metadata -p hdf5-pure-space --no-deps {{ ARGS }}

# Cargo check over every workspace crate but the crosschecks, or over the packages `ARGS` selects.
check *ARGS: (run "cargo check --locked --all-targets" WORKSPACE ARGS)

check-release *ARGS: (run "cargo check --locked --release --all-targets" WORKSPACE_FULL ARGS)

# Every example of every workspace package, or of the `PACKAGES` named, each with the features it requires.
examples *PACKAGES:
    #!/usr/bin/env bash
    set -euo pipefail
    command -v jq >/dev/null || { echo "requires 'jq'" >&2; exit 1; }
    cargo metadata --locked --no-deps --format-version 1 \
        | jq -r --args '.packages[] | select($ARGS.positional == [] or IN(.name; $ARGS.positional[])) | .name as $package | .targets[] | select(.kind[] == "example") | [$package, .name, ((."required-features" // []) | join(","))] | @tsv' {{ PACKAGES }} \
        | while IFS=$'\t' read -r package example features; do
            cargo run --locked -p "$package" --example "$example" ${features:+--features "$features"} </dev/null
        done

# Install the pinned nightly the docs.rs and fuzzing checks use.
nightly:
    rustup toolchain install --no-self-update --profile minimal {{ NIGHTLY }}

# Update the pinned `h5p-dev` tag and platform checksums in scripts/h5p-dev.just.
update-h5p-dev TAG="":
    #!/usr/bin/env bash
    set -euo pipefail
    tag="{{ TAG }}"
    if [ -z "$tag" ]; then
        tag="$(gh release list --repo hdf5-pure/devtools --limit 100 --json tagName --jq '[.[] | select(.tagName | startswith("h5p-dev-v"))][0].tagName')"
    fi
    if [ -z "$tag" ] || [ "$tag" = "null" ]; then
        echo "failed to resolve an h5p-dev release tag" >&2
        exit 1
    fi
    base="https://github.com/hdf5-pure/devtools/releases/download/${tag}"
    linux_sha="$(curl -fsSL "${base}/h5p-dev-x86_64-unknown-linux-gnu.tar.gz.sha256" | awk '{print $1}')"
    macos_sha="$(curl -fsSL "${base}/h5p-dev-aarch64-apple-darwin.tar.gz.sha256" | awk '{print $1}')"
    windows_sha="$(curl -fsSL "${base}/h5p-dev-x86_64-pc-windows-msvc.tar.gz.sha256" | awk '{print $1}')"
    for sha in "$linux_sha" "$macos_sha" "$windows_sha"; do
        if [[ ! "$sha" =~ ^[0-9a-f]{64}$ ]]; then
            echo "invalid SHA-256 digest for ${tag}: ${sha}" >&2
            exit 1
        fi
    done
    tmp="$(mktemp scripts/h5p-dev.just.XXXXXX)"
    trap 'rm -f "$tmp"' EXIT
    sed \
        -e "s|^H5P_DEV_TAG := \"[^\"]*\"|H5P_DEV_TAG := \"${tag}\"|" \
        -e "s|\(\"x86_64-unknown-linux-gnu\" \"\)[^\"]*\"|\1${linux_sha}\"|" \
        -e "s|\(\"aarch64-apple-darwin\" \"\)[^\"]*\"|\1${macos_sha}\"|" \
        -e "s|\(\"x86_64-pc-windows-msvc\" \"\)[^\"]*\"|\1${windows_sha}\"|" \
        scripts/h5p-dev.just > "$tmp"
    chmod 0644 "$tmp"
    mv "$tmp" scripts/h5p-dev.just
    git diff scripts/h5p-dev.just

# Everything cargo built for the workspace.
clean:
    cargo clean

alias c := check
alias l := clippy
alias t := test
alias tf := test-full
alias e := examples
alias d := doc
