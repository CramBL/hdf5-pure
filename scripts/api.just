set lazy

import "constants.just"
import "h5p-dev.just"
set working-directory := ".."

default: semver msrv

# Each guaranteed crate's API delta, or PACKAGE's under PROFILE alone.
# A version change uses the previous stable release. Other changes use the latest publication.
semver BASE="origin/master" PACKAGE="" PROFILE="": ensure-h5p-dev
    {{ H5P_DEV }} release check-api --base "{{ BASE }}" \
        {{ if PACKAGE == "" { "" } else { "--package " + PACKAGE } }} \
        {{ if PROFILE == "" { "" } else { "--profile " + PROFILE } }}

# The release type the changelog calls for: minor with entries under
# `### Breaking changes` in [Unreleased], or in the dated section promoted against BASE.
release-type BASE="origin/master": ensure-h5p-dev
    @{{ H5P_DEV }} release release-type --base {{ BASE }}

# The same release type in the word `cargo semver-checks --release-type` takes.
semver-release-type BASE="origin/master": ensure-h5p-dev
    @{{ H5P_DEV }} release release-type --base {{ BASE }} --for-semver-checks

# Every published crate, or the packages `ARGS` selects, builds on the `rust-version` Cargo.toml declares, with every feature.
msrv *ARGS: (run "cargo msrv verify -- cargo check --locked --lib --all-features" PUBLISHED ARGS)
