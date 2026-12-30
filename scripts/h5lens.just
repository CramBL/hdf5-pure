set lazy
set working-directory := ".."
set shell := ["bash", "-euo", "pipefail", "-c"]

H5P_LENS_TAG := "h5p-lens-v0.1.2"
H5P_LENS_URL := "https://github.com/hdf5-pure/devtools/releases/download/" + H5P_LENS_TAG + "/h5p-lens-x86_64-unknown-linux-gnu.tar.gz"
H5P_LENS_SHA256 := "93fbd0a1b46b26ece0991c6f346bdcd533bbc890278c4d84dde69bb3473620b6"
H5P_LENS_CACHE := "tmp/h5p-lens/" + H5P_LENS_TAG + "/h5p-lens"
H5LENS_DIR := env("H5LENS_DIR", "/tmp/h5lens")
H5LENS_CONFIG := "testing/h5lens-probe/h5lens.toml"
PROBE_BIN := env("CARGO_TARGET_DIR", "target") + "/release/h5lens-probe"
H5P_LENS := env("H5P_LENS_BIN", H5P_LENS_CACHE) + " --work-dir " + H5LENS_DIR + " --config " + H5LENS_CONFIG
HDF5_LATEST := shell("just interop::hdf5-versions | tail -n 1")

# List the `h5lens` recipes.
default:
    @just --list h5lens

# Clone or update the pinned upstream `HDFGroup/h5lens` checkout.
fetch *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} fetch {{ ARGS }}

# Show upstream `h5lens` expectation, case, and libhdf5 evidence records matching `QUERY`.
info QUERY: ensure-h5p-lens
    {{ H5P_LENS }} info {{ QUERY }}

# Compare `h5lens-probe` output against the static libhdf5 oracle on `FILE`.
compare FILE: ensure-h5p-lens build-probe
    {{ H5P_LENS }} compare --probe {{ PROBE_BIN }} {{ FILE }}

# Scan `FILE` for HDF5 signatures and markers using upstream `h5markers`.
markers FILE *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} markers {{ FILE }} -- {{ ARGS }}

# Run upstream `h5policy` in GNU poke on `FILE`.
policy FILE *ARGS="--profile untrusted-strict": ensure-h5p-lens
    {{ H5P_LENS }} policy {{ FILE }} -- {{ ARGS }}

# Inspect `FILE` interactively or in batch mode with upstream `h5explain` in GNU poke.
explain FILE *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} explain {{ FILE }} -- {{ ARGS }}

# Run upstream `h5policy-diff` with the pinned Python environment.
diff *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} diff -- {{ ARGS }}

# Run upstream `h5mutate` with the pinned Python environment.
mutate *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} mutate -- {{ ARGS }}

# Generate the `h5policy` test corpus using libhdf5 `VERSION`.
corpus VERSION=HDF5_LATEST *ARGS: ensure-h5p-lens
    just interop::hdf5-install {{ VERSION }}
    eval "$(just interop::hdf5-env {{ VERSION }})" && {{ H5P_LENS }} corpus --hdf5-bindir "$HDF5_DIR/bin" {{ ARGS }}

# Run the bounded corpus sweep and static libhdf5 differential check against `VERSION`.
sweep VERSION=HDF5_LATEST *ARGS: ensure-h5p-lens build-probe
    just interop::hdf5-install {{ VERSION }}
    eval "$(just interop::hdf5-env {{ VERSION }})" && {{ H5P_LENS }} sweep --probe {{ PROBE_BIN }} --hdf5-bindir "$HDF5_DIR/bin" {{ ARGS }}

# Run upstream `h5policy-probe` on `FILE` against libhdf5 `VERSION`.
libhdf5-probe FILE VERSION=HDF5_LATEST *ARGS: ensure-h5p-lens
    just interop::hdf5-install {{ VERSION }}
    eval "$(just interop::hdf5-env {{ VERSION }})" && {{ H5P_LENS }} libhdf5-probe {{ FILE }} --hdf5-bindir "$HDF5_DIR/bin" -- {{ ARGS }}

# Download and verify the pinned `h5p-lens` binary when absent.
[private]
ensure-h5p-lens:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -n "${H5P_LENS_BIN:-}" ]]; then
        exit 0
    fi
    if [[ -x "{{ H5P_LENS_CACHE }}" ]]; then
        exit 0
    fi
    if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
        echo "Prebuilt h5p-lens requires x86_64 Linux; set H5P_LENS_BIN." >&2
        exit 1
    fi
    mkdir -p "$(dirname "{{ H5P_LENS_CACHE }}")"
    tmp="$(mktemp -d)"
    staged="{{ H5P_LENS_CACHE }}.tmp.$$"
    trap 'rm -rf "$tmp" "$staged"' EXIT
    curl -fsSL "{{ H5P_LENS_URL }}" -o "$tmp/h5p-lens.tar.gz"
    printf '%s  %s\n' "{{ H5P_LENS_SHA256 }}" "$tmp/h5p-lens.tar.gz" | sha256sum -c - >&2
    tar -xzf "$tmp/h5p-lens.tar.gz" -C "$tmp"
    install -m 0755 "$tmp/h5p-lens" "$staged"
    mv -f "$staged" "{{ H5P_LENS_CACHE }}"

# Build `h5lens-probe` in release mode without `HDF5_DIR`.
[private]
build-probe:
    env -u HDF5_DIR cargo build --locked --release -p hdf5-pure-h5lens-probe --bin h5lens-probe
