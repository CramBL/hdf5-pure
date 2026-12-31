set lazy
set positional-arguments
set working-directory := ".."
set shell := ["bash", "-euo", "pipefail", "-c"]

H5P_LENS_TAG := "h5p-lens-v0.1.2"
H5P_LENS_DIR := "tmp/h5p-lens/" + H5P_LENS_TAG
H5P_LENS_BIN := env("H5P_LENS_BIN", H5P_LENS_DIR / "h5p-lens")
H5P_LENS_URL := "https://github.com/hdf5-pure/devtools/releases/download/" + H5P_LENS_TAG + "/h5p-lens-x86_64-unknown-linux-gnu.tar.gz"
H5P_LENS_SHA256 := "93fbd0a1b46b26ece0991c6f346bdcd533bbc890278c4d84dde69bb3473620b6"
H5LENS_DIR := env("H5LENS_DIR", "/tmp/h5lens")
H5LENS_CONFIG := "testing/h5lens-probe/h5lens.toml"
PROBE_BIN := env("CARGO_TARGET_DIR", "target") + "/release/h5lens-probe"
H5P_LENS := H5P_LENS_BIN + " --work-dir " + H5LENS_DIR + " --config " + H5LENS_CONFIG
HDF5_LATEST := shell("just interop::hdf5-versions | tail -n 1")

# List the `h5lens` recipes.
default:
    @just --list h5lens

# Clone or update the pinned upstream `HDFGroup/h5lens` checkout.
fetch *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} fetch "$@"

# Show upstream `h5lens` expectation, case, and libhdf5 evidence records matching `QUERY`.
info QUERY: ensure-h5p-lens
    {{ H5P_LENS }} info "$1"

# Compare `h5lens-probe` output against the static libhdf5 oracle on `FILE`.
compare FILE: ensure-h5p-lens build-probe
    {{ H5P_LENS }} compare --probe "{{ PROBE_BIN }}" "$1"

# Scan `FILE` for HDF5 signatures and markers using upstream `h5markers`.
markers FILE *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} markers "$1" -- "${@:2}"

# Run upstream `h5policy` in GNU poke on `FILE` (defaults to `--profile untrusted-strict`).
policy FILE *ARGS: ensure-h5p-lens ensure-poke
    {{ H5P_LENS }} policy "$1" -- "${@:2}"

# Inspect `FILE` interactively or in batch mode with upstream `h5explain` in GNU poke.
explain FILE *ARGS: ensure-h5p-lens ensure-poke
    {{ H5P_LENS }} explain "$1" -- "${@:2}"

# Run upstream `h5policy-diff` with the pinned Python environment.
diff *ARGS: ensure-h5p-lens ensure-poke
    {{ H5P_LENS }} diff -- "$@"

# Run upstream `h5mutate` with the pinned Python environment.
mutate *ARGS: ensure-h5p-lens
    {{ H5P_LENS }} mutate -- "$@"

# Generate the `h5policy` test corpus using libhdf5 `VERSION`.
corpus VERSION=HDF5_LATEST *ARGS: ensure-h5p-lens
    just interop::hdf5-install "$1"
    eval "$(just interop::hdf5-env "$1")" && {{ H5P_LENS }} corpus --hdf5-bindir "$HDF5_DIR/bin" "${@:2}"

# Run the bounded corpus sweep and static libhdf5 differential check against `VERSION`.
sweep VERSION=HDF5_LATEST *ARGS: ensure-h5p-lens build-probe
    just interop::hdf5-install "$1"
    eval "$(just interop::hdf5-env "$1")" && {{ H5P_LENS }} sweep --probe "{{ PROBE_BIN }}" --hdf5-bindir "$HDF5_DIR/bin" "${@:2}"

# Run upstream `h5policy-probe` on `FILE` against libhdf5 `VERSION`.
libhdf5-probe FILE VERSION=HDF5_LATEST *ARGS: ensure-h5p-lens
    just interop::hdf5-install "$2"
    eval "$(just interop::hdf5-env "$2")" && {{ H5P_LENS }} libhdf5-probe "$1" --hdf5-bindir "$HDF5_DIR/bin" -- "${@:3}"

# Verify GNU `poke` is available on `PATH`.
[private]
ensure-poke:
    @command -v poke >/dev/null 2>&1 || { echo "requires GNU 'poke' on PATH" >&2; exit 1; }

# Download and verify the pinned `h5p-lens` binary on Linux when absent.
[private]
ensure-h5p-lens:
    #!/usr/bin/env sh
    set -eu
    command -v "{{ H5P_LENS_BIN }}" >/dev/null 2>&1 && exit 0
    [ "{{ os() }}" = "linux" ] || { echo "Prebuilt h5p-lens requires Linux; set H5P_LENS_BIN." >&2; exit 1; }
    mkdir -p "{{ H5P_LENS_DIR }}"
    archive="{{ H5P_LENS_DIR }}/h5p-lens.tar.gz"
    curl -fsSL "{{ H5P_LENS_URL }}" -o "$archive"
    printf '%s  %s\n' "{{ H5P_LENS_SHA256 }}" "$archive" | sha256sum -c - >&2
    tar -xzf "$archive" -C "{{ H5P_LENS_DIR }}"
    rm -f "$archive"

# Build `h5lens-probe` in release mode without `HDF5_DIR`.
[private]
build-probe:
    env -u HDF5_DIR cargo build --locked --release -p hdf5-pure-h5lens-probe --bin h5lens-probe
