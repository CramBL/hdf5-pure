H5P_DEV_TAG := "h5p-dev-v0.1.1"
H5P_DEV_DIR := "tmp/h5p-dev/" + H5P_DEV_TAG
H5P_DEV := env("H5P_DEV_BIN", H5P_DEV_DIR / if os_family() == "windows" { "h5p-dev.exe" } else { "h5p-dev" })

# Download and verify the pinned `h5p-dev` binary on Linux when absent.
[linux]
[private]
ensure-h5p-dev: (fetch-h5p-dev "x86_64-unknown-linux-gnu" "2580b840853186acc37a217c1f0c64bca1e247bbe5d68a6b34ec848e97295040" "sha256sum -c -")

# Download and verify the pinned `h5p-dev` binary on macOS when absent.
[macos]
[private]
ensure-h5p-dev: (fetch-h5p-dev "aarch64-apple-darwin" "f8df2d66183e14ed4921fe68ba863f1a509e107d48f0c2def24fb472a9333773" "shasum -a 256 -c -")

# Download and verify the pinned `h5p-dev` binary on Windows when absent.
[private]
[windows]
ensure-h5p-dev: (fetch-h5p-dev "x86_64-pc-windows-msvc" "2b8c40869046ba7a8ef2c41949f64db4b2814626a5832b0abaa2450f4f751d8d" "sha256sum -c -")

# Download, verify, and unpack the pinned `h5p-dev` archive for `TARGET`.
[private]
fetch-h5p-dev TARGET SHA256 CHECKSUM:
    #!/usr/bin/env sh
    set -eu
    command -v "{{ H5P_DEV }}" >/dev/null 2>&1 && exit 0
    mkdir -p "{{ H5P_DEV_DIR }}"
    archive="{{ H5P_DEV_DIR }}/h5p-dev.tar.gz"
    curl -fsSL "https://github.com/hdf5-pure/devtools/releases/download/{{ H5P_DEV_TAG }}/h5p-dev-{{ TARGET }}.tar.gz" -o "$archive"
    printf '%s  %s\n' "{{ SHA256 }}" "$archive" | {{ CHECKSUM }} >&2
    tar -xzf "$archive" -C "{{ H5P_DEV_DIR }}"
    rm -f "$archive"
