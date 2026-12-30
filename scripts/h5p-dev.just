H5P_DEV_TAG := "h5p-dev-v0.1.0"
H5P_DEV_DIR := "tmp/h5p-dev/" + H5P_DEV_TAG
H5P_DEV := env("H5P_DEV_BIN", H5P_DEV_DIR / if os_family() == "windows" { "h5p-dev.exe" } else { "h5p-dev" })

# Download and verify the pinned `h5p-dev` binary on Linux when absent.
[linux]
[private]
ensure-h5p-dev: (fetch-h5p-dev "x86_64-unknown-linux-gnu" "a9ed8be60584128ff4ecacc52da7a8b5b9237c1393909b5e14742d0165af474d" "sha256sum -c -")

# Download and verify the pinned `h5p-dev` binary on macOS when absent.
[macos]
[private]
ensure-h5p-dev: (fetch-h5p-dev "aarch64-apple-darwin" "143d0264b0fa435e35cccb3bf2397232777c63be878eec22afb6eba19379fc3e" "shasum -a 256 -c -")

# Download and verify the pinned `h5p-dev` binary on Windows when absent.
[private]
[windows]
ensure-h5p-dev: (fetch-h5p-dev "x86_64-pc-windows-msvc" "1f04ad328b790e6ee0b90100e4173abb30ffad7766eb997e31d400e6dd75e403" "sha256sum -c -")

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
