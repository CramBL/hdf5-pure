H5P_DEV_TAG := "h5p-dev-v0.2.0"
H5P_DEV_DIR := "tmp/h5p-dev/" + H5P_DEV_TAG
H5P_DEV := env("H5P_DEV_BIN", H5P_DEV_DIR / if os_family() == "windows" { "h5p-dev.exe" } else { "h5p-dev" })
H5P_DEV_TARGET := arch() + "-" + if os() == "linux" { "unknown-linux-gnu" } else if os() == "macos" { "apple-darwin" } else { "pc-windows-msvc" }
H5P_DEV_SHA256 := '''
x86_64-unknown-linux-gnu 0b08c31d3f5214d04387e4151751c3422518e9d5cd84b0e024281c00e38e97c1
aarch64-unknown-linux-gnu a8e522804ccf659211fa276849e7b4c8364687fc02c5c8168e1e7ef552ffb5de
x86_64-apple-darwin b37a07ca1d899f5c60986ce974fb0a1f51ba4a247c8c4c8ec6ee9aa5b051eb87
aarch64-apple-darwin 43a574501d9128c19be17a44625fb9bbb7173e0bfcc9316a266c537a372e7426
x86_64-pc-windows-msvc 633d45e26e251bc2e7a69c56ed754669df975bfd0b7a0488f2a73b017bd429d0
'''

# Download, verify, and unpack the pinned `h5p-dev` archive for this platform when absent.
[private]
ensure-h5p-dev:
    #!/usr/bin/env sh
    set -eu
    command -v "{{ H5P_DEV }}" >/dev/null 2>&1 && exit 0
    sha256="$(printf '%s\n' "{{ H5P_DEV_SHA256 }}" | awk -v target="{{ H5P_DEV_TARGET }}" '$1 == target { print $2 }')"
    if [ -z "$sha256" ]; then
        echo "no pinned h5p-dev archive for {{ H5P_DEV_TARGET }}" >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        checksum="sha256sum -c -"
    else
        checksum="shasum -a 256 -c -"
    fi
    mkdir -p "{{ H5P_DEV_DIR }}"
    archive="{{ H5P_DEV_DIR }}/h5p-dev.tar.gz"
    curl -fsSL "https://github.com/hdf5-pure/devtools/releases/download/{{ H5P_DEV_TAG }}/h5p-dev-{{ H5P_DEV_TARGET }}.tar.gz" -o "$archive"
    printf '%s  %s\n' "$sha256" "$archive" | $checksum >&2
    tar -xzf "$archive" -C "{{ H5P_DEV_DIR }}"
    rm -f "$archive"
