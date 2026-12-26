#!/usr/bin/env bash
set -euo pipefail
cd /tmp/matio-build
source matio.env
: "${RUST_VERSION:?missing Rust toolchain version}"
apt-get update
xargs apt-get install --assume-yes --no-install-recommends < packages.txt
rm -rf /var/lib/apt/lists/*
curl -fsSL "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/x86_64-unknown-linux-gnu/rustup-init" -o rustup-init
printf '%s  rustup-init\n' "$RUSTUP_SHA256" | sha256sum --check
chmod +x rustup-init
./rustup-init --yes --no-modify-path --profile minimal --default-toolchain none
rustup toolchain install --no-self-update --profile minimal "$RUST_VERSION"
rustup default "$RUST_VERSION"
rustup component list --installed > /opt/rust-components.txt
mkdir -p /opt/ci-tools/bin
curl -fsSL "https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64" -o micromamba
printf '%s  micromamba\n' "$MICROMAMBA_SHA256" | sha256sum --check
chmod +x micromamba
export MAMBA_ROOT_PREFIX=/tmp/matio-packages
# `docker/ci/matio/linux-64.lock` pins `libmatio` against HDF5 1.14 (1.14.6) instead of HDF5 2.x,
# which an unconstrained conda-forge solve selects. Regenerate it from the repository root with:
#   micromamba create --dry-run --json --no-rc --no-env --override-channels \
#       --channel conda-forge --platform linux-64 --prefix /tmp/matio-lock \
#       libmatio 'hdf5=1.14.*' \
#       | jq -r '"@EXPLICIT", (.actions.LINK | sort_by(.name) | .[] | "\(.url)#\(.sha256)")' \
#       > docker/ci/matio/linux-64.lock
./micromamba create --yes --prefix /opt/matio --file /opt/matio-linux-64.lock
mkdir -p /opt/matio-licenses
while IFS= read -r -d '' licenses; do
    package=${licenses%/info/licenses}
    cp -r "$licenses" "/opt/matio-licenses/${package##*/}"
done < <(find "$MAMBA_ROOT_PREFIX/pkgs" -type d -path '*/info/licenses' -print0)
./micromamba clean --all --yes
for tool in just nextest; do
    if [[ $tool == just ]]; then
        url="https://github.com/casey/just/releases/download/$JUST_VERSION/just-$JUST_VERSION-x86_64-unknown-linux-musl.tar.gz"
        checksum=$JUST_SHA256
        binary=just
    else
        url="https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-$NEXTEST_VERSION/cargo-nextest-$NEXTEST_VERSION-x86_64-unknown-linux-gnu.tar.gz"
        checksum=$NEXTEST_SHA256
        binary=cargo-nextest
    fi
    curl -fsSL "$url" -o tool.tar.gz
    printf '%s  tool.tar.gz\n' "$checksum" | sha256sum --check
    tar -xzf tool.tar.gz -C /opt/ci-tools/bin "$binary"
done
rustc --version --verbose
cargo --version
just --version
cargo-nextest --version
bash install-mold.sh /opt/mold
dpkg-query --show > /opt/system-packages.txt
