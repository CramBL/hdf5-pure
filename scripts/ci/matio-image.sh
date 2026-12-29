#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source ci/matio.env
command=${1:?usage: matio-image.sh reference|build|publish [IMAGE]}
inputs=(ci/matio.env rust-toolchain.toml docker/ci/matio/* scripts/ci/install-mold.sh scripts/ci/matio-image.sh)
channel=$(sed -n 's/^channel = "\([^"[:space:]]*\)"$/\1/p' rust-toolchain.toml)
test -n "$channel"
digest=$(printf '%s\0' "${inputs[@]}" | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12)
reference="ghcr.io/hdf5-pure/hdf5-pure-matio:rust-$channel-$digest"
if [[ $command == reference ]]; then
    printf '%s\n' "$reference"
    exit 0
fi
case "$command" in build|publish) ;; *) exit 1 ;; esac
image=${2:-$reference}
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
cp --parents "${inputs[@]}" "$context"
docker build --platform linux/amd64 --file "$context/docker/ci/matio/Dockerfile" \
    --build-arg "BASE_IMAGE=$MATIO_PARENT" --build-arg "RUST_VERSION=$channel" \
    --build-arg "SOURCE_REVISION=$(git rev-parse HEAD)" \
    --tag "$image" "$context"
size=$(docker image inspect --format '{{.Size}}' "$image")
printf 'Matio image: %s\nImage size: %s bytes\nCompiler: %s\n' "$image" "$size" "$channel"
if [[ $command == publish ]]; then
    docker push "$image"
    printf 'Published image: %s\nCompiler: %s\n' "$image" "$channel" | tee -a "$GITHUB_STEP_SUMMARY"
fi
