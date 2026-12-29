ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG RUST_VERSION
ARG SOURCE_REVISION
LABEL org.opencontainers.image.source="https://github.com/hdf5-pure/hdf5-pure" \
      org.opencontainers.image.revision="${SOURCE_REVISION}"

ENV RUSTUP_HOME="/opt/rustup" \
    CARGO_HOME="/opt/cargo" \
    PATH="/opt/mold/bin:/opt/cargo/bin:/opt/ci-tools/bin:${PATH}"
COPY ci/matio.env docker/ci/matio/packages.txt /tmp/matio-build/
COPY docker/ci/matio/linux-64.lock /opt/matio-linux-64.lock
COPY scripts/ci/install-mold.sh docker/ci/matio/install.sh /tmp/matio-build/
RUN bash /tmp/matio-build/install.sh && rm -rf /tmp/matio-build

ENV RUSTUP_TOOLCHAIN="${RUST_VERSION}" \
    LIBRARY_PATH="/opt/matio/lib" \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="cc" \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C force-frame-pointers=yes -C link-arg=-fuse-ld=mold -C link-arg=-Wl,-rpath,/opt/matio/lib"
