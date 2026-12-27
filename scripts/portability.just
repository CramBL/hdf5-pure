set lazy

import "constants.just"

set working-directory := ".."

# The full-public features except `fast-deflate`, whose zlib-ng C build lacks an i686 toolchain.
FULL_PUBLIC_WITHOUT_ZLIB_NG := "--features deflate,fs,mat,ndarray,num-complex,provenance,serde,zfp"
# The `no_std` public features on the facade, as cargo arguments for a run over several packages.
NO_STD_PUBLIC := "--features " + replace_regex(NO_STD_PUBLIC_FEATURES, '[^,]+', 'hdf5-pure/$0')
# The library-only panic, cast, and unsafe lints denied on both pointer widths by `cast-gate`.
LIBRARY_LINT_FLAGS := "-D clippy::panic -D clippy::unwrap_in_result -D clippy::cast_possible_truncation -D clippy::cast_possible_wrap -D clippy::cast_sign_loss -D clippy::cast_precision_loss -D unsafe_code -D unfulfilled_lint_expectations"
# The features the 32-bit and big-endian tests build the portable crates with, in place of their defaults.
PORTABILITY_FEATURES := "fast-deflate,fs,mat,ndarray,num-complex,provenance,serde,zfp"
CROSS_VERBOSE := if env("CI_CROSS_CANDIDATE", "false") == "true" { "-vv" } else { "" }
# The package whose tests run the in-memory API on wasm32.
WASM_TEST := "hdf5-pure-wasm-test"

# The cross-target tests need `cross` and Docker, and the wasm32 tests a `wasm-bindgen-test-runner`, so they are not run here.
default: check-no-std check-wasm check-bare-metal clippy-32bit cast-gate

# The portable crates on the host without defaults, the facade with `deflate` and its MAT features, `hdf5-pure-mat` with its `no_std` features, and Clippy over the `no_std` allocation tests.
check-no-std:
    cargo check --locked {{ PORTABLE }} --no-default-features
    # Check the test I/O helpers without the standard library.
    cargo check --locked -p test-util-io --no-default-features
    cargo check --locked -p hdf5-pure --no-default-features --features deflate
    cargo check --locked -p hdf5-pure --no-default-features --features deflate,mat,serde,num-complex
    cargo check --locked -p hdf5-pure-mat --no-default-features --features deflate,serde,num-complex
    cargo clippy --locked -p hdf5-pure-no-std-test --test no_std_allocation_bounds -- -D warnings

# The portable crates without defaults, the facade with `deflate` or defaults (with and without its MAT features), `hdf5-pure-mat` with its `no_std` features, and Clippy over the wasm32 tests.
check-wasm:
    cargo check --locked {{ PORTABLE }} --target wasm32-unknown-unknown --no-default-features
    # Check the test I/O helpers on wasm32 without the standard library.
    cargo check --locked -p test-util-io --target wasm32-unknown-unknown --no-default-features
    cargo check --locked -p hdf5-pure --target wasm32-unknown-unknown --no-default-features --features deflate
    cargo check --locked -p hdf5-pure --target wasm32-unknown-unknown --no-default-features --features deflate,mat,serde,num-complex
    cargo check --locked -p hdf5-pure --target wasm32-unknown-unknown
    cargo check --locked -p hdf5-pure --target wasm32-unknown-unknown --features mat,serde,num-complex
    cargo check --locked -p hdf5-pure-mat --target wasm32-unknown-unknown --no-default-features --features deflate,serde,num-complex
    cargo clippy --locked -p {{ WASM_TEST }} --target wasm32-unknown-unknown --all-targets -- -D warnings

# The wasm32 tests under Node, which need the `wasm-bindgen-test-runner` of the wasm-bindgen release `Cargo.lock` pins.
test-wasm:
    CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner cargo test --locked -p {{ WASM_TEST }} --target wasm32-unknown-unknown

# The wasm-bindgen release `Cargo.lock` pins, which the runner that `test-wasm` calls must match.
wasm-bindgen-version:
    @cargo pkgid --locked wasm-bindgen | sed 's/.*@//'

# The portable crates without defaults, the facade with `deflate` and its MAT features, and `hdf5-pure-mat` with its `no_std` features on bare metal.
check-bare-metal:
    cargo build --locked {{ PORTABLE }} --no-default-features --target thumbv7em-none-eabi
    # Check the test I/O helpers on bare metal without the standard library.
    cargo check --locked -p test-util-io --no-default-features --target thumbv7em-none-eabi
    cargo build --locked -p hdf5-pure --no-default-features --features deflate --target thumbv7em-none-eabi
    cargo build --locked -p hdf5-pure --no-default-features --features deflate,mat,serde,num-complex --target thumbv7em-none-eabi
    cargo build --locked -p hdf5-pure-mat --no-default-features --features deflate,serde,num-complex --target thumbv7em-none-eabi

# Clippy over the portable crates on i686, with the default and the full-public features.
clippy-32bit:
    cargo clippy --locked {{ PORTABLE }} --target i686-unknown-linux-gnu --lib -- -D warnings
    cargo clippy --locked {{ PORTABLE }} --target i686-unknown-linux-gnu --lib {{ FULL_PUBLIC_WITHOUT_ZLIB_NG }} -- -D warnings

# The library-only panic, cast, and unsafe lints on host, `no_std`, and i686.
cast-gate:
    cargo clippy --locked {{ PUBLISHED_FULL }} --lib -- {{ LIBRARY_LINT_FLAGS }}
    cargo clippy --locked {{ PORTABLE }} --lib --no-default-features {{ NO_STD_PUBLIC }} -- {{ LIBRARY_LINT_FLAGS }}
    cargo clippy --locked {{ PUBLISHED }} --target i686-unknown-linux-gnu --lib {{ FULL_PUBLIC_WITHOUT_ZLIB_NG }} -- {{ LIBRARY_LINT_FLAGS }}

QEMU_PROFILE := env("QEMU_CARGO_PROFILE", "test-qemu")
# The cargo profile of the i686 tests, which the x86_64 host executes natively.
I686_PROFILE := env("I686_CARGO_PROFILE", "test-optimized")

# The portable crates' tests on i686, executed natively on an x86_64 host.
test-32bit FEATURES=PORTABILITY_FEATURES:
    cross test {{ CROSS_VERBOSE }} \
        --config 'build.rustc-wrapper=""' \
        --config 'target."i686-unknown-linux-gnu".linker="i686-linux-gnu-gcc"' \
        --config 'target."x86_64-unknown-linux-gnu".linker="cc"' \
        --locked \
        --profile {{ I686_PROFILE }} \
        {{ PORTABLE }} \
        --target i686-unknown-linux-gnu \
        --no-default-features \
        --features "{{ FEATURES }}"

test-big-endian:
    cross test {{ CROSS_VERBOSE }} \
        --config 'build.rustc-wrapper=""' \
        --config 'target."s390x-unknown-linux-gnu".linker="s390x-linux-gnu-gcc"' \
        --config 'target."x86_64-unknown-linux-gnu".linker="cc"' \
        --locked \
        --profile {{ QEMU_PROFILE }} \
        {{ PORTABLE }} \
        --target s390x-unknown-linux-gnu \
        --no-default-features \
        --features "{{ PORTABILITY_FEATURES }}"

# The crosschecks against the C library, cross-compiled for the same 32-bit target `test-32bit` checks.
test-32bit-hdf5 FEATURES="serde,ndarray,provenance":
    cross test {{ CROSS_VERBOSE }} \
        --config 'build.rustc-wrapper=""' \
        --config 'target."i686-unknown-linux-gnu".linker="i686-linux-gnu-gcc"' \
        --config 'target."x86_64-unknown-linux-gnu".linker="cc"' \
        --locked \
        --profile {{ I686_PROFILE }} \
        --target i686-unknown-linux-gnu \
        -p {{ CROSSCHECK }} \
        --no-default-features \
        --features "libhdf5,__libhdf5-bundled,{{ FEATURES }}"

    cross test {{ CROSS_VERBOSE }} \
        --config 'build.rustc-wrapper=""' \
        --config 'target."i686-unknown-linux-gnu".linker="i686-linux-gnu-gcc"' \
        --config 'target."x86_64-unknown-linux-gnu".linker="cc"' \
        --locked \
        --profile {{ I686_PROFILE }} \
        --target i686-unknown-linux-gnu \
        -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --lib native_crosschecks \
        --no-default-features \
        --features "libhdf5,__libhdf5-bundled,{{ FEATURES }}"

# The crosschecks against the C library, cross-compiled and linked for the
# same big-endian target `test-big-endian` checks. `QEMU_TEST_SHARD` defaults to `all`.
# `free-space` selects the external crosschecks with `file_space` in their names and all native
# crosschecks, and `other` the remaining external crosschecks.
test-big-endian-hdf5 FEATURES="serde,ndarray,provenance":
    #!/usr/bin/env bash
    set -euo pipefail
    shard="${QEMU_TEST_SHARD-all}"
    test_args=()
    case "$shard" in
        all) ;;
        free-space) test_args=(-- file_space) ;;
        other) test_args=(-- --skip file_space) ;;
        *) printf 'Unknown QEMU_TEST_SHARD: %q\n' "$shard" >&2; exit 1 ;;
    esac
    cross test {{ CROSS_VERBOSE }} \
        --config 'build.rustc-wrapper=""' \
        --config 'target."s390x-unknown-linux-gnu".linker="s390x-linux-gnu-gcc"' \
        --config 'target."x86_64-unknown-linux-gnu".linker="cc"' \
        --locked \
        --profile {{ QEMU_PROFILE }} \
        --target s390x-unknown-linux-gnu \
        -p {{ CROSSCHECK }} \
        --no-default-features \
        --features "libhdf5,__libhdf5-bundled,{{ FEATURES }}" \
        "${test_args[@]}"

    if [[ "$shard" != other ]]; then
        cross test {{ CROSS_VERBOSE }} \
            --config 'build.rustc-wrapper=""' \
            --config 'target."s390x-unknown-linux-gnu".linker="s390x-linux-gnu-gcc"' \
            --config 'target."x86_64-unknown-linux-gnu".linker="cc"' \
            --locked \
            --profile {{ QEMU_PROFILE }} \
            --target s390x-unknown-linux-gnu \
            -p {{ CROSSCHECK }} -p hdf5-pure -p hdf5-pure-engine --lib native_crosschecks \
            --no-default-features \
            --features "libhdf5,__libhdf5-bundled,{{ FEATURES }}"
    fi
