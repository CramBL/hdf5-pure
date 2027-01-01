set lazy

import "constants.just"
set shell := ["sh", "-cuf"]
set working-directory := ".."

# Packages covered by default in `diff`.
DIFF_PACKAGES := "-p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine -p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-io -p hdf5-pure-metadata -p hdf5-pure-space"
# File globs covered by default in `diff`.
DIFF_FILES := "-f 'crates/hdf5-pure-core/src/**/*.rs' -f 'crates/hdf5-pure-data/src/**/*.rs' -f 'crates/hdf5-pure-filter/src/**/*.rs' -f 'crates/hdf5-pure-format/src/**/*.rs' -f 'crates/hdf5-pure-io/src/**/*.rs' -f 'crates/hdf5-pure-metadata/src/**/*.rs' -f 'crates/hdf5-pure-space/src/**/*.rs' -f 'crates/hdf5-pure-engine/src/edit.rs' -f 'crates/hdf5-pure-engine/src/edit/**/*.rs'"
# Core edit state-machine modules covered by `edit-core`.
EDIT_CORE_FILES := "-f crates/hdf5-pure-engine/src/edit/commit/mod.rs -f crates/hdf5-pure-engine/src/edit/commit/publish.rs -f crates/hdf5-pure-engine/src/edit/commit/rollback.rs -f crates/hdf5-pure-engine/src/edit/paged_persistence.rs -f crates/hdf5-pure-engine/src/edit/paged_persistence/layout.rs -f crates/hdf5-pure-engine/src/edit/tail_recycling.rs -f crates/hdf5-pure-engine/src/edit/aggregation.rs -f crates/hdf5-pure-engine/src/edit/allocation.rs -f crates/hdf5-pure-engine/src/edit/reclaim.rs"
# Arguments that select files themselves, in place of the default `diff` globs.
SELECTS_FILES := '(^|\s)(-f|--file)(\s|=|$)'
# Memory cap for a Linux run, `MUTANTS_MEMORY_MAX` overrides it and `off` removes it. CI has none.
MEMORY_MAX := if env("CI", "") == "" { env("MUTANTS_MEMORY_MAX", "8G") } else { "off" }
# Swap cap for a Linux run, `MUTANTS_MEMORY_SWAP_MAX` overrides it.
MEMORY_SWAP_MAX := env("MUTANTS_MEMORY_SWAP_MAX", "0")
# The command that runs a Linux mutation test, inside a systemd memory scope unless the cap is `off`.
LINUX_RUN := if MEMORY_MAX == "off" { "cargo mutants --in-place" } else { "systemd-run --user --scope --quiet -p MemoryMax=" + MEMORY_MAX + " -p MemorySwapMax=" + MEMORY_SWAP_MAX + " -p OOMPolicy=continue -- just mutants::_scoped" }

# Run mutation tests with `cargo-mutants`.
cargo *ARGS: (_run ARGS)

# Run mutation tests on lines changed since a base revision (default `origin/master`).
[positional-arguments]
diff *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "$#" -eq 0 || "$1" == -* ]]; then
        base="origin/master"
    else
        base="$1"
        shift
    fi
    diff_file="$(mktemp)"
    trap 'rm -f "$diff_file"' EXIT
    git diff "${base}...HEAD" > "$diff_file"
    if [ ! -s "$diff_file" ]; then
        echo "No diff against ${base}; skipping mutation tests." >&2
        exit 0
    fi
    extra=()
    for arg in "$@"; do
        extra+=("$(printf '%q' "$arg")")
    done
    just mutants::_run \
        {{ if ARGS =~ SELECTS { "" } else { DIFF_PACKAGES } }} \
        {{ if ARGS =~ SELECTS { "" } else if ARGS =~ SELECTS_FEATURES { "" } else { "--all-features" } }} \
        {{ if ARGS =~ SELECTS { "" } else if ARGS =~ SELECTS_FILES { "" } else { DIFF_FILES } }} \
        --in-diff "$diff_file" "${extra[@]}"

# Run mutation tests on `hdf5-pure-space`.
space *ARGS: (_run "-p hdf5-pure-space" ARGS)

# Run mutation tests on the core edit state-machine modules in `hdf5-pure-engine`.
edit-core *ARGS: (_run "-p hdf5-pure-engine" (if ARGS =~ SELECTS_FEATURES { "" } else { "--features fs,deflate" }) EDIT_CORE_FILES "--cargo-test-arg=--lib --cargo-test-arg=edit::" ARGS)

# Run `cargo-mutants` in place, under a systemd memory scope on Linux.
[linux]
[private]
_run *ARGS: _require-systemd-scope
    {{ LINUX_RUN }} {{ ARGS }}

# Run `cargo-mutants` in place.
[dragonfly]
[freebsd]
[macos]
[netbsd]
[openbsd]
[private]
[windows]
_run *ARGS:
    cargo mutants --in-place {{ ARGS }}

# Fail unless `systemd-run` can start a user scope, when the memory cap needs one.
[linux]
[private]
_require-systemd-scope:
    @{{ if MEMORY_MAX == "off" { "true" } else { "systemd-run --user --scope --quiet -- true || { echo 'error: systemd-run --user --scope is unavailable; set MUTANTS_MEMORY_MAX=off to run without a memory cap' >&2; exit 1; }" } }}

# Run `cargo-mutants` in place, then fail if the memory scope OOM-killed any process.
[linux]
[positional-arguments]
[private]
_scoped *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    status=0
    cargo mutants --in-place "$@" || status=$?
    cgroup="$(awk -F: '$1 == "0" { print $3; exit }' /proc/self/cgroup)"
    oom_kill="$(awk '$1 == "oom_kill" { print $2; exit }' "/sys/fs/cgroup${cgroup}/memory.events")"
    if (( oom_kill > 0 )); then
        echo "error: ${oom_kill} process(es) were OOM-killed under MemoryMax={{ MEMORY_MAX }}; inspect mutants.out/log/ for affected mutants" >&2
        exit "${status/#0/1}"
    fi
    exit "$status"
