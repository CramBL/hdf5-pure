set working-directory := ".."

default: shear zizmor typos justfiles lychee-added

shear:
    cargo shear

# Static analysis of the workflows under .github.
zizmor:
    zizmor .github

# The root `justfile` and every module, parsed and formatted as `just --fmt` writes them.
justfiles:
    #!/usr/bin/env bash
    set -euo pipefail
    for justfile in $(git ls-files -- justfile '*.just'); do
        {{ quote(just_executable()) }} --fmt --check --justfile "$justfile"
    done

# Spelling, over every tracked file. typos.toml lists the words the format uses.
typos:
    typos

# Every link in the tracked Markdown files and Rust sources, online. The Links
# workflow runs it weekly.
lychee:
    git ls-files -- {{ lychee_paths }} | lychee --files-from -

# The links on the lines added since BASE, online. No other URL is requested,
# so a host that is down elsewhere does not fail the run.
lychee-added BASE="origin/master":
    #!/usr/bin/env bash
    set -euo pipefail
    diff="$(git diff -U0 "{{ BASE }}...HEAD" -- {{ lychee_paths }})"
    added="$(printf '%s\n' "$diff" | grep -E '^\+' | grep -vE '^\+\+\+ ' || true)"
    if [ -z "$added" ]; then
        exit 0
    fi
    printf '%s\n' "$added" | lychee -

# The paths both lychee recipes read, as `git ls-files` and `git diff` take
# them. lychee reads a `.rs` file as text, so it requests the URLs in a doc
# comment.
lychee_paths := "'*.md' '*.rs'"
