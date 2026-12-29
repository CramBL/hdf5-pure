set working-directory := ".."

uv := "uv run --project scripts/python --locked"

# The gate CI runs: the rule cases, the lines added since BASE and the commit messages in the range.
default BASE="origin/master": test (added BASE)

# Download the style and the grammars .vale.ini pins into .vale/styles/.
sync:
    {{ uv }} lint-prose sync

# The cases in the .test.yml files beside the rules of .vale/styles/Hdf5Pure.
test:
    {{ uv }} lint-prose test

# The tracked Markdown files, the whole backlog.
docs:
    {{ uv }} lint-prose docs

# The comments of the Rust and Python sources, the whole backlog.
source:
    {{ uv }} lint-prose source

# The comments of the justfiles, TOML files and workflows, the whole backlog.
scripts:
    {{ uv }} lint-prose scripts

# Every commit message in RANGE.
commits RANGE="origin/master..HEAD":
    {{ uv }} lint-prose commits {{ RANGE }}

# Alerts on lines added since BASE, as GitHub annotations, failing on an error.
added BASE="origin/master":
    {{ uv }} lint-prose added {{ BASE }}

# Every surface, the whole backlog.
all: docs source scripts commits
