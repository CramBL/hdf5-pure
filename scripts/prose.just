set lazy

import "h5p-dev.just"
set working-directory := ".."

# The gate CI runs: the rule cases, the lines added since BASE and the commit messages in the range.
default BASE="origin/master": test (added BASE)

# Download the style and the grammars .vale.ini pins into .vale/styles/.
sync: ensure-h5p-dev
    {{ H5P_DEV }} prose sync

# The cases in the .test.yml files beside the rules of .vale/styles/Hdf5Pure.
test: ensure-h5p-dev
    {{ H5P_DEV }} prose test

# The tracked Markdown files, the whole backlog.
docs: ensure-h5p-dev
    {{ H5P_DEV }} prose docs

# The comments of the Rust and Python sources, the whole backlog.
source: ensure-h5p-dev
    {{ H5P_DEV }} prose source

# The comments of the justfiles, TOML files and workflows, the whole backlog.
scripts: ensure-h5p-dev
    {{ H5P_DEV }} prose scripts

# Every commit message in RANGE.
commits RANGE="origin/master..HEAD": ensure-h5p-dev
    {{ H5P_DEV }} prose commits {{ RANGE }}

# Alerts on lines added since BASE, as GitHub annotations, failing on an error.
added BASE="origin/master": ensure-h5p-dev
    {{ H5P_DEV }} prose added {{ BASE }}

# Every surface, the whole backlog.
all: docs source scripts commits
