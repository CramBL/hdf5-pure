set lazy

import "h5p-dev.just"
set shell := ["sh", "-cuf"]
set working-directory := ".."

# Run mutation tests with `cargo-mutants`, given exactly the arguments.
cargo *ARGS: ensure-h5p-dev
    {{ H5P_DEV }} mutants run {{ ARGS }}

# Run mutation tests on lines changed since a base revision (default `origin/master`).
diff BASE="origin/master" *ARGS: ensure-h5p-dev
    {{ H5P_DEV }} mutants diff {{ BASE }} -- {{ ARGS }}

# Run mutation tests on `hdf5-pure-space`.
space *ARGS: ensure-h5p-dev
    {{ H5P_DEV }} mutants suite space -- {{ ARGS }}

# Run mutation tests on the core edit state-machine modules in `hdf5-pure-engine`.
edit-core *ARGS: ensure-h5p-dev
    {{ H5P_DEV }} mutants suite edit-core -- {{ ARGS }}
