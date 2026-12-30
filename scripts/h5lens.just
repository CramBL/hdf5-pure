set positional-arguments
set working-directory := ".."

uv := "uv run --project scripts/python --locked"

# Clone or synchronize the pinned external HDFGroup/h5lens checkout under /tmp/h5lens.
fetch *ARGS:
    {{ uv }} h5lens-corpus fetch "$@"

# Generate the h5lens test corpus under /tmp/h5lens using a built libhdf5 release.
corpus *ARGS:
    {{ uv }} h5lens-corpus corpus "$@"

# Sweep the reader and h5py differential check against the pinned h5lens corpus.
sweep *ARGS:
    {{ uv }} h5lens-corpus sweep "$@"

# Compare `corpus_probe` and h5py manifests side by side for one HDF5 file.
compare FILE *ARGS:
    {{ uv }} h5lens-corpus compare "$@"

# Show h5lens expectations, registry cases, and libhdf5 evidence matching QUERY.
info QUERY *ARGS:
    {{ uv }} h5lens-corpus info "$@"

# Build h5markers under /tmp/h5lens/build and scan FILE for format signatures.
markers FILE *ARGS:
    {{ uv }} h5lens-corpus markers "$@"

# Run h5policy-probe on FILE against a built tmp/hdf5 release.
libhdf5-probe FILE *ARGS:
    {{ uv }} h5lens-corpus libhdf5-probe "$@"

# Run h5policy on FILE with GNU poke, defaulting to the untrusted-strict profile.
policy FILE *ARGS:
    {{ uv }} h5lens-corpus policy "$@"

# Inspect FILE with h5explain and GNU poke in batch or interactive mode.
explain FILE *ARGS:
    {{ uv }} h5lens-corpus explain "$@"

# Run h5policy-diff with GNU poke, PyYAML, and h5py.
diff *ARGS:
    {{ uv }} h5lens-corpus diff "$@"

# Run h5mutate with PyYAML and NumPy (and GNU poke with `--verify`).
mutate *ARGS:
    {{ uv }} h5lens-corpus mutate "$@"
