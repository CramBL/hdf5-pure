# The dated nightly scripts/nightly.txt pins for the checks that need nightly.
NIGHTLY := trim(read(source_directory() / "nightly.txt"))
# The external interoperability test package.
CROSSCHECK := "hdf5-pure-crosscheck"
# The crosschecks and the crates whose native crosschecks link libhdf5.
INTEROP := "-p " + CROSSCHECK + " -p hdf5-pure -p hdf5-pure-engine"
# Every workspace crate but the crosschecks, for the workspace-wide recipes.
WORKSPACE := "--workspace --exclude " + CROSSCHECK
# The crates that build without `std`, which the portability recipes check on every target.
PORTABLE := "-p hdf5-pure -p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine -p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-io -p hdf5-pure-mat -p hdf5-pure-metadata -p hdf5-pure-space"
# The workspace crates that publish to crates.io, as `-p` arguments.
PUBLISHED := "-p hdf5-pure -p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine -p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-fs -p hdf5-pure-io -p hdf5-pure-mat -p hdf5-pure-metadata -p hdf5-pure-space"
# Every documented public feature on the facade, including the default features.
PUBLIC_FEATURES := "std,deflate,fast-deflate,mat,serde,ndarray,num-complex,provenance,zfp"
# The public facade features whose dependency graphs remain `no_std`-compatible.
NO_STD_PUBLIC_FEATURES := "deflate,mat,num-complex,provenance,serde,zfp"
# The facade's public features the full recipes enable beside its defaults.
FULL_PUBLIC_FEATURES := "fast-deflate,mat,ndarray,num-complex,provenance,serde,zfp"
# The complete feature sets for local tests, doctests, and CI shards.
FEATURE_TEST_CONFIGURATIONS := "default," + replace(FULL_PUBLIC_FEATURES, ",", " default,")
# The same features on the facade, as cargo arguments for a run over several packages.
FULL_PUBLIC := "--features " + replace_regex(FULL_PUBLIC_FEATURES, '[^,]+', 'hdf5-pure/$0')
# Every workspace crate but the crosschecks with those features, as one argument.
WORKSPACE_FULL := f"{{ WORKSPACE }} {{ FULL_PUBLIC }}"
PUBLISHED_FULL := f"{{ PUBLISHED }} {{ FULL_PUBLIC }}"
# Arguments that select packages themselves, in place of a recipe's default selection.
SELECTS := '(^|\s)(-p|--package|--workspace)(\s|=|$)'
# Arguments that select features themselves, in place of a recipe's default features.
SELECTS_FEATURES := '(^|\s)(--features|--all-features|--no-default-features)(\s|=|$)'
# Disable the progress bar on dumb terminals outside CI, where it hides nextest output.
export NEXTEST_SHOW_PROGRESS := env("NEXTEST_SHOW_PROGRESS", if env("TERM", "") == "dumb" { if env("CI", "") == "" { "none" } else { "auto" } } else { "auto" })

# `COMMAND` with `ARGS`, over `DEFAULT` unless `ARGS` select packages.
[private]
run COMMAND DEFAULT *ARGS:
    {{ COMMAND }} {{ if ARGS =~ SELECTS { "" } else { DEFAULT } }} {{ ARGS }}
