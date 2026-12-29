# Releases

## Versioning

`0.x.0` may break, `0.x.y` may not. Bump versions only in release pull requests.
Between releases, `Cargo.toml` on `master` keeps the last published version.

List every public API break under `### Breaking changes` in the changelog. A cycle with breaking
changes requires a minor release, otherwise a patch. CI checks the accumulated API delta against
that bump. Review checks each entry.

## Changelog

Edit `CHANGELOG.md` under `## [Unreleased]` for user-visible changes.

- Write one or two short sentences per entry: capability or fix, public API name, caveat if needed,
  then `([#NN](url))`.
- Start bug fixes with "Fixed <the bug>". Describe replacement behavior only where users need to act.
- Skip `__private` and workspace-internal items. They are not public API and do not get changelog
  entries.
- List every public API break and removal under `### Breaking changes`. Release tooling reads that
  section to determine the version bump.
- Use `### Performance` for execution time, memory, allocation, or I/O improvements without API
  changes. Keep each entry brief and name the public operation (never internal parsers). Put
  before-and-after benchmark tables and measurement details in the linked pull request description.

Group entries under these `###` sections in order, omitting any empty section:

- **Breaking changes**
- **Added**
- **Changed**
- **Deprecated**
- **Fixed**
- **Performance**

In large sections, group entries with optional `####` topic subheadings in this order, omitting
empty topics. Small sections and patch releases omit `####` subheadings:

- **Reading**
- **Writing and repacking**
- **In-place editing and durability**
- **File-space management**
- **Datatypes, dataspaces, and filters**
- **Core types**
- **MATLAB (.mat)**
- **`no_std` and Cargo features**
- **Format validation** (under **Fixed**, keeping per-PR malformed-file and parser-hardening fixes separate)

## Cutting one

1. Start from clean `master`. Run `just ci-local`.
2. `just release::prepare VERSION`. Optional release summary: `--summary-file PATH`.
3. `just release::pr VERSION`, using the same version.
4. Wait for approval and passing CI, including the workspace publication dry run.
5. For unpublished crate names, follow the first-publication steps below.
6. Merge. The Release workflow publishes packages, tags the commit and creates the GitHub release.

Rerun a failed workflow job to resume. Already-published versions are skipped.

Manual fallback: check out the merged release commit. Run `cargo login`, `gh auth login`,
then `just release::publish`.

## A crate's first publication

Before merging its first release PR:

1. Check out the approved PR revision. Keep the tree clean.
2. `cargo login` with an API token that permits creating crates.
3. Publish new crates with `cargo publish`, one `-p NAME` per crate. Cargo orders uploads by dependency.
4. Add each crate's Trusted Publishing entry on crates.io: `hdf5-pure/hdf5-pure`, workflow `release.yml`.

For the first workspace release:

```sh
cargo publish \
  -p hdf5-pure-core \
  -p hdf5-pure-filter \
  -p hdf5-pure-format \
  -p hdf5-pure-space
```

Retry only unpublished versions. Changes to published contents require a new version.

## Release candidates

Use `X.Y.Z-rc.N` with the same release steps. `[Unreleased]` stays open until the final release.
Finish the candidate cycle before preparing a different target version.

Announce candidates to dependents. Collect feedback. Publish another candidate for fixes.
Prepare the final release explicitly.

## The API delta

`prepare` reports the delta from the previous stable release. Check it against the changelog.
`publish` blocks an insufficient version bump.

`just api::release-type` reads the bump from `[Unreleased]` or the section promoted by the release PR.
`just api::semver-release-type` translates it for `cargo semver-checks`, as CI uses it.

API checks resolve each package's baseline once before running its profiles. A version change against
the comparison ref uses the previous stable release, including after publication. Other changes use
each package's latest published stable release.

Manual override: `--skip-api-delta` on `prepare` or `publish`.
