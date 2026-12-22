from hdf5_pure_scripts.release import (
    cycle_release_type,
    pull_request_release_type,
    set_lock_versions,
    unwrap_markdown,
)

LOCK = """\
[[package]]
name = "hdf5-pure"
version = "0.48.0"
dependencies = [
 "hdf5-pure-core",
]

[[package]]
name = "hdf5-pure-core"
version = "0.48.0"

[[package]]
name = "hdf5-pure-fuzz"
version = "0.0.0"
"""


def test_set_lock_versions_sets_each_recorded_package():
    updated = set_lock_versions(LOCK, "0.49.0", ["hdf5-pure", "hdf5-pure-core"])
    assert updated == LOCK.replace('version = "0.48.0"', 'version = "0.49.0"')


def test_set_lock_versions_skips_a_package_the_lock_does_not_record():
    assert set_lock_versions(LOCK, "0.49.0", ["hdf5-pure-io"]) == LOCK


def test_set_lock_versions_keeps_a_name_that_extends_a_released_one():
    updated = set_lock_versions(LOCK, "0.49.0", ["hdf5-pure"])
    assert 'name = "hdf5-pure-core"\nversion = "0.48.0"' in updated
    assert 'name = "hdf5-pure-fuzz"\nversion = "0.0.0"' in updated


def test_cycle_release_type_minor_for_non_empty_breaking_changes_section():
    changelog = """\
## [Unreleased]

### Breaking changes

- `File::as_bytes` is removed.

### Added

- Added `Hyperslab`.
"""
    assert cycle_release_type(changelog) == "minor"


def test_cycle_release_type_patch_for_empty_breaking_changes_section():
    changelog = """\
## [Unreleased]

### Breaking changes

### Fixed

- Fixed a bug.
"""
    assert cycle_release_type(changelog) == "patch"


def test_cycle_release_type_patch_for_empty_breaking_changes_at_end_of_section():
    changelog = """\
## [Unreleased]

### Breaking changes

## [0.48.0] - 2026-11-11

### Breaking changes

- Earlier breaking change.
"""
    assert cycle_release_type(changelog) == "patch"


def test_cycle_release_type_minor_for_legacy_breaking_marker():
    changelog = """\
## [Unreleased]

### Changed

- **Breaking:** `File::as_bytes` is removed.
"""
    assert cycle_release_type(changelog) == "minor"


def test_pull_request_release_type_minor_for_promoted_breaking_changes_section():
    changelog = """\
## [Unreleased]

## [0.49.0] - 2026-12-22

### Breaking changes

- `File::as_bytes` is removed.
"""
    diff = "+## [0.49.0] - 2026-12-22\n"
    assert pull_request_release_type(changelog, diff) == "minor"


def test_pull_request_release_type_patch_for_promoted_empty_breaking_changes_section():
    changelog = """\
## [Unreleased]

## [0.48.1] - 2026-12-22

### Breaking changes

### Fixed

- Fixed a bug.
"""
    diff = "+## [0.48.1] - 2026-12-22\n"
    assert pull_request_release_type(changelog, diff) == "patch"


def test_pull_request_release_type_minor_for_promoted_legacy_breaking_marker():
    changelog = """\
## [Unreleased]

## [0.49.0] - 2026-12-22

### Removed

- **Breaking:** `File::as_bytes` is removed.
"""
    diff = "+## [0.49.0] - 2026-12-22\n"
    assert pull_request_release_type(changelog, diff) == "minor"


def test_cycle_release_type_minor_for_breaking_changes_with_topic_subheadings():
    changelog = """\
## [Unreleased]

### Breaking changes

#### Reading

- `File::as_bytes` is removed.

### Added

- Added `Hyperslab`.
"""
    assert cycle_release_type(changelog) == "minor"


def test_cycle_release_type_patch_for_breaking_changes_with_empty_topic_subheadings():
    changelog = """\
## [Unreleased]

### Breaking changes

#### Reading

### Fixed

- Fixed a bug.
"""
    assert cycle_release_type(changelog) == "patch"


def test_pull_request_release_type_minor_for_promoted_breaking_changes_with_subheadings():
    changelog = """\
## [Unreleased]

## [0.49.0] - 2026-12-22

### Breaking changes

#### Core types

- `SuperblockStatus` is removed.
"""
    diff = "+## [0.49.0] - 2026-12-22\n"
    assert pull_request_release_type(changelog, diff) == "minor"


def test_unwrap_markdown_joins_wrapped_list_items_and_paragraphs():
    text = """\
A summary that
wraps.

### Fixed

#### Reading

- Fixed a bug that
  wraps ([#1](url),
  [#2](url)).
- Fixed another.
  - A nested item
    that wraps.
"""
    expected = """\
A summary that wraps.

### Fixed

#### Reading

- Fixed a bug that wraps ([#1](url), [#2](url)).
- Fixed another.
  - A nested item that wraps.
"""
    assert unwrap_markdown(text) == expected


def test_unwrap_markdown_keeps_fenced_code_and_collapses_blank_runs():
    text = """\


Intro.



```sh
cargo publish \\
  -p hdf5-pure-core
```
[link]: https://example.com
"""
    expected = """\
Intro.

```sh
cargo publish \\
  -p hdf5-pure-core
```
[link]: https://example.com
"""
    assert unwrap_markdown(text) == expected
