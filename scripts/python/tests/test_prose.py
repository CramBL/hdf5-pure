"""Tests for `hdf5_pure_scripts.prose`: the parsing and formatting the gate is built from.

No test runs Vale or reaches the network: `_VALE_JSON` and `_CONTRASTIVE_JSON`
are captured replies.
"""

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

import repository
from hdf5_pure_scripts import prose, repo_root

_VALE_JSON = """\
{
  "justfile": [
    {
      "Span": [3, 10],
      "Check": "Hdf5Pure.Overused",
      "Message": "Overused in generated prose: 'seamless'.",
      "Severity": "error",
      "Line": 12
    },
    {
      "Span": [17, 17],
      "Check": "Hdf5Pure.Semicolon",
      "Message": "Semicolon: split into two sentences.",
      "Severity": "error",
      "Line": 40
    }
  ]
}
"""

_CONTRASTIVE_JSON = """\
{
  "stdin.commit": [
    {
      "Span": [22, 32],
      "Check": "Hdf5Pure.Contrastive",
      "Message": "Contrastive 'rather than': state the current behaviour without the alternative.",
      "Severity": "error",
      "Line": 3
    }
  ]
}
"""

_STUB_ENGINE = prose.Engine(argv=["vale"], description="vale")

_REPLACEMENT_MESSAGE = "A replacement subject\n\nA replacement body.\n"

_SUPERSEDED_MESSAGE = "A superseded subject\n\nA superseded body.\n"

_BODY = "An appended note.\n"

_JUST_SOURCE = """\
# Lint the tracked Markdown files.
[doc("Every surface, the whole backlog.")]
docs:
    git ls-files -z '*.md'
"""

_TOML_SOURCE = """\
# The crate's own suite.
[package]
name = "hdf5-pure"
#Tight comment.
"""

_YAML_SOURCE = """\
# A pull request is gated against its base.
jobs:
  prose:
    runs-on: ubuntu-latest # trailing comments stay with the code
"""


def test_annotation_anchors_a_file_alert_on_its_line() -> None:
    alert = prose.parse_alerts(_VALE_JSON)[0]
    assert alert.annotation() == (
        "::error file=justfile,line=12::Hdf5Pure.Overused: Overused in generated prose: 'seamless'."
    )


def test_annotation_anchors_a_commit_alert_on_its_hash() -> None:
    alert = prose.parse_alerts(_VALE_JSON, where="8250d2ea", commit=True)[0]
    assert alert.annotation() == (
        "::error title=commit 8250d2ea::Hdf5Pure.Overused: Overused in generated prose: 'seamless'."
    )


@pytest.mark.parametrize(
    ("hunk", "expected"),
    [
        ("@@ -1,0 +5,3 @@", {5, 6, 7}),
        ("@@ -1 +5 @@", {5}),
        ("@@ -4,2 +3,0 @@", set()),
    ],
)
def test_added_lines_reads_a_hunk_header(hunk: str, expected: set[int]) -> None:
    diff = f"--- a/README.md\n+++ b/README.md\n{hunk}\n+added\n"
    assert prose.added_lines(diff).get("README.md", set()) == expected


def test_added_lines_keys_each_hunk_on_the_file_above_it() -> None:
    diff = """\
--- a/README.md
+++ b/README.md
@@ -1,0 +2,1 @@
+one
--- a/justfile
+++ b/justfile
@@ -8,0 +9,2 @@
+two
+three
"""
    assert prose.added_lines(diff) == {"README.md": {2}, "justfile": {9, 10}}


def test_keep_added_drops_an_alert_off_an_added_line() -> None:
    alerts = prose.parse_alerts(_VALE_JSON)
    kept = prose.keep_added(alerts, {"justfile": {12}})
    assert [alert.check for alert in kept] == ["Hdf5Pure.Overused"]


def test_parse_alerts_names_a_stdin_reply_after_the_file_it_read() -> None:
    alerts = prose.parse_alerts(_VALE_JSON.replace("justfile", "stdin.md"), where="scripts/x.just")
    assert [alert.where for alert in alerts] == ["scripts/x.just", "scripts/x.just"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            _JUST_SOURCE,
            "Lint the tracked Markdown files.\nEvery surface, the whole backlog.\n\n\n",
        ),
        (_TOML_SOURCE, "The crate's own suite.\n\n\nTight comment.\n"),
        (_YAML_SOURCE, "A pull request is gated against its base.\n\n\n\n"),
    ],
)
def test_comment_text_keeps_the_comments_and_blanks_the_rest(source: str, expected: str) -> None:
    assert prose.comment_text(source) == expected


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ("vale version 3.33.1\n", "3.33.1"),
        ("vale version v3.33.1\n", "3.33.1"),
        ("no version here\n", None),
    ],
)
def test_normalize_version_reads_the_dotted_version(reported: str, expected: str | None) -> None:
    assert prose.normalize_version(reported) == expected


_PINNED_PACKAGES = [
    package.strip()
    for package in (repo_root() / ".vale.ini")
    .read_text()
    .replace("\\\n", "")
    .partition("\nPackages = ")[2]
    .partition("\n")[0]
    .split(",")
]


@pytest.mark.parametrize("package", _PINNED_PACKAGES)
def test_vale_config_pins_each_package_to_a_digest(package: str) -> None:
    assert re.search(r"\.zip#sha256:[0-9a-f]{64}$", package)


@pytest.mark.parametrize("language", ["python", "rust"])
def test_vale_config_pins_the_grammar_of_the_pinned_vale_release(language: str) -> None:
    release = f"https://github.com/vale-cli/vale/releases/download/v{prose.PINNED_VERSION}"
    assert f"{release}/grammar-{language}.zip" in [
        package.partition("#")[0] for package in _PINNED_PACKAGES
    ]


def _shell_engine(script: str) -> prose.Engine:
    return prose.Engine(argv=["sh", "-c", script, "vale"], description="sh")


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ((), "sync\n"),
        (("Slop",), "sync\n"),
        (("Slop", "config/grammars"), "sync --if-needed\n"),
    ],
    ids=["nothing", "style_only", "style_and_grammars"],
)
def test_ensure_synced_syncs_unconditionally_without_the_grammars(
    tmp_path: Path, installed: tuple[str, ...], expected: str
) -> None:
    for directory in installed:
        (tmp_path / ".vale" / "styles" / directory).mkdir(parents=True)

    prose._ensure_synced(_shell_engine('echo "$@" > arguments'), tmp_path)

    assert (tmp_path / "arguments").read_text() == expected


def test_ensure_synced_exits_when_the_sync_fails(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        prose._ensure_synced(_shell_engine("exit 2"), tmp_path)

    assert str(raised.value) == "error: vale could not sync the packages .vale.ini pins"


@pytest.mark.parametrize("status", [0, 1, 2])
def test_test_rules_requires_coverage_and_returns_the_status_of_vale(
    tmp_path: Path, status: int
) -> None:
    engine = _shell_engine(f'echo "$@" > arguments; exit {status}')

    assert prose._test_rules(engine, tmp_path) == status
    assert (tmp_path / "arguments").read_text() == (
        "test --no-skip --coverage .vale/styles/Hdf5Pure\n"
    )


def test_style_rule_counts_leaves_out_the_case_files(tmp_path: Path) -> None:
    style = tmp_path / ".vale" / "styles" / "Hdf5Pure"
    style.mkdir(parents=True)
    (style / "Dash.yml").touch()
    (style / "Dash.test.yml").touch()

    assert prose._style_rule_counts(tmp_path, ["Hdf5Pure"]) == ["style Hdf5Pure: 1 rule file"]


@pytest.mark.parametrize(
    "lint",
    [
        lambda engine, root: prose._lint_whole_files(engine, root, ["README.md"]),
        lambda engine, root: prose._lint_comments(engine, root, "justfile"),
        lambda engine, root: prose._lint_commit(engine, root, prose.Commit("8250d2ea", "Root\n")),
    ],
    ids=["whole_files", "comments", "commit"],
)
def test_lint_runs_vale_with_no_skip(
    tmp_path: Path, lint: Callable[[prose.Engine, Path], list[prose.Alert]]
) -> None:
    (tmp_path / "justfile").write_text(_JUST_SOURCE)

    lint(_shell_engine('echo "$@" > arguments; echo "{}"'), tmp_path)

    assert "--no-skip" in (tmp_path / "arguments").read_text().split()


def test_summary_counts_what_the_run_covered_and_found() -> None:
    totals = prose.RunTotals(files=4, lines=217, commits=1, errors=5, warnings=0)
    assert totals.summary("origin/master") == (
        "vale: 4 files, 217 added lines, 1 commit checked: 5 errors, 0 warnings"
    )


def test_summary_says_nothing_to_check_when_the_range_is_empty() -> None:
    totals = prose.RunTotals(files=0, lines=0, commits=0, errors=0, warnings=0)
    assert totals.summary("HEAD") == (
        "vale: nothing to check since HEAD: "
        "no added lines in a linted file, and no commits in the range"
    )


def _commit_empty(root: Path, message: str) -> None:
    repository.git(root, ["commit", "--quiet", "--allow-empty", "-m", message])


def _repository_with_one_commit(root: Path) -> None:
    repository.git(root, ["init", "--quiet"])
    _commit_empty(root, "Root")


def test_script_files_reads_every_toml_file_and_only_the_workflow_yaml(tmp_path: Path) -> None:
    for rel in (
        "justfile",
        "Cargo.toml",
        "testing/test-util/Cargo.toml",
        "lychee.toml",
        "scripts/api.just",
        ".github/workflows/ci.yml",
        ".config/nextest.yml",
        "README.md",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# A comment.\n")
    repository.git(tmp_path, ["init", "--quiet"])

    assert prose.script_files(tmp_path) == [
        ".github/workflows/ci.yml",
        "Cargo.toml",
        "justfile",
        "lychee.toml",
        "scripts/api.just",
        "testing/test-util/Cargo.toml",
    ]


def test_merge_base_exits_with_one_line_when_the_base_ref_does_not_resolve(tmp_path: Path) -> None:
    _repository_with_one_commit(tmp_path)

    with pytest.raises(SystemExit) as raised:
        prose._merge_base_with_head(tmp_path, "origin/master")

    assert str(raised.value) == (
        "error: base ref origin/master does not resolve: fetch it, or pass another base"
    )


# Each Markdown file's added lines change under one of the config values the test below sets.
_BEFORE = {
    ".gitattributes": "hunks.md diff=lines\n",
    "algorithm.md": "a\nb\nb\n",
    "hunks.md": "1\n2\n3\n4\n5\n6\n7\n",
    "indent.md": "}\n  b\n",
    "one.md": "one\ntwo\nthree\nfour\n",
    "renamed.md": "a file\nmoved as it is\n",
    "two.md": "alpha\nbeta\ngamma\ndelta\n",
}

_REMOVED = ("one.md", "renamed.md", "two.md")

_AFTER = {
    "algorithm.md": "b\na\nx\n",
    "copied.md": _BEFORE["algorithm.md"],
    "hunks.md": "1\ntwo\n3\n4\n5\nsix\n7\n",
    "indent.md": "}\n}\n  b\n",
    "moved.md": _BEFORE["renamed.md"],
    "one_renamed.md": "one\ntwo\nthree\nfive\n",
    "two_renamed.md": "alpha\nbeta\ngamma\nepsilon\n",
    "é.md": "é\n",
}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("color.ui", "always"),
        ("core.attributesFile", ".git/global-attributes"),
        ("core.quotePath", "true"),
        ("diff.algorithm", "histogram"),
        ("diff.external", "true"),
        ("diff.indentHeuristic", "false"),
        ("diff.interHunkContext", "5"),
        ("diff.lines.textconv", "head -n 1"),
        ("diff.mnemonicPrefix", "true"),
        ("diff.noprefix", "true"),
        ("diff.renameLimit", "1"),
        ("diff.renames", "copies"),
        ("diff.renames", "false"),
    ],
)
def test_added_since_reads_the_same_lines_whatever_the_diff_config(
    tmp_path: Path, key: str, value: str
) -> None:
    repository.git(tmp_path, ["init", "--quiet"])
    repository.commit_files(tmp_path, _BEFORE, "Before")
    for path in _REMOVED:
        (tmp_path / path).unlink()
    repository.commit_files(tmp_path, _AFTER, "After")
    (tmp_path / ".git" / "global-attributes").write_text("*.md -diff\n")
    repository.git(tmp_path, ["config", key, value])

    # `git diff -U0 --diff-filter=AMR` reports these as added under `core.quotePath=false` alone.
    assert prose.added_since(tmp_path, "HEAD~1") == {
        "algorithm.md": {2, 3},
        "copied.md": {1, 2, 3},
        "hunks.md": {2, 6},
        "indent.md": {1},
        "one_renamed.md": {4},
        "two_renamed.md": {4},
        "é.md": {1},
    }


def test_commits_in_drops_a_fixup_subject_and_keeps_a_body_that_quotes_one(
    tmp_path: Path,
) -> None:
    _repository_with_one_commit(tmp_path)
    _commit_empty(tmp_path, "fixup! Root")
    _commit_empty(tmp_path, "Quote a fixup subject\n\nfixup! Root is what this body says.")
    _commit_empty(tmp_path, f"squash! Root\n\n{_BODY}")
    _commit_empty(tmp_path, f"amend! Root\n\n{_REPLACEMENT_MESSAGE}")

    commits = prose.commits_in(tmp_path, "HEAD")

    assert [commit.subject for commit in commits] == [
        "amend! Root",
        "squash! Root",
        "Quote a fixup subject",
        "Root",
    ]
    assert commits[0].message == f"amend! Root\n\n{_REPLACEMENT_MESSAGE}"
    assert commits[-1].message == "Root\n"


def test_commits_in_keeps_only_the_last_amend_of_a_subject(tmp_path: Path) -> None:
    _repository_with_one_commit(tmp_path)
    _commit_empty(tmp_path, "Grow a second atomic commit")
    _commit_empty(tmp_path, f"amend! Root\n\n{_SUPERSEDED_MESSAGE}")
    _commit_empty(tmp_path, f"amend! Grow a second atomic commit\n\n{_REPLACEMENT_MESSAGE}")
    _commit_empty(tmp_path, f"amend! Root\n\n{_REPLACEMENT_MESSAGE}")

    commits = prose.commits_in(tmp_path, "HEAD")

    assert [commit.message for commit in commits] == [
        f"amend! Root\n\n{_REPLACEMENT_MESSAGE}",
        f"amend! Grow a second atomic commit\n\n{_REPLACEMENT_MESSAGE}",
        "Grow a second atomic commit\n",
        "Root\n",
    ]


@pytest.mark.parametrize(
    ("subject", "expected"),
    [
        ("amend! Root", "Root"),
        ("amend! amend! Root", "Root"),
        ("amend! squash! Root", "Root"),
        ("squash! Root", None),
        ("amend!", None),
        ("Root", None),
    ],
)
def test_amend_target_names_the_commit_the_message_lands_on(
    subject: str, expected: str | None
) -> None:
    assert prose.Commit(hash="8250d2ea", message=f"{subject}\n\n{_BODY}").amend_target == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (f"amend! Root\n\n{_REPLACEMENT_MESSAGE}", _REPLACEMENT_MESSAGE),
        ("amend! Root\n", ""),
        (f"squash! Root\n\n{_BODY}", f"\n\n{_BODY}"),
        (f"A plain subject\n\n{_BODY}", f"A plain subject\n\n{_BODY}"),
    ],
)
def test_message_to_lint_returns_the_text_that_lands_on_the_branch(
    message: str, expected: str
) -> None:
    assert prose.Commit(hash="8250d2ea", message=message).message_to_lint() == expected


def test_lint_commit_reads_an_amend_replacement_and_names_the_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = prose.Commit(hash="8250d2ea", message=f"amend! Root\n\n{_REPLACEMENT_MESSAGE}")
    read_by_vale: list[str | None] = []

    def stub_vale(
        engine: prose.Engine, root: Path, args: Sequence[str], stdin: str | None = None
    ) -> str:
        read_by_vale.append(stdin)
        return _CONTRASTIVE_JSON

    monkeypatch.setattr(prose, "_run_vale", stub_vale)

    alerts = prose._lint_commit(_STUB_ENGINE, Path("."), commit)

    assert read_by_vale == [_REPLACEMENT_MESSAGE]
    assert [alert.annotation() for alert in alerts] == [
        "::error title=commit 8250d2ea::Hdf5Pure.Contrastive: "
        "Contrastive 'rather than': state the current behaviour without the alternative."
    ]


def test_lint_commit_runs_no_vale_on_an_amend_without_a_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_on_call(*args: object, **kwargs: object) -> str:
        raise AssertionError("vale ran on a commit with no body")

    monkeypatch.setattr(prose, "_run_vale", fail_on_call)

    commit = prose.Commit(hash="ad2e0f4", message="amend! Root\n")

    assert prose._lint_commit(_STUB_ENGINE, Path("."), commit) == []


def test_released_changelog_lines_are_exempt_from_the_added_set(tmp_path: Path) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n"
        "\n"
        "## [Unreleased]\n"
        "\n"
        "A new line.\n"
        "\n"
        "### Added\n"
        "\n"
        "- One.\n"
        "\n"
        "## [1.0.0] - 2026-01-01\n"
        "\n"
        "- Old; entry.\n"
        "\n"
        "[1.0.0]: https://example.com\n"
    )

    assert prose._changelog_released_lines(changelog) == {11, 12, 13, 14, 15}
