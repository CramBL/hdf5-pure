"""Workflow invariants, feature-test coverage, and selector propagation."""

import json
import os
import subprocess
from collections import Counter

import pytest
import yaml

from hdf5_pure_scripts import repo_root

WORKFLOWS = repo_root() / ".github" / "workflows"


def load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


FEATURE_CONFIGURATIONS = (
    "default,fast-deflate",
    "default,mat",
    "default,ndarray",
    "default,num-complex",
    "default,provenance",
    "default,serde",
    "default,zfp",
)


def cargo_commands(script: str, **environment: str) -> list[list[str]]:
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail\ncargo() { printf "%s\\n" "$*"; }\nexport -f cargo\n' + script,
        ],
        cwd=repo_root(),
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return [line.split() for line in result.stdout.splitlines()]


@pytest.mark.parametrize("shard_count", [1, 3, 10], ids=["single", "current", "empty_shards"])
def test_feature_shards_cover_each_configuration_once(shard_count):
    step = next(
        step
        for step in load("ci.yml")["jobs"]["feature-tests"]["steps"]
        if "SHARD_INDEX" in step.get("env", {})
    )
    assignments = []
    for shard in range(shard_count):
        commands = cargo_commands(step["run"], SHARD_INDEX=str(shard), SHARD_COUNT=str(shard_count))
        features = [command[4] for command in commands[::3]]
        expected = []
        for configuration in features:
            prefix = ["hack", "-p", "hdf5-pure", "--features", configuration]
            expected.extend(
                [
                    [
                        *prefix,
                        "nextest",
                        "run",
                        "--locked",
                        "--no-default-features",
                        "--cargo-profile",
                        "ci-test-optimized",
                    ],
                    [
                        *prefix,
                        "nextest",
                        "run",
                        "--locked",
                        "--no-default-features",
                        "--cargo-profile",
                        "ci-test-optimized",
                        "--profile",
                        "extended",
                    ],
                    [
                        *prefix,
                        "test",
                        "--locked",
                        "--doc",
                        "--no-default-features",
                        "--profile",
                        "ci-test-optimized",
                    ],
                ]
            )
        assert commands == expected
        assignments.append(features)
    assert Counter(feature for shard in assignments for feature in shard) == Counter(
        FEATURE_CONFIGURATIONS
    )
    assert max(map(len, assignments)) - min(map(len, assignments)) <= 1


@pytest.mark.parametrize(
    "recipe, command",
    [
        ("test-each-feature", ["nextest", "run", "--locked"]),
        ("doctest-each-feature", ["test", "--locked", "--doc"]),
    ],
    ids=["tests", "doctests"],
)
def test_local_feature_recipes_cover_the_same_configurations(recipe, command):
    assert cargo_commands(f"just {recipe} unit7_selector") == [
        [
            "hack",
            "-p",
            "hdf5-pure",
            "--features",
            features,
            *command,
            "--no-default-features",
            "unit7_selector",
        ]
        for features in FEATURE_CONFIGURATIONS
    ]


@pytest.mark.parametrize("workflow_path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_local_actions_listed_in_changes_filter(workflow_path):
    workflow = yaml.safe_load(workflow_path.read_text())
    jobs = workflow.get("jobs", {})
    changes = jobs.get("changes")
    if not changes:
        return
    filters = yaml.safe_load(changes["steps"][0]["with"]["filters"])["run"]
    prefix = "$/.github/actions/"
    for job in jobs.values():
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            if uses.startswith(prefix):
                action_name = uses.removeprefix(prefix).split("/")[0]
                assert f".github/actions/{action_name}/**" in filters


MUTANTS_DIFF_PACKAGES = (
    "-p hdf5-pure-core -p hdf5-pure-data -p hdf5-pure-engine "
    "-p hdf5-pure-filter -p hdf5-pure-format -p hdf5-pure-io "
    "-p hdf5-pure-metadata -p hdf5-pure-space"
).split()
MUTANTS_DIFF_FILES = (
    "-f crates/hdf5-pure-core/src/**/*.rs "
    "-f crates/hdf5-pure-data/src/**/*.rs "
    "-f crates/hdf5-pure-filter/src/**/*.rs "
    "-f crates/hdf5-pure-format/src/**/*.rs "
    "-f crates/hdf5-pure-io/src/**/*.rs "
    "-f crates/hdf5-pure-metadata/src/**/*.rs "
    "-f crates/hdf5-pure-space/src/**/*.rs "
    "-f crates/hdf5-pure-engine/src/edit.rs "
    "-f crates/hdf5-pure-engine/src/edit/**/*.rs"
).split()
MUTANTS_DIFF_DEFAULTS = [*MUTANTS_DIFF_PACKAGES, "--all-features", *MUTANTS_DIFF_FILES]
MUTANTS_DIFF_PACKAGES_AND_FILES = [*MUTANTS_DIFF_PACKAGES, *MUTANTS_DIFF_FILES]
MUTANTS_DIFF_PACKAGES_AND_ALL_FEATURES = [*MUTANTS_DIFF_PACKAGES, "--all-features"]


def run_mutants_diff(
    tmp_path, args: str, diff_text: str = "diff --git a/src/lib.rs b/src/lib.rs\n"
):
    log = tmp_path / "calls.txt"
    script = (
        "set -euo pipefail\n"
        'git() { printf "git %s\\n" "$*" >> "$CALL_LOG"; printf "%s" "$TEST_DIFF"; }\n'
        'cargo() { local out=(); while (($#)); do if [[ "$1" == "--in-diff" ]]; then '
        'test -f "$2"; out+=(--in-diff "<DIFF>"); shift 2; else out+=("$1"); shift; fi; done; '
        'printf "cargo %s\\n" "${out[*]}" >> "$CALL_LOG"; }\n'
        "export -f git cargo\n"
        f"just soundness::mutants-diff {args}\n"
    )
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=repo_root(),
        env={**os.environ, "CALL_LOG": str(log), "TEST_DIFF": diff_text},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout, [line.split() for line in log.read_text().splitlines()]


@pytest.mark.parametrize(
    "base, flags, expected_prefix",
    [
        pytest.param(None, "", MUTANTS_DIFF_DEFAULTS, id="defaults"),
        pytest.param(None, "--list", MUTANTS_DIFF_DEFAULTS, id="flag_first"),
        pytest.param("origin/custom", "--list", MUTANTS_DIFF_DEFAULTS, id="explicit_base"),
        pytest.param(None, "-p hdf5-pure-space --list", [], id="short_package"),
        pytest.param(
            "origin/custom", "--package=hdf5-pure-space", [], id="explicit_base_long_package"
        ),
        pytest.param(None, "--workspace --list", [], id="workspace"),
        pytest.param(None, "--features std --list", MUTANTS_DIFF_PACKAGES_AND_FILES, id="features"),
        pytest.param(
            "origin/custom",
            "--no-default-features",
            MUTANTS_DIFF_PACKAGES_AND_FILES,
            id="no_default_features",
        ),
        pytest.param(
            None, "--all-features --list", MUTANTS_DIFF_PACKAGES_AND_FILES, id="all_features"
        ),
        pytest.param(
            None,
            "-f crates/hdf5-pure-space/src/extent.rs --list",
            MUTANTS_DIFF_PACKAGES_AND_ALL_FEATURES,
            id="short_file",
        ),
        pytest.param(
            "origin/custom",
            "--file=crates/hdf5-pure-space/src/extent.rs --list",
            MUTANTS_DIFF_PACKAGES_AND_ALL_FEATURES,
            id="explicit_base_long_file",
        ),
        pytest.param(
            None,
            "--features std -f crates/hdf5-pure-space/src/extent.rs --list",
            MUTANTS_DIFF_PACKAGES,
            id="features_and_file",
        ),
    ],
)
def test_mutants_diff_selects_base_packages_features_and_files(
    tmp_path, base, flags, expected_prefix
):
    args = f"{base} {flags}".strip() if base else flags
    stdout, calls = run_mutants_diff(tmp_path, args)
    assert stdout == ""
    assert calls == [
        ["git", "diff", f"{base or 'origin/master'}...HEAD"],
        ["cargo", "mutants", *expected_prefix, "--in-diff", "<DIFF>", *flags.split()],
    ]


def test_mutants_diff_skips_empty_diff_without_stdout(tmp_path):
    stdout, calls = run_mutants_diff(tmp_path, "--list", diff_text="")
    assert stdout == ""
    assert calls == [["git", "diff", "origin/master...HEAD"]]


@pytest.mark.parametrize(
    "changed_paths, expected_run",
    [
        pytest.param(["crates/hdf5-pure-core/src/address.rs"], "true", id="invariant_crate"),
        pytest.param(["crates/hdf5-pure-engine/src/edit.rs"], "true", id="edit_root"),
        pytest.param(["crates/hdf5-pure-engine/src/edit/commit/publish.rs"], "true", id="edit_mod"),
        pytest.param(["src/lib.rs"], "false", id="facade"),
        pytest.param(["crates/hdf5-pure-fs/src/lib.rs"], "false", id="fs_crate"),
        pytest.param(["crates/hdf5-pure-mat/src/lib.rs"], "false", id="mat_crate"),
        pytest.param(["crates/hdf5-pure-engine/src/reader/mod.rs"], "false", id="engine_reader"),
        pytest.param(["crates/hdf5-pure-engine/src/edit/tests/mod.rs"], "false", id="edit_tests"),
        pytest.param(["crates/hdf5-pure-format/src/fixture.rs"], "false", id="excluded_fixture"),
        pytest.param(
            ["crates/hdf5-pure-metadata/src/filter_test_data.rs"], "false", id="excluded_test_data"
        ),
    ],
)
def test_mutants_diff_scope_filters_paths(tmp_path, changed_paths, expected_run):
    step = next(
        step
        for step in load("mutants.yml")["jobs"]["diff-plan"]["steps"]
        if step.get("id") == "scope"
    )
    output = tmp_path / "github_output"
    output.write_text("")
    git_stub = 'git() { printf "%s" "$DIFF_PATHS"; }\nexport -f git\n'
    subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + git_stub + step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "BASE": "master",
            "DIFF_PATHS": "\n".join(changed_paths) + "\n",
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
        timeout=30,
    )
    assert output.read_text().strip() == f"run={expected_run}"


@pytest.mark.parametrize(
    "scope_run, mutant_count, expected_run, expected_shards",
    [
        pytest.param("false", 0, "false", [], id="scope_skipped"),
        pytest.param("true", 0, "false", [], id="zero_mutants"),
        pytest.param("true", 1, "true", [0], id="one_mutant"),
        pytest.param("true", 30, "true", [0], id="single_shard_max"),
        pytest.param("true", 31, "true", [0, 1], id="two_shards"),
        pytest.param("true", 120, "true", list(range(4)), id="max_shards"),
        pytest.param("true", 300, "true", list(range(4)), id="capped"),
    ],
)
def test_mutants_diff_plan_sizes_shards(
    tmp_path, scope_run, mutant_count, expected_run, expected_shards
):
    step = next(
        step
        for step in load("mutants.yml")["jobs"]["diff-plan"]["steps"]
        if step.get("id") == "plan"
    )
    output = tmp_path / "github_output"
    output.write_text("")
    just_stub = (
        'just() { test "$*" = "soundness::mutants-diff origin/master --list --colors never"; '
        'test "$SCOPE_RUN" = "true"; '
        "for ((i = 1; i <= MUTANT_COUNT; i++)); do "
        'printf "src/lib.rs:%d:1: replace a with b\\n" "$i"; done; }\n'
        "export -f just\n"
    )
    subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + just_stub + step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "BASE": "master",
            "SCOPE_RUN": scope_run,
            "MUTANT_COUNT": str(mutant_count),
            "TARGET_MUTANTS_PER_SHARD": step["env"]["TARGET_MUTANTS_PER_SHARD"],
            "MAX_SHARDS": step["env"]["MAX_SHARDS"],
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
        timeout=30,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert outputs == {
        "run": expected_run,
        "mutant_count": str(mutant_count),
        "shard_count": str(len(expected_shards)),
        "shards": json.dumps(expected_shards, separators=(",", ":")),
    }


@pytest.mark.parametrize(
    "exit_status, expected_failed",
    [
        pytest.param(0, None, id="caught"),
        pytest.param(2, None, id="missed"),
        pytest.param(3, None, id="timeout"),
        pytest.param(1, "diff shard 0/2 exited with status 1\n", id="unexpected_error"),
    ],
)
def test_mutants_diff_shard_exits_and_records_unexpected_failures(
    tmp_path, exit_status, expected_failed
):
    step = next(
        step
        for step in load("mutants.yml")["jobs"]["diff-shard"]["steps"]
        if step["name"] == "Run diff mutation shard"
    )
    just_stub = f"just() {{ return {exit_status}; }}\nexport -f just\n"
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + just_stub + step["run"]],
        cwd=tmp_path,
        env={**os.environ, "BASE": "master", "SHARD": "0", "SHARD_COUNT": "2"},
        check=False,
        timeout=30,
    )
    assert result.returncode == exit_status
    failed = tmp_path / "mutants.out" / "failed.txt"
    if expected_failed is None:
        assert not failed.exists()
    else:
        assert failed.read_text() == expected_failed


@pytest.mark.parametrize(
    "shard_result, missed, timeout, expected_failed",
    [
        pytest.param("success", "", "", "", id="success"),
        pytest.param("failure", "src/lib.rs:1:1: m\n", "", "", id="missed_only"),
        pytest.param("failure", "", "src/lib.rs:1:1: t\n", "", id="timeout_only"),
        pytest.param(
            "failure",
            "",
            "",
            "diff-shard job finished with result failure\n",
            id="failure_without_outcomes",
        ),
    ],
)
def test_mutants_diff_merge_records_shard_job_failure_only_without_outcomes(
    tmp_path, shard_result, missed, timeout, expected_failed
):
    step = next(
        step
        for step in load("mutants.yml")["jobs"]["diff"]["steps"]
        if step["name"] == "Merge shard outcomes and write summary"
    )
    shard_dir = tmp_path / "artifacts" / "mutants-diff-0"
    shard_dir.mkdir(parents=True)
    (shard_dir / "caught.txt").write_text("")
    (shard_dir / "missed.txt").write_text(missed)
    (shard_dir / "timeout.txt").write_text(timeout)
    summary = tmp_path / "summary.md"
    summary.write_text("")
    subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "SHARD_COUNT": "1",
            "DIFF_SHARD_RESULT": shard_result,
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        check=True,
        timeout=30,
    )
    assert (tmp_path / "mutants-diff" / "failed.txt").read_text() == expected_failed
