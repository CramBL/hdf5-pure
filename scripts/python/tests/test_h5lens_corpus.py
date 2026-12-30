from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from hdf5_pure_scripts import h5lens_corpus


def _write_config(tmp_path: Path, body: str) -> Path:
    config = tmp_path / "h5lens-corpus.toml"
    config.write_text(body, encoding="utf-8")
    return config


def _valid_corpus_block() -> str:
    return (
        "[corpus]\n"
        'repository = "https://github.com/HDFGroup/h5lens.git"\n'
        'commit = "bd0ef6a1fa77c72c530043492f606a298e838e8a"\n'
        'h5py_version = "3.13.0"\n'
        "timeout_seconds = 5\n"
        "virtual_memory_kib = 1048576\n"
    )


def _sample_manifest(
    *,
    status: str = "ok",
    error: str | None = None,
    groups: list[dict[str, Any]] | None = None,
    datasets: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "error": error,
        "groups": [{"path": "/", "attrs": ["title"]}] if groups is None else groups,
        "datasets": [
            {
                "path": "/d",
                "shape": [4],
                "attrs": ["unit"],
                "kind": "fixed_point",
                "capped": False,
                "raw_len": 16,
                "raw_fnv1a64": "0123456789abcdef",
                "strings": None,
            }
        ]
        if datasets is None
        else datasets,
    }


def _write_expected(
    work_dir: Path,
    yml_name: str,
    *,
    file_path: str,
    decision: str,
    profile: str = "untrusted-strict",
    family: str | None = None,
    families: list[str] | None = None,
    required_findings: list[str] | None = None,
) -> Path:
    expected_dir = work_dir / "h5policy" / "tests" / "expected"
    expected_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"file: {file_path}",
        f"profile: {profile}",
        f"expected_decision: {decision}",
    ]
    if required_findings is not None:
        lines.append("required_findings: [" + ", ".join(required_findings) + "]")
    if family is not None or families is not None:
        lines.append("h5cve:")
        if family is not None:
            lines.append(f"  family: {family}")
        if families is not None:
            lines.append("  families: [" + ", ".join(families) + "]")
    target = expected_dir / yml_name
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _write_evidence(work_dir: Path, body: str) -> Path:
    registry_dir = work_dir / "registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    target = registry_dir / "libhdf5-evidence.yml"
    target.write_text(body, encoding="utf-8")
    return target


def test_default_repository_config_parses_cleanly():
    config = h5lens_corpus.load_config(h5lens_corpus.DEFAULT_CONFIG)
    assert config.repository == "https://github.com/HDFGroup/h5lens.git"
    assert config.commit == "bd0ef6a1fa77c72c530043492f606a298e838e8a"
    assert config.h5py_version == "3.13.0"
    assert config.timeout_seconds == 5
    assert config.virtual_memory_kib == 1048576
    assert config.ignores == ()
    assert len(config.expected_errors) == 25


def test_load_config_accepts_optional_ignore_and_expected_error_entries(tmp_path: Path):
    config_path = _write_config(
        tmp_path,
        _valid_corpus_block()
        + "\n[[ignore]]\n"
        + 'path = "h5policy/tests/malformed/sample.h5"\n'
        + 'reason = "known overflow"\n'
        + 'issue = "#999"\n'
        + "\n[[expected_error]]\n"
        + 'path = "h5policy/tests/valid/sample.h5"\n'
        + 'reason = "unsupported feature"\n'
        + 'issue = "#1000"\n',
    )
    config = h5lens_corpus.load_config(config_path)
    assert config.ignores == (
        h5lens_corpus.IgnoreEntry(
            path="h5policy/tests/malformed/sample.h5",
            reason="known overflow",
            issue="#999",
        ),
    )
    assert config.expected_errors == (
        h5lens_corpus.ExpectedErrorEntry(
            path="h5policy/tests/valid/sample.h5",
            reason="unsupported feature",
            issue="#1000",
        ),
    )


@pytest.mark.parametrize(
    ("body", "pattern"),
    [
        ("extra = 1\n" + _valid_corpus_block(), "unknown top-level keys"),
        (_valid_corpus_block() + "extra = 1\n", r"unknown \[corpus\] keys"),
        (
            _valid_corpus_block().replace("bd0ef6a1fa77c72c530043492f606a298e838e8a", "abc"),
            "40-character",
        ),
        (
            _valid_corpus_block().replace("timeout_seconds = 5", "timeout_seconds = 0"),
            "positive integer",
        ),
        (
            _valid_corpus_block().replace(
                "virtual_memory_kib = 1048576", "virtual_memory_kib = true"
            ),
            "positive integer",
        ),
        (
            _valid_corpus_block() + '\n[[ignore]]\npath = "/abs.h5"\nreason = "bad"\n',
            "relative POSIX path",
        ),
        (
            _valid_corpus_block() + '\n[[ignore]]\npath = "../escape.h5"\nreason = "bad"\n',
            "invalid path segments",
        ),
        (
            _valid_corpus_block()
            + '\n[[ignore]]\npath = "a.h5"\nreason = "one"\n'
            + '[[ignore]]\npath = "a.h5"\nreason = "two"\n',
            "duplicate ignore path",
        ),
        (
            _valid_corpus_block() + '\n[[ignore]]\npath = "a.h5"\nreason = "one"\nunknown = "x"\n',
            "unknown keys",
        ),
        (
            _valid_corpus_block()
            + '\n[[expected_error]]\npath = "h5policy/tests/valid/x.h5"\nreason = "one"\n'
            + '[[expected_error]]\npath = "h5policy/tests/valid/x.h5"\nreason = "two"\n',
            "duplicate expected_error path",
        ),
        (
            _valid_corpus_block()
            + '\n[[ignore]]\npath = "h5policy/tests/valid/x.h5"\nreason = "one"\n'
            + '[[expected_error]]\npath = "h5policy/tests/valid/x.h5"\nreason = "two"\n',
            "cannot appear in both ignore and expected_error",
        ),
    ],
)
def test_load_config_rejects_invalid_toml(tmp_path: Path, body: str, pattern: str):
    config_path = _write_config(tmp_path, body)
    with pytest.raises(SystemExit, match=pattern):
        h5lens_corpus.load_config(config_path)


def test_ensure_outside_repo_rejects_paths_inside_root(tmp_path: Path):
    repo = tmp_path / "repo"
    inside = repo / "tmp" / "h5lens"
    outside = tmp_path / "h5lens"
    inside.mkdir(parents=True)
    outside.mkdir(parents=True)

    with pytest.raises(SystemExit, match="must be outside repository"):
        h5lens_corpus.ensure_outside_repo(inside, repo)
    with pytest.raises(SystemExit, match="must be outside repository"):
        h5lens_corpus.ensure_outside_repo(repo, repo)
    h5lens_corpus.ensure_outside_repo(outside, repo)


def test_sweep_rejects_stale_and_non_valid_expected_error_entries(tmp_path: Path):
    (tmp_path / "present.h5").write_bytes(b"data")
    corrupt_file = tmp_path / "h5policy" / "tests" / "malformed" / "bad.h5"
    corrupt_file.parent.mkdir(parents=True, exist_ok=True)
    corrupt_file.write_bytes(b"bad")
    _write_expected(
        tmp_path,
        "malformed-bad.yml",
        file_path="malformed/bad.h5",
        decision="reject_corrupt",
    )
    gap_file = tmp_path / "h5policy" / "tests" / "valid" / "gap.h5"
    gap_file.parent.mkdir(parents=True, exist_ok=True)
    gap_file.write_bytes(b"gap")
    _write_expected(
        tmp_path,
        "valid-gap.yml",
        file_path="valid/gap.h5",
        decision="unsupported_coverage_gap",
    )

    stale_ignore_config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        ignores=(h5lens_corpus.IgnoreEntry(path="missing.h5", reason="stale"),),
    )
    with pytest.raises(SystemExit, match="stale ignore entries"):
        h5lens_corpus.sweep_corpus(tmp_path, stale_ignore_config, tmp_path / "probe")

    stale_xfail_config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        expected_errors=(
            h5lens_corpus.ExpectedErrorEntry(
                path="h5policy/tests/valid/missing.h5",
                reason="stale",
            ),
        ),
    )
    with pytest.raises(SystemExit, match="stale expected_error entries"):
        h5lens_corpus.sweep_corpus(tmp_path, stale_xfail_config, tmp_path / "probe")

    for bad_path in ("h5policy/tests/malformed/bad.h5", "h5policy/tests/valid/gap.h5"):
        non_valid_config = h5lens_corpus.CorpusConfig(
            repository="https://example.invalid/h5lens.git",
            commit="0" * 40,
            h5py_version="3.13.0",
            timeout_seconds=5,
            virtual_memory_kib=1048576,
            expected_errors=(
                h5lens_corpus.ExpectedErrorEntry(
                    path=bad_path,
                    reason="misclassified",
                ),
            ),
        )
        with pytest.raises(SystemExit, match="must reference valid corpus files"):
            h5lens_corpus.sweep_corpus(tmp_path, non_valid_config, tmp_path / "probe")


@pytest.mark.parametrize(
    ("rel_path", "decisions", "expected_category"),
    [
        ("h5policy/tests/malformed/a.h5", ("reject_corrupt",), h5lens_corpus.CATEGORY_CORRUPT),
        (
            "h5policy/tests/malformed/b.h5",
            ("accept", "reject_corrupt"),
            h5lens_corpus.CATEGORY_CORRUPT,
        ),
        ("h5policy/tests/valid/a.h5", ("accept",), h5lens_corpus.CATEGORY_VALID),
        ("h5policy/tests/policy/a.h5", ("accept_with_warnings",), h5lens_corpus.CATEGORY_VALID),
        (
            "h5policy/tests/policy/b.h5",
            ("accept_with_warnings", "reject_policy"),
            h5lens_corpus.CATEGORY_VALID,
        ),
        (
            "h5policy/tests/resource/a.h5",
            ("accept", "reject_resource"),
            h5lens_corpus.CATEGORY_VALID,
        ),
        (
            "h5policy/tests/valid/dense.h5",
            ("accept", "reject_resource", "unsupported_coverage_gap"),
            h5lens_corpus.CATEGORY_OTHER,
        ),
        (
            "h5policy/tests/valid/gap.h5",
            ("unsupported_coverage_gap",),
            h5lens_corpus.CATEGORY_OTHER,
        ),
        ("h5policy/tests/policy/p.h5", ("reject_policy",), h5lens_corpus.CATEGORY_OTHER),
        ("h5policy/tests/resource/r.h5", ("reject_resource",), h5lens_corpus.CATEGORY_OTHER),
        ("examples/file.h5", (), h5lens_corpus.CATEGORY_VALID),
        ("unmapped/file.h5", (), h5lens_corpus.CATEGORY_OTHER),
    ],
)
def test_classify_corpus_file_handles_all_decision_combinations(
    rel_path: str,
    decisions: tuple[str, ...],
    expected_category: str,
):
    records = tuple(
        h5lens_corpus.ExpectedRecord(
            yml_name=f"case-{index}.yml",
            rel_path=rel_path,
            profile="untrusted-strict",
            expected_decision=decision,
        )
        for index, decision in enumerate(decisions)
    )
    assert h5lens_corpus.classify_corpus_file(rel_path, records) == expected_category


def test_load_expectations_and_libhdf5_evidence(tmp_path: Path):
    _write_expected(
        tmp_path,
        "valid-a.yml",
        file_path="valid/a.h5",
        decision="accept",
        family="datatypes",
        required_findings=[],
    )
    _write_expected(
        tmp_path,
        "integration-a.yml",
        file_path="valid/a.h5",
        decision="reject_resource",
        families=["btree_heap_index", "dense_index"],
        required_findings=["H5_RESOURCE_BTREE_DEPTH"],
    )
    _write_expected(
        tmp_path,
        "malformed-b.yml",
        file_path="malformed/b.h5",
        decision="reject_corrupt",
        family="chunk_index",
        required_findings=["H5_CORRUPT_CHUNK"],
    )
    _write_evidence(
        tmp_path,
        "libhdf5_version: 2.3.0\n"
        "records:\n"
        "  chunk_index:\n"
        "    verdict: partial\n"
        "    enforced_on:\n"
        "      - malformed-b.yml\n"
        "    diverges_on: []\n"
        "    crashes_on:\n"
        "      - malformed-b.yml\n",
    )

    expectations = h5lens_corpus.load_expectations(tmp_path)
    assert set(expectations) == {"h5policy/tests/valid/a.h5", "h5policy/tests/malformed/b.h5"}
    assert len(expectations["h5policy/tests/valid/a.h5"]) == 2
    assert h5lens_corpus.format_expectation_metadata(expectations["h5policy/tests/valid/a.h5"]) == (
        "[decisions=accept,reject_resource; family=btree_heap_index,datatypes,dense_index; "
        "findings=H5_RESOURCE_BTREE_DEPTH]"
    )

    evidence = h5lens_corpus.load_libhdf5_evidence(tmp_path, expectations)
    assert evidence.libhdf5_version == "2.3.0"
    assert evidence.enforced_paths == frozenset({"h5policy/tests/malformed/b.h5"})
    assert evidence.crashes_paths == frozenset({"h5policy/tests/malformed/b.h5"})
    assert evidence.by_yml["malformed-b.yml"] == (
        ("chunk_index", "enforced"),
        ("chunk_index", "crashes"),
    )

    broken_expected = tmp_path / "broken_expected"
    (broken_expected / "h5policy").mkdir(parents=True)
    with pytest.raises(SystemExit, match="missing h5lens expected directory"):
        h5lens_corpus.load_expectations(broken_expected)

    broken_registry = tmp_path / "broken_registry"
    (broken_registry / "registry").mkdir(parents=True)
    with pytest.raises(SystemExit, match="missing libhdf5 evidence registry"):
        h5lens_corpus.load_libhdf5_evidence(broken_registry, {})


def test_sweep_skips_ignored_files_unless_include_ignored_is_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / "a.h5").write_bytes(b"a")
    (tmp_path / "b.h5").write_bytes(b"b")
    (tmp_path / "c.h5").write_bytes(b"c")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "ignored_git.h5").write_bytes(b"git")

    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        ignores=(
            h5lens_corpus.IgnoreEntry(
                path="b.h5",
                reason="known timeout",
                issue="#42",
            ),
        ),
    )

    seen: list[str] = []

    def fake_runner(
        _probe: Path, file_path: Path, _timeout: int, _mem: int
    ) -> h5lens_corpus.ProbeResult:
        seen.append(file_path.name)
        if file_path.name == "a.h5":
            return h5lens_corpus.ProbeResult("ok", 0, "ok\ta.h5")
        if file_path.name == "b.h5":
            return h5lens_corpus.ProbeResult("err:open", 0, "err:open\tb.h5\tbad")
        return h5lens_corpus.ProbeResult("err:walk", 0, "err:walk\tc.h5\tbad")

    summary = h5lens_corpus.sweep_corpus(tmp_path, config, tmp_path / "probe", runner=fake_runner)
    assert seen == ["a.h5", "c.h5"]
    assert summary == h5lens_corpus.SweepSummary(
        total=3,
        checked=2,
        ignored=1,
        ok=1,
        err_open=0,
        err_walk=1,
        valid_ok=0,
        expected_error=0,
        diff_checked=0,
        diff_h5py_unsupported=0,
        corrupt_rejected=0,
        corrupt_accepted=0,
        libhdf5_enforced_rejected=0,
        libhdf5_enforced_accepted=0,
        failures=(),
    )
    assert capsys.readouterr().out == "ignored\tb.h5\tknown timeout (#42)\n"

    seen.clear()
    included = h5lens_corpus.sweep_corpus(
        tmp_path, config, tmp_path / "probe", include_ignored=True, runner=fake_runner
    )
    assert seen == ["a.h5", "b.h5", "c.h5"]
    assert included == h5lens_corpus.SweepSummary(
        total=3,
        checked=3,
        ignored=0,
        ok=1,
        err_open=1,
        err_walk=1,
        valid_ok=0,
        expected_error=0,
        diff_checked=0,
        diff_h5py_unsupported=0,
        corrupt_rejected=0,
        corrupt_accepted=0,
        libhdf5_enforced_rejected=0,
        libhdf5_enforced_accepted=0,
        failures=(),
    )


def test_sweep_enforces_yaml_classification_expected_errors_evidence_and_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    paths = [
        "examples/file.h5",
        "h5policy/tests/coverage/h5py_unsupported.h5",
        "h5policy/tests/policy/expected_err.h5",
        "h5policy/tests/valid/unexpected_pass.h5",
        "h5policy/tests/valid/unexpected_err.h5",
        "h5policy/tests/valid/diff_mismatch.h5",
        "h5policy/tests/valid/coverage_gap.h5",
        "h5policy/tests/malformed/enforced_rejected.h5",
        "h5policy/tests/malformed/enforced_accepted.h5",
        "h5policy/tests/malformed/diverges_accepted.h5",
    ]
    for rel in paths:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"h5")

    _write_expected(
        tmp_path,
        "coverage-h5py_unsupported.yml",
        file_path="coverage/h5py_unsupported.h5",
        decision="accept",
        family="datatypes",
    )
    _write_expected(
        tmp_path,
        "policy-expected_err.yml",
        file_path="policy/expected_err.h5",
        decision="accept_with_warnings",
        family="virtual_dataset",
        required_findings=["H5_POLICY_VDS"],
    )
    _write_expected(
        tmp_path,
        "valid-unexpected_pass.yml",
        file_path="valid/unexpected_pass.h5",
        decision="accept",
        family="datatypes",
    )
    _write_expected(
        tmp_path,
        "valid-unexpected_err.yml",
        file_path="valid/unexpected_err.h5",
        decision="accept",
        family="message_envelope",
        required_findings=["H5_CHECK_NOTE"],
    )
    _write_expected(
        tmp_path,
        "valid-diff_mismatch.yml",
        file_path="valid/diff_mismatch.h5",
        decision="accept",
        family="dataspace_dimension",
    )
    _write_expected(
        tmp_path,
        "valid-coverage_gap.yml",
        file_path="valid/coverage_gap.h5",
        decision="unsupported_coverage_gap",
    )
    _write_expected(
        tmp_path,
        "malformed-enforced_rejected.yml",
        file_path="malformed/enforced_rejected.h5",
        decision="reject_corrupt",
        family="chunk_index",
    )
    _write_expected(
        tmp_path,
        "malformed-enforced_accepted.yml",
        file_path="malformed/enforced_accepted.h5",
        decision="reject_corrupt",
        family="chunk_index",
    )
    _write_expected(
        tmp_path,
        "malformed-diverges_accepted.yml",
        file_path="malformed/diverges_accepted.h5",
        decision="reject_corrupt",
        family="chunk_index",
    )
    _write_evidence(
        tmp_path,
        "libhdf5_version: 2.3.0\n"
        "records:\n"
        "  chunk_index:\n"
        "    verdict: partial\n"
        "    enforced_on:\n"
        "      - malformed-enforced_rejected.yml\n"
        "      - malformed-enforced_accepted.yml\n"
        "    diverges_on:\n"
        "      - malformed-diverges_accepted.yml\n",
    )

    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        expected_errors=(
            h5lens_corpus.ExpectedErrorEntry(
                path="h5policy/tests/policy/expected_err.h5",
                reason="known unsupported layout",
            ),
            h5lens_corpus.ExpectedErrorEntry(
                path="h5policy/tests/valid/unexpected_pass.h5",
                reason="fixed feature",
            ),
        ),
    )

    def fake_runner(
        _probe: Path, file_path: Path, _timeout: int, _mem: int
    ) -> h5lens_corpus.ProbeResult:
        if file_path.name == "enforced_rejected.h5":
            return h5lens_corpus.ProbeResult("err:open", 0, "err:open\tenforced_rejected.h5\tbad")
        if file_path.name == "coverage_gap.h5":
            return h5lens_corpus.ProbeResult("err:open", 0, "err:open\tcoverage_gap.h5\tgap")
        return h5lens_corpus.ProbeResult("ok", 0, f"ok\t{file_path.name}")

    def fake_manifest_runner(
        _probe: Path, file_path: Path, _timeout: int, _mem: int
    ) -> h5lens_corpus.ProbeManifestResult:
        name = file_path.name
        if name == "expected_err.h5":
            return h5lens_corpus.ProbeManifestResult("err:walk", 0, "unsupported layout")
        if name == "unexpected_err.h5":
            return h5lens_corpus.ProbeManifestResult("err:open", 0, "corrupt header")
        return h5lens_corpus.ProbeManifestResult("ok", 0, "ok", _sample_manifest())

    inspected_batches: list[list[str]] = []

    def fake_h5py_inspector(
        _work_dir: Path, rel_paths: list[str], _h5py_version: str
    ) -> dict[str, dict[str, Any]]:
        inspected_batches.append(list(rel_paths))
        mismatched = _sample_manifest()
        mismatched["datasets"][0]["shape"] = [8]
        return {
            "examples/file.h5": _sample_manifest(),
            "h5policy/tests/coverage/h5py_unsupported.h5": {
                "status": "h5py_unsupported",
                "error": "KeyError: bad version",
            },
            "h5policy/tests/valid/diff_mismatch.h5": mismatched,
        }

    summary = h5lens_corpus.sweep_corpus(
        tmp_path,
        config,
        tmp_path / "probe",
        runner=fake_runner,
        manifest_runner=fake_manifest_runner,
        h5py_inspector=fake_h5py_inspector,
    )

    assert inspected_batches == [
        [
            "examples/file.h5",
            "h5policy/tests/coverage/h5py_unsupported.h5",
            "h5policy/tests/valid/diff_mismatch.h5",
        ]
    ]
    assert summary.total == 10
    assert summary.checked == 10
    assert summary.ignored == 0
    assert summary.ok == 6
    assert summary.err_open == 3
    assert summary.err_walk == 1
    assert summary.valid_ok == 3
    assert summary.expected_error == 1
    assert summary.diff_checked == 2
    assert summary.diff_h5py_unsupported == 1
    assert summary.corrupt_rejected == 1
    assert summary.corrupt_accepted == 2
    assert summary.libhdf5_enforced_rejected == 1
    assert summary.libhdf5_enforced_accepted == 1
    assert "diff:h5py-unsupported\th5policy/tests/coverage/h5py_unsupported.h5" in (
        capsys.readouterr().out
    )

    by_path = {failure.path: failure.detail for failure in summary.failures}
    assert set(by_path) == {
        "h5policy/tests/valid/unexpected_pass.h5",
        "h5policy/tests/valid/unexpected_err.h5",
        "h5policy/tests/valid/diff_mismatch.h5",
    }
    assert "unexpected pass" in by_path["h5policy/tests/valid/unexpected_pass.h5"]
    assert (
        "decisions=accept; family=datatypes" in by_path["h5policy/tests/valid/unexpected_pass.h5"]
    )
    assert "unexpected err:open" in by_path["h5policy/tests/valid/unexpected_err.h5"]
    assert (
        "decisions=accept; family=message_envelope; findings=H5_CHECK_NOTE"
        in by_path["h5policy/tests/valid/unexpected_err.h5"]
    )
    assert "shape differs" in by_path["h5policy/tests/valid/diff_mismatch.h5"]
    assert (
        "decisions=accept; family=dataspace_dimension"
        in by_path["h5policy/tests/valid/diff_mismatch.h5"]
    )


def test_compare_manifests_detects_structure_attribute_shape_and_data_mismatches():
    base = _sample_manifest()
    assert h5lens_corpus.compare_manifests(base, _sample_manifest()) == []

    bad_groups = _sample_manifest(
        groups=[{"path": "/", "attrs": ["title"]}, {"path": "/extra", "attrs": []}]
    )
    assert any(
        "group paths differ" in msg for msg in h5lens_corpus.compare_manifests(base, bad_groups)
    )

    bad_group_attrs = _sample_manifest(groups=[{"path": "/", "attrs": ["other"]}])
    assert any(
        "group '/' attrs differ" in msg
        for msg in h5lens_corpus.compare_manifests(base, bad_group_attrs)
    )

    bad_datasets = _sample_manifest(datasets=[])
    assert any(
        "dataset paths differ" in msg for msg in h5lens_corpus.compare_manifests(base, bad_datasets)
    )

    scalar_vs_null_probe = _sample_manifest(
        datasets=[
            {
                "path": "/d",
                "shape": [],
                "attrs": [],
                "kind": "fixed_point",
                "capped": False,
                "raw_len": 4,
                "raw_fnv1a64": "0123456789abcdef",
                "strings": None,
            }
        ]
    )
    scalar_vs_null_h5py = _sample_manifest(
        datasets=[
            {
                "path": "/d",
                "shape": None,
                "attrs": [],
                "raw_len": 0,
                "raw_fnv1a64": "cbf29ce484222325",
                "strings": None,
            }
        ]
    )
    assert any(
        "shape differs" in msg
        for msg in h5lens_corpus.compare_manifests(scalar_vs_null_probe, scalar_vs_null_h5py)
    )

    bad_ds_attrs = _sample_manifest()
    bad_ds_attrs["datasets"][0]["attrs"] = ["different"]
    assert any(
        "dataset '/d' attrs differ" in msg
        for msg in h5lens_corpus.compare_manifests(base, bad_ds_attrs)
    )

    bad_raw = _sample_manifest()
    bad_raw["datasets"][0]["raw_fnv1a64"] = "fedcba9876543210"
    assert any("raw bytes differ" in msg for msg in h5lens_corpus.compare_manifests(base, bad_raw))

    str_probe = _sample_manifest(
        datasets=[
            {
                "path": "/s",
                "shape": [2],
                "attrs": [],
                "kind": "vlen_string",
                "capped": False,
                "raw_len": None,
                "raw_fnv1a64": None,
                "strings": ["alpha", "beta"],
            }
        ]
    )
    str_h5py = _sample_manifest(
        datasets=[
            {
                "path": "/s",
                "shape": [2],
                "attrs": [],
                "raw_len": None,
                "raw_fnv1a64": None,
                "strings": ["alpha", "gamma"],
            }
        ]
    )
    assert any(
        "strings differ" in msg for msg in h5lens_corpus.compare_manifests(str_probe, str_h5py)
    )

    capped_probe = _sample_manifest(
        datasets=[
            {
                "path": "/d",
                "shape": [4],
                "attrs": ["unit"],
                "kind": "fixed_point",
                "capped": True,
                "raw_len": None,
                "raw_fnv1a64": None,
                "strings": None,
            }
        ]
    )
    assert h5lens_corpus.compare_manifests(capped_probe, _sample_manifest()) == []


def test_sweep_rejects_zero_checked_files(tmp_path: Path):
    (tmp_path / "only.h5").write_bytes(b"x")
    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        ignores=(h5lens_corpus.IgnoreEntry(path="only.h5", reason="skip"),),
    )
    with pytest.raises(SystemExit, match="checked 0 non-ignored"):
        h5lens_corpus.sweep_corpus(tmp_path, config, tmp_path / "probe")


def test_run_probe_reports_ok_failure_and_timeout(tmp_path: Path):
    target = tmp_path / "sample.h5"
    target.write_bytes(b"x")

    ok_script = tmp_path / "probe_ok.sh"
    ok_script.write_text(
        f"#!{sys.executable}\nimport sys\nprint('ok\\t' + sys.argv[1])\n",
        encoding="utf-8",
    )
    ok_script.chmod(0o755)
    ok_result = h5lens_corpus.run_probe(ok_script, target, 5, 1048576)
    assert ok_result.status == "ok"
    assert ok_result.returncode == 0

    fail_script = tmp_path / "probe_fail.sh"
    fail_script.write_text(
        f"#!{sys.executable}\nimport sys\nprint('panic!', file=sys.stderr)\nsys.exit(101)\n",
        encoding="utf-8",
    )
    fail_script.chmod(0o755)
    fail_result = h5lens_corpus.run_probe(fail_script, target, 5, 1048576)
    assert fail_result.status == "fail"
    assert fail_result.returncode == 101
    assert "panic!" in fail_result.detail

    bad_out_script = tmp_path / "probe_bad_out.sh"
    bad_out_script.write_text(
        f"#!{sys.executable}\nprint('line1\\nline2')\n",
        encoding="utf-8",
    )
    bad_out_script.chmod(0o755)
    bad_out_result = h5lens_corpus.run_probe(bad_out_script, target, 5, 1048576)
    assert bad_out_result.status == "fail"
    assert "expected 1 output line" in bad_out_result.detail

    slow_script = tmp_path / "probe_slow.sh"
    slow_script.write_text(
        f"#!{sys.executable}\nimport time\ntime.sleep(5)\n",
        encoding="utf-8",
    )
    slow_script.chmod(0o755)
    timeout_result = h5lens_corpus.run_probe(slow_script, target, 1, 1048576)
    assert timeout_result.status == "fail"
    assert timeout_result.returncode is None
    assert "timed out" in timeout_result.detail

    unicode_sep_script = tmp_path / "probe_unicode_sep.sh"
    unicode_sep_script.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "sys.stdout.buffer.write('ok\\tpath\\u2028rest\\n'.encode('utf-8'))\n",
        encoding="utf-8",
    )
    unicode_sep_script.chmod(0o755)
    unicode_result = h5lens_corpus.run_probe(unicode_sep_script, target, 5, 1048576)
    assert unicode_result.status == "ok"
    assert unicode_result.returncode == 0

    non_utf8_script = tmp_path / "probe_non_utf8.sh"
    non_utf8_script.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "sys.stderr.buffer.write(b'crash:\\xff\\xfe\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    non_utf8_script.chmod(0o755)
    non_utf8_result = h5lens_corpus.run_probe(non_utf8_script, target, 5, 1048576)
    assert non_utf8_result.status == "fail"
    assert non_utf8_result.returncode == 1
    assert "crash:" in non_utf8_result.detail


def test_run_probe_manifest_parses_json_and_rejects_malformed_output(tmp_path: Path):
    target = tmp_path / "sample.h5"
    target.write_bytes(b"x")

    manifest_payload = json.dumps(_sample_manifest())
    ok_script = tmp_path / "manifest_ok.sh"
    ok_script.write_text(
        f"#!{sys.executable}\nimport sys\nassert sys.argv[1] == '--manifest'\n"
        f"print({manifest_payload!r})\n",
        encoding="utf-8",
    )
    ok_script.chmod(0o755)
    ok_result = h5lens_corpus.run_probe_manifest(ok_script, target, 5, 1048576)
    assert ok_result.status == "ok"
    assert ok_result.returncode == 0
    assert ok_result.manifest == _sample_manifest()

    bad_json_script = tmp_path / "manifest_bad_json.sh"
    bad_json_script.write_text(
        f"#!{sys.executable}\nprint('not json')\n",
        encoding="utf-8",
    )
    bad_json_script.chmod(0o755)
    bad_json = h5lens_corpus.run_probe_manifest(bad_json_script, target, 5, 1048576)
    assert bad_json.status == "fail"
    assert "invalid manifest JSON" in bad_json.detail

    bad_shape_script = tmp_path / "manifest_bad_shape.sh"
    bad_shape_script.write_text(
        f'#!{sys.executable}\nprint(\'{{"status":"weird"}}\')\n',
        encoding="utf-8",
    )
    bad_shape_script.chmod(0o755)
    bad_shape = h5lens_corpus.run_probe_manifest(bad_shape_script, target, 5, 1048576)
    assert bad_shape.status == "fail"
    assert "malformed manifest object" in bad_shape.detail


def test_resolve_h5_path_searches_disk_work_dir_and_tests_dir(tmp_path: Path):
    work_dir = tmp_path / "h5lens"
    example = work_dir / "examples" / "file.h5"
    example.parent.mkdir(parents=True)
    example.write_bytes(b"ex")

    external = tmp_path / "written_by_pure.h5"
    external.write_bytes(b"ext")

    assert h5lens_corpus.resolve_h5_path(str(external), work_dir) == external.resolve()
    assert h5lens_corpus.resolve_h5_path("examples/file.h5", work_dir) == example.resolve()

    materialized = False

    def materialize() -> None:
        nonlocal materialized
        materialized = True
        valid = work_dir / "h5policy" / "tests" / "valid" / "basic.h5"
        valid.parent.mkdir(parents=True, exist_ok=True)
        valid.write_bytes(b"basic")

    resolved = h5lens_corpus.resolve_h5_path(
        "valid/basic.h5",
        work_dir,
        materialize_corpus=materialize,
    )
    assert materialized
    assert resolved == (work_dir / "h5policy" / "tests" / "valid" / "basic.h5").resolve()
    assert h5lens_corpus.resolve_h5_path("h5policy/tests/valid/basic.h5", work_dir) == resolved

    with pytest.raises(SystemExit, match="HDF5 file not found"):
        h5lens_corpus.resolve_h5_path("../written_by_pure.h5", work_dir)
    with pytest.raises(SystemExit, match="HDF5 file not found"):
        h5lens_corpus.resolve_h5_path(str(tmp_path / "missing.h5"), work_dir)


def test_compare_file_reports_match_mismatch_and_corpus_metadata(tmp_path: Path):
    work_dir = tmp_path / "h5lens"
    fixture = work_dir / "h5policy" / "tests" / "valid" / "sample.h5"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"h5")
    _write_expected(
        work_dir,
        "valid-sample.yml",
        file_path="valid/sample.h5",
        decision="accept",
        family="datatypes",
    )
    _write_evidence(
        work_dir,
        "libhdf5_version: 2.3.0\n"
        "records:\n"
        "  datatypes:\n"
        "    verdict: enforced\n"
        "    enforced_on:\n"
        "      - valid-sample.yml\n",
    )
    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
    )

    def ok_manifest(
        _probe: Path, _file_path: Path, _timeout: int, _mem: int
    ) -> h5lens_corpus.ProbeManifestResult:
        return h5lens_corpus.ProbeManifestResult("ok", 0, "ok", _sample_manifest())

    def matching_h5py(
        _parent: Path, rel_paths: list[str], _h5py_version: str
    ) -> dict[str, dict[str, Any]]:
        assert rel_paths == ["sample.h5"]
        return {"sample.h5": _sample_manifest()}

    code, report = h5lens_corpus.compare_file(
        fixture,
        work_dir,
        config,
        tmp_path / "probe",
        manifest_runner=ok_manifest,
        h5py_inspector=matching_h5py,
    )
    assert code == 0
    assert "corpus_path: h5policy/tests/valid/sample.h5" in report
    assert "category: valid" in report
    assert "decisions=accept; family=datatypes" in report
    assert "libhdf5_evidence (2.3.0): datatypes:enforced" in report
    assert "comparison: MATCH" in report

    def mismatching_h5py(
        _parent: Path, _rel_paths: list[str], _h5py_version: str
    ) -> dict[str, dict[str, Any]]:
        bad = _sample_manifest()
        bad["datasets"][0]["shape"] = [99]
        return {"sample.h5": bad}

    bad_code, bad_report = h5lens_corpus.compare_file(
        fixture,
        work_dir,
        config,
        tmp_path / "probe",
        manifest_runner=ok_manifest,
        h5py_inspector=mismatching_h5py,
    )
    assert bad_code == 1
    assert "comparison: MISMATCH" in bad_report
    assert "shape differs" in bad_report

    def err_manifest(
        _probe: Path, _file_path: Path, _timeout: int, _mem: int
    ) -> h5lens_corpus.ProbeManifestResult:
        return h5lens_corpus.ProbeManifestResult("err:open", 0, "bad header")

    err_code, err_report = h5lens_corpus.compare_file(
        fixture,
        work_dir,
        config,
        tmp_path / "probe",
        manifest_runner=err_manifest,
        h5py_inspector=matching_h5py,
    )
    assert err_code == 0
    assert "comparison: STATUS_DIFFERENCE" in err_report


def test_query_info_matches_expectations_evidence_and_cases(tmp_path: Path):
    work_dir = tmp_path / "h5lens"
    _write_expected(
        work_dir,
        "valid-attr_heap_ids.yml",
        file_path="valid/attr_heap_ids.h5",
        decision="accept",
        family="message_envelope",
        required_findings=["H5_NOTE_REF"],
    )
    _write_evidence(
        work_dir,
        "libhdf5_version: 2.3.0\n"
        "records:\n"
        "  message_envelope:\n"
        "    verdict: partial\n"
        "    enforced_on:\n"
        "      - valid-attr_heap_ids.yml\n",
    )
    cases_dir = work_dir / "registry" / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    (cases_dir / "attribute-heap-id-unvalidated.yml").write_text(
        "id: attribute-heap-id-unvalidated\n"
        "status: oracle-hardened\n"
        "record: message_envelope\n"
        "title: Global heap IDs in attr_heap_ids.h5 must be validated\n"
        "violated_invariant:\n"
        "  - message.attr_heap_id\n",
        encoding="utf-8",
    )
    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        expected_errors=(
            h5lens_corpus.ExpectedErrorEntry(
                path="h5policy/tests/valid/attr_heap_ids.h5",
                reason="region_ref unsupported",
            ),
        ),
    )

    by_path = h5lens_corpus.query_info("h5policy/tests/valid/attr_heap_ids.h5", work_dir, config)
    assert by_path is not None
    assert "valid-attr_heap_ids.yml" in by_path
    assert "message_envelope:enforced" in by_path
    assert "message_envelope: verdict=partial" in by_path
    assert "attribute-heap-id-unvalidated" in by_path
    assert "hdf5-pure expected_error: region_ref unsupported" in by_path

    by_keyword = h5lens_corpus.query_info("H5_NOTE_REF", work_dir, config)
    assert by_keyword is not None
    assert "valid-attr_heap_ids.yml" in by_keyword

    assert h5lens_corpus.query_info("nonexistent_token_xyz", work_dir, config) is None


def test_tool_argument_helpers(tmp_path: Path):
    assert h5lens_corpus._split_explain_args(["-b", "-c", "root", "-c", "ls", "0x30"]) == (
        ["-b", "-c", "root", "-c", "ls"],
        ["0x30"],
    )
    assert h5lens_corpus._extract_hdf5_version(
        ["--exercise", "generic", "--hdf5-version", "1.14"]
    ) == ("1.14", ["--exercise", "generic"])
    assert h5lens_corpus._extract_hdf5_version(["--hdf5-version=2.3.1", "--json"]) == (
        "2.3.1",
        ["--json"],
    )

    work_dir = tmp_path / "h5lens"
    seed = work_dir / "h5policy" / "tests" / "valid" / "seed.h5"
    seed.parent.mkdir(parents=True)
    seed.write_bytes(b"seed")

    diff_args = h5lens_corpus._rewrite_diff_args(
        ["--json", "valid/seed.h5", "--dir", "valid"],
        work_dir,
        materialize_corpus=lambda: None,
    )
    assert diff_args == [
        "--json",
        str(seed.resolve()),
        "--dir",
        str(seed.parent.resolve()),
    ]

    mutate_args = h5lens_corpus._rewrite_mutate_args(
        ["list", "--seed", "valid/seed.h5"],
        work_dir,
        materialize_corpus=lambda: None,
    )
    assert mutate_args == ["list", "--seed", str(seed.resolve())]


@pytest.mark.parametrize(
    ("argv", "needs_poke"),
    [
        (["list"], False),
        (["apply", "--seed", "valid/seed.h5", "--recipe", "r", "--out", "/tmp/out.h5"], False),
        (["family", "--seed", "valid/seed.h5", "--out-dir", "/tmp/out"], False),
        (["family", "--seed", "valid/seed.h5", "--out-dir", "/tmp/out", "--verify"], True),
    ],
)
def test_cmd_mutate_requires_poke_only_with_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    needs_poke: bool,
):
    work_dir = tmp_path / "h5lens"
    seed = work_dir / "h5policy" / "tests" / "valid" / "seed.h5"
    seed.parent.mkdir(parents=True)
    seed.write_bytes(b"seed")
    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
    )

    poke_checked = False
    ran_args: list[str] | None = None

    def fake_require_poke() -> None:
        nonlocal poke_checked
        poke_checked = True
        if needs_poke:
            raise SystemExit("GNU poke is required for this h5lens tool")

    def fake_run_tool(_script: Path, _h5py_version: str, args: list[str]) -> int:
        nonlocal ran_args
        ran_args = args
        return 0

    monkeypatch.setattr(h5lens_corpus, "_prepare_work_dir", lambda: (work_dir, config))
    monkeypatch.setattr(h5lens_corpus, "_require_poke", fake_require_poke)
    monkeypatch.setattr(h5lens_corpus, "_run_h5lens_python_tool", fake_run_tool)

    if needs_poke:
        with pytest.raises(SystemExit, match="GNU poke is required"):
            h5lens_corpus._cmd_mutate(argv)
        assert poke_checked
        assert ran_args is None
    else:
        with pytest.raises(SystemExit) as exc_info:
            h5lens_corpus._cmd_mutate(argv)
        assert exc_info.value.code == 0
        assert not poke_checked
        assert ran_args is not None
