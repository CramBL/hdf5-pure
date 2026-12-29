from __future__ import annotations

import sys
from pathlib import Path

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


def test_default_repository_config_parses_cleanly():
    config = h5lens_corpus.load_config(h5lens_corpus.DEFAULT_CONFIG)
    assert config.repository == "https://github.com/HDFGroup/h5lens.git"
    assert config.commit == "bd0ef6a1fa77c72c530043492f606a298e838e8a"
    assert config.h5py_version == "3.13.0"
    assert config.timeout_seconds == 5
    assert config.virtual_memory_kib == 1048576


def test_load_config_accepts_optional_ignore_entries(tmp_path: Path):
    config_path = _write_config(
        tmp_path,
        _valid_corpus_block()
        + "\n[[ignore]]\n"
        + 'path = "h5policy/tests/malformed/sample.h5"\n'
        + 'reason = "known overflow"\n'
        + 'issue = "#999"\n',
    )
    config = h5lens_corpus.load_config(config_path)
    assert config.ignores == (
        h5lens_corpus.IgnoreEntry(
            path="h5policy/tests/malformed/sample.h5",
            reason="known overflow",
            issue="#999",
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


def test_sweep_rejects_stale_ignore_entry(tmp_path: Path):
    (tmp_path / "present.h5").write_bytes(b"data")
    config = h5lens_corpus.CorpusConfig(
        repository="https://example.invalid/h5lens.git",
        commit="0" * 40,
        h5py_version="3.13.0",
        timeout_seconds=5,
        virtual_memory_kib=1048576,
        ignores=(h5lens_corpus.IgnoreEntry(path="missing.h5", reason="stale"),),
    )
    with pytest.raises(SystemExit, match="stale ignore entries"):
        h5lens_corpus.sweep_corpus(tmp_path, config, tmp_path / "probe")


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
        failures=(),
    )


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
