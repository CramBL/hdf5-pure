from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from hdf5_pure_scripts import build_hdf5, repo_root

try:
    import resource
except ImportError:
    resource = None

DEFAULT_CONFIG = repo_root() / "scripts" / "h5lens-corpus.toml"
DEFAULT_WORK_DIR = Path("/tmp/h5lens")
HEX_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
CORPUS_KEYS = frozenset(
    {
        "repository",
        "commit",
        "h5py_version",
        "timeout_seconds",
        "virtual_memory_kib",
    }
)
IGNORE_KEYS = frozenset({"path", "reason", "issue"})
TOP_LEVEL_KEYS = frozenset({"corpus", "ignore"})


@dataclass(frozen=True)
class IgnoreEntry:
    path: str
    reason: str
    issue: str | None = None


@dataclass(frozen=True)
class CorpusConfig:
    repository: str
    commit: str
    h5py_version: str
    timeout_seconds: int
    virtual_memory_kib: int
    ignores: tuple[IgnoreEntry, ...]


@dataclass(frozen=True)
class ProbeResult:
    status: str
    returncode: int | None
    detail: str


@dataclass(frozen=True)
class SweepFailure:
    path: str
    returncode: int | None
    detail: str


@dataclass(frozen=True)
class SweepSummary:
    total: int
    checked: int
    ignored: int
    ok: int
    err_open: int
    err_walk: int
    failures: tuple[SweepFailure, ...]


def load_config(config_path: Path) -> CorpusConfig:
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    unknown_top = sorted(set(raw) - TOP_LEVEL_KEYS)
    if unknown_top:
        sys.exit(f"{config_path}: unknown top-level keys: {', '.join(unknown_top)}")

    corpus = raw.get("corpus")
    if not isinstance(corpus, dict):
        sys.exit(f"{config_path}: missing [corpus] table")
    unknown_corpus = sorted(set(corpus) - CORPUS_KEYS)
    if unknown_corpus:
        sys.exit(f"{config_path}: unknown [corpus] keys: {', '.join(unknown_corpus)}")

    repository = _require_non_empty_str(corpus, "repository", config_path)
    commit = _require_non_empty_str(corpus, "commit", config_path)
    if not HEX_COMMIT_RE.fullmatch(commit):
        sys.exit(f"{config_path}: corpus.commit must be a 40-character lowercase hex SHA")
    h5py_version = _require_non_empty_str(corpus, "h5py_version", config_path)
    timeout_seconds = _require_positive_int(corpus, "timeout_seconds", config_path)
    virtual_memory_kib = _require_positive_int(corpus, "virtual_memory_kib", config_path)

    raw_ignores = raw.get("ignore", [])
    if not isinstance(raw_ignores, list):
        sys.exit(f"{config_path}: ignore must be an array of tables")
    ignores: list[IgnoreEntry] = []
    seen_paths: set[str] = set()
    for index, entry in enumerate(raw_ignores):
        if not isinstance(entry, dict):
            sys.exit(f"{config_path}: ignore[{index}] must be a table")
        unknown_ignore = sorted(set(entry) - IGNORE_KEYS)
        if unknown_ignore:
            sys.exit(
                f"{config_path}: ignore[{index}] has unknown keys: {', '.join(unknown_ignore)}"
            )
        rel_path = _require_relative_posix_path(entry, "path", config_path, index)
        if rel_path in seen_paths:
            sys.exit(f"{config_path}: duplicate ignore path {rel_path!r}")
        seen_paths.add(rel_path)
        reason = _require_non_empty_str(entry, "reason", config_path)
        issue = entry.get("issue")
        if issue is not None and (not isinstance(issue, str) or not issue.strip()):
            sys.exit(f"{config_path}: ignore[{index}].issue must be a non-empty string")
        ignores.append(IgnoreEntry(path=rel_path, reason=reason, issue=issue))

    return CorpusConfig(
        repository=repository,
        commit=commit,
        h5py_version=h5py_version,
        timeout_seconds=timeout_seconds,
        virtual_memory_kib=virtual_memory_kib,
        ignores=tuple(ignores),
    )


def _require_non_empty_str(table: dict[str, object], key: str, config_path: Path) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        sys.exit(f"{config_path}: {key} must be a non-empty string")
    return value


def _require_positive_int(table: dict[str, object], key: str, config_path: Path) -> int:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        sys.exit(f"{config_path}: {key} must be a positive integer")
    return value


def _require_relative_posix_path(
    table: dict[str, object], key: str, config_path: Path, index: int
) -> str:
    raw_path = _require_non_empty_str(table, key, config_path)
    if raw_path.startswith("/") or "\\" in raw_path:
        sys.exit(f"{config_path}: ignore[{index}].{key} must be a relative POSIX path")
    posix = PurePosixPath(raw_path)
    if any(part in ("", ".", "..") for part in posix.parts):
        sys.exit(f"{config_path}: ignore[{index}].{key} contains invalid path segments")
    return posix.as_posix()


def ensure_outside_repo(work_dir: Path, root: Path) -> None:
    resolved_work = work_dir.resolve()
    resolved_root = root.resolve()
    if resolved_work == resolved_root or resolved_root in resolved_work.parents:
        sys.exit(f"work directory {resolved_work} must be outside repository {resolved_root}")


def latest_hdf5_version() -> str:
    entries = list(build_hdf5.series().values())
    if not entries:
        sys.exit("scripts/hdf5-releases.toml defines no HDF5 releases")
    return entries[-1]["version"]


def checkout_corpus(work_dir: Path, repository: str, commit: str) -> None:
    git_dir = work_dir / ".git"
    if git_dir.exists():
        head = subprocess.run(
            ["git", "-C", str(work_dir), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head.returncode == 0 and head.stdout.strip() == commit:
            _run_git(work_dir, ["checkout", "--detach", "--force", commit])
            _run_git(work_dir, ["clean", "-fdx"])
            return
        shutil.rmtree(work_dir)

    work_dir.mkdir(parents=True, exist_ok=True)
    _run_git(work_dir, ["init", "-q"])
    _run_git(work_dir, ["remote", "add", "origin", repository])
    _run_git(work_dir, ["fetch", "--depth", "1", "origin", commit])
    _run_git(work_dir, ["checkout", "--detach", "--force", "FETCH_HEAD"])
    actual = subprocess.run(
        ["git", "-C", str(work_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if actual != commit:
        sys.exit(f"checked out {actual}, expected {commit}")


def _run_git(work_dir: Path, args: list[str]) -> None:
    subprocess.run(["git", "-C", str(work_dir), *args], check=True)


def generate_corpus(work_dir: Path, h5py_version: str, hdf5_prefix: Path) -> None:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env["HDF5_DIR"] = str(hdf5_prefix)
    bin_dir = str(hdf5_prefix / "bin")
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if platform.system() == "Linux":
        lib_dir = str(hdf5_prefix / "lib")
        existing = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else lib_dir

    generator = work_dir / "h5policy" / "tools" / "h5policy-gencorpus"
    target = work_dir / "h5policy" / "tests"
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            "3.13",
            "--with",
            f"h5py=={h5py_version}",
            "--with",
            "numpy",
            "python3",
            str(generator),
            str(target),
        ],
        env=env,
        check=True,
    )


def resolve_probe_binary(probe_bin: Path | None, root: Path) -> Path:
    if probe_bin is not None:
        if not probe_bin.is_file():
            sys.exit(f"corpus_probe binary not found: {probe_bin}")
        return probe_bin

    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--example", "corpus_probe"],
        cwd=root,
        check=True,
    )
    metadata = subprocess.run(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    target_dir = Path(json.loads(metadata.stdout)["target_directory"])
    suffix = ".exe" if platform.system() == "Windows" else ""
    binary = target_dir / "release" / "examples" / f"corpus_probe{suffix}"
    if not binary.is_file():
        sys.exit(f"built corpus_probe binary not found: {binary}")
    return binary


def discover_h5_files(work_dir: Path) -> list[str]:
    files: list[str] = []
    for current_root, dir_names, file_names in os.walk(work_dir):
        dir_names[:] = sorted(name for name in dir_names if name != ".git")
        current_path = Path(current_root)
        for file_name in sorted(file_names):
            if file_name.endswith(".h5"):
                rel = (current_path / file_name).relative_to(work_dir).as_posix()
                files.append(rel)
    files.sort()
    return files


def validate_ignores(
    ignores: tuple[IgnoreEntry, ...], corpus_files: list[str]
) -> dict[str, IgnoreEntry]:
    known = set(corpus_files)
    stale = [entry.path for entry in ignores if entry.path not in known]
    if stale:
        joined = ", ".join(stale)
        sys.exit(f"stale ignore entries not found in corpus: {joined}")
    return {entry.path: entry for entry in ignores}


def _address_space_limiter(virtual_memory_kib: int) -> Callable[[], None] | None:
    if resource is None or platform.system() != "Linux" or not hasattr(resource, "RLIMIT_AS"):
        return None
    limit_bytes = virtual_memory_kib * 1024

    def apply_limit() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY and limit_bytes > hard:
            soft = hard
        else:
            soft = limit_bytes
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))

    return apply_limit


def run_probe(
    probe_bin: Path,
    file_path: Path,
    timeout_seconds: int,
    virtual_memory_kib: int,
) -> ProbeResult:
    try:
        completed = subprocess.run(
            [str(probe_bin), str(file_path)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            preexec_fn=_address_space_limiter(virtual_memory_kib),
        )
    except subprocess.TimeoutExpired:
        return ProbeResult(
            status="fail",
            returncode=None,
            detail=f"timed out after {timeout_seconds}s",
        )

    if completed.returncode != 0:
        combined = (completed.stderr or completed.stdout).strip()
        detail = combined if combined else f"exited with code {completed.returncode}"
        return ProbeResult(status="fail", returncode=completed.returncode, detail=detail)

    stdout = completed.stdout
    if stdout.endswith("\r\n"):
        trimmed = stdout[:-2]
    elif stdout.endswith("\n"):
        trimmed = stdout[:-1]
    else:
        trimmed = stdout
    lines = trimmed.split("\n") if trimmed else []
    if len(lines) != 1 or "\r" in lines[0]:
        return ProbeResult(
            status="fail",
            returncode=0,
            detail=f"expected 1 output line, got {completed.stdout!r}",
        )
    line = lines[0]
    if line.startswith("ok\t"):
        return ProbeResult(status="ok", returncode=0, detail=line)
    if line.startswith("err:open\t"):
        return ProbeResult(status="err:open", returncode=0, detail=line)
    if line.startswith("err:walk\t"):
        return ProbeResult(status="err:walk", returncode=0, detail=line)
    return ProbeResult(
        status="fail",
        returncode=0,
        detail=f"unexpected probe summary line: {line!r}",
    )


def sanitize_text(value: str) -> str:
    return "".join(ch if ch >= " " and ch != "\x7f" else f"\\x{ord(ch):02x}" for ch in value)


def sweep_corpus(
    work_dir: Path,
    config: CorpusConfig,
    probe_bin: Path,
    *,
    include_ignored: bool = False,
    runner: Callable[[Path, Path, int, int], ProbeResult] = run_probe,
) -> SweepSummary:
    corpus_files = discover_h5_files(work_dir)
    ignore_map = validate_ignores(config.ignores, corpus_files)

    checked = 0
    ignored = 0
    ok = 0
    err_open = 0
    err_walk = 0
    failures: list[SweepFailure] = []

    for rel_path in corpus_files:
        ignore_entry = ignore_map.get(rel_path)
        if ignore_entry is not None and not include_ignored:
            ignored += 1
            reason = sanitize_text(ignore_entry.reason)
            if ignore_entry.issue is not None:
                reason = f"{reason} ({sanitize_text(ignore_entry.issue)})"
            print(f"ignored\t{rel_path}\t{reason}")
            continue

        checked += 1
        result = runner(
            probe_bin,
            work_dir / rel_path,
            config.timeout_seconds,
            config.virtual_memory_kib,
        )
        if result.status == "ok":
            ok += 1
        elif result.status == "err:open":
            err_open += 1
        elif result.status == "err:walk":
            err_walk += 1
        else:
            failures.append(
                SweepFailure(
                    path=rel_path,
                    returncode=result.returncode,
                    detail=result.detail,
                )
            )

    if checked == 0:
        sys.exit("h5lens corpus sweep checked 0 non-ignored .h5 files")

    return SweepSummary(
        total=len(corpus_files),
        checked=checked,
        ignored=ignored,
        ok=ok,
        err_open=err_open,
        err_walk=err_walk,
        failures=tuple(failures),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "version",
        nargs="?",
        help="HDF5 release series or version for h5cc and h5repack (defaults to latest)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="path to h5lens corpus configuration TOML",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="ephemeral checkout directory outside the repository",
    )
    parser.add_argument(
        "--probe-bin",
        type=Path,
        default=None,
        help="path to prebuilt corpus_probe executable",
    )
    parser.add_argument(
        "--include-ignored",
        action="store_true",
        help="run ignored corpus files instead of skipping them",
    )
    arguments = parser.parse_args()

    root = repo_root()
    config = load_config(arguments.config)
    ensure_outside_repo(arguments.work_dir, root)

    version = arguments.version or latest_hdf5_version()
    entry = build_hdf5.release(version)
    hdf5_prefix = build_hdf5.build(entry)
    probe_bin = resolve_probe_binary(arguments.probe_bin, root)

    checkout_corpus(arguments.work_dir, config.repository, config.commit)
    generate_corpus(arguments.work_dir, config.h5py_version, hdf5_prefix)
    summary = sweep_corpus(
        arguments.work_dir,
        config,
        probe_bin,
        include_ignored=arguments.include_ignored,
    )

    print(
        "h5lens corpus sweep: "
        f"total={summary.total} checked={summary.checked} ignored={summary.ignored} "
        f"ok={summary.ok} err:open={summary.err_open} err:walk={summary.err_walk} "
        f"failed={len(summary.failures)}"
    )
    if summary.failures:
        for failure in summary.failures:
            code = "timeout" if failure.returncode is None else str(failure.returncode)
            print(
                f"FAIL\t{failure.path}\tcode={code}\t{sanitize_text(failure.detail)}",
                file=sys.stderr,
            )
        sys.exit(1)
