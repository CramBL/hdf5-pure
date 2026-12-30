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
from typing import Any, TypeVar

from hdf5_pure_scripts import build_hdf5, repo_root

try:
    import resource
except ImportError:
    resource = None

DEFAULT_CONFIG = repo_root() / "scripts" / "h5lens-corpus.toml"
DEFAULT_WORK_DIR = Path("/tmp/h5lens")
H5PY_MANIFEST_SCRIPT = Path(__file__).with_name("_h5py_manifest.py")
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
ENTRY_KEYS = frozenset({"path", "reason", "issue"})
TOP_LEVEL_KEYS = frozenset({"corpus", "ignore", "expected_error"})
STRICT_CORPUS_PREFIXES = (
    "h5policy/tests/valid/",
    "h5policy/tests/integration/",
    "examples/",
)
VALID_PROBE_STATUSES = frozenset({"ok", "err:open", "err:walk"})
PROBE_MAX_DEPTH = 128
PROBE_MAX_DATASET_READ_BYTES = 1024 * 1024
PROBE_MAX_VLEN_ELEMENTS = 4096


@dataclass(frozen=True)
class IgnoreEntry:
    path: str
    reason: str
    issue: str | None = None


@dataclass(frozen=True)
class ExpectedErrorEntry:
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
    ignores: tuple[IgnoreEntry, ...] = ()
    expected_errors: tuple[ExpectedErrorEntry, ...] = ()


@dataclass(frozen=True)
class ProbeResult:
    status: str
    returncode: int | None
    detail: str


@dataclass(frozen=True)
class ProbeManifestResult:
    status: str
    returncode: int | None
    detail: str
    manifest: dict[str, Any] | None = None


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
    valid_ok: int
    expected_error: int
    diff_checked: int
    diff_h5py_unsupported: int
    failures: tuple[SweepFailure, ...]


def is_strict_corpus_file(rel_path: str) -> bool:
    return rel_path.startswith(STRICT_CORPUS_PREFIXES)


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

    ignores = _parse_path_entries(raw.get("ignore", []), "ignore", config_path, IgnoreEntry)
    expected_errors = _parse_path_entries(
        raw.get("expected_error", []),
        "expected_error",
        config_path,
        ExpectedErrorEntry,
    )

    ignore_paths = {entry.path for entry in ignores}
    for entry in expected_errors:
        if not is_strict_corpus_file(entry.path):
            sys.exit(
                f"{config_path}: expected_error path {entry.path!r} must be under "
                f"{', '.join(STRICT_CORPUS_PREFIXES)}"
            )
        if entry.path in ignore_paths:
            sys.exit(
                f"{config_path}: path {entry.path!r} cannot appear in both ignore and "
                "expected_error"
            )

    return CorpusConfig(
        repository=repository,
        commit=commit,
        h5py_version=h5py_version,
        timeout_seconds=timeout_seconds,
        virtual_memory_kib=virtual_memory_kib,
        ignores=ignores,
        expected_errors=expected_errors,
    )


_EntryT = TypeVar("_EntryT")


def _parse_path_entries(
    raw_entries: object,
    section: str,
    config_path: Path,
    entry_type: Callable[..., _EntryT],
) -> tuple[_EntryT, ...]:
    if not isinstance(raw_entries, list):
        sys.exit(f"{config_path}: {section} must be an array of tables")
    entries: list[_EntryT] = []
    seen_paths: set[str] = set()
    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            sys.exit(f"{config_path}: {section}[{index}] must be a table")
        unknown_keys = sorted(set(entry) - ENTRY_KEYS)
        if unknown_keys:
            sys.exit(
                f"{config_path}: {section}[{index}] has unknown keys: {', '.join(unknown_keys)}"
            )
        rel_path = _require_relative_posix_path(entry, "path", config_path, section, index)
        if rel_path in seen_paths:
            sys.exit(f"{config_path}: duplicate {section} path {rel_path!r}")
        seen_paths.add(rel_path)
        reason = _require_non_empty_str(entry, "reason", config_path)
        issue = entry.get("issue")
        if issue is not None and (not isinstance(issue, str) or not issue.strip()):
            sys.exit(f"{config_path}: {section}[{index}].issue must be a non-empty string")
        entries.append(entry_type(path=rel_path, reason=reason, issue=issue))
    return tuple(entries)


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
    table: dict[str, object],
    key: str,
    config_path: Path,
    section: str,
    index: int,
) -> str:
    raw_path = _require_non_empty_str(table, key, config_path)
    if raw_path.startswith("/") or "\\" in raw_path:
        sys.exit(f"{config_path}: {section}[{index}].{key} must be a relative POSIX path")
    posix = PurePosixPath(raw_path)
    if any(part in ("", ".", "..") for part in posix.parts):
        sys.exit(f"{config_path}: {section}[{index}].{key} contains invalid path segments")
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


def _validate_entries(
    entries: tuple[IgnoreEntry, ...] | tuple[ExpectedErrorEntry, ...],
    section: str,
    corpus_files: list[str],
) -> dict[str, Any]:
    known = set(corpus_files)
    stale = [entry.path for entry in entries if entry.path not in known]
    if stale:
        sys.exit(f"stale {section} entries not found in corpus: {', '.join(stale)}")
    return {entry.path: entry for entry in entries}


def validate_ignores(
    ignores: tuple[IgnoreEntry, ...], corpus_files: list[str]
) -> dict[str, IgnoreEntry]:
    return _validate_entries(ignores, "ignore", corpus_files)


def validate_expected_errors(
    expected_errors: tuple[ExpectedErrorEntry, ...], corpus_files: list[str]
) -> dict[str, ExpectedErrorEntry]:
    return _validate_entries(expected_errors, "expected_error", corpus_files)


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


def _extract_single_line(stdout: str) -> str | None:
    if stdout.endswith("\r\n"):
        trimmed = stdout[:-2]
    elif stdout.endswith("\n"):
        trimmed = stdout[:-1]
    else:
        trimmed = stdout
    lines = trimmed.split("\n") if trimmed else []
    if len(lines) != 1 or "\r" in lines[0]:
        return None
    return lines[0]


def _run_probe_line(
    argv: list[str],
    timeout_seconds: int,
    virtual_memory_kib: int,
    line_label: str,
) -> tuple[str | None, int | None, str]:
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            preexec_fn=_address_space_limiter(virtual_memory_kib),
        )
    except subprocess.TimeoutExpired:
        return None, None, f"timed out after {timeout_seconds}s"

    if completed.returncode != 0:
        combined = (completed.stderr or completed.stdout).strip()
        detail = combined if combined else f"exited with code {completed.returncode}"
        return None, completed.returncode, detail

    line = _extract_single_line(completed.stdout)
    if line is None:
        return None, 0, f"expected 1 {line_label} line, got {completed.stdout!r}"
    return line, 0, ""


def run_probe(
    probe_bin: Path,
    file_path: Path,
    timeout_seconds: int,
    virtual_memory_kib: int,
) -> ProbeResult:
    line, returncode, error = _run_probe_line(
        [str(probe_bin), str(file_path)], timeout_seconds, virtual_memory_kib, "output"
    )
    if line is None:
        return ProbeResult(status="fail", returncode=returncode, detail=error)
    for prefix in ("ok", "err:open", "err:walk"):
        if line.startswith(f"{prefix}\t"):
            return ProbeResult(status=prefix, returncode=0, detail=line)
    return ProbeResult(
        status="fail", returncode=0, detail=f"unexpected probe summary line: {line!r}"
    )


def run_probe_manifest(
    probe_bin: Path,
    file_path: Path,
    timeout_seconds: int,
    virtual_memory_kib: int,
) -> ProbeManifestResult:
    line, returncode, error = _run_probe_line(
        [str(probe_bin), "--manifest", str(file_path)],
        timeout_seconds,
        virtual_memory_kib,
        "manifest",
    )
    if line is None:
        return ProbeManifestResult(status="fail", returncode=returncode, detail=error)
    try:
        manifest = json.loads(line)
    except json.JSONDecodeError as exc:
        return ProbeManifestResult(
            status="fail", returncode=0, detail=f"invalid manifest JSON: {exc}"
        )
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("status"), str)
        or manifest["status"] not in VALID_PROBE_STATUSES
        or not isinstance(manifest.get("groups"), list)
        or not isinstance(manifest.get("datasets"), list)
    ):
        return ProbeManifestResult(
            status="fail", returncode=0, detail=f"malformed manifest object: {line!r}"
        )
    err = manifest.get("error")
    detail = err if isinstance(err, str) and err else manifest["status"]
    return ProbeManifestResult(
        status=manifest["status"], returncode=0, detail=detail, manifest=manifest
    )


def inspect_with_h5py(
    work_dir: Path,
    rel_paths: list[str],
    h5py_version: str,
) -> dict[str, dict[str, Any]]:
    if not rel_paths:
        return {}
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    payload = json.dumps(
        {
            "work_dir": str(work_dir),
            "paths": rel_paths,
            "max_depth": PROBE_MAX_DEPTH,
            "max_dataset_read_bytes": PROBE_MAX_DATASET_READ_BYTES,
            "max_vlen_elements": PROBE_MAX_VLEN_ELEMENTS,
        }
    )
    completed = subprocess.run(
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
            str(H5PY_MANIFEST_SCRIPT),
        ],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    results = json.loads(completed.stdout)
    if not isinstance(results, dict):
        sys.exit("h5py manifest inspector returned a non-object JSON payload")
    missing = [path for path in rel_paths if path not in results]
    if missing:
        sys.exit(f"h5py manifest inspector omitted paths: {', '.join(missing)}")
    return results


def compare_manifests(
    probe_manifest: dict[str, Any],
    h5py_manifest: dict[str, Any],
) -> list[str]:
    mismatches: list[str] = []

    probe_groups = {entry["path"]: entry for entry in probe_manifest["groups"]}
    h5py_groups = {entry["path"]: entry for entry in h5py_manifest["groups"]}
    probe_group_paths = sorted(probe_groups)
    h5py_group_paths = sorted(h5py_groups)
    if probe_group_paths != h5py_group_paths:
        mismatches.append(
            f"group paths differ: probe={probe_group_paths!r} h5py={h5py_group_paths!r}"
        )
    else:
        for path in probe_group_paths:
            probe_attrs = probe_groups[path]["attrs"]
            h5py_attrs = h5py_groups[path]["attrs"]
            if probe_attrs != h5py_attrs:
                mismatches.append(
                    f"group {path!r} attrs differ: probe={probe_attrs!r} h5py={h5py_attrs!r}"
                )

    probe_datasets = {entry["path"]: entry for entry in probe_manifest["datasets"]}
    h5py_datasets = {entry["path"]: entry for entry in h5py_manifest["datasets"]}
    probe_ds_paths = sorted(probe_datasets)
    h5py_ds_paths = sorted(h5py_datasets)
    if probe_ds_paths != h5py_ds_paths:
        mismatches.append(f"dataset paths differ: probe={probe_ds_paths!r} h5py={h5py_ds_paths!r}")
    else:
        for path in probe_ds_paths:
            probe_ds = probe_datasets[path]
            h5py_ds = h5py_datasets[path]
            if probe_ds["shape"] != h5py_ds["shape"]:
                mismatches.append(
                    f"dataset {path!r} shape differs: "
                    f"probe={probe_ds['shape']!r} h5py={h5py_ds['shape']!r}"
                )
            if probe_ds["attrs"] != h5py_ds["attrs"]:
                mismatches.append(
                    f"dataset {path!r} attrs differ: "
                    f"probe={probe_ds['attrs']!r} h5py={h5py_ds['attrs']!r}"
                )
            if probe_ds.get("capped", False):
                continue
            if h5py_ds["raw_len"] is not None:
                if (
                    probe_ds["raw_len"] != h5py_ds["raw_len"]
                    or probe_ds["raw_fnv1a64"] != h5py_ds["raw_fnv1a64"]
                ):
                    mismatches.append(
                        f"dataset {path!r} raw bytes differ: "
                        f"probe=({probe_ds['raw_len']!r}, {probe_ds['raw_fnv1a64']!r}) "
                        f"h5py=({h5py_ds['raw_len']!r}, {h5py_ds['raw_fnv1a64']!r})"
                    )
            if h5py_ds["strings"] is not None and probe_ds["strings"] != h5py_ds["strings"]:
                mismatches.append(
                    f"dataset {path!r} strings differ: "
                    f"probe={probe_ds['strings']!r} h5py={h5py_ds['strings']!r}"
                )

    return mismatches


def sanitize_text(value: str) -> str:
    return "".join(ch if ch >= " " and ch != "\x7f" else f"\\x{ord(ch):02x}" for ch in value)


def sweep_corpus(
    work_dir: Path,
    config: CorpusConfig,
    probe_bin: Path,
    *,
    include_ignored: bool = False,
    runner: Callable[[Path, Path, int, int], ProbeResult] = run_probe,
    manifest_runner: Callable[[Path, Path, int, int], ProbeManifestResult] = run_probe_manifest,
    h5py_inspector: Callable[[Path, list[str], str], dict[str, dict[str, Any]]] = inspect_with_h5py,
) -> SweepSummary:
    corpus_files = discover_h5_files(work_dir)
    ignore_map = validate_ignores(config.ignores, corpus_files)
    expected_error_map = validate_expected_errors(config.expected_errors, corpus_files)

    checked = 0
    ignored = 0
    ok = 0
    err_open = 0
    err_walk = 0
    valid_ok = 0
    expected_error = 0
    failures: list[SweepFailure] = []
    strict_ok_manifests: dict[str, dict[str, Any]] = {}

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
        if is_strict_corpus_file(rel_path):
            manifest_result = manifest_runner(
                probe_bin,
                work_dir / rel_path,
                config.timeout_seconds,
                config.virtual_memory_kib,
            )
            if manifest_result.status == "fail":
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=manifest_result.returncode,
                        detail=manifest_result.detail,
                    )
                )
                continue

            if manifest_result.status == "ok":
                ok += 1
            elif manifest_result.status == "err:open":
                err_open += 1
            elif manifest_result.status == "err:walk":
                err_walk += 1

            expected_entry = expected_error_map.get(rel_path)
            if expected_entry is not None:
                if manifest_result.status == "ok":
                    failures.append(
                        SweepFailure(
                            path=rel_path,
                            returncode=0,
                            detail="unexpected pass - remove from [[expected_error]]",
                        )
                    )
                else:
                    expected_error += 1
            elif manifest_result.status == "ok":
                if manifest_result.manifest is None:
                    failures.append(
                        SweepFailure(
                            path=rel_path,
                            returncode=0,
                            detail="probe returned ok without a manifest",
                        )
                    )
                    continue
                valid_ok += 1
                strict_ok_manifests[rel_path] = manifest_result.manifest
            else:
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=0,
                        detail=f"unexpected {manifest_result.status}: {manifest_result.detail}",
                    )
                )
        else:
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

    diff_checked = 0
    diff_h5py_unsupported = 0
    strict_ok_paths = sorted(strict_ok_manifests)
    if strict_ok_paths:
        h5py_results = h5py_inspector(work_dir, strict_ok_paths, config.h5py_version)
        for rel_path in strict_ok_paths:
            h5py_entry = h5py_results[rel_path]
            if h5py_entry.get("status") == "h5py_unsupported":
                diff_h5py_unsupported += 1
                error_text = sanitize_text(str(h5py_entry.get("error", "")))
                print(f"diff:h5py-unsupported\t{rel_path}\t{error_text}")
                continue
            if h5py_entry.get("status") != "ok":
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=0,
                        detail=f"unexpected h5py inspector status: {h5py_entry.get('status')!r}",
                    )
                )
                continue
            diff_checked += 1
            mismatches = compare_manifests(strict_ok_manifests[rel_path], h5py_entry)
            if mismatches:
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=0,
                        detail="differential mismatch: " + "; ".join(mismatches),
                    )
                )

    return SweepSummary(
        total=len(corpus_files),
        checked=checked,
        ignored=ignored,
        ok=ok,
        err_open=err_open,
        err_walk=err_walk,
        valid_ok=valid_ok,
        expected_error=expected_error,
        diff_checked=diff_checked,
        diff_h5py_unsupported=diff_h5py_unsupported,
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
        f"valid_ok={summary.valid_ok} expected_error={summary.expected_error} "
        f"diff_checked={summary.diff_checked} "
        f"diff_h5py_unsupported={summary.diff_h5py_unsupported} "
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
