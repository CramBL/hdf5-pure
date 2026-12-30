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
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

import yaml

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
CATEGORY_VALID = "valid"
CATEGORY_CORRUPT = "corrupt"
CATEGORY_OTHER = "other"
EXAMPLES_VALID_PATHS = frozenset({"examples/file.h5"})
EVIDENCE_BUCKETS = (
    ("enforced_on", "enforced"),
    ("diverges_on", "diverges"),
    ("crashes_on", "crashes"),
    ("hangs_on", "hangs"),
)
VALID_PROBE_STATUSES = frozenset({"ok", "err:open", "err:walk"})
PROBE_MAX_DEPTH = 128
PROBE_MAX_DATASET_READ_BYTES = 1024 * 1024
PROBE_MAX_VLEN_ELEMENTS = 4096
EXPLAIN_OFFSET_RE = re.compile(r"^(?:[0-9]+|0[xX][0-9A-Fa-f]+)$")
SUBCOMMANDS = frozenset(
    {
        "fetch",
        "corpus",
        "sweep",
        "compare",
        "info",
        "markers",
        "libhdf5-probe",
        "policy",
        "explain",
        "diff",
        "mutate",
    }
)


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
class ExpectedRecord:
    yml_name: str
    rel_path: str
    profile: str
    expected_decision: str
    expected_exit: int | None = None
    families: tuple[str, ...] = ()
    required_findings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Libhdf5Evidence:
    libhdf5_version: str = ""
    by_yml: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    family_verdicts: dict[str, str] = field(default_factory=dict)
    enforced_paths: frozenset[str] = frozenset()
    diverges_paths: frozenset[str] = frozenset()
    crashes_paths: frozenset[str] = frozenset()
    hangs_paths: frozenset[str] = frozenset()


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
    corrupt_rejected: int
    corrupt_accepted: int
    libhdf5_enforced_rejected: int
    libhdf5_enforced_accepted: int
    failures: tuple[SweepFailure, ...]


def normalize_corpus_rel_path(file_field: str) -> str:
    posix = PurePosixPath(file_field).as_posix()
    if posix.startswith(("h5policy/tests/", "examples/")):
        return posix
    return f"h5policy/tests/{posix}"


def load_expectations(work_dir: Path) -> dict[str, tuple[ExpectedRecord, ...]]:
    expected_dir = work_dir / "h5policy" / "tests" / "expected"
    if not expected_dir.is_dir():
        if (work_dir / "h5policy").is_dir():
            sys.exit(f"missing h5lens expected directory: {expected_dir}")
        return {}

    grouped: dict[str, list[ExpectedRecord]] = {}
    for yml_path in sorted(expected_dir.glob("*.yml")):
        raw = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            sys.exit(f"{yml_path}: expected a YAML mapping")
        file_field = raw.get("file")
        decision = raw.get("expected_decision")
        if not isinstance(file_field, str) or not file_field.strip():
            sys.exit(f"{yml_path}: missing non-empty 'file' field")
        if not isinstance(decision, str) or not decision.strip():
            sys.exit(f"{yml_path}: missing non-empty 'expected_decision' field")

        rel_path = normalize_corpus_rel_path(file_field)
        profile = raw.get("profile") if isinstance(raw.get("profile"), str) else ""
        expected_exit = raw.get("expected_exit")
        if isinstance(expected_exit, bool) or not isinstance(expected_exit, int):
            expected_exit = None

        families: list[str] = []
        h5cve = raw.get("h5cve")
        if isinstance(h5cve, dict):
            single_family = h5cve.get("family")
            if isinstance(single_family, str) and single_family:
                families.append(single_family)
            multi_families = h5cve.get("families")
            if isinstance(multi_families, list):
                for item in multi_families:
                    if isinstance(item, str) and item and item not in families:
                        families.append(item)

        required_findings: list[str] = []
        raw_findings = raw.get("required_findings")
        if isinstance(raw_findings, list):
            for item in raw_findings:
                if isinstance(item, str) and item:
                    required_findings.append(item)

        grouped.setdefault(rel_path, []).append(
            ExpectedRecord(
                yml_name=yml_path.name,
                rel_path=rel_path,
                profile=profile,
                expected_decision=decision,
                expected_exit=expected_exit,
                families=tuple(families),
                required_findings=tuple(required_findings),
            )
        )

    return {rel_path: tuple(records) for rel_path, records in grouped.items()}


def classify_corpus_file(rel_path: str, records: tuple[ExpectedRecord, ...]) -> str:
    decisions = {record.expected_decision for record in records}
    if "reject_corrupt" in decisions:
        return CATEGORY_CORRUPT
    if rel_path in EXAMPLES_VALID_PATHS:
        return CATEGORY_VALID
    if "unsupported_coverage_gap" not in decisions and (
        "accept" in decisions or "accept_with_warnings" in decisions
    ):
        return CATEGORY_VALID
    return CATEGORY_OTHER


def load_libhdf5_evidence(
    work_dir: Path,
    expectations: dict[str, tuple[ExpectedRecord, ...]],
) -> Libhdf5Evidence:
    evidence_path = work_dir / "registry" / "libhdf5-evidence.yml"
    if not evidence_path.is_file():
        if (work_dir / "registry").is_dir():
            sys.exit(f"missing libhdf5 evidence registry: {evidence_path}")
        return Libhdf5Evidence()

    raw = yaml.safe_load(evidence_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        sys.exit(f"{evidence_path}: expected a YAML mapping")
    records = raw.get("records")
    if not isinstance(records, dict):
        sys.exit(f"{evidence_path}: missing 'records' mapping")

    yml_to_rel: dict[str, str] = {}
    for rel_path, expected_records in expectations.items():
        for record in expected_records:
            yml_to_rel[record.yml_name] = rel_path

    by_yml_lists: dict[str, list[tuple[str, str]]] = {}
    family_verdicts: dict[str, str] = {}
    bucket_paths: dict[str, set[str]] = {status: set() for _, status in EVIDENCE_BUCKETS}

    for family, entry in sorted(records.items()):
        if not isinstance(entry, dict):
            continue
        verdict = entry.get("verdict")
        if isinstance(verdict, str):
            family_verdicts[str(family)] = verdict
        for bucket_key, status in EVIDENCE_BUCKETS:
            items = entry.get(bucket_key)
            if not isinstance(items, list):
                continue
            for yml_name in items:
                if not isinstance(yml_name, str):
                    continue
                by_yml_lists.setdefault(yml_name, []).append((str(family), status))
                rel_path = yml_to_rel.get(yml_name)
                if rel_path is not None:
                    bucket_paths[status].add(rel_path)

    version = raw.get("libhdf5_version")
    return Libhdf5Evidence(
        libhdf5_version=str(version) if version is not None else "",
        by_yml={name: tuple(pairs) for name, pairs in by_yml_lists.items()},
        family_verdicts=family_verdicts,
        enforced_paths=frozenset(bucket_paths["enforced"]),
        diverges_paths=frozenset(bucket_paths["diverges"]),
        crashes_paths=frozenset(bucket_paths["crashes"]),
        hangs_paths=frozenset(bucket_paths["hangs"]),
    )


def format_expectation_metadata(records: tuple[ExpectedRecord, ...]) -> str:
    if not records:
        return ""
    decisions = sorted({record.expected_decision for record in records})
    families = sorted({family for record in records for family in record.families})
    findings = sorted({finding for record in records for finding in record.required_findings})
    parts = [f"decisions={','.join(decisions)}"]
    if families:
        parts.append(f"family={','.join(families)}")
    if findings:
        parts.append(f"findings={','.join(findings)}")
    return "[" + "; ".join(parts) + "]"


def _with_metadata(detail: str, records: tuple[ExpectedRecord, ...]) -> str:
    meta = format_expectation_metadata(records)
    return f"{detail} {meta}" if meta else detail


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


def checkout_corpus(work_dir: Path, repository: str, commit: str, *, clean: bool = True) -> None:
    git_dir = work_dir / ".git"
    if git_dir.exists():
        head = subprocess.run(
            ["git", "-C", str(work_dir), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head.returncode == 0 and head.stdout.strip() == commit:
            if clean:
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


def corpus_is_materialized(work_dir: Path) -> bool:
    valid_dir = work_dir / "h5policy" / "tests" / "valid"
    return valid_dir.is_dir() and any(valid_dir.glob("*.h5"))


def ensure_corpus(
    work_dir: Path,
    config: CorpusConfig,
    version: str | None = None,
    *,
    force: bool = False,
) -> Path:
    checkout_corpus(work_dir, config.repository, config.commit, clean=False)
    if force or not corpus_is_materialized(work_dir):
        resolved_version = version or latest_hdf5_version()
        entry = build_hdf5.release(resolved_version)
        hdf5_prefix = build_hdf5.build(entry)
        generate_corpus(work_dir, config.h5py_version, hdf5_prefix)
    return work_dir


def _candidate_within(base: Path, rel: str, *, want_dir: bool = False) -> Path | None:
    resolved_base = base.resolve()
    candidate = (resolved_base / rel).resolve()
    if candidate != resolved_base and resolved_base not in candidate.parents:
        return None
    if want_dir:
        return candidate if candidate.is_dir() else None
    return candidate if candidate.is_file() else None


def resolve_h5_path(
    file_arg: str,
    work_dir: Path,
    *,
    materialize_corpus: Callable[[], None] | None = None,
) -> Path:
    direct = Path(file_arg)
    if direct.is_file():
        return direct.resolve()
    if direct.is_absolute():
        sys.exit(f"HDF5 file not found: {file_arg}")

    search_roots = (work_dir, work_dir / "h5policy" / "tests")
    for base in search_roots:
        found = _candidate_within(base, file_arg)
        if found is not None:
            return found

    if materialize_corpus is not None and not corpus_is_materialized(work_dir):
        materialize_corpus()
        for base in search_roots:
            found = _candidate_within(base, file_arg)
            if found is not None:
                return found

    sys.exit(
        f"HDF5 file not found: {file_arg} "
        f"(searched disk, {work_dir}, and {work_dir / 'h5policy' / 'tests'})"
    )


def resolve_h5_dir(
    dir_arg: str,
    work_dir: Path,
    *,
    materialize_corpus: Callable[[], None] | None = None,
) -> Path:
    direct = Path(dir_arg)
    if direct.is_dir():
        return direct.resolve()
    if direct.is_absolute():
        sys.exit(f"HDF5 directory not found: {dir_arg}")

    search_roots = (work_dir, work_dir / "h5policy" / "tests")
    if materialize_corpus is not None and not corpus_is_materialized(work_dir):
        materialize_corpus()
    for base in search_roots:
        found = _candidate_within(base, dir_arg, want_dir=True)
        if found is not None:
            return found

    sys.exit(
        f"HDF5 directory not found: {dir_arg} "
        f"(searched disk, {work_dir}, and {work_dir / 'h5policy' / 'tests'})"
    )


def ensure_h5markers(work_dir: Path) -> Path:
    build_dir = work_dir / "build"
    suffix = ".exe" if platform.system() == "Windows" else ""
    binary = build_dir / f"h5markers{suffix}"
    sources = (work_dir / "src" / "h5markers.cpp", work_dir / "CMakeLists.txt")
    needs_build = not binary.is_file()
    if not needs_build:
        binary_mtime = binary.stat().st_mtime
        needs_build = any(src.is_file() and src.stat().st_mtime > binary_mtime for src in sources)
    if not needs_build:
        return binary

    if shutil.which("cmake") is None:
        sys.exit("cmake is required to build h5markers")
    if not (build_dir / "CMakeCache.txt").is_file():
        subprocess.run(["cmake", "-S", str(work_dir), "-B", str(build_dir)], check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "h5markers"], check=True)
    if not binary.is_file():
        sys.exit(f"built h5markers binary not found: {binary}")
    return binary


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
    expected_errors: tuple[ExpectedErrorEntry, ...],
    corpus_files: list[str],
    categories: dict[str, str],
) -> dict[str, ExpectedErrorEntry]:
    validated = _validate_entries(expected_errors, "expected_error", corpus_files)
    non_valid = [
        f"{entry.path} ({categories[entry.path]})"
        for entry in expected_errors
        if categories[entry.path] != CATEGORY_VALID
    ]
    if non_valid:
        sys.exit(
            f"expected_error entries must reference valid corpus files: {', '.join(non_valid)}"
        )
    return validated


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
    expectations = load_expectations(work_dir)
    evidence = load_libhdf5_evidence(work_dir, expectations)
    categories = {
        rel_path: classify_corpus_file(rel_path, expectations.get(rel_path, ()))
        for rel_path in corpus_files
    }
    ignore_map = validate_ignores(config.ignores, corpus_files)
    expected_error_map = validate_expected_errors(config.expected_errors, corpus_files, categories)

    checked = 0
    ignored = 0
    ok = 0
    err_open = 0
    err_walk = 0
    valid_ok = 0
    expected_error = 0
    corrupt_rejected = 0
    corrupt_accepted = 0
    libhdf5_enforced_rejected = 0
    libhdf5_enforced_accepted = 0
    failures: list[SweepFailure] = []
    valid_ok_manifests: dict[str, dict[str, Any]] = {}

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
        records = expectations.get(rel_path, ())
        category = categories[rel_path]
        if category == CATEGORY_VALID:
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
                        detail=_with_metadata(manifest_result.detail, records),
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
                            detail=_with_metadata(
                                "unexpected pass - remove from [[expected_error]]",
                                records,
                            ),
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
                            detail=_with_metadata("probe returned ok without a manifest", records),
                        )
                    )
                    continue
                valid_ok += 1
                valid_ok_manifests[rel_path] = manifest_result.manifest
            else:
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=0,
                        detail=_with_metadata(
                            f"unexpected {manifest_result.status}: {manifest_result.detail}",
                            records,
                        ),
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
                if category == CATEGORY_CORRUPT:
                    corrupt_accepted += 1
                    if rel_path in evidence.enforced_paths:
                        libhdf5_enforced_accepted += 1
            elif result.status == "err:open":
                err_open += 1
                if category == CATEGORY_CORRUPT:
                    corrupt_rejected += 1
                    if rel_path in evidence.enforced_paths:
                        libhdf5_enforced_rejected += 1
            elif result.status == "err:walk":
                err_walk += 1
                if category == CATEGORY_CORRUPT:
                    corrupt_rejected += 1
                    if rel_path in evidence.enforced_paths:
                        libhdf5_enforced_rejected += 1
            else:
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=result.returncode,
                        detail=_with_metadata(result.detail, records),
                    )
                )

    if checked == 0:
        sys.exit("h5lens corpus sweep checked 0 non-ignored .h5 files")

    diff_checked = 0
    diff_h5py_unsupported = 0
    valid_ok_paths = sorted(valid_ok_manifests)
    if valid_ok_paths:
        h5py_results = h5py_inspector(work_dir, valid_ok_paths, config.h5py_version)
        for rel_path in valid_ok_paths:
            records = expectations.get(rel_path, ())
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
                        detail=_with_metadata(
                            f"unexpected h5py inspector status: {h5py_entry.get('status')!r}",
                            records,
                        ),
                    )
                )
                continue
            diff_checked += 1
            mismatches = compare_manifests(valid_ok_manifests[rel_path], h5py_entry)
            if mismatches:
                failures.append(
                    SweepFailure(
                        path=rel_path,
                        returncode=0,
                        detail=_with_metadata(
                            "differential mismatch: " + "; ".join(mismatches),
                            records,
                        ),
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
        corrupt_rejected=corrupt_rejected,
        corrupt_accepted=corrupt_accepted,
        libhdf5_enforced_rejected=libhdf5_enforced_rejected,
        libhdf5_enforced_accepted=libhdf5_enforced_accepted,
        failures=tuple(failures),
    )


def compare_file(
    file_path: Path,
    work_dir: Path,
    config: CorpusConfig,
    probe_bin: Path,
    *,
    manifest_runner: Callable[[Path, Path, int, int], ProbeManifestResult] = run_probe_manifest,
    h5py_inspector: Callable[[Path, list[str], str], dict[str, dict[str, Any]]] = inspect_with_h5py,
) -> tuple[int, str]:
    resolved_file = file_path.resolve()
    resolved_work = work_dir.resolve()
    lines = [f"file: {resolved_file}"]

    if resolved_work in resolved_file.parents:
        rel_path = resolved_file.relative_to(resolved_work).as_posix()
        expectations = load_expectations(work_dir)
        evidence = load_libhdf5_evidence(work_dir, expectations)
        records = expectations.get(rel_path, ())
        category = classify_corpus_file(rel_path, records)
        lines.append(f"corpus_path: {rel_path}")
        lines.append(f"category: {category}")
        meta = format_expectation_metadata(records)
        if meta:
            lines.append(f"expectations: {meta}")
        ev_statuses = sorted(
            {
                f"{family}:{status}"
                for record in records
                for family, status in evidence.by_yml.get(record.yml_name, ())
            }
        )
        if ev_statuses:
            lines.append(
                f"libhdf5_evidence ({evidence.libhdf5_version or 'n/a'}): {', '.join(ev_statuses)}"
            )
        for entry in config.expected_errors:
            if entry.path == rel_path:
                lines.append(f"expected_error: {entry.reason}")
                break
        for ignore_entry in config.ignores:
            if ignore_entry.path == rel_path:
                lines.append(f"ignored: {ignore_entry.reason}")
                break

    probe_result = manifest_runner(
        probe_bin,
        resolved_file,
        config.timeout_seconds,
        config.virtual_memory_kib,
    )
    h5py_results = h5py_inspector(resolved_file.parent, [resolved_file.name], config.h5py_version)
    h5py_entry = h5py_results[resolved_file.name]

    lines.append("")
    lines.append(f"hdf5-pure (corpus_probe): status={probe_result.status}")
    if probe_result.status != "ok":
        lines.append(f"  detail: {sanitize_text(probe_result.detail)}")
    if probe_result.manifest is not None:
        lines.append(json.dumps(probe_result.manifest, indent=2, sort_keys=True))

    lines.append("")
    h5py_status = str(h5py_entry.get("status", "unknown"))
    lines.append(f"h5py ({config.h5py_version}): status={h5py_status}")
    if h5py_status != "ok":
        error_text = sanitize_text(str(h5py_entry.get("error", "")))
        if error_text:
            lines.append(f"  detail: {error_text}")
    else:
        lines.append(json.dumps(h5py_entry, indent=2, sort_keys=True))

    lines.append("")
    exit_code = 0
    if probe_result.status == "fail":
        lines.append(f"comparison: FAIL ({sanitize_text(probe_result.detail)})")
        exit_code = 1
    elif probe_result.status == "ok" and h5py_status == "ok":
        if probe_result.manifest is None:
            lines.append("comparison: FAIL (probe returned ok without a manifest)")
            exit_code = 1
        else:
            mismatches = compare_manifests(probe_result.manifest, h5py_entry)
            if mismatches:
                lines.append(f"comparison: MISMATCH ({len(mismatches)} difference(s))")
                for mismatch in mismatches:
                    lines.append(f"  - {mismatch}")
                exit_code = 1
            else:
                lines.append("comparison: MATCH")
    else:
        lines.append(
            f"comparison: STATUS_DIFFERENCE (hdf5-pure={probe_result.status}, h5py={h5py_status})"
        )

    return exit_code, "\n".join(lines)


def _normalize_info_query(query: str, work_dir: Path) -> tuple[str, str | None]:
    trimmed = query.strip()
    work_prefix = work_dir.resolve().as_posix().rstrip("/") + "/"
    if trimmed.startswith(work_prefix):
        trimmed = trimmed[len(work_prefix) :]
    elif trimmed.startswith("/tmp/h5lens/"):
        trimmed = trimmed[len("/tmp/h5lens/") :]
    trimmed = trimmed.removeprefix("./").removeprefix("h5policy/tests/")
    q_lower = trimmed.lower()
    stem: str | None = None
    if q_lower.endswith((".h5", ".yml")):
        stem = PurePosixPath(trimmed).stem.lower()
    return q_lower, stem


def query_info(query: str, work_dir: Path, config: CorpusConfig) -> str | None:
    q_lower, q_stem = _normalize_info_query(query, work_dir)
    if not q_lower:
        return None

    expectations = load_expectations(work_dir)
    evidence = load_libhdf5_evidence(work_dir, expectations)
    expected_error_map = {entry.path: entry for entry in config.expected_errors}
    ignore_map = {entry.path: entry for entry in config.ignores}

    matched_expectations: list[tuple[str, ExpectedRecord]] = []
    for rel_path in sorted(expectations):
        for record in expectations[rel_path]:
            haystacks = [
                record.yml_name.lower(),
                rel_path.lower(),
                record.expected_decision.lower(),
                *(family.lower() for family in record.families),
                *(finding.lower() for finding in record.required_findings),
            ]
            if any(q_lower in item for item in haystacks) or (
                q_stem is not None
                and (q_stem in record.yml_name.lower() or q_stem in rel_path.lower())
            ):
                matched_expectations.append((rel_path, record))

    matched_families: set[str] = {
        family for family in evidence.family_verdicts if q_lower in family.lower()
    }
    for _, record in matched_expectations:
        matched_families.update(record.families)
        for family, _ in evidence.by_yml.get(record.yml_name, ()):
            matched_families.add(family)

    fixture_tokens: set[str] = set()
    for rel_path, record in matched_expectations:
        fixture_tokens.add(PurePosixPath(rel_path).name.lower())
        fixture_tokens.add(record.yml_name.lower())

    matched_cases: list[tuple[str, dict[str, Any]]] = []
    cases_dir = work_dir / "registry" / "cases"
    if cases_dir.is_dir():
        for case_path in sorted(cases_dir.glob("*.yml")):
            text = case_path.read_text(encoding="utf-8")
            text_lower = text.lower()
            raw = yaml.safe_load(text)
            if not isinstance(raw, dict):
                continue
            case_id = str(raw.get("id", case_path.stem))
            title = str(raw.get("title", ""))
            record_family = str(raw.get("record", "")) if raw.get("record") is not None else ""
            direct_hit = (
                q_lower in case_path.name.lower()
                or q_lower in case_id.lower()
                or q_lower in title.lower()
                or q_lower in record_family.lower()
                or q_lower in text_lower
                or (q_stem is not None and q_stem in text_lower)
            )
            fixture_hit = any(token in text_lower for token in fixture_tokens)
            if direct_hit or fixture_hit:
                matched_cases.append((case_path.name, raw))

    if not matched_expectations and not matched_families and not matched_cases:
        return None

    sections: list[str] = []
    if matched_expectations:
        lines = [f"=== Expected fixtures ({len(matched_expectations)}) ==="]
        for rel_path, record in matched_expectations:
            category = classify_corpus_file(rel_path, expectations.get(rel_path, ()))
            ev_pairs = evidence.by_yml.get(record.yml_name, ())
            ev_text = (
                ", ".join(f"{family}:{status}" for family, status in ev_pairs)
                if ev_pairs
                else "unmeasured"
            )
            lines.append(f"- {record.yml_name} -> {rel_path} [{category}]")
            lines.append(
                f"  profile={record.profile or '-'} decision={record.expected_decision}"
                + (f" exit={record.expected_exit}" if record.expected_exit is not None else "")
            )
            if record.families:
                lines.append(f"  h5cve.family={', '.join(record.families)}")
            if record.required_findings:
                lines.append(f"  required_findings={', '.join(record.required_findings)}")
            lines.append(f"  libhdf5_evidence ({evidence.libhdf5_version or 'n/a'}): {ev_text}")
            if rel_path in expected_error_map:
                lines.append(f"  hdf5-pure expected_error: {expected_error_map[rel_path].reason}")
            if rel_path in ignore_map:
                lines.append(f"  hdf5-pure ignore: {ignore_map[rel_path].reason}")
        sections.append("\n".join(lines))

    if matched_families:
        lines = [
            f"=== libhdf5 evidence ({evidence.libhdf5_version or 'n/a'}, "
            f"{len(matched_families)} family/families) ==="
        ]
        for family in sorted(matched_families):
            verdict = evidence.family_verdicts.get(family, "unknown")
            lines.append(f"- {family}: verdict={verdict}")
        sections.append("\n".join(lines))

    if matched_cases:
        lines = [f"=== Registry cases ({len(matched_cases)}) ==="]
        for file_name, raw in matched_cases:
            case_id = str(raw.get("id", file_name))
            status = str(raw.get("status", "-"))
            record_family = str(raw.get("record", "-"))
            title = " ".join(str(raw.get("title", "")).split())
            lines.append(f"- {case_id} (registry/cases/{file_name})")
            lines.append(f"  status={status} record={record_family}")
            if title:
                lines.append(f"  title: {title}")
            invariants = raw.get("violated_invariant")
            if isinstance(invariants, list) and invariants:
                lines.append("  violated_invariant: " + ", ".join(str(item) for item in invariants))
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _require_poke() -> None:
    if shutil.which("poke") is None:
        sys.exit("GNU poke is required for this h5lens tool")


def _has_flag(args: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in args)


def _is_help_only(args: list[str]) -> bool:
    return any(arg in ("-h", "--help") for arg in args)


def _extract_hdf5_version(args: list[str]) -> tuple[str | None, list[str]]:
    version: str | None = None
    remaining: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--hdf5-version":
            if index + 1 >= len(args):
                sys.exit("--hdf5-version requires an argument")
            version = args[index + 1]
            index += 2
            continue
        if arg.startswith("--hdf5-version="):
            version = arg.split("=", 1)[1]
            if not version:
                sys.exit("--hdf5-version requires an argument")
            index += 1
            continue
        remaining.append(arg)
        index += 1
    return version, remaining


def _split_explain_args(args: list[str]) -> tuple[list[str], list[str]]:
    option_args: list[str] = []
    offset_args: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("-c", "--command"):
            option_args.append(arg)
            if index + 1 < len(args):
                option_args.append(args[index + 1])
                index += 2
            else:
                index += 1
            continue
        if arg.startswith("-"):
            option_args.append(arg)
            index += 1
            continue
        if EXPLAIN_OFFSET_RE.fullmatch(arg) and not offset_args:
            offset_args.append(arg)
        else:
            option_args.append(arg)
        index += 1
    return option_args, offset_args


def _rewrite_diff_args(
    args: list[str],
    work_dir: Path,
    materialize_corpus: Callable[[], None],
) -> list[str]:
    rewritten: list[str] = []
    index = 0
    after_double_dash = False
    while index < len(args):
        arg = args[index]
        if after_double_dash:
            rewritten.append(
                str(resolve_h5_path(arg, work_dir, materialize_corpus=materialize_corpus))
            )
            index += 1
            continue
        if arg == "--":
            after_double_dash = True
            rewritten.append(arg)
            index += 1
            continue
        if arg == "--dir" and index + 1 < len(args):
            resolved = resolve_h5_dir(
                args[index + 1], work_dir, materialize_corpus=materialize_corpus
            )
            rewritten.extend(["--dir", str(resolved)])
            index += 2
            continue
        if arg.startswith("--dir="):
            raw_dir = arg.split("=", 1)[1]
            resolved = resolve_h5_dir(raw_dir, work_dir, materialize_corpus=materialize_corpus)
            rewritten.append(f"--dir={resolved}")
            index += 1
            continue
        if arg == "--hdf5-bindir" and index + 1 < len(args):
            rewritten.extend([arg, args[index + 1]])
            index += 2
            continue
        if arg.startswith("-"):
            rewritten.append(arg)
            index += 1
            continue
        resolved_file = resolve_h5_path(arg, work_dir, materialize_corpus=materialize_corpus)
        rewritten.append(str(resolved_file))
        index += 1
    return rewritten


def _rewrite_mutate_args(
    args: list[str],
    work_dir: Path,
    materialize_corpus: Callable[[], None],
) -> list[str]:
    rewritten: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--seed" and index + 1 < len(args):
            resolved = resolve_h5_path(
                args[index + 1], work_dir, materialize_corpus=materialize_corpus
            )
            rewritten.extend(["--seed", str(resolved)])
            index += 2
            continue
        if arg.startswith("--seed="):
            raw_seed = arg.split("=", 1)[1]
            resolved = resolve_h5_path(raw_seed, work_dir, materialize_corpus=materialize_corpus)
            rewritten.append(f"--seed={resolved}")
            index += 1
            continue
        rewritten.append(arg)
        index += 1
    return rewritten


def _run_h5lens_python_tool(script_path: Path, h5py_version: str, args: list[str]) -> int:
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    completed = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            "3.13",
            "--with",
            "pyyaml",
            "--with",
            f"h5py=={h5py_version}",
            "--with",
            "numpy",
            "python3",
            str(script_path),
            *args,
        ],
        env=env,
    )
    return completed.returncode


def _cmd_fetch(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h5lens-corpus fetch")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="run git clean -fdx when already at the pinned commit",
    )
    parsed = parser.parse_args(args)
    config = load_config(parsed.config)
    ensure_outside_repo(parsed.work_dir, repo_root())
    checkout_corpus(parsed.work_dir, config.repository, config.commit, clean=parsed.clean)
    print(f"h5lens checkout ready at {parsed.work_dir} ({config.commit})")


def _cmd_corpus(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h5lens-corpus corpus")
    parser.add_argument("version", nargs="?")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parsed = parser.parse_args(args)
    config = load_config(parsed.config)
    ensure_outside_repo(parsed.work_dir, repo_root())
    ensure_corpus(parsed.work_dir, config, parsed.version, force=True)


def _cmd_sweep(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h5lens-corpus sweep")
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
    arguments = parser.parse_args(args)

    root = repo_root()
    config = load_config(arguments.config)
    ensure_outside_repo(arguments.work_dir, root)

    version = arguments.version or latest_hdf5_version()
    entry = build_hdf5.release(version)
    hdf5_prefix = build_hdf5.build(entry)
    probe_bin = resolve_probe_binary(arguments.probe_bin, root)

    checkout_corpus(arguments.work_dir, config.repository, config.commit, clean=True)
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
        f"corrupt_rejected={summary.corrupt_rejected} "
        f"corrupt_accepted={summary.corrupt_accepted} "
        f"libhdf5_enforced_rejected={summary.libhdf5_enforced_rejected} "
        f"libhdf5_enforced_accepted={summary.libhdf5_enforced_accepted} "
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


def _cmd_compare(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h5lens-corpus compare")
    parser.add_argument("file", help="path to an HDF5 file or relative h5lens fixture path")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--probe-bin", type=Path, default=None)
    arguments = parser.parse_args(args)

    root = repo_root()
    config = load_config(arguments.config)
    ensure_outside_repo(arguments.work_dir, root)
    checkout_corpus(arguments.work_dir, config.repository, config.commit, clean=False)
    file_path = resolve_h5_path(
        arguments.file,
        arguments.work_dir,
        materialize_corpus=lambda: ensure_corpus(arguments.work_dir, config),
    )
    probe_bin = resolve_probe_binary(arguments.probe_bin, root)
    exit_code, report = compare_file(file_path, arguments.work_dir, config, probe_bin)
    print(report)
    if exit_code != 0:
        sys.exit(exit_code)


def _cmd_info(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="h5lens-corpus info")
    parser.add_argument("query", help="fixture path, fixture name, family, finding, or keyword")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    arguments = parser.parse_args(args)

    config = load_config(arguments.config)
    ensure_outside_repo(arguments.work_dir, repo_root())
    checkout_corpus(arguments.work_dir, config.repository, config.commit, clean=False)
    report = query_info(arguments.query, arguments.work_dir, config)
    if report is None:
        sys.exit(f"no h5lens expectations, evidence, or registry cases matched {arguments.query!r}")
    print(report)


def _prepare_work_dir() -> tuple[Path, CorpusConfig]:
    config = load_config(DEFAULT_CONFIG)
    work_dir = DEFAULT_WORK_DIR
    ensure_outside_repo(work_dir, repo_root())
    checkout_corpus(work_dir, config.repository, config.commit, clean=False)
    return work_dir, config


def _cmd_markers(args: list[str]) -> None:
    if not args:
        sys.exit("usage: h5lens-corpus markers FILE [ARGS...]")
    work_dir, config = _prepare_work_dir()
    binary = ensure_h5markers(work_dir)
    file_arg, extra_args = args[0], args[1:]
    if file_arg.startswith("-"):
        cmd = [str(binary), file_arg, *extra_args]
    else:
        file_path = resolve_h5_path(
            file_arg,
            work_dir,
            materialize_corpus=lambda: ensure_corpus(work_dir, config),
        )
        cmd = [str(binary), *extra_args, str(file_path)]
    sys.exit(subprocess.run(cmd).returncode)


def _cmd_libhdf5_probe(args: list[str]) -> None:
    if not args:
        sys.exit("usage: h5lens-corpus libhdf5-probe FILE [ARGS...]")
    work_dir, config = _prepare_work_dir()
    probe_tool = work_dir / "h5policy" / "tools" / "h5policy-probe"
    file_arg = args[0]
    requested_version, extra_args = _extract_hdf5_version(args[1:])
    if file_arg.startswith("-"):
        cmd = [sys.executable, str(probe_tool), file_arg, *extra_args]
    else:
        file_path = resolve_h5_path(
            file_arg,
            work_dir,
            materialize_corpus=lambda: ensure_corpus(work_dir, config),
        )
        forwarded = list(extra_args)
        if not _has_flag(forwarded, "--hdf5-bindir"):
            version = requested_version or latest_hdf5_version()
            prefix = build_hdf5.build(build_hdf5.release(version))
            forwarded.extend(["--hdf5-bindir", str(prefix / "bin")])
        cmd = [sys.executable, str(probe_tool), str(file_path), *forwarded]
    sys.exit(subprocess.run(cmd).returncode)


def _cmd_policy(args: list[str]) -> None:
    if not args:
        sys.exit("usage: h5lens-corpus policy FILE [ARGS...]")
    work_dir, config = _prepare_work_dir()
    policy_tool = work_dir / "h5policy" / "tools" / "h5policy"
    file_arg, extra_args = args[0], args[1:]
    if file_arg.startswith("-"):
        if not _is_help_only([file_arg, *extra_args]):
            _require_poke()
        cmd = [str(policy_tool), file_arg, *extra_args]
    else:
        _require_poke()
        file_path = resolve_h5_path(
            file_arg,
            work_dir,
            materialize_corpus=lambda: ensure_corpus(work_dir, config),
        )
        policy_args = list(extra_args)
        if not _has_flag(policy_args, "--profile"):
            policy_args = ["--profile", "untrusted-strict", *policy_args]
        cmd = [str(policy_tool), *policy_args, str(file_path)]
    sys.exit(subprocess.run(cmd).returncode)


def _cmd_explain(args: list[str]) -> None:
    if not args:
        sys.exit("usage: h5lens-corpus explain FILE [ARGS...]")
    work_dir, config = _prepare_work_dir()
    explain_tool = work_dir / "h5explain" / "tools" / "h5explain"
    file_arg, extra_args = args[0], args[1:]
    if file_arg.startswith("-"):
        if not _is_help_only([file_arg, *extra_args]):
            _require_poke()
        cmd = [str(explain_tool), file_arg, *extra_args]
    else:
        _require_poke()
        file_path = resolve_h5_path(
            file_arg,
            work_dir,
            materialize_corpus=lambda: ensure_corpus(work_dir, config),
        )
        option_args, offset_args = _split_explain_args(extra_args)
        cmd = [str(explain_tool), *option_args, str(file_path), *offset_args]
    sys.exit(subprocess.run(cmd).returncode)


def _cmd_diff(args: list[str]) -> None:
    work_dir, config = _prepare_work_dir()
    diff_tool = work_dir / "h5policy" / "tools" / "h5policy-diff"
    requested_version, remaining = _extract_hdf5_version(args)
    if _is_help_only(remaining):
        sys.exit(_run_h5lens_python_tool(diff_tool, config.h5py_version, remaining))
    _require_poke()
    rewritten = _rewrite_diff_args(
        remaining,
        work_dir,
        materialize_corpus=lambda: ensure_corpus(work_dir, config),
    )
    if not _has_flag(rewritten, "--hdf5-bindir"):
        version = requested_version or latest_hdf5_version()
        prefix = build_hdf5.build(build_hdf5.release(version))
        rewritten = ["--hdf5-bindir", str(prefix / "bin"), *rewritten]
    sys.exit(_run_h5lens_python_tool(diff_tool, config.h5py_version, rewritten))


def _cmd_mutate(args: list[str]) -> None:
    work_dir, config = _prepare_work_dir()
    mutate_tool = work_dir / "h5policy" / "tools" / "h5mutate"
    if _is_help_only(args):
        sys.exit(_run_h5lens_python_tool(mutate_tool, config.h5py_version, args))
    if "--verify" in args:
        _require_poke()
    rewritten = _rewrite_mutate_args(
        args,
        work_dir,
        materialize_corpus=lambda: ensure_corpus(work_dir, config),
    )
    sys.exit(_run_h5lens_python_tool(mutate_tool, config.h5py_version, rewritten))


def main(argv: list[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] not in SUBCOMMANDS:
        if raw_args and raw_args[0] in ("-h", "--help"):
            print(
                "usage: h5lens-corpus "
                "{fetch,corpus,sweep,compare,info,markers,libhdf5-probe,policy,explain,diff,mutate}"
                " [ARGS...]"
            )
            return
        _cmd_sweep(raw_args)
        return

    subcommand, rest = raw_args[0], raw_args[1:]
    handlers: dict[str, Callable[[list[str]], None]] = {
        "fetch": _cmd_fetch,
        "corpus": _cmd_corpus,
        "sweep": _cmd_sweep,
        "compare": _cmd_compare,
        "info": _cmd_info,
        "markers": _cmd_markers,
        "libhdf5-probe": _cmd_libhdf5_probe,
        "policy": _cmd_policy,
        "explain": _cmd_explain,
        "diff": _cmd_diff,
        "mutate": _cmd_mutate,
    }
    handlers[subcommand](rest)
