import argparse
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from hdf5_pure_scripts import repo_root

STAMP_FILE = ".devtools-sha256"

TARGET_BY_HOST = {
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
    ("Linux", "amd64"): "x86_64-unknown-linux-gnu",
    ("Darwin", "arm64"): "aarch64-apple-darwin",
    ("Darwin", "aarch64"): "aarch64-apple-darwin",
    ("Windows", "amd64"): "x86_64-pc-windows-msvc",
    ("Windows", "x86_64"): "x86_64-pc-windows-msvc",
}


def host_target() -> str:
    system = platform.system()
    machine = platform.machine().lower()
    target = TARGET_BY_HOST.get((system, machine))
    if target is None:
        supported = ", ".join(dict.fromkeys(TARGET_BY_HOST.values()))
        sys.exit(f"unsupported host {system} {machine}; supported targets: {supported}")
    return target


def has_h5dump(prefix: Path) -> bool:
    return any((prefix / "bin" / name).is_file() for name in ("h5dump", "h5dump.exe"))


def install(prefix: Path, devtools: dict, entry: dict) -> None:
    version = entry["version"]
    target = host_target()
    sha256 = entry.get("sha256", {}).get(target)
    if not sha256:
        sys.exit(f"no sha256 digest for HDF5 {version} on {target}")

    stamp = prefix / STAMP_FILE
    if (
        stamp.is_file()
        and stamp.read_text(encoding="utf-8").strip() == sha256
        and has_h5dump(prefix)
    ):
        return

    archive_name = f"libhdf5-{version}-{target}.tar.gz"
    url = (
        f"https://github.com/{devtools['repository']}/releases/download/"
        f"{devtools['release']}/{archive_name}"
    )
    with tempfile.TemporaryDirectory(prefix=f"hdf5-{version}-") as tmp_dir:
        archive = Path(tmp_dir) / archive_name
        print(f"==> downloading {archive_name}")
        hasher = hashlib.sha256()
        try:
            request = Request(url, headers={"User-Agent": "hdf5-pure-scripts"})
            with urlopen(request, timeout=120) as response, archive.open("wb") as handle:
                while chunk := response.read(65536):
                    hasher.update(chunk)
                    handle.write(chunk)
        except URLError as error:
            sys.exit(f"failed to download {url}: {error}")

        digest = hasher.hexdigest()
        if digest != sha256:
            sys.exit(f"{archive_name}: sha256 {digest}, expected {sha256}")

        print(f"==> extracting {archive_name}")
        if prefix.exists():
            shutil.rmtree(prefix)
        prefix.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(prefix, filter="data")

    if not has_h5dump(prefix):
        sys.exit(f"the archive {archive_name} has no h5dump")
    stamp.write_text(f"{sha256}\n", encoding="utf-8")


def posix(path: Path) -> str:
    text = path.as_posix()
    if platform.system() == "Windows" and len(text) > 1 and text[1] == ":":
        return f"/{text[0].lower()}{text[2:]}"
    return text


def exports(prefix: Path) -> list[str]:
    lines = [f'export HDF5_DIR="{prefix.as_posix()}"']
    system = platform.system()
    if system == "Linux":
        lines.append(
            f'export LD_LIBRARY_PATH="{prefix}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"'
        )
    elif system == "Darwin":
        lines.append(
            f'export RUSTFLAGS="-C force-frame-pointers=yes -C link-args=-Wl,-rpath,{prefix}/lib"'
        )
    lines.append(f'export PATH="{posix(prefix / "bin")}:$PATH"')
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install a prebuilt HDF5 C library and its tools under tmp/hdf5."
    )
    parser.add_argument("version", nargs="?", help="a release series such as 1.14, or its release")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--env", action="store_true", help="print shell exports for the install")
    mode.add_argument("--feature", action="store_true", help="print the series' crosscheck feature")
    mode.add_argument("--list", action="store_true", help="print every release, one per line")
    parser.add_argument("--json", action="store_true", help="with --list, as a JSON array")
    arguments = parser.parse_args()

    if arguments.json and not arguments.list:
        parser.error("--json needs --list")

    root = repo_root()
    manifest = tomllib.loads((root / "scripts" / "hdf5-releases.toml").read_text(encoding="utf-8"))
    series = manifest["series"]

    if arguments.list:
        versions = [entry["version"] for entry in series.values()]
        print(json.dumps(versions) if arguments.json else "\n".join(versions))
        return
    if arguments.version is None:
        parser.error("a version is needed unless --list is given")

    entry = next(
        (item for key, item in series.items() if arguments.version in (key, item["version"])),
        None,
    )
    if entry is None:
        sys.exit(f"no HDF5 release {arguments.version!r} in scripts/hdf5-releases.toml")
    if arguments.feature:
        print(entry["feature"])
        return

    prefix = root / "tmp" / "hdf5" / entry["version"]
    if arguments.env:
        if not has_h5dump(prefix):
            sys.exit(
                f"no installation under {prefix}: "
                f"run `just interop::hdf5-install {entry['version']}` first"
            )
        print("\n".join(exports(prefix)))
        return

    sys.stdout.reconfigure(line_buffering=True)
    install(prefix, manifest["devtools"], entry)
    print(f"==> HDF5 {entry['version']} under {prefix}")
