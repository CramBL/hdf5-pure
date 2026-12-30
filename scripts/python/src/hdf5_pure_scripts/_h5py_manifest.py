from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

FNV1A_64_OFFSET_BASIS = 0xCBF29CE484222325
FNV1A_64_PRIME = 0x00000100000001B3
FNV1A_64_MASK = 0xFFFFFFFFFFFFFFFF


def fnv1a64_hex(data: bytes) -> str:
    digest = FNV1A_64_OFFSET_BASIS
    for byte in data:
        digest ^= byte
        digest = (digest * FNV1A_64_PRIME) & FNV1A_64_MASK
    return f"{digest:016x}"


def _join_path(parent: str, child: str) -> str:
    return f"/{child}" if parent == "/" else f"{parent}/{child}"


def _read_strings(dataset: h5py.Dataset) -> list[str]:
    values = dataset.asstr()[()]
    if dataset.shape == ():
        return [str(values)]
    return [str(item) for item in np.asarray(values, order="C").reshape(-1)]


def _inspect_dataset(
    dataset: h5py.Dataset,
    path: str,
    max_dataset_read_bytes: int,
    max_vlen_elements: int,
) -> dict[str, Any]:
    shape = None if dataset.shape is None else [int(dim) for dim in dataset.shape]
    attrs = sorted(dataset.attrs.keys())
    dtype = dataset.dtype
    str_info = h5py.check_string_dtype(dtype)
    vlen_info = h5py.check_vlen_dtype(dtype)
    ref_info = h5py.check_ref_dtype(dtype)

    raw_len: int | None = None
    raw_fnv1a64: str | None = None
    strings: list[str] | None = None

    if dataset.shape is None:
        if str_info is not None and str_info.length is None:
            strings = []
        elif vlen_info is None and ref_info is None and not dtype.hasobject:
            raw_len = 0
            raw_fnv1a64 = fnv1a64_hex(b"")
            if str_info is not None:
                strings = []
    elif str_info is not None and str_info.length is None:
        if int(dataset.size) <= max_vlen_elements:
            decoded = _read_strings(dataset)
            payload_bytes = sum(len(item.encode("utf-8")) for item in decoded)
            if payload_bytes <= max_dataset_read_bytes:
                strings = decoded
    elif vlen_info is None and ref_info is None and not dtype.hasobject:
        nbytes = int(dataset.size) * int(dtype.itemsize)
        if nbytes <= max_dataset_read_bytes:
            if str_info is not None:
                strings = _read_strings(dataset)
                if dataset.id.get_type().get_strpad() == h5py.h5t.STR_NULLPAD:
                    raw = np.asarray(dataset[()], dtype=dtype, order="C").tobytes()
                    raw_len = len(raw)
                    raw_fnv1a64 = fnv1a64_hex(raw)
            else:
                raw = np.asarray(dataset[()], dtype=dtype, order="C").tobytes()
                raw_len = len(raw)
                raw_fnv1a64 = fnv1a64_hex(raw)

    return {
        "path": path,
        "shape": shape,
        "attrs": attrs,
        "raw_len": raw_len,
        "raw_fnv1a64": raw_fnv1a64,
        "strings": strings,
    }


def inspect_file(
    file_path: Path,
    max_depth: int,
    max_dataset_read_bytes: int,
    max_vlen_elements: int,
) -> dict[str, Any]:
    try:
        with h5py.File(file_path, "r") as handle:
            groups: list[dict[str, Any]] = []
            datasets: list[dict[str, Any]] = []

            def walk(group: h5py.Group, group_path: str, depth: int) -> None:
                groups.append({"path": group_path, "attrs": sorted(group.attrs.keys())})
                for name in sorted(group.keys()):
                    link = group.get(name, getlink=True)
                    if not isinstance(link, h5py.HardLink):
                        continue
                    child_path = _join_path(group_path, name)
                    member = group[name]
                    if isinstance(member, h5py.Group):
                        if depth < max_depth:
                            walk(member, child_path, depth + 1)
                    elif isinstance(member, h5py.Dataset):
                        datasets.append(
                            _inspect_dataset(
                                member,
                                child_path,
                                max_dataset_read_bytes,
                                max_vlen_elements,
                            )
                        )

            walk(handle, "/", 0)
            groups.sort(key=lambda entry: entry["path"])
            datasets.sort(key=lambda entry: entry["path"])
            return {"status": "ok", "groups": groups, "datasets": datasets}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return {"status": "h5py_unsupported", "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    request = json.loads(sys.stdin.read())
    work_dir = Path(request["work_dir"])
    paths: list[str] = request["paths"]
    max_depth = int(request["max_depth"])
    max_dataset_read_bytes = int(request["max_dataset_read_bytes"])
    max_vlen_elements = int(request["max_vlen_elements"])

    results = {
        rel_path: inspect_file(
            work_dir / rel_path,
            max_depth,
            max_dataset_read_bytes,
            max_vlen_elements,
        )
        for rel_path in paths
    }
    sys.stdout.write(json.dumps(results))


if __name__ == "__main__":
    main()
