"""Identify the dataset files packaged into one immutable service image."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path


def dataset_snapshot_id(directories: Mapping[str, Path], files: Mapping[str, Path], metadata: str = "") -> str:
    fingerprint = hashlib.sha256(b"dataset-snapshot-v1\n")
    fingerprint.update(json.dumps({"metadata": metadata}).encode() + b"\n")
    entries = dict(files)
    for name, directory in directories.items():
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory is unavailable: {directory}")
        for path in directory.rglob("*"):
            relative = path.relative_to(directory)
            if ".git" in relative.parts or "__pycache__" in relative.parts:
                continue
            if path.is_symlink():
                raise ValueError(f"Dataset snapshots cannot contain symbolic links: {path}")
            if path.is_file():
                entries[f"{name}/{relative.as_posix()}"] = path
    for name, path in sorted(entries.items()):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        fingerprint.update(json.dumps([name, path.stat().st_mode & 0o111, digest]).encode() + b"\n")
    return f"sha256:{fingerprint.hexdigest()}"
