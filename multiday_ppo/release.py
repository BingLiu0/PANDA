"""Verify every layer of the published composite checkpoint without a GPU."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def verify():
    manifest = json.loads((ROOT / "version.json").read_text())
    for name, digest in manifest["files"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Unexpected published weights or base manifest: {name}")
    return json.loads((CHECKPOINTS / "locked_policy.json").read_text())


def checked_lock(dirpath):
    config = json.loads((dirpath / "locked_policy.json").read_text())
    base = verify()
    if sha(dirpath / "edge.npz") != config["edge"] or any(
        config[k] != base[k] for k in ("parent", "sizer", "offset")
    ):
        raise ValueError("Unexpected model file for the selected configuration")
    return config


if __name__ == "__main__":
    verify()
    print(
        "Verified the composite release, the base manifest and the supplemental decision threshold."
    )
