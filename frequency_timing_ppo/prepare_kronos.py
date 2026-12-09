"""Fetch the two pinned upstream Kronos weights and verify their contents."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent / "pretrained"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(check_only):
    for folder in sorted(ROOT.iterdir()):
        if not folder.is_dir():
            continue
        spec = json.loads((folder / "provenance.json").read_text())
        for name, expected in spec["sha256"].items():
            dest = folder / name
            if dest.is_file() and digest(dest) == expected:
                print("OK", folder.name, name)
                continue
            if check_only or name == "config.json":
                raise ValueError(f"Missing or incorrect file: {dest}")
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(spec["repo"], name, revision=spec["revision"])
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                copyfile(cached, staged)
                if digest(staged) != expected:
                    raise ValueError(f"Unexpected checksum for {spec['repo']}/{name}")
                staged.replace(dest)
            finally:
                staged.unlink(missing_ok=True)
            print("OK", folder.name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify local files offline")
    prepare(parser.parse_args().check)
