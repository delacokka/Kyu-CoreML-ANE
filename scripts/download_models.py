#!/usr/bin/env python3
"""Download Grainkyu ONNX models from the public Kyu-model GitHub releases.

Weights are NOT stored in this repository. This script fetches the official
ONNX files from https://github.com/delacokka/Kyu-model, verifies their SHA-256
and writes them to models/raw/ (gitignored).

Usage:
    python scripts/download_models.py            # all five models
    python scripts/download_models.py grainkyu_v2 grainkyu_v2_speed
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "models" / "raw"
BASE = "https://github.com/delacokka/Kyu-model/releases/download"

MODELS = {
    "grainkyu_v1_mac": {
        "file": "Grainkyu_v1_Mac.onnx",
        "url": f"{BASE}/v1-mac/Grainkyu_v1_Mac.onnx",
        "sha256": "8f74b2cd543005ad2c17793b560e940813c5fb85e2233f4cc38d8c1caa6e1a71",
        "size": 220066,
    },
    "grainkyu_restore_v1": {
        "file": "Grainkyu_Restore_v1_1x.onnx",
        "url": f"{BASE}/v1-mac/Grainkyu_Restore_v1_1x.onnx",
        "sha256": "b8f06545092920526971e5cfe907d934520968bfe254b2ba8e0b58dd69ac56bc",
        "size": 21583,
    },
    "grainkyu_v2": {
        "file": "Grainkyu_v2.onnx",
        "url": f"{BASE}/v2/Grainkyu_v2.onnx",
        "sha256": "695aa9f85f247447540366efe5961a3c173456d42f6c66493a3783cb168dc0f6",
        "size": 1975263,
    },
    "grainkyu_v2_soft": {
        "file": "Grainkyu_v2_soft.onnx",
        "url": f"{BASE}/v2/Grainkyu_v2_soft.onnx",
        "sha256": "3e9f8e480e0521a3b49b35a8719534f8748f39a83da080170a4caa1721fcc5e2",
        "size": 1962807,
    },
    "grainkyu_v2_speed": {
        "file": "Grainkyu_v2_speed.onnx",
        "url": f"{BASE}/v2/Grainkyu_v2_speed.onnx",
        "sha256": "caddf6a12e7b0e6b8139a3a595e07194ccc5f72fde052277adb4525336829c14",
        "size": 732048,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, out_dir: Path, force: bool = False) -> Path:
    spec = MODELS[name]
    dst = out_dir / spec["file"]
    if dst.is_file() and not force and sha256_file(dst) == spec["sha256"]:
        print(f"ok   {name}: {dst} (already present)")
        return dst
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"get  {name}: {spec['url']} -> {dst}")
    req = urllib.request.Request(spec["url"], headers={"User-Agent": "Kyu-CoreML-ANE/download_models"})
    with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    got = sha256_file(tmp)
    if got != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"error: SHA-256 mismatch for {name}: got {got}, expected {spec['sha256']}")
    if tmp.stat().st_size != spec["size"]:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"error: size mismatch for {name}: got {tmp.stat().st_size}, expected {spec['size']}")
    tmp.replace(dst)
    print(f"ok   {name}: sha256={got[:16]}… size={dst.stat().st_size}")
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", choices=sorted(MODELS), metavar="MODEL",
                    help=f"models to download (default: all): {', '.join(MODELS)}")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default: models/raw)")
    ap.add_argument("--force", action="store_true", help="re-download even if the hash matches")
    args = ap.parse_args(argv)
    names = args.models or list(MODELS)
    for name in names:
        download(name, args.out, args.force)
    print(f"done: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
