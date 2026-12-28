#!/usr/bin/env python3
"""Generate deterministic synthetic fp16 NCHW benchmark fixtures.

Writes benchmarks/inputs/frame_1080p_fp16.bin and frame_720p_fp16.bin if they
are missing (or with --force). Our published benchmarks used F4-derived frames
with the SHA-256 values in benchmarks/inputs/README.md; synthetic fixtures give
the same model latency and can be used for parity checks too.

Usage:
    python scripts/make_inputs.py [--synthetic] [--force]

The generator is deterministic and synthetic by default; --synthetic is accepted
for clarity/compatibility with the docs.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmarks" / "inputs"


def make(h: int, w: int, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # smooth low-frequency base + fine texture, clipped to [0,1], fp16 NCHW
    yy, xx = np.meshgrid(np.linspace(0, 1, h, dtype=np.float32), np.linspace(0, 1, w, dtype=np.float32), indexing="ij")
    base = np.stack([0.5 + 0.25 * np.sin(6 * yy + 3 * xx),
                     0.5 + 0.25 * np.cos(4 * xx - 2 * yy),
                     0.5 + 0.20 * np.sin(5 * (xx + yy))], axis=0)
    noise = rng.normal(0.0, 0.02, size=(3, h, w)).astype(np.float32)
    x = np.clip(base + noise, 0.0, 1.0)[None].astype(np.float16)
    return np.ascontiguousarray(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true",
                    help="generate deterministic synthetic fixtures (default; accepted for compatibility)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, h, w in [("frame_1080p_fp16.bin", 1080, 1920), ("frame_720p_fp16.bin", 720, 1280)]:
        p = OUT / name
        if p.exists() and not args.force:
            print(f"ok   {p} (already present)")
            continue
        x = make(h, w)
        x.tofile(p)
        print(f"wrote {p} shape={x.shape} sha256={__import__('hashlib').sha256(p.read_bytes()).hexdigest()[:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
