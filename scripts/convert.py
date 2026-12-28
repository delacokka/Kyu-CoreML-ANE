#!/usr/bin/env python3
"""Convert Grainkyu ONNX models to Core ML MLProgram (FP16, ANE) for fixed input sizes.

Models (official Kyu-model ONNX files, fetched by scripts/download_models.py):
  grainkyu_v1_mac      Grainkyu_v1_Mac.onnx        2x, 108,472 params   (3 blocks, F=40)
  grainkyu_restore_v1  Grainkyu_Restore_v1_1x.onnx 1x,  10,430 params  (restore, clip 0..1)
  grainkyu_v2          Grainkyu_v2.onnx            2x, 970,672 params  (8 blocks, F=64)
  grainkyu_v2_soft     Grainkyu_v2_soft.onnx       2x, 970,672 params  (same architecture as v2)
  grainkyu_v2_speed    Grainkyu_v2_speed.onnx      2x, 358,800 params  (5 blocks, F=48)

The converter builds an explicit MIL graph with coremltools.mil.Builder; weights are
copied bit-exact from the ONNX initializers (fp16). No TorchScript / ONNX fallback.
Each model is saved as models/coreml/<model>_<W>x<H>.mlpackage + .mlmodelc, with
provenance in models/coreml/export_meta.json.

Usage:
    python scripts/convert.py --model grainkyu_v2 --sizes 1920x1080 1280x720
    python scripts/convert.py --model grainkyu_v2_soft --sizes 1920x1080 1280x720
    python scripts/convert.py --all --sizes 1920x1080 1280x720
    python scripts/convert.py --model grainkyu_v1_mac --matrix

Requirements: coremltools, onnx, numpy; full Xcode for xcrun coremlcompiler (falls back
to coremltools compile_model). Model weights are MIT-licensed via Kyu-model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "models" / "raw"
OUT_DEFAULT = ROOT / "models" / "coreml"

TARGETS = {
    "macos14": ct.target.macOS14,
    "macos15": ct.target.macOS15,
    "ios17": ct.target.iOS17,
    "ios18": ct.target.iOS18,
}
INPUT_NAME = "rgb"
OUTPUT_NAME = "upscaled"
DEFAULT_SIZES = [(1920, 1080), (1280, 720)]
MATRIX_SIZES = [(1920, 1080), (1280, 720), (1920, 804), (1920, 800), (1920, 816), (1440, 1080),
                (960, 720), (640, 480), (854, 480), (960, 540), (1600, 900)]

# model ids
GRAINKYU_V1 = "grainkyu_v1_mac"
GRAINKYU_V1_ONNX = RAW / "Grainkyu_v1_Mac.onnx"
GRAINKYU_V1_PARAMS = 108472
GRAINKYU_V1_MACS_PER_PIXEL_540P = 108144
GRAINKYU_V1_BLOCKS = 3
GRAINKYU_V1_F = 40
GRAINKYU_V1_HEAD_OUT = 48

GRAINKYU_RESTORE = "grainkyu_restore_v1"
GRAINKYU_RESTORE_ONNX = RAW / "Grainkyu_Restore_v1_1x.onnx"
GRAINKYU_RESTORE_PARAMS = 10430
GRAINKYU_RESTORE_MACS_PER_PIXEL_540P = 10368

GRAINKYU_V2 = "grainkyu_v2"
GRAINKYU_V2_ONNX = RAW / "Grainkyu_v2.onnx"
GRAINKYU_V2_PARAMS = 970672
GRAINKYU_V2_MACS_PER_PIXEL_540P = 968448
GRAINKYU_V2_BLOCKS = 8
GRAINKYU_V2_F = 64

GRAINKYU_V2_SOFT = "grainkyu_v2_soft"
GRAINKYU_V2_SOFT_ONNX = RAW / "Grainkyu_v2_soft.onnx"
# same architecture as v2 (verified by load_grainkyu_v2)
GRAINKYU_V2_SOFT_PARAMS = GRAINKYU_V2_PARAMS
GRAINKYU_V2_SOFT_MACS_PER_PIXEL_540P = GRAINKYU_V2_MACS_PER_PIXEL_540P
GRAINKYU_V2_SOFT_BLOCKS = GRAINKYU_V2_BLOCKS
GRAINKYU_V2_SOFT_F = GRAINKYU_V2_F

GRAINKYU_V2_SPEED = "grainkyu_v2_speed"
GRAINKYU_V2_SPEED_ONNX = RAW / "Grainkyu_v2_speed.onnx"
GRAINKYU_V2_SPEED_PARAMS = 358800
GRAINKYU_V2_SPEED_MACS_PER_PIXEL_540P = 357696
GRAINKYU_V2_SPEED_BLOCKS = 5
GRAINKYU_V2_SPEED_F = 48

MODELS = (GRAINKYU_V1, GRAINKYU_RESTORE, GRAINKYU_V2, GRAINKYU_V2_SOFT, GRAINKYU_V2_SPEED)
DEFAULT_MODEL = GRAINKYU_V2
MODEL_ALIASES = {"grainkyu_v1": GRAINKYU_V1, "restore": GRAINKYU_RESTORE, "v2": GRAINKYU_V2,
                 "v2_soft": GRAINKYU_V2_SOFT, "v2_speed": GRAINKYU_V2_SPEED}

GRAINKYU_V2_SPECS = {
    GRAINKYU_V2: (GRAINKYU_V2_ONNX, GRAINKYU_V2_PARAMS, GRAINKYU_V2_MACS_PER_PIXEL_540P, GRAINKYU_V2_BLOCKS, GRAINKYU_V2_F),
    GRAINKYU_V2_SOFT: (GRAINKYU_V2_SOFT_ONNX, GRAINKYU_V2_SOFT_PARAMS, GRAINKYU_V2_SOFT_MACS_PER_PIXEL_540P, GRAINKYU_V2_SOFT_BLOCKS, GRAINKYU_V2_SOFT_F),
    GRAINKYU_V2_SPEED: (GRAINKYU_V2_SPEED_ONNX, GRAINKYU_V2_SPEED_PARAMS, GRAINKYU_V2_SPEED_MACS_PER_PIXEL_540P, GRAINKYU_V2_SPEED_BLOCKS, GRAINKYU_V2_SPEED_F),
}
OUTPUT_SCALE = {GRAINKYU_V1: 2, GRAINKYU_RESTORE: 1, GRAINKYU_V2: 2, GRAINKYU_V2_SOFT: 2, GRAINKYU_V2_SPEED: 2}
ONNX_DEFAULTS = {
    GRAINKYU_V1: GRAINKYU_V1_ONNX,
    GRAINKYU_RESTORE: GRAINKYU_RESTORE_ONNX,
    GRAINKYU_V2: GRAINKYU_V2_ONNX,
    GRAINKYU_V2_SOFT: GRAINKYU_V2_SOFT_ONNX,
    GRAINKYU_V2_SPEED: GRAINKYU_V2_SPEED_ONNX,
}

# Converter structure/compile helper adapted from Aroha's MIT-licensed export.py
# (https://github.com/asashiki/aroha-anime-engine); the Grainkyu MIL graphs and
# weight mapping are our own. See THIRD_PARTY_NOTICES.md.
MIT_NOTE = ("Converter CLI/compile helper adapted from Aroha tools/glsl-to-coreml/export.py "
            "(MIT License, Copyright (c) 2026 asashiki, https://github.com/asashiki/aroha-anime-engine)")
OPS_CHECKED = {
    "pixel_unshuffle": "MIL pixel_unshuffle == ONNX CRD unshuffle(2) for v2 family; DCR SpaceToDepth models permute first-conv input channels",
    "pixel_shuffle": "MIL pixel_shuffle(4) == ONNX DepthToSpace(4, CRD); pixel_shuffle(2) == DepthToSpace(2, CRD)",
    "conv_pad": "pad_type='custom', pad=[1,1,1,1] == symmetric zero pad; 1x1 convs use valid",
}

FLOAT16 = 65552  # CoreML FeatureTypes ArrayFeatureType.FLOAT16


def normalize_model_name(name: str) -> str:
    key = str(name).strip().lower()
    if key in MODEL_ALIASES:
        key = MODEL_ALIASES[key]
    if key not in MODELS:
        raise argparse.ArgumentTypeError(f"unknown model {name!r}; expected one of {MODELS}")
    return key


def sha256_file(p) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


GRAINKYU_V1_KEYS = (["pack.weight", "stem.weight", "stem.bias"]
                    + [f"blocks.{i}.{x}.{k}" for i in range(GRAINKYU_V1_BLOCKS) for x in ("a", "b")
                       for k in ("weight", "bias")]
                    + ["head.weight", "head.bias"])


def parse_size(token: str) -> tuple[int, int]:
    """Parse WxH; requires W >= 64, H >= 64, W even, H even.

    (Originally W % 8 == 0 like Aroha; relaxed to any even width for the player size matrix, e.g.
    854x480.  MIL pixel_unshuffle/pixel_shuffle(2/4) only need even H/W; the 854x480 ANE plan is
    checked with ane_check (see results/tinynet_matrix.json).)
    """
    m = re.fullmatch(r"(\d+)x(\d+)", token.strip().lower())
    if not m:
        raise argparse.ArgumentTypeError(f"Invalid size '{token}', expected WxH (e.g. 1920x1080)")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64 or (w % 2) != 0 or (h % 2) != 0:
        raise argparse.ArgumentTypeError(f"Size {w}x{h} must be >=64x64 with even width and even height")
    return w, h


def normalize_model_name(name: str) -> str:
    """Map a --model value to its canonical name; accepts deprecated aliases (uc_tinynet_restore_1x)."""
    key = str(name).strip().lower()
    if key in MODEL_ALIASES:
        print(f"note: --model {key!r} is a deprecated alias for {MODEL_ALIASES[key]!r} "
              f"(restore model renamed; 01_UC_TinyNet_Restore_1x_FP16.onnx -> Grainkyu_Restore_v1_1x.onnx)",
              file=sys.stderr)
        key = MODEL_ALIASES[key]
    if key not in MODELS:
        raise argparse.ArgumentTypeError(f"unknown model {name!r}; expected one of {MODELS} "
                                         f"(alias: {sorted(MODEL_ALIASES)})")
    return key

MIT_NOTE = ("Adapted from Aroha tools/glsl-to-coreml (MIT License, Copyright (c) 2026 asashiki, "
            "https://github.com/asashiki/aroha-anime-engine)")
OPS_CHECKED = {
    "pixel_unshuffle": "MIL == torch.nn.functional.pixel_unshuffle (bit-exact, same channel order)",
    "pixel_shuffle": "MIL == torch.nn.functional.pixel_shuffle (bit-exact, same channel order); for "
                     "grainkyu_v1 pixel_shuffle(4) == ONNX DepthToSpace(blocksize=4, mode='CRD') "
                     "(confirmed numerically against ORT FP16 in verify.py)",
    "conv_pad": "pad_type='custom', pad=[1,1,1,1] == PyTorch/ONNX padding=1 (symmetric zero pad; "
                "identity/tap kernels exact); pack conv uses pad_type='valid' (2x2 stride 2, no bias)",
}


def compile_mlpackage(pkg_path: Path, out_dir: Path) -> Path:
    """Compile ``pkg_path`` (.mlpackage) into ``out_dir/<stem>.mlmodelc``.

    Uses ``xcrun coremlcompiler`` when available (full Xcode); otherwise falls back to
    ``ct.models.utils.compile_model`` (Command Line Tools-only macOS may lack coremlcompiler).
    Adapted from Aroha's ``compile_mlpackage`` (MIT License, Copyright (c) 2026 asashiki):
    compiles into a temp location, then atomically replaces the destination directory.
    """
    pkg_path = Path(pkg_path)
    out_dir = Path(out_dir)
    dst = out_dir / f"{pkg_path.stem}.mlmodelc"
    if subprocess.run(["xcrun", "-f", "coremlcompiler"], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode == 0:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(out_dir)], check=True)
        return dst
    compiled = Path(ct.models.utils.compile_model(str(pkg_path)))
    if compiled.resolve() == dst.resolve():
        return dst
    try:
        with TemporaryDirectory(dir=out_dir) as tmp:
            staged = Path(tmp) / "new"
            previous = Path(tmp) / "previous"
            shutil.copytree(compiled, staged)
            if dst.exists():
                if dst.is_symlink() or not (dst / "coremldata.bin").is_file():
                    raise FileExistsError(f"Refusing to replace a non-model directory: {dst}")
                dst.rename(previous)
            try:
                staged.rename(dst)
            except OSError:
                if previous.exists():
                    previous.rename(dst)
                raise
    finally:
        shutil.rmtree(compiled, ignore_errors=True)
    return dst


# --------------------------------------------------------------------------- #
# alt_prog_b3 (PyTorch)
# --------------------------------------------------------------------------- #


def load_grainkyu_v1(onnx_path=None):
    """Load fp16 initializers of the Grainkyu_V1 ONNX (pack/stem/3 blocks/head) as numpy arrays."""
    onnx_path = Path(onnx_path) if onnx_path is not None else GRAINKYU_V1_ONNX
    if not onnx_path.is_file():
        raise SystemExit(f"error: source ONNX not found: {onnx_path}")
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    missing = [k for k in GRAINKYU_V1_KEYS if k not in inits]
    if missing:
        raise SystemExit(f"error: {onnx_path} is missing expected initializers: {missing}")
    w = {k: np.ascontiguousarray(inits[k].astype(np.float16)) for k in GRAINKYU_V1_KEYS}
    if w["pack.weight"].shape != (12, 3, 2, 2) or w["stem.weight"].shape != (40, 12, 3, 3):
        raise SystemExit(f"error: unexpected Grainkyu_V1 shapes: pack {w['pack.weight'].shape}, stem {w['stem.weight'].shape}")
    params = int(sum(a.size for a in w.values()))
    if params != GRAINKYU_V1_PARAMS:
        raise SystemExit(f"error: Grainkyu_V1 param count {params} != {GRAINKYU_V1_PARAMS}")
    info = {
        "model": GRAINKYU_V1,
        "source": {"onnx": onnx_path.name, "path": str(onnx_path.resolve()), "sha256": sha256_file(onnx_path),
                   "ir_version": int(m.ir_version), "opset": [int(o.version) for o in m.opset_import],
                   "producer": m.producer_name},
        "weights": f"onnx fp16 initializers ({onnx_path.name} sha256:{sha256_file(onnx_path)[:16]})",
        "params": params,
        "params_breakdown": {"pack": 144, "stem": 40 * 12 * 9 + 40,
                             "blocks": GRAINKYU_V1_BLOCKS * 2 * (40 * 40 * 9 + 40),
                             "head": 48 * 40 * 9 + 48},
        "macs_per_pixel_540p": GRAINKYU_V1_MACS_PER_PIXEL_540P,
        "blocks": GRAINKYU_V1_BLOCKS, "F": GRAINKYU_V1_F, "head_out": GRAINKYU_V1_HEAD_OUT,
        "architecture": "pack Conv2x2 s2 3->12 (no bias) -> stem Conv3x3 12->40 + bias (NO ReLU) -> "
                        "3 x [A Conv3x3 40->40 + bias + ReLU; B Conv3x3 40->40 + bias; add residual] -> "
                        "head Conv3x3 40->48 + bias -> DepthToSpace(blocksize 4, CRD) -> RGB 2x",
        "num_weights": len(w),
    }
    return w, info


def build_program_grainkyu(w: dict, h: int, wd: int, opset):
    """grainkyu_v1 MIL program: rgb [1,3,h,wd] fp16 -> upscaled [1,3,2h,2wd] fp16.

    pack conv2x2 stride2 3->12 (valid, no bias) -> stem conv3x3 12->40 pad1 + bias (no ReLU) ->
    3 x [conv3x3 40->40 pad1 + bias + ReLU; conv3x3 40->40 pad1 + bias; add] ->
    head conv3x3 40->48 pad1 + bias -> pixel_shuffle(4) (== ONNX DepthToSpace CRD).
    """
    blocks = [(w[f"blocks.{i}.a.weight"], w[f"blocks.{i}.a.bias"],
               w[f"blocks.{i}.b.weight"], w[f"blocks.{i}.b.bias"]) for i in range(GRAINKYU_V1_BLOCKS)]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, h, wd), dtype=types.fp16)], opset_version=opset)
    def program(rgb):
        x = mb.conv(x=rgb, weight=w["pack.weight"], strides=[2, 2], pad_type="valid", name="pack")
        x = mb.conv(x=x, weight=w["stem.weight"], bias=w["stem.bias"], pad_type="custom", pad=[1, 1, 1, 1],
                    name="stem")
        for i, (wa, ba, wb, bb) in enumerate(blocks):
            a = mb.relu(x=mb.conv(x=x, weight=wa, bias=ba, pad_type="custom", pad=[1, 1, 1, 1],
                                  name=f"blk{i}_a"), name=f"blk{i}_relu")
            b = mb.conv(x=a, weight=wb, bias=bb, pad_type="custom", pad=[1, 1, 1, 1], name=f"blk{i}_b")
            x = mb.add(x=x, y=b, name=f"blk{i}_sum")
        x = mb.conv(x=x, weight=w["head.weight"], bias=w["head.bias"], pad_type="custom", pad=[1, 1, 1, 1],
                    name="head")
        return mb.pixel_shuffle(x=x, upscale_factor=4, name="upscaled")                   # 48 -> 3ch @2Hx2W

    return program


# --------------------------------------------------------------------------- #
# uc_tinynet_restore_1x + tinynet_grainkyu_b3f40 (ONNX; SpaceToDepth DCR input)
# --------------------------------------------------------------------------- #


def _onnx_inits(onnx_path):
    """Load all ONNX initializers as numpy arrays (fp16 kept as fp16)."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    return m, inits


def _require_ops(m, expected, onnx_path):
    ops = [n.op_type for n in m.graph.node]
    if ops != expected:
        raise SystemExit(f"error: unexpected ONNX graph in {onnx_path}: ops={ops[:8]}... "
                         f"(expected {expected[:8]}...)")


def dcr_to_crd_first_conv(W: np.ndarray) -> np.ndarray:
    """Permute the input channels of the first conv after SpaceToDepth(2, DCR) -> MIL pixel_unshuffle (CRD).

    ONNX SpaceToDepth(2, default DCR): z[sub*3 + c] = x[c, 2*y+ry, 2*x+rx], sub = ry*2 + rx.
    MIL pixel_unshuffle(2) (PyTorch/CRD order):   z[c*4 + sub] = x[c, 2*y+ry, 2*x+rx].
    So channel sub*3 + c of the ONNX order is channel c*4 + sub of the MIL order:
        W_mil[:, c*4 + sub, ky, kx] = W_onnx[:, sub*3 + c, ky, kx]      (biases unchanged).
    Pure permutation of fp16 weights (no rounding).
    """
    W = np.asarray(W)
    if W.ndim != 4 or W.shape[1] % 4 != 0:
        raise SystemExit(f"dcr_to_crd_first_conv: expected [O, 4*C, k, k] weight, got {W.shape}")
    c = W.shape[1] // 4
    out = np.empty_like(W)
    for cc in range(c):
        for sub in range(4):
            out[:, cc * 4 + sub] = W[:, sub * c + cc]
    return np.ascontiguousarray(out)


GRAINKYU_RESTORE_OPS = ["SpaceToDepth", "Conv", "Relu", "Conv", "Relu", "Conv", "DepthToSpace", "Clip"]
TINYNET_GRAINKYU_OPS = ["SpaceToDepth", "Conv", "Relu", "Conv", "Relu", "Conv", "Relu", "Conv"] + \
    ["Conv", "Relu", "Conv", "Add", "Conv", "Relu", "Conv", "Add", "Conv", "Relu", "Conv", "Add", "Conv",
     "DepthToSpace"]


def load_grainkyu_restore(onnx_path=None):
    """Load 01_UC_TinyNet_Restore_1x_FP16.onnx weights (first conv input channels permuted DCR->CRD)."""
    onnx_path = Path(onnx_path) if onnx_path is not None else GRAINKYU_RESTORE_ONNX
    if not onnx_path.is_file():
        raise SystemExit(f"error: source ONNX not found: {onnx_path}")
    m, inits = _onnx_inits(onnx_path)
    _require_ops(m, GRAINKYU_RESTORE_OPS, onnx_path)
    need = ["z0W", "z0B", "z1W", "z1B", "rgb_packedW", "rgb_packedB", "min", "max"]
    missing = [k for k in need if k not in inits]
    if missing:
        raise SystemExit(f"error: {onnx_path} is missing expected initializers: {missing}")
    w = {
        "z0.weight": dcr_to_crd_first_conv(inits["z0W"].astype(np.float16)),
        "z0.bias": np.ascontiguousarray(inits["z0B"].astype(np.float16)),
        "z1.weight": np.ascontiguousarray(inits["z1W"].astype(np.float16)),
        "z1.bias": np.ascontiguousarray(inits["z1B"].astype(np.float16)),
        "rgb.weight": np.ascontiguousarray(inits["rgb_packedW"].astype(np.float16)),
        "rgb.bias": np.ascontiguousarray(inits["rgb_packedB"].astype(np.float16)),
    }
    if w["z0.weight"].shape != (24, 12, 3, 3) or w["z1.weight"].shape != (24, 24, 3, 3) \
            or w["rgb.weight"].shape != (12, 24, 3, 3):
        raise SystemExit(f"error: unexpected restore conv shapes: {[w[k].shape for k in ('z0.weight','z1.weight','rgb.weight')]}")
    params = int(sum(a.size for a in inits.values()))
    if params != GRAINKYU_RESTORE_PARAMS:
        raise SystemExit(f"error: restore param count {params} != {GRAINKYU_RESTORE_PARAMS}")
    info = {
        "model": GRAINKYU_RESTORE,
        "source": {"onnx": onnx_path.name, "path": str(onnx_path.resolve()), "sha256": sha256_file(onnx_path),
                   "ir_version": int(m.ir_version), "opset": [int(o.version) for o in m.opset_import],
                   "producer": m.producer_name, "nodes": len(m.graph.node)},
        "weights": f"onnx fp16 initializers ({onnx_path.name} sha256:{sha256_file(onnx_path)[:16]})",
        "params": params,
        "params_breakdown": {"z0": 24 * 12 * 9 + 24, "z1": 24 * 24 * 9 + 24, "rgb_packed": 12 * 24 * 9 + 12,
                             "min/max": 2},
        "macs_per_pixel_540p": GRAINKYU_RESTORE_MACS_PER_PIXEL_540P,
        "output_scale": 1,
        "architecture": "SpaceToDepth(2, DCR) -> Conv3x3 12->24 + bias + ReLU -> Conv3x3 24->24 + bias + ReLU "
                        "-> Conv3x3 24->12 + bias -> DepthToSpace(2, CRD) -> Clip(min=0, max=1) -> RGB (1x)",
        "renamed_from": "uc_tinynet_restore_1x / ONNX 01_UC_TinyNet_Restore_1x_FP16.onnx (same weights, sha256 6bf5c6ca...)",
        "alias_models": ["uc_tinynet_restore_1x"],
        "clip": {"min": float(np.asarray(inits["min"], dtype=np.float32)),
                 "max": float(np.asarray(inits["max"], dtype=np.float32))},
        "input_channel_permutation": "first conv (z0W): W_mil[o, c*4+sub] = W_onnx[o, sub*3+c] "
                                     "(ONNX SpaceToDepth DCR -> MIL pixel_unshuffle CRD)",
    }
    return w, info


def build_program_grainkyu_restore(w: dict, h: int, wd: int, opset):
    """uc_tinynet_restore_1x MIL program: rgb [1,3,h,wd] fp16 -> upscaled [1,3,h,wd] fp16 (1x)."""
    clip_min = np.float16(w["clip_min"])
    clip_max = np.float16(w["clip_max"])

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, h, wd), dtype=types.fp16)], opset_version=opset)
    def program(rgb):
        x = mb.pixel_unshuffle(x=rgb, downscale_factor=np.uint32(2), name="unshuffle")
        x = mb.relu(x=mb.conv(x=x, weight=w["z0.weight"], bias=w["z0.bias"], pad_type="custom", pad=[1, 1, 1, 1],
                              name="z0"), name="z0_relu")
        x = mb.relu(x=mb.conv(x=x, weight=w["z1.weight"], bias=w["z1.bias"], pad_type="custom", pad=[1, 1, 1, 1],
                              name="z1"), name="z1_relu")
        x = mb.conv(x=x, weight=w["rgb.weight"], bias=w["rgb.bias"], pad_type="custom", pad=[1, 1, 1, 1],
                    name="rgb_packed")
        x = mb.pixel_shuffle(x=x, upscale_factor=2, name="d2s")          # DepthToSpace(2, CRD)
        return mb.clip(x=x, alpha=clip_min, beta=clip_max, name="upscaled")

    return program


def _onnx_helper_get(attr):
    import onnx
    return onnx.helper.get_attribute_value(attr)


def load_grainkyu_v2(onnx_path=None, model_name=None):
    """Load Grainkyu v2 / v2 Speed ONNX weights (fp16) and validate the v2 topology.

    Topology: CRD pixel-unshuffle (ONNX unmix: Transpose [0,1,3,5,2,4]) -> head Conv3x3 12->F
    (bias, NO ReLU) -> B x block [c1 Conv3x3+bias+ReLU, c2 Conv3x3+bias+ReLU, c3 Conv3x3+bias,
    att Conv1x1+bias, tanh(att), add(block_in, c3), mul(add, tanh)] -> concat [head, block(B-1)
    out, block0 out, block(B-1) c1 ReLU] (4F ch) -> fuse Conv1x1 4F->F -> to_pixel Conv3x3
    F->48 -> DepthToSpace(4, CRD).  v2: B=8, F=64; v2 speed: B=5, F=48.
    All convs are zero-pad-1 3x3 (or valid 1x1 for att/fuse); the ONNX unshuffle is CRD
    (channel order c*4+sub), which equals MIL ``pixel_unshuffle`` / PyTorch -> no channel
    permutation needed (unlike the DCR SpaceToDepth models).
    """
    model_name = model_name or GRAINKYU_V2
    onnx, exp_params, exp_macs, exp_blocks, exp_f = GRAINKYU_V2_SPECS[model_name]
    onnx_path = Path(onnx_path) if onnx_path is not None else onnx
    if not onnx_path.is_file():
        raise SystemExit(f"error: source ONNX not found: {onnx_path}")
    m, inits = _onnx_inits(onnx_path)
    # ---- structural validation of the ONNX graph (v2 family) ----
    nodes = list(m.graph.node)
    ops = [n.op_type for n in nodes]
    convs = [n for n in nodes if n.op_type == "Conv"]
    d2s = [n for n in nodes if n.op_type == "DepthToSpace"]
    concat = [n for n in nodes if n.op_type == "Concat"]
    if len(convs) != 4 * exp_blocks + 3:
        raise SystemExit(f"error: {onnx_path.name}: expected {4*exp_blocks+3} Conv nodes (v2 family, B={exp_blocks}), got {len(convs)}")
    if len(d2s) != 1 or int(d2s[0].attribute[0].i) != 4:
        raise SystemExit(f"error: {onnx_path.name}: expected one DepthToSpace(blocksize=4), got {[(n.op_type) for n in d2s]}")
    d2s_attrs = {a.name: _onnx_helper_get(a) for a in d2s[0].attribute}
    if d2s_attrs.get("mode", b"") not in (b"CRD", "CRD"):
        raise SystemExit(f"error: {onnx_path.name}: DepthToSpace mode must be CRD, got {d2s_attrs.get('mode')}")
    cat_axis1 = [n for n in concat if any(a.name == "axis" and a.i == 1 for a in n.attribute)]
    if len(cat_axis1) != 1 or len(cat_axis1[0].input) != 4:
        raise SystemExit(f"error: {onnx_path.name}: expected one Concat(axis=1) with 4 inputs, got {[len(n.input) for n in cat_axis1]}")
    # ---- weight table ----
    w = {
        "head.weight": np.ascontiguousarray(inits["model.head.weight"].astype(np.float16)),
        "head.bias": np.ascontiguousarray(inits["model.head.bias"].astype(np.float16)),
        "fuse.weight": np.ascontiguousarray(inits["model.fuse.weight"].astype(np.float16)),
        "fuse.bias": np.ascontiguousarray(inits["model.fuse.bias"].astype(np.float16)),
        "to_pixel.weight": np.ascontiguousarray(inits["model.to_pixel.weight"].astype(np.float16)),
        "to_pixel.bias": np.ascontiguousarray(inits["model.to_pixel.bias"].astype(np.float16)),
    }
    for i in range(exp_blocks):
        for name in ("c1", "c2", "c3", "att"):
            w[f"blocks.{i}.{name}.weight"] = np.ascontiguousarray(inits[f"model.blocks.{i}.{name}.weight"].astype(np.float16))
            w[f"blocks.{i}.{name}.bias"] = np.ascontiguousarray(inits[f"model.blocks.{i}.{name}.bias"].astype(np.float16))
    F = exp_f
    def shp(k): return tuple(w[k].shape)
    if shp("head.weight") != (F, 12, 3, 3) or shp("fuse.weight") != (F, 4 * F, 1, 1) or shp("to_pixel.weight") != (48, F, 3, 3):
        raise SystemExit(f"error: {onnx_path.name}: unexpected head/fuse/to_pixel shapes {shp('head.weight')} {shp('fuse.weight')} {shp('to_pixel.weight')}")
    for i in range(exp_blocks):
        nc = 4 if i == 0 else 3
        if shp(f"blocks.{i}.c1.weight") != (F, F, 3, 3) or shp(f"blocks.{i}.c2.weight") != (F, F, 3, 3) \
                or shp(f"blocks.{i}.c3.weight") != (F, F, 3, 3) or shp(f"blocks.{i}.att.weight") != (F, F, 1, 1):
            raise SystemExit(f"error: {onnx_path.name}: unexpected block {i} conv shapes")
    params = int(sum(a.size for k, a in inits.items() if not k.startswith("aji_unshuffle")))
    if params != exp_params:
        raise SystemExit(f"error: {onnx_path.name}: param count {params} != {exp_params}")
    macs = int(sum(int(inits[n.input[1]].shape[0]) * int(inits[n.input[1]].shape[1]) * int(inits[n.input[1]].shape[2]) * int(inits[n.input[1]].shape[3]) for n in convs))
    if macs != exp_macs:
        raise SystemExit(f"error: {onnx_path.name}: MAC/px {macs} != {exp_macs}")
    w["blocks_count"] = exp_blocks
    w["channels"] = F
    info = {
        "model": model_name,
        "source": {"onnx": onnx_path.name, "path": str(onnx_path.resolve()), "sha256": sha256_file(onnx_path),
                   "ir_version": int(m.ir_version), "opset": [int(o.version) for o in m.opset_import],
                   "producer": m.producer_name, "nodes": len(nodes)},
        "weights": f"onnx fp16 initializers ({onnx_path.name} sha256:{sha256_file(onnx_path)[:16]})",
        "params": params,
        "params_breakdown": {"head": F * 12 * 9 + F, "blocks": exp_blocks * (3 * (F * F * 9 + F) + (F * F + F)),
                             "fuse": F * 4 * F + F, "to_pixel": 48 * F * 9 + 48},
        "macs_per_pixel_540p": macs,
        "output_scale": 2,
        "architecture": f"CRD unshuffle(2) -> head Conv3x3 12->{F} + bias (NO ReLU) -> {exp_blocks} x [c1 Conv3x3 {F}->{F} + bias + ReLU, "
                        f"c2 Conv3x3 + bias + ReLU, c3 Conv3x3 + bias, att Conv1x1 + bias, tanh, add(block_in, c3), mul(add, tanh)] "
                        f"-> concat [head, last block out, block0 out, last c1 ReLU] ({4*F} ch) -> fuse Conv1x1 {4*F}->{F} -> "
                        f"to_pixel Conv3x3 {F}->48 + bias -> DepthToSpace(4, CRD) -> RGB 2x",
        "unshuffle": "ONNX aji_unshuffle = reshape/Transpose [0,1,3,5,2,4] = CRD (c*4+sub); equals MIL pixel_unshuffle(2) / "
                     "torch pixel_unshuffle -> no weight permutation (unlike the DCR SpaceToDepth models)",
        "blocks": exp_blocks, "channels": F,
    }
    return w, info


def build_program_grainkyu_v2(w: dict, h: int, wd: int, opset):
    """grainkyu_v2 / grainkyu_v2_speed MIL program: rgb [1,3,h,wd] fp16 -> upscaled [1,3,2h,2wd] fp16."""
    B = int(w["blocks_count"])
    block_names = ("c1", "c2", "c3", "att")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, h, wd), dtype=types.fp16)], opset_version=opset)
    def program(rgb):
        x = mb.pixel_unshuffle(x=rgb, downscale_factor=np.uint32(2), name="unshuffle")
        head = mb.conv(x=x, weight=w["head.weight"], bias=w["head.bias"], pad_type="custom", pad=[1, 1, 1, 1], name="head")
        x = head
        first_out = last_out = last_relu = None
        for i in range(B):
            c1 = mb.relu(x=mb.conv(x=x, weight=w[f"blocks.{i}.c1.weight"], bias=w[f"blocks.{i}.c1.bias"],
                                   pad_type="custom", pad=[1, 1, 1, 1], name=f"blk{i}_c1"), name=f"blk{i}_c1_relu")
            c2 = mb.relu(x=mb.conv(x=c1, weight=w[f"blocks.{i}.c2.weight"], bias=w[f"blocks.{i}.c2.bias"],
                                   pad_type="custom", pad=[1, 1, 1, 1], name=f"blk{i}_c2"), name=f"blk{i}_c2_relu")
            c3 = mb.conv(x=c2, weight=w[f"blocks.{i}.c3.weight"], bias=w[f"blocks.{i}.c3.bias"],
                         pad_type="custom", pad=[1, 1, 1, 1], name=f"blk{i}_c3")
            att = mb.tanh(x=mb.conv(x=c3, weight=w[f"blocks.{i}.att.weight"], bias=w[f"blocks.{i}.att.bias"],
                                    pad_type="valid", name=f"blk{i}_att"), name=f"blk{i}_tanh")
            s = mb.add(x=x, y=c3, name=f"blk{i}_add")
            x = mb.mul(x=s, y=att, name=f"blk{i}_block_out")
            if i == 0:
                first_out = x
            if i == B - 1:
                last_out = x
                last_relu = c1
        cat = mb.concat(values=[head, last_out, first_out, last_relu], axis=1, name="cat")
        fuse = mb.conv(x=cat, weight=w["fuse.weight"], bias=w["fuse.bias"], pad_type="valid", name="fuse")
        to_pixel = mb.conv(x=fuse, weight=w["to_pixel.weight"], bias=w["to_pixel.bias"],
                           pad_type="custom", pad=[1, 1, 1, 1], name="to_pixel")
        return mb.pixel_shuffle(x=to_pixel, upscale_factor=4, name="upscaled")

    return program


# --------------------------------------------------------------------------- #
# rtmosr_ul_2x (benchmark-only model; ONNX; 2x RTMoSR UltraLight)
# --------------------------------------------------------------------------- #


def convert_and_save(program, wd: int, h: int, model_name: str, out_dir: Path, target_key: str,
                     desc: str, out_scale: int = 2, pass_pipeline=None) -> dict:
    """Convert the MIL program, validate spec, save .mlpackage, compile .mlmodelc."""
    if model_name not in MODELS:
        raise SystemExit(f"error: unsupported model {model_name!r}; expected one of {MODELS}")
    t0 = time.perf_counter()
    opset = TARGETS[target_key]
    conv_kwargs = {}
    if pass_pipeline is not None:
        conv_kwargs["pass_pipeline"] = pass_pipeline
    cmodel = ct.convert(program, source="milinternal", convert_to="mlprogram", skip_model_load=True,
                        minimum_deployment_target=opset, compute_precision=ct.precision.FLOAT16, **conv_kwargs)
    spec = cmodel.get_spec().description
    if len(spec.input) != 1 or spec.input[0].name != INPUT_NAME:
        raise SystemExit(f"error: MIL input name {spec.input[0].name!r} != {INPUT_NAME!r}")
    if spec.output[0].name != OUTPUT_NAME:
        raise SystemExit(f"error: MIL output name {spec.output[0].name!r} != {OUTPUT_NAME!r}")
    in_t = spec.input[0].type.multiArrayType
    out_t = spec.output[0].type.multiArrayType
    if tuple(in_t.shape) != (1, 3, h, wd) or tuple(out_t.shape) != (1, 3, out_scale * h, out_scale * wd):
        raise SystemExit(f"error: unexpected MIL shapes in={tuple(in_t.shape)} out={tuple(out_t.shape)} "
                         f"(expected in (1,3,{h},{wd}) out (1,3,{out_scale*h},{out_scale*wd}))")
    if in_t.dataType != FLOAT16 or out_t.dataType != FLOAT16:
        raise SystemExit(f"error: expected float16 IO, got in={in_t.dataType} out={out_t.dataType}")
    cmodel.short_description = desc
    cmodel.author = "Kyu-CoreML-ANE"
    cmodel.license = "MIT (Kyu-CoreML-ANE); model weights MIT via Kyu-model (" + model_name + ")"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_{wd}x{h}"
    pkg_path = out_dir / f"{stem}.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    cmodel.save(str(pkg_path))
    mlmodelc = compile_mlpackage(pkg_path, out_dir)
    if not (mlmodelc / "coremldata.bin").is_file():
        raise SystemExit(f"error: compiled model missing coremldata.bin: {mlmodelc}")
    dt = time.perf_counter() - t0
    print(f"Built {mlmodelc} ({wd}x{h} -> {out_scale*wd}x{out_scale*h}, target={target_key}) [{dt:.1f}s]")
    return {"mlpackage": pkg_path.name, "mlmodelc": mlmodelc.name, "w": wd, "h": h,
            "input": INPUT_NAME, "input_shape": [1, 3, h, wd], "output": OUTPUT_NAME,
            "output_shape": [1, 3, out_scale * h, out_scale * wd], "dtype": "float16",
            "target": target_key, "seconds": round(dt, 2)}


def read_meta(models_dir: Path) -> dict:
    """Read export_meta.json into the multi-model layout ``{"models": {name: {...}}}`` (legacy
    flat single-model files are wrapped transparently)."""
    mp = Path(models_dir) / "export_meta.json"
    if not mp.is_file():
        return {"models": {}}
    meta = json.loads(mp.read_text())
    if "models" not in meta:
        if "sizes" in meta or "model" in meta:
            name = meta.get("model", DEFAULT_MODEL)
            legacy = {k: v for k, v in meta.items() if k != "sizes"}
            legacy["sizes"] = meta.get("sizes", {})
            meta = {"models": {name: legacy}}
        else:
            meta = {"models": {}}
    meta.setdefault("models", {})
    return meta


def _write_meta(out_dir: Path, model_name: str, entry: dict, info: dict, target_key: str) -> None:
    mp = out_dir / "export_meta.json"
    meta = read_meta(out_dir)
    models = meta["models"]
    mm = models.setdefault(model_name, {})
    sizes = dict(mm.get("sizes") or {})
    sizes[f"{entry['w']}x{entry['h']}"] = entry
    block = dict(info)
    block.update({
        "model": model_name,
        "target_default": target_key,
        "coremltools": ct.__version__,
        "converter": "Kyu-CoreML-ANE scripts/convert.py (MIL Builder; " + MIT_NOTE + ")",
        "ops_checked": OPS_CHECKED,
        "sizes": sizes,
    })
    mm.clear()
    mm.update(block)
    meta["models"] = models
    meta["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    mp.write_text(json.dumps(meta, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=normalize_model_name, choices=list(MODELS), default=None,
                    help="model to convert (default: grainkyu_v2); see --all")
    ap.add_argument("--all", action="store_true", help="convert all five Grainkyu models")
    ap.add_argument("--sizes", type=parse_size, nargs="+", default=None,
                    help="input WxH (default: 1920x1080 1280x720); W,H >=64 and even")
    ap.add_argument("--matrix", action="store_true",
                    help="export the 11 player resolutions (exclusive with --sizes)")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="output dir (default: models/coreml)")
    ap.add_argument("--onnx", default=None, help="override source ONNX path (single model only)")
    ap.add_argument("--target", choices=sorted(TARGETS), default="macos15",
                    help="Core ML deployment target (default macos15)")
    args = ap.parse_args(argv)
    if args.matrix and args.sizes:
        ap.error("--matrix and --sizes are mutually exclusive")
    if args.all and args.onnx:
        ap.error("--onnx cannot be combined with --all")
    if args.all and args.model:
        ap.error("use either --all or --model, not both")
    models = list(MODELS) if args.all else [args.model or DEFAULT_MODEL]
    sizes = list(MATRIX_SIZES) if args.matrix else (args.sizes or DEFAULT_SIZES)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model_name in models:
        onnx_path = Path(args.onnx) if args.onnx is not None else ONNX_DEFAULTS[model_name]
        if model_name == GRAINKYU_V1:
            w, info = load_grainkyu_v1(onnx_path)
            builder = build_program_grainkyu
        elif model_name == GRAINKYU_RESTORE:
            w, info = load_grainkyu_restore(onnx_path)
            w["clip_min"] = info["clip"]["min"]
            w["clip_max"] = info["clip"]["max"]
            builder = build_program_grainkyu_restore
        else:
            w, info = load_grainkyu_v2(onnx_path, model_name)
            builder = build_program_grainkyu_v2
        out_scale = OUTPUT_SCALE[model_name]
        print(f"model: {model_name} params={info['params']} macs/px@540p={info['macs_per_pixel_540p']} "
              f"source={info['source']['onnx']} sha256={info['source']['sha256'][:16]} out={out_scale}x", flush=True)
        for wd, h in sizes:
            program = builder(w, h, wd, TARGETS[args.target])
            entry = convert_and_save(program, wd, h, model_name, out_dir, args.target,
                                     f"{model_name} {wd}x{h} -> {out_scale*wd}x{out_scale*h} FP16 (ANE)",
                                     out_scale=out_scale)
            _write_meta(out_dir, model_name, entry, info, args.target)
    print(f"done: {out_dir}  (meta: {out_dir / 'export_meta.json'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
