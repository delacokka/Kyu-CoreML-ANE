#!/usr/bin/env python3
"""Parity check: Core ML MLProgram FP16 vs ONNX Runtime CPU FP16.

For every supported model and 1080p/720p fixture, runs the compiled .mlmodelc
(with CPU_AND_NE) and the source ONNX (CPUExecutionProvider) and reports
PSNR / MAE / max-abs in fp16 output space (data range 1.0).

Inputs:
  benchmarks/inputs/frame_1080p_fp16.bin  (1x3x1080x1920 raw fp16 NCHW)
  benchmarks/inputs/frame_720p_fp16.bin   (1x3x720x1280  raw fp16 NCHW)
These are not committed (see benchmarks/inputs/README.md for provenance/SHA).
The script also checks deterministic uniform/smooth synthetic 720p inputs.

Usage:
    python scripts/verify_parity.py [--models all|grainkyu_v2,...] [--json out.json]

Requirements: coremltools, onnxruntime, onnx, numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "models" / "raw"
CORE = ROOT / "models" / "coreml"
INPUTS = ROOT / "benchmarks" / "inputs"
OUT_JSON = ROOT / "benchmarks" / "parity.json"

MODELS = {
    "grainkyu_v1_mac": {"onnx": "Grainkyu_v1_Mac.onnx", "scale": 2},
    "grainkyu_restore_v1": {"onnx": "Grainkyu_Restore_v1_1x.onnx", "scale": 1},
    "grainkyu_v2": {"onnx": "Grainkyu_v2.onnx", "scale": 2},
    "grainkyu_v2_soft": {"onnx": "Grainkyu_v2_soft.onnx", "scale": 2},
    "grainkyu_v2_speed": {"onnx": "Grainkyu_v2_speed.onnx", "scale": 2},
}
FIXTURES = {
    "1920x1080": INPUTS / "frame_1080p_fp16.bin",
    "1280x720": INPUTS / "frame_720p_fp16.bin",
}
SIZES = {"1920x1080": (1920, 1080), "1280x720": (1280, 720)}
TH_PSNR, TH_MAE = 60.0, 1e-3


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metrics(a, b) -> dict:
    a = np.asarray(a, np.float32).astype(np.float64)
    b = np.asarray(b, np.float32).astype(np.float64)
    d = a - b
    mse = float(np.mean(d * d))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
    return {"psnr_db": round(psnr, 4), "mae": float(np.mean(np.abs(d))), "maxabs": float(np.max(np.abs(d)))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all", help="comma-separated model ids or 'all' (default)")
    ap.add_argument("--json", type=Path, default=OUT_JSON, help=f"output JSON (default: {OUT_JSON.relative_to(ROOT)})")
    args = ap.parse_args(argv)
    names = list(MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    for n in names:
        if n not in MODELS:
            raise SystemExit(f"unknown model {n!r}; expected {list(MODELS)}")
    for sz, p in FIXTURES.items():
        if not p.is_file():
            raise SystemExit(f"missing fixture {p}; see benchmarks/inputs/README.md")
    import coremltools as ct
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    results = {"thresholds": {"psnr_db": TH_PSNR, "mae": TH_MAE}, "checks": {}}
    for model in names:
        spec = MODELS[model]
        onnx_path = RAW / spec["onnx"]
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        for size, (w, h) in SIZES.items():
            fixture = FIXTURES[size]
            x = np.fromfile(fixture, dtype="<f2").reshape(1, 3, h, w)
            t0 = time.time()
            y_ort = np.asarray(sess.run(None, {inp_name: x})[0]).astype(np.float16)
            t_ort = time.time() - t0
            model_path = CORE / f"{model}_{size}.mlmodelc"
            if not model_path.is_dir():
                raise SystemExit(f"missing compiled model {model_path}; run scripts/convert.py --all")
            cm = ct.models.CompiledMLModel(str(model_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            t0 = time.time()
            y_cm = np.asarray(cm.predict({"rgb": x})["upscaled"])
            t_cm = time.time() - t0
            exp_shape = (1, 3, spec["scale"] * h, spec["scale"] * w)
            if tuple(y_cm.shape) != exp_shape or tuple(y_ort.shape) != exp_shape:
                raise SystemExit(f"bad output shape for {model} {size}: cm={y_cm.shape} ort={y_ort.shape} expected={exp_shape}")
            m = metrics(y_cm, y_ort)
            m.update({"passed": bool(m["psnr_db"] >= TH_PSNR and m["mae"] <= TH_MAE),
                      "output_shape": list(y_cm.shape), "fixture_sha256": sha_file(fixture),
                      "ort_s": round(t_ort, 2), "coreml_s": round(t_cm, 2)})
            key = f"{model}_{size}"
            results["checks"][key] = m
            print(f"{key:32s} PSNR {m['psnr_db']:6.2f} dB  MAE {m['mae']:.3e}  maxabs {m['maxabs']:.4f}  -> {'PASS' if m['passed'] else 'FAIL'}")

    # deterministic synthetic 720p inputs: uniform + smooth gradient
    rng = np.random.default_rng(1234)
    uniform = rng.random((1, 3, 720, 1280), dtype=np.float32).astype(np.float16)
    yy, xx = np.meshgrid(np.linspace(0, 1, 720, dtype=np.float32), np.linspace(0, 1, 1280, dtype=np.float32), indexing="ij")
    smooth = np.stack([yy, xx, (yy + xx) * 0.5], axis=0)[None].astype(np.float16)
    for model in names:
        if not model.startswith("grainkyu_v2"):
            continue
        spec = MODELS[model]
        sess = ort.InferenceSession(str(RAW / spec["onnx"]), so, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        cm = ct.models.CompiledMLModel(str(CORE / f"{model}_1280x720.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
        for kind, x in (("uniform", uniform), ("smooth", smooth)):
            y_ort = np.asarray(sess.run(None, {inp_name: x})[0]).astype(np.float16)
            y_cm = np.asarray(cm.predict({"rgb": x})["upscaled"])
            m = metrics(y_cm, y_ort)
            m.update({"passed": bool(m["psnr_db"] >= TH_PSNR and m["mae"] <= TH_MAE), "seed": 1234})
            key = f"{model}_1280x720_{kind}"
            results["checks"][key] = m
            print(f"{key:32s} PSNR {m['psnr_db']:6.2f} dB  MAE {m['mae']:.3e}  maxabs {m['maxabs']:.4f}  -> {'PASS' if m['passed'] else 'FAIL'}")
    results["all_passed"] = all(v["passed"] for v in results["checks"].values())
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"all_passed: {results['all_passed']} -> {args.json}")
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
