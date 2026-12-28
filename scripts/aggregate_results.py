#!/usr/bin/env python3
"""Aggregate raw bench JSONs + parity into benchmarks/results.json.

Expected raw layout (written by the benchmark commands in docs/benchmarks.md):
  benchmarks/raw/v2/<model>_<size>_baseline_r{1,2,3}.json   (v2 / v2_speed)
  benchmarks/raw/v2/<model>_<size>_fast_cold_r1.json
  benchmarks/raw/v2/<model>_<size>_fast_r{1,2,3}.json
  benchmarks/raw/v1/<model>_<size>_baseline_r{1,2,3}.json   (v1_mac / restore)
  benchmarks/raw/v1/<model>_<size>_fast_cold_r1.json
  benchmarks/raw/v1/<model>_<size>_fast_r{1,2,3}.json
  benchmarks/raw/plan/<model>_720p.log
  benchmarks/raw/host.json                                  (optional environment record)
  /tmp/kyu_fresh_out/<model>_<size>_{base,fast}.bin         (optional output dumps)

The aggregator computes medians, cold/warm loads, output hashes, parity and ANE
plan counts. Output dumps are only used for hash comparison and are never
committed.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "benchmarks" / "raw"
OUT = ROOT / "benchmarks" / "results.json"
OUT_DUMPS = Path(os.environ.get("KYU_BENCH_OUT", "/tmp/kyu_fresh_out"))

MODELS = {
    "grainkyu_v1_mac": {"file": "Grainkyu_v1_Mac.onnx", "params": 108472, "macs_per_px_540p": 108144,
                        "architecture": "pack Conv2x2 s2 3->12 -> stem Conv3x3 12->40 -> 3x[Conv3x3 40->40+ReLU, Conv3x3 40->40, add] -> head Conv3x3 40->48 -> DepthToSpace(4, CRD) -> 2x",
                        "blocks": 3, "channels": 40, "scale": 2, "conv_ops": 16},
    "grainkyu_restore_v1": {"file": "Grainkyu_Restore_v1_1x.onnx", "params": 10430, "macs_per_px_540p": 10368,
                            "architecture": "SpaceToDepth(2) -> 3 conv 12->24->24->12 with ReLU -> DepthToSpace(2, CRD) -> Clip(0,1) -> 1x",
                            "blocks": 0, "channels": 24, "scale": 1, "conv_ops": 8},
    "grainkyu_v2": {"file": "Grainkyu_v2.onnx", "params": 970672, "macs_per_px_540p": 968448,
                    "architecture": "CRD unshuffle(2) -> head Conv3x3 12->64 -> 8x[SPAN block: c1/c2/c3 Conv3x3 + att Conv1x1 + tanh gating] -> concat 4x64 -> fuse Conv1x1 -> to_pixel Conv3x3 64->48 -> DepthToSpace(4, CRD) -> 2x",
                    "blocks": 8, "channels": 64, "scale": 2, "conv_ops": 35},
    "grainkyu_v2_soft": {"file": "Grainkyu_v2_soft.onnx", "params": 970672, "macs_per_px_540p": 968448,
                         "architecture": "identical architecture to Grainkyu_v2 (same params/MACs/blocks; different training/weights)",
                         "blocks": 8, "channels": 64, "scale": 2, "conv_ops": 35},
    "grainkyu_v2_speed": {"file": "Grainkyu_v2_speed.onnx", "params": 358800, "macs_per_px_540p": 357696,
                          "architecture": "CRD unshuffle(2) -> head Conv3x3 12->48 -> 5x[SPAN block c1/c2/c3 + att + tanh] -> concat 4x48 -> fuse Conv1x1 -> to_pixel Conv3x3 48->48 -> DepthToSpace(4, CRD) -> 2x",
                          "blocks": 5, "channels": 48, "scale": 2, "conv_ops": 23},
}
SIZES = ("1920x1080", "1280x720")


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def collect(pattern: str):
    files = sorted(glob.glob(str(ROOT / pattern)))
    docs = [load_json(Path(p)) for p in files]
    docs = [d for d in docs if d and "median_ms" in d]
    if not docs:
        return None, [], [], []
    values = [d["median_ms"] for d in docs]
    loads = [d.get("load_ms", 0.0) for d in docs]
    return round(statistics.median(values), 3), [round(v, 3) for v in values], loads, files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def output_meta(model: str, size: str):
    base = OUT_DUMPS / f"{model}_{size}_base.bin"
    fast = OUT_DUMPS / f"{model}_{size}_fast.bin"
    if not (base.is_file() and fast.is_file()):
        return None
    hb, hf = sha256_file(base), sha256_file(fast)
    return {"baseline_sha256": hb, "fastpred_sha256": hf, "bit_exact": hb == hf}


def main():
    host = {
        "chip": "Apple M5 (MacBook Pro Mac17,2)",
        "memory_gb": 16,
        "os": "macOS 27.2.1 (26B131)",
        "coremltools": "9.0",
        "power": "AC",
        "date": "2026-12-28",
    }
    host_path = RAW / "host.json"
    if host_path.is_file():
        host.update(load_json(host_path) or {})
    res = {
        "host": host,
        "method": {
            "model_only": "Swift harness (same source as tools/kyu-bench.swift; the research build is named bench): Core ML MLModel.prediction, preallocated fp16 input; 6 warmup + 20 timed iterations; per-frame median; medians of 3 separate processes for every model/size",
            "baseline": "computeUnits=cpuAndNeuralEngine, regular MLMultiArray I/O, no fastPrediction hints",
            "optimized": "computeUnits=cpuAndNeuralEngine + MLOptimizationHints.specializationStrategy=.fastPrediction + IOSurface/CVPixelBuffer-backed input/output MLMultiArrays + outputBackings",
            "cold_and_warm": "cold = first fastPrediction load in a fresh bench cache (cache moved away before the session); warm = subsequent loads in the same session; baseline load is from the first baseline process",
            "inputs": {
                "1920x1080": "benchmarks/inputs/frame_1080p_fp16.bin sha256 e48c9152cd68258d873cf797aeec19663933fb41c135cafef625aa0dee938efb",
                "1280x720": "benchmarks/inputs/frame_720p_fp16.bin sha256 d00597ea42413261adb7348317f17da5a39f0ee891de9097cf5ad4e5b5fb9afa",
            },
            "note": "All numbers are model-only. Cold specialization is one-time per model path + executable + OS build + ANE target; warm loads are ~13-17 ms. Absolute timings vary with shared-host load/thermal state; baseline and optimized pairs were measured in the same session.",
        },
        "models": {},
        "parity": {},
        "ane_plan": {},
    }
    parity_path = ROOT / "benchmarks" / "parity.json"
    parity = load_json(parity_path) or {"checks": {}}
    res["parity"] = {"all_passed": parity.get("all_passed"), "thresholds": parity.get("thresholds")}
    for name, meta in MODELS.items():
        entry = dict(meta)
        entry["parity"] = {k: v for k, v in parity["checks"].items() if re.match(rf"^{re.escape(name)}_(1920x1080|1280x720)(_|$)", k)}
        entry["outputs_bit_exact_fast_vs_baseline"] = None
        entry["output_sha256_fastpred_equals_baseline"] = None
        if name == "grainkyu_v2_soft":
            entry["benchmark"] = {"note": "same architecture/params/MACs/ops as grainkyu_v2 (verified); speed results taken from grainkyu_v2 per project request; ane_plan and parity measured independently"}
        else:
            family = "v2" if name.startswith("grainkyu_v2") else "v1"
            for size in SIZES:
                bmed, bruns, bloads, _ = collect(f"benchmarks/raw/{family}/{name}_{size}_baseline_r*.json")
                fmed, fruns, floads, _ = collect(f"benchmarks/raw/{family}/{name}_{size}_fast_r*.json")
                cold = load_json(ROOT / f"benchmarks/raw/{family}/{name}_{size}_fast_cold_r1.json")
                if bmed and fmed:
                    entry.setdefault("benchmark", {})[size] = {
                        "baseline_ms": bmed,
                        "baseline_runs_ms": bruns,
                        "baseline_fps": round(1000 / bmed, 2),
                        "fastpred_ms": fmed,
                        "fastpred_runs_ms": fruns,
                        "fastpred_fps": round(1000 / fmed, 2),
                        "speedup": round(bmed / fmed, 3),
                        "cold_load_ms_fastpred": round(cold["load_ms"], 1) if cold and "load_ms" in cold else None,
                        "warm_load_ms": round(statistics.median(floads), 2) if floads else None,
                        "baseline_load_ms": round(bloads[0], 1) if bloads else None,
                    }
            out_meta = {}
            for size in SIZES:
                om = output_meta(name, size)
                if om:
                    out_meta[size] = om
            if out_meta:
                entry["outputs_bit_exact_fast_vs_baseline"] = {s: out_meta[s]["bit_exact"] for s in out_meta}
                entry["output_sha256_fastpred_equals_baseline"] = {s: out_meta[s]["fastpred_sha256"] for s in out_meta}
                entry["output_sha256_baseline"] = {s: out_meta[s]["baseline_sha256"] for s in out_meta}
        plan = ROOT / "benchmarks" / "raw" / "plan" / f"{name}_720p.log"
        if plan.is_file():
            txt = plan.read_text(errors="replace")
            m = re.search(r"PLAN_SUMMARY,total=(\d+),ane_preferred=(\d+)", txt)
            if m:
                entry["ane_plan"] = {"total_ops": int(m.group(1)), "ane_preferred": int(m.group(2)), "non_ane": int(m.group(1)) - int(m.group(2))}
        res["models"][name] = entry
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {OUT}")
    for name, e in res["models"].items():
        b = e.get("benchmark")
        if isinstance(b, dict) and "1920x1080" in b:
            x, y = b["1920x1080"], b["1280x720"]
            print(f"{name:22s} 1080p: {x['baseline_ms']} -> {x['fastpred_ms']} ({x['speedup']}x)  "
                  f"720p: {y['baseline_ms']} -> {y['fastpred_ms']} ({y['speedup']}x)  "
                  f"cold: {x['cold_load_ms_fastpred']}/{y['cold_load_ms_fastpred']} ms  plan: {e.get('ane_plan')}")


if __name__ == "__main__":
    main()
