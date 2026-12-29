[English](#english) · [Русский](#russian)

<a id="english"></a>
# Kyu-CoreML-ANE

**Grainkyu anime upscaling models on Apple Silicon — Core ML / Apple Neural Engine inference pipeline,
benchmarks and optimization notes.**

This repository contains the Apple-native runtime side of the Grainkyu project: ONNX → Core ML
conversion, ANE inference with `fastPrediction` and IOSurface-backed I/O, held-frame reuse, the
real-time mpv filter (v1/restore), an experimental async pipeline, and reproducible measurements.

- Model weights are **not** stored here. They are downloaded from
  [delacokka/Kyu-model](https://github.com/delacokka/Kyu-model) (MIT) by `scripts/download_models.py`.
- Supported models: `Grainkyu_v1_Mac` (2×), `Grainkyu_Restore_v1_1x` (1×), `Grainkyu_v2` (2×),
  `Grainkyu_v2_soft` (2×, same architecture as v2), `Grainkyu_v2_speed` (2×).
- Tested on Apple M5 (MacBook Pro `Mac17,2`, 16 GB), macOS 27.2.1 (26B131), coremltools 9.0, AC power.
- Code license: MIT (see `LICENSE`); mpv filter sources under `mpv/` are LGPL-2.1-or-later.
  See `THIRD_PARTY_NOTICES.md`.

## Results at a glance

### Filter pipeline (1080p→4K, headless, reuse=off)

`tools/mpv_speed.py`, 480 frames of F4 at 1080p, `vo=null`, `hwdec=no`, untimed; 3 runs per mode,
medians. This is the full mpv filter path: decode → RGB48 conversion → Core ML inference →
readback; no display output and no file encoding. `reuse=no` in all rows. Filter-supported models
only (the V2 family is not wired into the filter and is measured in the model-only table below).
Raw runs and hashes: [`benchmarks/filter_pipeline.json`](benchmarks/filter_pipeline.json); method
and experiments: [`docs/filter-findings.md`](docs/filter-findings.md).

| Mode | Models | Output | ms/frame | FPS | total, ms | pred, ms | fill, ms | read, ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `upscale` | Grainkyu_v1_Mac | 3840×2160 | **10.30** | **97.3** | 9.35 | 7.11 | 0.47 | 1.76 |
| `both` | Restore_v1 + Grainkyu_v1_Mac | 3840×2160 | **11.32** | **88.5** | 10.31 | 8.08 | 0.48 | 1.76 |
| `restore` | Grainkyu_Restore_v1_1x | 1920×1080 | **3.28** | **305.6** | 2.09 | 1.05 | 0.56 | 0.48 |

`ms/frame` is wall time per input frame (decode and conversion included); `total`/`pred`/`fill`/
`read` are per inference from the filter profile. These are headless timings, not an energy or
display measurement.

### Model only (no decode, conversion or filter; 1080p and 720p inputs)

Core ML MLProgram FP16, `computeUnits = .cpuAndNeuralEngine`, warm specialization cache.
**Baseline** = regular `MLMultiArray` I/O without hints; **Optimized** = `fastPrediction` +
IOSurface/CVPixelBuffer-backed input/output + `outputBackings`. 6 warmup + 20 timed iterations;
medians of 3 separate processes measured in the same session. This table measures only model
inference on preallocated fp16 tensors — no decoding, RGB conversion, filter or display; it is
independent of the filter table above. Full data: `benchmarks/results.json`, methodology:
`docs/benchmarks.md`.

| Model | Input → output | Baseline | Optimized | Speedup | FPS | ANE ops |
|---|---|---:|---:|---:|---:|---:|
| **Grainkyu_v1_Mac** | 1080p → 4K | 10.70 ms | **6.89 ms** | **1.55×** | 145.2 | 16/16 |
| | 720p → 1440p | 4.63 ms | **3.42 ms** | **1.36×** | 292.6 | |
| **Grainkyu_Restore_v1_1x** | 1080p → 1080p | 1.71 ms | **0.95 ms** | **1.79×** | 1050 | 8/8 |
| | 720p → 720p | 0.80 ms | **0.50 ms** | **1.61×** | 2004 | |
| **Grainkyu_v2** | 1080p → 4K | 82.03 ms | **64.54 ms** | **1.27×** | 15.5 | 78/78 |
| | 720p → 1440p | 36.56 ms | **27.60 ms** | **1.33×** | 36.2 | |
| **Grainkyu_v2_soft** | same arch as v2 | — | **= v2** | — | — | 78/78 |
| **Grainkyu_v2_speed** | 1080p → 4K | 41.56 ms | **27.76 ms** | **1.50×** | **36.0** | 51/51 |
| | 720p → 1440p | 17.91 ms | **12.16 ms** | **1.47×** | **82.3** | |

*All values are medians of 3 separate processes measured in the same session; baseline and
optimized pairs were measured together. Model-only timings are independent of the filter changes;
see `docs/benchmarks.md` for shared-host details and load times.*

Interpretation:

- `fastPrediction` + IOSurface I/O is the single biggest runtime win across the model family
  (1.27–1.79×) and is **bit-identical** to the baseline output.
- **24 fps at 1080p→4K** needs ≤41.7 ms/frame model-only: `v2_speed` optimized reaches 36.0 fps
  (27.76 ms, comfortable headroom; baseline 41.56 ms is borderline), while `v2` (64.54 ms, 15.5 fps)
  does not. At 720p both fit: `v2` 36.2 fps (27.60 ms), `v2_speed` 82.3 fps (12.16 ms). Real playback
  adds decode/convert/VO overhead (see `docs/benchmarks.md`).
- Every model runs **100% of its operations ANE-preferred** (MLComputePlan, no fallbacks).
- `Grainkyu_v2_soft` has the same architecture, params (970,672), MACs and op count as `v2`; speed
  is taken from `v2`; conversion and parity were verified independently (71.04 dB vs ORT FP16).

Output parity vs ONNX Runtime CPU FP16 (PSNR / MAE, threshold 60 dB / 1e-3; all PASS):

| model | 1080p PSNR | 720p PSNR | synthetic 720p uniform / smooth |
|---|---:|---:|---:|
| Grainkyu_v1_Mac | 71.78 dB | 71.80 dB | — |
| Grainkyu_Restore_v1_1x | 74.92 dB | 74.87 dB | — |
| Grainkyu_v2 | 71.09 dB | 71.16 dB | 64.44 / 64.74 dB |
| Grainkyu_v2_soft | 71.04 dB | 71.04 dB | 61.34 / 63.23 dB |
| Grainkyu_v2_speed | 72.06 dB | 72.09 dB | 63.58 / 67.99 dB |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. download ONNX models from Kyu-model (not committed; models/raw/)
python scripts/download_models.py

# 2. benchmark inputs: F4-derived fixtures (see benchmarks/inputs/README.md) or synthetic
python scripts/make_inputs.py            # synthetic, if you do not have the fixtures

# 3. convert to Core ML (MLProgram FP16; .mlpackage + .mlmodelc under models/coreml/)
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  python scripts/convert.py --all --sizes 1920x1080 1280x720

# 4. parity vs ONNX Runtime FP16
python scripts/verify_parity.py

# 5. build and run the Swift benchmark
swiftc -O -parse-as-library tools/kyu-bench.swift -o tools/kyu-bench
python tools/lockrun.py tools/kyu-bench \
  models/coreml/grainkyu_v2_1920x1080.mlmodelc benchmarks/inputs/frame_1080p_fp16.bin \
  --warmup 6 --iters 20 --fast-prediction \
  --input-backing pixelbuffer --output-backing pixelbuffer
```

Build/usage details for the mpv filter (real-time video with reuse): [`docs/mpv-integration.md`](docs/mpv-integration.md).
The filter lives under `mpv/`; v2-family models are supported by conversion/benchmarking here, while the
included mpv filter is the production v1/restore video path. `v2`/`v2_soft` are far below 24 fps;
`v2_speed` fits a headless 1080p→4K 24 fps budget on M5 (31.3 ms, ~10 ms reserve) but costs much
more energy than V1 Fast and is not wired into the filter — see `docs/filter-findings.md`.

## Repository layout

```text
scripts/download_models.py   fetch & SHA-256 verify Kyu-model ONNX files
scripts/convert.py           ONNX -> Core ML MLProgram FP16 (v1_mac, restore, v2, v2_soft, v2_speed)
scripts/verify_parity.py     Core ML vs ONNX Runtime parity (real + synthetic inputs)
scripts/make_inputs.py       deterministic synthetic fp16 fixtures
scripts/aggregate_results.py rebuild benchmarks/results.json from raw bench JSONs

tools/kyu-bench.swift        Core ML benchmark: fastPrediction, IOSurface backings, MLComputePlan
tools/mpv_speed.py           headless libmpv filter benchmark (reuse/EOF/profile)
tools/mpv_seek_dump.py       in-playback seek/reset + output dump checker
tools/prewarm.swift          fastPrediction cold/warm cache timing diagnostic

mpv/vf_grainkyu.m            production mpv filter (ANE, fastPrediction, IOSurface, reuse, fallback)
mpv/grainkyu_simd.h          NEON RGB48<->fp16, luma, 8x8-tile diff / 4x4 fade
mpv/vf_grainkyu_async.m      experimental async pipeline (worker + 2 slots; not integrated)
mpv/mpv-grainkyu-coreml-filter.patch  full mpv 0.42 patch (LGPL-2.1+)

benchmarks/results.json      machine-readable benchmark results
benchmarks/parity.json       Core ML vs ORT parity checks
benchmarks/filter_pipeline.json  filter pipeline benchmark (1080p, reuse=off)
benchmarks/raw/              raw bench JSONs/logs (gitignored; reproducible)
docs/                        optimizations, benchmarks, cache, negative results, mpv docs
                              (filter findings, benchmark and experiments: docs/filter-findings.md)
```

## What is optimized (summary)

1. **ANE placement** — explicit MIL graphs, `MLComputeUnits.cpuAndNeuralEngine`; 8/8, 16/16, 78/78,
   78/78 and 51/51 ops ANE-preferred for restore, v1, v2, v2_soft and v2_speed.
2. **`fastPrediction`** (`MLOptimizationHints.specializationStrategy = .fastPrediction`, macOS 15+) —
   per-device/OS specialization; 1.27–1.79× model speedup, bit-identical output.
3. **IOSurface / CVPixelBuffer-backed `MLMultiArray` + `outputBackings`** — low-copy ANE I/O;
   V1 10.70 → 6.89 ms in the current model-only table (1.55×); peak memory footprint 156 → 94 MB
   and 7.28 → 6.94 ms from I/O alone in the research harness.
4. **Held-frame reuse** — Rule V2 with 2-frame look-ahead, luma 8×8-tile diff + 4×4 fade, max-run,
   same-buffer fast path (Rule V2 design from AnimeJaNai, same-buffer approach from Aroha;
   C/NEON implementation here); ~95% reuse on held clips, 19% on mixed, 0% on moving F4; NEON
   detector is sub-millisecond (luma + diff; see `docs/filter-findings.md`). The filter also
   includes reuse optimizations, NEON `readback`,
   `luma` saturation fix (flash output bit-exact) and reuse `metadata` fix (`pict_type`, `fields`,
   `nominal_fps` from current input); current filter timings are in the table above. See
   `docs/filter-findings.md`.
5. **Cold-start fallback** — regular model serves first frame immediately; background
   `fastPrediction` specialization starts after warmup and atomically swaps; first-pos 0.36 s vs
   15.3 s blocking; cache behavior documented in `docs/cache-and-warmup.md`.
6. **Async pipeline (experimental)** — worker + two I/O slots + output queue; +44–52% steady
   throughput on moving content, +10–12% on held content; not needed at 24 fps, costs +70–140 MB
   in the prototype; not integrated into the production filter.
7. **Hybrid ANE+GPU (experimental)** — second model instance on GPU; +28–31% raw throughput in the
   research prototype, but +~210 MB and ~21 ms GPU-frame latency; not default.

What did **not** work — graph fusions (unshuffle+stem, Conv6×6, no pixel-shuffle), batching, int8
quantization, MLTensor, private Core ML options, custom Metal kernels, helper-process prewarm —
is documented in [`docs/negative-results.md`](docs/negative-results.md).

## Important cache note

`fastPrediction` is a runtime specialization of the already-compiled `.mlmodelc`, cached under
`~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache/<osbuild>/`. The cache key includes the
executable/process, model path, OS build and ANE target: a different executable with the same bundle
id and model path does **not** reuse it. Therefore:
- `tools/prewarm.swift` is a diagnostic for cold specialization cost, not a way to prewarm another app;
- the reliable warm-up is **in-process** (the filter fallback, or an in-app startup warmup);
- moving the app/model or updating macOS/model invalidates the cache; cold specialization for the
  v2 family takes ~4–16 s per model/size (see `docs/cache-and-warmup.md`).

## Limitations

- The **model-only** table uses preallocated fp16 tensors (no decode, RGB conversion, filter or
  display); the **filter pipeline** table includes decode, RGB48 conversion and readback but no
  display or file encoding. Both are measured on a shared M5 host; absolute numbers vary ±5–10%
  with load/thermal state, and filter numbers are headless (`vo=null`), not energy or display
  measurements.
- `v2_soft` speed is inherited from `v2` by identical architecture; parity/conversion verified.
- The async pipeline prototype was evaluated in the research harness; it is not part of the
  production mpv filter. `restore` gains little from it.
- `fastPrediction` requires macOS 15+; the C/C++ tools require Xcode/Command Line Tools; converter
  uses `xcrun coremlcompiler` when full Xcode is available.
- Frame reuse is **approximate**: Rule V2 changes RGB on some repeats and is not bit-exact; the
  metadata fix only corrects frame metadata (`fields`/`pict_type`/`nominal_fps`). For bit-exact
  output use full inference. Filter experiments (exact, RGB guard, regional, Aroha B/Y, packed,
  V2 Speed energy) are summarised in `docs/filter-findings.md`.

## License and credits

- Code and docs: MIT (© 2026 delacokka).
- Grainkyu models: MIT, by delacokka, distributed in
  [Kyu-model](https://github.com/delacokka/Kyu-model) (not bundled here).
- mpv filter sources: LGPL-2.1-or-later (derived from mpv 0.42.0).
- Converter CLI structure/compile helper adapted from Aroha's MIT-licensed export tool; see
  `THIRD_PARTY_NOTICES.md`.
- Held-frame reuse follows Rule V2 from [the-database/animejanai-inference](https://github.com/the-database/animejanai-inference)
  and the same-buffer fast-path approach from Aroha. The C/NEON implementation, filter integration
  and measurements are our own. See `THIRD_PARTY_NOTICES.md`.

---

<a id="russian"></a>
# Kyu-CoreML-ANE (RU)

**Апскейлинг аниме моделями Grainkyu на Apple Silicon — инференс-пайплайн Core ML / Apple Neural
Engine, бенчмарки и заметки об оптимизациях.**

Репозиторий содержит Apple-нативную runtime-часть проекта Grainkyu: конвертацию ONNX → Core ML,
инференс на ANE с `fastPrediction` и IOSurface-backed I/O, reuse удержанных кадров, real-time
mpv-фильтр (v1/restore), экспериментальный async-пайплайн и воспроизводимые измерения.

- Веса моделей **не хранятся** в репозитории. Они скачиваются из
  [delacokka/Kyu-model](https://github.com/delacokka/Kyu-model) (MIT) скриптом `scripts/download_models.py`.
- Поддерживаемые модели: `Grainkyu_v1_Mac` (2×), `Grainkyu_Restore_v1_1x` (1×), `Grainkyu_v2` (2×),
  `Grainkyu_v2_soft` (2×, та же архитектура, что v2), `Grainkyu_v2_speed` (2×).
- Тестировалось на Apple M5 (MacBook Pro `Mac17,2`, 16 ГБ), macOS 27.2.1 (26B131), coremltools 9.0,
  питание от сети.
- Лицензия кода: MIT (см. `LICENSE`); исходники mpv-фильтра в `mpv/` — LGPL-2.1-or-later.
  См. `THIRD_PARTY_NOTICES.md`.

## Результаты кратко

### Фильтр (1080p→4K, headless, reuse=off)

`tools/mpv_speed.py`, 480 кадров F4 в 1080p, `vo=null`, `hwdec=no`, untimed; по 3 прогона на
режим, медианы. Это полный путь mpv-фильтра: декодирование → конвертация в RGB48 → инференс
Core ML → readback; без вывода на экран и без кодирования результата в файл. Во всех строках
`reuse=no`. Только модели, подключённые к фильтру (семейство V2 в фильтр не входит и измеряется
в таблице model-only ниже). Сырые прогоны и хеши:
[`benchmarks/filter_pipeline.json`](benchmarks/filter_pipeline.json); методика и эксперименты:
[`docs/filter-findings.md`](docs/filter-findings.md).

| Режим | Модели | Выход | мс/кадр | FPS | total, мс | pred, мс | fill, мс | read, мс |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `upscale` | Grainkyu_v1_Mac | 3840×2160 | **10.30** | **97.3** | 9.35 | 7.11 | 0.47 | 1.76 |
| `both` | Restore_v1 + Grainkyu_v1_Mac | 3840×2160 | **11.32** | **88.5** | 10.31 | 8.08 | 0.48 | 1.76 |
| `restore` | Grainkyu_Restore_v1_1x | 1920×1080 | **3.28** | **305.6** | 2.09 | 1.05 | 0.56 | 0.48 |

`мс/кадр` — wall-время на входной кадр (включая декодирование и конвертацию); `total`/`pred`/
`fill`/`read` — на один инференс из профиля фильтра. Это headless-тайминги, не энергия и не
вывод на дисплей.

### Только модель (без декодирования, конвертации и фильтра; 1080p и 720p)

Core ML MLProgram FP16, `computeUnits = .cpuAndNeuralEngine`, тёплый кэш специализации.
**Baseline** — обычные `MLMultiArray` без подсказок; **Optimized** — `fastPrediction` +
IOSurface/CVPixelBuffer-backed вход/выход + `outputBackings`. 6 прогревочных + 20 замеряемых
итераций; медианы 3 отдельных процессов, измеренных в одной сессии. Таблица измеряет только
инференс модели на заранее выделенных fp16-тензорах — без декодирования, RGB-конвертации,
фильтра и вывода; от таблицы фильтра выше она не зависит. Полные данные:
`benchmarks/results.json`, методика: `docs/benchmarks.md`.

| Модель | Вход → выход | Baseline | Optimized | Ускорение | FPS | ANE ops |
|---|---|---:|---:|---:|---:|---:|
| **Grainkyu_v1_Mac** | 1080p → 4K | 10.70 ms | **6.89 ms** | **1.55×** | 145.2 | 16/16 |
| | 720p → 1440p | 4.63 ms | **3.42 ms** | **1.36×** | 292.6 | |
| **Grainkyu_Restore_v1_1x** | 1080p → 1080p | 1.71 ms | **0.95 ms** | **1.79×** | 1050 | 8/8 |
| | 720p → 720p | 0.80 ms | **0.50 ms** | **1.61×** | 2004 | |
| **Grainkyu_v2** | 1080p → 4K | 82.03 ms | **64.54 ms** | **1.27×** | 15.5 | 78/78 |
| | 720p → 1440p | 36.56 ms | **27.60 ms** | **1.33×** | 36.2 | |
| **Grainkyu_v2_soft** | как v2 | — | **= v2** | — | — | 78/78 |
| **Grainkyu_v2_speed** | 1080p → 4K | 41.56 ms | **27.76 ms** | **1.50×** | **36.0** | 51/51 |
| | 720p → 1440p | 17.91 ms | **12.16 ms** | **1.47×** | **82.3** | |

*Все значения — медианы 3 отдельных процессов, измеренных в одной сессии; пары
baseline/optimized измерялись вместе. Model-only тайминги не зависят от исправлений фильтра.
Подробности о нагруженном хосте и времени загрузки — в `docs/benchmarks.md`.*
Интерпретация:

- `fastPrediction` + IOSurface I/O — самый большой выигрыш на уровне моделей во всём семействе
  (1.27–1.79×), при этом выход **побитово идентичен** baseline.
- Для **24 fps при 1080p→4K** нужно ≤41.7 мс/кадр только на модель: оптимизированный `v2_speed`
  выдаёт 36.0 fps (27.76 мс, с запасом; baseline 41.56 мс — на грани), а `v2` (64.54 мс, 15.5 fps)
  не укладывается. На 720p укладываются обе: `v2` 36.2 fps (27.60 мс), `v2_speed` 82.3 fps
  (12.16 мс). В реальном воспроизведении добавляются декодирование, конвертация и вывод (см.
  `docs/benchmarks.md`).
- Все модели выполняют **100% операций с предпочтением ANE** (MLComputePlan, без fallback).
- У `Grainkyu_v2_soft` та же архитектура, число параметров (970 672), MACs и число операций, что
  у `v2`; скорость взята от `v2`; конвертация и parity проверены независимо (71.04 дБ против ORT FP16).

Parity выхода против ONNX Runtime CPU FP16 (PSNR / MAE, порог 60 дБ / 1e-3; всё PASS):

| модель | 1080p PSNR | 720p PSNR | синтетика 720p uniform / smooth |
|---|---:|---:|---:|
| Grainkyu_v1_Mac | 71.78 дБ | 71.80 дБ | — |
| Grainkyu_Restore_v1_1x | 74.92 дБ | 74.87 дБ | — |
| Grainkyu_v2 | 71.09 дБ | 71.16 дБ | 64.44 / 64.74 дБ |
| Grainkyu_v2_soft | 71.04 дБ | 71.04 дБ | 61.34 / 63.23 дБ |
| Grainkyu_v2_speed | 72.06 дБ | 72.09 дБ | 63.58 / 67.99 дБ |

## Быстрый старт

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. скачать ONNX-модели из Kyu-model (в репозиторий не входят; models/raw/)
python scripts/download_models.py

# 2. входные данные для бенчмарков: кадры из F4 (см. benchmarks/inputs/README.md) или синтетика
python scripts/make_inputs.py            # синтетика, если готовых фикстур нет

# 3. конвертация в Core ML (MLProgram FP16; .mlpackage + .mlmodelc в models/coreml/)
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  python scripts/convert.py --all --sizes 1920x1080 1280x720

# 4. parity против ONNX Runtime FP16
python scripts/verify_parity.py

# 5. собрать и запустить Swift-бенчмарк
swiftc -O -parse-as-library tools/kyu-bench.swift -o tools/kyu-bench
python tools/lockrun.py tools/kyu-bench \
  models/coreml/grainkyu_v2_1920x1080.mlmodelc benchmarks/inputs/frame_1080p_fp16.bin \
  --warmup 6 --iters 20 --fast-prediction \
  --input-backing pixelbuffer --output-backing pixelbuffer
```

Сборка и использование mpv-фильтра (видео в реальном времени с reuse):
[`docs/mpv-integration.md`](docs/mpv-integration.md). Фильтр находится в `mpv/`; модели семейства
v2 поддерживаются здесь на уровне конвертации и бенчмарков, а включённый в репозиторий mpv-фильтр —
это production-путь для v1/restore. `v2`/`v2_soft` сильно медленнее 24 fps; `v2_speed` в headless
1080p→4K укладывается в бюджет 24 fps на M5 (31.3 мс, запас ~10 мс), но существенно дороже по
энергии, чем V1 Fast, и в фильтр не включён — см. `docs/filter-findings.md`.

## Структура репозитория

```text
scripts/download_models.py   скачивание и SHA-256-проверка ONNX-файлов Kyu-model
scripts/convert.py           ONNX -> Core ML MLProgram FP16 (v1_mac, restore, v2, v2_soft, v2_speed)
scripts/verify_parity.py     parity Core ML vs ONNX Runtime (реальные + синтетические входы)
scripts/make_inputs.py       детерминированные синтетические fp16-фикстуры
scripts/aggregate_results.py пересборка benchmarks/results.json из сырых JSON бенчмарков

tools/kyu-bench.swift        бенчмарк Core ML: fastPrediction, IOSurface backings, MLComputePlan
tools/mpv_speed.py           headless-бенчмарк libmpv-фильтра (reuse/EOF/profile)
tools/mpv_seek_dump.py       проверка seek/reset во время воспроизведения и дампов выхода
tools/prewarm.swift          диагностика cold/warm-загрузки fastPrediction

mpv/vf_grainkyu.m            production mpv-фильтр (ANE, fastPrediction, IOSurface, reuse, fallback)
mpv/grainkyu_simd.h          NEON RGB48<->fp16, luma, 8x8-tile diff / 4x4 fade
mpv/vf_grainkyu_async.m      экспериментальный async-пайплайн (worker + 2 слота; не интегрирован)
mpv/mpv-grainkyu-coreml-filter.patch  полный патч для mpv 0.42 (LGPL-2.1+)

benchmarks/results.json      результаты бенчмарков в машинном формате
benchmarks/parity.json       проверки parity Core ML vs ORT
benchmarks/filter_pipeline.json  бенчмарк фильтра (1080p, reuse=off)
benchmarks/raw/              сырые JSON/логи бенчмарков (gitignored; воспроизводимы)
docs/                        оптимизации, бенчмарки, кэш, отрицательные результаты, mpv
                              (находки, бенчмарк и эксперименты фильтра — docs/filter-findings.md)
```

## Что оптимизировано (кратко)

1. **Размещение на ANE** — явные MIL-графы, `MLComputeUnits.cpuAndNeuralEngine`; 8/8, 16/16,
   78/78, 78/78 и 51/51 операций с предпочтением ANE для restore, v1, v2, v2_soft и v2_speed.
2. **`fastPrediction`** (`MLOptimizationHints.specializationStrategy = .fastPrediction`, macOS 15+) —
   специализация под устройство/ОС; ускорение моделей 1.27–1.79×, побитово идентичный выход.
3. **IOSurface / CVPixelBuffer-backed `MLMultiArray` + `outputBackings`** — мало-копийный I/O для
   ANE; для v1: 10.70 → 6.89 мс в текущей model-only таблице (1.55×); пиковое потребление памяти
   156 → 94 МБ и 7.28 → 6.94 мс только за счёт I/O — в исследовательском стенде.
4. **Reuse удержанных кадров** — Rule V2 с look-ahead 2 кадра, luma 8×8-tile diff + 4×4 fade,
   max-run и same-buffer fast path (идея Rule V2 — из AnimeJaNai, подход same-buffer — из Aroha;
   реализация на C/NEON здесь); ~95% reuse на статичных клипах, 19% на mixed, 0% на движущемся F4;
   NEON-детектор — доли миллисекунды (luma + diff; см. `docs/filter-findings.md`). В фильтр также
   входят оптимизации reuse, NEON `readback`,
   исправление `luma` (flash побитово совпадает) и metadata fix при reuse (`pict_type`, `fields`,
   `nominal_fps` из текущего входа); актуальные тайминги фильтра — в таблице выше. См.
   `docs/filter-findings.md`.
5. **Cold-start fallback** — обычная модель обслуживает первый кадр сразу; фоновая
   `fastPrediction`-специализация запускается после прогрева и атомарно подменяет модель; cold
   first-pos 0.36 с против 15.3 с при блокирующей загрузке; поведение кэша — в
   `docs/cache-and-warmup.md`.
6. **Async-пайплайн (экспериментальный)** — worker + два I/O-слота + очередь выхода; +44–52%
   устойчивой пропускной способности на движущемся контенте, +10–12% на статичном; на 24 fps не
   нужен, в прототипе стоит +70–140 МБ; в production-фильтр не интегрирован.
7. **Гибрид ANE+GPU (экспериментальный)** — второй экземпляр модели на GPU; +28–31% сырой
   пропускной способности в исследовательском прототипе, но +~210 МБ и ~21 мс задержки GPU-кадра;
   не вариант по умолчанию.

Что **не** сработало — объединение операций в графе (unshuffle+stem, Conv6×6, без pixel-shuffle),
батчинг, int8-квантование, MLTensor, приватные опции Core ML, кастомные Metal-ядра, prewarm из
helper-процесса — описано в [`docs/negative-results.md`](docs/negative-results.md).

## Важное замечание о кэше

`fastPrediction` — это runtime-специализация уже скомпилированного `.mlmodelc`, которая кэшируется
в `~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache/<osbuild>/`. Ключ кэша включает
исполняемый файл/процесс, путь к модели, сборку ОС и ANE-таргет: другой исполняемый файл с тем же
bundle id и тем же путём к модели **не** переиспользует кэш. Поэтому:
- `tools/prewarm.swift` — диагностика стоимости холодной специализации, а не способ прогреть другое
  приложение;
- надёжный прогрев — **внутри процесса** (fallback в фильтре или in-app прогрев при старте);
- перенос приложения/модели, изменение байтов/пути модели или обновление macOS/модели инвалидирует
  кэш; холодная специализация для семейства v2 занимает ~4–16 с на модель/размер (см.
  `docs/cache-and-warmup.md`).

## Ограничения

- Таблица **model-only** использует заранее выделенные fp16-тензоры (без декодирования,
  RGB-конвертации, фильтра и вывода); таблица **фильтра** включает декодирование, конвертацию в
  RGB48 и readback, но без вывода на экран и кодирования в файл. Обе измерены на общем M5;
  абсолютные числа плавают на ±5–10% от нагрузки/тепла, а тайминги фильтра — headless
  (`vo=null`), не энергия и не вывод на дисплей.
- Скорость `v2_soft` унаследована от `v2` по идентичной архитектуре; parity/конвертация проверены.
- Прототип async-пайплайна оценивался в исследовательском стенде; в production mpv-фильтр он не
  входит. `restore` от него почти не выигрывает.
- `fastPrediction` требует macOS 15+; C/C++-инструментам нужны Xcode/Command Line Tools; конвертер
  использует `xcrun coremlcompiler`, когда доступен полный Xcode.
- Reuse — **приближённый**: Rule V2 меняет RGB на части повторов и не является побитово точным;
  metadata fix исправляет только метаданные кадра (`fields`/`pict_type`/`nominal_fps`). Для
  побитовой точности нужен полный расчёт. Эксперименты фильтра (exact, RGB-guard, регионы,
  Aroha B/Y, packed, энергия V2 Speed) — в `docs/filter-findings.md`.

## Лицензия и благодарности

- Код и документация: MIT (© 2026 delacokka).
- Модели Grainkyu: MIT, автор delacokka, распространяются в
  [Kyu-model](https://github.com/delacokka/Kyu-model) (здесь не включены).
- Исходники mpv-фильтра: LGPL-2.1-or-later (производные от mpv 0.42.0).
- Каркас CLI и helper компиляции конвертера адаптированы из MIT-лицензированного экспортёра Aroha;
  см. `THIRD_PARTY_NOTICES.md`.
- Reuse удержанных кадров следует Rule V2 из
  [the-database/animejanai-inference](https://github.com/the-database/animejanai-inference) и
  подходу same-buffer fast path из Aroha. Реализация на C/NEON, интеграция в фильтр и измерения —
  наши. См. `THIRD_PARTY_NOTICES.md`.
