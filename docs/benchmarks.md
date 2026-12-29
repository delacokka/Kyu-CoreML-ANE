[English](#english) · [Русский](#russian)

<a id="english"></a>
# Benchmarks

## Environment and protocol

- Host: Apple M5 (MacBook Pro `Mac17,2`, 10 logical cores, 16 GB), macOS 27.2.1 (26B131), AC power,
  coremltools 9.0, Xcode `coremlcompiler`; shared host (WindowServer, DSH renderer, Clash), no
  other benchmark process, no thermal warnings (`pmset -g therm`).
- Harness: `tools/kyu-bench.swift` (raw `MLModel.prediction`, preallocated fp16 I/O, 6 warmup +
  20 timed iterations). Values are per-frame medians; **every** model/size is the median of 3
  separate processes. Run-to-run noise is roughly ±5–10%.
- Load times: the first optimized run per model/size may be cold or warm depending on the existing
  fastPrediction cache (recorded in `benchmarks/results.json`); warm load is the median of the next
  two runs. Baseline load is from the first baseline process.
- Inputs: raw fp16 NCHW frames (`benchmarks/inputs/`; SHA in `benchmarks/inputs/README.md`).
  Inference latency is content-independent; synthetic fixtures give the same timings.
- **Baseline:** `computeUnits = .cpuAndNeuralEngine`, regular `MLMultiArray` I/O, no optimization hints.
- **Optimized:** the same, plus `MLOptimizationHints.specializationStrategy = .fastPrediction`
  (macOS 15+) and IOSurface/CVPixelBuffer-backed input/output `MLMultiArray`s with `outputBackings`.
- Model-only: no video decode, no RGB↔fp16 conversion, no display, no encode. Real player/pipeline
  overhead is additional.
- Machine-readable data: `benchmarks/results.json`, parity: `benchmarks/parity.json`,
  raw JSON/logs: `benchmarks/raw/` (gitignored).

## Models

| id | source ONNX (Kyu-model) | params | MAC/px @540p | architecture | ops | scale |
|---|---|---:|---:|---|---:|---:|
| `grainkyu_v1_mac` | `Grainkyu_v1_Mac.onnx` (v1-mac) | 108,472 | 108,144 | pack Conv2×2 s2 3→12 → stem Conv3×3 12→40 → 3 residual blocks (40ch) → head Conv3×3 40→48 → D2S(4) | 16 | 2× |
| `grainkyu_restore_v1` | `Grainkyu_Restore_v1_1x.onnx` (v1-mac) | 10,430 | 10,368 | SpaceToDepth(2) → 3 Conv3×3 12→24→24→12 + ReLU → DepthToSpace(2) → Clip(0,1) | 8 | 1× |
| `grainkyu_v2` | `Grainkyu_v2.onnx` (v2) | 970,672 | 968,448 | CRD unshuffle(2) → head Conv 12→64 → 8× SPAN block (c1/c2/c3 + 1×1 att + tanh gate) → concat → fuse 1×1 → to_pixel → D2S(4) | 78 | 2× |
| `grainkyu_v2_soft` | `Grainkyu_v2_soft.onnx` (v2) | 970,672 | 968,448 | identical architecture to v2 (verified) | 78 | 2× |
| `grainkyu_v2_speed` | `Grainkyu_v2_speed.onnx` (v2) | 358,800 | 357,696 | same as v2 with 5 blocks, F=48 | 51 | 2× |

`ops` = MLComputePlan operation count; all are ANE-preferred (see below). `grainkyu_v2_soft` has the
same params/MACs/op count as v2; its speed is taken from v2 by design.

## Model latency (warm cache)

| model | size | baseline | optimized (fastPrediction + IOSurface) | speedup | optimized FPS | first load | warm load |
|---|---|---:|---:|---:|---:|---:|---:|
| `grainkyu_v1_mac` | 1080p→4K | 10.699 ms | **6.886 ms** | 1.554× | 145.2 | 0.014 s | 13.5 ms |
| | 720p→1440p | 4.634 ms | **3.418 ms** | 1.356× | 292.6 | 1.117 s | 13.5 ms |
| `grainkyu_restore_v1` | 1080p→1080p | 1.709 ms | **0.953 ms** | 1.794× | 1049.6 | 0.209 s | 12.3 ms |
| | 720p→720p | 0.801 ms | **0.499 ms** | 1.605× | 2004.1 | 0.116 s | 12.6 ms |
| `grainkyu_v2` | 1080p→4K | 82.027 ms | **64.539 ms** | 1.271× | 15.5 | 11.02 s | 16.2 ms |
| | 720p→1440p | 36.558 ms | **27.595 ms** | 1.325× | 36.2 | 13.98 s | 17.1 ms |
| `grainkyu_v2_soft` | 1080p→4K | — | **= v2** | — | — | — | — |
| | 720p→1440p | — | **= v2** | — | — | — | — |
| `grainkyu_v2_speed` | 1080p→4K | 41.558 ms | **27.760 ms** | 1.497× | 36.0 | 16.54 s | 15.8 ms |
| | 720p→1440p | 17.909 ms | **12.155 ms** | 1.473× | 82.3 | 0.017 s | 15.6 ms |

Notes:
- Baseline = regular MLMultiArray I/O without hints; optimized = fastPrediction + IOSurface/CVPixelBuffer-backed I/O + outputBackings. 6 warmup + 20 timed iterations; medians of 3 separate processes measured in the same session; baseline/optimized pairs were measured together.
- Model-only: preallocated fp16 tensors, no decode, RGB conversion, filter or display. Absolute values vary with shared-host load/thermal state; compare pairs within one session.
- Load times: the first optimized load per model/size may be cold or warm depending on the existing fastPrediction cache (recorded in `benchmarks/results.json`); warm load is the median of the next two loads, first load is the first optimized process.
- `v2_speed` optimized at 1080p (27.76 ms) is below the 41.67 ms budget of 24 fps **model-only**; its baseline (41.56 ms) is borderline. A full player adds decode, RGB conversion/readback and VO. `v2` at 1080p (64.54 ms) is over budget; at 720p both fit (`v2` 27.60 ms, `v2_speed` 12.16 ms). `v1_mac` is the 1080p real-time model; V2 is not wired into the filter.

## ANE placement (MLComputePlan, `cpuAndNeuralEngine`)

| model | total ops | ANE-preferred | non-ANE |
|---|---:|---:|---:|
| `grainkyu_restore_v1` | 8 | 8 | 0 |
| `grainkyu_v1_mac` | 16 | 16 | 0 |
| `grainkyu_v2` | 78 | 78 | 0 |
| `grainkyu_v2_soft` | 78 | 78 | 0 |
| `grainkyu_v2_speed` | 51 | 51 | 0 |

Logged in `benchmarks/raw/plan/`; reproduced with `tools/kyu-bench … --plan`.

## Parity vs ONNX Runtime CPU FP16

FP16 output space, data range 1.0; thresholds PSNR ≥ 60 dB, MAE ≤ 1e-3 (all PASS;
`benchmarks/parity.json`):

| model | 1080p PSNR / MAE / maxabs | 720p PSNR / MAE / maxabs | synthetic 720p uniform / smooth (PSNR) |
|---|---|---|---|
| `grainkyu_v1_mac` | 71.78 dB / 1.83e-4 / 0.0020 | 71.80 dB / 1.83e-4 / 0.0015 | — |
| `grainkyu_restore_v1` | 74.92 dB / 7.21e-5 / 0.0015 | 74.87 dB / 7.39e-5 / 0.0015 | — |
| `grainkyu_v2` | 71.09 dB / 2.01e-4 / 0.0029 | 71.16 dB / 1.99e-4 / 0.0034 | 64.44 / 64.74 dB |
| `grainkyu_v2_soft` | 71.04 dB / 2.02e-4 / 0.0034 | 71.04 dB / 2.02e-4 / 0.0049 | 61.34 / 63.23 dB |
| `grainkyu_v2_speed` | 72.06 dB / 1.74e-4 / 0.0027 | 72.09 dB / 1.73e-4 / 0.0029 | 63.58 / 67.99 dB |

`fastPrediction` does not change the graph math: output hashes of baseline vs optimized runs were
identical for v2 and v2_speed at 1080p and 720p (and for v1/restore in the earlier research phase).

## Reproduce

```bash
python scripts/download_models.py
python scripts/make_inputs.py          # or place the F4-derived fixtures
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  python scripts/convert.py --all --sizes 1920x1080 1280x720
python scripts/verify_parity.py

swiftc -O -parse-as-library tools/kyu-bench.swift -o tools/kyu-bench
# baseline
python tools/lockrun.py tools/kyu-bench models/coreml/grainkyu_v2_speed_1920x1080.mlmodelc \
  benchmarks/inputs/frame_1080p_fp16.bin --warmup 6 --iters 20
# optimized
python tools/lockrun.py tools/kyu-bench models/coreml/grainkyu_v2_speed_1920x1080.mlmodelc \
  benchmarks/inputs/frame_1080p_fp16.bin --warmup 6 --iters 20 \
  --fast-prediction --input-backing pixelbuffer --output-backing pixelbuffer
```

`python scripts/aggregate_results.py` rebuilds `benchmarks/results.json` from raw JSONs.

---

<a id="russian"></a>
# Бенчмарки

## Окружение и протокол

- Хост: Apple M5 (MacBook Pro `Mac17,2`, 10 логических ядер, 16 ГБ), macOS 27.2.1 (26B131), питание
  от сети, coremltools 9.0, Xcode `coremlcompiler`; общий хост (WindowServer, DSH renderer,
  Clash), других процессов бенчмарка нет, тепловых предупреждений нет (`pmset -g therm`).
- Стенд: `tools/kyu-bench.swift` (сырой `MLModel.prediction`, заранее выделенные fp16 I/O, 6
  прогревочных + 20 замеряемых итераций). Значения — медианы на кадр; **каждая** модель/размер —
  медиана 3 отдельных процессов. Шум между запусками примерно ±5–10%.
- Время загрузки: первая optimized-загрузка модели/размера может быть холодной или тёплой в
  зависимости от кэша fastPrediction (см. `benchmarks/results.json`); warm load — медиана следующих
  двух запусков. Загрузка baseline — из первого baseline-процесса.
- Входы: сырые fp16 NCHW-кадры (`benchmarks/inputs/`; SHA в `benchmarks/inputs/README.md`).
  Латентность инференса не зависит от контента; синтетические фикстуры дают те же тайминги.
- **Baseline:** `computeUnits = .cpuAndNeuralEngine`, обычные `MLMultiArray` I/O, без подсказок
  оптимизации.
- **Optimized:** то же самое плюс `MLOptimizationHints.specializationStrategy = .fastPrediction`
  (macOS 15+) и IOSurface/CVPixelBuffer-backed входные/выходные `MLMultiArray` с `outputBackings`.
- Только модель: без декодирования видео, конвертации RGB↔fp16, вывода на экран и кодирования.
  Накладные расходы реального плеера/пайплайна добавляются сверху.
- Машинные данные: `benchmarks/results.json`, parity: `benchmarks/parity.json`, сырые JSON/логи:
  `benchmarks/raw/` (gitignored).

## Модели

| id | исходный ONNX (Kyu-model) | параметры | MAC/px @540p | архитектура | ops | масштаб |
|---|---|---:|---:|---|---:|---:|
| `grainkyu_v1_mac` | `Grainkyu_v1_Mac.onnx` (v1-mac) | 108 472 | 108 144 | pack Conv2×2 s2 3→12 → stem Conv3×3 12→40 → 3 residual-блока (40ch) → head Conv3×3 40→48 → D2S(4) | 16 | 2× |
| `grainkyu_restore_v1` | `Grainkyu_Restore_v1_1x.onnx` (v1-mac) | 10 430 | 10 368 | SpaceToDepth(2) → 3 Conv3×3 12→24→24→12 + ReLU → DepthToSpace(2) → Clip(0,1) | 8 | 1× |
| `grainkyu_v2` | `Grainkyu_v2.onnx` (v2) | 970 672 | 968 448 | CRD unshuffle(2) → head Conv 12→64 → 8× SPAN-блок (c1/c2/c3 + 1×1 att + tanh gate) → concat → fuse 1×1 → to_pixel → D2S(4) | 78 | 2× |
| `grainkyu_v2_soft` | `Grainkyu_v2_soft.onnx` (v2) | 970 672 | 968 448 | идентичная архитектура v2 (проверено) | 78 | 2× |
| `grainkyu_v2_speed` | `Grainkyu_v2_speed.onnx` (v2) | 358 800 | 357 696 | как v2, но 5 блоков, F=48 | 51 | 2× |

`ops` — число операций по MLComputePlan; все с предпочтением ANE (см. ниже). У `grainkyu_v2_soft`
те же параметры/MACs/ops, что у v2; его скорость по дизайну взята от v2.

## Латентность моделей (тёплый кэш)

| модель | размер | baseline | optimized (fastPrediction + IOSurface) | ускорение | optimized FPS | first load | warm load |
|---|---|---:|---:|---:|---:|---:|---:|
| `grainkyu_v1_mac` | 1080p→4K | 10.699 ms | **6.886 ms** | 1.554× | 145.2 | 0.014 s | 13.5 ms |
| | 720p→1440p | 4.634 ms | **3.418 ms** | 1.356× | 292.6 | 1.117 s | 13.5 ms |
| `grainkyu_restore_v1` | 1080p→1080p | 1.709 ms | **0.953 ms** | 1.794× | 1049.6 | 0.209 s | 12.3 ms |
| | 720p→720p | 0.801 ms | **0.499 ms** | 1.605× | 2004.1 | 0.116 s | 12.6 ms |
| `grainkyu_v2` | 1080p→4K | 82.027 ms | **64.539 ms** | 1.271× | 15.5 | 11.02 s | 16.2 ms |
| | 720p→1440p | 36.558 ms | **27.595 ms** | 1.325× | 36.2 | 13.98 s | 17.1 ms |
| `grainkyu_v2_soft` | 1080p→4K | — | **= v2** | — | — | — | — |
| | 720p→1440p | — | **= v2** | — | — | — | — |
| `grainkyu_v2_speed` | 1080p→4K | 41.558 ms | **27.760 ms** | 1.497× | 36.0 | 16.54 s | 15.8 ms |
| | 720p→1440p | 17.909 ms | **12.155 ms** | 1.473× | 82.3 | 0.017 s | 15.6 ms |

Примечания:
- Baseline — обычные `MLMultiArray` без подсказок; optimized — `fastPrediction` + IOSurface/CVPixelBuffer-backed I/O + `outputBackings`. 6 прогревочных + 20 замеряемых итераций; медианы 3 отдельных процессов в одной сессии; пары baseline/optimized измерялись вместе.
- Model-only: заранее выделенные fp16-тензоры, без декодирования, RGB-конвертации, фильтра и вывода. Абсолютные числа плавают от нагрузки/тепла; сравнивайте пары внутри одной сессии.
- Время загрузки: первая optimized-загрузка модели/размера может быть холодной или тёплой в зависимости от кэша `fastPrediction` (см. `benchmarks/results.json`); warm load — медиана следующих двух загрузок, first load — первый optimized-процесс.
- Оптимизированный `v2_speed` при 1080p (27.76 мс) укладывается в бюджет 41.67 мс для 24 fps **только на модель**; его baseline (41.56 мс) — на грани. Полный плеер добавляет декодирование, RGB-конвертацию/readback и VO. `v2` при 1080p (64.54 мс) не укладывается; на 720p обе (`v2` 27.60 мс, `v2_speed` 12.16 мс). `v1_mac` — 1080p real-time модель; V2 в фильтр не подключена.

## Размещение на ANE (MLComputePlan, `cpuAndNeuralEngine`)

| модель | всего ops | ANE-preferred | non-ANE |
|---|---:|---:|---:|
| `grainkyu_restore_v1` | 8 | 8 | 0 |
| `grainkyu_v1_mac` | 16 | 16 | 0 |
| `grainkyu_v2` | 78 | 78 | 0 |
| `grainkyu_v2_soft` | 78 | 78 | 0 |
| `grainkyu_v2_speed` | 51 | 51 | 0 |

Логи в `benchmarks/raw/plan/`; воспроизводится через `tools/kyu-bench … --plan`.

## Parity против ONNX Runtime CPU FP16

Пространство fp16-выхода, диапазон данных 1.0; пороги PSNR ≥ 60 дБ, MAE ≤ 1e-3 (всё PASS;
`benchmarks/parity.json`):

| модель | 1080p PSNR / MAE / maxabs | 720p PSNR / MAE / maxabs | синтетика 720p uniform / smooth (PSNR) |
|---|---|---|---|
| `grainkyu_v1_mac` | 71.78 дБ / 1.83e-4 / 0.0020 | 71.80 дБ / 1.83e-4 / 0.0015 | — |
| `grainkyu_restore_v1` | 74.92 дБ / 7.21e-5 / 0.0015 | 74.87 дБ / 7.39e-5 / 0.0015 | — |
| `grainkyu_v2` | 71.09 дБ / 2.01e-4 / 0.0029 | 71.16 дБ / 1.99e-4 / 0.0034 | 64.44 / 64.74 дБ |
| `grainkyu_v2_soft` | 71.04 дБ / 2.02e-4 / 0.0034 | 71.04 дБ / 2.02e-4 / 0.0049 | 61.34 / 63.23 дБ |
| `grainkyu_v2_speed` | 72.06 дБ / 1.74e-4 / 0.0027 | 72.09 дБ / 1.73e-4 / 0.0029 | 63.58 / 67.99 дБ |

`fastPrediction` не меняет математику графа: хэши выходов baseline и optimized совпали для v2 и
v2_speed на 1080p и 720p (а также для v1/restore на этапе исследования).

## Воспроизведение

```bash
python scripts/download_models.py
python scripts/make_inputs.py          # или положить фикстуры из F4
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  python scripts/convert.py --all --sizes 1920x1080 1280x720
python scripts/verify_parity.py

swiftc -O -parse-as-library tools/kyu-bench.swift -o tools/kyu-bench
# baseline
python tools/lockrun.py tools/kyu-bench models/coreml/grainkyu_v2_speed_1920x1080.mlmodelc \
  benchmarks/inputs/frame_1080p_fp16.bin --warmup 6 --iters 20
# optimized
python tools/lockrun.py tools/kyu-bench models/coreml/grainkyu_v2_speed_1920x1080.mlmodelc \
  benchmarks/inputs/frame_1080p_fp16.bin --warmup 6 --iters 20 \
  --fast-prediction --input-backing pixelbuffer --output-backing pixelbuffer
```

`python scripts/aggregate_results.py` пересобирает `benchmarks/results.json` из сырых JSON.
