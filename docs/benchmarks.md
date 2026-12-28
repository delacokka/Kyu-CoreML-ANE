[English](#english) · [Русский](#russian)

<a id="english"></a>
# Benchmarks

## Environment and protocol

- Host: Apple M5 (MacBook Pro `Mac17,2`, 10 logical cores, 16 GB), macOS 27.2.1 (26B131), AC power,
  coremltools 9.0, Xcode `coremlcompiler`. Fresh reboot at 23:32:26 MSK; benchmark window
  23:38:33–23:40:13 MSK (~6 min uptime). Load average 4.42/5.83/3.65 at start and 4.74/5.47/3.74 at
  end (shared host: WindowServer, DSH renderer, Clash); no other benchmark process; no thermal
  warnings (`pmset -g therm`).
- Harness: `tools/kyu-bench.swift` (raw `MLModel.prediction`, preallocated fp16 I/O, 6 warmup +
  20 timed iterations). Values are per-frame medians; **every** model/size is the median of 3
  separate processes. Run-to-run noise is roughly ±5–10%.
- Cold/warm: the `bench` fastPrediction cache was moved away before the session, so the first
  optimized run per model/size is a true cold specialization; the next three runs are warm. Baseline
  load is from the first baseline process.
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

| model | size | baseline | optimized (fastPrediction + IOSurface) | speedup | optimized FPS | cold load (one-time) | warm load |
|---|---|---:|---:|---:|---:|---:|---:|
| `grainkyu_v1_mac` | 1080p→4K | 10.952 ms | **6.949 ms** | 1.576× | 143.9 | 15.05 s | 14.1 ms |
| | 720p→1440p | 4.657 ms | **3.443 ms** | 1.353× | 290.4 | 1.15 s | 14.4 ms |
| `grainkyu_restore_v1` | 1080p→1080p | 1.803 ms | **0.952 ms** | 1.894× | 1050.4 | 0.219 s | 13.2 ms |
| | 720p→720p | 0.808 ms | **0.479 ms** | 1.687× | 2087.7 | 0.130 s | 13.5 ms |
| `grainkyu_v2` | 1080p→4K | 82.112 ms | **64.529 ms** | 1.272× | 15.5 | 11.21 s | 16.9 ms |
| | 720p→1440p | 37.523 ms | **27.779 ms** | 1.351× | 36.0 | 13.91 s | 16.5 ms |
| `grainkyu_v2_soft` | 1080p→4K | — | **= v2** | — | — | — | — |
| | 720p→1440p | — | **= v2** | — | — | — | — |
| `grainkyu_v2_speed` | 1080p→4K | 41.271 ms | **27.768 ms** | 1.486× | 36.0 | 16.37 s | 16.2 ms |
| | 720p→1440p | 17.986 ms | **12.073 ms** | 1.490× | 82.8 | 3.79 s | 15.5 ms |

Notes:
- Cold load is the first `fastPrediction` load after the bench cache was removed (fresh
  specialization); warm load is the median of the next three loads of the same model/path/executable.
  Cold specialization is one-time (cache in `~/Library/Caches/bench/…` for the `bench` executable;
  `kyu-bench` uses its own cache); see `cache-and-warmup.md`.
- Fresh boot lowers baselines more than optimized timings: the earlier long-uptime session measured
  v2 90.55 ms and v2_speed 44.35 ms baseline vs 65.46/28.36 ms optimized (1.38–1.56×); on this fresh
  boot baselines are 82.11/41.27 ms and optimized 64.53/27.77 ms (1.27–1.49×). Compare
  baseline/optimized pairs within one session; do not mix absolute numbers across sessions.
- `v2_speed` optimized at 1080p (27.77 ms) is below the 41.67 ms budget of 24 fps **model-only**; its
  baseline (41.27 ms) is borderline. A full player adds RGB conversion/readback (~3 ms), decode and
  VO, so optimized headroom matters. `v2` at 1080p (64.53 ms) is ~1.55× over budget; at 720p both fit
  (`v2` 27.78 ms, `v2_speed` 12.07 ms). Detail/quality-oriented v2 is not intended as a 24 fps 1080p
  model on M5; v1_mac is the 1080p real-time model.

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
  от сети, coremltools 9.0, Xcode `coremlcompiler`. Свежая перезагрузка в 23:32:26 MSK; окно
  замеров 23:38:33–23:40:13 MSK (~6 минут uptime). Load average 4.42/5.83/3.65 на старте и
  4.74/5.47/3.74 в конце (общий хост: WindowServer, DSH renderer, Clash); других процессов
  бенчмарка нет; тепловых предупреждений нет (`pmset -g therm`).
- Стенд: `tools/kyu-bench.swift` (сырой `MLModel.prediction`, заранее выделенные fp16 I/O, 6
  прогревочных + 20 замеряемых итераций). Значения — медианы на кадр; **каждая** модель/размер —
  медиана 3 отдельных процессов. Шум между запусками примерно ±5–10%.
- Cold/warm: кэш fastPrediction для `bench` был убран перед сессией, поэтому первый оптимизированный
  запуск для каждой модели/размера — настоящая холодная специализация; следующие три запуска —
  тёплые. Загрузка baseline взята из первого baseline-процесса.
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

| модель | размер | baseline | optimized (fastPrediction + IOSurface) | ускорение | optimized FPS | cold load (однократно) | warm load |
|---|---|---:|---:|---:|---:|---:|---:|
| `grainkyu_v1_mac` | 1080p→4K | 10.952 ms | **6.949 ms** | 1.576× | 143.9 | 15.05 s | 14.1 ms |
| | 720p→1440p | 4.657 ms | **3.443 ms** | 1.353× | 290.4 | 1.15 s | 14.4 ms |
| `grainkyu_restore_v1` | 1080p→1080p | 1.803 ms | **0.952 ms** | 1.894× | 1050.4 | 0.219 s | 13.2 ms |
| | 720p→720p | 0.808 ms | **0.479 ms** | 1.687× | 2087.7 | 0.130 s | 13.5 ms |
| `grainkyu_v2` | 1080p→4K | 82.112 ms | **64.529 ms** | 1.272× | 15.5 | 11.21 s | 16.9 ms |
| | 720p→1440p | 37.523 ms | **27.779 ms** | 1.351× | 36.0 | 13.91 s | 16.5 ms |
| `grainkyu_v2_soft` | 1080p→4K | — | **= v2** | — | — | — | — |
| | 720p→1440p | — | **= v2** | — | — | — | — |
| `grainkyu_v2_speed` | 1080p→4K | 41.271 ms | **27.768 ms** | 1.486× | 36.0 | 16.37 s | 16.2 ms |
| | 720p→1440p | 17.986 ms | **12.073 ms** | 1.490× | 82.8 | 3.79 s | 15.5 ms |

Примечания:
- Cold load — первая загрузка `fastPrediction` после удаления кэша `bench` (свежая специализация);
  warm load — медиана следующих трёх загрузок той же модели/пути/исполняемого файла. Холодная
  специализация одноразовая (кэш в `~/Library/Caches/bench/…` для исполняемого файла `bench`;
  у `kyu-bench` свой кэш); см. `cache-and-warmup.md`.
- Свежая перезагрузка снижает baseline сильнее, чем optimized: в предыдущей сессии после долгого
  uptime было v2 90.55 мс и v2_speed 44.35 мс baseline против 65.46/28.36 мс optimized
  (1.38–1.56×); после свежей перезагрузки — 82.11/41.27 мс baseline и 64.53/27.77 мс optimized
  (1.27–1.49×). Сравнивайте пары baseline/optimized внутри одной сессии; не смешивайте абсолютные
  числа из разных сессий.
- Оптимизированный `v2_speed` при 1080p (27.77 мс) укладывается в бюджет 41.67 мс для 24 fps
  **только на модель**; его baseline (41.27 мс) — на грани. Полный плеер добавляет
  RGB-конвертацию/чтение обратно (~3 мс), декодирование и VO, поэтому запас optimized важен. `v2`
  при 1080p (64.53 мс) превышает бюджет примерно в 1.55×; на 720p укладываются обе модели (`v2`
  27.78 мс, `v2_speed` 12.07 мс). Ориентированный на детализацию/качество v2 не рассчитан на
  24 fps при 1080p на M5; v1_mac — это 1080p real-time модель.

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
