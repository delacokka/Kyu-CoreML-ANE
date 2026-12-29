[English](#english) · [Русский](#russian)

<a id="english"></a>
# Optimization notes

This is the list of techniques that produced measurable wins (and where they came from). Numbers are
on Apple M5 / macOS 27.2.1; see `benchmarks.md` for protocol and `results.json` for data.

## 1. Keep the whole graph on the ANE

- Hand-built MIL graphs (no TorchScript/ONNX fallback) for each model family; fp16 weights copied
  bit-exact from ONNX initializers (`scripts/convert.py`).
- `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`.
- MLComputePlan: **100% of operations ANE-preferred** for every model — restore 8/8, v1 16/16,
  v2 78/78, v2_soft 78/78, v2_speed 51/51. No CPU/GPU fallback ops.
- `grainkyu_v2_soft` reuses the exact v2 MIL graph (verified same topology, params and MACs).

## 2. `fastPrediction` specialization (largest model-level win)

```swift
let cfg = MLModelConfiguration()
cfg.computeUnits = .cpuAndNeuralEngine
if #available(macOS 15.0, *) {
    let hints = MLOptimizationHints()
    hints.specializationStrategy = .fastPrediction
    cfg.optimizationHints = hints
}
```

- v2 family (fresh boot): **1.27–1.49×** (v2 1080p 82.11→64.53 ms, v2_speed 1080p 41.27→27.77 ms,
  v2 720p 37.52→27.78 ms, v2_speed 720p 17.99→12.07 ms).
- v1_mac 1.55×/1.36×; restore 1.79×/1.61× (current model-only table). Original research phase: v1 11.35→6.94 ms.
- **Bit-identical output** vs baseline (sha256 matched); it changes scheduling/compilation, not math.
- One-time per executable + model path + OS build + ANE target; cached under
  `~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache/<osbuild>/`.
  Cold specialization (fresh cache): v2/v2_speed ~3.8–16.4 s per model (1080p/720p),
  v1_mac 15.05 s/1.15 s, restore 0.22 s/0.13 s. Warm loads ~13–17 ms. See `cache-and-warmup.md`.

## 3. IOSurface / CVPixelBuffer-backed I/O

- `MLMultiArray(pixelBuffer:shape:)` on a `CVPixelBuffer` with IOSurface + Metal compatibility,
  `kCVPixelFormatType_OneComponent16Half`, NCHW contiguous; `outputBackings` for the output.
- Removes extra copies at the ANE↔CPU boundary; raw v1: `fastPrediction` with regular I/O
  7.28 ms → 6.94 ms with pixelbuffer I/O; peak memory footprint 156 → 94 MB in the research harness.
- `fill` (RGB48→fp16) and `read` (fp16→RGB48 4K) run as NEON CPU kernels
  (`mpv/grainkyu_simd.h`); the async pipeline overlaps them with ANE prediction.
- Filter kernels: `readback` uses FP32 scaling,
  `FCVTNU` and saturating `UQXTN` (`read` 2.63 → 1.94 ms; F4 +4.9%, bit-identical);
  luma saturates to 255 instead of wrapping `white→0`, fixing flash reuse
  (26/26 bit-exact). See `filter-findings.md`.

## 4. Held-frame reuse (Rule V2 + same-buffer fast path)

- Detection: RGB48→luma (NEON), 8×8-tile max mean abs diff `D`, 4×4-region max abs signed mean
  `fade`; 2-frame look-ahead; `D ≤ 2.5` and `fade ≤ 0.15`; max run 24; same-buffer fast path for
  repeated `mp_image` buffers; first two and last two frames always upscale.
- On 480-frame test clips: **hold_static 95.42% reuse**, **hold_cut 95.42%**, **mixed 19.17%**,
  **F4 moving 0%**; reuse decisions are identical between the serial and async filter paths.
- Detector cost: 0.56 ms/frame (F4) to 1.60 ms/frame (hold), including RGB48→luma.
- Attribution: the Rule V2 decision rule/thresholds come from AnimeJaNai's held-frame reuse
  design; the same-buffer fast path follows Aroha's reuse work. The C/NEON implementation, filter
  integration and measurements are our own. See `THIRD_PARTY_NOTICES.md`.
- In the real filter, reuse avoids inference on reused frames; with 95% reuse on held content the
  headless filter reaches >300 fps for v1_mac; on moving F4 0% is reused and reuse adds only
  ~0.6 ms/frame of detector cost (profile `luma`+`diff`).
- Reuse/filter optimizations: early 8×8-tile exit on `D > T`, `memcmp` fast path,
  D-only look-ahead, anchor release when `reuse=no` (`diff` hold 1.30 → 0.32 ms, F4 0.31 → 0.01 ms;
  hold 308 → 425 fps; identical decisions). On reuse the output now copies `fields`, `pict_type`,
  `nominal_fps` from the current input (metadata fix; `bad_meta` flash 31 → 0, frag6 49 → 0,
  Bleach 113 → 0). Reuse remains approximate, not bit-exact; see `filter-findings.md`.

## 5. Cold-start fallback (production filter)

- Load regular `.mlmodelc` first and start upscaling immediately; after warmup start background
  `fastPrediction` specialization; atomically swap when ready.
- Cold first-pos ~0.36 s (vs 15.3 s if fastPrediction load blocks); first frames run regular model
  (~10.7–12 ms pred) and the filter still meets 24 fps.
- Background specialization completes in ~15–25 s; cache persists for next launches. If the process
  exits earlier the cache may not complete; next launch retries (no crash). Helper-process prewarm is
  **not** a substitute: cache key includes executable identity (see `cache-and-warmup.md`).

## 6. Async pipeline (experimental, not in production filter)

Worker thread executes only Core ML prediction; filter/main thread does fill/read, luma/diff,
reuse decisions and output emission. Two engine slots + output queue; serial-identical reuse
semantics and bit-identical frames.

| workload (480 frames, warm) | serial steady | async steady | gain | RSS delta |
|---|---:|---:|---:|---:|
| F4 `upscale` reuse=no | 91.1 fps | **138.2 fps** | +51.7% | +70 MB |
| F4 `upscale` reuse=yes | 86.8 fps | **131.9 fps** | +51.9% | +70 MB |
| F4 `both` reuse=no | 82.2 fps | **118.5 fps** | +44.2% | +88 MB |
| F4 `both` reuse=yes | 78.8 fps | **118.0 fps** | +49.7% | +88 MB |
| mixed `upscale` reuse=yes (19%) | 100.8 fps | **150.3 fps** | +49.1% | — |
| mixed `both` reuse=yes | 92.6 fps | **135.4 fps** | +46.2% | — |
| hold_static `upscale` reuse=yes (95%) | 339.0 fps | **379.2 fps** | +11.9% | +109 MB |
| hold_static `both` reuse=yes | 335.4 fps | **372.4 fps** | +11.0% | +109 MB |
| F4 `restore` | 265.2 fps | 293.0 fps | +10.5% | — |
| hold_static `restore` | 414.5 fps | 421.8 fps | +1.8% | — |

Trade-offs: prototype uses two full engine instances (+70–140 MB RSS), adds threads/outq and
complexity; on 24 fps it gives **no FPS benefit** and raises CPU time/frame by 7.6–11.1% and RSS by
73–122 MB; `restore`/held content gain little. The production design should share models and use two
I/O slots. Prototype source: `mpv/vf_grainkyu_async.m`; analysis in the research report.

## 7. Hybrid ANE + GPU (experimental)

Second model instance on `.cpuAndGPU` sharing work with ANE: raw throughput 1080p 142.4→181.8 fps
(+27.7%), 720p 285.9→374.8 fps (+31.1%). Costs: ~+210 MB, GPU-frame latency ~21 ms, power/heat;
GPU output was numerically closer to ORT (81.03 dB vs ANE 71.78 dB; GPU vs ANE 71.71 dB). Not a
default for 24 fps; see `negative-results.md` and the research report.

## 8. 24 fps / energy

At real 24 fps (480 F4 frames, ~20.7 s, `vo=null`, `hwdec=videotoolbox-copy`), both serial and
async keep up with no drops; async adds +7.6–11.1% CPU time/frame and +73–122 MB RSS, no energy
gain. For 24 fps/battery, use the serial Tier-1 path. `powermetrics` requires root; CPU time,
instructions, cycles, ANE component and RSS were used as proxies. Details: research report §0.6.

Headless filter/V2 test: `v2_speed` fits a 1080p→4K 24 fps budget
(31.32 ms untimed; timed p99 31.64 ms; `over_budget=0`; ~10 ms reserve) but measured much more
expensive than V1 Fast (+7.11 W chip, +294 mJ/frame, +126%). It remains outside the filter; see
`filter-findings.md`.

## 9. What did not help

See `negative-results.md`: graph fusions (unshuffle+stem, Conv6×6, no pixel-shuffle), batch >1,
int8 weight/activation quantization, 8-bit palettization, MLTensor path, private Core ML options,
two ANE instances, custom Metal kernels, helper-process prewarm.

---

<a id="russian"></a>
# Заметки об оптимизациях

Это список техник, давших измеримый выигрыш (и откуда они взялись). Числа — на Apple M5 /
macOS 27.2.1; протокол см. в `benchmarks.md`, данные — в `results.json`.

## 1. Держать весь граф на ANE

- Собранные вручную MIL-графы (без TorchScript/ONNX fallback) для каждого семейства моделей;
  fp16-веса скопированы побитово из ONNX-инициализаторов (`scripts/convert.py`).
- `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`.
- MLComputePlan: **100% операций с предпочтением ANE** для каждой модели — restore 8/8, v1 16/16,
  v2 78/78, v2_soft 78/78, v2_speed 51/51. Нет ни одной операции с fallback на CPU/GPU.
- `grainkyu_v2_soft` использует тот же MIL-граф, что v2 (проверены совпадение топологии, параметров
  и MACs).

## 2. Специализация `fastPrediction` (самый большой выигрыш на уровне модели)

```swift
let cfg = MLModelConfiguration()
cfg.computeUnits = .cpuAndNeuralEngine
if #available(macOS 15.0, *) {
    let hints = MLOptimizationHints()
    hints.specializationStrategy = .fastPrediction
    cfg.optimizationHints = hints
}
```

- Семейство v2 (свежая перезагрузка): **1.27–1.49×** (v2 1080p 82.11→64.53 мс, v2_speed 1080p
  41.27→27.77 мс, v2 720p 37.52→27.78 мс, v2_speed 720p 17.99→12.07 мс).
- v1_mac 1.55×/1.36×; restore 1.79×/1.61× (текущая model-only таблица). На этапе исходного исследования:
  v1 11.35→6.94 мс.
- **Побитово идентичный выход** относительно baseline (sha256 совпал); меняются планирование и
  компиляция, а не математика.
- Одноразово на исполняемый файл + путь к модели + сборку ОС + ANE-таргет; кэшируется в
  `~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache/<osbuild>/`.
  Холодная специализация (свежий кэш): v2/v2_speed ~3.8–16.4 с на модель (1080p/720p),
  v1_mac 15.05 с/1.15 с, restore 0.22 с/0.13 с. Тёплая загрузка ~13–17 мс. См. `cache-and-warmup.md`.

## 3. IOSurface / CVPixelBuffer-backed I/O

- `MLMultiArray(pixelBuffer:shape:)` на `CVPixelBuffer` с IOSurface + Metal-совместимостью,
  `kCVPixelFormatType_OneComponent16Half`, непрерывный NCHW; `outputBackings` для выхода.
- Убирает лишние копии на границе ANE↔CPU; для v1: `fastPrediction` с обычным I/O 7.28 мс →
  6.94 мс с pixelbuffer I/O; пиковое потребление памяти 156 → 94 МБ в исследовательском стенде.
- `fill` (RGB48→fp16) и `read` (fp16→RGB48 4K) работают как NEON-ядра на CPU
  (`mpv/grainkyu_simd.h`); async-пайплайн перекрывает их предсказанием на ANE.
- Ядра фильтра: `readback` использует FP32-масштаб, `FCVTNU` и
  насыщающий `UQXTN` (`read` 2.63 → 1.94 мс; F4 +4.9%, побитово совпадает); luma насыщается до 255
  вместо wrap `white→0`, исправляя reuse вспышек (26/26 побитово). См. `filter-findings.md`.

## 4. Reuse удержанных кадров (Rule V2 + same-buffer fast path)

- Детектор: RGB48→luma (NEON), 8×8-tile max mean abs diff `D`, 4×4-region max abs signed mean
  `fade`; look-ahead на 2 кадра; `D ≤ 2.5` и `fade ≤ 0.15`; max run 24; same-buffer fast path для
  повторяющихся буферов `mp_image`; первые два и последние два кадра всегда апскейлятся.
- На тестовых клипах 480 кадров: **hold_static 95.42% reuse**, **hold_cut 95.42%**, **mixed 19.17%**,
  **F4 (движение) 0%**; решения reuse идентичны между последовательным и async-путями фильтра.
- Стоимость детектора: 0.56 мс/кадр (F4) — 1.60 мс/кадр (hold), включая RGB48→luma.
- Атрибуция: правило и пороги Rule V2 взяты из дизайна held-frame reuse AnimeJaNai; подход
  same-buffer fast path — из работ Aroha по reuse. Реализация на C/NEON, интеграция в фильтр и
  измерения — наши. См. `THIRD_PARTY_NOTICES.md`.
- В реальном фильтре reuse избегает инференса на переиспользуемых кадрах; при 95% reuse на статике
  headless-фильтр достигает >300 fps для v1_mac; на движущемся F4 reuse 0%, и reuse добавляет лишь
  ~0.6 мс/кадр стоимости детектора (профиль `luma`+`diff`).
- Оптимизации reuse/фильтра: ранний выход из 8×8-плиток при `D > T`, `memcmp`,
  D-only look-ahead, освобождение anchor при `reuse=no` (`diff` hold 1.30 → 0.32 мс, F4 0.31 → 0.01 мс;
  hold 308 → 425 fps; решения совпадают). При reuse в выход копируются `fields`, `pict_type`,
  `nominal_fps` текущего входа (metadata fix; `bad_meta` flash 31 → 0, frag6 49 → 0, Bleach 113 → 0).
  Reuse остаётся приближённым, не побитово точным; см. `filter-findings.md`.

## 5. Cold-start fallback (production-фильтр)

- Сначала загружается обычная `.mlmodelc`, и апскейлинг стартует сразу; после прогрева в фоне
  запускается `fastPrediction`-специализация; когда готова — атомарная подмена.
- Cold first-pos ~0.36 с (против 15.3 с, если загрузка fastPrediction блокирует); первые кадры идут
  через обычную модель (~10.7–12 мс pred), и фильтр всё ещё укладывается в 24 fps.
- Фоновая специализация завершается за ~15–25 с; кэш сохраняется для следующих запусков. Если
  процесс завершился раньше, кэш может не успеть; следующий запуск повторит попытку (без краша).
  Prewarm из helper-процесса — **не** замена: ключ кэша включает идентичность исполняемого файла
  (см. `cache-and-warmup.md`).

## 6. Async-пайплайн (экспериментальный, не в production-фильтре)

Worker-поток выполняет только предсказание Core ML; фильтр/главный поток делает fill/read,
luma/diff, решения reuse и выдачу кадров. Два слота движка + очередь выхода; семантика reuse
идентична последовательной, кадры побитово совпадают.

| нагрузка (480 кадров, тёплый кэш) | serial steady | async steady | выигрыш | Δ RSS |
|---|---:|---:|---:|---:|
| F4 `upscale` reuse=no | 91.1 fps | **138.2 fps** | +51.7% | +70 МБ |
| F4 `upscale` reuse=yes | 86.8 fps | **131.9 fps** | +51.9% | +70 МБ |
| F4 `both` reuse=no | 82.2 fps | **118.5 fps** | +44.2% | +88 МБ |
| F4 `both` reuse=yes | 78.8 fps | **118.0 fps** | +49.7% | +88 МБ |
| mixed `upscale` reuse=yes (19%) | 100.8 fps | **150.3 fps** | +49.1% | — |
| mixed `both` reuse=yes | 92.6 fps | **135.4 fps** | +46.2% | — |
| hold_static `upscale` reuse=yes (95%) | 339.0 fps | **379.2 fps** | +11.9% | +109 МБ |
| hold_static `both` reuse=yes | 335.4 fps | **372.4 fps** | +11.0% | +109 МБ |
| F4 `restore` | 265.2 fps | 293.0 fps | +10.5% | — |
| hold_static `restore` | 414.5 fps | 421.8 fps | +1.8% | — |

Компромиссы: прототип использует два полных экземпляра движка (+70–140 МБ RSS), добавляет
потоки/очередь выхода и сложность; на 24 fps он **не даёт прироста FPS**, увеличивает CPU-время на
кадр на 7.6–11.1% и RSS на 73–122 МБ; `restore` и статичный контент выигрывают мало. В production
нужно делить модели и использовать два I/O-слота. Исходник прототипа: `mpv/vf_grainkyu_async.m`;
анализ — в исследовательском отчёте.

## 7. Гибрид ANE + GPU (экспериментальный)

Второй экземпляр модели на `.cpuAndGPU` делит работу с ANE: сырая пропускная способность 1080p
142.4→181.8 fps (+27.7%), 720p 285.9→374.8 fps (+31.1%). Цена: ~+210 МБ, задержка GPU-кадра ~21 мс,
питание/нагрев; выход GPU был численно ближе к ORT (81.03 дБ против 71.78 дБ у ANE; GPU против ANE
71.71 дБ). Не вариант по умолчанию для 24 fps; см. `negative-results.md` и исследовательский отчёт.

## 8. 24 fps / энергопотребление

При реальных 24 fps (480 кадров F4, ~20.7 с, `vo=null`, `hwdec=videotoolbox-copy`) и serial, и
async успевают без пропусков; async добавляет +7.6–11.1% CPU-времени на кадр и +73–122 МБ RSS, без
энергетического выигрыша. Для 24 fps/батареи используйте последовательный Tier-1 путь.
`powermetrics` требует root; в качестве прокси использовались CPU-время, инструкции, циклы,
компонент ANE и RSS. Подробности: исследовательский отчёт §0.6.

Headless-тест фильтра/V2: `v2_speed` укладывается в бюджет 1080p→4K 24 fps
(31.32 мс untimed; timed p99 31.64 мс; `over_budget=0`; запас ~10 мс), но измеренно существенно
дороже V1 Fast (+7.11 Вт chip, +294 мДж/кадр, +126%). В фильтр не включён; см.
`filter-findings.md`.

## 9. Что не помогло

См. `negative-results.md`: объединение операций в графе (unshuffle+stem, Conv6×6, без
pixel-shuffle), batch >1, квантование int8 весов/активаций, 8-битная палитра, MLTensor, приватные
опции Core ML, два экземпляра ANE, кастомные Metal-ядра, prewarm из helper-процесса.
