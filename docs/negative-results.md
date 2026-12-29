[English](#english) · [Русский](#russian)

<a id="english"></a>
# Negative results (what did not help)

All measurements on Apple M5 / macOS 27.2.1. These are useful to avoid repeating work; details and
raw numbers are in the research report (`REPORT.md` in the research workspace).

## Graph rewrites (all exact / verified against the reference)

With fastPrediction + IOSurface I/O, 1080p→4K v1 graph variants:

| variant | ops | median | result |
|---|---:|---:|---|
| baseline v1 | 16 | **6.94 ms** | best |
| `same_pad` | 16 | 6.92 ms | noise |
| `unshuffle_stem` (pixel_unshuffle + Conv3×3 12→40) | 16 | 7.31 ms | slower |
| `fused6` (one Conv6×6 s2 3→40) | 15 | 7.32 ms | slower |
| `no_shuffle` (48×540×960 output, CPU shuffle) | 15 | 7.08 ms | slower |
| `fused_a0` (A0∘stem in one Conv5×5) | 16 | — | rejected: stem bias vs zero pad at borders, border error ~1.1 |

The ANE planner already schedules the 16-op v1 graph well; larger fused kernels / extra permutes
lose more than the reduced MAC count buys. `grainkyu_v2` and `v2_speed` are already hand-fused
SPAN graphs, so no similar rewrite applies.

## Batching

`baseline_b2` (input `[2,3,1080,1920]`): 16.45 ms/batch = **8.23 ms/frame** vs 6.94 ms for batch 1;
ANE gets no benefit from batch 2. B4 not pursued. Batching also multiplies output memory.

## Quantization / weight compression

| method | speed | quality vs baseline | result |
|---|---:|---|---|
| int8 per-channel weights | — | broken output (PSNR −36.5 dB, range up to ~101) | unusable on ANE/MLProgram in this form |
| 8-bit k-means, per-grouped-channel weights | 6.96 ms | bit-identical | no speedup, no meaningful size gain |
| int8 activations (1-frame calibration) | 7.61 ms | PSNR 45.92 dB, MAE 4e-3, maxabs 0.036 | slower and lossy |

The model is compute-bound in FP16 on ANE; smaller weights do not speed it up, and int8 activations
add quant/dequant work plus quality loss.

## Runtime / private options

- MLTensor Swift API (`prediction(from: [String: MLTensor])`): fastPrediction 8.36–8.69 ms vs
  6.94 ms; non-fast 13.09 vs 11.35 ms — slower (allocation per call).
- `preparesLazily`, concurrency hints, manual `prepare`, `specializationUsesMPSGraphExecutable=false`,
  experimental E5/BNNS flags: within noise (6.95–7.04 ms).
  `usePrecompiledE5Bundle=true` 11.0 ms; `experimentalMLE5EngineUsage=1` 11.3 ms.
- Two concurrent ANE instances: 144.4 fps aggregate (same as one ANE; ANE is one engine).
- ANE + GPU with equal frame split: 101 fps (GPU bottleneck); with non-fast ANE: 102.5 fps.
- Custom Metal kernels / MPSGraph: earlier project data MPSGraph 17.18 ms, MPP 15.98 ms vs ANE
  11.06 ms baseline (6.94 ms with fastPrediction); custom kernels slower. Not competitive for v1.

## Hybrid ANE + GPU

Raw shared-queue throughput: 1080p 142.4→181.8 fps (+27.7%), 720p 285.9→374.8 fps (+31.1%);
GPU output closer to ORT (81.03 dB vs 71.78 dB) and GPU↔ANE 71.71 dB. Costs: ~+210 MB peak memory,
GPU frame latency ~21 ms, more power/heat, reorder/scheduling complexity. Not useful at 24 fps;
optional high-throughput mode only.

## Async pipeline

Real win on moving content (+44–52% steady; see `optimizations.md`), but:
- +70–140 MB in prototype (two full engine instances);
- +7.6–11.1% CPU time and +73–122 MB at 24 fps with **no FPS gain**;
- little/no benefit for `restore` and held content; adds threads/outq/complexity.
Prototype only; not in the production filter.

## Process/helper prewarm

`prewarm_app` helper with the app's bundle id does not warm the app process: cache key includes the
executable identity (verified `prewarm_app` → `loadprobe` miss, 15.6 s cold). See
`cache-and-warmup.md`. In-process fallback is the reliable path.

## 24 fps energy

Real 24 fps: no throughput benefit; async CPU +7.6–11.1%, RSS +73–122 MB; exact watts could not be
measured (`powermetrics` requires root). CPU time, instructions, cycles, ANE component and RSS
proxies show no energy advantage for async at 24 fps. Serial is preferred there.

## Filter reuse experiments

- **Exact byte-identical reuse (V2 Speed)** — only 14/1920 (0.73%) on frag6, 15/515 (2.91%) on
  Bleach, 0/480 on F4; no time/energy win confirmed. Deferred for ordinary video.
- **Rule V2** — approximate: changed RGB in 259/261 and 263/265 repeats (frag6/Bleach), and left
  stale `pict_type` before the metadata fix. Not bit-exact.
- **RGB guard G8/G16** — G8 left 3 frames/5 pixels ≥32 on Bleach (G16: 10/21); neither passed a
  zero-≥32 bound; G8 cost +17.4% time on Bleach vs R. Not default.
- **Partial 1280×720 upscale** — bit-exact in parity, but only 72/1920 and 47/515 changed frames
  fit one window; best common 1728×672 saves just 4.18% area. Deferred.
- **Aroha-inspired B (buffer pointers)** — 0 hits on software decode (0/1920, 0/480); ~0.002 ms/frame.
- **Aroha-inspired Y (YUV thresholds)** — faster than R/G8 but worse than G8 (frag6: 4 frames/34
  pixels ≥32 vs 0; `mae_all` 0.00956 vs 0.00709); invalid on Bleach due to PTS gaps (errors=1).
- **`both/packed` in the real filter** — model-only −4.09%, but `pred` +0.43% and `total` +0.10%
  in the filter; no energy confirmation.
- **`restore/center`, `restore/skip`, `both/skip`, `split`** — not bit-exact on ANE or slower.
- **V2 Speed at 24 fps** — fits the budget (31.3 ms, p99 31.6 ms, no over-budget frames) but costs
  +7.11 W chip / +294 mJ/frame vs V1 Fast; not wired into the filter.

Full numbers: [`filter-findings.md`](filter-findings.md).

---

<a id="russian"></a>
# Отрицательные результаты (что не помогло)

Все измерения — на Apple M5 / macOS 27.2.1. Они полезны, чтобы не повторять работу; детали и сырые
числа — в исследовательском отчёте (`REPORT.md` в исследовательском workspace).

## Переписывание графа (всё точное / проверено против референса)

С fastPrediction + IOSurface I/O, варианты графа v1 для 1080p→4K:

| вариант | ops | медиана | результат |
|---|---:|---:|---|
| baseline v1 | 16 | **6.94 мс** | лучший |
| `same_pad` | 16 | 6.92 мс | шум |
| `unshuffle_stem` (pixel_unshuffle + Conv3×3 12→40) | 16 | 7.31 мс | медленнее |
| `fused6` (один Conv6×6 s2 3→40) | 15 | 7.32 мс | медленнее |
| `no_shuffle` (выход 48×540×960, shuffle на CPU) | 15 | 7.08 мс | медленнее |
| `fused_a0` (A0∘stem в одном Conv5×5) | 16 | — | отклонён: bias stem против zero pad на границах, ошибка на границе ~1.1 |

Планировщик ANE уже хорошо раскладывает граф v1 из 16 операций; большие объединённые ядра и
лишние перестановки теряют больше, чем даёт сокращение MAC. `grainkyu_v2` и `v2_speed` уже
вручную объединённые SPAN-графы, поэтому аналогичное переписывание к ним неприменимо.

## Батчинг

`baseline_b2` (вход `[2,3,1080,1920]`): 16.45 мс/батч = **8.23 мс/кадр** против 6.94 мс для
batch 1; ANE не получает выигрыша от batch 2. B4 не исследовался. Батчинг также умножает память под
выход.

## Квантование / сжатие весов

| метод | скорость | качество против baseline | результат |
|---|---:|---|---|
| int8 per-channel веса | — | сломанный выход (PSNR −36.5 дБ, диапазон до ~101) | непригодно на ANE/MLProgram в таком виде |
| 8-битный k-means, per-grouped-channel веса | 6.96 мс | побитово идентично | без ускорения и без заметного выигрыша по размеру |
| int8-активации (калибровка по 1 кадру) | 7.61 мс | PSNR 45.92 дБ, MAE 4e-3, maxabs 0.036 | медленнее и с потерями качества |

Модель упирается в вычисления FP16 на ANE; меньшие веса не ускоряют её, а int8-активации
добавляют quant/dequant и потери качества.

## Runtime / приватные опции

- MLTensor Swift API (`prediction(from: [String: MLTensor])`): fastPrediction 8.36–8.69 мс против
  6.94 мс; без fast 13.09 против 11.35 мс — медленнее (аллокация на каждый вызов).
- `preparesLazily`, concurrency hints, ручной `prepare`, `specializationUsesMPSGraphExecutable=false`,
  экспериментальные E5/BNNS-флаги: в пределах шума (6.95–7.04 мс).
  `usePrecompiledE5Bundle=true` 11.0 мс; `experimentalMLE5EngineUsage=1` 11.3 мс.
- Два одновременных экземпляра ANE: 144.4 fps суммарно (столько же, сколько один ANE; ANE — один
  движок).
- ANE + GPU с равным разделением кадров: 101 fps (бутылочное горлышко GPU); с не-fast ANE: 102.5 fps.
- Кастомные Metal-ядра / MPSGraph: данные проекта — MPSGraph 17.18 мс, MPP 15.98 мс против ANE
  11.06 мс baseline (6.94 мс с fastPrediction); кастомные ядра медленнее. Для v1 неконкурентоспособно.

## Гибрид ANE + GPU

Сырая пропускная способность общей очереди: 1080p 142.4→181.8 fps (+27.7%), 720p 285.9→374.8 fps
(+31.1%); выход GPU ближе к ORT (81.03 дБ против 71.78 дБ), GPU↔ANE 71.71 дБ. Цена: ~+210 МБ
пиковой памяти, задержка GPU-кадра ~21 мс, больше питания/тепла, сложность с переупорядочиванием и
планированием. Для 24 fps бесполезно; только опциональный режим высокой пропускной способности.

## Async-пайплайн

Реальный выигрыш на движущемся контенте (+44–52% steady; см. `optimizations.md`), но:
- +70–140 МБ в прототипе (два полных экземпляра движка);
- +7.6–11.1% CPU-времени и +73–122 МБ при 24 fps с **нулевым приростом FPS**;
- мало/нет пользы для `restore` и статичного контента; добавляет потоки/очередь/сложность.
Только прототип; не в production-фильтре.

## Prewarm через процесс/helper

Helper `prewarm_app` с bundle id приложения не прогревает процесс приложения: ключ кэша включает
идентичность исполняемого файла (проверено: `prewarm_app` → `loadprobe` промах, 15.6 с холодных).
См. `cache-and-warmup.md`. Надёжный путь — in-process fallback.

## Энергопотребление на 24 fps

Реальные 24 fps: прироста пропускной способности нет; async — CPU +7.6–11.1%, RSS +73–122 МБ;
точные ватты измерить не удалось (`powermetrics` требует root). Прокси (CPU-время, инструкции,
циклы, компонент ANE, RSS) не показывают энергетического преимущества async на 24 fps. Там
предпочтителен serial.

## Эксперименты reuse и фильтра

- **Точный побитовый reuse (V2 Speed)** — только 14/1920 (0.73%) frag6, 15/515 (2.91%) Bleach,
  0/480 F4; выигрыш по времени/энергии не подтверждён. Для обычного видео отложен.
- **Rule V2** — приближённый: менял RGB в 259/261 и 263/265 повторах (frag6/Bleach), а до metadata fix
  оставлял старый `pict_type`. Не побитово точный.
- **RGB-guard G8/G16** — у G8 оставались 3 кадра/5 пикселей ≥32 на Bleach (у G16 — 10/21); нулевая
  граница ≥32 не пройдена; G8 стоил +17.4% времени на Bleach относительно R. Не по умолчанию.
- **Частичный апскейл 1280×720** — побитово точен в parity, но в окно помещаются лишь 72/1920 и
  47/515 изменившихся кадров; лучшее общее окно 1728×672 экономит 4.18% площади. Отложено.
- **B по мотивам Aroha (указатели буферов)** — 0 попаданий при программном декодировании
  (0/1920, 0/480); ~0.002 мс/кадр.
- **Y по мотивам Aroha (YUV-пороги)** — быстрее R/G8, но хуже G8 (frag6: 4 кадра/34 пикселя ≥32
  против 0; `mae_all` 0.00956 против 0.00709); на Bleach не зачтён из-за PTS-разрывов (errors=1).
- **`both/packed` в реальном фильтре** — модельный −4.09%, но `pred` +0.43%, `total` +0.10%;
  энергия не подтверждена.
- **`restore/center`, `restore/skip`, `both/skip`, `split`** — не побитово точны на ANE или медленнее.
- **V2 Speed на 24 fps** — в бюджет укладывается (31.3 мс, p99 31.6 мс, без over-budget), но дороже
  V1 Fast на +7.11 Вт chip / +294 мДж/кадр; в фильтр не включён.

Полные числа: [`filter-findings.md`](filter-findings.md).
