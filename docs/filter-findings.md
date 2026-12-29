[English](#english) · [Русский](#russian)

<a id="english"></a>
# Filter findings and benchmark

This document records the filter-level changes, the 1080p filter benchmark and the filter
experiments that were deferred or rejected. Measurements are on Apple M5 (`Mac17,2`,
16 GB, macOS 27.2.1, AC). Model-level benchmarks live in `benchmarks/results.json`; model code and
conversion are unchanged. The production `v1`/`restore` filter includes the fixes listed first.

## Integrated filter changes

1. **`reuse` lab optimizations** — early 8×8-tile exit on `D > T`, `memcmp` fast path for equal luma,
   D-only look-ahead checks, anchor release when `reuse=no`. Decisions and verbose metrics are
   identical to the previous rule. `diff`: hold 1.30 → 0.32 ms/frame, F4 0.31 → 0.01 ms; hold wall
   308 → 425 fps (hold_cut 309 → 439); F4 unchanged.
2. **`readback`** — NEON FP16→RGB48 via FP32 scale, `FCVTNU` and saturating `UQXTN`.
   `read`: 2.63 → 1.94 ms/frame (−26%); F4 wall 68.2 → 71.5 fps (+4.9%); output bit-identical
   (4/4 frame dumps; 63 488 finite FP16 values).
3. **`luma`** — clamp/saturate luma to 255 instead of the old `white→0` wrap. On `flash_36`,
   `reuse=yes` output became bit-identical to `reuse=no` ground truth (26/26 frames); the old build
   differed on all 12 white frames. Decisions on ordinary clips are unchanged.
4. **Reuse metadata fix** — on reuse the output copies `fields`, `pict_type`, `nominal_fps` from the
   current input (previously only `pts`/`pkt_duration` were refreshed, leaving anchor metadata;
   `pict_type` was the field that actually differed). Lab verification: `bad_meta` flash 31 → 0,
   frag6 49 → 0, Bleach 113 → 0, with unchanged R decisions and `bad_rgb`; an instrumented filter
   run on `flash_36` showed anchor type I → current type P and `out_type == in_type` on all 31
   reused frames.

The filter sources are `mpv/vf_grainkyu.m` and `mpv/grainkyu_simd.h`; the standalone patch
`mpv/mpv-grainkyu-coreml-filter.patch` is 1 479 lines, 57 138 B, sha256 `29c463ae37…` and applies
to pristine mpv 0.42.0. Filter validation: clean build from the patch; F4 480 frames — 0 reuse;
`flash_36` — 31/36 reuse, all 36 dumps of `reuse=yes` equal `reuse=no`; `hold_static_480` —
458/480 reuse (95.4%), 401.7–416.6 fps; `verify_parity.py` — 16/16 PASS.

### Filter benchmark (1080p→4K, headless, reuse=off)

`tools/mpv_speed.py`, 480 frames of F4 at 1080p, `reuse=no`, `vo=null`, `hwdec=no`, untimed;
3 runs per mode, medians. Full mpv filter path: decode → RGB48 conversion → Core ML inference →
readback; no display output and no file encoding. Current lib sha256 `af008877…`. Raw runs and
hashes: [`benchmarks/filter_pipeline.json`](../benchmarks/filter_pipeline.json).

| Mode | Models | Output | ms/frame | FPS | total, ms | pred, ms | fill, ms | read, ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `upscale` | Grainkyu_v1_Mac | 3840×2160 | 10.30 | 97.3 | 9.35 | 7.11 | 0.47 | 1.76 |
| `both` | Restore_v1 + Grainkyu_v1_Mac | 3840×2160 | 11.32 | 88.5 | 10.31 | 8.08 | 0.48 | 1.76 |
| `restore` | Grainkyu_Restore_v1_1x | 1920×1080 | 3.28 | 305.6 | 2.09 | 1.05 | 0.56 | 0.48 |

`flash_36` quality is checked by dumps: `reuse=yes` equals `reuse=no` on **36/36** frames.
Metadata fix does not affect RGB or speed (`bad_meta` 31/49/113 → 0; instrumented flash: anchor
type I → output P). These are headless filter timings, not an energy or 24 fps display measurement.

## Filter experiments not integrated

- **Exact byte-identical reuse vs the rule (V2 Speed).** Exact repeats were only 14/1920 (0.73%)
  on frag6, 15/515 (2.91%) on Bleach and 0/480 on F4; no time or energy win was confirmed. The
  rule reused 261/265 frames but changed RGB in 259/261 and 263/265 repeats (and metadata before
  the fix). Exact is deferred for ordinary video; the rule is approximate, not exact.
- **RGB guard G8/G16.** G8 reduced pixels ≥32 from 5144 to 5 (3 frames, 5 pixels remain on Bleach);
  G16 left 21 pixels in 10 frames. Neither met a zero-≥32 bound; G8 cost +17.4% time on Bleach
  (+8.6% chip, +20.2% ANE) and +2.7% on frag6 vs R. Not enabled by default.
- **Partial regional upscale.** A 1280×720 patch was bit-exact FP16 in three test windows, but
  changed frames fit in one window only 72/1920 (frag6) and 47/515 (Bleach); best common window
  1728×672 would save only 4.18% balanced area. Deferred.
- **Aroha-inspired B (decoder buffer pointers)** — 0 hits on frag6 (0/1920) and F4 (0/480) under
  software decoding; pointer check ~0.002 ms/frame. The same-buffer fast path is already in the
  filter; VideoToolbox behaviour is untested. No new integration.
- **Aroha-inspired Y (YUV thresholds on the last full anchor)** — faster than R/G8
  (frag6: 27.33 vs 27.83/28.32 ms; detector 0.068 vs 0.361/0.408 ms) but worse than G8:
  `bad_rgb` 271/273, 4 frames/34 pixels ≥32, `mae_all` 0.00956 vs 0.00709. On Bleach it was
  invalidated by PTS gaps at frames 514/515 (`errors=1`). Not integrated; thresholds were not tuned.
- **`both/packed` in the real filter** — model-only exact −4.09%, but in the filter `pred` was
  +0.43% and `total` +0.10% (no speed win); energy advantage was not confirmed. Not replacing
  `restore→v1`.
- **`restore/center`, `restore/skip`, `both/skip`, `split`** — not bit-exact on ANE (84.3/75.2 dB),
  outlier maxabs 0.276, or slower; rejected for strict use.
- **V2 Speed at 24 fps.** Headless 1080p→4K fits the budget: 31.32 ms untimed, timed p99 31.64 ms,
  `over_budget=0`, ~10 ms reserve. Energy is much higher than V1 Fast: +7.11 W chip and
  +294 mJ/frame (+126%). It remains unwired; at most a separate quality mode if that trade-off is
  accepted. No V2-vs-V1 quality comparison was made in these tests.
- **Async pipeline / hybrid ANE+GPU** remain research prototypes; not used at 24 fps.

---

<a id="russian"></a>
# Находки по фильтру и бенчмарк

Документ фиксирует изменения фильтра, бенчмарк 1080p-фильтра и эксперименты, которые отложены
или отклонены. Измерения — на Apple M5 (`Mac17,2`, 16 ГБ, macOS 27.2.1, от
сети). Модельные бенчмарки — в `benchmarks/results.json`; код моделей и конвертация не менялись.
В production-фильтр `v1`/`restore` входят перечисленные ниже исправления.

## Изменения фильтра

1. **Lab-оптимизации `reuse`** — ранний выход из 8×8-плиток при `D > T`, `memcmp`-быстрый путь для
   равных luma, D-only проверки look-ahead, освобождение anchor при `reuse=no`. Решения и
   verbose-метрики совпадают с прежним правилом. `diff`: hold 1.30 → 0.32 мс/кадр, F4 0.31 → 0.01;
   hold wall 308 → 425 fps (hold_cut 309 → 439); F4 без изменений.
2. **`readback`** — NEON FP16→RGB48 через FP32-масштаб, `FCVTNU` и насыщающий `UQXTN`.
   `read`: 2.63 → 1.94 мс/кадр (−26%); F4 wall 68.2 → 71.5 fps (+4.9%); выход побитово совпадает
   (4/4 дампа; 63 488 конечных FP16).
3. **`luma`** — насыщение до 255 вместо старого wrap `white→0`. На `flash_36` вывод с `reuse=yes`
   стал побитово равен ground truth `reuse=no` (26/26 кадров); старый base отличался на всех
   12 белых кадрах. На обычных клипах решения не изменились.
4. **Metadata fix при reuse** — в выход копируются `fields`, `pict_type`, `nominal_fps` текущего
   входа (раньше обновлялись только `pts`/`pkt_duration`, и метаданные оставались от anchor;
   реально расходился `pict_type`). Лабораторная проверка: `bad_meta` flash 31 → 0, frag6 49 → 0,
   Bleach 113 → 0 при неизменных решениях R и `bad_rgb`; инструментированный прогон на
   `flash_36` показал тип anchor I → текущий P и `out_type == in_type` на всех 31 повторённом кадре.

Исходники фильтра — `mpv/vf_grainkyu.m` и `mpv/grainkyu_simd.h`; самостоятельный патч
`mpv/mpv-grainkyu-coreml-filter.patch` — 1 479 строк, 57 138 B, sha256 `29c463ae37…`, применяется
к чистому mpv 0.42.0. Проверка фильтра: чистая сборка из патча; F4 480 кадров — 0 reuse;
`flash_36` — 31/36 reuse, все 36 дампов `reuse=yes` равны `reuse=no`; `hold_static_480` —
458/480 reuse (95.4%), 401.7–416.6 fps; `verify_parity.py` — 16/16 PASS.

### Бенчмарк фильтра (1080p→4K, headless, reuse=off)

`tools/mpv_speed.py`, 480 кадров F4 в 1080p, `reuse=no`, `vo=null`, `hwdec=no`, untimed; по
3 прогона на режим, медианы. Полный путь mpv-фильтра: декодирование → конвертация в RGB48 →
инференс Core ML → readback; без вывода на экран и без кодирования в файл. Текущая lib sha256
`af008877…`. Сырые прогоны и хеши:
[`benchmarks/filter_pipeline.json`](../benchmarks/filter_pipeline.json).

| Режим | Модели | Выход | мс/кадр | FPS | total, мс | pred, мс | fill, мс | read, мс |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `upscale` | Grainkyu_v1_Mac | 3840×2160 | 10.30 | 97.3 | 9.35 | 7.11 | 0.47 | 1.76 |
| `both` | Restore_v1 + Grainkyu_v1_Mac | 3840×2160 | 11.32 | 88.5 | 10.31 | 8.08 | 0.48 | 1.76 |
| `restore` | Grainkyu_Restore_v1_1x | 1920×1080 | 3.28 | 305.6 | 2.09 | 1.05 | 0.56 | 0.48 |

Качество `flash_36` проверено дампами: `reuse=yes` равен `reuse=no` на **36/36** кадрах.
Metadata fix не влияет на RGB и скорость (`bad_meta` 31/49/113 → 0; инструментированный flash:
anchor type I → выход P). Это headless-тайминги фильтра, не энергия и не вывод на дисплей 24 fps.

## Эксперименты фильтра, не вошедшие в интеграцию

- **Точный побитовый reuse против rule (V2 Speed).** Точные повторы: 14/1920 (0.73%) frag6,
  15/515 (2.91%) Bleach, 0/480 F4; выигрыш по времени/энергии не подтверждён. Rule переиспользовал
  261/265 кадра, но менял RGB в 259/261 и 263/265 повторах (до фикса — и метаданные). Exact для
  обычного видео отложен; rule — приближённый, не точный.
- **RGB-guard G8/G16.** G8 сократил пиксели ≥32 с 5144 до 5 (на Bleach остаются 3 кадра/5 пикселей);
  G16 — 21 пиксель в 10 кадрах. Нулевая граница ≥32 не достигнута; G8 стоил +17.4% времени на
  Bleach (+8.6% chip, +20.2% ANE) и +2.7% на frag6 относительно R. По умолчанию не включён.
- **Частичный региональный апскейл.** Патч 1280×720 был побитово точен по FP16 в трёх окнах, но
  изменения целиком в окно помещаются лишь в 72/1920 (frag6) и 47/515 (Bleach); лучшее общее окно
  1728×672 дало бы лишь 4.18% сбалансированной площади. Отложено.
- **B по мотивам Aroha (указатели буферов декодера)** — 0 попаданий на frag6 (0/1920) и F4
  (0/480) при программном декодировании; проверка ~0.002 мс/кадр. Same-buffer fast path уже есть
  в фильтре; поведение с VideoToolbox не проверено. Новой интеграции нет.
- **Y по мотивам Aroha (YUV-пороги к последнему полному anchor)** — быстрее R/G8 (frag6:
  27.33 против 27.83/28.32 мс; detector 0.068 против 0.361/0.408 мс), но хуже G8: `bad_rgb`
  271/273, 4 кадра/34 пикселя ≥32, `mae_all` 0.00956 против 0.00709. На Bleach не зачтён из-за
  PTS-разрывов на кадрах 514/515 (`errors=1`). Не интегрирован; пороги не подбирались.
- **`both/packed` в реальном фильтре** — модельный точный −4.09%, но в фильтре `pred` +0.43%,
  `total` +0.10% (выигрыша нет); энергетическое преимущество не подтверждено. Не заменяет
  `restore→v1`.
- **`restore/center`, `restore/skip`, `both/skip`, `split`** — не побитово точны на ANE
  (84.3/75.2 дБ), выброс maxabs 0.276 или медленнее; отклонено для strict.
- **V2 Speed на 24 fps.** Headless 1080p→4K укладывается в бюджет: 31.32 мс untimed, timed p99
  31.64 мс, `over_budget=0`, запас ~10 мс. Энергия существенно выше V1 Fast: +7.11 Вт chip и
  +294 мДж/кадр (+126%). В фильтр не включён; максимум — отдельный quality-режим, если такой
  компромисс приемлем. Сравнения качества V2/V1 в этих тестах не было.
- **Async-пайплайн / гибрид ANE+GPU** остаются исследовательскими прототипами; на 24 fps не
  используются.
