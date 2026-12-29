[English](#english) · [Русский](#russian)

<a id="english"></a>
# mpv filter integration (real-time video)

The production inference pipeline for real-time playback is the mpv video filter in `mpv/`
(**LGPL-2.1-or-later**). It supports the player's v1/restore model set, ANE inference,
`fastPrediction`, IOSurface-backed I/O, held-frame reuse and the cold-start fallback.

## Files

| file | role |
|---|---|
| `mpv/vf_grainkyu.m` | production filter (`vf_grainkyu`), target mpv 0.42.0; reuse/readback/luma fixes and reuse metadata |
| `mpv/grainkyu_simd.h` | NEON RGB48↔fp16 (readback), saturated luma, 8×8 tile diff / 4×4 fade, `gk_can_reuse_luma` |
| `mpv/mpv-grainkyu-coreml-filter.patch` | full patch for pristine mpv 0.42.0 (filter + registration + meson); 1 479 lines, 57 138 B, sha256 `29c463ae37…` |
| `mpv/vf_grainkyu_async.m` | experimental async pipeline (worker + two slots); not in the production patch |

## Filter options

`--vf=grainkyu:mode=upscale|both|restore:reuse=yes|no:models-dir=...`

- `mode=upscale` — `grainkyu_v1_<W>x<H>.mlmodelc` (2×).
- `mode=restore` — `grainkyu_restore_v1_<W>x<H>.mlmodelc` (1×).
- `mode=both` — restore then V1 (`both`).
- `reuse=yes` (default) — Rule V2 held-frame reuse: 2-frame look-ahead, 8×8-tile diff ≤ 2.5,
  4×4 fade ≤ 0.15, max run 24, same-buffer fast path; last 2 frames always upscaled.
- `reuse-threshold`, `reuse-fade`, `reuse-max-run`, `verbose=yes`, `profile=yes`, `dump-dir`,
  `dump-max`.
- On reuse the filter copies `pts`, `pkt_duration`, `fields`, `pict_type`, `nominal_fps` from the
  current input; `params` (colour/HDR) come from the anchor.
- With VideoToolbox hardware decode use `hwdec=videotoolbox-copy`: the filter consumes software
  frames and converts them internally to RGB48LE.
- Models are resolved from `models-dir`, else `$LMPV_COREML_DIR`; missing models → passthrough
  with a warning. Frames are converted internally to RGB48LE, fp16 NCHW → Core ML → RGB48LE.

### Model naming for the filter

`scripts/convert.py` writes `grainkyu_v1_mac_<W>x<H>.mlmodelc` and
`grainkyu_restore_v1_<W>x<H>.mlmodelc`. The filter expects `grainkyu_v1_<W>x<H>.mlmodelc` for V1,
so create a symlink/copy (or export without the `_mac` suffix). `grainkyu_v2*` models are supported
by conversion/benchmarking here but are **not** wired into the filter: v2/v2_soft at 1080p are far
below 24 fps even on ANE (64.5 ms model-only). `v2_speed` fits a headless 1080p→4K 24 fps budget
on M5 (31.3 ms untimed, timed p99 31.64 ms, `over_budget=0`, ~10 ms reserve) but costs much more
energy than V1 Fast (+7.11 W chip, +294 mJ/frame) and was not integrated; see
`filter-findings.md`.

## Build

```bash
# apply to mpv 0.42.0 source (with the macOS --wid patch first, if you use the player integration)
cd mpv-0.42.0
patch -p1 < /path/to/mpv-macos-wid-embedding.patch
patch -p1 < /path/to/Kyu-CoreML-ANE/mpv/mpv-grainkyu-coreml-filter.patch
# configure/build per L-MPV's scripts/prepare-macos-native-deps.sh (Xcode + CoreML frameworks)
```

The research phase built libmpv and tested the filter through a headless harness; see the research
report for the full build commands and hashes.

## Measured performance in the real filter

F4.mp4, 240 frames, 1080p→4K, `vo=null`, `untimed`, `hwdec=no`; old libmpv (regular model I/O,
no hints) vs new (fastPrediction + IOSurface + fallback):
- `upscale`, reuse=no: filter 14.95 → **10.04 ms**, wall 60.1 → **85.7 fps** (+42.7%)
- `both`, reuse=no: 17.09 → **11.07 ms**, wall 52.9 → **78.4 fps** (+48.3%)
- `both`, reuse=yes: 16.93 → **11.09 ms**, wall 52.1 → **74.8 fps** (+43.6%)
- `restore`, reuse=no: 3.34 → **2.34 ms**, wall 193.7 → **232.0 fps** (+19.8%)
- Output frames were bit-identical to the baseline; profile fill/read/luma/diff unchanged; the win is
  `pred` (12.1 → 7.2 ms).

Reuse on held/mixed clips (480 frames) removes inference on 95.4% / 19.2% of frames; the rule and
detector cost are described in `optimizations.md` and the research report. The Rule V2 design comes
from AnimeJaNai; the same-buffer fast path follows Aroha; implementation is ours (see
`THIRD_PARTY_NOTICES.md`).

## Filter fixes and validation

The production filter includes four validated changes (full measurements and unintegrated
experiments: [`filter-findings.md`](filter-findings.md)):

- **`reuse` optimizations:** early 8×8-tile exit, `memcmp` fast path, D-only look-ahead, anchor
  release when `reuse=no`; `diff` hold 1.30 → 0.32 ms, F4 0.31 → 0.01 ms; hold 308 → 425 fps;
  decisions identical.
- **`readback`:** NEON FP16→RGB48 via FP32 scale, `FCVTNU`/`UQXTN`; `read` 2.63 → 1.94 ms;
  F4 68.2 → 71.5 fps (+4.9%); output bit-identical.
- **`luma`:** saturate to 255 instead of `white→0`; `flash_36` output bit-exact vs `reuse=no`
  (26/26); old build failed on 12 white frames.
- **metadata on reuse:** copy `fields`, `pict_type`, `nominal_fps` from current input; `bad_meta`
  flash 31 → 0, frag6 49 → 0, Bleach 113 → 0, with unchanged R decisions/RGB; on an instrumented
  `flash_36` run 31 reused frames had anchor type I → input type P, `out_type == in_type`.

Validation of the standalone patch/sources: clean build from pristine mpv 0.42.0; F4 480 frames —
0 reuse; `flash_36` — 31/36 reuse, all 36 dumps of `reuse=yes` equal `reuse=no`; `hold_static_480` —
458/480 reuse (95.4%), 401.7–416.6 fps; `verify_parity.py` — 16/16 PASS.

Current 1080p headless filter benchmark (F4 480 frames, `reuse=no`, 3 runs per mode, medians):
`upscale` 10.30 ms / 97.3 fps (pred 7.11, fill 0.47, read 1.76); `both` 11.32 ms / 88.5 fps
(pred 8.08, fill 0.48, read 1.76); `restore` 3.28 ms / 305.6 fps (pred 1.05, fill 0.56, read 0.48).
Raw runs/hashes: [`benchmarks/filter_pipeline.json`](../benchmarks/filter_pipeline.json).

## Headless filter benchmarks

```bash
# serial filter, 480 frames
python tools/lockrun.py python tools/mpv_speed.py /path/to/libmpv.dylib ../F4.mp4 \
  <models-dir> upscale no 480 /tmp/filter.log no

# 24 fps real-time (no untimed)
MPV_SPEED_TIMED=1 python tools/lockrun.py python tools/mpv_speed.py /path/to/libmpv.dylib ../F4.mp4 \
  <models-dir> upscale yes 480 /tmp/filter_rt.log videotoolbox-copy
```

`tools/mpv_speed.py` prints JSON (wall/FPS, profile components, reuse stats); `tools/mpv_seek_dump.py`
checks in-playback seek/reset and output dumps.

## Cold cache / fastPrediction in the filter

The filter loads a regular model first and starts using it immediately; after warmup it loads a
`fastPrediction` copy in the background and atomically swaps when ready. See
`cache-and-warmup.md`; first-pos is ~0.36 s cold, and the first run warms the in-process cache for
subsequent launches. Helper-process prewarm does **not** warm the player.

## Async prototype

`mpv/vf_grainkyu_async.m` is a research prototype (worker thread, two full engine slots, output
queue). It preserves reuse/EOF/seek semantics with bit-identical frames, and measured +44–52% on
moving content, but costs +70–140 MB and is not worth it at 24 fps. It is **not** part of
`mpv-grainkyu-coreml-filter.patch` and is not recommended as-is for production; see
`optimizations.md` for the shared-model design needed before integration.

---

<a id="russian"></a>
# Интеграция с mpv-фильтром (видео в реальном времени)

Production-пайплайн инференса для воспроизведения в реальном времени — это mpv video-фильтр в
`mpv/` (**LGPL-2.1-or-later**). Он поддерживает набор моделей v1/restore плеера, инференс на ANE,
`fastPrediction`, IOSurface-backed I/O, reuse удержанных кадров и cold-start fallback.

## Файлы

| файл | роль |
|---|---|
| `mpv/vf_grainkyu.m` | production-фильтр (`vf_grainkyu`), цель — mpv 0.42.0; reuse/readback/luma и метаданные reuse |
| `mpv/grainkyu_simd.h` | NEON RGB48↔fp16 (readback), насыщенная luma, 8×8 tile diff / 4×4 fade, `gk_can_reuse_luma` |
| `mpv/mpv-grainkyu-coreml-filter.patch` | полный патч для чистого mpv 0.42.0 (фильтр + регистрация + meson); 1 479 строк, 57 138 B, sha256 `29c463ae37…` |
| `mpv/vf_grainkyu_async.m` | экспериментальный async-пайплайн (worker + два слота); не в production-патче |

## Опции фильтра

`--vf=grainkyu:mode=upscale|both|restore:reuse=yes|no:models-dir=...`

- `mode=upscale` — `grainkyu_v1_<W>x<H>.mlmodelc` (2×).
- `mode=restore` — `grainkyu_restore_v1_<W>x<H>.mlmodelc` (1×).
- `mode=both` — restore, затем V1 (`both`).
- `reuse=yes` (по умолчанию) — held-frame reuse Rule V2: look-ahead 2 кадра, 8×8-tile diff ≤ 2.5,
  4×4 fade ≤ 0.15, max run 24, same-buffer fast path; последние 2 кадра всегда апскейлятся.
- `reuse-threshold`, `reuse-fade`, `reuse-max-run`, `verbose=yes`, `profile=yes`, `dump-dir`,
  `dump-max`.
- При reuse в выход копируются `pts`, `pkt_duration`, `fields`, `pict_type`, `nominal_fps`
  текущего входа; `params` (цвет/HDR) — от anchor.
- С аппаратным декодированием VideoToolbox используйте `hwdec=videotoolbox-copy`: фильтр
  потребляет программные кадры и сам конвертирует их в RGB48LE.
- Модели ищутся в `models-dir`, иначе в `$LMPV_COREML_DIR`; отсутствующие модели → passthrough с
  предупреждением. Кадры внутри конвертируются в RGB48LE, fp16 NCHW → Core ML → RGB48LE.

### Имена моделей для фильтра

`scripts/convert.py` пишет `grainkyu_v1_mac_<W>x<H>.mlmodelc` и
`grainkyu_restore_v1_<W>x<H>.mlmodelc`. Фильтр ожидает `grainkyu_v1_<W>x<H>.mlmodelc` для V1,
поэтому создайте симлинк/копию (или экспортируйте без суффикса `_mac`). Модели `grainkyu_v2*`
поддерживаются здесь на уровне конвертации/бенчмарков, но **не** подключены к фильтру: v2/v2_soft
при 1080p сильно ниже 24 fps даже на ANE (64.5 мс только на модель). `v2_speed` в headless
1080p→4K укладывается в бюджет 24 fps на M5 (31.3 мс untimed, timed p99 31.64 мс, `over_budget=0`,
запас ~10 мс), но существенно дороже V1 Fast по энергии (+7.11 Вт chip, +294 мДж/кадр) и не
интегрирован; см. `filter-findings.md`.

## Сборка

```bash
# применить к исходникам mpv 0.42.0 (сначала патч macOS --wid, если используете интеграцию в плеер)
cd mpv-0.42.0
patch -p1 < /path/to/mpv-macos-wid-embedding.patch
patch -p1 < /path/to/Kyu-CoreML-ANE/mpv/mpv-grainkyu-coreml-filter.patch
# configure/build по scripts/prepare-macos-native-deps.sh из L-MPV (Xcode + CoreML frameworks)
```

На этапе исследования libmpv собирался и фильтр тестировался через headless-стенд; полные команды
сборки и хэши — в исследовательском отчёте.

## Измеренная производительность в реальном фильтре

F4.mp4, 240 кадров, 1080p→4K, `vo=null`, `untimed`, `hwdec=no`; старый libmpv (обычный I/O модели,
без подсказок) против нового (fastPrediction + IOSurface + fallback):
- `upscale`, reuse=no: фильтр 14.95 → **10.04 мс**, wall 60.1 → **85.7 fps** (+42.7%)
- `both`, reuse=no: 17.09 → **11.07 мс**, wall 52.9 → **78.4 fps** (+48.3%)
- `both`, reuse=yes: 16.93 → **11.09 мс**, wall 52.1 → **74.8 fps** (+43.6%)
- `restore`, reuse=no: 3.34 → **2.34 мс**, wall 193.7 → **232.0 fps** (+19.8%)
- Выходные кадры побитово совпали с baseline; профиль fill/read/luma/diff не изменился; выигрыш —
  в `pred` (12.1 → 7.2 мс).

Reuse на статичных/mixed клипах (480 кадров) убирает инференс на 95.4% / 19.2% кадров; правило и
стоимость детектора описаны в `optimizations.md` и исследовательском отчёте. Дизайн Rule V2 — из
AnimeJaNai; same-buffer fast path — из Aroha; реализация — наша (см. `THIRD_PARTY_NOTICES.md`).

## Исправления и проверка фильтра

В production-фильтр входят четыре проверенных изменения (полные измерения и неинтегрированные
эксперименты: [`filter-findings.md`](filter-findings.md)):

- **Оптимизации `reuse`:** ранний выход из 8×8-плиток, `memcmp`, D-only look-ahead, освобождение
  anchor при `reuse=no`; `diff` hold 1.30 → 0.32 мс, F4 0.31 → 0.01 мс; hold 308 → 425 fps;
  решения совпадают.
- **`readback`:** NEON FP16→RGB48 через FP32-масштаб, `FCVTNU`/`UQXTN`; `read` 2.63 → 1.94 мс;
  F4 68.2 → 71.5 fps (+4.9%); выход побитово совпадает.
- **`luma`:** насыщение до 255 вместо `white→0`; `flash_36` побитово равен `reuse=no` (26/26);
  старый base ошибался на 12 белых кадрах.
- **Метаданные при reuse:** копируются `fields`, `pict_type`, `nominal_fps` текущего входа;
  `bad_meta` flash 31 → 0, frag6 49 → 0, Bleach 113 → 0 при неизменных решениях R/RGB; на
  инструментированном `flash_36` 31 повторённый кадр: anchor type I → входной P, `out_type == in_type`.

Проверка самостоятельного патча/исходников: чистая сборка из mpv 0.42.0; F4 480 кадров — 0 reuse;
`flash_36` — 31/36 reuse, все 36 дампов `reuse=yes` равны `reuse=no`; `hold_static_480` —
458/480 reuse (95.4%), 401.7–416.6 fps; `verify_parity.py` — 16/16 PASS.

Текущий headless-бенчмарк фильтра 1080p (F4, 480 кадров, `reuse=no`, по 3 прогона на режим,
медианы): `upscale` 10.30 мс / 97.3 fps (pred 7.11, fill 0.47, read 1.76); `both` 11.32 мс /
88.5 fps (pred 8.08, fill 0.48, read 1.76); `restore` 3.28 мс / 305.6 fps (pred 1.05, fill 0.56,
read 0.48). Сырые прогоны/хеши: [`benchmarks/filter_pipeline.json`](../benchmarks/filter_pipeline.json).

## Headless-бенчмарки фильтра

```bash
# последовательный фильтр, 480 кадров
python tools/lockrun.py python tools/mpv_speed.py /path/to/libmpv.dylib ../F4.mp4 \
  <models-dir> upscale no 480 /tmp/filter.log no

# 24 fps в реальном времени (без untimed)
MPV_SPEED_TIMED=1 python tools/lockrun.py python tools/mpv_speed.py /path/to/libmpv.dylib ../F4.mp4 \
  <models-dir> upscale yes 480 /tmp/filter_rt.log videotoolbox-copy
```

`tools/mpv_speed.py` печатает JSON (wall/FPS, компоненты профиля, статистику reuse);
`tools/mpv_seek_dump.py` проверяет seek/reset во время воспроизведения и дампы выхода.

## Холодный кэш / fastPrediction в фильтре

Фильтр сначала загружает обычную модель и сразу начинает её использовать; после прогрева в фоне
загружает копию с `fastPrediction` и атомарно подменяет её по готовности. См. `cache-and-warmup.md`;
холодный first-pos ~0.36 с, а первый запуск прогревает in-process кэш для последующих запусков.
Prewarm из helper-процесса **не** прогревает плеер.

## Async-прототип

`mpv/vf_grainkyu_async.m` — исследовательский прототип (worker-поток, два полных слота движка,
очередь выхода). Он сохраняет семантику reuse/EOF/seek с побитово идентичными кадрами и показал
+44–52% на движущемся контенте, но стоит +70–140 МБ и не окупается на 24 fps. Он **не** входит в
`mpv-grainkyu-coreml-filter.patch` и не рекомендуется as-is для production; см. `optimizations.md`
про дизайн с общими моделями, необходимый перед интеграцией.
