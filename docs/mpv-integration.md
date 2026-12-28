[English](#english) · [Русский](#russian)

<a id="english"></a>
# mpv filter integration (real-time video)

The production inference pipeline for real-time playback is the mpv video filter in `mpv/`
(**LGPL-2.1-or-later**). It supports the player's v1/restore model set, ANE inference,
`fastPrediction`, IOSurface-backed I/O, held-frame reuse and the cold-start fallback.

## Files

| file | role |
|---|---|
| `mpv/vf_grainkyu.m` | production filter (`vf_grainkyu`), target mpv 0.42.0 |
| `mpv/grainkyu_simd.h` | NEON RGB48↔fp16, luma, 8×8 tile diff / 4×4 fade |
| `mpv/mpv-grainkyu-coreml-filter.patch` | full patch for pristine mpv 0.42.0 (filter + registration + meson) |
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
- Models are resolved from `models-dir`, else `$LMPV_COREML_DIR`; missing models → passthrough
  with a warning. Frames are converted internally to RGB48LE, fp16 NCHW → Core ML → RGB48LE.

### Model naming for the filter

`scripts/convert.py` writes `grainkyu_v1_mac_<W>x<H>.mlmodelc` and
`grainkyu_restore_v1_<W>x<H>.mlmodelc`. The filter expects `grainkyu_v1_<W>x<H>.mlmodelc` for V1,
so create a symlink/copy (or export without the `_mac` suffix). `grainkyu_v2*` models are supported
by conversion/benchmarking here but are **not** wired into the filter: v2 at 1080p is far below
24 fps even on ANE (64.5 ms model-only), and v2_speed (27.8 ms model-only + player overhead) was
not integrated into the player model matrix.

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

## Measured A/B in the real filter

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
| `mpv/vf_grainkyu.m` | production-фильтр (`vf_grainkyu`), цель — mpv 0.42.0 |
| `mpv/grainkyu_simd.h` | NEON RGB48↔fp16, luma, 8×8 tile diff / 4×4 fade |
| `mpv/mpv-grainkyu-coreml-filter.patch` | полный патч для чистого mpv 0.42.0 (фильтр + регистрация + meson) |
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
- Модели ищутся в `models-dir`, иначе в `$LMPV_COREML_DIR`; отсутствующие модели → passthrough с
  предупреждением. Кадры внутри конвертируются в RGB48LE, fp16 NCHW → Core ML → RGB48LE.

### Имена моделей для фильтра

`scripts/convert.py` пишет `grainkyu_v1_mac_<W>x<H>.mlmodelc` и
`grainkyu_restore_v1_<W>x<H>.mlmodelc`. Фильтр ожидает `grainkyu_v1_<W>x<H>.mlmodelc` для V1,
поэтому создайте симлинк/копию (или экспортируйте без суффикса `_mac`). Модели `grainkyu_v2*`
поддерживаются здесь на уровне конвертации/бенчмарков, но **не** подключены к фильтру: v2 при 1080p
сильно ниже 24 fps даже на ANE (64.5 мс только на модель), а v2_speed (27.8 мс только на модель +
накладные расходы плеера) не интегрировался в матрицу моделей плеера.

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

## Измеренный A/B в реальном фильтре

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
