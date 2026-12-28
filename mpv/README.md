[English](#english) · [Русский](#russian)

<a id="english"></a>
# mpv filter sources (LGPL-2.1-or-later)

- `vf_grainkyu.m` — production filter (`vf_grainkyu`), target mpv 0.42.0. ANE + `fastPrediction`,
  IOSurface-backed MLMultiArray I/O, held-frame reuse (Rule V2), cold-start fallback.
- `grainkyu_simd.h` — NEON RGB48↔fp16, luma and 8×8-tile / 4×4-region reuse metrics.
- `mpv-grainkyu-coreml-filter.patch` — full patch for pristine mpv 0.42.0 (filter + registration +
  meson); production build.
- `vf_grainkyu_async.m` — experimental async pipeline (worker + two full engine slots + output
  queue). Not included in the production patch; see `docs/optimizations.md` and
  `docs/mpv-integration.md`.

Build/usage, model naming (`grainkyu_v1_<W>x<H>.mlmodelc` / `grainkyu_restore_v1_<W>x<H>.mlmodelc`),
and measured A/B results: `../docs/mpv-integration.md`.

---

<a id="russian"></a>
# Исходники mpv-фильтра (LGPL-2.1-or-later)

- `vf_grainkyu.m` — production-фильтр (`vf_grainkyu`), цель — mpv 0.42.0. ANE + `fastPrediction`,
  IOSurface-backed MLMultiArray I/O, reuse удержанных кадров (Rule V2), cold-start fallback.
- `grainkyu_simd.h` — NEON RGB48↔fp16, luma и метрики reuse 8×8-tile / 4×4-region.
- `mpv-grainkyu-coreml-filter.patch` — полный патч для чистого mpv 0.42.0 (фильтр + регистрация +
  meson); production-сборка.
- `vf_grainkyu_async.m` — экспериментальный async-пайплайн (worker + два полных слота движка +
  очередь выхода). Не входит в production-патч; см. `docs/optimizations.md` и
  `docs/mpv-integration.md`.

Сборка/использование, именование моделей (`grainkyu_v1_<W>x<H>.mlmodelc` /
`grainkyu_restore_v1_<W>x<H>.mlmodelc`) и измеренные A/B-результаты: `../docs/mpv-integration.md`.
