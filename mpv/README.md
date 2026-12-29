[English](#english) · [Русский](#russian)

<a id="english"></a>
# mpv filter sources (LGPL-2.1-or-later)

- `vf_grainkyu.m` — production filter (`vf_grainkyu`), target mpv 0.42.0. ANE + `fastPrediction`,
  IOSurface-backed MLMultiArray I/O, held-frame reuse (Rule V2 + same-buffer), cold-start fallback;
  reuse optimizations, readback, luma saturation, reuse metadata (`fields`/`pict_type`/`nominal_fps`).
- `grainkyu_simd.h` — NEON RGB48↔fp16 (readback with FP32 scale + saturating narrow), saturated
  luma, 8×8-tile / 4×4-region reuse metrics and `gk_can_reuse_luma`.
- `mpv-grainkyu-coreml-filter.patch` — full patch for pristine mpv 0.42.0 (filter + registration +
  meson); 1 479 lines, 57 138 B, sha256 `29c463ae37…`; production build.
- `vf_grainkyu_async.m` — experimental async pipeline (worker + two full engine slots + output
  queue). Not included in the production patch; see `docs/optimizations.md` and
  `docs/mpv-integration.md`.

Build/usage, model naming (`grainkyu_v1_<W>x<H>.mlmodelc` / `grainkyu_restore_v1_<W>x<H>.mlmodelc`),
measured filter performance and fixes: `../docs/mpv-integration.md`,
`../docs/filter-findings.md`.

---

<a id="russian"></a>
# Исходники mpv-фильтра (LGPL-2.1-or-later)

- `vf_grainkyu.m` — production-фильтр (`vf_grainkyu`), цель — mpv 0.42.0. ANE + `fastPrediction`,
  IOSurface-backed MLMultiArray I/O, reuse удержанных кадров (Rule V2 + same-buffer), cold-start
  fallback; оптимизации reuse, readback, насыщение luma, метаданные reuse (`fields`/`pict_type`/
  `nominal_fps`).
- `grainkyu_simd.h` — NEON RGB48↔fp16 (readback через FP32-масштаб и насыщающее сужение), насыщенная
  luma, метрики reuse 8×8-tile / 4×4-region и `gk_can_reuse_luma`.
- `mpv-grainkyu-coreml-filter.patch` — полный патч для чистого mpv 0.42.0 (фильтр + регистрация +
  meson); 1 479 строк, 57 138 B, sha256 `29c463ae37…`; production-сборка.
- `vf_grainkyu_async.m` — экспериментальный async-пайплайн (worker + два полных слота движка +
  очередь выхода). Не входит в production-патч; см. `docs/optimizations.md` и
  `docs/mpv-integration.md`.

Сборка/использование, именование моделей (`grainkyu_v1_<W>x<H>.mlmodelc` /
`grainkyu_restore_v1_<W>x<H>.mlmodelc`), измеренная производительность фильтра и исправления:
`../docs/mpv-integration.md`, `../docs/filter-findings.md`.
