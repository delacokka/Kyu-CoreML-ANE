[English](#english) · [Русский](#russian)

<a id="english"></a>
# Third-party notices and attribution

## Grainkyu models (Kyu-model)

The Grainkyu model weights are **not** part of this repository. `scripts/download_models.py`
downloads the official ONNX files from
[delacokka/Kyu-model](https://github.com/delacokka/Kyu-model) releases (`v1-mac`, `v2`).
Kyu-model is MIT-licensed; the model weights are MIT-licensed by their author.

- `Grainkyu_v1_Mac.onnx` — sha256 `8f74b2cd…` (v1-mac release)
- `Grainkyu_Restore_v1_1x.onnx` — sha256 `b8f06545…` (v1-mac release)
- `Grainkyu_v2.onnx` — sha256 `695aa9f8…` (v2 release)
- `Grainkyu_v2_soft.onnx` — sha256 `3e9f8e48…` (v2 release)
- `Grainkyu_v2_speed.onnx` — sha256 `caddf6a1…` (v2 release)

## mpv filter sources (`mpv/`)

`mpv/vf_grainkyu.m`, `mpv/vf_grainkyu_async.m`, `mpv/grainkyu_simd.h` and
`mpv/mpv-grainkyu-coreml-filter.patch` are derived from mpv 0.42.0 and are licensed under
**LGPL-2.1-or-later**, like mpv itself. They are kept separate from the MIT-licensed code in this
repository. `vf_grainkyu_async.m` is an experimental prototype and is not part of the production
filter patch (`mpv-grainkyu-coreml-filter.patch` includes the production filter only).

## Converter CLI / compile helper

`scripts/convert.py` adapts the CLI structure and `.mlpackage` → `.mlmodelc` compile helper from
Aroha's MIT-licensed `tools/glsl-to-coreml/export.py`
(https://github.com/asashiki/aroha-anime-engine, Copyright (c) 2026 asashiki). The Grainkyu MIL
graphs, weight mappings and validation code are our own. The file header and `MIT_NOTE` record this.

## Held-frame reuse design (prior art)

`mpv/vf_grainkyu.m` implements held-frame reuse following the **Rule V2** decision rule and
thresholds from [the-database/animejanai-inference](https://github.com/the-database/animejanai-inference)
(`include/aji.h`, `src/core/held.cpp`, commit `916b7418cb597270e8c296794f75208210c3330e`) and the
**same-buffer fast-path** approach from Aroha Anime Engine (MIT). The C/NEON luma/diff metrics,
state machine, filter integration and measurements in this repository are our own.

## Apple frameworks

Core ML, Core Video, Foundation, QuartzCore, Metal and Accelerate are Apple system frameworks used
via the macOS SDK; no Apple source is redistributed.

---

<a id="russian"></a>
# Уведомления о сторонних компонентах и атрибуция (справочный перевод)

> Это справочный перевод для удобства. Юридическую силу имеет английская версия выше; при
> расхождениях ориентируйтесь на неё.

## Модели Grainkyu (Kyu-model)

Веса моделей Grainkyu **не** входят в этот репозиторий. `scripts/download_models.py` скачивает
официальные ONNX-файлы из релизов [delacokka/Kyu-model](https://github.com/delacokka/Kyu-model)
(`v1-mac`, `v2`). Kyu-model распространяется под MIT; веса моделей лицензированы их автором под MIT.

- `Grainkyu_v1_Mac.onnx` — sha256 `8f74b2cd…` (релиз v1-mac)
- `Grainkyu_Restore_v1_1x.onnx` — sha256 `b8f06545…` (релиз v1-mac)
- `Grainkyu_v2.onnx` — sha256 `695aa9f8…` (релиз v2)
- `Grainkyu_v2_soft.onnx` — sha256 `3e9f8e48…` (релиз v2)
- `Grainkyu_v2_speed.onnx` — sha256 `caddf6a1…` (релиз v2)

## Исходники mpv-фильтра (`mpv/`)

`mpv/vf_grainkyu.m`, `mpv/vf_grainkyu_async.m`, `mpv/grainkyu_simd.h` и
`mpv/mpv-grainkyu-coreml-filter.patch` являются производными от mpv 0.42.0 и лицензированы под
**LGPL-2.1-or-later**, как и сам mpv. Они отделены от MIT-кода в этом репозитории.
`vf_grainkyu_async.m` — экспериментальный прототип и не входит в production-патч
(`mpv-grainkyu-coreml-filter.patch` содержит только production-фильтр).

## CLI конвертера / helper компиляции

`scripts/convert.py` адаптирует структуру CLI и helper компиляции `.mlpackage` → `.mlmodelc` из
MIT-лицензированного `tools/glsl-to-coreml/export.py` проекта Aroha
(https://github.com/asashiki/aroha-anime-engine, Copyright (c) 2026 asashiki). MIL-графы Grainkyu,
маппинг весов и код валидации — наши. Это зафиксировано в заголовке файла и в `MIT_NOTE`.

## Дизайн held-frame reuse (prior art)

`mpv/vf_grainkyu.m` реализует held-frame reuse, следуя правилу и порогам **Rule V2** из
[the-database/animejanai-inference](https://github.com/the-database/animejanai-inference)
(`include/aji.h`, `src/core/held.cpp`, commit `916b7418cb597270e8c296794f75208210c3330e`), и
подходу **same-buffer fast-path** из Aroha Anime Engine (MIT). Реализация метрик luma/diff на
C/NEON, конечный автомат, интеграция в фильтр и измерения в этом репозитории — наши.

## Apple frameworks

Core ML, Core Video, Foundation, QuartzCore, Metal и Accelerate — системные фреймворки Apple,
используемые через macOS SDK; исходники Apple не распространяются.
