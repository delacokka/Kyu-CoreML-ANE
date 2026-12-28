[English](#english) · [Русский](#russian)

<a id="english"></a>
# fastPrediction cache and cold start

`.mlmodelc` files are already compiled at build/export time. `fastPrediction` is an additional
**runtime specialization** of the compiled model for the current OS/ANE; Core ML does it on first
load with `MLOptimizationHints.specializationStrategy = .fastPrediction` and caches the result.

## What is in the cache key

The cache lives under:

```text
~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache/<osbuild>/...
```

Empirically (M5, macOS 27.2.1 / 26B131, ANE target H17G), the key includes:

- the **executable/process identity** and bundle id;
- the **model path** (same bytes at another path miss);
- the OS build and ANE target.

Evidence:
- same model bytes at a new path: first load specializes (~4.8 s for restore), repeat at that path
  is ~14 ms;
- same bundle id `com.lmpv.player` + same model path, different executable (`prewarm_app` vs
  `loadprobe`): `loadprobe` was still cold (15.6 s);
- helper with embedded `org.python.python` did **not** warm a Python process;
- same executable + path across launches hits the cache (helper 22 models: 60.1 s cold → 205 ms warm;
  `kyu-bench` v2 models: ~12–18 s cold → ~17–20 ms warm).

Consequences:
- **A cache cannot be shipped or prewarmed from another executable.** `tools/prewarm.swift` is a
  diagnostic for measuring specialization cost only.
- **Reliable warm-up must run inside the target process**: the mpv filter's background fallback does
  this during the first playback; an app-level in-process prewarm at startup is the other option.
- Moving the app/model, changing model bytes/path, or updating macOS/ANE invalidates the cache.

## Cold specialization measured here

Model-only (`bench`, the research build of the same harness as `tools/kyu-bench.swift`; repo model paths, first `fastPrediction` load in a fresh cache):

| model | 1080p | 720p |
|---|---:|---:|
| `grainkyu_v1_mac` | 15.05 s | 1.15 s |
| `grainkyu_restore_v1` | 0.22 s | 0.13 s |
| `grainkyu_v2` | 11.21 s | 13.91 s |
| `grainkyu_v2_speed` | 16.37 s | 3.79 s |

Measured after a fresh reboot with the `bench` cache moved away beforehand. Warm loads are ~13–17 ms
(13.2–14.4 ms for v1/restore, 15.5–16.9 ms for the v2 family). Other v1 resolutions measured in the research phase: 1920×804/800/816
~8.8–9.6 s, 1440×1080 1.9 s, 960×720 2.85 s, 640×480 0.65 s, 854×480 5.0 s, 960×540 1.8 s,
1600×900 2.2 s (11 resolutions ~58 s total; helper 22 models ~60 s).

## Production fallback (mpv filter)

`mpv/vf_grainkyu.m`:

1. loads the regular model and starts upscaling immediately — cold first-pos **~0.36 s** (vs
   **15.3 s** if fastPrediction load blocks);
2. after warmup, a background thread loads the `fastPrediction` version;
3. when ready, the stage swaps the model pointer atomically; later frames use it;
4. cache is now warm for the next launches of the same executable/path.

First frames run the regular model (~10.7–12 ms pred; filter ~13.7 ms; 24 fps budget 41.7 ms);
background specialization completes in ~15–25 s under playback. If the process exits first, the
cache may not complete; the next launch retries; no crash. If the background load fails, the regular
model keeps running. Note: the two-engine async prototype starts two specializations and did not
finish within 29 s under load; production should use one model set.

## Measuring warm-up yourself

Use `tools/prewarm.swift` to measure cold/warm specialization of a given model/path in its own
process (build with an embedded Info.plist bundle id if you want the cache under a specific bundle):

```bash
# cold (first time) vs warm
swiftc -O -parse-as-library tools/prewarm.swift -o tools/prewarm
tools/prewarm models/coreml/grainkyu_v2_1920x1080.mlmodelc --warmup 2 --iters 3
tools/prewarm models/coreml/grainkyu_v2_1920x1080.mlmodelc --warmup 2 --iters 3
```

For an app, run the equivalent load from within the app process (not a helper).

---

<a id="russian"></a>
# Кэш fastPrediction и холодный старт

Файлы `.mlmodelc` уже скомпилированы на этапе сборки/экспорта. `fastPrediction` — это
дополнительная **runtime-специализация** скомпилированной модели под текущую ОС/ANE; Core ML
выполняет её при первой загрузке с `MLOptimizationHints.specializationStrategy = .fastPrediction` и
кэширует результат.

## Что входит в ключ кэша

Кэш лежит здесь:

```text
~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache/<osbuild>/...
```

Эмпирически (M5, macOS 27.2.1 / 26B131, ANE-таргет H17G) ключ включает:

- **идентичность исполняемого файла/процесса** и bundle id;
- **путь к модели** (те же байты по другому пути дают промах);
- сборку ОС и ANE-таргет.

Доказательства:
- те же байты модели по новому пути: первая загрузка специализируется (~4.8 с для restore),
  повторная по тому же пути — ~14 мс;
- тот же bundle id `com.lmpv.player` + тот же путь к модели, другой исполняемый файл
  (`prewarm_app` против `loadprobe`): `loadprobe` всё равно был холодным (15.6 с);
- helper со встроенным `org.python.python` **не** прогрел Python-процесс;
- один и тот же исполняемый файл + путь между запусками попадает в кэш (helper 22 модели:
  60.1 с холодных → 205 мс тёплых; `kyu-bench` модели v2: ~12–18 с холодных → ~17–20 мс тёплых).

Следствия:
- **Кэш нельзя поставить в комплект или прогреть из другого исполняемого файла.** `tools/prewarm.swift` —
  только диагностика для измерения стоимости специализации.
- **Надёжный прогрев должен выполняться внутри целевого процесса**: фоновый fallback mpv-фильтра
  делает это во время первого воспроизведения; другой вариант — in-process прогрев при старте
  приложения.
- Перенос приложения/модели, изменение байтов/пути модели или обновление macOS/ANE инвалидирует
  кэш.

## Измеренная холодная специализация

Только модель (`bench` — исследовательская сборка того же стенда, что `tools/kyu-bench.swift`; пути
моделей репозитория, первая загрузка `fastPrediction` в свежем кэше):

| модель | 1080p | 720p |
|---|---:|---:|
| `grainkyu_v1_mac` | 15.05 с | 1.15 с |
| `grainkyu_restore_v1` | 0.22 с | 0.13 с |
| `grainkyu_v2` | 11.21 с | 13.91 с |
| `grainkyu_v2_speed` | 16.37 с | 3.79 с |

Измерено после свежей перезагрузки, кэш `bench` предварительно убран. Тёплая загрузка — ~13–17 мс
(13.2–14.4 мс для v1/restore, 15.5–16.9 мс для семейства v2). Другие разрешения v1, измеренные на
этапе исследования:
1920×804/800/816 ~8.8–9.6 с, 1440×1080 1.9 с, 960×720 2.85 с, 640×480 0.65 с, 854×480 5.0 с,
960×540 1.8 с, 1600×900 2.2 с (11 разрешений ~58 с всего; helper 22 модели ~60 с).

## Production-fallback (mpv-фильтр)

`mpv/vf_grainkyu.m`:

1. загружает обычную модель и сразу начинает апскейлинг — холодный first-pos **~0.36 с** (против
   **15.3 с**, если загрузка fastPrediction блокирует);
2. после прогрева фоновый поток загружает версию с `fastPrediction`;
3. когда она готова, стадия атомарно подменяет указатель на модель; следующие кадры идут через неё;
4. кэш теперь тёплый для следующих запусков того же исполняемого файла/пути.

Первые кадры идут через обычную модель (~10.7–12 мс pred; фильтр ~13.7 мс; бюджет 24 fps 41.7 мс);
фоновая специализация завершается за ~15–25 с при воспроизведении. Если процесс завершился раньше,
кэш может не дозаписаться; следующий запуск повторит попытку; без краша. Если фоновая загрузка
не удалась, продолжает работать обычная модель. Замечание: двухдвижковый async-прототип запускает
две специализации и не завершил их за 29 с под нагрузкой; в production нужен один набор моделей.

## Как измерить прогрев самостоятельно

Используйте `tools/prewarm.swift`, чтобы измерить холодную/тёплую специализацию заданной
модели/пути в отдельном процессе (соберите со встроенным Info.plist bundle id, если нужен кэш под
конкретным bundle):

```bash
# холодный (первый) запуск vs тёплый
swiftc -O -parse-as-library tools/prewarm.swift -o tools/prewarm
tools/prewarm models/coreml/grainkyu_v2_1920x1080.mlmodelc --warmup 2 --iters 3
tools/prewarm models/coreml/grainkyu_v2_1920x1080.mlmodelc --warmup 2 --iters 3
```

Для приложения выполняйте эквивалентную загрузку внутри процесса приложения (не в helper).
