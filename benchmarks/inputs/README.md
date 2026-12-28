[English](#english) · [Русский](#russian)

<a id="english"></a>
# Benchmark input fixtures

The raw fp16 input fixtures are **not committed** (they are derived from a video frame). Our
published numbers use:

| fixture | shape | sha256 |
|---|---|---|
| `frame_1080p_fp16.bin` | 1×3×1080×1920, raw fp16 NCHW | `e48c9152cd68258d873cf797aeec19663933fb41c135cafef625aa0dee938efb` |
| `frame_720p_fp16.bin` | 1×3×720×1280, raw fp16 NCHW | `d00597ea42413261adb7348317f17da5a39f0ee891de9097cf5ad4e5b5fb9afa` |

They are frames from `F4.mp4` (1080p at ~5 s; 720p is a lanczos downscale of the same frame),
converted to RGB [0,1] fp16 NCHW. Put them here, or generate deterministic synthetic fixtures:

```bash
python scripts/make_inputs.py --synthetic
```

`scripts/verify_parity.py` and the benchmark commands in `docs/benchmarks.md` expect the two
filenames above. Model inference latency is content-independent; synthetic inputs produce the same
timings, while parity vs ONNX Runtime is checked on both real and synthetic inputs.

---

<a id="russian"></a>
# Входные фикстуры для бенчмарков

Сырые fp16-фикстуры **не коммитятся** (они получены из видеокадра). В опубликованных замерах
используются:

| фикстура | форма | sha256 |
|---|---|---|
| `frame_1080p_fp16.bin` | 1×3×1080×1920, сырой fp16 NCHW | `e48c9152cd68258d873cf797aeec19663933fb41c135cafef625aa0dee938efb` |
| `frame_720p_fp16.bin` | 1×3×720×1280, сырой fp16 NCHW | `d00597ea42413261adb7348317f17da5a39f0ee891de9097cf5ad4e5b5fb9afa` |

Это кадры из `F4.mp4` (1080p на ~5 с; 720p — lanczos-уменьшение того же кадра), сконвертированные
в RGB [0,1] fp16 NCHW. Положите их сюда или сгенерируйте детерминированные синтетические фикстуры:

```bash
python scripts/make_inputs.py --synthetic
```

`scripts/verify_parity.py` и команды бенчмарков из `docs/benchmarks.md` ожидают именно эти два имени
файлов. Латентность инференса не зависит от контента; синтетические входы дают те же тайминги, а
parity против ONNX Runtime проверяется и на реальных, и на синтетических входах.
