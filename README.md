# ondevice-bench

Shrink an ONNX model, check its accuracy, size and speed, and decide which version is safe to ship to a phone. The repo includes a benchmark harness, an Android/JVM runner for measuring on real devices, and a browser demo that runs a food-recognition model offline.

![CI](https://github.com/msharsha565-create/ondevice-bench/actions/workflows/ci.yml/badge.svg)

**Live demo:** `https://msharsha565-create.github.io/ondevice-bench/` (after you enable GitHub Pages, see below)

## What's in here

| Part | Path | What it does | Status |
|---|---|---|---|
| Harness | `ondevice_bench/` | Quantizes a model into variants (int8 dynamic/static, plus your own), measures each, applies acceptance gates, recommends one | Tested (20 Python tests) |
| Device runner | `device/` | Benchmarks the same variants on a phone; Java core + JVM CLI + Android app | Java core tested; Android APK not built here |
| Browser demo | `food_demo/` | Photo → top-3 dishes → calories, running in the browser, works offline | Tested end to end in Chromium (demo model) |
| Benchmark page | `food_demo/web/benchmark.html` | Size / accuracy / latency table and charts | Renders from `benchmark.json` |

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# Build the demo model and run the harness on it
PYTHONPATH=examples python examples/make_demo.py
PYTHONPATH=examples python -m ondevice_bench run examples/demo_config.json
cat runs/demo/report.md

# Tests
python -m pytest -q
```

Open the browser demo locally:

```bash
cd food_demo/web && python3 -m http.server 8000
# then visit http://localhost:8000
```

## Measured results

The table below comes from the synthetic demo model, not from food images. It shows the pipeline working, not real accuracy. Real Food-101 numbers come from `food_demo/scripts/fetch_assets.py` (see `food_demo/README.md`).

| Variant | Size (MB) | Top-1 (synthetic) | Median latency (host CPU) |
|---|---|---|---|
| fp32 | 4.09 | 0.920 | 0.33 ms |
| int8 dynamic | 1.03 | 0.917 | 0.81 ms |
| int8 static | 1.03 | 0.913 | 0.12 ms |

The int8 static variant is fastest on this CPU. Dynamic quantization is smaller but slower here, which is why the harness measures latency rather than assuming it.

## How the harness decides

1. Each variant is produced from the fp32 model.
2. Each is scored on your eval set and timed on the same CPU.
3. Gates reject anything that loses too much accuracy or exceeds size or latency limits.
4. Among the passing variants, the smallest model is recommended, with accuracy as a tie-breaker.

Gates and thresholds live in the config file, so the criteria are explicit and reviewable.

## Plugging in your own task

Subclass `ondevice_bench.tasks.Task` with three methods (eval samples, calibration inputs, a per-sample score), then reference it from your config as `"type": "your_module:YourTask"`. Full example in the docs below.

## Honest limits

- The demo model is a random CNN trained on nothing. The browser demo labels its output as placeholders.
- Latency numbers from this repo are host-CPU numbers. Phone and browser numbers must be measured on the device.
- The Android app compiles against the framework API but the APK is not built in CI, since it needs the Android SDK.
- Calorie data is only shown when a verified entry exists in `food_demo/web/nutrition.json`. The repo ships it empty on purpose.

## Documentation

- `device/README.md`: phone measurement workflow
- `food_demo/README.md`: browser demo, Food-101 setup, deployment

## License

MIT. See [LICENSE](LICENSE).
