# Food photo → calories, on device

A static web app. You choose a photo; the model runs in your browser with ONNX Runtime Web (WebAssembly). The photo is never uploaded. After the first visit the app works offline.

## Status

| Piece | State |
|---|---|
| App UI, offline support (service worker), installable manifest | Done, tested in Chromium (`tests/browser_check.js`) |
| Browser inference matches the Python reference | Verified on the demo model (exact top-3 match) |
| Benchmark page | Done, renders `web/benchmark.json` |
| Food-101 model + eval | **Run `scripts/fetch_assets.py` on your machine** (see below) |
| Calorie data | **Not included.** `web/nutrition.json` is empty until verified values are added |

The shipped demo model is a synthetic CNN. Its labels are placeholders, and the app shows a banner saying so.

## Run it locally

```bash
python -m pip install -r ../requirements.txt
python scripts/make_demo_assets.py          # needs ../runs/demo from `ondevice_bench run`
cd web && python3 -m http.server 8000      # open http://localhost:8000
```

## Switch to the real Food-101 model (on your machine)

The sandbox this was built in cannot reach the model CDN, so this step runs on your computer:

```bash
python food_demo/scripts/fetch_assets.py --samples 500
```

This downloads the fp32, int8 and q4 ONNX models of `onnx-community/swin-finetuned-food101-ONNX` (Apache-2.0) and a validation shard of `ethz/food101` (check the dataset's terms before redistributing). It benchmarks each model on 500 random validation images and writes:

- `web/benchmark.json`: the real size, top-1 and latency table
- `web/models/food101_q4.onnx` and `web/models/config.json`: the model the app loads

Expect roughly 1 GB of downloads and several minutes of evaluation. Model files are git-ignored; the deploy workflow can fetch them instead (see below).

Then check the app:

```bash
cd food_demo/web && python3 -m http.server 8000
```

## Adding calorie data

`web/nutrition.json` maps each class name (for example `"pizza"`) to one serving:

```json
{
  "<class_name>": {
    "serving": "<typical serving, weight>",
    "kcal": "<from source>",
    "protein_g": "<from source>",
    "carb_g": "<from source>",
    "fat_g": "<from source>",
    "source": "<named source and record id>"
  }
}
```

Use values from a named source, and record it in `source`. The app shows "No verified calorie data" for any class without an entry. Do not fill this with guesses; the page is health information and recruiters and users will check it.

## Tests

```bash
# Python: preprocessing, parquet reading, evaluation, benchmark JSON
python -m pytest -q food_demo/tests

# Browser: serves web/, uploads a fixture photo, compares with Python, checks offline mode
python food_demo/tests/make_browser_fixture.py    # once, creates the fixture + expected top-3
node food_demo/tests/browser_check.js             # needs Playwright + Chromium
```

The browser check asserts: the demo banner appears, the top-3 match Python, the result timing is shown, the page works with the network off, the benchmark page renders, no request leaves the site, and there are no console errors.

## Deploy to GitHub Pages

1. Push the repo to GitHub.
2. Settings → Pages → Build and deployment → Source: **GitHub Actions**.
3. Run the "Deploy food demo" workflow. For the real model, run it with `full_assets` set to true.

The workflow refuses to deploy a config whose model file is missing, so the site can't go live broken.

## What's in `web/vendor/`

ONNX Runtime Web 1.31.1 (MIT), copied from npm, so the site has no CDN dependency. The WebAssembly files add about 44 MB. The WebGPU variant is needed by the runtime's loader even when only the CPU path is used.

## Privacy

The app makes no network calls for inference, has no analytics, and keeps photos in memory only. The service worker caches the app files and the model in the browser's cache storage on your device.
