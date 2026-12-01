# On-device runner

Runs the exported bundle on a real phone and returns latency, memory, and accuracy
measured on that device. The host harness then gates and reports those numbers.

```
host                                       phone
────                                       ─────
python -m ondevice_bench export-bundle     adb push bundle/ → app files dir
        │                                         │
        ▼                                         ▼
  bundle/ (manifest, models, samples)  ──►  OnDevice Bench app: Run benchmark
                                                  │
                                           bundle/results.json
  ◄── adb pull ───────────────────────────────────┘
        │
python -m ondevice_bench import-device  → runs/device/report.md (gated, phone numbers)
```

## Layout

| Path | What | Verified here |
|---|---|---|
| `core/` | Benchmark loop, stats, bundle reader, ONNX Runtime adapter | 10 JUnit tests pass |
| `desktop/` | JVM CLI running the same loop on this machine | Runs end to end (`scripts/e2e_desktop.sh`) |
| `android-app/` | Android app on top of `core` | `MainActivity.java` type-checks against the Android 14 framework API (`scripts/typecheck_android_app.sh`). **The APK is not built**: that needs the Android SDK, which is not available here. |

The desktop run reproduces the Python harness' accuracies exactly, so the two
implementations agree. Latency differs between host and JVM, as expected.

`scripts/e2e_desktop.sh` runs the whole host → JVM → report pipeline without a phone.

## Run it

```bash
# 1. Host: export the bundle (fp32 + every variant, plus the eval set)
cd ondevice-bench
PYTHONPATH=examples python -m ondevice_bench export-bundle examples/demo_config.json runs/bundle

# 2a. Desktop JVM (no phone needed; checks the pipeline)
cd device && gradle :desktop:run --args="../runs/bundle ../runs/device_desktop.json --device laptop"

# 2b. Phone
cd device/android-app && gradle :app:assembleDebug    # needs ANDROID_HOME
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb push ../runs/bundle /sdcard/Android/data/ondevice.android/files/bundle
# open "OnDevice Bench", tap Run benchmark, then:
adb pull /sdcard/Android/data/ondevice.android/files/bundle/results.json runs/device_phone.json

# 3. Host: gate the phone numbers and produce the report
PYTHONPATH=examples python -m ondevice_bench import-device examples/demo_config.json \
    runs/device_phone.json runs/device --host runs/demo/results.json
cat runs/device/report.md
```

## Measurement rules for a phone

- Plug the phone in only if you measure battery separately. Charging heat skews latency.
- Let the phone cool and close other apps between runs.
- Run each benchmark at least three times and compare the medians.
- Use `threads = 1` for a fair baseline, then try 2 and 4 to match real app settings.
- The `ram_delta_mb` figure is PSS growth around model load and inference. It is an
  approximation, not a peak.

## Known limits

- Single-input models with float32 inputs and top-1 classification scoring only. Other
  tasks need a matching scorer in `core` and support in `bundle.py`.
- Runtime is ONNX Runtime. A LiteRT or Core ML build would need its own `EngineFactory`
  and its own artifacts; the rest of the loop is unchanged.
- The app runs on the CPU provider. NNAPI, GPU, and NPU delegates are not wired in yet.
