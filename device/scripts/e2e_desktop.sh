#!/usr/bin/env bash
# Full pipeline without a phone: export bundle -> run Java benchmark on this JVM -> gate and report.
# Usage: device/scripts/e2e_desktop.sh [CONFIG] [OUT_ROOT]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG="${1:-$ROOT/examples/demo_config.json}"
OUT="${2:-$ROOT/runs/e2e_desktop}"
PY="${PYTHON:-python3}"

mkdir -p "$OUT"
echo "== 1. export bundle"
(cd "$ROOT" && PYTHONPATH="$ROOT/examples" "$PY" -m ondevice_bench export-bundle "$CONFIG" "$OUT/bundle")

echo "== 2. benchmark on desktop JVM (ONNX Runtime Java)"
(cd "$ROOT/device" && gradle --console=plain -q :desktop:run \
  --args="$OUT/bundle $OUT/device_results.json --device $(hostname)-jvm --runs 30")

echo "== 3. gate and report"
(cd "$ROOT" && "$PY" -m ondevice_bench import-device "$CONFIG" "$OUT/device_results.json" "$OUT/report")
echo "report: $OUT/report/report.md"
