#!/usr/bin/env bash
# Type-check the Android app's Java sources without the Android SDK.
# Uses the Android 14 framework classes from Maven Central (org.robolectric:android-all)
# as a stand-in for android.jar. This checks API usage only; it does not build the APK
# (manifest, resources, AGP packaging still need the real SDK).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${WORK:-$ROOT/runs/android-typecheck}"
mkdir -p "$WORK/lib" "$WORK/out"

fetch() { # url dest
  [ -s "$2" ] || curl -fsSL --max-time 300 -o "$2" "$1"
}
fetch https://repo1.maven.org/maven2/org/robolectric/android-all/14-robolectric-10818077/android-all-14-robolectric-10818077.jar \
  "$WORK/lib/android-all-14.jar"

# Core must be compiled first (cd device && gradle :core:classes)
CORE_CLASSES="$ROOT/device/core/build/classes/java/main"
GSON="$(find "$HOME/.gradle" -name 'gson-2.15.0.jar' | head -1)"
ORT="$(find "$HOME/.gradle" -name 'onnxruntime-1.32.0.jar' | head -1)"
CP="$WORK/lib/android-all-14.jar:$GSON:$ORT:$CORE_CLASSES"

LOG="$WORK/javac.log"
set +e
javac --release 17 -cp "$CP" -d "$WORK/out" \
  "$ROOT/device/android-app/app/src/main/java/ondevice/android/MainActivity.java" 2>"$LOG"
STATUS=$?
set -e
# The framework jar triggers harmless "UnsupportedAppUsage" annotation warnings; show errors only.
grep -v -e "UnsupportedAppUsage" -e "Picked up" "$LOG" || true
if [ "$STATUS" -ne 0 ]; then
  echo "type-check FAILED" >&2
  exit "$STATUS"
fi
echo "MainActivity.java type-checks against Android 14 framework API"
