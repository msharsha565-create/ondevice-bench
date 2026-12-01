rootProject.name = "ondevice-device"

// core: runtime-agnostic benchmark logic (+ ONNX Runtime adapter, compile-only)
// desktop: runs the same benchmark on a JVM so results can be checked without a phone
// The Android app is a separate Gradle build in android-app/ (needs the Android SDK).
include("core", "desktop")
