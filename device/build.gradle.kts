allprojects {
    group = "ondevice"
    version = "0.1.0"

    repositories {
        // repo1 is the same Central content; use it first to avoid per-host rate limits
        maven("https://repo1.maven.org/maven2")
        mavenCentral()
    }
}
