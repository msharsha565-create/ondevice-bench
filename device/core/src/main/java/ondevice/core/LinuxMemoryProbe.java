package ondevice.core;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;

/** Reads VmRSS from /proc (desktop Linux). Returns NaN elsewhere. */
public final class LinuxMemoryProbe implements MemoryProbe {
    @Override
    public double rssMb() {
        try (BufferedReader r = Files.newBufferedReader(Paths.get("/proc/self/status"))) {
            String line;
            while ((line = r.readLine()) != null) {
                if (line.startsWith("VmRSS:")) {
                    String[] parts = line.trim().split("\\s+");
                    return Long.parseLong(parts[1]) / 1024.0;
                }
            }
        } catch (IOException | RuntimeException e) {
            // fall through: unknown
        }
        return Double.NaN;
    }
}
