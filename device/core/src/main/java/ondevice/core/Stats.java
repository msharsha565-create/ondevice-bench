package ondevice.core;

import java.util.Arrays;

/** Same definitions as the Python harness (ondevice_bench.measure.latency_ms). */
public final class Stats {
    private Stats() {
    }

    public static double median(double[] values) {
        double[] s = values.clone();
        Arrays.sort(s);
        int n = s.length;
        return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2.0;
    }

    public static double p90(double[] values) {
        double[] s = values.clone();
        Arrays.sort(s);
        int idx = (int) Math.round(0.9 * (s.length - 1));
        return s[idx];
    }
}
