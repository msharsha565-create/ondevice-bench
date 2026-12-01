package ondevice.core;

/** One row of the device report. Field names match the Python harness' results.json. */
public final class VariantResult {
    public String variant;
    public double size_mb;
    public String metric_name;
    public double metric;
    public int samples;
    public double latency_median_ms;
    public double latency_p90_ms;
    /** null when memory could not be measured. */
    public Double ram_delta_mb;
}
