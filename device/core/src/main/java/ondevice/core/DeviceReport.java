package ondevice.core;

import java.util.List;

/** Written as device_results.json; consumed by `import-device` on the host. */
public final class DeviceReport {
    public String source = "device";
    public String device;
    public String runtime;
    public int threads;
    public int warmup;
    public int runs;
    public String metric_name;
    public List<VariantResult> variants;
}
