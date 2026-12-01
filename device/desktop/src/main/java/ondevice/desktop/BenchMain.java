package ondevice.desktop;

import com.google.gson.GsonBuilder;
import ondevice.core.Benchmarker;
import ondevice.core.Bundle;
import ondevice.core.DeviceReport;
import ondevice.core.LinuxMemoryProbe;
import ondevice.core.VariantResult;
import ondevice.core.ort.OrtEngineFactory;

import java.io.File;
import java.nio.file.Files;

/**
 * Runs a bundle on this machine's JVM with ONNX Runtime.
 *
 *   java -jar ... BENCH_DIR OUT_JSON [--threads N] [--warmup N] [--runs N] [--device NAME]
 */
public final class BenchMain {

    private BenchMain() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: BenchMain BUNDLE_DIR OUT_JSON [--threads N] [--warmup N] "
                    + "[--runs N] [--device NAME]");
            System.exit(2);
        }
        File bundleDir = new File(args[0]);
        File out = new File(args[1]);

        Benchmarker.Options opt = new Benchmarker.Options();
        String device = "desktop-jvm";
        for (int i = 2; i < args.length; i++) {
            switch (args[i]) {
                case "--threads" -> opt.threads = Integer.parseInt(args[++i]);
                case "--warmup" -> opt.warmup = Integer.parseInt(args[++i]);
                case "--runs" -> opt.runs = Integer.parseInt(args[++i]);
                case "--device" -> device = args[++i];
                default -> throw new IllegalArgumentException("Unknown flag: " + args[i]);
            }
        }

        Bundle bundle = Bundle.open(bundleDir);
        DeviceReport report = Benchmarker.runAll(bundle, new OrtEngineFactory(), opt,
                new LinuxMemoryProbe(), device, "onnxruntime-java 1.32.0");
        report.threads = opt.threads;

        Files.writeString(out.toPath(), new GsonBuilder().setPrettyPrinting().create().toJson(report));

        System.out.printf("%-20s %9s %10s %11s%n", "variant", "size MB", "metric", "median ms");
        for (VariantResult v : report.variants) {
            System.out.printf("%-20s %9.2f %10.4f %11.2f%n",
                    v.variant, v.size_mb, v.metric, v.latency_median_ms);
        }
        System.out.println("wrote " + out);
    }
}
