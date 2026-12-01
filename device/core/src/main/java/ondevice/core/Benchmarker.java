package ondevice.core;

import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs every variant in a bundle on the current device: accuracy over all samples,
 * latency on the first sample, and memory growth around model load and inference.
 */
public final class Benchmarker {

    public static final class Options {
        public int threads = 1;
        public int warmup = 5;
        public int runs = 50;
    }

    private Benchmarker() {
    }

    public static DeviceReport runAll(Bundle bundle, EngineFactory factory, Options opt,
                                      MemoryProbe probe, String device, String runtime)
            throws Exception {
        Manifest m = bundle.manifest();
        List<VariantResult> results = new ArrayList<>();
        for (Manifest.VariantFile v : m.variants) {
            results.add(runVariant(bundle, v, factory, opt, probe));
        }
        DeviceReport report = new DeviceReport();
        report.device = device;
        report.runtime = runtime;
        report.threads = opt.threads;
        report.warmup = opt.warmup;
        report.runs = opt.runs;
        report.metric_name = m.metric_name;
        report.variants = results;
        return report;
    }

    static VariantResult runVariant(Bundle bundle, Manifest.VariantFile v, EngineFactory factory,
                                    Options opt, MemoryProbe probe) throws Exception {
        Manifest m = bundle.manifest();
        if (m.samples.isEmpty()) {
            throw new IllegalStateException("Bundle has no samples");
        }
        File model = bundle.file(v.file);
        long[] shape = toLongs(m.input_shape);

        double before = probe.rssMb();
        try (Engine engine = factory.open(model, opt.threads, m.input_name, shape, m.output_index)) {
            double correct = 0;
            float[] first = null;
            for (int i = 0; i < m.samples.size(); i++) {
                float[] input = bundle.readSample(i);
                if (first == null) {
                    first = input;
                }
                correct += Scorer.top1(engine.run(input), m.samples.get(i).label);
            }

            for (int i = 0; i < opt.warmup; i++) {
                engine.run(first);
            }
            double[] times = new double[opt.runs];
            for (int i = 0; i < opt.runs; i++) {
                long t0 = System.nanoTime();
                engine.run(first);
                times[i] = (System.nanoTime() - t0) / 1e6;
            }
            double after = probe.rssMb();

            VariantResult r = new VariantResult();
            r.variant = v.name;
            r.size_mb = model.length() / (1024.0 * 1024.0);
            r.metric_name = m.metric_name;
            r.metric = correct / m.samples.size();
            r.samples = m.samples.size();
            r.latency_median_ms = Stats.median(times);
            r.latency_p90_ms = Stats.p90(times);
            r.ram_delta_mb = (Double.isNaN(before) || Double.isNaN(after)) ? null : after - before;
            return r;
        }
    }

    private static long[] toLongs(List<Integer> values) {
        long[] out = new long[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }
}
