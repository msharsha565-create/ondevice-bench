package ondevice.core;

import com.google.gson.Gson;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BenchmarkerTest {

    /** Writes a bundle with 3 samples of shape [1,4]; sample i has its max at index labels[i]. */
    private static File writeBundle(File dir, int[] labels, String modelBytesVariant) throws IOException {
        new File(dir, "models").mkdirs();
        new File(dir, "samples").mkdirs();
        Manifest m = new Manifest();
        m.metric_name = "top1_accuracy";
        m.input_name = "input";
        m.input_shape = List.of(1, 4);
        m.output_index = 0;
        m.samples = new ArrayList<>();
        for (int i = 0; i < labels.length; i++) {
            float[] x = new float[4];
            x[labels[i]] = 1.0f;
            ByteBuffer bb = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            for (float f : x) {
                bb.putFloat(f);
            }
            String rel = "samples/s" + i + ".bin";
            Files.write(new File(dir, rel).toPath(), bb.array());
            Manifest.Sample s = new Manifest.Sample();
            s.file = rel;
            s.label = labels[i];
            m.samples.add(s);
        }
        m.variants = new ArrayList<>();
        for (String name : new String[]{"fp32", "other"}) {
            Files.write(new File(dir, "models/" + name + ".onnx").toPath(),
                    modelBytesVariant.getBytes());
            Manifest.VariantFile v = new Manifest.VariantFile();
            v.name = name;
            v.file = "models/" + name + ".onnx";
            m.variants.add(v);
        }
        File mf = new File(dir, "manifest.json");
        Files.writeString(mf.toPath(), new Gson().toJson(m));
        return dir;
    }

    /** Fake engine: echoes its input as logits, so the argmax is the one-hot position. */
    private static final EngineFactory ECHO = (model, threads, name, shape, idx) -> new Engine() {
        @Override
        public float[] run(float[] input) {
            return input.clone();
        }

        @Override
        public void close() {
        }
    };

    /** Fake engine that always predicts class 0. */
    private static final EngineFactory ALWAYS_ZERO = (model, threads, name, shape, idx) -> new Engine() {
        @Override
        public float[] run(float[] input) {
            return new float[]{1f, 0f, 0f, 0f};
        }

        @Override
        public void close() {
        }
    };

    private static final MemoryProbe NO_MEMORY = () -> Double.NaN;

    @Test
    void accuracyIsComputedOverAllSamples(@TempDir File dir) throws Exception {
        Bundle bundle = Bundle.open(writeBundle(dir, new int[]{0, 1, 2, 3}, "w"));
        Benchmarker.Options opt = new Benchmarker.Options();
        opt.warmup = 1;
        opt.runs = 5;

        DeviceReport r = Benchmarker.runAll(bundle, ECHO, opt, NO_MEMORY, "test-device", "fake");

        assertEquals(2, r.variants.size());
        assertEquals(1.0, r.variants.get(0).metric, 1e-9);
        assertEquals("fp32", r.variants.get(0).variant);
        assertEquals("top1_accuracy", r.metric_name);
        assertEquals("device", r.source);
    }

    @Test
    void wrongPredictionsLowerAccuracy(@TempDir File dir) throws Exception {
        // Labels 0,1,2,3: an always-zero model gets exactly one of four right.
        Bundle bundle = Bundle.open(writeBundle(dir, new int[]{0, 1, 2, 3}, "w"));
        Benchmarker.Options opt = new Benchmarker.Options();
        opt.warmup = 0;
        opt.runs = 3;

        DeviceReport r = Benchmarker.runAll(bundle, ALWAYS_ZERO, opt, NO_MEMORY, "d", "fake");

        assertEquals(0.25, r.variants.get(0).metric, 1e-9);
    }

    @Test
    void latencyAndSizeAreReported(@TempDir File dir) throws Exception {
        Bundle bundle = Bundle.open(writeBundle(dir, new int[]{0}, "0123456789"));
        Benchmarker.Options opt = new Benchmarker.Options();
        opt.warmup = 1;
        opt.runs = 7;

        DeviceReport r = Benchmarker.runAll(bundle, ECHO, opt, NO_MEMORY, "d", "fake");
        VariantResult v = r.variants.get(0);

        assertTrue(v.latency_median_ms >= 0);
        assertTrue(v.latency_p90_ms >= v.latency_median_ms);
        assertTrue(v.size_mb > 0);
        assertEquals(7, r.runs);
    }

    @Test
    void unknownMemoryIsNullNotNaN(@TempDir File dir) throws Exception {
        Bundle bundle = Bundle.open(writeBundle(dir, new int[]{0}, "w"));
        Benchmarker.Options opt = new Benchmarker.Options();
        opt.warmup = 0;
        opt.runs = 1;

        DeviceReport r = Benchmarker.runAll(bundle, ECHO, opt, NO_MEMORY, "d", "fake");
        assertNull(r.variants.get(0).ram_delta_mb);
    }

    @Test
    void memoryGrowthIsMeasuredAroundInference(@TempDir File dir) throws Exception {
        Bundle bundle = Bundle.open(writeBundle(dir, new int[]{0}, "w"));
        Benchmarker.Options opt = new Benchmarker.Options();
        opt.warmup = 0;
        opt.runs = 1;
        // Probe is read before and after each variant: fp32 (100 -> 112.5), other (200 -> 200)
        double[] readings = {100.0, 112.5, 200.0, 200.0};
        int[] calls = {0};
        MemoryProbe probe = () -> readings[calls[0]++];

        DeviceReport r = Benchmarker.runAll(bundle, ECHO, opt, probe, "d", "fake");
        assertNotNull(r.variants.get(0).ram_delta_mb);
        assertEquals(12.5, r.variants.get(0).ram_delta_mb, 1e-9);
        assertEquals(0.0, r.variants.get(1).ram_delta_mb, 1e-9);
    }

    @Test
    void emptyBundleIsRejected(@TempDir File dir) throws Exception {
        File bundleDir = writeBundle(dir, new int[]{0}, "w");
        Manifest m = Bundle.open(bundleDir).manifest();
        m.samples.clear();
        Files.writeString(new File(bundleDir, "manifest.json").toPath(), new Gson().toJson(m));
        Bundle bundle = Bundle.open(bundleDir);

        Benchmarker.Options opt = new Benchmarker.Options();
        org.junit.jupiter.api.Assertions.assertThrows(IllegalStateException.class,
                () -> Benchmarker.runAll(bundle, ECHO, opt, NO_MEMORY, "d", "fake"));
    }
}
