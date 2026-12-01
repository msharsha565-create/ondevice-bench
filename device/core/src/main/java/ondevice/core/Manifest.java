package ondevice.core;

import java.util.List;

/** Mirrors manifest.json written by ondevice_bench.bundle.export_bundle. */
public final class Manifest {
    public String metric_name;
    public String input_name;
    public List<Integer> input_shape;
    public int output_index;
    public List<Sample> samples;
    public List<VariantFile> variants;

    public static final class Sample {
        public String file;
        public int label;
    }

    public static final class VariantFile {
        public String name;
        public String file;
    }
}
